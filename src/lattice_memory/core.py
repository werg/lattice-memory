"""Differentiable Lattice Memory Core for Chunky.

Implements a production-grade hierarchical multi-head simplicial lattice memory:
- Exact Freudenthal-Kuhn barycentric triangulation on the simplex Delta^{k-1}
  (pure vectorized static-shape tensor ops, XLA/TPU + CUDA safe).
- Exact lossless int64 packed coordinates, Pascal combinatorial ranking for
  contiguous dense shallow layers (d <= dense_max_depth), and GPU-friendly
  open-addressed spatial hash tables for deep layers (d > dense_max_depth).
- Distributional multi-path key-to-simplex router with spherical k-means++
  anchor initialization, quasi-MC deterministic sigma points for serving,
  reparameterized stochastic paths for training, and load-balance regularization.
- Matrix-free fp32 Jacobi-PCG ridge solver with exact O(1)-memory implicit
  adjoint backward (`LatticePCGImplicitSolve`).
- Dual-tier LSM runtime (main + delta scratch + exact overflow cache),
  uncollapsed per-(depth, head_group) multi-slot readout with exact 0 -> 0 miss
  abstention & hash-collision rejection, Matryoshka depth truncation,
  conflict-driven iterative deepening, linear multi-tenant composition
  (`LayeredLatticeBank`), delta-subtraction unlearning, and drop-in Chunky
  `RetrievedBank` compatibility.
"""

from __future__ import annotations

import math
import os
import uuid
import warnings
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from lattice_memory.schema import KBByteAccounting, RetrievedBank


def _atomic_torch_save(payload: Any, target: Path) -> None:
    """Write a torch payload atomically via unique same-directory temp file + os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        with open(tmp_path, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

# SplitMix64-inspired odd multipliers that fit in signed int64 (< 2^63).
_HASH_C1: int = 0x517CC1B727220A95
_HASH_C2: int = 0x2545F4914F6CDD1D
_HASH_C3: int = 0x4CF5AD432745937F
_INT64_POS_MASK: int = 0x7FFFFFFFFFFFFFFF


# ---------------------------------------------------------------------------
# 1. Configuration & Readout Containers
# ---------------------------------------------------------------------------


@dataclass
class LatticeConfig:
    """Configuration for Differentiable Lattice Memory."""

    key_dim: int = 128
    value_dim: int = 1024
    shared_payload_dim: int = 2048
    bottleneck_value_dim: int | None = None
    num_heads: int = 8
    simplex_dim: int = 4
    dyadic_depths: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
    dense_max_depth: int = 4
    deep_table_size: int = 65536
    delta_table_size: int | None = None
    signature_dim: int = 64
    num_paths_per_head: int = 2
    alpha_0: float = 1e-3
    alpha_rho: float = 1.45
    pcg_steps: int = 10
    pcg_tol: float = 1e-5
    delta_lr: float = 0.25
    decay: float = 0.995
    overflow_threshold: float = 0.65
    overflow_capacity: int = 4096
    num_slot_groups: int = 4
    # 3-stage block-recurrent hierarchical path refinement bounds
    stage2_refine_scale: float = 0.35
    stage3_refine_scale: float = 0.20
    # Abstention, probing & iterative deepening thresholds
    signature_cos_threshold: float = 0.20
    min_mass_threshold: float = 1e-5
    max_probe_steps: int = 8
    conflict_tier1_threshold: float = 0.15
    conflict_tier2_threshold: float = 0.35
    overflow_match_cos: float = 0.995
    storage_dtype: str = "float32"
    auto_compact_threshold: int = 512

    def __post_init__(self) -> None:
        self.dyadic_depths = tuple(int(d) for d in self.dyadic_depths)
        if not self.dyadic_depths:
            raise ValueError("dyadic_depths must be non-empty")
        if any(d < 0 or d > 255 for d in self.dyadic_depths):
            raise ValueError("All dyadic_depths must be in [0, 255] for 8-bit coord packing")
        if tuple(sorted(set(self.dyadic_depths))) != self.dyadic_depths:
            raise ValueError("dyadic_depths must be strictly increasing unique integers")
        if not (2 <= self.simplex_dim <= 8):
            raise ValueError(
                f"simplex_dim must be in [2, 8] for lossless int64 packing, got {self.simplex_dim}"
            )
        if self.num_heads < 1:
            raise ValueError("num_heads must be >= 1")
        if self.num_paths_per_head < 1:
            raise ValueError("num_paths_per_head must be >= 1")
        if self.deep_table_size < 1:
            raise ValueError("deep_table_size must be >= 1")
        if self.num_slot_groups < 1:
            raise ValueError("num_slot_groups must be >= 1")
        self.num_slot_groups = min(self.num_slot_groups, self.num_heads)
        if self.alpha_0 <= 0.0 or self.alpha_rho <= 0.0:
            raise ValueError("alpha_0 and alpha_rho must be > 0")
        if self.max_probe_steps < 1:
            raise ValueError("max_probe_steps must be >= 1")
        if self.auto_compact_threshold < 0:
            raise ValueError("auto_compact_threshold must be >= 0")

    @property
    def effective_value_dim(self) -> int:
        """Internal lattice node width."""
        if self.bottleneck_value_dim is not None:
            return int(self.bottleneck_value_dim)
        return int(self.value_dim)

    @property
    def effective_delta_table_size(self) -> int:
        """Compact LSM delta scratch hash table size per head."""
        if self.delta_table_size is not None:
            return int(self.delta_table_size)
        return min(int(self.deep_table_size), 8192)

    @property
    def num_depths(self) -> int:
        return len(self.dyadic_depths)

    @property
    def dense_depths(self) -> tuple[int, ...]:
        return tuple(d for d in self.dyadic_depths if d <= self.dense_max_depth)

    @property
    def deep_depths(self) -> tuple[int, ...]:
        return tuple(d for d in self.dyadic_depths if d > self.dense_max_depth)

    def cumulative_tiers(
        self, active_depths: tuple[int, ...] | None = None
    ) -> list[tuple[int, list[int], list[int]]]:
        """Group active depths into cumulative Matryoshka scale tiers.

        Returns a list of `(tier_label_depth, cum_positions, new_positions)`:
        - Tier 0 (Coarse, `d <= 4`): complete coarse sum `sum_{d <= 4}`, labeled `max(d <= 4)`.
        - Tier 1 (Mid, `d <= 16`, if any `4 < d <= 16`): cumulative `sum_{d <= 16}`, labeled `max(d <= 16)`.
        - Tier 2 (Fine / Full, `d <= max_d`, if any `d > 16`): cumulative `sum_{all active d}`, labeled `max(active_depths)`.
        """
        depths = self.dyadic_depths if active_depths is None else tuple(int(d) for d in active_depths)
        tiers: list[tuple[int, list[int], list[int]]] = []
        pos_t0 = [i for i, d in enumerate(depths) if d <= 4]
        pos_t1 = [i for i, d in enumerate(depths) if 4 < d <= 16]
        pos_t2 = [i for i, d in enumerate(depths) if d > 16]

        if pos_t0:
            tiers.append((max(depths[i] for i in pos_t0), list(pos_t0), list(pos_t0)))
        if pos_t1:
            pos_cum1 = pos_t0 + pos_t1
            tiers.append((max(depths[i] for i in pos_cum1), pos_cum1, list(pos_t1)))
        if pos_t2:
            pos_cum2 = pos_t0 + pos_t1 + pos_t2
            tiers.append((max(depths[i] for i in pos_cum2), pos_cum2, list(pos_t2)))
        if not tiers and depths:
            all_pos = list(range(len(depths)))
            tiers.append((max(depths), all_pos, all_pos))
        return tiers

    def readout_tier_depths(
        self, active_depths: tuple[int, ...] | None = None
    ) -> tuple[int, ...]:
        """Return the representative depth label for each cumulative readout tier."""
        return tuple(label_d for label_d, _, _ in self.cumulative_tiers(active_depths))

    @property
    def num_readout_slots(self) -> int:
        return len(self.cumulative_tiers()) * self.num_slot_groups

    @property
    def torch_storage_dtype(self) -> torch.dtype:
        mapping = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float64": torch.float64,
            "fp64": torch.float64,
        }
        key = self.storage_dtype.lower()
        if key not in mapping:
            raise ValueError(f"Unsupported storage_dtype: {self.storage_dtype!r}")
        return mapping[key]

    def depth_alphas(self) -> tuple[float, ...]:
        """Monotone geometric depth penalty alpha_d = alpha_0 * rho^{log2(d + 1)}."""
        return tuple(
            float(self.alpha_0 * (self.alpha_rho ** math.log2(d + 1.0)))
            for d in self.dyadic_depths
        )

    def dense_level_layout(self) -> dict[int, tuple[int, int]]:
        """Map each dense depth d <= dense_max_depth to (offset, num_nodes)."""
        layout: dict[int, tuple[int, int]] = {}
        offset = 0
        for d in self.dense_depths:
            count = math.comb(d + self.simplex_dim - 1, self.simplex_dim - 1)
            layout[d] = (offset, count)
            offset += count
        return layout

    @property
    def num_dense_nodes(self) -> int:
        return sum(
            math.comb(d + self.simplex_dim - 1, self.simplex_dim - 1) for d in self.dense_depths
        )

    def head_groups(self) -> list[tuple[int, ...]]:
        """Partition heads 0..H-1 into num_slot_groups contiguous non-empty groups."""
        g = min(self.num_slot_groups, self.num_heads)
        groups: list[tuple[int, ...]] = []
        base, rem = divmod(self.num_heads, g)
        start = 0
        for idx in range(g):
            size = base + (1 if idx < rem else 0)
            groups.append(tuple(range(start, start + size)))
            start += size
        return groups

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["dyadic_depths"] = list(self.dyadic_depths)
        return d

    @classmethod
    def serving_default(cls, **overrides: Any) -> LatticeConfig:
        """High-capacity persistent serving preset (524k slots/head = 4.2M+ deep slots)."""
        defaults: dict[str, Any] = {
            "value_dim": 1024,
            "shared_payload_dim": 2048,
            "dyadic_depths": (1, 2, 4, 8, 16, 32, 64, 128),
            "deep_table_size": 524288,
            "overflow_capacity": 16384,
            "storage_dtype": "bfloat16",
        }
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LatticeConfig:
        payload = dict(data)
        if "dyadic_depths" in payload:
            payload["dyadic_depths"] = tuple(int(x) for x in payload["dyadic_depths"])
        return cls(**payload)


@dataclass
class LatticeReadout:
    """Uncollapsed per-(depth, head_group) readout and diagnostic telemetry."""

    slot_values: torch.Tensor  # (..., K_slots, shared_payload_dim)
    slot_signatures: torch.Tensor  # (..., K_slots, signature_dim)
    slot_prototypes: torch.Tensor  # (..., K_slots, key_dim) unit-L2 normalized
    scores: torch.Tensor  # (..., K_slots) confidence/match scores in [0, 1]
    valid_mask: torch.Tensor  # (..., K_slots) bool
    depth_indices: torch.Tensor  # (K_slots,) int64 depth value per slot
    head_group_indices: torch.Tensor  # (K_slots,) int64 head-group index per slot
    conflict_scores: torch.Tensor  # (..., K_slots) per-slot conflict variance
    reconstructed: torch.Tensor  # (..., shared_payload_dim) exact combined reconstruction
    depths_evaluated: tuple[int, ...] = ()
    stages_evaluated: tuple[int, ...] = ()
    tier_reached: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))
    early_exit_fraction: float = 0.0
    dense_table_lookups: int = 0
    deep_table_lookups: int = 0


# ---------------------------------------------------------------------------
# 2. Exact Packed Coordinate, Combinatorial Ranking & Dyadic Parent Helpers
# ---------------------------------------------------------------------------


def build_binomial_table(
    max_n: int,
    max_k: int,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build exact Pascal table `table[n, k] = comb(n, k)` as `int64` tensor."""
    if max_n < 0 or max_k < 0:
        raise ValueError("max_n and max_k must be >= 0")
    table = torch.zeros((max_n + 1, max_k + 1), dtype=torch.long, device="cpu")
    for n in range(max_n + 1):
        table[n, 0] = 1
        limit = min(n, max_k)
        for k in range(1, limit + 1):
            table[n, k] = math.comb(n, k)
    return table.to(device=device) if device is not None else table


def pack_lattice_coords(
    coords: torch.Tensor,
    depth_idx: torch.Tensor | int = 0,
) -> torch.Tensor:
    """Pack up to 8 non-negative integer coordinates (< 256) losslessly into `int64`.

    Layout: coordinate `i` occupies bits `[8*i, 8*i + 7]`.
    When `simplex_dim <= 7`, `depth_idx & 0x7F` is additionally packed in bits
    `[56, 62]` (keeping bit 63 = 0 so valid packed coordinates are strictly >= 0
    and never collide with the empty-slot sentinel `-1`). When `simplex_dim == 8`,
    coordinates occupy all 8 bytes and since `sum(coords) = d <= 255`, at least
    7 coordinates are < 255 so the packed value can never equal `-1`.
    """
    k = coords.shape[-1]
    if k < 1 or k > 8:
        raise ValueError(f"pack_lattice_coords supports 1 <= simplex_dim <= 8, got {k}")
    c = coords.to(torch.int64)
    shifts = torch.arange(k, device=c.device, dtype=torch.int64) * 8
    packed = ((c & 0xFF) << shifts).sum(dim=-1)
    if k <= 7:
        if isinstance(depth_idx, int):
            d_t = torch.tensor(depth_idx, device=c.device, dtype=torch.int64)
        else:
            d_t = depth_idx.to(device=c.device, dtype=torch.int64)
        packed = packed | ((d_t & 0x7F) << 56)
    return packed


def unpack_lattice_coords(packed: torch.Tensor, simplex_dim: int) -> torch.Tensor:
    """Unpack `int64` packed coordinates back to `(..., simplex_dim)` `int64` tensor."""
    if simplex_dim < 1 or simplex_dim > 8:
        raise ValueError(f"simplex_dim must be in [1, 8], got {simplex_dim}")
    shifts = torch.arange(simplex_dim, device=packed.device, dtype=torch.int64) * 8
    return (packed.to(torch.int64).unsqueeze(-1) >> shifts) & 0xFF


def combinatorial_rank(
    coords: torch.Tensor,
    depth: int,
    simplex_dim: int,
    binom_table: torch.Tensor,
) -> torch.Tensor:
    """Exact algebraic bijection from L_d = {x >= 0 : sum(x) = d} to [0, C(d+k-1, k-1)).

    Uses stars-and-bars cumulative bar positions `c_j = sum_{i<=j} x_i + j`
    and the colexicographic combinatorial number system `sum_j C(c_j, j + 1)`.
    Zero hashing, static-shape, O(k).
    """
    if coords.shape[-1] != simplex_dim:
        raise ValueError(f"Expected coords last dim {simplex_dim}, got {coords.shape[-1]}")
    if depth == 0:
        return torch.zeros(coords.shape[:-1], dtype=torch.long, device=coords.device)
    if simplex_dim == 1:
        return torch.zeros(coords.shape[:-1], dtype=torch.long, device=coords.device)
    table = binom_table.to(device=coords.device)
    s = coords[..., :-1].to(torch.long).cumsum(dim=-1)
    j = torch.arange(simplex_dim - 1, device=coords.device, dtype=torch.long)
    c = s + j
    return table[c, j + 1].sum(dim=-1)


def combinatorial_unrank(
    ranks: torch.Tensor,
    depth: int,
    simplex_dim: int,
    binom_table: torch.Tensor,
) -> torch.Tensor:
    """Inverse of `combinatorial_rank`: maps `[0, C(d+k-1, k-1))` back to L_d coords."""
    batch_shape = ranks.shape
    device = ranks.device
    if depth == 0:
        return torch.zeros((*batch_shape, simplex_dim), dtype=torch.long, device=device)
    if simplex_dim == 1:
        return torch.full((*batch_shape, 1), depth, dtype=torch.long, device=device)
    table = binom_table.to(device=device)
    rem = ranks.to(torch.long).clone()
    max_bar = depth + simplex_dim - 2
    bars: list[torch.Tensor] = [torch.empty(0, dtype=torch.long, device=device)] * (simplex_dim - 1)
    # Greedy decoding from highest bar index j = k-2 down to 0.
    candidates = torch.arange(max_bar + 1, device=device, dtype=torch.long)
    for j in range(simplex_dim - 2, -1, -1):
        col = table[candidates, j + 1]  # (max_bar + 1,)
        # Find largest c in [0, max_bar] with col[c] <= rem.
        valid = col <= rem.unsqueeze(-1)  # (..., max_bar + 1)
        # Among valid indices, take maximum c.
        c_j = valid.to(torch.long).cumsum(dim=-1).argmax(dim=-1)
        # Note: since col is non-decreasing and col[0] = 0 <= rem,
        # sum(valid) - 1 is the exact largest index with col[c] <= rem!
        c_j = valid.sum(dim=-1) - 1
        bars[j] = c_j
        rem = rem - table[c_j, j + 1]
    c_stack = torch.stack(bars, dim=-1)  # (..., k-1)
    j_idx = torch.arange(simplex_dim - 1, device=device, dtype=torch.long)
    s = c_stack - j_idx  # prefix sums (..., k-1)
    zeros = torch.zeros((*batch_shape, 1), dtype=torch.long, device=device)
    d_col = torch.full((*batch_shape, 1), depth, dtype=torch.long, device=device)
    s_pad = torch.cat([zeros, s, d_col], dim=-1)
    return s_pad[..., 1:] - s_pad[..., :-1]


def hash_packed_coords(
    packed: torch.Tensor,
    head_idx: torch.Tensor | int,
    table_size: int,
) -> torch.Tensor:
    """Fast vectorized multiplicative XOR hash into `[0, table_size)`."""
    if table_size < 1:
        raise ValueError("table_size must be >= 1")
    p = packed.to(torch.int64)
    if isinstance(head_idx, int):
        h_id = torch.tensor(head_idx, device=p.device, dtype=torch.int64)
    else:
        h_id = head_idx.to(device=p.device, dtype=torch.int64)
    # Mix head index using 31-bit primes before shifting into int64 so TorchInductor/Triton
    # never emits `int64_literal * int32_loop_index` (which fails Triton's int32 literal check).
    h_mix = ((h_id * 0x45D9F3B).to(torch.int64) << 17) ^ (h_id * 0x27D4EB2D).to(torch.int64)
    h = p ^ h_mix
    h = (h ^ (h >> 30)) * _HASH_C2
    h = (h ^ (h >> 27)) * _HASH_C3
    h = h ^ (h >> 31)
    pos = h & _INT64_POS_MASK
    if (table_size & (table_size - 1)) == 0:
        return pos & (table_size - 1)
    return torch.remainder(pos, table_size)


# ---------------------------------------------------------------------------
# 3. Exact Freudenthal-Kuhn Barycentric Triangulation on Delta^{k-1}
# ---------------------------------------------------------------------------


def kuhn_barycentric_triangulate(
    p: torch.Tensor,
    depth: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Freudenthal-Kuhn barycentric triangulation on the simplex Delta^{k-1}.

    Given `p: (..., k)` on Delta^{k-1} (non-negative, sum = 1) and integer `depth >= 0`:
    - For `depth == 0`: returns single root vertex `zeros(..., 1, k)` and weight `ones(..., 1)`.
    - For `depth >= 1`: returns `(vertices, weights)` with:
        - `vertices: (..., k, k)` int64, EVERY vertex in L_d (non-negative integers,
          exact coordinate sum `d`, contained in the tight unit hypercube around `d * p`).
        - `weights: (..., k)` float (same dtype as `p`), non-negative, summing to 1,
          differentiable piecewise-linear in `p`, satisfying `sum_i w_i * v_i == d * p`
          EXACTLY everywhere including corners, edges, faces, and ties.

    Uses pure static-shape vectorized tensor ops (`O(k log k)` via `torch.sort`),
    zero `.item()`, zero `.nonzero()`, XLA/TPU + CUDA safe.
    """
    if depth < 0:
        raise ValueError(f"depth must be >= 0, got {depth}")
    k = p.shape[-1]
    batch_shape = p.shape[:-1]
    device = p.device

    if depth == 0:
        vertices = torch.zeros((*batch_shape, 1, k), dtype=torch.long, device=device)
        weights = torch.ones((*batch_shape, 1), dtype=p.dtype, device=device)
        return vertices, weights

    if k == 1:
        vertices = torch.full((*batch_shape, 1, 1), depth, dtype=torch.long, device=device)
        weights = torch.ones((*batch_shape, 1), dtype=p.dtype, device=device)
        return vertices, weights

    m = k - 1
    orig_dtype = p.dtype
    work_dtype = (
        torch.float32 if orig_dtype in (torch.bfloat16, torch.float16) else orig_dtype
    )
    if p.dtype != work_dtype:
        p_w = p.to(work_dtype)
        p_w = p_w / p_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    else:
        p_w = p
    # Affine isomorphism to cumulative prefix coordinates z_j = sum_{i<=j} (d * p_i)
    # on the order simplex 0 <= z_0 <= z_1 <= ... <= z_{k-2} <= d.
    u = p_w * float(depth)
    z = u[..., :-1].cumsum(dim=-1).clamp(0.0, float(depth))

    # Clamp integer floor to [0, d - 1] so boundary z_j == d maps to (g_j = d - 1, f_j = 1.0),
    # guaranteeing every vertex (including 0-weight vertices) stays strictly inside L_d.
    g = torch.floor(z.detach()).clamp(0.0, float(depth - 1)).to(torch.long)
    f = (z - g.to(z.dtype)).clamp(0.0, 1.0)

    # Sort f descending; break ties with LARGER index j first so Z_a <= Z_b holds
    # for every Kuhn vertex even when g_a == g_b and f_a == f_b.
    if m == 3:
        # Branchless 3-element sorting network + zero-scatter vertex construction for k=4.
        f0, f1, f2 = f[..., 0], f[..., 1], f[..., 2]
        # Swap (a, b) if b >= a (tie -> larger index first!)
        s01 = f1 >= f0
        a0, b0 = torch.where(s01, f1, f0), torch.where(s01, f0, f1)
        ia0 = s01.to(torch.long)
        ib0 = 1 - ia0
        s12 = f2 >= b0
        b1, c1 = torch.where(s12, f2, b0), torch.where(s12, b0, f2)
        ib1 = torch.where(s12, 2, ib0)
        ic1 = torch.where(s12, ib0, 2)
        s01_2 = (b1 > a0) | ((b1 == a0) & (ib1 > ia0))
        r0, r1 = torch.where(s01_2, b1, a0), torch.where(s01_2, a0, b1)
        ir0 = torch.where(s01_2, ib1, ia0)
        f_sorted = torch.stack([r0, r1, c1], dim=-1)
        arange_3 = torch.arange(3, device=device, dtype=torch.long)
        z0 = g
        z1 = g + (ir0.unsqueeze(-1) == arange_3).to(torch.long)
        z2 = g + (ic1.unsqueeze(-1) != arange_3).to(torch.long)
        z3 = g + 1
        z_verts = torch.stack([z0, z1, z2, z3], dim=-2)  # (..., 4, 3)
    else:
        f_rev = torch.flip(f, dims=[-1])
        f_sorted, rev_order = torch.sort(f_rev, dim=-1, descending=True, stable=True)
        order = (m - 1) - rev_order  # (..., m)
        # Zero-scatter construction of Z^{(i)} = g + sum_{t < i} e_{order[t]}.
        arange_m = torch.arange(m, device=device, dtype=torch.long)
        one_hot = (order.unsqueeze(-1) == arange_m).to(torch.long)  # (..., m, m)
        zeros_0 = torch.zeros((*batch_shape, 1, m), dtype=torch.long, device=device)
        deltas = torch.cat([zeros_0, one_hot.cumsum(dim=-2)], dim=-2)  # (..., k, m)
        z_verts = g.unsqueeze(-2) + deltas  # (..., k, m)

    # Invert prefix sums via finite differences -> exact vertices in L_d.
    zeros_col = torch.zeros((*batch_shape, k, 1), dtype=torch.long, device=device)
    d_col = torch.full((*batch_shape, k, 1), depth, dtype=torch.long, device=device)
    z_pad = torch.cat([zeros_col, z_verts, d_col], dim=-1)  # (..., k, k + 1)
    vertices = z_pad[..., 1:] - z_pad[..., :-1]  # (..., k, k)

    # Exact barycentric weights [1 - f_0, f_0 - f_1, ..., f_{m-2} - f_{m-1}, f_{m-1}].
    ones_w = torch.ones((*batch_shape, 1), dtype=f_sorted.dtype, device=device)
    zeros_w = torch.zeros((*batch_shape, 1), dtype=f_sorted.dtype, device=device)
    f_pad = torch.cat([ones_w, f_sorted, zeros_w], dim=-1)  # (..., k + 1)
    weights = f_pad[..., :-1] - f_pad[..., 1:]  # (..., k)
    if weights.dtype != orig_dtype:
        weights = weights.to(orig_dtype)
    return vertices, weights


def kuhn_barycentric_triangulate_batched(
    p: torch.Tensor,
    depths_f: torch.Tensor,
    depths_l: torch.Tensor,
    *,
    arange_m: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched exact Freudenthal-Kuhn triangulation across multiple positive depths simultaneously.

    Args:
        p: `(..., k)` simplex coordinates (e.g. `(L_pos, B, N, H, P, k)`).
        depths_f: float tensor broadcastable to `p.shape[:-1] + (1,)` with positive integer depths.
        depths_l: int64 tensor broadcastable to `p.shape[:-1] + (1, 1)` matching `depths_f`.
        arange_m: optional pre-allocated `torch.arange(k - 1, device=p.device, dtype=torch.long)`.

    Returns `(vertices, weights)` with shapes `(..., k, k)` and `(..., k)`, bit-identical to
    calling `kuhn_barycentric_triangulate` per depth with ZERO `scatter_` ops.
    """
    k = p.shape[-1]
    batch_shape = p.shape[:-1]
    device = p.device

    if k == 1:
        vertices = depths_l.expand(*batch_shape, 1, 1).clone()
        weights = torch.ones((*batch_shape, 1), dtype=p.dtype, device=device)
        return vertices, weights

    m = k - 1
    orig_dtype = p.dtype
    work_dtype = (
        torch.float32 if orig_dtype in (torch.bfloat16, torch.float16) else orig_dtype
    )
    if p.dtype != work_dtype:
        p_w = p.to(work_dtype)
        p_w = p_w / p_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    else:
        p_w = p
    df = depths_f.to(dtype=work_dtype)
    u = p_w * df
    z = torch.minimum(u[..., :-1].cumsum(dim=-1).clamp(min=0.0), df)
    g = torch.minimum(torch.floor(z.detach()).clamp(min=0.0), df - 1.0).to(torch.long)
    f = (z - g.to(z.dtype)).clamp(0.0, 1.0)

    if arange_m is None:
        arange_m = torch.arange(m, device=device, dtype=torch.long)

    if m == 3:
        f0, f1, f2 = f[..., 0], f[..., 1], f[..., 2]
        s01 = f1 >= f0
        a0, b0 = torch.where(s01, f1, f0), torch.where(s01, f0, f1)
        ia0 = s01.to(torch.long)
        ib0 = 1 - ia0
        s12 = f2 >= b0
        b1, c1 = torch.where(s12, f2, b0), torch.where(s12, b0, f2)
        ib1 = torch.where(s12, 2, ib0)
        ic1 = torch.where(s12, ib0, 2)
        s01_2 = (b1 > a0) | ((b1 == a0) & (ib1 > ia0))
        r0, r1 = torch.where(s01_2, b1, a0), torch.where(s01_2, a0, b1)
        ir0 = torch.where(s01_2, ib1, ia0)
        f_sorted = torch.stack([r0, r1, c1], dim=-1)
        z0 = g
        z1 = g + (ir0.unsqueeze(-1) == arange_m).to(torch.long)
        z2 = g + (ic1.unsqueeze(-1) != arange_m).to(torch.long)
        z3 = g + 1
        z_verts = torch.stack([z0, z1, z2, z3], dim=-2)
    else:
        f_rev = torch.flip(f, dims=[-1])
        f_sorted, rev_order = torch.sort(f_rev, dim=-1, descending=True, stable=True)
        order = (m - 1) - rev_order
        one_hot = (order.unsqueeze(-1) == arange_m).to(torch.long)
        zeros_0 = torch.zeros((*batch_shape, 1, m), dtype=torch.long, device=device)
        deltas = torch.cat([zeros_0, one_hot.cumsum(dim=-2)], dim=-2)
        z_verts = g.unsqueeze(-2) + deltas

    zeros_col = torch.zeros((*batch_shape, k, 1), dtype=torch.long, device=device)
    d_col_src = depths_l.unsqueeze(-1) if depths_l.ndim == p.ndim else depths_l
    d_col = d_col_src.expand(*batch_shape, k, 1)
    z_pad = torch.cat([zeros_col, z_verts, d_col], dim=-1)
    vertices = z_pad[..., 1:] - z_pad[..., :-1]

    ones_w = torch.ones((*batch_shape, 1), dtype=f_sorted.dtype, device=device)
    zeros_w = torch.zeros((*batch_shape, 1), dtype=f_sorted.dtype, device=device)
    f_pad = torch.cat([ones_w, f_sorted, zeros_w], dim=-1)
    weights = f_pad[..., :-1] - f_pad[..., 1:]
    if weights.dtype != orig_dtype:
        weights = weights.to(orig_dtype)
    return vertices, weights


def remap_deep_buckets_pow2(
    idx_all: torch.Tensor,
    spans: list[tuple[int, int]],
    active_depths: tuple[int, ...],
    *,
    dense_max_depth: int,
    num_dense_nodes: int,
    src_buckets: int,
    dst_buckets: int,
    target_depths: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Bit-exact zero-re-Kuhn remapping of deep hash buckets between power-of-2 table sizes.

    Because `hash_packed_coords` uses `pos & (table_size - 1)` for power-of-2 `table_size`,
    any smaller power-of-2 `dst_buckets <= src_buckets` satisfies
    `(pos & (src_buckets - 1)) & (dst_buckets - 1) == pos & (dst_buckets - 1)`.
    Optionally slices to a subset `target_depths` of `active_depths`.
    """
    dst_depths = active_depths if target_depths is None else tuple(target_depths)
    if dst_depths == active_depths and dst_buckets == src_buckets:
        return idx_all, list(spans)

    depth_to_pos = {d: i for i, d in enumerate(active_depths)}
    src_deep_pos: dict[int, int] = {}
    dp = 0
    for d in active_depths:
        if d > dense_max_depth:
            src_deep_pos[d] = dp
            dp += 1

    has_dst_deep = any(d > dense_max_depth for d in dst_depths)
    if has_dst_deep:
        if src_buckets <= 0 or dst_buckets <= 0:
            raise ValueError(f"Bucket counts must be positive, got src={src_buckets}, dst={dst_buckets}")
        if (src_buckets & (src_buckets - 1)) != 0 or (dst_buckets & (dst_buckets - 1)) != 0:
            raise ValueError(
                f"remap_deep_buckets_pow2 requires power-of-2 bucket sizes, got src={src_buckets}, dst={dst_buckets}"
            )
        if dst_buckets > src_buckets:
            raise ValueError(
                f"dst_buckets ({dst_buckets}) must be <= src_buckets ({src_buckets}) for pow2 bit-mask remapping"
            )

    parts: list[torch.Tensor] = []
    out_spans: list[tuple[int, int]] = []
    cur = 0
    dst_deep_pos = 0
    mask = dst_buckets - 1
    for d in dst_depths:
        if d not in depth_to_pos:
            raise ValueError(f"Target depth {d} not present in active_depths {active_depths}")
        s0, s1 = spans[depth_to_pos[d]]
        sl = idx_all[..., s0:s1]
        if d <= dense_max_depth:
            parts.append(sl)
        else:
            src_base = num_dense_nodes + src_deep_pos[d] * src_buckets
            dst_base = num_dense_nodes + dst_deep_pos * dst_buckets
            remapped = ((sl - src_base) & mask) + dst_base
            parts.append(remapped)
            dst_deep_pos += 1
        width = s1 - s0
        out_spans.append((cur, cur + width))
        cur += width
    if len(parts) == 1:
        return parts[0], out_spans
    return torch.cat(parts, dim=-1), out_spans


def parent_coords_dyadic(
    coords: torch.Tensor,
    depth: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact parent coordinates at depth `d // 2` and barycentric weights.

    Given `coords: (..., k)` in L_d with `sum(coords) = d`:
    - For `depth == 0`: returns `(coords.unsqueeze(-2), ones(..., 1))`.
    - For `depth >= 1`: computes `p = coords / d` and runs exact Kuhn triangulation
      at `parent_depth = depth // 2`, returning `(parent_vertices, parent_weights)`
      satisfying `sum_i w_i * parent_v_i == (depth // 2) * (coords / depth)`.
    """
    if depth < 0:
        raise ValueError(f"depth must be >= 0, got {depth}")
    if depth == 0:
        return (
            coords.to(torch.long).unsqueeze(-2),
            torch.ones((*coords.shape[:-1], 1), dtype=torch.float32, device=coords.device),
        )
    parent_depth = depth // 2
    p = coords.to(torch.float32) / float(depth)
    return kuhn_barycentric_triangulate(p, parent_depth)


# ---------------------------------------------------------------------------
# 4. Distributional Multi-Path Key-to-Simplex Router
# ---------------------------------------------------------------------------


def _build_sigma_directions(num_heads: int, simplex_dim: int, max_dirs: int = 8) -> torch.Tensor:
    """Build deterministic zero-mean unit-norm orthogonal directions per head."""
    # Maximum orthogonal zero-mean directions in R^k is k - 1; wrap cleanly if more requested.
    n_basis = max(1, simplex_dim - 1)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20261228)
    dirs = torch.zeros((num_heads, max(max_dirs, n_basis), simplex_dim), dtype=torch.float32)
    for h in range(num_heads):
        raw = torch.randn((simplex_dim, n_basis), generator=gen, dtype=torch.float32)
        raw = raw - raw.mean(dim=0, keepdim=True)
        q, _ = torch.linalg.qr(raw, mode="reduced")  # (k, n_basis)
        # Ensure strict zero-mean and unit norm per column.
        q = q - q.mean(dim=0, keepdim=True)
        q = F.normalize(q, dim=0, eps=1e-8)
        basis = q.transpose(0, 1)  # (n_basis, k)
        for i in range(dirs.shape[1]):
            dirs[h, i] = basis[i % n_basis]
    return dirs


@dataclass
class HierarchicalPaths:
    """3-stage block-recurrent hierarchical simplex paths (strictly memory-independent).

    - Stage 1 (Coarse, `d <= 4`): `p_coarse` `(..., H, P, k)`
    - Stage 2 (Mid, `4 < d <= 16`): `p_mid` `(..., H, P, k)` conditioned on `(h, p_coarse)`
    - Stage 3 (Deep, `d > 16`): `p_deep` `(..., H, P, k)` conditioned on `(h, p_coarse, p_mid)`
    """

    p_coarse: torch.Tensor
    path_weights: torch.Tensor
    p_mid: torch.Tensor | None = None
    p_deep: torch.Tensor | None = None
    log_sigma: torch.Tensor | None = None

    def for_depth(self, depth: int) -> torch.Tensor:
        if depth <= 4:
            return self.p_coarse
        if depth <= 16:
            return self.p_mid if self.p_mid is not None else self.p_coarse
        if self.p_deep is not None:
            return self.p_deep
        return self.p_mid if self.p_mid is not None else self.p_coarse


class DistributionalLatticeRouter(nn.Module):
    """3-stage block-recurrent distributional key-to-simplex router.

    Factors path sampling across the 3 resolution tiers while remaining strictly
    memory-independent (conditioned only on key `h` and sampled parent paths, NEVER
    on mutable memory contents `M`), preserving 100% spatial alignment across KBs:
    - Stage 1 (Coarse `d <= 4`): `(mu_1, log_sigma_1) = f_1(h)` -> `p_coarse`
    - Stage 2 (Mid `4 < d <= 16`): bounded refinement conditioned on `(h, p_coarse)` -> `p_mid`
    - Stage 3 (Deep `d > 16`): bounded refinement conditioned on `(h, p_coarse, p_mid)` -> `p_deep`
    """

    def __init__(
        self,
        config: LatticeConfig,
        *,
        min_log_sigma: float = -4.0,
        max_log_sigma: float = 1.0,
        init_log_sigma: float = -1.5,
    ) -> None:
        super().__init__()
        self.config = config
        self.key_dim = config.key_dim
        self.num_heads = config.num_heads
        self.simplex_dim = config.simplex_dim
        self.num_paths_per_head = config.num_paths_per_head
        self.min_log_sigma = float(min_log_sigma)
        self.max_log_sigma = float(max_log_sigma)
        self.stage2_refine_scale = float(config.stage2_refine_scale)
        self.stage3_refine_scale = float(config.stage3_refine_scale)

        out_dim = self.num_heads * self.simplex_dim
        # Stage 1 (Coarse: d <= 4)
        self.mu_proj = nn.Linear(self.key_dim, out_dim, bias=True)
        self.log_sigma_proj = nn.Linear(self.key_dim, out_dim, bias=True)

        # Stage 2 (Mid: 4 < d <= 16) — conditioned strictly on (h, p_coarse).
        # Lightweight factorized key projection + per-path simplex conditioning.
        stage_h_dim = max(16, min(64, self.key_dim // 2))
        self.stage2_key_proj = nn.Linear(self.key_dim, self.num_heads * stage_h_dim, bias=False)
        self.stage2_path_proj = nn.Linear(self.simplex_dim, stage_h_dim, bias=True)
        self.stage2_delta_mu = nn.Linear(stage_h_dim, self.simplex_dim, bias=True)
        self.stage2_log_sigma = nn.Linear(stage_h_dim, self.simplex_dim, bias=True)

        # Stage 3 (Deep: d > 16) — conditioned strictly on (h, p_coarse, p_mid).
        self.stage3_key_proj = nn.Linear(self.key_dim, self.num_heads * stage_h_dim, bias=False)
        self.stage3_path_proj = nn.Linear(2 * self.simplex_dim, stage_h_dim, bias=True)
        self.stage3_delta_mu = nn.Linear(stage_h_dim, self.simplex_dim, bias=True)
        self.stage3_log_sigma = nn.Linear(stage_h_dim, self.simplex_dim, bias=True)
        self._stage_h_dim = stage_h_dim

        # Initialize Stage 1 anchors with well-spread unit-norm vectors and zero-init
        # Stage 2/3 refinement outputs so step-0 paths nest cleanly (p_deep == p_mid == p_coarse).
        with torch.no_grad():
            w = torch.randn(self.num_heads, self.simplex_dim, self.key_dim)
            w = F.normalize(w, dim=-1, eps=1e-8) * 3.0
            self.mu_proj.weight.copy_(w.reshape(out_dim, self.key_dim))
            nn.init.zeros_(self.mu_proj.bias)
            nn.init.normal_(self.log_sigma_proj.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.log_sigma_proj.bias, float(init_log_sigma))

            nn.init.zeros_(self.stage2_delta_mu.weight)
            nn.init.zeros_(self.stage2_delta_mu.bias)
            nn.init.normal_(self.stage2_log_sigma.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.stage2_log_sigma.bias, float(init_log_sigma - 1.0))

            nn.init.zeros_(self.stage3_delta_mu.weight)
            nn.init.zeros_(self.stage3_delta_mu.bias)
            nn.init.normal_(self.stage3_log_sigma.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.stage3_log_sigma.bias, float(init_log_sigma - 1.5))

        # Per-head path weights logits (path 0 = mean path, gently prioritized).
        max_paths = max(self.num_paths_per_head, 8)
        init_logits = torch.zeros(self.num_heads, max_paths, dtype=torch.float32)
        init_logits[:, 0] = 0.5
        self.path_weight_logits = nn.Parameter(init_logits)

        sigma_dirs = _build_sigma_directions(
            self.num_heads, self.simplex_dim, max_dirs=max(8, max_paths)
        )
        self.sigma_dirs: torch.Tensor
        self.register_buffer("sigma_dirs", sigma_dirs, persistent=True)
        self._signed_dirs_cache: dict[
            tuple[int, int, torch.device, torch.dtype, int], torch.Tensor
        ] = {}
        self._noise_mask_cache: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}

    def _get_signed_sigma_dirs(
        self,
        p_count: int,
        dir_offset: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return cached `(H, P, k)` signed orthogonal directions (path 0 = zeros)."""
        key = (p_count, dir_offset, device, dtype, int(self.sigma_dirs._version))
        cached = self._signed_dirs_cache.get(key)
        if cached is not None:
            return cached
        n_dirs = int(self.sigma_dirs.shape[1])
        signed = torch.zeros(
            (self.num_heads, p_count, self.simplex_dim), device=device, dtype=dtype
        )
        base = self.sigma_dirs.to(device=device, dtype=dtype)
        for idx in range(1, p_count):
            dir_idx = (dir_offset + ((idx - 1) // 2)) % n_dirs
            sign = 1.0 if (idx % 2 == 1) else -1.0
            signed[:, idx, :] = sign * base[:, dir_idx, :]
        self._signed_dirs_cache[key] = signed
        return signed

    def _get_noise_mask(
        self, p_count: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        key = (p_count, device, dtype)
        cached = self._noise_mask_cache.get(key)
        if cached is not None:
            return cached
        mask = torch.ones((p_count,), device=device, dtype=dtype)
        mask[0] = 0.0
        self._noise_mask_cache[key] = mask
        return mask

    def _forward_from_norm(
        self, k_norm: torch.Tensor, batch_shape: tuple[int, ...]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with _disable_autocast(k_norm.device):
            mu = self.mu_proj(k_norm).view(*batch_shape, self.num_heads, self.simplex_dim)
            log_sigma = (
                self.log_sigma_proj(k_norm)
                .view(*batch_shape, self.num_heads, self.simplex_dim)
                .clamp(self.min_log_sigma, self.max_log_sigma)
            )
            work_dtype = torch.float64 if mu.dtype == torch.float64 else torch.float32
            return mu.to(work_dtype), log_sigma.to(work_dtype)

    def forward(self, keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage 1 forward: return `(mu, log_sigma)` each of shape `(..., H, k)`."""
        batch_shape = keys.shape[:-1]
        with _disable_autocast(keys.device):
            k_norm = F.normalize(keys.to(self.mu_proj.weight.dtype), dim=-1, eps=1e-8)
            return self._forward_from_norm(k_norm, batch_shape)

    def _sample_stage1_internal(
        self,
        keys: torch.Tensor,
        *,
        num_paths: int | None = None,
        stochastic: bool | None = None,
        _k_norm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stage 1 returning `(p_coarse, path_weights, log_sigma)` in strict FP32/FP64."""
        p_count = self.num_paths_per_head if num_paths is None else int(num_paths)
        if p_count < 1:
            raise ValueError(f"num_paths must be >= 1, got {p_count}")
        use_stochastic = self.training if stochastic is None else bool(stochastic)

        batch_shape = keys.shape[:-1]
        with _disable_autocast(keys.device):
            k_norm = (
                _k_norm.to(self.mu_proj.weight.dtype)
                if _k_norm is not None
                else F.normalize(keys.to(self.mu_proj.weight.dtype), dim=-1, eps=1e-8)
            )
            mu, log_sigma = self._forward_from_norm(k_norm, batch_shape)
            sigma = torch.exp(log_sigma)  # (..., H, k)

            if p_count == 1:
                mean_path = F.softmax(mu, dim=-1)  # (..., H, k)
                paths = mean_path.unsqueeze(-2)
                weights = torch.ones((*batch_shape, self.num_heads, 1), dtype=mu.dtype, device=mu.device)
                return paths, weights, log_sigma

            if use_stochastic:
                mean_path = F.softmax(mu, dim=-1)  # (..., H, k)
                eps = torch.randn(
                    (*batch_shape, self.num_heads, p_count - 1, self.simplex_dim),
                    device=mu.device,
                    dtype=mu.dtype,
                )
                noisy_logits = mu.unsqueeze(-2) + sigma.unsqueeze(-2) * eps
                noisy_paths = F.softmax(noisy_logits, dim=-1)
                paths = torch.cat([mean_path.unsqueeze(-2), noisy_paths], dim=-2)
            else:
                # Vectorized deterministic quasi-MC sigma points in a single broadcast op.
                signed_dirs = self._get_signed_sigma_dirs(p_count, 0, mu.device, mu.dtype)
                view_d = (1,) * len(batch_shape) + (self.num_heads, p_count, self.simplex_dim)
                logits_all = mu.unsqueeze(-2) + sigma.unsqueeze(-2) * signed_dirs.view(view_d)
                paths = F.softmax(logits_all, dim=-1)  # (..., H, P, k)

            if p_count <= self.path_weight_logits.shape[-1]:
                w_logits = self.path_weight_logits[:, :p_count]
                w_base = F.softmax(w_logits, dim=-1).to(device=mu.device, dtype=mu.dtype)
            else:
                w_base = torch.full(
                    (self.num_heads, p_count), 1.0 / p_count, device=mu.device, dtype=mu.dtype
                )
            view_shape = (1,) * len(batch_shape) + (self.num_heads, p_count)
            weights = w_base.view(view_shape).expand(*batch_shape, self.num_heads, p_count)
            return paths, weights, log_sigma

    def sample_stage1(
        self,
        keys: torch.Tensor,
        *,
        num_paths: int | None = None,
        stochastic: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage 1 (Coarse `d <= 4`): sample `(p_coarse, path_weights)` on Delta^{k-1}."""
        paths, weights, _ = self._sample_stage1_internal(
            keys, num_paths=num_paths, stochastic=stochastic
        )
        return paths, weights

    def sample_paths(
        self,
        keys: torch.Tensor,
        *,
        num_paths: int | None = None,
        stochastic: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Alias for Stage 1 coarse path sampling `(paths, path_weights)`."""
        return self.sample_stage1(keys, num_paths=num_paths, stochastic=stochastic)

    def _refine_stage(
        self,
        keys: torch.Tensor,
        parent_anchor: torch.Tensor,
        path_cond: torch.Tensor,
        *,
        key_proj: nn.Linear,
        path_proj: nn.Linear,
        delta_mu_proj: nn.Linear,
        log_sigma_proj: nn.Linear,
        refine_scale: float,
        dir_offset: int,
        stochastic: bool | None = None,
        _k_norm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Bounded memory-independent logit refinement nested cleanly around `parent_anchor`."""
        use_stochastic = self.training if stochastic is None else bool(stochastic)
        batch_shape = keys.shape[:-1]
        p_count = parent_anchor.shape[-2]
        with _disable_autocast(keys.device):
            k_norm = (
                _k_norm.to(key_proj.weight.dtype)
                if _k_norm is not None
                else F.normalize(keys.to(key_proj.weight.dtype), dim=-1, eps=1e-8)
            )

            h_k = key_proj(k_norm).view(*batch_shape, self.num_heads, 1, self._stage_h_dim)
            h_p = path_proj(path_cond.to(key_proj.weight.dtype))  # (..., H, P, stage_h_dim)
            hid = F.silu(h_k + h_p)

            work_dtype = (
                torch.float64 if parent_anchor.dtype == torch.float64 else torch.float32
            )
            delta_mu = float(refine_scale) * torch.tanh(delta_mu_proj(hid).to(work_dtype))
            log_sigma = (
                log_sigma_proj(hid)
                .to(work_dtype)
                .clamp(self.min_log_sigma, self.max_log_sigma - 1.0)
            )
            sigma = torch.exp(log_sigma) * float(refine_scale)

            base_logits = torch.log(parent_anchor.to(work_dtype).clamp_min(1e-7))
            mu_ref = base_logits + delta_mu  # (..., H, P, k)

            if p_count == 1:
                return F.softmax(mu_ref, dim=-1)

            if use_stochastic:
                eps = torch.randn_like(mu_ref)
                # Keep path 0 noise-free for training stability; perturb paths 1..P-1.
                noise_mask = self._get_noise_mask(p_count, mu_ref.device, mu_ref.dtype)
                view_m = (1,) * (mu_ref.ndim - 2) + (p_count, 1)
                logits_out = mu_ref + sigma * eps * noise_mask.view(view_m)
                return F.softmax(logits_out, dim=-1)

            # Vectorized deterministic quasi-MC refinement: path 0 has zero shift; paths 1..P-1
            # apply bounded orthogonal sigma shifts shifted by `dir_offset`.
            signed_dirs = self._get_signed_sigma_dirs(
                p_count, dir_offset, mu_ref.device, mu_ref.dtype
            )
            view_d = (1,) * len(batch_shape) + (self.num_heads, p_count, self.simplex_dim)
            logits_all = mu_ref + sigma * signed_dirs.view(view_d)
            return F.softmax(logits_all, dim=-1)

    def sample_stage2(
        self,
        keys: torch.Tensor,
        p_coarse: torch.Tensor,
        *,
        stochastic: bool | None = None,
        _k_norm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Stage 2 (Mid `4 < d <= 16`): bounded refinement conditioned on `(h, p_coarse)`."""
        return self._refine_stage(
            keys,
            p_coarse,
            p_coarse,
            key_proj=self.stage2_key_proj,
            path_proj=self.stage2_path_proj,
            delta_mu_proj=self.stage2_delta_mu,
            log_sigma_proj=self.stage2_log_sigma,
            refine_scale=self.stage2_refine_scale,
            dir_offset=1,
            stochastic=stochastic,
            _k_norm=_k_norm,
        )

    def sample_stage3(
        self,
        keys: torch.Tensor,
        p_coarse: torch.Tensor,
        p_mid: torch.Tensor,
        *,
        stochastic: bool | None = None,
        _k_norm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Stage 3 (Deep `d > 16`): bounded refinement conditioned on `(h, p_coarse, p_mid)`."""
        cond = torch.cat([p_coarse, p_mid], dim=-1)
        return self._refine_stage(
            keys,
            p_mid,
            cond,
            key_proj=self.stage3_key_proj,
            path_proj=self.stage3_path_proj,
            delta_mu_proj=self.stage3_delta_mu,
            log_sigma_proj=self.stage3_log_sigma,
            refine_scale=self.stage3_refine_scale,
            dir_offset=2,
            stochastic=stochastic,
            _k_norm=_k_norm,
        )

    def sample_hierarchical_paths(
        self,
        keys: torch.Tensor,
        *,
        num_paths: int | None = None,
        stochastic: bool | None = None,
        max_stage: int = 3,
    ) -> HierarchicalPaths:
        """Sample up to `max_stage` (1, 2, or 3) block-recurrent hierarchical simplex paths."""
        k_norm = F.normalize(keys.to(self.mu_proj.weight.dtype), dim=-1, eps=1e-8)
        p_coarse, pw, log_sigma = self._sample_stage1_internal(
            keys, num_paths=num_paths, stochastic=stochastic, _k_norm=k_norm
        )
        p_mid = (
            self.sample_stage2(keys, p_coarse, stochastic=stochastic, _k_norm=k_norm)
            if max_stage >= 2
            else None
        )
        p_deep = (
            self.sample_stage3(keys, p_coarse, p_mid, stochastic=stochastic, _k_norm=k_norm)
            if (max_stage >= 3 and p_mid is not None)
            else None
        )
        return HierarchicalPaths(
            p_coarse=p_coarse,
            path_weights=pw,
            p_mid=p_mid,
            p_deep=p_deep,
            log_sigma=log_sigma,
        )

    @torch.no_grad()
    def init_from_keys(
        self,
        keys: torch.Tensor,
        *,
        num_iters: int = 15,
        temperature: float = 4.0,
        seed: int = 0,
    ) -> None:
        """Initialize per-head simplex anchors via spherical k-means++ on an existing key bank."""
        flat = keys.reshape(-1, self.key_dim).detach().to(torch.float32)
        if flat.shape[0] == 0:
            return
        nz = flat.norm(dim=-1) > 1e-6
        if bool(nz.any().item()):
            flat = flat[nz]
        else:
            return
        flat = F.normalize(flat, dim=-1, eps=1e-8)
        n_keys = flat.shape[0]
        device = self.mu_proj.weight.device
        dtype = self.mu_proj.weight.dtype

        # Run spherical k-means++ on flat's device for speed (subsample if huge).
        max_fit = 16384
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        if n_keys > max_fit:
            perm = torch.randperm(n_keys, generator=gen)[:max_fit]
            sample = flat[perm.to(flat.device)]
        else:
            sample = flat
        n_s = sample.shape[0]

        anchors = torch.zeros(
            (self.num_heads, self.simplex_dim, self.key_dim),
            device=sample.device,
            dtype=torch.float32,
        )
        biases = torch.zeros(
            (self.num_heads, self.simplex_dim), device=sample.device, dtype=torch.float32
        )

        for h in range(self.num_heads):
            h_gen = torch.Generator(device="cpu")
            h_gen.manual_seed(int(seed) + 1009 * (h + 1))

            # Spherical k-means++ seeding (farthest-point / D^2 cosine distance).
            first_idx = int(torch.randint(0, n_s, (1,), generator=h_gen).item())
            chosen = [sample[first_idx]]
            min_dist = (1.0 - (sample @ chosen[0])).clamp_min(0.0)

            for c_idx in range(1, self.simplex_dim):
                if c_idx < n_s:
                    probs = min_dist.pow(2)
                    total = float(probs.sum().item())
                    if total > 1e-12:
                        probs_cpu = (probs / total).cpu()
                        nxt = int(torch.multinomial(probs_cpu, 1, generator=h_gen).item())
                    else:
                        nxt = int(torch.randint(0, n_s, (1,), generator=h_gen).item())
                    cand = sample[nxt]
                else:
                    # Fewer keys than simplex_dim: pad with orthogonal random unit vector.
                    cand = torch.randn(self.key_dim, generator=h_gen, dtype=torch.float32).to(
                        sample.device
                    )
                    for prev in chosen:
                        cand = cand - (cand @ prev) * prev
                    cand = F.normalize(cand, dim=0, eps=1e-8)
                chosen.append(cand)
                dist_new = (1.0 - (sample @ cand)).clamp_min(0.0)
                min_dist = torch.minimum(min_dist, dist_new)

            centroids = torch.stack(chosen, dim=0)  # (k, key_dim)

            # Spherical Lloyd iterations.
            if n_s >= self.simplex_dim:
                for _ in range(max(1, num_iters)):
                    sims = sample @ centroids.transpose(0, 1)  # (n_s, k)
                    assign = sims.argmax(dim=-1)
                    new_centroids = centroids.clone()
                    for j in range(self.simplex_dim):
                        mask = assign == j
                        if mask.any():
                            mean_v = sample[mask].mean(dim=0)
                            if mean_v.norm() > 1e-6:
                                new_centroids[j] = F.normalize(mean_v, dim=0, eps=1e-8)
                    centroids = new_centroids

            # Center logits per anchor so average simplex distribution is balanced across corners.
            logits = float(temperature) * (sample @ centroids.transpose(0, 1))
            mean_logits = logits.mean(dim=0)
            anchors[h] = float(temperature) * centroids
            biases[h] = -(mean_logits - mean_logits.mean())

        self.mu_proj.weight.copy_(
            anchors.reshape(self.num_heads * self.simplex_dim, self.key_dim).to(
                device=device, dtype=dtype
            )
        )
        self.mu_proj.bias.copy_(
            biases.reshape(self.num_heads * self.simplex_dim).to(device=device, dtype=dtype)
        )

    def load_balance_loss(
        self,
        paths: torch.Tensor,
        log_sigma: torch.Tensor | None = None,
        *,
        target_log_sigma: float = -1.5,
        sigma_reg_weight: float = 0.05,
        anti_collapse_weight: float = 0.20,
    ) -> torch.Tensor:
        """MoE-style per-head simplex balance + per-key anti-collapse + log_sigma spread regularization."""
        # Accept (..., H, P, k) or (..., H, k).
        if paths.ndim >= 3 and paths.shape[-2] != self.num_heads:
            # (..., H, P, k): average over leading dims and path dim.
            reduce_dims = tuple(range(paths.ndim - 3)) + (paths.ndim - 2,)
            mean_p = paths.mean(dim=reduce_dims)  # (H, k)
        else:
            reduce_dims = tuple(range(paths.ndim - 2))
            mean_p = paths.mean(dim=reduce_dims) if reduce_dims else paths  # (H, k)
        uniform = 1.0 / float(self.simplex_dim)
        balance = (mean_p - uniform).pow(2).sum(dim=-1).sum()
        # Anti-collapse barrier: maximized when every key collapses toward uniform [1/k, ..., 1/k]
        # (c_norm = 0 -> penalty = anti_collapse_weight = 0.20 > 0.15), vanishes cleanly across
        # >90% of the simplex interior (c_norm >= 0.05) without pushing interior points to corners.
        if anti_collapse_weight > 0.0:
            p_sq_sum = paths.pow(2).sum(dim=-1)
            c_norm = ((p_sq_sum - uniform) / max(1.0 - uniform, 1e-6)).clamp(0.0, 1.0)
            collapse_gap = F.relu(1.0 - c_norm / 0.05)
            anti_collapse = float(anti_collapse_weight) * collapse_gap.pow(2).mean()
            balance = balance + anti_collapse
        if log_sigma is not None and sigma_reg_weight > 0.0:
            spread_reg = (log_sigma - float(target_log_sigma)).pow(2).mean()
            return balance + float(sigma_reg_weight) * spread_reg
        return balance


# ---------------------------------------------------------------------------
# 5. Matrix-Free fp32 Jacobi-PCG Solver & Exact O(1)-Memory Implicit Backward
# ---------------------------------------------------------------------------


def sparse_matvec_W(
    indices: torch.Tensor,
    weights: torch.Tensor,
    M: torch.Tensor,
) -> torch.Tensor:
    """Compute `(W M)_j = sum_s weights[j, s] * M[indices[j, s]]` with bounded peak memory."""
    n_rows, n_cols = indices.shape
    m_dim = M.shape[-1]
    if n_rows == 0:
        return torch.zeros((0, m_dim), device=M.device, dtype=M.dtype)
    max_elems = 64_000_000
    if n_rows * n_cols * m_dim <= max_elems or torch.compiler.is_compiling():
        flat_idx = indices.reshape(-1)
        gathered = M.index_select(0, flat_idx).view(n_rows, n_cols, m_dim)
        return (gathered * weights.to(M.dtype).unsqueeze(-1)).sum(dim=1)
    row_chunk = max(128, max_elems // max(1, n_cols * m_dim))
    w_cast = weights.to(M.dtype)
    if _is_tpu_or_xla(M.device):
        parts: list[torch.Tensor] = []
        for s in range(0, n_rows, row_chunk):
            e = min(n_rows, s + row_chunk)
            idx_c = indices[s:e]
            g = M.index_select(0, idx_c.reshape(-1)).view(e - s, n_cols, m_dim)
            parts.append((g * w_cast[s:e].unsqueeze(-1)).sum(dim=1))
        return torch.cat(parts, dim=0)
    out = torch.empty((n_rows, m_dim), device=M.device, dtype=M.dtype)
    for s in range(0, n_rows, row_chunk):
        e = min(n_rows, s + row_chunk)
        idx_c = indices[s:e]
        g = M.index_select(0, idx_c.reshape(-1)).view(e - s, n_cols, m_dim)
        out[s:e] = (g * w_cast[s:e].unsqueeze(-1)).sum(dim=1)
    return out


def _reduce_by_spans(
    weighted: torch.Tensor,
    spans: list[tuple[int, int]],
) -> torch.Tensor:
    """Reduce `(rc, s_total, m_dim)` weighted gathers into `(rc, len(spans), m_dim)`."""
    rc, s_total, m_dim = weighted.shape
    n_spans = len(spans)
    if n_spans == 0:
        return weighted.new_empty((rc, 0, m_dim))
    if n_spans == 1 and spans[0] == (0, s_total):
        return weighted.sum(dim=1, keepdim=True)
    contiguous = (
        spans[0][0] == 0
        and spans[-1][1] == s_total
        and all(spans[i][1] == spans[i + 1][0] for i in range(n_spans - 1))
    )
    if contiguous:
        widths = [s1 - s0 for s0, s1 in spans]
        if all(w == widths[0] for w in widths):
            return weighted.view(rc, n_spans, widths[0], m_dim).sum(dim=2)
        if n_spans >= 2 and all(w == widths[1] for w in widths[1:]):
            s_split = spans[0][1]
            d0 = weighted[:, :s_split, :].sum(dim=1, keepdim=True)
            d_rest = weighted[:, s_split:, :].view(rc, n_spans - 1, widths[1], m_dim).sum(dim=2)
            return torch.cat([d0, d_rest], dim=1)
    return torch.stack([weighted[:, s0:s1, :].sum(dim=1) for s0, s1 in spans], dim=1)


def _sparse_matvec_W_by_spans(
    indices: torch.Tensor,
    weights: torch.Tensor,
    M: torch.Tensor,
    spans: list[tuple[int, int]],
) -> torch.Tensor:
    """Vectorized per-span `(W_d M)_j = sum_{s in span_d} weights[j, s] * M[indices[j, s]]`.

    Performs ONE packed `index_select` + weighted sum across all spans (e.g. all dyadic depths)
    with bounded peak memory and static-shape XLA/TPU compatibility (no `torch.unique` or
    `dynamic_update_slice`). Returns shape `(n_rows, len(spans), m_dim)`.
    """
    n_rows, s_total = indices.shape
    m_dim = M.shape[-1]
    n_spans = len(spans)
    if n_rows == 0 or n_spans == 0:
        return torch.zeros((n_rows, n_spans, m_dim), device=M.device, dtype=M.dtype)
    max_elems = (
        2_000_000 if (M.device.type == "cpu" and not _is_tpu_or_xla(M.device)) else 64_000_000
    )
    w_cast = weights.to(M.dtype)
    if n_rows * s_total * m_dim <= max_elems or torch.compiler.is_compiling():
        gathered = M.index_select(0, indices.reshape(-1)).view(n_rows, s_total, m_dim)
        return _reduce_by_spans(gathered * w_cast.unsqueeze(-1), spans)
    row_chunk = max(128, max_elems // max(1, s_total * m_dim))
    if _is_tpu_or_xla(M.device) or (
        torch.is_grad_enabled() and (M.requires_grad or weights.requires_grad)
    ):
        parts: list[torch.Tensor] = []
        for s in range(0, n_rows, row_chunk):
            e = min(n_rows, s + row_chunk)
            g = M.index_select(0, indices[s:e].reshape(-1)).view(e - s, s_total, m_dim)
            parts.append(_reduce_by_spans(g * w_cast[s:e].unsqueeze(-1), spans))
        return torch.cat(parts, dim=0)
    out = torch.empty((n_rows, n_spans, m_dim), device=M.device, dtype=M.dtype)
    for s in range(0, n_rows, row_chunk):
        e = min(n_rows, s + row_chunk)
        g = M.index_select(0, indices[s:e].reshape(-1)).view(e - s, s_total, m_dim)
        out[s:e] = _reduce_by_spans(g * w_cast[s:e].unsqueeze(-1), spans)
    return out


def sparse_matvec_WT(
    indices: torch.Tensor,
    weights: torch.Tensor,
    Y: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Compute `(W^T Y)_x = sum_{j,s: idx[j,s]=x} weights[j, s] * Y[j]` via bounded `index_add_`."""
    n_rows, n_cols = indices.shape
    m_dim = Y.shape[-1]
    out = torch.zeros((num_nodes, m_dim), device=Y.device, dtype=Y.dtype)
    if n_rows == 0 or num_nodes == 0:
        return out
    max_elems = 64_000_000
    w_cast = weights.to(Y.dtype)
    if n_rows * n_cols * m_dim <= max_elems or torch.compiler.is_compiling():
        contrib = (Y.unsqueeze(1) * w_cast.unsqueeze(-1)).reshape(n_rows * n_cols, m_dim)
        out.index_add_(0, indices.reshape(-1), contrib)
        return out
    row_chunk = max(128, max_elems // max(1, n_cols * m_dim))
    for s in range(0, n_rows, row_chunk):
        e = min(n_rows, s + row_chunk)
        contrib = (Y[s:e].unsqueeze(1) * w_cast[s:e].unsqueeze(-1)).reshape((e - s) * n_cols, m_dim)
        out.index_add_(0, indices[s:e].reshape(-1), contrib)
    return out


def _compute_jacobi_preconditioner(
    indices: torch.Tensor,
    weights: torch.Tensor,
    alphas: torch.Tensor,
    omegas: torch.Tensor,
    num_nodes: int,
    work_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute inverse diagonal preconditioner `1 / (diag(W^T Omega W) + alpha)`."""
    diag = alphas.to(work_dtype).clone()
    if indices.shape[0] > 0 and num_nodes > 0:
        w2 = weights.to(work_dtype).pow(2) * omegas.to(work_dtype).unsqueeze(-1)
        diag.index_add_(0, indices.reshape(-1), w2.reshape(-1))
    return 1.0 / diag.clamp_min(1e-12)


def _build_cuda_csr_pair(
    indices: torch.Tensor,
    weights: torch.Tensor,
    omegas: torch.Tensor,
    num_nodes: int,
    *,
    spmm_dtype: torch.dtype = torch.bfloat16,
    target_row_map: torch.Tensor | None = None,
    num_targets: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Build `(W_csr, (W^T Omega)_csr, optional (W^T Omega)_shared_v_csr)` once for mixed-precision cuSPARSE SpMM.

    Running the bandwidth-bound SpMM in `bf16` while keeping Krylov vectors `(x, r, z, p_dir)` and
    dot products in strict `fp32` is 2.85x faster than `fp32` cuSPARSE (65x faster than Python
    chunked gather) and cuts solver VRAM in half. When `target_row_map` is supplied, also returns a
    zero-copy CSR mapping directly from unexpanded shared targets `(num_targets, m)` to
    `(num_nodes, m)` so targets are never replicated across `H` heads in VRAM.
    """
    n_rows, n_cols = indices.shape
    dev = indices.device
    crow = torch.arange(0, (n_rows + 1) * n_cols, n_cols, device=dev, dtype=torch.int32)
    col = indices.reshape(-1).to(torch.int32)
    val = weights.reshape(-1).to(spmm_dtype).contiguous()

    order = torch.argsort(col, stable=True)
    col_sorted = col.index_select(0, order)
    row_sorted_l = order // n_cols
    row_sorted = row_sorted_l.to(torch.int32)
    w_om = (weights * omegas.unsqueeze(-1)).reshape(-1)
    val_t_sorted = w_om.index_select(0, order).to(spmm_dtype).contiguous()
    counts = torch.bincount(col_sorted, minlength=num_nodes).to(torch.int32)
    crow_t = torch.zeros(num_nodes + 1, device=dev, dtype=torch.int32)
    crow_t[1:] = torch.cumsum(counts, dim=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        w_csr = torch.sparse_csr_tensor(crow, col, val, size=(n_rows, num_nodes), device=dev)
        wt_om_csr = torch.sparse_csr_tensor(
            crow_t, row_sorted, val_t_sorted, size=(num_nodes, n_rows), device=dev
        )
        wt_om_v_csr: torch.Tensor | None = None
        if target_row_map is not None and num_targets is not None:
            t_col_sorted = target_row_map.index_select(0, row_sorted_l).to(torch.int32)
            wt_om_v_csr = torch.sparse_csr_tensor(
                crow_t, t_col_sorted, val_t_sorted, size=(num_nodes, int(num_targets)), device=dev
            )
    return w_csr, wt_om_csr, wt_om_v_csr


def _is_tpu_or_xla(device: torch.device) -> bool:
    return device.type in ("xla", "tpu")


def _disable_autocast(device: torch.device) -> Any:
    """Disable ambient AMP autocast so Gram matrices, Cholesky, and PCG stay strictly FP32/FP64."""
    dt = device.type
    if dt in ("cuda", "cpu", "tpu", "xla", "mps", "hpu", "xpu"):
        return torch.amp.autocast(device_type=dt, enabled=False)
    return nullcontext()


def _unique_1d_safe(
    x: torch.Tensor, *, sorted: bool = True, return_inverse: bool = False
) -> Any:
    """`torch.unique` wrapper safe on TorchTPU (`PrivateUse1` / `tpu`) and XLA devices."""
    if _is_tpu_or_xla(x.device):
        res = torch.unique(x.detach().cpu(), sorted=sorted, return_inverse=return_inverse)
        if isinstance(res, tuple):
            return tuple(t.to(x.device) for t in res)
        return res.to(x.device)
    return torch.unique(x, sorted=sorted, return_inverse=return_inverse)


def _cholesky_enabled(use_cholesky: bool = True, device: torch.device | None = None) -> bool:
    """Return True when exact direct Cholesky / Dual Woodbury should be used on dense blocks."""
    if not use_cholesky:
        return False
    if device is not None and _is_tpu_or_xla(device):
        return False
    return os.environ.get("LATTICE_FORCE_PCG", "").strip().lower() not in ("1", "true", "yes")


def _select_dense_regime(
    blk_nodes: int,
    n_sup: int,
    *,
    use_cholesky: bool = True,
    device: torch.device | None = None,
) -> str:
    """Choose dense-block solver regime: `'cholesky_dual'`, `'cholesky_primal'`, or `'pcg'`.

    TorchTPU (`PrivateUse1` / `tpu`) does not implement `aten::linalg_cholesky_ex.L`, so TPU
    devices automatically stay on strict-FP32 Gram `'pcg'` (preserving SPD exactness, shared
    `W_head`, and zero-sync MXU `bmm` PCG without invoking unsupported LAPACK ops).
    """
    if _cholesky_enabled(use_cholesky, device=device):
        if n_sup <= 256 and n_sup < blk_nodes:
            return "cholesky_dual"
        if blk_nodes <= 1024:
            return "cholesky_primal"
    return "pcg"


def _safe_cholesky(mat: torch.Tensor) -> torch.Tensor:
    """Compute lower-triangular Cholesky factor `L` with scale-aware jitter fallback."""
    if _is_tpu_or_xla(mat.device) or torch.compiler.is_compiling():
        return torch.linalg.cholesky(mat)
    try:
        return torch.linalg.cholesky(mat)
    except RuntimeError:
        n = int(mat.shape[-1])
        eye = torch.eye(n, device=mat.device, dtype=mat.dtype)
        diag_scale = (
            mat.diagonal(dim1=-2, dim2=-1)
            .abs()
            .amax(dim=-1, keepdim=True)
            .unsqueeze(-1)
            .clamp_min(1.0)
        )
        for eps in (1e-6, 1e-4, 1e-2):
            try:
                return torch.linalg.cholesky(mat + (eps * diag_scale) * eye)
            except RuntimeError:
                continue
        raise


def _dense_w_matmul(
    w_blk: torch.Tensor,
    x_blk: torch.Tensor,
    b_solve: int,
    nh: int,
    w_shared_across_b: bool,
) -> torch.Tensor:
    """Compute `W @ X` -> `(bh, n_sup, m)` using zero-copy broadcast when `w_blk` is shared across `b_solve`."""
    bh, blk_nodes, m_dim = x_blk.shape
    n_sup = int(w_blk.shape[1])
    if w_shared_across_b and b_solve > 1:
        return torch.matmul(
            w_blk.unsqueeze(0), x_blk.view(b_solve, nh, blk_nodes, m_dim)
        ).reshape(bh, n_sup, m_dim)
    return torch.bmm(w_blk, x_blk)


def _dense_wt_matmul(
    w_blk: torch.Tensor,
    y_blk: torch.Tensor,
    b_solve: int,
    nh: int,
    w_shared_across_b: bool,
) -> torch.Tensor:
    """Compute `W^T @ Y` -> `(bh, blk_nodes, m)` using zero-copy broadcast when `w_blk` is shared across `b_solve`."""
    bh, n_sup, m_dim = y_blk.shape
    blk_nodes = int(w_blk.shape[2])
    wt = w_blk.transpose(-1, -2)
    if w_shared_across_b and b_solve > 1:
        return torch.matmul(wt.unsqueeze(0), y_blk.view(b_solve, nh, n_sup, m_dim)).reshape(
            bh, blk_nodes, m_dim
        )
    return torch.bmm(wt, y_blk)


@dataclass
class DenseBlockSystem:
    """Prebuilt dense block-diagonal system supporting Primal Cholesky, Dual Woodbury, and FP32 PCG.

    - `mode == "cholesky_primal"`: `cholesky_L` is `(bh, blk_nodes, blk_nodes)` FP32/FP64 factor of
      `0.5 * (W^T Omega W + (W^T Omega W)^T) + diag(alphas)`.
    - `mode == "cholesky_dual"`: `cholesky_L_dual` is `(bh, n_sup, n_sup)` FP32/FP64 factor of
      `I + Omega^{1/2} W Lambda_alpha^{-1} W^T Omega^{1/2}`.
    - `mode == "pcg"`: `a_blk_f32` `(bh, blk_nodes, blk_nodes)` strictly FP32/FP64 Gram matrix + `diag_wt_om_w`.

    When `w_shared_across_b=True` (i.e. `b_sup == 1`), `w_blk` has compact shape `(n_h, n_sup, blk_nodes)`
    instead of `(b_solve * n_h, n_sup, blk_nodes)` (2x-4x less HBM!).
    """

    mode: str
    w_blk: torch.Tensor
    w_shared_across_b: bool
    num_blocks: int
    num_heads: int
    n_sup: int
    blk_nodes: int
    spmm_dtype: torch.dtype
    local_idx: torch.Tensor | None = None
    wt_om_dt: torch.Tensor | None = None
    a_blk_f32: torch.Tensor | None = None
    diag_wt_om_w: torch.Tensor | None = None
    cholesky_L: torch.Tensor | None = None
    cholesky_L_dual: torch.Tensor | None = None


def _can_use_tpu_dense_block(
    indices: torch.Tensor,
    num_nodes: int,
    num_blocks: int,
    work_dtype: torch.dtype,
    *,
    force: bool = False,
    num_heads: int = 1,
    w_shared_across_b: bool = False,
    use_cholesky: bool = True,
) -> bool:
    """True when block-diagonal dense MXU Cholesky/PCG is strictly smaller and faster than scatter/gather."""
    if not (force or _is_tpu_or_xla(indices.device)):
        return False
    if work_dtype not in (torch.float32, torch.float64):
        return False
    n_blk = int(num_blocks)
    n_rows = int(indices.shape[0])
    if n_blk < 1 or num_nodes <= 0 or n_rows <= 0:
        return False
    if num_nodes % n_blk != 0 or n_rows % n_blk != 0:
        return False
    blk_nodes = num_nodes // n_blk
    n_sup = n_rows // n_blk
    if blk_nodes > 2048:
        return False
    nh = max(1, int(num_heads))
    w_blks = nh if (w_shared_across_b and n_blk % nh == 0) else n_blk
    if w_blks * n_sup * blk_nodes > 64_000_000:
        return False
    regime = _select_dense_regime(
        blk_nodes, n_sup, use_cholesky=use_cholesky, device=indices.device
    )
    sys_elems = n_blk * n_sup * n_sup if regime == "cholesky_dual" else n_blk * blk_nodes * blk_nodes
    return sys_elems <= 32_000_000


def _build_dense_block_system(
    indices: torch.Tensor,
    weights: torch.Tensor,
    omegas: torch.Tensor,
    num_nodes: int,
    num_blocks: int,
    *,
    spmm_dtype: torch.dtype,
    num_heads: int = 1,
    w_shared_across_b: bool = False,
    compute_gram: bool = True,
    materialize_wt_om: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Build `(local_idx, w_blk_dt, wt_om_dt, a_blk_f32, diag_wt_om_w)` for dense-block solve.

    IMPORTANT: `a_blk_f32` is ALWAYS strictly FP32/FP64 and symmetrized (`0.5 * (A + A^T)`),
    NEVER cast to `bfloat16` (preventing indefinite Gram matrices and PCG divergence!).
    When `w_shared_across_b=True` (i.e. `b_sup == 1`), scatters ONCE into `(n_h, n_sup, blk_nodes)`.
    """
    n_blk = int(num_blocks)
    n_rows, n_cols = indices.shape
    n_sup = n_rows // n_blk
    blk_nodes = num_nodes // n_blk
    dev = indices.device
    work_dtype = torch.float64 if weights.dtype == torch.float64 else torch.float32
    nh = max(1, int(num_heads))
    shared = bool(w_shared_across_b and n_blk % nh == 0)
    b_solve = n_blk // nh if shared else 1

    with _disable_autocast(dev):
        if shared:
            local_idx = indices[: nh * n_sup].view(nh, n_sup, n_cols) % blk_nodes
            w_blk_f = torch.zeros((nh, n_sup, blk_nodes), device=dev, dtype=work_dtype)
            w_blk_f.scatter_add_(
                -1, local_idx, weights[: nh * n_sup].to(work_dtype).view(nh, n_sup, n_cols)
            )
        else:
            local_idx = indices.view(n_blk, n_sup, n_cols) % blk_nodes
            w_blk_f = torch.zeros((n_blk, n_sup, blk_nodes), device=dev, dtype=work_dtype)
            w_blk_f.scatter_add_(-1, local_idx, weights.to(work_dtype).view(n_blk, n_sup, n_cols))

        wt_om_dt: torch.Tensor | None = None
        a_blk_f: torch.Tensor | None = None
        diag_wt_om_w: torch.Tensor | None = None

        if compute_gram or materialize_wt_om:
            om_blk = omegas.to(work_dtype).view(n_blk, n_sup, 1)
            if shared and b_solve > 1:
                om_4d = om_blk.view(b_solve, nh, n_sup, 1)
                if compute_gram:
                    if b_solve * nh * n_sup * blk_nodes <= 32_000_000:
                        wt_om_4d = (w_blk_f.unsqueeze(0) * om_4d).transpose(-1, -2)
                        a_blk_f = torch.matmul(wt_om_4d, w_blk_f.unsqueeze(0)).reshape(
                            n_blk, blk_nodes, blk_nodes
                        )
                        if materialize_wt_om:
                            wt_om_dt = wt_om_4d.reshape(n_blk, blk_nodes, n_sup).to(spmm_dtype)
                        del wt_om_4d
                    else:
                        a_parts: list[torch.Tensor] = []
                        wt_parts: list[torch.Tensor] = []
                        for b_i in range(b_solve):
                            wt_om_i = (w_blk_f * om_4d[b_i]).transpose(-1, -2)
                            a_parts.append(torch.bmm(wt_om_i, w_blk_f))
                            if materialize_wt_om:
                                wt_parts.append(wt_om_i.to(spmm_dtype))
                            del wt_om_i
                        a_blk_f = torch.cat(a_parts, dim=0)
                        if materialize_wt_om:
                            wt_om_dt = torch.cat(wt_parts, dim=0)
                elif materialize_wt_om:
                    wt_om_dt = (
                        (w_blk_f.unsqueeze(0) * om_4d)
                        .transpose(-1, -2)
                        .reshape(n_blk, blk_nodes, n_sup)
                        .to(spmm_dtype)
                    )
            else:
                wt_om_f = (w_blk_f * om_blk).transpose(-1, -2)
                if compute_gram:
                    a_blk_f = torch.bmm(wt_om_f, w_blk_f)
                if materialize_wt_om:
                    wt_om_dt = wt_om_f.to(spmm_dtype)
                del wt_om_f
            del om_blk

            if a_blk_f is not None:
                a_blk_f = (0.5 * (a_blk_f + a_blk_f.transpose(-1, -2))).to(work_dtype)
                diag_wt_om_w = a_blk_f.diagonal(dim1=-2, dim2=-1).reshape(num_nodes).clone()

        w_blk_dt = w_blk_f if w_blk_f.dtype == spmm_dtype else w_blk_f.to(spmm_dtype)
    return local_idx, w_blk_dt, wt_om_dt, a_blk_f, diag_wt_om_w


def build_dense_block_system(
    indices: torch.Tensor,
    weights: torch.Tensor,
    omegas: torch.Tensor,
    alphas: torch.Tensor,
    num_nodes: int,
    num_blocks: int,
    *,
    num_heads: int = 1,
    spmm_dtype: torch.dtype | None = None,
    w_shared_across_b: bool = False,
    use_cholesky: bool = True,
    materialize_wt_om: bool = False,
) -> DenseBlockSystem:
    """Build a `DenseBlockSystem` selecting Primal Cholesky, Dual Woodbury Cholesky, or FP32 PCG.

    - Regime A (`cholesky_primal`): `blk_nodes <= 1024` (and not Regime B) -> exact FP32/FP64
      Cholesky factor `L` of `0.5*(W^T Omega W + (W^T Omega W)^T) + diag(alphas)`.
    - Regime B (`cholesky_dual`): `n_sup <= 256` and `n_sup < blk_nodes` -> exact FP32/FP64
      Dual Woodbury factor `L_dual` of `I + Omega^{1/2} W Lambda_alpha^{-1} W^T Omega^{1/2}`
      (skips forming the `blk_nodes x blk_nodes` Gram matrix altogether!).
    - Regime C (`pcg`): `blk_nodes > 1024` or Cholesky disabled -> strict FP32 Gram matrix.
    """
    n_blk = int(num_blocks)
    n_rows = int(indices.shape[0])
    n_sup = n_rows // n_blk
    blk_nodes = num_nodes // n_blk
    nh = max(1, int(num_heads))
    shared = bool(w_shared_across_b and n_blk % nh == 0)
    b_solve = n_blk // nh if shared else 1
    work_dtype = (
        torch.float64
        if (weights.dtype == torch.float64 or alphas.dtype == torch.float64)
        else torch.float32
    )
    eff_spmm_dt = work_dtype if spmm_dtype is None else spmm_dtype
    mode = _select_dense_regime(blk_nodes, n_sup, use_cholesky=use_cholesky, device=weights.device)

    if mode == "cholesky_dual":
        with _disable_autocast(weights.device):
            local_idx, w_blk_dt, wt_om_dt, _, _ = _build_dense_block_system(
                indices,
                weights.to(work_dtype),
                omegas.to(work_dtype),
                num_nodes,
                n_blk,
                spmm_dtype=eff_spmm_dt,
                num_heads=nh,
                w_shared_across_b=shared,
                compute_gram=False,
                materialize_wt_om=materialize_wt_om,
            )
            w_f = w_blk_dt.to(work_dtype)
            inv_alpha = 1.0 / alphas.to(work_dtype).view(n_blk, 1, blk_nodes).clamp_min(1e-12)
            sqrt_om = omegas.to(work_dtype).view(n_blk, n_sup, 1).clamp_min(0.0).sqrt()
            if shared and b_solve > 1:
                w_exp = w_f.unsqueeze(0).expand(b_solve, nh, n_sup, blk_nodes).reshape(
                    n_blk, n_sup, blk_nodes
                )
            else:
                w_exp = w_f
            s_mat = w_exp * sqrt_om  # (n_blk, n_sup, blk_nodes)
            s_scaled = s_mat * inv_alpha
            g_dual = torch.bmm(s_scaled, s_mat.transpose(-1, -2))  # (n_blk, n_sup, n_sup)
            del s_mat, s_scaled
            g_dual = (0.5 * (g_dual + g_dual.transpose(-1, -2))).to(work_dtype)
            g_dual.diagonal(dim1=-2, dim2=-1).add_(1.0)
            l_dual = _safe_cholesky(g_dual)
            del g_dual
        return DenseBlockSystem(
            mode="cholesky_dual",
            w_blk=w_blk_dt,
            w_shared_across_b=shared,
            num_blocks=n_blk,
            num_heads=nh,
            n_sup=n_sup,
            blk_nodes=blk_nodes,
            spmm_dtype=eff_spmm_dt,
            local_idx=local_idx,
            wt_om_dt=wt_om_dt,
            cholesky_L_dual=l_dual,
        )

    local_idx, w_blk_dt, wt_om_dt, a_blk_f, diag_wt_om_w = _build_dense_block_system(
        indices,
        weights.to(work_dtype),
        omegas.to(work_dtype),
        num_nodes,
        n_blk,
        spmm_dtype=eff_spmm_dt,
        num_heads=nh,
        w_shared_across_b=shared,
        compute_gram=True,
        materialize_wt_om=materialize_wt_om,
    )
    assert a_blk_f is not None

    if mode == "cholesky_primal":
        with _disable_autocast(weights.device):
            a_reg = a_blk_f.clone()
            a_reg.diagonal(dim1=-2, dim2=-1).add_(
                alphas.to(work_dtype).clamp_min(1e-12).view(n_blk, blk_nodes)
            )
            l_primal = _safe_cholesky(a_reg)
            del a_reg
        return DenseBlockSystem(
            mode="cholesky_primal",
            w_blk=w_blk_dt,
            w_shared_across_b=shared,
            num_blocks=n_blk,
            num_heads=nh,
            n_sup=n_sup,
            blk_nodes=blk_nodes,
            spmm_dtype=eff_spmm_dt,
            local_idx=local_idx,
            wt_om_dt=wt_om_dt,
            a_blk_f32=a_blk_f,
            diag_wt_om_w=diag_wt_om_w,
            cholesky_L=l_primal,
        )

    return DenseBlockSystem(
        mode="pcg",
        w_blk=w_blk_dt,
        w_shared_across_b=shared,
        num_blocks=n_blk,
        num_heads=nh,
        n_sup=n_sup,
        blk_nodes=blk_nodes,
        spmm_dtype=eff_spmm_dt,
        local_idx=local_idx,
        wt_om_dt=wt_om_dt,
        a_blk_f32=a_blk_f,
        diag_wt_om_w=diag_wt_om_w,
    )


def solve_dense_block_rhs(
    sys: DenseBlockSystem,
    rhs: torch.Tensor,
    alphas: torch.Tensor,
    omegas: torch.Tensor,
    *,
    steps: int = 10,
    tol: float = 1e-5,
    x0: torch.Tensor | None = None,
    use_preconditioner: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Solve `(W^T Omega W + Lambda_alpha) X = rhs` using a prebuilt `DenseBlockSystem`."""
    n_blk = sys.num_blocks
    blk_nodes = sys.blk_nodes
    num_nodes = n_blk * blk_nodes
    m_dim = int(rhs.shape[-1])
    b_solve = max(1, n_blk // max(1, sys.num_heads))
    work_dtype = torch.float64 if (rhs.dtype == torch.float64 or sys.w_blk.dtype == torch.float64) else torch.float32
    b_w = rhs.to(work_dtype)

    if sys.mode == "cholesky_primal" and sys.cholesky_L is not None:
        with _disable_autocast(rhs.device):
            l_chol = sys.cholesky_L.to(work_dtype)
            sol = torch.cholesky_solve(b_w.view(n_blk, blk_nodes, m_dim), l_chol).reshape(
                num_nodes, m_dim
            )
        return sol, {"steps": 1.0, "rel_residual": 0.0}

    if sys.mode == "cholesky_dual" and sys.cholesky_L_dual is not None:
        with _disable_autocast(rhs.device):
            inv_alpha = (1.0 / alphas.to(work_dtype).view(n_blk, blk_nodes, 1).clamp_min(1e-12))
            sqrt_om = omegas.to(work_dtype).view(n_blk, sys.n_sup, 1).clamp_min(0.0).sqrt()
            z0 = inv_alpha * b_w.view(n_blk, blk_nodes, m_dim)  # (n_blk, blk_nodes, m)
            w_dt = sys.w_blk.dtype
            wz0 = _dense_w_matmul(
                sys.w_blk, z0.to(w_dt), b_solve, sys.num_heads, sys.w_shared_across_b
            ).to(work_dtype)
            c_rhs = sqrt_om * wz0  # (n_blk, n_sup, m)
            y_dual = torch.cholesky_solve(c_rhs, sys.cholesky_L_dual.to(work_dtype))
            wt_sy = _dense_wt_matmul(
                sys.w_blk, (sqrt_om * y_dual).to(w_dt), b_solve, sys.num_heads, sys.w_shared_across_b
            ).to(work_dtype)
            sol = (z0 - inv_alpha * wt_sy).reshape(num_nodes, m_dim)
        return sol, {"steps": 1.0, "rel_residual": 0.0}

    assert sys.a_blk_f32 is not None and sys.diag_wt_om_w is not None
    dummy_idx = torch.empty((0, 0), device=rhs.device, dtype=torch.long)
    dummy_w = torch.empty((0, 0), device=rhs.device, dtype=work_dtype)
    return solve_pcg_rhs(
        dummy_idx,
        dummy_w,
        b_w,
        alphas.to(work_dtype),
        omegas.to(work_dtype),
        num_nodes,
        steps=steps,
        tol=tol,
        x0=x0,
        use_preconditioner=use_preconditioner,
        num_blocks=n_blk,
        prebuilt_dense_a=(sys.a_blk_f32, sys.diag_wt_om_w, sys.a_blk_f32.dtype),
        use_cholesky=False,
    )


def solve_dense_block_values(
    sys: DenseBlockSystem,
    targets: torch.Tensor,
    alphas: torch.Tensor,
    omegas: torch.Tensor,
    *,
    steps: int = 10,
    tol: float = 1e-5,
    x0: torch.Tensor | None = None,
    use_preconditioner: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Solve `(W^T Omega W + Lambda_alpha) M* = W^T Omega V` using a prebuilt `DenseBlockSystem`."""
    n_blk = sys.num_blocks
    nh = max(1, sys.num_heads)
    b_solve = max(1, n_blk // nh)
    n_sup = sys.n_sup
    blk_nodes = sys.blk_nodes
    num_nodes = n_blk * blk_nodes
    m_dim = int(targets.shape[-1])
    work_dtype = (
        torch.float64
        if (targets.dtype == torch.float64 or sys.w_blk.dtype == torch.float64)
        else torch.float32
    )
    v_w = targets.to(work_dtype)
    if nh > 1:
        v_blk = (
            v_w.view(b_solve, 1, n_sup, m_dim)
            .expand(b_solve, nh, n_sup, m_dim)
            .reshape(n_blk, n_sup, m_dim)
        )
    else:
        v_blk = v_w.view(n_blk, n_sup, m_dim)

    if sys.mode == "cholesky_dual" and sys.cholesky_L_dual is not None:
        with _disable_autocast(targets.device):
            # Exact push-through identity: (S^T S + Lambda_a)^{-1} S^T U = Lambda_a^{-1} S^T G^{-1} U
            sqrt_om = omegas.to(work_dtype).view(n_blk, n_sup, 1).clamp_min(0.0).sqrt()
            inv_alpha = 1.0 / alphas.to(work_dtype).view(n_blk, blk_nodes, 1).clamp_min(1e-12)
            u_rhs = sqrt_om * v_blk  # (n_blk, n_sup, m)
            y_dual = torch.cholesky_solve(u_rhs, sys.cholesky_L_dual.to(work_dtype))
            w_dt = sys.w_blk.dtype
            wt_sy = _dense_wt_matmul(
                sys.w_blk, (sqrt_om * y_dual).to(w_dt), b_solve, nh, sys.w_shared_across_b
            ).to(work_dtype)
            sol = (inv_alpha * wt_sy).reshape(num_nodes, m_dim)
        return sol, {"steps": 1.0, "rel_residual": 0.0}

    with _disable_autocast(targets.device):
        if sys.wt_om_dt is not None:
            rhs = (
                torch.bmm(sys.wt_om_dt, v_blk.to(sys.wt_om_dt.dtype))
                .to(work_dtype)
                .reshape(num_nodes, m_dim)
            )
        else:
            om_v = (omegas.to(work_dtype).view(n_blk, n_sup, 1) * v_blk).to(sys.w_blk.dtype)
            rhs = (
                _dense_wt_matmul(sys.w_blk, om_v, b_solve, nh, sys.w_shared_across_b)
                .to(work_dtype)
                .reshape(num_nodes, m_dim)
            )
    return solve_dense_block_rhs(
        sys,
        rhs,
        alphas,
        omegas,
        steps=steps,
        tol=tol,
        x0=x0,
        use_preconditioner=use_preconditioner,
    )


def solve_pcg_rhs(
    indices: torch.Tensor,
    weights: torch.Tensor,
    rhs: torch.Tensor,
    alphas: torch.Tensor,
    omegas: torch.Tensor,
    num_nodes: int,
    *,
    steps: int = 10,
    tol: float = 1e-5,
    x0: torch.Tensor | None = None,
    use_preconditioner: bool = True,
    num_blocks: int = 1,
    prebuilt_csr: tuple[torch.Tensor, torch.Tensor, torch.dtype] | None = None,
    prebuilt_dense_a: tuple[torch.Tensor, torch.Tensor, torch.dtype] | None = None,
    use_cholesky: bool = True,
    prebuilt_cholesky_L: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Solve `(W^T Omega W + Lambda_alpha) X = rhs` via exact Cholesky (dense block) or Jacobi-PCG.

    Accumulates in strict `fp32` for `bf16`/`fp16`/`fp32` inputs, and preserves
    `fp64` when inputs are `fp64` (e.g. for `torch.autograd.gradcheck`).
    When `num_blocks > 1`, computes exact independent per-block Krylov inner products
    `(num_blocks, 1, m)` across packed block-diagonal systems — faster convergence and
    strict bit-for-bit zero cross-batch / cross-head leakage.
    """
    work_dtype = (
        torch.float64
        if (rhs.dtype == torch.float64 or weights.dtype == torch.float64)
        else torch.float32
    )
    w = weights.to(work_dtype)
    b = rhs.to(work_dtype)
    a = alphas.to(work_dtype)
    om = omegas.to(work_dtype)
    m_dim = b.shape[-1]

    if num_nodes == 0:
        return torch.zeros((0, m_dim), device=b.device, dtype=work_dtype), {
            "steps": 0.0,
            "rel_residual": 0.0,
        }

    if prebuilt_cholesky_L is not None:
        with _disable_autocast(b.device):
            n_blk_c = int(prebuilt_cholesky_L.shape[0])
            blk_nodes_c = int(prebuilt_cholesky_L.shape[1])
            sol_c = torch.cholesky_solve(
                b.view(n_blk_c, blk_nodes_c, m_dim), prebuilt_cholesky_L.to(work_dtype)
            ).reshape(num_nodes, m_dim)
        return sol_c, {"steps": 1.0, "rel_residual": 0.0}

    diag_override: torch.Tensor | None = None
    if prebuilt_dense_a is not None:
        a_blk_in, diag_wt_om_w, _spmm_dt = prebuilt_dense_a
        n_blk_d = int(a_blk_in.shape[0])
        blk_nodes_d = int(a_blk_in.shape[1])
        with _disable_autocast(b.device):
            a_blk_f = 0.5 * (a_blk_in.to(work_dtype) + a_blk_in.to(work_dtype).transpose(-1, -2))
        if _cholesky_enabled(use_cholesky, device=b.device) and blk_nodes_d <= 1024:
            with _disable_autocast(b.device):
                a_reg = a_blk_f.clone()
                a_reg.diagonal(dim1=-2, dim2=-1).add_(
                    a.clamp_min(1e-12).view(n_blk_d, blk_nodes_d)
                )
                l_chol = _safe_cholesky(a_reg)
                sol_c = torch.cholesky_solve(b.view(n_blk_d, blk_nodes_d, m_dim), l_chol).reshape(
                    num_nodes, m_dim
                )
            return sol_c, {"steps": 1.0, "rel_residual": 0.0}
        diag_override = diag_wt_om_w.to(work_dtype)

        def apply_A(X: torch.Tensor) -> torch.Tensor:
            with _disable_autocast(X.device):
                x_blk = X.view(n_blk_d, blk_nodes_d, m_dim)
                atx = torch.bmm(a_blk_f, x_blk).to(work_dtype).reshape(num_nodes, m_dim)
                return atx + a.unsqueeze(-1) * X
    elif prebuilt_csr is not None:
        w_csr, wt_om_csr, spmm_dt = prebuilt_csr

        def apply_A(X: torch.Tensor) -> torch.Tensor:
            wx = torch.sparse.mm(w_csr, X.to(spmm_dt))
            atx = torch.sparse.mm(wt_om_csr, wx).to(work_dtype)
            return atx + a.unsqueeze(-1) * X
    else:
        use_cusparse = (
            work_dtype == torch.float32
            and indices.device.type == "cuda"
            and not torch.compiler.is_compiling()
            and indices.shape[0] >= 2048
            and num_nodes > 0
            and indices.numel() < (1 << 31) - 1
        )
        if use_cusparse:
            spmm_dt = torch.bfloat16 if m_dim >= 256 else torch.float32
            w_csr, wt_om_csr, _ = _build_cuda_csr_pair(
                indices, w, om, num_nodes, spmm_dtype=spmm_dt
            )

            def apply_A(X: torch.Tensor) -> torch.Tensor:
                wx = torch.sparse.mm(w_csr, X.to(spmm_dt))
                atx = torch.sparse.mm(wt_om_csr, wx).to(work_dtype)
                return atx + a.unsqueeze(-1) * X
        else:

            def apply_A(X: torch.Tensor) -> torch.Tensor:
                if indices.shape[0] == 0:
                    return a.unsqueeze(-1) * X
                wx = sparse_matvec_W(indices, w, X)
                atx = sparse_matvec_WT(indices, w, om.unsqueeze(-1) * wx, num_nodes)
                return atx + a.unsqueeze(-1) * X

    if use_preconditioner:
        if diag_override is not None:
            p_inv = (1.0 / (diag_override + a).clamp_min(1e-12)).unsqueeze(-1)
        else:
            p_inv = _compute_jacobi_preconditioner(
                indices, w, a, om, num_nodes, work_dtype
            ).unsqueeze(-1)
    else:
        p_inv = torch.ones((num_nodes, 1), device=b.device, dtype=work_dtype)

    if x0 is not None:
        x = x0.to(work_dtype).clone()
        r = b - apply_A(x)
    else:
        # Skip wasted `apply_A(zeros)` when starting from x0 = 0!
        x = torch.zeros((num_nodes, m_dim), device=b.device, dtype=work_dtype)
        r = b.clone()

    can_check_early = (
        tol > 0.0
        and not torch.compiler.is_compiling()
        and not _is_tpu_or_xla(b.device)
    )
    if can_check_early:
        b_norm_sq = (b * b).sum()
        r_norm_sq = (r * r).sum()
        b_norm_val = float(b_norm_sq.item())
        if b_norm_val <= 1e-30:
            return x, {"steps": 0.0, "rel_residual": 0.0}
        tol_sq = (tol * tol) * b_norm_val
        if float(r_norm_sq.item()) <= tol_sq:
            return x, {
                "steps": 0.0,
                "rel_residual": math.sqrt(float(r_norm_sq.item()) / max(b_norm_val, 1e-30)),
            }
    else:
        b_norm_val = 1.0
        tol_sq = 0.0

    z = p_inv * r
    p_dir = z.clone()
    n_blk = max(1, int(num_blocks))
    if n_blk > 1:
        if num_nodes % n_blk != 0:
            raise ValueError(f"num_nodes ({num_nodes}) must be divisible by num_blocks ({n_blk})")
        blk_nodes = num_nodes // n_blk
        # Per-block, per-column independent Krylov inner products (num_blocks, 1, m):
        # preserves exact A-orthogonality AND exact bit-for-bit batch/head isolation!
        rz_old = (r * z).view(n_blk, blk_nodes, m_dim).sum(dim=1, keepdim=True)
    else:
        blk_nodes = num_nodes
        # Per-column independent Krylov inner products (1, m) preserve exact A-orthogonality
        # across all m value dimensions simultaneously with zero extra FLOPs!
        rz_old = (r * z).sum(dim=0, keepdim=True)  # (1, m)
    steps_done = 0
    total_steps = max(0, int(steps))

    for step in range(total_steps):
        Ap = apply_A(p_dir)
        if n_blk > 1:
            pAp = (p_dir * Ap).view(n_blk, blk_nodes, m_dim).sum(dim=1, keepdim=True)
        else:
            pAp = (p_dir * Ap).sum(dim=0, keepdim=True)  # (1, m)
        # Safe division keeps static-shape execution NaN-free even after convergence.
        safe_pAp = torch.where(pAp > 1e-30, pAp, torch.ones_like(pAp))
        alpha_cg = torch.where(pAp > 1e-30, rz_old / safe_pAp, torch.zeros_like(pAp))

        if n_blk > 1:
            x = (
                x.view(n_blk, blk_nodes, m_dim) + alpha_cg * p_dir.view(n_blk, blk_nodes, m_dim)
            ).reshape(num_nodes, m_dim)
            r = (
                r.view(n_blk, blk_nodes, m_dim) - alpha_cg * Ap.view(n_blk, blk_nodes, m_dim)
            ).reshape(num_nodes, m_dim)
        else:
            x = x + alpha_cg * p_dir
            r = r - alpha_cg * Ap
        steps_done = step + 1

        if can_check_early:
            r_norm_sq = (r * r).sum()
            if float(r_norm_sq.item()) <= tol_sq:
                break

        if step + 1 == total_steps:
            break

        z = p_inv * r
        if n_blk > 1:
            rz_new = (r * z).view(n_blk, blk_nodes, m_dim).sum(dim=1, keepdim=True)
        else:
            rz_new = (r * z).sum(dim=0, keepdim=True)  # (1, m)
        safe_rz = torch.where(rz_old > 1e-30, rz_old, torch.ones_like(rz_old))
        beta_cg = torch.where(rz_old > 1e-30, rz_new / safe_rz, torch.zeros_like(rz_old))
        if n_blk > 1:
            p_dir = (
                z.view(n_blk, blk_nodes, m_dim) + beta_cg * p_dir.view(n_blk, blk_nodes, m_dim)
            ).reshape(num_nodes, m_dim)
        else:
            p_dir = z + beta_cg * p_dir
        rz_old = rz_new

    if can_check_early:
        final_r_sq = float((r * r).sum().item())
        rel_res = math.sqrt(final_r_sq / max(b_norm_val, 1e-30))
    else:
        rel_res = 0.0

    return x, {"steps": float(steps_done), "rel_residual": rel_res}


def solve_pcg_fp32(
    indices: torch.Tensor,
    weights: torch.Tensor,
    targets: torch.Tensor,
    alphas: torch.Tensor,
    omegas: torch.Tensor,
    num_nodes: int,
    steps: int = 10,
    tol: float = 1e-5,
    *,
    x0: torch.Tensor | None = None,
    use_preconditioner: bool = True,
    return_info: bool = False,
    num_blocks: int = 1,
    num_heads: int = 1,
    prebuilt_dense: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.dtype] | None = None,
    prebuilt_dense_sys: DenseBlockSystem | None = None,
    use_cholesky: bool = True,
    w_shared_across_b: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """Solve `(W^T Omega W + Lambda_alpha) M* = W^T Omega V` in strict fp32 (or fp64).

    When `num_heads > 1`, `targets` has unexpanded shape `(B * N_sup, m)` shared across all
    `num_heads` heads (`num_blocks = B * num_heads`), eliminating `num_heads`-fold target
    copies in VRAM. On TPU/XLA dense-block systems, defaults to exact FP32 direct Cholesky
    (Primal or Dual Woodbury) instead of iterative PCG.
    """
    work_dtype = (
        torch.float64
        if (targets.dtype == torch.float64 or weights.dtype == torch.float64)
        else torch.float32
    )
    w = weights.to(work_dtype)
    v = targets.to(work_dtype)
    om = omegas.to(work_dtype)
    m_dim = v.shape[-1]
    n_rows = indices.shape[0]
    nh = max(1, int(num_heads))
    b_solve = max(1, int(num_blocks) // nh)
    n_sup = n_rows // max(1, int(num_blocks)) if nh > 1 else n_rows

    if prebuilt_dense_sys is not None:
        sol, info = solve_dense_block_values(
            prebuilt_dense_sys,
            v,
            alphas.to(work_dtype),
            om,
            steps=steps,
            tol=tol,
            x0=x0,
            use_preconditioner=use_preconditioner,
        )
        return (sol, info) if return_info else sol

    can_compact_cuda = (
        work_dtype == torch.float32
        and indices.device.type == "cuda"
        and not torch.compiler.is_compiling()
        and num_nodes > 0
        and n_rows > 0
        and indices.numel() < (1 << 31) - 1
    )

    idx_use = indices
    w_use = w
    om_use = om
    prebuilt: tuple[torch.Tensor, torch.Tensor, torch.dtype] | None = None
    prebuilt_dense_a: tuple[torch.Tensor, torch.Tensor, torch.dtype] | None = None

    if prebuilt_dense is not None:
        wt_om_dt, a_blk_f32, diag_wt_om_w, spmm_dt = prebuilt_dense
        n_sup_blk = n_rows // max(1, int(num_blocks))
        if nh > 1:
            v_blk = (
                v.view(b_solve, 1, n_sup_blk, m_dim)
                .expand(b_solve, nh, n_sup_blk, m_dim)
                .reshape(num_blocks, n_sup_blk, m_dim)
            )
        else:
            v_blk = v.view(num_blocks, n_sup_blk, m_dim)
        with _disable_autocast(v.device):
            rhs = (
                torch.bmm(wt_om_dt, v_blk.to(wt_om_dt.dtype))
                .to(work_dtype)
                .reshape(num_nodes, m_dim)
            )
        prebuilt_dense_a = (a_blk_f32, diag_wt_om_w, spmm_dt)
    elif _can_use_tpu_dense_block(
        indices,
        num_nodes,
        num_blocks,
        work_dtype,
        num_heads=nh,
        w_shared_across_b=w_shared_across_b,
        use_cholesky=use_cholesky,
    ):
        dense_sys = build_dense_block_system(
            indices,
            w,
            om,
            alphas.to(work_dtype),
            num_nodes,
            num_blocks,
            num_heads=nh,
            spmm_dtype=work_dtype,
            w_shared_across_b=w_shared_across_b,
            use_cholesky=use_cholesky,
            materialize_wt_om=False,
        )
        sol, info = solve_dense_block_values(
            dense_sys,
            v,
            alphas.to(work_dtype),
            om,
            steps=steps,
            tol=tol,
            x0=x0,
            use_preconditioner=use_preconditioner,
        )
        return (sol, info) if return_info else sol
    elif can_compact_cuda:
        active_r = (om > 0.0).nonzero(as_tuple=False).squeeze(-1)
        n_act = int(active_r.numel())
        if n_act == 0:
            sol_zero = torch.zeros((num_nodes, m_dim), device=v.device, dtype=work_dtype)
            if return_info:
                return sol_zero, {"steps": 0.0, "rel_residual": 0.0}
            return sol_zero
        if n_act < n_rows:
            idx_use = indices.index_select(0, active_r)
            w_use = w.index_select(0, active_r)
            om_use = om.index_select(0, active_r)
            t_map = (
                (active_r // (nh * n_sup)) * n_sup + (active_r % n_sup)
                if nh > 1
                else active_r
            )
        elif nh > 1:
            r_all = torch.arange(n_rows, device=indices.device, dtype=torch.long)
            t_map = (r_all // (nh * n_sup)) * n_sup + (r_all % n_sup)
        else:
            t_map = None

        if n_act >= 1024:
            spmm_dt = torch.bfloat16 if m_dim >= 256 else torch.float32
            w_csr, wt_om_csr, wt_om_v_csr = _build_cuda_csr_pair(
                idx_use,
                w_use,
                om_use,
                num_nodes,
                spmm_dtype=spmm_dt,
                target_row_map=t_map,
                num_targets=v.shape[0] if t_map is not None else None,
            )
            rhs_csr = wt_om_v_csr if wt_om_v_csr is not None else wt_om_csr
            rhs = torch.sparse.mm(rhs_csr, v.to(spmm_dt)).to(work_dtype)
            prebuilt = (w_csr, wt_om_csr, spmm_dt)
        else:
            v_act = v.index_select(0, t_map) if t_map is not None else v
            rhs = sparse_matvec_WT(idx_use, w_use, om_use.unsqueeze(-1) * v_act, num_nodes)
    else:
        if nh > 1:
            v_exp = (
                v.view(b_solve, 1, n_sup, m_dim)
                .expand(b_solve, nh, n_sup, m_dim)
                .reshape(n_rows, m_dim)
            )
        else:
            v_exp = v
        rhs = sparse_matvec_WT(idx_use, w_use, om_use.unsqueeze(-1) * v_exp, num_nodes)

    sol, info = solve_pcg_rhs(
        idx_use,
        w_use,
        rhs,
        alphas.to(work_dtype),
        om_use,
        num_nodes,
        steps=steps,
        tol=tol,
        x0=x0,
        use_preconditioner=use_preconditioner,
        num_blocks=num_blocks,
        prebuilt_csr=prebuilt,
        prebuilt_dense_a=prebuilt_dense_a,
    )
    if return_info:
        return sol, info
    return sol


class LatticePCGImplicitSolve(torch.autograd.Function):
    """Exact O(1)-memory implicit differentiation through the Jacobi-PCG lattice solve.

    Forward solves `(W^T Omega W + Lambda_alpha) M* = W^T Omega V` under `no_grad`.
    Backward solves one adjoint PCG `(W^T Omega W + Lambda_alpha) Z = dL/dM*` and
    emits exact sparse gradients w.r.t. `weights`, `targets`, `alphas`, and `omegas`.
    Supports `num_heads > 1` with unexpanded shared `targets` `(B * N_sup, m)`.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        indices: torch.Tensor,
        weights: torch.Tensor,
        targets: torch.Tensor,
        alphas: torch.Tensor,
        omegas: torch.Tensor,
        num_nodes: int,
        steps: int = 10,
        tol: float = 1e-5,
        num_blocks: int = 1,
        num_heads: int = 1,
        prebuilt_w_blk: torch.Tensor | None = None,
        prebuilt_wt_om: torch.Tensor | None = None,
        prebuilt_a_blk: torch.Tensor | None = None,
        prebuilt_diag_wt_om_w: torch.Tensor | None = None,
        prebuilt_dense_sys: DenseBlockSystem | None = None,
        w_shared_across_b: bool = False,
    ) -> torch.Tensor:
        work_dtype = (
            torch.float64
            if (targets.dtype == torch.float64 or weights.dtype == torch.float64)
            else torch.float32
        )
        saved_w_blk: torch.Tensor | None = None
        saved_a_blk: torch.Tensor | None = None
        saved_diag: torch.Tensor | None = None
        saved_cholesky_L: torch.Tensor | None = None
        saved_cholesky_L_dual: torch.Tensor | None = None
        saved_w_shared = bool(w_shared_across_b)
        saved_dense_mode: str = ""
        prebuilt_dense: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.dtype] | None = None
        dense_sys_use: DenseBlockSystem | None = None

        with torch.no_grad(), _disable_autocast(targets.device):
            if prebuilt_dense_sys is not None:
                dense_sys_use = prebuilt_dense_sys
                saved_w_blk = prebuilt_dense_sys.w_blk
                saved_a_blk = prebuilt_dense_sys.a_blk_f32
                saved_diag = prebuilt_dense_sys.diag_wt_om_w
                saved_cholesky_L = prebuilt_dense_sys.cholesky_L
                saved_cholesky_L_dual = prebuilt_dense_sys.cholesky_L_dual
                saved_w_shared = bool(prebuilt_dense_sys.w_shared_across_b)
                saved_dense_mode = prebuilt_dense_sys.mode
            elif (
                prebuilt_w_blk is not None
                and prebuilt_wt_om is not None
                and prebuilt_a_blk is not None
                and prebuilt_diag_wt_om_w is not None
            ):
                spmm_dt = prebuilt_a_blk.dtype
                prebuilt_dense = (prebuilt_wt_om, prebuilt_a_blk, prebuilt_diag_wt_om_w, spmm_dt)
                saved_w_blk = prebuilt_w_blk
                saved_a_blk = prebuilt_a_blk
                saved_diag = prebuilt_diag_wt_om_w
            elif _can_use_tpu_dense_block(
                indices,
                num_nodes,
                num_blocks,
                work_dtype,
                num_heads=num_heads,
                w_shared_across_b=w_shared_across_b,
            ):
                dense_sys_use = build_dense_block_system(
                    indices,
                    weights.to(work_dtype),
                    omegas.to(work_dtype),
                    alphas.to(work_dtype),
                    num_nodes,
                    num_blocks,
                    num_heads=num_heads,
                    spmm_dtype=work_dtype,
                    w_shared_across_b=w_shared_across_b,
                    materialize_wt_om=False,
                )
                saved_w_blk = dense_sys_use.w_blk
                saved_a_blk = dense_sys_use.a_blk_f32
                saved_diag = dense_sys_use.diag_wt_om_w
                saved_cholesky_L = dense_sys_use.cholesky_L
                saved_cholesky_L_dual = dense_sys_use.cholesky_L_dual
                saved_w_shared = bool(dense_sys_use.w_shared_across_b)
                saved_dense_mode = dense_sys_use.mode

            m_star = solve_pcg_fp32(
                indices,
                weights,
                targets,
                alphas,
                omegas,
                num_nodes,
                steps=steps,
                tol=tol,
                num_blocks=num_blocks,
                num_heads=num_heads,
                prebuilt_dense=prebuilt_dense,
                prebuilt_dense_sys=dense_sys_use,
                w_shared_across_b=saved_w_shared,
            )
            assert isinstance(m_star, torch.Tensor)
            # Release `wt_om_dt` immediately (not needed by implicit backward).
            prebuilt_dense = None
            dense_sys_use = None
        save_targets = (
            targets.to(torch.bfloat16)
            if (targets.dtype == torch.float32 and targets.device.type in ("cuda", "tpu"))
            else targets
        )
        save_m = (
            m_star.to(torch.bfloat16)
            if (targets.dtype != torch.float64 and m_star.device.type in ("cuda", "tpu"))
            else m_star.to(targets.dtype)
        )
        # In Cholesky modes we don't need to hold `saved_a_blk` or `saved_diag` in backward!
        if saved_cholesky_L is not None or saved_cholesky_L_dual is not None:
            saved_a_blk = None
            saved_diag = None
        ctx.save_for_backward(
            indices,
            weights,
            save_targets,
            alphas,
            omegas,
            save_m,
            saved_w_blk,
            saved_a_blk,
            saved_diag,
            saved_cholesky_L,
            saved_cholesky_L_dual,
        )
        ctx.target_dtype = targets.dtype
        ctx.num_nodes = int(num_nodes)
        ctx.steps = int(steps)
        ctx.tol = float(tol)
        ctx.num_blocks = int(num_blocks)
        ctx.num_heads = int(num_heads)
        ctx.w_shared_across_b = saved_w_shared
        ctx.dense_mode = saved_dense_mode
        return m_star.to(targets.dtype)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_m_star: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        saved = ctx.saved_tensors
        if len(saved) >= 11:
            (
                indices,
                weights,
                targets,
                alphas,
                omegas,
                m_star,
                saved_w_blk,
                saved_a_blk,
                saved_diag,
                saved_cholesky_L,
                saved_cholesky_L_dual,
            ) = saved[:11]
        elif len(saved) >= 9:
            (
                indices,
                weights,
                targets,
                alphas,
                omegas,
                m_star,
                saved_w_blk,
                saved_a_blk,
                saved_diag,
            ) = saved[:9]
            saved_cholesky_L = None
            saved_cholesky_L_dual = None
        else:
            indices, weights, targets, alphas, omegas, m_star = saved[:6]
            saved_w_blk = None
            saved_a_blk = None
            saved_diag = None
            saved_cholesky_L = None
            saved_cholesky_L_dual = None
        num_nodes: int = ctx.num_nodes
        steps: int = ctx.steps
        tol: float = ctx.tol
        num_blocks: int = ctx.num_blocks
        nh: int = max(1, int(ctx.num_heads))

        work_dtype = (
            torch.float64
            if (weights.dtype == torch.float64 or targets.dtype == torch.float64)
            else torch.float32
        )
        w = weights.to(work_dtype)
        v = targets.to(work_dtype)
        a = alphas.to(work_dtype)
        om = omegas.to(work_dtype)
        m_w = m_star.to(work_dtype)
        g_w = grad_m_star.to(work_dtype)
        n_rows, n_cols = indices.shape
        m_dim = m_w.shape[-1]
        b_solve = max(1, num_blocks // nh)
        n_sup = n_rows // max(1, num_blocks) if nh > 1 else n_rows

        with torch.no_grad(), _disable_autocast(grad_m_star.device):
            can_compact_cuda = (
                work_dtype == torch.float32
                and indices.device.type == "cuda"
                and not torch.compiler.is_compiling()
                and num_nodes > 0
                and n_rows > 0
                and indices.numel() < (1 << 31) - 1
            )

            if can_compact_cuda:
                active_r = (om > 0.0).nonzero(as_tuple=False).squeeze(-1)
                n_act = int(active_r.numel())
                if n_act == 0:
                    return (
                        None,
                        torch.zeros_like(weights) if ctx.needs_input_grad[1] else None,
                        torch.zeros_like(targets, dtype=ctx.target_dtype)
                        if ctx.needs_input_grad[2]
                        else None,
                        (-(g_w * m_w).sum(dim=-1) / a.clamp_min(1e-12)).to(alphas.dtype)
                        if ctx.needs_input_grad[3]
                        else None,
                        torch.zeros_like(omegas) if ctx.needs_input_grad[4] else None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                    )
                idx_a = indices.index_select(0, active_r) if n_act < n_rows else indices
                w_a = w.index_select(0, active_r) if n_act < n_rows else w
                om_a = om.index_select(0, active_r) if n_act < n_rows else om
                if nh > 1:
                    t_map_a = (active_r // (nh * n_sup)) * n_sup + (active_r % n_sup)
                else:
                    t_map_a = active_r if n_act < n_rows else None

                prebuilt_b: tuple[torch.Tensor, torch.Tensor, torch.dtype] | None = None
                if n_act >= 1024:
                    spmm_dt = torch.bfloat16 if m_dim >= 256 else torch.float32
                    w_csr_b, wt_om_csr_b, _ = _build_cuda_csr_pair(
                        idx_a, w_a, om_a, num_nodes, spmm_dtype=spmm_dt
                    )
                    prebuilt_b = (w_csr_b, wt_om_csr_b, spmm_dt)

                z, _ = solve_pcg_rhs(
                    idx_a,
                    w_a,
                    g_w,
                    a,
                    om_a,
                    num_nodes,
                    steps=steps,
                    tol=tol,
                    num_blocks=num_blocks,
                    prebuilt_csr=prebuilt_b,
                )

                if prebuilt_b is not None:
                    w_csr_b, _, spmm_dt = prebuilt_b
                    wm_a = torch.sparse.mm(w_csr_b, m_w.to(spmm_dt)).to(work_dtype)
                    wz_a = torch.sparse.mm(w_csr_b, z.to(spmm_dt)).to(work_dtype)
                else:
                    wm_a = sparse_matvec_W(idx_a, w_a, m_w)
                    wz_a = sparse_matvec_W(idx_a, w_a, z)

                need_gw = ctx.needs_input_grad[1]
                need_gt = ctx.needs_input_grad[2]
                need_gom = ctx.needs_input_grad[4]

                gw_a = (
                    torch.empty((n_act, n_cols), device=weights.device, dtype=work_dtype)
                    if need_gw
                    else None
                )
                gom_a = (
                    torch.empty((n_act,), device=omegas.device, dtype=work_dtype)
                    if need_gom
                    else None
                )
                grad_targets = torch.zeros_like(v) if need_gt else None

                if need_gw or need_gom or need_gt:
                    max_elems = 16_000_000
                    row_chunk = max(128, max_elems // max(1, n_cols * m_dim))
                    for s in range(0, n_act, row_chunk):
                        e = min(n_act, s + row_chunk)
                        t_c = t_map_a[s:e] if t_map_a is not None else None
                        if need_gw or need_gom:
                            v_c = v.index_select(0, t_c) if t_c is not None else v[s:e]
                            res_c = v_c - wm_a[s:e]
                            if gw_a is not None:
                                flat_c = idx_a[s:e].reshape(-1)
                                z_c = z.index_select(0, flat_c).view(e - s, n_cols, m_dim)
                                m_c = m_w.index_select(0, flat_c).view(e - s, n_cols, m_dim)
                                t1 = (res_c.unsqueeze(1) * z_c).sum(dim=-1)
                                t2 = (wz_a[s:e].unsqueeze(1) * m_c).sum(dim=-1)
                                gw_a[s:e] = om_a[s:e].unsqueeze(1) * (t1 - t2)
                            if gom_a is not None:
                                gom_a[s:e] = (wz_a[s:e] * res_c).sum(dim=-1)
                        if grad_targets is not None:
                            contrib = om_a[s:e].unsqueeze(1) * wz_a[s:e]
                            if t_c is not None:
                                grad_targets.index_add_(0, t_c, contrib)
                            else:
                                grad_targets[s:e] = contrib

                if gw_a is not None:
                    if n_act < n_rows:
                        gw_buf = torch.zeros(
                            (n_rows, n_cols), device=weights.device, dtype=weights.dtype
                        )
                        gw_buf.index_copy_(0, active_r, gw_a.to(weights.dtype))
                        grad_weights: torch.Tensor | None = gw_buf
                    else:
                        grad_weights = gw_a.to(weights.dtype)
                else:
                    grad_weights = None

                if grad_targets is not None:
                    grad_targets = grad_targets.to(ctx.target_dtype)

                if gom_a is not None:
                    if n_act < n_rows:
                        gom_buf = torch.zeros(
                            (n_rows,), device=omegas.device, dtype=omegas.dtype
                        )
                        gom_buf.index_copy_(0, active_r, gom_a.to(omegas.dtype))
                        grad_omegas: torch.Tensor | None = gom_buf
                    else:
                        grad_omegas = gom_a.to(omegas.dtype)
                else:
                    grad_omegas = None

                grad_alphas: torch.Tensor | None = None
                if ctx.needs_input_grad[3]:
                    grad_alphas = (-(z * m_w).sum(dim=-1)).to(alphas.dtype)

                return (
                    None,
                    grad_weights,
                    grad_targets,
                    grad_alphas,
                    grad_omegas,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )

            w_shared = bool(getattr(ctx, "w_shared_across_b", False)) or (
                saved_w_blk is not None
                and num_blocks > nh
                and int(saved_w_blk.shape[0]) == nh
            )
            has_saved_dense = saved_w_blk is not None and (
                saved_cholesky_L is not None
                or saved_cholesky_L_dual is not None
                or (saved_a_blk is not None and saved_diag is not None)
            )
            if has_saved_dense or _can_use_tpu_dense_block(
                indices,
                num_nodes,
                num_blocks,
                work_dtype,
                num_heads=nh,
                w_shared_across_b=w_shared,
            ):
                n_sup_blk = n_rows // num_blocks
                blk_nodes = num_nodes // num_blocks
                need_gw = ctx.needs_input_grad[1]
                need_gt = ctx.needs_input_grad[2]
                need_ga = ctx.needs_input_grad[3]
                need_gom = ctx.needs_input_grad[4]

                if has_saved_dense:
                    assert saved_w_blk is not None
                    w_blk_dt = saved_w_blk
                    w_dt = w_blk_dt.dtype
                    if saved_cholesky_L_dual is not None:
                        dense_sys_b = DenseBlockSystem(
                            mode="cholesky_dual",
                            w_blk=w_blk_dt,
                            w_shared_across_b=w_shared,
                            num_blocks=num_blocks,
                            num_heads=nh,
                            n_sup=n_sup_blk,
                            blk_nodes=blk_nodes,
                            spmm_dtype=w_dt,
                            cholesky_L_dual=saved_cholesky_L_dual,
                        )
                        z, _ = solve_dense_block_rhs(
                            dense_sys_b, g_w, a, om, steps=steps, tol=tol
                        )
                    elif saved_cholesky_L is not None:
                        z = torch.cholesky_solve(
                            g_w.view(num_blocks, blk_nodes, m_dim),
                            saved_cholesky_L.to(work_dtype),
                        ).reshape(num_nodes, m_dim)
                    else:
                        assert saved_a_blk is not None and saved_diag is not None
                        z, _ = solve_pcg_rhs(
                            indices,
                            w,
                            g_w,
                            a,
                            om,
                            num_nodes,
                            steps=steps,
                            tol=tol,
                            num_blocks=num_blocks,
                            prebuilt_dense_a=(saved_a_blk, saved_diag, saved_a_blk.dtype),
                            use_cholesky=(getattr(ctx, "dense_mode", "") != "pcg"),
                        )
                    local_idx: torch.Tensor | None = (
                        (
                            indices[: nh * n_sup_blk].view(nh, n_sup_blk, n_cols) % blk_nodes
                            if w_shared
                            else indices.view(num_blocks, n_sup_blk, n_cols) % blk_nodes
                        )
                        if need_gw
                        else None
                    )
                else:
                    dense_sys_b = build_dense_block_system(
                        indices,
                        w,
                        om,
                        a,
                        num_nodes,
                        num_blocks,
                        num_heads=nh,
                        spmm_dtype=work_dtype,
                        w_shared_across_b=w_shared,
                        materialize_wt_om=False,
                    )
                    w_blk_dt = dense_sys_b.w_blk
                    w_dt = w_blk_dt.dtype
                    local_idx = dense_sys_b.local_idx if need_gw else None
                    z, _ = solve_dense_block_rhs(dense_sys_b, g_w, a, om, steps=steps, tol=tol)

                if need_gw or need_gt or need_gom:
                    z_blk_dt = z.view(num_blocks, blk_nodes, m_dim).to(w_dt)
                    wz_blk = _dense_w_matmul(
                        w_blk_dt, z_blk_dt, b_solve, nh, w_shared
                    ).to(work_dtype)  # (n_blk, n_sup_blk, m)
                if need_gw or need_gom:
                    m_blk_dt = m_w.view(num_blocks, blk_nodes, m_dim).to(w_dt)
                    wm_blk = _dense_w_matmul(
                        w_blk_dt, m_blk_dt, b_solve, nh, w_shared
                    ).to(work_dtype)  # (n_blk, n_sup_blk, m)
                    if nh > 1:
                        v_blk = (
                            v.view(b_solve, 1, n_sup_blk, m_dim)
                            .expand(b_solve, nh, n_sup_blk, m_dim)
                            .reshape(num_blocks, n_sup_blk, m_dim)
                        )
                    else:
                        v_blk = v.view(num_blocks, n_sup_blk, m_dim)
                    res_blk = v_blk - wm_blk  # (n_blk, n_sup_blk, m)
                if need_gw or need_gt:
                    om_blk = om.view(num_blocks, n_sup_blk)

                grad_weights = None
                if need_gw:
                    assert local_idx is not None
                    # Gather BEFORE subtraction & slice across `b_solve` to cut peak HBM by 3x-12x!
                    if b_solve > 1 and (w_shared or num_blocks * n_sup_blk * blk_nodes > 4_000_000):
                        gw_parts: list[torch.Tensor] = []
                        for b_i in range(b_solve):
                            s_b = b_i * nh
                            e_b = s_b + nh
                            l_idx_b = local_idx if w_shared else local_idx[s_b:e_b]
                            t1_d = torch.bmm(
                                res_blk[s_b:e_b].to(w_dt), z_blk_dt[s_b:e_b].transpose(1, 2)
                            )
                            t1_g = t1_d.gather(-1, l_idx_b).to(work_dtype)
                            del t1_d
                            t2_d = torch.bmm(
                                wz_blk[s_b:e_b].to(w_dt), m_blk_dt[s_b:e_b].transpose(1, 2)
                            )
                            t2_g = t2_d.gather(-1, l_idx_b).to(work_dtype)
                            del t2_d
                            gw_parts.append(om_blk[s_b:e_b].unsqueeze(-1) * (t1_g - t2_g))
                        grad_weights = (
                            torch.cat(gw_parts, dim=0).reshape(n_rows, n_cols).to(weights.dtype)
                        )
                    else:
                        t1_d = torch.bmm(res_blk.to(w_dt), z_blk_dt.transpose(1, 2))
                        t1_g = t1_d.gather(-1, local_idx).to(work_dtype)
                        del t1_d
                        t2_d = torch.bmm(wz_blk.to(w_dt), m_blk_dt.transpose(1, 2))
                        t2_g = t2_d.gather(-1, local_idx).to(work_dtype)
                        del t2_d
                        grad_weights = (
                            (om_blk.unsqueeze(-1) * (t1_g - t2_g))
                            .reshape(n_rows, n_cols)
                            .to(weights.dtype)
                        )

                grad_targets = None
                if need_gt:
                    gt_blk = om_blk.unsqueeze(-1) * wz_blk
                    if nh > 1:
                        grad_targets = (
                            gt_blk.view(b_solve, nh, n_sup_blk, m_dim)
                            .sum(dim=1)
                            .reshape(b_solve * n_sup_blk, m_dim)
                        ).to(ctx.target_dtype)
                    else:
                        grad_targets = gt_blk.reshape(n_rows, m_dim).to(ctx.target_dtype)

                grad_alphas = None
                if need_ga:
                    grad_alphas = (-(z * m_w).sum(dim=-1)).to(alphas.dtype)

                grad_omegas = None
                if need_gom:
                    grad_omegas = (wz_blk * res_blk).sum(dim=-1).reshape(n_rows).to(omegas.dtype)

                return (
                    None,
                    grad_weights,
                    grad_targets,
                    grad_alphas,
                    grad_omegas,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )

            # Static-shape XLA / torch.compile / fp64 / CPU exact path
            z, _ = solve_pcg_rhs(
                indices,
                w,
                g_w,
                a,
                om,
                num_nodes,
                steps=steps,
                tol=tol,
                num_blocks=num_blocks,
            )
            wm = sparse_matvec_W(indices, w, m_w)  # (N, m)
            wz = sparse_matvec_W(indices, w, z)  # (N, m)
            if nh > 1:
                v_exp = (
                    v.view(b_solve, 1, n_sup, m_dim)
                    .expand(b_solve, nh, n_sup, m_dim)
                    .reshape(n_rows, m_dim)
                )
            else:
                v_exp = v
            residual = v_exp - wm  # (N, m)

            grad_weights = None
            if ctx.needs_input_grad[1]:
                if n_rows == 0:
                    grad_weights = torch.zeros_like(weights)
                else:
                    max_elems = 16_000_000
                    if n_rows * n_cols * m_dim <= max_elems or torch.compiler.is_compiling():
                        flat_idx = indices.reshape(-1)
                        z_idx = z.index_select(0, flat_idx).view(n_rows, n_cols, m_dim)
                        m_idx = m_w.index_select(0, flat_idx).view(n_rows, n_cols, m_dim)
                        term1 = (residual.unsqueeze(1) * z_idx).sum(dim=-1)
                        term2 = (wz.unsqueeze(1) * m_idx).sum(dim=-1)
                        grad_weights = (om.unsqueeze(1) * (term1 - term2)).to(weights.dtype)
                    else:
                        row_chunk = max(128, max_elems // max(1, n_cols * m_dim))
                        gw = torch.empty((n_rows, n_cols), device=weights.device, dtype=work_dtype)
                        for s in range(0, n_rows, row_chunk):
                            e = min(n_rows, s + row_chunk)
                            flat_c = indices[s:e].reshape(-1)
                            z_c = z.index_select(0, flat_c).view(e - s, n_cols, m_dim)
                            m_c = m_w.index_select(0, flat_c).view(e - s, n_cols, m_dim)
                            t1 = (residual[s:e].unsqueeze(1) * z_c).sum(dim=-1)
                            t2 = (wz[s:e].unsqueeze(1) * m_c).sum(dim=-1)
                            gw[s:e] = om[s:e].unsqueeze(1) * (t1 - t2)
                        grad_weights = gw.to(weights.dtype)

            grad_targets = None
            if ctx.needs_input_grad[2]:
                gt_full = om.unsqueeze(1) * wz
                if nh > 1:
                    grad_targets = (
                        gt_full.view(b_solve, nh, n_sup, m_dim)
                        .sum(dim=1)
                        .reshape(b_solve * n_sup, m_dim)
                    ).to(ctx.target_dtype)
                else:
                    grad_targets = gt_full.to(ctx.target_dtype)

            grad_alphas = None
            if ctx.needs_input_grad[3]:
                grad_alphas = (-(z * m_w).sum(dim=-1)).to(alphas.dtype)

            grad_omegas = None
            if ctx.needs_input_grad[4]:
                grad_omegas = (wz * residual).sum(dim=-1).to(omegas.dtype)

        return (
            None,
            grad_weights,
            grad_targets,
            grad_alphas,
            grad_omegas,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def lattice_pcg_solve(
    indices: torch.Tensor,
    weights: torch.Tensor,
    targets: torch.Tensor,
    alphas: torch.Tensor,
    omegas: torch.Tensor,
    num_nodes: int,
    steps: int = 10,
    tol: float = 1e-5,
) -> torch.Tensor:
    """Functional wrapper around `LatticePCGImplicitSolve.apply`."""
    return LatticePCGImplicitSolve.apply(
        indices, weights, targets, alphas, omegas, num_nodes, steps, tol
    )


# ---------------------------------------------------------------------------
# 6. Hybrid Storage State (`LatticeMemoryState`)
# ---------------------------------------------------------------------------


@dataclass
class LatticeMemoryState:
    """Hybrid dense-shallow + open-addressed deep + exact overflow lattice storage."""

    # Dense shallow layers (d <= dense_max_depth)
    dense_values: torch.Tensor  # (H, N_dense, m)
    dense_mass: torch.Tensor  # (H, N_dense) fp32
    dense_signatures: torch.Tensor  # (H, N_dense, d_sig) fp32 mass-weighted sum
    dense_conflict: torch.Tensor  # (H, N_dense) fp32 mass-weighted residual energy

    # Deep open-addressed spatial hash table (d > dense_max_depth)
    deep_packed_coords: torch.Tensor  # (H, T) int64 (-1 = empty)
    deep_depth_idx: torch.Tensor  # (H, T) int16 (-1 = empty)
    deep_values: torch.Tensor  # (H, T, m)
    deep_mass: torch.Tensor  # (H, T) fp32
    deep_signatures: torch.Tensor  # (H, T, d_sig) fp32 mass-weighted sum
    deep_conflict: torch.Tensor  # (H, T) fp32 mass-weighted residual energy

    # Exact overflow cache for high-residual outliers
    overflow_keys: torch.Tensor  # (C_ovf, key_dim) unit-L2 normalized
    overflow_values: torch.Tensor  # (C_ovf, shared_payload_dim)
    overflow_omegas: torch.Tensor  # (C_ovf,) fp32
    overflow_count: int = 0
    overflow_ptr: int = 0
    collision_evictions: int = 0
    has_writes: bool = False
    suppressed_overflow_keys: torch.Tensor | None = None  # (S, key_dim) unit-L2 normalized fp32

    def __post_init__(self) -> None:
        if self.suppressed_overflow_keys is None:
            key_dim = int(self.overflow_keys.shape[-1])
            self.suppressed_overflow_keys = torch.zeros(
                (0, key_dim), device=self.overflow_keys.device, dtype=torch.float32
            )

    @classmethod
    def empty(
        cls,
        config: LatticeConfig,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        deep_table_size: int | None = None,
    ) -> LatticeMemoryState:
        dev = torch.device("cpu") if device is None else torch.device(device)
        val_dtype = config.torch_storage_dtype if dtype is None else dtype
        h = config.num_heads
        n_dense = config.num_dense_nodes
        t_deep = config.deep_table_size if deep_table_size is None else int(deep_table_size)
        m = config.effective_value_dim
        d_sig = config.signature_dim
        c_ovf = config.overflow_capacity

        return cls(
            dense_values=torch.zeros((h, n_dense, m), device=dev, dtype=val_dtype),
            dense_mass=torch.zeros((h, n_dense), device=dev, dtype=torch.float32),
            dense_signatures=torch.zeros((h, n_dense, d_sig), device=dev, dtype=torch.float32),
            dense_conflict=torch.zeros((h, n_dense), device=dev, dtype=torch.float32),
            deep_packed_coords=torch.full((h, t_deep), -1, device=dev, dtype=torch.int64),
            deep_depth_idx=torch.full((h, t_deep), -1, device=dev, dtype=torch.int16),
            deep_values=torch.zeros((h, t_deep, m), device=dev, dtype=val_dtype),
            deep_mass=torch.zeros((h, t_deep), device=dev, dtype=torch.float32),
            deep_signatures=torch.zeros((h, t_deep, d_sig), device=dev, dtype=torch.float32),
            deep_conflict=torch.zeros((h, t_deep), device=dev, dtype=torch.float32),
            overflow_keys=torch.zeros((c_ovf, config.key_dim), device=dev, dtype=torch.float32),
            overflow_values=torch.zeros(
                (c_ovf, config.shared_payload_dim), device=dev, dtype=val_dtype
            ),
            overflow_omegas=torch.zeros((c_ovf,), device=dev, dtype=torch.float32),
            overflow_count=0,
            overflow_ptr=0,
            collision_evictions=0,
            has_writes=False,
            suppressed_overflow_keys=torch.zeros((0, config.key_dim), device=dev, dtype=torch.float32),
        )

    @property
    def device(self) -> torch.device:
        return self.dense_values.device

    @property
    def dtype(self) -> torch.dtype:
        return self.dense_values.dtype

    @property
    def num_populated_deep_nodes(self) -> int:
        return int((self.deep_packed_coords != -1).sum().item())

    def clone(self) -> LatticeMemoryState:
        return LatticeMemoryState(
            dense_values=self.dense_values.clone(),
            dense_mass=self.dense_mass.clone(),
            dense_signatures=self.dense_signatures.clone(),
            dense_conflict=self.dense_conflict.clone(),
            deep_packed_coords=self.deep_packed_coords.clone(),
            deep_depth_idx=self.deep_depth_idx.clone(),
            deep_values=self.deep_values.clone(),
            deep_mass=self.deep_mass.clone(),
            deep_signatures=self.deep_signatures.clone(),
            deep_conflict=self.deep_conflict.clone(),
            overflow_keys=self.overflow_keys.clone(),
            overflow_values=self.overflow_values.clone(),
            overflow_omegas=self.overflow_omegas.clone(),
            overflow_count=self.overflow_count,
            overflow_ptr=self.overflow_ptr,
            collision_evictions=self.collision_evictions,
            has_writes=self.has_writes,
            suppressed_overflow_keys=(
                self.suppressed_overflow_keys.clone()
                if self.suppressed_overflow_keys is not None
                else None
            ),
        )

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> LatticeMemoryState:
        val_kw: dict[str, Any] = {}
        dev_kw: dict[str, Any] = {}
        if device is not None:
            val_kw["device"] = device
            dev_kw["device"] = device
        if dtype is not None:
            val_kw["dtype"] = dtype
        return LatticeMemoryState(
            dense_values=self.dense_values.to(**val_kw),
            dense_mass=self.dense_mass.to(**dev_kw),
            dense_signatures=self.dense_signatures.to(**dev_kw),
            dense_conflict=self.dense_conflict.to(**dev_kw),
            deep_packed_coords=self.deep_packed_coords.to(**dev_kw),
            deep_depth_idx=self.deep_depth_idx.to(**dev_kw),
            deep_values=self.deep_values.to(**val_kw),
            deep_mass=self.deep_mass.to(**dev_kw),
            deep_signatures=self.deep_signatures.to(**dev_kw),
            deep_conflict=self.deep_conflict.to(**dev_kw),
            overflow_keys=self.overflow_keys.to(**dev_kw),
            overflow_values=self.overflow_values.to(**val_kw),
            overflow_omegas=self.overflow_omegas.to(**dev_kw),
            overflow_count=self.overflow_count,
            overflow_ptr=self.overflow_ptr,
            collision_evictions=self.collision_evictions,
            has_writes=self.has_writes,
            suppressed_overflow_keys=(
                self.suppressed_overflow_keys.to(**dev_kw)
                if self.suppressed_overflow_keys is not None
                else None
            ),
        )

    def zero_(self) -> None:
        self.dense_values.zero_()
        self.dense_mass.zero_()
        self.dense_signatures.zero_()
        self.dense_conflict.zero_()
        self.deep_packed_coords.fill_(-1)
        self.deep_depth_idx.fill_(-1)
        self.deep_values.zero_()
        self.deep_mass.zero_()
        self.deep_signatures.zero_()
        self.deep_conflict.zero_()
        self.overflow_keys.zero_()
        self.overflow_values.zero_()
        self.overflow_omegas.zero_()
        self.overflow_count = 0
        self.overflow_ptr = 0
        self.collision_evictions = 0
        self.has_writes = False
        key_dim = int(self.overflow_keys.shape[-1])
        self.suppressed_overflow_keys = torch.zeros(
            (0, key_dim), device=self.device, dtype=torch.float32
        )

    def table_telemetry(self, *, min_mass_threshold: float = 1e-5) -> dict[str, float]:
        """Compute exact load factor, linear-probe displacement, and overflow telemetry."""
        n_h, t_size = self.deep_packed_coords.shape
        total_deep_cap = int(n_h * t_size)
        pop_mask = self.deep_packed_coords != -1
        deep_pop = int(pop_mask.sum().item())

        mean_probe = 0.0
        max_probe = 0.0
        if deep_pop > 0:
            h_ids = (
                torch.arange(n_h, device=self.device, dtype=torch.int64)
                .unsqueeze(1)
                .expand(n_h, t_size)
            )
            slot_ids = (
                torch.arange(t_size, device=self.device, dtype=torch.int64)
                .unsqueeze(0)
                .expand(n_h, t_size)
            )
            p_keys = self.deep_packed_coords[pop_mask]
            p_heads = h_ids[pop_mask]
            p_slots = slot_ids[pop_mask]
            home = hash_packed_coords(p_keys, p_heads, t_size)
            disp = torch.remainder(p_slots - home, t_size).to(torch.float32)
            mean_probe = float(disp.mean().item())
            max_probe = float(disp.max().item())

        dense_cap = int(self.dense_mass.numel())
        dense_pop = int((self.dense_mass > min_mass_threshold).sum().item())
        ovf_cap = int(self.overflow_keys.shape[0])
        return {
            "dense_populated_nodes": float(dense_pop),
            "dense_capacity": float(dense_cap),
            "dense_load_factor": float(dense_pop) / max(1.0, float(dense_cap)),
            "deep_populated_nodes": float(deep_pop),
            "deep_capacity": float(total_deep_cap),
            "deep_load_factor": float(deep_pop) / max(1.0, float(total_deep_cap)),
            "mean_probe_length": mean_probe,
            "max_probe_length": max_probe,
            "collision_evictions": float(self.collision_evictions),
            "overflow_count": float(self.overflow_count),
            "overflow_capacity": float(ovf_cap),
            "overflow_utilization": float(self.overflow_count) / max(1.0, float(ovf_cap)),
        }

    def scale_(self, factor: float) -> None:
        f = float(factor)
        self.dense_values.mul_(f)
        self.dense_mass.mul_(f)
        self.dense_signatures.mul_(f)
        self.dense_conflict.mul_(f)
        self.deep_values.mul_(f)
        self.deep_mass.mul_(f)
        self.deep_signatures.mul_(f)
        self.deep_conflict.mul_(f)
        if self.overflow_count > 0:
            self.overflow_omegas[: self.overflow_count].mul_(f)

    def decay_mass_(self, factor: float, *, min_mass_threshold: float = 0.0) -> int:
        """Decay precision/mass (and mass-weighted stats) ONLY — never shrink stored values!

        Reclaims/zeros any slot whose decayed mass drops below `min_mass_threshold`.
        Returns the number of reclaimed deep slots.
        """
        f = float(factor)
        self.dense_mass.mul_(f)
        self.dense_signatures.mul_(f)
        self.dense_conflict.mul_(f)
        self.deep_mass.mul_(f)
        self.deep_signatures.mul_(f)
        self.deep_conflict.mul_(f)
        if self.overflow_count > 0:
            self.overflow_omegas[: self.overflow_count].mul_(f)

        reclaimed = 0
        min_m = float(min_mass_threshold)
        if min_m > 0.0:
            dead_dense = (self.dense_mass > 0.0) & (self.dense_mass < min_m)
            if dead_dense.any():
                self.dense_values[dead_dense] = 0
                self.dense_mass[dead_dense] = 0
                self.dense_signatures[dead_dense] = 0
                self.dense_conflict[dead_dense] = 0
            dead_deep = (self.deep_packed_coords != -1) & (self.deep_mass < min_m)
            if dead_deep.any():
                reclaimed = int(dead_deep.sum().item())
                self.deep_packed_coords[dead_deep] = -1
                self.deep_depth_idx[dead_deep] = -1
                self.deep_values[dead_deep] = 0
                self.deep_mass[dead_deep] = 0
                self.deep_signatures[dead_deep] = 0
                self.deep_conflict[dead_deep] = 0
        return reclaimed

    def lookup_deep(
        self,
        packed: torch.Tensor,
        head_idx: torch.Tensor,
        max_probe_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized linear-probing lookup in deep hash table.

        Args:
            packed: `(...)` int64 packed coordinates.
            head_idx: `(...)` int64 head indices broadcastable to `packed.shape`.
            max_probe_steps: number of linear probe slots to inspect.

        Returns:
            `(slots, found)` both with shape `packed.shape`:
            `slots` in `[0, T)` and `found` bool (`False` on miss or hash collision!).
        """
        t_size = self.deep_packed_coords.shape[1]
        n_probes = min(int(max_probe_steps), t_size)
        h_idx = head_idx.expand_as(packed).to(torch.long)
        base = hash_packed_coords(packed, h_idx, t_size)
        offsets = torch.arange(n_probes, device=packed.device, dtype=torch.long)
        probe_slots = (base.unsqueeze(-1) + offsets) % t_size  # (..., n_probes)
        stored_keys = self.deep_packed_coords[h_idx.unsqueeze(-1), probe_slots]
        match_mask = stored_keys == packed.unsqueeze(-1)
        found = match_mask.any(dim=-1)
        first_pos = match_mask.to(torch.long).argmax(dim=-1)
        slots = probe_slots.gather(-1, first_pos.unsqueeze(-1)).squeeze(-1)
        return slots, found

    @torch.no_grad()
    def allocate_deep_slots_head(
        self,
        head: int,
        unique_packed: torch.Tensor,
        unique_depth_idx: torch.Tensor,
        max_probe_steps: int,
    ) -> torch.Tensor:
        """Vectorized allocation/lookup of unique packed coordinates for a single head."""
        device = self.deep_packed_coords.device
        u_count = unique_packed.shape[0]
        if u_count == 0:
            return torch.empty(0, dtype=torch.long, device=device)

        t_size = self.deep_packed_coords.shape[1]
        n_probes = min(int(max_probe_steps), t_size)
        p_keys = unique_packed.to(device=device, dtype=torch.int64)
        d_ids = unique_depth_idx.to(device=device, dtype=torch.int16)

        base = hash_packed_coords(p_keys, head, t_size)
        offsets = torch.arange(n_probes, device=device, dtype=torch.long)
        probes = (base.unsqueeze(-1) + offsets) % t_size  # (U, n_probes)

        table_keys = self.deep_packed_coords[head]  # (T,)
        match_mask = table_keys[probes] == p_keys.unsqueeze(-1)
        found = match_mask.any(dim=-1)
        first_pos = match_mask.to(torch.long).argmax(dim=-1)

        assigned = torch.full((u_count,), -1, dtype=torch.long, device=device)
        if found.any():
            assigned[found] = probes[found, first_pos[found]]

        unplaced = (~found).nonzero(as_tuple=False).squeeze(-1)
        for step in range(n_probes):
            if unplaced.numel() == 0:
                break
            cand = probes[unplaced, step]
            empty = table_keys[cand] == -1
            if not empty.any():
                continue
            elig_u = unplaced[empty]
            elig_cand = cand[empty]
            # Vectorized intra-batch tie-break: last writer claims each free slot.
            owner = torch.full((t_size,), -1, dtype=torch.long, device=device)
            owner[elig_cand] = elig_u
            won = owner[elig_cand] == elig_u
            if won.any():
                win_u = elig_u[won]
                win_slot = elig_cand[won]
                self.deep_packed_coords[head, win_slot] = p_keys[win_u]
                self.deep_depth_idx[head, win_slot] = d_ids[win_u]
                assigned[win_u] = win_slot
                unplaced = (assigned == -1).nonzero(as_tuple=False).squeeze(-1)

        # Fallback if table is heavily saturated: evict lowest-mass slot in probe window.
        if unplaced.numel() > 0:
            probe_u = probes[unplaced]  # (R, n_probes)
            probe_mass = self.deep_mass[head][probe_u]
            victim_pos = probe_mass.argmin(dim=-1)
            victim_slots = probe_u[torch.arange(unplaced.numel(), device=device), victim_pos]
            owner = torch.full((t_size,), -1, dtype=torch.long, device=device)
            owner[victim_slots] = unplaced
            won = owner[victim_slots] == unplaced
            win_u = unplaced[won]
            win_slot = victim_slots[won]
            self.deep_packed_coords[head, win_slot] = p_keys[win_u]
            self.deep_depth_idx[head, win_slot] = d_ids[win_u]
            self.deep_values[head, win_slot] = 0
            self.deep_mass[head, win_slot] = 0
            self.deep_signatures[head, win_slot] = 0
            self.deep_conflict[head, win_slot] = 0
            assigned[win_u] = win_slot
            self.collision_evictions += int(win_u.numel())
            # Any remaining ultra-rare collision maps onto its primary probe slot.
            still = assigned == -1
            if still.any():
                assigned[still] = probes[still, 0]
                self.collision_evictions += int(still.sum().item())

        self.has_writes = True
        return assigned

    @torch.no_grad()
    def purge_overflow_keys(
        self,
        keys: torch.Tensor,
        *,
        cos_threshold: float = 0.98,
    ) -> int:
        """Remove any overflow entries matching any key in `keys` (`cos >= cos_threshold`) and compact."""
        if self.overflow_count == 0 or keys.numel() == 0:
            return 0
        dev = self.device
        key_dim = int(self.overflow_keys.shape[-1])
        k_norm = F.normalize(
            keys.reshape(-1, key_dim).to(device=dev, dtype=torch.float32), dim=-1, eps=1e-8
        )
        old_cnt = self.overflow_count
        ovf_k = self.overflow_keys[:old_cnt]
        thr = float(cos_threshold)
        matched = torch.zeros(old_cnt, device=dev, dtype=torch.bool)
        n_in = k_norm.shape[0]
        for s in range(0, n_in, 1024):
            sims = ovf_k @ k_norm[s : s + 1024].transpose(0, 1)
            matched |= sims.amax(dim=-1) >= thr
        if not bool(matched.any().item()):
            return 0
        keep_idx = (~matched).nonzero(as_tuple=False).squeeze(-1)
        new_cnt = int(keep_idx.numel())
        if new_cnt > 0:
            self.overflow_keys[:new_cnt] = self.overflow_keys[keep_idx]
            self.overflow_values[:new_cnt] = self.overflow_values[keep_idx]
            self.overflow_omegas[:new_cnt] = self.overflow_omegas[keep_idx]
        self.overflow_keys[new_cnt:old_cnt] = 0
        self.overflow_values[new_cnt:old_cnt] = 0
        self.overflow_omegas[new_cnt:old_cnt] = 0
        self.overflow_count = new_cnt
        cap = max(1, int(self.overflow_keys.shape[0]))
        self.overflow_ptr = new_cnt % cap
        return old_cnt - new_cnt

    @torch.no_grad()
    def record_suppressed_overflow_keys(
        self,
        keys: torch.Tensor,
        *,
        cos_threshold: float = 0.98,
    ) -> None:
        """Record keys whose stale overflow entries in earlier read-only layers must be masked out."""
        if keys.numel() == 0:
            return
        dev = self.device
        key_dim = int(self.overflow_keys.shape[-1])
        k_norm = F.normalize(
            keys.reshape(-1, key_dim).to(device=dev, dtype=torch.float32), dim=-1, eps=1e-8
        )
        thr = float(cos_threshold)
        # Deduplicate incoming keys among themselves if small batch.
        if k_norm.shape[0] > 1 and k_norm.shape[0] <= 2048:
            sim_in = k_norm @ k_norm.transpose(0, 1)
            # Keep last occurrence of each duplicate cluster.
            triu = torch.triu(sim_in >= thr, diagonal=1)
            keep_in = ~triu.any(dim=1)
            if not bool(keep_in.all().item()):
                k_norm = k_norm[keep_in]
        existing = self.suppressed_overflow_keys
        if existing is None or existing.numel() == 0:
            self.suppressed_overflow_keys = k_norm.clone()
            return
        existing_d = existing.to(device=dev, dtype=torch.float32)
        n_ex = existing_d.shape[0]
        is_dup = torch.zeros(k_norm.shape[0], device=dev, dtype=torch.bool)
        for s in range(0, n_ex, 2048):
            sims = k_norm @ existing_d[s : s + 2048].transpose(0, 1)
            is_dup |= sims.amax(dim=-1) >= thr
        new_keys = k_norm[~is_dup]
        if new_keys.shape[0] > 0:
            self.suppressed_overflow_keys = torch.cat([existing_d, new_keys], dim=0)

    @torch.no_grad()
    def upsert_overflow(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        omegas: torch.Tensor,
        *,
        cos_threshold: float = 0.98,
    ) -> int:
        """Upsert exact overflow cache entries: update matching keys in-place (deduplicating), else append."""
        cap = self.overflow_keys.shape[0]
        if cap == 0 or keys.shape[0] == 0:
            return 0
        dev = self.device
        k_norm = F.normalize(keys.to(device=dev, dtype=torch.float32), dim=-1, eps=1e-8)
        v_cast = values.to(device=dev, dtype=self.overflow_values.dtype)
        om_cast = omegas.to(device=dev, dtype=torch.float32)
        thr = float(cos_threshold)

        added = 0
        for idx in range(k_norm.shape[0]):
            k_i = k_norm[idx]
            if self.overflow_count > 0:
                sims = self.overflow_keys[: self.overflow_count] @ k_i
                matches = (sims >= thr).nonzero(as_tuple=False).squeeze(-1)
                if matches.numel() > 0:
                    pos = int(matches[0].item())
                    self.overflow_keys[pos] = k_i
                    self.overflow_values[pos] = v_cast[idx]
                    self.overflow_omegas[pos] = om_cast[idx]
                    if matches.numel() > 1:
                        # Remove any extra stale duplicate slots for this key.
                        keep = torch.ones(self.overflow_count, device=dev, dtype=torch.bool)
                        keep[matches[1:]] = False
                        keep_idx = keep.nonzero(as_tuple=False).squeeze(-1)
                        new_cnt = int(keep_idx.numel())
                        old_cnt = self.overflow_count
                        self.overflow_keys[:new_cnt] = self.overflow_keys[keep_idx]
                        self.overflow_values[:new_cnt] = self.overflow_values[keep_idx]
                        self.overflow_omegas[:new_cnt] = self.overflow_omegas[keep_idx]
                        self.overflow_keys[new_cnt:old_cnt] = 0
                        self.overflow_values[new_cnt:old_cnt] = 0
                        self.overflow_omegas[new_cnt:old_cnt] = 0
                        self.overflow_count = new_cnt
                        self.overflow_ptr = new_cnt % cap
                    added += 1
                    continue
            pos = self.overflow_ptr % cap
            self.overflow_keys[pos] = k_i
            self.overflow_values[pos] = v_cast[idx]
            self.overflow_omegas[pos] = om_cast[idx]
            self.overflow_ptr = (self.overflow_ptr + 1) % cap
            self.overflow_count = min(self.overflow_count + 1, cap)
            added += 1

        if added > 0:
            self.has_writes = True
        return added

    @torch.no_grad()
    def add_overflow(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        omegas: torch.Tensor,
        *,
        cos_threshold: float = 0.98,
    ) -> int:
        """Append or overwrite exact overflow cache entries (ring-buffer bounded)."""
        return self.upsert_overflow(keys, values, omegas, cos_threshold=cos_threshold)

    def state_dict(self) -> dict[str, Any]:
        return {
            "dense_values": self.dense_values,
            "dense_mass": self.dense_mass,
            "dense_signatures": self.dense_signatures,
            "dense_conflict": self.dense_conflict,
            "deep_packed_coords": self.deep_packed_coords,
            "deep_depth_idx": self.deep_depth_idx,
            "deep_values": self.deep_values,
            "deep_mass": self.deep_mass,
            "deep_signatures": self.deep_signatures,
            "deep_conflict": self.deep_conflict,
            "overflow_keys": self.overflow_keys,
            "overflow_values": self.overflow_values,
            "overflow_omegas": self.overflow_omegas,
            "overflow_count": self.overflow_count,
            "overflow_ptr": self.overflow_ptr,
            "collision_evictions": self.collision_evictions,
            "has_writes": self.has_writes,
            "suppressed_overflow_keys": (
                self.suppressed_overflow_keys
                if self.suppressed_overflow_keys is not None
                else torch.zeros(
                    (0, int(self.overflow_keys.shape[-1])),
                    device=self.device,
                    dtype=torch.float32,
                )
            ),
        }

    @classmethod
    def from_state_dict(cls, data: dict[str, Any]) -> LatticeMemoryState:
        ovf_k = data["overflow_keys"]
        sup_k = data.get("suppressed_overflow_keys")
        if sup_k is None:
            sup_k = torch.zeros(
                (0, int(ovf_k.shape[-1])), device=ovf_k.device, dtype=torch.float32
            )
        return cls(
            dense_values=data["dense_values"],
            dense_mass=data["dense_mass"],
            dense_signatures=data["dense_signatures"],
            dense_conflict=data["dense_conflict"],
            deep_packed_coords=data["deep_packed_coords"],
            deep_depth_idx=data["deep_depth_idx"],
            deep_values=data["deep_values"],
            deep_mass=data["deep_mass"],
            deep_signatures=data["deep_signatures"],
            deep_conflict=data["deep_conflict"],
            overflow_keys=ovf_k,
            overflow_values=data["overflow_values"],
            overflow_omegas=data["overflow_omegas"],
            overflow_count=int(data["overflow_count"]),
            overflow_ptr=int(data["overflow_ptr"]),
            collision_evictions=int(data.get("collision_evictions", 0)),
            has_writes=bool(data["has_writes"]),
            suppressed_overflow_keys=sup_k,
        )


# ---------------------------------------------------------------------------
# 7. Differentiable Lattice Memory (`DifferentiableLatticeMemory` / `LatticeMemoryBank`)
# ---------------------------------------------------------------------------


def _make_semi_orthogonal(rows: int, cols: int, seed: int) -> torch.Tensor:
    """Create a deterministic semi-orthogonal matrix `(rows, cols)`."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    mat = torch.randn((max(rows, cols), min(rows, cols)), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat, mode="reduced")
    if rows >= cols:
        return q[:rows, :cols].contiguous()
    return q[:cols, :rows].transpose(0, 1).contiguous()


@dataclass
class SolvedDifferentiableLattice:
    """Solved static-shape differentiable lattice state reusable across branches & rolling steps."""

    m_star: torch.Tensor  # (B_solve * H * num_nodes, m)
    node_mass: torch.Tensor  # (B_solve * H * num_nodes, 1)
    node_sig: torch.Tensor  # (B_solve * H * num_nodes, d_sig)
    node_group_mass: torch.Tensor | None  # optional (B_solve * H * num_nodes, 1) for eval recall
    active_depths: tuple[int, ...]
    num_nodes: int
    n_deep_buckets: int
    b_solve: int
    balance_loss: torch.Tensor
    sup_paths: torch.Tensor  # (B_sup, N_sup, H, P, k)
    has_any_sup: torch.Tensor  # scalar float (1.0 or 0.0)


@dataclass
class PrebuiltQueryRouting:
    """Pre-routed and triangulated query indices/weights reusable across donor & prefix lattices."""

    qry_hpaths: HierarchicalPaths
    qry_idx_all: torch.Tensor  # (B_qry, N_qry, H, S_total)
    qry_w_all: torch.Tensor  # (B_qry, N_qry, H, S_total)
    qry_spans: list[tuple[int, int]]
    active_depths: tuple[int, ...]
    n_deep_buckets: int

    def remap_for(
        self,
        active_depths: tuple[int, ...],
        dst_buckets: int,
        *,
        dense_max_depth: int,
        num_dense_nodes: int,
    ) -> PrebuiltQueryRouting:
        """Remap indices (and slice weights/spans) for a compatible target depth set / pow2 bucket count."""
        dst_depths = tuple(active_depths)
        if dst_depths == self.active_depths and dst_buckets == self.n_deep_buckets:
            return self
        remapped_idx, new_spans = remap_deep_buckets_pow2(
            self.qry_idx_all,
            self.qry_spans,
            self.active_depths,
            dense_max_depth=dense_max_depth,
            num_dense_nodes=num_dense_nodes,
            src_buckets=self.n_deep_buckets,
            dst_buckets=dst_buckets,
            target_depths=dst_depths,
        )
        if dst_depths == self.active_depths:
            remapped_w = self.qry_w_all
        else:
            depth_to_pos = {d: i for i, d in enumerate(self.active_depths)}
            w_parts = [
                self.qry_w_all[..., self.qry_spans[depth_to_pos[d]][0] : self.qry_spans[depth_to_pos[d]][1]]
                for d in dst_depths
            ]
            remapped_w = w_parts[0] if len(w_parts) == 1 else torch.cat(w_parts, dim=-1)
        return PrebuiltQueryRouting(
            qry_hpaths=self.qry_hpaths,
            qry_idx_all=remapped_idx,
            qry_w_all=remapped_w,
            qry_spans=new_spans,
            active_depths=dst_depths,
            n_deep_buckets=dst_buckets,
        )


class DifferentiableLatticeMemory(nn.Module):
    """Production-grade Differentiable Lattice Memory Bank with Dual-Tier LSM Runtime."""

    def __init__(
        self,
        config: LatticeConfig | None = None,
        *,
        router: DistributionalLatticeRouter | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        allocate_state: bool = True,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else LatticeConfig()
        self.router = router if router is not None else DistributionalLatticeRouter(self.config)

        m = self.config.effective_value_dim
        d_payload = self.config.shared_payload_dim
        if m != d_payload:
            self.val_down: nn.Module = nn.Linear(d_payload, m, bias=False)
            self.val_up: nn.Module = nn.Linear(m, d_payload, bias=False)
            with torch.no_grad():
                q = _make_semi_orthogonal(m, d_payload, seed=1337)
                self.val_down.weight.copy_(q)
                self.val_up.weight.copy_(q.transpose(0, 1))
        else:
            self.val_down = nn.Identity()
            self.val_up = nn.Identity()

        # Semi-orthogonal signature projection for fast cosine miss-abstention & prototype lift.
        sig_basis = _make_semi_orthogonal(
            self.config.signature_dim, self.config.key_dim, seed=4242
        )
        self.sig_proj: torch.Tensor
        self.register_buffer("sig_proj", sig_basis, persistent=True)

        max_n = max(self.config.dense_max_depth, 1) + self.config.simplex_dim + 2
        binom = build_binomial_table(max_n, self.config.simplex_dim)
        self.binom_table: torch.Tensor
        self.register_buffer("binom_table", binom, persistent=True)

        alphas_t = torch.tensor(self.config.depth_alphas(), dtype=torch.float32)
        self.depth_alphas: torch.Tensor
        self.register_buffer("depth_alphas", alphas_t, persistent=True)

        # Learnable per-depth graded mass half-saturation threshold:
        # tau_c = softplus(log_mass_tau) initialized at ~0.20 so blank cells stay exact 0.0,
        # faint/decayed cells (mass << tau) get gentle proportional influence, and well-supported
        # cells (mass >= 1) approach 1.0 smoothly.
        init_log_tau = math.log(math.expm1(0.20))
        self.log_mass_tau = nn.Parameter(
            torch.full((self.config.num_depths,), init_log_tau, dtype=torch.float32)
        )
        # Learnable per-depth signature-cosine abstention threshold initialized from config
        # (default 0.20 calibrated for live real-data queries while maintaining >=95% OOD abstention).
        self._init_sig_cos_threshold = float(self.config.signature_cos_threshold)
        self.sig_cos_tau = nn.Parameter(
            torch.full(
                (self.config.num_depths,),
                self._init_sig_cos_threshold,
                dtype=torch.float32,
            )
        )

        self._dense_layout = self.config.dense_level_layout()
        self._head_groups = self.config.head_groups()
        self._depth_to_idx = {d: i for i, d in enumerate(self.config.dyadic_depths)}

        # Pre-registered (G, H) head-group averaging matrix for zero-allocation vectorized readout.
        hg_mat = torch.zeros(
            (len(self._head_groups), self.config.num_heads), dtype=torch.float32
        )
        for g_idx, g_heads in enumerate(self._head_groups):
            hg_mat[g_idx, list(g_heads)] = 1.0 / float(len(g_heads))
        self._head_group_matrix: torch.Tensor
        self.register_buffer("_head_group_matrix", hg_mat, persistent=False)
        # Non-persistent per-device metadata cache (eliminates repeated H2D `lift_fresh` copies).
        self._device_meta_cache: dict[tuple[Any, ...], Any] = {}

        dev = device if device is not None else next(self.router.parameters()).device
        self._state_dtype = dtype
        if allocate_state:
            self._main_state: LatticeMemoryState | None = LatticeMemoryState.empty(
                self.config, device=dev, dtype=dtype
            )
            self._delta_state: LatticeMemoryState | None = LatticeMemoryState.empty(
                self.config,
                device=dev,
                dtype=dtype,
                deep_table_size=self.config.effective_delta_table_size,
            )
        else:
            self._main_state = None
            self._delta_state = None

        # Unbounded pending delta write log for precision-anchored PCG compaction.
        self._delta_keys_buf: list[torch.Tensor] = []
        self._delta_vals_buf: list[torch.Tensor] = []
        self._delta_omegas_buf: list[torch.Tensor] = []
        self._delta_buf_count: int = 0
        self._delta_buf_residualized: bool = False

        # Unbounded compact raw KV replay log (CPU fp16 keys/values + fp32 omegas)
        # serving as the lossless source of truth for anchored replay promotion.
        self._kv_log_keys: list[torch.Tensor] = []
        self._kv_log_values: list[torch.Tensor] = []
        self._kv_log_omegas: list[torch.Tensor] = []
        self._kv_log_source_ids: list[str] = []
        self._kv_log_steps: list[int] = []
        self._kv_log_in_main: list[bool] = []
        self._kv_log_prior_main_om: list[float] = []
        self._kv_log_count: int = 0
        self._kv_log_complete: bool = True
        self._kv_log_keys_norm_cache: torch.Tensor | None = None
        self.geometry_fingerprint: str = ""

        if device is not None:
            self.to(device=device)

    @property
    def main_state(self) -> LatticeMemoryState:
        if self._main_state is None:
            dev = next(self.router.parameters()).device
            self._main_state = LatticeMemoryState.empty(
                self.config, device=dev, dtype=self._state_dtype
            )
        return self._main_state

    @main_state.setter
    def main_state(self, value: LatticeMemoryState) -> None:
        self._main_state = value

    @property
    def delta_state(self) -> LatticeMemoryState:
        if self._delta_state is None:
            dev = (
                self._main_state.device
                if self._main_state is not None
                else next(self.router.parameters()).device
            )
            self._delta_state = LatticeMemoryState.empty(
                self.config,
                device=dev,
                dtype=self._state_dtype,
                deep_table_size=self.config.effective_delta_table_size,
            )
        return self._delta_state

    @delta_state.setter
    def delta_state(self, value: LatticeMemoryState) -> None:
        self._delta_state = value

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        for opt_name in ("log_mass_tau", "sig_cos_tau"):
            opt_key = f"{prefix}{opt_name}"
            if opt_key in missing_keys:
                missing_keys.remove(opt_key)

    def _get_depth_idx_tensor(
        self, depths: tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        key = ("depth_idx", depths, device)
        cached = self._device_meta_cache.get(key)
        if cached is not None:
            return cached
        idx = torch.tensor(
            [self._depth_to_idx[d] for d in depths],
            device=device,
            dtype=torch.long,
        )
        self._device_meta_cache[key] = idx
        return idx

    def mass_tau_for_depths(
        self,
        depths: tuple[int, ...],
        device: torch.device,
    ) -> torch.Tensor:
        """Return positive per-depth half-saturation constants `tau_c = softplus(log_mass_tau[d])`."""
        if depths == self.config.dyadic_depths:
            vals: torch.Tensor = self.log_mass_tau
        else:
            idx = self._get_depth_idx_tensor(depths, self.log_mass_tau.device)
            vals = self.log_mass_tau.index_select(0, idx)
        return F.softplus(vals.to(device=device, dtype=torch.float32)).clamp_min(1e-6)

    def sig_tau_for_depths(
        self,
        depths: tuple[int, ...],
        device: torch.device,
    ) -> torch.Tensor:
        """Return per-depth signature-cosine abstention thresholds `(len(depths),)`."""
        if abs(float(self.config.signature_cos_threshold) - self._init_sig_cos_threshold) > 1e-7:
            return torch.full(
                (len(depths),),
                float(self.config.signature_cos_threshold),
                device=device,
                dtype=torch.float32,
            )
        if depths == self.config.dyadic_depths:
            vals: torch.Tensor = self.sig_cos_tau
        else:
            idx = self._get_depth_idx_tensor(depths, self.sig_cos_tau.device)
            vals = self.sig_cos_tau.index_select(0, idx)
        min_tau = min(0.15, max(0.01, float(self._init_sig_cos_threshold)))
        return vals.to(device=device, dtype=torch.float32).clamp(min_tau, 0.95)

    @property
    def num_records(self) -> int:
        """Total populated dense + deep + overflow entries across main and delta states."""
        if self._main_state is None and self._delta_state is None:
            return 0
        min_m = float(self.config.min_mass_threshold)
        total = 0
        if self._main_state is not None:
            total += (
                int((self._main_state.dense_mass > min_m).sum().item())
                + self._main_state.num_populated_deep_nodes
                + self._main_state.overflow_count
            )
        if self._delta_state is not None and self._delta_state.has_writes:
            total += (
                int((self._delta_state.dense_mass > min_m).sum().item())
                + self._delta_state.num_populated_deep_nodes
                + self._delta_state.overflow_count
            )
        return total

    @property
    def has_kv_log(self) -> bool:
        return self._kv_log_count > 0

    @property
    def has_complete_kv_log(self) -> bool:
        return bool(self._kv_log_complete and self._kv_log_count > 0)

    def _get_kv_log_keys_norm(self, *, device: torch.device | str | None = None) -> torch.Tensor | None:
        """Return cached unit-L2 normalized fp32 keys `(N_log, key_dim)` for fast exact matching."""
        if self._kv_log_count == 0 or not self._kv_log_keys:
            return None
        if self._kv_log_keys_norm_cache is None:
            k_cat = (
                self._kv_log_keys[0]
                if len(self._kv_log_keys) == 1
                else torch.cat(self._kv_log_keys, dim=0)
            )
            self._kv_log_keys_norm_cache = F.normalize(
                k_cat.to(device="cpu", dtype=torch.float32), dim=-1, eps=1e-8
            )
        if device is None:
            return self._kv_log_keys_norm_cache
        return self._kv_log_keys_norm_cache.to(device=device)

    def _purge_overflow_keys(
        self,
        state: LatticeMemoryState,
        keys: torch.Tensor,
        *,
        cos_threshold: float = 0.98,
    ) -> int:
        """Remove any overflow entries in `state` matching `keys` (`cos >= cos_threshold`)."""
        return state.purge_overflow_keys(keys, cos_threshold=cos_threshold)

    def _upsert_overflow_entries(
        self,
        state: LatticeMemoryState,
        keys: torch.Tensor,
        values: torch.Tensor,
        omegas: torch.Tensor,
        *,
        cos_threshold: float = 0.98,
    ) -> int:
        """Update matching overflow entries in-place or append genuinely new outliers."""
        return state.upsert_overflow(keys, values, omegas, cos_threshold=cos_threshold)

    def _layer_suppression_keys(self, *, device: torch.device) -> torch.Tensor | None:
        """Collect all normalized keys owned/written/suppressed by this layer."""
        parts: list[torch.Tensor] = []
        if self._main_state is not None:
            if self._main_state.overflow_count > 0:
                parts.append(
                    self._main_state.overflow_keys[: self._main_state.overflow_count].to(
                        device=device, dtype=torch.float32
                    )
                )
            if (
                self._main_state.suppressed_overflow_keys is not None
                and self._main_state.suppressed_overflow_keys.numel() > 0
            ):
                parts.append(
                    self._main_state.suppressed_overflow_keys.to(device=device, dtype=torch.float32)
                )
        if self._delta_state is not None and self._delta_state.has_writes:
            if self._delta_state.overflow_count > 0:
                parts.append(
                    self._delta_state.overflow_keys[: self._delta_state.overflow_count].to(
                        device=device, dtype=torch.float32
                    )
                )
            if (
                self._delta_state.suppressed_overflow_keys is not None
                and self._delta_state.suppressed_overflow_keys.numel() > 0
            ):
                parts.append(
                    self._delta_state.suppressed_overflow_keys.to(device=device, dtype=torch.float32)
                )
        kv_k = self._get_kv_log_keys_norm(device=device)
        if kv_k is not None and kv_k.numel() > 0:
            parts.append(kv_k)
        if not parts:
            return None
        if len(parts) == 1:
            return parts[0]
        return torch.cat(parts, dim=0)

    def _lookup_prior_kv_omegas(
        self,
        keys: torch.Tensor,
        *,
        cos_threshold: float = 0.98,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        """Find existing KV-log entries matching `keys` (`cos >= cos_threshold`).

        Returns `(prior_total_om, prior_main_om, prior_delta_om, matched_log_indices)` on `keys.device`.
        """
        n_in = int(keys.shape[0])
        dev = keys.device
        zero = torch.zeros((n_in,), device=dev, dtype=torch.float32)
        if n_in == 0 or self._kv_log_count == 0 or not self._kv_log_keys:
            return zero, zero.clone(), zero.clone(), []

        ex_norm = self._get_kv_log_keys_norm(device="cpu")
        if ex_norm is None or ex_norm.shape[0] == 0:
            return zero, zero.clone(), zero.clone(), []
        n_ex = ex_norm.shape[0]
        k_in_cpu = F.normalize(keys.detach().to(device="cpu", dtype=torch.float32), dim=-1, eps=1e-8)
        ex_om = (
            self._kv_log_omegas[0]
            if len(self._kv_log_omegas) == 1
            else torch.cat(self._kv_log_omegas, dim=0)
        )
        # Ensure parallel metadata lengths stay aligned.
        if len(self._kv_log_in_main) != n_ex:
            self._kv_log_in_main = [True] * n_ex
        if len(self._kv_log_prior_main_om) != n_ex:
            self._kv_log_prior_main_om = [0.0] * n_ex

        in_main_t = torch.tensor(self._kv_log_in_main, dtype=torch.bool)
        prior_m_t = torch.tensor(self._kv_log_prior_main_om, dtype=torch.float32)
        main_contrib = torch.where(in_main_t, ex_om, prior_m_t)
        delta_contrib = torch.where(in_main_t, torch.zeros_like(ex_om), ex_om)

        thr = float(cos_threshold)
        prior_main = torch.zeros((n_in,), dtype=torch.float32)
        prior_delta = torch.zeros((n_in,), dtype=torch.float32)
        matched_mask = torch.zeros((n_ex,), dtype=torch.bool)

        for s in range(0, n_in, 1024):
            e = min(n_in, s + 1024)
            sims = k_in_cpu[s:e] @ ex_norm.transpose(0, 1)  # (chunk, n_ex)
            hit = sims >= thr
            if bool(hit.any().item()):
                hit_f = hit.to(torch.float32)
                prior_main[s:e] = hit_f @ main_contrib
                prior_delta[s:e] = hit_f @ delta_contrib
                matched_mask |= hit.any(dim=0)

        matched_indices = matched_mask.nonzero(as_tuple=False).squeeze(-1).tolist()
        prior_total = prior_main + prior_delta
        return (
            prior_total.to(device=dev),
            prior_main.to(device=dev),
            prior_delta.to(device=dev),
            matched_indices,
        )

    def _upsert_kv_log(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        omegas: torch.Tensor,
        *,
        in_main: bool = False,
        source_ids: list[str] | None = None,
        steps: list[int] | None = None,
        cos_threshold: float = 0.98,
        deduplicate_existing: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Upsert `(keys, values, omegas)` into the lossless CPU replay log, replacing stale matches.

        Returns `(prior_total_om, prior_main_om, prior_delta_om)` on `keys.device` for anchor release.
        """
        n = int(keys.shape[0])
        dev = keys.device
        zero = torch.zeros((n,), device=dev, dtype=torch.float32)
        if n == 0:
            return zero, zero.clone(), zero.clone()

        if deduplicate_existing and self._kv_log_count > 0:
            prior_total, prior_main, prior_delta, matched_idx = self._lookup_prior_kv_omegas(
                keys, cos_threshold=cos_threshold
            )
            if matched_idx:
                n_ex = self._kv_log_count
                keep = torch.ones((n_ex,), dtype=torch.bool)
                keep[matched_idx] = False
                k_all = (
                    self._kv_log_keys[0]
                    if len(self._kv_log_keys) == 1
                    else torch.cat(self._kv_log_keys, dim=0)
                )
                v_all = (
                    self._kv_log_values[0]
                    if len(self._kv_log_values) == 1
                    else torch.cat(self._kv_log_values, dim=0)
                )
                o_all = (
                    self._kv_log_omegas[0]
                    if len(self._kv_log_omegas) == 1
                    else torch.cat(self._kv_log_omegas, dim=0)
                )
                keep_list = keep.tolist()
                if bool(keep.any().item()):
                    self._kv_log_keys = [k_all[keep].clone()]
                    self._kv_log_values = [v_all[keep].clone()]
                    self._kv_log_omegas = [o_all[keep].clone()]
                    self._kv_log_source_ids = [
                        s for s, flag in zip(self._kv_log_source_ids, keep_list, strict=True) if flag
                    ]
                    self._kv_log_steps = [
                        s for s, flag in zip(self._kv_log_steps, keep_list, strict=True) if flag
                    ]
                    self._kv_log_in_main = [
                        f for f, flag in zip(self._kv_log_in_main, keep_list, strict=True) if flag
                    ]
                    self._kv_log_prior_main_om = [
                        p
                        for p, flag in zip(self._kv_log_prior_main_om, keep_list, strict=True)
                        if flag
                    ]
                    self._kv_log_count = int(keep.sum().item())
                else:
                    self._kv_log_keys.clear()
                    self._kv_log_values.clear()
                    self._kv_log_omegas.clear()
                    self._kv_log_source_ids.clear()
                    self._kv_log_steps.clear()
                    self._kv_log_in_main.clear()
                    self._kv_log_prior_main_om.clear()
                    self._kv_log_count = 0
        else:
            prior_total, prior_main, prior_delta = zero, zero.clone(), zero.clone()

        self._kv_log_keys.append(keys.detach().to(device="cpu", dtype=torch.float16).clone())
        self._kv_log_values.append(values.detach().to(device="cpu", dtype=torch.float16).clone())
        self._kv_log_omegas.append(omegas.detach().to(device="cpu", dtype=torch.float32).clone())
        if source_ids is not None and len(source_ids) == n:
            self._kv_log_source_ids.extend(str(s) for s in source_ids)
        else:
            self._kv_log_source_ids.extend([""] * n)
        if steps is not None and len(steps) == n:
            self._kv_log_steps.extend(int(s) for s in steps)
        else:
            self._kv_log_steps.extend([-1] * n)
        self._kv_log_in_main.extend([bool(in_main)] * n)
        if in_main:
            self._kv_log_prior_main_om.extend([0.0] * n)
        else:
            self._kv_log_prior_main_om.extend(prior_main.detach().cpu().tolist())
        self._kv_log_count += n
        self._kv_log_keys_norm_cache = None
        return prior_total, prior_main, prior_delta

    def _mark_kv_log_compacted(self) -> None:
        """Mark all entries in `_kv_log` as committed into `main_state`."""
        self._kv_log_in_main = [True] * self._kv_log_count
        self._kv_log_prior_main_om = [0.0] * self._kv_log_count

    def _decay_main_kv_log_omegas(self, factor: float) -> None:
        """Scale tracked main-state omegas by `factor` to stay aligned with `main_state.decay_mass_`."""
        f = float(factor)
        if f == 1.0 or self._kv_log_count == 0 or not self._kv_log_omegas:
            return
        o_all = (
            self._kv_log_omegas[0]
            if len(self._kv_log_omegas) == 1
            else torch.cat(self._kv_log_omegas, dim=0)
        )
        n_ex = o_all.shape[0]
        if len(self._kv_log_in_main) != n_ex:
            self._kv_log_in_main = [True] * n_ex
        if len(self._kv_log_prior_main_om) != n_ex:
            self._kv_log_prior_main_om = [0.0] * n_ex
        in_main_t = torch.tensor(self._kv_log_in_main, dtype=torch.bool)
        o_all = torch.where(in_main_t, o_all * f, o_all)
        self._kv_log_omegas = [o_all]
        self._kv_log_prior_main_om = [p * f for p in self._kv_log_prior_main_om]

    def append_kv_log(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        omegas: torch.Tensor,
        *,
        source_ids: list[str] | None = None,
        steps: list[int] | None = None,
        in_main: bool = True,
        deduplicate: bool = True,
    ) -> None:
        """Append/upsert raw `(keys, values, omegas)` into the compact lossless CPU replay log."""
        self._upsert_kv_log(
            keys,
            values,
            omegas,
            in_main=in_main,
            source_ids=source_ids,
            steps=steps,
            deduplicate_existing=deduplicate,
        )

    def get_kv_log(
        self,
        *,
        device: torch.device | str | None = None,
        excluded_source_ids: set[str] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Return concatenated `(keys, values, omegas)` from the replay log (optionally excluding sources)."""
        if self._kv_log_count == 0 or not self._kv_log_keys:
            return None
        dev = (
            (self._main_state.device if self._main_state is not None else self.sig_proj.device)
            if device is None
            else torch.device(device)
        )
        k_all = torch.cat(self._kv_log_keys, dim=0).to(device=dev, dtype=torch.float32)
        v_all = torch.cat(self._kv_log_values, dim=0).to(device=dev, dtype=torch.float32)
        o_all = torch.cat(self._kv_log_omegas, dim=0).to(device=dev, dtype=torch.float32)
        if excluded_source_ids and len(self._kv_log_source_ids) == k_all.shape[0]:
            keep = torch.tensor(
                [sid not in excluded_source_ids for sid in self._kv_log_source_ids],
                device=dev,
                dtype=torch.bool,
            )
            if not keep.all():
                k_all = k_all[keep]
                v_all = v_all[keep]
                o_all = o_all[keep]
                if k_all.shape[0] == 0:
                    return None
        return k_all, v_all, o_all

    def clear_kv_log(self) -> None:
        """Clear the raw KV replay log (e.g. after direct free-optimization of lattice nodes)."""
        self._kv_log_keys.clear()
        self._kv_log_values.clear()
        self._kv_log_omegas.clear()
        self._kv_log_source_ids.clear()
        self._kv_log_steps.clear()
        self._kv_log_in_main.clear()
        self._kv_log_prior_main_om.clear()
        self._kv_log_count = 0
        self._kv_log_keys_norm_cache = None
        if (self._main_state is not None and self._main_state.has_writes) or (
            self._delta_state is not None and self._delta_state.has_writes
        ):
            self._kv_log_complete = False

    def clone_lattice(self, *, share_router: bool = True) -> DifferentiableLatticeMemory:
        """Return a copy of this lattice with independent mutable main/delta states."""
        has_state = self._main_state is not None or self._delta_state is not None
        dev = self._main_state.device if self._main_state is not None else self.sig_proj.device
        st_dtype = self._main_state.dtype if self._main_state is not None else self._state_dtype
        cloned = DifferentiableLatticeMemory(
            config=LatticeConfig.from_dict(self.config.to_dict()),
            router=self.router if share_router else None,
            device=dev,
            dtype=st_dtype,
            allocate_state=has_state,
        )
        if share_router:
            cloned.val_down = self.val_down
            cloned.val_up = self.val_up
            cloned.sig_proj.copy_(self.sig_proj)
            cloned.log_mass_tau.data.copy_(self.log_mass_tau.data)
            cloned.sig_cos_tau.data.copy_(self.sig_cos_tau.data)
        else:
            cloned.load_state_dict(self.state_dict(), strict=True)
        if self._main_state is not None:
            cloned.main_state = self._main_state.clone()
        if self._delta_state is not None:
            cloned.delta_state = self._delta_state.clone()
        cloned.geometry_fingerprint = self.geometry_fingerprint
        cloned._delta_keys_buf = [t.clone() for t in self._delta_keys_buf]
        cloned._delta_vals_buf = [t.clone() for t in self._delta_vals_buf]
        cloned._delta_omegas_buf = [t.clone() for t in self._delta_omegas_buf]
        cloned._delta_buf_count = self._delta_buf_count
        cloned._delta_buf_residualized = self._delta_buf_residualized
        cloned._kv_log_keys = [t.clone() for t in self._kv_log_keys]
        cloned._kv_log_values = [t.clone() for t in self._kv_log_values]
        cloned._kv_log_omegas = [t.clone() for t in self._kv_log_omegas]
        cloned._kv_log_source_ids = list(self._kv_log_source_ids)
        cloned._kv_log_steps = list(self._kv_log_steps)
        cloned._kv_log_in_main = list(self._kv_log_in_main)
        cloned._kv_log_prior_main_om = list(self._kv_log_prior_main_om)
        cloned._kv_log_count = self._kv_log_count
        cloned._kv_log_complete = self._kv_log_complete
        cloned._kv_log_keys_norm_cache = None
        return cloned

    @torch.no_grad()
    def apply_drift_coupled_decay(
        self,
        probe_keys: torch.Tensor,
        prev_paths: torch.Tensor | None,
        drift_coeff: float = 2.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Apply depth-graded drift-coupled decay + dead-slot reclamation.

        Measures actual path drift `delta_p = (curr_paths - prev_paths).abs().sum(-1).mean()`
        on `probe_keys`, decays each depth `d` by `gamma_d = exp(-drift_coeff * d * delta_p)`
        (so deep specific layers shed stale entries rapidly while router/keys move, shallow
        general layers persist, and `gamma_d -> 1.0` automatically when the router freezes),
        and reclaims any deep hash-table slot whose decayed mass drops below `min_mass_threshold`.
        """
        dev = self._main_state.device if self._main_state is not None else self.sig_proj.device
        p_keys = probe_keys.reshape(-1, self.config.key_dim).to(device=dev, dtype=torch.float32)
        if p_keys.shape[0] == 0:
            empty = torch.empty(
                (0, self.config.num_heads, self.config.num_paths_per_head, self.config.simplex_dim),
                device=dev,
                dtype=torch.float32,
            )
            return empty, {
                "delta_p": 0.0,
                "reclaimed_slots": 0.0,
                "min_gamma": 1.0,
                "max_gamma": 1.0,
                **{f"gamma_d{d}": 1.0 for d in self.config.dyadic_depths},
            }

        max_stage = (
            3
            if any(d > 16 for d in self.config.dyadic_depths)
            else (2 if any(d > 4 for d in self.config.dyadic_depths) else 1)
        )
        h_paths = self.router.sample_hierarchical_paths(
            p_keys, stochastic=False, max_stage=max_stage
        )
        # Use finest active stage path (depends on Stage 1, 2, and 3) with shape (N, H, P, k).
        curr_paths = h_paths.for_depth(self.config.dyadic_depths[-1]).detach().to(torch.float32).clone()

        if prev_paths is None:
            return curr_paths, {
                "delta_p": 0.0,
                "reclaimed_slots": 0.0,
                "min_gamma": 1.0,
                "max_gamma": 1.0,
                **{f"gamma_d{d}": 1.0 for d in self.config.dyadic_depths},
            }

        prev_t = prev_paths.to(device=dev, dtype=torch.float32)
        delta_p = float((curr_paths - prev_t).abs().sum(dim=-1).mean().item())
        coeff = max(0.0, float(drift_coeff))
        min_m = float(self.config.min_mass_threshold)

        if delta_p <= 0.0 or coeff <= 0.0:
            return curr_paths, {
                "delta_p": delta_p,
                "reclaimed_slots": 0.0,
                "min_gamma": 1.0,
                "max_gamma": 1.0,
                **{f"gamma_d{d}": 1.0 for d in self.config.dyadic_depths},
            }

        gammas: dict[int, float] = {}
        reclaimed = 0
        states: list[LatticeMemoryState] = []
        if self._main_state is not None:
            states.append(self._main_state)
        if self._delta_state is not None and self._delta_state.has_writes:
            states.append(self._delta_state)

        for d_idx, d in enumerate(self.config.dyadic_depths):
            gamma_d = math.exp(-coeff * float(d) * delta_p) if (coeff > 0.0 and delta_p > 0.0) else 1.0
            gammas[d] = gamma_d
            if gamma_d == 1.0:
                continue
            for st in states:
                if d <= self.config.dense_max_depth:
                    offset, cnt = self._dense_layout[d]
                    sl = slice(offset, offset + cnt)
                    # Decay ONLY precision/mass & mass-weighted stats — NEVER shrink stored values!
                    st.dense_mass[:, sl].mul_(gamma_d)
                    st.dense_signatures[:, sl].mul_(gamma_d)
                    st.dense_conflict[:, sl].mul_(gamma_d)
                    dead_dense = (st.dense_mass[:, sl] > 0.0) & (st.dense_mass[:, sl] < min_m)
                    if dead_dense.any():
                        st.dense_values[:, sl][dead_dense] = 0
                        st.dense_mass[:, sl][dead_dense] = 0
                        st.dense_signatures[:, sl][dead_dense] = 0
                        st.dense_conflict[:, sl][dead_dense] = 0
                else:
                    mask_d = (st.deep_packed_coords != -1) & (st.deep_depth_idx == d_idx)
                    if mask_d.any():
                        # Decay ONLY precision/mass & mass-weighted stats — NEVER shrink stored values!
                        st.deep_mass[mask_d] = st.deep_mass[mask_d] * gamma_d
                        st.deep_signatures[mask_d] = st.deep_signatures[mask_d] * gamma_d
                        st.deep_conflict[mask_d] = st.deep_conflict[mask_d] * gamma_d

        # Reclaim any deep hash-table slot whose decayed mass dropped below min_mass_threshold,
        # and decay overflow weights consistently with the finest active depth.
        finest_gamma = gammas.get(self.config.dyadic_depths[-1], 1.0)
        for st in states:
            if finest_gamma != 1.0 and st.overflow_count > 0:
                st.overflow_omegas[: st.overflow_count].mul_(finest_gamma)
            dead_deep = (st.deep_packed_coords != -1) & (st.deep_mass < min_m)
            if dead_deep.any():
                reclaimed += int(dead_deep.sum().item())
                st.deep_packed_coords[dead_deep] = -1
                st.deep_depth_idx[dead_deep] = -1
                st.deep_values[dead_deep] = 0
                st.deep_mass[dead_deep] = 0
                st.deep_signatures[dead_deep] = 0
                st.deep_conflict[dead_deep] = 0

        min_g = min(gammas.values()) if gammas else 1.0
        max_g = max(gammas.values()) if gammas else 1.0
        metrics = {
            "delta_p": delta_p,
            "reclaimed_slots": float(reclaimed),
            "min_gamma": min_g,
            "max_gamma": max_g,
            **{f"gamma_d{d}": g for d, g in gammas.items()},
        }
        return curr_paths, metrics

    def to(self, *args: Any, **kwargs: Any) -> DifferentiableLatticeMemory:  # type: ignore[override]
        super().to(*args, **kwargs)
        dev = self.sig_proj.device
        if self._main_state is not None:
            self._main_state = self._main_state.to(device=dev)
        if self._delta_state is not None:
            self._delta_state = self._delta_state.to(device=dev)
        return self

    def compute_signature(self, keys: torch.Tensor) -> torch.Tensor:
        """Project keys `(..., key_dim)` to compact unit-L2 signatures `(..., signature_dim)`."""
        with _disable_autocast(keys.device):
            k_norm = F.normalize(keys.to(torch.float32), dim=-1, eps=1e-8)
            proj = self.sig_proj.to(device=k_norm.device, dtype=torch.float32)
            sig = F.linear(k_norm, proj)
            return F.normalize(sig, dim=-1, eps=1e-8)

    def _lift_signature_to_prototype(self, sigs: torch.Tensor) -> torch.Tensor:
        """Lift normalized signatures `(..., d_sig)` back to unit-L2 prototype keys `(..., key_dim)`."""
        with _disable_autocast(sigs.device):
            proj = self.sig_proj.to(device=sigs.device, dtype=torch.float32)
            proto = sigs.to(torch.float32) @ proj  # (..., key_dim)
            norm = (proto.pow(2).sum(dim=-1, keepdim=True) + 1e-16).sqrt()
            return torch.where(norm > 1e-7, proto / norm, torch.zeros_like(proto))

    def _project_down(self, values: torch.Tensor) -> torch.Tensor:
        if isinstance(self.val_down, nn.Linear):
            return self.val_down(values.to(self.val_down.weight.dtype))
        return values

    def _project_up(self, values: torch.Tensor) -> torch.Tensor:
        if isinstance(self.val_up, nn.Linear):
            return self.val_up(values.to(self.val_up.weight.dtype))
        return values

    # --- Internal low-level level evaluation ---

    def _gather_vertex_stats_on_state(
        self,
        state: LatticeMemoryState,
        verts: torch.Tensor,
        depth: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather per-vertex `(val, mass, sig_sum, conflict)` of shape `(N, H, P, V, ...)`."""
        n_q, n_h, n_p, n_v, k = verts.shape
        device = verts.device
        h_idx = torch.arange(n_h, device=device, dtype=torch.long).view(1, n_h, 1, 1)
        h_idx_exp = h_idx.expand(n_q, n_h, n_p, n_v)

        if depth <= self.config.dense_max_depth:
            offset, _ = self._dense_layout[depth]
            ranks = combinatorial_rank(verts, depth, k, self.binom_table) + offset
            node_val = state.dense_values[h_idx_exp, ranks].to(torch.float32)
            node_mass = state.dense_mass[h_idx_exp, ranks]
            node_sig = state.dense_signatures[h_idx_exp, ranks]
            node_conf = state.dense_conflict[h_idx_exp, ranks]
            return node_val, node_mass, node_sig, node_conf

        d_idx = self._depth_to_idx[depth]
        packed = pack_lattice_coords(verts, d_idx)
        slots, found = state.lookup_deep(packed, h_idx_exp, self.config.max_probe_steps)
        f_f = found.to(torch.float32)
        node_val = state.deep_values[h_idx_exp, slots].to(torch.float32) * f_f.unsqueeze(-1)
        node_mass = state.deep_mass[h_idx_exp, slots] * f_f
        node_sig = state.deep_signatures[h_idx_exp, slots] * f_f.unsqueeze(-1)
        node_conf = state.deep_conflict[h_idx_exp, slots] * f_f
        return node_val, node_mass, node_sig, node_conf

    def _eval_level_on_states(
        self,
        states_with_weights: list[tuple[LatticeMemoryState, float]],
        paths: torch.Tensor,
        path_weights: torch.Tensor,
        depth: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate one depth across an arbitrary linear combination of states at the vertex level.

        Accumulates `sum_i w_i * node_stats_i` per lattice vertex BEFORE validity masking,
        making multi-layer linear composition and negative unlearning layers exact and
        bit-for-bit aligned with `materialize()`.
        """
        verts, bary_w = kuhn_barycentric_triangulate(paths, depth)  # (N, H, P, V, k), (N, H, P, V)
        comb_w = (path_weights.unsqueeze(-1) * bary_w).to(torch.float32)  # (N, H, P, V)

        st0, w0 = states_with_weights[0]
        nv, nm, ns, nc = self._gather_vertex_stats_on_state(st0, verts, depth)
        if w0 != 1.0:
            nv = nv * w0
            nm = nm * w0
            ns = ns * w0
            nc = nc * w0

        for st_i, w_i in states_with_weights[1:]:
            if w_i == 0.0:
                continue
            v_i, m_i, s_i, c_i = self._gather_vertex_stats_on_state(st_i, verts, depth)
            if w_i == 1.0:
                nv = nv + v_i
                nm = nm + m_i
                ns = ns + s_i
                nc = nc + c_i
            else:
                nv = nv + w_i * v_i
                nm = nm + w_i * m_i
                ns = ns + w_i * s_i
                nc = nc + w_i * c_i

        nm = nm.clamp_min(0.0)
        nc = nc.clamp_min(0.0)
        valid = nm > self.config.min_mass_threshold
        w_eff = comb_w * valid.to(torch.float32)
        val_h = (nv * w_eff.unsqueeze(-1)).sum(dim=(2, 3))
        mass_h = (nm * w_eff).sum(dim=(2, 3))
        sig_sum_h = (ns * w_eff.unsqueeze(-1)).sum(dim=(2, 3))
        conflict_h = (nc * w_eff).sum(dim=(2, 3))
        return val_h, mass_h, sig_sum_h, conflict_h

    def _active_states_with_weights(self, weight: float = 1.0) -> list[tuple[LatticeMemoryState, float]]:
        out: list[tuple[LatticeMemoryState, float]] = [(self.main_state, weight)]
        if self._delta_state is not None and self._delta_state.has_writes:
            out.append((self._delta_state, weight))
        return out

    def _eval_level_combined(
        self,
        paths: torch.Tensor,
        path_weights: torch.Tensor,
        depth: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate one depth across `main_state` (+ `delta_state` if populated)."""
        return self._eval_level_on_states(
            self._active_states_with_weights(1.0), paths, path_weights, depth
        )

    def _query_overflow_states_full(
        self,
        states_with_weights: list[tuple[LatticeMemoryState, float]],
        keys_flat: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        state_suppression_keys: list[torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Query strict exact overflow caches across `(state, weight)` pairs with layer suppression.

        - Strict linear cosine ramp `0.98 -> 0.995` (`0.0` below `0.98`) eliminates false neighbor hits.
        - Later layers (both positive session updates and negative unlearning layers) suppress
          stale overflow entries in earlier read-only layers without mutating them.

        Returns `(matched_vals, gate, matched_keys)` of shapes `(N, D_payload)`, `(N, 1)`, `(N, key_dim)`.
        """
        n_q = keys_flat.shape[0]
        dev = keys_flat.device
        d_payload = self.config.shared_payload_dim
        zero_vals = torch.zeros((n_q, d_payload), device=dev, dtype=torch.float32)
        zero_gate = torch.zeros((n_q, 1), device=dev, dtype=torch.float32)
        zero_keys = torch.zeros((n_q, self.config.key_dim), device=dev, dtype=torch.float32)
        if n_q == 0 or not states_with_weights:
            return zero_vals, zero_gate, zero_keys

        if not any(w_i > 0.0 and st.overflow_count > 0 for st, w_i in states_with_weights):
            return zero_vals, zero_gate, zero_keys

        q_norm = F.normalize(keys_flat.to(torch.float32), dim=-1, eps=1e-8)
        high = min(0.9999, max(0.985, float(self.config.overflow_match_cos)))
        low = max(0.98, high - 0.015)
        suppress_cos = 0.98

        suppressed = torch.zeros(n_q, device=dev, dtype=torch.bool)
        matched_any = torch.zeros(n_q, device=dev, dtype=torch.bool)
        best_gate = torch.zeros(n_q, device=dev, dtype=torch.float32)
        best_vals = torch.zeros((n_q, d_payload), device=dev, dtype=torch.float32)
        best_keys = torch.zeros((n_q, self.config.key_dim), device=dev, dtype=torch.float32)

        def _match_keys_mask(k_mat: torch.Tensor | None) -> torch.Tensor | None:
            if k_mat is None or k_mat.numel() == 0:
                return None
            k_m = k_mat.to(device=dev, dtype=torch.float32)
            m_rows = k_m.shape[0]
            if m_rows <= 2048:
                return (q_norm @ k_m.transpose(0, 1)).amax(dim=-1) >= suppress_cos
            hit = torch.zeros(n_q, device=dev, dtype=torch.bool)
            for s in range(0, m_rows, 2048):
                hit |= (q_norm @ k_m[s : s + 2048].transpose(0, 1)).amax(dim=-1) >= suppress_cos
            return hit

        n_st = len(states_with_weights)
        for idx in range(n_st - 1, -1, -1):
            st, w_i = states_with_weights[idx]
            extra_sup = (
                state_suppression_keys[idx]
                if (state_suppression_keys is not None and idx < len(state_suppression_keys))
                else None
            )

            if w_i > 0.0 and st.overflow_count > 0:
                eligible = (~suppressed) & (~matched_any)
                if bool(eligible.any().item()):
                    c = st.overflow_count
                    ovf_k = st.overflow_keys[:c].to(device=dev, dtype=torch.float32)
                    ovf_v = st.overflow_values[:c].to(device=dev, dtype=torch.float32) * float(w_i)
                    sims = q_norm @ ovf_k.transpose(0, 1)  # (N, c)
                    max_sim, b_idx = sims.max(dim=-1)
                    gate_i = ((max_sim - low) / max(high - low, 1e-4)).clamp(0.0, 1.0)
                    take = eligible & (gate_i > 0.0)
                    if bool(take.any().item()):
                        t_idx = take.nonzero(as_tuple=False).squeeze(-1)
                        b_sel = b_idx.index_select(0, t_idx)
                        best_gate.index_copy_(0, t_idx, gate_i.index_select(0, t_idx))
                        best_vals.index_copy_(0, t_idx, ovf_v.index_select(0, b_sel))
                        best_keys.index_copy_(0, t_idx, ovf_k.index_select(0, b_sel))
                        matched_any.index_fill_(0, t_idx, True)

            # Apply suppression from this layer to all EARLIER states (idx' < idx).
            if idx > 0 and w_i != 0.0:
                if w_i < 0.0 and st.overflow_count > 0:
                    m_ovf = _match_keys_mask(st.overflow_keys[: st.overflow_count])
                    if m_ovf is not None:
                        suppressed |= m_ovf
                if st.suppressed_overflow_keys is not None and st.suppressed_overflow_keys.numel() > 0:
                    m_sup = _match_keys_mask(st.suppressed_overflow_keys)
                    if m_sup is not None:
                        suppressed |= m_sup
                if extra_sup is not None and extra_sup.numel() > 0:
                    m_ext = _match_keys_mask(extra_sup)
                    if m_ext is not None:
                        suppressed |= m_ext

        if active_mask is not None:
            best_gate = best_gate * active_mask.to(torch.float32)
        return best_vals, best_gate.unsqueeze(-1), best_keys

    def _query_overflow_states(
        self,
        states_with_weights: list[tuple[LatticeMemoryState, float]],
        keys_flat: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        state_suppression_keys: list[torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Query exact overflow caches across a list of `(state, weight)` pairs."""
        matched_vals, gate, _ = self._query_overflow_states_full(
            states_with_weights,
            keys_flat,
            active_mask=active_mask,
            state_suppression_keys=state_suppression_keys,
        )
        return matched_vals, gate

    def _query_overflow(
        self,
        keys_flat: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._query_overflow_states(
            self._active_states_with_weights(1.0), keys_flat, active_mask=active_mask
        )

    def _raw_per_head_readout(
        self,
        keys_flat: torch.Tensor,
        *,
        stochastic: bool = False,
    ) -> torch.Tensor:
        """Return internal `(N, H, m)` un-gated raw sum across all depths (for writes/residuals)."""
        h_paths = self.router.sample_hierarchical_paths(keys_flat, stochastic=stochastic)
        n_q = keys_flat.shape[0]
        n_h = self.config.num_heads
        m = self.config.effective_value_dim
        total = torch.zeros((n_q, n_h, m), device=keys_flat.device, dtype=torch.float32)
        for d in self.config.dyadic_depths:
            val_h, _, _, _ = self._eval_level_combined(
                h_paths.for_depth(d), h_paths.path_weights, d
            )
            total = total + val_h
        return total

    # --- Uncollapsed Multi-Slot Readout with Iterative Deepening & 0 -> 0 Abstention ---

    def read_uncollapsed(
        self,
        keys: torch.Tensor,
        *,
        max_depth: int | None = None,
        iterative_deepening: bool = False,
        uncertainty: torch.Tensor | None = None,
        stochastic: bool = False,
    ) -> LatticeReadout:
        """Read uncollapsed `(depth, head_group)` slots with exact 0 -> 0 miss abstention.

        Supports Matryoshka depth truncation (`max_depth`) and conflict-driven
        iterative deepening (`iterative_deepening=True`: Tier 0 d<=4 -> Tier 1
        d in {8,16} -> Tier 2 d>=32 + overflow).
        """
        return self._read_uncollapsed_from_states(
            keys,
            self._active_states_with_weights(1.0),
            max_depth=max_depth,
            iterative_deepening=iterative_deepening,
            uncertainty=uncertainty,
            stochastic=stochastic,
        )

    def _read_uncollapsed_from_states(
        self,
        keys: torch.Tensor,
        states_with_weights: list[tuple[LatticeMemoryState, float]],
        *,
        max_depth: int | None = None,
        iterative_deepening: bool = False,
        uncertainty: torch.Tensor | None = None,
        stochastic: bool = False,
        state_suppression_keys: list[torch.Tensor | None] | None = None,
    ) -> LatticeReadout:
        """Core uncollapsed readout operating over an arbitrary linear combination of states."""
        orig_batch = keys.shape[:-1]
        keys_flat = keys.reshape(-1, self.config.key_dim)
        n_q = keys_flat.shape[0]
        dev = keys_flat.device
        n_h = self.config.num_heads
        m = self.config.effective_value_dim
        d_sig = self.config.signature_dim
        d_payload = self.config.shared_payload_dim

        active_depths = tuple(
            d for d in self.config.dyadic_depths if (max_depth is None or d <= max_depth)
        )
        if not active_depths:
            active_depths = (self.config.dyadic_depths[0],)
        n_d = len(active_depths)
        tiers = self.config.cumulative_tiers(active_depths)
        n_tiers = len(tiers)
        n_g = len(self._head_groups)
        k_slots = n_tiers * n_g

        depth_idx_t = torch.tensor(
            [label_d for label_d, _, _ in tiers for _ in range(n_g)], device=dev, dtype=torch.long
        )
        group_idx_t = torch.tensor(
            [g for _ in tiers for g in range(n_g)], device=dev, dtype=torch.long
        )

        if n_q == 0:
            return LatticeReadout(
                slot_values=torch.zeros((*orig_batch, k_slots, d_payload), device=dev),
                slot_signatures=torch.zeros((*orig_batch, k_slots, d_sig), device=dev),
                slot_prototypes=torch.zeros((*orig_batch, k_slots, self.config.key_dim), device=dev),
                scores=torch.zeros((*orig_batch, k_slots), device=dev),
                valid_mask=torch.zeros((*orig_batch, k_slots), device=dev, dtype=torch.bool),
                depth_indices=depth_idx_t,
                head_group_indices=group_idx_t,
                conflict_scores=torch.zeros((*orig_batch, k_slots), device=dev),
                reconstructed=torch.zeros((*orig_batch, d_payload), device=dev),
                depths_evaluated=(),
                stages_evaluated=(),
                tier_reached=torch.zeros(orig_batch, device=dev, dtype=torch.long),
                early_exit_fraction=1.0,
            )

        unc_flat: torch.Tensor | None = None
        if uncertainty is not None:
            unc_flat = uncertainty.reshape(-1).to(device=dev, dtype=torch.float32)

        # Stage 1 (Coarse: d <= 4) ALWAYS evaluated first; Stage 2 & Stage 3 routers are
        # lazily invoked ONLY if iterative deepening actually descends into Tier 1 / Tier 2!
        p_coarse, path_weights = self.router.sample_stage1(keys_flat, stochastic=stochastic)
        p_mid: torch.Tensor | None = None
        q_sigs = self.compute_signature(keys_flat)  # (N, d_sig)

        val_per_d = torch.zeros((n_d, n_q, n_h, m), device=dev, dtype=torch.float32)
        mass_per_d = torch.zeros((n_d, n_q, n_h), device=dev, dtype=torch.float32)
        sig_per_d = torch.zeros((n_d, n_q, n_h, d_sig), device=dev, dtype=torch.float32)
        conf_per_d = torch.zeros((n_d, n_q, n_h), device=dev, dtype=torch.float32)

        tier0_pos = [i for i, d in enumerate(active_depths) if d <= 4]
        tier1_pos = [i for i, d in enumerate(active_depths) if 4 < d <= 16]
        tier2_pos = [i for i, d in enumerate(active_depths) if d > 16]

        evaluated_depths: list[int] = []
        evaluated_stages: list[int] = [1]
        tier_reached = torch.zeros(n_q, device=dev, dtype=torch.long)
        dense_lookups = 0
        deep_lookups = 0
        n_pv_dense_base = self.config.num_heads * p_coarse.shape[2]

        # --- Tier 0 / Stage 1 (d <= 4, dense) ---
        for pos in tier0_pos:
            d = active_depths[pos]
            vh, mh, sh, ch = self._eval_level_on_states(
                states_with_weights, p_coarse, path_weights, d
            )
            val_per_d[pos] = vh
            mass_per_d[pos] = mh
            sig_per_d[pos] = sh
            conf_per_d[pos] = ch
            evaluated_depths.append(d)
            n_v = 1 if d == 0 else self.config.simplex_dim
            if d <= self.config.dense_max_depth:
                dense_lookups += n_q * n_pv_dense_base * n_v
            else:
                deep_lookups += n_q * n_pv_dense_base * n_v

        # Decide Tier 1 eligibility using the finest Tier 0 local level (e.g. d = 4)
        # so coarse heterogeneity does not poison local smooth neighborhoods!
        if not iterative_deepening:
            need_t1 = torch.ones(n_q, device=dev, dtype=torch.bool)
        elif tier0_pos:
            finest_t0 = tier0_pos[-1]
            t0_mass = mass_per_d[finest_t0]  # (N, H)
            t0_mean_mass = t0_mass.mean(dim=-1)  # (N,)
            t0_conf = torch.where(
                t0_mass > self.config.min_mass_threshold,
                conf_per_d[finest_t0] / t0_mass.clamp_min(1e-6),
                torch.zeros_like(t0_mass),
            )
            t0_conflict_score = t0_conf.mean(dim=-1)  # (N,) cross-head local conflict
            has_mass = t0_mean_mass > self.config.min_mass_threshold
            high_conflict = t0_conflict_score > self.config.conflict_tier1_threshold
            if unc_flat is not None:
                high_conflict = high_conflict | (unc_flat > self.config.conflict_tier1_threshold)
            need_t1 = has_mass & high_conflict
        else:
            need_t1 = torch.ones(n_q, device=dev, dtype=torch.bool)

        # --- Tier 1 / Stage 2 (4 < d <= 16) ---
        if tier1_pos:
            if not iterative_deepening:
                evaluated_stages.append(2)
                p_mid = self.router.sample_stage2(keys_flat, p_coarse, stochastic=stochastic)
                tier_reached = torch.ones(n_q, device=dev, dtype=torch.long)
                for pos in tier1_pos:
                    d = active_depths[pos]
                    vh, mh, sh, ch = self._eval_level_on_states(
                        states_with_weights, p_mid, path_weights, d
                    )
                    val_per_d[pos] = vh
                    mass_per_d[pos] = mh
                    sig_per_d[pos] = sh
                    conf_per_d[pos] = ch
                    evaluated_depths.append(d)
                    deep_lookups += n_q * n_pv_dense_base * self.config.simplex_dim
            elif bool(need_t1.any().item()):
                evaluated_stages.append(2)
                tier_reached = torch.where(need_t1, torch.ones_like(tier_reached), tier_reached)
                if bool(need_t1.all().item()):
                    p_mid = self.router.sample_stage2(keys_flat, p_coarse, stochastic=stochastic)
                    for pos in tier1_pos:
                        d = active_depths[pos]
                        vh, mh, sh, ch = self._eval_level_on_states(
                            states_with_weights, p_mid, path_weights, d
                        )
                        val_per_d[pos] = vh
                        mass_per_d[pos] = mh
                        sig_per_d[pos] = sh
                        conf_per_d[pos] = ch
                        evaluated_depths.append(d)
                        deep_lookups += n_q * n_pv_dense_base * self.config.simplex_dim
                else:
                    sub_idx = need_t1.nonzero(as_tuple=False).squeeze(-1)
                    n_sub = int(sub_idx.numel())
                    sub_k = keys_flat.index_select(0, sub_idx)
                    sub_p1 = p_coarse.index_select(0, sub_idx)
                    sub_p2 = self.router.sample_stage2(sub_k, sub_p1, stochastic=stochastic)
                    p_mid = p_coarse.clone()
                    p_mid[sub_idx] = sub_p2
                    sub_pw = path_weights.index_select(0, sub_idx)
                    for pos in tier1_pos:
                        d = active_depths[pos]
                        vh, mh, sh, ch = self._eval_level_on_states(
                            states_with_weights, sub_p2, sub_pw, d
                        )
                        val_per_d[pos, sub_idx] = vh
                        mass_per_d[pos, sub_idx] = mh
                        sig_per_d[pos, sub_idx] = sh
                        conf_per_d[pos, sub_idx] = ch
                        evaluated_depths.append(d)
                        deep_lookups += n_sub * n_pv_dense_base * self.config.simplex_dim

        # Decide Tier 2 eligibility (d > 16 + overflow) using finest Tier 1 level (e.g. d = 16).
        if not iterative_deepening:
            need_t2 = torch.ones(n_q, device=dev, dtype=torch.bool)
        else:
            ref_pos = tier1_pos if tier1_pos else tier0_pos
            if ref_pos:
                finest_ref = ref_pos[-1]
                ref_m = mass_per_d[finest_ref]  # (N, H)
                ref_mean_mass = ref_m.mean(dim=-1)
                ref_c = torch.where(
                    ref_m > self.config.min_mass_threshold,
                    conf_per_d[finest_ref] / ref_m.clamp_min(1e-6),
                    torch.zeros_like(ref_m),
                )
                ref_conflict = ref_c.mean(dim=-1)
                high_c2 = ref_conflict > self.config.conflict_tier2_threshold
                if unc_flat is not None:
                    high_c2 = high_c2 | (unc_flat > self.config.conflict_tier2_threshold)
                need_t2 = need_t1 & (ref_mean_mass > self.config.min_mass_threshold) & high_c2
            else:
                need_t2 = need_t1

        # --- Tier 2 / Stage 3 (d > 16 + overflow cache) ---
        if tier2_pos:
            if not iterative_deepening:
                if p_mid is None:
                    evaluated_stages.append(2)
                    p_mid = self.router.sample_stage2(keys_flat, p_coarse, stochastic=stochastic)
                evaluated_stages.append(3)
                p_deep = self.router.sample_stage3(
                    keys_flat, p_coarse, p_mid, stochastic=stochastic
                )
                tier_reached = torch.full((n_q,), 2, device=dev, dtype=torch.long)
                for pos in tier2_pos:
                    d = active_depths[pos]
                    vh, mh, sh, ch = self._eval_level_on_states(
                        states_with_weights, p_deep, path_weights, d
                    )
                    val_per_d[pos] = vh
                    mass_per_d[pos] = mh
                    sig_per_d[pos] = sh
                    conf_per_d[pos] = ch
                    evaluated_depths.append(d)
                    deep_lookups += n_q * n_pv_dense_base * self.config.simplex_dim
            elif bool(need_t2.any().item()):
                evaluated_stages.append(3)
                tier_reached = torch.where(
                    need_t2, torch.full_like(tier_reached, 2), tier_reached
                )
                if bool(need_t2.all().item()):
                    p2_use = (
                        p_mid
                        if p_mid is not None
                        else self.router.sample_stage2(keys_flat, p_coarse, stochastic=stochastic)
                    )
                    p_deep = self.router.sample_stage3(
                        keys_flat, p_coarse, p2_use, stochastic=stochastic
                    )
                    for pos in tier2_pos:
                        d = active_depths[pos]
                        vh, mh, sh, ch = self._eval_level_on_states(
                            states_with_weights, p_deep, path_weights, d
                        )
                        val_per_d[pos] = vh
                        mass_per_d[pos] = mh
                        sig_per_d[pos] = sh
                        conf_per_d[pos] = ch
                        evaluated_depths.append(d)
                        deep_lookups += n_q * n_pv_dense_base * self.config.simplex_dim
                else:
                    sub_idx = need_t2.nonzero(as_tuple=False).squeeze(-1)
                    n_sub = int(sub_idx.numel())
                    sub_k = keys_flat.index_select(0, sub_idx)
                    sub_p1 = p_coarse.index_select(0, sub_idx)
                    sub_p2 = (
                        p_mid.index_select(0, sub_idx)
                        if p_mid is not None
                        else self.router.sample_stage2(sub_k, sub_p1, stochastic=stochastic)
                    )
                    sub_p3 = self.router.sample_stage3(sub_k, sub_p1, sub_p2, stochastic=stochastic)
                    sub_pw = path_weights.index_select(0, sub_idx)
                    for pos in tier2_pos:
                        d = active_depths[pos]
                        vh, mh, sh, ch = self._eval_level_on_states(
                            states_with_weights, sub_p3, sub_pw, d
                        )
                        val_per_d[pos, sub_idx] = vh
                        mass_per_d[pos, sub_idx] = mh
                        sig_per_d[pos, sub_idx] = sh
                        conf_per_d[pos, sub_idx] = ch
                        evaluated_depths.append(d)
                        deep_lookups += n_sub * n_pv_dense_base * self.config.simplex_dim

        # --- Signature Cosine Match & Exact 0 -> 0 Miss Abstention ---
        populated = mass_per_d > self.config.min_mass_threshold  # (n_d, N, H)
        sig_norm = sig_per_d.norm(dim=-1, keepdim=True)
        sig_unit = torch.where(
            populated.unsqueeze(-1) & (sig_norm > 1e-8),
            sig_per_d / sig_norm.clamp_min(1e-8),
            torch.zeros_like(sig_per_d),
        )
        cos_per_d = (sig_unit * q_sigs.view(1, n_q, 1, d_sig)).sum(dim=-1)  # (n_d, N, H)
        cos_per_d = torch.where(populated, cos_per_d, torch.zeros_like(cos_per_d))

        sig_tau_d = self.sig_tau_for_depths(active_depths, dev).view(n_d, 1, 1)
        sig_tau_scalar = sig_tau_d.mean()
        denom_d = (1.0 - sig_tau_d).clamp_min(1e-6)
        denom_s = (1.0 - sig_tau_scalar).clamp_min(1e-6)
        best_cos_h = cos_per_d.amax(dim=0)  # (N, H)
        any_pop_h = populated.any(dim=0)  # (N, H)
        consensus_cos = best_cos_h.mean(dim=-1, keepdim=True)  # (N, 1)
        consensus_ok = (consensus_cos > sig_tau_scalar).to(torch.float32)  # (N, 1) exact 0 on OOD!
        raw_q_gate = (F.relu(best_cos_h - sig_tau_scalar) / denom_s).clamp(0.0, 1.0)
        query_gate_h = (
            ((1.25 * raw_q_gate) / (raw_q_gate + 0.25))
            * any_pop_h.to(torch.float32)
            * consensus_ok
        )

        raw_l_gate = (F.relu(cos_per_d - sig_tau_d) / denom_d).clamp(0.0, 1.0)
        local_sig_gate = ((1.25 * raw_l_gate) / (raw_l_gate + 0.25)) * consensus_ok.unsqueeze(0)
        mass_tau = self.mass_tau_for_depths(active_depths, dev).view(n_d, 1, 1)
        mass_gate = mass_per_d / (mass_per_d + mass_tau)
        mass_gate = torch.where(populated, mass_gate, torch.zeros_like(mass_gate))
        is_shallow = torch.tensor(
            [d <= 2 for d in active_depths], device=dev, dtype=torch.bool
        ).view(n_d, 1, 1)
        eff_sig_gate = torch.where(
            is_shallow,
            torch.maximum(local_sig_gate, query_gate_h.unsqueeze(0)),
            local_sig_gate,
        )
        conf_gate_dh = (mass_gate * eff_sig_gate) * populated.to(torch.float32)  # (n_d, N, H)

        conflict_var_dh = torch.where(
            populated,
            conf_per_d / mass_per_d.clamp_min(1e-6),
            torch.zeros_like(conf_per_d),
        )

        # Exact multi-scale reconstruction across evaluated depths & heads (smoothly gated for
        # 0 -> 0 blank/near-blank/OOD abstention while keeping exact 1.0 full amplitude when confident).
        head_sum = val_per_d.sum(dim=0)  # (N, H, m)
        head_match_mask = (query_gate_h > 0.0).to(torch.float32)  # (N, H)
        head_conf_h = conf_gate_dh.amax(dim=0)  # (N, H)
        head_gate_h = (head_conf_h / 0.05).clamp(0.0, 1.0) * head_match_mask
        head_gate_sum = head_gate_h.sum(dim=-1, keepdim=True)  # (N, 1)
        overall_gate = head_gate_h.amax(dim=-1, keepdim=True)  # (N, 1)
        reconstructed_int = (
            (head_sum * head_gate_h.unsqueeze(-1)).sum(dim=1)
            / head_gate_sum.clamp_min(1e-6)
        ) * overall_gate
        reconstructed = self._project_up(reconstructed_int).to(torch.float32)

        # --- Cumulative Matryoshka Multi-Scale Tier Assembly & Head-Group Slots ---
        tier_vals_list: list[torch.Tensor] = []
        tier_sigs_list: list[torch.Tensor] = []
        tier_scores_list: list[torch.Tensor] = []
        tier_confs_list: list[torch.Tensor] = []
        for t_idx, (_label_d, pos_cum, pos_new) in enumerate(tiers):
            v_t = val_per_d[pos_cum].sum(dim=0)  # (N, H, m) COMPLETE cumulative readout
            cum_conf_t = conf_gate_dh[pos_cum].amax(dim=0)  # (N, H)
            if n_tiers > 1:
                if t_idx == n_tiers - 1:
                    bonus_t = 0.30
                elif t_idx > 0:
                    bonus_t = 0.12 * (float(t_idx) / float(max(1, n_tiers - 2)))
                else:
                    bonus_t = 0.0
                if t_idx > 0:
                    new_conf_t = conf_gate_dh[pos_new].amax(dim=0)
                    has_new_t = new_conf_t / (new_conf_t + 0.05)
                    score_t = (0.70 + bonus_t * has_new_t) * cum_conf_t
                else:
                    score_t = 0.70 * cum_conf_t
            else:
                score_t = cum_conf_t
            w_sig = conf_gate_dh[pos_cum]  # (len_cum, N, H)
            sig_t = (sig_unit[pos_cum] * w_sig.unsqueeze(-1)).sum(dim=0)  # (N, H, d_sig)
            w_sum = w_sig.sum(dim=0)
            conf_t = torch.where(
                w_sum > 0.0,
                (conflict_var_dh[pos_cum] * w_sig).sum(dim=0) / w_sum.clamp_min(1e-6),
                torch.zeros_like(w_sum),
            )
            tier_vals_list.append(v_t)
            tier_sigs_list.append(sig_t)
            tier_scores_list.append(score_t)
            tier_confs_list.append(conf_t)

        val_per_tier = torch.stack(tier_vals_list, dim=0)  # (n_tiers, N, H, m)
        sig_per_tier = torch.stack(tier_sigs_list, dim=0)  # (n_tiers, N, H, d_sig)
        score_per_tier = torch.stack(tier_scores_list, dim=0)  # (n_tiers, N, H)
        conf_per_tier = torch.stack(tier_confs_list, dim=0)  # (n_tiers, N, H)

        # Vectorized zero-allocation head-group aggregation into (tier, head_group) slots.
        g_mat = self._head_group_matrix.to(device=dev, dtype=torch.float32)  # (G, H)
        slot_vals_int = torch.einsum("gh,tnhm->ntgm", g_mat, val_per_tier).reshape(n_q, k_slots, m)
        slot_sigs_raw = torch.einsum("gh,tnhd->ntgd", g_mat, sig_per_tier).reshape(
            n_q, k_slots, d_sig
        )
        slot_scores = torch.einsum("gh,tnh->ntg", g_mat, score_per_tier).reshape(n_q, k_slots)
        slot_confs = torch.einsum("gh,tnh->ntg", g_mat, conf_per_tier).reshape(n_q, k_slots)

        valid_mask = slot_scores > 0.0
        slot_val_gate = (slot_scores / 0.05).clamp(0.0, 1.0).unsqueeze(-1)
        slot_vals_int = torch.where(
            valid_mask.unsqueeze(-1),
            slot_vals_int * slot_val_gate,
            torch.zeros_like(slot_vals_int),
        )
        slot_vals = self._project_up(slot_vals_int).to(torch.float32)
        slot_vals = torch.where(valid_mask.unsqueeze(-1), slot_vals, torch.zeros_like(slot_vals))
        slot_sigs = torch.where(
            valid_mask.unsqueeze(-1),
            F.normalize(slot_sigs_raw, dim=-1, eps=1e-8),
            torch.zeros_like(slot_sigs_raw),
        )
        slot_confs = torch.where(valid_mask, slot_confs, torch.zeros_like(slot_confs))
        slot_protos = self._lift_signature_to_prototype(slot_sigs)
        slot_protos = torch.where(
            valid_mask.unsqueeze(-1), slot_protos, torch.zeros_like(slot_protos)
        )

        # Blend exact overflow cache into BOTH `reconstructed` AND the finest readout slots!
        has_any_ovf = any(w_i > 0.0 and st.overflow_count > 0 for st, w_i in states_with_weights)
        use_overflow = has_any_ovf and (
            (not iterative_deepening and (max_depth is None or max_depth > 16))
            or (iterative_deepening and bool(need_t2.any().item()))
        )
        if use_overflow:
            ovf_mask = need_t2 if iterative_deepening else None
            ovf_vals, ovf_gate, ovf_keys = self._query_overflow_states_full(
                states_with_weights,
                keys_flat,
                active_mask=ovf_mask,
                state_suppression_keys=state_suppression_keys,
            )
            reconstructed = (1.0 - ovf_gate) * reconstructed + ovf_gate * ovf_vals
            # Inject overflow hit directly into the finest tier's head-group slots (static shape, out-of-place for autograd!).
            fine_start = (n_tiers - 1) * n_g
            fine_end = n_tiers * n_g
            ovf_g = ovf_gate  # (N, 1)
            ovf_g3 = ovf_g.unsqueeze(-1)  # (N, 1, 1)
            ovf_hit = ovf_g > 0.0  # (N, 1)
            ovf_sigs = self.compute_signature(ovf_keys)  # (N, d_sig)

            fine_vals = (
                (1.0 - ovf_g3) * slot_vals[:, fine_start:fine_end, :]
                + ovf_g3 * ovf_vals.unsqueeze(1)
            )
            fine_scores = torch.maximum(
                slot_scores[:, fine_start:fine_end], ovf_g.expand(n_q, n_g)
            )
            fine_valid = valid_mask[:, fine_start:fine_end] | ovf_hit
            fine_valid_f = fine_valid.unsqueeze(-1).to(torch.float32)
            fine_sigs = (
                F.normalize(
                    (1.0 - ovf_g3) * slot_sigs[:, fine_start:fine_end, :]
                    + ovf_g3 * ovf_sigs.unsqueeze(1),
                    dim=-1,
                    eps=1e-8,
                )
                * fine_valid_f
            )
            fine_protos = (
                F.normalize(
                    (1.0 - ovf_g3) * slot_protos[:, fine_start:fine_end, :]
                    + ovf_g3 * ovf_keys.unsqueeze(1),
                    dim=-1,
                    eps=1e-8,
                )
                * fine_valid_f
            )
            fine_confs = (1.0 - ovf_g) * slot_confs[:, fine_start:fine_end]

            if fine_start > 0:
                slot_vals = torch.cat([slot_vals[:, :fine_start, :], fine_vals], dim=1)
                slot_scores = torch.cat([slot_scores[:, :fine_start], fine_scores], dim=1)
                valid_mask = torch.cat([valid_mask[:, :fine_start], fine_valid], dim=1)
                slot_sigs = torch.cat([slot_sigs[:, :fine_start, :], fine_sigs], dim=1)
                slot_protos = torch.cat([slot_protos[:, :fine_start, :], fine_protos], dim=1)
                slot_confs = torch.cat([slot_confs[:, :fine_start], fine_confs], dim=1)
            else:
                slot_vals = fine_vals
                slot_scores = fine_scores
                valid_mask = fine_valid
                slot_sigs = fine_sigs
                slot_protos = fine_protos
                slot_confs = fine_confs

        if iterative_deepening and not torch.compiler.is_compiling() and not _is_tpu_or_xla(dev):
            early_exit_frac = float((tier_reached < 2).to(torch.float32).mean().item())
        else:
            early_exit_frac = 0.0 if tier2_pos else 1.0
        return LatticeReadout(
            slot_values=slot_vals.view(*orig_batch, k_slots, d_payload),
            slot_signatures=slot_sigs.view(*orig_batch, k_slots, d_sig),
            slot_prototypes=slot_protos.view(*orig_batch, k_slots, self.config.key_dim),
            scores=slot_scores.view(*orig_batch, k_slots),
            valid_mask=valid_mask.view(*orig_batch, k_slots),
            depth_indices=depth_idx_t,
            head_group_indices=group_idx_t,
            conflict_scores=slot_confs.view(*orig_batch, k_slots),
            reconstructed=reconstructed.view(*orig_batch, d_payload),
            depths_evaluated=tuple(evaluated_depths),
            stages_evaluated=tuple(evaluated_stages),
            tier_reached=tier_reached.view(*orig_batch),
            early_exit_fraction=early_exit_frac,
            dense_table_lookups=dense_lookups,
            deep_table_lookups=deep_lookups,
        )

    def _get_static_iw_meta(
        self,
        active_depths: tuple[int, ...],
        n_deep_buckets: int,
        dev: torch.device,
    ) -> dict[str, Any]:
        """Return cached per-`(active_depths, n_deep_buckets, dev)` buffers (zero H2D copies)."""
        key = ("static_iw_meta", active_depths, int(n_deep_buckets), dev)
        cached = self._device_meta_cache.get(key)
        if cached is not None:
            return cached
        has_d0 = bool(active_depths and active_depths[0] == 0)
        pos_depths = active_depths[1:] if has_d0 else active_depths
        dense_pos = tuple(d for d in pos_depths if d <= self.config.dense_max_depth)
        deep_depths = tuple(d for d in pos_depths if d > self.config.dense_max_depth)
        k = self.config.simplex_dim
        n_h = self.config.num_heads
        n_dense = self.config.num_dense_nodes

        meta: dict[str, Any] = {
            "has_d0": has_d0,
            "d0_offset": self._dense_layout[0][0] if has_d0 else 0,
            "pos_depths": pos_depths,
            "n_dense_pos": len(dense_pos),
            "n_deep": len(deep_depths),
            "arange_m": torch.arange(max(1, k - 1), device=dev, dtype=torch.long),
        }
        if pos_depths:
            l_pos = len(pos_depths)
            meta["depths_f"] = torch.tensor(
                [float(d) for d in pos_depths], device=dev, dtype=torch.float32
            ).view(l_pos, 1, 1, 1, 1, 1)
            meta["depths_l"] = torch.tensor(
                pos_depths, device=dev, dtype=torch.long
            ).view(l_pos, 1, 1, 1, 1, 1, 1)
        if dense_pos:
            meta["dense_offsets"] = torch.tensor(
                [self._dense_layout[d][0] for d in dense_pos], device=dev, dtype=torch.long
            ).view(len(dense_pos), 1, 1, 1, 1, 1)
            meta["rank_j"] = torch.arange(max(0, k - 1), device=dev, dtype=torch.long)
            meta["binom_table_dev"] = self.binom_table.to(device=dev)
        if deep_depths:
            meta["deep_d_idx"] = torch.tensor(
                [self._depth_to_idx[d] for d in deep_depths], device=dev, dtype=torch.int64
            ).view(len(deep_depths), 1, 1, 1, 1, 1)
            meta["deep_offsets"] = torch.tensor(
                [n_dense + i * n_deep_buckets for i in range(len(deep_depths))],
                device=dev,
                dtype=torch.long,
            ).view(len(deep_depths), 1, 1, 1, 1, 1)
            meta["h_ids"] = torch.arange(n_h, device=dev, dtype=torch.int64).view(
                1, 1, 1, n_h, 1, 1
            )
            meta["k_shifts"] = torch.arange(k, device=dev, dtype=torch.int64) * 8
        self._device_meta_cache[key] = meta
        return meta

    def _get_node_alphas(
        self,
        active_depths: tuple[int, ...],
        n_deep_buckets: int,
        dev: torch.device,
    ) -> torch.Tensor:
        """Build `(num_nodes,)` per-node alpha vector via cached `repeat_interleave` index map."""
        key = ("node_alpha_map", active_depths, int(n_deep_buckets), dev)
        cached = self._device_meta_cache.get(key)
        if cached is None:
            dense_active_set = {d for d in active_depths if d <= self.config.dense_max_depth}
            deep_active = [d for d in active_depths if d > self.config.dense_max_depth]
            n_total_depths = self.config.num_depths
            src_ids: list[int] = []
            counts: list[int] = []
            has_inactive_dense = False
            for d in self.config.dense_depths:
                _, cnt = self._dense_layout[d]
                if d in dense_active_set:
                    src_ids.append(self._depth_to_idx[d])
                else:
                    src_ids.append(n_total_depths)
                    has_inactive_dense = True
                counts.append(cnt)
            for d in deep_active:
                src_ids.append(self._depth_to_idx[d])
                counts.append(int(n_deep_buckets))
            src_t = torch.tensor(src_ids, device=dev, dtype=torch.long)
            cnt_t = torch.tensor(counts, device=dev, dtype=torch.long)
            node_alpha_idx = torch.repeat_interleave(src_t, cnt_t)
            cached = (node_alpha_idx, has_inactive_dense)
            self._device_meta_cache[key] = cached

        node_alpha_idx, has_inactive_dense = cached
        alphas_by_d = self.depth_alphas.to(device=dev, dtype=torch.float32)
        if has_inactive_dense:
            alphas_src = torch.cat(
                [alphas_by_d, alphas_by_d.new_full((1,), float(self.config.alpha_0))]
            )
            return alphas_src.index_select(0, node_alpha_idx)
        return alphas_by_d.index_select(0, node_alpha_idx)

    def _build_static_indices_weights(
        self,
        hp: HierarchicalPaths,
        active_depths: tuple[int, ...],
        n_deep_buckets: int,
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
        """Build static `(B, N, H, S_total)` indices and weights via ONE batched Kuhn triangulation."""
        n_h = self.config.num_heads
        k = self.config.simplex_dim
        pw_t = hp.path_weights
        b_sz, n_len, _, n_p = pw_t.shape
        dev = pw_t.device
        meta = self._get_static_iw_meta(active_depths, n_deep_buckets, dev)

        has_d0: bool = meta["has_d0"]
        pos_depths: tuple[int, ...] = meta["pos_depths"]
        n_dense_pos: int = meta["n_dense_pos"]
        n_deep: int = meta["n_deep"]

        spans: list[tuple[int, int]] = []
        cur = 0
        d0_idx: torch.Tensor | None = None
        d0_w: torch.Tensor | None = None
        if has_d0:
            d0_idx = torch.full(
                (b_sz, n_len, n_h, n_p), int(meta["d0_offset"]), device=dev, dtype=torch.long
            )
            d0_w = pw_t.to(torch.float32)
            spans.append((0, n_p))
            cur = n_p

        if not pos_depths:
            assert d0_idx is not None and d0_w is not None
            return d0_idx, d0_w, spans

        l_pos = len(pos_depths)
        p_stacked = torch.stack([hp.for_depth(d) for d in pos_depths], dim=0)  # (L_pos, B, N, H, P, k)
        verts_b, bary_w_b = kuhn_barycentric_triangulate_batched(
            p_stacked,
            meta["depths_f"],
            meta["depths_l"],
            arange_m=meta["arange_m"],
        )
        comb_w_b = (pw_t.unsqueeze(0).unsqueeze(-1) * bary_w_b).to(torch.float32)
        n_v = int(bary_w_b.shape[-1])
        n_pv = n_p * n_v

        idx_parts: list[torch.Tensor] = []
        if n_dense_pos > 0:
            dense_verts = verts_b[:n_dense_pos]
            if k == 1:
                dense_ranks = torch.zeros(dense_verts.shape[:-1], device=dev, dtype=torch.long)
            else:
                s_c = dense_verts[..., :-1].to(torch.long).cumsum(dim=-1)
                rank_j: torch.Tensor = meta["rank_j"]
                table: torch.Tensor = meta["binom_table_dev"]
                dense_ranks = table[s_c + rank_j, rank_j + 1].sum(dim=-1)
            idx_parts.append(dense_ranks + meta["dense_offsets"])
        if n_deep > 0:
            deep_verts = verts_b[n_dense_pos:]
            packed = ((deep_verts.to(torch.int64) & 0xFF) << meta["k_shifts"]).sum(dim=-1)
            if k <= 7:
                packed = packed | ((meta["deep_d_idx"] & 0x7F) << 56)
            bucket = hash_packed_coords(packed, meta["h_ids"], n_deep_buckets)
            idx_parts.append(bucket + meta["deep_offsets"])

        pos_idx = idx_parts[0] if len(idx_parts) == 1 else torch.cat(idx_parts, dim=0)
        pos_idx_flat = pos_idx.permute(1, 2, 3, 0, 4, 5).reshape(b_sz, n_len, n_h, l_pos * n_pv)
        pos_w_flat = comb_w_b.permute(1, 2, 3, 0, 4, 5).reshape(b_sz, n_len, n_h, l_pos * n_pv)
        for i in range(l_pos):
            spans.append((cur + i * n_pv, cur + (i + 1) * n_pv))

        if d0_idx is not None and d0_w is not None:
            return (
                torch.cat([d0_idx, pos_idx_flat], dim=-1),
                torch.cat([d0_w, pos_w_flat], dim=-1),
                spans,
            )
        return pos_idx_flat, pos_w_flat, spans

    def prebuild_query_routing(
        self,
        query_keys: torch.Tensor,
        active_depths: tuple[int, ...],
        n_deep_buckets: int,
        *,
        stochastic: bool | None = None,
    ) -> PrebuiltQueryRouting:
        """Route & Kuhn-triangulate `query_keys` once for reuse across donor and prefix lattices."""
        qry_k = query_keys.unsqueeze(0) if query_keys.ndim == 2 else query_keys
        depths = tuple(active_depths)
        max_stage = (
            3
            if any(d > 16 for d in depths)
            else (2 if any(d > 4 for d in depths) else 1)
        )
        qry_hpaths = self.router.sample_hierarchical_paths(
            qry_k, stochastic=stochastic, max_stage=max_stage
        )
        qry_idx_all, qry_w_all, qry_spans = self._build_static_indices_weights(
            qry_hpaths, depths, n_deep_buckets
        )
        return PrebuiltQueryRouting(
            qry_hpaths=qry_hpaths,
            qry_idx_all=qry_idx_all,
            qry_w_all=qry_w_all,
            qry_spans=qry_spans,
            active_depths=depths,
            n_deep_buckets=int(n_deep_buckets),
        )

    def solve_differentiable_batch(
        self,
        support_keys: torch.Tensor,
        support_values: torch.Tensor,
        *,
        support_omegas: torch.Tensor | None = None,
        support_group_masks: torch.Tensor | None = None,
        max_depth: int | None = None,
        pcg_steps: int | None = None,
        static_deep_buckets: int = 1024,
        stochastic: bool | None = None,
        values_are_internal: bool = False,
        prebuilt_dense_sys: DenseBlockSystem | None = None,
    ) -> SolvedDifferentiableLattice:
        """Solve `(W^T Omega W + Lambda_alpha) M* = W^T Omega V` once for `B_solve` banks.

        Supports shared support tables: `support_keys` may have `B_sup == 1` while
        `support_omegas` has `(B_solve, N_sup)`, routing & triangulating keys ONCE
        instead of `B_solve` times. 100% static-shape XLA/TPU + `torch.compile(fullgraph=True)`.
        """
        sup_k = support_keys.unsqueeze(0) if support_keys.ndim == 2 else support_keys
        sup_v = support_values.unsqueeze(0) if support_values.ndim == 2 else support_values
        b_sup, n_sup, _ = sup_k.shape
        dev = sup_k.device
        n_h = self.config.num_heads
        m = self.config.effective_value_dim
        d_sig = self.config.signature_dim
        steps = self.config.pcg_steps if pcg_steps is None else int(pcg_steps)

        if support_omegas is None:
            om_all = torch.ones((b_sup, n_sup), device=dev, dtype=torch.float32)
        else:
            om_in = support_omegas.unsqueeze(0) if support_omegas.ndim == 1 else support_omegas
            om_all = om_in.to(device=dev, dtype=torch.float32).clamp_min(0.0)
        b_solve = om_all.shape[0]
        if b_sup not in (1, b_solve):
            raise ValueError(f"support_keys batch ({b_sup}) must be 1 or match support_omegas ({b_solve})")
        if sup_v.shape[0] not in (1, b_solve):
            raise ValueError(f"support_values batch ({sup_v.shape[0]}) must be 1 or match support_omegas ({b_solve})")

        active_depths = tuple(
            d for d in self.config.dyadic_depths if (max_depth is None or d <= max_depth)
        )
        if not active_depths:
            active_depths = (self.config.dyadic_depths[0],)
        deep_active = tuple(d for d in active_depths if d > self.config.dense_max_depth)

        n_dense = self.config.num_dense_nodes
        n_deep_buckets = int(static_deep_buckets) if deep_active else 0
        num_nodes = n_dense + len(deep_active) * n_deep_buckets
        bh = b_solve * n_h
        total_nodes = bh * num_nodes

        node_alphas = self._get_node_alphas(active_depths, n_deep_buckets, dev)
        all_alphas = node_alphas.unsqueeze(0).expand(bh, num_nodes).reshape(total_nodes)

        sup_active = om_all > 0.0  # (B_solve, N_sup)
        if b_sup == 1 and b_solve > 1:
            k_active_f = sup_active.any(dim=0, keepdim=True).to(dtype=sup_k.dtype)
        else:
            k_active_f = sup_active.to(dtype=sup_k.dtype)
        if sup_v.shape[0] == 1 and b_solve > 1:
            v_active_f = sup_active.any(dim=0, keepdim=True).to(dtype=sup_v.dtype)
        else:
            v_active_f = sup_active.to(dtype=sup_v.dtype)

        sup_k_safe = sup_k * k_active_f.unsqueeze(-1)
        sup_v_safe = sup_v * v_active_f.unsqueeze(-1)

        max_stage = (
            3
            if any(d > 16 for d in active_depths)
            else (2 if any(d > 4 for d in active_depths) else 1)
        )
        sup_hpaths = self.router.sample_hierarchical_paths(
            sup_k_safe, stochastic=stochastic, max_stage=max_stage
        )
        sup_log_sigma = sup_hpaths.log_sigma
        assert sup_log_sigma is not None

        if support_omegas is None:
            balance_loss = self.router.load_balance_loss(sup_hpaths.p_coarse, sup_log_sigma)
            has_any_sup = torch.ones((), device=dev, dtype=balance_loss.dtype)
        else:
            w_bal = sup_active.to(dtype=sup_hpaths.p_coarse.dtype)  # (B_solve, N_sup)
            w_sum = w_bal.sum().clamp_min(1.0)
            if b_sup == 1 and b_solve > 1:
                w_col = w_bal.sum(dim=0, keepdim=True)  # (1, N_sup)
                p_mean_sup = (
                    sup_hpaths.p_coarse.mean(dim=-2) * w_col[:, :, None, None]
                ).sum(dim=(0, 1)) / w_sum
                spread_sup = (
                    ((sup_log_sigma + 1.5).pow(2).mean(dim=(-2, -1)) * w_col).sum() / w_sum
                )
            else:
                p_mean_sup = (
                    sup_hpaths.p_coarse.mean(dim=-2) * w_bal[:, :, None, None]
                ).sum(dim=(0, 1)) / w_sum
                spread_sup = (
                    ((sup_log_sigma + 1.5).pow(2).mean(dim=(-2, -1)) * w_bal).sum() / w_sum
                )
            uniform = 1.0 / float(self.router.simplex_dim)
            bal_sup = (p_mean_sup - uniform).pow(2).sum()
            # Per-key anti-collapse barrier matching `router.load_balance_loss`.
            p_sq_sum = sup_hpaths.p_coarse.pow(2).sum(dim=-1)
            c_norm = ((p_sq_sum - uniform) / max(1.0 - uniform, 1e-6)).clamp(0.0, 1.0)
            ac_item = F.relu(1.0 - c_norm / 0.05).pow(2).mean(dim=(-2, -1))
            if b_sup == 1 and b_solve > 1:
                anti_collapse = 0.20 * (ac_item * w_col).sum() / w_sum
            else:
                anti_collapse = 0.20 * (ac_item * w_bal).sum() / w_sum
            has_any_sup = (w_bal.sum() > 0.0).to(dtype=bal_sup.dtype)
            balance_loss = (bal_sup + anti_collapse + 0.05 * spread_sup) * has_any_sup

        if values_are_internal:
            sup_v_int = sup_v_safe.to(torch.float32) * v_active_f.to(torch.float32).unsqueeze(-1)
        else:
            sup_v_int = self._project_down(sup_v_safe).to(torch.float32) * v_active_f.to(
                torch.float32
            ).unsqueeze(-1)  # (B_v, N_sup, m)
        if sup_v_int.shape[0] == 1 and b_solve > 1:
            sup_v_int = sup_v_int.expand(b_solve, n_sup, m)

        sup_idx_all, sup_w_all, _ = self._build_static_indices_weights(
            sup_hpaths, active_depths, n_deep_buckets
        )
        s_total = sup_idx_all.shape[-1]
        w_shared = b_sup == 1
        if b_sup == 1 and b_solve > 1:
            sup_idx_perm = sup_idx_all.permute(0, 2, 1, 3).expand(b_solve, n_h, n_sup, s_total)
            sup_w_perm = sup_w_all.permute(0, 2, 1, 3).expand(b_solve, n_h, n_sup, s_total)
        else:
            sup_idx_perm = sup_idx_all.permute(0, 2, 1, 3)
            sup_w_perm = sup_w_all.permute(0, 2, 1, 3)

        bh_offsets = (
            torch.arange(bh, device=dev, dtype=torch.long).view(b_solve, n_h, 1, 1) * num_nodes
        )
        sup_idx_flat = (sup_idx_perm + bh_offsets).reshape(bh * n_sup, s_total)
        sup_w_flat = sup_w_perm.reshape(bh * n_sup, s_total)
        # Keep `sup_v_shared` unexpanded across the `n_h` heads (12x smaller autograd VRAM!).
        sup_v_shared = sup_v_int.reshape(b_solve * n_sup, m)
        om_flat = om_all.unsqueeze(1).expand(b_solve, n_h, n_sup).reshape(bh * n_sup)

        dense_sys: DenseBlockSystem | None = prebuilt_dense_sys
        if dense_sys is None and _can_use_tpu_dense_block(
            sup_idx_flat,
            total_nodes,
            bh,
            torch.float32,
            num_heads=n_h,
            w_shared_across_b=w_shared,
        ):
            with torch.no_grad():
                dense_sys = build_dense_block_system(
                    sup_idx_flat,
                    sup_w_flat,
                    om_flat,
                    all_alphas,
                    total_nodes,
                    bh,
                    num_heads=n_h,
                    spmm_dtype=torch.float32,
                    w_shared_across_b=w_shared,
                    materialize_wt_om=False,
                )

        m_star = LatticePCGImplicitSolve.apply(
            sup_idx_flat,
            sup_w_flat,
            sup_v_shared,
            all_alphas,
            om_flat,
            total_nodes,
            steps,
            0.0,
            bh,
            n_h,
            None,
            None,
            None,
            None,
            dense_sys,
            w_shared,
        )
        if not torch.is_grad_enabled() and m_star.dtype == torch.float32 and dev.type == "cuda":
            m_star = m_star.to(torch.bfloat16)

        with torch.no_grad():
            sup_sigs = self.compute_signature(sup_k_safe) * k_active_f.to(torch.float32).unsqueeze(
                -1
            )
            if b_sup == 1 and b_solve > 1:
                sup_sigs_b = sup_sigs.expand(b_solve, n_sup, d_sig)
            else:
                sup_sigs_b = sup_sigs

            if dev.type == "cuda" and not torch.compiler.is_compiling():
                act_r = (om_flat > 0.0).nonzero(as_tuple=False).squeeze(-1)
                if act_r.numel() == 0:
                    node_mass = torch.zeros((total_nodes, 1), device=dev, dtype=torch.float32)
                    node_sig = torch.zeros((total_nodes, d_sig), device=dev, dtype=torch.float32)
                    node_group_mass: torch.Tensor | None = (
                        torch.zeros((total_nodes, 1), device=dev, dtype=torch.float32)
                        if (support_group_masks is not None and not torch.is_grad_enabled())
                        else None
                    )
                else:
                    idx_act = sup_idx_flat.index_select(0, act_r)
                    w_act = sup_w_flat.index_select(0, act_r)
                    om_act = om_flat.index_select(0, act_r)
                    t_sig_r = (act_r // (n_h * n_sup)) * n_sup + (act_r % n_sup)
                    sigs_act = sup_sigs_b.reshape(b_solve * n_sup, d_sig).index_select(0, t_sig_r)
                    node_mass = sparse_matvec_WT(idx_act, w_act, om_act.unsqueeze(-1), total_nodes)
                    node_sig = sparse_matvec_WT(
                        idx_act, w_act, om_act.unsqueeze(-1) * sigs_act, total_nodes
                    )
                    node_group_mass = None
                    if support_group_masks is not None:
                        gm = support_group_masks.to(device=dev, dtype=torch.float32).reshape(
                            b_solve * n_sup
                        )
                        gm_act = gm.index_select(0, t_sig_r)
                        node_group_mass = sparse_matvec_WT(
                            idx_act, w_act, (om_act * gm_act).unsqueeze(-1), total_nodes
                        )
            elif dense_sys is not None:
                # Pure-MXU dense block reduction & zero-copy `w_head^T @ (om * X)` (zero `index_add_`).
                with _disable_autocast(dev):
                    w_dt = dense_sys.w_blk.dtype
                    om_blk = om_flat.view(bh, n_sup, 1).to(w_dt)
                    node_mass = (
                        _dense_wt_matmul(
                            dense_sys.w_blk, om_blk, b_solve, n_h, dense_sys.w_shared_across_b
                        )
                        .to(torch.float32)
                        .reshape(total_nodes, 1)
                    )
                    sig_blk = (
                        sup_sigs_b.unsqueeze(1)
                        .expand(b_solve, n_h, n_sup, d_sig)
                        .reshape(bh, n_sup, d_sig)
                        .to(w_dt)
                    )
                    node_sig = (
                        _dense_wt_matmul(
                            dense_sys.w_blk,
                            om_blk * sig_blk,
                            b_solve,
                            n_h,
                            dense_sys.w_shared_across_b,
                        )
                        .to(torch.float32)
                        .reshape(total_nodes, d_sig)
                    )
                    node_group_mass = None
                    if support_group_masks is not None:
                        gm = support_group_masks.to(device=dev, dtype=w_dt)
                        gm_blk = (
                            gm.reshape(b_solve, 1, n_sup, 1)
                            .expand(b_solve, n_h, n_sup, 1)
                            .reshape(bh, n_sup, 1)
                        )
                        node_group_mass = (
                            _dense_wt_matmul(
                                dense_sys.w_blk,
                                om_blk * gm_blk,
                                b_solve,
                                n_h,
                                dense_sys.w_shared_across_b,
                            )
                            .to(torch.float32)
                            .reshape(total_nodes, 1)
                        )
                del dense_sys
            else:
                sup_sigs_flat = (
                    sup_sigs_b.unsqueeze(1)
                    .expand(b_solve, n_h, n_sup, d_sig)
                    .reshape(bh * n_sup, d_sig)
                )
                node_mass = sparse_matvec_WT(
                    sup_idx_flat, sup_w_flat, om_flat.unsqueeze(-1), total_nodes
                )
                node_sig = sparse_matvec_WT(
                    sup_idx_flat, sup_w_flat, om_flat.unsqueeze(-1) * sup_sigs_flat, total_nodes
                )

                node_group_mass = None
                if support_group_masks is not None:
                    gm = support_group_masks.to(device=dev, dtype=torch.float32)
                    gm_flat = gm.unsqueeze(1).expand(b_solve, n_h, n_sup).reshape(bh * n_sup)
                    node_group_mass = sparse_matvec_WT(
                        sup_idx_flat, sup_w_flat, (om_flat * gm_flat).unsqueeze(-1), total_nodes
                    )

        return SolvedDifferentiableLattice(
            m_star=m_star,
            node_mass=node_mass,
            node_sig=node_sig,
            node_group_mass=node_group_mass,
            active_depths=active_depths,
            num_nodes=num_nodes,
            n_deep_buckets=n_deep_buckets,
            b_solve=b_solve,
            balance_loss=balance_loss,
            sup_paths=sup_hpaths.p_coarse,
            has_any_sup=has_any_sup,
        )

    def eval_solved_raw(
        self,
        solved: SolvedDifferentiableLattice,
        query_keys: torch.Tensor,
        *,
        query_to_bank_idx: torch.Tensor | None = None,
        stochastic: bool | None = None,
        prebuilt_qry: (
            PrebuiltQueryRouting
            | tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]
            | tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]], HierarchicalPaths]
            | None
        ) = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        HierarchicalPaths,
    ]:
        """Gather per-depth `(val, mass, sig, optional group_mass)` from a solved lattice.

        Accepts optional `prebuilt_qry` (`PrebuiltQueryRouting`, `(idx, w, spans)`, or
        `(idx, w, spans, qry_hpaths)`) so callers can share query routing & Kuhn triangulation
        across donor and prefix lattices (with automatic pow2 bucket remapping when using
        `PrebuiltQueryRouting`).
        """
        qry_k = query_keys.unsqueeze(0) if query_keys.ndim == 2 else query_keys
        b_qry, n_qry, _ = qry_k.shape
        dev = qry_k.device
        n_h = self.config.num_heads
        m = self.config.effective_value_dim
        d_sig = self.config.signature_dim
        active_depths = solved.active_depths

        if isinstance(prebuilt_qry, PrebuiltQueryRouting):
            remapped = prebuilt_qry.remap_for(
                active_depths,
                solved.n_deep_buckets,
                dense_max_depth=self.config.dense_max_depth,
                num_dense_nodes=self.config.num_dense_nodes,
            )
            qry_idx_all = remapped.qry_idx_all
            qry_w_all = remapped.qry_w_all
            qry_spans = remapped.qry_spans
            qry_hpaths = remapped.qry_hpaths
        elif prebuilt_qry is not None:
            if len(prebuilt_qry) == 4:
                qry_idx_all, qry_w_all, qry_spans, qry_hpaths = prebuilt_qry
            else:
                qry_idx_all, qry_w_all, qry_spans = prebuilt_qry
                qry_hpaths = HierarchicalPaths(
                    p_coarse=qry_w_all.new_empty(0),
                    path_weights=qry_w_all.new_empty(0),
                )
        else:
            max_stage = (
                3
                if any(d > 16 for d in active_depths)
                else (2 if any(d > 4 for d in active_depths) else 1)
            )
            qry_hpaths = self.router.sample_hierarchical_paths(
                qry_k, stochastic=stochastic, max_stage=max_stage
            )
            qry_idx_all, qry_w_all, qry_spans = self._build_static_indices_weights(
                qry_hpaths, active_depths, solved.n_deep_buckets
            )
        s_total = int(qry_idx_all.shape[-1])

        if query_to_bank_idx is None:
            if solved.b_solve == 1:
                q2b = torch.zeros((b_qry,), device=dev, dtype=torch.long)
            else:
                q2b = torch.arange(b_qry, device=dev, dtype=torch.long)
        else:
            q2b = query_to_bank_idx.to(device=dev, dtype=torch.long).reshape(b_qry)

        h_key = ("h_arange", n_h, dev)
        h_arange = self._device_meta_cache.get(h_key)
        if h_arange is None:
            h_arange = torch.arange(n_h, device=dev, dtype=torch.long)
            self._device_meta_cache[h_key] = h_arange
        qry_bh_offsets = (
            (q2b[:, None] * n_h + h_arange[None, :]).view(b_qry, n_h, 1, 1) * solved.num_nodes
        )
        qry_idx_flat = (qry_idx_all.permute(0, 2, 1, 3) + qry_bh_offsets).reshape(
            b_qry * n_h * n_qry, s_total
        )
        qry_w_flat = qry_w_all.permute(0, 2, 1, 3).reshape(b_qry * n_h * n_qry, s_total)

        n_d = len(qry_spans)
        n_qry_rows = int(qry_idx_flat.shape[0])
        total_nodes = int(solved.m_star.shape[0])
        # Avoid copying giant `m_star` in `torch.cat` when `n_rows * s_total < total_nodes`!
        if (
            not solved.m_star.requires_grad
            and solved.m_star.dtype == solved.node_mass.dtype
            and n_qry_rows * s_total >= total_nodes
        ):
            packed_parts = [solved.m_star, solved.node_mass, solved.node_sig]
            if solved.node_group_mass is not None:
                packed_parts.append(solved.node_group_mass)
            packed_raw = _sparse_matvec_W_by_spans(
                qry_idx_flat, qry_w_flat, torch.cat(packed_parts, dim=-1), qry_spans
            )
            packed_per_d = packed_raw.view(b_qry, n_h, n_qry, n_d, -1).permute(3, 0, 2, 1, 4)
            val_per_d = packed_per_d[..., :m]  # (L, B_qry, N_qry, H, m)
            mass_per_d = packed_per_d[..., m]  # (L, B_qry, N_qry, H)
            sig_per_d = packed_per_d[..., m + 1 : m + 1 + d_sig]  # (L, B_qry, N_qry, H, d_sig)
            gmass_per_d = (
                packed_per_d[..., m + 1 + d_sig] if solved.node_group_mass is not None else None
            )
        else:
            val_raw = _sparse_matvec_W_by_spans(
                qry_idx_flat, qry_w_flat, solved.m_star, qry_spans
            )
            val_per_d = val_raw.view(b_qry, n_h, n_qry, n_d, m).permute(3, 0, 2, 1, 4)
            aux_parts = [solved.node_mass, solved.node_sig]
            if solved.node_group_mass is not None:
                aux_parts.append(solved.node_group_mass)
            aux_raw = _sparse_matvec_W_by_spans(
                qry_idx_flat, qry_w_flat, torch.cat(aux_parts, dim=-1), qry_spans
            )
            aux_per_d = aux_raw.view(b_qry, n_h, n_qry, n_d, -1).permute(3, 0, 2, 1, 4)
            mass_per_d = aux_per_d[..., 0]  # (L, B_qry, N_qry, H)
            sig_per_d = aux_per_d[..., 1 : 1 + d_sig]  # (L, B_qry, N_qry, H, d_sig)
            gmass_per_d = (
                aux_per_d[..., 1 + d_sig] if solved.node_group_mass is not None else None
            )
        return val_per_d, mass_per_d, sig_per_d, gmass_per_d, qry_hpaths

    def _get_finalize_meta(
        self,
        active_depths: tuple[int, ...],
        shallow_dropout_max_depth: int,
        dev: torch.device,
    ) -> dict[str, Any]:
        """Cache per-`(active_depths, shallow_dropout_max_depth, dev)` buffers for `_finalize_batch_readout`."""
        key = ("finalize_meta", active_depths, int(shallow_dropout_max_depth), dev)
        cached = self._device_meta_cache.get(key)
        if cached is not None:
            return cached
        n_d = len(active_depths)
        tiers = self.config.cumulative_tiers(active_depths)
        n_g = len(self._head_groups)
        is_shallow = torch.tensor(
            [d <= 2 for d in active_depths], device=dev, dtype=torch.bool
        ).view(n_d, 1, 1, 1)
        keep_depth_mask = torch.tensor(
            [d > shallow_dropout_max_depth for d in active_depths],
            device=dev,
            dtype=torch.bool,
        ).view(n_d, 1, 1, 1)
        depth_indices = torch.tensor(
            [label_d for label_d, _, _ in tiers for _ in range(n_g)],
            device=dev,
            dtype=torch.long,
        )
        # Pre-check contiguous prefix/new slices for zero-gather tier assembly.
        tier_specs: list[tuple[slice | None, slice | None, list[int], list[int]]] = []
        all_prefix_contiguous = True
        prev_end = 0
        for _label_d, pos_cum, pos_new in tiers:
            cum_is_prefix = bool(pos_cum) and pos_cum == list(range(len(pos_cum)))
            new_is_contig = bool(pos_new) and pos_new == list(range(pos_new[0], pos_new[-1] + 1))
            if not (cum_is_prefix and new_is_contig and pos_new[0] == prev_end and pos_new[-1] + 1 == len(pos_cum)):
                all_prefix_contiguous = False
            cum_sl = slice(pos_cum[0], pos_cum[-1] + 1) if (pos_cum and pos_cum == list(range(pos_cum[0], pos_cum[-1] + 1))) else None
            new_sl = slice(pos_new[0], pos_new[-1] + 1) if new_is_contig else None
            tier_specs.append((cum_sl, new_sl, pos_cum, pos_new))
            prev_end = len(pos_cum)
        meta = {
            "tiers": tiers,
            "tier_specs": tier_specs,
            "all_prefix_contiguous": all_prefix_contiguous,
            "is_shallow": is_shallow,
            "keep_depth_mask": keep_depth_mask,
            "keep_f": keep_depth_mask.to(torch.float32),
            "depth_indices": depth_indices,
        }
        self._device_meta_cache[key] = meta
        return meta

    def _finalize_batch_readout(
        self,
        val_per_d: torch.Tensor,
        mass_per_d: torch.Tensor,
        sig_per_d: torch.Tensor,
        qry_k: torch.Tensor,
        active_depths: tuple[int, ...],
        *,
        drop_shallow_depths: bool = False,
        shallow_dropout_max_depth: int = 4,
        gmass_per_d: torch.Tensor | None = None,
        sup_paths: torch.Tensor | None = None,
        qry_paths: torch.Tensor | None = None,
        top_k: int | None = None,
        compute_reconstructed: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Apply smooth 0 -> 0 signature + mass gating and head-group slot assembly."""
        bsz, n_qry, _ = qry_k.shape
        dev = qry_k.device
        val_per_d = val_per_d.to(torch.float32)
        n_d = len(active_depths)
        fmeta = self._get_finalize_meta(active_depths, shallow_dropout_max_depth, dev)
        tiers = fmeta["tiers"]
        tier_specs = fmeta["tier_specs"]
        n_tiers = len(tiers)
        n_g = len(self._head_groups)
        k_slots = n_tiers * n_g
        m = self.config.effective_value_dim
        d_sig = self.config.signature_dim

        with _disable_autocast(dev):
            qry_sigs = self.compute_signature(qry_k)  # (B, N_qry, d_sig)
            mass_tau = self.mass_tau_for_depths(active_depths, dev).view(n_d, 1, 1, 1)
            mass_gate = mass_per_d / (mass_per_d + mass_tau)
            sig_support = mass_per_d / (mass_per_d + self.config.min_mass_threshold * 10.0)
            sig_norm = (sig_per_d.pow(2).sum(dim=-1, keepdim=True) + 1e-16).sqrt()
            sig_unit = (sig_per_d / sig_norm) * sig_support.unsqueeze(-1)
            cos_per_d = (sig_unit * qry_sigs.view(1, bsz, n_qry, 1, d_sig)).sum(dim=-1)

            sig_tau_d = self.sig_tau_for_depths(active_depths, dev).view(n_d, 1, 1, 1)
            sig_tau_scalar = sig_tau_d.mean()
            denom_d = (1.0 - sig_tau_d).clamp_min(1e-6)
            denom_s = (1.0 - sig_tau_scalar).clamp_min(1e-6)
            has_deep_active = any(d > shallow_dropout_max_depth for d in active_depths)
            apply_shallow_drop = bool(drop_shallow_depths) and has_deep_active
            if apply_shallow_drop:
                keep_depth_mask: torch.Tensor | None = fmeta["keep_depth_mask"]
                assert keep_depth_mask is not None
                cos_for_consensus = cos_per_d.masked_fill(~keep_depth_mask, -1e4)
                best_cos_h = cos_for_consensus.amax(dim=0)
            else:
                keep_depth_mask = None
                best_cos_h = cos_per_d.amax(dim=0)
            consensus_cos = best_cos_h.mean(dim=-1, keepdim=True)
            consensus_gate = (F.relu(consensus_cos - sig_tau_scalar) / 0.15).clamp(0.0, 1.0)
            raw_q_gate = (F.relu(best_cos_h - sig_tau_scalar) / denom_s).clamp(0.0, 1.0)
            query_gate_h = ((1.25 * raw_q_gate) / (raw_q_gate + 0.25)) * consensus_gate
            raw_l_gate = (F.relu(cos_per_d - sig_tau_d) / denom_d).clamp(0.0, 1.0)
            local_sig_gate = ((1.25 * raw_l_gate) / (raw_l_gate + 0.25)) * consensus_gate.unsqueeze(0)
            eff_sig_gate = torch.where(
                fmeta["is_shallow"],
                torch.maximum(local_sig_gate, query_gate_h.unsqueeze(0)),
                local_sig_gate,
            )
            conf_gate_dh = mass_gate * eff_sig_gate
            if keep_depth_mask is not None:
                keep_f: torch.Tensor = fmeta["keep_f"]
                val_per_d = val_per_d * keep_f.unsqueeze(-1)
                conf_gate_dh = conf_gate_dh * keep_f

            if compute_reconstructed:
                head_conf_gate = (conf_gate_dh.amax(dim=0) / 0.05).clamp(0.0, 1.0)
                pred_int = (val_per_d.sum(dim=0) * head_conf_gate.unsqueeze(-1)).mean(dim=-2) * consensus_gate
                pred_out = self._project_up(pred_int).to(torch.float32)
            else:
                pred_out = torch.empty((bsz, n_qry, 0), device=dev, dtype=torch.float32)

            # Assemble cumulative Matryoshka multi-scale tiers with zero fancy-index gathers / H2D copies!
            weighted_sig = sig_unit * conf_gate_dh.unsqueeze(-1)
            tier_vals_list: list[torch.Tensor] = []
            tier_sigs_list: list[torch.Tensor] = []
            tier_scores_list: list[torch.Tensor] = []
            if fmeta["all_prefix_contiguous"]:
                val_cumsum = val_per_d.cumsum(dim=0)
                sig_cumsum = weighted_sig.cumsum(dim=0)
                prev_cum_conf: torch.Tensor | None = None
                for t_idx, (cum_sl, new_sl, _pos_cum, _pos_new) in enumerate(tier_specs):
                    assert cum_sl is not None and new_sl is not None
                    end_i = cum_sl.stop
                    v_t = val_cumsum[end_i - 1]
                    sig_t = sig_cumsum[end_i - 1]
                    new_conf_t = conf_gate_dh[new_sl].amax(dim=0)
                    cum_conf_t = (
                        new_conf_t
                        if prev_cum_conf is None
                        else torch.maximum(prev_cum_conf, new_conf_t)
                    )
                    prev_cum_conf = cum_conf_t
                    if n_tiers > 1:
                        if t_idx == n_tiers - 1:
                            bonus_t = 0.30
                        elif t_idx > 0:
                            bonus_t = 0.12 * (float(t_idx) / float(max(1, n_tiers - 2)))
                        else:
                            bonus_t = 0.0
                        if t_idx > 0:
                            has_new_t = new_conf_t / (new_conf_t + 0.05)
                            score_t = (0.70 + bonus_t * has_new_t) * cum_conf_t
                        else:
                            score_t = 0.70 * cum_conf_t
                    else:
                        score_t = cum_conf_t
                    tier_vals_list.append(v_t)
                    tier_sigs_list.append(sig_t)
                    tier_scores_list.append(score_t)
            else:
                for t_idx, (cum_sl, new_sl, pos_cum, pos_new) in enumerate(tier_specs):
                    sel_c: Any = cum_sl if cum_sl is not None else pos_cum
                    sel_n: Any = new_sl if new_sl is not None else pos_new
                    v_t = val_per_d[sel_c].sum(dim=0)
                    cum_conf_t = conf_gate_dh[sel_c].amax(dim=0)
                    if n_tiers > 1:
                        if t_idx == n_tiers - 1:
                            bonus_t = 0.30
                        elif t_idx > 0:
                            bonus_t = 0.12 * (float(t_idx) / float(max(1, n_tiers - 2)))
                        else:
                            bonus_t = 0.0
                        if t_idx > 0:
                            new_conf_t = conf_gate_dh[sel_n].amax(dim=0)
                            has_new_t = new_conf_t / (new_conf_t + 0.05)
                            score_t = (0.70 + bonus_t * has_new_t) * cum_conf_t
                        else:
                            score_t = 0.70 * cum_conf_t
                    else:
                        score_t = cum_conf_t
                    sig_t = weighted_sig[sel_c].sum(dim=0)
                    tier_vals_list.append(v_t)
                    tier_sigs_list.append(sig_t)
                    tier_scores_list.append(score_t)

            val_per_tier = torch.stack(tier_vals_list, dim=0)  # (n_tiers, B, N_qry, H, m)
            sig_per_tier = torch.stack(tier_sigs_list, dim=0)  # (n_tiers, B, N_qry, H, d_sig)
            score_per_tier = torch.stack(tier_scores_list, dim=0)  # (n_tiers, B, N_qry, H)

            g_mat = self._head_group_matrix.to(device=dev, dtype=torch.float32)
            slot_vals_int = torch.einsum("gh,tbnhm->bntgm", g_mat, val_per_tier).reshape(
                bsz, n_qry, k_slots, m
            )
            slot_sigs_raw = torch.einsum("gh,tbnhd->bntgd", g_mat, sig_per_tier).reshape(
                bsz, n_qry, k_slots, d_sig
            )
            scores_out = torch.einsum("gh,tbnh->bntg", g_mat, score_per_tier).reshape(
                bsz, n_qry, k_slots
            )
        valid_mask_out = scores_out > 0.0
        depth_indices: torch.Tensor = fmeta["depth_indices"]
        # Select top-K slots BEFORE the expensive m -> D_payload up-projection (2x fewer val_up FLOPs!).
        if top_k is not None and 0 < int(top_k) < k_slots:
            sel = scores_out.masked_fill(~valid_mask_out, -1e9)
            top_idx = torch.topk(sel, k=int(top_k), dim=-1).indices
            slot_vals_int = slot_vals_int.gather(
                -2, top_idx.unsqueeze(-1).expand(*top_idx.shape, m)
            )
            slot_sigs_raw = slot_sigs_raw.gather(
                -2, top_idx.unsqueeze(-1).expand(*top_idx.shape, d_sig)
            )
            scores_out = scores_out.gather(-1, top_idx)
            valid_mask_out = valid_mask_out.gather(-1, top_idx)
            depth_indices = depth_indices.view(1, 1, k_slots).expand_as(sel).gather(-1, top_idx)

        slot_val_gate = (scores_out / 0.05).clamp(0.0, 1.0).unsqueeze(-1)
        slots_out = self._project_up(slot_vals_int * slot_val_gate).to(torch.float32)
        slot_sigs = F.normalize(slot_sigs_raw, dim=-1, eps=1e-8) * valid_mask_out.unsqueeze(-1).to(
            torch.float32
        )
        slot_protos_out = self._lift_signature_to_prototype(slot_sigs) * valid_mask_out.unsqueeze(
            -1
        ).to(torch.float32)

        aux: dict[str, torch.Tensor] = {
            "slot_values": slots_out,
            "slot_prototypes": slot_protos_out,
            "scores": scores_out,
            "valid_mask": valid_mask_out,
            "depth_indices": depth_indices,
        }
        if sup_paths is not None:
            aux["support_paths"] = sup_paths
        if qry_paths is not None:
            aux["query_paths"] = qry_paths
        if gmass_per_d is not None:
            # Exact confidence-weighted fraction of retrieved mass from same-group sibling donors.
            g_frac = gmass_per_d / mass_per_d.clamp_min(1e-6)
            w_g = conf_gate_dh.detach()
            num = (g_frac * w_g).sum(dim=(0, 2, 3))
            den = w_g.sum(dim=(0, 2, 3)).clamp_min(1e-6)
            aux["donor_group_mass_frac"] = torch.where(
                w_g.sum(dim=(0, 2, 3)) > 0.0, num / den, torch.zeros_like(num)
            )
        return pred_out, aux

    def query_solved_batch(
        self,
        solved: SolvedDifferentiableLattice,
        query_keys: torch.Tensor,
        *,
        query_to_bank_idx: torch.Tensor | None = None,
        stochastic: bool | None = None,
        drop_shallow_depths: bool = False,
        shallow_dropout_max_depth: int = 4,
        top_k: int | None = None,
        compute_reconstructed: bool = True,
        prebuilt_qry: (
            PrebuiltQueryRouting
            | tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]
            | tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]], HierarchicalPaths]
            | None
        ) = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Evaluate queries against a pre-solved `SolvedDifferentiableLattice`."""
        qry_k = query_keys.unsqueeze(0) if query_keys.ndim == 2 else query_keys
        val_per_d, mass_per_d, sig_per_d, gmass_per_d, qry_hpaths = self.eval_solved_raw(
            solved,
            qry_k,
            query_to_bank_idx=query_to_bank_idx,
            stochastic=stochastic,
            prebuilt_qry=prebuilt_qry,
        )
        balance_loss = solved.balance_loss + (
            1.0 - solved.has_any_sup
        ) * self.router.load_balance_loss(qry_hpaths.p_coarse)
        pred_out, aux = self._finalize_batch_readout(
            val_per_d,
            mass_per_d,
            sig_per_d,
            qry_k,
            solved.active_depths,
            drop_shallow_depths=drop_shallow_depths,
            shallow_dropout_max_depth=shallow_dropout_max_depth,
            gmass_per_d=gmass_per_d,
            sup_paths=solved.sup_paths,
            qry_paths=qry_hpaths.p_coarse,
            top_k=top_k,
            compute_reconstructed=compute_reconstructed,
        )
        return pred_out, balance_loss, aux

    def forward_differentiable_batch(
        self,
        support_keys: torch.Tensor,
        support_values: torch.Tensor,
        query_keys: torch.Tensor,
        *,
        support_omegas: torch.Tensor | None = None,
        max_depth: int | None = None,
        pcg_steps: int | None = None,
        static_deep_buckets: int = 1024,
        stochastic: bool | None = None,
        drop_shallow_depths: bool = False,
        shallow_dropout_max_depth: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """100% static-shape XLA/TPU + `torch.compile(fullgraph=True)` vectorized batch path.

        Packs `(B, H)` systems into ONE block-diagonal `LatticePCGImplicitSolve` call
        (zero batch/head Python loops, zero `.item()`, zero `.nonzero()`, zero dynamic
        `torch.unique`), and automatically batch-chunks on eager CUDA/CPU if `B * H * num_nodes * m`
        would exceed safe per-tensor VRAM (`512 MiB`).
        """
        unbatched = support_keys.ndim == 2
        if unbatched:
            sup_k = support_keys.unsqueeze(0)
            sup_v = support_values.unsqueeze(0)
            qry_k = query_keys.unsqueeze(0)
            sup_om = support_omegas.unsqueeze(0) if support_omegas is not None else None
        else:
            sup_k = support_keys
            sup_v = support_values
            qry_k = query_keys
            sup_om = support_omegas

        bsz = qry_k.shape[0]
        dev = sup_k.device
        active_depths = tuple(
            d for d in self.config.dyadic_depths if (max_depth is None or d <= max_depth)
        )
        if not active_depths:
            active_depths = (self.config.dyadic_depths[0],)
        n_deep = sum(1 for d in active_depths if d > self.config.dense_max_depth)
        num_nodes = self.config.num_dense_nodes + n_deep * (int(static_deep_buckets) if n_deep else 0)
        bytes_per_bank = self.config.num_heads * num_nodes * self.config.effective_value_dim * 4
        max_chunk_bytes = 512 * 1024 * 1024

        if (
            not unbatched
            and bsz > 1
            and not torch.compiler.is_compiling()
            and not _is_tpu_or_xla(dev)
            and bsz * bytes_per_bank > max_chunk_bytes
        ):
            b_chunk = max(1, max_chunk_bytes // max(1, bytes_per_bank))
            preds_c: list[torch.Tensor] = []
            bals_c: list[torch.Tensor] = []
            slots_c: list[torch.Tensor] = []
            protos_c: list[torch.Tensor] = []
            scores_c: list[torch.Tensor] = []
            valids_c: list[torch.Tensor] = []
            sup_p_c: list[torch.Tensor] = []
            qry_p_c: list[torch.Tensor] = []
            depth_idx_out: torch.Tensor | None = None
            for s in range(0, bsz, b_chunk):
                e = min(bsz, s + b_chunk)
                sk_c = sup_k if sup_k.shape[0] == 1 else sup_k[s:e]
                sv_c = sup_v if sup_v.shape[0] == 1 else sup_v[s:e]
                om_c = None if sup_om is None else sup_om[s:e]
                solved_c = self.solve_differentiable_batch(
                    sk_c,
                    sv_c,
                    support_omegas=om_c,
                    max_depth=max_depth,
                    pcg_steps=pcg_steps,
                    static_deep_buckets=static_deep_buckets,
                    stochastic=stochastic,
                )
                p_c, b_c, a_c = self.query_solved_batch(
                    solved_c,
                    qry_k[s:e],
                    stochastic=stochastic,
                    drop_shallow_depths=drop_shallow_depths,
                    shallow_dropout_max_depth=shallow_dropout_max_depth,
                )
                preds_c.append(p_c)
                bals_c.append(b_c)
                slots_c.append(a_c["slot_values"])
                protos_c.append(a_c["slot_prototypes"])
                scores_c.append(a_c["scores"])
                valids_c.append(a_c["valid_mask"])
                sup_p_c.append(a_c["support_paths"])
                qry_p_c.append(a_c["query_paths"])
                depth_idx_out = a_c["depth_indices"]
            assert depth_idx_out is not None
            return (
                torch.cat(preds_c, dim=0),
                torch.stack(bals_c).mean(),
                {
                    "slot_values": torch.cat(slots_c, dim=0),
                    "slot_prototypes": torch.cat(protos_c, dim=0),
                    "scores": torch.cat(scores_c, dim=0),
                    "valid_mask": torch.cat(valids_c, dim=0),
                    "depth_indices": depth_idx_out,
                    "support_paths": sup_p_c[0] if sup_k.shape[0] == 1 else torch.cat(sup_p_c, dim=0),
                    "query_paths": torch.cat(qry_p_c, dim=0),
                },
            )

        solved = self.solve_differentiable_batch(
            sup_k,
            sup_v,
            support_omegas=sup_om,
            max_depth=max_depth,
            pcg_steps=pcg_steps,
            static_deep_buckets=static_deep_buckets,
            stochastic=stochastic,
        )
        pred_out, balance_loss, aux = self.query_solved_batch(
            solved,
            qry_k,
            stochastic=stochastic,
            drop_shallow_depths=drop_shallow_depths,
            shallow_dropout_max_depth=shallow_dropout_max_depth,
        )
        if unbatched:
            pred_out = pred_out.squeeze(0)
            aux["slot_values"] = aux["slot_values"].squeeze(0)
            aux["slot_prototypes"] = aux["slot_prototypes"].squeeze(0)
            aux["scores"] = aux["scores"].squeeze(0)
            aux["valid_mask"] = aux["valid_mask"].squeeze(0)
            aux["support_paths"] = aux["support_paths"].squeeze(0)
            aux["query_paths"] = aux["query_paths"].squeeze(0)
        return pred_out, balance_loss, aux

    def forward(
        self,
        keys: torch.Tensor,
        *,
        max_depth: int | None = None,
        iterative_deepening: bool = False,
        uncertainty: torch.Tensor | None = None,
    ) -> LatticeReadout:
        return self.read_uncollapsed(
            keys,
            max_depth=max_depth,
            iterative_deepening=iterative_deepening,
            uncertainty=uncertainty,
        )

    # --- LSM Dual-Tier Online Delta Writes & Compaction ---

    def _states_from_layer(
        self,
        layer: DifferentiableLatticeMemory | LayeredLatticeBank,
    ) -> list[tuple[LatticeMemoryState, float]]:
        """Collect all active `(state, weight)` pairs from a single or layered lattice bank."""
        if isinstance(layer, LayeredLatticeBank):
            out: list[tuple[LatticeMemoryState, float]] = []
            for sub, w in zip(layer.layers, layer.layer_weights, strict=True):
                if w == 0.0:
                    continue
                out.append((sub.main_state, w))
                if sub.delta_state.has_writes:
                    out.append((sub.delta_state, w))
            return out
        return layer._active_states_with_weights(1.0)

    def _raw_per_head_readout_on_states(
        self,
        states_with_weights: list[tuple[LatticeMemoryState, float]],
        keys_flat: torch.Tensor,
        *,
        stochastic: bool = False,
        chunk_size: int = 4096,
    ) -> torch.Tensor:
        """Return internal `(N, H, m)` un-gated raw sum across all depths for arbitrary states."""
        n_q = keys_flat.shape[0]
        n_h = self.config.num_heads
        m = self.config.effective_value_dim
        dev = keys_flat.device
        if n_q == 0 or not states_with_weights:
            return torch.zeros((n_q, n_h, m), device=dev, dtype=torch.float32)
        c_step = max(1, int(chunk_size))
        max_stage = (
            3
            if any(d > 16 for d in self.config.dyadic_depths)
            else (2 if any(d > 4 for d in self.config.dyadic_depths) else 1)
        )
        total = torch.zeros((n_q, n_h, m), device=dev, dtype=torch.float32)
        for start in range(0, n_q, c_step):
            end = min(n_q, start + c_step)
            h_paths = self.router.sample_hierarchical_paths(
                keys_flat[start:end], stochastic=stochastic, max_stage=max_stage
            )
            acc = torch.zeros((end - start, n_h, m), device=dev, dtype=torch.float32)
            for d in self.config.dyadic_depths:
                val_h, _, _, _ = self._eval_level_on_states(
                    states_with_weights, h_paths.for_depth(d), h_paths.path_weights, d
                )
                acc = acc + val_h
            total[start:end] = acc
        return total

    def _score_and_populate_overflow_on_states(
        self,
        target_state: LatticeMemoryState,
        eval_states: list[tuple[LatticeMemoryState, float]],
        keys_f: torch.Tensor,
        gt_payload: torch.Tensor,
        om_f: torch.Tensor,
        *,
        all_p1: torch.Tensor | None = None,
        all_p2: torch.Tensor | None = None,
        all_p3: torch.Tensor | None = None,
        all_pw: torch.Tensor | None = None,
        chunk_size: int = 4096,
    ) -> tuple[int, float]:
        """Score residuals against the ACTUAL stored table (post-insertion!) and populate overflow."""
        n_total = keys_f.shape[0]
        if n_total == 0:
            return 0, 0.0
        dev = keys_f.device
        n_h = self.config.num_heads
        m = self.config.effective_value_dim
        c_step = max(1, int(chunk_size))
        pred_stored_int = torch.zeros((n_total, m), device=dev, dtype=torch.float32)

        if all_p1 is not None and all_pw is not None:
            for start in range(0, n_total, c_step):
                end = min(n_total, start + c_step)
                pw_c = all_pw[start:end]
                acc = torch.zeros((end - start, n_h, m), device=dev, dtype=torch.float32)
                for d in self.config.dyadic_depths:
                    if d <= 4:
                        p_c = all_p1[start:end]
                    elif d <= 16:
                        p_c = all_p2[start:end] if all_p2 is not None else all_p1[start:end]
                    else:
                        p_c = (
                            all_p3[start:end]
                            if all_p3 is not None
                            else (all_p2[start:end] if all_p2 is not None else all_p1[start:end])
                        )
                    vh, _, _, _ = self._eval_level_on_states(eval_states, p_c, pw_c, d)
                    acc = acc + vh
                pred_stored_int[start:end] = acc.mean(dim=1)
        else:
            pred_stored_int = self._raw_per_head_readout_on_states(
                eval_states, keys_f, stochastic=False, chunk_size=c_step
            ).mean(dim=1)

        pred_full = self._project_up(pred_stored_int).to(torch.float32)
        rel_res = (gt_payload - pred_full).norm(dim=-1) / gt_payload.norm(dim=-1).clamp_min(1.0)
        mean_res = float(rel_res.mean().item())
        added = 0
        if self.config.overflow_capacity > 0:
            ovf_mask = rel_res > self.config.overflow_threshold
            if ovf_mask.any():
                added = target_state.upsert_overflow(
                    keys_f[ovf_mask], gt_payload[ovf_mask], om_f[ovf_mask], cos_threshold=0.98
                )
        return added, mean_res

    @staticmethod
    def _deduplicate_kv_batch(
        keys: torch.Tensor,
        vals: torch.Tensor,
        omegas: torch.Tensor,
        *,
        source_ids: list[str] | None = None,
        steps: list[int] | None = None,
        cos_threshold: float = 0.98,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str] | None, list[int] | None]:
        """Keep only the LAST occurrence of any duplicate key (`cos >= cos_threshold`) in a batch."""
        n = int(keys.shape[0])
        if n <= 1:
            return keys, vals, omegas, source_ids, steps
        k_norm = F.normalize(keys.to(torch.float32), dim=-1, eps=1e-8)
        thr = float(cos_threshold)
        if n <= 2048:
            sims = k_norm @ k_norm.transpose(0, 1)
            superseded = torch.triu(sims >= thr, diagonal=1).any(dim=1)
        else:
            superseded = torch.zeros((n,), device=keys.device, dtype=torch.bool)
            for s in range(0, n, 1024):
                e = min(n, s + 1024)
                if e >= n:
                    break
                sims_tail = k_norm[s:e] @ k_norm[s:].transpose(0, 1)
                # Mask out self and earlier indices within the block.
                row_idx = torch.arange(e - s, device=keys.device).unsqueeze(1)
                col_idx = torch.arange(n - s, device=keys.device).unsqueeze(0)
                superseded[s:e] = ((sims_tail >= thr) & (col_idx > row_idx)).any(dim=1)
        if not bool(superseded.any().item()):
            return keys, vals, omegas, source_ids, steps
        keep = ~superseded
        keep_list = keep.detach().cpu().tolist()
        new_sids = (
            [sid for sid, flag in zip(source_ids, keep_list, strict=True) if flag]
            if (source_ids is not None and len(source_ids) == n)
            else source_ids
        )
        new_steps = (
            [st for st, flag in zip(steps, keep_list, strict=True) if flag]
            if (steps is not None and len(steps) == n)
            else steps
        )
        return keys[keep], vals[keep], omegas[keep], new_sids, new_steps

    @torch.no_grad()
    def _release_prior_key_mass_from_state(
        self,
        state: LatticeMemoryState,
        keys_f: torch.Tensor,
        prior_om: torch.Tensor,
        *,
        h_paths: HierarchicalPaths | None = None,
    ) -> None:
        """Subtract prior mass & signature contributions for replaced keys from `state` (clamped >= 0)."""
        active = prior_om > 1e-8
        if not bool(active.any().item()) or not state.has_writes:
            return
        act_idx = active.nonzero(as_tuple=False).squeeze(-1)
        k_act = keys_f.index_select(0, act_idx)
        om_act = prior_om.index_select(0, act_idx)
        n_a = int(k_act.shape[0])
        n_h = self.config.num_heads
        d_sig = self.config.signature_dim
        if h_paths is None:
            max_stage = (
                3
                if any(d > 16 for d in self.config.dyadic_depths)
                else (2 if any(d > 4 for d in self.config.dyadic_depths) else 1)
            )
            hp = self.router.sample_hierarchical_paths(
                k_act, stochastic=False, max_stage=max_stage
            )
        else:
            hp = HierarchicalPaths(
                p_coarse=h_paths.p_coarse.index_select(0, act_idx),
                p_mid=h_paths.p_mid.index_select(0, act_idx) if h_paths.p_mid is not None else None,
                p_deep=(
                    h_paths.p_deep.index_select(0, act_idx) if h_paths.p_deep is not None else None
                ),
                path_weights=h_paths.path_weights.index_select(0, act_idx),
            )
        pw = hp.path_weights
        sigs = self.compute_signature(k_act)  # (Na, d_sig)
        om_4d = om_act.view(n_a, 1, 1, 1)

        for d_idx, d in enumerate(self.config.dyadic_depths):
            verts, bary_w = kuhn_barycentric_triangulate(hp.for_depth(d), d)
            comb_w = (pw.unsqueeze(-1) * bary_w).to(torch.float32)  # (Na, H, P, V)
            mw = om_4d * comb_w
            if d <= self.config.dense_max_depth:
                offset, _ = self._dense_layout[d]
                ranks = (
                    combinatorial_rank(verts, d, self.config.simplex_dim, self.binom_table)
                    + offset
                )
                for h in range(n_h):
                    idx_h = ranks[:, h].reshape(-1)
                    mw_h = mw[:, h].reshape(-1)
                    sub_m = torch.zeros_like(state.dense_mass[h])
                    sub_m.index_add_(0, idx_h, mw_h)
                    old_m = state.dense_mass[h].clamp_min(0.0)
                    eff_sub = torch.minimum(sub_m, old_m)
                    state.dense_mass[h] = (old_m - eff_sub).clamp_min(0.0)
                    sig_rep = (
                        sigs.unsqueeze(1)
                        .unsqueeze(1)
                        .expand(n_a, verts.shape[2], verts.shape[3], d_sig)
                        .reshape(-1, d_sig)
                    )
                    sub_sig = torch.zeros_like(state.dense_signatures[h])
                    sub_sig.index_add_(0, idx_h, sig_rep * mw_h.unsqueeze(-1))
                    scale_sig = torch.where(
                        sub_m > 1e-8, eff_sub / sub_m.clamp_min(1e-8), torch.zeros_like(sub_m)
                    )
                    state.dense_signatures[h] = (
                        state.dense_signatures[h] - sub_sig * scale_sig.unsqueeze(-1)
                    )
            else:
                packed = pack_lattice_coords(verts, d_idx)
                for h in range(n_h):
                    p_flat = packed[:, h].reshape(-1)
                    mw_flat = mw[:, h].reshape(-1)
                    nz = mw_flat > 0.0
                    if not bool(nz.any().item()):
                        continue
                    p_nz = p_flat[nz]
                    mw_nz = mw_flat[nz]
                    h_t = torch.full_like(p_nz, h, dtype=torch.long)
                    slots, found = state.lookup_deep(p_nz, h_t, self.config.max_probe_steps)
                    if not bool(found.any().item()):
                        continue
                    f_slots = slots[found]
                    f_mw = mw_nz[found]
                    sig_rep = (
                        sigs.unsqueeze(1)
                        .unsqueeze(1)
                        .expand(n_a, verts.shape[2], verts.shape[3], d_sig)
                        .reshape(-1, d_sig)[nz][found]
                    )
                    sub_m = torch.zeros_like(state.deep_mass[h])
                    sub_m.index_add_(0, f_slots, f_mw)
                    old_m = state.deep_mass[h].clamp_min(0.0)
                    eff_sub = torch.minimum(sub_m, old_m)
                    state.deep_mass[h] = (old_m - eff_sub).clamp_min(0.0)
                    sub_sig = torch.zeros_like(state.deep_signatures[h])
                    sub_sig.index_add_(0, f_slots, sig_rep * f_mw.unsqueeze(-1))
                    scale_sig = torch.where(
                        sub_m > 1e-8, eff_sub / sub_m.clamp_min(1e-8), torch.zeros_like(sub_m)
                    )
                    state.deep_signatures[h] = (
                        state.deep_signatures[h] - sub_sig * scale_sig.unsqueeze(-1)
                    )

    @torch.no_grad()
    def write_delta(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        omegas: torch.Tensor | None = None,
        lr: float | None = None,
        check_overflow: bool = True,
        record_for_compaction: bool = True,
        base_layer: DifferentiableLatticeMemory | LayeredLatticeBank | None = None,
        source_ids: list[str] | None = None,
        steps: list[int] | None = None,
    ) -> dict[str, float]:
        """Precision-weighted RLS/PCG online write into `delta_state` with keyed overflow hygiene.

        - For `n_items == 1`: exact rank-1 Sherman-Morrison diagonal-precision Kalman update.
        - For `n_items > 1`: exact per-head matrix-free Jacobi-PCG into `delta_state` so batched
          writes fit accurately in the lattice instead of spilling into overflow.
        - Releases prior anchor/delta mass on repeated/replaced keys (`cos >= 0.98`) so updating
          a heavily restated fact replaces cleanly instead of averaging with stale writes.
        - Purges stale overflow entries on every write (and records suppressed keys on layered
          deltas so read-only base layers are masked cleanly without mutation).
        """
        dev = self.main_state.device
        keys_flat = keys.reshape(-1, self.config.key_dim).to(device=dev, dtype=torch.float32)
        vals_flat = values.reshape(-1, self.config.shared_payload_dim).to(
            device=dev, dtype=torch.float32
        )
        orig_n_items = int(keys_flat.shape[0])
        if orig_n_items == 0:
            return {"num_written": 0.0, "mean_residual": 0.0, "overflow_added": 0.0}

        if omegas is None:
            om = torch.ones(orig_n_items, device=dev, dtype=torch.float32)
        else:
            om = omegas.reshape(-1).to(device=dev, dtype=torch.float32).clamp_min(1e-6)
        lr_scale = 1.0 if lr is None else max(0.0, min(1.0, float(lr)))

        # If weights already exist without any KV log, this bank's log is incomplete!
        if (self.main_state.has_writes or self.delta_state.has_writes) and self._kv_log_count == 0:
            self._kv_log_complete = False

        # Deduplicate duplicate keys within a single batch (keeping the latest write).
        keys_flat, vals_flat, om, source_ids, steps = self._deduplicate_kv_batch(
            keys_flat, vals_flat, om, source_ids=source_ids, steps=steps, cos_threshold=0.98
        )
        n_items = int(keys_flat.shape[0])

        # Keyed overflow hygiene: purge stale entries on every write; record suppressed keys for layers.
        self._purge_overflow_keys(self.delta_state, keys_flat, cos_threshold=0.98)
        if base_layer is None:
            self._purge_overflow_keys(self.main_state, keys_flat, cos_threshold=0.98)
        self.delta_state.record_suppressed_overflow_keys(keys_flat, cos_threshold=0.98)

        v_int = self._project_down(vals_flat).to(torch.float32)  # (N, m)
        sigs = self.compute_signature(keys_flat)  # (N, d_sig)
        max_stage = (
            3
            if any(d > 16 for d in self.config.dyadic_depths)
            else (2 if any(d > 4 for d in self.config.dyadic_depths) else 1)
        )
        h_paths = self.router.sample_hierarchical_paths(
            keys_flat, stochastic=False, max_stage=max_stage
        )
        path_weights = h_paths.path_weights

        # Current raw table prediction BEFORE write (and BEFORE releasing prior delta mass!).
        # Note: Do NOT blend stale base_layer overflow here, because this delta suppresses
        # base_layer overflow for `keys_flat` on read — keeping write/compact/read 100% consistent!
        base_states: list[tuple[LatticeMemoryState, float]] = (
            self._states_from_layer(base_layer) if base_layer is not None else []
        )
        self_pred_before = self._raw_per_head_readout(keys_flat, stochastic=False)  # (N, H, m)
        if base_states:
            base_pred_before = self._raw_per_head_readout_on_states(
                base_states, keys_flat, stochastic=False
            )
            pred_before = base_pred_before + self_pred_before
            base_pred_payload = self._project_up(base_pred_before.mean(dim=1)).to(torch.float32)
            target_for_delta_buf = vals_flat - base_pred_payload
        else:
            pred_before = self_pred_before
            target_for_delta_buf = vals_flat

        err_h = v_int.unsqueeze(1) - pred_before  # (N, H, m)
        err_sq = err_h.pow(2).sum(dim=-1)  # (N, H)

        # Look up & upsert KV log to obtain exact prior mass for replaced/restated keys.
        if record_for_compaction:
            _, prior_main_om, prior_delta_om = self._upsert_kv_log(
                keys_flat,
                vals_flat,
                om,
                in_main=False,
                source_ids=source_ids,
                steps=steps,
                cos_threshold=0.98,
                deduplicate_existing=True,
            )
        else:
            _, prior_main_om, prior_delta_om, _ = self._lookup_prior_kv_omegas(
                keys_flat, cos_threshold=0.98
            )
            self._kv_log_complete = False

        # Release prior uncompacted delta mass so repeated writes to delta_state stay idempotent.
        if bool((prior_delta_om > 1e-8).any().item()):
            self._release_prior_key_mass_from_state(
                self.delta_state, keys_flat, prior_delta_om, h_paths=h_paths
            )

        n_h = self.config.num_heads
        n_dense = self.config.num_dense_nodes
        m = self.config.effective_value_dim
        alphas = self.depth_alphas.to(device=dev, dtype=torch.float32)
        has_prior_main = bool((prior_main_om > 1e-8).any().item())

        if n_items == 1:
            # Exact rank-1 diagonal-precision Kalman / Sherman-Morrison update across all depths.
            level_data: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
            z_norm = torch.zeros((n_items, n_h), device=dev, dtype=torch.float32)
            om_4d = om.view(n_items, 1, 1, 1)
            pm_4d = prior_main_om.view(n_items, 1, 1, 1)
            for d_idx, d in enumerate(self.config.dyadic_depths):
                verts, bary_w = kuhn_barycentric_triangulate(h_paths.for_depth(d), d)
                comb_w = (path_weights.unsqueeze(-1) * bary_w).to(torch.float32)  # (N, H, P, V)
                n_p_d, n_v_d = comb_w.shape[2], comb_w.shape[3]
                if d <= self.config.dense_max_depth:
                    offset_d, _ = self._dense_layout[d]
                    node_ids = (
                        combinatorial_rank(verts, d, self.config.simplex_dim, self.binom_table)
                        + offset_d
                    ).reshape(n_items, n_h, n_p_d * n_v_d)
                else:
                    node_ids = pack_lattice_coords(verts, d_idx).reshape(
                        n_items, n_h, n_p_d * n_v_d
                    )
                comb_w_pv = comb_w.reshape(n_items, n_h, n_p_d * n_v_d)
                same_node = (node_ids.unsqueeze(-1) == node_ids.unsqueeze(-2)).to(comb_w_pv.dtype)
                agg_w_pv = (same_node * comb_w_pv.unsqueeze(-2)).sum(dim=-1)  # (N, H, PV)
                agg_w_4d = agg_w_pv.view(n_items, n_h, n_p_d, n_v_d)

                _, main_m, _, _ = self._gather_vertex_stats_on_state(self.main_state, verts, d)
                main_m = main_m.clamp_min(0.0)
                if has_prior_main:
                    main_m = (main_m - pm_4d * agg_w_4d).clamp_min(0.0)
                exist_m = main_m
                if self.delta_state.has_writes:
                    _, delta_m, _, _ = self._gather_vertex_stats_on_state(
                        self.delta_state, verts, d
                    )
                    exist_m = exist_m + delta_m.clamp_min(0.0)
                if base_states:
                    base_m = torch.zeros_like(exist_m)
                    for st_b, w_b in base_states:
                        if w_b > 0.0:
                            _, mb_i, _, _ = self._gather_vertex_stats_on_state(st_b, verts, d)
                            base_m = base_m + w_b * mb_i.clamp_min(0.0)
                    exist_m = exist_m + (base_m - om_4d * agg_w_4d).clamp_min(0.0)

                prec_node = (alphas[d_idx] + exist_m).clamp_min(1e-8)
                gain_node = comb_w / prec_node
                level_data.append((d, verts, comb_w, gain_node))
                z_norm = z_norm + (agg_w_4d * gain_node).sum(dim=(2, 3))

            kalman_denom = (1.0 + om.view(n_items, 1) * z_norm).clamp_min(1e-8)  # (N, H)

            for d_idx, (d, verts, comb_w, gain_node) in enumerate(level_data):
                step_w = (
                    lr_scale
                    * om_4d
                    * gain_node
                    / kalman_denom.view(n_items, n_h, 1, 1)
                )
                mass_w = om_4d * comb_w

                if d <= self.config.dense_max_depth:
                    offset, _ = self._dense_layout[d]
                    ranks = (
                        combinatorial_rank(verts, d, self.config.simplex_dim, self.binom_table)
                        + offset
                    )
                    for h in range(n_h):
                        idx_h = ranks[:, h].reshape(-1)
                        sw_h = step_w[:, h].reshape(-1)
                        mw_h = mass_w[:, h].reshape(-1)
                        err_rep = (
                            err_h[:, h]
                            .unsqueeze(1)
                            .unsqueeze(1)
                            .expand(n_items, verts.shape[2], verts.shape[3], m)
                            .reshape(-1, m)
                        )
                        sig_rep = (
                            sigs.unsqueeze(1)
                            .unsqueeze(1)
                            .expand(
                                n_items, verts.shape[2], verts.shape[3], self.config.signature_dim
                            )
                            .reshape(-1, self.config.signature_dim)
                        )
                        conf_rep = (
                            err_sq[:, h]
                            .unsqueeze(1)
                            .unsqueeze(1)
                            .expand(n_items, verts.shape[2], verts.shape[3])
                            .reshape(-1)
                        )
                        dv = (err_rep * sw_h.unsqueeze(-1)).to(self.delta_state.dense_values.dtype)
                        self.delta_state.dense_values[h].index_add_(0, idx_h, dv)
                        self.delta_state.dense_mass[h].index_add_(0, idx_h, mw_h)
                        self.delta_state.dense_signatures[h].index_add_(
                            0, idx_h, sig_rep * mw_h.unsqueeze(-1)
                        )
                        self.delta_state.dense_conflict[h].index_add_(0, idx_h, conf_rep * mw_h)
                else:
                    packed = pack_lattice_coords(verts, d_idx)
                    for h in range(n_h):
                        p_flat = packed[:, h].reshape(-1)
                        w_flat = comb_w[:, h].reshape(-1)
                        nz = w_flat > 0.0
                        if not bool(nz.any().item()):
                            continue
                        p_nz = p_flat[nz]
                        uniq_p, inv_idx = _unique_1d_safe(p_nz, return_inverse=True)
                        d_ids = torch.full(
                            (uniq_p.shape[0],), d_idx, device=dev, dtype=torch.int16
                        )
                        uniq_slots = self.delta_state.allocate_deep_slots_head(
                            h, uniq_p, d_ids, self.config.max_probe_steps
                        )
                        slots_nz = uniq_slots[inv_idx]
                        sw_nz = step_w[:, h].reshape(-1)[nz]
                        mw_nz = mass_w[:, h].reshape(-1)[nz]
                        err_rep = (
                            err_h[:, h]
                            .unsqueeze(1)
                            .unsqueeze(1)
                            .expand(n_items, verts.shape[2], verts.shape[3], m)
                            .reshape(-1, m)[nz]
                        )
                        sig_rep = (
                            sigs.unsqueeze(1)
                            .unsqueeze(1)
                            .expand(
                                n_items, verts.shape[2], verts.shape[3], self.config.signature_dim
                            )
                            .reshape(-1, self.config.signature_dim)[nz]
                        )
                        conf_rep = (
                            err_sq[:, h]
                            .unsqueeze(1)
                            .unsqueeze(1)
                            .expand(n_items, verts.shape[2], verts.shape[3])
                            .reshape(-1)[nz]
                        )
                        dv = (err_rep * sw_nz.unsqueeze(-1)).to(self.delta_state.deep_values.dtype)
                        self.delta_state.deep_values[h].index_add_(0, slots_nz, dv)
                        self.delta_state.deep_mass[h].index_add_(0, slots_nz, mw_nz)
                        self.delta_state.deep_signatures[h].index_add_(
                            0, slots_nz, sig_rep * mw_nz.unsqueeze(-1)
                        )
                        self.delta_state.deep_conflict[h].index_add_(0, slots_nz, conf_rep * mw_nz)
        else:
            # Batched write (`n_items > 1`): exact precision-anchored per-head Jacobi-PCG directly
            # into `delta_state` so multi-item batches fit accurately without spilling to overflow!
            dense_alphas_base = torch.zeros(n_dense, device=dev, dtype=torch.float32)
            for d in self.config.dense_depths:
                offset, cnt = self._dense_layout[d]
                dense_alphas_base[offset : offset + cnt] = alphas[self._depth_to_idx[d]]

            batch_pcg_steps = max(8, min(int(self.config.pcg_steps), 12))
            for h in range(n_h):
                p1_h = h_paths.p_coarse[:, h, :, :]
                p2_h = h_paths.p_mid[:, h, :, :] if h_paths.p_mid is not None else p1_h
                p3_h = h_paths.p_deep[:, h, :, :] if h_paths.p_deep is not None else p2_h
                pw_h = path_weights[:, h, :]

                idx_parts: list[torch.Tensor] = []
                w_parts: list[torch.Tensor] = []
                deep_p_list: list[torch.Tensor] = []
                deep_di_list: list[torch.Tensor] = []
                deep_w_list: list[torch.Tensor] = []

                for d_idx, d in enumerate(self.config.dyadic_depths):
                    paths_d = p1_h if d <= 4 else (p2_h if d <= 16 else p3_h)
                    verts, bary_w = kuhn_barycentric_triangulate(paths_d, d)
                    comb_w = (pw_h.unsqueeze(-1) * bary_w).to(torch.float32).reshape(n_items, -1)
                    if d <= self.config.dense_max_depth:
                        offset, _ = self._dense_layout[d]
                        ranks = (
                            combinatorial_rank(verts, d, self.config.simplex_dim, self.binom_table)
                            + offset
                        ).reshape(n_items, -1)
                        idx_parts.append(ranks)
                        w_parts.append(comb_w)
                    else:
                        packed = pack_lattice_coords(verts, d_idx).reshape(n_items, -1)
                        deep_p_list.append(packed)
                        deep_di_list.append(torch.full_like(packed, d_idx, dtype=torch.int16))
                        deep_w_list.append(comb_w)

                uniq_p = torch.empty(0, dtype=torch.int64, device=dev)
                uniq_slots = torch.empty(0, dtype=torch.long, device=dev)
                deep_alphas = torch.empty(0, dtype=torch.float32, device=dev)
                if deep_p_list:
                    deep_packed_all = torch.cat(deep_p_list, dim=1)
                    deep_didx_all = torch.cat(deep_di_list, dim=1)
                    deep_w_all = torch.cat(deep_w_list, dim=1)
                    flat_p = deep_packed_all.reshape(-1)
                    flat_di = deep_didx_all.reshape(-1)
                    flat_w = deep_w_all.reshape(-1)
                    nz_mask = flat_w > 0.0
                    if bool(nz_mask.any().item()):
                        uniq_p, inv_nz = _unique_1d_safe(flat_p[nz_mask], return_inverse=True)
                        uniq_didx = torch.zeros(uniq_p.shape[0], device=dev, dtype=torch.int16)
                        uniq_didx.scatter_(0, inv_nz, flat_di[nz_mask])
                        uniq_slots = self.delta_state.allocate_deep_slots_head(
                            h, uniq_p, uniq_didx, self.config.max_probe_steps
                        )
                        full_local = torch.zeros_like(flat_p)
                        full_local[nz_mask] = inv_nz + n_dense
                        deep_local_idx = full_local.view_as(deep_packed_all)
                        deep_alphas = alphas[uniq_didx.to(torch.long)]
                        idx_parts.append(deep_local_idx)
                        w_parts.append(deep_w_all)

                all_idx = torch.cat(idx_parts, dim=1)
                all_w = torch.cat(w_parts, dim=1)
                num_local_nodes = n_dense + int(deep_alphas.shape[0])

                mass_vec = sparse_matvec_WT(
                    all_idx, all_w, om.unsqueeze(-1), num_local_nodes
                ).squeeze(-1)
                prior_main_vec = (
                    sparse_matvec_WT(
                        all_idx, all_w, prior_main_om.unsqueeze(-1), num_local_nodes
                    ).squeeze(-1)
                    if has_prior_main
                    else None
                )

                dense_alphas_h = dense_alphas_base.clone()
                deep_alphas_h = deep_alphas.clone()
                h_t = (
                    torch.full_like(uniq_p, h, dtype=torch.long) if uniq_p.numel() > 0 else None
                )

                if self.main_state.has_writes:
                    if n_dense > 0:
                        m_d = self.main_state.dense_mass[h].clamp_min(0.0)
                        if prior_main_vec is not None:
                            m_d = (m_d - prior_main_vec[:n_dense]).clamp_min(0.0)
                        dense_alphas_h = dense_alphas_h + m_d
                    if h_t is not None:
                        anc_slots, anc_found = self.main_state.lookup_deep(
                            uniq_p, h_t, self.config.max_probe_steps
                        )
                        m_dp = torch.where(
                            anc_found,
                            self.main_state.deep_mass[h, anc_slots].clamp_min(0.0),
                            torch.zeros_like(deep_alphas_h),
                        )
                        if prior_main_vec is not None:
                            m_dp = (m_dp - prior_main_vec[n_dense:]).clamp_min(0.0)
                        deep_alphas_h = deep_alphas_h + m_dp

                if self.delta_state.has_writes:
                    if n_dense > 0:
                        dense_alphas_h = dense_alphas_h + self.delta_state.dense_mass[h].clamp_min(
                            0.0
                        )
                    if uniq_slots.numel() > 0:
                        owned_d = self.delta_state.deep_packed_coords[h, uniq_slots] == uniq_p
                        dm_dp = torch.where(
                            owned_d,
                            self.delta_state.deep_mass[h, uniq_slots].clamp_min(0.0),
                            torch.zeros_like(deep_alphas_h),
                        )
                        deep_alphas_h = deep_alphas_h + dm_dp

                if base_states:
                    base_m_dense = torch.zeros(n_dense, device=dev, dtype=torch.float32)
                    base_m_deep = torch.zeros_like(deep_alphas_h)
                    for st_b, w_b in base_states:
                        if w_b <= 0.0:
                            continue
                        if n_dense > 0:
                            base_m_dense = base_m_dense + w_b * st_b.dense_mass[h].clamp_min(0.0)
                        if h_t is not None:
                            b_slots, b_found = st_b.lookup_deep(
                                uniq_p, h_t, self.config.max_probe_steps
                            )
                            base_m_deep = base_m_deep + w_b * torch.where(
                                b_found,
                                st_b.deep_mass[h, b_slots].clamp_min(0.0),
                                torch.zeros_like(base_m_deep),
                            )
                    if n_dense > 0:
                        dense_alphas_h = dense_alphas_h + (
                            base_m_dense - mass_vec[:n_dense]
                        ).clamp_min(0.0)
                    if deep_alphas_h.numel() > 0:
                        deep_alphas_h = deep_alphas_h + (
                            base_m_deep - mass_vec[n_dense:]
                        ).clamp_min(0.0)

                all_alphas = torch.cat([dense_alphas_h, deep_alphas_h], dim=0)
                m_star = solve_pcg_fp32(
                    all_idx,
                    all_w,
                    err_h[:, h, :],
                    all_alphas,
                    om,
                    num_local_nodes,
                    steps=batch_pcg_steps,
                    tol=self.config.pcg_tol,
                )
                assert isinstance(m_star, torch.Tensor)
                if lr_scale != 1.0:
                    m_star = m_star * lr_scale

                sig_vec = sparse_matvec_WT(
                    all_idx, all_w, om.unsqueeze(-1) * sigs, num_local_nodes
                )
                conf_vec = sparse_matvec_WT(
                    all_idx, all_w, (om * err_sq[:, h]).unsqueeze(-1), num_local_nodes
                ).squeeze(-1)

                if n_dense > 0:
                    self.delta_state.dense_values[h] += m_star[:n_dense].to(
                        self.delta_state.dense_values.dtype
                    )
                    self.delta_state.dense_mass[h] += mass_vec[:n_dense]
                    self.delta_state.dense_signatures[h] += sig_vec[:n_dense]
                    self.delta_state.dense_conflict[h] += conf_vec[:n_dense]

                if uniq_slots.numel() > 0:
                    owned = self.delta_state.deep_packed_coords[h, uniq_slots] == uniq_p
                    if bool(owned.any().item()):
                        o_slots = uniq_slots[owned]
                        self.delta_state.deep_values[h, o_slots] += m_star[n_dense:][owned].to(
                            self.delta_state.deep_values.dtype
                        )
                        self.delta_state.deep_mass[h, o_slots] += mass_vec[n_dense:][owned]
                        self.delta_state.deep_signatures[h, o_slots] += sig_vec[n_dense:][owned]
                        self.delta_state.deep_conflict[h, o_slots] += conf_vec[n_dense:][owned]

        self.delta_state.has_writes = True

        # Record EVERY write cleanly (no silent 4,096 drop!) for compaction.
        if record_for_compaction:
            self._delta_keys_buf.append(keys_flat.detach().clone())
            self._delta_vals_buf.append(target_for_delta_buf.detach().clone())
            self._delta_omegas_buf.append(om.detach().clone())
            self._delta_buf_count += n_items
            if base_layer is not None:
                self._delta_buf_residualized = True

        # Auto-compact before delta hash table can saturate.
        auto_compacted = 0.0
        if (
            record_for_compaction
            and self.config.auto_compact_threshold > 0
            and self._delta_buf_count >= self.config.auto_compact_threshold
        ):
            self.compact_delta(
                decay=self.config.decay,
                base_layer=base_layer,
                populate_overflow=check_overflow,
            )
            auto_compacted = 1.0

        # Evaluate post-write residual against the actual stored table(s) & trigger overflow.
        eval_states = base_states + self._active_states_with_weights(1.0)
        pred_after_int = self._raw_per_head_readout_on_states(
            eval_states, keys_flat, stochastic=False
        ).mean(dim=1)
        pred_after = self._project_up(pred_after_int).to(torch.float32)
        diff_norm = (vals_flat - pred_after).norm(dim=-1)
        val_norm = vals_flat.norm(dim=-1).clamp_min(1.0)
        rel_res = diff_norm / val_norm

        ovf_added = 0
        if check_overflow and self.config.overflow_capacity > 0 and auto_compacted == 0.0:
            ovf_mask = rel_res > self.config.overflow_threshold
            if ovf_mask.any():
                ovf_added = self._upsert_overflow_entries(
                    self.delta_state,
                    keys_flat[ovf_mask],
                    vals_flat[ovf_mask],
                    om[ovf_mask],
                    cos_threshold=0.98,
                )

        return {
            "num_written": float(orig_n_items),
            "mean_residual": float(rel_res.mean().item()),
            "overflow_added": float(ovf_added),
            "auto_compacted": auto_compacted,
        }

    @torch.no_grad()
    def _merge_state_into(
        self,
        dst: LatticeMemoryState,
        src: LatticeMemoryState,
        *,
        weight: float = 1.0,
    ) -> None:
        """Exact linear merge `dst += weight * src` across dense, deep, and overflow tables."""
        w = float(weight)
        dst.dense_values.add_(src.dense_values.to(dst.dense_values.dtype), alpha=w)
        dst.dense_mass.add_(src.dense_mass, alpha=w)
        dst.dense_signatures.add_(src.dense_signatures, alpha=w)
        dst.dense_conflict.add_(src.dense_conflict, alpha=w)

        for h in range(self.config.num_heads):
            pop = src.deep_packed_coords[h] != -1
            if not pop.any():
                continue
            src_idx = pop.nonzero(as_tuple=False).squeeze(-1)
            src_packed = src.deep_packed_coords[h, src_idx]
            src_didx = src.deep_depth_idx[h, src_idx]
            dst_slots = dst.allocate_deep_slots_head(
                h, src_packed, src_didx, self.config.max_probe_steps
            )
            owned = dst.deep_packed_coords[h, dst_slots] == src_packed
            if not owned.any():
                continue
            o_dst = dst_slots[owned]
            o_src = src_idx[owned]
            dst.deep_values[h, o_dst] += (
                w * src.deep_values[h, o_src].to(dst.deep_values.dtype)
            )
            dst.deep_mass[h, o_dst] += w * src.deep_mass[h, o_src]
            dst.deep_signatures[h, o_dst] += w * src.deep_signatures[h, o_src]
            dst.deep_conflict[h, o_dst] += w * src.deep_conflict[h, o_src]

        if w > 0.0 and src.overflow_count > 0:
            c = src.overflow_count
            dst.add_overflow(
                src.overflow_keys[:c],
                src.overflow_values[:c],
                src.overflow_omegas[:c] * w,
            )
        if src.has_writes:
            dst.has_writes = True

    @torch.no_grad()
    def compact_delta(
        self,
        *,
        merger: Callable[[LatticeMemoryState, LatticeMemoryState, LatticeConfig], LatticeMemoryState]
        | None = None,
        decay: float | None = None,
        pcg_steps: int | None = None,
        base_layer: DifferentiableLatticeMemory | LayeredLatticeBank | None = None,
        populate_overflow: bool = True,
    ) -> dict[str, float]:
        """Compact `delta_state` into `main_state` via precision-anchored PCG + mass-only decay."""
        dec = self.config.decay if decay is None else float(decay)
        if dec != 1.0 and self.main_state.has_writes:
            # Decay precision/mass ONLY — never shrink stored dense_values / deep_values!
            self.main_state.decay_mass_(dec, min_mass_threshold=self.config.min_mass_threshold)
            self._decay_main_kv_log_omegas(dec)

        if merger is not None:
            self.main_state = merger(self.main_state, self.delta_state, self.config)
            self.delta_state.zero_()
            self._delta_keys_buf.clear()
            self._delta_vals_buf.clear()
            self._delta_omegas_buf.clear()
            self._delta_buf_count = 0
            self._delta_buf_residualized = False
            self._kv_log_complete = False
            return {"compacted_via_merger": 1.0, "buffered_items": 0.0}

        buffered = self._delta_buf_count
        if buffered > 0:
            keys_all = torch.cat(self._delta_keys_buf, dim=0)
            vals_all = torch.cat(self._delta_vals_buf, dim=0)
            om_all = torch.cat(self._delta_omegas_buf, dim=0)
            was_residualized = self._delta_buf_residualized

            # Keep only the latest write per key (`cos >= 0.98`) before solving.
            keys_all, vals_all, om_all, _, _ = self._deduplicate_kv_batch(
                keys_all, vals_all, om_all, cos_threshold=0.98
            )

            # Clear delta_state completely — NEVER blindly copy delta_state.overflow into main_state!
            self.delta_state.zero_()

            # Purge stale overflow entries in main_state for all compacted keys BEFORE solving!
            self._purge_overflow_keys(self.main_state, keys_all, cos_threshold=0.98)

            base_states: list[tuple[LatticeMemoryState, float]] = (
                self._states_from_layer(base_layer) if base_layer is not None else []
            )
            if was_residualized or base_states:
                self.main_state.record_suppressed_overflow_keys(keys_all, cos_threshold=0.98)

            # If base_layer was supplied at compaction time but writes were not yet residualized,
            # subtract base_layer prediction so delta only fits the residual.
            if base_states and not was_residualized:
                base_pred_h = self._raw_per_head_readout_on_states(
                    base_states, keys_all, stochastic=False
                )
                base_pred_payload = self._project_up(base_pred_h.mean(dim=1)).to(torch.float32)
                delta_targets_payload = vals_all - base_pred_payload
                raw_abs_targets = vals_all
            elif base_states and was_residualized:
                delta_targets_payload = vals_all
                base_pred_h = self._raw_per_head_readout_on_states(
                    base_states, keys_all, stochastic=False
                )
                raw_abs_targets = vals_all + self._project_up(base_pred_h.mean(dim=1)).to(
                    torch.float32
                )
            else:
                delta_targets_payload = vals_all
                raw_abs_targets = vals_all

            # Compute residual against main_state BEFORE releasing prior main mass of replaced keys!
            pred_main_int = self._raw_per_head_readout(keys_all, stochastic=False)  # (N, H, m)
            v_int = self._project_down(delta_targets_payload).to(torch.float32)  # (N, m)
            residual_per_head = v_int.unsqueeze(1) - pred_main_int  # (N, H, m)

            # Release prior main_state mass for replaced/restated keys so updates replace cleanly
            # while all untouched facts remain fully anchored by their existing mass!
            _, prior_main_om, _, _ = self._lookup_prior_kv_omegas(keys_all, cos_threshold=0.98)
            if bool((prior_main_om > 1e-8).any().item()):
                self._release_prior_key_mass_from_state(
                    self.main_state, keys_all, prior_main_om
                )

            anchor_st = self.main_state if self.main_state.has_writes else None
            delta_solved = self._solve_state_from_kv(
                keys_all,
                residual_per_head,
                om_all,
                pcg_steps=self.config.pcg_steps if pcg_steps is None else pcg_steps,
                targets_are_per_head=True,
                raw_payload_targets=raw_abs_targets,
                populate_overflow=False,
                anchor_state=anchor_st,
                base_anchor_states=base_states if base_states else None,
            )
            self._merge_state_into(self.main_state, delta_solved, weight=1.0)
            self._mark_kv_log_compacted()
            # C8: Score post-compaction residuals against the ACTUAL updated table so ONLY
            # genuine post-compaction outliers enter main_state.overflow!
            if populate_overflow and self.config.overflow_capacity > 0:
                eval_st = base_states + [(self.main_state, 1.0)]
                self._score_and_populate_overflow_on_states(
                    self.main_state, eval_st, keys_all, raw_abs_targets, om_all
                )
            self._delta_keys_buf.clear()
            self._delta_vals_buf.clear()
            self._delta_omegas_buf.clear()
            self._delta_buf_count = 0
            self._delta_buf_residualized = False
            return {"compacted_via_pcg": 1.0, "buffered_items": float(buffered)}

        # Fallback: direct linear merge if delta_state was mutated externally without buffer.
        if self.delta_state.has_writes:
            self._merge_state_into(self.main_state, self.delta_state, weight=1.0)
            self.delta_state.zero_()
            self._kv_log_complete = False
        return {"compacted_linear": 1.0, "buffered_items": 0.0}

    @torch.no_grad()
    def subtract_delta(
        self,
        delta: DifferentiableLatticeMemory | LatticeMemoryState,
        *,
        weight: float = 1.0,
    ) -> None:
        """Exact linear unlearning: subtract `weight * delta` from `main_state`."""
        sub = delta.main_state if isinstance(delta, DifferentiableLatticeMemory) else delta
        w = float(weight)
        dst = self.main_state

        dst.dense_values.add_(sub.dense_values.to(dst.dense_values.dtype), alpha=-w)
        dst.dense_mass.add_(sub.dense_mass, alpha=-w).clamp_min_(0.0)
        dst.dense_signatures.add_(sub.dense_signatures, alpha=-w)
        dst.dense_conflict.add_(sub.dense_conflict, alpha=-w).clamp_min_(0.0)
        # Clean out zero-mass dense cells.
        zero_dense = dst.dense_mass <= 1e-7
        if zero_dense.any():
            dst.dense_values[zero_dense] = 0
            dst.dense_signatures[zero_dense] = 0
            dst.dense_conflict[zero_dense] = 0

        for h in range(self.config.num_heads):
            pop = sub.deep_packed_coords[h] != -1
            if not pop.any():
                continue
            src_idx = pop.nonzero(as_tuple=False).squeeze(-1)
            src_packed = sub.deep_packed_coords[h, src_idx]
            h_t = torch.full_like(src_packed, h)
            dst_slots, found = dst.lookup_deep(src_packed, h_t, self.config.max_probe_steps)
            if not found.any():
                continue
            f_src = src_idx[found]
            f_dst = dst_slots[found]
            dst.deep_values[h, f_dst] -= w * sub.deep_values[h, f_src].to(dst.deep_values.dtype)
            dst.deep_mass[h, f_dst] = (dst.deep_mass[h, f_dst] - w * sub.deep_mass[h, f_src]).clamp_min(
                0.0
            )
            dst.deep_signatures[h, f_dst] -= w * sub.deep_signatures[h, f_src]
            dst.deep_conflict[h, f_dst] = (
                dst.deep_conflict[h, f_dst] - w * sub.deep_conflict[h, f_src]
            ).clamp_min(0.0)

            cleared = dst.deep_mass[h, f_dst] <= 1e-7
            if cleared.any():
                c_slots = f_dst[cleared]
                dst.deep_packed_coords[h, c_slots] = -1
                dst.deep_depth_idx[h, c_slots] = -1
                dst.deep_values[h, c_slots] = 0
                dst.deep_mass[h, c_slots] = 0
                dst.deep_signatures[h, c_slots] = 0
                dst.deep_conflict[h, c_slots] = 0

        # Remove matching overflow entries using ALL keys owned by `delta` (`cos >= 0.98`).
        if dst.overflow_count > 0:
            if isinstance(delta, DifferentiableLatticeMemory):
                sup_k = delta._layer_suppression_keys(device=dst.device)
                if sup_k is not None and sup_k.numel() > 0:
                    dst.purge_overflow_keys(sup_k, cos_threshold=0.98)
            else:
                if sub.overflow_count > 0:
                    dst.purge_overflow_keys(sub.overflow_keys[: sub.overflow_count], cos_threshold=0.98)
                if sub.suppressed_overflow_keys is not None and sub.suppressed_overflow_keys.numel() > 0:
                    dst.purge_overflow_keys(sub.suppressed_overflow_keys, cos_threshold=0.98)
        self._kv_log_complete = False

    # --- Ingestion from Existing KV Bank via Batched/Chunked Jacobi-PCG ---

    @torch.no_grad()
    def _solve_state_from_kv(
        self,
        keys: torch.Tensor,
        targets: torch.Tensor,
        omegas: torch.Tensor,
        *,
        chunk_size: int = 4096,
        pcg_steps: int | None = None,
        targets_are_per_head: bool = False,
        raw_payload_targets: torch.Tensor | None = None,
        populate_overflow: bool = True,
        target_state: LatticeMemoryState | None = None,
        anchor_state: LatticeMemoryState | None = None,
        base_anchor_states: list[tuple[LatticeMemoryState, float]] | None = None,
    ) -> LatticeMemoryState:
        """Build sparse multi-scale incidence operator per head and solve via Jacobi-PCG.

        When `anchor_state` is provided, applies Bayesian diagonal-precision anchoring
        `eff_alpha[node] = alpha_d + anchor_state.mass[node]` so incremental continual
        learning updates preserve existing facts on shared shallow nodes.
        """
        dev = self.main_state.device
        keys_f = keys.reshape(-1, self.config.key_dim).to(device=dev, dtype=torch.float32)
        om_f = omegas.reshape(-1).to(device=dev, dtype=torch.float32).clamp_min(1e-6)
        n_total = keys_f.shape[0]
        if target_state is not None:
            state = target_state
            state.zero_()
        else:
            state = LatticeMemoryState.empty(self.config, device=dev, dtype=self.main_state.dtype)
        if n_total == 0:
            return state

        steps = self.config.pcg_steps if pcg_steps is None else int(pcg_steps)
        tol = self.config.pcg_tol
        n_h = self.config.num_heads
        n_dense = self.config.num_dense_nodes
        m = self.config.effective_value_dim
        alphas_by_d = self.depth_alphas.to(device=dev, dtype=torch.float32)

        if targets_are_per_head:
            v_int_per_head = targets.to(device=dev, dtype=torch.float32)  # (N, H, m)
        else:
            v_int = self._project_down(
                targets.reshape(-1, self.config.shared_payload_dim).to(
                    device=dev, dtype=torch.float32
                )
            ).to(torch.float32)
            v_int_per_head = v_int.unsqueeze(1).expand(n_total, n_h, m)

        sigs = self.compute_signature(keys_f)  # (N, d_sig)

        # Route all keys once in chunks through the 3-stage block-recurrent router.
        p1_chunks: list[torch.Tensor] = []
        p2_chunks: list[torch.Tensor] = []
        p3_chunks: list[torch.Tensor] = []
        pw_chunks: list[torch.Tensor] = []
        max_stage = (
            3
            if any(d > 16 for d in self.config.dyadic_depths)
            else (2 if any(d > 4 for d in self.config.dyadic_depths) else 1)
        )
        c_step = max(1, int(chunk_size))
        for start in range(0, n_total, c_step):
            end = min(n_total, start + c_step)
            hp_c = self.router.sample_hierarchical_paths(
                keys_f[start:end], stochastic=False, max_stage=max_stage
            )
            p1_chunks.append(hp_c.p_coarse)
            if hp_c.p_mid is not None:
                p2_chunks.append(hp_c.p_mid)
            if hp_c.p_deep is not None:
                p3_chunks.append(hp_c.p_deep)
            pw_chunks.append(hp_c.path_weights)
        all_p1 = torch.cat(p1_chunks, dim=0)
        all_p2 = torch.cat(p2_chunks, dim=0) if p2_chunks else None
        all_p3 = torch.cat(p3_chunks, dim=0) if p3_chunks else None
        all_pw = torch.cat(pw_chunks, dim=0)
        del p1_chunks, p2_chunks, p3_chunks, pw_chunks

        # Precompute dense node alpha vector (length n_dense).
        dense_alphas_base = torch.zeros(n_dense, device=dev, dtype=torch.float32)
        for d in self.config.dense_depths:
            offset, cnt = self._dense_layout[d]
            dense_alphas_base[offset : offset + cnt] = alphas_by_d[self._depth_to_idx[d]]

        # Process one head at a time so peak memory stays strictly O(1 head) even at N = 10k+!
        for h in range(n_h):
            p1_h = all_p1[:, h, :, :]  # (N, P, k)
            p2_h = all_p2[:, h, :, :] if all_p2 is not None else p1_h
            p3_h = all_p3[:, h, :, :] if all_p3 is not None else p2_h
            pw_h = all_pw[:, h, :]  # (N, P)

            idx_parts: list[torch.Tensor] = []
            w_parts: list[torch.Tensor] = []
            deep_p_list: list[torch.Tensor] = []
            deep_di_list: list[torch.Tensor] = []
            deep_w_list: list[torch.Tensor] = []

            for d_idx, d in enumerate(self.config.dyadic_depths):
                paths_d = p1_h if d <= 4 else (p2_h if d <= 16 else p3_h)
                verts, bary_w = kuhn_barycentric_triangulate(paths_d, d)  # (N, P, V, k)
                comb_w = (pw_h.unsqueeze(-1) * bary_w).to(torch.float32).reshape(n_total, -1)
                if d <= self.config.dense_max_depth:
                    offset, _ = self._dense_layout[d]
                    ranks = (
                        combinatorial_rank(verts, d, self.config.simplex_dim, self.binom_table)
                        + offset
                    ).reshape(n_total, -1)
                    idx_parts.append(ranks)
                    w_parts.append(comb_w)
                else:
                    packed = pack_lattice_coords(verts, d_idx).reshape(n_total, -1)
                    deep_p_list.append(packed)
                    deep_di_list.append(
                        torch.full_like(packed, d_idx, dtype=torch.int16)
                    )
                    deep_w_list.append(comb_w)

            uniq_p = torch.empty(0, dtype=torch.int64, device=dev)
            uniq_slots = torch.empty(0, dtype=torch.long, device=dev)
            deep_alphas = torch.empty(0, dtype=torch.float32, device=dev)
            if deep_p_list:
                deep_packed_all = torch.cat(deep_p_list, dim=1)  # (N, S_deep)
                deep_didx_all = torch.cat(deep_di_list, dim=1)  # (N, S_deep)
                deep_w_all = torch.cat(deep_w_list, dim=1)  # (N, S_deep)
                del deep_p_list, deep_di_list, deep_w_list

                flat_p = deep_packed_all.reshape(-1)
                flat_di = deep_didx_all.reshape(-1)
                flat_w = deep_w_all.reshape(-1)
                nz_mask = flat_w > 0.0
                if nz_mask.any():
                    uniq_p, inv_nz = _unique_1d_safe(flat_p[nz_mask], return_inverse=True)
                    n_uniq_deep = uniq_p.shape[0]
                    uniq_didx = torch.zeros(n_uniq_deep, device=dev, dtype=torch.int16)
                    uniq_didx.scatter_(0, inv_nz, flat_di[nz_mask])
                    uniq_slots = state.allocate_deep_slots_head(
                        h, uniq_p, uniq_didx, self.config.max_probe_steps
                    )
                    full_local = torch.zeros_like(flat_p)
                    full_local[nz_mask] = inv_nz + n_dense
                    deep_local_idx = full_local.view_as(deep_packed_all)
                    deep_alphas = alphas_by_d[uniq_didx.to(torch.long)]
                    idx_parts.append(deep_local_idx)
                    w_parts.append(deep_w_all)
                del deep_packed_all, deep_didx_all, flat_p, flat_di, flat_w

            all_idx = torch.cat(idx_parts, dim=1)  # (N, S_total)
            all_w = torch.cat(w_parts, dim=1)  # (N, S_total)
            del idx_parts, w_parts

            # Compute incoming node mass before PCG (used both for stats & base-layer anchoring).
            num_local_nodes = n_dense + int(deep_alphas.shape[0])
            mass_vec = sparse_matvec_WT(
                all_idx, all_w, om_f.unsqueeze(-1), num_local_nodes
            ).squeeze(-1)

            # C1: Precision-anchored Laplace prior `eff_alpha[node] = alpha_d + existing_mass[node]`.
            dense_alphas_h = dense_alphas_base.clone()
            deep_alphas_h = deep_alphas.clone()
            if anchor_state is not None:
                if n_dense > 0:
                    dense_alphas_h = dense_alphas_h + anchor_state.dense_mass[h].clamp_min(0.0)
                if uniq_p.numel() > 0:
                    h_t = torch.full_like(uniq_p, h, dtype=torch.long)
                    anc_slots, anc_found = anchor_state.lookup_deep(
                        uniq_p, h_t, self.config.max_probe_steps
                    )
                    anc_m = torch.where(
                        anc_found,
                        anchor_state.deep_mass[h, anc_slots].clamp_min(0.0),
                        torch.zeros_like(deep_alphas_h),
                    )
                    deep_alphas_h = deep_alphas_h + anc_m

            if base_anchor_states:
                base_m_dense = torch.zeros(n_dense, device=dev, dtype=torch.float32)
                base_m_deep = torch.zeros_like(deep_alphas_h)
                h_t_b = (
                    torch.full_like(uniq_p, h, dtype=torch.long)
                    if uniq_p.numel() > 0
                    else None
                )
                for st_b, w_b in base_anchor_states:
                    if w_b <= 0.0:
                        continue
                    if n_dense > 0:
                        base_m_dense = base_m_dense + w_b * st_b.dense_mass[h].clamp_min(0.0)
                    if h_t_b is not None:
                        b_slots, b_found = st_b.lookup_deep(
                            uniq_p, h_t_b, self.config.max_probe_steps
                        )
                        base_m_deep = base_m_deep + w_b * torch.where(
                            b_found,
                            st_b.deep_mass[h, b_slots].clamp_min(0.0),
                            torch.zeros_like(base_m_deep),
                        )
                if n_dense > 0:
                    dense_alphas_h = dense_alphas_h + (
                        base_m_dense - mass_vec[:n_dense]
                    ).clamp_min(0.0)
                if deep_alphas_h.numel() > 0:
                    deep_alphas_h = deep_alphas_h + (
                        base_m_deep - mass_vec[n_dense:]
                    ).clamp_min(0.0)

            all_alphas = torch.cat([dense_alphas_h, deep_alphas_h], dim=0)

            v_h = v_int_per_head[:, h, :]  # (N, m)
            m_star = solve_pcg_fp32(
                all_idx,
                all_w,
                v_h,
                all_alphas,
                om_f,
                num_local_nodes,
                steps=steps,
                tol=tol,
            )
            assert isinstance(m_star, torch.Tensor)

            # Compute mass-weighted signatures and scale-invariant within-cell conflict variance:
            # mass * (1 - ||E[V]||^2 / E[||V||^2]). Smooth -> 0.0; opposing -> ~1.0.
            sig_vec = sparse_matvec_WT(
                all_idx, all_w, om_f.unsqueeze(-1) * sigs, num_local_nodes
            )
            val_sum = sparse_matvec_WT(
                all_idx, all_w, om_f.unsqueeze(-1) * v_h, num_local_nodes
            )
            v_sq = v_h.pow(2).sum(dim=-1, keepdim=True)
            val_sq_sum = sparse_matvec_WT(
                all_idx, all_w, om_f.unsqueeze(-1) * v_sq, num_local_nodes
            ).squeeze(-1)
            safe_mass = mass_vec.clamp_min(1e-8)
            mean_v_sq = (val_sum / safe_mass.unsqueeze(-1)).pow(2).sum(dim=-1)
            exp_v_sq = val_sq_sum / safe_mass
            cell_var_ratio = (1.0 - mean_v_sq / exp_v_sq.clamp_min(1e-8)).clamp(0.0, 1.0)
            conf_vec = torch.where(
                mass_vec > self.config.min_mass_threshold,
                mass_vec * cell_var_ratio,
                torch.zeros_like(mass_vec),
            )

            # Scatter into dense and deep storage for head h.
            if n_dense > 0:
                state.dense_values[h] = m_star[:n_dense].to(state.dense_values.dtype)
                state.dense_mass[h] = mass_vec[:n_dense]
                state.dense_signatures[h] = sig_vec[:n_dense]
                state.dense_conflict[h] = conf_vec[:n_dense]

            if uniq_slots.numel() > 0:
                owned = state.deep_packed_coords[h, uniq_slots] == uniq_p
                owned_slots = uniq_slots[owned]
                state.deep_values[h, owned_slots] = m_star[n_dense:][owned].to(
                    state.deep_values.dtype
                )
                state.deep_mass[h, owned_slots] = mass_vec[n_dense:][owned]
                state.deep_signatures[h, owned_slots] = sig_vec[n_dense:][owned]
                state.deep_conflict[h, owned_slots] = conf_vec[n_dense:][owned]

            del all_idx, all_w, all_alphas, m_star, mass_vec, sig_vec, val_sum, val_sq_sum, conf_vec

        state.has_writes = True
        if target_state is self._main_state and n_total > 0:
            # Direct solve into main_state bypasses the KV log unless caller records the full log.
            self._kv_log_complete = False

        # C8: Score residuals against the ACTUAL stored table AFTER hash-table insertion
        # (never against pre-eviction solver predictions!) so saturated/evicted entries
        # are reliably detected and routed into the exact overflow cache!
        if populate_overflow and self.config.overflow_capacity > 0:
            gt_payload = (
                raw_payload_targets.to(device=dev, dtype=torch.float32)
                if raw_payload_targets is not None
                else (
                    targets.reshape(-1, self.config.shared_payload_dim).to(
                        device=dev, dtype=torch.float32
                    )
                    if not targets_are_per_head
                    else self._project_up(v_int_per_head.mean(dim=1)).to(torch.float32)
                )
            )
            self._score_and_populate_overflow_on_states(
                state,
                [(state, 1.0)],
                keys_f,
                gt_payload,
                om_f,
                all_p1=all_p1,
                all_p2=all_p2,
                all_p3=all_p3,
                all_pw=all_pw,
                chunk_size=c_step,
            )

        return state

    @classmethod
    def from_existing_kv(
        cls,
        router: DistributionalLatticeRouter | None,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        omegas: torch.Tensor | None = None,
        config: LatticeConfig | None = None,
        chunk_size: int = 4096,
        pcg_steps: int | None = None,
        init_router: bool = False,
        populate_overflow: bool = True,
        geometry_fingerprint: str = "",
        record_kv_log: bool | None = None,
    ) -> DifferentiableLatticeMemory:
        """Ingest an existing `(N, key_dim)` + `(N, shared_payload_dim)` KV bank via Jacobi-PCG."""
        if config is None:
            if router is not None:
                config = router.config
            else:
                config = LatticeConfig(
                    key_dim=int(keys.shape[-1]),
                    shared_payload_dim=int(values.shape[-1]),
                    value_dim=min(1024, int(values.shape[-1])),
                )
        dev = keys.device
        if router is None:
            router = DistributionalLatticeRouter(config).to(dev)
            router.init_from_keys(keys)
        elif init_router:
            router.init_from_keys(keys)

        bank = cls(config=config, router=router, device=dev)
        bank.geometry_fingerprint = geometry_fingerprint

        keys_flat = keys.reshape(-1, config.key_dim)
        vals_flat = values.reshape(-1, config.shared_payload_dim)
        n_items = keys_flat.shape[0]
        om = (
            torch.ones(n_items, device=dev, dtype=torch.float32)
            if omegas is None
            else omegas.reshape(-1).to(device=dev, dtype=torch.float32)
        )
        bank.main_state = bank._solve_state_from_kv(
            keys_flat,
            vals_flat,
            om,
            chunk_size=chunk_size,
            pcg_steps=pcg_steps,
            targets_are_per_head=False,
            populate_overflow=populate_overflow,
            target_state=bank.main_state,
        )
        should_log = True if record_kv_log is None else bool(record_kv_log)
        if should_log and n_items > 0:
            bank.append_kv_log(keys_flat, vals_flat, om, in_main=True, deduplicate=False)
            bank._kv_log_complete = True
        elif n_items > 0:
            bank._kv_log_complete = False
        return bank

    # --- Chunky `AnyMemoryBank` Retrieval Compatibility ---

    def retrieve_as_bank(
        self,
        queries_by_order: dict[int, torch.Tensor],
        *,
        max_depth: int | None = None,
        iterative_deepening: bool = False,
        uncertainty: torch.Tensor | None = None,
        top_k: int | None = None,
    ) -> dict[int, RetrievedBank]:
        """Emit standard Chunky `RetrievedBank` dicts with uncollapsed `(depth, head_group)` slots."""
        results: dict[int, RetrievedBank] = {}
        for n_order, q in queries_by_order.items():
            squeezed_t = False
            if q.ndim == 2:
                q_in = q.unsqueeze(1)  # (B, 1, key_dim)
                squeezed_t = True
            else:
                q_in = q  # (B, T, key_dim)

            unc_in = uncertainty
            if unc_in is not None and squeezed_t and unc_in.ndim == 1:
                unc_in = unc_in.unsqueeze(1)

            readout = self.read_uncollapsed(
                q_in,
                max_depth=max_depth,
                iterative_deepening=iterative_deepening,
                uncertainty=unc_in,
            )

            keys_r = readout.slot_prototypes
            scores = readout.scores
            payloads = readout.slot_values
            valid = readout.valid_mask
            slot_depths: torch.Tensor = readout.depth_indices
            usefulness = torch.where(
                valid,
                1.0 / (1.0 + readout.conflict_scores.clamp_min(0.0)),
                torch.zeros_like(readout.conflict_scores),
            )

            k_avail = scores.shape[-1]
            if top_k is not None and 0 < top_k < k_avail:
                sel_scores = scores.masked_fill(~valid, -1e9)
                top_idx = torch.topk(sel_scores, k=top_k, dim=-1).indices
                keys_r = keys_r.gather(-2, top_idx.unsqueeze(-1).expand(*top_idx.shape, keys_r.shape[-1]))
                payloads = payloads.gather(
                    -2, top_idx.unsqueeze(-1).expand(*top_idx.shape, payloads.shape[-1])
                )
                scores = scores.gather(-1, top_idx)
                valid = valid.gather(-1, top_idx)
                usefulness = usefulness.gather(-1, top_idx)
                slot_depths = (
                    slot_depths.view(1, 1, k_avail).expand_as(sel_scores).gather(-1, top_idx)
                )

            results[int(n_order)] = RetrievedBank(
                keys_r=keys_r.to(q_in.dtype),
                scores=scores.to(torch.float32),
                shared_payloads=payloads.to(q_in.dtype),
                native_k={},
                native_v={},
                valid_mask=valid,
                record_ids=None,
                ngram_order=int(n_order),
                slot_usefulness=usefulness.to(torch.float32),
                slot_depths=slot_depths,
            )
        return results

    # --- Accounting, Telemetry & Checkpointing ---

    def table_telemetry(self) -> dict[str, float]:
        """Expose load-factor, linear-probe length, eviction, and overflow telemetry."""
        if self._main_state is None:
            out: dict[str, float] = {
                "dense_populated_nodes": 0.0,
                "deep_populated_nodes": 0.0,
                "deep_capacity": 0.0,
                "deep_load_factor": 0.0,
                "collision_evictions": 0.0,
                "overflow_count": 0.0,
            }
        else:
            out = dict(
                self._main_state.table_telemetry(
                    min_mass_threshold=self.config.min_mass_threshold
                )
            )
        if self._delta_state is None:
            out["delta_deep_populated_nodes"] = 0.0
            out["delta_deep_load_factor"] = 0.0
            out["delta_overflow_count"] = 0.0
        else:
            delta_t = self._delta_state.table_telemetry(
                min_mass_threshold=self.config.min_mass_threshold
            )
            out["delta_deep_populated_nodes"] = delta_t["deep_populated_nodes"]
            out["delta_deep_load_factor"] = delta_t["deep_load_factor"]
            out["delta_overflow_count"] = delta_t["overflow_count"]
        return out

    def byte_accounting(self) -> KBByteAccounting:
        """Estimate byte footprint across dense, deep, and overflow storage."""
        if self._main_state is None:
            return KBByteAccounting(
                num_records=0,
                bytes_per_record=0,
                total_payload_bytes=0,
                metadata_bytes=0,
                index_overhead_bytes=0,
            )
        st = self._main_state
        val_bytes = st.dense_values.element_size()
        dense_nodes = st.dense_values.shape[0] * st.dense_values.shape[1]
        deep_pop = st.num_populated_deep_nodes
        ovf_cnt = st.overflow_count
        m = self.config.effective_value_dim
        d_sig = self.config.signature_dim

        payload_bytes = (dense_nodes + deep_pop) * m * val_bytes + ovf_cnt * self.config.shared_payload_dim * val_bytes
        meta_bytes = (dense_nodes + deep_pop) * (d_sig * 4 + 8) + deep_pop * 10
        index_bytes = st.deep_packed_coords.numel() * 8 + ovf_cnt * self.config.key_dim * 4
        total_nodes = max(1, dense_nodes + deep_pop + ovf_cnt)
        return KBByteAccounting(
            num_records=dense_nodes + deep_pop + ovf_cnt,
            bytes_per_record=payload_bytes // total_nodes,
            total_payload_bytes=payload_bytes,
            metadata_bytes=meta_bytes,
            index_overhead_bytes=index_bytes,
        )

    def _serialize_payload(self) -> dict[str, Any]:
        """Serialize config, weights, states, and optional compact KV log using pure primitives/tensors."""
        mod_sd = {str(k): v.detach().cpu() for k, v in self.state_dict().items()}
        main_sd = {
            str(k): (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in self.main_state.state_dict().items()
        }
        delta_sd = {
            str(k): (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in self.delta_state.state_dict().items()
        }
        payload: dict[str, Any] = {
            "format_version": 3,
            "config": self.config.to_dict(),
            "module_state_dict": mod_sd,
            "main_state": main_sd,
            "delta_state": delta_sd,
            "geometry_fingerprint": str(self.geometry_fingerprint),
            "kv_log_complete": bool(self._kv_log_complete),
        }
        if self._kv_log_count > 0 and self._kv_log_keys:
            payload["kv_log"] = {
                "keys": torch.cat(self._kv_log_keys, dim=0).cpu(),
                "values": torch.cat(self._kv_log_values, dim=0).cpu(),
                "omegas": torch.cat(self._kv_log_omegas, dim=0).cpu(),
                "source_ids": list(self._kv_log_source_ids),
                "steps": list(self._kv_log_steps),
                "in_main": list(self._kv_log_in_main),
                "prior_main_om": list(self._kv_log_prior_main_om),
            }
        return payload

    def _restore_kv_log_from_payload(self, ckpt: dict[str, Any]) -> None:
        kv_log = ckpt.get("kv_log")
        if isinstance(kv_log, dict) and "keys" in kv_log and "values" in kv_log:
            k_t = kv_log["keys"]
            v_t = kv_log["values"]
            o_t = kv_log.get("omegas")
            if o_t is None:
                o_t = torch.ones((k_t.shape[0],), dtype=torch.float32)
            self.append_kv_log(
                k_t,
                v_t,
                o_t,
                source_ids=kv_log.get("source_ids"),
                steps=kv_log.get("steps"),
                in_main=True,
                deduplicate=False,
            )
            saved_in_main = kv_log.get("in_main")
            if isinstance(saved_in_main, list) and len(saved_in_main) == self._kv_log_count:
                self._kv_log_in_main = [bool(x) for x in saved_in_main]
            saved_pm = kv_log.get("prior_main_om")
            if isinstance(saved_pm, list) and len(saved_pm) == self._kv_log_count:
                self._kv_log_prior_main_om = [float(x) for x in saved_pm]
        if "kv_log_complete" in ckpt:
            self._kv_log_complete = bool(ckpt["kv_log_complete"])
        else:
            has_any_writes = bool(
                (self._main_state is not None and self._main_state.has_writes)
                or (self._delta_state is not None and self._delta_state.has_writes)
            )
            self._kv_log_complete = not has_any_writes

    def save(self, path: str | Path) -> None:
        """Save router, projections, config, and main/delta lattice states atomically for `weights_only=True`."""
        _atomic_torch_save(self._serialize_payload(), Path(path))

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        map_location: str | torch.device | None = "cpu",
        mmap: bool = False,
    ) -> DifferentiableLatticeMemory:
        """Load a saved `DifferentiableLatticeMemory` checkpoint strictly with `weights_only=True`."""
        load_kw: dict[str, Any] = {"map_location": map_location, "weights_only": True}
        if mmap:
            load_kw["mmap"] = True
        ckpt = torch.load(Path(path), **load_kw)
        config = LatticeConfig.from_dict(ckpt["config"])
        dev = map_location if map_location is not None else "cpu"
        bank = cls(config=config, device=dev)
        bank.load_state_dict(ckpt["module_state_dict"], strict=True)
        bank.main_state = LatticeMemoryState.from_state_dict(ckpt["main_state"])
        bank.delta_state = LatticeMemoryState.from_state_dict(ckpt["delta_state"])
        bank.geometry_fingerprint = str(ckpt.get("geometry_fingerprint", ""))
        bank._restore_kv_log_from_payload(ckpt)
        if not mmap and map_location is not None:
            bank.to(device=map_location)
        return bank


# Canonical alias matching Chunky's `*MemoryBank` naming convention.
LatticeMemoryBank = DifferentiableLatticeMemory


# ---------------------------------------------------------------------------
# 8. Exact Linear Multi-Tenant Composition (`LayeredLatticeBank`)
# ---------------------------------------------------------------------------


class LayeredLatticeBank:
    """Exact linear multi-tenant composition of multiple `DifferentiableLatticeMemory` layers.

    Supports `base + domain + session` composition with exact linearity
    `R_composed(k) = sum_l w_l * R_l(k)`, preserving 0 -> 0 miss abstention and
    Chunky `retrieve_as_bank` compatibility.
    """

    def __init__(
        self,
        layers: list[DifferentiableLatticeMemory],
        *,
        layer_weights: list[float] | None = None,
    ) -> None:
        if not layers:
            raise ValueError("LayeredLatticeBank requires at least one layer")
        self.layers = list(layers)
        if layer_weights is None:
            self.layer_weights = [1.0] * len(self.layers)
        else:
            if len(layer_weights) != len(self.layers):
                raise ValueError("layer_weights must match len(layers)")
            self.layer_weights = [float(w) for w in layer_weights]

    @property
    def geometry_fingerprint(self) -> str:
        return self.layers[0].geometry_fingerprint

    @property
    def num_records(self) -> int:
        return sum(layer.num_records for layer in self.layers)

    def to(self, device: torch.device | str) -> LayeredLatticeBank:
        for layer in self.layers:
            layer.to(device)
        return self

    def byte_accounting(self) -> KBByteAccounting:
        parts = [layer.byte_accounting() for layer in self.layers]
        tot_recs = sum(p.num_records for p in parts)
        tot_pay = sum(p.total_payload_bytes for p in parts)
        tot_meta = sum(p.metadata_bytes for p in parts)
        tot_idx = sum(p.index_overhead_bytes for p in parts)
        return KBByteAccounting(
            num_records=tot_recs,
            bytes_per_record=tot_pay // max(1, tot_recs),
            total_payload_bytes=tot_pay,
            metadata_bytes=tot_meta,
            index_overhead_bytes=tot_idx,
        )

    def _layers_share_geometry(self) -> bool:
        base = self.layers[0]
        return all(
            (layer.router is base.router)
            and (layer.config.dyadic_depths == base.config.dyadic_depths)
            and (layer.config.num_heads == base.config.num_heads)
            and (layer.config.simplex_dim == base.config.simplex_dim)
            and (layer.config.effective_value_dim == base.config.effective_value_dim)
            for layer in self.layers[1:]
        )

    def read_uncollapsed(
        self,
        keys: torch.Tensor,
        *,
        max_depth: int | None = None,
        iterative_deepening: bool = False,
        uncertainty: torch.Tensor | None = None,
        stochastic: bool = False,
    ) -> LatticeReadout:
        """Read composed uncollapsed slots across all layers.

        When layers share router & lattice geometry (the standard base + domain + session
        or negative-unlearning stack), accumulates raw vertex statistics linearly across all
        layers FIRST and gates ONCE on the composed totals — guaranteeing bit-for-bit parity
        with `materialize().read_uncollapsed(...)` even for sparse delta & negative layers!
        """
        if self._layers_share_geometry():
            states_with_weights: list[tuple[LatticeMemoryState, float]] = []
            has_any_ovf = any(
                w > 0.0
                and (
                    layer.main_state.overflow_count > 0
                    or (layer.delta_state.has_writes and layer.delta_state.overflow_count > 0)
                )
                for layer, w in zip(self.layers, self.layer_weights, strict=True)
            )
            state_suppression_keys: list[torch.Tensor | None] | None = [] if has_any_ovf else None
            q_dev = keys.device
            for layer_idx, (layer, w) in enumerate(
                zip(self.layers, self.layer_weights, strict=True)
            ):
                states_with_weights.append((layer.main_state, w))
                if state_suppression_keys is not None:
                    # Attach layer's full KV log keys to its earliest state (main_state) so any
                    # later layer (positive update OR negative unlearn) masks earlier layers'
                    # stale overflow entries without suppressing this layer's own main_state!
                    if layer_idx > 0 and w != 0.0:
                        state_suppression_keys.append(layer._get_kv_log_keys_norm(device=q_dev))
                    else:
                        state_suppression_keys.append(None)
                if layer.delta_state.has_writes:
                    states_with_weights.append((layer.delta_state, w))
                    if state_suppression_keys is not None:
                        # delta_state already carries its own `suppressed_overflow_keys`.
                        state_suppression_keys.append(None)
            return self.layers[0]._read_uncollapsed_from_states(
                keys,
                states_with_weights,
                max_depth=max_depth,
                iterative_deepening=iterative_deepening,
                uncertainty=uncertainty,
                stochastic=stochastic,
                state_suppression_keys=state_suppression_keys,
            )

        # Fallback for heterogeneous routers/configs: sum per-layer readouts.
        readouts = [
            layer.read_uncollapsed(
                keys,
                max_depth=max_depth,
                iterative_deepening=iterative_deepening,
                uncertainty=uncertainty,
                stochastic=stochastic,
            )
            for layer in self.layers
        ]
        r0 = readouts[0]
        w0 = self.layer_weights[0]

        slot_values = w0 * r0.slot_values
        reconstructed = w0 * r0.reconstructed
        scores = r0.scores.clone()
        valid_mask = r0.valid_mask.clone()
        sig_accum = r0.slot_signatures * r0.scores.unsqueeze(-1)
        proto_accum = r0.slot_prototypes * r0.scores.unsqueeze(-1)
        conflict_scores = r0.conflict_scores.clone()
        tier_reached = r0.tier_reached.clone()
        depths_set = set(r0.depths_evaluated)
        stages_set = set(r0.stages_evaluated)
        dense_lookups = r0.dense_table_lookups
        deep_lookups = r0.deep_table_lookups

        for layer_w, ro in zip(self.layer_weights[1:], readouts[1:], strict=True):
            slot_values = slot_values + layer_w * ro.slot_values
            reconstructed = reconstructed + layer_w * ro.reconstructed
            scores = torch.maximum(scores, ro.scores)
            valid_mask = valid_mask | ro.valid_mask
            sig_accum = sig_accum + ro.slot_signatures * ro.scores.unsqueeze(-1)
            proto_accum = proto_accum + ro.slot_prototypes * ro.scores.unsqueeze(-1)
            conflict_scores = torch.maximum(conflict_scores, ro.conflict_scores)
            tier_reached = torch.maximum(tier_reached, ro.tier_reached)
            depths_set.update(ro.depths_evaluated)
            stages_set.update(ro.stages_evaluated)
            dense_lookups += ro.dense_table_lookups
            deep_lookups += ro.deep_table_lookups

        slot_sigs = torch.where(
            valid_mask.unsqueeze(-1),
            F.normalize(sig_accum, dim=-1, eps=1e-8),
            torch.zeros_like(sig_accum),
        )
        slot_protos = torch.where(
            valid_mask.unsqueeze(-1),
            F.normalize(proto_accum, dim=-1, eps=1e-8),
            torch.zeros_like(proto_accum),
        )
        slot_values = torch.where(
            valid_mask.unsqueeze(-1), slot_values, torch.zeros_like(slot_values)
        )
        early_exit_frac = float((tier_reached < 2).to(torch.float32).mean().item())
        return LatticeReadout(
            slot_values=slot_values,
            slot_signatures=slot_sigs,
            slot_prototypes=slot_protos,
            scores=scores,
            valid_mask=valid_mask,
            depth_indices=r0.depth_indices,
            head_group_indices=r0.head_group_indices,
            conflict_scores=conflict_scores,
            reconstructed=reconstructed,
            depths_evaluated=tuple(sorted(depths_set)),
            stages_evaluated=tuple(sorted(stages_set)),
            tier_reached=tier_reached,
            early_exit_fraction=early_exit_frac,
            dense_table_lookups=dense_lookups,
            deep_table_lookups=deep_lookups,
        )

    def _base_prefix_layer(self) -> DifferentiableLatticeMemory | LayeredLatticeBank | None:
        if len(self.layers) <= 1:
            return None
        if len(self.layers) == 2 and self.layer_weights[0] == 1.0:
            return self.layers[0]
        return LayeredLatticeBank(self.layers[:-1], layer_weights=self.layer_weights[:-1])

    @torch.no_grad()
    def write_delta(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        omegas: torch.Tensor | None = None,
        lr: float | None = None,
        check_overflow: bool = True,
        record_for_compaction: bool = True,
        source_ids: list[str] | None = None,
        steps: list[int] | None = None,
    ) -> dict[str, float]:
        """Residual-fitted delta write into the top layer against all underlying base layers."""
        top = self.layers[-1]
        base_prefix = self._base_prefix_layer()
        return top.write_delta(
            keys,
            values,
            omegas=omegas,
            lr=lr,
            check_overflow=check_overflow,
            record_for_compaction=record_for_compaction,
            base_layer=base_prefix,
            source_ids=source_ids,
            steps=steps,
        )

    @torch.no_grad()
    def compact_delta(
        self,
        *,
        merger: Callable[[LatticeMemoryState, LatticeMemoryState, LatticeConfig], LatticeMemoryState]
        | None = None,
        decay: float | None = None,
        pcg_steps: int | None = None,
        populate_overflow: bool = True,
    ) -> dict[str, float]:
        """Compact the top layer's delta state while anchoring against underlying base layers."""
        top = self.layers[-1]
        base_prefix = self._base_prefix_layer()
        return top.compact_delta(
            merger=merger,
            decay=decay,
            pcg_steps=pcg_steps,
            base_layer=base_prefix,
            populate_overflow=populate_overflow,
        )

    @torch.no_grad()
    def materialize(self) -> DifferentiableLatticeMemory:
        """Materialize linearly composed layers (sharing router/config) into a single bank."""
        base = self.layers[0]
        merged = DifferentiableLatticeMemory(
            config=LatticeConfig.from_dict(base.config.to_dict()),
            router=base.router,
            device=base.main_state.device,
            dtype=base.main_state.dtype,
        )
        merged.load_state_dict(base.state_dict(), strict=True)
        merged.geometry_fingerprint = base.geometry_fingerprint
        for layer_idx, (layer, weight) in enumerate(
            zip(self.layers, self.layer_weights, strict=True)
        ):
            if layer_idx > 0 and weight != 0.0 and merged.main_state.overflow_count > 0:
                sup_k = layer._layer_suppression_keys(device=merged.main_state.device)
                if sup_k is not None and sup_k.numel() > 0:
                    merged.main_state.purge_overflow_keys(sup_k, cos_threshold=0.98)
            if layer.main_state.has_writes:
                merged._merge_state_into(merged.main_state, layer.main_state, weight=weight)
            if layer.delta_state.has_writes:
                merged._merge_state_into(merged.main_state, layer.delta_state, weight=weight)
        # Clean any zero/negative-mass cells produced by negative unlearning layer_weights.
        st = merged.main_state
        st.dense_mass.clamp_min_(0.0)
        st.dense_conflict.clamp_min_(0.0)
        st.deep_mass.clamp_min_(0.0)
        st.deep_conflict.clamp_min_(0.0)
        zero_dense = st.dense_mass <= 1e-7
        if zero_dense.any():
            st.dense_values[zero_dense] = 0
            st.dense_signatures[zero_dense] = 0
            st.dense_conflict[zero_dense] = 0
        zero_deep = (st.deep_packed_coords != -1) & (st.deep_mass <= 1e-7)
        if zero_deep.any():
            st.deep_packed_coords[zero_deep] = -1
            st.deep_depth_idx[zero_deep] = -1
            st.deep_values[zero_deep] = 0
            st.deep_mass[zero_deep] = 0
            st.deep_signatures[zero_deep] = 0
            st.deep_conflict[zero_deep] = 0
        if len(self.layers) == 1 and self.layer_weights[0] == 1.0:
            merged._kv_log_keys = [t.clone() for t in base._kv_log_keys]
            merged._kv_log_values = [t.clone() for t in base._kv_log_values]
            merged._kv_log_omegas = [t.clone() for t in base._kv_log_omegas]
            merged._kv_log_source_ids = list(base._kv_log_source_ids)
            merged._kv_log_steps = list(base._kv_log_steps)
            merged._kv_log_in_main = [True] * base._kv_log_count
            merged._kv_log_prior_main_om = [0.0] * base._kv_log_count
            merged._kv_log_count = base._kv_log_count
            merged._kv_log_complete = base._kv_log_complete
            merged._kv_log_keys_norm_cache = None
        else:
            merged.clear_kv_log()
            merged._kv_log_complete = False
        return merged

    def retrieve_as_bank(
        self,
        queries_by_order: dict[int, torch.Tensor],
        *,
        max_depth: int | None = None,
        iterative_deepening: bool = False,
        uncertainty: torch.Tensor | None = None,
        top_k: int | None = None,
    ) -> dict[int, RetrievedBank]:
        """Chunky `AnyMemoryBank` retrieval interface over composed layers."""
        results: dict[int, RetrievedBank] = {}
        for n_order, q in queries_by_order.items():
            q_in = q.unsqueeze(1) if q.ndim == 2 else q
            unc_in = uncertainty
            if unc_in is not None and q.ndim == 2 and unc_in.ndim == 1:
                unc_in = unc_in.unsqueeze(1)
            ro = self.read_uncollapsed(
                q_in,
                max_depth=max_depth,
                iterative_deepening=iterative_deepening,
                uncertainty=unc_in,
            )
            keys_r = ro.slot_prototypes
            scores = ro.scores
            payloads = ro.slot_values
            valid = ro.valid_mask
            slot_depths: torch.Tensor = ro.depth_indices
            usefulness = torch.where(
                valid,
                1.0 / (1.0 + ro.conflict_scores.clamp_min(0.0)),
                torch.zeros_like(ro.conflict_scores),
            )
            if top_k is not None and 0 < top_k < scores.shape[-1]:
                k_avail = scores.shape[-1]
                sel = scores.masked_fill(~valid, -1e9)
                top_idx = torch.topk(sel, k=top_k, dim=-1).indices
                keys_r = keys_r.gather(-2, top_idx.unsqueeze(-1).expand(*top_idx.shape, keys_r.shape[-1]))
                payloads = payloads.gather(
                    -2, top_idx.unsqueeze(-1).expand(*top_idx.shape, payloads.shape[-1])
                )
                scores = scores.gather(-1, top_idx)
                valid = valid.gather(-1, top_idx)
                usefulness = usefulness.gather(-1, top_idx)
                slot_depths = (
                    slot_depths.view(1, 1, k_avail).expand_as(sel).gather(-1, top_idx)
                )
            results[int(n_order)] = RetrievedBank(
                keys_r=keys_r.to(q_in.dtype),
                scores=scores.to(torch.float32),
                shared_payloads=payloads.to(q_in.dtype),
                native_k={},
                native_v={},
                valid_mask=valid,
                record_ids=None,
                ngram_order=int(n_order),
                slot_usefulness=usefulness.to(torch.float32),
                slot_depths=slot_depths,
            )
        return results


# ---------------------------------------------------------------------------
# 9. Multi-Order Lattice Bank (`MultiOrderLatticeBank`)
# ---------------------------------------------------------------------------


class MultiOrderLatticeBank:
    """Per-order bundle of `DifferentiableLatticeMemory` / `LayeredLatticeBank` matching Chunky's n-gram orders."""

    def __init__(
        self,
        lattices: dict[int, DifferentiableLatticeMemory | LayeredLatticeBank],
        *,
        geometry_fingerprint: str = "",
    ) -> None:
        if not lattices:
            raise ValueError("MultiOrderLatticeBank requires at least one n-gram order lattice")
        self.lattices: dict[int, DifferentiableLatticeMemory | LayeredLatticeBank] = {
            int(n): bank for n, bank in lattices.items()
        }
        self.geometry_fingerprint = (
            geometry_fingerprint
            or next(iter(self.lattices.values())).geometry_fingerprint
        )

    @property
    def ngram_orders(self) -> tuple[int, ...]:
        return tuple(sorted(self.lattices.keys()))

    @property
    def num_records(self) -> int:
        return sum(bank.num_records for bank in self.lattices.values())

    def to(self, device: torch.device | str) -> MultiOrderLatticeBank:
        for bank in self.lattices.values():
            bank.to(device)
        return self

    def clone_lattice(self, *, share_router: bool = True) -> MultiOrderLatticeBank:
        out: dict[int, DifferentiableLatticeMemory | LayeredLatticeBank] = {}
        for n, bank in self.lattices.items():
            if isinstance(bank, LayeredLatticeBank):
                out[n] = LayeredLatticeBank(
                    [l.clone_lattice(share_router=share_router) for l in bank.layers],
                    layer_weights=list(bank.layer_weights),
                )
            else:
                out[n] = bank.clone_lattice(share_router=share_router)
        return MultiOrderLatticeBank(out, geometry_fingerprint=self.geometry_fingerprint)

    def write_delta(
        self,
        keys_by_order: dict[int, torch.Tensor],
        values: torch.Tensor,
        *,
        omegas: torch.Tensor | None = None,
        lr: float | None = None,
        check_overflow: bool = True,
        record_for_compaction: bool = True,
        base_bank: MultiOrderLatticeBank | DifferentiableLatticeMemory | LayeredLatticeBank | None = None,
        source_ids: list[str] | None = None,
        steps: list[int] | None = None,
    ) -> dict[str, float]:
        """Write online deltas into each matching order's lattice (residual-fitted when layered)."""
        total_written = 0.0
        residuals: list[float] = []
        ovf_total = 0.0
        for n, keys in keys_by_order.items():
            bank = self.lattices.get(int(n))
            if bank is None:
                continue
            if base_bank is not None:
                base_n: DifferentiableLatticeMemory | LayeredLatticeBank | None = (
                    base_bank.lattices.get(int(n))
                    if isinstance(base_bank, MultiOrderLatticeBank)
                    else base_bank
                )
            else:
                base_n = None
            if isinstance(bank, LayeredLatticeBank) and base_n is None:
                stats = bank.write_delta(
                    keys,
                    values,
                    omegas=omegas,
                    lr=lr,
                    check_overflow=check_overflow,
                    record_for_compaction=record_for_compaction,
                    source_ids=source_ids,
                    steps=steps,
                )
            else:
                target = bank.layers[-1] if isinstance(bank, LayeredLatticeBank) else bank
                eff_base: DifferentiableLatticeMemory | LayeredLatticeBank | None = base_n
                if isinstance(bank, LayeredLatticeBank) and base_n is not None:
                    b_layers = (
                        list(base_n.layers) if isinstance(base_n, LayeredLatticeBank) else [base_n]
                    )
                    b_weights = (
                        list(base_n.layer_weights)
                        if isinstance(base_n, LayeredLatticeBank)
                        else [1.0]
                    )
                    eff_base = LayeredLatticeBank(
                        b_layers + list(bank.layers[:-1]),
                        layer_weights=b_weights + list(bank.layer_weights[:-1]),
                    )
                stats = target.write_delta(
                    keys,
                    values,
                    omegas=omegas,
                    lr=lr,
                    check_overflow=check_overflow,
                    record_for_compaction=record_for_compaction,
                    base_layer=eff_base,
                    source_ids=source_ids,
                    steps=steps,
                )
            total_written += stats["num_written"]
            residuals.append(stats["mean_residual"])
            ovf_total += stats["overflow_added"]
        return {
            "num_written": total_written,
            "mean_residual": sum(residuals) / max(1, len(residuals)),
            "overflow_added": ovf_total,
        }

    def compact_delta(
        self,
        *,
        merger: Callable[[LatticeMemoryState, LatticeMemoryState, LatticeConfig], LatticeMemoryState]
        | None = None,
        decay: float | None = None,
        pcg_steps: int | None = None,
        base_bank: MultiOrderLatticeBank | DifferentiableLatticeMemory | LayeredLatticeBank | None = None,
        populate_overflow: bool = True,
    ) -> dict[str, float]:
        """Compact delta states across all orders."""
        buffered = 0.0
        for n, bank in self.lattices.items():
            base_n: DifferentiableLatticeMemory | LayeredLatticeBank | None = None
            if base_bank is not None:
                base_n = (
                    base_bank.lattices.get(int(n))
                    if isinstance(base_bank, MultiOrderLatticeBank)
                    else base_bank
                )
            if isinstance(bank, LayeredLatticeBank) and base_n is None:
                info = bank.compact_delta(
                    merger=merger,
                    decay=decay,
                    pcg_steps=pcg_steps,
                    populate_overflow=populate_overflow,
                )
            else:
                target = bank.layers[-1] if isinstance(bank, LayeredLatticeBank) else bank
                info = target.compact_delta(
                    merger=merger,
                    decay=decay,
                    pcg_steps=pcg_steps,
                    base_layer=base_n,
                    populate_overflow=populate_overflow,
                )
            buffered += info.get("buffered_items", 0.0)
        return {"orders_compacted": float(len(self.lattices)), "buffered_items": buffered}

    def retrieve_as_bank(
        self,
        queries_by_order: dict[int, torch.Tensor],
        *,
        max_depth: int | None = None,
        iterative_deepening: bool = False,
        uncertainty: torch.Tensor | None = None,
        top_k: int | None = None,
    ) -> dict[int, RetrievedBank]:
        """Route each n-gram query order through its corresponding lattice."""
        results: dict[int, RetrievedBank] = {}
        fallback = next(iter(self.lattices.values()))
        for n_order, q in queries_by_order.items():
            bank = self.lattices.get(int(n_order), fallback)
            part = bank.retrieve_as_bank(
                {int(n_order): q},
                max_depth=max_depth,
                iterative_deepening=iterative_deepening,
                uncertainty=uncertainty,
                top_k=top_k,
            )
            results.update(part)
        return results

    def layer_over(
        self,
        base: MultiOrderLatticeBank | DifferentiableLatticeMemory | LayeredLatticeBank,
        *,
        base_weight: float = 1.0,
        delta_weight: float = 1.0,
    ) -> MultiOrderLatticeBank:
        """Linearly compose this delta bundle over `base` via `LayeredLatticeBank` per order."""
        composed: dict[int, DifferentiableLatticeMemory | LayeredLatticeBank] = {}
        all_orders = sorted(
            set(self.lattices.keys())
            | (set(base.lattices.keys()) if isinstance(base, MultiOrderLatticeBank) else set())
        )
        for n in all_orders:
            b_n = base.lattices.get(n) if isinstance(base, MultiOrderLatticeBank) else base
            d_n = self.lattices.get(n)
            if b_n is None and d_n is not None:
                composed[n] = d_n
            elif d_n is None and b_n is not None:
                composed[n] = b_n
            elif b_n is not None and d_n is not None:
                b_layers = list(b_n.layers) if isinstance(b_n, LayeredLatticeBank) else [b_n]
                b_weights = (
                    [w * base_weight for w in b_n.layer_weights]
                    if isinstance(b_n, LayeredLatticeBank)
                    else [base_weight]
                )
                d_layers = list(d_n.layers) if isinstance(d_n, LayeredLatticeBank) else [d_n]
                d_weights = (
                    [w * delta_weight for w in d_n.layer_weights]
                    if isinstance(d_n, LayeredLatticeBank)
                    else [delta_weight]
                )
                composed[n] = LayeredLatticeBank(
                    b_layers + d_layers,
                    layer_weights=b_weights + d_weights,
                )
        return MultiOrderLatticeBank(composed, geometry_fingerprint=self.geometry_fingerprint)

    def byte_accounting(self) -> KBByteAccounting:
        parts = [bank.byte_accounting() for bank in self.lattices.values()]
        tot_recs = sum(p.num_records for p in parts)
        tot_pay = sum(p.total_payload_bytes for p in parts)
        tot_meta = sum(p.metadata_bytes for p in parts)
        tot_idx = sum(p.index_overhead_bytes for p in parts)
        return KBByteAccounting(
            num_records=tot_recs,
            bytes_per_record=tot_pay // max(1, tot_recs),
            total_payload_bytes=tot_pay,
            metadata_bytes=tot_meta,
            index_overhead_bytes=tot_idx,
        )

    def save(self, path: str | Path) -> None:
        orders_payload: dict[int, dict[str, Any]] = {}
        for n, bank in self.lattices.items():
            mat = bank.materialize() if isinstance(bank, LayeredLatticeBank) else bank
            orders_payload[int(n)] = mat._serialize_payload()
        _atomic_torch_save(
            {
                "format_version": 3,
                "kind": "multi_order_lattice",
                "geometry_fingerprint": str(self.geometry_fingerprint),
                "orders": orders_payload,
            },
            Path(path),
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        map_location: str | torch.device | None = "cpu",
        mmap: bool = False,
    ) -> MultiOrderLatticeBank:
        load_kw: dict[str, Any] = {"map_location": map_location, "weights_only": True}
        if mmap:
            load_kw["mmap"] = True
        ckpt = torch.load(Path(path), **load_kw)
        dev = map_location if map_location is not None else "cpu"
        lattices: dict[int, DifferentiableLatticeMemory | LayeredLatticeBank] = {}
        for n, data in ckpt["orders"].items():
            cfg = LatticeConfig.from_dict(data["config"])
            bank = DifferentiableLatticeMemory(config=cfg, device=dev)
            bank.load_state_dict(data["module_state_dict"], strict=True)
            bank.main_state = LatticeMemoryState.from_state_dict(data["main_state"])
            bank.delta_state = LatticeMemoryState.from_state_dict(data["delta_state"])
            bank.geometry_fingerprint = str(data.get("geometry_fingerprint", ""))
            bank._restore_kv_log_from_payload(data)
            if not mmap and map_location is not None:
                bank.to(device=map_location)
            lattices[int(n)] = bank
        return cls(lattices, geometry_fingerprint=str(ckpt.get("geometry_fingerprint", "")))


# ---------------------------------------------------------------------------
# 10. Anchored Replay Promotion & Universal Bank Merging (C3)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _promote_single_delta_into(
    base: DifferentiableLatticeMemory | LayeredLatticeBank,
    delta: DifferentiableLatticeMemory | LayeredLatticeBank,
    *,
    decay: float = 1.0,
    pcg_steps: int | None = None,
    in_place: bool = False,
    vcycle_merger: Any | None = None,
) -> tuple[DifferentiableLatticeMemory, dict[str, Any]]:
    """Promote a single-order session delta into `base` via precision-anchored KV replay.

    When `delta` carries its compact KV replay log, replays `(K, V, Omega)` into `base`
    solving the residual `(V - R_base(K))` anchored with `eff_alpha = alpha_d + base.mass`.
    When `delta` has no KV log (opaque bank), falls back to `vcycle_merger` or ridge-corrected
    `merge_mass_weighted`.
    """
    base_mat = base.materialize() if isinstance(base, LayeredLatticeBank) else base
    if in_place and not isinstance(base, LayeredLatticeBank):
        target = base_mat
    else:
        target = base_mat.clone_lattice(share_router=True)
    target_was_complete = bool(target._kv_log_complete)
    if target.delta_state.has_writes:
        target.compact_delta(decay=1.0, pcg_steps=pcg_steps)

    if isinstance(delta, LayeredLatticeBank):
        can_extract_top = len(delta.layers) == 1 or (
            len(delta.layers) == 2 and delta.layers[0] is base
        )
        delta_src = delta.layers[-1]
    else:
        can_extract_top = True
        delta_src = delta

    # ONLY replay delta's KV log when `delta_src._kv_log_complete` is strictly True!
    kv = (
        delta_src.get_kv_log(device=target.main_state.device)
        if (can_extract_top and delta_src._kv_log_complete)
        else None
    )
    if kv is not None and vcycle_merger is None:
        k_log, v_log, om_log = kv
        sids_log = (
            list(delta_src._kv_log_source_ids)
            if len(delta_src._kv_log_source_ids) == int(k_log.shape[0])
            else None
        )
        steps_log = (
            list(delta_src._kv_log_steps)
            if len(delta_src._kv_log_steps) == int(k_log.shape[0])
            else None
        )
        # Deduplicate replayed log keeping latest entry per key (`cos >= 0.98`).
        k_log, v_log, om_log, sids_log, steps_log = target._deduplicate_kv_batch(
            k_log, v_log, om_log, source_ids=sids_log, steps=steps_log, cos_threshold=0.98
        )

        dec = float(decay)
        if dec != 1.0 and target.main_state.has_writes:
            target.main_state.decay_mass_(dec, min_mass_threshold=target.config.min_mass_threshold)
            target._decay_main_kv_log_omegas(dec)

        # Purge stale overflow entries in target BEFORE anchored replay!
        target._purge_overflow_keys(target.main_state, k_log, cos_threshold=0.98)

        # Compute residual against target BEFORE releasing prior main mass of replaced keys.
        pred_base_int = target._raw_per_head_readout(k_log, stochastic=False)  # (N, H, m)
        v_int = target._project_down(v_log).to(torch.float32)  # (N, m)
        residual_per_head = v_int.unsqueeze(1) - pred_base_int  # (N, H, m)

        # Release prior main_state mass for any promoted keys that already exist in target!
        _, prior_main_om, _, _ = target._lookup_prior_kv_omegas(k_log, cos_threshold=0.98)
        if bool((prior_main_om > 1e-8).any().item()):
            target._release_prior_key_mass_from_state(target.main_state, k_log, prior_main_om)

        anchor_st = target.main_state if target.main_state.has_writes else None
        delta_solved = target._solve_state_from_kv(
            k_log,
            residual_per_head,
            om_log,
            pcg_steps=target.config.pcg_steps if pcg_steps is None else int(pcg_steps),
            targets_are_per_head=True,
            raw_payload_targets=v_log,
            populate_overflow=False,
            anchor_state=anchor_st,
        )
        target._merge_state_into(target.main_state, delta_solved, weight=1.0)
        # Re-score post-promotion outliers against the updated target table (NEVER blindly copy!).
        if target.config.overflow_capacity > 0:
            target._score_and_populate_overflow_on_states(
                target.main_state, [(target.main_state, 1.0)], k_log, v_log, om_log
            )
        target._upsert_kv_log(
            k_log,
            v_log,
            om_log,
            in_main=True,
            source_ids=sids_log,
            steps=steps_log,
            cos_threshold=0.98,
            deduplicate_existing=True,
        )
        # Preserve completeness accurately: if `target` already had unlogged facts, it MUST
        # stay `_kv_log_complete = False` so downstream merges never drop its unlogged facts!
        target._kv_log_complete = bool(target_was_complete and delta_src._kv_log_complete)
        return target, {
            "method": "anchored_replay",
            "replayed_items": int(k_log.shape[0]),
        }

    # Opaque fallback when raw KV log is absent/incomplete or explicit vcycle_merger is requested.
    return _merge_two_single_opaque(target, delta, vcycle_merger=vcycle_merger)


@torch.no_grad()
def _merge_two_single_opaque(
    a: DifferentiableLatticeMemory | LayeredLatticeBank,
    b: DifferentiableLatticeMemory | LayeredLatticeBank,
    *,
    vcycle_merger: Any | None = None,
) -> tuple[DifferentiableLatticeMemory, dict[str, Any]]:
    """Opaque merge of two router-aligned single-order lattices via VCycleLatticeMerger v2 or ridge mass-weighted."""
    from lattice_memory.compression import (
        from_lattice_memory_state,
        to_lattice_memory_state,
    )
    from lattice_memory.merger import merge_multigrid_pushdown

    a_mat = a.materialize() if isinstance(a, LayeredLatticeBank) else a
    b_mat = b.materialize() if isinstance(b, LayeredLatticeBank) else b

    a_c = a_mat.clone_lattice(share_router=True)
    b_c = b_mat.clone_lattice(share_router=True)
    if a_c.delta_state.has_writes:
        a_c.compact_delta(decay=1.0)
    if b_c.delta_state.has_writes:
        b_c.compact_delta(decay=1.0)

    st_a = from_lattice_memory_state(
        a_c.main_state, a_c.config, router_fingerprint=a_c.geometry_fingerprint
    )
    st_b = from_lattice_memory_state(
        b_c.main_state, b_c.config, router_fingerprint=b_c.geometry_fingerprint
    )
    ridge_map = {
        int(d): float(alpha)
        for d, alpha in zip(a_c.config.dyadic_depths, a_c.config.depth_alphas(), strict=True)
    }

    if vcycle_merger is not None:
        merged_st, diag = vcycle_merger(
            st_a, st_b, ridge_by_depth=ridge_map, return_diagnostics=True
        )
        diag_dict: dict[str, Any] = {
            "method": "vcycle_merger",
            "max_conservation_error": float(diag.max_conservation_error),
            "total_nodes": int(diag.total_nodes),
            "overlap_nodes": int(diag.overlap_nodes),
            "disjoint_untouched_nodes": int(diag.disjoint_untouched_nodes),
            "max_disjoint_residual": float(diag.max_disjoint_residual),
        }
    else:
        merged_st, mg_diag = merge_multigrid_pushdown(
            st_a, st_b, ridge_by_depth=ridge_map, return_diagnostics=True
        )
        diag_dict = {
            "method": "multigrid_pushdown",
            "max_conservation_error": float(mg_diag.max_conservation_error),
            "total_nodes": int(mg_diag.total_nodes),
            "overlap_nodes": int(mg_diag.overlap_nodes),
            "disjoint_untouched_nodes": int(mg_diag.disjoint_untouched_nodes),
            "max_disjoint_residual": float(mg_diag.max_disjoint_residual),
        }

    merged_mem = to_lattice_memory_state(merged_st, a_c.config, template=a_c.main_state)
    # Purge any stale `a` overflow entries updated by `b`, then upsert `b`'s overflow entries.
    b_sup = b_c._layer_suppression_keys(device=merged_mem.device)
    if b_sup is not None and b_sup.numel() > 0:
        merged_mem.purge_overflow_keys(b_sup, cos_threshold=0.98)
    if b_c.main_state.overflow_count > 0:
        c = b_c.main_state.overflow_count
        merged_mem.upsert_overflow(
            b_c.main_state.overflow_keys[:c],
            b_c.main_state.overflow_values[:c],
            b_c.main_state.overflow_omegas[:c],
            cos_threshold=0.98,
        )

    out = a_c.clone_lattice(share_router=True)
    out.main_state = merged_mem.to(device=a_c.main_state.device, dtype=a_c.main_state.dtype)
    out.delta_state.zero_()
    out.clear_kv_log()
    out._kv_log_complete = False
    return out, diag_dict


@torch.no_grad()
def promote_delta_into(
    base: DifferentiableLatticeMemory | LayeredLatticeBank | MultiOrderLatticeBank,
    delta: DifferentiableLatticeMemory | LayeredLatticeBank | MultiOrderLatticeBank,
    *,
    decay: float = 1.0,
    pcg_steps: int | None = None,
    in_place: bool = False,
    vcycle_merger: Any | None = None,
) -> DifferentiableLatticeMemory | MultiOrderLatticeBank:
    """Promote a session delta bank into `base` using precision-anchored KV replay (C3).

    Works seamlessly for both single-order `DifferentiableLatticeMemory` and multi-order
    `MultiOrderLatticeBank`. Falls back to `vcycle_merger` / ridge-corrected mass-weighted
    merge if `delta` has no KV replay log.
    """
    if isinstance(base, MultiOrderLatticeBank):
        out_orders: dict[int, DifferentiableLatticeMemory | LayeredLatticeBank] = {}
        all_orders = sorted(
            set(base.lattices.keys())
            | (set(delta.lattices.keys()) if isinstance(delta, MultiOrderLatticeBank) else set())
        )
        for n in all_orders:
            b_n = base.lattices.get(n)
            d_n = delta.lattices.get(n) if isinstance(delta, MultiOrderLatticeBank) else delta
            if b_n is None and d_n is not None:
                mat_d = d_n.materialize() if isinstance(d_n, LayeredLatticeBank) else d_n
                out_orders[n] = mat_d.clone_lattice(share_router=True)
            elif d_n is None and b_n is not None:
                mat_b = b_n.materialize() if isinstance(b_n, LayeredLatticeBank) else b_n
                out_orders[n] = mat_b if in_place else mat_b.clone_lattice(share_router=True)
            elif b_n is not None and d_n is not None:
                promoted_n, _ = _promote_single_delta_into(
                    b_n,
                    d_n,
                    decay=decay,
                    pcg_steps=pcg_steps,
                    in_place=in_place,
                    vcycle_merger=vcycle_merger,
                )
                out_orders[n] = promoted_n
        if in_place:
            base.lattices = out_orders
            return base
        return MultiOrderLatticeBank(out_orders, geometry_fingerprint=base.geometry_fingerprint)

    if isinstance(delta, MultiOrderLatticeBank):
        raise TypeError("Cannot promote MultiOrderLatticeBank into single-order DifferentiableLatticeMemory")
    promoted, _ = _promote_single_delta_into(
        base,
        delta,
        decay=decay,
        pcg_steps=pcg_steps,
        in_place=in_place,
        vcycle_merger=vcycle_merger,
    )
    return promoted


@torch.no_grad()
def merge_lattice_banks(
    a: DifferentiableLatticeMemory | LayeredLatticeBank | MultiOrderLatticeBank,
    b: DifferentiableLatticeMemory | LayeredLatticeBank | MultiOrderLatticeBank,
    *,
    vcycle_merger: Any | None = None,
    prefer_replay: bool = True,
    decay: float = 1.0,
    pcg_steps: int | None = None,
    return_diagnostics: bool = False,
) -> (
    DifferentiableLatticeMemory
    | MultiOrderLatticeBank
    | tuple[DifferentiableLatticeMemory | MultiOrderLatticeBank, dict[str, Any]]
):
    """Merge two router-aligned lattice banks via anchored KV replay (when available) or VCycleLatticeMerger v2.

    - When `vcycle_merger is None` and `prefer_replay=True` and `b` carries its raw KV replay log:
      promotes `b` into `a` via precision-anchored residual PCG (`eff_alpha = alpha_d + a.mass`).
    - When `vcycle_merger` is provided or raw logs are absent (opaque merge):
      merges via `VCycleLatticeMerger` v2 (with exact `ridge_by_depth` from `a.config`) or
      ridge-corrected `merge_mass_weighted`.
    """
    if isinstance(a, MultiOrderLatticeBank) or isinstance(b, MultiOrderLatticeBank):
        if not (isinstance(a, MultiOrderLatticeBank) and isinstance(b, MultiOrderLatticeBank)):
            raise TypeError("Both banks must be MultiOrderLatticeBank when merging multi-order banks")
        merged_orders: dict[int, DifferentiableLatticeMemory | LayeredLatticeBank] = {}
        order_diags: dict[int, dict[str, Any]] = {}
        all_orders = sorted(set(a.lattices.keys()) | set(b.lattices.keys()))
        for n in all_orders:
            a_n = a.lattices.get(n)
            b_n = b.lattices.get(n)
            if a_n is None and b_n is not None:
                mat_b = b_n.materialize() if isinstance(b_n, LayeredLatticeBank) else b_n
                merged_orders[n] = mat_b.clone_lattice(share_router=True)
            elif b_n is None and a_n is not None:
                mat_a = a_n.materialize() if isinstance(a_n, LayeredLatticeBank) else a_n
                merged_orders[n] = mat_a.clone_lattice(share_router=True)
            elif a_n is not None and b_n is not None:
                b_is_multi_layer = isinstance(b_n, LayeredLatticeBank) and len(b_n.layers) > 1
                b_src = b_n.layers[-1] if isinstance(b_n, LayeredLatticeBank) else b_n
                if (
                    vcycle_merger is None
                    and prefer_replay
                    and not b_is_multi_layer
                    and b_src.has_complete_kv_log
                ):
                    m_n, d_n = _promote_single_delta_into(
                        a_n, b_n, decay=decay, pcg_steps=pcg_steps, in_place=False
                    )
                else:
                    m_n, d_n = _merge_two_single_opaque(a_n, b_n, vcycle_merger=vcycle_merger)
                merged_orders[n] = m_n
                order_diags[n] = d_n
        out_multi = MultiOrderLatticeBank(
            merged_orders, geometry_fingerprint=a.geometry_fingerprint or b.geometry_fingerprint
        )
        if return_diagnostics:
            return out_multi, {"orders": order_diags}
        return out_multi

    b_is_multi_layer_s = isinstance(b, LayeredLatticeBank) and len(b.layers) > 1
    b_src_s = b.layers[-1] if isinstance(b, LayeredLatticeBank) else b
    if (
        vcycle_merger is None
        and prefer_replay
        and not b_is_multi_layer_s
        and b_src_s.has_complete_kv_log
    ):
        merged_s, diag_s = _promote_single_delta_into(
            a, b, decay=decay, pcg_steps=pcg_steps, in_place=False
        )
    else:
        merged_s, diag_s = _merge_two_single_opaque(a, b, vcycle_merger=vcycle_merger)
    if return_diagnostics:
        return merged_s, diag_s
    return merged_s


__all__ = [
    "DenseBlockSystem",
    "DifferentiableLatticeMemory",
    "DistributionalLatticeRouter",
    "HierarchicalPaths",
    "LatticeConfig",
    "LatticeMemoryBank",
    "LatticeMemoryState",
    "LatticePCGImplicitSolve",
    "LatticeReadout",
    "LayeredLatticeBank",
    "MultiOrderLatticeBank",
    "PrebuiltQueryRouting",
    "SolvedDifferentiableLattice",
    "build_binomial_table",
    "build_dense_block_system",
    "combinatorial_rank",
    "combinatorial_unrank",
    "hash_packed_coords",
    "kuhn_barycentric_triangulate",
    "kuhn_barycentric_triangulate_batched",
    "lattice_pcg_solve",
    "merge_lattice_banks",
    "pack_lattice_coords",
    "parent_coords_dyadic",
    "promote_delta_into",
    "remap_deep_buckets_pow2",
    "solve_dense_block_rhs",
    "solve_dense_block_values",
    "solve_pcg_fp32",
    "solve_pcg_rhs",
    "sparse_matvec_W",
    "sparse_matvec_WT",
    "unpack_lattice_coords",
]
