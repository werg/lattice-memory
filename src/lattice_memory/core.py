"""Pure-PyTorch Shared-Parameter Multi-Path Graded Lattice Memory (v4).

Core architecture (zero bolted-on workarounds):
- ONE shared k-dimensional graded simplex lattice L = N_0^k (d(x) = sum_i x_i)
  with wide dyadic depths (default k=4, D=(8, 16, 32, 64, 128) -> widths
  165 -> 969 -> 6,545 -> 47,905 -> 366,145, strictly polynomial O(d^{k-1})).
- True parameter sharing & path superposition: a one-shot router maps each key h
  to P points p^{(1)}..p^{(P)} on the same (k-1)-simplex. All P paths read from and
  write into the EXACT SAME shared lattice nodes (mass, value) with zero stored keys
  and zero cosine checks.
- Exact Kuhn barycentric triangulation in strict fp32 (zero bf16 coordinate distortion).
- Hybrid storage: shallow depths (d <= dense_max_depth) use exact algebraic combinatorial
  ranking in contiguous dense arrays; deeper depths use fixed-size deterministic spatial
  hash tables (identical static-shape tensor ops on TPU XLA, GPU, CPU, C++, WASM).
- Single-pass top-down residual writes (online accumulation & differentiable autograd)
  with gentle per-depth staleness decay and exact blank-memory abstention (mass == 0 -> 0).
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from lattice_memory.schema import RetrievedBank

__all__ = [
    "LATTICE_V4_SCHEMA",
    "LatticeConfig",
    "LatticeReadout",
    "LatticeMemoryState",
    "SharedSimplexRouter",
    "DifferentiableLatticeMemory",
    "MultiOrderLatticeBank",
    "LayeredLatticeBank",
    "build_binomial_table",
    "level_cardinality",
    "combinatorial_rank",
    "combinatorial_unrank",
    "kuhn_barycentric_triangulate",
    "pack_lattice_coords",
    "unpack_lattice_coords",
    "hash_packed_coords",
    "promote_delta_into",
]

LATTICE_V4_SCHEMA = "shared_graded_lattice_v4"

_MAX_COMB_N = 512
_MAX_COMB_K = 16


def _disable_autocast(device: torch.device) -> Any:
    """Keep coordinate triangulation, ranking, and routing weights in strict fp32."""
    dev_type = device.type
    if dev_type in ("cuda", "cpu", "mps", "xpu"):
        return torch.amp.autocast(device_type=dev_type, enabled=False)
    return nullcontext()


def build_binomial_table(
    max_n: int = _MAX_COMB_N, max_k: int = _MAX_COMB_K, device: torch.device | None = None
) -> torch.Tensor:
    """Exact int64 Pascal table C[n, k] = binom(n, k)."""
    c = torch.zeros((max_n + 1, max_k + 1), dtype=torch.int64)
    for n in range(max_n + 1):
        c[n, 0] = 1
        for k in range(1, min(n, max_k) + 1):
            c[n, k] = c[n - 1, k - 1] + c[n - 1, k]
    return c.to(device=device) if device is not None else c


_BINOM_CPU = build_binomial_table()


def level_cardinality(d: int, k: int) -> int:
    """Exact number of integer lattice points on L_d = {x in N_0^k : sum(x) = d}."""
    return math.comb(int(d) + int(k) - 1, int(k) - 1)


def combinatorial_rank(coords: torch.Tensor, d: int, binom_table: torch.Tensor | None = None) -> torch.Tensor:
    """Bijective algebraic rank of integer simplex coordinates x in N_0^k with sum(x) = d.

    Maps each x in L_d uniquely into [0, binom(d + k - 1, k - 1) - 1] with zero hashing.
    """
    k = coords.shape[-1]
    if k <= 1 or d == 0:
        return torch.zeros(coords.shape[:-1], dtype=torch.int64, device=coords.device)
    table = _BINOM_CPU.to(coords.device) if binom_table is None else binom_table
    csum = torch.cumsum(coords[..., :-1].to(torch.int64), dim=-1)
    rank = torch.zeros(coords.shape[:-1], dtype=torch.int64, device=coords.device)
    for j in range(k - 1):
        bar = csum[..., j] + j
        rank = rank + table[bar, j + 1]
    return rank


def combinatorial_unrank(
    ranks: torch.Tensor, d: int, k: int, binom_table: torch.Tensor | None = None
) -> torch.Tensor:
    """Exact inverse of ``combinatorial_rank``: maps flat ranks in [0, |L_d|-1] to x in L_d."""
    ranks = ranks.to(torch.int64)
    shape = ranks.shape
    flat = ranks.reshape(-1)
    table = _BINOM_CPU.to(ranks.device) if binom_table is None else binom_table
    if k <= 1:
        return torch.full((*shape, k), int(d), dtype=torch.int64, device=ranks.device)
    if d == 0:
        return torch.zeros((*shape, k), dtype=torch.int64, device=ranks.device)

    rem = flat.clone()
    bars = torch.empty((flat.shape[0], k - 1), dtype=torch.int64, device=ranks.device)
    upper = d + k - 2
    for j in range(k - 2, -1, -1):
        col = table[: upper + 1, j + 1].contiguous()
        b = (torch.searchsorted(col, rem, right=True) - 1).clamp(min=j, max=upper)
        bars[:, j] = b
        rem = rem - col[b]

    coords = torch.empty((flat.shape[0], k), dtype=torch.int64, device=ranks.device)
    prev = torch.zeros_like(flat)
    for j in range(k - 1):
        s_j = bars[:, j] - j
        coords[:, j] = s_j - prev
        prev = s_j
    coords[:, k - 1] = int(d) - prev
    return coords.reshape(*shape, k)


def pack_lattice_coords(coords: torch.Tensor, bits_per_coord: int = 10) -> torch.Tensor:
    """Bit-pack k non-negative integer coordinates into one int64 key (supports d < 2^bits)."""
    k = coords.shape[-1]
    packed = torch.zeros(coords.shape[:-1], dtype=torch.int64, device=coords.device)
    c = coords.to(torch.int64)
    for i in range(k):
        packed = packed | (c[..., i] << (i * bits_per_coord))
    return packed


def unpack_lattice_coords(packed: torch.Tensor, k: int, bits_per_coord: int = 10) -> torch.Tensor:
    """Unpack bit-packed int64 coordinates back into (..., k) int64 tensor."""
    mask = (1 << bits_per_coord) - 1
    return torch.stack([((packed >> (i * bits_per_coord)) & mask) for i in range(k)], dim=-1)


def hash_packed_coords(packed: torch.Tensor, table_size: int, depth: int = 0) -> torch.Tensor:
    """Deterministic splitmix64 spatial hash into [0, table_size - 1]."""
    x = packed.to(torch.int64) ^ (int(depth) * 0x9E3779B1)
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB
    x = x ^ (x >> 31)
    if table_size > 0 and (table_size & (table_size - 1)) == 0:
        return x & (table_size - 1)
    return torch.remainder(x & 0x7FFFFFFFFFFFFFFF, int(table_size))


def kuhn_barycentric_triangulate(p: torch.Tensor, d: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact order-simplex Kuhn barycentric triangulation on L_d in strict fp32.

    Every returned vertex satisfies ``v >= 0`` and ``sum(v) == d``, and the barycentric
    weights satisfy ``w >= 0``, ``sum(w) == 1``, and ``sum_m w_m * v_m == d * p`` identically.

    Args:
        p: (..., k) points on the (k-1)-simplex.
        d: positive integer lattice depth.

    Returns:
        vertices: (..., k, k) int64 lattice coordinates on L_d.
        weights:  (..., k) float32 barycentric weights (differentiable w.r.t. p).
    """
    with _disable_autocast(p.device):
        p32 = p.float()
        k = p32.shape[-1]
        if d <= 0:
            verts = torch.zeros((*p32.shape[:-1], k, k), dtype=torch.int64, device=p.device)
            w = torch.zeros((*p32.shape[:-1], k), dtype=torch.float32, device=p.device)
            w[..., 0] = 1.0
            return verts, w
        if k == 1:
            verts = torch.full((*p32.shape[:-1], 1, 1), int(d), dtype=torch.int64, device=p.device)
            w = torch.ones((*p32.shape[:-1], 1), dtype=torch.float32, device=p.device)
            return verts, w

        p_sum = p32.sum(dim=-1, keepdim=True).clamp(min=1e-7)
        u = (p32 / p_sum) * float(d)

        # Cumulative order-simplex coordinates 0 <= y_0 <= ... <= y_{k-2} <= d
        y = torch.cumsum(u[..., :-1], dim=-1).clamp(0.0, float(d))
        y_floor = torch.floor(y).to(torch.int64).clamp(0, int(d))
        y_frac = (y - y_floor.float()).clamp(0.0, 1.0)

        # Break ties by larger coordinate index first (reverse -> stable descending sort -> unreverse)
        # so y_0 <= y_1 <= ... <= y_{k-2} holds identically on exact grid boundaries too!
        y_frac_rev = torch.flip(y_frac, dims=[-1])
        ord_rev = torch.argsort(y_frac_rev, dim=-1, descending=True, stable=True)
        ord_y = (k - 2) - ord_rev
        g = torch.gather(y_frac, -1, ord_y)

        ones = torch.ones_like(g[..., :1])
        zeros = torch.zeros_like(g[..., :1])
        g_pad = torch.cat([ones, g, zeros], dim=-1)
        weights = (g_pad[..., :-1] - g_pad[..., 1:]).clamp(min=0.0)

        oh = F.one_hot(ord_y, num_classes=k - 1).to(torch.int64)
        zero_step = torch.zeros((*p32.shape[:-1], 1, k - 1), dtype=torch.int64, device=p.device)
        increments = torch.cumsum(torch.cat([zero_step, oh], dim=-2), dim=-2)
        y_verts = (y_floor.unsqueeze(-2) + increments).clamp(0, int(d))

        y_zero = torch.zeros((*p32.shape[:-1], k, 1), dtype=torch.int64, device=p.device)
        y_d = torch.full((*p32.shape[:-1], k, 1), int(d), dtype=torch.int64, device=p.device)
        y_full = torch.cat([y_zero, y_verts, y_d], dim=-1)
        vertices = (y_full[..., 1:] - y_full[..., :-1]).clamp(min=0)
        return vertices, weights


@dataclass
class LatticeConfig:
    """Configuration for the Shared-Parameter Multi-Path Graded Lattice Memory (v4)."""

    key_dim: int = 128
    value_dim: int = 1024
    simplex_dim: int = 4  # k: 4 vertices per Kuhn simplex -> polynomial O(d^{k-1}) width growth
    num_paths: int = 8  # P: superposed paths sharing ONE unified graded lattice
    dyadic_depths: tuple[int, ...] = (8, 16, 32, 64, 128)  # 165 -> 969 -> 6,545 -> 47,905 -> 366,145
    dense_max_depth: int = 64  # d <= 64 exact dense combinatorial rank; d > 64 spatial hash
    deep_table_size: int = 262_144  # shared table capacity per deep hashed depth (power of 2)
    alpha: float = 0.05  # occupancy prior: occ = mass / (mass + alpha); exact 0 on blank slots
    level_decays: tuple[float, ...] | None = None  # gentle per-depth staleness decay during online writes
    router_hidden_dim: int = 256
    router_temp: float = 1.0
    dtype: str = "float32"  # storage dtype for val_sum ("float32" | "bfloat16" | "float16"); mass always fp32
    seed: int = 0

    def __post_init__(self) -> None:
        self.key_dim = int(self.key_dim)
        self.value_dim = int(self.value_dim)
        self.simplex_dim = int(self.simplex_dim)
        self.num_paths = int(self.num_paths)
        self.dyadic_depths = tuple(sorted(set(int(d) for d in self.dyadic_depths)))
        self.dense_max_depth = int(self.dense_max_depth)
        self.deep_table_size = int(self.deep_table_size)
        n_lvl = len(self.dyadic_depths)
        if self.level_decays is None:
            if n_lvl == 1:
                self.level_decays = (1.0,)
            else:
                self.level_decays = tuple(
                    round(1.0 - 0.01 * ((i / (n_lvl - 1)) ** 2), 6) for i in range(n_lvl)
                )
        else:
            self.level_decays = tuple(float(x) for x in self.level_decays)
            if len(self.level_decays) != n_lvl:
                raise ValueError(f"level_decays length ({len(self.level_decays)}) must match dyadic_depths ({n_lvl})")

    def storage_dtype(self) -> torch.dtype:
        return {
            "float32": torch.float32,
            "fp32": torch.float32,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
        }[self.dtype.lower()]

    def level_table_size(self, depth: int) -> int:
        exact = level_cardinality(depth, self.simplex_dim)
        if depth <= self.dense_max_depth or exact <= self.deep_table_size:
            return exact
        return self.deep_table_size

    def is_dense_level(self, depth: int) -> bool:
        return depth <= self.dense_max_depth or level_cardinality(depth, self.simplex_dim) <= self.deep_table_size

    def total_slots(self) -> int:
        return sum(self.level_table_size(d) for d in self.dyadic_depths)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key_dim": self.key_dim,
            "value_dim": self.value_dim,
            "simplex_dim": self.simplex_dim,
            "num_paths": self.num_paths,
            "dyadic_depths": list(self.dyadic_depths),
            "dense_max_depth": self.dense_max_depth,
            "deep_table_size": self.deep_table_size,
            "alpha": self.alpha,
            "level_decays": list(self.level_decays or ()),
            "router_hidden_dim": self.router_hidden_dim,
            "router_temp": self.router_temp,
            "dtype": self.dtype,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LatticeConfig:
        d = dict(data)
        if "dyadic_depths" in d and d["dyadic_depths"] is not None:
            d["dyadic_depths"] = tuple(int(x) for x in d["dyadic_depths"])
        if "level_decays" in d and d["level_decays"] is not None:
            d["level_decays"] = tuple(float(x) for x in d["level_decays"])
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid})


class SharedSimplexRouter(nn.Module):
    """One-shot key -> P simplex points router feeding the single shared graded lattice."""

    def __init__(self, config: LatticeConfig) -> None:
        super().__init__()
        self.key_dim = config.key_dim
        self.num_paths = config.num_paths
        self.simplex_dim = config.simplex_dim
        self.router_temp = float(config.router_temp)

        hidden = max(config.router_hidden_dim, config.num_paths * config.simplex_dim * 2)
        self.norm = nn.LayerNorm(config.key_dim)
        self.fc1 = nn.Linear(config.key_dim, hidden)
        self.fc2 = nn.Linear(hidden, config.num_paths * config.simplex_dim)

        gen = torch.Generator().manual_seed(config.seed + 1337)
        with torch.no_grad():
            self.fc1.weight.copy_(torch.randn(hidden, config.key_dim, generator=gen) / math.sqrt(config.key_dim))
            self.fc1.bias.zero_()
            self.fc2.weight.copy_(
                torch.randn(config.num_paths * config.simplex_dim, hidden, generator=gen) * (1.5 / math.sqrt(hidden))
            )
            bias = torch.zeros(config.num_paths, config.simplex_dim)
            for p_idx in range(config.num_paths):
                bias[p_idx, p_idx % config.simplex_dim] = 0.25
            self.fc2.bias.copy_(bias.reshape(-1))

    def forward(self, keys: torch.Tensor) -> torch.Tensor:
        """Return simplex coordinates p of shape (..., num_paths, simplex_dim) in strict fp32."""
        with _disable_autocast(keys.device):
            x = F.normalize(keys.float(), dim=-1, eps=1e-6)
            h = F.silu(self.fc1(self.norm(x)))
            logits = self.fc2(h).reshape(*keys.shape[:-1], self.num_paths, self.simplex_dim)
            return F.softmax(logits / max(self.router_temp, 1e-3), dim=-1)

    def diversity_and_balance_loss(self, p: torch.Tensor) -> torch.Tensor:
        """Keep all P paths distinct per key and uniformly distributed across the shared simplex."""
        with _disable_autocast(p.device):
            p_flat = p.float().reshape(-1, self.num_paths, self.simplex_dim)
            uniform = 1.0 / float(self.simplex_dim)
            balance_loss = ((p_flat.mean(dim=(0, 1)) - uniform) ** 2).sum()
            if self.num_paths > 1:
                p_norm = F.normalize(p_flat, dim=-1, eps=1e-6)
                gram = torch.bmm(p_norm, p_norm.transpose(1, 2))
                eye = torch.eye(self.num_paths, device=p.device, dtype=gram.dtype).unsqueeze(0)
                sep_loss = ((gram * (1.0 - eye)) ** 2).sum(dim=(1, 2)).mean() / (self.num_paths * (self.num_paths - 1))
            else:
                sep_loss = balance_loss.new_zeros(())
            return balance_loss + 0.5 * sep_loss


@dataclass
class LatticeReadout:
    """Structured readout returned by ``DifferentiableLatticeMemory.read``."""

    values: torch.Tensor  # (..., value_dim)
    confidence: torch.Tensor  # (...,) in [0, 1] — multi-path occupancy consensus
    occupancy: torch.Tensor  # (...,) mean occupancy gate across paths & depths
    level_values: list[torch.Tensor] = field(default_factory=list)
    router_paths: torch.Tensor | None = None

    @property
    def shallow_values(self) -> torch.Tensor:
        if not self.level_values:
            return self.values
        split = max(1, len(self.level_values) // 2)
        return torch.stack(self.level_values[:split], dim=0).sum(dim=0)

    @property
    def deep_values(self) -> torch.Tensor:
        if not self.level_values:
            return torch.zeros_like(self.values)
        split = max(1, len(self.level_values) // 2)
        if split >= len(self.level_values):
            return torch.zeros_like(self.values)
        return torch.stack(self.level_values[split:], dim=0).sum(dim=0)


@dataclass
class LatticeMemoryState:
    """Functional snapshot of one shared graded lattice's level tables (only mass + val_sum)."""

    masses: tuple[torch.Tensor, ...]  # each (C_l,) float32
    val_sums: tuple[torch.Tensor, ...]  # each (C_l, value_dim)
    hashed_coords: tuple[torch.Tensor | None, ...] = ()  # packed coords for hashed deep levels only


class DifferentiableLatticeMemory(nn.Module):
    """Shared-Parameter Multi-Path Graded Lattice Memory (v4).

    Every node stores ONLY ``(mass, val_sum)`` — no stored keys, no cosine check, no conflict
    scalars, no overflow cache. All P paths superpose on the exact same shared lattice nodes.
    """

    def __init__(self, config: LatticeConfig | None = None, *, router: SharedSimplexRouter | None = None) -> None:
        super().__init__()
        self.config = config or LatticeConfig()
        self.router = router if router is not None else SharedSimplexRouter(self.config)
        self.depths: tuple[int, ...] = self.config.dyadic_depths
        self.num_levels = len(self.depths)
        self.storage_dtype = self.config.storage_dtype()

        self.level_logits = nn.Parameter(torch.zeros(self.num_levels, dtype=torch.float32))
        self.register_buffer("_binom", build_binomial_table(), persistent=False)

        self.table_sizes: tuple[int, ...] = tuple(self.config.level_table_size(d) for d in self.depths)
        self.is_dense: tuple[bool, ...] = tuple(self.config.is_dense_level(d) for d in self.depths)
        for lvl, size in enumerate(self.table_sizes):
            self.register_buffer(f"mass_{lvl}", torch.zeros(size, dtype=torch.float32))
            self.register_buffer(f"val_sum_{lvl}", torch.zeros((size, self.config.value_dim), dtype=self.storage_dtype))
            if not self.is_dense[lvl]:
                self.register_buffer(f"coords_{lvl}", torch.full((size,), -1, dtype=torch.int64))
            else:
                self.register_buffer(f"coords_{lvl}", torch.empty(0, dtype=torch.int64), persistent=False)

    def mass_table(self, lvl: int) -> torch.Tensor:
        return getattr(self, f"mass_{lvl}")

    def val_sum_table(self, lvl: int) -> torch.Tensor:
        return getattr(self, f"val_sum_{lvl}")

    def coords_table(self, lvl: int) -> torch.Tensor:
        return getattr(self, f"coords_{lvl}")

    def level_scales(self) -> torch.Tensor:
        return 1.0 + 0.5 * torch.tanh(self.level_logits.float())

    def current_state(self) -> LatticeMemoryState:
        return LatticeMemoryState(
            masses=tuple(self.mass_table(i) for i in range(self.num_levels)),
            val_sums=tuple(self.val_sum_table(i) for i in range(self.num_levels)),
            hashed_coords=tuple(None if self.is_dense[i] else self.coords_table(i) for i in range(self.num_levels)),
        )

    def blank_state(self, device: torch.device | None = None, dtype: torch.dtype | None = None) -> LatticeMemoryState:
        dev = device or self.mass_table(0).device
        dt = dtype or self.storage_dtype
        return LatticeMemoryState(
            masses=tuple(torch.zeros(s, dtype=torch.float32, device=dev) for s in self.table_sizes),
            val_sums=tuple(torch.zeros((s, self.config.value_dim), dtype=dt, device=dev) for s in self.table_sizes),
            hashed_coords=tuple(
                None if self.is_dense[i] else torch.full((self.table_sizes[i],), -1, dtype=torch.int64, device=dev)
                for i in range(self.num_levels)
            ),
        )

    @torch.no_grad()
    def clear(self) -> None:
        for lvl in range(self.num_levels):
            self.mass_table(lvl).zero_()
            self.val_sum_table(lvl).zero_()
            if not self.is_dense[lvl]:
                self.coords_table(lvl).fill_(-1)

    @torch.no_grad()
    def load_memory_state(self, state: LatticeMemoryState) -> None:
        for lvl in range(self.num_levels):
            self.mass_table(lvl).copy_(state.masses[lvl].to(dtype=torch.float32))
            self.val_sum_table(lvl).copy_(state.val_sums[lvl].to(dtype=self.storage_dtype))
            if not self.is_dense[lvl] and lvl < len(state.hashed_coords) and state.hashed_coords[lvl] is not None:
                self.coords_table(lvl).copy_(state.hashed_coords[lvl].to(dtype=torch.int64))

    def clone_detached(self) -> DifferentiableLatticeMemory:
        copy_mem = DifferentiableLatticeMemory(self.config)
        copy_mem.to(device=self.mass_table(0).device)
        copy_mem.load_state_dict(self.state_dict())
        return copy_mem

    def _level_indices(self, vertices: torch.Tensor, lvl: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        d = self.depths[lvl]
        if self.is_dense[lvl]:
            return combinatorial_rank(vertices, d, self._binom), None
        packed = pack_lattice_coords(vertices)
        return hash_packed_coords(packed, self.table_sizes[lvl], depth=d), packed

    def _read_level_from_state(
        self,
        lvl: int,
        slot_idx: torch.Tensor,  # (N, P, k)
        bary_w: torch.Tensor,  # (N, P, k)
        state: LatticeMemoryState,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read one dyadic depth from ``state`` -> (level_val [N, m], mean_occ [N], path_consensus [N])."""
        N, P, k = slot_idx.shape
        flat_idx = slot_idx.reshape(-1)
        mass = state.masses[lvl][flat_idx].reshape(N, P, k)
        val_sum = state.val_sums[lvl][flat_idx].reshape(N, P, k, self.config.value_dim).float()

        # Exact blank abstention: mass == 0 -> occ == 0.0 identically
        occ = mass / (mass + float(self.config.alpha))
        val_mean = val_sum / mass.clamp(min=1e-6).unsqueeze(-1)

        eff_w = (bary_w * occ) / float(P)
        level_val = torch.einsum("npk,npkm->nm", eff_w, val_mean) * self.level_scales()[lvl]

        # Per-path occupancy & smooth multi-path consensus (high only when all P paths hit evidence)
        path_occ = (bary_w * occ).sum(dim=-1)  # (N, P)
        mean_occ = path_occ.mean(dim=-1)  # (N,)
        # Power-mean consensus: exact 0 if all paths empty, strongly rewards multi-path agreement
        path_consensus = (path_occ.clamp(min=0.0).sqrt().mean(dim=-1)) ** 2
        return level_val, mean_occ, path_consensus

    def read(
        self,
        keys: torch.Tensor,
        *,
        state: LatticeMemoryState | None = None,
        return_details: bool = True,
    ) -> LatticeReadout:
        """Read from the shared multi-path graded lattice (superposing all P paths & depths)."""
        lead_shape = keys.shape[:-1]
        flat_keys = keys.reshape(-1, self.config.key_dim)
        st = self.current_state() if state is None else state

        with _disable_autocast(flat_keys.device):
            paths = self.router(flat_keys)  # (N, P, k)
            total_val = torch.zeros(
                (flat_keys.shape[0], self.config.value_dim), dtype=torch.float32, device=flat_keys.device
            )
            occ_acc = torch.zeros(flat_keys.shape[0], dtype=torch.float32, device=flat_keys.device)
            cons_acc = torch.zeros(flat_keys.shape[0], dtype=torch.float32, device=flat_keys.device)
            lvl_vals: list[torch.Tensor] = []

            for lvl, d in enumerate(self.depths):
                verts, bary_w = kuhn_barycentric_triangulate(paths, d)
                slot_idx, _ = self._level_indices(verts, lvl)
                lv, lo, lc = self._read_level_from_state(lvl, slot_idx, bary_w, st)
                total_val = total_val + lv
                occ_acc = occ_acc + lo
                cons_acc = cons_acc + lc
                if return_details:
                    lvl_vals.append(lv.reshape(*lead_shape, self.config.value_dim))

            mean_occ = occ_acc / float(self.num_levels)
            confidence = (cons_acc / float(self.num_levels)).clamp(0.0, 1.0)

        out_dtype = keys.dtype if keys.is_floating_point() else torch.float32
        return LatticeReadout(
            values=total_val.to(out_dtype).reshape(*lead_shape, self.config.value_dim),
            confidence=confidence.reshape(*lead_shape),
            occupancy=mean_occ.reshape(*lead_shape),
            level_values=[lv.to(out_dtype) for lv in lvl_vals],
            router_paths=paths.reshape(*lead_shape, self.config.num_paths, self.config.simplex_dim),
        )

    def forward(self, keys: torch.Tensor, *, state: LatticeMemoryState | None = None) -> LatticeReadout:
        return self.read(keys, state=state)

    def write_functional(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        weights: torch.Tensor | None = None,
        state: LatticeMemoryState | None = None,
        apply_decay: bool = False,
        differentiable: bool = True,
    ) -> LatticeMemoryState:
        """Single-pass top-down residual write into the shared lattice (static-shape scatter_add)."""
        flat_k = keys.reshape(-1, self.config.key_dim)
        flat_v = values.reshape(-1, self.config.value_dim)
        N = flat_k.shape[0]
        if N == 0:
            return self.current_state() if state is None else state
        base = self.current_state() if state is None else state
        w_sample = (
            torch.ones(N, dtype=torch.float32, device=flat_k.device)
            if weights is None
            else weights.reshape(N).float().clamp(min=0.0)
        )

        ctx = nullcontext() if differentiable else torch.no_grad()
        with ctx, _disable_autocast(flat_k.device):
            paths = self.router(flat_k)  # (N, P, k)
            P = self.config.num_paths
            k = self.config.simplex_dim
            residual = flat_v.float()

            new_masses: list[torch.Tensor] = []
            new_val_sums: list[torch.Tensor] = []
            new_coords: list[torch.Tensor | None] = []

            for lvl, d in enumerate(self.depths):
                verts, bary_w = kuhn_barycentric_triangulate(paths, d)
                slot_idx, packed = self._level_indices(verts, lvl)
                size = self.table_sizes[lvl]
                decay = float(self.config.level_decays[lvl]) if apply_decay else 1.0

                m_old = base.masses[lvl].float() * decay
                vs_old = base.val_sums[lvl].float() * decay

                touch_w = bary_w * w_sample[:, None, None]
                flat_idx = slot_idx.reshape(-1)
                flat_tw = touch_w.reshape(-1)
                r_exp = residual[:, None, None, :].expand(N, P, k, self.config.value_dim).reshape(-1, self.config.value_dim)

                dm = torch.zeros(size, dtype=torch.float32, device=flat_k.device).scatter_add(0, flat_idx, flat_tw)
                dvs = torch.zeros((size, self.config.value_dim), dtype=torch.float32, device=flat_k.device).scatter_add(
                    0, flat_idx.unsqueeze(-1).expand(-1, self.config.value_dim), flat_tw.unsqueeze(-1) * r_exp
                )

                m_new = m_old + dm
                vs_new = vs_old + dvs

                if not self.is_dense[lvl]:
                    c_old = (
                        base.hashed_coords[lvl].clone()
                        if (lvl < len(base.hashed_coords) and base.hashed_coords[lvl] is not None)
                        else torch.full((size,), -1, dtype=torch.int64, device=flat_k.device)
                    )
                    if packed is not None:
                        with torch.no_grad():
                            c_old.index_copy_(0, flat_idx, packed.reshape(-1))
                    new_coords.append(c_old)
                else:
                    new_coords.append(None)

                out_dt = torch.float32 if differentiable else self.storage_dtype
                new_masses.append(m_new)
                new_val_sums.append(vs_new.to(out_dt))

                lvl_state = LatticeMemoryState(
                    masses=tuple(new_masses), val_sums=tuple(new_val_sums), hashed_coords=tuple(new_coords)
                )
                pred_l, _, _ = self._read_level_from_state(lvl, slot_idx, bary_w, lvl_state)
                residual = residual - pred_l

        return LatticeMemoryState(
            masses=tuple(new_masses), val_sums=tuple(new_val_sums), hashed_coords=tuple(new_coords)
        )

    @torch.no_grad()
    def write(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        weights: torch.Tensor | None = None,
        apply_decay: bool = False,
    ) -> None:
        """In-place online top-down residual write into this shared lattice."""
        next_state = self.write_functional(
            keys, values, weights=weights, state=self.current_state(), apply_decay=apply_decay, differentiable=False
        )
        self.load_memory_state(next_state)

    def write_and_read(
        self,
        write_keys: torch.Tensor,
        write_values: torch.Tensor,
        query_keys: torch.Tensor,
        *,
        write_weights: torch.Tensor | None = None,
        base_state: LatticeMemoryState | None = None,
        apply_decay: bool = False,
    ) -> tuple[LatticeReadout, LatticeMemoryState]:
        """Differentiable episodic write -> read in one functional pass (TPU/GPU training)."""
        st = self.blank_state(device=write_keys.device, dtype=torch.float32) if base_state is None else base_state
        updated = self.write_functional(
            write_keys, write_values, weights=write_weights, state=st, apply_decay=apply_decay, differentiable=True
        )
        return self.read(query_keys, state=updated), updated

    @torch.no_grad()
    def apply_staleness_decay(self, decays: Sequence[float] | None = None) -> None:
        factors = tuple(decays) if decays is not None else self.config.level_decays
        for lvl, dec in enumerate(factors):
            if dec < 1.0:
                self.mass_table(lvl).mul_(float(dec))
                self.val_sum_table(lvl).mul_(float(dec))

    def active_slot_counts(self, eps: float = 1e-6) -> dict[int, int]:
        return {d: int((self.mass_table(i) > eps).sum().item()) for i, d in enumerate(self.depths)}

    def load_factors(self, eps: float = 1e-6) -> dict[int, float]:
        return {
            d: float((self.mass_table(i) > eps).sum().item()) / max(self.table_sizes[i], 1)
            for i, d in enumerate(self.depths)
        }

    def telemetry(self) -> dict[str, Any]:
        counts = self.active_slot_counts()
        loads = self.load_factors()
        total_slots = sum(self.table_sizes)
        active_slots = sum(counts.values())
        return {
            "schema": LATTICE_V4_SCHEMA,
            "simplex_dim": self.config.simplex_dim,
            "num_paths": self.config.num_paths,
            "depths": list(self.depths),
            "table_sizes": list(self.table_sizes),
            "active_slots_by_depth": counts,
            "load_factors_by_depth": loads,
            "total_slots": total_slots,
            "active_slots": active_slots,
            "deep_table_load_factor": loads[self.depths[-1]],
            "total_value_params": total_slots * self.config.value_dim,
            "active_value_params": active_slots * self.config.value_dim,
        }

    def retrieve_bank(self, query_keys: torch.Tensor, *, ngram_order: int = 1) -> RetrievedBank:
        """Convenience adapter returning a ``RetrievedBank`` (K=1 superposed readout slot)."""
        out = self.read(query_keys)
        k_norm = F.normalize(query_keys.float(), dim=-1, eps=1e-6).to(query_keys.dtype)
        if query_keys.ndim == 2:
            keys_r = k_norm.unsqueeze(0).unsqueeze(2)
            scores = out.confidence.unsqueeze(0).unsqueeze(2)
            payloads = out.values.unsqueeze(0).unsqueeze(2)
            valid = (out.occupancy > 0).unsqueeze(0).unsqueeze(2)
        else:
            keys_r = k_norm.unsqueeze(-2)
            scores = out.confidence.unsqueeze(-1)
            payloads = out.values.unsqueeze(-2)
            valid = (out.occupancy > 0).unsqueeze(-1)
        return RetrievedBank(
            keys_r=keys_r, scores=scores, shared_payloads=payloads, valid_mask=valid, ngram_order=ngram_order
        )


class MultiOrderLatticeBank(nn.Module):
    """Multi-order (e.g. n-gram orders 1, 2, 4) wrapper over shared graded lattices."""

    def __init__(
        self, orders: Sequence[int] = (1, 2, 4), config: LatticeConfig | None = None, *, share_router: bool = True
    ) -> None:
        super().__init__()
        self.orders: tuple[int, ...] = tuple(int(o) for o in orders)
        self.config = config or LatticeConfig()
        shared_router = SharedSimplexRouter(self.config) if share_router else None
        self.banks = nn.ModuleDict(
            {str(order): DifferentiableLatticeMemory(self.config, router=shared_router) for order in self.orders}
        )

    def __getitem__(self, order: int) -> DifferentiableLatticeMemory:
        return self.banks[str(int(order))]  # type: ignore[return-value]

    def read(self, order: int, keys: torch.Tensor, **kwargs: Any) -> LatticeReadout:
        return self[order].read(keys, **kwargs)

    def write(self, order: int, keys: torch.Tensor, values: torch.Tensor, **kwargs: Any) -> None:
        self[order].write(keys, values, **kwargs)

    def clear(self) -> None:
        for order in self.orders:
            self[order].clear()


class LayeredLatticeBank(nn.Module):
    """Base shared lattice + overlay stack (e.g. global KB + session delta) read in parallel."""

    def __init__(
        self,
        base: DifferentiableLatticeMemory,
        overlays: Sequence[DifferentiableLatticeMemory] = (),
        *,
        overlay_weights: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.base = base
        self.overlays = nn.ModuleList(list(overlays))
        self.overlay_weights = [1.0] * len(overlays) if overlay_weights is None else [float(w) for w in overlay_weights]

    def add_overlay(self, overlay: DifferentiableLatticeMemory, weight: float = 1.0) -> None:
        self.overlays.append(overlay)
        self.overlay_weights.append(float(weight))

    def read(self, keys: torch.Tensor, **kwargs: Any) -> LatticeReadout:
        out = self.base.read(keys, **kwargs)
        if not self.overlays:
            return out
        total_val = out.values
        max_conf = out.confidence
        max_occ = out.occupancy
        for ov, w in zip(self.overlays, self.overlay_weights):
            ov_out = ov.read(keys, **kwargs)
            total_val = total_val + float(w) * ov_out.values
            max_conf = torch.maximum(max_conf, ov_out.confidence)
            max_occ = torch.maximum(max_occ, ov_out.occupancy)
        return LatticeReadout(
            values=total_val,
            confidence=max_conf,
            occupancy=max_occ,
            level_values=out.level_values,
            router_paths=out.router_paths,
        )


@torch.no_grad()
def promote_delta_into(
    base: DifferentiableLatticeMemory, delta: DifferentiableLatticeMemory, *, weight: float = 1.0
) -> DifferentiableLatticeMemory:
    """Analytically fold an overlay/delta lattice into ``base`` via dyadic pushdown merge."""
    from lattice_memory.merger import merge_memories

    merged = merge_memories(base, delta, weight_a=1.0, weight_b=weight)
    base.load_memory_state(merged.current_state())
    return base
