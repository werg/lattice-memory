"""Pure-PyTorch Shared-Parameter Curved-Walk Graded Lattice Memory (v4.2).

Exact component-increment DAG topology (zero skipped layers, zero hashing, zero cosine checks):
- ONE shared k-dimensional graded lattice DAG L = N_0^k (d(x) = sum_i x_i), default k=8,
  walking EVERY consecutive +1 layer d = 3, 4, 5, ..., 15 (13 consecutive layers, ZERO skipped
  intervening layers):
    120 -> 330 -> 792 -> 1,716 -> 3,432 -> 6,435 -> 11,440 -> 19,448 -> 31,824
    -> 50,388 -> 77,520 -> 116,280 -> 170,544  (490,189 total exact nodes: ~1.0 GB bf16 / ~500 MB int8).
- True curved multi-path walks with superposition: a one-shot router emits P superposed walks,
  each with a fresh per-layer +1 increment distribution s_l in Delta^{k-1}:
      u_0 = d_0 * s_0,    u_l = u_{l-1} + (d_l - d_{l-1}) * s_l
  Paths genuinely curve (share an early trunk and turn in new directions at deeper layers),
  reconverge commutatively when combining the same components in any order, and share the
  EXACT SAME contiguous dense parameter tables across all P walks!
- Every node stores ONLY ``(mass, val_sum)`` (supporting fp32 / bf16 / fp16 / native per-row int8)
  indexed algebraically via exact ``combinatorial_rank``.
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
    "DEFAULT_CONSECUTIVE_DEPTHS",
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
    "promote_delta_into",
]

LATTICE_V4_SCHEMA = "shared_graded_lattice_v4"
DEFAULT_CONSECUTIVE_DEPTHS: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)  # k=16: 136 -> 816 -> 3876 -> 15504 -> 54264 -> 170544 -> 490314

_MAX_COMB_N = 512
_MAX_COMB_K = 36


def _disable_autocast(device: torch.device) -> Any:
    """Keep coordinate triangulation, ranking, and walk routing in strict fp32."""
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
    """Bijective algebraic rank of integer simplex coordinates x in N_0^k with sum(x) = d."""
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


def kuhn_barycentric_triangulate(p: torch.Tensor, d: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact order-simplex Kuhn barycentric triangulation on L_d in strict fp32.

    Guarantees ``v >= 0``, ``sum(v) == d``, ``w >= 0``, ``sum(w) == 1``, and
    ``sum_m w_m * v_m == d * p`` identically across the entire closed simplex.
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

        y = torch.cumsum(u[..., :-1], dim=-1).clamp(0.0, float(d))
        y_floor = torch.floor(y).to(torch.int64).clamp(0, int(d))
        y_frac = (y - y_floor.float()).clamp(0.0, 1.0)

        # Break ties by larger coordinate index first so y_0 <= y_1 <= ... <= y_{k-2} holds everywhere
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


def _quantize_int8_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x32 = x.float()
    max_abs = x32.abs().amax(dim=-1).clamp(min=1e-8)
    scale = (max_abs / 127.0).to(torch.float32)
    q = torch.round(x32 / scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale


@dataclass
class LatticeConfig:
    """Configuration for the Shared-Parameter Curved-Walk Graded Lattice Memory (v4.2)."""

    key_dim: int = 128
    value_dim: int = 1024
    simplex_dim: int = 16  # k=16 semantic components -> 7 consecutive +1 DAG layers d=2..8 (735,454 nodes)
    num_paths: int = 8  # P=8 superposed curved walks (8 x 16 = 128 effective channels) sharing ONE lattice
    dyadic_depths: tuple[int, ...] = DEFAULT_CONSECUTIVE_DEPTHS  # consecutive d=2..8 (zero skipped layers!)
    alpha: float = 0.05  # occupancy prior: occ = mass / (mass + alpha); exact 0 on blank slots
    level_decays: tuple[float, ...] | None = None  # gentle per-depth staleness decay during online writes
    router_hidden_dim: int = 256
    router_temp: float = 0.5
    step_top_k: int = 2  # fuzzy +1 step focuses on top-2 components (prevents central simplex pile-up at high k!)
    dtype: str = "bfloat16"  # parameter table storage: "float32" | "bfloat16" | "float16" | "int8"
    seed: int = 0

    def __post_init__(self) -> None:
        self.key_dim = int(self.key_dim)
        self.value_dim = int(self.value_dim)
        self.simplex_dim = int(self.simplex_dim)
        self.num_paths = int(self.num_paths)
        self.dyadic_depths = tuple(sorted(set(int(d) for d in self.dyadic_depths)))
        if not self.dyadic_depths or self.dyadic_depths[0] <= 0:
            raise ValueError(f"dyadic_depths must be positive integers, got {self.dyadic_depths}")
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

    @property
    def depths(self) -> tuple[int, ...]:
        return self.dyadic_depths

    @property
    def is_consecutive(self) -> bool:
        return all(b == a + 1 for a, b in zip(self.dyadic_depths, self.dyadic_depths[1:]))

    @property
    def is_int8(self) -> bool:
        return self.dtype.lower() == "int8"

    def storage_dtype(self) -> torch.dtype:
        return {
            "float32": torch.float32,
            "fp32": torch.float32,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "int8": torch.int8,
        }[self.dtype.lower()]

    def level_table_size(self, depth: int) -> int:
        return level_cardinality(depth, self.simplex_dim)

    def total_slots(self) -> int:
        return sum(self.level_table_size(d) for d in self.dyadic_depths)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key_dim": self.key_dim,
            "value_dim": self.value_dim,
            "simplex_dim": self.simplex_dim,
            "num_paths": self.num_paths,
            "dyadic_depths": list(self.dyadic_depths),
            "alpha": self.alpha,
            "level_decays": list(self.level_decays or ()),
            "router_hidden_dim": self.router_hidden_dim,
            "router_temp": self.router_temp,
            "step_top_k": self.step_top_k,
            "dtype": self.dtype,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LatticeConfig:
        d = dict(data)
        if "depths" in d and "dyadic_depths" not in d:
            d["dyadic_depths"] = d.pop("depths")
        if "dyadic_depths" in d and d["dyadic_depths"] is not None:
            d["dyadic_depths"] = tuple(int(x) for x in d["dyadic_depths"])
        if "level_decays" in d and d["level_decays"] is not None:
            d["level_decays"] = tuple(float(x) for x in d["level_decays"])
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid})


class SharedSimplexRouter(nn.Module):
    """One-shot curved-walk router: maps a key h -> P curved walks across all L layers.

    At every layer l = 0..L-1, predicts a fresh fuzzy component increment s_l^{(p)} in Delta^{k-1}.
    The cumulative walk position at layer l (depth d_l) is:
        u_0 = d_0 * s_0
        u_l = u_{l-1} + (d_l - d_{l-1}) * s_l     (literally +1 per consecutive layer!)
        p_l = u_l / d_l  in Delta^{k-1}
    Because each layer gets its own increment distribution s_l, walks genuinely CURVE through the
    component-count DAG (sharing early trunks, turning at deeper layers, and reconverging whenever
    two keys accumulate the same components in any order).
    """

    def __init__(self, config: LatticeConfig) -> None:
        super().__init__()
        self.key_dim = config.key_dim
        self.num_paths = config.num_paths
        self.num_levels = len(config.dyadic_depths)
        self.simplex_dim = config.simplex_dim
        self.router_temp = float(config.router_temp)
        self.step_top_k = max(1, min(int(config.step_top_k), self.simplex_dim))

        depths = config.dyadic_depths
        step_deltas = [float(depths[0])] + [float(depths[i] - depths[i - 1]) for i in range(1, len(depths))]
        self.register_buffer("_step_deltas", torch.tensor(step_deltas, dtype=torch.float32), persistent=False)
        self.register_buffer("_depths_f", torch.tensor([float(d) for d in depths], dtype=torch.float32), persistent=False)

        out_dim = self.num_paths * self.num_levels * self.simplex_dim
        hidden = max(config.router_hidden_dim, min(512, config.num_paths * config.simplex_dim * 2))
        self.norm = nn.LayerNorm(config.key_dim)
        self.fc1 = nn.Linear(config.key_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)

        gen = torch.Generator().manual_seed(config.seed + 1337)
        with torch.no_grad():
            self.fc1.weight.copy_(torch.randn(hidden, config.key_dim, generator=gen) / math.sqrt(config.key_dim))
            self.fc1.bias.zero_()
            self.fc2.weight.copy_(torch.randn(out_dim, hidden, generator=gen) * (1.8 / math.sqrt(hidden)))
            # Spread initial biases across paths AND layers so walks start diverse and curved!
            bias = torch.zeros(self.num_paths, self.num_levels, self.simplex_dim)
            for p_idx in range(self.num_paths):
                for l_idx in range(self.num_levels):
                    bias[p_idx, l_idx, (p_idx + l_idx) % self.simplex_dim] = 0.25
            self.fc2.bias.copy_(bias.reshape(-1))

    def step_distributions(self, keys: torch.Tensor) -> torch.Tensor:
        """Return per-layer fuzzy +1 increment distributions s of shape (..., P, L, k) in fp32.

        When ``step_top_k < k`` (default 2), each +1 step fuzzily selects among the top-2
        components (so cumulative walks spread cleanly across all corners/faces of Delta^{k-1}
        instead of piling up at the center [d/k, ..., d/k] when k is large!).
        """
        with _disable_autocast(keys.device):
            x = F.normalize(keys.float(), dim=-1, eps=1e-6)
            h = F.silu(self.fc1(self.norm(x)))
            logits = self.fc2(h).reshape(*keys.shape[:-1], self.num_paths, self.num_levels, self.simplex_dim)
            scaled = logits / max(self.router_temp, 1e-3)
            if self.step_top_k < self.simplex_dim:
                top_vals, top_idx = torch.topk(scaled, k=self.step_top_k, dim=-1)
                top_probs = F.softmax(top_vals, dim=-1)
                out = torch.zeros_like(scaled)
                return out.scatter(-1, top_idx, top_probs)
            return F.softmax(scaled, dim=-1)

    def forward(self, keys: torch.Tensor) -> torch.Tensor:
        """Return normalized curved walk simplex positions p_l = u_l / d_l of shape (..., P, L, k)."""
        with _disable_autocast(keys.device):
            steps = self.step_distributions(keys)  # (..., P, L, k)
            weighted_inc = steps * self._step_deltas.view(*([1] * (steps.ndim - 2)), self.num_levels, 1)
            u = torch.cumsum(weighted_inc, dim=-2)  # (..., P, L, k), sum_k u[..., l, :] == d_l!
            return u / self._depths_f.view(*([1] * (steps.ndim - 2)), self.num_levels, 1)

    def diversity_and_balance_loss(self, walk_positions: torch.Tensor) -> torch.Tensor:
        """Keep all P walks distinct per key and uniformly distributed across the shared DAG."""
        with _disable_autocast(walk_positions.device):
            # Support either (..., P, L, k) curved walks or legacy (..., P, k)
            if walk_positions.ndim >= 3 and walk_positions.shape[-2] == self.num_levels:
                p_flat = walk_positions.float().reshape(-1, self.num_paths, self.num_levels, self.simplex_dim)
                # Balance across batch, paths, and layers
                uniform = 1.0 / float(self.simplex_dim)
                balance_loss = ((p_flat.mean(dim=(0, 1)) - uniform) ** 2).sum(dim=-1).mean()
                if self.num_paths > 1:
                    # Flatten (N, L) -> (N*L, P, k) to keep all P walks separated at every layer
                    pl = p_flat.permute(0, 2, 1, 3).reshape(-1, self.num_paths, self.simplex_dim)
                    p_norm = F.normalize(pl, dim=-1, eps=1e-6)
                    gram = torch.bmm(p_norm, p_norm.transpose(1, 2))
                    eye = torch.eye(self.num_paths, device=walk_positions.device, dtype=gram.dtype).unsqueeze(0)
                    sep_loss = ((gram * (1.0 - eye)) ** 2).sum(dim=(1, 2)).mean() / (
                        self.num_paths * (self.num_paths - 1)
                    )
                else:
                    sep_loss = balance_loss.new_zeros(())
                return balance_loss + 0.5 * sep_loss

            p_flat = walk_positions.float().reshape(-1, self.num_paths, self.simplex_dim)
            uniform = 1.0 / float(self.simplex_dim)
            balance_loss = ((p_flat.mean(dim=(0, 1)) - uniform) ** 2).sum()
            if self.num_paths > 1:
                p_norm = F.normalize(p_flat, dim=-1, eps=1e-6)
                gram = torch.bmm(p_norm, p_norm.transpose(1, 2))
                eye = torch.eye(self.num_paths, device=walk_positions.device, dtype=gram.dtype).unsqueeze(0)
                sep_loss = ((gram * (1.0 - eye)) ** 2).sum(dim=(1, 2)).mean() / (self.num_paths * (self.num_paths - 1))
            else:
                sep_loss = balance_loss.new_zeros(())
            return balance_loss + 0.5 * sep_loss


@dataclass
class LatticeReadout:
    """Structured readout returned by ``DifferentiableLatticeMemory.read``."""

    values: torch.Tensor  # (..., value_dim)
    confidence: torch.Tensor  # (...,) in [0, 1] — multi-path occupancy consensus
    occupancy: torch.Tensor  # (...,) mean occupancy gate across walks & layers
    level_values: list[torch.Tensor] = field(default_factory=list)
    router_paths: torch.Tensor | None = None  # (..., P, L, k) curved walk positions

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
    """Functional snapshot of one shared graded lattice's exact dense parameter tables."""

    masses: tuple[torch.Tensor, ...]  # each (C_l,) float32
    val_sums: tuple[torch.Tensor, ...]  # each (C_l, value_dim) float32/bf16/fp16/int8
    val_scales: tuple[torch.Tensor | None, ...] = ()  # optional (C_l,) float32 per-row scales when int8


class DifferentiableLatticeMemory(nn.Module):
    """Shared-Parameter Curved-Walk Graded Lattice Memory (v4.2).

    Every consecutive layer d = 3..15 is an exact contiguous dense parameter table of size
    ``binom(d+k-1, k-1)`` storing ONLY ``(mass, val_sum)`` (optionally bf16/fp16/int8 quantized).
    Zero skipped layers, zero hashing, zero stored keys, zero cosine checks.
    """

    def __init__(self, config: LatticeConfig | None = None, *, router: SharedSimplexRouter | None = None) -> None:
        super().__init__()
        self.config = config or LatticeConfig()
        self.router = router if router is not None else SharedSimplexRouter(self.config)
        self.depths: tuple[int, ...] = self.config.dyadic_depths
        self.num_levels = len(self.depths)
        self.storage_dtype = self.config.storage_dtype()

        self.level_logits = nn.Parameter(torch.zeros(self.num_levels, dtype=torch.float32))
        max_n = max(self.depths[-1] + self.config.simplex_dim + 4, _MAX_COMB_N)
        max_k = max(self.config.simplex_dim + 4, _MAX_COMB_K)
        self.register_buffer("_binom", build_binomial_table(max_n=max_n, max_k=max_k), persistent=False)

        self.table_sizes: tuple[int, ...] = tuple(self.config.level_table_size(d) for d in self.depths)
        for lvl, size in enumerate(self.table_sizes):
            self.register_buffer(f"mass_{lvl}", torch.zeros(size, dtype=torch.float32))
            self.register_buffer(f"val_sum_{lvl}", torch.zeros((size, self.config.value_dim), dtype=self.storage_dtype))
            if self.config.is_int8:
                self.register_buffer(f"val_scale_{lvl}", torch.ones(size, dtype=torch.float32))
            else:
                self.register_buffer(f"val_scale_{lvl}", torch.empty(0, dtype=torch.float32), persistent=False)

    def mass_table(self, lvl: int) -> torch.Tensor:
        return getattr(self, f"mass_{lvl}")

    def val_sum_table(self, lvl: int) -> torch.Tensor:
        return getattr(self, f"val_sum_{lvl}")

    def val_scale_table(self, lvl: int) -> torch.Tensor | None:
        return getattr(self, f"val_scale_{lvl}") if self.config.is_int8 else None

    def val_sum_fp32(self, lvl: int) -> torch.Tensor:
        raw = self.val_sum_table(lvl)
        if self.config.is_int8:
            sc = self.val_scale_table(lvl)
            assert sc is not None
            return raw.float() * sc.float().unsqueeze(-1)
        return raw.float()

    def level_scales(self) -> torch.Tensor:
        return 1.0 + 0.5 * torch.tanh(self.level_logits.float())

    def current_state(self) -> LatticeMemoryState:
        return LatticeMemoryState(
            masses=tuple(self.mass_table(i) for i in range(self.num_levels)),
            val_sums=tuple(self.val_sum_table(i) for i in range(self.num_levels)),
            val_scales=tuple(self.val_scale_table(i) for i in range(self.num_levels)),
        )

    def blank_state(self, device: torch.device | None = None, dtype: torch.dtype | None = None) -> LatticeMemoryState:
        dev = device or self.mass_table(0).device
        dt = dtype or (torch.float32 if self.config.is_int8 else self.storage_dtype)
        return LatticeMemoryState(
            masses=tuple(torch.zeros(s, dtype=torch.float32, device=dev) for s in self.table_sizes),
            val_sums=tuple(torch.zeros((s, self.config.value_dim), dtype=dt, device=dev) for s in self.table_sizes),
            val_scales=tuple(None for _ in range(self.num_levels)),
        )

    @torch.no_grad()
    def clear(self) -> None:
        for lvl in range(self.num_levels):
            self.mass_table(lvl).zero_()
            self.val_sum_table(lvl).zero_()
            if self.config.is_int8:
                sc = self.val_scale_table(lvl)
                assert sc is not None
                sc.fill_(1.0)

    @torch.no_grad()
    def load_memory_state(self, state: LatticeMemoryState) -> None:
        for lvl in range(self.num_levels):
            self.mass_table(lvl).copy_(state.masses[lvl].to(dtype=torch.float32))
            src_v = state.val_sums[lvl]
            src_sc = state.val_scales[lvl] if lvl < len(state.val_scales) else None
            if src_v.dtype == torch.int8 and src_sc is not None:
                v32 = src_v.float() * src_sc.float().unsqueeze(-1)
            else:
                v32 = src_v.float()
            if self.config.is_int8:
                q, sc = _quantize_int8_rows(v32)
                self.val_sum_table(lvl).copy_(q)
                sc_dst = self.val_scale_table(lvl)
                assert sc_dst is not None
                sc_dst.copy_(sc)
            else:
                self.val_sum_table(lvl).copy_(v32.to(dtype=self.storage_dtype))

    def clone_detached(self) -> DifferentiableLatticeMemory:
        copy_mem = DifferentiableLatticeMemory(self.config)
        copy_mem.to(device=self.mass_table(0).device)
        copy_mem.load_state_dict(self.state_dict())
        return copy_mem

    def _level_indices(self, vertices: torch.Tensor, lvl: int) -> torch.Tensor:
        return combinatorial_rank(vertices, self.depths[lvl], self._binom)

    def _read_level_from_state(
        self,
        lvl: int,
        slot_idx: torch.Tensor,  # (N, P, k)
        bary_w: torch.Tensor,  # (N, P, k)
        state: LatticeMemoryState,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read one layer from ``state`` -> (level_val [N, m], mean_occ [N], path_consensus [N])."""
        N, P, k = slot_idx.shape
        flat_idx = slot_idx.reshape(-1)
        mass = state.masses[lvl][flat_idx].reshape(N, P, k)
        raw_vs = state.val_sums[lvl][flat_idx]
        sc_tbl = state.val_scales[lvl] if lvl < len(state.val_scales) else None
        if raw_vs.dtype == torch.int8 and sc_tbl is not None:
            val_sum = (raw_vs.float() * sc_tbl[flat_idx].float().unsqueeze(-1)).reshape(N, P, k, self.config.value_dim)
        else:
            val_sum = raw_vs.reshape(N, P, k, self.config.value_dim).float()

        occ = mass / (mass + float(self.config.alpha))
        val_mean = val_sum / mass.clamp(min=1e-6).unsqueeze(-1)

        eff_w = (bary_w * occ) / float(P)
        level_val = torch.einsum("npk,npkm->nm", eff_w, val_mean) * self.level_scales()[lvl]

        path_occ = (bary_w * occ).sum(dim=-1)  # (N, P)
        mean_occ = path_occ.mean(dim=-1)
        path_consensus = (path_occ.clamp(min=0.0).sqrt().mean(dim=-1)) ** 2
        return level_val, mean_occ, path_consensus

    def read(
        self,
        keys: torch.Tensor,
        *,
        state: LatticeMemoryState | None = None,
        return_details: bool = True,
    ) -> LatticeReadout:
        """Read from the shared curved-walk graded lattice (superposing all P walks & all layers)."""
        lead_shape = keys.shape[:-1]
        flat_keys = keys.reshape(-1, self.config.key_dim)
        st = self.current_state() if state is None else state

        with _disable_autocast(flat_keys.device):
            walks = self.router(flat_keys)  # (N, P, L, k) curved walk positions
            total_val = torch.zeros(
                (flat_keys.shape[0], self.config.value_dim), dtype=torch.float32, device=flat_keys.device
            )
            occ_acc = torch.zeros(flat_keys.shape[0], dtype=torch.float32, device=flat_keys.device)
            cons_acc = torch.zeros(flat_keys.shape[0], dtype=torch.float32, device=flat_keys.device)
            lvl_vals: list[torch.Tensor] = []

            for lvl, d in enumerate(self.depths):
                p_lvl = walks[:, :, lvl, :]  # (N, P, k) curved position at layer d
                verts, bary_w = kuhn_barycentric_triangulate(p_lvl, d)
                slot_idx = self._level_indices(verts, lvl)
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
            router_paths=walks.reshape(*lead_shape, self.config.num_paths, self.num_levels, self.config.simplex_dim),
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
        """Single-pass top-down residual write along all P curved walks (static-shape scatter_add)."""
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
            walks = self.router(flat_k)  # (N, P, L, k)
            P = self.config.num_paths
            k = self.config.simplex_dim
            residual = flat_v.float()

            new_masses: list[torch.Tensor] = []
            new_val_sums: list[torch.Tensor] = []
            new_scales: list[torch.Tensor | None] = []

            for lvl, d in enumerate(self.depths):
                p_lvl = walks[:, :, lvl, :]  # (N, P, k)
                verts, bary_w = kuhn_barycentric_triangulate(p_lvl, d)
                slot_idx = self._level_indices(verts, lvl)
                size = self.table_sizes[lvl]
                decay = float(self.config.level_decays[lvl]) if apply_decay else 1.0

                m_old = base.masses[lvl].float() * decay
                base_sc = base.val_scales[lvl] if lvl < len(base.val_scales) else None
                if base.val_sums[lvl].dtype == torch.int8 and base_sc is not None:
                    vs_old = base.val_sums[lvl].float() * base_sc.float().unsqueeze(-1) * decay
                else:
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

                if not differentiable and self.config.is_int8:
                    q, sc = _quantize_int8_rows(vs_new)
                    new_masses.append(m_new)
                    new_val_sums.append(q)
                    new_scales.append(sc)
                else:
                    out_dt = torch.float32 if differentiable else self.storage_dtype
                    new_masses.append(m_new)
                    new_val_sums.append(vs_new.to(out_dt))
                    new_scales.append(None)

                lvl_state = LatticeMemoryState(
                    masses=tuple(new_masses), val_sums=tuple(new_val_sums), val_scales=tuple(new_scales)
                )
                pred_l, _, _ = self._read_level_from_state(lvl, slot_idx, bary_w, lvl_state)
                residual = residual - pred_l

        return LatticeMemoryState(
            masses=tuple(new_masses), val_sums=tuple(new_val_sums), val_scales=tuple(new_scales)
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
                if self.config.is_int8:
                    sc = self.val_scale_table(lvl)
                    assert sc is not None
                    sc.mul_(float(dec))
                else:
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
            "consecutive_dag": self.config.is_consecutive,
            "table_sizes": list(self.table_sizes),
            "dtype": self.config.dtype,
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
    """Multi-order (e.g. n-gram orders 1, 2, 4) wrapper over shared curved-walk graded lattices."""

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
    """Analytically fold an overlay/delta lattice into ``base`` via DAG pushdown merge."""
    from lattice_memory.merger import merge_memories

    merged = merge_memories(base, delta, weight_a=1.0, weight_b=weight)
    base.load_memory_state(merged.current_state())
    return base
