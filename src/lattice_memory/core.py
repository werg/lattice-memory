"""Pure-PyTorch Shared-Parameter Curved-Walk Graded Lattice Memory (v4.3).

Built for externalizing 1B -> 100B+ parameters into sparse, differentiable hierarchical memory:
- ONE shared k-dimensional graded lattice DAG L = N_0^k (d(x) = sum_i x_i), default k=16,
  walking EVERY consecutive +1 layer d = 2, 3, 4, 5, 6, 7, 8 (735,454 exact nodes = 753M params
  at m=1024, 2.26B across 3 n-gram orders), seamlessly extensible to d = 9, 10, 11 (13.04M nodes
  = 53B-107B params at m=4096..8192!).
- True curved multi-path walks with superposition: a one-shot router emits P superposed walks,
  each with a fresh sparse fuzzy +1 increment distribution s_l in Delta^{k-1} (top-2 split):
      u_0 = d_0 * s_0,    u_l = u_{l-1} + (d_l - d_{l-1}) * s_l
- Rich multi-slot neighborhood retrieval (``K = L + P`` = all L consecutive depths + all P
  superposed curved walks, default in ``retrieve_bank(mode="rich")``): delivers 15x more
  bandwidth and gradient signal per query to downstream LoRAs, KV edits, direct KV prefixes,
  and control vectors with ZERO extra table lookups!
- Plain contiguous exact dense parameter tables (zero spatial hashing, zero cosine checks):
  supports ``float32``, ``bfloat16``, ``float16``, native per-row ``int8``, and native packed
  4-bit ``int4`` (2x smaller than int8, 4x smaller than bf16!).
- Tiered ``10B -> 100B+`` offloading (``offload_min_depth`` + optional ``mmap_dir``): hot shallow
  layers stay on GPU/TPU while massive deep layers (d = 9, 10, 11) live in pinned CPU RAM or
  disk-backed ``numpy.memmap`` files, fetching only the ~100-200 active rows per batch!
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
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
    "quantize_int4_rows",
    "dequantize_int4_rows",
    "promote_delta_into",
]

LATTICE_V4_SCHEMA = "shared_graded_lattice_v4"
DEFAULT_CONSECUTIVE_DEPTHS: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)  # k=16: 735,454 exact nodes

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
    """Exact order-simplex Kuhn barycentric triangulation on L_d in strict fp32."""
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


def quantize_int4_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row 4-bit quantization packed two values per uint8 byte ([-7, +7] -> [0, 14])."""
    x32 = x.float()
    orig_dim = x32.shape[-1]
    if orig_dim % 2 != 0:
        x32 = F.pad(x32, (0, 1))
    max_abs = x32.abs().amax(dim=-1).clamp(min=1e-8)
    scale = (max_abs / 7.0).to(torch.float32)
    q = torch.round(x32 / scale.unsqueeze(-1)).clamp(-7.0, 7.0).to(torch.int16) + 7  # [0, 14]
    lo = q[..., 0::2].to(torch.uint8)
    hi = q[..., 1::2].to(torch.uint8)
    packed = (lo & 0x0F) | ((hi & 0x0F) << 4)
    return packed, scale


def dequantize_int4_rows(packed: torch.Tensor, scale: torch.Tensor, value_dim: int) -> torch.Tensor:
    """Unpack uint8-packed int4 rows back to fp32 (..., value_dim)."""
    lo = (packed & 0x0F).to(torch.float32) - 7.0
    hi = ((packed >> 4) & 0x0F).to(torch.float32) - 7.0
    stacked = torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    if stacked.shape[-1] > value_dim:
        stacked = stacked[..., :value_dim]
    return stacked * scale.float().unsqueeze(-1)


class _MmapLevelTable:
    """Disk-backed numpy.memmap parameter table for 10B-100B+ deep layers (d >= 9).

    Fetches and updates ONLY the ~100-200 unique active rows per batch with zero GPU HBM cost.
    """

    def __init__(self, path_dir: Path, depth: int, num_slots: int, value_dim: int, dtype: str) -> None:
        self.depth = int(depth)
        self.num_slots = int(num_slots)
        self.value_dim = int(value_dim)
        self.dtype_name = dtype.lower()
        path_dir.mkdir(parents=True, exist_ok=True)
        self.mass_path = path_dir / f"depth_{depth}_mass.fp32.mmap"
        self.val_path = path_dir / f"depth_{depth}_val.{self.dtype_name}.mmap"
        self.scale_path = path_dir / f"depth_{depth}_scale.fp32.mmap"

        mode = "r+" if self.mass_path.exists() else "w+"
        self.mass = np.memmap(self.mass_path, dtype=np.float32, mode=mode, shape=(self.num_slots,))
        if mode == "w+":
            self.mass[:] = 0.0

        if self.dtype_name == "int4":
            packed_dim = (self.value_dim + 1) // 2
            self.val = np.memmap(self.val_path, dtype=np.uint8, mode=mode, shape=(self.num_slots, packed_dim))
            self.scale = np.memmap(self.scale_path, dtype=np.float32, mode=mode, shape=(self.num_slots,))
            if mode == "w+":
                self.val[:] = 0x77  # packed zeros (+7 offset)
                self.scale[:] = 1.0
        elif self.dtype_name == "int8":
            self.val = np.memmap(self.val_path, dtype=np.int8, mode=mode, shape=(self.num_slots, self.value_dim))
            self.scale = np.memmap(self.scale_path, dtype=np.float32, mode=mode, shape=(self.num_slots,))
            if mode == "w+":
                self.val[:] = 0
                self.scale[:] = 1.0
        else:
            np_dt = np.float16 if self.dtype_name in ("float16", "fp16") else np.float32
            self.val = np.memmap(self.val_path, dtype=np_dt, mode=mode, shape=(self.num_slots, self.value_dim))
            self.scale = None
            if mode == "w+":
                self.val[:] = 0.0

    def gather(self, flat_idx: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather ONLY unique active rows from mmap -> (mass [M] fp32, val_sum [M, value_dim] fp32)."""
        idx_np = flat_idx.detach().cpu().numpy()
        uniq, inv = np.unique(idx_np, return_inverse=True)
        m_u = torch.from_numpy(np.array(self.mass[uniq], copy=True)).to(device=device, dtype=torch.float32)
        raw_v = np.array(self.val[uniq], copy=True)
        if self.dtype_name == "int4":
            sc_u = torch.from_numpy(np.array(self.scale[uniq], copy=True)).to(device=device, dtype=torch.float32)
            v_u = dequantize_int4_rows(torch.from_numpy(raw_v).to(device), sc_u, self.value_dim)
        elif self.dtype_name == "int8":
            sc_u = torch.from_numpy(np.array(self.scale[uniq], copy=True)).to(device=device, dtype=torch.float32)
            v_u = torch.from_numpy(raw_v).to(device=device, dtype=torch.float32) * sc_u.unsqueeze(-1)
        else:
            v_u = torch.from_numpy(raw_v).to(device=device, dtype=torch.float32)
        inv_t = torch.from_numpy(inv).to(device=device, dtype=torch.long)
        return m_u[inv_t], v_u[inv_t]

    def scatter_update(
        self, flat_idx: torch.Tensor, dm: torch.Tensor, dvs: torch.Tensor, *, decay: float = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update ONLY touched unique rows in-place on mmap and return updated (mass, val_sum) for flat_idx."""
        idx_np = flat_idx.detach().cpu().numpy()
        uniq, inv = np.unique(idx_np, return_inverse=True)
        inv_t = torch.from_numpy(inv).to(device=dm.device, dtype=torch.long)
        u_len = len(uniq)
        agg_dm = torch.zeros(u_len, dtype=torch.float32, device=dm.device).scatter_add(0, inv_t, dm)
        agg_dv = torch.zeros((u_len, self.value_dim), dtype=torch.float32, device=dvs.device).scatter_add(
            0, inv_t.unsqueeze(-1).expand(-1, self.value_dim), dvs
        )
        old_m = torch.from_numpy(np.array(self.mass[uniq], copy=True)).to(dm.device, dtype=torch.float32) * decay
        raw_v = np.array(self.val[uniq], copy=True)
        if self.dtype_name == "int4":
            old_sc = torch.from_numpy(np.array(self.scale[uniq], copy=True)).to(dm.device, dtype=torch.float32)
            old_v = dequantize_int4_rows(torch.from_numpy(raw_v).to(dm.device), old_sc, self.value_dim) * decay
        elif self.dtype_name == "int8":
            old_sc = torch.from_numpy(np.array(self.scale[uniq], copy=True)).to(dm.device, dtype=torch.float32)
            old_v = torch.from_numpy(raw_v).to(dm.device, dtype=torch.float32) * old_sc.unsqueeze(-1) * decay
        else:
            old_v = torch.from_numpy(raw_v).to(dm.device, dtype=torch.float32) * decay

        new_m = old_m + agg_dm
        new_v = old_v + agg_dv

        self.mass[uniq] = new_m.detach().cpu().numpy()
        if self.dtype_name == "int4":
            q, sc = quantize_int4_rows(new_v)
            self.val[uniq] = q.detach().cpu().numpy()
            self.scale[uniq] = sc.detach().cpu().numpy()
        elif self.dtype_name == "int8":
            q, sc = _quantize_int8_rows(new_v)
            self.val[uniq] = q.detach().cpu().numpy()
            self.scale[uniq] = sc.detach().cpu().numpy()
        else:
            np_dt = np.float16 if self.dtype_name in ("float16", "fp16") else np.float32
            self.val[uniq] = new_v.detach().cpu().numpy().astype(np_dt)
        return new_m[inv_t], new_v[inv_t]

    def active_count(self, eps: float = 1e-6) -> int:
        return int(np.count_nonzero(self.mass > eps))

    def clear(self) -> None:
        self.mass[:] = 0.0
        if self.dtype_name == "int4":
            self.val[:] = 0x77
            self.scale[:] = 1.0
        elif self.dtype_name == "int8":
            self.val[:] = 0
            self.scale[:] = 1.0
        else:
            self.val[:] = 0.0

    def flush(self) -> None:
        self.mass.flush()
        self.val.flush()
        if self.scale is not None:
            self.scale.flush()


@dataclass
class LatticeConfig:
    """Configuration for the Shared-Parameter Curved-Walk Graded Lattice Memory (v4.3)."""

    key_dim: int = 128
    value_dim: int = 1024
    simplex_dim: int = 16  # k=16 semantic components -> 7 consecutive +1 DAG layers d=2..8 (735,454 nodes)
    num_paths: int = 8  # P=8 superposed curved walks (8 x 16 = 128 effective channels) sharing ONE lattice
    dyadic_depths: tuple[int, ...] = DEFAULT_CONSECUTIVE_DEPTHS  # consecutive d=2..8 (extensible to d=9..11!)
    alpha: float = 0.05  # occupancy prior: occ = mass / (mass + alpha); exact 0 on blank slots
    level_decays: tuple[float, ...] | None = None
    router_hidden_dim: int = 256
    router_temp: float = 0.5
    step_top_k: int = 2  # sparse fuzzy +1 step over top-2 components per layer
    dtype: str = "bfloat16"  # "float32" | "bfloat16" | "float16" | "int8" | "int4"
    offload_min_depth: int | None = None  # depths >= offload_min_depth live on mmap_dir (for 10B-100B+ params!)
    mmap_dir: str | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        self.key_dim = int(self.key_dim)
        self.value_dim = int(self.value_dim)
        self.simplex_dim = int(self.simplex_dim)
        self.num_paths = int(self.num_paths)
        self.dyadic_depths = tuple(sorted(set(int(d) for d in self.dyadic_depths)))
        if not self.dyadic_depths or self.dyadic_depths[0] <= 0:
            raise ValueError(f"dyadic_depths must be positive integers, got {self.dyadic_depths}")
        if self.offload_min_depth is not None:
            self.offload_min_depth = int(self.offload_min_depth)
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

    @property
    def is_int4(self) -> bool:
        return self.dtype.lower() == "int4"

    def is_offloaded(self, depth: int) -> bool:
        return self.offload_min_depth is not None and self.mmap_dir is not None and int(depth) >= self.offload_min_depth

    def storage_dtype(self) -> torch.dtype:
        return {
            "float32": torch.float32,
            "fp32": torch.float32,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "int8": torch.int8,
            "int4": torch.uint8,
        }[self.dtype.lower()]

    def packed_value_dim(self) -> int:
        return (self.value_dim + 1) // 2 if self.is_int4 else self.value_dim

    def level_table_size(self, depth: int) -> int:
        return level_cardinality(depth, self.simplex_dim)

    def total_slots(self) -> int:
        return sum(self.level_table_size(d) for d in self.dyadic_depths)

    def total_value_params(self) -> int:
        return self.total_slots() * self.value_dim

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
            "offload_min_depth": self.offload_min_depth,
            "mmap_dir": self.mmap_dir,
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
    """One-shot curved-walk router: maps a key h -> P curved walks across all L layers."""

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
            bias = torch.zeros(self.num_paths, self.num_levels, self.simplex_dim)
            for p_idx in range(self.num_paths):
                for l_idx in range(self.num_levels):
                    bias[p_idx, l_idx, (p_idx + l_idx) % self.simplex_dim] = 0.25
            self.fc2.bias.copy_(bias.reshape(-1))

    def step_distributions(self, keys: torch.Tensor) -> torch.Tensor:
        """Return per-layer fuzzy +1 increment distributions s of shape (..., P, L, k) in fp32."""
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
            steps = self.step_distributions(keys)
            weighted_inc = steps * self._step_deltas.view(*([1] * (steps.ndim - 2)), self.num_levels, 1)
            u = torch.cumsum(weighted_inc, dim=-2)
            return u / self._depths_f.view(*([1] * (steps.ndim - 2)), self.num_levels, 1)

    def diversity_and_balance_loss(self, walk_positions: torch.Tensor) -> torch.Tensor:
        """Keep all P walks distinct per key and uniformly distributed across the shared DAG."""
        with _disable_autocast(walk_positions.device):
            if walk_positions.ndim >= 3 and walk_positions.shape[-2] == self.num_levels:
                p_flat = walk_positions.float().reshape(-1, self.num_paths, self.num_levels, self.simplex_dim)
                uniform = 1.0 / float(self.simplex_dim)
                balance_loss = ((p_flat.mean(dim=(0, 1)) - uniform) ** 2).sum(dim=-1).mean()
                if self.num_paths > 1:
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

    values: torch.Tensor  # (..., value_dim) summed across all layers & walks
    confidence: torch.Tensor  # (...,) in [0, 1] — multi-path occupancy consensus
    occupancy: torch.Tensor  # (...,) mean occupancy gate across walks & layers
    level_values: list[torch.Tensor] = field(default_factory=list)  # L tensors each (..., value_dim)
    path_values: torch.Tensor | None = None  # (..., P, value_dim) per-walk superposed facets!
    level_confidences: torch.Tensor | None = None  # (..., L)
    path_confidences: torch.Tensor | None = None  # (..., P)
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

    def rich_slots(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(slots [..., K, value_dim], conf [..., K])`` with ``K = L + P`` rich neighborhood slots!"""
        parts_v: list[torch.Tensor] = []
        parts_c: list[torch.Tensor] = []
        if self.level_values:
            parts_v.append(torch.stack(self.level_values, dim=-2))  # (..., L, m)
            if self.level_confidences is not None:
                parts_c.append(self.level_confidences)
            else:
                parts_c.append(self.confidence.unsqueeze(-1).expand(*self.confidence.shape, len(self.level_values)))
        if self.path_values is not None:
            parts_v.append(self.path_values)  # (..., P, m)
            if self.path_confidences is not None:
                parts_c.append(self.path_confidences)
            else:
                parts_c.append(self.confidence.unsqueeze(-1).expand(*self.confidence.shape, self.path_values.shape[-2]))
        if not parts_v:
            return self.values.unsqueeze(-2), self.confidence.unsqueeze(-1)
        return torch.cat(parts_v, dim=-2), torch.cat(parts_c, dim=-1)


@dataclass
class LatticeMemoryState:
    """Functional snapshot of one shared graded lattice's exact dense parameter tables."""

    masses: tuple[torch.Tensor | None, ...]  # each (C_l,) float32 (or None when mmap-offloaded)
    val_sums: tuple[torch.Tensor | None, ...]  # each (C_l, packed_dim) (or None when mmap-offloaded)
    val_scales: tuple[torch.Tensor | None, ...] = ()  # optional (C_l,) float32 per-row scales for int8/int4


class DifferentiableLatticeMemory(nn.Module):
    """Shared-Parameter Curved-Walk Graded Lattice Memory (v4.3)."""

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
        self._mmap_tables: dict[int, _MmapLevelTable] = {}
        packed_dim = self.config.packed_value_dim()

        for lvl, (d, size) in enumerate(zip(self.depths, self.table_sizes)):
            if self.config.is_offloaded(d):
                assert self.config.mmap_dir is not None
                self._mmap_tables[lvl] = _MmapLevelTable(
                    Path(self.config.mmap_dir), d, size, self.config.value_dim, self.config.dtype
                )
                self.register_buffer(f"mass_{lvl}", torch.empty(0, dtype=torch.float32), persistent=False)
                self.register_buffer(f"val_sum_{lvl}", torch.empty((0, packed_dim), dtype=self.storage_dtype), persistent=False)
                self.register_buffer(f"val_scale_{lvl}", torch.empty(0, dtype=torch.float32), persistent=False)
            else:
                self.register_buffer(f"mass_{lvl}", torch.zeros(size, dtype=torch.float32))
                init_val = torch.full((size, packed_dim), 0x77, dtype=torch.uint8) if self.config.is_int4 else torch.zeros(
                    (size, packed_dim), dtype=self.storage_dtype
                )
                self.register_buffer(f"val_sum_{lvl}", init_val)
                if self.config.is_int8 or self.config.is_int4:
                    self.register_buffer(f"val_scale_{lvl}", torch.ones(size, dtype=torch.float32))
                else:
                    self.register_buffer(f"val_scale_{lvl}", torch.empty(0, dtype=torch.float32), persistent=False)

    def is_level_offloaded(self, lvl: int) -> bool:
        return lvl in self._mmap_tables

    def mass_table(self, lvl: int) -> torch.Tensor:
        return getattr(self, f"mass_{lvl}")

    def val_sum_table(self, lvl: int) -> torch.Tensor:
        return getattr(self, f"val_sum_{lvl}")

    def val_scale_table(self, lvl: int) -> torch.Tensor | None:
        return getattr(self, f"val_scale_{lvl}") if (self.config.is_int8 or self.config.is_int4) else None

    def val_sum_fp32(self, lvl: int) -> torch.Tensor:
        if self.is_level_offloaded(lvl):
            raise RuntimeError(f"Level {lvl} (depth {self.depths[lvl]}) is mmap-offloaded; use sparse gather.")
        raw = self.val_sum_table(lvl)
        if self.config.is_int4:
            sc = self.val_scale_table(lvl)
            assert sc is not None
            return dequantize_int4_rows(raw, sc, self.config.value_dim)
        if self.config.is_int8:
            sc = self.val_scale_table(lvl)
            assert sc is not None
            return raw.float() * sc.float().unsqueeze(-1)
        return raw.float()

    def level_scales(self) -> torch.Tensor:
        return 1.0 + 0.5 * torch.tanh(self.level_logits.float())

    def current_state(self) -> LatticeMemoryState:
        return LatticeMemoryState(
            masses=tuple(None if self.is_level_offloaded(i) else self.mass_table(i) for i in range(self.num_levels)),
            val_sums=tuple(None if self.is_level_offloaded(i) else self.val_sum_table(i) for i in range(self.num_levels)),
            val_scales=tuple(None if self.is_level_offloaded(i) else self.val_scale_table(i) for i in range(self.num_levels)),
        )

    def blank_state(self, device: torch.device | None = None, dtype: torch.dtype | None = None) -> LatticeMemoryState:
        dev = device or self.level_logits.device
        dt = dtype or (torch.float32 if (self.config.is_int8 or self.config.is_int4) else self.storage_dtype)
        return LatticeMemoryState(
            masses=tuple(
                None if self.is_level_offloaded(i) else torch.zeros(s, dtype=torch.float32, device=dev)
                for i, s in enumerate(self.table_sizes)
            ),
            val_sums=tuple(
                None if self.is_level_offloaded(i) else torch.zeros((s, self.config.value_dim), dtype=dt, device=dev)
                for i, s in enumerate(self.table_sizes)
            ),
            val_scales=tuple(None for _ in range(self.num_levels)),
        )

    @torch.no_grad()
    def clear(self) -> None:
        for lvl in range(self.num_levels):
            if self.is_level_offloaded(lvl):
                self._mmap_tables[lvl].clear()
                continue
            self.mass_table(lvl).zero_()
            if self.config.is_int4:
                self.val_sum_table(lvl).fill_(0x77)
                sc = self.val_scale_table(lvl)
                assert sc is not None
                sc.fill_(1.0)
            else:
                self.val_sum_table(lvl).zero_()
                if self.config.is_int8:
                    sc = self.val_scale_table(lvl)
                    assert sc is not None
                    sc.fill_(1.0)

    @torch.no_grad()
    def load_memory_state(self, state: LatticeMemoryState) -> None:
        for lvl in range(self.num_levels):
            if self.is_level_offloaded(lvl):
                continue
            src_m = state.masses[lvl]
            src_v = state.val_sums[lvl]
            if src_m is None or src_v is None:
                continue
            self.mass_table(lvl).copy_(src_m.to(dtype=torch.float32))
            src_sc = state.val_scales[lvl] if lvl < len(state.val_scales) else None
            if src_v.dtype == torch.uint8 and src_sc is not None:
                v32 = dequantize_int4_rows(src_v, src_sc, self.config.value_dim)
            elif src_v.dtype == torch.int8 and src_sc is not None:
                v32 = src_v.float() * src_sc.float().unsqueeze(-1)
            else:
                v32 = src_v.float()
            if self.config.is_int4:
                q, sc = quantize_int4_rows(v32)
                self.val_sum_table(lvl).copy_(q)
                sc_dst = self.val_scale_table(lvl)
                assert sc_dst is not None
                sc_dst.copy_(sc)
            elif self.config.is_int8:
                q, sc = _quantize_int8_rows(v32)
                self.val_sum_table(lvl).copy_(q)
                sc_dst = self.val_scale_table(lvl)
                assert sc_dst is not None
                sc_dst.copy_(sc)
            else:
                self.val_sum_table(lvl).copy_(v32.to(dtype=self.storage_dtype))

    def clone_detached(self) -> DifferentiableLatticeMemory:
        copy_mem = DifferentiableLatticeMemory(self.config)
        copy_mem.to(device=self.level_logits.device)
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read one layer -> (level_val [N, m], path_val [N, P, m], mean_occ [N], path_occ [N, P], path_cons [N])."""
        N, P, k = slot_idx.shape
        flat_idx = slot_idx.reshape(-1)

        if self.is_level_offloaded(lvl) or state.masses[lvl] is None or state.val_sums[lvl] is None:
            m_flat, vs_flat = self._mmap_tables[lvl].gather(flat_idx, slot_idx.device)
            mass = m_flat.reshape(N, P, k)
            val_sum = vs_flat.reshape(N, P, k, self.config.value_dim)
        else:
            m_tbl = state.masses[lvl]
            v_tbl = state.val_sums[lvl]
            assert m_tbl is not None and v_tbl is not None
            mass = m_tbl[flat_idx].reshape(N, P, k)
            raw_vs = v_tbl[flat_idx]
            sc_tbl = state.val_scales[lvl] if lvl < len(state.val_scales) else None
            if raw_vs.dtype == torch.uint8 and sc_tbl is not None:
                val_sum = dequantize_int4_rows(raw_vs, sc_tbl[flat_idx], self.config.value_dim).reshape(
                    N, P, k, self.config.value_dim
                )
            elif raw_vs.dtype == torch.int8 and sc_tbl is not None:
                val_sum = (raw_vs.float() * sc_tbl[flat_idx].float().unsqueeze(-1)).reshape(
                    N, P, k, self.config.value_dim
                )
            else:
                val_sum = raw_vs.reshape(N, P, k, self.config.value_dim).float()

        occ = mass / (mass + float(self.config.alpha))
        val_mean = val_sum / mass.clamp(min=1e-6).unsqueeze(-1)
        scale = self.level_scales()[lvl]

        # Per-walk contribution at this depth: (N, P, m)
        path_val = torch.einsum("npk,npkm->npm", bary_w * occ, val_mean) * scale
        level_val = path_val.mean(dim=1)  # (N, m)

        path_occ = (bary_w * occ).sum(dim=-1)  # (N, P)
        mean_occ = path_occ.mean(dim=-1)  # (N,)
        path_consensus = (path_occ.clamp(min=0.0).sqrt().mean(dim=-1)) ** 2
        return level_val, path_val, mean_occ, path_occ, path_consensus

    def read(
        self,
        keys: torch.Tensor,
        *,
        state: LatticeMemoryState | None = None,
        return_details: bool = True,
    ) -> LatticeReadout:
        """Read from the shared curved-walk graded lattice (returning summed + L depth + P walk slots)."""
        if keys.shape[-1] != self.config.key_dim:
            raise ValueError(f"Expected keys.shape[-1] == {self.config.key_dim}, got {keys.shape[-1]}")
        lead_shape = keys.shape[:-1]
        flat_keys = keys.reshape(-1, self.config.key_dim)
        N = flat_keys.shape[0]
        P = self.config.num_paths
        st = self.current_state() if state is None else state

        with _disable_autocast(flat_keys.device):
            walks = self.router(flat_keys)  # (N, P, L, k)
            total_val = torch.zeros((N, self.config.value_dim), dtype=torch.float32, device=flat_keys.device)
            path_val_acc = torch.zeros((N, P, self.config.value_dim), dtype=torch.float32, device=flat_keys.device)
            path_occ_acc = torch.zeros((N, P), dtype=torch.float32, device=flat_keys.device)
            occ_acc = torch.zeros(N, dtype=torch.float32, device=flat_keys.device)
            cons_acc = torch.zeros(N, dtype=torch.float32, device=flat_keys.device)
            lvl_vals: list[torch.Tensor] = []
            lvl_confs: list[torch.Tensor] = []

            for lvl, d in enumerate(self.depths):
                p_lvl = walks[:, :, lvl, :]
                verts, bary_w = kuhn_barycentric_triangulate(p_lvl, d)
                slot_idx = self._level_indices(verts, lvl)
                lv, pv, lo, po, lc = self._read_level_from_state(lvl, slot_idx, bary_w, st)
                total_val = total_val + lv
                path_val_acc = path_val_acc + pv
                path_occ_acc = path_occ_acc + po
                occ_acc = occ_acc + lo
                cons_acc = cons_acc + lc
                if return_details:
                    lvl_vals.append(lv.reshape(*lead_shape, self.config.value_dim))
                    lvl_confs.append(lc.reshape(*lead_shape))

            mean_occ = occ_acc / float(self.num_levels)
            confidence = (cons_acc / float(self.num_levels)).clamp(0.0, 1.0)
            path_confs = (path_occ_acc / float(self.num_levels)).clamp(0.0, 1.0)

        out_dtype = keys.dtype if keys.is_floating_point() else torch.float32
        return LatticeReadout(
            values=total_val.to(out_dtype).reshape(*lead_shape, self.config.value_dim),
            confidence=confidence.reshape(*lead_shape),
            occupancy=mean_occ.reshape(*lead_shape),
            level_values=[lv.to(out_dtype) for lv in lvl_vals],
            path_values=(
                path_val_acc.to(out_dtype).reshape(*lead_shape, P, self.config.value_dim) if return_details else None
            ),
            level_confidences=(torch.stack(lvl_confs, dim=-1) if return_details and lvl_confs else None),
            path_confidences=(path_confs.reshape(*lead_shape, P) if return_details else None),
            router_paths=walks.reshape(*lead_shape, P, self.num_levels, self.config.simplex_dim),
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
        if keys.shape[-1] != self.config.key_dim:
            raise ValueError(f"Expected keys.shape[-1] == {self.config.key_dim}, got {keys.shape[-1]}")
        if values.shape[-1] != self.config.value_dim:
            raise ValueError(f"Expected values.shape[-1] == {self.config.value_dim}, got {values.shape[-1]}")
        flat_k = keys.reshape(-1, self.config.key_dim)
        flat_v = values.reshape(-1, self.config.value_dim)
        if flat_k.shape[0] != flat_v.shape[0]:
            raise ValueError(f"Mismatched key/value batch size: {flat_k.shape[0]} vs {flat_v.shape[0]}")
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
            walks = self.router(flat_k)
            P = self.config.num_paths
            k = self.config.simplex_dim
            residual = flat_v.float()

            new_masses: list[torch.Tensor | None] = []
            new_val_sums: list[torch.Tensor | None] = []
            new_scales: list[torch.Tensor | None] = []

            for lvl, d in enumerate(self.depths):
                p_lvl = walks[:, :, lvl, :]
                verts, bary_w = kuhn_barycentric_triangulate(p_lvl, d)
                slot_idx = self._level_indices(verts, lvl)
                size = self.table_sizes[lvl]
                decay = float(self.config.level_decays[lvl]) if apply_decay else 1.0

                touch_w = bary_w * w_sample[:, None, None]
                flat_idx = slot_idx.reshape(-1)
                flat_tw = touch_w.reshape(-1)
                r_exp = residual[:, None, None, :].expand(N, P, k, self.config.value_dim).reshape(-1, self.config.value_dim)

                if self.is_level_offloaded(lvl):
                    # Sparse mmap update touching ONLY the active unique rows!
                    m_flat, vs_flat = self._mmap_tables[lvl].scatter_update(
                        flat_idx, flat_tw, flat_tw.unsqueeze(-1) * r_exp, decay=decay
                    )
                    new_masses.append(None)
                    new_val_sums.append(None)
                    new_scales.append(None)
                    mass_u = m_flat.reshape(N, P, k)
                    val_u = vs_flat.reshape(N, P, k, self.config.value_dim)
                    occ_u = mass_u / (mass_u + float(self.config.alpha))
                    val_mean = val_u / mass_u.clamp(min=1e-6).unsqueeze(-1)
                    pred_l = torch.einsum("npk,npkm->nm", (bary_w * occ_u) / float(P), val_mean) * self.level_scales()[lvl]
                    residual = residual - pred_l
                    continue

                base_m = base.masses[lvl]
                base_v = base.val_sums[lvl]
                assert base_m is not None and base_v is not None
                m_old = base_m.float() * decay
                base_sc = base.val_scales[lvl] if lvl < len(base.val_scales) else None
                if base_v.dtype == torch.uint8 and base_sc is not None:
                    vs_old = dequantize_int4_rows(base_v, base_sc, self.config.value_dim) * decay
                elif base_v.dtype == torch.int8 and base_sc is not None:
                    vs_old = base_v.float() * base_sc.float().unsqueeze(-1) * decay
                else:
                    vs_old = base_v.float() * decay

                dm = torch.zeros(size, dtype=torch.float32, device=flat_k.device).scatter_add(0, flat_idx, flat_tw)
                dvs = torch.zeros((size, self.config.value_dim), dtype=torch.float32, device=flat_k.device).scatter_add(
                    0, flat_idx.unsqueeze(-1).expand(-1, self.config.value_dim), flat_tw.unsqueeze(-1) * r_exp
                )

                m_new = m_old + dm
                vs_new = vs_old + dvs

                if not differentiable and self.config.is_int4:
                    q, sc = quantize_int4_rows(vs_new)
                    new_masses.append(m_new)
                    new_val_sums.append(q)
                    new_scales.append(sc)
                elif not differentiable and self.config.is_int8:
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
                pred_l, _, _, _, _ = self._read_level_from_state(lvl, slot_idx, bary_w, lvl_state)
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
                if self.is_level_offloaded(lvl):
                    tbl = self._mmap_tables[lvl]
                    tbl.mass[:] *= float(dec)
                    if tbl.scale is not None:
                        tbl.scale[:] *= float(dec)
                    else:
                        tbl.val[:] *= float(dec)
                    continue
                self.mass_table(lvl).mul_(float(dec))
                if self.config.is_int8 or self.config.is_int4:
                    sc = self.val_scale_table(lvl)
                    assert sc is not None
                    sc.mul_(float(dec))
                else:
                    self.val_sum_table(lvl).mul_(float(dec))

    def active_slot_counts(self, eps: float = 1e-6) -> dict[int, int]:
        out: dict[int, int] = {}
        for i, d in enumerate(self.depths):
            if self.is_level_offloaded(i):
                out[d] = self._mmap_tables[i].active_count(eps=eps)
            else:
                out[d] = int((self.mass_table(i) > eps).sum().item())
        return out

    def load_factors(self, eps: float = 1e-6) -> dict[int, float]:
        counts = self.active_slot_counts(eps=eps)
        return {d: float(counts[d]) / max(self.table_sizes[i], 1) for i, d in enumerate(self.depths)}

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
            "offloaded_depths": [d for i, d in enumerate(self.depths) if self.is_level_offloaded(i)],
            "dtype": self.config.dtype,
            "active_slots_by_depth": counts,
            "load_factors_by_depth": loads,
            "total_slots": total_slots,
            "active_slots": active_slots,
            "deep_table_load_factor": loads[self.depths[-1]],
            "total_value_params": total_slots * self.config.value_dim,
            "active_value_params": active_slots * self.config.value_dim,
        }

    def retrieve_bank(
        self,
        query_keys: torch.Tensor,
        *,
        ngram_order: int = 1,
        mode: str = "rich",  # "rich" (K = L + P scale & walk slots) | "levels" (K = L) | "sum" (K = 1)
        state: LatticeMemoryState | None = None,
    ) -> RetrievedBank:
        """Return a ``RetrievedBank`` for downstream cross-attention (default: rich ``K = L + P`` neighborhood!)."""
        out = self.read(query_keys, state=state, return_details=(mode != "sum"))
        k_norm = F.normalize(query_keys.float(), dim=-1, eps=1e-6).to(query_keys.dtype)

        if mode == "rich":
            payloads, scores = out.rich_slots()  # (..., L + P, m), (..., L + P)
            depths_vec = torch.tensor(
                [*self.depths, *([self.depths[-1]] * self.config.num_paths)],
                dtype=torch.float32,
                device=query_keys.device,
            )
        elif mode == "levels" and out.level_values:
            payloads = torch.stack(out.level_values, dim=-2)
            scores = out.level_confidences if out.level_confidences is not None else out.confidence.unsqueeze(-1).expand(
                *out.confidence.shape, len(out.level_values)
            )
            depths_vec = torch.tensor(list(self.depths), dtype=torch.float32, device=query_keys.device)
        else:
            payloads = out.values.unsqueeze(-2)
            scores = out.confidence.unsqueeze(-1)
            depths_vec = torch.tensor([float(self.depths[-1])], dtype=torch.float32, device=query_keys.device)

        K = payloads.shape[-2]
        keys_r = k_norm.unsqueeze(-2).expand(*k_norm.shape[:-1], K, k_norm.shape[-1])
        valid = scores > 0.0
        slot_depths = depths_vec.view(*([1] * (scores.ndim - 1)), K).expand_as(scores)

        if query_keys.ndim == 2:
            keys_r = keys_r.unsqueeze(0)
            scores = scores.unsqueeze(0)
            payloads = payloads.unsqueeze(0)
            valid = valid.unsqueeze(0)
            slot_depths = slot_depths.unsqueeze(0)

        return RetrievedBank(
            keys_r=keys_r,
            scores=scores,
            shared_payloads=payloads,
            valid_mask=valid,
            ngram_order=ngram_order,
            slot_depths=slot_depths,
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
        lvl_vals = list(out.level_values)
        path_vals = out.path_values
        for ov, w in zip(self.overlays, self.overlay_weights):
            ov_out = ov.read(keys, **kwargs)
            total_val = total_val + float(w) * ov_out.values
            max_conf = torch.maximum(max_conf, ov_out.confidence)
            max_occ = torch.maximum(max_occ, ov_out.occupancy)
            if lvl_vals and len(ov_out.level_values) == len(lvl_vals):
                lvl_vals = [a + float(w) * b for a, b in zip(lvl_vals, ov_out.level_values)]
            if path_vals is not None and ov_out.path_values is not None:
                path_vals = path_vals + float(w) * ov_out.path_values
        return LatticeReadout(
            values=total_val,
            confidence=max_conf,
            occupancy=max_occ,
            level_values=lvl_vals,
            path_values=path_vals,
            level_confidences=out.level_confidences,
            path_confidences=out.path_confidences,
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
