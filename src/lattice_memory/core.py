"""Pure-PyTorch Shared-Parameter State-Carrying Neural Lattice Memory (v4.5).

Engineered end-to-end for externalizing 1B -> 100B+ parameters into sparse differentiable memory:
- ONE shared k-dimensional graded lattice DAG L = N_0^k (d(x) = sum_i x_i), default k=16,
  walking EVERY consecutive +1 layer d = 2, 3, 4, 5, 6, 7, 8 (735,454 exact nodes = 1.51B params
  at m=2048, 4.52B across 3 n-gram orders), extensible seamlessly to d = 9, 10, 11 (13.04M nodes
  = 53B-107B params at m=4096..8192!).
- Closed-Loop State-Carrying Neural Walker (``SharedSimplexRouter`` + ``LatticeValueWalker``):
  * Separate per-walk ``scratchpad`` (upper-heavy framing/navigation state) and ``target`` (lower-heavy
    content state) with level-specialized gates and adaptive depth gating.
  * Content-dependent closed-loop routing: each layer l >= 1 modulates its sparse +1 simplex step
    on BOTH cumulative walk position ``u_{l-1}/d_{l-1}`` and bounded scratchpad feedback from what
    was actually read at layers 0..l-1.
  * Query-conditioned node extraction (FiLM modulation) turning each node into a query-conditioned
    micro-expert, plus bias-free occupancy-gated SwiGLU residual FFNs preserving exact 0.0 blank
    abstention.
  * Cross-path P x P occupancy-gated mixing + occupancy-weighted path pooling so parallel walks
    collaborate mid-walk and populated hits are never diluted by empty sibling walks.
  * Optional eval-only early-exit halt threshold to skip deep mmap/INT4 reads once saturated.
- Multi-Query Specialized Retrieval (``MultiQueryLatticeProjector``, e.g. Q=4) + Rich ``K = L + P``
  neighborhood slots for all 4 downstream injection channels (LoRAs, KV edits, direct KV prefixes,
  and full-lattice control vectors).
- Zero-weight Kuhn vertex filtering (``bary_w > 1e-6``) before offloaded ``mmap`` gather/scatter,
  2-Pass Streaming Corpus Build (``write_two_pass``), and ``SparseNodeRMSUpdater`` (52 MB optimizer
  state for 13M nodes / 100B params!).
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass, field
import math
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterable, Sequence
import weakref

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
    "SparseLatticeOverlay",
    "LatticeMemoryState",
    "SharedSimplexRouter",
    "LatticeValueWalker",
    "MultiQueryLatticeProjector",
    "SparseNodeRMSUpdater",
    "DifferentiableLatticeMemory",
    "MultiOrderLatticeBank",
    "LayeredLatticeBank",
    "build_binomial_table",
    "level_cardinality",
    "combinatorial_rank",
    "combinatorial_unrank",
    "kuhn_barycentric_triangulate",
    "kuhn_rank_and_weights_level",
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
    """Bijective algebraic rank of integer simplex coordinates x in N_0^k with sum(x) = d (1D flat lookup)."""
    k = coords.shape[-1]
    if k <= 1 or d == 0:
        return torch.zeros(coords.shape[:-1], dtype=torch.int64, device=coords.device)
    table = _BINOM_CPU.to(coords.device) if binom_table is None else binom_table
    stride = table.shape[1]
    j_idx = torch.arange(k - 1, dtype=torch.int64, device=coords.device)
    bars = torch.cumsum(coords[..., :-1].to(torch.int64), dim=-1) + j_idx
    flat_pos = (bars * stride + (j_idx + 1)).reshape(-1)
    return table.reshape(-1).index_select(0, flat_pos).reshape(*bars.shape).sum(dim=-1)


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

    j_arange = torch.arange(k - 1, dtype=torch.int64, device=ranks.device)
    s = bars - j_arange
    coords = torch.empty((flat.shape[0], k), dtype=torch.int64, device=ranks.device)
    coords[:, 0] = s[:, 0]
    if k > 2:
        coords[:, 1 : k - 1] = s[:, 1:] - s[:, :-1]
    coords[:, k - 1] = int(d) - s[:, -1]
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


def kuhn_rank_and_weights_level(
    p_lvl: torch.Tensor,
    depth: int,
    binom: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused single-level Kuhn triangulation + Pascal-identity combinatorial rank in O(lead * k).

    Accepts any leading shape ``(*lead, k)`` and returns ``(slot_idx [*lead, k], bary_w [*lead, k])``
    without materializing ``(*lead, k, k-1)`` intermediate vertex coordinates (100% static-shape XLA safe).
    """
    lead_shape = p_lvl.shape[:-1]
    k_dim = p_lvl.shape[-1]
    dev = p_lvl.device
    with _disable_autocast(dev):
        if k_dim <= 1:
            return (
                torch.zeros((*lead_shape, 1), dtype=torch.int64, device=dev),
                torch.ones((*lead_shape, 1), dtype=torch.float32, device=dev),
            )
        p_sum = p_lvl.float().sum(dim=-1, keepdim=True).clamp(min=1e-7)
        u = (p_lvl.float() / p_sum) * float(depth)
        y = torch.cumsum(u[..., :-1], dim=-1).clamp(0.0, float(depth))
        y_floor = torch.floor(y).to(torch.int64)
        y_frac = (y - y_floor.float()).clamp(0.0, 1.0)
        ord_rev = torch.argsort(torch.flip(y_frac, dims=[-1]), dim=-1, descending=True, stable=True)
        ord_y = (k_dim - 2) - ord_rev
        g = torch.gather(y_frac, -1, ord_y)
        ones_g = torch.ones_like(g[..., :1])
        zeros_g = torch.zeros_like(g[..., :1])
        g_pad = torch.cat([ones_g, g, zeros_g], dim=-1)
        bary_w = (g_pad[..., :-1] - g_pad[..., 1:]).clamp(min=0.0)

        stride = binom.shape[1]
        binom_flat = binom.to(device=dev).reshape(-1)
        j_idx = torch.arange(k_dim - 1, dtype=torch.int64, device=dev)
        b0 = y_floor + j_idx
        r0 = (
            binom_flat.index_select(0, (b0 * stride + (j_idx + 1)).reshape(-1))
            .reshape(*lead_shape, k_dim - 1)
            .sum(dim=-1, keepdim=True)
        )
        can_inc = (y_floor < int(depth)).to(torch.int64)
        inc_vals = (
            binom_flat.index_select(0, (b0 * stride + j_idx).reshape(-1))
            .reshape(*lead_shape, k_dim - 1)
            * can_inc
        )
        deltas = torch.gather(inc_vals, dim=-1, index=ord_y)
        slot_idx = torch.cat([r0, r0 + torch.cumsum(deltas, dim=-1)], dim=-1)
        return slot_idx, bary_w


def _quantize_int8_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x32 = x.float()
    raw_max = x32.abs().amax(dim=-1)
    scale = torch.where(raw_max > 0.0, raw_max.clamp(min=1e-8) / 127.0, torch.ones_like(raw_max)).to(torch.float32)
    q = torch.round(x32 / scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale


def quantize_int4_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row 4-bit quantization packed two values per uint8 byte ([-7, +7] -> [0, 14])."""
    x32 = x.float()
    orig_dim = x32.shape[-1]
    if orig_dim % 2 != 0:
        x32 = F.pad(x32, (0, 1))
    raw_max = x32.abs().amax(dim=-1)
    scale = torch.where(raw_max > 0.0, raw_max.clamp(min=1e-8) / 7.0, torch.ones_like(raw_max)).to(torch.float32)
    q = torch.round(x32 / scale.unsqueeze(-1)).clamp(-7.0, 7.0).to(torch.int16) + 7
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

    Supports zero-weight Kuhn vertex filtering (3x-5x less RAM/NVMe bandwidth) and sparse
    per-node gradient updates via ``SparseNodeRMSUpdater``.
    """

    def __init__(self, path_dir: Path, depth: int, num_slots: int, value_dim: int, dtype: str) -> None:
        self.depth = int(depth)
        self.num_slots = int(num_slots)
        self.value_dim = int(value_dim)
        self.dtype_name = dtype.lower()
        self.last_nonzero_vertex_frac: float = 1.0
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
                self.val[:] = 0x77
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

    def _read_unique(self, uniq: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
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
        return m_u, v_u

    def _write_unique(
        self, uniq: np.ndarray, new_m: torch.Tensor, new_v: torch.Tensor, *, return_dequant: bool = False
    ) -> torch.Tensor | None:
        self.mass[uniq] = new_m.detach().cpu().numpy()
        if self.dtype_name == "int4":
            q, sc = quantize_int4_rows(new_v)
            self.val[uniq] = q.detach().cpu().numpy()
            self.scale[uniq] = sc.detach().cpu().numpy()
            return dequantize_int4_rows(q, sc, self.value_dim) if return_dequant else None
        if self.dtype_name == "int8":
            q, sc = _quantize_int8_rows(new_v)
            self.val[uniq] = q.detach().cpu().numpy()
            self.scale[uniq] = sc.detach().cpu().numpy()
            return (q.float() * sc.unsqueeze(-1)) if return_dequant else None
        np_dt = np.float16 if self.dtype_name in ("float16", "fp16") else np.float32
        arr = new_v.detach().cpu().numpy().astype(np_dt)
        self.val[uniq] = arr
        if return_dequant:
            return torch.from_numpy(arr).to(device=new_v.device, dtype=torch.float32)
        return None

    def clear_unique(self, uniq: np.ndarray) -> None:
        if len(uniq) == 0:
            return
        self.mass[uniq] = 0.0
        if self.dtype_name == "int4":
            self.val[uniq] = 0x77
            self.scale[uniq] = 1.0
        elif self.dtype_name == "int8":
            self.val[uniq] = 0
            self.scale[uniq] = 1.0
        else:
            self.val[uniq] = 0.0

    def active_indices(self, eps: float = 0.0) -> np.ndarray:
        return np.flatnonzero(self.mass > eps).astype(np.int64)

    def apply_decay(self, decay: float) -> None:
        dec = float(decay)
        if dec < 0.0:
            raise ValueError(f"Decay factor must be non-negative, got {dec}")
        if dec == 1.0:
            return
        self.mass[:] *= np.float32(dec)
        if self.scale is not None:
            self.scale[:] *= np.float32(dec)
        elif self.val.dtype == np.float16:
            self.val[:] = (self.val.astype(np.float32) * np.float32(dec)).astype(np.float16)
        else:
            self.val[:] *= np.float32(dec)

    def gather(
        self, flat_idx: torch.Tensor, device: torch.device, *, weights: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather ONLY non-zero-weight unique rows from mmap -> (mass [M] fp32, val_sum [M, m] fp32)."""
        M = flat_idx.shape[0]
        if weights is not None:
            nz_mask = weights.detach() > 1e-12
            nz_pos = torch.nonzero(nz_mask, as_tuple=False).squeeze(-1)
            self.last_nonzero_vertex_frac = float(nz_pos.numel()) / max(M, 1)
            if nz_pos.numel() == 0:
                return (
                    torch.zeros(M, dtype=torch.float32, device=device),
                    torch.zeros((M, self.value_dim), dtype=torch.float32, device=device),
                )
            idx_np = flat_idx[nz_pos].detach().cpu().numpy()
            uniq, inv = np.unique(idx_np, return_inverse=True)
            m_u, v_u = self._read_unique(uniq, device)
            inv_t = torch.from_numpy(inv).to(device=device, dtype=torch.long)
            out_m = torch.zeros(M, dtype=torch.float32, device=device)
            out_v = torch.zeros((M, self.value_dim), dtype=torch.float32, device=device)
            out_m.index_copy_(0, nz_pos, m_u[inv_t])
            out_v.index_copy_(0, nz_pos, v_u[inv_t])
            return out_m, out_v

        self.last_nonzero_vertex_frac = 1.0
        idx_np = flat_idx.detach().cpu().numpy()
        uniq, inv = np.unique(idx_np, return_inverse=True)
        m_u, v_u = self._read_unique(uniq, device)
        inv_t = torch.from_numpy(inv).to(device=device, dtype=torch.long)
        return m_u[inv_t], v_u[inv_t]

    def scatter_update(
        self, flat_idx: torch.Tensor, dm: torch.Tensor, dvs: torch.Tensor, *, decay: float = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update ONLY non-zero-weight touched unique rows on mmap (3x-5x less I/O!)."""
        M = flat_idx.shape[0]
        dev = dm.device
        if decay < 1.0:
            self.apply_decay(decay)
        nz_pos = torch.nonzero(dm.detach() > 1e-12, as_tuple=False).squeeze(-1)
        self.last_nonzero_vertex_frac = float(nz_pos.numel()) / max(M, 1)
        if nz_pos.numel() == 0:
            return (
                torch.zeros(M, dtype=torch.float32, device=dev),
                torch.zeros((M, self.value_dim), dtype=torch.float32, device=dev),
            )

        idx_np = flat_idx[nz_pos].detach().cpu().numpy()
        uniq, inv = np.unique(idx_np, return_inverse=True)
        inv_t = torch.from_numpy(inv).to(device=dev, dtype=torch.long)
        u_len = len(uniq)
        agg_dm = torch.zeros(u_len, dtype=torch.float32, device=dev).scatter_add(0, inv_t, dm[nz_pos])
        agg_dv = torch.zeros((u_len, self.value_dim), dtype=torch.float32, device=dev).scatter_add(
            0, inv_t.unsqueeze(-1).expand(-1, self.value_dim), dvs[nz_pos]
        )
        old_m, old_v = self._read_unique(uniq, dev)
        new_m = old_m + agg_dm
        new_v = old_v + agg_dv
        v_eff = self._write_unique(uniq, new_m, new_v, return_dequant=True)
        assert v_eff is not None

        out_m = torch.zeros(M, dtype=torch.float32, device=dev)
        out_v = torch.zeros((M, self.value_dim), dtype=torch.float32, device=dev)
        out_m.index_copy_(0, nz_pos, new_m[inv_t])
        out_v.index_copy_(0, nz_pos, v_eff[inv_t])
        return out_m, out_v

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

    def close(self) -> None:
        for arr in (self.mass, self.val, self.scale):
            if arr is not None:
                mm = getattr(arr, "_mmap", None)
                if mm is not None:
                    try:
                        arr.flush()
                    except Exception:
                        pass
                    try:
                        mm.close()
                    except Exception:
                        pass


class SparseNodeRMSUpdater:
    """Per-node scalar RMSProp/Adafactor updater for 10B-100B+ lattice parameter tables.

    Stores ONLY 1 float32 scalar per lattice node (4 bytes/node -> 52 MB for 13M nodes / 100B params,
    vs 800 GB for dense Adam!) and updates strictly the unique touched rows on any dense, quantized
    (``int8``/``int4``), or disk-backed ``mmap`` level.

    With ``capture_anchor=True``, lazily caches ONLY the pre-session ``(mass, val_sum)`` of rows
    actually modified so Seesaw Phase 1 gets L2 anchoring AND O(U) exact rollback on rejection with
    ZERO full-table copies.
    """

    def __init__(
        self,
        mem: DifferentiableLatticeMemory,
        *,
        lr: float = 1e-2,
        beta: float = 0.99,
        eps: float = 1e-6,
        weight_decay: float = 0.0,
        anchor_weight: float = 0.0,
        grad_clip: float = 1.0,
        capture_anchor: bool = False,
    ) -> None:
        self.mem = mem
        self.lr = float(lr)
        self.beta = float(beta)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.anchor_weight = float(anchor_weight)
        self.grad_clip = float(grad_clip)
        self.capture_anchor = bool(capture_anchor or anchor_weight > 0.0)
        # 1 float32 scalar per node across all levels (52 MB at 13M nodes!)
        self.node_v_sq: list[np.ndarray] = [np.zeros(size, dtype=np.float32) for size in mem.table_sizes]
        self._anchor_mass: list[dict[int, float]] = [{} for _ in range(mem.num_levels)]
        self._anchor_val: list[dict[int, np.ndarray]] = [{} for _ in range(mem.num_levels)]
        self._touched_rows: list[set[int]] = [set() for _ in range(mem.num_levels)]

    @property
    def state_bytes(self) -> int:
        return sum(int(arr.nbytes) for arr in self.node_v_sq)

    @property
    def touched_node_count(self) -> int:
        return sum(len(s) for s in self._touched_rows)

    def _read_rows_fp32(self, lvl: int, uniq_np: np.ndarray, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return self.mem.read_rows_fp32(lvl, uniq_np, device=dev)

    def _write_rows_fp32(self, lvl: int, uniq_np: np.ndarray, new_m: torch.Tensor, new_v: torch.Tensor) -> None:
        self.mem.write_rows_fp32(lvl, uniq_np, new_m, new_v)

    @torch.no_grad()
    def restore_anchor(self) -> int:
        """Restore every modified row back to its exact pre-session ``(mass, val_sum)`` in O(U) time."""
        restored = 0
        dev = self.mem.level_logits.device
        for lvl in range(self.mem.num_levels):
            anc_v = self._anchor_val[lvl]
            anc_m = self._anchor_mass[lvl]
            if not anc_v:
                continue
            rows = sorted(anc_v.keys())
            uniq_np = np.asarray(rows, dtype=np.int64)
            m_t = torch.tensor([anc_m[r] for r in rows], dtype=torch.float32, device=dev)
            v_t = torch.from_numpy(np.stack([anc_v[r] for r in rows], axis=0)).to(device=dev, dtype=torch.float32)
            self._write_rows_fp32(lvl, uniq_np, m_t, v_t)
            restored += len(rows)
        return restored

    @torch.no_grad()
    def step_level(
        self,
        lvl: int,
        flat_idx: torch.Tensor,
        grad_val_sum: torch.Tensor,
        *,
        lr_scale: float = 1.0,
        skip_zero_grad: bool = True,
        preserve_blank_rows: bool = False,
    ) -> int:
        """Apply sparse row-wise RMS gradient update on ``lvl`` strictly for touched unique rows."""
        if flat_idx.numel() == 0:
            return 0
        dev = grad_val_sum.device
        v_dim = self.mem.config.level_value_dim(lvl)
        idx_np = flat_idx.reshape(-1).detach().cpu().numpy()
        grad_flat = grad_val_sum.reshape(-1, v_dim).float()
        uniq, inv = np.unique(idx_np, return_inverse=True)
        u_len = len(uniq)
        inv_t = torch.from_numpy(inv).to(device=dev, dtype=torch.long)
        agg_g = torch.zeros((u_len, v_dim), dtype=torch.float32, device=dev).scatter_add(
            0, inv_t.unsqueeze(-1).expand(-1, v_dim), grad_flat
        )
        if not bool(torch.isfinite(agg_g).all().item()):
            return 0
        if skip_zero_grad:
            nz_mask = (agg_g * agg_g).sum(dim=-1) > 1e-24
            if not bool(nz_mask.any().item()):
                return 0
            if not bool(nz_mask.all().item()):
                nz_np = nz_mask.detach().cpu().numpy()
                uniq = uniq[nz_np]
                agg_g = agg_g[nz_mask]

        old_m, old_v = self._read_rows_fp32(lvl, uniq, dev)
        if preserve_blank_rows:
            pop = old_m > 1e-6
            if not bool(pop.any().item()):
                return 0
            if not bool(pop.all().item()):
                pop_np = pop.detach().cpu().numpy()
                uniq = uniq[pop_np]
                agg_g = agg_g[pop]
                old_m = old_m[pop]
                old_v = old_v[pop]

        anc_t: torch.Tensor | None = None
        if self.capture_anchor:
            anc_m = self._anchor_mass[lvl]
            anc_v = self._anchor_val[lvl]
            old_m_cpu = old_m.detach().cpu().numpy()
            old_v_cpu = old_v.detach().cpu().numpy()
            for i_r, r_id in enumerate(uniq.tolist()):
                if r_id not in anc_v:
                    anc_m[r_id] = float(old_m_cpu[i_r])
                    anc_v[r_id] = old_v_cpu[i_r].copy()
            if self.anchor_weight > 0.0:
                anc_stack = np.stack([anc_v[r_id] for r_id in uniq.tolist()], axis=0)
                anc_t = torch.from_numpy(anc_stack).to(device=dev, dtype=torch.float32)

        if self.grad_clip > 0.0:
            gnorm = float(agg_g.norm().item())
            if not math.isfinite(gnorm):
                return 0
            if gnorm > self.grad_clip:
                agg_g = agg_g * (self.grad_clip / (gnorm + 1e-12))

        # Per-node mean squared gradient (1 scalar per touched node!)
        row_msq = (agg_g * agg_g).mean(dim=-1).detach().cpu().numpy()
        v_sq = self.node_v_sq[lvl]
        first_touch = v_sq[uniq] == 0.0
        v_sq[uniq] = np.where(first_touch, row_msq, self.beta * v_sq[uniq] + (1.0 - self.beta) * row_msq)
        denom = torch.from_numpy(np.sqrt(v_sq[uniq]) + self.eps).to(device=dev, dtype=torch.float32).unsqueeze(-1)
        eff_lr = self.lr * float(lr_scale)
        # Scale val_sum step by node mass so val_mean = val_sum / mass updates uniformly across coarse & fine levels!
        new_m = old_m if preserve_blank_rows else old_m.clamp(min=1.0)
        mass_scale = new_m.clamp(min=1e-6).unsqueeze(-1)
        step_delta = eff_lr * mass_scale * (agg_g / denom)

        if self.weight_decay > 0.0:
            old_v = old_v * max(0.0, 1.0 - eff_lr * self.weight_decay)
        if anc_t is not None and self.anchor_weight > 0.0:
            # Decoupled mass-invariant L2 anchor pull back toward pre-cycle M_0!
            old_v = old_v - min(0.5, eff_lr * self.anchor_weight) * (old_v - anc_t)
        new_v = old_v - step_delta
        self._write_rows_fp32(lvl, uniq, new_m, new_v)
        self._touched_rows[lvl].update(uniq.tolist())
        return int(len(uniq))

    @torch.no_grad()
    def step_leaves(
        self,
        leaves: Sequence[tuple[int, torch.Tensor, torch.Tensor]],
        *,
        lr_scale: float = 1.0,
        preserve_blank_rows: bool = True,
    ) -> int:
        """Consume ``(lvl, uniq_idx, v_leaf)`` tuples collected by ``read(..., sparse_leaves=...)``."""
        by_lvl_idx: dict[int, list[torch.Tensor]] = {}
        by_lvl_grad: dict[int, list[torch.Tensor]] = {}
        for lvl, idx, leaf in leaves:
            if leaf.grad is None or idx.numel() == 0:
                continue
            by_lvl_idx.setdefault(int(lvl), []).append(idx)
            by_lvl_grad.setdefault(int(lvl), []).append(leaf.grad)
        total = 0
        for lvl, idxs in by_lvl_idx.items():
            cat_idx = torch.cat(idxs, dim=0)
            cat_g = torch.cat(by_lvl_grad[lvl], dim=0)
            total += self.step_level(
                lvl,
                cat_idx,
                cat_g,
                lr_scale=lr_scale,
                skip_zero_grad=True,
                preserve_blank_rows=preserve_blank_rows,
            )
        return total


@dataclass
class LatticeConfig:
    """Configuration for the Shared-Parameter State-Carrying Neural Lattice Memory (v4.5)."""

    key_dim: int = 128
    value_dim: int = 1024
    simplex_dim: int = 16  # k=16 semantic components -> 7 consecutive +1 DAG layers d=2..8 (735,454 nodes)
    num_paths: int = 8  # P superposed curved walks sharing ONE lattice (scale to 16-32 for denser visitation!)
    dyadic_depths: tuple[int, ...] = DEFAULT_CONSECUTIVE_DEPTHS  # consecutive d=2..8 (extensible to d=9..11!)
    alpha: float = 0.05  # occupancy prior: occ = mass / (mass + alpha); exact 0 on blank slots
    level_decays: tuple[float, ...] | None = None
    router_hidden_dim: int = 512  # scale to 1024-2048 for 10B-100B+ memories
    router_num_layers: int = 2  # pre-norm residual blocks in curved-walk router
    scratchpad_dim: int = 0  # working scratchpad width per walk (0 = auto min(value_dim, max(64, value_dim // 2)))
    walker_ffn_mult: float = 2.0  # SwiGLU hidden expansion ratio inside scratchpad & target FFNs
    nav_logit_bound: float = 3.0  # bounded residual content-dependent step modulation at l >= 1
    num_node_facets: int = 4  # query+scratchpad-routed low-rank micro-expert facets per node (0/1 disables)
    level_value_dims: tuple[int, ...] | None = None  # optional per-tier stored node widths (None -> uniform value_dim)
    freeze_nav_levels: int = 0  # lock coarsest N already-populated nav levels during incremental online writes
    early_exit_threshold: float = 0.0  # optional eval-only ACT halt threshold in (0, 1] to skip deep mmap reads
    router_temp: float = 0.5
    step_top_k: int = 2  # sparse fuzzy +1 step over top-k components per layer (2-3)
    dtype: str = "bfloat16"  # "float32" | "bfloat16" | "float16" | "int8" | "int4"
    offload_min_depth: int | None = None  # depths >= offload_min_depth live on mmap_dir (10B-100B+ params!)
    mmap_dir: str | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        self.key_dim = int(self.key_dim)
        self.value_dim = int(self.value_dim)
        self.simplex_dim = int(self.simplex_dim)
        self.num_paths = int(self.num_paths)
        self.router_hidden_dim = int(self.router_hidden_dim)
        self.router_num_layers = max(1, int(self.router_num_layers))
        self.scratchpad_dim = max(0, int(self.scratchpad_dim))
        self.walker_ffn_mult = max(0.5, float(self.walker_ffn_mult))
        self.nav_logit_bound = max(0.0, float(self.nav_logit_bound))
        self.num_node_facets = max(1, int(self.num_node_facets))
        self.freeze_nav_levels = max(0, int(self.freeze_nav_levels))
        self.early_exit_threshold = max(0.0, min(1.0, float(self.early_exit_threshold)))
        self.dyadic_depths = tuple(sorted(set(int(d) for d in self.dyadic_depths)))
        if not self.dyadic_depths or self.dyadic_depths[0] <= 0:
            raise ValueError(f"dyadic_depths must be positive integers, got {self.dyadic_depths}")
        if self.offload_min_depth is not None:
            self.offload_min_depth = int(self.offload_min_depth)
        n_lvl = len(self.dyadic_depths)
        if self.level_value_dims is not None:
            self.level_value_dims = tuple(int(v) for v in self.level_value_dims)
            if len(self.level_value_dims) != n_lvl:
                raise ValueError(
                    f"level_value_dims length ({len(self.level_value_dims)}) must match dyadic_depths ({n_lvl})"
                )
            if any(v <= 0 for v in self.level_value_dims):
                raise ValueError(f"level_value_dims must be positive integers, got {self.level_value_dims}")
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
    def resolved_scratchpad_dim(self) -> int:
        if self.scratchpad_dim > 0:
            return self.scratchpad_dim
        return min(self.value_dim, max(64, self.value_dim // 2))

    @property
    def resolved_level_value_dims(self) -> tuple[int, ...]:
        if self.level_value_dims is not None:
            return self.level_value_dims
        return tuple(self.value_dim for _ in self.dyadic_depths)

    @property
    def has_variable_level_dims(self) -> bool:
        return any(d != self.value_dim for d in self.resolved_level_value_dims)

    def level_value_dim(self, lvl: int) -> int:
        return self.resolved_level_value_dims[lvl]

    def packed_level_value_dim(self, lvl: int) -> int:
        d = self.level_value_dim(lvl)
        return (d + 1) // 2 if self.is_int4 else d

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
        return sum(
            self.level_table_size(d) * self.level_value_dim(lvl)
            for lvl, d in enumerate(self.dyadic_depths)
        )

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
            "router_num_layers": self.router_num_layers,
            "scratchpad_dim": self.scratchpad_dim,
            "walker_ffn_mult": self.walker_ffn_mult,
            "nav_logit_bound": self.nav_logit_bound,
            "num_node_facets": self.num_node_facets,
            "level_value_dims": None if self.level_value_dims is None else list(self.level_value_dims),
            "freeze_nav_levels": self.freeze_nav_levels,
            "early_exit_threshold": self.early_exit_threshold,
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
        if "level_value_dims" in d and d["level_value_dims"] is not None:
            d["level_value_dims"] = tuple(int(x) for x in d["level_value_dims"])
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid})


class _RouterResBlock(nn.Module):
    """Pre-norm residual SiLU block for high-capacity 256D-512D curved-walk routers."""

    def __init__(self, hidden: int, gen: torch.Generator) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.up = nn.Linear(hidden, hidden)
        self.down = nn.Linear(hidden, hidden)
        with torch.no_grad():
            self.up.weight.copy_(torch.randn(hidden, hidden, generator=gen) / math.sqrt(hidden))
            self.up.bias.zero_()
            self.down.weight.copy_(torch.randn(hidden, hidden, generator=gen) * (0.25 / math.sqrt(hidden)))
            self.down.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_n = self.norm.weight.float() if self.norm.weight is not None else None
        b_n = self.norm.bias.float() if self.norm.bias is not None else None
        h = F.layer_norm(x.float(), self.norm.normalized_shape, w_n, b_n, self.norm.eps)
        b_u = self.up.bias.float() if self.up.bias is not None else None
        b_d = self.down.bias.float() if self.down.bias is not None else None
        h = F.silu(F.linear(h, self.up.weight.float(), b_u))
        return x.float() + F.linear(h, self.down.weight.float(), b_d)


class SharedSimplexRouter(nn.Module):
    """Closed-loop state-conditioned residual curved-walk router (v4.5).

    Maps a key ``k`` to ``P`` curved walks across all ``L`` consecutive lattice layers. Each layer
    ``l >= 1`` modulates its sparse +1 simplex step logits on:
      1. The encoded key representation ``h`` (pre-norm residual MLP backbone),
      2. Cumulative walk position ``p_{l-1} = u_{l-1} / d_{l-1}``, and
      3. Content-dependent scratchpad state ``s_{l-1}`` read from layers ``0..l-1`` (bounded via
         ``nav_logit_bound * tanh(...)``, bias-free zero-B initialized so empty/step-0 walks match
         exact open-loop paths while training learns dynamic content-guided navigation!).
    """

    def __init__(self, config: LatticeConfig) -> None:
        super().__init__()
        self.key_dim = config.key_dim
        self.num_paths = config.num_paths
        self.num_levels = len(config.dyadic_depths)
        self.simplex_dim = config.simplex_dim
        self.scratchpad_dim = config.resolved_scratchpad_dim
        self.nav_logit_bound = float(config.nav_logit_bound)
        self.router_temp = float(config.router_temp)
        self.step_top_k = max(1, min(int(config.step_top_k), self.simplex_dim))

        depths = config.dyadic_depths
        step_deltas = [float(depths[0])] + [float(depths[i] - depths[i - 1]) for i in range(1, len(depths))]
        self.register_buffer("_step_deltas", torch.tensor(step_deltas, dtype=torch.float32), persistent=False)
        self.register_buffer("_depths_f", torch.tensor([float(d) for d in depths], dtype=torch.float32), persistent=False)

        out_dim = self.num_paths * self.num_levels * self.simplex_dim
        hidden = max(config.router_hidden_dim, min(1024, config.num_paths * config.simplex_dim * 2))
        self.hidden_dim = hidden

        gen = torch.Generator().manual_seed(config.seed + 1337)
        self.norm = nn.LayerNorm(config.key_dim)
        self.fc1 = nn.Linear(config.key_dim, hidden)
        self.res_blocks = nn.ModuleList([_RouterResBlock(hidden, gen) for _ in range(max(0, config.router_num_layers - 1))])
        self.out_norm = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, out_dim)

        # Cumulative position conditioning + per-level gated closed-loop scratchpad navigation (always on for L > 1)
        if self.num_levels > 1:
            self.pos_to_step: nn.Linear | None = nn.Linear(self.simplex_dim, self.simplex_dim * self.num_levels, bias=False)
            self.nav_to_step: nn.Linear | None = nn.Linear(self.scratchpad_dim, self.simplex_dim * self.num_levels, bias=False)
            # Upper-heavy learned per-level navigation gate: coarse/mid tiers steer strongly, leaf tiers stay anchored
            self.nav_level_logits: nn.Parameter | None = nn.Parameter(
                torch.linspace(1.0, -0.5, self.num_levels, dtype=torch.float32)
            )
            with torch.no_grad():
                self.pos_to_step.weight.copy_(
                    torch.randn(self.simplex_dim * self.num_levels, self.simplex_dim, generator=gen)
                    * (0.35 / math.sqrt(self.simplex_dim))
                )
                # Zero-B init + bias-free: exact 0.0 on step 0 and on empty scratchpad, instant step-1 grad!
                self.nav_to_step.weight.zero_()
        else:
            self.pos_to_step = None
            self.nav_to_step = None
            self.nav_level_logits = None

        with torch.no_grad():
            self.fc1.weight.copy_(torch.randn(hidden, config.key_dim, generator=gen) / math.sqrt(config.key_dim))
            self.fc1.bias.zero_()
            self.fc2.weight.copy_(torch.randn(out_dim, hidden, generator=gen) * (1.8 / math.sqrt(hidden)))
            bias = torch.zeros(self.num_paths, self.num_levels, self.simplex_dim)
            for p_idx in range(self.num_paths):
                for l_idx in range(self.num_levels):
                    bias[p_idx, l_idx, (p_idx + l_idx) % self.simplex_dim] = 0.25
            self.fc2.bias.copy_(bias.reshape(-1))

    def _encode_backbone(self, keys: torch.Tensor) -> torch.Tensor:
        x = F.normalize(keys.float(), dim=-1, eps=1e-6)
        w_n = self.norm.weight.float() if self.norm.weight is not None else None
        b_n = self.norm.bias.float() if self.norm.bias is not None else None
        x_n = F.layer_norm(x, self.norm.normalized_shape, w_n, b_n, self.norm.eps)
        b1 = self.fc1.bias.float() if self.fc1.bias is not None else None
        h = F.silu(F.linear(x_n, self.fc1.weight.float(), b1))
        for blk in self.res_blocks:
            h = blk(h)
        w_o = self.out_norm.weight.float() if self.out_norm.weight is not None else None
        b_o = self.out_norm.bias.float() if self.out_norm.bias is not None else None
        return F.layer_norm(h, self.out_norm.normalized_shape, w_o, b_o, self.out_norm.eps)

    def _sparse_step_softmax(self, logits: torch.Tensor) -> torch.Tensor:
        scaled = logits / max(self.router_temp, 1e-3)
        if self.step_top_k < self.simplex_dim:
            top_vals, top_idx = torch.topk(scaled, k=self.step_top_k, dim=-1)
            top_probs = F.softmax(top_vals, dim=-1)
            return torch.zeros_like(scaled).scatter(-1, top_idx, top_probs)
        return F.softmax(scaled, dim=-1)

    def encode_key_context(self, keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode keys once -> ``(h_q [..., H], base_logits [..., P, L, k])`` strictly in fp32."""
        with _disable_autocast(keys.device):
            h = self._encode_backbone(keys)
            b2 = self.fc2.bias.float() if self.fc2.bias is not None else None
            base_logits = F.linear(h, self.fc2.weight.float(), b2).reshape(
                *keys.shape[:-1], self.num_paths, self.num_levels, self.simplex_dim
            )
            return h, base_logits

    def step_at_level(
        self,
        base_logits_l: torch.Tensor,  # (..., P, k)
        lvl: int,
        u_prev: torch.Tensor | None,  # (..., P, k) | None
        scratchpad: torch.Tensor | None = None,  # (..., P, scratchpad_dim) | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance walk by one level ``lvl`` -> ``(p_l [..., P, k], u_curr [..., P, k], s_l [..., P, k])``."""
        dev = base_logits_l.device
        with _disable_autocast(dev):
            deltas = self._step_deltas.to(device=dev, dtype=torch.float32)
            depths_f = self._depths_f.to(device=dev, dtype=torch.float32)
            logits_l = base_logits_l.float()
            if lvl > 0 and u_prev is not None:
                if self.pos_to_step is not None:
                    w_pos = self.pos_to_step.weight.float().reshape(
                        self.num_levels, self.simplex_dim, self.simplex_dim
                    )[lvl]
                    logits_l = logits_l + F.linear(u_prev / depths_f[lvl - 1], w_pos)
                if scratchpad is not None and self.nav_to_step is not None and self.nav_logit_bound > 0.0:
                    w_nav = self.nav_to_step.weight.float().reshape(
                        self.num_levels, self.simplex_dim, self.scratchpad_dim
                    )[lvl]
                    s_norm = scratchpad.float() * torch.rsqrt(
                        scratchpad.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6
                    )
                    nav_gate = (
                        torch.sigmoid(self.nav_level_logits.float()[lvl])
                        if self.nav_level_logits is not None
                        else 1.0
                    )
                    logits_l = logits_l + (nav_gate * self.nav_logit_bound) * torch.tanh(F.linear(s_norm, w_nav))
            s_l = self._sparse_step_softmax(logits_l)
            inc = s_l * deltas[lvl]
            u_curr = inc if u_prev is None else (u_prev + inc)
            p_l = u_curr / depths_f[lvl]
            return p_l, u_curr, s_l

    def step_distributions(self, keys: torch.Tensor) -> torch.Tensor:
        """Return open-loop per-layer fuzzy +1 increment distributions s of shape (..., P, L, k) in fp32."""
        with _disable_autocast(keys.device):
            _, base_logits = self.encode_key_context(keys)
            steps_list: list[torch.Tensor] = []
            u_curr: torch.Tensor | None = None
            for lvl in range(self.num_levels):
                _, u_curr, s_l = self.step_at_level(base_logits[..., lvl, :], lvl, u_curr, None)
                steps_list.append(s_l)
            return torch.stack(steps_list, dim=-2)

    def forward(self, keys: torch.Tensor) -> torch.Tensor:
        """Return open-loop normalized curved walk simplex positions p_l = u_l / d_l of shape (..., P, L, k)."""
        with _disable_autocast(keys.device):
            _, base_logits = self.encode_key_context(keys)
            pos_list: list[torch.Tensor] = []
            u_curr: torch.Tensor | None = None
            for lvl in range(self.num_levels):
                p_l, u_curr, _ = self.step_at_level(base_logits[..., lvl, :], lvl, u_curr, None)
                pos_list.append(p_l)
            return torch.stack(pos_list, dim=-2)

    def diversity_and_balance_loss(self, walk_positions: torch.Tensor) -> torch.Tensor:
        """Keep all P walks distinct per key, spread across keys (anti-key-collapse), and globally balanced."""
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
                # Cross-key walk separation: prevents constant key-independent walks from satisfying balance+sep!
                n_keys = p_flat.shape[0]
                if n_keys > 1:
                    n_sub = min(n_keys, 64)
                    p_dev = (p_flat[:n_sub] - uniform).reshape(n_sub, -1)
                    k_norm = F.normalize(p_dev, dim=-1, eps=1e-6)
                    k_gram = k_norm @ k_norm.transpose(0, 1)
                    eye_k = torch.eye(n_sub, device=walk_positions.device, dtype=k_gram.dtype)
                    key_sep_loss = ((k_gram * (1.0 - eye_k)) ** 2).sum() / float(n_sub * (n_sub - 1))
                else:
                    key_sep_loss = balance_loss.new_zeros(())
                return balance_loss + 0.5 * sep_loss + 0.25 * key_sep_loss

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
            n_keys = p_flat.shape[0]
            if n_keys > 1:
                n_sub = min(n_keys, 64)
                p_dev = (p_flat[:n_sub] - uniform).reshape(n_sub, -1)
                k_norm = F.normalize(p_dev, dim=-1, eps=1e-6)
                k_gram = k_norm @ k_norm.transpose(0, 1)
                eye_k = torch.eye(n_sub, device=walk_positions.device, dtype=k_gram.dtype)
                key_sep_loss = ((k_gram * (1.0 - eye_k)) ** 2).sum() / float(n_sub * (n_sub - 1))
            else:
                key_sep_loss = balance_loss.new_zeros(())
            return balance_loss + 0.5 * sep_loss + 0.25 * key_sep_loss


def _rms_norm_zero_safe(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Zero-preserving RMSNorm: maps exact 0.0 -> exact 0.0 (preserves blank-KB abstention)."""
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


class LatticeValueWalker(nn.Module):
    """State-carrying per-level neural value producer & cross-path mixer (v4.5).

    Replaces flat linear summation & unweighted path averaging with ONE unified, bias-free,
    occupancy-gated, XLA/TPU-native neural walker:
      1. Query+scratchpad-conditioned FiLM node extraction (nodes act as micro-experts).
      2. Separate ``scratchpad`` (upper-heavy framing/navigation) vs ``target`` (lower-heavy content)
         states updated by bias-free SwiGLU residual FFNs gated by occupancy.
      3. Cross-path P x P occupancy-gated attention allowing parallel walks to share findings mid-walk.
      4. Adaptive per-depth modulation + optional eval-only halt probability.
      5. Occupancy-weighted path pooling preventing populated hits from being diluted by empty walks.
    """

    def __init__(self, config: LatticeConfig, *, router_hidden_dim: int) -> None:
        super().__init__()
        self.value_dim = config.value_dim
        self.level_dims: tuple[int, ...] = config.resolved_level_value_dims
        self.scratchpad_dim = config.resolved_scratchpad_dim
        self.router_hidden_dim = int(router_hidden_dim)
        self.num_levels = len(config.dyadic_depths)
        self.num_paths = config.num_paths
        self.num_node_facets = max(1, int(config.num_node_facets))
        self.alpha = float(config.alpha)
        ffn_h_s = max(32, int(round(self.scratchpad_dim * float(config.walker_ffn_mult))))
        ffn_h_v = max(64, int(round(self.scratchpad_dim * float(config.walker_ffn_mult))))

        gen = torch.Generator().manual_seed(config.seed + 7919)

        # 0. Optional per-tier width adapters (nn.Identity when level_dims[lvl] == value_dim; bias-free semi-orth otherwise)
        read_projs: list[nn.Module] = []
        write_projs: list[nn.Module] = []
        for d_l in self.level_dims:
            if d_l == self.value_dim:
                read_projs.append(nn.Identity())
                write_projs.append(nn.Identity())
            else:
                rp = nn.Linear(d_l, self.value_dim, bias=False)
                wp = nn.Linear(self.value_dim, d_l, bias=False)
                with torch.no_grad():
                    big = max(d_l, self.value_dim)
                    small = min(d_l, self.value_dim)
                    raw = torch.randn(big, small, generator=gen, dtype=torch.float32)
                    q_mat, _ = torch.linalg.qr(raw, mode="reduced")  # (big, small) orthonormal columns
                    if d_l <= self.value_dim:
                        # q_mat is (value_dim, d_l): rp.weight = q_mat, wp.weight = q_mat.T -> wp(rp(x)) == x
                        rp.weight.copy_(q_mat)
                        wp.weight.copy_(q_mat.t())
                    else:
                        # q_mat is (d_l, value_dim): rp.weight = q_mat.T, wp.weight = q_mat -> rp(wp(v)) == v
                        rp.weight.copy_(q_mat.t())
                        wp.weight.copy_(q_mat)
                read_projs.append(rp)
                write_projs.append(wp)
        self.level_read_projs = nn.ModuleList(read_projs)
        self.level_write_projs = nn.ModuleList(write_projs)

        # 1. Per-level depth embedding + query context + FiLM + multi-facet micro-expert node extraction
        self.level_emb = nn.Parameter(
            torch.randn(self.num_levels, self.scratchpad_dim, generator=gen) * 0.10
        )
        self.q_proj = nn.Linear(self.router_hidden_dim, self.scratchpad_dim, bias=False)
        self.film_proj = nn.Linear(self.scratchpad_dim, self.value_dim, bias=False)
        if self.num_node_facets > 1:
            self.facet_rank = max(8, min(32, self.scratchpad_dim // 4))
            self.facet_router: nn.Linear | None = nn.Linear(self.scratchpad_dim, self.num_node_facets, bias=False)
            self.facet_down: nn.Linear | None = nn.Linear(
                self.value_dim, self.num_node_facets * self.facet_rank, bias=False
            )
            self.facet_up: nn.Linear | None = nn.Linear(
                self.num_node_facets * self.facet_rank, self.value_dim, bias=False
            )
        else:
            self.facet_rank = 0
            self.facet_router = None
            self.facet_down = None
            self.facet_up = None

        # 2. Upper-heavy scratchpad SwiGLU residual FFN (strictly bias-free -> exact 0.0 on blank slots)
        self.val_to_scratch = nn.Linear(self.value_dim, self.scratchpad_dim, bias=False)
        self.s_gate_up = nn.Linear(3 * self.scratchpad_dim, 2 * ffn_h_s, bias=False)
        self.s_down = nn.Linear(ffn_h_s, self.scratchpad_dim, bias=False)
        scratch_init = (
            torch.linspace(1.5, -1.0, self.num_levels, dtype=torch.float32)
            if self.num_levels > 1
            else torch.zeros(1, dtype=torch.float32)
        )
        self.scratch_level_logits = nn.Parameter(scratch_init)

        # 3. Cross-path P x P occupancy-gated mixing (strictly bias-free -> exact 0.0 on blank slots)
        self.path_q = nn.Linear(self.scratchpad_dim, self.scratchpad_dim, bias=False)
        self.path_k = nn.Linear(self.scratchpad_dim, self.scratchpad_dim, bias=False)
        self.path_v = nn.Linear(self.scratchpad_dim, self.scratchpad_dim, bias=False)
        self.path_out = nn.Linear(self.scratchpad_dim, self.scratchpad_dim, bias=False)

        # 4. Lower-heavy gated target SwiGLU FFN + explicit erase/override gate + differentiable ACT halt gate
        self.val_to_target = nn.Linear(self.value_dim, self.value_dim, bias=False)
        self.target_to_ctx = nn.Linear(self.value_dim, self.scratchpad_dim, bias=False)
        self.t_gate_up = nn.Linear(4 * self.scratchpad_dim, 2 * ffn_h_v, bias=False)
        self.t_down = nn.Linear(ffn_h_v, self.value_dim, bias=False)
        target_init = (
            torch.linspace(-1.2, 1.5, self.num_levels, dtype=torch.float32)
            if self.num_levels > 1
            else torch.ones(1, dtype=torch.float32)
        )
        self.target_level_logits = nn.Parameter(target_init)
        self.depth_gate_proj = nn.Linear(self.scratchpad_dim, 1, bias=False)
        self.erase_proj = nn.Linear(self.scratchpad_dim, self.value_dim, bias=False)
        self.halt_proj = nn.Linear(self.scratchpad_dim, 1, bias=False)

        with torch.no_grad():
            self.q_proj.weight.copy_(
                torch.randn(self.scratchpad_dim, self.router_hidden_dim, generator=gen)
                / math.sqrt(self.router_hidden_dim)
            )
            self.film_proj.weight.zero_()
            if self.facet_router is not None and self.facet_down is not None and self.facet_up is not None:
                self.facet_router.weight.copy_(
                    torch.randn(self.num_node_facets, self.scratchpad_dim, generator=gen)
                    / math.sqrt(self.scratchpad_dim)
                )
                self.facet_down.weight.copy_(
                    torch.randn(self.num_node_facets * self.facet_rank, self.value_dim, generator=gen)
                    / math.sqrt(self.value_dim)
                )
                # Zero-B init on facet_up -> exact step-0 identity & exact 0.0 on blank slots, instant step-1 grad!
                self.facet_up.weight.zero_()
            self.val_to_scratch.weight.copy_(
                torch.randn(self.scratchpad_dim, self.value_dim, generator=gen) / math.sqrt(self.value_dim)
            )
            self.s_gate_up.weight.copy_(
                torch.randn(2 * ffn_h_s, 3 * self.scratchpad_dim, generator=gen)
                / math.sqrt(3 * self.scratchpad_dim)
            )
            # Small non-zero init on s_down & path_out keeps scratchpad alive on populated slots at step 0,
            # giving instant step-1 gradients into nav_to_step, film_proj, depth_gate_proj, erase_proj, halt_proj, and t_down!
            self.s_down.weight.copy_(
                torch.randn(self.scratchpad_dim, ffn_h_s, generator=gen) * (0.15 / math.sqrt(ffn_h_s))
            )
            for lin in (self.path_q, self.path_k, self.path_v):
                lin.weight.copy_(
                    torch.randn(self.scratchpad_dim, self.scratchpad_dim, generator=gen)
                    / math.sqrt(self.scratchpad_dim)
                )
            self.path_out.weight.copy_(
                torch.randn(self.scratchpad_dim, self.scratchpad_dim, generator=gen)
                * (0.10 / math.sqrt(self.scratchpad_dim))
            )
            # Identity init on val_to_target so level-specialized write_g routes clean content immediately
            self.val_to_target.weight.copy_(torch.eye(self.value_dim, dtype=torch.float32))
            self.target_to_ctx.weight.copy_(
                torch.randn(self.scratchpad_dim, self.value_dim, generator=gen) / math.sqrt(self.value_dim)
            )
            self.t_gate_up.weight.copy_(
                torch.randn(2 * ffn_h_v, 4 * self.scratchpad_dim, generator=gen)
                / math.sqrt(4 * self.scratchpad_dim)
            )
            self.t_down.weight.zero_()
            self.depth_gate_proj.weight.zero_()
            self.erase_proj.weight.zero_()
            self.halt_proj.weight.zero_()

    def project_level_read(self, lvl: int, x: torch.Tensor) -> torch.Tensor:
        proj = self.level_read_projs[lvl]
        comp_dt = torch.bfloat16 if x.device.type in ("cuda", "tpu", "xla") else torch.float32
        if isinstance(proj, nn.Identity):
            return x.to(comp_dt)
        return F.linear(x.to(comp_dt), proj.weight.to(comp_dt))

    def project_level_write(self, lvl: int, x: torch.Tensor) -> torch.Tensor:
        proj = self.level_write_projs[lvl]
        if isinstance(proj, nn.Identity):
            return x.float()
        return F.linear(x.float(), proj.weight.float())

    def project_query(self, h_q: torch.Tensor) -> torch.Tensor:
        with _disable_autocast(h_q.device):
            return F.linear(h_q.float(), self.q_proj.weight.float())

    @staticmethod
    def pool_paths(path_tensor: torch.Tensor, path_occ: torch.Tensor, alpha: float) -> torch.Tensor:
        """Occupancy-weighted pooling across P parallel walks (eliminates empty-walk dilution).

        Properties:
          - All paths empty (sum == 0) -> exact 0.0
          - 1 populated path (occ=0.95) + 7 empty -> weight 1.0 (no 8x dilution)
          - 1 dust path (occ=0.01 < alpha) + 7 empty -> damped by occ/alpha
          - All P paths populated equally -> identical to uniform mean
        """
        occ_f = path_occ.float().clamp(min=0.0)
        denom = occ_f.sum(dim=-1, keepdim=True).clamp(min=max(float(alpha), 1e-6))
        weights = (occ_f / denom).to(path_tensor.dtype)
        return (path_tensor * weights.unsqueeze(-1)).sum(dim=-2).float()

    def _step_level_core(
        self,
        pv_f: torch.Tensor,
        occ_f: torch.Tensor,
        lvl_e: torch.Tensor,
        w_s: torch.Tensor,
        w_t: torch.Tensor,
        scratchpad: torch.Tensor,
        target_state: torch.Tensor,
        q_ctx: torch.Tensor,
        eff_alpha: float,
        rem_budget: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        comp_dt = pv_f.dtype
        occ_c = occ_f.to(comp_dt)
        q_exp = q_ctx.to(comp_dt).unsqueeze(-2) + lvl_e  # (..., 1, Ds)
        s_prev = scratchpad.to(comp_dt)

        # 1. Query + scratchpad-conditioned FiLM + multi-facet micro-expert node extraction (exact 0.0 on blank)
        film_in = q_exp + _rms_norm_zero_safe(s_prev).to(comp_dt)
        film_mod = 1.0 + 0.5 * torch.tanh(F.linear(film_in, self.film_proj.weight.to(comp_dt)))
        pv_cond = pv_f * film_mod
        if (
            self.facet_router is not None
            and self.facet_down is not None
            and self.facet_up is not None
        ):
            f_weights = F.softmax(
                F.linear(film_in, self.facet_router.weight.to(comp_dt)).float(), dim=-1
            ).to(comp_dt)  # (..., P, F)
            f_hidden = F.linear(pv_f, self.facet_down.weight.to(comp_dt)).reshape(
                *pv_f.shape[:-1], self.num_node_facets, self.facet_rank
            )
            f_sel = (f_hidden * f_weights.unsqueeze(-1)).reshape(
                *pv_f.shape[:-1], self.num_node_facets * self.facet_rank
            )
            pv_cond = pv_cond + F.linear(f_sel, self.facet_up.weight.to(comp_dt))

        # 2. Level-specialized upper-heavy scratchpad SwiGLU residual update (bias-free, occ-gated)
        read_s = F.linear(pv_cond, self.val_to_scratch.weight.to(comp_dt))
        q_gated = q_exp * occ_c.unsqueeze(-1)
        s_in = torch.cat([_rms_norm_zero_safe(s_prev).to(comp_dt), read_s, q_gated], dim=-1)
        s_gu = F.linear(s_in, self.s_gate_up.weight.to(comp_dt))
        s_g, s_u = s_gu.chunk(2, dim=-1)
        ds = F.linear(F.silu(s_g) * s_u, self.s_down.weight.to(comp_dt))
        s_curr = s_prev + (w_s * occ_f).to(comp_dt).unsqueeze(-1) * ds

        # 3. Cross-path P x P occupancy-gated mixing (populated walks inform sibling walks mid-walk)
        if pv_f.shape[-2] > 1:
            s_m = _rms_norm_zero_safe(s_curr).to(comp_dt)
            q_p = F.linear(s_m, self.path_q.weight.to(comp_dt))
            k_p = F.linear(s_m, self.path_k.weight.to(comp_dt))
            v_p = F.linear(s_m, self.path_v.weight.to(comp_dt))
            attn_logits = torch.matmul(q_p, k_p.transpose(-1, -2)).float() / math.sqrt(float(self.scratchpad_dim))
            raw_w = F.softmax(attn_logits, dim=-1) * occ_f.unsqueeze(-2)
            w_p = (raw_w / raw_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(comp_dt)
            mixed = torch.matmul(w_p, v_p)
            s_curr = s_curr + F.linear(mixed, self.path_out.weight.to(comp_dt))

        # 4. Option-2 Level-specialized gated target SwiGLU update + erase gate + ACT confidence depth budget
        s_t = _rms_norm_zero_safe(s_curr).to(comp_dt)
        t_prev = target_state.to(comp_dt)
        dyn_gate = 2.0 * torch.sigmoid(F.linear(s_t, self.depth_gate_proj.weight.to(comp_dt)).float())
        rem_u = 1.0 if rem_budget is None else rem_budget.float().unsqueeze(-1)
        write_g = (w_t * dyn_gate * rem_u).to(comp_dt)
        content_v = F.linear(pv_cond, self.val_to_target.weight.to(comp_dt))
        t_ctx = F.linear(_rms_norm_zero_safe(t_prev).to(comp_dt), self.target_to_ctx.weight.to(comp_dt))
        t_in = torch.cat([t_ctx, read_s, s_t, q_gated], dim=-1)
        t_gu = F.linear(t_in, self.t_gate_up.weight.to(comp_dt))
        t_g, t_u = t_gu.chunk(2, dim=-1)
        dy = F.linear(F.silu(t_g) * t_u, self.t_down.weight.to(comp_dt))
        content_v = content_v + occ_c.unsqueeze(-1) * dy
        erase_g = (
            occ_f.unsqueeze(-1)
            * rem_u
            * torch.sigmoid(F.linear(s_t, self.erase_proj.weight.to(comp_dt)).float() - 3.0)
        ).to(comp_dt)
        step_delta = write_g * content_v - erase_g * t_prev
        next_target = t_prev + step_delta

        # 5. Occupancy-weighted path pooling & end-to-end differentiable ACT halt step probability
        lv_out = self.pool_paths(step_delta, occ_f, eff_alpha)
        halt_step = occ_f * torch.sigmoid(
            F.linear(s_t, self.halt_proj.weight.to(comp_dt)).float().squeeze(-1) - 4.0
        )
        return s_curr, next_target, step_delta, lv_out, halt_step

    def step_level(
        self,
        lvl: int,
        pv_raw: torch.Tensor,  # (..., P, d_l)
        path_occ: torch.Tensor,  # (..., P)
        scratchpad: torch.Tensor,  # (..., P, Ds)
        target_state: torch.Tensor,  # (..., P, Dv)
        q_ctx: torch.Tensor,  # (..., Ds)
        alpha: float | None = None,
        rem_budget: torch.Tensor | None = None,  # (..., P) remaining ACT depth budget in (0, 1]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance scratchpad + target state through level ``lvl``.

        Returns ``(next_scratchpad, next_target_state, step_delta, lv_out, halt_step)`` where
        ``halt_step`` has shape ``(..., P)`` and represents this level's differentiable ACT halt
        probability (exact ``0.0`` on blank slots; callers track ``rem_budget = rem_budget * (1 - halt_step)``).
        """
        dev = pv_raw.device
        eff_alpha = self.alpha if alpha is None else float(alpha)
        comp_dt = torch.bfloat16 if dev.type in ("cuda", "tpu", "xla") else torch.float32
        with _disable_autocast(dev):
            pv_f = self.project_level_read(lvl, pv_raw)
            occ_f = path_occ.float().clamp(min=0.0)
            lvl_e = self.level_emb[lvl].to(comp_dt)
            w_s = torch.sigmoid(self.scratch_level_logits.float()[lvl])
            w_t = torch.sigmoid(self.target_level_logits.float()[lvl])
            core_fn = self._step_level_core
            if (
                dev.type == "cuda"
                and not torch.compiler.is_compiling()
                and os.environ.get("LATTICE_COMPILE_WALKER", "1") != "0"
            ):
                compiled = self.__dict__.get("_compiled_step_level_core")
                if compiled is None:
                    compiled = torch.compile(self._step_level_core, dynamic=True)
                    self.__dict__["_compiled_step_level_core"] = compiled
                core_fn = compiled
            return core_fn(
                pv_f,
                occ_f,
                lvl_e,
                w_s,
                w_t,
                scratchpad,
                target_state,
                q_ctx,
                eff_alpha,
                rem_budget,
            )


class MultiQueryLatticeProjector(nn.Module):
    """Project one input key/hidden state into ``Q`` specialized query keys (default Q=4).

    Multiplies node visitation and retrieved knowledge bandwidth by ``Q`` so one step can
    simultaneously fetch API rules, entity facts, schema constraints, and reasoning control!
    """

    def __init__(self, in_dim: int, key_dim: int, *, num_queries: int = 4, seed: int = 0) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.key_dim = int(key_dim)
        self.num_queries = max(1, int(num_queries))
        self.proj = nn.Linear(self.in_dim, self.num_queries * self.key_dim, bias=False)
        gen = torch.Generator().manual_seed(seed + 4049)
        with torch.no_grad():
            # Orthogonal per-query projections so the Q queries explore distinct regions from step 0!
            blocks = []
            for q_idx in range(self.num_queries):
                w = torch.randn(self.key_dim, self.in_dim, generator=gen) / math.sqrt(self.in_dim)
                if q_idx == 0 and self.in_dim == self.key_dim:
                    # Query 0 starts near identity so existing single-key geometry stays aligned
                    w = 0.7 * torch.eye(self.key_dim) + 0.3 * w
                blocks.append(w)
            self.proj.weight.copy_(torch.cat(blocks, dim=0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(..., in_dim)`` -> ``(..., Q, key_dim)`` unit-normalized specialized query keys."""
        w = self.proj.weight
        q = F.linear(x.to(w.dtype), w).reshape(*x.shape[:-1], self.num_queries, self.key_dim)
        return F.normalize(q.float(), dim=-1, eps=1e-6).to(x.dtype)

    def diversity_loss(self, queries: torch.Tensor) -> torch.Tensor:
        """Encourage the Q specialized query keys for the same position to be orthogonal."""
        if self.num_queries <= 1:
            return queries.new_zeros((), dtype=torch.float32)
        q_flat = F.normalize(queries.float().reshape(-1, self.num_queries, self.key_dim), dim=-1, eps=1e-6)
        gram = torch.bmm(q_flat, q_flat.transpose(1, 2))
        eye = torch.eye(self.num_queries, device=queries.device, dtype=gram.dtype).unsqueeze(0)
        return ((gram * (1.0 - eye)) ** 2).sum(dim=(1, 2)).mean() / (self.num_queries * (self.num_queries - 1))


@dataclass
class LatticeReadout:
    """Structured readout returned by ``DifferentiableLatticeMemory.read``."""

    values: torch.Tensor  # (..., value_dim) occupancy-pooled composed value across all layers & walks
    confidence: torch.Tensor  # (...,) in [0, 1] — multi-path occupancy consensus
    occupancy: torch.Tensor  # (...,) mean occupancy gate across walks & layers
    level_values: list[torch.Tensor] = field(default_factory=list)  # L tensors each (..., value_dim)
    path_values: torch.Tensor | None = None  # (..., P, value_dim) per-walk composed facets
    level_confidences: torch.Tensor | None = None  # (..., L)
    path_confidences: torch.Tensor | None = None  # (..., P)
    router_paths: torch.Tensor | None = None  # (..., P, L, k) closed-loop curved walk positions
    scratchpad: torch.Tensor | None = None  # (..., scratchpad_dim) pooled working/navigation state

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

    def rich_slots(self, *, include_sum: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(slots [..., K, value_dim], conf [..., K])`` with ``K = L + P`` (or ``1 + L + P`` if ``include_sum``).

        When ``include_sum=True``, slot 0 is the exact reconstructed full-lattice residual sum ``self.values``
        so softmax cross-attention channels can read the undiluted residual sum directly alongside per-level
        and per-walk facets!
        """
        parts_v: list[torch.Tensor] = []
        parts_c: list[torch.Tensor] = []
        if include_sum:
            parts_v.append(self.values.unsqueeze(-2))
            parts_c.append(self.confidence.unsqueeze(-1))
        if self.level_values:
            parts_v.append(torch.stack(self.level_values, dim=-2))
            if self.level_confidences is not None:
                parts_c.append(self.level_confidences)
            else:
                parts_c.append(self.confidence.unsqueeze(-1).expand(*self.confidence.shape, len(self.level_values)))
        if self.path_values is not None:
            parts_v.append(self.path_values)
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

    masses: tuple[torch.Tensor | None, ...]
    val_sums: tuple[torch.Tensor | None, ...]
    val_scales: tuple[torch.Tensor | None, ...] = ()


@dataclass
class SparseLatticeOverlay:
    """Differentiable O(U) sparse batch overlay merged on top of a 1B-100B+ lattice table.

    Stores ONLY the sorted unique node IDs touched by a training minibatch at each level l,
    enabling exact end-to-end differentiable write->read co-training at 1B-100B+ stored params
    in ~20 MB of autograd scratch without allocating full dense float32 tables!
    """

    sorted_ids: tuple[torch.Tensor, ...]
    delta_masses: tuple[torch.Tensor, ...]
    delta_val_sums: tuple[torch.Tensor, ...]


class DifferentiableLatticeMemory(nn.Module):
    """Shared-Parameter State-Carrying Neural Lattice Memory (v4.5)."""

    def __init__(
        self,
        config: LatticeConfig | None = None,
        *,
        router: SharedSimplexRouter | None = None,
        walker: LatticeValueWalker | None = None,
    ) -> None:
        super().__init__()
        self.config = config or LatticeConfig()
        self.router = router if router is not None else SharedSimplexRouter(self.config)
        self.walker = (
            walker
            if walker is not None
            else LatticeValueWalker(self.config, router_hidden_dim=self.router.hidden_dim)
        )
        self.depths: tuple[int, ...] = self.config.dyadic_depths
        self.num_levels = len(self.depths)
        self.storage_dtype = self.config.storage_dtype()

        self.level_logits = nn.Parameter(torch.zeros(self.num_levels, dtype=torch.float32))
        max_n = max(self.depths[-1] + self.config.simplex_dim + 4, _MAX_COMB_N)
        max_k = max(self.config.simplex_dim + 4, _MAX_COMB_K)
        self.register_buffer("_binom", build_binomial_table(max_n=max_n, max_k=max_k), persistent=False)

        self.table_sizes: tuple[int, ...] = tuple(self.config.level_table_size(d) for d in self.depths)
        self.level_dims: tuple[int, ...] = self.config.resolved_level_value_dims
        self._mmap_tables: dict[int, _MmapLevelTable] = {}
        self._owned_temp_mmap_dir: Path | None = None

        for lvl, (d, size) in enumerate(zip(self.depths, self.table_sizes)):
            v_dim_l = self.config.level_value_dim(lvl)
            packed_dim = self.config.packed_level_value_dim(lvl)
            if self.config.is_offloaded(d):
                assert self.config.mmap_dir is not None
                self._mmap_tables[lvl] = _MmapLevelTable(
                    Path(self.config.mmap_dir), d, size, v_dim_l, self.config.dtype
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

    def lock_navigation_levels(self, num_levels: int) -> None:
        """Lock coarsest ``num_levels`` already-populated navigation tiers against online write drift."""
        self.config.freeze_nav_levels = max(0, min(int(num_levels), self.num_levels))

    def _is_level_populated(self, lvl: int) -> bool:
        if self.is_level_offloaded(lvl):
            return self._mmap_tables[lvl].active_count(eps=1e-6) > 0
        return bool((self.mass_table(lvl) > 1e-6).any().item())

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
            return dequantize_int4_rows(raw, sc, self.config.level_value_dim(lvl))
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
                None if self.is_level_offloaded(i) else torch.zeros((s, self.config.level_value_dim(i)), dtype=dt, device=dev)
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

    def flush_mmap(self) -> None:
        for tbl in self._mmap_tables.values():
            tbl.flush()

    def close_mmap(self) -> None:
        for tbl in self._mmap_tables.values():
            tbl.close()

    def active_indices(self, lvl: int, *, eps: float = 0.0, device: torch.device | None = None) -> torch.Tensor:
        """Return sorted int64 active row indices on ``lvl`` with ``mass > eps`` (works for dense & mmap)."""
        dev = device or self.level_logits.device
        if self.is_level_offloaded(lvl):
            idx_np = self._mmap_tables[lvl].active_indices(eps=eps)
            return torch.from_numpy(idx_np).to(device=dev, dtype=torch.int64)
        return torch.nonzero(self.mass_table(lvl) > eps, as_tuple=False).squeeze(-1).to(device=dev, dtype=torch.int64)

    def read_rows_fp32(
        self, lvl: int, indices: torch.Tensor | np.ndarray, *, device: torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read ONLY the requested rows on ``lvl`` in fp32 -> ``(mass [U], val_sum [U, m])`` (dense & mmap)."""
        dev = device or self.level_logits.device
        if isinstance(indices, np.ndarray):
            n_rows = int(indices.size)
            idx_np = indices.astype(np.int64, copy=False).reshape(-1)
            idx_t = None
        else:
            n_rows = int(indices.numel())
            idx_t = indices.reshape(-1).to(dtype=torch.long)
            idx_np = None
        if n_rows == 0:
            return (
                torch.empty((0,), dtype=torch.float32, device=dev),
                torch.empty((0, self.config.level_value_dim(lvl)), dtype=torch.float32, device=dev),
            )
        if self.is_level_offloaded(lvl):
            if idx_np is None:
                assert idx_t is not None
                idx_np = idx_t.detach().cpu().numpy()
            return self._mmap_tables[lvl]._read_unique(idx_np, dev)
        tbl_dev = self.mass_table(lvl).device
        if idx_t is None:
            assert idx_np is not None
            idx_t = torch.from_numpy(idx_np).to(device=tbl_dev, dtype=torch.long)
        else:
            idx_t = idx_t.to(device=tbl_dev, dtype=torch.long)
        m_old = self.mass_table(lvl)[idx_t].float()
        raw_v = self.val_sum_table(lvl)[idx_t]
        sc_tbl = self.val_scale_table(lvl)
        if self.config.is_int4 and sc_tbl is not None:
            v_old = dequantize_int4_rows(raw_v, sc_tbl[idx_t], self.config.level_value_dim(lvl))
        elif self.config.is_int8 and sc_tbl is not None:
            v_old = raw_v.float() * sc_tbl[idx_t].float().unsqueeze(-1)
        else:
            v_old = raw_v.float()
        return m_old.to(device=dev), v_old.to(device=dev)

    @torch.no_grad()
    def write_rows_fp32(
        self,
        lvl: int,
        indices: torch.Tensor | np.ndarray,
        new_m: torch.Tensor,
        new_v: torch.Tensor,
    ) -> None:
        """Write ONLY the requested rows on ``lvl`` from fp32 (dense, int8/int4, and mmap)."""
        if isinstance(indices, np.ndarray):
            n_rows = int(indices.size)
            idx_np = indices.astype(np.int64, copy=False).reshape(-1)
            idx_t = None
        else:
            n_rows = int(indices.numel())
            idx_t = indices.reshape(-1).to(dtype=torch.long)
            idx_np = None
        if n_rows == 0:
            return
        if self.is_level_offloaded(lvl):
            if idx_np is None:
                assert idx_t is not None
                idx_np = idx_t.detach().cpu().numpy()
            self._mmap_tables[lvl]._write_unique(idx_np, new_m, new_v)
            return
        tbl_dev = self.mass_table(lvl).device
        if idx_t is None:
            assert idx_np is not None
            idx_t = torch.from_numpy(idx_np).to(device=tbl_dev, dtype=torch.long)
        else:
            idx_t = idx_t.to(device=tbl_dev, dtype=torch.long)
        self.mass_table(lvl)[idx_t] = new_m.to(device=tbl_dev, dtype=torch.float32)
        new_v_dev = new_v.to(device=tbl_dev, dtype=torch.float32)
        if self.config.is_int4:
            q, sc = quantize_int4_rows(new_v_dev)
            self.val_sum_table(lvl)[idx_t] = q
            sc_tbl = self.val_scale_table(lvl)
            assert sc_tbl is not None
            sc_tbl[idx_t] = sc
        elif self.config.is_int8:
            q, sc = _quantize_int8_rows(new_v_dev)
            self.val_sum_table(lvl)[idx_t] = q
            sc_tbl = self.val_scale_table(lvl)
            assert sc_tbl is not None
            sc_tbl[idx_t] = sc
        else:
            self.val_sum_table(lvl)[idx_t] = new_v_dev.to(self.storage_dtype)

    @torch.no_grad()
    def clear_rows(self, lvl: int, indices: torch.Tensor | np.ndarray) -> None:
        """Reset ONLY the requested rows on ``lvl`` back to exact blank state (0x77/scale=1 for int4)."""
        if isinstance(indices, np.ndarray):
            n_rows = int(indices.size)
            idx_np = indices.astype(np.int64, copy=False).reshape(-1)
            idx_t = None
        else:
            n_rows = int(indices.numel())
            idx_t = indices.reshape(-1).to(dtype=torch.long)
            idx_np = None
        if n_rows == 0:
            return
        if self.is_level_offloaded(lvl):
            if idx_np is None:
                assert idx_t is not None
                idx_np = idx_t.detach().cpu().numpy()
            self._mmap_tables[lvl].clear_unique(idx_np)
            return
        tbl_dev = self.mass_table(lvl).device
        if idx_t is None:
            assert idx_np is not None
            idx_t = torch.from_numpy(idx_np).to(device=tbl_dev, dtype=torch.long)
        else:
            idx_t = idx_t.to(device=tbl_dev, dtype=torch.long)
        self.mass_table(lvl)[idx_t] = 0.0
        if self.config.is_int4:
            self.val_sum_table(lvl)[idx_t] = 0x77
            sc_tbl = self.val_scale_table(lvl)
            assert sc_tbl is not None
            sc_tbl[idx_t] = 1.0
        elif self.config.is_int8:
            self.val_sum_table(lvl)[idx_t] = 0
            sc_tbl = self.val_scale_table(lvl)
            assert sc_tbl is not None
            sc_tbl[idx_t] = 1.0
        else:
            self.val_sum_table(lvl)[idx_t] = 0

    @torch.no_grad()
    def load_memory_state(self, state: LatticeMemoryState) -> None:
        for lvl in range(self.num_levels):
            src_m = state.masses[lvl]
            src_v = state.val_sums[lvl]
            if src_m is None or src_v is None:
                continue
            src_sc = state.val_scales[lvl] if lvl < len(state.val_scales) else None
            if self.is_level_offloaded(lvl):
                tbl = self._mmap_tables[lvl]
                tbl.clear()
                if src_v.dtype == torch.uint8 and src_sc is not None:
                    v32 = dequantize_int4_rows(src_v, src_sc, self.config.level_value_dim(lvl))
                elif src_v.dtype == torch.int8 and src_sc is not None:
                    v32 = src_v.float() * src_sc.float().unsqueeze(-1)
                else:
                    v32 = src_v.float()
                m32 = src_m.float()
                nz = torch.nonzero((m32 > 0.0) | (v32.abs().amax(dim=-1) > 0.0), as_tuple=False).squeeze(-1)
                if nz.numel() > 0:
                    tbl._write_unique(nz.detach().cpu().numpy(), m32[nz], v32[nz])
                continue
            self.mass_table(lvl).copy_(src_m.to(dtype=torch.float32))
            dst_v = self.val_sum_table(lvl)
            sc_dst = self.val_scale_table(lvl)
            if (
                src_v.dtype == dst_v.dtype
                and src_v.shape == dst_v.shape
                and ((sc_dst is None and src_sc is None) or (sc_dst is not None and src_sc is not None))
            ):
                dst_v.copy_(src_v)
                if sc_dst is not None and src_sc is not None:
                    sc_dst.copy_(src_sc)
                continue
            if src_v.dtype == torch.uint8 and src_sc is not None:
                v32 = dequantize_int4_rows(src_v, src_sc, self.config.level_value_dim(lvl))
            elif src_v.dtype == torch.int8 and src_sc is not None:
                v32 = src_v.float() * src_sc.float().unsqueeze(-1)
            else:
                v32 = src_v.float()
            if self.config.is_int4:
                q, sc = quantize_int4_rows(v32)
                dst_v.copy_(q)
                assert sc_dst is not None
                sc_dst.copy_(sc)
            elif self.config.is_int8:
                q, sc = _quantize_int8_rows(v32)
                dst_v.copy_(q)
                assert sc_dst is not None
                sc_dst.copy_(sc)
            else:
                dst_v.copy_(v32.to(dtype=self.storage_dtype))

    @staticmethod
    def _cleanup_temp_mmap_dir(tables: dict[int, _MmapLevelTable], temp_dir: Path) -> None:
        for tbl in tables.values():
            tbl.close()
        shutil.rmtree(temp_dir, ignore_errors=True)

    def clone_detached(
        self, *, mmap_dir: str | Path | None = None, blank: bool = False
    ) -> DifferentiableLatticeMemory:
        """Clone lattice memory without aliasing any buffers or disk-backed mmap files."""
        if self._mmap_tables:
            owned_temp: Path | None = None
            if mmap_dir is not None:
                target_dir = Path(mmap_dir)
                target_dir.mkdir(parents=True, exist_ok=True)
            else:
                owned_temp = Path(tempfile.mkdtemp(prefix="lattice_mmap_clone_"))
                target_dir = owned_temp
            if not blank:
                self.flush_mmap()
                for tbl in self._mmap_tables.values():
                    for src_p in (tbl.mass_path, tbl.val_path, tbl.scale_path):
                        if src_p.exists():
                            shutil.copy2(src_p, target_dir / src_p.name)
            cfg_dict = self.config.to_dict()
            cfg_dict["mmap_dir"] = str(target_dir)
            copy_cfg = LatticeConfig.from_dict(cfg_dict)
            copy_mem = DifferentiableLatticeMemory(copy_cfg)
            if owned_temp is not None:
                copy_mem._owned_temp_mmap_dir = owned_temp
                weakref.finalize(copy_mem, DifferentiableLatticeMemory._cleanup_temp_mmap_dir, copy_mem._mmap_tables, owned_temp)
            if blank:
                copy_mem.clear()
        else:
            copy_mem = DifferentiableLatticeMemory(LatticeConfig.from_dict(self.config.to_dict()))

        copy_mem.to(device=self.level_logits.device)
        if blank:
            copy_mem.router.load_state_dict(self.router.state_dict())
            copy_mem.walker.load_state_dict(self.walker.state_dict())
            with torch.no_grad():
                copy_mem.level_logits.copy_(self.level_logits)
        else:
            copy_mem.load_state_dict(self.state_dict())
        return copy_mem

    def _level_indices(self, vertices: torch.Tensor, lvl: int) -> torch.Tensor:
        return combinatorial_rank(vertices, self.depths[lvl], self._binom)

    def _kuhn_rank_level(self, p_lvl: torch.Tensor, lvl: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-level fused Kuhn triangulation + Pascal-identity combinatorial rank."""
        return kuhn_rank_and_weights_level(p_lvl, self.depths[lvl], self._binom)

    def _read_unique_from_state(
        self, lvl: int, uniq_idx: torch.Tensor, state: LatticeMemoryState
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather detached float32 ``(masses [U], val_sums [U, d_l])`` for unique node IDs (all dtypes + mmap)."""
        dev = uniq_idx.device
        v_dim = self.config.level_value_dim(lvl)
        if self.is_level_offloaded(lvl) or state.masses[lvl] is None or state.val_sums[lvl] is None:
            uniq_np = uniq_idx.detach().cpu().numpy()
            return self._mmap_tables[lvl]._read_unique(uniq_np, dev)
        m_tbl = state.masses[lvl]
        v_tbl = state.val_sums[lvl]
        assert m_tbl is not None and v_tbl is not None
        m_u = m_tbl[uniq_idx].detach().float()
        raw_u = v_tbl[uniq_idx]
        sc_tbl = state.val_scales[lvl] if lvl < len(state.val_scales) else None
        if raw_u.dtype == torch.uint8 and sc_tbl is not None:
            v_u = dequantize_int4_rows(raw_u, sc_tbl[uniq_idx], v_dim)
        elif raw_u.dtype == torch.int8 and sc_tbl is not None:
            v_u = raw_u.float() * sc_tbl[uniq_idx].float().unsqueeze(-1)
        else:
            v_u = raw_u.float()
        return m_u, v_u.detach()

    def _read_level_from_state(
        self,
        lvl: int,
        slot_idx: torch.Tensor,  # (N, P, k)
        bary_w: torch.Tensor,  # (N, P, k)
        state: LatticeMemoryState,
        *,
        sparse_leaves: list[tuple[int, torch.Tensor, torch.Tensor]] | None = None,
        sparse_overlay: SparseLatticeOverlay | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read one layer -> (level_val [N, m], path_val [N, P, m], mean_occ [N], path_occ [N, P], path_cons [N])."""
        N, P, k = slot_idx.shape
        dev = slot_idx.device
        v_dim = self.config.level_value_dim(lvl)
        flat_idx = slot_idx.reshape(-1)
        flat_bw = bary_w.reshape(-1)
        scale = self.level_scales()[lvl]

        # O(U) Sparse Differentiable Batch Overlay path: merges fresh differentiable minibatch writes
        # on top of a 1B-100B+ bf16/int8/int4/mmap background table via deduplicated F.embedding_bag!
        # Pre-filters blank vertices using compact masses + overlay searchsorted BEFORE torch.unique,
        # dequantization, and embedding_bag (100% bit-exact, skips ~99% of blank rows on giant DAGs!).
        if sparse_overlay is not None and sparse_leaves is None:
            nz_pos = torch.nonzero(flat_bw.detach() > 1e-12, as_tuple=False).squeeze(-1)
            if nz_pos.numel() == 0:
                z_pv = torch.zeros((N, P, v_dim), dtype=torch.float32, device=dev)
                z_po = torch.zeros((N, P), dtype=torch.float32, device=dev)
                z_n = torch.zeros(N, dtype=torch.float32, device=dev)
                return z_pv.mean(dim=1), z_pv, z_n, z_po, z_n

            act_idx = flat_idx[nz_pos]
            act_bw = flat_bw[nz_pos]
            ov_ids = sparse_overlay.sorted_ids[lvl]
            has_ov_tbl = ov_ids.numel() > 0

            if not self.is_level_offloaded(lvl) and state.masses[lvl] is not None and state.val_sums[lvl] is not None:
                m_tbl = state.masses[lvl]
                assert m_tbl is not None
                has_bg = m_tbl[act_idx].detach() > 0.0
                if has_ov_tbl:
                    ov_pos = torch.searchsorted(ov_ids, act_idx)
                    ov_pos_c = ov_pos.clamp(max=ov_ids.numel() - 1)
                    has_ov = (ov_pos < ov_ids.numel()) & (ov_ids[ov_pos_c] == act_idx)
                    live_mask = has_bg | has_ov
                else:
                    live_mask = has_bg
                live_sel = torch.nonzero(live_mask, as_tuple=False).squeeze(-1)
                if live_sel.numel() == 0:
                    z_pv = torch.zeros((N, P, v_dim), dtype=torch.float32, device=dev)
                    z_po = torch.zeros((N, P), dtype=torch.float32, device=dev)
                    z_n = torch.zeros(N, dtype=torch.float32, device=dev)
                    return z_pv.mean(dim=1), z_pv, z_n, z_po, z_n
                nz_pos = nz_pos[live_sel]
                act_idx = act_idx[live_sel]
                act_bw = act_bw[live_sel]

                uniq_idx, inv = torch.unique(act_idx, return_inverse=True)
                bg_m_u = m_tbl[uniq_idx].detach().float()
                bg_nz_pos = torch.nonzero(bg_m_u > 0.0, as_tuple=False).squeeze(-1)
                if bg_nz_pos.numel() == uniq_idx.numel():
                    _, bg_v_u = self._read_unique_from_state(lvl, uniq_idx, state)
                elif bg_nz_pos.numel() > 0:
                    _, sub_v_u = self._read_unique_from_state(lvl, uniq_idx[bg_nz_pos], state)
                    bg_v_u = torch.zeros((uniq_idx.numel(), v_dim), dtype=torch.float32, device=dev)
                    bg_v_u.index_copy_(0, bg_nz_pos, sub_v_u)
                else:
                    bg_v_u = None
            else:
                uniq_idx, inv = torch.unique(act_idx, return_inverse=True)
                bg_m_u, bg_v_u = self._read_unique_from_state(lvl, uniq_idx, state)

            if has_ov_tbl:
                pos = torch.searchsorted(ov_ids, uniq_idx)
                pos_c = pos.clamp(max=ov_ids.numel() - 1)
                hit = (pos < ov_ids.numel()) & (ov_ids[pos_c] == uniq_idx)
                dm_hit = torch.where(hit, sparse_overlay.delta_masses[lvl][pos_c], torch.zeros_like(bg_m_u))
                tot_m_u = bg_m_u + dm_hit
                if bg_v_u is None:
                    dv_raw = sparse_overlay.delta_val_sums[lvl][pos_c]
                    tot_v_u = torch.where(hit.unsqueeze(-1), dv_raw, torch.zeros_like(dv_raw))
                else:
                    dv_hit = torch.where(
                        hit.unsqueeze(-1), sparse_overlay.delta_val_sums[lvl][pos_c], torch.zeros_like(bg_v_u)
                    )
                    tot_v_u = bg_v_u + dv_hit
            else:
                tot_m_u = bg_m_u
                tot_v_u = (
                    bg_v_u
                    if bg_v_u is not None
                    else torch.zeros((uniq_idx.numel(), v_dim), dtype=torch.float32, device=dev)
                )

            occ_u = tot_m_u / (tot_m_u + float(self.config.alpha))
            val_mean_u = tot_v_u / tot_m_u.clamp(min=1e-6).unsqueeze(-1)
            act_w = act_bw * occ_u[inv]

            n_bags = N * P
            bag_ids = torch.div(nz_pos, k, rounding_mode="floor")
            counts = torch.bincount(bag_ids, minlength=n_bags)
            offsets = torch.zeros(n_bags, dtype=torch.int64, device=dev)
            if n_bags > 1:
                offsets[1:] = torch.cumsum(counts[:-1], dim=0)

            path_occ = torch.zeros(n_bags, dtype=torch.float32, device=dev).scatter_add(0, bag_ids, act_w).reshape(N, P)
            mean_occ = path_occ.mean(dim=-1)
            safe_path_sqrt = torch.where(
                path_occ > 0.0,
                path_occ.clamp(min=1e-12).sqrt(),
                torch.zeros_like(path_occ),
            )
            path_consensus = (safe_path_sqrt.mean(dim=-1)) ** 2
            pv_flat = F.embedding_bag(inv, val_mean_u, offsets=offsets, mode="sum", per_sample_weights=act_w)
            path_val = pv_flat.reshape(N, P, v_dim) * scale
            level_val = path_val.mean(dim=1)
            return level_val, path_val, mean_occ, path_occ, path_consensus

        # Fast fused zero-materialization path for standard dense/quantized reads (ZERO (N,P,k,m) tensor!).
        if (
            sparse_leaves is None
            and not self.is_level_offloaded(lvl)
            and state.masses[lvl] is not None
            and state.val_sums[lvl] is not None
            and dev.type in ("cuda", "cpu")
            and not torch.compiler.is_compiling()
        ):
            m_tbl = state.masses[lvl]
            v_tbl = state.val_sums[lvl]
            assert m_tbl is not None and v_tbl is not None
            mass = m_tbl[flat_idx].float().reshape(N, P, k)
            occ = mass / (mass + float(self.config.alpha))
            path_occ = (bary_w * occ).sum(dim=-1)
            mean_occ = path_occ.mean(dim=-1)
            safe_path_sqrt = torch.where(
                path_occ > 0.0,
                path_occ.clamp(min=1e-12).sqrt(),
                torch.zeros_like(path_occ),
            )
            path_consensus = (safe_path_sqrt.mean(dim=-1)) ** 2

            # Exact scalar per-vertex weight for val_sum: scale * bary_w * occ / max(mass, 1e-6)
            eff_w = (bary_w * occ) / mass.clamp(min=1e-6)
            flat_ew = eff_w.reshape(-1)
            nz_mask = flat_ew.detach() > 0.0
            nz_pos = torch.nonzero(nz_mask, as_tuple=False).squeeze(-1)
            if nz_pos.numel() == 0:
                path_val = torch.zeros((N, P, v_dim), dtype=torch.float32, device=dev)
                return path_val.mean(dim=1), path_val, mean_occ, path_occ, path_consensus

            act_idx = flat_idx[nz_pos]
            act_w = flat_ew[nz_pos]
            # Bags are already ordered by bag_id = nz_pos // k because nz_pos is strictly increasing!
            n_bags = N * P
            bag_ids = torch.div(nz_pos, k, rounding_mode="floor")
            counts = torch.bincount(bag_ids, minlength=n_bags)
            offsets = torch.zeros(n_bags, dtype=torch.int64, device=dev)
            if n_bags > 1:
                offsets[1:] = torch.cumsum(counts[:-1], dim=0)

            sc_tbl = state.val_scales[lvl] if lvl < len(state.val_scales) else None
            if v_tbl.dtype == torch.float32 and sc_tbl is None:
                pv_flat = F.embedding_bag(
                    act_idx, v_tbl, offsets=offsets, mode="sum", per_sample_weights=act_w
                )
            else:
                # Deduplicate active rows ONCE (cuts dequantization/bf16-cast 5x-480x!) then fused embedding_bag!
                uniq_idx, inv = torch.unique(act_idx, return_inverse=True)
                raw_u = v_tbl[uniq_idx]
                if raw_u.dtype == torch.uint8 and sc_tbl is not None:
                    v_u = dequantize_int4_rows(raw_u, sc_tbl[uniq_idx], v_dim)
                elif raw_u.dtype == torch.int8 and sc_tbl is not None:
                    v_u = raw_u.float() * sc_tbl[uniq_idx].float().unsqueeze(-1)
                else:
                    v_u = raw_u.float()
                pv_flat = F.embedding_bag(
                    inv, v_u, offsets=offsets, mode="sum", per_sample_weights=act_w
                )
            path_val = pv_flat.reshape(N, P, v_dim) * scale
            level_val = path_val.mean(dim=1)
            return level_val, path_val, mean_occ, path_occ, path_consensus

        if sparse_leaves is not None:
            # Zero-materialization working-set sparse leaf gather via F.embedding_bag:
            # avoids allocating giant (N*P*k, v_dim) fp32 tensors (~30x less VRAM at 1.5B+ INT4!)
            # while keeping bit-exact gradients straight into each level's `v_leaf`.
            nz_pos = torch.nonzero(flat_bw.detach() > 1e-6, as_tuple=False).squeeze(-1)
            if nz_pos.numel() == 0:
                z_pv = torch.zeros((N, P, v_dim), dtype=torch.float32, device=dev)
                z_po = torch.zeros((N, P), dtype=torch.float32, device=dev)
                z_n = torch.zeros(N, dtype=torch.float32, device=dev)
                return z_pv.mean(dim=1), z_pv, z_n, z_po, z_n

            act_idx = flat_idx[nz_pos]
            act_bw = flat_bw[nz_pos]
            if not self.is_level_offloaded(lvl) and state.masses[lvl] is not None and state.val_sums[lvl] is not None:
                m_tbl_sl = state.masses[lvl]
                assert m_tbl_sl is not None
                live_sl = torch.nonzero(m_tbl_sl[act_idx].detach() > 0.0, as_tuple=False).squeeze(-1)
                if live_sl.numel() == 0:
                    z_pv = torch.zeros((N, P, v_dim), dtype=torch.float32, device=dev)
                    z_po = torch.zeros((N, P), dtype=torch.float32, device=dev)
                    z_n = torch.zeros(N, dtype=torch.float32, device=dev)
                    return z_pv.mean(dim=1), z_pv, z_n, z_po, z_n
                nz_pos = nz_pos[live_sl]
                act_idx = act_idx[live_sl]
                act_bw = act_bw[live_sl]

            uniq_idx, inv = torch.unique(act_idx, return_inverse=True)
            if self.is_level_offloaded(lvl) or state.masses[lvl] is None or state.val_sums[lvl] is None:
                uniq_np = uniq_idx.detach().cpu().numpy()
                m_u, vs_u = self._mmap_tables[lvl]._read_unique(uniq_np, dev)
            else:
                m_tbl = state.masses[lvl]
                v_tbl = state.val_sums[lvl]
                assert m_tbl is not None and v_tbl is not None
                m_u = m_tbl[uniq_idx].detach().float()
                raw_u = v_tbl[uniq_idx]
                sc_tbl = state.val_scales[lvl] if lvl < len(state.val_scales) else None
                if raw_u.dtype == torch.uint8 and sc_tbl is not None:
                    vs_u = dequantize_int4_rows(raw_u, sc_tbl[uniq_idx], v_dim)
                elif raw_u.dtype == torch.int8 and sc_tbl is not None:
                    vs_u = raw_u.float() * sc_tbl[uniq_idx].float().unsqueeze(-1)
                else:
                    vs_u = raw_u.float()
            v_leaf = vs_u.detach().float().requires_grad_(True)
            sparse_leaves.append((lvl, uniq_idx.detach(), v_leaf))

            occ_u = m_u / (m_u + float(self.config.alpha))
            inv_m_u = occ_u / m_u.clamp(min=1e-6)
            act_occ_w = act_bw * occ_u[inv]
            act_val_w = act_bw * inv_m_u[inv]

            n_bags = N * P
            bag_ids = torch.div(nz_pos, k, rounding_mode="floor")
            counts = torch.bincount(bag_ids, minlength=n_bags)
            offsets = torch.zeros(n_bags, dtype=torch.int64, device=dev)
            if n_bags > 1:
                offsets[1:] = torch.cumsum(counts[:-1], dim=0)

            path_occ = torch.zeros(n_bags, dtype=torch.float32, device=dev).scatter_add(0, bag_ids, act_occ_w).reshape(N, P)
            mean_occ = path_occ.mean(dim=-1)
            safe_path_sqrt = torch.where(
                path_occ > 0.0,
                path_occ.clamp(min=1e-12).sqrt(),
                torch.zeros_like(path_occ),
            )
            path_consensus = (safe_path_sqrt.mean(dim=-1)) ** 2
            pv_flat = F.embedding_bag(inv, v_leaf, offsets=offsets, mode="sum", per_sample_weights=act_val_w)
            path_val = pv_flat.reshape(N, P, v_dim) * scale
            level_val = path_val.mean(dim=1)
            return level_val, path_val, mean_occ, path_occ, path_consensus
        elif self.is_level_offloaded(lvl) or state.masses[lvl] is None or state.val_sums[lvl] is None:
            # Zero-weight Kuhn vertex filtering: skips ~70% of zero-weight vertices on mmap!
            m_flat, vs_flat = self._mmap_tables[lvl].gather(flat_idx, dev, weights=flat_bw)
            mass = m_flat.reshape(N, P, k)
            val_sum = vs_flat.reshape(N, P, k, v_dim)
        else:
            m_tbl = state.masses[lvl]
            v_tbl = state.val_sums[lvl]
            assert m_tbl is not None and v_tbl is not None
            mass = m_tbl[flat_idx].reshape(N, P, k)
            raw_vs = v_tbl[flat_idx]
            sc_tbl = state.val_scales[lvl] if lvl < len(state.val_scales) else None
            if raw_vs.dtype == torch.uint8 and sc_tbl is not None:
                val_sum = dequantize_int4_rows(raw_vs, sc_tbl[flat_idx], v_dim).reshape(N, P, k, v_dim)
            elif raw_vs.dtype == torch.int8 and sc_tbl is not None:
                val_sum = (raw_vs.float() * sc_tbl[flat_idx].float().unsqueeze(-1)).reshape(N, P, k, v_dim)
            else:
                val_sum = raw_vs.reshape(N, P, k, v_dim).float()

        occ = mass / (mass + float(self.config.alpha))
        val_mean = val_sum / mass.clamp(min=1e-6).unsqueeze(-1)

        path_val = torch.einsum("npk,npkm->npm", bary_w * occ, val_mean) * scale
        level_val = path_val.mean(dim=1)

        path_occ = (bary_w * occ).sum(dim=-1)
        mean_occ = path_occ.mean(dim=-1)
        safe_path_sqrt = torch.where(
            path_occ > 0.0,
            path_occ.clamp(min=1e-12).sqrt(),
            torch.zeros_like(path_occ),
        )
        path_consensus = (safe_path_sqrt.mean(dim=-1)) ** 2
        return level_val, path_val, mean_occ, path_occ, path_consensus

    def read(
        self,
        keys: torch.Tensor,
        *,
        state: LatticeMemoryState | None = None,
        return_details: bool = True,
        sparse_leaves: list[tuple[int, torch.Tensor, torch.Tensor]] | None = None,
        sparse_overlay: SparseLatticeOverlay | None = None,
    ) -> LatticeReadout:
        """Closed-loop state-carrying neural walk read across all L levels & P superposed paths."""
        if keys.shape[-1] != self.config.key_dim:
            raise ValueError(f"Expected keys.shape[-1] == {self.config.key_dim}, got {keys.shape[-1]}")
        lead_shape = keys.shape[:-1]
        flat_keys = keys.reshape(-1, self.config.key_dim)
        N = flat_keys.shape[0]
        P = self.config.num_paths
        dev = flat_keys.device
        st = self.current_state() if state is None else state
        alpha = float(self.config.alpha)
        can_early_exit = (
            self.config.early_exit_threshold > 0.0
            and (not self.training)
            and (not torch.is_grad_enabled())
            and (dev.type not in ("tpu", "xla"))
            and (not torch.compiler.is_compiling())
        )

        with _disable_autocast(dev):
            h_q, base_logits = self.router.encode_key_context(flat_keys)
            q_ctx = self.walker.project_query(h_q)

            scratchpad = torch.zeros((N, P, self.walker.scratchpad_dim), dtype=torch.float32, device=dev)
            target_state = torch.zeros((N, P, self.config.value_dim), dtype=torch.float32, device=dev)
            rem_budget = torch.ones((N, P), dtype=torch.float32, device=dev)
            total_val = torch.zeros((N, self.config.value_dim), dtype=torch.float32, device=dev)
            path_occ_acc = torch.zeros((N, P), dtype=torch.float32, device=dev)
            occ_acc = torch.zeros(N, dtype=torch.float32, device=dev)
            cons_acc = torch.zeros(N, dtype=torch.float32, device=dev)
            lvl_vals: list[torch.Tensor] = []
            lvl_confs: list[torch.Tensor] = []
            walk_pos_list: list[torch.Tensor] = []
            u_curr: torch.Tensor | None = None
            levels_executed = 0

            for lvl in range(self.num_levels):
                p_l, u_curr, _ = self.router.step_at_level(
                    base_logits[:, :, lvl, :], lvl, u_curr, scratchpad
                )
                walk_pos_list.append(p_l)
                slot_idx, bary_w = self._kuhn_rank_level(p_l, lvl)
                _, pv_raw, lo, po, lc = self._read_level_from_state(
                    lvl, slot_idx, bary_w, st, sparse_leaves=sparse_leaves, sparse_overlay=sparse_overlay
                )
                scratchpad, target_state, _, lv, halt_step = self.walker.step_level(
                    lvl, pv_raw, po, scratchpad, target_state, q_ctx, alpha, rem_budget=rem_budget
                )
                rem_budget = rem_budget * (1.0 - halt_step)
                halted_prob = (1.0 - rem_budget).mean(dim=-1)
                total_val = total_val + lv
                path_occ_acc = path_occ_acc + po
                occ_acc = occ_acc + lo
                cons_acc = cons_acc + lc
                levels_executed += 1
                if return_details:
                    lvl_vals.append(lv.reshape(*lead_shape, self.config.value_dim))
                    lvl_confs.append(lc.reshape(*lead_shape))

                if (
                    can_early_exit
                    and (lvl + 1 < self.num_levels)
                    and N > 0
                    and bool((halted_prob >= self.config.early_exit_threshold).all().item())
                ):
                    z_v = torch.zeros((*lead_shape, self.config.value_dim), dtype=torch.float32, device=dev)
                    z_c = torch.zeros(lead_shape, dtype=torch.float32, device=dev)
                    for _ in range(lvl + 1, self.num_levels):
                        walk_pos_list.append(p_l)
                        if return_details:
                            lvl_vals.append(z_v)
                            lvl_confs.append(z_c)
                    break

            denom_l = float(max(levels_executed, 1))
            mean_occ = occ_acc / denom_l
            confidence = (cons_acc / denom_l).clamp(0.0, 1.0)
            path_confs = (path_occ_acc / denom_l).clamp(0.0, 1.0)
            scratchpad_out = self.walker.pool_paths(scratchpad, path_confs, alpha)
            walks = torch.stack(walk_pos_list, dim=-2)

        out_dtype = keys.dtype if keys.is_floating_point() else torch.float32
        return LatticeReadout(
            values=total_val.to(out_dtype).reshape(*lead_shape, self.config.value_dim),
            confidence=confidence.reshape(*lead_shape),
            occupancy=mean_occ.reshape(*lead_shape),
            level_values=[lv.to(out_dtype) for lv in lvl_vals],
            path_values=(
                target_state.to(out_dtype).reshape(*lead_shape, P, self.config.value_dim) if return_details else None
            ),
            level_confidences=(torch.stack(lvl_confs, dim=-1) if return_details and lvl_confs else None),
            path_confidences=(path_confs.reshape(*lead_shape, P) if return_details else None),
            router_paths=walks.reshape(*lead_shape, P, self.num_levels, self.config.simplex_dim),
            scratchpad=(
                scratchpad_out.to(out_dtype).reshape(*lead_shape, self.walker.scratchpad_dim)
                if return_details
                else None
            ),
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
        level_range: tuple[int, int] | None = None,  # (start_lvl, end_lvl) exclusive for 2-pass corpus build!
        freeze_nav_levels: int | None = None,
    ) -> LatticeMemoryState:
        """Single-pass top-down closed-loop residual write along all P curved walks."""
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
        dev = flat_k.device
        w_sample = (
            torch.ones(N, dtype=torch.float32, device=dev)
            if weights is None
            else weights.reshape(N).float().clamp(min=0.0)
        )
        start_lvl, end_lvl = (0, self.num_levels) if level_range is None else level_range
        eff_freeze = self.config.freeze_nav_levels if freeze_nav_levels is None else max(0, int(freeze_nav_levels))
        alpha = float(self.config.alpha)

        ctx = nullcontext() if differentiable else torch.no_grad()
        with ctx, _disable_autocast(dev):
            h_q, base_logits = self.router.encode_key_context(flat_k)
            q_ctx = self.walker.project_query(h_q)
            P = self.config.num_paths
            k = self.config.simplex_dim
            residual = flat_v.float()
            scratchpad = torch.zeros((N, P, self.walker.scratchpad_dim), dtype=torch.float32, device=dev)
            target_state = torch.zeros((N, P, self.config.value_dim), dtype=torch.float32, device=dev)
            rem_budget = torch.ones((N, P), dtype=torch.float32, device=dev)
            u_curr: torch.Tensor | None = None

            new_masses: list[torch.Tensor | None] = []
            new_val_sums: list[torch.Tensor | None] = []
            new_scales: list[torch.Tensor | None] = []

            for lvl in range(self.num_levels):
                v_dim = self.config.level_value_dim(lvl)
                p_l, u_curr, _ = self.router.step_at_level(
                    base_logits[:, :, lvl, :], lvl, u_curr, scratchpad
                )
                slot_idx, bary_w = self._kuhn_rank_level(p_l, lvl)

                # Frozen shallow prefix (Pass 2 or locked navigation tier): read existing level & subtract residual!
                nav_locked = (
                    lvl < eff_freeze
                    and base.masses[lvl] is not None
                    and bool((base.masses[lvl] > 1e-6).any().item())
                )
                if lvl < start_lvl or lvl >= end_lvl or nav_locked:
                    new_masses.append(base.masses[lvl])
                    new_val_sums.append(base.val_sums[lvl])
                    new_scales.append(base.val_scales[lvl] if lvl < len(base.val_scales) else None)
                    if lvl < start_lvl or (nav_locked and lvl + 1 < end_lvl):
                        _, pv_raw, _, po, _ = self._read_level_from_state(lvl, slot_idx, bary_w, base)
                        scratchpad, target_state, _, pred_l, halt_step = self.walker.step_level(
                            lvl, pv_raw, po, scratchpad, target_state, q_ctx, alpha, rem_budget=rem_budget
                        )
                        rem_budget = rem_budget * (1.0 - halt_step)
                        residual = residual - pred_l
                    continue

                res_l = self.walker.project_level_write(lvl, residual)
                size = self.table_sizes[lvl]
                decay = float(self.config.level_decays[lvl]) if apply_decay else 1.0
                touch_w = bary_w * w_sample[:, None, None]
                flat_idx = slot_idx.reshape(-1)
                flat_tw = touch_w.reshape(-1)

                if self.is_level_offloaded(lvl):
                    r_exp = res_l[:, None, None, :].expand(N, P, k, v_dim).reshape(-1, v_dim)
                    m_flat, vs_flat = self._mmap_tables[lvl].scatter_update(
                        flat_idx, flat_tw, flat_tw.unsqueeze(-1) * r_exp, decay=decay
                    )
                    new_masses.append(None)
                    new_val_sums.append(None)
                    new_scales.append(None)
                    if lvl + 1 < end_lvl:
                        mass_u = m_flat.reshape(N, P, k)
                        val_u = vs_flat.reshape(N, P, k, v_dim)
                        occ_u = mass_u / (mass_u + alpha)
                        val_mean = val_u / mass_u.clamp(min=1e-6).unsqueeze(-1)
                        po = (bary_w * occ_u).sum(dim=-1)
                        pv_raw = torch.einsum("npk,npkm->npm", bary_w * occ_u, val_mean) * self.level_scales()[lvl]
                        scratchpad, target_state, _, pred_l, halt_step = self.walker.step_level(
                            lvl, pv_raw, po, scratchpad, target_state, q_ctx, alpha, rem_budget=rem_budget
                        )
                        rem_budget = rem_budget * (1.0 - halt_step)
                        residual = residual - pred_l
                    continue

                base_m = base.masses[lvl]
                base_v = base.val_sums[lvl]
                assert base_m is not None and base_v is not None
                base_sc = base.val_scales[lvl] if lvl < len(base.val_scales) else None

                if not differentiable:
                    # Non-differentiable fast sparse clone: never requantizes untouched rows and matches write()!
                    m_new = base_m.float().clone()
                    v_new = base_v.clone()
                    sc_new = None if base_sc is None else base_sc.float().clone()
                    if decay < 1.0:
                        m_new.mul_(decay)
                        if sc_new is not None:
                            sc_new.mul_(decay)
                        else:
                            v_new.mul_(decay)

                    nz_pos = torch.nonzero(flat_tw > 1e-12, as_tuple=False).squeeze(-1)
                    if nz_pos.numel() > 0:
                        act_idx = flat_idx[nz_pos]
                        act_tw = flat_tw[nz_pos]
                        sup_ids = torch.div(nz_pos, P * k, rounding_mode="floor")
                        uniq_idx, inv = torch.unique(act_idx, return_inverse=True)
                        u_len = uniq_idx.numel()
                        agg_dm = torch.zeros(u_len, dtype=torch.float32, device=dev).scatter_add(0, inv, act_tw)
                        order = torch.argsort(inv)
                        counts = torch.bincount(inv, minlength=u_len)
                        offsets = torch.zeros(u_len, dtype=torch.int64, device=dev)
                        if u_len > 1:
                            offsets[1:] = torch.cumsum(counts[:-1], dim=0)
                        agg_dv = F.embedding_bag(
                            sup_ids[order], res_l, offsets=offsets, mode="sum", per_sample_weights=act_tw[order]
                        )

                        old_m_u = m_new[uniq_idx]
                        raw_old_u = v_new[uniq_idx]
                        if raw_old_u.dtype == torch.uint8 and sc_new is not None:
                            old_v_u = dequantize_int4_rows(raw_old_u, sc_new[uniq_idx], v_dim)
                        elif raw_old_u.dtype == torch.int8 and sc_new is not None:
                            old_v_u = raw_old_u.float() * sc_new[uniq_idx].unsqueeze(-1)
                        else:
                            old_v_u = raw_old_u.float()

                        upd_m = old_m_u + agg_dm
                        upd_v = old_v_u + agg_dv
                        m_new[uniq_idx] = upd_m
                        if self.config.is_int4:
                            q, sc = quantize_int4_rows(upd_v)
                            v_new[uniq_idx] = q
                            if sc_new is None:
                                sc_new = torch.ones(size, dtype=torch.float32, device=dev)
                            sc_new[uniq_idx] = sc
                        elif self.config.is_int8:
                            q, sc = _quantize_int8_rows(upd_v)
                            v_new[uniq_idx] = q
                            if sc_new is None:
                                sc_new = torch.ones(size, dtype=torch.float32, device=dev)
                            sc_new[uniq_idx] = sc
                        else:
                            v_new[uniq_idx] = upd_v.to(v_new.dtype)

                    new_masses.append(m_new)
                    new_val_sums.append(v_new)
                    new_scales.append(sc_new)
                    if lvl + 1 < end_lvl:
                        lvl_state = LatticeMemoryState(
                            masses=tuple(new_masses), val_sums=tuple(new_val_sums), val_scales=tuple(new_scales)
                        )
                        _, pv_raw, _, po, _ = self._read_level_from_state(lvl, slot_idx, bary_w, lvl_state)
                        scratchpad, target_state, _, pred_l, halt_step = self.walker.step_level(
                            lvl, pv_raw, po, scratchpad, target_state, q_ctx, alpha, rem_budget=rem_budget
                        )
                        rem_budget = rem_budget * (1.0 - halt_step)
                        residual = residual - pred_l
                    continue

                r_exp = res_l[:, None, None, :].expand(N, P, k, v_dim).reshape(-1, v_dim)
                m_old = base_m.float() * decay
                if base_v.dtype == torch.uint8 and base_sc is not None:
                    vs_old = dequantize_int4_rows(base_v, base_sc, v_dim) * decay
                elif base_v.dtype == torch.int8 and base_sc is not None:
                    vs_old = base_v.float() * base_sc.float().unsqueeze(-1) * decay
                else:
                    vs_old = base_v.float() * decay

                dm = torch.zeros(size, dtype=torch.float32, device=dev).scatter_add(0, flat_idx, flat_tw)
                dvs = torch.zeros((size, v_dim), dtype=torch.float32, device=dev).scatter_add(
                    0, flat_idx.unsqueeze(-1).expand(-1, v_dim), flat_tw.unsqueeze(-1) * r_exp
                )

                m_new = m_old + dm
                vs_new = vs_old + dvs

                new_masses.append(m_new)
                new_val_sums.append(vs_new)
                new_scales.append(None)

                if lvl + 1 < end_lvl:
                    lvl_state = LatticeMemoryState(
                        masses=tuple(new_masses), val_sums=tuple(new_val_sums), val_scales=tuple(new_scales)
                    )
                    _, pv_raw, _, po, _ = self._read_level_from_state(lvl, slot_idx, bary_w, lvl_state)
                    scratchpad, target_state, _, pred_l, halt_step = self.walker.step_level(
                        lvl, pv_raw, po, scratchpad, target_state, q_ctx, alpha, rem_budget=rem_budget
                    )
                    rem_budget = rem_budget * (1.0 - halt_step)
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
        level_range: tuple[int, int] | None = None,
        freeze_nav_levels: int | None = None,
    ) -> None:
        """Sparse in-place online closed-loop top-down residual write (ZERO full-table copy!)."""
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
            return
        dev = flat_k.device
        w_sample = (
            torch.ones(N, dtype=torch.float32, device=dev)
            if weights is None
            else weights.reshape(N).float().clamp(min=0.0)
        )
        start_lvl, end_lvl = (0, self.num_levels) if level_range is None else level_range
        eff_freeze = self.config.freeze_nav_levels if freeze_nav_levels is None else max(0, int(freeze_nav_levels))
        P = self.config.num_paths
        k = self.config.simplex_dim
        alpha = float(self.config.alpha)
        st = self.current_state()

        with _disable_autocast(dev):
            h_q, base_logits = self.router.encode_key_context(flat_k)
            q_ctx = self.walker.project_query(h_q)
            residual = flat_v.float()
            scratchpad = torch.zeros((N, P, self.walker.scratchpad_dim), dtype=torch.float32, device=dev)
            target_state = torch.zeros((N, P, self.config.value_dim), dtype=torch.float32, device=dev)
            rem_budget = torch.ones((N, P), dtype=torch.float32, device=dev)
            u_curr: torch.Tensor | None = None
            scales = self.level_scales()
            n_bags = N * P

            for lvl in range(self.num_levels):
                v_dim = self.config.level_value_dim(lvl)
                p_l, u_curr, _ = self.router.step_at_level(
                    base_logits[:, :, lvl, :], lvl, u_curr, scratchpad
                )
                slot_idx, bary_w = self._kuhn_rank_level(p_l, lvl)

                nav_locked = lvl < eff_freeze and self._is_level_populated(lvl)
                if lvl < start_lvl or lvl >= end_lvl or nav_locked:
                    if lvl < start_lvl or (nav_locked and lvl + 1 < end_lvl):
                        _, pv_raw, _, po, _ = self._read_level_from_state(lvl, slot_idx, bary_w, st)
                        scratchpad, target_state, _, pred_l, halt_step = self.walker.step_level(
                            lvl, pv_raw, po, scratchpad, target_state, q_ctx, alpha, rem_budget=rem_budget
                        )
                        rem_budget = rem_budget * (1.0 - halt_step)
                        residual = residual - pred_l
                    continue

                res_l = self.walker.project_level_write(lvl, residual)
                decay = float(self.config.level_decays[lvl]) if apply_decay else 1.0
                touch_w = bary_w * w_sample[:, None, None]
                flat_idx = slot_idx.reshape(-1)
                flat_tw = touch_w.reshape(-1)

                if self.is_level_offloaded(lvl):
                    tbl = self._mmap_tables[lvl]
                    if decay < 1.0:
                        tbl.apply_decay(decay)
                    nz_pos = torch.nonzero(flat_tw > 1e-12, as_tuple=False).squeeze(-1)
                    tbl.last_nonzero_vertex_frac = float(nz_pos.numel()) / max(flat_idx.numel(), 1)
                    if nz_pos.numel() > 0:
                        act_idx = flat_idx[nz_pos]
                        act_tw = flat_tw[nz_pos]
                        sup_ids = torch.div(nz_pos, P * k, rounding_mode="floor")
                        uniq_idx, inv = torch.unique(act_idx, return_inverse=True)
                        u_len = uniq_idx.numel()
                        agg_dm = torch.zeros(u_len, dtype=torch.float32, device=dev).scatter_add(0, inv, act_tw)
                        order = torch.argsort(inv)
                        counts = torch.bincount(inv, minlength=u_len)
                        offsets = torch.zeros(u_len, dtype=torch.int64, device=dev)
                        if u_len > 1:
                            offsets[1:] = torch.cumsum(counts[:-1], dim=0)
                        agg_dv = F.embedding_bag(
                            sup_ids[order], res_l, offsets=offsets, mode="sum", per_sample_weights=act_tw[order]
                        )
                        uniq_np = uniq_idx.detach().cpu().numpy()
                        old_m, old_v = tbl._read_unique(uniq_np, dev)
                        new_m = old_m + agg_dm
                        new_v = old_v + agg_dv
                        need_pred = lvl + 1 < end_lvl
                        v_eff = tbl._write_unique(uniq_np, new_m, new_v, return_dequant=need_pred)
                        if need_pred:
                            assert v_eff is not None
                            occ_u = new_m / (new_m + alpha)
                            act_bw = bary_w.reshape(-1)[nz_pos]
                            act_occ_w = act_bw * occ_u[inv]
                            act_ew = act_occ_w / new_m[inv].clamp(min=1e-6)
                            bag_ids = torch.div(nz_pos, k, rounding_mode="floor")
                            b_counts = torch.bincount(bag_ids, minlength=n_bags)
                            b_offsets = torch.zeros(n_bags, dtype=torch.int64, device=dev)
                            if n_bags > 1:
                                b_offsets[1:] = torch.cumsum(b_counts[:-1], dim=0)
                            po = torch.zeros(n_bags, dtype=torch.float32, device=dev).scatter_add(
                                0, bag_ids, act_occ_w
                            ).reshape(N, P)
                            pv_raw = (
                                F.embedding_bag(inv, v_eff, offsets=b_offsets, mode="sum", per_sample_weights=act_ew)
                                .reshape(N, P, v_dim)
                                * scales[lvl]
                            )
                            scratchpad, target_state, _, pred_l, halt_step = self.walker.step_level(
                                lvl, pv_raw, po, scratchpad, target_state, q_ctx, alpha, rem_budget=rem_budget
                            )
                            rem_budget = rem_budget * (1.0 - halt_step)
                            residual = residual - pred_l
                    continue

                m_tbl = self.mass_table(lvl)
                v_tbl = self.val_sum_table(lvl)
                sc_tbl = self.val_scale_table(lvl)
                if decay < 1.0:
                    m_tbl.mul_(decay)
                    if sc_tbl is not None:
                        sc_tbl.mul_(decay)
                    else:
                        v_tbl.mul_(decay)

                nz_pos = torch.nonzero(flat_tw > 1e-12, as_tuple=False).squeeze(-1)
                if nz_pos.numel() == 0:
                    continue

                act_idx = flat_idx[nz_pos]
                act_tw = flat_tw[nz_pos]
                sup_ids = torch.div(nz_pos, P * k, rounding_mode="floor")
                uniq_idx, inv = torch.unique(act_idx, return_inverse=True)
                u_len = uniq_idx.numel()

                agg_dm = torch.zeros(u_len, dtype=torch.float32, device=dev).scatter_add(0, inv, act_tw)
                order = torch.argsort(inv)
                counts = torch.bincount(inv, minlength=u_len)
                offsets = torch.zeros(u_len, dtype=torch.int64, device=dev)
                if u_len > 1:
                    offsets[1:] = torch.cumsum(counts[:-1], dim=0)
                agg_dv = F.embedding_bag(
                    sup_ids[order], res_l, offsets=offsets, mode="sum", per_sample_weights=act_tw[order]
                )

                old_m = m_tbl[uniq_idx].float()
                raw_old_v = v_tbl[uniq_idx]
                if raw_old_v.dtype == torch.uint8 and sc_tbl is not None:
                    old_v = dequantize_int4_rows(raw_old_v, sc_tbl[uniq_idx], v_dim)
                elif raw_old_v.dtype == torch.int8 and sc_tbl is not None:
                    old_v = raw_old_v.float() * sc_tbl[uniq_idx].float().unsqueeze(-1)
                else:
                    old_v = raw_old_v.float()

                new_m = old_m + agg_dm
                new_v = old_v + agg_dv
                m_tbl[uniq_idx] = new_m
                if self.config.is_int4:
                    q, sc = quantize_int4_rows(new_v)
                    v_tbl[uniq_idx] = q
                    assert sc_tbl is not None
                    sc_tbl[uniq_idx] = sc
                    v_eff = dequantize_int4_rows(q, sc, v_dim) if lvl + 1 < end_lvl else new_v
                elif self.config.is_int8:
                    q, sc = _quantize_int8_rows(new_v)
                    v_tbl[uniq_idx] = q
                    assert sc_tbl is not None
                    sc_tbl[uniq_idx] = sc
                    v_eff = (q.float() * sc.unsqueeze(-1)) if lvl + 1 < end_lvl else new_v
                else:
                    v_store = new_v.to(self.storage_dtype)
                    v_tbl[uniq_idx] = v_store
                    v_eff = v_store.float() if lvl + 1 < end_lvl else new_v

                if lvl + 1 < end_lvl:
                    occ_u = new_m / (new_m + alpha)
                    act_bw = bary_w.reshape(-1)[nz_pos]
                    act_occ_w = act_bw * occ_u[inv]
                    act_ew = act_occ_w / new_m[inv].clamp(min=1e-6)
                    bag_ids = torch.div(nz_pos, k, rounding_mode="floor")
                    b_counts = torch.bincount(bag_ids, minlength=n_bags)
                    b_offsets = torch.zeros(n_bags, dtype=torch.int64, device=dev)
                    if n_bags > 1:
                        b_offsets[1:] = torch.cumsum(b_counts[:-1], dim=0)
                    po = torch.zeros(n_bags, dtype=torch.float32, device=dev).scatter_add(
                        0, bag_ids, act_occ_w
                    ).reshape(N, P)
                    pv_raw = (
                        F.embedding_bag(inv, v_eff, offsets=b_offsets, mode="sum", per_sample_weights=act_ew)
                        .reshape(N, P, v_dim)
                        * scales[lvl]
                    )
                    scratchpad, target_state, _, pred_l, halt_step = self.walker.step_level(
                        lvl, pv_raw, po, scratchpad, target_state, q_ctx, alpha, rem_budget=rem_budget
                    )
                    rem_budget = rem_budget * (1.0 - halt_step)
                    residual = residual - pred_l

    @torch.no_grad()
    def write_two_pass(
        self,
        batches: Iterable[tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]],
        *,
        coarse_levels: int | None = None,
        clear_first: bool = True,
    ) -> None:
        """2-Pass O(N) streaming corpus build eliminating coarse-drift mismatch at 10M+ facts (10B-100B+ scale).

        Pass 1 streams all batches into shallow levels ``[0, coarse_levels)`` so corpus-wide coarse
        priors converge; Pass 2 freezes shallow levels and writes exact converged residuals into fine
        levels ``[coarse_levels, L)`` (including disk-backed mmap layers!).
        """
        batch_list = list(batches)
        if clear_first:
            self.clear()
        split = max(1, min(self.num_levels - 1, self.num_levels // 2 if coarse_levels is None else int(coarse_levels)))
        for item in batch_list:
            k, v = item[0], item[1]
            w = item[2] if len(item) > 2 else None
            self.write(k, v, weights=w, level_range=(0, split))
        if split < self.num_levels:
            for item in batch_list:
                k, v = item[0], item[1]
                w = item[2] if len(item) > 2 else None
                self.write(k, v, weights=w, level_range=(split, self.num_levels))

    def write_sparse_overlay(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        weights: torch.Tensor | None = None,
        base_state: LatticeMemoryState | None = None,
        differentiable: bool = True,
    ) -> SparseLatticeOverlay:
        """Build an O(U) differentiable sparse batch overlay on top of any 1B-100B+ lattice table."""
        if keys.shape[-1] != self.config.key_dim:
            raise ValueError(f"Expected keys.shape[-1] == {self.config.key_dim}, got {keys.shape[-1]}")
        if values.shape[-1] != self.config.value_dim:
            raise ValueError(f"Expected values.shape[-1] == {self.config.value_dim}, got {values.shape[-1]}")
        flat_k = keys.reshape(-1, self.config.key_dim)
        flat_v = values.reshape(-1, self.config.value_dim)
        if flat_k.shape[0] != flat_v.shape[0]:
            raise ValueError(f"Mismatched key/value batch size: {flat_k.shape[0]} vs {flat_v.shape[0]}")
        N = flat_k.shape[0]
        dev = flat_k.device
        if N == 0:
            empty_i = torch.empty(0, dtype=torch.int64, device=dev)
            empty_m = torch.empty(0, dtype=torch.float32, device=dev)
            return SparseLatticeOverlay(
                sorted_ids=tuple(empty_i for _ in range(self.num_levels)),
                delta_masses=tuple(empty_m for _ in range(self.num_levels)),
                delta_val_sums=tuple(
                    torch.empty((0, self.config.level_value_dim(i)), dtype=torch.float32, device=dev)
                    for i in range(self.num_levels)
                ),
            )

        base = self.current_state() if base_state is None else base_state
        w_sample = (
            torch.ones(N, dtype=torch.float32, device=dev)
            if weights is None
            else weights.reshape(N).float().clamp(min=0.0)
        )
        P = self.config.num_paths
        k = self.config.simplex_dim
        ctx = nullcontext() if differentiable else torch.no_grad()

        sorted_ids_list: list[torch.Tensor] = []
        dm_list: list[torch.Tensor] = []
        dv_list: list[torch.Tensor] = []

        with ctx, _disable_autocast(dev):
            h_q, base_logits = self.router.encode_key_context(flat_k)
            q_ctx = self.walker.project_query(h_q)
            residual = flat_v.float()
            scratchpad = torch.zeros((N, P, self.walker.scratchpad_dim), dtype=torch.float32, device=dev)
            target_state = torch.zeros((N, P, self.config.value_dim), dtype=torch.float32, device=dev)
            rem_budget = torch.ones((N, P), dtype=torch.float32, device=dev)
            u_curr: torch.Tensor | None = None
            scales = self.level_scales()
            alpha = float(self.config.alpha)
            n_bags = N * P

            for lvl in range(self.num_levels):
                v_dim = self.config.level_value_dim(lvl)
                p_l, u_curr, _ = self.router.step_at_level(
                    base_logits[:, :, lvl, :], lvl, u_curr, scratchpad
                )
                slot_idx, bary_w = self._kuhn_rank_level(p_l, lvl)
                touch_w = bary_w * w_sample[:, None, None]
                flat_idx = slot_idx.reshape(-1)
                flat_tw = touch_w.reshape(-1)
                nz_pos = torch.nonzero(flat_tw.detach() > 1e-12, as_tuple=False).squeeze(-1)
                if nz_pos.numel() == 0:
                    sorted_ids_list.append(torch.empty(0, dtype=torch.int64, device=dev))
                    dm_list.append(torch.empty(0, dtype=torch.float32, device=dev))
                    dv_list.append(torch.empty((0, v_dim), dtype=torch.float32, device=dev))
                    continue

                res_l = self.walker.project_level_write(lvl, residual)
                act_idx = flat_idx[nz_pos]
                act_tw = flat_tw[nz_pos]
                sup_ids = torch.div(nz_pos, P * k, rounding_mode="floor")
                uniq_idx, inv = torch.unique(act_idx, sorted=True, return_inverse=True)
                u_len = uniq_idx.numel()

                agg_dm = torch.zeros(u_len, dtype=torch.float32, device=dev).scatter_add(0, inv, act_tw)
                order = torch.argsort(inv)
                counts = torch.bincount(inv, minlength=u_len)
                offsets = torch.zeros(u_len, dtype=torch.int64, device=dev)
                if u_len > 1:
                    offsets[1:] = torch.cumsum(counts[:-1], dim=0)
                agg_dv = F.embedding_bag(
                    sup_ids[order], res_l, offsets=offsets, mode="sum", per_sample_weights=act_tw[order]
                )
                sorted_ids_list.append(uniq_idx)
                dm_list.append(agg_dm)
                dv_list.append(agg_dv)

                if lvl + 1 < self.num_levels:
                    bg_m_u, bg_v_u = self._read_unique_from_state(lvl, uniq_idx, base)
                    tot_m_u = bg_m_u + agg_dm
                    tot_v_u = bg_v_u + agg_dv
                    occ_u = tot_m_u / (tot_m_u + alpha)
                    val_mean_u = tot_v_u / tot_m_u.clamp(min=1e-6).unsqueeze(-1)
                    act_bw = bary_w.reshape(-1)[nz_pos]
                    act_ew = act_bw * occ_u[inv]
                    bag_ids = torch.div(nz_pos, k, rounding_mode="floor")
                    b_counts = torch.bincount(bag_ids, minlength=n_bags)
                    b_offsets = torch.zeros(n_bags, dtype=torch.int64, device=dev)
                    if n_bags > 1:
                        b_offsets[1:] = torch.cumsum(b_counts[:-1], dim=0)
                    po = torch.zeros(n_bags, dtype=torch.float32, device=dev).scatter_add(
                        0, bag_ids, act_ew
                    ).reshape(N, P)
                    pv_raw = (
                        F.embedding_bag(inv, val_mean_u, offsets=b_offsets, mode="sum", per_sample_weights=act_ew)
                        .reshape(N, P, v_dim)
                        * scales[lvl]
                    )
                    scratchpad, target_state, _, pred_l, halt_step = self.walker.step_level(
                        lvl, pv_raw, po, scratchpad, target_state, q_ctx, alpha, rem_budget=rem_budget
                    )
                    rem_budget = rem_budget * (1.0 - halt_step)
                    residual = residual - pred_l

        return SparseLatticeOverlay(
            sorted_ids=tuple(sorted_ids_list),
            delta_masses=tuple(dm_list),
            delta_val_sums=tuple(dv_list),
        )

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
        factors = tuple(float(d) for d in decays) if decays is not None else tuple(self.config.level_decays or ())
        if len(factors) != self.num_levels:
            raise ValueError(f"Expected {self.num_levels} decay factors, got {len(factors)}")
        for lvl, dec in enumerate(factors):
            if dec < 0.0:
                raise ValueError(f"Decay factor must be non-negative, got {dec} at level {lvl}")
            if dec < 1.0:
                if self.is_level_offloaded(lvl):
                    self._mmap_tables[lvl].apply_decay(dec)
                    continue
                self.mass_table(lvl).mul_(dec)
                if self.config.is_int8 or self.config.is_int4:
                    sc = self.val_scale_table(lvl)
                    assert sc is not None
                    sc.mul_(dec)
                else:
                    self.val_sum_table(lvl).mul_(dec)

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
            "neural_walker": True,
            "scratchpad_dim": self.walker.scratchpad_dim,
            "num_node_facets": self.walker.num_node_facets,
            "level_value_dims": list(self.level_dims),
            "freeze_nav_levels": self.config.freeze_nav_levels,
            "nav_logit_bound": self.config.nav_logit_bound,
            "early_exit_threshold": self.config.early_exit_threshold,
            "router_hidden_dim": self.router.hidden_dim,
            "router_num_layers": self.config.router_num_layers,
            "table_sizes": list(self.table_sizes),
            "offloaded_depths": [d for i, d in enumerate(self.depths) if self.is_level_offloaded(i)],
            "mmap_nonzero_vertex_frac": {
                self.depths[lvl]: tbl.last_nonzero_vertex_frac for lvl, tbl in self._mmap_tables.items()
            },
            "dtype": self.config.dtype,
            "active_slots_by_depth": counts,
            "load_factors_by_depth": loads,
            "total_slots": total_slots,
            "active_slots": active_slots,
            "deep_table_load_factor": loads[self.depths[-1]],
            "total_value_params": sum(sz * self.config.level_value_dim(i) for i, sz in enumerate(self.table_sizes)),
            "active_value_params": sum(
                counts[d] * self.config.level_value_dim(i) for i, d in enumerate(self.depths)
            ),
        }

    def retrieve_bank(
        self,
        query_keys: torch.Tensor,
        *,
        ngram_order: int = 1,
        mode: str = "rich",  # "rich" (K = L + P scale & walk slots) | "levels" (K = L) | "sum" (K = 1)
        state: LatticeMemoryState | None = None,
        sparse_leaves: list[tuple[int, torch.Tensor, torch.Tensor]] | None = None,
        sparse_overlay: SparseLatticeOverlay | None = None,
    ) -> RetrievedBank:
        """Return a ``RetrievedBank`` for downstream cross-attention (default: rich ``K = L + P`` neighborhood!)."""
        out = self.read(
            query_keys,
            state=state,
            return_details=(mode != "sum"),
            sparse_leaves=sparse_leaves,
            sparse_overlay=sparse_overlay,
        )
        k_norm = F.normalize(query_keys.float(), dim=-1, eps=1e-6).to(query_keys.dtype)

        if mode == "rich_sum":
            payloads, scores = out.rich_slots(include_sum=True)
            depths_vec = torch.tensor(
                [float(self.depths[-1]), *self.depths, *([self.depths[-1]] * self.config.num_paths)],
                dtype=torch.float32,
                device=query_keys.device,
            )
        elif mode == "rich":
            payloads, scores = out.rich_slots(include_sum=False)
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

    def retrieve_multi_query_bank(
        self,
        multi_queries: torch.Tensor,  # (..., Q, key_dim)
        *,
        ngram_order: int = 1,
        mode: str = "rich",
        state: LatticeMemoryState | None = None,
        sparse_leaves: list[tuple[int, torch.Tensor, torch.Tensor]] | None = None,
        sparse_overlay: SparseLatticeOverlay | None = None,
    ) -> RetrievedBank:
        """Vectorized multi-query retrieval: flattens Q specialized queries into ``Q * K`` rich slots!"""
        if multi_queries.ndim < 3:
            raise ValueError(f"Expected multi_queries shape (..., Q, key_dim), got {tuple(multi_queries.shape)}")
        lead_shape = multi_queries.shape[:-2]
        Q = multi_queries.shape[-2]
        flat_q = multi_queries.reshape(-1, self.config.key_dim)
        bank = self.retrieve_bank(
            flat_q,
            ngram_order=ngram_order,
            mode=mode,
            state=state,
            sparse_leaves=sparse_leaves,
            sparse_overlay=sparse_overlay,
        )
        # bank tensors have shape (1, N*Q, K, ...) -> reshape to (*lead_shape, Q*K, ...)
        K = bank.shared_payloads.shape[-2]
        QK = Q * K
        keys_r = bank.keys_r.squeeze(0).reshape(*lead_shape, QK, self.config.key_dim)
        scores = bank.scores.squeeze(0).reshape(*lead_shape, QK)
        payloads = bank.shared_payloads.squeeze(0).reshape(*lead_shape, QK, self.config.value_dim)
        valid = bank.valid_mask.squeeze(0).reshape(*lead_shape, QK)
        slot_depths = bank.slot_depths.squeeze(0).reshape(*lead_shape, QK) if bank.slot_depths is not None else None
        if len(lead_shape) == 1:
            keys_r = keys_r.unsqueeze(0)
            scores = scores.unsqueeze(0)
            payloads = payloads.unsqueeze(0)
            valid = valid.unsqueeze(0)
            if slot_depths is not None:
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
        shared_walker = (
            LatticeValueWalker(self.config, router_hidden_dim=shared_router.hidden_dim)
            if shared_router is not None
            else None
        )
        self.banks = nn.ModuleDict(
            {
                str(order): DifferentiableLatticeMemory(
                    self.config, router=shared_router, walker=shared_walker
                )
                for order in self.orders
            }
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
        lvl_confs = out.level_confidences
        path_confs = out.path_confidences
        scratchpad = out.scratchpad
        for ov, w in zip(self.overlays, self.overlay_weights):
            ov_out = ov.read(keys, **kwargs)
            total_val = total_val + float(w) * ov_out.values
            max_conf = torch.maximum(max_conf, ov_out.confidence)
            max_occ = torch.maximum(max_occ, ov_out.occupancy)
            if lvl_vals and len(ov_out.level_values) == len(lvl_vals):
                lvl_vals = [a + float(w) * b for a, b in zip(lvl_vals, ov_out.level_values)]
            if path_vals is not None and ov_out.path_values is not None:
                path_vals = path_vals + float(w) * ov_out.path_values
            if lvl_confs is not None and ov_out.level_confidences is not None:
                lvl_confs = torch.maximum(lvl_confs, ov_out.level_confidences)
            if path_confs is not None and ov_out.path_confidences is not None:
                path_confs = torch.maximum(path_confs, ov_out.path_confidences)
            if scratchpad is not None and ov_out.scratchpad is not None:
                scratchpad = scratchpad + float(w) * ov_out.scratchpad
        return LatticeReadout(
            values=total_val,
            confidence=max_conf,
            occupancy=max_occ,
            level_values=lvl_vals,
            path_values=path_vals,
            level_confidences=lvl_confs,
            path_confidences=path_confs,
            router_paths=out.router_paths,
            scratchpad=scratchpad,
        )


@torch.no_grad()
def promote_delta_into(
    base: DifferentiableLatticeMemory, delta: DifferentiableLatticeMemory, *, weight: float = 1.0
) -> DifferentiableLatticeMemory:
    """Analytically fold an overlay/delta lattice into ``base`` via DAG pushdown merge."""
    from lattice_memory.merger import _merge_into

    return _merge_into(base, base, delta, weight_a=1.0, weight_b=weight, pushdown=True)
