"""Analytical dyadic pushdown + optional zero-init Residual Learned Merger for Lattice Memory v4.

1. ``merge_memories`` / ``merge_many`` (exact analytical base):
   Exploits the exact algebraic coordinates of every dense lattice depth (``combinatorial_unrank``)
   to merge shared nodes by mass-weighted average and push any coarse shift ``V_A - V_M`` down to
   A's populated children at the next finer depth via exact Kuhn barycentric weights.
   Streams level-by-level over sparse active rows so peak RAM stays O(active_slots_per_level * m)
   (never allocating full dense fp32 tables across all levels) and supports fp32/bf16/fp16/int8/int4/mmap.
2. ``ResidualLatticeMerger`` (optional trained residual corrector on top of analytical pushdown):
   ``M_merged = analytical_pushdown(A, B) + g_phi(A, B)``, with ``g_phi`` zero-initialized!
   Guarantees exact analytical quality at step 0, and focuses learned capacity strictly on genuine
   collisions where both A and B overlap at the same node (especially the finest depth where no
   finer level exists for pushdown).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from lattice_memory.core import (
    DifferentiableLatticeMemory,
    LatticeMemoryState,
    combinatorial_unrank,
    kuhn_barycentric_triangulate,
)

__all__ = [
    "MergeDiagnostics",
    "ResidualLatticeMerger",
    "merge_memories",
    "merge_many",
    "merge_mass_weighted",
]


@dataclass(frozen=True)
class MergeDiagnostics:
    active_slots_a: int
    active_slots_b: int
    active_slots_merged: int
    pushed_levels: int


@dataclass
class _SparseLevelMerge:
    lvl: int
    union_idx: torch.Tensor  # (U,) sorted int64
    mm_u: torch.Tensor  # (U,) fp32
    vm_u: torch.Tensor  # (U, m) fp32
    ov_idx: torch.Tensor  # (O,) sorted int64 where both m_a > 1e-6 and m_b > 1e-6
    ma_ov: torch.Tensor  # (O,) fp32
    va_ov: torch.Tensor  # (O, m) fp32
    mb_ov: torch.Tensor  # (O,) fp32
    vb_ov: torch.Tensor  # (O, m) fp32
    mm_ov: torch.Tensor  # (O,) fp32
    vm_ov: torch.Tensor  # (O, m) fp32


def _sparse_lookup_1d(sorted_keys: torch.Tensor, values: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    if sorted_keys.numel() == 0:
        return torch.zeros(query.shape, dtype=values.dtype, device=query.device)
    pos = torch.searchsorted(sorted_keys, query).clamp(max=sorted_keys.numel() - 1)
    hit = sorted_keys[pos] == query
    return torch.where(hit, values[pos], torch.zeros_like(values[pos]))


def _sparse_push_delta_to_children(
    mem: DifferentiableLatticeMemory,
    parent_lvl: int,
    child_lvl: int,
    delta_idx: torch.Tensor,  # (O,) sorted int64
    delta_vals: torch.Tensor,  # (O, m) fp32
    parent_idx: torch.Tensor,  # (P_act,) sorted int64
    parent_mass: torch.Tensor,  # (P_act,) fp32
    child_idx: torch.Tensor,  # (A,) sorted int64
    child_mass: torch.Tensor,  # (A,) fp32
    *,
    alpha: float,
    parent_scale: float,
    child_scale: float,
    chunk_size: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Push sparse coarse shift ``(delta_idx, delta_vals)`` to populated children at ``child_lvl``.

    Chunked and fused via ``F.embedding_bag`` so ZERO ``(A, k, m)`` or dense ``(C_parent, m)``
    tensor is ever materialized!
    """
    dev = child_mass.device
    v_dim = mem.config.value_dim
    if delta_idx.numel() == 0 or child_idx.numel() == 0:
        return (
            torch.empty((0,), dtype=torch.int64, device=dev),
            torch.empty((0, v_dim), dtype=torch.float32, device=dev),
        )

    d_child = mem.depths[child_lvl]
    d_parent = mem.depths[parent_lvl]
    parent_size = mem.table_sizes[parent_lvl]
    k = mem.config.simplex_dim
    eye = torch.eye(k, dtype=torch.int64, device=dev) if d_child == d_parent + 1 else None

    out_idx_parts: list[torch.Tensor] = []
    out_val_parts: list[torch.Tensor] = []
    n_child = int(child_idx.numel())
    denom_scale = max(float(child_scale), 1e-4)

    for start in range(0, n_child, chunk_size):
        end = min(start + chunk_size, n_child)
        c_idx = child_idx[start:end]
        m_c = child_mass[start:end]
        C = int(c_idx.numel())
        coords = combinatorial_unrank(c_idx, d_child, k, mem._binom)  # (C, k)

        if d_child == d_parent + 1:
            assert eye is not None
            parent_coords = (coords.unsqueeze(1) - eye.unsqueeze(0)).clamp(min=0)  # (C, k, k)
            valid_edge = (coords > 0).float()  # (C, k)
            parent_slots = mem._level_indices(parent_coords, parent_lvl).clamp(0, parent_size - 1)
            src_pm = _sparse_lookup_1d(parent_idx, parent_mass, parent_slots) * valid_edge
            pm_sum = src_pm.sum(dim=-1, keepdim=True)
            has_pop = (pm_sum > 1e-6).float()
            w_pop = src_pm / pm_sum.clamp(min=1e-6)
            w_unif = coords.float() / float(d_child)
            parent_w = has_pop * w_pop + (1.0 - has_pop) * w_unif
        else:
            p_child = coords.float() / float(max(d_child, 1))
            parent_verts, parent_w = kuhn_barycentric_triangulate(p_child, d_parent)  # (C, k, k), (C, k)
            parent_slots = mem._level_indices(parent_verts, parent_lvl)  # (C, k)

        pos = torch.searchsorted(delta_idx, parent_slots).clamp(max=delta_idx.numel() - 1)
        hit = delta_idx[pos] == parent_slots
        if not bool(hit.any().item()):
            continue

        hit_pos = torch.nonzero(hit.reshape(-1), as_tuple=False).squeeze(-1)
        hit_delta_row = pos.reshape(-1)[hit_pos]
        hit_w = parent_w.reshape(-1)[hit_pos]
        chunk_rows = torch.div(hit_pos, k, rounding_mode="floor")
        counts = torch.bincount(chunk_rows, minlength=C)
        offsets = torch.zeros(C, dtype=torch.int64, device=dev)
        if C > 1:
            offsets[1:] = torch.cumsum(counts[:-1], dim=0)
        shift = (
            F.embedding_bag(hit_delta_row, delta_vals, offsets=offsets, mode="sum", per_sample_weights=hit_w)
            * float(parent_scale)
        )
        nz_row = counts > 0
        m_c_nz = m_c[nz_row]
        occ_c = (m_c_nz / (m_c_nz + float(alpha))).clamp(min=0.50)
        val_delta = shift[nz_row] / (occ_c.unsqueeze(-1) * denom_scale)
        out_idx_parts.append(c_idx[nz_row])
        out_val_parts.append(m_c_nz.unsqueeze(-1) * val_delta)

    if not out_idx_parts:
        return (
            torch.empty((0,), dtype=torch.int64, device=dev),
            torch.empty((0, v_dim), dtype=torch.float32, device=dev),
        )
    if len(out_idx_parts) == 1:
        return out_idx_parts[0], out_val_parts[0]
    return torch.cat(out_idx_parts, dim=0), torch.cat(out_val_parts, dim=0)


def _iter_analytical_merge_levels(
    mem_a: DifferentiableLatticeMemory,
    mem_b: DifferentiableLatticeMemory,
    *,
    weight_a: float = 1.0,
    weight_b: float = 1.0,
    pushdown: bool = True,
    device: torch.device | None = None,
) -> Iterator[_SparseLevelMerge]:
    """Stream sparse level-by-level analytical merge with O(active_per_level * m) peak RAM."""
    if mem_a.depths != mem_b.depths or mem_a.table_sizes != mem_b.table_sizes:
        raise ValueError("merge_memories requires matching depths and table_sizes")
    if mem_a.config.value_dim != mem_b.config.value_dim:
        raise ValueError(
            f"merge_memories requires matching value_dim ({mem_a.config.value_dim} vs {mem_b.config.value_dim})"
        )
    wa = float(weight_a)
    wb = float(weight_b)
    if wa < 0.0 or wb < 0.0:
        raise ValueError(f"merge weights must be non-negative, got weight_a={wa}, weight_b={wb}")

    dev = device or mem_a.level_logits.device
    v_dim = mem_a.config.value_dim
    alpha = float(mem_a.config.alpha)
    scales = mem_a.level_scales().detach().float()

    push_idx_a = torch.empty((0,), dtype=torch.int64, device=dev)
    push_val_a = torch.empty((0, v_dim), dtype=torch.float32, device=dev)
    push_idx_b = torch.empty((0,), dtype=torch.int64, device=dev)
    push_val_b = torch.empty((0, v_dim), dtype=torch.float32, device=dev)

    for lvl in range(mem_a.num_levels):
        idx_a = mem_a.active_indices(lvl, eps=0.0, device=dev) if wa > 0.0 else torch.empty((0,), dtype=torch.int64, device=dev)
        idx_b = mem_b.active_indices(lvl, eps=0.0, device=dev) if wb > 0.0 else torch.empty((0,), dtype=torch.int64, device=dev)
        ma_act, va_act = mem_a.read_rows_fp32(lvl, idx_a, device=dev)
        mb_act, vb_act = mem_b.read_rows_fp32(lvl, idx_b, device=dev)
        if wa != 1.0 and idx_a.numel() > 0:
            ma_act = ma_act * wa
            va_act = va_act * wa
        if wb != 1.0 and idx_b.numel() > 0:
            mb_act = mb_act * wb
            vb_act = vb_act * wb

        if push_idx_a.numel() > 0 and idx_a.numel() > 0:
            pa = torch.searchsorted(idx_a, push_idx_a)
            va_act = va_act.clone()
            va_act[pa] = va_act[pa] + push_val_a
        if push_idx_b.numel() > 0 and idx_b.numel() > 0:
            pb = torch.searchsorted(idx_b, push_idx_b)
            vb_act = vb_act.clone()
            vb_act[pb] = vb_act[pb] + push_val_b

        if idx_a.numel() == 0 and idx_b.numel() == 0:
            empty_i = torch.empty((0,), dtype=torch.int64, device=dev)
            empty_m = torch.empty((0,), dtype=torch.float32, device=dev)
            empty_v = torch.empty((0, v_dim), dtype=torch.float32, device=dev)
            push_idx_a, push_val_a = empty_i, empty_v
            push_idx_b, push_val_b = empty_i, empty_v
            yield _SparseLevelMerge(
                lvl=lvl,
                union_idx=empty_i,
                mm_u=empty_m,
                vm_u=empty_v,
                ov_idx=empty_i,
                ma_ov=empty_m,
                va_ov=empty_v,
                mb_ov=empty_m,
                vb_ov=empty_v,
                mm_ov=empty_m,
                vm_ov=empty_v,
            )
            continue

        if idx_b.numel() == 0:
            union_idx, mm_u, vm_u = idx_a, ma_act, va_act
            has_overlap = False
        elif idx_a.numel() == 0:
            union_idx, mm_u, vm_u = idx_b, mb_act, vb_act
            has_overlap = False
        else:
            union_idx = torch.unique(torch.cat([idx_a, idx_b], dim=0), sorted=True)
            U = int(union_idx.numel())
            pos_a = torch.searchsorted(union_idx, idx_a)
            pos_b = torch.searchsorted(union_idx, idx_b)
            mm_u = torch.zeros(U, dtype=torch.float32, device=dev)
            vm_u = torch.zeros((U, v_dim), dtype=torch.float32, device=dev)
            mm_u.index_add_(0, pos_a, ma_act)
            mm_u.index_add_(0, pos_b, mb_act)
            vm_u.index_add_(0, pos_a, va_act)
            vm_u.index_add_(0, pos_b, vb_act)
            has_overlap = (int(idx_a.numel()) + int(idx_b.numel())) > U

        if has_overlap:
            in_a = torch.zeros(union_idx.numel(), dtype=torch.bool, device=dev)
            in_b = torch.zeros(union_idx.numel(), dtype=torch.bool, device=dev)
            in_a[pos_a] = True
            in_b[pos_b] = True
            ov_u_mask = in_a & in_b
            ov_all_idx = union_idx[ov_u_mask]
            ov_pos_a = torch.searchsorted(idx_a, ov_all_idx)
            ov_pos_b = torch.searchsorted(idx_b, ov_all_idx)
            ma_ov_all = ma_act[ov_pos_a]
            va_ov_all = va_act[ov_pos_a]
            mb_ov_all = mb_act[ov_pos_b]
            vb_ov_all = vb_act[ov_pos_b]
            mm_ov_all = mm_u[ov_u_mask]
            vm_ov_all = vm_u[ov_u_mask]

            strict_ov = (ma_ov_all > 1e-6) & (mb_ov_all > 1e-6)
            ov_idx = ov_all_idx[strict_ov]
            ma_ov = ma_ov_all[strict_ov]
            va_ov = va_ov_all[strict_ov]
            mb_ov = mb_ov_all[strict_ov]
            vb_ov = vb_ov_all[strict_ov]
            mm_ov = mm_ov_all[strict_ov]
            vm_ov = vm_ov_all[strict_ov]
        else:
            ov_all_idx = torch.empty((0,), dtype=torch.int64, device=dev)
            ov_idx = ov_all_idx
            ma_ov = torch.empty((0,), dtype=torch.float32, device=dev)
            va_ov = torch.empty((0, v_dim), dtype=torch.float32, device=dev)
            mb_ov = ma_ov
            vb_ov = va_ov
            mm_ov = ma_ov
            vm_ov = va_ov

        # Compute pushdown to lvl + 1 BEFORE yielding (and before caller can overwrite out == mem_a at lvl)!
        next_push_idx_a = torch.empty((0,), dtype=torch.int64, device=dev)
        next_push_val_a = torch.empty((0, v_dim), dtype=torch.float32, device=dev)
        next_push_idx_b = torch.empty((0,), dtype=torch.int64, device=dev)
        next_push_val_b = torch.empty((0, v_dim), dtype=torch.float32, device=dev)

        if pushdown and has_overlap and lvl + 1 < mem_a.num_levels:
            occ_a = ma_ov_all / (ma_ov_all + alpha)
            occ_b = mb_ov_all / (mb_ov_all + alpha)
            occ_m = mm_ov_all / (mm_ov_all + alpha)
            eff_a = (occ_a / ma_ov_all.clamp(min=1e-6)).unsqueeze(-1) * va_ov_all
            eff_b = (occ_b / mb_ov_all.clamp(min=1e-6)).unsqueeze(-1) * vb_ov_all
            eff_m = (occ_m / mm_ov_all.clamp(min=1e-6)).unsqueeze(-1) * vm_ov_all

            da_mask = ma_ov_all > 1e-6
            db_mask = mb_ov_all > 1e-6
            da_idx = ov_all_idx[da_mask]
            da_vals = eff_a[da_mask] - eff_m[da_mask]
            db_idx = ov_all_idx[db_mask]
            db_vals = eff_b[db_mask] - eff_m[db_mask]

            p_scale = float(scales[lvl].item())
            c_scale = float(scales[lvl + 1].item())

            if da_idx.numel() > 0:
                c_idx_a = mem_a.active_indices(lvl + 1, eps=1e-6 / max(wa, 1e-12), device=dev)
                if c_idx_a.numel() > 0:
                    c_m_a, _ = mem_a.read_rows_fp32(lvl + 1, c_idx_a, device=dev)
                    c_m_a = c_m_a * wa
                    keep = c_m_a > 1e-6
                    c_idx_a = c_idx_a[keep]
                    c_m_a = c_m_a[keep]
                    next_push_idx_a, next_push_val_a = _sparse_push_delta_to_children(
                        mem_a, lvl, lvl + 1, da_idx, da_vals, idx_a, ma_act, c_idx_a, c_m_a,
                        alpha=alpha, parent_scale=p_scale, child_scale=c_scale,
                    )
            if db_idx.numel() > 0:
                c_idx_b = mem_b.active_indices(lvl + 1, eps=1e-6 / max(wb, 1e-12), device=dev)
                if c_idx_b.numel() > 0:
                    c_m_b, _ = mem_b.read_rows_fp32(lvl + 1, c_idx_b, device=dev)
                    c_m_b = c_m_b * wb
                    keep = c_m_b > 1e-6
                    c_idx_b = c_idx_b[keep]
                    c_m_b = c_m_b[keep]
                    next_push_idx_b, next_push_val_b = _sparse_push_delta_to_children(
                        mem_a, lvl, lvl + 1, db_idx, db_vals, idx_b, mb_act, c_idx_b, c_m_b,
                        alpha=alpha, parent_scale=p_scale, child_scale=c_scale,
                    )

        push_idx_a, push_val_a = next_push_idx_a, next_push_val_a
        push_idx_b, push_val_b = next_push_idx_b, next_push_val_b

        yield _SparseLevelMerge(
            lvl=lvl,
            union_idx=union_idx,
            mm_u=mm_u,
            vm_u=vm_u,
            ov_idx=ov_idx,
            ma_ov=ma_ov,
            va_ov=va_ov,
            mb_ov=mb_ov,
            vb_ov=vb_ov,
            mm_ov=mm_ov,
            vm_ov=vm_ov,
        )


@torch.no_grad()
def _merge_into(
    out: DifferentiableLatticeMemory,
    mem_a: DifferentiableLatticeMemory,
    mem_b: DifferentiableLatticeMemory,
    *,
    weight_a: float = 1.0,
    weight_b: float = 1.0,
    pushdown: bool = True,
) -> DifferentiableLatticeMemory:
    """Stream level-by-level analytical merge directly into ``out`` (safe even when ``out is mem_a``)."""
    in_place_a = out is mem_a
    in_place_b = out is mem_b
    for res in _iter_analytical_merge_levels(
        mem_a, mem_b, weight_a=weight_a, weight_b=weight_b, pushdown=pushdown
    ):
        lvl = res.lvl
        if (in_place_a and weight_a == 0.0) or (in_place_b and weight_b == 0.0):
            # Clear stale slots not in union_idx when scaling an in-place source to 0
            old_active = out.active_indices(lvl, eps=0.0, device=res.union_idx.device)
            if old_active.numel() > 0:
                if res.union_idx.numel() == 0:
                    out.clear_rows(lvl, old_active)
                else:
                    pos = torch.searchsorted(res.union_idx, old_active).clamp(max=res.union_idx.numel() - 1)
                    stale = old_active[res.union_idx[pos] != old_active]
                    if stale.numel() > 0:
                        out.clear_rows(lvl, stale)
        if res.union_idx.numel() > 0:
            out.write_rows_fp32(lvl, res.union_idx, res.mm_u, res.vm_u)
    return out


@torch.no_grad()
def merge_memories(
    mem_a: DifferentiableLatticeMemory,
    mem_b: DifferentiableLatticeMemory,
    *,
    weight_a: float = 1.0,
    weight_b: float = 1.0,
    pushdown: bool = True,
) -> DifferentiableLatticeMemory:
    """Analytically merge two opaque shared graded lattices with coarse-to-fine residual pushdown."""
    out = mem_a.clone_detached(blank=True)
    return _merge_into(out, mem_a, mem_b, weight_a=weight_a, weight_b=weight_b, pushdown=pushdown)


@torch.no_grad()
def merge_mass_weighted(
    mem_a: DifferentiableLatticeMemory,
    mem_b: DifferentiableLatticeMemory,
    *,
    weight_a: float = 1.0,
    weight_b: float = 1.0,
) -> DifferentiableLatticeMemory:
    """Mass-weighted average baseline without coarse-to-fine pushdown."""
    return merge_memories(mem_a, mem_b, weight_a=weight_a, weight_b=weight_b, pushdown=False)


@torch.no_grad()
def merge_many(
    memories: Sequence[DifferentiableLatticeMemory],
    *,
    weights: Sequence[float] | None = None,
    pushdown: bool = True,
) -> DifferentiableLatticeMemory:
    """Balanced O(log N)-depth pairwise analytical merge of N opaque shared graded lattices."""
    if not memories:
        raise ValueError("merge_many requires at least one memory")
    ws = [1.0] * len(memories) if weights is None else [float(w) for w in weights]
    if len(ws) != len(memories):
        raise ValueError(f"weights length ({len(ws)}) must match memories length ({len(memories)})")
    if any(w < 0.0 for w in ws):
        raise ValueError(f"merge_many weights must be non-negative, got {ws}")
    if len(memories) == 1:
        if ws[0] == 1.0:
            return memories[0].clone_detached()
        out = memories[0].clone_detached(blank=True)
        w = ws[0]
        if w > 0.0:
            for lvl in range(out.num_levels):
                idx = memories[0].active_indices(lvl, eps=0.0)
                if idx.numel() > 0:
                    m_u, v_u = memories[0].read_rows_fp32(lvl, idx)
                    out.write_rows_fp32(lvl, idx, m_u * w, v_u * w)
        return out

    items: list[tuple[DifferentiableLatticeMemory, float]] = list(zip(memories, ws))
    while len(items) > 1:
        nxt: list[tuple[DifferentiableLatticeMemory, float]] = []
        for i in range(0, len(items), 2):
            if i + 1 < len(items):
                (ma, wa), (mb, wb) = items[i], items[i + 1]
                nxt.append((merge_memories(ma, mb, weight_a=wa, weight_b=wb, pushdown=pushdown), 1.0))
            else:
                nxt.append(items[i])
        items = nxt
    return items[0][0]


class ResidualLatticeMerger(nn.Module):
    """Zero-initialized learned residual corrector ON TOP OF exact analytical dyadic pushdown.

    Computes ``M_merged = analytical_pushdown(A, B) + g_phi(V_A, V_B, V_base, log_m_A, log_m_B, level)``
    strictly on overlapping nodes where both A and B are populated (``m_A > 0 & m_B > 0``).
    At initialization ``g_phi == 0`` identically, so it can only improve upon exact analytical merging
    when trained on colliding finest-level facts or long chained compactions.
    """

    def __init__(self, value_dim: int, num_levels: int = 5, hidden_dim: int = 256) -> None:
        super().__init__()
        self.value_dim = int(value_dim)
        self.num_levels = int(num_levels)
        self.level_emb = nn.Embedding(max(num_levels, 1), 16)
        in_dim = 3 * self.value_dim + 2 + 16
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.value_dim),
        )
        # Strict zero-init on output projection -> exact identity over analytical pushdown at step 0!
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _compute_overlap_delta(self, res: _SparseLevelMerge, dev: torch.device) -> torch.Tensor:
        va_mean = res.va_ov / res.ma_ov.clamp(min=1e-6).unsqueeze(-1)
        vb_mean = res.vb_ov / res.mb_ov.clamp(min=1e-6).unsqueeze(-1)
        vm_mean = res.vm_ov / res.mm_ov.clamp(min=1e-6).unsqueeze(-1)
        log_ma = torch.log1p(res.ma_ov).unsqueeze(-1)
        log_mb = torch.log1p(res.mb_ov).unsqueeze(-1)
        lvl_idx = torch.full((res.ov_idx.numel(),), min(res.lvl, self.num_levels - 1), dtype=torch.long, device=dev)
        feats = torch.cat([va_mean, vb_mean, vm_mean, log_ma, log_mb, self.level_emb(lvl_idx)], dim=-1)
        return self.net(feats)

    def forward_state(
        self,
        mem_a: DifferentiableLatticeMemory,
        mem_b: DifferentiableLatticeMemory,
        *,
        weight_a: float = 1.0,
        weight_b: float = 1.0,
    ) -> LatticeMemoryState:
        """Return differentiable ``LatticeMemoryState`` combining analytical pushdown + learned residual."""
        out_masses: list[torch.Tensor] = []
        out_vals: list[torch.Tensor] = []
        dev = next(self.parameters()).device
        v_dim = mem_a.config.value_dim

        with torch.no_grad():
            level_results = list(
                _iter_analytical_merge_levels(
                    mem_a, mem_b, weight_a=weight_a, weight_b=weight_b, pushdown=True, device=dev
                )
            )

        for res in level_results:
            size = mem_a.table_sizes[res.lvl]
            m_m = torch.zeros(size, dtype=torch.float32, device=dev)
            v_m = torch.zeros((size, v_dim), dtype=torch.float32, device=dev)
            if res.union_idx.numel() > 0:
                m_m[res.union_idx] = res.mm_u
                v_m[res.union_idx] = res.vm_u
            if res.ov_idx.numel() > 0:
                delta_mean = self._compute_overlap_delta(res, dev)
                # Differentiable scatter update onto overlapping slots only
                v_corr = v_m.index_put((res.ov_idx,), res.vm_ov + res.mm_ov.unsqueeze(-1) * delta_mean)
                out_vals.append(v_corr)
            else:
                out_vals.append(v_m)
            out_masses.append(m_m)

        return LatticeMemoryState(masses=tuple(out_masses), val_sums=tuple(out_vals))

    @torch.no_grad()
    def prepare_overlay_base(
        self,
        mem_a: DifferentiableLatticeMemory,
        mem_b: DifferentiableLatticeMemory,
        *,
        weight_a: float = 1.0,
        weight_b: float = 1.0,
    ) -> tuple[DifferentiableLatticeMemory, list[_SparseLevelMerge]]:
        """Precompute the analytical DAG pushdown base memory & sparse overlap records once.

        Pass the returned ``level_results`` to :meth:`compute_overlay_from_base` across many
        training steps to avoid re-cloning 1B-100B+ tables or re-running analytical pushdown!
        """
        dev = next(self.parameters()).device
        base_mem = mem_a.clone_detached(blank=True)
        level_results = list(
            _iter_analytical_merge_levels(
                mem_a, mem_b, weight_a=weight_a, weight_b=weight_b, pushdown=True, device=dev
            )
        )
        for res in level_results:
            if res.union_idx.numel() > 0:
                base_mem.write_rows_fp32(res.lvl, res.union_idx, res.mm_u, res.vm_u)
        return base_mem, level_results

    def compute_overlay_from_base(
        self,
        level_results: Sequence[_SparseLevelMerge],
    ) -> Any:
        """Build a differentiable O(overlap) ``SparseLatticeOverlay`` from precomputed level records."""
        from lattice_memory.core import SparseLatticeOverlay

        dev = next(self.parameters()).device
        sorted_ids: list[torch.Tensor] = []
        delta_masses: list[torch.Tensor] = []
        delta_val_sums: list[torch.Tensor] = []
        for res in level_results:
            if res.ov_idx.numel() > 0:
                delta_mean = self._compute_overlap_delta(res, dev)
                sorted_ids.append(res.ov_idx)
                delta_masses.append(torch.zeros_like(res.mm_ov))
                delta_val_sums.append(res.mm_ov.unsqueeze(-1) * delta_mean)
            else:
                sorted_ids.append(torch.empty(0, dtype=torch.int64, device=dev))
                delta_masses.append(torch.empty(0, dtype=torch.float32, device=dev))
                delta_val_sums.append(torch.empty((0, self.value_dim), dtype=torch.float32, device=dev))
        return SparseLatticeOverlay(
            sorted_ids=tuple(sorted_ids),
            delta_masses=tuple(delta_masses),
            delta_val_sums=tuple(delta_val_sums),
        )

    def forward_overlay(
        self,
        mem_a: DifferentiableLatticeMemory,
        mem_b: DifferentiableLatticeMemory,
        *,
        weight_a: float = 1.0,
        weight_b: float = 1.0,
    ) -> tuple[DifferentiableLatticeMemory, Any]:
        """O(U) differentiable residual merge returning ``(analytical_base_mem, SparseLatticeOverlay)``.

        Scales ``ResidualLatticeMerger`` training to 1B-100B+ ``int4``/``mmap`` tables in O(overlap nodes) RAM!
        """
        base_mem, level_results = self.prepare_overlay_base(
            mem_a, mem_b, weight_a=weight_a, weight_b=weight_b
        )
        return base_mem, self.compute_overlay_from_base(level_results)

    @torch.no_grad()
    def merge(
        self,
        mem_a: DifferentiableLatticeMemory,
        mem_b: DifferentiableLatticeMemory,
        *,
        weight_a: float = 1.0,
        weight_b: float = 1.0,
    ) -> DifferentiableLatticeMemory:
        """Zero-dense-allocation streaming residual merge (works across fp32/bf16/int8/int4/mmap)."""
        dev = next(self.parameters()).device
        out = mem_a.clone_detached(blank=True)
        for res in _iter_analytical_merge_levels(
            mem_a, mem_b, weight_a=weight_a, weight_b=weight_b, pushdown=True, device=dev
        ):
            if res.union_idx.numel() == 0:
                continue
            vm_u = res.vm_u
            if res.ov_idx.numel() > 0:
                delta_mean = self._compute_overlap_delta(res, dev)
                ov_pos = torch.searchsorted(res.union_idx, res.ov_idx)
                vm_u = vm_u.clone()
                vm_u[ov_pos] = vm_u[ov_pos] + res.mm_ov.unsqueeze(-1) * delta_mean
            out.write_rows_fp32(res.lvl, res.union_idx, res.mm_u, vm_u)
        return out
