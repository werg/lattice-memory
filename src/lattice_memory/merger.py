"""Smart Salience-Preserving DAG Pushdown + Conflict-Aware Neural Merger for Lattice Memory v4.5.

1. ``merge_memories`` / ``merge_many`` (salience-preserving analytical DAG pushdown):
   - Exploits exact algebraic coordinates (``combinatorial_unrank``) to merge shared nodes using
     **per-dimension salience-weighted arbitration** (preserving full amplitude of orthogonal active
     features from Expert A and Expert B instead of halving both under naive averaging!) while
     gracefully falling back to mass weighting on direct collisions.
   - Pushes coarse shifts ``V_A - V_M`` and ``V_B - V_M`` down to A's and B's populated children at
     the next finer depth via exact Kuhn barycentric weights, streaming level-by-level in
     O(active_slots_per_level * m) RAM across fp32/bf16/fp16/int8/int4/mmap.
2. ``ResidualLatticeMerger`` (smart conflict- & DAG-aware neural merger):
   - Encodes full conflict geometry (``V_A``, ``V_B``, ``V_base``, ``|V_A - V_B|``, ``V_A * V_B``,
     ``cos(V_A, V_B)``, norms, mass ratio) + DAG parent-shift & child-availability context through a
     SwiGLU residual network.
   - Predicts per-dimension arbitration shifts, nonlinear collision-resolution deltas, AND node
     mass/confidence recalibration — strictly zero-initialized at step 0 over the analytical base,
     and trainable end-to-end directly through the v4.5 closed-loop neural walker via O(U) overlays!
3. ``calibrate_merged_lattice`` (opaque walker-aware sparse post-merge calibration):
   - Runs fast sparse node-only ``SparseNodeRMSUpdater`` distillation against frozen opaque readouts
     of A and B (using either supplied probe keys or auto-sampled active-region synthetic keys),
     directly repairing any closed-loop navigation or nonlinear FFN interaction shift after merging.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from lattice_memory.core import (
    DifferentiableLatticeMemory,
    LatticeMemoryState,
    SparseNodeRMSUpdater,
    combinatorial_unrank,
    kuhn_barycentric_triangulate,
)

__all__ = [
    "MergeDiagnostics",
    "ResidualLatticeMerger",
    "merge_memories",
    "merge_many",
    "merge_mass_weighted",
    "calibrate_merged_lattice",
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
    parent_shift_a: torch.Tensor  # (O, m) fp32 shift pushed down from lvl-1 into A
    parent_shift_b: torch.Tensor  # (O, m) fp32 shift pushed down from lvl-1 into B
    has_children_a: torch.Tensor  # (O,) fp32 indicator whether A can absorb pushdown at lvl+1
    has_children_b: torch.Tensor  # (O,) fp32 indicator whether B can absorb pushdown at lvl+1
    walker: Any | None = None


def _salience_merge_overlap(
    ma: torch.Tensor,  # (O,)
    va_sum: torch.Tensor,  # (O, m)
    mb: torch.Tensor,  # (O,)
    vb_sum: torch.Tensor,  # (O, m)
) -> torch.Tensor:
    """Salience-preserving per-dimension overlap merge (returns merged val_sum ``mm * vm_mean``).

    On orthogonal/sparse dimensions where one expert is active and the other is near-zero,
    preserves full amplitude instead of halving both experts; on matching or directly opposing
    dimensions, reduces smoothly to exact mass-weighted averaging.
    """
    va_mean = va_sum / ma.clamp(min=1e-6).unsqueeze(-1)
    vb_mean = vb_sum / mb.clamp(min=1e-6).unsqueeze(-1)
    rms = ((va_mean.pow(2) + vb_mean.pow(2)).mean(dim=-1, keepdim=True) * 0.5).clamp(min=1e-8).sqrt()
    eps_sal = 0.15 * rms
    wa_dim = ma.unsqueeze(-1) * (eps_sal + va_mean.abs())
    wb_dim = mb.unsqueeze(-1) * (eps_sal + vb_mean.abs())
    vm_mean = (wa_dim * va_mean + wb_dim * vb_mean) / (wa_dim + wb_dim).clamp(min=1e-8)
    return (ma + mb).unsqueeze(-1) * vm_mean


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
    v_dim_p = mem.config.level_value_dim(parent_lvl)
    v_dim_c = mem.config.level_value_dim(child_lvl)
    if delta_idx.numel() == 0 or child_idx.numel() == 0:
        return (
            torch.empty((0,), dtype=torch.int64, device=dev),
            torch.empty((0, v_dim_c), dtype=torch.float32, device=dev),
        )
    if v_dim_p != v_dim_c:
        delta_vals = mem.walker.project_level_write(
            child_lvl, mem.walker.project_level_read(parent_lvl, delta_vals)
        )
    v_dim = v_dim_c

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
    salience_merge: bool = True,
    device: torch.device | None = None,
) -> Iterator[_SparseLevelMerge]:
    """Stream sparse level-by-level smart salience+pushdown merge with O(active_per_level * m) RAM."""
    if mem_a.depths != mem_b.depths or mem_a.table_sizes != mem_b.table_sizes:
        raise ValueError("merge_memories requires matching depths and table_sizes")
    if mem_a.config.resolved_level_value_dims != mem_b.config.resolved_level_value_dims:
        raise ValueError(
            f"merge_memories requires matching level_value_dims ({mem_a.config.resolved_level_value_dims} vs {mem_b.config.resolved_level_value_dims})"
        )
    wa = float(weight_a)
    wb = float(weight_b)
    if wa < 0.0 or wb < 0.0:
        raise ValueError(f"merge weights must be non-negative, got weight_a={wa}, weight_b={wb}")

    dev = device or mem_a.level_logits.device
    alpha = float(mem_a.config.alpha)
    scales = mem_a.level_scales().detach().float()
    target_w = torch.sigmoid(mem_a.walker.target_level_logits.detach().float()).to(scales.device)
    halt_keep = 1.0 - float(torch.sigmoid(torch.tensor(-4.0)).item())
    rem_at_lvl = torch.tensor(
        [halt_keep**i for i in range(mem_a.num_levels)], dtype=torch.float32, device=scales.device
    )
    eff_scales = scales * target_w * rem_at_lvl
    # Baseline target retention across one level step (matching walker's -3.0 erase-bias prior).
    erase_keep = 1.0 - float(torch.sigmoid(torch.tensor(-3.0)).item())

    v_dim_0 = mem_a.config.level_value_dim(0)
    push_idx_a = torch.empty((0,), dtype=torch.int64, device=dev)
    push_val_a = torch.empty((0, v_dim_0), dtype=torch.float32, device=dev)
    push_idx_b = torch.empty((0,), dtype=torch.int64, device=dev)
    push_val_b = torch.empty((0, v_dim_0), dtype=torch.float32, device=dev)

    for lvl in range(mem_a.num_levels):
        v_dim = mem_a.config.level_value_dim(lvl)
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

        shift_a_mean = torch.zeros_like(va_act)
        shift_b_mean = torch.zeros_like(vb_act)
        if push_idx_a.numel() > 0 and idx_a.numel() > 0:
            pa = torch.searchsorted(idx_a, push_idx_a)
            va_act = va_act.clone()
            va_act[pa] = va_act[pa] + push_val_a
            shift_a_mean[pa] = push_val_a / ma_act[pa].clamp(min=1e-6).unsqueeze(-1)
        if push_idx_b.numel() > 0 and idx_b.numel() > 0:
            pb = torch.searchsorted(idx_b, push_idx_b)
            vb_act = vb_act.clone()
            vb_act[pb] = vb_act[pb] + push_val_b
            shift_b_mean[pb] = push_val_b / mb_act[pb].clamp(min=1e-6).unsqueeze(-1)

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
                parent_shift_a=empty_v,
                parent_shift_b=empty_v,
                has_children_a=empty_m,
                has_children_b=empty_m,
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

            strict_ov = (ma_ov_all > 1e-6) & (mb_ov_all > 1e-6)
            if salience_merge and bool(strict_ov.any().item()):
                sal_vm = _salience_merge_overlap(
                    ma_ov_all[strict_ov], va_ov_all[strict_ov], mb_ov_all[strict_ov], vb_ov_all[strict_ov]
                )
                ov_u_indices = torch.nonzero(ov_u_mask, as_tuple=False).squeeze(-1)
                vm_u[ov_u_indices[strict_ov]] = sal_vm
            vm_ov_all = vm_u[ov_u_mask]

            ov_idx = ov_all_idx[strict_ov]
            ma_ov = ma_ov_all[strict_ov]
            va_ov = va_ov_all[strict_ov]
            mb_ov = mb_ov_all[strict_ov]
            vb_ov = vb_ov_all[strict_ov]
            mm_ov = mm_ov_all[strict_ov]
            vm_ov = vm_ov_all[strict_ov]
            p_shift_a = shift_a_mean[ov_pos_a][strict_ov]
            p_shift_b = shift_b_mean[ov_pos_b][strict_ov]
        else:
            ov_all_idx = torch.empty((0,), dtype=torch.int64, device=dev)
            ov_idx = ov_all_idx
            ma_ov = torch.empty((0,), dtype=torch.float32, device=dev)
            va_ov = torch.empty((0, v_dim), dtype=torch.float32, device=dev)
            mb_ov = ma_ov
            vb_ov = va_ov
            mm_ov = ma_ov
            vm_ov = va_ov
            p_shift_a = va_ov
            p_shift_b = va_ov

        # Compute pushdown to lvl + 1 BEFORE yielding (and before caller can overwrite out == mem_a at lvl)!
        next_push_idx_a = torch.empty((0,), dtype=torch.int64, device=dev)
        next_push_val_a = torch.empty((0, v_dim), dtype=torch.float32, device=dev)
        next_push_idx_b = torch.empty((0,), dtype=torch.int64, device=dev)
        next_push_val_b = torch.empty((0, v_dim), dtype=torch.float32, device=dev)
        can_push_a_flag = 0.0
        can_push_b_flag = 0.0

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

            p_scale = float(eff_scales[lvl].item()) * erase_keep
            c_scale = float(eff_scales[lvl + 1].item())

            if da_idx.numel() > 0:
                c_idx_a = mem_a.active_indices(lvl + 1, eps=1e-6 / max(wa, 1e-12), device=dev)
                if c_idx_a.numel() > 0:
                    c_m_a, _ = mem_a.read_rows_fp32(lvl + 1, c_idx_a, device=dev)
                    c_m_a = c_m_a * wa
                    keep = c_m_a > 1e-6
                    c_idx_a = c_idx_a[keep]
                    c_m_a = c_m_a[keep]
                    if c_idx_a.numel() > 0:
                        can_push_a_flag = 1.0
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
                    if c_idx_b.numel() > 0:
                        can_push_b_flag = 1.0
                        next_push_idx_b, next_push_val_b = _sparse_push_delta_to_children(
                            mem_a, lvl, lvl + 1, db_idx, db_vals, idx_b, mb_act, c_idx_b, c_m_b,
                            alpha=alpha, parent_scale=p_scale, child_scale=c_scale,
                        )

        push_idx_a, push_val_a = next_push_idx_a, next_push_val_a
        push_idx_b, push_val_b = next_push_idx_b, next_push_val_b
        has_ch_a = torch.full((ov_idx.numel(),), can_push_a_flag, dtype=torch.float32, device=dev)
        has_ch_b = torch.full((ov_idx.numel(),), can_push_b_flag, dtype=torch.float32, device=dev)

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
            parent_shift_a=p_shift_a,
            parent_shift_b=p_shift_b,
            has_children_a=has_ch_a,
            has_children_b=has_ch_b,
            walker=mem_a.walker,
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
    salience_merge: bool = True,
) -> DifferentiableLatticeMemory:
    """Stream level-by-level analytical merge directly into ``out`` (safe even when ``out is mem_a``)."""
    in_place_a = out is mem_a
    in_place_b = out is mem_b
    for res in _iter_analytical_merge_levels(
        mem_a,
        mem_b,
        weight_a=weight_a,
        weight_b=weight_b,
        pushdown=pushdown,
        salience_merge=salience_merge,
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
    salience_merge: bool = True,
) -> DifferentiableLatticeMemory:
    """Smart opaque merge of two shared graded lattices with salience arbitration & DAG pushdown."""
    out = mem_a.clone_detached(blank=True)
    return _merge_into(
        out, mem_a, mem_b, weight_a=weight_a, weight_b=weight_b, pushdown=pushdown, salience_merge=salience_merge
    )


@torch.no_grad()
def merge_mass_weighted(
    mem_a: DifferentiableLatticeMemory,
    mem_b: DifferentiableLatticeMemory,
    *,
    weight_a: float = 1.0,
    weight_b: float = 1.0,
) -> DifferentiableLatticeMemory:
    """Naive mass-weighted average baseline without salience arbitration or coarse-to-fine pushdown."""
    return merge_memories(mem_a, mem_b, weight_a=weight_a, weight_b=weight_b, pushdown=False, salience_merge=False)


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
    """Conflict- & DAG-aware neural merger ON TOP OF salience-preserving DAG pushdown (v4.5).

    Encodes rich per-node conflict geometry (``V_A, V_B, V_base, |V_A - V_B|, V_A * V_B, cos(V_A, V_B),
    norms, masses, mass_ratio``) plus DAG parent-shift & child-capacity context through a SwiGLU
    residual backbone to emit THREE structured outputs on overlapping nodes:
      1. Per-dimension A-vs-B arbitration gate ``g_ab`` (interpolates per feature coordinate!),
      2. Nonlinear collision-resolution residual ``delta_v`` (resolves head-on conflicts & walker shift),
      3. Mass/confidence recalibration ``mass_scale = exp(0.7 * tanh(delta_m))``.
    All three output projections are strictly zero-initialized -> exact identity over the smart
    salience+pushdown base at step 0, with immediate non-zero step-1 gradients when trained end-to-end
    through ``DifferentiableLatticeMemory.read()``!
    """

    def __init__(self, value_dim: int, num_levels: int = 5, hidden_dim: int = 256) -> None:
        super().__init__()
        self.value_dim = int(value_dim)
        self.num_levels = int(num_levels)
        self.hidden_dim = int(hidden_dim)
        self.level_emb = nn.Embedding(max(num_levels, 1), 16)
        # 7 vector features (V_A, V_B, V_base, |V_A - V_B|, V_A * V_B, parent_shift_A, parent_shift_B)
        # + 8 geometric/DAG scalars + 16D level embedding
        in_dim = 7 * self.value_dim + 8 + 16
        self.in_norm = nn.LayerNorm(in_dim)
        self.gate_up = nn.Linear(in_dim, 2 * hidden_dim)
        self.res_norm = nn.LayerNorm(hidden_dim)
        self.res_gate_up = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.res_down = nn.Linear(hidden_dim, hidden_dim)
        self.out_norm = nn.LayerNorm(hidden_dim)
        # Three structured zero-initialized heads: per-dim A/B arbitration, nonlinear delta, mass scale
        self.arb_head = nn.Linear(hidden_dim, self.value_dim)
        self.delta_head = nn.Linear(hidden_dim, self.value_dim)
        self.mass_head = nn.Linear(hidden_dim, 1)
        for head in (self.arb_head, self.delta_head, self.mass_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def _compute_overlap_correction(
        self,
        res: _SparseLevelMerge,
        dev: torch.device,
        *,
        walker: Any | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(new_mm_ov [O], new_vm_ov [O, d_l])`` for overlapping nodes at ``res.lvl``."""
        va_raw = res.va_ov / res.ma_ov.clamp(min=1e-6).unsqueeze(-1)
        vb_raw = res.vb_ov / res.mb_ov.clamp(min=1e-6).unsqueeze(-1)
        vm_raw = res.vm_ov / res.mm_ov.clamp(min=1e-6).unsqueeze(-1)
        ps_a_raw = res.parent_shift_a.to(dev)
        ps_b_raw = res.parent_shift_b.to(dev)
        need_proj = walker is not None and int(va_raw.shape[-1]) != self.value_dim
        if need_proj:
            va_mean = walker.project_level_read(res.lvl, va_raw)
            vb_mean = walker.project_level_read(res.lvl, vb_raw)
            vm_mean = walker.project_level_read(res.lvl, vm_raw)
            ps_a = walker.project_level_read(res.lvl, ps_a_raw)
            ps_b = walker.project_level_read(res.lvl, ps_b_raw)
        else:
            va_mean, vb_mean, vm_mean, ps_a, ps_b = va_raw, vb_raw, vm_raw, ps_a_raw, ps_b_raw
        v_diff = va_mean - vb_mean
        v_abs_diff = v_diff.abs()
        v_prod = va_mean * vb_mean
        cos_ab = F.cosine_similarity(va_mean, vb_mean, dim=-1, eps=1e-6).unsqueeze(-1)
        norm_a = torch.log1p(va_mean.norm(dim=-1, keepdim=True))
        norm_b = torch.log1p(vb_mean.norm(dim=-1, keepdim=True))
        log_ma = torch.log1p(res.ma_ov).unsqueeze(-1)
        log_mb = torch.log1p(res.mb_ov).unsqueeze(-1)
        mass_ratio = (res.ma_ov / res.mm_ov.clamp(min=1e-6)).unsqueeze(-1)
        ch_a = res.has_children_a.to(dev).unsqueeze(-1)
        ch_b = res.has_children_b.to(dev).unsqueeze(-1)
        lvl_idx = torch.full((res.ov_idx.numel(),), min(res.lvl, self.num_levels - 1), dtype=torch.long, device=dev)
        feats = torch.cat(
            [
                va_mean,
                vb_mean,
                vm_mean,
                v_abs_diff,
                v_prod,
                ps_a,
                ps_b,
                cos_ab,
                norm_a,
                norm_b,
                log_ma,
                log_mb,
                mass_ratio,
                ch_a,
                ch_b,
                self.level_emb(lvl_idx),
            ],
            dim=-1,
        )
        h_gu = self.gate_up(self.in_norm(feats))
        hg, hu = h_gu.chunk(2, dim=-1)
        h = F.silu(hg) * hu
        r_gu = self.res_gate_up(self.res_norm(h))
        rg, ru = r_gu.chunk(2, dim=-1)
        h = self.out_norm(h + self.res_down(F.silu(rg) * ru))

        # Per-dimension arbitration shift + nonlinear collision delta + mass recalibration
        arb_shift = 0.5 * torch.tanh(self.arb_head(h)) * v_diff
        delta_v = self.delta_head(h)
        mass_scale = torch.exp(0.7 * torch.tanh(self.mass_head(h).squeeze(-1)))
        new_mm = res.mm_ov * mass_scale
        corr_canon = arb_shift + delta_v
        corr_lvl = walker.project_level_write(res.lvl, corr_canon) if need_proj else corr_canon
        new_vm_mean = vm_raw + corr_lvl
        return new_mm, new_mm.unsqueeze(-1) * new_vm_mean

    def forward_state(
        self,
        mem_a: DifferentiableLatticeMemory,
        mem_b: DifferentiableLatticeMemory,
        *,
        weight_a: float = 1.0,
        weight_b: float = 1.0,
    ) -> LatticeMemoryState:
        """Return differentiable ``LatticeMemoryState`` combining salience+pushdown + neural arbitration."""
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
            v_dim_l = mem_a.config.level_value_dim(res.lvl)
            m_m = torch.zeros(size, dtype=torch.float32, device=dev)
            v_m = torch.zeros((size, v_dim_l), dtype=torch.float32, device=dev)
            if res.union_idx.numel() > 0:
                m_m[res.union_idx] = res.mm_u
                v_m[res.union_idx] = res.vm_u
            if res.ov_idx.numel() > 0:
                new_mm, new_vm = self._compute_overlap_correction(res, dev, walker=mem_a.walker)
                m_corr = m_m.index_put((res.ov_idx,), new_mm)
                v_corr = v_m.index_put((res.ov_idx,), new_vm)
                out_masses.append(m_corr)
                out_vals.append(v_corr)
            else:
                out_masses.append(m_m)
                out_vals.append(v_m)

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
        """Precompute the salience+pushdown base memory & sparse overlap records once."""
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
        *,
        walker: Any | None = None,
    ) -> Any:
        """Build a differentiable O(overlap) ``SparseLatticeOverlay`` (both mass & value deltas)."""
        from lattice_memory.core import SparseLatticeOverlay

        dev = next(self.parameters()).device
        sorted_ids: list[torch.Tensor] = []
        delta_masses: list[torch.Tensor] = []
        delta_val_sums: list[torch.Tensor] = []
        for res in level_results:
            v_dim_l = int(res.vm_u.shape[-1])
            if res.ov_idx.numel() > 0:
                eff_walker = walker if walker is not None else res.walker
                new_mm, new_vm = self._compute_overlap_correction(res, dev, walker=eff_walker)
                sorted_ids.append(res.ov_idx)
                delta_masses.append(new_mm - res.mm_ov)
                delta_val_sums.append(new_vm - res.vm_ov)
            else:
                sorted_ids.append(torch.empty(0, dtype=torch.int64, device=dev))
                delta_masses.append(torch.empty(0, dtype=torch.float32, device=dev))
                delta_val_sums.append(torch.empty((0, v_dim_l), dtype=torch.float32, device=dev))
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
        """O(U) differentiable residual merge returning ``(analytical_base_mem, SparseLatticeOverlay)``."""
        base_mem, level_results = self.prepare_overlay_base(
            mem_a, mem_b, weight_a=weight_a, weight_b=weight_b
        )
        return base_mem, self.compute_overlay_from_base(level_results, walker=mem_a.walker)

    @torch.no_grad()
    def merge(
        self,
        mem_a: DifferentiableLatticeMemory,
        mem_b: DifferentiableLatticeMemory,
        *,
        weight_a: float = 1.0,
        weight_b: float = 1.0,
    ) -> DifferentiableLatticeMemory:
        """Zero-dense-allocation streaming smart neural merge (fp32/bf16/int8/int4/mmap)."""
        dev = next(self.parameters()).device
        out = mem_a.clone_detached(blank=True)
        for res in _iter_analytical_merge_levels(
            mem_a, mem_b, weight_a=weight_a, weight_b=weight_b, pushdown=True, device=dev
        ):
            if res.union_idx.numel() == 0:
                continue
            mm_u = res.mm_u
            vm_u = res.vm_u
            if res.ov_idx.numel() > 0:
                new_mm, new_vm = self._compute_overlap_correction(res, dev, walker=mem_a.walker)
                ov_pos = torch.searchsorted(res.union_idx, res.ov_idx)
                mm_u = mm_u.clone()
                vm_u = vm_u.clone()
                mm_u[ov_pos] = new_mm
                vm_u[ov_pos] = new_vm
            out.write_rows_fp32(res.lvl, res.union_idx, mm_u, vm_u)
        return out


def calibrate_merged_lattice(
    merged: DifferentiableLatticeMemory,
    mem_a: DifferentiableLatticeMemory,
    mem_b: DifferentiableLatticeMemory,
    *,
    probe_keys_a: torch.Tensor | None = None,
    probe_keys_b: torch.Tensor | None = None,
    steps: int = 8,
    lr: float = 0.05,
    synthetic_probes: int = 64,
) -> dict[str, float]:
    """Opaque walker-aware sparse post-merge calibration via ``SparseNodeRMSUpdater``.

    Distills frozen readouts of ``mem_a`` and ``mem_b`` straight through the v4.5 closed-loop
    neural walker into ONLY active touched nodes of ``merged`` — repairing any closed-loop
    navigation or nonlinear FFN interaction shift after merging with zero raw training data.
    """
    dev = merged.level_logits.device
    key_dim = merged.config.key_dim

    with torch.no_grad():
        if probe_keys_a is None or probe_keys_b is None:
            gen = torch.Generator(device="cpu").manual_seed(merged.config.seed + 271828)
            cand = F.normalize(torch.randn(max(synthetic_probes * 4, 128), key_dim, generator=gen), dim=-1).to(dev)
            if probe_keys_a is None:
                occ_a = mem_a.read(cand, return_details=False).occupancy
                keep_a = torch.nonzero(occ_a > 0.05, as_tuple=False).squeeze(-1)[:synthetic_probes]
                probe_keys_a = cand[keep_a] if keep_a.numel() > 0 else cand[:0]
            if probe_keys_b is None:
                occ_b = mem_b.read(cand, return_details=False).occupancy
                keep_b = torch.nonzero(occ_b > 0.05, as_tuple=False).squeeze(-1)[:synthetic_probes]
                probe_keys_b = cand[keep_b] if keep_b.numel() > 0 else cand[:0]

        ka = probe_keys_a.to(dev)
        kb = probe_keys_b.to(dev)
        ya = mem_a.read(ka, return_details=False).values.detach().float() if ka.shape[0] > 0 else None
        yb = mem_b.read(kb, return_details=False).values.detach().float() if kb.shape[0] > 0 else None

    if (ya is None or ka.shape[0] == 0) and (yb is None or kb.shape[0] == 0):
        return {"steps": 0.0, "loss_before": 0.0, "loss_after": 0.0}

    updater = SparseNodeRMSUpdater(merged, lr=float(lr), anchor_weight=0.01)
    loss_before: float | None = None
    loss_after = 0.0

    for _ in range(max(1, int(steps))):
        sparse_leaves: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        losses: list[torch.Tensor] = []
        if ya is not None and ka.shape[0] > 0:
            ro_a = merged.read(ka, return_details=False, sparse_leaves=sparse_leaves)
            losses.append(F.mse_loss(ro_a.values.float(), ya))
        if yb is not None and kb.shape[0] > 0:
            ro_b = merged.read(kb, return_details=False, sparse_leaves=sparse_leaves)
            losses.append(F.mse_loss(ro_b.values.float(), yb))
        loss = torch.stack(losses).mean()
        if loss_before is None:
            loss_before = float(loss.item())
        loss.backward()
        updater.step_leaves(sparse_leaves)
        loss_after = float(loss.item())

    return {
        "steps": float(steps),
        "loss_before": float(loss_before if loss_before is not None else 0.0),
        "loss_after": float(loss_after),
    }
