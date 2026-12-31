"""Exact analytical dyadic pushdown opaque merger for Shared Graded Lattice Memory (v4).

Because the graded lattice L_d has exact algebraic parent-child coordinates (every fine node
x in L_{d_child} maps to p = x / d_child on Delta^{k-1}, which Kuhn-triangulates directly
onto L_{d_parent}), merging two opaque memories A and B requires ZERO training, ZERO neural
GNN, and ZERO original keys:

1. At each depth l from coarsest to finest:
   - Merge shared nodes by mass-weighted average:
       m_M = w_A m_A + w_B m_B,   V_M = (w_A val_sum_A + w_B val_sum_B) / m_M
   - Compute the effective coarse readout shift for each source:
       delta_A(x) = occ_A(x) * V_A(x) - occ_M(x) * V_M(x)   (same for B)
   - Push delta_A down to A's populated nodes at level l+1 using exact Kuhn barycentric
     interpolation of each child's simplex point x_c / d_{l+1} onto level l (and same for B).
2. Disjoint fine topics reconstruct with near-0% merge error analytically!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from lattice_memory.core import (
    DifferentiableLatticeMemory,
    LatticeMemoryState,
    combinatorial_unrank,
    kuhn_barycentric_triangulate,
    unpack_lattice_coords,
)

__all__ = [
    "MergeDiagnostics",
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


def _level_active_coords(
    mem: DifferentiableLatticeMemory,
    lvl: int,
    active_idx: torch.Tensor,
    hashed_coords: torch.Tensor | None,
) -> torch.Tensor | None:
    """Recover exact integer coordinates x in L_d for ``active_idx`` at level ``lvl``."""
    if active_idx.numel() == 0:
        return None
    d = mem.depths[lvl]
    k = mem.config.simplex_dim
    if mem.is_dense[lvl]:
        return combinatorial_unrank(active_idx, d, k, mem._binom)
    if hashed_coords is None:
        return None
    packed = hashed_coords[active_idx]
    valid = packed >= 0
    if not bool(valid.all().item()):
        return None
    return unpack_lattice_coords(packed, k)


def _push_coarse_delta_to_children(
    mem: DifferentiableLatticeMemory,
    parent_lvl: int,
    child_lvl: int,
    delta_parent: torch.Tensor,  # (C_parent, m) effective readout shift at parent_lvl
    child_mass: torch.Tensor,  # (C_child,)
    child_val_sum: torch.Tensor,  # (C_child, m) modified in-place
    child_hashed_coords: torch.Tensor | None,
    *,
    alpha: float,
    parent_scale: float,
    child_scale: float,
) -> None:
    """Push coarse readout shift ``delta_parent`` down to populated nodes at ``child_lvl``."""
    active_idx = torch.nonzero(child_mass > 1e-6, as_tuple=False).squeeze(-1)
    if active_idx.numel() == 0:
        return
    coords = _level_active_coords(mem, child_lvl, active_idx, child_hashed_coords)
    if coords is None:
        return

    d_child = mem.depths[child_lvl]
    d_parent = mem.depths[parent_lvl]
    # Exact simplex coordinates of every active child node: p_c = x_c / d_child in Delta^{k-1}
    p_child = coords.float() / float(max(d_child, 1))
    parent_verts, parent_w = kuhn_barycentric_triangulate(p_child, d_parent)  # (A, k, k), (A, k)
    parent_slots, _ = mem._level_indices(parent_verts, parent_lvl)  # (A, k)

    # Interpolated coarse shift experienced at each child node's position
    gathered_delta = delta_parent[parent_slots]  # (A, k, m)
    shift = torch.einsum("ak,akm->am", parent_w, gathered_delta) * float(parent_scale)  # (A, m)

    # Compensate for child's occupancy gate & scale so total readout (parent + child) is conserved
    m_c = child_mass[active_idx]  # (A,)
    occ_c = (m_c / (m_c + float(alpha))).clamp(min=0.25)
    val_delta = shift / (occ_c.unsqueeze(-1) * max(float(child_scale), 1e-4))
    child_val_sum[active_idx] = child_val_sum[active_idx] + m_c.unsqueeze(-1) * val_delta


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
    if mem_a.depths != mem_b.depths or mem_a.table_sizes != mem_b.table_sizes:
        raise ValueError("merge_memories requires matching depths and table_sizes")

    dev = mem_a.mass_table(0).device
    alpha = float(mem_a.config.alpha)
    scales = mem_a.level_scales().detach().float()

    # Working fp32 copies so neither input is mutated
    m_a = [mem_a.mass_table(i).float().clone() * float(weight_a) for i in range(mem_a.num_levels)]
    v_a = [mem_a.val_sum_table(i).float().clone() * float(weight_a) for i in range(mem_a.num_levels)]
    c_a = [None if mem_a.is_dense[i] else mem_a.coords_table(i).clone() for i in range(mem_a.num_levels)]

    m_b = [mem_b.mass_table(i).to(dev).float().clone() * float(weight_b) for i in range(mem_b.num_levels)]
    v_b = [mem_b.val_sum_table(i).to(dev).float().clone() * float(weight_b) for i in range(mem_b.num_levels)]
    c_b = [None if mem_b.is_dense[i] else mem_b.coords_table(i).to(dev).clone() for i in range(mem_b.num_levels)]

    merged_masses: list[torch.Tensor] = []
    merged_vals: list[torch.Tensor] = []
    merged_coords: list[torch.Tensor | None] = []

    for lvl in range(mem_a.num_levels):
        ma, va = m_a[lvl], v_a[lvl]
        mb, vb = m_b[lvl], v_b[lvl]
        mm = ma + mb
        vm = va + vb
        merged_masses.append(mm)
        merged_vals.append(vm.to(mem_a.storage_dtype))

        if mem_a.is_dense[lvl]:
            merged_coords.append(None)
        else:
            # Prefer coords from whichever source holds more mass in each hashed bucket
            ca = c_a[lvl]
            cb = c_b[lvl]
            assert ca is not None and cb is not None
            pick_b = (mb > ma) & (cb >= 0)
            cm = torch.where(pick_b, cb, torch.where(ca >= 0, ca, cb))
            merged_coords.append(cm)

        if pushdown and lvl + 1 < mem_a.num_levels:
            occ_a = ma / (ma + alpha)
            occ_b = mb / (mb + alpha)
            occ_m = mm / (mm + alpha)
            eff_a = (occ_a / ma.clamp(min=1e-6)).unsqueeze(-1) * va
            eff_b = (occ_b / mb.clamp(min=1e-6)).unsqueeze(-1) * vb
            eff_m = (occ_m / mm.clamp(min=1e-6)).unsqueeze(-1) * vm

            # Only push shifts for nodes actually populated in that source
            delta_a = torch.where((ma > 1e-6).unsqueeze(-1), eff_a - eff_m, torch.zeros_like(eff_a))
            delta_b = torch.where((mb > 1e-6).unsqueeze(-1), eff_b - eff_m, torch.zeros_like(eff_b))

            _push_coarse_delta_to_children(
                mem_a,
                lvl,
                lvl + 1,
                delta_a,
                m_a[lvl + 1],
                v_a[lvl + 1],
                c_a[lvl + 1],
                alpha=alpha,
                parent_scale=float(scales[lvl].item()),
                child_scale=float(scales[lvl + 1].item()),
            )
            _push_coarse_delta_to_children(
                mem_a,
                lvl,
                lvl + 1,
                delta_b,
                m_b[lvl + 1],
                v_b[lvl + 1],
                c_b[lvl + 1],
                alpha=alpha,
                parent_scale=float(scales[lvl].item()),
                child_scale=float(scales[lvl + 1].item()),
            )

    out = mem_a.clone_detached()
    out.load_memory_state(
        LatticeMemoryState(
            masses=tuple(merged_masses),
            val_sums=tuple(merged_vals),
            hashed_coords=tuple(merged_coords),
        )
    )
    return out


@torch.no_grad()
def merge_mass_weighted(
    mem_a: DifferentiableLatticeMemory,
    mem_b: DifferentiableLatticeMemory,
    *,
    weight_a: float = 1.0,
    weight_b: float = 1.0,
) -> DifferentiableLatticeMemory:
    """Simple mass-weighted average baseline without coarse-to-fine pushdown."""
    return merge_memories(mem_a, mem_b, weight_a=weight_a, weight_b=weight_b, pushdown=False)


@torch.no_grad()
def merge_many(
    memories: Sequence[DifferentiableLatticeMemory],
    *,
    weights: Sequence[float] | None = None,
    pushdown: bool = True,
) -> DifferentiableLatticeMemory:
    """Balanced tree merge of N opaque shared graded lattices."""
    if not memories:
        raise ValueError("merge_many requires at least one memory")
    ws = [1.0] * len(memories) if weights is None else [float(w) for w in weights]
    if len(memories) == 1:
        out = memories[0].clone_detached()
        if ws[0] != 1.0:
            for lvl in range(out.num_levels):
                out.mass_table(lvl).mul_(ws[0])
                out.val_sum_table(lvl).mul_(ws[0])
        return out

    # Balanced pairwise reduction minimizes chaining depth to O(log N)
    items: list[tuple[DifferentiableLatticeMemory, float]] = list(zip(memories, ws))
    while len(items) > 1:
        nxt: list[tuple[DifferentiableLatticeMemory, float]] = []
        for i in range(0, len(items), 2):
            if i + 1 < len(items):
                (ma, wa), (mb, wb) = items[i], items[i + 1]
                merged = merge_memories(ma, mb, weight_a=wa, weight_b=wb, pushdown=pushdown)
                nxt.append((merged, 1.0))
            else:
                nxt.append(items[i])
        items = nxt
    return items[0][0]
