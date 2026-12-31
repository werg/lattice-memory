"""Opaque Memory Merging for Differentiable Lattice Memory.

Implements:
1. ``build_dyadic_union_graph``: exact vectorized dyadic parent-child sparse topology over
   ``supp(M_A) U supp(M_B)`` using exact packed ``int64`` coordinates (8 bits/dim, ``k <= 8``)
   and exact Kuhn simplex barycentric prolongation weights onto ``L_{d/2}``.
2. ``merge_mass_weighted`` (and ``merge_naive_average``): zero-training analytical precision
   merger with exact combined mass, mass-weighted signatures, Welford/Chan conflict energy, and
   100% lossless preservation on disjoint subtrees.
3. ``VCycleLatticeMerger(nn.Module)``: Bidirectional Multigrid V-Cycle GNN residual merger:
   - Bottom-up coarsening pass (``2^L -> 0``) aggregating subtree occupancy, disjointness,
     conflict energy, and value summaries into exact Kuhn parents at ``d/2``.
   - Top-down prolongation & push-down pass (``0 -> 2^L``) predicting a conflict-gated residual
     on top of ``merge_mass_weighted`` (zero-initialized output heads so step 0 equals the exact
     closed-form baseline) while **explicitly conserving** branch discrepancies
     ``r_out_b(x) = T_b(x) - M_hat(x)`` and routing them down to children at ``2d`` via learned
     conflict-aware edge routing weights.
   - Exact overlap guard: strictly zero residual wherever ``min(c_A, c_B) == 0`` and no incoming
     push-down residual ``r_in`` arrives from an overlapping ancestor.
4. ``ChainedMergeRolloutTrainer``: trains ``VCycleLatticeMerger`` on multi-step chained rollouts
   (``S in [3, 5]``) against exact cumulative PCG ground truth for both synthetic episodes and
   real ``(K, V)`` chunks from an existing Chunky/NatLang KB.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from torch import nn

from lattice_memory.compression import (
    DEFAULT_DYADIC_DEPTHS,
    LatticeHeadTable,
    LatticeLevelTable,
    LatticeState,
    _align_two_levels,
    _check_compatible_lattices,
    _lookup_sorted_coords,
    coerce_lattice_state,
    dyadic_parent_barycentric,
    evaluate_lattice,
    solve_lattice_pcg,
)
from lattice_memory.core import _disable_autocast, _unique_1d_safe

# =============================================================================
# 1. Exact Dyadic Parent-Child Union Graph Topology
# =============================================================================


@dataclass
class DyadicLevelUnion:
    """Aligned union tensors at a single dyadic depth ``d`` over ``supp(M_A) U supp(M_B)``."""

    depth: int
    coords: torch.Tensor  # (N_d,) int64 sorted packed exact coordinates
    val_a: torch.Tensor  # (N_d, D_v) float32
    val_b: torch.Tensor  # (N_d, D_v) float32
    mass_a: torch.Tensor  # (N_d,) float32
    mass_b: torch.Tensor  # (N_d,) float32
    sig_a: torch.Tensor | None  # (N_d, D_s) float32
    sig_b: torch.Tensor | None  # (N_d, D_s) float32
    conf_a: torch.Tensor  # (N_d,) float32
    conf_b: torch.Tensor  # (N_d,) float32
    in_a: torch.Tensor  # (N_d,) bool
    in_b: torch.Tensor  # (N_d,) bool
    overlap_mask: torch.Tensor  # (N_d,) bool  ((mass_a > 0) & (mass_b > 0))

    @property
    def num_nodes(self) -> int:
        return int(self.coords.shape[0])


@dataclass
class DyadicLevelEdges:
    """Exact sparse barycentric parent-child edges connecting ``child_depth`` to ``parent_depth``."""

    parent_depth: int
    child_depth: int
    child_idx: torch.Tensor  # (E,) int64 index into levels[child_depth]
    parent_idx: torch.Tensor  # (E,) int64 index into levels[parent_depth]
    weights: torch.Tensor  # (E,) float32 exact Kuhn barycentric weights

    @property
    def num_edges(self) -> int:
        return int(self.child_idx.shape[0])


@dataclass
class DyadicUnionGraph:
    """Single-head dyadic union graph across all depths with exact barycentric edges."""

    head_id: int
    coord_dim: int
    value_dim: int
    sig_dim: int
    depths: tuple[int, ...]
    dense_max_depth: int
    level_scales: dict[int, float]
    levels: dict[int, DyadicLevelUnion]
    edges: dict[tuple[int, int], DyadicLevelEdges]  # (parent_depth, child_depth) -> edges
    geometry: Literal["cube", "simplex"] = "cube"


@dataclass
class MultiHeadDyadicUnionGraph:
    """Multi-head dyadic union graph for two compatible ``LatticeState`` instances."""

    heads: list[DyadicUnionGraph]
    coord_dim: int
    value_dim: int
    sig_dim: int
    depths: tuple[int, ...]
    dense_max_depth: int
    router_fingerprint: str = ""
    geometry: Literal["cube", "simplex"] = "cube"


def _build_head_dyadic_union_graph(
    head_a: LatticeHeadTable,
    head_b: LatticeHeadTable,
    depths: tuple[int, ...],
    sig_dim: int,
    *,
    ensure_ancestors: bool = False,
) -> DyadicUnionGraph:
    """Vectorized construction of exact union support and Kuhn barycentric parent-child edges."""
    device = next(
        (t.values.device for t in head_a.levels.values()),
        next((t.values.device for t in head_b.levels.values()), torch.device("cpu")),
    )
    level_scales = {
        d: float(head_a.level_scales.get(d, head_b.level_scales.get(d, 1.0))) for d in depths
    }

    levels: dict[int, DyadicLevelUnion] = {}
    for d in depths:
        (
            union,
            val_a,
            val_b,
            mass_a,
            mass_b,
            sig_a,
            sig_b,
            conf_a,
            conf_b,
            in_a,
            in_b,
        ) = _align_two_levels(
            head_a.levels.get(d),
            head_b.levels.get(d),
            value_dim=head_a.value_dim,
            sig_dim=sig_dim,
            device=device,
        )
        overlap = (mass_a > 0) & (mass_b > 0)
        levels[d] = DyadicLevelUnion(
            depth=d,
            coords=union,
            val_a=val_a,
            val_b=val_b,
            mass_a=mass_a,
            mass_b=mass_b,
            sig_a=sig_a,
            sig_b=sig_b,
            conf_a=conf_a,
            conf_b=conf_b,
            in_a=in_a,
            in_b=in_b,
            overlap_mask=overlap,
        )

    # Optionally insert any missing parent coordinates finest-to-coarsest for full ancestor closure
    if ensure_ancestors and len(depths) >= 2:
        for idx in range(len(depths) - 1, 0, -1):
            d_child = depths[idx]
            d_parent = depths[idx - 1]
            c_lvl = levels[d_child]
            p_lvl = levels[d_parent]
            if c_lvl.num_nodes == 0:
                continue
            _, p_packed, _ = dyadic_parent_barycentric(
                c_lvl.coords,
                child_depth=d_child,
                parent_depth=d_parent,
                coord_dim=head_a.coord_dim,
                geometry=head_a.geometry,
            )
            uniq_p = _unique_1d_safe(p_packed, sorted=True)
            merged_coords = (
                _unique_1d_safe(torch.cat([p_lvl.coords, uniq_p], dim=0), sorted=True)
                if p_lvl.num_nodes > 0
                else uniq_p
            )
            if int(merged_coords.shape[0]) == p_lvl.num_nodes:
                continue
            u = int(merged_coords.shape[0])
            new_val_a = torch.zeros((u, head_a.value_dim), dtype=torch.float32, device=device)
            new_val_b = torch.zeros((u, head_a.value_dim), dtype=torch.float32, device=device)
            new_mass_a = torch.zeros(u, dtype=torch.float32, device=device)
            new_mass_b = torch.zeros(u, dtype=torch.float32, device=device)
            new_conf_a = torch.zeros(u, dtype=torch.float32, device=device)
            new_conf_b = torch.zeros(u, dtype=torch.float32, device=device)
            new_in_a = torch.zeros(u, dtype=torch.bool, device=device)
            new_in_b = torch.zeros(u, dtype=torch.bool, device=device)
            new_sig_a = (
                torch.zeros((u, sig_dim), dtype=torch.float32, device=device)
                if p_lvl.sig_a is not None
                else None
            )
            new_sig_b = (
                torch.zeros((u, sig_dim), dtype=torch.float32, device=device)
                if p_lvl.sig_b is not None
                else None
            )
            if p_lvl.num_nodes > 0:
                pos = torch.searchsorted(merged_coords, p_lvl.coords)
                new_val_a[pos] = p_lvl.val_a
                new_val_b[pos] = p_lvl.val_b
                new_mass_a[pos] = p_lvl.mass_a
                new_mass_b[pos] = p_lvl.mass_b
                new_conf_a[pos] = p_lvl.conf_a
                new_conf_b[pos] = p_lvl.conf_b
                new_in_a[pos] = p_lvl.in_a
                new_in_b[pos] = p_lvl.in_b
                if new_sig_a is not None and p_lvl.sig_a is not None:
                    new_sig_a[pos] = p_lvl.sig_a
                if new_sig_b is not None and p_lvl.sig_b is not None:
                    new_sig_b[pos] = p_lvl.sig_b
            levels[d_parent] = DyadicLevelUnion(
                depth=d_parent,
                coords=merged_coords,
                val_a=new_val_a,
                val_b=new_val_b,
                mass_a=new_mass_a,
                mass_b=new_mass_b,
                sig_a=new_sig_a,
                sig_b=new_sig_b,
                conf_a=new_conf_a,
                conf_b=new_conf_b,
                in_a=new_in_a,
                in_b=new_in_b,
                overlap_mask=(new_mass_a > 0) & (new_mass_b > 0),
            )

    # Build exact Kuhn barycentric parent-child edges for every consecutive depth pair (d_parent, d_child)
    edges: dict[tuple[int, int], DyadicLevelEdges] = {}
    for idx in range(1, len(depths)):
        d_parent = depths[idx - 1]
        d_child = depths[idx]
        p_lvl = levels[d_parent]
        c_lvl = levels[d_child]
        if c_lvl.num_nodes == 0 or p_lvl.num_nodes == 0:
            edges[(d_parent, d_child)] = DyadicLevelEdges(
                parent_depth=d_parent,
                child_depth=d_child,
                child_idx=torch.empty(0, dtype=torch.int64, device=device),
                parent_idx=torch.empty(0, dtype=torch.int64, device=device),
                weights=torch.empty(0, dtype=torch.float32, device=device),
            )
            continue

        c_idx, p_packed, w = dyadic_parent_barycentric(
            c_lvl.coords,
            child_depth=d_child,
            parent_depth=d_parent,
            coord_dim=head_a.coord_dim,
            geometry=head_a.geometry,
        )
        p_idx, found = _lookup_sorted_coords(p_lvl.coords, p_packed)
        edges[(d_parent, d_child)] = DyadicLevelEdges(
            parent_depth=d_parent,
            child_depth=d_child,
            child_idx=c_idx[found].contiguous(),
            parent_idx=p_idx[found].contiguous(),
            weights=w[found].contiguous(),
        )

    return DyadicUnionGraph(
        head_id=head_a.head_id,
        coord_dim=head_a.coord_dim,
        value_dim=head_a.value_dim,
        sig_dim=sig_dim,
        depths=depths,
        dense_max_depth=max(head_a.dense_max_depth, head_b.dense_max_depth),
        level_scales=level_scales,
        levels=levels,
        edges=edges,
        geometry=head_a.geometry,
    )


def build_dyadic_union_graph(
    state_a: LatticeState | LatticeHeadTable,
    state_b: LatticeState | LatticeHeadTable,
    *,
    ensure_ancestors: bool = False,
) -> MultiHeadDyadicUnionGraph:
    """Build exact multi-head dyadic parent-child union graph over ``supp(M_A) U supp(M_B)``."""
    st_a = coerce_lattice_state(state_a)
    st_b = coerce_lattice_state(state_b)
    _check_compatible_lattices(st_a, st_b)

    depths = tuple(sorted(set(st_a.depths) | set(st_b.depths)))
    sig_dim = max(st_a.sig_dim, st_b.sig_dim)
    heads = [
        _build_head_dyadic_union_graph(
            st_a.heads[h], st_b.heads[h], depths=depths, sig_dim=sig_dim, ensure_ancestors=ensure_ancestors
        )
        for h in range(st_a.num_heads)
    ]
    return MultiHeadDyadicUnionGraph(
        heads=heads,
        coord_dim=st_a.coord_dim,
        value_dim=st_a.value_dim,
        sig_dim=sig_dim,
        depths=depths,
        dense_max_depth=max(st_a.dense_max_depth, st_b.dense_max_depth),
        router_fingerprint=st_a.router_fingerprint or st_b.router_fingerprint,
        geometry=st_a.geometry,
    )


# =============================================================================
# 2. Closed-Form Mass-Weighted Precision Merger & Naive Average Baseline
# =============================================================================


def _compute_level_mass_weighted_base(
    lvl: DyadicLevelUnion,
    *,
    alpha: float = 0.0,
    ridge_alpha: float | None = None,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Closed-form precision merge at a single level (100% lossless on disjoint nodes).

    On overlapping nodes (``c_A > 0`` and ``c_B > 0``):
      - When ``ridge_alpha`` (the depth ridge penalty ``alpha_d``) is provided, uses the exact
        normal-equation diagonal-precision identity that un-shrinks duplicate ridge damping:
            ``M_base = ((c_A + alpha_d) M_A + (c_B + alpha_d) M_B) / (c_A + c_B + alpha_d)``
      - Otherwise uses ``(c_A M_A + c_B M_B) / (c_A + c_B + alpha)``.
    On disjoint nodes (``c_A == 0`` or ``c_B == 0``):
        Exact ``M_A`` or ``M_B`` (zero damping, bit-for-bit lossless).
    Conflict energy:
        ``v_out = v_A + v_B + (c_A c_B / (c_A + c_B + eps)) ||M_A - M_B||_2^2``
    """
    ca = lvl.mass_a
    cb = lvl.mass_b
    c_out = ca + cb

    overlap = (ca > 0) & (cb > 0)
    only_a = (ca > 0) & (cb <= 0)
    only_b = (cb > 0) & (ca <= 0)

    if ridge_alpha is not None and float(ridge_alpha) > 0.0:
        ra = float(ridge_alpha)
        denom = (c_out + ra).clamp_min(eps)
        weighted = (
            (ca + ra).unsqueeze(-1) * lvl.val_a + (cb + ra).unsqueeze(-1) * lvl.val_b
        ) / denom.unsqueeze(-1)
    else:
        denom = (c_out + float(alpha)).clamp_min(eps)
        weighted = (ca.unsqueeze(-1) * lvl.val_a + cb.unsqueeze(-1) * lvl.val_b) / denom.unsqueeze(-1)
    # Zero-mass fallback when a coordinate exists with 0 recorded mass
    fallback = torch.where(
        (lvl.in_a & ~lvl.in_b).unsqueeze(-1),
        lvl.val_a,
        torch.where(
            (lvl.in_b & ~lvl.in_a).unsqueeze(-1),
            lvl.val_b,
            0.5 * (lvl.val_a + lvl.val_b),
        ),
    )
    m_base = torch.where(
        overlap.unsqueeze(-1),
        weighted,
        torch.where(
            only_a.unsqueeze(-1),
            lvl.val_a,
            torch.where(only_b.unsqueeze(-1), lvl.val_b, fallback),
        ),
    )

    sig_out: torch.Tensor | None = None
    if lvl.sig_a is not None and lvl.sig_b is not None:
        s_denom = c_out.clamp_min(eps).unsqueeze(-1)
        s_weighted = (ca.unsqueeze(-1) * lvl.sig_a + cb.unsqueeze(-1) * lvl.sig_b) / s_denom
        sig_out = torch.where(
            overlap.unsqueeze(-1),
            s_weighted,
            torch.where(
                only_a.unsqueeze(-1),
                lvl.sig_a,
                torch.where(only_b.unsqueeze(-1), lvl.sig_b, 0.5 * (lvl.sig_a + lvl.sig_b)),
            ),
        )

    diff_sq = ((lvl.val_a - lvl.val_b) ** 2).sum(dim=-1)
    harmonic_mass = torch.where(overlap, (ca * cb) / (c_out + eps), torch.zeros_like(c_out))
    v_out = lvl.conf_a + lvl.conf_b + harmonic_mass * diff_sq
    return m_base, c_out, sig_out, v_out


def merge_mass_weighted(
    state_a: LatticeState | LatticeHeadTable,
    state_b: LatticeState | LatticeHeadTable,
    *,
    depth_damping: float | Mapping[int, float] = 0.0,
    ridge_by_depth: float | Mapping[int, float] | None = None,
    eps: float = 1e-8,
    union_graph: MultiHeadDyadicUnionGraph | None = None,
) -> LatticeState:
    """Zero-training closed-form mass-weighted precision merger.

    - Exact combined mass ``c_out = c_A + c_B``
    - Exact mass-weighted key signatures
    - Exact parallel variance / conflict energy ``v_out = v_A + v_B + (c_A c_B / (c_A + c_B + eps)) ||M_A - M_B||_2^2``
    - Optional exact ridge-corrected diagonal-precision merge via ``ridge_by_depth``
    - 100% lossless on disjoint subtrees (``c_A == 0`` or ``c_B == 0``)
    """
    graph = union_graph if union_graph is not None else build_dyadic_union_graph(state_a, state_b)
    out_heads: list[LatticeHeadTable] = []

    for h_graph in graph.heads:
        out_levels: dict[int, LatticeLevelTable] = {}
        for d in h_graph.depths:
            lvl = h_graph.levels[d]
            alpha_d = (
                float(depth_damping.get(d, 0.0))
                if isinstance(depth_damping, Mapping)
                else float(depth_damping)
            )
            ridge_d: float | None = None
            if ridge_by_depth is not None:
                ridge_d = (
                    float(ridge_by_depth.get(d, 0.0))
                    if isinstance(ridge_by_depth, Mapping)
                    else float(ridge_by_depth)
                )
            m_base, c_out, sig_out, v_out = _compute_level_mass_weighted_base(
                lvl, alpha=alpha_d, ridge_alpha=ridge_d, eps=eps
            )
            out_levels[d] = LatticeLevelTable(
                depth=d,
                coords=lvl.coords,
                values=m_base,
                mass=c_out,
                signatures=sig_out,
                conflict=v_out,
            )
        out_heads.append(
            LatticeHeadTable(
                head_id=h_graph.head_id,
                coord_dim=h_graph.coord_dim,
                value_dim=h_graph.value_dim,
                levels=out_levels,
                sig_dim=h_graph.sig_dim,
                dense_max_depth=h_graph.dense_max_depth,
                level_scales=dict(h_graph.level_scales),
                geometry=h_graph.geometry,
            )
        )

    return LatticeState(
        heads=out_heads,
        coord_dim=graph.coord_dim,
        value_dim=graph.value_dim,
        depths=graph.depths,
        sig_dim=graph.sig_dim,
        dense_max_depth=graph.dense_max_depth,
        router_fingerprint=graph.router_fingerprint,
        geometry=graph.geometry,
    )


def merge_multigrid_pushdown(
    state_a: LatticeState | LatticeHeadTable,
    state_b: LatticeState | LatticeHeadTable,
    *,
    depth_damping: float | Mapping[int, float] = 0.0,
    ridge_by_depth: float | Mapping[int, float] | None = None,
    eps: float = 1e-8,
    ensure_ancestors: bool = False,
    union_graph: MultiHeadDyadicUnionGraph | None = None,
    return_diagnostics: bool = False,
) -> LatticeState | tuple[LatticeState, MergeDiagnostics]:
    """Zero-training analytical multigrid interference-cancelling opaque merger.

    Walks top-down from coarsest to finest depth on ``supp(M_A) U supp(M_B)``:
    - On overlapping nodes (``c_A > 0`` and ``c_B > 0``), forms the exact ridge-corrected
      precision anchor ``M_base`` plus mass-weighted incoming prolonged branch residuals
      ``(c_A r_in_A + c_B r_in_B) / (c_A + c_B + eps)``, and pushes the exact conserved
      branch discrepancies ``r_out_b = T_b - M_hat`` down to finer children via exact
      un-distorted Kuhn barycentric weights ``ew(c -> p)``.
    - On disjoint nodes (``only_a`` or ``only_b``), absorbs incoming prolonged residuals
      ``M_hat = M_b + scale_in * r_in_b`` to cancel 100% of coarse-depth interference at
      the first separating scale, while remaining bit-for-bit lossless (``r_in == 0``) on
      disjoint subtrees with no overlapping ancestors.
    - Strictly commutative (``G(A, B) == G(B, A)``), orthogonally & scale equivariant,
      value-dim agnostic, and runs strictly in FP32 even under ambient bf16 autocast.
    """
    graph = (
        union_graph
        if union_graph is not None
        else build_dyadic_union_graph(state_a, state_b, ensure_ancestors=ensure_ancestors)
    )
    out_heads: list[LatticeHeadTable] = []
    max_cons_err = 0.0
    total_nodes = 0
    overlap_nodes = 0
    active_nodes = 0
    disjoint_untouched = 0
    max_disjoint_res = 0.0
    pushdown_by_depth: dict[int, float] = {}

    for h_graph in graph.heads:
        depths = h_graph.depths
        dev = next(
            (lvl.val_a.device for lvl in h_graph.levels.values() if lvl.num_nodes > 0),
            torch.device("cpu"),
        )
        out_levels: dict[int, LatticeLevelTable] = {}
        r_in_a_map: dict[int, torch.Tensor] = {}
        r_in_b_map: dict[int, torch.Tensor] = {}
        has_inc_a_map: dict[int, torch.Tensor] = {}
        has_inc_b_map: dict[int, torch.Tensor] = {}

        with _disable_autocast(dev):
            for pos, d in enumerate(depths):
                lvl = h_graph.levels[d]
                n = lvl.num_nodes
                alpha_d = (
                    float(depth_damping.get(d, 0.0))
                    if isinstance(depth_damping, Mapping)
                    else float(depth_damping)
                )
                ridge_d: float | None = None
                if ridge_by_depth is not None:
                    ridge_d = (
                        float(ridge_by_depth.get(d, 0.0))
                        if isinstance(ridge_by_depth, Mapping)
                        else float(ridge_by_depth)
                    )
                m_base, c_out, sig_out, v_out = _compute_level_mass_weighted_base(
                    lvl, alpha=alpha_d, ridge_alpha=ridge_d, eps=eps
                )
                if n == 0:
                    out_levels[d] = LatticeLevelTable(
                        depth=d,
                        coords=lvl.coords,
                        values=m_base,
                        mass=c_out,
                        signatures=sig_out,
                        conflict=v_out,
                    )
                    continue

                ca = lvl.mass_a
                cb = lvl.mass_b
                in_a = ca > 0
                in_b = cb > 0
                ov = lvl.overlap_mask
                only_a = in_a & ~in_b
                only_b = in_b & ~in_a
                mask_a = in_a.to(torch.float32).unsqueeze(-1)
                mask_b = in_b.to(torch.float32).unsqueeze(-1)

                if pos == 0 or d not in r_in_a_map:
                    r_in_a = torch.zeros_like(m_base)
                    r_in_b = torch.zeros_like(m_base)
                    has_inc_a = torch.zeros(n, dtype=torch.bool, device=dev)
                    has_inc_b = torch.zeros(n, dtype=torch.bool, device=dev)
                    scale_in = 1.0
                else:
                    r_in_a = r_in_a_map[d]
                    r_in_b = r_in_b_map[d]
                    has_inc_a = has_inc_a_map[d] & in_a
                    has_inc_b = has_inc_b_map[d] & in_b
                    d_prev = depths[pos - 1]
                    scale_in = h_graph.level_scales.get(d_prev, 1.0) / max(
                        h_graph.level_scales.get(d, 1.0), 1e-8
                    )

                ra_s = (r_in_a * scale_in) * mask_a
                rb_s = (r_in_b * scale_in) * mask_b
                guard_bool = ov | has_inc_a | has_inc_b

                target_a = (lvl.val_a + ra_s) * mask_a
                target_b = (lvl.val_b + rb_s) * mask_b

                r_ov = (ca.unsqueeze(-1) * ra_s + cb.unsqueeze(-1) * rb_s) / (
                    c_out.clamp_min(eps).unsqueeze(-1)
                )
                m_hat = torch.where(
                    ov.unsqueeze(-1),
                    m_base + r_ov,
                    torch.where(
                        only_a.unsqueeze(-1),
                        target_a,
                        torch.where(only_b.unsqueeze(-1), target_b, m_base),
                    ),
                )
                guard_f = guard_bool.to(torch.float32).unsqueeze(-1)
                r_out_a = (target_a - m_hat) * mask_a * guard_f
                r_out_b = (target_b - m_hat) * mask_b * guard_f

                out_levels[d] = LatticeLevelTable(
                    depth=d,
                    coords=lvl.coords,
                    values=m_hat,
                    mass=c_out,
                    signatures=sig_out,
                    conflict=v_out,
                )

                if return_diagnostics:
                    total_nodes += n
                    overlap_nodes += int(ov.sum().item())
                    active_nodes += int(guard_bool.sum().item())
                    untouched = ~guard_bool
                    disjoint_untouched += int(untouched.sum().item())
                    if bool(untouched.any().item()):
                        max_disjoint_res = max(
                            max_disjoint_res,
                            float((m_hat[untouched] - m_base[untouched]).abs().max().item()),
                        )
                    err_a = float(((m_hat + r_out_a - target_a) * mask_a).abs().max().item())
                    err_b = float(((m_hat + r_out_b - target_b) * mask_b).abs().max().item())
                    max_cons_err = max(max_cons_err, err_a, err_b)
                    pushdown_by_depth[d] = pushdown_by_depth.get(d, 0.0) + float(
                        torch.linalg.vector_norm(r_out_a).item()
                        + torch.linalg.vector_norm(r_out_b).item()
                    )

                if pos < len(depths) - 1:
                    d_next = depths[pos + 1]
                    edge = h_graph.edges[(d, d_next)]
                    c_lvl = h_graph.levels[d_next]
                    n_child = c_lvl.num_nodes
                    if n_child == 0 or edge.num_edges == 0:
                        r_in_a_map[d_next] = torch.zeros(
                            (n_child, h_graph.value_dim), dtype=torch.float32, device=dev
                        )
                        r_in_b_map[d_next] = torch.zeros(
                            (n_child, h_graph.value_dim), dtype=torch.float32, device=dev
                        )
                        has_inc_a_map[d_next] = torch.zeros(n_child, dtype=torch.bool, device=dev)
                        has_inc_b_map[d_next] = torch.zeros(n_child, dtype=torch.bool, device=dev)
                        continue
                    p_idx = edge.parent_idx.to(dev)
                    c_idx = edge.child_idx.to(dev)
                    ew = edge.weights.to(dev)
                    act_a = guard_bool[p_idx] & in_a[p_idx] & (c_lvl.mass_a.to(dev) > 0)[c_idx]
                    act_b = guard_bool[p_idx] & in_b[p_idx] & (c_lvl.mass_b.to(dev) > 0)[c_idx]
                    # Exact un-distorted Kuhn barycentric prolongation: missing/unguarded parents
                    # contribute exact 0 residual without amplifying boundary children!
                    r_in_a_map[d_next] = _scatter_add(
                        r_out_a[p_idx] * (ew * act_a.to(torch.float32)).unsqueeze(-1), c_idx, n_child
                    )
                    r_in_b_map[d_next] = _scatter_add(
                        r_out_b[p_idx] * (ew * act_b.to(torch.float32)).unsqueeze(-1), c_idx, n_child
                    )
                    has_inc_a_map[d_next] = _scatter_add(act_a.to(torch.float32), c_idx, n_child) > 0
                    has_inc_b_map[d_next] = _scatter_add(act_b.to(torch.float32), c_idx, n_child) > 0

        out_heads.append(
            LatticeHeadTable(
                head_id=h_graph.head_id,
                coord_dim=h_graph.coord_dim,
                value_dim=h_graph.value_dim,
                levels=out_levels,
                sig_dim=h_graph.sig_dim,
                dense_max_depth=h_graph.dense_max_depth,
                level_scales=dict(h_graph.level_scales),
                geometry=h_graph.geometry,
            )
        )

    merged = LatticeState(
        heads=out_heads,
        coord_dim=graph.coord_dim,
        value_dim=graph.value_dim,
        depths=graph.depths,
        sig_dim=graph.sig_dim,
        dense_max_depth=graph.dense_max_depth,
        router_fingerprint=graph.router_fingerprint,
        geometry=graph.geometry,
    )
    if return_diagnostics:
        return merged, MergeDiagnostics(
            max_conservation_error=max_cons_err,
            total_nodes=total_nodes,
            overlap_nodes=overlap_nodes,
            guarded_active_nodes=active_nodes,
            disjoint_untouched_nodes=disjoint_untouched,
            max_disjoint_residual=max_disjoint_res,
            pushdown_norm_by_depth=pushdown_by_depth,
        )
    return merged


def merge_naive_average(
    state_a: LatticeState | LatticeHeadTable,
    state_b: LatticeState | LatticeHeadTable,
    *,
    eps: float = 1e-8,
) -> LatticeState:
    """Unweighted naive average baseline (0.5 * (M_A + M_B) on overlapping nodes, lossless on disjoint)."""
    graph = build_dyadic_union_graph(state_a, state_b)
    out_heads: list[LatticeHeadTable] = []
    for h_graph in graph.heads:
        out_levels: dict[int, LatticeLevelTable] = {}
        for d in h_graph.depths:
            lvl = h_graph.levels[d]
            both = lvl.in_a & lvl.in_b
            only_a = lvl.in_a & ~lvl.in_b
            vals = torch.where(
                both.unsqueeze(-1),
                0.5 * (lvl.val_a + lvl.val_b),
                torch.where(only_a.unsqueeze(-1), lvl.val_a, lvl.val_b),
            )
            c_out = lvl.mass_a + lvl.mass_b
            sig_out: torch.Tensor | None = None
            if lvl.sig_a is not None and lvl.sig_b is not None:
                sig_out = torch.where(
                    both.unsqueeze(-1),
                    0.5 * (lvl.sig_a + lvl.sig_b),
                    torch.where(only_a.unsqueeze(-1), lvl.sig_a, lvl.sig_b),
                )
            diff_sq = ((lvl.val_a - lvl.val_b) ** 2).sum(dim=-1)
            harm = torch.where(
                lvl.overlap_mask,
                (lvl.mass_a * lvl.mass_b) / (c_out + eps),
                torch.zeros_like(c_out),
            )
            v_out = lvl.conf_a + lvl.conf_b + harm * diff_sq
            out_levels[d] = LatticeLevelTable(
                depth=d,
                coords=lvl.coords,
                values=vals,
                mass=c_out,
                signatures=sig_out,
                conflict=v_out,
            )
        out_heads.append(
            LatticeHeadTable(
                head_id=h_graph.head_id,
                coord_dim=h_graph.coord_dim,
                value_dim=h_graph.value_dim,
                levels=out_levels,
                sig_dim=h_graph.sig_dim,
                dense_max_depth=h_graph.dense_max_depth,
                level_scales=dict(h_graph.level_scales),
                geometry=h_graph.geometry,
            )
        )
    return LatticeState(
        heads=out_heads,
        coord_dim=graph.coord_dim,
        value_dim=graph.value_dim,
        depths=graph.depths,
        sig_dim=graph.sig_dim,
        dense_max_depth=graph.dense_max_depth,
        router_fingerprint=graph.router_fingerprint,
        geometry=graph.geometry,
    )


# =============================================================================
# 3. Bidirectional Multigrid V-Cycle GNN Residual Merger
# =============================================================================


@dataclass(frozen=True)
class MergeDiagnostics:
    """Diagnostics verifying exact residual conservation and overlap guarding."""

    max_conservation_error: float
    total_nodes: int
    overlap_nodes: int
    guarded_active_nodes: int
    disjoint_untouched_nodes: int
    max_disjoint_residual: float
    pushdown_norm_by_depth: dict[int, float] = field(default_factory=dict)


def _depth_to_bucket(depth: int, max_buckets: int) -> int:
    if depth <= 0:
        return 0
    return min(max_buckets - 1, math.floor(math.log2(depth)) + 1)


def _scatter_add(
    src: torch.Tensor, index: torch.Tensor, dim_size: int
) -> torch.Tensor:
    out_shape = (dim_size, *src.shape[1:])
    out = torch.zeros(out_shape, dtype=src.dtype, device=src.device)
    if index.numel() > 0:
        out.index_add_(0, index, src)
    return out


def _safe_cos(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Numerically safe cosine similarity returning exact 0.0 whenever either vector is near zero."""
    na = torch.linalg.vector_norm(a, dim=-1)
    nb = torch.linalg.vector_norm(b, dim=-1)
    valid = (na > eps) & (nb > eps)
    dot = (a * b).sum(dim=-1)
    return torch.where(valid, (dot / (na * nb).clamp_min(eps)).clamp(-1.0, 1.0), torch.zeros_like(na))


class VCycleLatticeMerger(nn.Module):
    """Commutative, Value- & Scale-Equivariant, Signature-Aware 2-Cycle Multigrid GNN Merger.

    Designed from the exact physics of the normal equations ``(W^T Omega W + Lambda_alpha) M* = W^T Omega V``:
    1. **Value-Space & Scale Equivariance (Coordinate-Agnostic in R^m)**:
       The PCG normal operator acts identically across every coordinate of ``R^m``. Therefore this
       network uses ONLY rotation- and scale-invariant geometric/topological features (masses,
       depth ridge ``alpha_d``, relative norms, value cosines, **key-signature cosines**
       ``cos(s_A, s_B)`` and parent-child signature affinities ``cos(s_p, s_c)``, per-branch child
       availability, and subtree conflict) to emit full-rank linear combination weights over the
       local value span ``{M_A, M_B, M_base, r_in_A, r_in_B, u_A, u_B}``.
       - Zero ``value_dim`` parameters -> one ~80 KB model transfers **zero-shot** across any
         ``value_dim`` (12, 512, 1024, 2048) and across domains (Chunky payloads <-> NatLang LoRAs)!
       - Strictly equivariant to orthogonal rotations ``Q`` and positive scaling ``lambda > 0``!
    2. **Exact Commutativity by Construction**:
       Weight-tied branch-equivariant encoders ``f(self=A, other=B)`` and ``f(self=B, other=A)``
       and symmetric output combinations guarantee ``G(M_A, M_B) == G(M_B, M_A)`` to float32 precision!
    3. **Signature-Guided Collision Resolution + Exact Ridge-Corrected Anchor**:
       Feeds ``cos(s_A, s_B)`` to distinguish same-key updates (blend) from different-key coarse
       collisions (push down to separating children), and uses ``cos(s_parent, s_child)`` inside
       the top-down edge router to direct pushed-down residuals to the exact owning children.
    4. **2-Cycle Multigrid V(1,1) Refinement + Exact Overlap Guard & Residual Conservation**:
       Cycle 1 runs bottom-up coarsening -> top-down prolongation with explicit conservation
       ``M_hat(x) + r_out_b(x) == T_b(x)``. Cycle 2 runs a lightweight second V-cycle refinement
       so pushed-down fine residuals re-harmonize with their parents while strictly keeping zero
       residual on disjoint nodes and step-0 identity to ``merge_mass_weighted``.
    """

    def __init__(
        self,
        value_dim: int | None = None,
        *,
        hidden_dim: int = 64,
        depth_emb_dim: int = 16,
        max_depth_buckets: int = 12,
        depth_damping: float | Mapping[int, float] = 0.0,
        ridge_by_depth: float | Mapping[int, float] | None = None,
        num_vcycles: int = 2,
        base_mode: Literal["mass_weighted", "multigrid_pushdown"] = "mass_weighted",
        use_value_mlp: bool = False,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.value_dim = None if value_dim is None else int(value_dim)
        self.hidden_dim = int(hidden_dim)
        self.depth_emb_dim = int(depth_emb_dim)
        self.max_depth_buckets = int(max_depth_buckets)
        self.depth_damping = depth_damping
        self.ridge_by_depth = ridge_by_depth
        self.num_vcycles = max(1, int(num_vcycles))
        if base_mode not in ("mass_weighted", "multigrid_pushdown"):
            raise ValueError(f"Unsupported base_mode: {base_mode!r}")
        self.base_mode: Literal["mass_weighted", "multigrid_pushdown"] = base_mode
        self.use_value_mlp = bool(use_value_mlp)  # retained for signature compat; v2 is value-equivariant
        self.eps = float(eps)

        self.depth_emb = nn.Embedding(self.max_depth_buckets, self.depth_emb_dim)

        # Bottom-up branch-equivariant encoder (shared weights for A and B):
        # local_branch_feats (14) + child_branch_stats (10) + depth_emb + sub_h_self + sub_h_other
        bu_in_dim = 14 + 10 + self.depth_emb_dim + 2 * self.hidden_dim
        self.bu_branch_mlp = nn.Sequential(
            nn.Linear(bu_in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )

        # Top-down branch-equivariant harmonization trunk (shared weights for A and B):
        # local_branch_feats (14) + inc_branch_stats (10) + h_up_self + h_up_other + depth_emb
        td_in_dim = 14 + 10 + 2 * self.hidden_dim + self.depth_emb_dim
        self.td_branch_trunk = nn.Sequential(
            nn.Linear(td_in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )

        # Cycle-1 zero-initialized equivariant gates:
        #   branch_gate_head(h_td_b) -> (g_in_b, g_shift_b, g_sub_b)
        #   sym_gate_head(0.5*(h_td_a + h_td_b)) -> (g_shrink,)
        self.branch_gate_head = nn.Linear(self.hidden_dim, 3)
        nn.init.zeros_(self.branch_gate_head.weight)
        nn.init.zeros_(self.branch_gate_head.bias)

        self.sym_gate_head = nn.Linear(self.hidden_dim, 1)
        nn.init.zeros_(self.sym_gate_head.weight)
        nn.init.zeros_(self.sym_gate_head.bias)

        # Signature-aware commutative edge router (shared weights for branch A and branch B!):
        # h_td_b[p] (H) + h_up_b[c] (H) + edge_scalars (8: ew, c_ov, c_self, c_other, log_ms, log_mo,
        #   cos(sig_p_self, sig_c_self), cos(sig_c_A, sig_c_B)) + depth_emb
        edge_in_dim = 2 * self.hidden_dim + 8 + self.depth_emb_dim
        self.edge_router_hidden = nn.Sequential(
            nn.Linear(edge_in_dim, max(16, self.hidden_dim // 2)),
            nn.SiLU(),
        )
        self.edge_router_out = nn.Linear(max(16, self.hidden_dim // 2), 1)
        nn.init.zeros_(self.edge_router_out.weight)
        nn.init.zeros_(self.edge_router_out.bias)

        # Cycle-2 lightweight V(1,1) refinement heads (zero-initialized -> exact step-0 identity!)
        if self.num_vcycles >= 2:
            c2_bu_in = 8 + self.depth_emb_dim + 2 * self.hidden_dim
            self.c2_bu_mlp = nn.Sequential(
                nn.Linear(c2_bu_in, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
            )
            c2_td_in = 8 + self.depth_emb_dim + 2 * self.hidden_dim
            self.c2_td_mlp = nn.Sequential(
                nn.Linear(c2_td_in, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
            )
            self.c2_branch_gate_head = nn.Linear(self.hidden_dim, 3)  # (g_res_b, g_child_b, g_shift_b)
            nn.init.zeros_(self.c2_branch_gate_head.weight)
            nn.init.zeros_(self.c2_branch_gate_head.bias)
            self.c2_sym_gate_head = nn.Linear(self.hidden_dim, 1)  # (g_shrink_2,)
            nn.init.zeros_(self.c2_sym_gate_head.weight)
            nn.init.zeros_(self.c2_sym_gate_head.bias)
        else:
            self.c2_bu_mlp = None
            self.c2_td_mlp = None
            self.c2_branch_gate_head = None
            self.c2_sym_gate_head = None

    def _alpha_for_depth(self, depth: int) -> float:
        if isinstance(self.depth_damping, Mapping):
            return float(self.depth_damping.get(depth, 0.0))
        return float(self.depth_damping)

    def _ridge_for_depth(self, depth: int, override: float | Mapping[int, float] | None = None) -> float | None:
        src = self.ridge_by_depth if override is None else override
        if src is None:
            return None
        if isinstance(src, Mapping):
            return float(src.get(depth, 0.0))
        return float(src)

    def _branch_local_features(
        self,
        c_self: torch.Tensor,
        c_other: torch.Tensor,
        v_self: torch.Tensor,
        v_other: torch.Tensor,
        conf_self: torch.Tensor,
        conf_other: torch.Tensor,
        sig_self: torch.Tensor | None,
        sig_other: torch.Tensor | None,
        overlap_bool: torch.Tensor,
        alpha_val: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Scale- and rotation-invariant branch-equivariant local features (N, 14) + conflict (N,)."""
        c_sum = c_self + c_other
        denom = c_sum.clamp_min(self.eps)
        frac_self = c_self / denom
        overlap_f = overlap_bool.to(torch.float32)
        only_self_f = ((c_self > 0) & (c_other <= 0)).to(torch.float32)

        n_self = torch.linalg.vector_norm(v_self, dim=-1)
        n_other = torch.linalg.vector_norm(v_other, dim=-1)
        n_sum = (n_self + n_other).clamp_min(1e-6)
        diff = v_self - v_other
        diff_sq = (diff * diff).sum(dim=-1)
        diff_norm = diff_sq.clamp_min(0.0).sqrt()
        rel_diff = diff_norm / n_sum
        val_cos = torch.where(overlap_bool, _safe_cos(v_self, v_other, self.eps), torch.zeros_like(c_sum))

        # Scale-invariant relative conflict ratio (invariant to V -> lambda * V!)
        mean_sq = (0.5 * (n_self * n_self + n_other * n_other)).clamp_min(1e-8)
        local_conflict = torch.where(
            overlap_bool, (c_self * c_other / (c_sum + self.eps)) * diff_sq, torch.zeros_like(c_sum)
        )
        rel_conf_self = conf_self.clamp_min(0.0) / (c_self.clamp_min(1e-4) * mean_sq)
        rel_conf_other = conf_other.clamp_min(0.0) / (c_other.clamp_min(1e-4) * mean_sq)
        rel_local_conf = local_conflict / (c_sum.clamp_min(1e-4) * mean_sq)

        if sig_self is not None and sig_other is not None:
            sig_cos = torch.where(
                overlap_bool, _safe_cos(sig_self, sig_other, self.eps), torch.zeros_like(c_sum)
            )
        else:
            sig_cos = torch.zeros_like(c_sum)

        a_t = torch.full_like(c_sum, max(0.0, float(alpha_val)))
        ridge_frac = a_t / (c_sum + a_t + self.eps)

        feats = torch.stack(
            [
                torch.log1p(c_self.clamp_min(0.0)),
                torch.log1p(c_other.clamp_min(0.0)),
                torch.log1p(c_sum.clamp_min(0.0)),
                frac_self,
                overlap_f,
                only_self_f,
                torch.log1p(rel_conf_self.clamp_min(0.0)),
                torch.log1p(rel_conf_other.clamp_min(0.0)),
                torch.log1p(rel_local_conf.clamp_min(0.0)),
                torch.log1p(a_t),
                ridge_frac,
                val_cos,
                rel_diff,
                sig_cos,
            ],
            dim=-1,
        )
        return feats, local_conflict

    def _merge_head(
        self,
        h_graph: DyadicUnionGraph,
        *,
        ridge_by_depth: float | Mapping[int, float] | None = None,
    ) -> tuple[LatticeHeadTable, dict[str, Any]]:
        depths = h_graph.depths
        device = next(self.parameters()).device
        v_dim = h_graph.value_dim

        # Step 1: Closed-form precision anchor (exact ridge-corrected when ridge_by_depth is set!)
        base_vals: dict[int, torch.Tensor] = {}
        out_mass: dict[int, torch.Tensor] = {}
        out_sigs: dict[int, torch.Tensor | None] = {}
        out_conf: dict[int, torch.Tensor] = {}
        local_feats_a: dict[int, torch.Tensor] = {}
        local_feats_b: dict[int, torch.Tensor] = {}
        local_conflicts: dict[int, torch.Tensor] = {}
        sig_a_dev: dict[int, torch.Tensor | None] = {}
        sig_b_dev: dict[int, torch.Tensor | None] = {}

        for d in depths:
            lvl = h_graph.levels[d]
            alpha_d = self._alpha_for_depth(d)
            ridge_d = self._ridge_for_depth(d, override=ridge_by_depth)
            m_base, c_out, sig_out, v_out = _compute_level_mass_weighted_base(
                lvl, alpha=alpha_d, ridge_alpha=ridge_d, eps=self.eps
            )
            base_vals[d] = m_base.to(device)
            out_mass[d] = c_out.to(device)
            out_sigs[d] = None if sig_out is None else sig_out.to(device)
            out_conf[d] = v_out.to(device)

            va = lvl.val_a.to(device)
            vb = lvl.val_b.to(device)
            ca = lvl.mass_a.to(device)
            cb = lvl.mass_b.to(device)
            cfa = lvl.conf_a.to(device)
            cfb = lvl.conf_b.to(device)
            sa = None if lvl.sig_a is None else lvl.sig_a.to(device)
            sb = None if lvl.sig_b is None else lvl.sig_b.to(device)
            sig_a_dev[d] = sa
            sig_b_dev[d] = sb
            ov = lvl.overlap_mask.to(device)
            eff_a = float(ridge_d) if ridge_d is not None else alpha_d
            fa, lc = self._branch_local_features(ca, cb, va, vb, cfa, cfb, sa, sb, ov, eff_a)
            fb, _ = self._branch_local_features(cb, ca, vb, va, cfb, cfa, sb, sa, ov, eff_a)
            local_feats_a[d] = fa
            local_feats_b[d] = fb
            local_conflicts[d] = lc

        # Step 2: Bottom-Up Coarsening Pass (d = d_max -> d_min), strictly commutative & value-equivariant
        h_up_a: dict[int, torch.Tensor] = {}
        h_up_b: dict[int, torch.Tensor] = {}
        u_a_map: dict[int, torch.Tensor] = {}
        u_b_map: dict[int, torch.Tensor] = {}
        has_child_a_map: dict[int, torch.Tensor] = {}
        has_child_b_map: dict[int, torch.Tensor] = {}
        sub_conflict_total: dict[int, torch.Tensor] = {}

        for pos in range(len(depths) - 1, -1, -1):
            d = depths[pos]
            lvl = h_graph.levels[d]
            n = lvl.num_nodes
            if n == 0:
                h_up_a[d] = torch.empty((0, self.hidden_dim), dtype=torch.float32, device=device)
                h_up_b[d] = torch.empty((0, self.hidden_dim), dtype=torch.float32, device=device)
                u_a_map[d] = torch.empty((0, v_dim), dtype=torch.float32, device=device)
                u_b_map[d] = torch.empty((0, v_dim), dtype=torch.float32, device=device)
                has_child_a_map[d] = torch.empty(0, dtype=torch.bool, device=device)
                has_child_b_map[d] = torch.empty(0, dtype=torch.bool, device=device)
                sub_conflict_total[d] = torch.empty(0, dtype=torch.float32, device=device)
                continue

            va = lvl.val_a.to(device)
            vb = lvl.val_b.to(device)

            if pos < len(depths) - 1:
                d_child = depths[pos + 1]
                edge = h_graph.edges[(d, d_child)]
                c_lvl = h_graph.levels[d_child]
                if edge.num_edges > 0:
                    c_idx = edge.child_idx.to(device)
                    p_idx = edge.parent_idx.to(device)
                    ew = edge.weights.to(device)

                    c_in_a = (c_lvl.mass_a.to(device) > 0).to(torch.float32)[c_idx]
                    c_in_b = (c_lvl.mass_b.to(device) > 0).to(torch.float32)[c_idx]
                    w_sum = _scatter_add(ew, p_idx, n)
                    w_denom = w_sum.clamp_min(1e-6)
                    occ_a = _scatter_add(ew * c_in_a, p_idx, n)
                    occ_b = _scatter_add(ew * c_in_b, p_idx, n)
                    has_ca = occ_a > 0
                    has_cb = occ_b > 0
                    sub_ov = _scatter_add(
                        ew * c_lvl.overlap_mask.to(device=device, dtype=torch.float32)[c_idx], p_idx, n
                    )
                    sub_disj_a = _scatter_add(ew * (c_in_a * (1.0 - c_in_b)), p_idx, n)
                    sub_disj_b = _scatter_add(ew * (c_in_b * (1.0 - c_in_a)), p_idx, n)
                    sub_conf = _scatter_add(ew * sub_conflict_total[d_child][c_idx], p_idx, n)
                    sub_ha = _scatter_add(h_up_a[d_child][c_idx] * ew.unsqueeze(-1), p_idx, n) / w_denom.unsqueeze(-1)
                    sub_hb = _scatter_add(h_up_b[d_child][c_idx] * ew.unsqueeze(-1), p_idx, n) / w_denom.unsqueeze(-1)
                    # Branch-specific child value summaries (weighted strictly by that branch's active children!)
                    ew_a = ew * c_in_a
                    ew_b = ew * c_in_b
                    u_a = _scatter_add(u_a_map[d_child][c_idx] * ew_a.unsqueeze(-1), p_idx, n) / occ_a.clamp_min(1e-6).unsqueeze(-1)
                    u_b = _scatter_add(u_b_map[d_child][c_idx] * ew_b.unsqueeze(-1), p_idx, n) / occ_b.clamp_min(1e-6).unsqueeze(-1)
                else:
                    occ_a = torch.zeros(n, dtype=torch.float32, device=device)
                    occ_b = torch.zeros(n, dtype=torch.float32, device=device)
                    has_ca = torch.zeros(n, dtype=torch.bool, device=device)
                    has_cb = torch.zeros(n, dtype=torch.bool, device=device)
                    sub_ov = torch.zeros(n, dtype=torch.float32, device=device)
                    sub_disj_a = torch.zeros(n, dtype=torch.float32, device=device)
                    sub_disj_b = torch.zeros(n, dtype=torch.float32, device=device)
                    sub_conf = torch.zeros(n, dtype=torch.float32, device=device)
                    sub_ha = torch.zeros((n, self.hidden_dim), dtype=torch.float32, device=device)
                    sub_hb = torch.zeros((n, self.hidden_dim), dtype=torch.float32, device=device)
                    u_a = torch.zeros((n, v_dim), dtype=torch.float32, device=device)
                    u_b = torch.zeros((n, v_dim), dtype=torch.float32, device=device)
                    w_denom = torch.ones(n, dtype=torch.float32, device=device)
            else:
                occ_a = torch.zeros(n, dtype=torch.float32, device=device)
                occ_b = torch.zeros(n, dtype=torch.float32, device=device)
                has_ca = torch.zeros(n, dtype=torch.bool, device=device)
                has_cb = torch.zeros(n, dtype=torch.bool, device=device)
                sub_ov = torch.zeros(n, dtype=torch.float32, device=device)
                sub_disj_a = torch.zeros(n, dtype=torch.float32, device=device)
                sub_disj_b = torch.zeros(n, dtype=torch.float32, device=device)
                sub_conf = torch.zeros(n, dtype=torch.float32, device=device)
                sub_ha = torch.zeros((n, self.hidden_dim), dtype=torch.float32, device=device)
                sub_hb = torch.zeros((n, self.hidden_dim), dtype=torch.float32, device=device)
                u_a = torch.zeros((n, v_dim), dtype=torch.float32, device=device)
                u_b = torch.zeros((n, v_dim), dtype=torch.float32, device=device)
                w_denom = torch.ones(n, dtype=torch.float32, device=device)

            sub_conflict_total[d] = local_conflicts[d] + sub_conf
            has_child_a_map[d] = has_ca
            has_child_b_map[d] = has_cb

            # Scale-invariant child value cosines and relative conflict
            cos_va_ua = torch.where(has_ca, _safe_cos(va, u_a, self.eps), torch.zeros_like(occ_a))
            cos_vb_ub = torch.where(has_cb, _safe_cos(vb, u_b, self.eps), torch.zeros_like(occ_b))
            cos_ua_ub = torch.where(has_ca & has_cb, _safe_cos(u_a, u_b, self.eps), torch.zeros_like(occ_a))
            v_energy = (va.pow(2).sum(dim=-1) + vb.pow(2).sum(dim=-1)).clamp_min(1e-8)
            rel_sub_conf = torch.log1p((sub_conf / (w_denom * v_energy)).clamp_min(0.0))

            c_stats_a = torch.stack(
                [
                    torch.log1p(occ_a.clamp_min(0.0)),
                    torch.log1p(occ_b.clamp_min(0.0)),
                    has_ca.to(torch.float32),
                    has_cb.to(torch.float32),
                    sub_ov / w_denom,
                    sub_disj_a / w_denom,
                    sub_disj_b / w_denom,
                    rel_sub_conf,
                    cos_va_ua,
                    cos_ua_ub,
                ],
                dim=-1,
            )
            c_stats_b = torch.stack(
                [
                    torch.log1p(occ_b.clamp_min(0.0)),
                    torch.log1p(occ_a.clamp_min(0.0)),
                    has_cb.to(torch.float32),
                    has_ca.to(torch.float32),
                    sub_ov / w_denom,
                    sub_disj_b / w_denom,
                    sub_disj_a / w_denom,
                    rel_sub_conf,
                    cos_vb_ub,
                    cos_ua_ub,
                ],
                dim=-1,
            )
            d_emb = self.depth_emb(
                torch.full((n,), _depth_to_bucket(d, self.max_depth_buckets), dtype=torch.long, device=device)
            )
            h_up_a[d] = self.bu_branch_mlp(
                torch.cat([local_feats_a[d], c_stats_a, d_emb, sub_ha, sub_hb], dim=-1)
            )
            h_up_b[d] = self.bu_branch_mlp(
                torch.cat([local_feats_b[d], c_stats_b, d_emb, sub_hb, sub_ha], dim=-1)
            )
            # Propagate branch value summaries upwards (preserve own branch value + child summary)
            u_a_map[d] = torch.where(has_ca.unsqueeze(-1), va + 0.5 * u_a, va)
            u_b_map[d] = torch.where(has_cb.unsqueeze(-1), vb + 0.5 * u_b, vb)

        # Step 3: Cycle-1 Top-Down Prolongation & Explicitly Conserved Push-Down (d_min -> d_max)
        m_hat_c1: dict[int, torch.Tensor] = {}
        target_a_map: dict[int, torch.Tensor] = {}
        target_b_map: dict[int, torch.Tensor] = {}
        guard_map: dict[int, torch.Tensor] = {}
        h_td_a_map: dict[int, torch.Tensor] = {}
        h_td_b_map: dict[int, torch.Tensor] = {}
        r_out_a_map: dict[int, torch.Tensor] = {}
        r_out_b_map: dict[int, torch.Tensor] = {}

        r_in_a_map: dict[int, torch.Tensor] = {}
        r_in_b_map: dict[int, torch.Tensor] = {}
        has_inc_a_map: dict[int, torch.Tensor] = {}
        has_inc_b_map: dict[int, torch.Tensor] = {}

        max_cons_err = 0.0
        total_nodes = 0
        overlap_nodes = 0
        active_nodes = 0
        disjoint_untouched = 0
        max_disjoint_res = 0.0
        pushdown_norms: dict[int, float] = {}

        for pos, d in enumerate(depths):
            lvl = h_graph.levels[d]
            n = lvl.num_nodes
            if n == 0:
                m_hat_c1[d] = base_vals[d]
                target_a_map[d] = base_vals[d]
                target_b_map[d] = base_vals[d]
                guard_map[d] = torch.empty(0, dtype=torch.bool, device=device)
                h_td_a_map[d] = torch.empty((0, self.hidden_dim), dtype=torch.float32, device=device)
                h_td_b_map[d] = torch.empty((0, self.hidden_dim), dtype=torch.float32, device=device)
                r_out_a_map[d] = base_vals[d]
                r_out_b_map[d] = base_vals[d]
                continue

            va = lvl.val_a.to(device)
            vb = lvl.val_b.to(device)
            mb = base_vals[d]
            ca = lvl.mass_a.to(device)
            cb = lvl.mass_b.to(device)
            in_a_bool = ca > 0
            in_b_bool = cb > 0
            mask_a = in_a_bool.to(torch.float32).unsqueeze(-1)
            mask_b = in_b_bool.to(torch.float32).unsqueeze(-1)
            overlap_bool = lvl.overlap_mask.to(device)

            if pos == 0 or d not in r_in_a_map:
                r_in_a = torch.zeros((n, v_dim), dtype=torch.float32, device=device)
                r_in_b = torch.zeros((n, v_dim), dtype=torch.float32, device=device)
                has_inc_a = torch.zeros(n, dtype=torch.bool, device=device)
                has_inc_b = torch.zeros(n, dtype=torch.bool, device=device)
                scale_in = 1.0
            else:
                r_in_a = r_in_a_map[d]
                r_in_b = r_in_b_map[d]
                has_inc_a = has_inc_a_map[d]
                has_inc_b = has_inc_b_map[d]
                d_prev = depths[pos - 1]
                scale_in = h_graph.level_scales.get(d_prev, 1.0) / max(
                    h_graph.level_scales.get(d, 1.0), 1e-8
                )

            r_in_a_scaled = (r_in_a * scale_in) * mask_a
            r_in_b_scaled = (r_in_b * scale_in) * mask_b
            has_inc_a = has_inc_a & in_a_bool
            has_inc_b = has_inc_b & in_b_bool

            # Exact Overlap Guard: zero residual if min(c_A, c_B) == 0 AND no incoming push-down
            has_incoming = has_inc_a | has_inc_b
            guard_bool = overlap_bool | has_incoming
            guard = guard_bool.to(torch.float32).unsqueeze(-1)
            guard_map[d] = guard_bool

            target_a = (va + r_in_a_scaled) * mask_a
            target_b = (vb + r_in_b_scaled) * mask_b
            target_a_map[d] = target_a
            target_b_map[d] = target_b

            # Scale- & rotation-invariant incoming residual features (strictly commutative A <-> B!)
            n_va = torch.linalg.vector_norm(va, dim=-1)
            n_vb = torch.linalg.vector_norm(vb, dim=-1)
            n_ra = torch.linalg.vector_norm(r_in_a_scaled, dim=-1)
            n_rb = torch.linalg.vector_norm(r_in_b_scaled, dim=-1)
            scale_ref = (n_va + n_vb + n_ra + n_rb).clamp_min(1e-6)
            rel_ra = n_ra / scale_ref
            rel_rb = n_rb / scale_ref
            ratio_ra_va = n_ra / (n_va + n_ra + 1e-6)
            ratio_rb_vb = n_rb / (n_vb + n_rb + 1e-6)
            cos_ra_rb = _safe_cos(r_in_a_scaled, r_in_b_scaled, self.eps)
            cos_ra_va = _safe_cos(r_in_a_scaled, va, self.eps)
            cos_rb_vb = _safe_cos(r_in_b_scaled, vb, self.eps)
            cos_ra_mb = _safe_cos(r_in_a_scaled, mb, self.eps)
            cos_rb_mb = _safe_cos(r_in_b_scaled, mb, self.eps)

            inc_stats_a = torch.stack(
                [
                    rel_ra,
                    rel_rb,
                    ratio_ra_va,
                    ratio_rb_vb,
                    cos_ra_rb,
                    cos_ra_va,
                    cos_ra_mb,
                    has_inc_a.to(torch.float32),
                    has_inc_b.to(torch.float32),
                    has_child_a_map[d].to(torch.float32),
                ],
                dim=-1,
            )
            inc_stats_b = torch.stack(
                [
                    rel_rb,
                    rel_ra,
                    ratio_rb_vb,
                    ratio_ra_va,
                    cos_ra_rb,
                    cos_rb_vb,
                    cos_rb_mb,
                    has_inc_b.to(torch.float32),
                    has_inc_a.to(torch.float32),
                    has_child_b_map[d].to(torch.float32),
                ],
                dim=-1,
            )

            d_emb = self.depth_emb(
                torch.full((n,), _depth_to_bucket(d, self.max_depth_buckets), dtype=torch.long, device=device)
            )
            h_td_a = self.td_branch_trunk(
                torch.cat([local_feats_a[d], inc_stats_a, h_up_a[d], h_up_b[d], d_emb], dim=-1)
            )
            h_td_b = self.td_branch_trunk(
                torch.cat([local_feats_b[d], inc_stats_b, h_up_b[d], h_up_a[d], d_emb], dim=-1)
            )
            h_td_sym = 0.5 * (h_td_a + h_td_b)
            h_td_a_map[d] = h_td_a
            h_td_b_map[d] = h_td_b

            # Zero-initialized commutative, value-equivariant full-rank residual gates!
            ga = self.branch_gate_head(h_td_a)  # (N, 3): (g_in, g_shift, g_sub)
            gb = self.branch_gate_head(h_td_b)  # (N, 3)
            g_shrink = self.sym_gate_head(h_td_sym)  # (N, 1)

            has_ua_f = has_child_a_map[d].to(torch.float32).unsqueeze(-1)
            has_ub_f = has_child_b_map[d].to(torch.float32).unsqueeze(-1)
            delta_raw = (
                ga[:, 0:1] * r_in_a_scaled
                + gb[:, 0:1] * r_in_b_scaled
                + (ga[:, 1:2] - gb[:, 1:2]) * ((target_a - target_b) * overlap_bool.to(torch.float32).unsqueeze(-1))
                + g_shrink * mb
                + ga[:, 2:3] * ((u_a_map[d] - mb) * has_ua_f)
                + gb[:, 2:3] * ((u_b_map[d] - mb) * has_ub_f)
            )
            delta = delta_raw * guard
            if self.base_mode == "multigrid_pushdown":
                only_a = in_a_bool & ~in_b_bool
                only_b = in_b_bool & ~in_a_bool
                r_ov = (ca.unsqueeze(-1) * r_in_a_scaled + cb.unsqueeze(-1) * r_in_b_scaled) / (
                    (ca + cb).clamp_min(self.eps).unsqueeze(-1)
                )
                m_anchor = torch.where(
                    overlap_bool.unsqueeze(-1),
                    mb + r_ov,
                    torch.where(
                        only_a.unsqueeze(-1),
                        target_a,
                        torch.where(only_b.unsqueeze(-1), target_b, mb),
                    ),
                )
            else:
                m_anchor = mb
            m_hat = m_anchor + delta
            m_hat_c1[d] = m_hat

            # EXPLICITLY CONSERVED push-down residuals: M_hat(x) + r_out_b(x) == T_b(x) identically!
            r_out_a = (target_a - m_hat) * mask_a * guard
            r_out_b = (target_b - m_hat) * mask_b * guard
            r_out_a_map[d] = r_out_a
            r_out_b_map[d] = r_out_b

            # Route conserved residuals down to children at d_next using signature-aware commutative router
            if pos < len(depths) - 1:
                d_next = depths[pos + 1]
                edge = h_graph.edges[(d, d_next)]
                c_lvl = h_graph.levels[d_next]
                n_child = c_lvl.num_nodes

                if n_child == 0 or edge.num_edges == 0:
                    r_in_a_map[d_next] = torch.zeros((n_child, v_dim), dtype=torch.float32, device=device)
                    r_in_b_map[d_next] = torch.zeros((n_child, v_dim), dtype=torch.float32, device=device)
                    has_inc_a_map[d_next] = torch.zeros(n_child, dtype=torch.bool, device=device)
                    has_inc_b_map[d_next] = torch.zeros(n_child, dtype=torch.bool, device=device)
                    continue

                p_idx = edge.parent_idx.to(device)
                c_idx = edge.child_idx.to(device)
                ew = edge.weights.to(device)

                c_ca = c_lvl.mass_a.to(device)
                c_cb = c_lvl.mass_b.to(device)
                c_in_a_e = (c_ca > 0)[c_idx]
                c_in_b_e = (c_cb > 0)[c_idx]
                p_in_a_e = in_a_bool[p_idx]
                p_in_b_e = in_b_bool[p_idx]
                p_guard_e = guard_bool[p_idx]

                # Parent-child signature affinity + child cross-branch signature collision affinity!
                p_sa, p_sb = sig_a_dev[d], sig_b_dev[d]
                c_sa, c_sb = sig_a_dev[d_next], sig_b_dev[d_next]
                if p_sa is not None and c_sa is not None:
                    sig_aff_a = _safe_cos(p_sa[p_idx], c_sa[c_idx], self.eps)
                else:
                    sig_aff_a = torch.zeros_like(ew)
                if p_sb is not None and c_sb is not None:
                    sig_aff_b = _safe_cos(p_sb[p_idx], c_sb[c_idx], self.eps)
                else:
                    sig_aff_b = torch.zeros_like(ew)
                if c_sa is not None and c_sb is not None:
                    c_sig_ab = torch.where(
                        c_lvl.overlap_mask.to(device)[c_idx],
                        _safe_cos(c_sa[c_idx], c_sb[c_idx], self.eps),
                        torch.zeros_like(ew),
                    )
                else:
                    c_sig_ab = torch.zeros_like(ew)

                e_d_emb = self.depth_emb(
                    torch.full(
                        (edge.num_edges,),
                        _depth_to_bucket(d_next, self.max_depth_buckets),
                        dtype=torch.long,
                        device=device,
                    )
                )
                c_ov_f = c_lvl.overlap_mask.to(device=device, dtype=torch.float32)[c_idx]
                log_ca_e = torch.log1p(c_ca[c_idx].clamp_min(0.0))
                log_cb_e = torch.log1p(c_cb[c_idx].clamp_min(0.0))

                e_feat_a = torch.cat(
                    [
                        h_td_a[p_idx],
                        h_up_a[d_next][c_idx],
                        torch.stack(
                            [ew, c_ov_f, c_in_a_e.to(torch.float32), c_in_b_e.to(torch.float32), log_ca_e, log_cb_e, sig_aff_a, c_sig_ab],
                            dim=-1,
                        ),
                        e_d_emb,
                    ],
                    dim=-1,
                )
                e_feat_b = torch.cat(
                    [
                        h_td_b[p_idx],
                        h_up_b[d_next][c_idx],
                        torch.stack(
                            [ew, c_ov_f, c_in_b_e.to(torch.float32), c_in_a_e.to(torch.float32), log_cb_e, log_ca_e, sig_aff_b, c_sig_ab],
                            dim=-1,
                        ),
                        e_d_emb,
                    ],
                    dim=-1,
                )
                logit_a = self.edge_router_out(self.edge_router_hidden(e_feat_a)).squeeze(-1).clamp(-2.5, 2.5)
                logit_b = self.edge_router_out(self.edge_router_hidden(e_feat_b)).squeeze(-1).clamp(-2.5, 2.5)

                in_branch_a = p_in_a_e & c_in_a_e
                in_branch_b = p_in_b_e & c_in_b_e
                active_edge_a = p_guard_e & in_branch_a
                active_edge_b = p_guard_e & in_branch_b

                # Preserve exact Kuhn barycentric parent-weight budget across ALL in-branch
                # parent edges (including unguarded parents whose residual is 0) so boundary
                # children adjacent to disjoint parents NEVER suffer 2x-k*x residual over-injection!
                ew_branch_a = _scatter_add(ew * in_branch_a.to(torch.float32), c_idx, n_child)
                ew_branch_b = _scatter_add(ew * in_branch_b.to(torch.float32), c_idx, n_child)
                w_a_all = ew * torch.exp(logit_a) * in_branch_a.to(torch.float32)
                w_b_all = ew * torch.exp(logit_b) * in_branch_b.to(torch.float32)

                w_a_den = _scatter_add(w_a_all, c_idx, n_child).clamp_min(1e-8)[c_idx]
                w_b_den = _scatter_add(w_b_all, c_idx, n_child).clamp_min(1e-8)[c_idx]
                w_a = torch.where(
                    active_edge_a, w_a_all * (ew_branch_a[c_idx] / w_a_den), torch.zeros_like(w_a_all)
                )
                w_b = torch.where(
                    active_edge_b, w_b_all * (ew_branch_b[c_idx] / w_b_den), torch.zeros_like(w_b_all)
                )

                r_in_a_map[d_next] = _scatter_add(r_out_a[p_idx] * w_a.unsqueeze(-1), c_idx, n_child)
                r_in_b_map[d_next] = _scatter_add(r_out_b[p_idx] * w_b.unsqueeze(-1), c_idx, n_child)

                inc_cnt_a = _scatter_add(active_edge_a.to(torch.float32), c_idx, n_child)
                inc_cnt_b = _scatter_add(active_edge_b.to(torch.float32), c_idx, n_child)
                has_inc_a_map[d_next] = inc_cnt_a > 0
                has_inc_b_map[d_next] = inc_cnt_b > 0

        # Step 4: Optional Cycle-2 Multigrid V(1,1) Refinement Pass (re-harmonizes parents <-> children!)
        final_vals = dict(m_hat_c1)
        if self.num_vcycles >= 2 and self.c2_bu_mlp is not None and self.c2_td_mlp is not None:
            assert self.c2_branch_gate_head is not None and self.c2_sym_gate_head is not None
            c2_h_a: dict[int, torch.Tensor] = {}
            c2_h_b: dict[int, torch.Tensor] = {}
            c2_child_res_a: dict[int, torch.Tensor] = {}
            c2_child_res_b: dict[int, torch.Tensor] = {}

            # Cycle-2 Bottom-Up: gather Cycle-1 updated children & leftover discrepancies back to parents
            for pos in range(len(depths) - 1, -1, -1):
                d = depths[pos]
                lvl = h_graph.levels[d]
                n = lvl.num_nodes
                if n == 0:
                    c2_h_a[d] = torch.empty((0, self.hidden_dim), dtype=torch.float32, device=device)
                    c2_h_b[d] = torch.empty((0, self.hidden_dim), dtype=torch.float32, device=device)
                    c2_child_res_a[d] = torch.empty((0, v_dim), dtype=torch.float32, device=device)
                    c2_child_res_b[d] = torch.empty((0, v_dim), dtype=torch.float32, device=device)
                    continue

                if pos < len(depths) - 1:
                    d_child = depths[pos + 1]
                    edge = h_graph.edges[(d, d_child)]
                    if edge.num_edges > 0:
                        c_idx = edge.child_idx.to(device)
                        p_idx = edge.parent_idx.to(device)
                        ew = edge.weights.to(device)
                        w_den = _scatter_add(ew, p_idx, n).clamp_min(1e-6).unsqueeze(-1)
                        sub_c2_ha = _scatter_add(c2_h_a[d_child][c_idx] * ew.unsqueeze(-1), p_idx, n) / w_den
                        sub_c2_hb = _scatter_add(c2_h_b[d_child][c_idx] * ew.unsqueeze(-1), p_idx, n) / w_den
                        # Propagate leftover child branch residuals up to parents for re-absorption
                        sub_ra = _scatter_add(r_out_a_map[d_child][c_idx] * ew.unsqueeze(-1), p_idx, n) / w_den
                        sub_rb = _scatter_add(r_out_b_map[d_child][c_idx] * ew.unsqueeze(-1), p_idx, n) / w_den
                    else:
                        sub_c2_ha = torch.zeros((n, self.hidden_dim), dtype=torch.float32, device=device)
                        sub_c2_hb = torch.zeros((n, self.hidden_dim), dtype=torch.float32, device=device)
                        sub_ra = torch.zeros((n, v_dim), dtype=torch.float32, device=device)
                        sub_rb = torch.zeros((n, v_dim), dtype=torch.float32, device=device)
                else:
                    sub_c2_ha = torch.zeros((n, self.hidden_dim), dtype=torch.float32, device=device)
                    sub_c2_hb = torch.zeros((n, self.hidden_dim), dtype=torch.float32, device=device)
                    sub_ra = torch.zeros((n, v_dim), dtype=torch.float32, device=device)
                    sub_rb = torch.zeros((n, v_dim), dtype=torch.float32, device=device)

                c2_child_res_a[d] = sub_ra
                c2_child_res_b[d] = sub_rb
                mh = m_hat_c1[d]
                ra = r_out_a_map[d]
                rb = r_out_b_map[d]
                n_mh = torch.linalg.vector_norm(mh, dim=-1)
                n_ra = torch.linalg.vector_norm(ra, dim=-1)
                n_rb = torch.linalg.vector_norm(rb, dim=-1)
                n_sra = torch.linalg.vector_norm(sub_ra, dim=-1)
                n_srb = torch.linalg.vector_norm(sub_rb, dim=-1)
                sc_ref = (n_mh + n_ra + n_rb + n_sra + n_srb).clamp_min(1e-6)
                d_emb = self.depth_emb(
                    torch.full((n,), _depth_to_bucket(d, self.max_depth_buckets), dtype=torch.long, device=device)
                )
                s_a = torch.stack(
                    [
                        n_ra / sc_ref,
                        n_rb / sc_ref,
                        n_sra / sc_ref,
                        n_srb / sc_ref,
                        _safe_cos(ra, mh, self.eps),
                        _safe_cos(sub_ra, mh, self.eps),
                        _safe_cos(ra, sub_ra, self.eps),
                        guard_map[d].to(torch.float32),
                    ],
                    dim=-1,
                )
                s_b = torch.stack(
                    [
                        n_rb / sc_ref,
                        n_ra / sc_ref,
                        n_srb / sc_ref,
                        n_sra / sc_ref,
                        _safe_cos(rb, mh, self.eps),
                        _safe_cos(sub_rb, mh, self.eps),
                        _safe_cos(rb, sub_rb, self.eps),
                        guard_map[d].to(torch.float32),
                    ],
                    dim=-1,
                )
                c2_h_a[d] = self.c2_bu_mlp(torch.cat([s_a, d_emb, h_td_a_map[d], sub_c2_ha], dim=-1))
                c2_h_b[d] = self.c2_bu_mlp(torch.cat([s_b, d_emb, h_td_b_map[d], sub_c2_hb], dim=-1))

            # Cycle-2 Top-Down refinement (strictly guarded -> zero disjoint residual!)
            c2_p_a: dict[int, torch.Tensor] = {}
            c2_p_b: dict[int, torch.Tensor] = {}
            for pos, d in enumerate(depths):
                lvl = h_graph.levels[d]
                n = lvl.num_nodes
                if n == 0:
                    continue
                if pos > 0 and d in c2_p_a:
                    p_ha = c2_p_a[d]
                    p_hb = c2_p_b[d]
                else:
                    p_ha = torch.zeros((n, self.hidden_dim), dtype=torch.float32, device=device)
                    p_hb = torch.zeros((n, self.hidden_dim), dtype=torch.float32, device=device)

                mh = m_hat_c1[d]
                ra = r_out_a_map[d]
                rb = r_out_b_map[d]
                sra = c2_child_res_a[d]
                srb = c2_child_res_b[d]
                n_mh = torch.linalg.vector_norm(mh, dim=-1)
                n_ra = torch.linalg.vector_norm(ra, dim=-1)
                n_rb = torch.linalg.vector_norm(rb, dim=-1)
                n_sra = torch.linalg.vector_norm(sra, dim=-1)
                n_srb = torch.linalg.vector_norm(srb, dim=-1)
                sc_ref = (n_mh + n_ra + n_rb + n_sra + n_srb).clamp_min(1e-6)
                d_emb = self.depth_emb(
                    torch.full((n,), _depth_to_bucket(d, self.max_depth_buckets), dtype=torch.long, device=device)
                )
                f2_a = torch.stack(
                    [
                        n_ra / sc_ref,
                        n_rb / sc_ref,
                        n_sra / sc_ref,
                        n_srb / sc_ref,
                        _safe_cos(ra, rb, self.eps),
                        _safe_cos(sra, srb, self.eps),
                        has_child_a_map[d].to(torch.float32),
                        guard_map[d].to(torch.float32),
                    ],
                    dim=-1,
                )
                f2_b = torch.stack(
                    [
                        n_rb / sc_ref,
                        n_ra / sc_ref,
                        n_srb / sc_ref,
                        n_sra / sc_ref,
                        _safe_cos(rb, ra, self.eps),
                        _safe_cos(srb, sra, self.eps),
                        has_child_b_map[d].to(torch.float32),
                        guard_map[d].to(torch.float32),
                    ],
                    dim=-1,
                )
                ht2_a = self.c2_td_mlp(torch.cat([f2_a, d_emb, c2_h_a[d], p_ha], dim=-1))
                ht2_b = self.c2_td_mlp(torch.cat([f2_b, d_emb, c2_h_b[d], p_hb], dim=-1))
                ht2_sym = 0.5 * (ht2_a + ht2_b)

                g2a = self.c2_branch_gate_head(ht2_a)
                g2b = self.c2_branch_gate_head(ht2_b)
                g2s = self.c2_sym_gate_head(ht2_sym)
                guard = guard_map[d].to(torch.float32).unsqueeze(-1)
                ov_f = lvl.overlap_mask.to(device=device, dtype=torch.float32).unsqueeze(-1)
                delta2 = (
                    g2a[:, 0:1] * ra
                    + g2b[:, 0:1] * rb
                    + g2a[:, 1:2] * sra
                    + g2b[:, 1:2] * srb
                    + (g2a[:, 2:3] - g2b[:, 2:3]) * ((target_a_map[d] - target_b_map[d]) * ov_f)
                    + g2s * mh
                ) * guard
                final_vals[d] = mh + delta2

                if pos < len(depths) - 1:
                    d_next = depths[pos + 1]
                    edge = h_graph.edges[(d, d_next)]
                    n_child = h_graph.levels[d_next].num_nodes
                    if n_child > 0 and edge.num_edges > 0:
                        p_idx = edge.parent_idx.to(device)
                        c_idx = edge.child_idx.to(device)
                        ew = edge.weights.to(device)
                        w_den = _scatter_add(ew, c_idx, n_child).clamp_min(1e-6).unsqueeze(-1)
                        c2_p_a[d_next] = _scatter_add(ht2_a[p_idx] * ew.unsqueeze(-1), c_idx, n_child) / w_den
                        c2_p_b[d_next] = _scatter_add(ht2_b[p_idx] * ew.unsqueeze(-1), c_idx, n_child) / w_den

        # Step 5: Assemble output tables and compute exact conservation & overlap-guard diagnostics
        out_levels: dict[int, LatticeLevelTable] = {}
        for d in depths:
            lvl = h_graph.levels[d]
            n = lvl.num_nodes
            m_hat_f = final_vals[d]
            out_levels[d] = LatticeLevelTable(
                depth=d,
                coords=lvl.coords.to(device),
                values=m_hat_f,
                mass=out_mass[d],
                signatures=out_sigs[d],
                conflict=out_conf[d],
            )
            if n == 0:
                continue
            with torch.no_grad():
                ca = lvl.mass_a.to(device)
                cb = lvl.mass_b.to(device)
                mask_a = (ca > 0).to(torch.float32).unsqueeze(-1)
                mask_b = (cb > 0).to(torch.float32).unsqueeze(-1)
                guard_bool = guard_map[d]
                guard = guard_bool.to(torch.float32).unsqueeze(-1)
                r_out_a_f = (target_a_map[d] - m_hat_f) * mask_a * guard
                r_out_b_f = (target_b_map[d] - m_hat_f) * mask_b * guard

                total_nodes += n
                overlap_nodes += int(lvl.overlap_mask.to(device).sum().item())
                active_nodes += int(guard_bool.sum().item())
                untouched_mask = ~guard_bool
                disjoint_untouched += int(untouched_mask.sum().item())
                if bool(untouched_mask.any().item()):
                    max_disjoint_res = max(
                        max_disjoint_res,
                        float((m_hat_f[untouched_mask] - base_vals[d][untouched_mask]).abs().max().item()),
                    )
                err_a = ((m_hat_f + r_out_a_f - target_a_map[d]) * mask_a).abs().max().item()
                err_b = ((m_hat_f + r_out_b_f - target_b_map[d]) * mask_b).abs().max().item()
                max_cons_err = max(max_cons_err, float(err_a), float(err_b))
                pushdown_norms[d] = float(
                    torch.linalg.vector_norm(r_out_a_f).item() + torch.linalg.vector_norm(r_out_b_f).item()
                )

        head_out = LatticeHeadTable(
            head_id=h_graph.head_id,
            coord_dim=h_graph.coord_dim,
            value_dim=h_graph.value_dim,
            levels=out_levels,
            sig_dim=h_graph.sig_dim,
            dense_max_depth=h_graph.dense_max_depth,
            level_scales=dict(h_graph.level_scales),
            geometry=h_graph.geometry,
        )
        diag = {
            "max_conservation_error": max_cons_err,
            "total_nodes": total_nodes,
            "overlap_nodes": overlap_nodes,
            "guarded_active_nodes": active_nodes,
            "disjoint_untouched_nodes": disjoint_untouched,
            "max_disjoint_residual": max_disjoint_res,
            "pushdown_norm_by_depth": pushdown_norms,
        }
        return head_out, diag

    def merge(
        self,
        state_a: LatticeState | LatticeHeadTable,
        state_b: LatticeState | LatticeHeadTable,
        config: Any | None = None,
        *,
        ensure_ancestors: bool = False,
    ) -> tuple[LatticeState, MergeDiagnostics]:
        """High-level opaque merge returning `(merged_state, MergeDiagnostics)` with optional config ridge."""
        ridge_override: dict[int, float] | None = None
        if config is not None and hasattr(config, "dyadic_depths") and hasattr(config, "depth_alphas"):
            ridge_override = {
                int(d): float(a)
                for d, a in zip(config.dyadic_depths, config.depth_alphas(), strict=True)
            }
        graph = build_dyadic_union_graph(state_a, state_b, ensure_ancestors=ensure_ancestors)
        merged, diag = self.forward(
            state_a,
            state_b,
            union_graph=graph,
            ridge_by_depth=ridge_override,
            return_diagnostics=True,
        )
        assert isinstance(merged, LatticeState) and isinstance(diag, MergeDiagnostics)
        return merged, diag

    def _pack_multihead_graph(
        self, graph: MultiHeadDyadicUnionGraph
    ) -> tuple[DyadicUnionGraph, dict[int, list[int]]]:
        """Pack all H independent heads into ONE disjoint union graph (~8x fewer GPU kernels!)."""
        depths = graph.depths
        heads = graph.heads
        n_heads = len(heads)
        dev = next(self.parameters()).device

        packed_levels: dict[int, DyadicLevelUnion] = {}
        head_counts: dict[int, list[int]] = {}
        head_offsets: dict[int, list[int]] = {}
        for d in depths:
            counts = [h.levels[d].num_nodes for h in heads]
            offsets: list[int] = []
            cur = 0
            for c in counts:
                offsets.append(cur)
                cur += c
            head_counts[d] = counts
            head_offsets[d] = offsets
            if cur == 0:
                packed_levels[d] = heads[0].levels[d]
                continue
            has_sig = all(h.levels[d].sig_a is not None and h.levels[d].sig_b is not None for h in heads)
            packed_levels[d] = DyadicLevelUnion(
                depth=d,
                coords=torch.cat([h.levels[d].coords.to(dev) for h in heads], dim=0),
                val_a=torch.cat([h.levels[d].val_a.to(dev) for h in heads], dim=0),
                val_b=torch.cat([h.levels[d].val_b.to(dev) for h in heads], dim=0),
                mass_a=torch.cat([h.levels[d].mass_a.to(dev) for h in heads], dim=0),
                mass_b=torch.cat([h.levels[d].mass_b.to(dev) for h in heads], dim=0),
                sig_a=torch.cat([h.levels[d].sig_a.to(dev) for h in heads], dim=0) if has_sig else None,  # type: ignore[union-attr]
                sig_b=torch.cat([h.levels[d].sig_b.to(dev) for h in heads], dim=0) if has_sig else None,  # type: ignore[union-attr]
                conf_a=torch.cat([h.levels[d].conf_a.to(dev) for h in heads], dim=0),
                conf_b=torch.cat([h.levels[d].conf_b.to(dev) for h in heads], dim=0),
                in_a=torch.cat([h.levels[d].in_a.to(dev) for h in heads], dim=0),
                in_b=torch.cat([h.levels[d].in_b.to(dev) for h in heads], dim=0),
                overlap_mask=torch.cat([h.levels[d].overlap_mask.to(dev) for h in heads], dim=0),
            )

        packed_edges: dict[tuple[int, int], DyadicLevelEdges] = {}
        for pos in range(1, len(depths)):
            dp, dc = depths[pos - 1], depths[pos]
            c_parts, p_parts, w_parts = [], [], []
            for h_idx in range(n_heads):
                e = heads[h_idx].edges[(dp, dc)]
                if e.num_edges > 0:
                    c_parts.append(e.child_idx.to(dev) + head_offsets[dc][h_idx])
                    p_parts.append(e.parent_idx.to(dev) + head_offsets[dp][h_idx])
                    w_parts.append(e.weights.to(dev))
            if c_parts:
                packed_edges[(dp, dc)] = DyadicLevelEdges(
                    parent_depth=dp,
                    child_depth=dc,
                    child_idx=torch.cat(c_parts, dim=0),
                    parent_idx=torch.cat(p_parts, dim=0),
                    weights=torch.cat(w_parts, dim=0),
                )
            else:
                packed_edges[(dp, dc)] = DyadicLevelEdges(
                    parent_depth=dp,
                    child_depth=dc,
                    child_idx=torch.empty(0, dtype=torch.int64, device=dev),
                    parent_idx=torch.empty(0, dtype=torch.int64, device=dev),
                    weights=torch.empty(0, dtype=torch.float32, device=dev),
                )

        packed = DyadicUnionGraph(
            head_id=0,
            coord_dim=graph.coord_dim,
            value_dim=graph.value_dim,
            sig_dim=graph.sig_dim,
            depths=depths,
            dense_max_depth=graph.dense_max_depth,
            level_scales=dict(heads[0].level_scales),
            levels=packed_levels,
            edges=packed_edges,
            geometry=graph.geometry,
        )
        return packed, head_counts

    def forward(
        self,
        state_a: LatticeState | LatticeHeadTable,
        state_b: LatticeState | LatticeHeadTable,
        *,
        union_graph: MultiHeadDyadicUnionGraph | None = None,
        ridge_by_depth: float | Mapping[int, float] | None = None,
        return_diagnostics: bool = False,
    ) -> LatticeState | tuple[LatticeState, MergeDiagnostics]:
        graph = union_graph if union_graph is not None else build_dyadic_union_graph(state_a, state_b)

        # Fast batched-head execution: all H heads share identical level_scales -> ONE single GPU pass!
        can_pack = len(graph.heads) > 1 and all(
            h.level_scales == graph.heads[0].level_scales for h in graph.heads[1:]
        )
        if can_pack:
            packed_graph, head_counts = self._pack_multihead_graph(graph)
            with _disable_autocast(next(self.parameters()).device):
                packed_out, h_diag = self._merge_head(packed_graph, ridge_by_depth=ridge_by_depth)
            out_heads: list[LatticeHeadTable] = []
            for h_idx, h_orig in enumerate(graph.heads):
                h_levels: dict[int, LatticeLevelTable] = {}
                for d in graph.depths:
                    tbl_all = packed_out.levels[d]
                    counts = head_counts[d]
                    start = sum(counts[:h_idx])
                    end = start + counts[h_idx]
                    h_levels[d] = LatticeLevelTable(
                        depth=d,
                        coords=tbl_all.coords[start:end],
                        values=tbl_all.values[start:end],
                        mass=tbl_all.mass[start:end],
                        signatures=None if tbl_all.signatures is None else tbl_all.signatures[start:end],
                        conflict=None if tbl_all.conflict is None else tbl_all.conflict[start:end],
                    )
                out_heads.append(
                    LatticeHeadTable(
                        head_id=h_orig.head_id,
                        coord_dim=h_orig.coord_dim,
                        value_dim=h_orig.value_dim,
                        levels=h_levels,
                        sig_dim=h_orig.sig_dim,
                        dense_max_depth=h_orig.dense_max_depth,
                        level_scales=dict(h_orig.level_scales),
                        geometry=h_orig.geometry,
                    )
                )
            merged = LatticeState(
                heads=out_heads,
                coord_dim=graph.coord_dim,
                value_dim=graph.value_dim,
                depths=graph.depths,
                sig_dim=graph.sig_dim,
                dense_max_depth=graph.dense_max_depth,
                router_fingerprint=graph.router_fingerprint,
                geometry=graph.geometry,
            )
            if return_diagnostics:
                return merged, MergeDiagnostics(
                    max_conservation_error=h_diag["max_conservation_error"],
                    total_nodes=h_diag["total_nodes"],
                    overlap_nodes=h_diag["overlap_nodes"],
                    guarded_active_nodes=h_diag["guarded_active_nodes"],
                    disjoint_untouched_nodes=h_diag["disjoint_untouched_nodes"],
                    max_disjoint_residual=h_diag["max_disjoint_residual"],
                    pushdown_norm_by_depth=h_diag["pushdown_norm_by_depth"],
                )
            return merged

        out_heads = []
        max_cons_err = 0.0
        total_nodes = 0
        overlap_nodes = 0
        active_nodes = 0
        disjoint_untouched = 0
        max_disjoint_res = 0.0
        pushdown_by_depth: dict[int, float] = {}

        with _disable_autocast(next(self.parameters()).device):
            for h_graph in graph.heads:
                h_out, h_diag = self._merge_head(h_graph, ridge_by_depth=ridge_by_depth)
                out_heads.append(h_out)
                max_cons_err = max(max_cons_err, h_diag["max_conservation_error"])
                total_nodes += h_diag["total_nodes"]
                overlap_nodes += h_diag["overlap_nodes"]
                active_nodes += h_diag["guarded_active_nodes"]
                disjoint_untouched += h_diag["disjoint_untouched_nodes"]
                max_disjoint_res = max(max_disjoint_res, h_diag["max_disjoint_residual"])
                for d, norm_val in h_diag["pushdown_norm_by_depth"].items():
                    pushdown_by_depth[d] = pushdown_by_depth.get(d, 0.0) + norm_val

        merged = LatticeState(
            heads=out_heads,
            coord_dim=graph.coord_dim,
            value_dim=graph.value_dim,
            depths=graph.depths,
            sig_dim=graph.sig_dim,
            dense_max_depth=graph.dense_max_depth,
            router_fingerprint=graph.router_fingerprint,
            geometry=graph.geometry,
        )
        if return_diagnostics:
            return merged, MergeDiagnostics(
                max_conservation_error=max_cons_err,
                total_nodes=total_nodes,
                overlap_nodes=overlap_nodes,
                guarded_active_nodes=active_nodes,
                disjoint_untouched_nodes=disjoint_untouched,
                max_disjoint_residual=max_disjoint_res,
                pushdown_norm_by_depth=pushdown_by_depth,
            )
        return merged


# =============================================================================
# 4. Frozen Router, Episode Builders & Multi-Step Chained-Rollout Trainer
# =============================================================================


class FrozenLatticeRouter(nn.Module):
    """Deterministic frozen linear router mapping key embeddings ``(N, key_dim)`` to ``(N, H, k)`` in ``(0, 1)^k``."""

    def __init__(
        self,
        key_dim: int,
        num_heads: int,
        coord_dim: int,
        *,
        temperature: float = 1.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.key_dim = int(key_dim)
        self.num_heads = int(num_heads)
        self.coord_dim = int(coord_dim)
        self.temperature = float(temperature)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        proj = torch.randn((key_dim, num_heads * coord_dim), generator=gen, dtype=torch.float32)
        proj = proj / math.sqrt(float(max(key_dim, 1)))
        self.register_buffer("weight", proj)
        for p in self.parameters():
            p.requires_grad_(False)

        digest = hashlib.sha256(proj.numpy().tobytes()).hexdigest()[:16]
        self.fingerprint = f"frozen-router-{key_dim}x{num_heads}x{coord_dim}-{digest}"

    @torch.no_grad()
    def forward(self, keys: torch.Tensor) -> torch.Tensor:
        k_norm = torch.nn.functional.normalize(keys.to(torch.float32), dim=-1, eps=1e-6)
        logits = (k_norm @ self.weight.to(k_norm.device)) * self.temperature
        z = torch.sigmoid(logits).view(-1, self.num_heads, self.coord_dim)
        return z.clamp(1e-4, 1.0 - 1e-4)


@dataclass
class MergeRolloutEpisode:
    """One ``S``-step chained merge rollout episode (``S + 1`` shards + exact cumulative PCG ground truth)."""

    shard_z: list[torch.Tensor]  # S + 1 tensors of shape (N_i, H, k)
    shard_v: list[torch.Tensor]  # S + 1 tensors of shape (N_i, D_v)
    shard_memories: list[LatticeState]  # M_0, ..., M_S
    cumulative_targets: list[LatticeState]  # M^{*(1)}, ..., M^{*(S)}
    shard_sig: list[torch.Tensor] | None = None

    @property
    def num_merge_steps(self) -> int:
        return len(self.cumulative_targets)


def generate_synthetic_episode(
    *,
    num_merge_steps: int = 5,
    num_heads: int = 1,
    coord_dim: int = 2,
    value_dim: int = 16,
    sig_dim: int = 8,
    depths: Sequence[int] = DEFAULT_DYADIC_DEPTHS,
    points_per_shard: int = 20,
    cluster_std: float = 0.08,
    ridge_lambda: float = 5e-3,
    pcg_iters: int = 30,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> MergeRolloutEpisode:
    """Generate a challenging multi-shard episode with coarse overlap and fine-scale separation.

    Each shard occupies a localized topic cluster (plus cross-shard overlap points) with distinct
    semantic target vectors, mimicking real domain KBs that share coarse routing cells while
    diverging at deeper dyadic scales.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    num_shards = num_merge_steps + 1
    sorted_depths = tuple(sorted(int(d) for d in depths))
    dev = torch.device(device)

    shard_z: list[torch.Tensor] = []
    shard_v: list[torch.Tensor] = []
    shard_sig: list[torch.Tensor] = []

    # Place shard centers inside [0.15, 0.85]^k so shards overlap strongly at coarse depths (0, 1, 2, 4)
    # while separating cleanly at deeper dyadic depths (8, 16, ...)
    centers = 0.18 + 0.64 * torch.rand((num_shards, num_heads, coord_dim), generator=gen)
    shard_base_vals = torch.randn((num_shards, value_dim), generator=gen) * 1.2
    shared_val_dir = torch.randn((coord_dim, value_dim), generator=gen) * 0.6

    for s_idx in range(num_shards):
        z_s = (
            centers[s_idx].unsqueeze(0)
            + torch.randn((points_per_shard, num_heads, coord_dim), generator=gen) * cluster_std
        ).clamp(0.02, 0.98)
        # Smooth local variation + shard-specific topic offset
        z_mean = z_s.mean(dim=1) - 0.5  # (N, k)
        v_s = (
            shard_base_vals[s_idx].unsqueeze(0)
            + z_mean @ shared_val_dir
            + torch.randn((points_per_shard, value_dim), generator=gen) * 0.15
        )
        sig_s = (
            torch.nn.functional.normalize(
                torch.randn((points_per_shard, sig_dim), generator=gen), dim=-1
            )
            if sig_dim > 0
            else torch.empty((points_per_shard, 0))
        )
        shard_z.append(z_s.to(dev))
        shard_v.append(v_s.to(dev))
        shard_sig.append(sig_s.to(dev))

    shard_memories: list[LatticeState] = []
    for i in range(num_shards):
        m_i = solve_lattice_pcg(
            shard_z[i],
            shard_v[i],
            sorted_depths,
            signatures=shard_sig[i] if sig_dim > 0 else None,
            ridge_lambda=ridge_lambda,
            max_iters=pcg_iters,
            router_fingerprint="synthetic-router-v1",
        )
        shard_memories.append(m_i)

    cumulative_targets: list[LatticeState] = []
    for s in range(1, num_shards):
        z_cum = torch.cat(shard_z[: s + 1], dim=0)
        v_cum = torch.cat(shard_v[: s + 1], dim=0)
        sig_cum = torch.cat(shard_sig[: s + 1], dim=0) if sig_dim > 0 else None
        m_star = solve_lattice_pcg(
            z_cum,
            v_cum,
            sorted_depths,
            signatures=sig_cum,
            ridge_lambda=ridge_lambda,
            max_iters=pcg_iters,
            router_fingerprint="synthetic-router-v1",
        )
        cumulative_targets.append(m_star)

    return MergeRolloutEpisode(
        shard_z=shard_z,
        shard_v=shard_v,
        shard_memories=shard_memories,
        cumulative_targets=cumulative_targets,
        shard_sig=shard_sig if sig_dim > 0 else None,
    )


def build_episode_from_kv_chunks(
    kv_chunks: Sequence[tuple[torch.Tensor, torch.Tensor]] | tuple[torch.Tensor, torch.Tensor],
    router: FrozenLatticeRouter,
    *,
    depths: Sequence[int] = DEFAULT_DYADIC_DEPTHS,
    num_merge_steps: int | None = None,
    ridge_lambda: float = 5e-3,
    pcg_iters: int = 30,
    sig_dim: int = 0,
    device: torch.device | str | None = None,
) -> MergeRolloutEpisode:
    """Build a ``MergeRolloutEpisode`` from real Chunky/NatLang ``(K, V)`` chunks or a single ``(K, V)`` bank.

    Accepts either:
    - A sequence of ``S + 1`` disjoint ``(keys_i, values_i)`` chunk pairs, OR
    - A single ``(keys, values)`` tuple which is partitioned into ``num_merge_steps + 1`` contiguous chunks.
    """
    if (
        isinstance(kv_chunks, tuple)
        and len(kv_chunks) == 2
        and isinstance(kv_chunks[0], torch.Tensor)
        and isinstance(kv_chunks[1], torch.Tensor)
    ):
        all_k, all_v = kv_chunks
        s_steps = 4 if num_merge_steps is None else int(num_merge_steps)
        n_shards = s_steps + 1
        k_splits = torch.tensor_split(all_k, n_shards, dim=0)
        v_splits = torch.tensor_split(all_v, n_shards, dim=0)
        pairs = [(k, v) for k, v in zip(k_splits, v_splits, strict=True) if k.shape[0] > 0]
    else:
        pairs = list(kv_chunks)  # type: ignore[arg-type]

    if len(pairs) < 2:
        raise ValueError(f"Need at least 2 KV chunks to build a merge episode, got {len(pairs)}")

    dev = torch.device(device) if device is not None else pairs[0][0].device
    sorted_depths = tuple(sorted(int(d) for d in depths))

    shard_z: list[torch.Tensor] = []
    shard_v: list[torch.Tensor] = []
    shard_sig: list[torch.Tensor] = []
    for k_i, v_i in pairs:
        k_dev = k_i.to(device=dev, dtype=torch.float32)
        v_dev = v_i.to(device=dev, dtype=torch.float32)
        z_i = router(k_dev)
        shard_z.append(z_i)
        shard_v.append(v_dev)
        if sig_dim > 0:
            s_i = torch.nn.functional.normalize(k_dev[:, : min(sig_dim, k_dev.shape[-1])], dim=-1)
            if s_i.shape[-1] < sig_dim:
                s_i = torch.nn.functional.pad(s_i, (0, sig_dim - s_i.shape[-1]))
            shard_sig.append(s_i)

    shard_memories = [
        solve_lattice_pcg(
            shard_z[i],
            shard_v[i],
            sorted_depths,
            signatures=shard_sig[i] if sig_dim > 0 else None,
            ridge_lambda=ridge_lambda,
            max_iters=pcg_iters,
            router_fingerprint=router.fingerprint,
        )
        for i in range(len(pairs))
    ]

    cumulative_targets: list[LatticeState] = []
    for s in range(1, len(pairs)):
        z_cum = torch.cat(shard_z[: s + 1], dim=0)
        v_cum = torch.cat(shard_v[: s + 1], dim=0)
        sig_cum = torch.cat(shard_sig[: s + 1], dim=0) if sig_dim > 0 else None
        cumulative_targets.append(
            solve_lattice_pcg(
                z_cum,
                v_cum,
                sorted_depths,
                signatures=sig_cum,
                ridge_lambda=ridge_lambda,
                max_iters=pcg_iters,
                router_fingerprint=router.fingerprint,
            )
        )

    return MergeRolloutEpisode(
        shard_z=shard_z,
        shard_v=shard_v,
        shard_memories=shard_memories,
        cumulative_targets=cumulative_targets,
        shard_sig=shard_sig if sig_dim > 0 else None,
    )


def _lattice_state_mse(pred: LatticeState, target: LatticeState) -> torch.Tensor:
    """Mean squared difference over the exact coordinate union of ``pred`` and ``target``."""
    sq_sum: torch.Tensor | None = None
    count = 0
    for h_idx in range(pred.num_heads):
        hp = pred.heads[h_idx]
        ht = target.heads[h_idx]
        device = next((t.values.device for t in hp.levels.values()), torch.device("cpu"))
        for d in sorted(set(hp.levels.keys()) | set(ht.levels.keys())):
            union, _vp, vt, *_ = _align_two_levels(
                hp.levels.get(d),
                ht.levels.get(d),
                value_dim=pred.value_dim,
                sig_dim=0,
                device=device,
            )
            if union.numel() == 0:
                continue
            # Preserve gradients from pred's values by indexing pred directly
            tbl_p = hp.levels.get(d)
            if tbl_p is not None and tbl_p.num_nodes > 0:
                pos_p = torch.searchsorted(union, tbl_p.coords.to(device))
                vp_grad = torch.zeros_like(vt)
                vp_grad.index_add_(0, pos_p, tbl_p.values.to(device=device, dtype=torch.float32))
            else:
                vp_grad = torch.zeros_like(vt)
            term = ((vp_grad - vt) ** 2).sum()
            sq_sum = term if sq_sum is None else (sq_sum + term)
            count += int(union.shape[0]) * pred.value_dim
    if sq_sum is None or count == 0:
        return torch.tensor(0.0)
    return sq_sum / float(count)


@dataclass(frozen=True)
class RolloutEvalReport:
    """Quantitative comparison of VCycleLatticeMerger vs closed-form & naive baselines on chained rollouts."""

    num_episodes: int
    num_merge_steps: int
    merger_readout_mse: float
    mass_weighted_readout_mse: float
    naive_avg_readout_mse: float
    exact_pcg_readout_mse: float
    merger_readout_cos: float
    mass_weighted_readout_cos: float
    naive_avg_readout_cos: float
    merger_state_mse: float
    mass_weighted_state_mse: float
    step_merger_mse: list[float]
    step_mass_weighted_mse: list[float]
    step_naive_avg_mse: list[float]

    @property
    def mse_reduction_vs_mass_weighted_pct(self) -> float:
        if self.mass_weighted_readout_mse <= 1e-12:
            return 0.0
        return 100.0 * (1.0 - self.merger_readout_mse / self.mass_weighted_readout_mse)

    @property
    def mse_reduction_vs_naive_pct(self) -> float:
        if self.naive_avg_readout_mse <= 1e-12:
            return 0.0
        return 100.0 * (1.0 - self.merger_readout_mse / self.naive_avg_readout_mse)


class ChainedMergeRolloutTrainer:
    """Multi-step, multi-topology rollout trainer for ``VCycleLatticeMerger``.

    Supports:
    - ``merge_topology="chain"``: sequential left-deep merges ``M_hat^(s) = G_phi(M_hat^(s-1), M_s)``
    - ``merge_topology="tree"``: balanced binary-tree merges ``G_phi(G_phi(M_0, M_1), G_phi(M_2, M_3))``
    - ``merge_topology="mixed"``: trains BOTH sequential chains AND balanced binary trees!
    Minimizes state MSE + readout MSE + optional directional cosine loss + optional Matryoshka
    depth-truncated readout loss (preserving ``d <= 4`` and ``d <= 16`` tiers after merging).
    """

    def __init__(
        self,
        merger: VCycleLatticeMerger,
        *,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        readout_weight_mu: float = 2.0,
        state_weight: float = 1.0,
        cos_weight: float = 0.25,
        matryoshka_weight: float = 0.15,
        merge_topology: Literal["chain", "tree", "mixed"] = "chain",
        grad_clip_norm: float = 5.0,
        reduction: Literal["mean", "sum"] = "mean",
    ) -> None:
        self.merger = merger
        self.readout_weight_mu = float(readout_weight_mu)
        self.state_weight = float(state_weight)
        self.cos_weight = float(cos_weight)
        self.matryoshka_weight = float(matryoshka_weight)
        self.merge_topology = merge_topology
        self.grad_clip_norm = float(grad_clip_norm)
        self.reduction = reduction
        self.optimizer = torch.optim.AdamW(
            self.merger.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.history: list[dict[str, float]] = []

        self._step_counter = 0

    def _step_readout_and_matryoshka_loss(
        self, m_hat: LatticeState, m_star: LatticeState, z_cum: torch.Tensor, v_cum: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pred_v = evaluate_lattice(m_hat, z_cum)
        readout_mse = torch.mean((pred_v - v_cum) ** 2)
        state_mse = _lattice_state_mse(m_hat, m_star)

        extra = torch.zeros((), dtype=torch.float32, device=pred_v.device)
        if self.cos_weight > 0.0:
            cos_sim = _safe_cos(pred_v, v_cum)
            extra = extra + self.cos_weight * (1.0 - cos_sim.mean())
        if self.matryoshka_weight > 0.0 and len(m_hat.depths) >= 4:
            # Supervise shallow (d<=4) and mid (d<=16) truncated readouts against M*'s truncated readouts!
            mat_terms = []
            for d_cut in (4, 16):
                if d_cut < max(m_hat.depths) and any(d <= d_cut for d in m_hat.depths):
                    p_sub = evaluate_lattice(m_hat, z_cum, max_depth=d_cut)
                    with torch.no_grad():
                        t_sub = evaluate_lattice(m_star, z_cum, max_depth=d_cut)
                    mat_terms.append(torch.mean((p_sub - t_sub) ** 2))
            if mat_terms:
                extra = extra + self.matryoshka_weight * (sum(mat_terms) / float(len(mat_terms)))
        return state_mse, readout_mse, extra

    def _tree_merge_all(self, shards: Sequence[LatticeState]) -> LatticeState:
        cur = list(shards)
        while len(cur) > 1:
            nxt: list[LatticeState] = []
            for i in range(0, len(cur), 2):
                if i + 1 < len(cur):
                    nxt.append(self.merger(cur[i], cur[i + 1]))  # type: ignore[arg-type]
                else:
                    nxt.append(cur[i])
            cur = nxt
        return cur[0]

    def compute_episode_loss(
        self,
        episode: MergeRolloutEpisode,
        *,
        topology_override: Literal["chain", "tree", "mixed"] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        device = next(self.merger.parameters()).device
        topo = self.merge_topology if topology_override is None else topology_override
        if topo == "mixed":
            # Alternate sequential chain and balanced binary tree across calls so only ONE
            # rollout graph resides in GPU memory at a time (2x lower VRAM, identical coverage!).
            topo = "chain" if (self._step_counter % 2 == 0) else "tree"
            self._step_counter += 1
        steps = episode.num_merge_steps
        total_loss: torch.Tensor | None = None
        total_state_mse = 0.0
        total_readout_mse = 0.0
        n_terms = 0

        if topo in ("chain", "mixed"):
            m_hat = episode.shard_memories[0].to(device)
            for s in range(1, steps + 1):
                m_next = episode.shard_memories[s].to(device)
                m_star = episode.cumulative_targets[s - 1].to(device)
                m_hat = self.merger(m_hat, m_next)  # type: ignore[assignment]

                z_cum = torch.cat(episode.shard_z[: s + 1], dim=0).to(device)
                v_cum = torch.cat(episode.shard_v[: s + 1], dim=0).to(device)
                state_mse, readout_mse, extra = self._step_readout_and_matryoshka_loss(
                    m_hat, m_star, z_cum, v_cum
                )
                if self.reduction == "sum":
                    step_loss = (
                        self.state_weight * state_mse * float(m_hat.total_nodes * m_hat.value_dim)
                        + self.readout_weight_mu * readout_mse * float(v_cum.numel())
                        + extra
                    )
                else:
                    step_loss = (
                        self.state_weight * state_mse
                        + self.readout_weight_mu * readout_mse
                        + extra
                    )
                total_loss = step_loss if total_loss is None else (total_loss + step_loss)
                total_state_mse += float(state_mse.detach().item())
                total_readout_mse += float(readout_mse.detach().item())
                n_terms += 1

        if topo in ("tree", "mixed") and len(episode.shard_memories) >= 3:
            shards_dev = [m.to(device) for m in episode.shard_memories]
            m_tree = self._tree_merge_all(shards_dev)
            m_star_final = episode.cumulative_targets[-1].to(device)
            z_all = torch.cat(episode.shard_z, dim=0).to(device)
            v_all = torch.cat(episode.shard_v, dim=0).to(device)
            state_mse_t, readout_mse_t, extra_t = self._step_readout_and_matryoshka_loss(
                m_tree, m_star_final, z_all, v_all
            )
            tree_loss = (
                self.state_weight * state_mse_t
                + self.readout_weight_mu * readout_mse_t
                + extra_t
            )
            # Weight tree root loss commensurately when mixed with chain steps
            w_tree = float(max(1, steps // 2)) if topo == "mixed" else 1.0
            total_loss = (
                w_tree * tree_loss if total_loss is None else (total_loss + w_tree * tree_loss)
            )
            total_state_mse += float(state_mse_t.detach().item())
            total_readout_mse += float(readout_mse_t.detach().item())
            n_terms += 1

        assert total_loss is not None
        if self.reduction == "mean":
            total_loss = total_loss / float(max(n_terms, 1))
        metrics = {
            "loss": float(total_loss.detach().item()),
            "state_mse": total_state_mse / float(max(n_terms, 1)),
            "readout_mse": total_readout_mse / float(max(n_terms, 1)),
        }
        return total_loss, metrics

    def train_step(self, episodes: Sequence[MergeRolloutEpisode]) -> dict[str, float]:
        self.merger.train()
        self.optimizer.zero_grad(set_to_none=True)

        n_eps = float(len(episodes))
        sum_loss = 0.0
        sum_state_mse = 0.0
        sum_readout_mse = 0.0

        # Accumulate gradients per episode so peak VRAM is O(1 episode) instead of O(batch_size)!
        for ep in episodes:
            ep_loss, ep_metrics = self.compute_episode_loss(ep)
            (ep_loss / n_eps).backward()
            sum_loss += float(ep_loss.detach().item())
            sum_state_mse += ep_metrics["state_mse"]
            sum_readout_mse += ep_metrics["readout_mse"]

        if self.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.merger.parameters(), self.grad_clip_norm)
        self.optimizer.step()

        record = {
            "loss": sum_loss / n_eps,
            "state_mse": sum_state_mse / n_eps,
            "readout_mse": sum_readout_mse / n_eps,
        }
        self.history.append(record)
        return record

    def fit(
        self,
        episodes: Sequence[MergeRolloutEpisode],
        *,
        epochs: int = 20,
        batch_size: int | None = None,
    ) -> list[dict[str, float]]:
        ep_list = list(episodes)
        bs = len(ep_list) if batch_size is None else max(1, int(batch_size))
        epoch_logs: list[dict[str, float]] = []
        for _ in range(epochs):
            losses = []
            s_mses = []
            r_mses = []
            for start in range(0, len(ep_list), bs):
                rec = self.train_step(ep_list[start : start + bs])
                losses.append(rec["loss"])
                s_mses.append(rec["state_mse"])
                r_mses.append(rec["readout_mse"])
            epoch_logs.append(
                {
                    "loss": sum(losses) / len(losses),
                    "state_mse": sum(s_mses) / len(s_mses),
                    "readout_mse": sum(r_mses) / len(r_mses),
                }
            )
        return epoch_logs

    @torch.no_grad()
    def evaluate(self, episodes: Sequence[MergeRolloutEpisode]) -> RolloutEvalReport:
        self.merger.eval()
        device = next(self.merger.parameters()).device
        ep_list = list(episodes)
        if not ep_list:
            raise ValueError("Cannot evaluate on empty episode list")
        max_steps = max(ep.num_merge_steps for ep in ep_list)

        step_m_mse = [0.0 for _ in range(max_steps)]
        step_mw_mse = [0.0 for _ in range(max_steps)]
        step_na_mse = [0.0 for _ in range(max_steps)]
        step_counts = [0 for _ in range(max_steps)]

        final_m_mse = 0.0
        final_mw_mse = 0.0
        final_na_mse = 0.0
        final_pcg_mse = 0.0
        final_m_cos = 0.0
        final_mw_cos = 0.0
        final_na_cos = 0.0
        final_m_smse = 0.0
        final_mw_smse = 0.0

        for ep in ep_list:
            m_hat = ep.shard_memories[0].to(device)
            m_mw = ep.shard_memories[0].to(device)
            m_na = ep.shard_memories[0].to(device)
            steps = ep.num_merge_steps

            for s in range(1, steps + 1):
                m_next = ep.shard_memories[s].to(device)
                m_star = ep.cumulative_targets[s - 1].to(device)
                m_hat = self.merger(m_hat, m_next)  # type: ignore[assignment]
                m_mw = merge_mass_weighted(m_mw, m_next)
                m_na = merge_naive_average(m_na, m_next)

                z_cum = torch.cat(ep.shard_z[: s + 1], dim=0).to(device)
                v_cum = torch.cat(ep.shard_v[: s + 1], dim=0).to(device)

                pv_m = evaluate_lattice(m_hat, z_cum)
                pv_mw = evaluate_lattice(m_mw, z_cum)
                pv_na = evaluate_lattice(m_na, z_cum)

                mse_m = float(torch.mean((pv_m - v_cum) ** 2).item())
                mse_mw = float(torch.mean((pv_mw - v_cum) ** 2).item())
                mse_na = float(torch.mean((pv_na - v_cum) ** 2).item())
                step_m_mse[s - 1] += mse_m
                step_mw_mse[s - 1] += mse_mw
                step_na_mse[s - 1] += mse_na
                step_counts[s - 1] += 1

                if s == steps:
                    pv_pcg = evaluate_lattice(m_star, z_cum)
                    final_m_mse += mse_m
                    final_mw_mse += mse_mw
                    final_na_mse += mse_na
                    final_pcg_mse += float(torch.mean((pv_pcg - v_cum) ** 2).item())
                    final_m_cos += float(
                        torch.nn.functional.cosine_similarity(pv_m, v_cum, dim=-1).mean().item()
                    )
                    final_mw_cos += float(
                        torch.nn.functional.cosine_similarity(pv_mw, v_cum, dim=-1).mean().item()
                    )
                    final_na_cos += float(
                        torch.nn.functional.cosine_similarity(pv_na, v_cum, dim=-1).mean().item()
                    )
                    final_m_smse += float(_lattice_state_mse(m_hat, m_star).item())
                    final_mw_smse += float(_lattice_state_mse(m_mw, m_star).item())

        n_ep = float(len(ep_list))
        return RolloutEvalReport(
            num_episodes=len(ep_list),
            num_merge_steps=max_steps,
            merger_readout_mse=final_m_mse / n_ep,
            mass_weighted_readout_mse=final_mw_mse / n_ep,
            naive_avg_readout_mse=final_na_mse / n_ep,
            exact_pcg_readout_mse=final_pcg_mse / n_ep,
            merger_readout_cos=final_m_cos / n_ep,
            mass_weighted_readout_cos=final_mw_cos / n_ep,
            naive_avg_readout_cos=final_na_cos / n_ep,
            merger_state_mse=final_m_smse / n_ep,
            mass_weighted_state_mse=final_mw_smse / n_ep,
            step_merger_mse=[step_m_mse[i] / max(step_counts[i], 1) for i in range(max_steps)],
            step_mass_weighted_mse=[step_mw_mse[i] / max(step_counts[i], 1) for i in range(max_steps)],
            step_naive_avg_mse=[step_na_mse[i] / max(step_counts[i], 1) for i in range(max_steps)],
        )


__all__ = [
    "ChainedMergeRolloutTrainer",
    "DyadicLevelEdges",
    "DyadicLevelUnion",
    "DyadicUnionGraph",
    "FrozenLatticeRouter",
    "MergeDiagnostics",
    "MergeRolloutEpisode",
    "MultiHeadDyadicUnionGraph",
    "RolloutEvalReport",
    "VCycleLatticeMerger",
    "build_dyadic_union_graph",
    "build_episode_from_kv_chunks",
    "generate_synthetic_episode",
    "merge_mass_weighted",
    "merge_multigrid_pushdown",
    "merge_naive_average",
]
