"""Sparse compression, multi-tier export, mixed-precision quantization, and sparse delta lattices.

Provides the complete compression and storage lifecycle for Differentiable Lattice Memory:
- Exact packed integer coordinates (8 bits/dim in ``int64`` for ``coord_dim <= 8``) and Kuhn
  simplex barycentric interpolation + matrix-free Jacobi-preconditioned Conjugate Gradient (PCG).
- Progressive depth truncation (``truncate_lattice_depth``, ``export_lattice_tier``) producing
  valid smaller KBs for browser (``d <= 4``), laptop (``d <= 16``), and server (``d <= 64``) tiers
  with exact byte accounting (``LatticeFootprint``).
- Energy pruning with opaque dyadic parent-absorption and optional localized PCG re-solve on the
  surviving support (``prune_lattice_by_energy``).
- Depth-graded mixed-precision quantization (``quantize_lattice_graded`` /
  ``dequantize_lattice_graded``):
    * ``d <= 4`` (shallow hot layers): lossless ``bf16`` / ``fp16``
    * ``d in {8, 16}`` (mid layers): symmetric per-group ``int8`` with ``fp16`` scales
    * ``d >= 32`` (deep leaves): true packed ``int4`` (2 nibbles per ``uint8`` byte) with
      per-group ``fp16`` scales
    * Compact key signatures quantized to ``int8`` with ``fp16`` scales
    * Safe portable ``save_compressed_lattice`` / ``load_compressed_lattice`` (``weights_only=True``)
- Sparse delta lattices (``extract_sparse_delta``, ``apply_sparse_delta``, ``subtract_sparse_delta``)
  for portable per-package KBs and exact linear unlearning.
"""

from __future__ import annotations

import math
import os
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch


def _unique_1d_safe(
    x: torch.Tensor, *, sorted: bool = True, return_inverse: bool = False
) -> Any:
    """`torch.unique` wrapper safe on TorchTPU (`PrivateUse1` / `tpu`) and XLA devices."""
    if x.device.type in ("xla", "tpu"):
        res = torch.unique(x.detach().cpu(), sorted=sorted, return_inverse=return_inverse)
        if isinstance(res, tuple):
            return tuple(t.to(x.device) for t in res)
        return res.to(x.device)
    return torch.unique(x, sorted=sorted, return_inverse=return_inverse)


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

# =============================================================================
# Defaults & Core Lattice State Containers (duck-type compatible with chunky.kb.lattice)
# =============================================================================

DEFAULT_DYADIC_DEPTHS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
DEFAULT_VALUE_DIM: int = 1024


@dataclass
class LatticeLevelTable:
    """Sparse (or dense-populated) lattice values at a single dyadic resolution ``depth``."""

    depth: int
    coords: torch.Tensor  # (N,) int64 sorted packed coordinates (8 bits/dim, coord_dim <= 8)
    values: torch.Tensor  # (N, value_dim) floating tensor
    mass: torch.Tensor  # (N,) float32 accumulated precision/occupancy mass c(x) >= 0
    signatures: torch.Tensor | None = None  # (N, sig_dim) optional mass-weighted key signatures
    conflict: torch.Tensor | None = None  # (N,) optional float32 conflict energy v(x) >= 0

    @property
    def num_nodes(self) -> int:
        return int(self.coords.shape[0])

    @property
    def value_dim(self) -> int:
        return int(self.values.shape[-1]) if self.values.ndim >= 2 else 0

    @property
    def sig_dim(self) -> int:
        if self.signatures is None or self.signatures.ndim < 2:
            return 0
        return int(self.signatures.shape[-1])

    def clone(self) -> LatticeLevelTable:
        return LatticeLevelTable(
            depth=self.depth,
            coords=self.coords.clone(),
            values=self.values.clone(),
            mass=self.mass.clone(),
            signatures=None if self.signatures is None else self.signatures.clone(),
            conflict=None if self.conflict is None else self.conflict.clone(),
        )

    def to(self, device: torch.device | str) -> LatticeLevelTable:
        return LatticeLevelTable(
            depth=self.depth,
            coords=self.coords.to(device),
            values=self.values.to(device),
            mass=self.mass.to(device),
            signatures=None if self.signatures is None else self.signatures.to(device),
            conflict=None if self.conflict is None else self.conflict.to(device),
        )


@dataclass
class LatticeHeadTable:
    """Multiscale dyadic lattice tables for one routing head."""

    head_id: int
    coord_dim: int
    value_dim: int
    levels: dict[int, LatticeLevelTable] = field(default_factory=dict)
    sig_dim: int = 0
    dense_max_depth: int = 4
    level_scales: dict[int, float] = field(default_factory=dict)
    geometry: Literal["cube", "simplex"] = "cube"

    def sorted_depths(self) -> tuple[int, ...]:
        return tuple(sorted(self.levels.keys()))

    def scale_for(self, depth: int) -> float:
        return float(self.level_scales.get(depth, 1.0))

    @property
    def total_nodes(self) -> int:
        return sum(tbl.num_nodes for tbl in self.levels.values())

    def clone(self) -> LatticeHeadTable:
        return LatticeHeadTable(
            head_id=self.head_id,
            coord_dim=self.coord_dim,
            value_dim=self.value_dim,
            levels={d: tbl.clone() for d, tbl in self.levels.items()},
            sig_dim=self.sig_dim,
            dense_max_depth=self.dense_max_depth,
            level_scales=dict(self.level_scales),
            geometry=self.geometry,
        )

    def to(self, device: torch.device | str) -> LatticeHeadTable:
        return LatticeHeadTable(
            head_id=self.head_id,
            coord_dim=self.coord_dim,
            value_dim=self.value_dim,
            levels={d: tbl.to(device) for d, tbl in self.levels.items()},
            sig_dim=self.sig_dim,
            dense_max_depth=self.dense_max_depth,
            level_scales=dict(self.level_scales),
            geometry=self.geometry,
        )


@dataclass
class LatticeState:
    """Full multi-head Differentiable Lattice Memory state."""

    heads: list[LatticeHeadTable]
    coord_dim: int
    value_dim: int
    depths: tuple[int, ...]
    sig_dim: int = 0
    dense_max_depth: int = 4
    router_fingerprint: str = ""
    geometry: Literal["cube", "simplex"] = "cube"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_heads(self) -> int:
        return len(self.heads)

    @property
    def total_nodes(self) -> int:
        return sum(h.total_nodes for h in self.heads)

    def clone(self) -> LatticeState:
        return LatticeState(
            heads=[h.clone() for h in self.heads],
            coord_dim=self.coord_dim,
            value_dim=self.value_dim,
            depths=tuple(self.depths),
            sig_dim=self.sig_dim,
            dense_max_depth=self.dense_max_depth,
            router_fingerprint=self.router_fingerprint,
            geometry=self.geometry,
            metadata=dict(self.metadata),
        )

    def to(self, device: torch.device | str) -> LatticeState:
        return LatticeState(
            heads=[h.to(device) for h in self.heads],
            coord_dim=self.coord_dim,
            value_dim=self.value_dim,
            depths=tuple(self.depths),
            sig_dim=self.sig_dim,
            dense_max_depth=self.dense_max_depth,
            router_fingerprint=self.router_fingerprint,
            geometry=self.geometry,
            metadata=dict(self.metadata),
        )


# =============================================================================
# Direct Bridge to chunky.kb.lattice (DifferentiableLatticeMemory / LatticeMemoryState)
# =============================================================================


def from_lattice_memory_state(
    mem_state: Any,
    config: Any,
    *,
    router_fingerprint: str = "",
    min_mass_threshold: float | None = None,
    include_empty_dense: bool = False,
) -> LatticeState:
    """Convert ``chunky.kb.lattice.LatticeMemoryState`` + ``LatticeConfig`` into ``LatticeState``.

    Handles exact combinatorial unranking for dense levels (``d <= dense_max_depth``), strips
    packed depth tags from deep open-addressed slots, and converts stored mass-weighted signature
    sums into per-node mean signatures.
    """
    from lattice_memory.core import (
        build_binomial_table,
        combinatorial_unrank,
        unpack_lattice_coords,
    )

    device = mem_state.dense_values.device
    k = int(config.simplex_dim)
    num_heads = int(config.num_heads)
    value_dim = int(config.effective_value_dim)
    sig_dim = int(config.signature_dim)
    depths = tuple(int(d) for d in config.dyadic_depths)
    dense_layout = config.dense_level_layout()
    max_n = max(depths) + k
    binom = build_binomial_table(max_n, k, device=device)
    mass_thresh = (
        float(config.min_mass_threshold) if min_mass_threshold is None else float(min_mass_threshold)
    )
    depth_to_idx = {d: i for i, d in enumerate(depths)}

    heads: list[LatticeHeadTable] = []
    for h_idx in range(num_heads):
        levels: dict[int, LatticeLevelTable] = {}
        for d in depths:
            if d <= config.dense_max_depth:
                offset, count = dense_layout[d]
                sl = slice(offset, offset + count)
                d_vals = mem_state.dense_values[h_idx, sl].to(torch.float32)
                d_mass = mem_state.dense_mass[h_idx, sl].to(torch.float32)
                d_sig_sum = mem_state.dense_signatures[h_idx, sl].to(torch.float32)
                d_conf = mem_state.dense_conflict[h_idx, sl].to(torch.float32)

                ranks = torch.arange(count, dtype=torch.long, device=device)
                coords_unp = combinatorial_unrank(ranks, d, k, binom)
                packed = pack_coords(coords_unp)

                if not include_empty_dense:
                    keep = d_mass > mass_thresh
                    packed = packed[keep]
                    d_vals = d_vals[keep]
                    d_mass = d_mass[keep]
                    d_sig_sum = d_sig_sum[keep]
                    d_conf = d_conf[keep]

                d_sigs = torch.where(
                    d_mass.unsqueeze(-1) > 1e-8,
                    d_sig_sum / d_mass.clamp_min(1e-8).unsqueeze(-1),
                    torch.zeros_like(d_sig_sum),
                )
                levels[d] = sort_level_table(
                    LatticeLevelTable(
                        depth=d,
                        coords=packed.contiguous(),
                        values=d_vals.contiguous(),
                        mass=d_mass.contiguous(),
                        signatures=d_sigs.contiguous() if sig_dim > 0 else None,
                        conflict=d_conf.contiguous(),
                    )
                )
            else:
                d_idx = depth_to_idx[d]
                slot_mask = (mem_state.deep_packed_coords[h_idx] != -1) & (
                    mem_state.deep_depth_idx[h_idx] == d_idx
                )
                if bool(slot_mask.any().item()):
                    raw_packed = mem_state.deep_packed_coords[h_idx, slot_mask]
                    coords_unp = unpack_lattice_coords(raw_packed, k)
                    packed = pack_coords(coords_unp)
                    d_vals = mem_state.deep_values[h_idx, slot_mask].to(torch.float32)
                    d_mass = mem_state.deep_mass[h_idx, slot_mask].to(torch.float32)
                    d_sig_sum = mem_state.deep_signatures[h_idx, slot_mask].to(torch.float32)
                    d_conf = mem_state.deep_conflict[h_idx, slot_mask].to(torch.float32)
                    d_sigs = torch.where(
                        d_mass.unsqueeze(-1) > 1e-8,
                        d_sig_sum / d_mass.clamp_min(1e-8).unsqueeze(-1),
                        torch.zeros_like(d_sig_sum),
                    )
                    levels[d] = sort_level_table(
                        LatticeLevelTable(
                            depth=d,
                            coords=packed.contiguous(),
                            values=d_vals.contiguous(),
                            mass=d_mass.contiguous(),
                            signatures=d_sigs.contiguous() if sig_dim > 0 else None,
                            conflict=d_conf.contiguous(),
                        )
                    )
                else:
                    levels[d] = LatticeLevelTable(
                        depth=d,
                        coords=torch.empty(0, dtype=torch.int64, device=device),
                        values=torch.empty((0, value_dim), dtype=torch.float32, device=device),
                        mass=torch.empty(0, dtype=torch.float32, device=device),
                        signatures=torch.empty((0, sig_dim), dtype=torch.float32, device=device)
                        if sig_dim > 0
                        else None,
                        conflict=torch.empty(0, dtype=torch.float32, device=device),
                    )

        heads.append(
            LatticeHeadTable(
                head_id=h_idx,
                coord_dim=k,
                value_dim=value_dim,
                levels=levels,
                sig_dim=sig_dim,
                dense_max_depth=int(config.dense_max_depth),
                level_scales={d: 1.0 for d in depths},
                geometry="simplex",
            )
        )

    return LatticeState(
        heads=heads,
        coord_dim=k,
        value_dim=value_dim,
        depths=depths,
        sig_dim=sig_dim,
        dense_max_depth=int(config.dense_max_depth),
        router_fingerprint=router_fingerprint,
        geometry="simplex",
    )


def to_lattice_memory_state(
    state: LatticeState | LatticeHeadTable,
    config: Any,
    *,
    template: Any | None = None,
) -> Any:
    """Convert a ``LatticeState(geometry='simplex')`` back into ``chunky.kb.lattice.LatticeMemoryState``."""
    from lattice_memory.core import (
        LatticeMemoryState,
        build_binomial_table,
        combinatorial_rank,
        pack_lattice_coords,
    )

    st = coerce_lattice_state(state)
    device = next(
        (tbl.values.device for h in st.heads for tbl in h.levels.values()),
        torch.device("cpu"),
    )
    out = LatticeMemoryState.empty(config, device=device)
    k = int(config.simplex_dim)
    depths = tuple(int(d) for d in config.dyadic_depths)
    depth_to_idx = {d: i for i, d in enumerate(depths)}
    dense_layout = config.dense_level_layout()
    binom = build_binomial_table(max(depths) + k, k, device=device)

    for h_idx, head in enumerate(st.heads):
        if h_idx >= int(config.num_heads):
            break
        for d, tbl in sorted(head.levels.items()):
            if tbl.num_nodes == 0 or d not in depth_to_idx:
                continue
            unpacked = unpack_coords(tbl.coords, k)
            vals_t = tbl.values.to(device=device, dtype=out.dense_values.dtype)
            mass_t = tbl.mass.to(device=device, dtype=torch.float32)
            sig_sum = (
                tbl.signatures.to(device=device, dtype=torch.float32) * mass_t.unsqueeze(-1)
                if tbl.signatures is not None and tbl.sig_dim == int(config.signature_dim)
                else torch.zeros(
                    (tbl.num_nodes, int(config.signature_dim)), dtype=torch.float32, device=device
                )
            )
            conf_t = (
                tbl.conflict.to(device=device, dtype=torch.float32)
                if tbl.conflict is not None
                else torch.zeros(tbl.num_nodes, dtype=torch.float32, device=device)
            )

            if d <= config.dense_max_depth:
                offset, _ = dense_layout[d]
                ranks = combinatorial_rank(unpacked, d, k, binom) + offset
                out.dense_values[h_idx, ranks] = vals_t
                out.dense_mass[h_idx, ranks] = mass_t
                out.dense_signatures[h_idx, ranks] = sig_sum
                out.dense_conflict[h_idx, ranks] = conf_t
            else:
                d_idx = depth_to_idx[d]
                packed_tagged = pack_lattice_coords(unpacked, d_idx)
                d_ids = torch.full((tbl.num_nodes,), d_idx, dtype=torch.int16, device=device)
                slots = out.allocate_deep_slots_head(
                    h_idx, packed_tagged, d_ids, int(config.max_probe_steps)
                )
                placed = slots >= 0
                if bool(placed.any().item()):
                    s_ok = slots[placed]
                    out.deep_values[h_idx, s_ok] = vals_t[placed]
                    out.deep_mass[h_idx, s_ok] = mass_t[placed]
                    out.deep_signatures[h_idx, s_ok] = sig_sum[placed]
                    out.deep_conflict[h_idx, s_ok] = conf_t[placed]

    if template is not None and getattr(template, "overflow_count", 0) > 0:
        c = int(template.overflow_count)
        out.overflow_keys[:c].copy_(template.overflow_keys[:c].to(device))
        out.overflow_values[:c].copy_(
            template.overflow_values[:c].to(device=device, dtype=out.overflow_values.dtype)
        )
        out.overflow_omegas[:c].copy_(template.overflow_omegas[:c].to(device))
        out.overflow_count = c
        out.overflow_ptr = int(template.overflow_ptr)

    out.has_writes = st.total_nodes > 0 or out.overflow_count > 0
    return out


def coerce_lattice_state(obj: Any) -> LatticeState:
    """Accept a ``LatticeState``, ``LatticeHeadTable``, ``DifferentiableLatticeMemory``, or duck-typed lattice."""
    if isinstance(obj, LatticeState):
        return obj
    if isinstance(obj, LatticeHeadTable):
        return LatticeState(
            heads=[obj],
            coord_dim=obj.coord_dim,
            value_dim=obj.value_dim,
            depths=obj.sorted_depths(),
            sig_dim=obj.sig_dim,
            dense_max_depth=obj.dense_max_depth,
            geometry=obj.geometry,
        )
    if hasattr(obj, "main_state") and hasattr(obj, "config"):
        return from_lattice_memory_state(obj.main_state, obj.config)
    # Duck-typed adapter for sibling lattice.py containers (e.g., LatticeState / LatticeMemory)
    if hasattr(obj, "to_lattice_state") and callable(obj.to_lattice_state):
        return coerce_lattice_state(obj.to_lattice_state())
    if hasattr(obj, "export_state") and callable(obj.export_state):
        return coerce_lattice_state(obj.export_state())
    if hasattr(obj, "heads"):
        raw_heads = list(obj.heads)
        heads: list[LatticeHeadTable] = []
        all_depths: set[int] = set()
        for idx, rh in enumerate(raw_heads):
            if isinstance(rh, LatticeHeadTable):
                heads.append(rh)
                all_depths.update(rh.levels.keys())
                continue
            levels: dict[int, LatticeLevelTable] = {}
            raw_levels = getattr(rh, "levels", {})
            for d, rtbl in raw_levels.items():
                d_int = int(d)
                all_depths.add(d_int)
                if isinstance(rtbl, LatticeLevelTable):
                    levels[d_int] = rtbl
                else:
                    coords = getattr(rtbl, "coords", getattr(rtbl, "packed_coords", None))
                    values = getattr(rtbl, "values", getattr(rtbl, "payloads", None))
                    mass = getattr(rtbl, "mass", getattr(rtbl, "counts", None))
                    sigs = getattr(rtbl, "signatures", getattr(rtbl, "sigs", None))
                    conflict = getattr(rtbl, "conflict", getattr(rtbl, "conflict_energy", None))
                    if coords is None or values is None:
                        raise TypeError(f"Unsupported lattice level table type: {type(rtbl)!r}")
                    if mass is None:
                        mass = torch.ones(
                            coords.shape[0], dtype=torch.float32, device=values.device
                        )
                    levels[d_int] = LatticeLevelTable(
                        depth=d_int,
                        coords=coords.to(torch.int64),
                        values=values,
                        mass=mass.to(torch.float32),
                        signatures=sigs,
                        conflict=None if conflict is None else conflict.to(torch.float32),
                    )
            coord_dim = int(getattr(rh, "coord_dim", getattr(obj, "coord_dim", 4)))
            value_dim = int(getattr(rh, "value_dim", getattr(obj, "value_dim", 0)))
            sig_dim = int(getattr(rh, "sig_dim", getattr(obj, "sig_dim", 0)))
            if value_dim == 0 and levels:
                value_dim = next(iter(levels.values())).value_dim
            if sig_dim == 0 and levels:
                for tbl in levels.values():
                    if tbl.sig_dim > 0:
                        sig_dim = tbl.sig_dim
                        break
            level_scales = dict(getattr(rh, "level_scales", {}))
            heads.append(
                LatticeHeadTable(
                    head_id=int(getattr(rh, "head_id", idx)),
                    coord_dim=coord_dim,
                    value_dim=value_dim,
                    levels=levels,
                    sig_dim=sig_dim,
                    dense_max_depth=int(
                        getattr(rh, "dense_max_depth", getattr(obj, "dense_max_depth", 4))
                    ),
                    level_scales=level_scales,
                )
            )
        depths = tuple(sorted(getattr(obj, "depths", all_depths)))
        coord_dim = int(getattr(obj, "coord_dim", heads[0].coord_dim if heads else 4))
        value_dim = int(getattr(obj, "value_dim", heads[0].value_dim if heads else 0))
        sig_dim = int(getattr(obj, "sig_dim", heads[0].sig_dim if heads else 0))
        return LatticeState(
            heads=heads,
            coord_dim=coord_dim,
            value_dim=value_dim,
            depths=depths,
            sig_dim=sig_dim,
            dense_max_depth=int(getattr(obj, "dense_max_depth", 4)),
            router_fingerprint=str(getattr(obj, "router_fingerprint", "")),
            metadata=dict(getattr(obj, "metadata", {})),
        )
    raise TypeError(f"Cannot coerce object of type {type(obj)!r} into LatticeState")


# =============================================================================
# Exact Packed Coordinates, Kuhn Simplex Barycentric Interpolation & PCG Solver
# =============================================================================


def pack_coords(coords: torch.Tensor) -> torch.Tensor:
    """Pack integer lattice coordinates ``(..., k)`` (``k <= 8``, values in ``[0, 255]``) into ``int64``."""
    if coords.ndim < 1:
        raise ValueError(f"Expected coords with ndim >= 1, got shape {tuple(coords.shape)}")
    coord_dim = int(coords.shape[-1])
    if coord_dim < 1 or coord_dim > 8:
        raise ValueError(f"coord_dim must be in [1, 8] for 8-bit int64 packing, got {coord_dim}")
    c = coords.to(torch.int64)
    if c.numel() > 0:
        c_min = int(c.min().item())
        c_max = int(c.max().item())
        if c_min < 0 or c_max > 255:
            raise ValueError(
                f"Coordinate values must be in [0, 255] for 8-bit packing, got [{c_min}, {c_max}]"
            )
    shifts = torch.arange(coord_dim, dtype=torch.int64, device=c.device) * 8
    # Use bitwise-safe sum (each 8-bit lane is disjoint)
    packed = torch.zeros(c.shape[:-1], dtype=torch.int64, device=c.device)
    for m in range(coord_dim):
        packed = packed | ((c[..., m] & 0xFF) << shifts[m])
    return packed


def unpack_coords(packed: torch.Tensor, coord_dim: int) -> torch.Tensor:
    """Unpack ``int64`` packed coordinates ``(...,)`` into ``(..., coord_dim)`` ``int64`` in ``[0, 255]``."""
    if coord_dim < 1 or coord_dim > 8:
        raise ValueError(f"coord_dim must be in [1, 8], got {coord_dim}")
    p = packed.to(torch.int64)
    lanes = [(p >> (8 * m)) & 0xFF for m in range(coord_dim)]
    return torch.stack(lanes, dim=-1)


def sort_level_table(table: LatticeLevelTable) -> LatticeLevelTable:
    """Ensure ``coords`` are strictly sorted ascending (required for O(log N) searchsorted)."""
    if table.num_nodes <= 1:
        return table
    order = torch.argsort(table.coords)
    return LatticeLevelTable(
        depth=table.depth,
        coords=table.coords[order],
        values=table.values[order],
        mass=table.mass[order],
        signatures=None if table.signatures is None else table.signatures[order],
        conflict=None if table.conflict is None else table.conflict[order],
    )


def kuhn_barycentric_lookup(z: torch.Tensor, depth: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Kuhn / Freudenthal simplex vertices and barycentric weights for ``z in [0, 1]^k``.

    Args:
        z: ``(..., k)`` normalized routing coordinates in ``[0, 1]^k``.
        depth: dyadic resolution ``d >= 0`` (``0`` = root cell, ``d >= 1`` = grid ``{0, ..., d}^k``).

    Returns:
        vertices: ``(..., V, k)`` integer coordinates in ``{0, ..., depth}^k`` where ``V = 1``
            for ``depth == 0`` and ``V = k + 1`` for ``depth >= 1``.
        weights: ``(..., V)`` exact non-negative barycentric weights summing to 1, such that
            ``sum_j weights[..., j, None] * vertices[..., j, :] == depth * clamp(z, 0, 1)``.
    """
    if depth < 0 or depth > 255:
        raise ValueError(f"depth must be in [0, 255], got {depth}")
    coord_dim = int(z.shape[-1])
    leading = z.shape[:-1]
    device = z.device
    dtype = z.dtype if z.is_floating_point() else torch.float32

    if depth == 0:
        verts = torch.zeros((*leading, 1, coord_dim), dtype=torch.int64, device=device)
        weights = torch.ones((*leading, 1), dtype=dtype, device=device)
        return verts, weights

    zf = z.to(torch.float32).clamp(0.0, 1.0)
    p = zf * float(depth)
    # Clamp floor to [0, depth - 1] so boundary p == depth yields f == 1.0 and stays in [0, depth]
    q = torch.floor(p).clamp(0.0, float(depth - 1)).to(torch.int64)
    f = (p - q.to(torch.float32)).clamp(0.0, 1.0)

    # Sort fractional coordinates descending: f_sorted[..., 0] >= ... >= f_sorted[..., k-1]
    f_sorted, perm = torch.sort(f, dim=-1, descending=True, stable=True)

    # Build k+1 simplex vertices: v_0 = q, v_j = v_{j-1} + e_{perm[..., j-1]}
    eye = torch.eye(coord_dim, dtype=torch.int64, device=device)
    step_dirs = eye[perm]  # (..., k, k)
    cum_steps = torch.cumsum(step_dirs, dim=-2)  # (..., k, k)
    zeros = torch.zeros((*leading, 1, coord_dim), dtype=torch.int64, device=device)
    offsets = torch.cat([zeros, cum_steps], dim=-2)  # (..., k+1, k)
    verts = q.unsqueeze(-2) + offsets  # (..., k+1, k)

    # Exact barycentric weights: w_0 = 1 - f_sorted[0], w_j = f_sorted[j-1] - f_sorted[j], w_k = f_sorted[k-1]
    ones_pad = torch.ones((*leading, 1), dtype=torch.float32, device=device)
    zeros_pad = torch.zeros((*leading, 1), dtype=torch.float32, device=device)
    f_ext = torch.cat([ones_pad, f_sorted, zeros_pad], dim=-1)  # (..., k+2)
    weights = (f_ext[..., :-1] - f_ext[..., 1:]).clamp_min(0.0).to(dtype)
    return verts, weights


def dyadic_parent_barycentric(
    child_coords_packed: torch.Tensor,
    child_depth: int,
    parent_depth: int,
    coord_dim: int,
    *,
    geometry: Literal["cube", "simplex"] = "cube",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact Kuhn barycentric parent coordinates and weights for sparse child nodes.

    Supports both ``geometry="cube"`` (``[0, d]^k``) and ``geometry="simplex"``
    (``L_d = {x >= 0 : sum(x) = d}``, matching ``chunky.kb.lattice.kuhn_barycentric_triangulate``).
    """
    n_child = int(child_coords_packed.shape[0])
    device = child_coords_packed.device
    if n_child == 0:
        return (
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.float32, device=device),
        )
    if parent_depth >= child_depth:
        raise ValueError(
            f"parent_depth ({parent_depth}) must be strictly less than child_depth ({child_depth})"
        )

    if parent_depth == 0:
        child_idx = torch.arange(n_child, dtype=torch.int64, device=device)
        parent_packed = torch.zeros(n_child, dtype=torch.int64, device=device)
        weights = torch.ones(n_child, dtype=torch.float32, device=device)
        return child_idx, parent_packed, weights

    unpacked = unpack_coords(child_coords_packed, coord_dim)  # (N, k)

    if geometry == "simplex":
        from lattice_memory.core import kuhn_barycentric_triangulate

        p = unpacked.to(torch.float32) / float(child_depth)
        verts, w = kuhn_barycentric_triangulate(p, parent_depth)
        v_packed = pack_coords(verts)
        keep = w > 1e-7
        child_idx = (
            torch.arange(n_child, dtype=torch.int64, device=device).unsqueeze(-1).expand_as(keep)
        )
        return child_idx[keep], v_packed[keep], w[keep].to(torch.float32)

    if child_depth == 2 * parent_depth:
        # Exact dyadic Kuhn simplex refinement: p = x / 2 -> floor(x/2) & ceil(x/2)
        c_lo = unpacked >> 1
        c_hi = (unpacked + 1) >> 1
        has_odd = ((unpacked & 1) != 0).any(dim=-1)  # (N,)

        lo_packed = pack_coords(c_lo)
        hi_packed = pack_coords(c_hi)

        idx_all = torch.arange(n_child, dtype=torch.int64, device=device)
        even_mask = ~has_odd
        odd_mask = has_odd

        even_idx = idx_all[even_mask]
        even_par = lo_packed[even_mask]
        even_w = torch.ones(even_idx.shape[0], dtype=torch.float32, device=device)

        odd_idx = idx_all[odd_mask]
        odd_lo = lo_packed[odd_mask]
        odd_hi = hi_packed[odd_mask]
        half = torch.full((odd_idx.shape[0],), 0.5, dtype=torch.float32, device=device)

        child_idx = torch.cat([even_idx, odd_idx, odd_idx], dim=0)
        parent_packed = torch.cat([even_par, odd_lo, odd_hi], dim=0)
        weights = torch.cat([even_w, half, half], dim=0)
        return child_idx, parent_packed, weights

    # General exact Kuhn simplex barycentric prolongation from child_depth -> parent_depth
    z = unpacked.to(torch.float32) / float(child_depth)
    verts, w = kuhn_barycentric_lookup(z, parent_depth)  # (N, k+1, k), (N, k+1)
    v_packed = pack_coords(verts)  # (N, k+1)
    keep = w > 1e-7
    child_idx = torch.arange(n_child, dtype=torch.int64, device=device).unsqueeze(-1).expand_as(keep)
    return child_idx[keep], v_packed[keep], w[keep].to(torch.float32)


def _lookup_sorted_coords(
    table_coords: torch.Tensor, query_coords: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized O(log N) exact lookup of ``query_coords`` in sorted ``table_coords``."""
    n_table = int(table_coords.shape[0])
    if n_table == 0:
        return (
            torch.zeros_like(query_coords, dtype=torch.int64),
            torch.zeros_like(query_coords, dtype=torch.bool),
        )
    idx = torch.searchsorted(table_coords, query_coords)
    in_bounds = idx < n_table
    safe_idx = idx.clamp(max=n_table - 1)
    found = in_bounds & (table_coords[safe_idx] == query_coords)
    return safe_idx, found


def evaluate_lattice_head(
    head: LatticeHeadTable,
    z: torch.Tensor,
    *,
    max_depth: int | None = None,
) -> torch.Tensor:
    """Differentiable multiscale sparse barycentric readout for a single head.

    Args:
        head: ``LatticeHeadTable`` with sorted packed ``coords`` per depth.
        z: ``(N, k)`` routing coordinates in ``[0, 1]^k``.
        max_depth: optional truncation ceiling; only depths ``d <= max_depth`` are evaluated.

    Returns:
        out: ``(N, value_dim)`` float32 readout tensor (differentiable w.r.t. ``level.values``).
    """
    n_queries = int(z.shape[0])
    device = z.device
    out = torch.zeros((n_queries, head.value_dim), dtype=torch.float32, device=device)
    if n_queries == 0:
        return out

    for depth in head.sorted_depths():
        if max_depth is not None and depth > max_depth:
            continue
        tbl = head.levels[depth]
        if tbl.num_nodes == 0:
            continue
        if head.geometry == "simplex":
            from lattice_memory.core import kuhn_barycentric_triangulate

            verts, weights = kuhn_barycentric_triangulate(z, depth)
        else:
            verts, weights = kuhn_barycentric_lookup(z, depth)  # (N, V, k), (N, V)
        packed = pack_coords(verts)  # (N, V)
        idx, found = _lookup_sorted_coords(tbl.coords, packed)
        eff_w = weights.to(torch.float32) * found.to(torch.float32)  # (N, V)
        gathered = tbl.values[idx].to(torch.float32)  # (N, V, D)
        level_out = (gathered * eff_w.unsqueeze(-1)).sum(dim=-2)  # (N, D)
        scale = head.scale_for(depth)
        out = out + (level_out * scale if scale != 1.0 else level_out)
    return out


def evaluate_lattice(
    state: LatticeState | LatticeHeadTable,
    z_heads: torch.Tensor,
    *,
    max_depth: int | None = None,
    head_reduce: Literal["mean", "sum"] = "mean",
) -> torch.Tensor:
    """Differentiable multi-head lattice readout.

    Args:
        state: ``LatticeState`` (or single ``LatticeHeadTable``).
        z_heads: ``(N, H, k)`` per-head coordinates in ``[0, 1]^k``, or ``(N, k)`` when ``H == 1``.
        max_depth: optional maximum depth to include.
        head_reduce: how to combine head readouts (``"mean"`` or ``"sum"``).
    """
    st = coerce_lattice_state(state)
    if z_heads.ndim == 2:
        if st.num_heads != 1:
            raise ValueError(
                f"Expected z_heads shape (N, {st.num_heads}, {st.coord_dim}), got {tuple(z_heads.shape)}"
            )
        z_in = z_heads.unsqueeze(1)
    elif z_heads.ndim == 3:
        if int(z_heads.shape[1]) != st.num_heads:
            raise ValueError(
                f"Head count mismatch: z_heads has {z_heads.shape[1]}, state has {st.num_heads}"
            )
        z_in = z_heads
    else:
        raise ValueError(f"Expected z_heads with 2 or 3 dims, got shape {tuple(z_heads.shape)}")

    acc: torch.Tensor | None = None
    for h_idx, head in enumerate(st.heads):
        h_out = evaluate_lattice_head(head, z_in[:, h_idx, :], max_depth=max_depth)
        acc = h_out if acc is None else (acc + h_out)
    assert acc is not None
    if head_reduce == "mean" and st.num_heads > 1:
        acc = acc / float(st.num_heads)
    return acc


def _build_head_sparse_design(
    z: torch.Tensor,
    depths: Sequence[int],
    level_scales: Mapping[int, float] | None = None,
    allowed_coords: Mapping[int, torch.Tensor] | None = None,
    geometry: Literal["cube", "simplex"] = "cube",
) -> tuple[
    dict[int, torch.Tensor],  # depth -> sorted coords (N_d,)
    dict[int, int],  # depth -> global offset in flattened parameter vector
    int,  # total_nodes
    torch.Tensor,  # row_idx (nnz,) query index
    torch.Tensor,  # col_idx (nnz,) global node index
    torch.Tensor,  # val_w (nnz,) effective weight gamma_d * lambda_{d, j}
    torch.Tensor,  # diag_wtw (total_nodes,) sum_n w_n(x)^2
]:
    """Assemble matrix-free COO sparse design operator W for a single head across all depths."""
    n_queries = int(z.shape[0])
    device = z.device
    coords_by_depth: dict[int, torch.Tensor] = {}
    offsets: dict[int, int] = {}
    row_parts: list[torch.Tensor] = []
    col_parts: list[torch.Tensor] = []
    w_parts: list[torch.Tensor] = []

    offset = 0
    for depth in sorted(depths):
        scale = float(level_scales.get(depth, 1.0)) if level_scales is not None else 1.0
        if n_queries == 0:
            c_sorted = (
                allowed_coords[depth].to(device=device, dtype=torch.int64)
                if allowed_coords is not None and depth in allowed_coords
                else torch.empty(0, dtype=torch.int64, device=device)
            )
            coords_by_depth[depth] = c_sorted
            offsets[depth] = offset
            offset += int(c_sorted.shape[0])
            continue

        if geometry == "simplex":
            from lattice_memory.core import kuhn_barycentric_triangulate

            verts, weights = kuhn_barycentric_triangulate(z, depth)
        else:
            verts, weights = kuhn_barycentric_lookup(z, depth)  # (N, V, k), (N, V)
        packed = pack_coords(verts)  # (N, V)
        v_count = int(packed.shape[-1])
        q_rows = (
            torch.arange(n_queries, dtype=torch.int64, device=device)
            .unsqueeze(-1)
            .expand(n_queries, v_count)
        )
        eff_w = weights.to(torch.float32) * scale
        nz = eff_w > 1e-8

        p_nz = packed[nz]
        r_nz = q_rows[nz]
        w_nz = eff_w[nz]

        if allowed_coords is not None and depth in allowed_coords:
            c_sorted = allowed_coords[depth].to(device=device, dtype=torch.int64)
            local_idx, found = _lookup_sorted_coords(c_sorted, p_nz)
            r_nz = r_nz[found]
            w_nz = w_nz[found]
            c_nz = local_idx[found] + offset
        else:
            c_sorted, inv = _unique_1d_safe(p_nz, sorted=True, return_inverse=True)
            c_nz = inv + offset

        coords_by_depth[depth] = c_sorted
        offsets[depth] = offset
        offset += int(c_sorted.shape[0])
        if r_nz.numel() > 0:
            row_parts.append(r_nz)
            col_parts.append(c_nz)
            w_parts.append(w_nz)

    total_nodes = offset
    if row_parts:
        row_idx = torch.cat(row_parts, dim=0)
        col_idx = torch.cat(col_parts, dim=0)
        val_w = torch.cat(w_parts, dim=0)
    else:
        row_idx = torch.empty(0, dtype=torch.int64, device=device)
        col_idx = torch.empty(0, dtype=torch.int64, device=device)
        val_w = torch.empty(0, dtype=torch.float32, device=device)

    diag_wtw = torch.zeros(total_nodes, dtype=torch.float32, device=device)
    if col_idx.numel() > 0:
        diag_wtw.index_add_(0, col_idx, val_w * val_w)

    return coords_by_depth, offsets, total_nodes, row_idx, col_idx, val_w, diag_wtw


def solve_lattice_head_pcg(
    z: torch.Tensor,
    targets: torch.Tensor,
    depths: Sequence[int],
    *,
    head_id: int = 0,
    signatures: torch.Tensor | None = None,
    ridge_lambda: float | Mapping[int, float] = 1e-3,
    level_scales: Mapping[int, float] | None = None,
    dense_max_depth: int = 4,
    max_iters: int = 30,
    tol: float = 1e-6,
    allowed_coords: Mapping[int, torch.Tensor] | None = None,
    init_head: LatticeHeadTable | None = None,
    geometry: Literal["cube", "simplex"] = "cube",
) -> LatticeHeadTable:
    """Solve multiscale sparse ridge regression ``min_M 0.5 ||W M - V||_F^2 + 0.5 sum_d lam_d ||M_d||_F^2`` via PCG.

    Uses matrix-free COO matvecs and exact Jacobi diagonal preconditioning ``(diag(W^T W) + lam_d)^{-1}``.
    Node mass ``c(x) = sum_n w_n(x)^2`` equals the exact normal-equation Hessian diagonal.
    """
    device = z.device
    coord_dim = int(z.shape[-1])
    value_dim = int(targets.shape[-1])
    sig_dim = 0 if signatures is None else int(signatures.shape[-1])
    sorted_depths = tuple(sorted(int(d) for d in depths))
    scales = {d: float(level_scales.get(d, 1.0)) if level_scales else 1.0 for d in sorted_depths}

    coords_by_depth, offsets, total_nodes, row_idx, col_idx, val_w, diag_wtw = (
        _build_head_sparse_design(
            z=z,
            depths=sorted_depths,
            level_scales=scales,
            allowed_coords=allowed_coords,
            geometry=geometry,
        )
    )

    # Per-node ridge vector
    lam_vec = torch.empty(total_nodes, dtype=torch.float32, device=device)
    for d in sorted_depths:
        n_d = int(coords_by_depth[d].shape[0])
        if n_d == 0:
            continue
        if isinstance(ridge_lambda, Mapping):
            lam_d = float(ridge_lambda.get(d, 1e-3))
        else:
            lam_d = float(ridge_lambda)
        lam_vec[offsets[d] : offsets[d] + n_d] = lam_d

    n_queries = int(targets.shape[0])
    v_f = targets.to(torch.float32)

    # RHS b = W^T V
    b = torch.zeros((total_nodes, value_dim), dtype=torch.float32, device=device)
    if col_idx.numel() > 0:
        b.index_add_(0, col_idx, v_f[row_idx] * val_w.unsqueeze(-1))

    # Optional warm start
    x = torch.zeros((total_nodes, value_dim), dtype=torch.float32, device=device)
    if init_head is not None and total_nodes > 0:
        for d in sorted_depths:
            if d not in init_head.levels or coords_by_depth[d].numel() == 0:
                continue
            src = init_head.levels[d]
            if src.num_nodes == 0:
                continue
            idx, found = _lookup_sorted_coords(src.coords.to(device), coords_by_depth[d])
            if bool(found.any().item()):
                sl = slice(offsets[d], offsets[d] + int(coords_by_depth[d].shape[0]))
                x_d = x[sl]
                x_d[found] = src.values.to(device=device, dtype=torch.float32)[idx[found]]

    def matvec_a(vec: torch.Tensor) -> torch.Tensor:
        out = vec * lam_vec.unsqueeze(-1)
        if col_idx.numel() > 0:
            wx = torch.zeros((n_queries, value_dim), dtype=torch.float32, device=device)
            wx.index_add_(0, row_idx, vec[col_idx] * val_w.unsqueeze(-1))
            out.index_add_(0, col_idx, wx[row_idx] * val_w.unsqueeze(-1))
        return out

    if total_nodes > 0 and col_idx.numel() > 0:
        inv_diag = 1.0 / (diag_wtw + lam_vec).clamp_min(1e-8)
        r = b - matvec_a(x)
        z_pre = r * inv_diag.unsqueeze(-1)
        p = z_pre.clone()
        # Per-column independent Krylov inner products (1, D) for exact per-column A-orthogonality.
        rz_old = (r * z_pre).sum(dim=0, keepdim=True)
        b_norm_sq = (b * b).sum().clamp_min(1e-12)

        for _ in range(max_iters):
            if float((r * r).sum().item()) <= (tol * tol) * float(b_norm_sq.item()):
                break
            ap = matvec_a(p)
            pap = (p * ap).sum(dim=0, keepdim=True)
            if float(pap.max().item()) <= 1e-20:
                break
            safe_pap = torch.where(pap > 1e-20, pap, torch.ones_like(pap))
            alpha = torch.where(pap > 1e-20, rz_old / safe_pap, torch.zeros_like(pap))
            x = x + alpha * p
            r = r - alpha * ap
            z_pre = r * inv_diag.unsqueeze(-1)
            rz_new = (r * z_pre).sum(dim=0, keepdim=True)
            safe_rz = torch.where(rz_old > 1e-20, rz_old, torch.ones_like(rz_old))
            beta = torch.where(rz_old > 1e-20, rz_new / safe_rz, torch.zeros_like(rz_old))
            p = z_pre + beta * p
            rz_old = rz_new

    # Mass-weighted compact key signatures per node: sig(x) = sum_n w_n(x)^2 s_n / c(x)
    node_sigs: torch.Tensor | None = None
    if signatures is not None and sig_dim > 0:
        s_f = signatures.to(torch.float32)
        node_sigs = torch.zeros((total_nodes, sig_dim), dtype=torch.float32, device=device)
        if col_idx.numel() > 0:
            w2 = (val_w * val_w).unsqueeze(-1)
            node_sigs.index_add_(0, col_idx, s_f[row_idx] * w2)
            node_sigs = node_sigs / diag_wtw.clamp_min(1e-8).unsqueeze(-1)

    # Unpack into per-depth LatticeLevelTable objects
    levels: dict[int, LatticeLevelTable] = {}
    for d in sorted_depths:
        c_d = coords_by_depth[d]
        n_d = int(c_d.shape[0])
        sl = slice(offsets[d], offsets[d] + n_d)
        levels[d] = LatticeLevelTable(
            depth=d,
            coords=c_d,
            values=x[sl].contiguous(),
            mass=diag_wtw[sl].contiguous(),
            signatures=None if node_sigs is None else node_sigs[sl].contiguous(),
            conflict=torch.zeros(n_d, dtype=torch.float32, device=device),
        )

    return LatticeHeadTable(
        head_id=head_id,
        coord_dim=coord_dim,
        value_dim=value_dim,
        levels=levels,
        sig_dim=sig_dim,
        dense_max_depth=dense_max_depth,
        level_scales=scales,
        geometry=geometry,
    )


def solve_lattice_pcg(
    z_heads: torch.Tensor,
    targets: torch.Tensor,
    depths: Sequence[int],
    *,
    signatures: torch.Tensor | None = None,
    ridge_lambda: float | Mapping[int, float] = 1e-3,
    level_scales: Mapping[int, float] | None = None,
    dense_max_depth: int = 4,
    max_iters: int = 30,
    tol: float = 1e-6,
    router_fingerprint: str = "",
    init_state: LatticeState | None = None,
    allowed_coords_by_head: Sequence[Mapping[int, torch.Tensor]] | None = None,
    geometry: Literal["cube", "simplex"] = "cube",
) -> LatticeState:
    """Solve multi-head Differentiable Lattice Memory via independent per-head PCG."""
    if z_heads.ndim == 2:
        z_in = z_heads.unsqueeze(1)
    elif z_heads.ndim == 3:
        z_in = z_heads
    else:
        raise ValueError(f"Expected z_heads of shape (N, H, k) or (N, k), got {tuple(z_heads.shape)}")

    num_heads = int(z_in.shape[1])
    coord_dim = int(z_in.shape[2])
    value_dim = int(targets.shape[-1])
    sig_dim = 0 if signatures is None else int(signatures.shape[-1])
    sorted_depths = tuple(sorted(int(d) for d in depths))

    heads: list[LatticeHeadTable] = []
    for h_idx in range(num_heads):
        init_h = init_state.heads[h_idx] if init_state is not None else None
        allowed_h = allowed_coords_by_head[h_idx] if allowed_coords_by_head is not None else None
        head = solve_lattice_head_pcg(
            z=z_in[:, h_idx, :],
            targets=targets,
            depths=sorted_depths,
            head_id=h_idx,
            signatures=signatures,
            ridge_lambda=ridge_lambda,
            level_scales=level_scales,
            dense_max_depth=dense_max_depth,
            max_iters=max_iters,
            tol=tol,
            allowed_coords=allowed_h,
            init_head=init_h,
            geometry=geometry,
        )
        heads.append(head)

    return LatticeState(
        heads=heads,
        coord_dim=coord_dim,
        value_dim=value_dim,
        depths=sorted_depths,
        sig_dim=sig_dim,
        dense_max_depth=dense_max_depth,
        router_fingerprint=router_fingerprint,
        geometry=geometry,
    )


# =============================================================================
# Byte-Footprint Accounting
# =============================================================================


@dataclass(frozen=True)
class LatticeFootprint:
    """Exact byte-footprint accounting for uncompressed or depth-graded quantized lattices."""

    shallow_bytes: int
    mid_bytes: int
    deep_bytes: int
    coord_bytes: int
    metadata_bytes: int
    total_bytes: int
    uncompressed_bytes: int
    compression_ratio: float
    total_nodes: int
    node_counts_by_depth: dict[int, int] = field(default_factory=dict)
    bytes_by_depth: dict[int, int] = field(default_factory=dict)

    @property
    def total_kilobytes(self) -> float:
        return self.total_bytes / 1024.0

    @property
    def total_megabytes(self) -> float:
        return self.total_bytes / (1024.0 * 1024.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shallow_bytes": self.shallow_bytes,
            "mid_bytes": self.mid_bytes,
            "deep_bytes": self.deep_bytes,
            "coord_bytes": self.coord_bytes,
            "metadata_bytes": self.metadata_bytes,
            "total_bytes": self.total_bytes,
            "uncompressed_bytes": self.uncompressed_bytes,
            "compression_ratio": self.compression_ratio,
            "total_nodes": self.total_nodes,
            "node_counts_by_depth": {str(k): v for k, v in self.node_counts_by_depth.items()},
            "bytes_by_depth": {str(k): v for k, v in self.bytes_by_depth.items()},
        }


def _tensor_nbytes(t: torch.Tensor | None) -> int:
    if t is None:
        return 0
    return int(t.numel() * t.element_size())


def compute_lattice_footprint(
    state: LatticeState | LatticeHeadTable | QuantizedLatticeState,
    *,
    shallow_max_depth: int = 4,
    mid_max_depth: int = 16,
    baseline_value_bytes: int = 4,
) -> LatticeFootprint:
    """Compute exact byte-size breakdown for an uncompressed or quantized lattice."""
    if isinstance(state, QuantizedLatticeState):
        return state.footprint(
            shallow_max_depth=shallow_max_depth,
            mid_max_depth=mid_max_depth,
            baseline_value_bytes=baseline_value_bytes,
        )

    st = coerce_lattice_state(state)
    shallow_bytes = 0
    mid_bytes = 0
    deep_bytes = 0
    coord_bytes = 0
    metadata_bytes = 0
    uncompressed_bytes = 0
    total_nodes = 0
    node_counts_by_depth: dict[int, int] = {}
    bytes_by_depth: dict[int, int] = {}

    for head in st.heads:
        for depth, tbl in sorted(head.levels.items()):
            n = tbl.num_nodes
            total_nodes += n
            node_counts_by_depth[depth] = node_counts_by_depth.get(depth, 0) + n

            v_bytes = _tensor_nbytes(tbl.values)
            c_bytes = _tensor_nbytes(tbl.coords)
            m_bytes = (
                _tensor_nbytes(tbl.mass)
                + _tensor_nbytes(tbl.signatures)
                + _tensor_nbytes(tbl.conflict)
            )

            if depth <= shallow_max_depth:
                shallow_bytes += v_bytes
            elif depth <= mid_max_depth:
                mid_bytes += v_bytes
            else:
                deep_bytes += v_bytes

            coord_bytes += c_bytes
            metadata_bytes += m_bytes
            level_total = v_bytes + c_bytes + m_bytes
            bytes_by_depth[depth] = bytes_by_depth.get(depth, 0) + level_total

            # Baseline fp32 uncompressed accounting
            base_v = n * head.value_dim * baseline_value_bytes
            base_s = n * tbl.sig_dim * baseline_value_bytes
            base_c = n * 8
            base_m = n * 4 + (n * 4 if tbl.conflict is not None else 0)
            uncompressed_bytes += base_v + base_s + base_c + base_m

    total_bytes = shallow_bytes + mid_bytes + deep_bytes + coord_bytes + metadata_bytes
    ratio = float(uncompressed_bytes) / float(max(total_bytes, 1)) if total_bytes > 0 else 1.0
    return LatticeFootprint(
        shallow_bytes=shallow_bytes,
        mid_bytes=mid_bytes,
        deep_bytes=deep_bytes,
        coord_bytes=coord_bytes,
        metadata_bytes=metadata_bytes,
        total_bytes=total_bytes,
        uncompressed_bytes=uncompressed_bytes,
        compression_ratio=ratio,
        total_nodes=total_nodes,
        node_counts_by_depth=node_counts_by_depth,
        bytes_by_depth=bytes_by_depth,
    )


# =============================================================================
# 1. Progressive Depth Truncation (Multi-Tier KB Export)
# =============================================================================

TIER_MAX_DEPTHS: dict[str, int] = {
    "browser": 4,
    "wllama": 4,
    "laptop": 16,
    "server_64": 64,
    "server": 128,
}


def truncate_lattice_depth(
    state: LatticeState | LatticeHeadTable,
    max_depth: int,
    *,
    copy: bool = True,
) -> tuple[LatticeState, LatticeFootprint]:
    """Produce a valid smaller lattice containing only dyadic depths ``d <= max_depth``.

    Shallow prefix levels are preserved identically (exact prefix parity with the parent lattice).
    """
    st = coerce_lattice_state(state)
    if max_depth < 0:
        raise ValueError(f"max_depth must be >= 0, got {max_depth}")

    new_heads: list[LatticeHeadTable] = []
    kept_depths_set: set[int] = set()
    for head in st.heads:
        kept_levels: dict[int, LatticeLevelTable] = {}
        kept_scales: dict[int, float] = {}
        for d, tbl in sorted(head.levels.items()):
            if d <= max_depth:
                kept_levels[d] = tbl.clone() if copy else tbl
                kept_scales[d] = head.scale_for(d)
                kept_depths_set.add(d)
        new_heads.append(
            LatticeHeadTable(
                head_id=head.head_id,
                coord_dim=head.coord_dim,
                value_dim=head.value_dim,
                levels=kept_levels,
                sig_dim=head.sig_dim,
                dense_max_depth=min(head.dense_max_depth, max_depth),
                level_scales=kept_scales,
                geometry=head.geometry,
            )
        )

    kept_depths = tuple(sorted(kept_depths_set))
    meta = dict(st.metadata)
    meta["truncated_max_depth"] = max_depth
    truncated = LatticeState(
        heads=new_heads,
        coord_dim=st.coord_dim,
        value_dim=st.value_dim,
        depths=kept_depths,
        sig_dim=st.sig_dim,
        dense_max_depth=min(st.dense_max_depth, max_depth),
        router_fingerprint=st.router_fingerprint,
        geometry=st.geometry,
        metadata=meta,
    )
    footprint = compute_lattice_footprint(truncated)
    truncated.metadata["footprint"] = footprint.to_dict()
    return truncated, footprint


def export_lattice_tier(
    state: LatticeState | LatticeHeadTable,
    tier: Literal["browser", "wllama", "laptop", "server_64", "server"],
    *,
    copy: bool = True,
) -> tuple[LatticeState, LatticeFootprint]:
    """Export a named hardware tier (``browser``/``wllama``: d<=4, ``laptop``: d<=16, ``server_64``: d<=64, ``server``: d<=128)."""
    if tier not in TIER_MAX_DEPTHS:
        raise ValueError(f"Unknown tier {tier!r}; expected one of {sorted(TIER_MAX_DEPTHS)}")
    return truncate_lattice_depth(state, max_depth=TIER_MAX_DEPTHS[tier], copy=copy)


# =============================================================================
# 2. Energy Pruning + Opaque Parent Absorption + Localized PCG Re-Solve
# =============================================================================


@dataclass(frozen=True)
class PruningReport:
    """Diagnostics for energy-based lattice pruning and residual absorption."""

    original_nodes: int
    surviving_nodes: int
    original_deep_nodes: int
    surviving_deep_nodes: int
    achieved_deep_density: float
    absorbed_energy_l2: float
    used_parent_absorb: bool
    used_pcg_refine: bool
    pruned_by_depth: dict[int, int] = field(default_factory=dict)
    kept_by_depth: dict[int, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_nodes": self.original_nodes,
            "surviving_nodes": self.surviving_nodes,
            "original_deep_nodes": self.original_deep_nodes,
            "surviving_deep_nodes": self.surviving_deep_nodes,
            "achieved_deep_density": self.achieved_deep_density,
            "absorbed_energy_l2": self.absorbed_energy_l2,
            "used_parent_absorb": self.used_parent_absorb,
            "used_pcg_refine": self.used_pcg_refine,
            "pruned_by_depth": {str(k): v for k, v in self.pruned_by_depth.items()},
            "kept_by_depth": {str(k): v for k, v in self.kept_by_depth.items()},
        }


def _absorb_pruned_level_into_parent(
    parent_tbl: LatticeLevelTable,
    pruned_coords: torch.Tensor,
    pruned_values: torch.Tensor,
    pruned_mass: torch.Tensor,
    kept_tbl: LatticeLevelTable,
    *,
    child_depth: int,
    parent_depth: int,
    coord_dim: int,
    child_scale: float,
    parent_scale: float,
    geometry: Literal["cube", "simplex"] = "cube",
    absorb_ridge: float = 1e-4,
    absorb_cg_iters: int = 5,
    compensate_kept_children: bool = True,
) -> tuple[torch.Tensor, float]:
    """Opaque dyadic parent absorption via exact Kuhn barycentric prolongation transpose + CG.

    Given pruned fine nodes ``P`` at ``child_depth`` and surviving fine nodes ``K``, shifting
    parents by ``delta_p`` and optionally compensating kept children by
    ``M_d(c) -= (gamma_{p}/gamma_d) sum_p beta_{c->p} delta_p`` leaves all kept fine simplices
    algebraically invariant while projecting dropped fine energy onto enclosing parents ``P(c)``:
        min_{delta_p} sum_{c in P} w_c || gamma_p (B delta_p)_c - gamma_d M_d(c) ||_2^2 + lam ||delta_p||_F^2
    Solved in 5 matrix-free Jacobi-PCG steps purely on existing parent coordinates (zero node growth).
    """
    n_pruned = int(pruned_coords.shape[0])
    n_parent = parent_tbl.num_nodes
    if n_pruned == 0 or n_parent == 0:
        return torch.zeros_like(parent_tbl.values), 0.0

    device = parent_tbl.values.device
    value_dim = parent_tbl.value_dim
    scale_ratio = float(child_scale) / max(float(parent_scale), 1e-8)

    c_idx, p_packed, w_edge = dyadic_parent_barycentric(
        pruned_coords,
        child_depth=child_depth,
        parent_depth=parent_depth,
        coord_dim=coord_dim,
        geometry=geometry,
    )
    p_idx, found = _lookup_sorted_coords(parent_tbl.coords, p_packed)
    c_idx = c_idx[found]
    p_idx = p_idx[found]
    w_edge = w_edge[found]

    if c_idx.numel() == 0:
        return torch.zeros_like(parent_tbl.values), 0.0

    # Mass-weight each pruned node (fallback to 1.0 if mass is zero)
    omega_c = torch.where(pruned_mass > 1e-8, pruned_mass, torch.ones_like(pruned_mass))
    omega_e = omega_c[c_idx]
    rhs_target = pruned_values.to(torch.float32) * scale_ratio  # (n_pruned, D)

    # Normal equation RHS: B^T diag(omega) rhs_target
    b = torch.zeros((n_parent, value_dim), dtype=torch.float32, device=device)
    b.index_add_(0, p_idx, rhs_target[c_idx] * (w_edge * omega_e).unsqueeze(-1))

    # Diagonal of B^T diag(omega) B + ridge (anchor with parent's existing kept mass if not compensating)
    diag = torch.zeros(n_parent, dtype=torch.float32, device=device)
    diag.index_add_(0, p_idx, omega_e * w_edge * w_edge)

    if not compensate_kept_children and kept_tbl.num_nodes > 0:
        # Include kept children as zero-shift anchors on parent
        kc_idx, kp_packed, kw_edge = dyadic_parent_barycentric(
            kept_tbl.coords,
            child_depth=child_depth,
            parent_depth=parent_depth,
            coord_dim=coord_dim,
            geometry=geometry,
        )
        kp_idx, k_found = _lookup_sorted_coords(parent_tbl.coords, kp_packed)
        kc_idx = kc_idx[k_found]
        kp_idx = kp_idx[k_found]
        kw_edge = kw_edge[k_found]
        k_omega = torch.where(kept_tbl.mass > 1e-8, kept_tbl.mass, torch.ones_like(kept_tbl.mass))
        k_omega_e = k_omega[kc_idx]
        diag.index_add_(0, kp_idx, k_omega_e * kw_edge * kw_edge)
    else:
        kc_idx = torch.empty(0, dtype=torch.int64, device=device)
        kp_idx = torch.empty(0, dtype=torch.int64, device=device)
        kw_edge = torch.empty(0, dtype=torch.float32, device=device)
        k_omega_e = torch.empty(0, dtype=torch.float32, device=device)

    # Effective ridge on unreferenced parents keeps them at exact 0
    active_parent = diag > 0
    lam = torch.where(
        active_parent,
        torch.full_like(diag, absorb_ridge),
        torch.ones_like(diag),
    )

    def matvec(u: torch.Tensor) -> torch.Tensor:
        out = u * lam.unsqueeze(-1)
        # Pruned children contribution: B_P^T diag(omega_P) B_P u
        bu = torch.zeros((n_pruned, value_dim), dtype=torch.float32, device=device)
        bu.index_add_(0, c_idx, u[p_idx] * w_edge.unsqueeze(-1))
        out.index_add_(0, p_idx, bu[c_idx] * (w_edge * omega_e).unsqueeze(-1))
        if not compensate_kept_children and kc_idx.numel() > 0:
            kbu = torch.zeros((kept_tbl.num_nodes, value_dim), dtype=torch.float32, device=device)
            kbu.index_add_(0, kc_idx, u[kp_idx] * kw_edge.unsqueeze(-1))
            out.index_add_(0, kp_idx, kbu[kc_idx] * (kw_edge * k_omega_e).unsqueeze(-1))
        return out

    delta_p = torch.zeros((n_parent, value_dim), dtype=torch.float32, device=device)
    inv_diag = 1.0 / (diag + lam).clamp_min(1e-8)
    r = b.clone()
    z_pre = r * inv_diag.unsqueeze(-1)
    p = z_pre.clone()
    rz_old = (r * z_pre).sum(dim=0, keepdim=True)
    b_norm_sq = (b * b).sum().clamp_min(1e-12)

    for _ in range(max(1, absorb_cg_iters)):
        if float((r * r).sum().item()) <= 1e-10 * float(b_norm_sq.item()):
            break
        ap = matvec(p)
        pap = (p * ap).sum(dim=0, keepdim=True)
        if float(pap.max().item()) <= 1e-20:
            break
        safe_pap = torch.where(pap > 1e-20, pap, torch.ones_like(pap))
        alpha = torch.where(pap > 1e-20, rz_old / safe_pap, torch.zeros_like(pap))
        delta_p = delta_p + alpha * p
        r = r - alpha * ap
        z_pre = r * inv_diag.unsqueeze(-1)
        rz_new = (r * z_pre).sum(dim=0, keepdim=True)
        safe_rz = torch.where(rz_old > 1e-20, rz_old, torch.ones_like(rz_old))
        beta = torch.where(rz_old > 1e-20, rz_new / safe_rz, torch.zeros_like(rz_old))
        p = z_pre + beta * p
        rz_old = rz_new

    # Zero out any parents without incident pruned children
    delta_p = delta_p * active_parent.to(torch.float32).unsqueeze(-1)
    parent_tbl.values = (parent_tbl.values.to(torch.float32) + delta_p).to(parent_tbl.values.dtype)

    # Algebraically compensate surviving children so kept fine simplices remain invariant
    if compensate_kept_children and kept_tbl.num_nodes > 0:
        kc_idx2, kp_packed2, kw_edge2 = dyadic_parent_barycentric(
            kept_tbl.coords,
            child_depth=child_depth,
            parent_depth=parent_depth,
            coord_dim=coord_dim,
            geometry=geometry,
        )
        kp_idx2, k_found2 = _lookup_sorted_coords(parent_tbl.coords, kp_packed2)
        kc_idx2 = kc_idx2[k_found2]
        kp_idx2 = kp_idx2[k_found2]
        kw_edge2 = kw_edge2[k_found2]
        if kc_idx2.numel() > 0:
            child_comp = torch.zeros(
                (kept_tbl.num_nodes, value_dim), dtype=torch.float32, device=device
            )
            child_comp.index_add_(0, kc_idx2, delta_p[kp_idx2] * kw_edge2.unsqueeze(-1))
            inv_scale_ratio = float(parent_scale) / max(float(child_scale), 1e-8)
            kept_tbl.values = (
                kept_tbl.values.to(torch.float32) - child_comp * inv_scale_ratio
            ).to(kept_tbl.values.dtype)

    absorbed_norm = float(torch.linalg.vector_norm(delta_p).item())
    return delta_p, absorbed_norm


def prune_lattice_by_energy(
    state: LatticeState | LatticeHeadTable,
    *,
    target_density: float | None = None,
    depth_thresholds: Mapping[int, float] | None = None,
    dense_max_depth: int | None = None,
    weight_by_mass: bool = True,
    absorb_to_parent: bool = True,
    compensate_kept_children: bool = True,
    calibration_z: torch.Tensor | None = None,
    calibration_v: torch.Tensor | None = None,
    pcg_steps: int = 5,
    ridge_lambda: float | Mapping[int, float] = 1e-3,
) -> tuple[LatticeState, PruningReport]:
    """Prune low-energy deep nodes (``d > dense_max_depth``) while keeping shallow dense nodes intact.

    Supports either a global ``target_density in (0, 1]`` across deep nodes or explicit per-depth
    L2 energy thresholds ``depth_thresholds[d]``.

    When ``absorb_to_parent=True``, cascades pruned fine residual energy finest-to-coarsest into
    enclosing dyadic parents at ``d / 2`` via exact Kuhn barycentric prolongation transpose.
    When ``calibration_z`` and ``calibration_v`` are also provided, runs ``pcg_steps`` localized
    PCG re-solve steps on the surviving support (warm-started from the absorbed state).
    """
    if target_density is None and depth_thresholds is None:
        raise ValueError("Must provide either target_density or depth_thresholds")
    if target_density is not None and not (0.0 < target_density <= 1.0):
        raise ValueError(f"target_density must be in (0, 1], got {target_density}")

    st = coerce_lattice_state(state).clone()
    d_dense = st.dense_max_depth if dense_max_depth is None else int(dense_max_depth)

    orig_total_nodes = st.total_nodes
    orig_deep_nodes = 0
    surviving_deep_nodes = 0
    pruned_by_depth: dict[int, int] = {}
    kept_by_depth: dict[int, int] = {}
    total_absorbed_sq = 0.0

    # Precompute keep masks across all deep levels BEFORE absorption so target_density is exact
    keep_masks: list[dict[int, torch.Tensor]] = []
    if target_density is not None:
        score_entries: list[tuple[int, int, torch.Tensor]] = []
        all_deep_scores: list[torch.Tensor] = []
        for h_idx, head in enumerate(st.heads):
            for d in head.sorted_depths():
                if d <= d_dense:
                    continue
                tbl = head.levels[d]
                if tbl.num_nodes == 0:
                    continue
                norms = torch.linalg.vector_norm(tbl.values.to(torch.float32), dim=-1)
                scores = (
                    norms * tbl.mass.to(torch.float32).clamp_min(1e-6).sqrt()
                    if weight_by_mass
                    else norms
                )
                score_entries.append((h_idx, d, scores))
                all_deep_scores.append(scores)

        keep_masks = [{} for _ in st.heads]
        if all_deep_scores:
            flat_scores = torch.cat(all_deep_scores, dim=0)
            n_deep_all = int(flat_scores.numel())
            k_keep = max(1, min(n_deep_all, round(target_density * n_deep_all)))
            flat_keep = torch.zeros(n_deep_all, dtype=torch.bool, device=flat_scores.device)
            if k_keep >= n_deep_all:
                flat_keep.fill_(True)
            else:
                top_idx = torch.topk(flat_scores, k=k_keep, largest=True, sorted=False).indices
                flat_keep[top_idx] = True
            cursor = 0
            for h_idx, d, scores in score_entries:
                n = int(scores.numel())
                keep_masks[h_idx][d] = flat_keep[cursor : cursor + n]
                cursor += n
    else:
        for head in st.heads:
            h_masks: dict[int, torch.Tensor] = {}
            for d in head.sorted_depths():
                if d <= d_dense:
                    continue
                tbl = head.levels[d]
                if tbl.num_nodes == 0:
                    continue
                if depth_thresholds is not None and d in depth_thresholds:
                    norms = torch.linalg.vector_norm(tbl.values.to(torch.float32), dim=-1)
                    h_masks[d] = norms >= float(depth_thresholds[d])
                else:
                    h_masks[d] = torch.ones(
                        tbl.num_nodes, dtype=torch.bool, device=tbl.coords.device
                    )
            keep_masks.append(h_masks)

    # Process each head from finest depth down to d_dense + 1 so absorbed energy cascades cleanly
    for h_idx, head in enumerate(st.heads):
        sorted_d = list(head.sorted_depths())
        # Keep shallow dense levels intact
        for d in sorted_d:
            if d <= d_dense:
                kept_by_depth[d] = kept_by_depth.get(d, 0) + head.levels[d].num_nodes

        # Prune finest-to-coarsest using precomputed masks (exact target density preserved!)
        for pos in range(len(sorted_d) - 1, -1, -1):
            d = sorted_d[pos]
            if d <= d_dense:
                continue
            tbl = head.levels[d]
            n = tbl.num_nodes
            orig_deep_nodes += n
            if n == 0:
                continue

            keep_mask = keep_masks[h_idx][d]
            prune_mask = ~keep_mask
            n_pruned = int(prune_mask.sum().item())
            n_kept = n - n_pruned
            pruned_by_depth[d] = pruned_by_depth.get(d, 0) + n_pruned
            kept_by_depth[d] = kept_by_depth.get(d, 0) + n_kept
            surviving_deep_nodes += n_kept

            pruned_coords = tbl.coords[prune_mask]
            pruned_values = tbl.values[prune_mask]
            pruned_mass = tbl.mass[prune_mask]

            new_tbl = LatticeLevelTable(
                depth=d,
                coords=tbl.coords[keep_mask].contiguous(),
                values=tbl.values[keep_mask].contiguous(),
                mass=tbl.mass[keep_mask].contiguous(),
                signatures=None if tbl.signatures is None else tbl.signatures[keep_mask].contiguous(),
                conflict=None if tbl.conflict is None else tbl.conflict[keep_mask].contiguous(),
            )
            head.levels[d] = new_tbl

            if absorb_to_parent and n_pruned > 0 and pos > 0:
                parent_depth = sorted_d[pos - 1]
                parent_tbl = head.levels[parent_depth]
                _, absorbed_norm = _absorb_pruned_level_into_parent(
                    parent_tbl=parent_tbl,
                    pruned_coords=pruned_coords,
                    pruned_values=pruned_values,
                    pruned_mass=pruned_mass,
                    kept_tbl=new_tbl,
                    child_depth=d,
                    parent_depth=parent_depth,
                    coord_dim=head.coord_dim,
                    child_scale=head.scale_for(d),
                    parent_scale=head.scale_for(parent_depth),
                    geometry=head.geometry,
                    compensate_kept_children=compensate_kept_children,
                )
                total_absorbed_sq += absorbed_norm * absorbed_norm

    # Optional localized PCG re-solve on the surviving support when calibration keys are provided
    used_pcg = False
    if calibration_z is not None and calibration_v is not None and pcg_steps > 0:
        used_pcg = True
        z_cal = calibration_z.unsqueeze(1) if calibration_z.ndim == 2 else calibration_z
        for h_idx, head in enumerate(st.heads):
            allowed = {d: tbl.coords for d, tbl in head.levels.items()}
            refined = solve_lattice_head_pcg(
                z=z_cal[:, h_idx, :],
                targets=calibration_v,
                depths=head.sorted_depths(),
                head_id=head.head_id,
                signatures=None,
                ridge_lambda=ridge_lambda,
                level_scales=head.level_scales,
                dense_max_depth=head.dense_max_depth,
                max_iters=pcg_steps,
                allowed_coords=allowed,
                init_head=head,
                geometry=head.geometry,
            )
            # Preserve existing signatures/mass metadata where calibration didn't supply signatures
            for d, r_tbl in refined.levels.items():
                orig_tbl = head.levels[d]
                r_tbl.signatures = orig_tbl.signatures
                r_tbl.conflict = orig_tbl.conflict
                if orig_tbl.num_nodes == r_tbl.num_nodes:
                    # Keep original mass if calibration batch is a smaller subset
                    r_tbl.mass = torch.maximum(orig_tbl.mass, r_tbl.mass)
            st.heads[h_idx] = refined

    achieved_density = (
        float(surviving_deep_nodes) / float(orig_deep_nodes) if orig_deep_nodes > 0 else 1.0
    )
    report = PruningReport(
        original_nodes=orig_total_nodes,
        surviving_nodes=st.total_nodes,
        original_deep_nodes=orig_deep_nodes,
        surviving_deep_nodes=surviving_deep_nodes,
        achieved_deep_density=achieved_density,
        absorbed_energy_l2=math.sqrt(total_absorbed_sq),
        used_parent_absorb=absorb_to_parent,
        used_pcg_refine=used_pcg,
        pruned_by_depth=pruned_by_depth,
        kept_by_depth=kept_by_depth,
    )
    st.metadata["pruning_report"] = report.to_dict()
    return st, report


# =============================================================================
# 3. Depth-Graded Mixed-Precision Quantization (bf16 / int8 / packed int4)
# =============================================================================


def _quantize_symmetric_int8(
    x: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Symmetric per-group int8 quantization in ``[-127, 127]`` with ``fp16`` scales."""
    orig_dim = int(x.shape[-1])
    n = int(x.shape[0])
    if n == 0 or orig_dim == 0:
        return (
            torch.empty((n, orig_dim), dtype=torch.int8, device=x.device),
            torch.empty((n, 0), dtype=torch.float16, device=x.device),
            orig_dim,
        )
    g = min(max(1, group_size), orig_dim)
    pad = (g - (orig_dim % g)) % g
    xf = x.to(torch.float32)
    if pad > 0:
        xf = torch.nn.functional.pad(xf, (0, pad))
    num_groups = xf.shape[-1] // g
    xg = xf.view(n, num_groups, g)
    absmax = xg.abs().amax(dim=-1)  # (N, G)
    scale = torch.where(
        absmax > 0,
        (absmax / 127.0).clamp(1e-7, 65504.0),
        torch.zeros_like(absmax),
    ).to(torch.float16)
    inv_scale = torch.where(
        scale > 0,
        1.0 / scale.to(torch.float32).clamp_min(1e-7),
        torch.zeros_like(absmax),
    )
    q = torch.round(xg * inv_scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    q_flat = q.view(n, num_groups * g)[:, :orig_dim].contiguous()
    return q_flat, scale.contiguous(), g


def _dequantize_symmetric_int8(
    q: torch.Tensor, scale: torch.Tensor, group_size: int, orig_dim: int
) -> torch.Tensor:
    n = int(q.shape[0])
    if n == 0 or orig_dim == 0:
        return torch.empty((n, orig_dim), dtype=torch.float32, device=q.device)
    g = max(1, group_size)
    num_groups = int(scale.shape[-1])
    pad = num_groups * g - orig_dim
    qf = q.to(torch.float32)
    if pad > 0:
        qf = torch.nn.functional.pad(qf, (0, pad))
    out = (qf.view(n, num_groups, g) * scale.to(torch.float32).unsqueeze(-1)).view(
        n, num_groups * g
    )
    return out[:, :orig_dim].contiguous()


def _quantize_packed_int4(
    x: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """True packed symmetric int4 quantization (2 signed nibbles in ``[-7, 7]`` per ``uint8`` byte).

    Nibble encoding: ``u = (q + 8) in [1, 15]`` (so 0 -> 8), packed as ``lo | (hi << 4)``.
    """
    orig_dim = int(x.shape[-1])
    n = int(x.shape[0])
    if n == 0 or orig_dim == 0:
        packed_dim = (orig_dim + 1) // 2
        return (
            torch.empty((n, packed_dim), dtype=torch.uint8, device=x.device),
            torch.empty((n, 0), dtype=torch.float16, device=x.device),
            orig_dim,
        )
    g = min(max(1, group_size), orig_dim)
    pad_g = (g - (orig_dim % g)) % g
    xf = x.to(torch.float32)
    if pad_g > 0:
        xf = torch.nn.functional.pad(xf, (0, pad_g))
    num_groups = xf.shape[-1] // g
    xg = xf.view(n, num_groups, g)
    absmax = xg.abs().amax(dim=-1)
    scale = torch.where(
        absmax > 0,
        (absmax / 7.0).clamp(1e-7, 65504.0),
        torch.zeros_like(absmax),
    ).to(torch.float16)
    inv_scale = torch.where(
        scale > 0,
        1.0 / scale.to(torch.float32).clamp_min(1e-7),
        torch.zeros_like(absmax),
    )
    q = torch.round(xg * inv_scale.unsqueeze(-1)).clamp(-7.0, 7.0).to(torch.int16)
    q_flat = q.view(n, num_groups * g)[:, :orig_dim]
    # Pad to even width for 2-per-byte nibble packing
    if orig_dim % 2 == 1:
        q_flat = torch.nn.functional.pad(q_flat, (0, 1))
    u = (q_flat + 8).to(torch.uint8)  # [1, 15]
    packed = (u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)
    return packed.contiguous(), scale.contiguous(), g


def _dequantize_packed_int4(
    packed: torch.Tensor, scale: torch.Tensor, group_size: int, orig_dim: int
) -> torch.Tensor:
    n = int(packed.shape[0])
    if n == 0 or orig_dim == 0:
        return torch.empty((n, orig_dim), dtype=torch.float32, device=packed.device)
    lo = (packed & 0x0F).to(torch.int16) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int16) - 8
    interleaved = torch.stack([lo, hi], dim=-1).reshape(n, -1)[:, :orig_dim].to(torch.float32)
    g = max(1, group_size)
    num_groups = int(scale.shape[-1])
    pad = num_groups * g - orig_dim
    if pad > 0:
        interleaved = torch.nn.functional.pad(interleaved, (0, pad))
    out = (interleaved.view(n, num_groups, g) * scale.to(torch.float32).unsqueeze(-1)).view(
        n, num_groups * g
    )
    return out[:, :orig_dim].contiguous()


@dataclass
class QuantizedLevelTable:
    """Depth-graded quantized representation of one ``LatticeLevelTable``."""

    depth: int
    precision: Literal["bf16", "fp16", "int8", "int4"]
    value_dim: int
    coord_dim: int
    coords_u8: torch.Tensor  # (N, coord_dim) uint8 minimal exact coordinates
    q_values: torch.Tensor  # bf16/fp16 (N, D), int8 (N, D), or packed uint8 int4 (N, ceil(D/2))
    value_scales: torch.Tensor | None  # fp16 (N, num_groups) for int8 / int4
    value_group_size: int
    mass_bf16: torch.Tensor  # (N,) bfloat16 (2 bytes, full fp32 exponent range)
    sig_dim: int = 0
    q_signatures: torch.Tensor | None = None  # (N, sig_dim) int8
    sig_scales: torch.Tensor | None = None  # (N, num_sig_groups) fp16
    sig_group_size: int = 32
    conflict_bf16: torch.Tensor | None = None  # (N,) bfloat16

    @property
    def num_nodes(self) -> int:
        return int(self.coords_u8.shape[0])


@dataclass
class QuantizedHeadTable:
    """Depth-graded quantized lattice tables for one head."""

    head_id: int
    coord_dim: int
    value_dim: int
    sig_dim: int
    dense_max_depth: int
    level_scales: dict[int, float]
    levels: dict[int, QuantizedLevelTable]
    geometry: Literal["cube", "simplex"] = "cube"


@dataclass
class QuantizedLatticeState:
    """Complete depth-graded quantized lattice artifact ready for compact serialization."""

    heads: list[QuantizedHeadTable]
    coord_dim: int
    value_dim: int
    depths: tuple[int, ...]
    sig_dim: int
    dense_max_depth: int
    shallow_max_depth: int = 4
    mid_max_depth: int = 16
    router_fingerprint: str = ""
    geometry: Literal["cube", "simplex"] = "cube"
    metadata: dict[str, Any] = field(default_factory=dict)

    def footprint(
        self,
        *,
        shallow_max_depth: int | None = None,
        mid_max_depth: int | None = None,
        baseline_value_bytes: int = 4,
    ) -> LatticeFootprint:
        sh_max = self.shallow_max_depth if shallow_max_depth is None else shallow_max_depth
        md_max = self.mid_max_depth if mid_max_depth is None else mid_max_depth

        shallow_bytes = 0
        mid_bytes = 0
        deep_bytes = 0
        coord_bytes = 0
        metadata_bytes = 0
        uncompressed_bytes = 0
        total_nodes = 0
        node_counts_by_depth: dict[int, int] = {}
        bytes_by_depth: dict[int, int] = {}

        for head in self.heads:
            for depth, qtbl in sorted(head.levels.items()):
                n = qtbl.num_nodes
                total_nodes += n
                node_counts_by_depth[depth] = node_counts_by_depth.get(depth, 0) + n

                v_bytes = _tensor_nbytes(qtbl.q_values) + _tensor_nbytes(qtbl.value_scales)
                c_bytes = _tensor_nbytes(qtbl.coords_u8)
                m_bytes = (
                    _tensor_nbytes(qtbl.mass_bf16)
                    + _tensor_nbytes(qtbl.q_signatures)
                    + _tensor_nbytes(qtbl.sig_scales)
                    + _tensor_nbytes(qtbl.conflict_bf16)
                )

                if depth <= sh_max:
                    shallow_bytes += v_bytes
                elif depth <= md_max:
                    mid_bytes += v_bytes
                else:
                    deep_bytes += v_bytes

                coord_bytes += c_bytes
                metadata_bytes += m_bytes
                bytes_by_depth[depth] = bytes_by_depth.get(depth, 0) + v_bytes + c_bytes + m_bytes

                # Uncompressed fp32 baseline
                base_v = n * head.value_dim * baseline_value_bytes
                base_s = n * qtbl.sig_dim * baseline_value_bytes
                base_c = n * 8
                base_m = n * 4 + (n * 4 if qtbl.conflict_bf16 is not None else 0)
                uncompressed_bytes += base_v + base_s + base_c + base_m

        total_bytes = shallow_bytes + mid_bytes + deep_bytes + coord_bytes + metadata_bytes
        ratio = float(uncompressed_bytes) / float(max(total_bytes, 1)) if total_bytes > 0 else 1.0
        return LatticeFootprint(
            shallow_bytes=shallow_bytes,
            mid_bytes=mid_bytes,
            deep_bytes=deep_bytes,
            coord_bytes=coord_bytes,
            metadata_bytes=metadata_bytes,
            total_bytes=total_bytes,
            uncompressed_bytes=uncompressed_bytes,
            compression_ratio=ratio,
            total_nodes=total_nodes,
            node_counts_by_depth=node_counts_by_depth,
            bytes_by_depth=bytes_by_depth,
        )


def quantize_lattice_graded(
    state: LatticeState | LatticeHeadTable,
    *,
    shallow_max_depth: int = 4,
    mid_max_depth: int = 16,
    shallow_dtype: Literal["bf16", "fp16"] = "bf16",
    int8_group_size: int = 32,
    int4_group_size: int = 32,
    sig_group_size: int = 32,
) -> QuantizedLatticeState:
    """Apply depth-graded mixed-precision quantization to a ``LatticeState``.

    - ``d <= shallow_max_depth`` (default ``4``): ``bf16`` or ``fp16`` lossless
    - ``shallow_max_depth < d <= mid_max_depth`` (default ``8, 16``): symmetric per-group ``int8``
    - ``d > mid_max_depth`` (default ``>= 32``): true packed ``int4`` (2 values per ``uint8`` byte)
    - Signatures: symmetric per-group ``int8`` with ``fp16`` scales
    - Coordinates: exact minimal ``(N, coord_dim)`` ``uint8``
    """
    st = coerce_lattice_state(state)
    sh_torch_dtype = torch.bfloat16 if shallow_dtype == "bf16" else torch.float16

    q_heads: list[QuantizedHeadTable] = []
    for head in st.heads:
        q_levels: dict[int, QuantizedLevelTable] = {}
        for d, raw_tbl in sorted(head.levels.items()):
            tbl = sort_level_table(raw_tbl)
            coords_u8 = unpack_coords(tbl.coords, head.coord_dim).to(torch.uint8).contiguous()

            if d <= shallow_max_depth:
                prec: Literal["bf16", "fp16", "int8", "int4"] = shallow_dtype
                q_vals = tbl.values.to(sh_torch_dtype).contiguous()
                v_scales: torch.Tensor | None = None
                v_g = head.value_dim
            elif d <= mid_max_depth:
                prec = "int8"
                q_vals, v_scales, v_g = _quantize_symmetric_int8(tbl.values, int8_group_size)
            else:
                prec = "int4"
                q_vals, v_scales, v_g = _quantize_packed_int4(tbl.values, int4_group_size)

            q_sig: torch.Tensor | None = None
            s_scales: torch.Tensor | None = None
            s_g = sig_group_size
            if tbl.signatures is not None and tbl.sig_dim > 0:
                q_sig, s_scales, s_g = _quantize_symmetric_int8(tbl.signatures, sig_group_size)

            q_levels[d] = QuantizedLevelTable(
                depth=d,
                precision=prec,
                value_dim=head.value_dim,
                coord_dim=head.coord_dim,
                coords_u8=coords_u8,
                q_values=q_vals,
                value_scales=v_scales,
                value_group_size=v_g,
                mass_bf16=tbl.mass.to(torch.bfloat16).contiguous(),
                sig_dim=tbl.sig_dim,
                q_signatures=q_sig,
                sig_scales=s_scales,
                sig_group_size=s_g,
                conflict_bf16=None
                if tbl.conflict is None
                else tbl.conflict.to(torch.bfloat16).contiguous(),
            )

        q_heads.append(
            QuantizedHeadTable(
                head_id=head.head_id,
                coord_dim=head.coord_dim,
                value_dim=head.value_dim,
                sig_dim=head.sig_dim,
                dense_max_depth=head.dense_max_depth,
                level_scales=dict(head.level_scales),
                levels=q_levels,
                geometry=head.geometry,
            )
        )

    return QuantizedLatticeState(
        heads=q_heads,
        coord_dim=st.coord_dim,
        value_dim=st.value_dim,
        depths=tuple(st.depths),
        sig_dim=st.sig_dim,
        dense_max_depth=st.dense_max_depth,
        shallow_max_depth=shallow_max_depth,
        mid_max_depth=mid_max_depth,
        router_fingerprint=st.router_fingerprint,
        geometry=st.geometry,
        metadata=dict(st.metadata),
    )


def dequantize_lattice_graded(
    qstate: QuantizedLatticeState,
    *,
    dtype: torch.dtype = torch.float32,
) -> LatticeState:
    """Reconstruct a full floating-point ``LatticeState`` from a ``QuantizedLatticeState``."""
    heads: list[LatticeHeadTable] = []
    for qh in qstate.heads:
        levels: dict[int, LatticeLevelTable] = {}
        for d, qtbl in sorted(qh.levels.items()):
            coords = pack_coords(qtbl.coords_u8)
            if qtbl.precision in ("bf16", "fp16"):
                vals = qtbl.q_values.to(dtype)
            elif qtbl.precision == "int8":
                assert qtbl.value_scales is not None
                vals = _dequantize_symmetric_int8(
                    qtbl.q_values, qtbl.value_scales, qtbl.value_group_size, qtbl.value_dim
                ).to(dtype)
            elif qtbl.precision == "int4":
                assert qtbl.value_scales is not None
                vals = _dequantize_packed_int4(
                    qtbl.q_values, qtbl.value_scales, qtbl.value_group_size, qtbl.value_dim
                ).to(dtype)
            else:
                raise ValueError(f"Unknown precision tag {qtbl.precision!r}")

            sigs: torch.Tensor | None = None
            if qtbl.q_signatures is not None and qtbl.sig_scales is not None and qtbl.sig_dim > 0:
                sigs = _dequantize_symmetric_int8(
                    qtbl.q_signatures, qtbl.sig_scales, qtbl.sig_group_size, qtbl.sig_dim
                ).to(dtype)

            levels[d] = LatticeLevelTable(
                depth=d,
                coords=coords,
                values=vals,
                mass=qtbl.mass_bf16.to(torch.float32),
                signatures=sigs,
                conflict=None
                if qtbl.conflict_bf16 is None
                else qtbl.conflict_bf16.to(torch.float32),
            )
        heads.append(
            LatticeHeadTable(
                head_id=qh.head_id,
                coord_dim=qh.coord_dim,
                value_dim=qh.value_dim,
                levels=levels,
                sig_dim=qh.sig_dim,
                dense_max_depth=qh.dense_max_depth,
                level_scales=dict(qh.level_scales),
                geometry=qh.geometry,
            )
        )

    return LatticeState(
        heads=heads,
        coord_dim=qstate.coord_dim,
        value_dim=qstate.value_dim,
        depths=tuple(qstate.depths),
        sig_dim=qstate.sig_dim,
        dense_max_depth=qstate.dense_max_depth,
        router_fingerprint=qstate.router_fingerprint,
        geometry=qstate.geometry,
        metadata=dict(qstate.metadata),
    )


def save_compressed_lattice(
    state: QuantizedLatticeState | LatticeState | LatticeHeadTable,
    path: str | Path,
    *,
    shallow_max_depth: int = 4,
    mid_max_depth: int = 16,
    shallow_dtype: Literal["bf16", "fp16"] = "bf16",
) -> LatticeFootprint:
    """Serialize a depth-graded compressed lattice using only primitive tensors & dicts (``weights_only=True`` safe)."""
    qstate = (
        state
        if isinstance(state, QuantizedLatticeState)
        else quantize_lattice_graded(
            state,
            shallow_max_depth=shallow_max_depth,
            mid_max_depth=mid_max_depth,
            shallow_dtype=shallow_dtype,
        )
    )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    heads_payload: list[dict[str, Any]] = []
    for qh in qstate.heads:
        levels_payload: dict[int, dict[str, Any]] = {}
        for d, qtbl in sorted(qh.levels.items()):
            levels_payload[d] = {
                "depth": qtbl.depth,
                "precision": qtbl.precision,
                "value_dim": qtbl.value_dim,
                "coord_dim": qtbl.coord_dim,
                "coords_u8": qtbl.coords_u8.detach().cpu(),
                "q_values": qtbl.q_values.detach().cpu(),
                "value_scales": None
                if qtbl.value_scales is None
                else qtbl.value_scales.detach().cpu(),
                "value_group_size": qtbl.value_group_size,
                "mass_bf16": qtbl.mass_bf16.detach().cpu(),
                "sig_dim": qtbl.sig_dim,
                "q_signatures": None
                if qtbl.q_signatures is None
                else qtbl.q_signatures.detach().cpu(),
                "sig_scales": None if qtbl.sig_scales is None else qtbl.sig_scales.detach().cpu(),
                "sig_group_size": qtbl.sig_group_size,
                "conflict_bf16": None
                if qtbl.conflict_bf16 is None
                else qtbl.conflict_bf16.detach().cpu(),
            }
        heads_payload.append(
            {
                "head_id": qh.head_id,
                "coord_dim": qh.coord_dim,
                "value_dim": qh.value_dim,
                "sig_dim": qh.sig_dim,
                "dense_max_depth": qh.dense_max_depth,
                "level_scales": {int(k): float(v) for k, v in qh.level_scales.items()},
                "geometry": qh.geometry,
                "levels": levels_payload,
            }
        )

    payload = {
        "format": "chunky_lattice_graded_v1",
        "coord_dim": qstate.coord_dim,
        "value_dim": qstate.value_dim,
        "depths": list(qstate.depths),
        "sig_dim": qstate.sig_dim,
        "dense_max_depth": qstate.dense_max_depth,
        "shallow_max_depth": qstate.shallow_max_depth,
        "mid_max_depth": qstate.mid_max_depth,
        "router_fingerprint": qstate.router_fingerprint,
        "geometry": qstate.geometry,
        "heads": heads_payload,
    }
    _atomic_torch_save(payload, out_path)
    return qstate.footprint()


def load_compressed_lattice(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    dequantize: bool = False,
    dtype: torch.dtype = torch.float32,
) -> QuantizedLatticeState | LatticeState:
    """Load a serialized depth-graded compressed lattice safely via ``weights_only=True``."""
    raw = torch.load(Path(path), map_location=map_location, weights_only=True)
    if raw.get("format") != "chunky_lattice_graded_v1":
        raise ValueError(f"Unsupported compressed lattice format: {raw.get('format')!r}")

    q_heads: list[QuantizedHeadTable] = []
    for rh in raw["heads"]:
        q_levels: dict[int, QuantizedLevelTable] = {}
        for d, rtbl in rh["levels"].items():
            d_int = int(d)
            q_levels[d_int] = QuantizedLevelTable(
                depth=int(rtbl["depth"]),
                precision=rtbl["precision"],
                value_dim=int(rtbl["value_dim"]),
                coord_dim=int(rtbl["coord_dim"]),
                coords_u8=rtbl["coords_u8"],
                q_values=rtbl["q_values"],
                value_scales=rtbl["value_scales"],
                value_group_size=int(rtbl["value_group_size"]),
                mass_bf16=rtbl["mass_bf16"],
                sig_dim=int(rtbl["sig_dim"]),
                q_signatures=rtbl["q_signatures"],
                sig_scales=rtbl["sig_scales"],
                sig_group_size=int(rtbl["sig_group_size"]),
                conflict_bf16=rtbl["conflict_bf16"],
            )
        q_heads.append(
            QuantizedHeadTable(
                head_id=int(rh["head_id"]),
                coord_dim=int(rh["coord_dim"]),
                value_dim=int(rh["value_dim"]),
                sig_dim=int(rh["sig_dim"]),
                dense_max_depth=int(rh["dense_max_depth"]),
                level_scales={int(k): float(v) for k, v in rh["level_scales"].items()},
                levels=q_levels,
                geometry=rh.get("geometry", raw.get("geometry", "cube")),
            )
        )

    qstate = QuantizedLatticeState(
        heads=q_heads,
        coord_dim=int(raw["coord_dim"]),
        value_dim=int(raw["value_dim"]),
        depths=tuple(int(d) for d in raw["depths"]),
        sig_dim=int(raw["sig_dim"]),
        dense_max_depth=int(raw["dense_max_depth"]),
        shallow_max_depth=int(raw["shallow_max_depth"]),
        mid_max_depth=int(raw["mid_max_depth"]),
        router_fingerprint=str(raw["router_fingerprint"]),
        geometry=raw.get("geometry", "cube"),
    )
    if dequantize:
        return dequantize_lattice_graded(qstate, dtype=dtype)
    return qstate


# =============================================================================
# 4. Sparse Delta Lattices (Per-Package KBs & Exact Linear Unlearning)
# =============================================================================


@dataclass
class SparseDeltaLevel:
    """Touched coordinate delta between ``M_child`` and ``M_parent`` at a single depth."""

    depth: int
    coord_dim: int
    value_dim: int
    packed_coords: torch.Tensor  # (M,) int64 sorted touched coordinates
    precision: Literal["fp32", "bf16", "int8", "int4"]
    delta_values: torch.Tensor  # fp32/bf16 (M, D), int8 (M, D), or packed int4 (M, ceil(D/2))
    value_scales: torch.Tensor | None
    value_group_size: int
    delta_mass: torch.Tensor  # (M,) float32 exact mass difference c_child - c_parent
    sig_dim: int = 0
    delta_weighted_sig: torch.Tensor | None = None  # (M, sig_dim) c_child*s_child - c_parent*s_parent
    delta_conflict: torch.Tensor | None = None  # (M,) float32 v_child - v_parent

    @property
    def num_touched(self) -> int:
        return int(self.packed_coords.shape[0])

    def decode_delta_values(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self.precision in ("fp32", "bf16"):
            return self.delta_values.to(dtype)
        if self.precision == "int8":
            assert self.value_scales is not None
            return _dequantize_symmetric_int8(
                self.delta_values, self.value_scales, self.value_group_size, self.value_dim
            ).to(dtype)
        if self.precision == "int4":
            assert self.value_scales is not None
            return _dequantize_packed_int4(
                self.delta_values, self.value_scales, self.value_group_size, self.value_dim
            ).to(dtype)
        raise ValueError(f"Unknown delta precision {self.precision!r}")

    def nbytes(self) -> int:
        # Compact coordinates count as coord_dim bytes/node for portable footprint accounting
        c_bytes = self.num_touched * self.coord_dim
        return (
            c_bytes
            + _tensor_nbytes(self.delta_values)
            + _tensor_nbytes(self.value_scales)
            + _tensor_nbytes(self.delta_mass)
            + _tensor_nbytes(self.delta_weighted_sig)
            + _tensor_nbytes(self.delta_conflict)
        )


@dataclass
class SparseDeltaHead:
    """Sparse delta levels for one head."""

    head_id: int
    coord_dim: int
    value_dim: int
    sig_dim: int
    levels: dict[int, SparseDeltaLevel]

    @property
    def total_touched(self) -> int:
        return sum(lvl.num_touched for lvl in self.levels.values())


@dataclass
class SparseDeltaLattice:
    """Portable sparse delta artifact ``Delta = M_child - M_parent`` supporting exact unlearning."""

    heads: list[SparseDeltaHead]
    coord_dim: int
    value_dim: int
    depths: tuple[int, ...]
    sig_dim: int = 0
    eps: float = 1e-6
    router_fingerprint: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_touched(self) -> int:
        return sum(h.total_touched for h in self.heads)

    def total_bytes(self) -> int:
        return sum(
            lvl.nbytes()
            for h in self.heads
            for lvl in h.levels.values()
        )


def _check_compatible_lattices(a: LatticeState, b: LatticeState | SparseDeltaLattice) -> None:
    if a.num_heads != len(b.heads):
        raise ValueError(f"Head count mismatch: {a.num_heads} vs {len(b.heads)}")
    if a.coord_dim != b.coord_dim:
        raise ValueError(f"coord_dim mismatch: {a.coord_dim} vs {b.coord_dim}")
    if a.value_dim != b.value_dim:
        raise ValueError(f"value_dim mismatch: {a.value_dim} vs {b.value_dim}")
    if a.router_fingerprint and b.router_fingerprint and a.router_fingerprint != b.router_fingerprint:
        raise ValueError(
            f"Frozen router fingerprint mismatch: {a.router_fingerprint!r} vs {b.router_fingerprint!r}"
        )


def _align_two_levels(
    tbl_a: LatticeLevelTable | None,
    tbl_b: LatticeLevelTable | None,
    *,
    value_dim: int,
    sig_dim: int,
    device: torch.device,
) -> tuple[
    torch.Tensor,  # union_coords (U,)
    torch.Tensor,  # val_a (U, D)
    torch.Tensor,  # val_b (U, D)
    torch.Tensor,  # mass_a (U,)
    torch.Tensor,  # mass_b (U,)
    torch.Tensor | None,  # sig_a (U, S)
    torch.Tensor | None,  # sig_b (U, S)
    torch.Tensor,  # conf_a (U,)
    torch.Tensor,  # conf_b (U,)
    torch.Tensor,  # in_a (U,) bool
    torch.Tensor,  # in_b (U,) bool
]:
    """Compute exact sorted coordinate union and aligned tensors for two level tables."""
    ca = (
        tbl_a.coords.to(device)
        if tbl_a is not None and tbl_a.num_nodes > 0
        else torch.empty(0, dtype=torch.int64, device=device)
    )
    cb = (
        tbl_b.coords.to(device)
        if tbl_b is not None and tbl_b.num_nodes > 0
        else torch.empty(0, dtype=torch.int64, device=device)
    )

    if ca.numel() == 0 and cb.numel() == 0:
        union = torch.empty(0, dtype=torch.int64, device=device)
    elif ca.numel() == 0:
        union = _unique_1d_safe(cb, sorted=True)
    elif cb.numel() == 0:
        union = _unique_1d_safe(ca, sorted=True)
    else:
        union = _unique_1d_safe(torch.cat([ca, cb], dim=0), sorted=True)

    u = int(union.shape[0])
    val_a = torch.zeros((u, value_dim), dtype=torch.float32, device=device)
    val_b = torch.zeros((u, value_dim), dtype=torch.float32, device=device)
    mass_a = torch.zeros(u, dtype=torch.float32, device=device)
    mass_b = torch.zeros(u, dtype=torch.float32, device=device)
    conf_a = torch.zeros(u, dtype=torch.float32, device=device)
    conf_b = torch.zeros(u, dtype=torch.float32, device=device)
    has_sig = sig_dim > 0 and (
        (tbl_a is not None and tbl_a.signatures is not None)
        or (tbl_b is not None and tbl_b.signatures is not None)
    )
    sig_a = torch.zeros((u, sig_dim), dtype=torch.float32, device=device) if has_sig else None
    sig_b = torch.zeros((u, sig_dim), dtype=torch.float32, device=device) if has_sig else None
    in_a = torch.zeros(u, dtype=torch.bool, device=device)
    in_b = torch.zeros(u, dtype=torch.bool, device=device)

    if tbl_a is not None and tbl_a.num_nodes > 0:
        sa = sort_level_table(tbl_a)
        pos_a = torch.searchsorted(union, sa.coords.to(device))
        val_a[pos_a] = sa.values.to(device=device, dtype=torch.float32)
        mass_a[pos_a] = sa.mass.to(device=device, dtype=torch.float32)
        if sa.conflict is not None:
            conf_a[pos_a] = sa.conflict.to(device=device, dtype=torch.float32)
        if sig_a is not None and sa.signatures is not None:
            sig_a[pos_a] = sa.signatures.to(device=device, dtype=torch.float32)
        in_a[pos_a] = True

    if tbl_b is not None and tbl_b.num_nodes > 0:
        sb = sort_level_table(tbl_b)
        pos_b = torch.searchsorted(union, sb.coords.to(device))
        val_b[pos_b] = sb.values.to(device=device, dtype=torch.float32)
        mass_b[pos_b] = sb.mass.to(device=device, dtype=torch.float32)
        if sb.conflict is not None:
            conf_b[pos_b] = sb.conflict.to(device=device, dtype=torch.float32)
        if sig_b is not None and sb.signatures is not None:
            sig_b[pos_b] = sb.signatures.to(device=device, dtype=torch.float32)
        in_b[pos_b] = True

    return union, val_a, val_b, mass_a, mass_b, sig_a, sig_b, conf_a, conf_b, in_a, in_b


def extract_sparse_delta(
    child: LatticeState | LatticeHeadTable,
    parent: LatticeState | LatticeHeadTable,
    *,
    eps: float = 1e-6,
    quantize_mode: Literal["none", "bf16", "int8", "graded"] = "none",
    shallow_max_depth: int = 4,
    mid_max_depth: int = 16,
    group_size: int = 32,
) -> SparseDeltaLattice:
    """Extract only coordinates where ``||M_child(x) - M_parent(x)||_2 > eps`` (or mass changed).

    Stores exact ``delta_mass = c_child - c_parent`` and linear ``delta_weighted_sig =
    c_child * s_child - c_parent * s_parent`` so both ``apply_sparse_delta`` and
    ``subtract_sparse_delta`` (exact linear unlearning) are algebraically reversible.
    """
    st_child = coerce_lattice_state(child)
    st_parent = coerce_lattice_state(parent)
    _check_compatible_lattices(st_child, st_parent)

    all_depths = tuple(sorted(set(st_child.depths) | set(st_parent.depths)))
    sig_dim = max(st_child.sig_dim, st_parent.sig_dim)
    delta_heads: list[SparseDeltaHead] = []

    for h_idx in range(st_child.num_heads):
        hc = st_child.heads[h_idx]
        hp = st_parent.heads[h_idx]
        device = next(
            (t.values.device for t in hc.levels.values()),
            next((t.values.device for t in hp.levels.values()), torch.device("cpu")),
        )
        d_levels: dict[int, SparseDeltaLevel] = {}

        for d in all_depths:
            tbl_c = hc.levels.get(d)
            tbl_p = hp.levels.get(d)
            (
                union,
                val_c,
                val_p,
                mass_c,
                mass_p,
                sig_c,
                sig_p,
                conf_c,
                conf_p,
                _,
                _,
            ) = _align_two_levels(
                tbl_c, tbl_p, value_dim=st_child.value_dim, sig_dim=sig_dim, device=device
            )
            if union.numel() == 0:
                continue

            dv = val_c - val_p
            dm = mass_c - mass_p
            dv_norm = torch.linalg.vector_norm(dv, dim=-1)
            touched = (dv_norm > eps) | (dm.abs() > eps)
            if not bool(touched.any().item()):
                continue

            t_coords = union[touched].contiguous()
            t_dv = dv[touched].contiguous()
            t_dm = dm[touched].contiguous()
            t_dconf = (conf_c - conf_p)[touched].contiguous()

            t_dwsig: torch.Tensor | None = None
            if sig_c is not None and sig_p is not None:
                wsig_c = sig_c[touched] * mass_c[touched].unsqueeze(-1)
                wsig_p = sig_p[touched] * mass_p[touched].unsqueeze(-1)
                t_dwsig = (wsig_c - wsig_p).contiguous()

            # Encode delta values according to quantize_mode
            if quantize_mode == "none":
                prec: Literal["fp32", "bf16", "int8", "int4"] = "fp32"
                q_dv = t_dv
                v_scales: torch.Tensor | None = None
                v_g = st_child.value_dim
            elif quantize_mode == "bf16":
                prec = "bf16"
                q_dv = t_dv.to(torch.bfloat16)
                v_scales = None
                v_g = st_child.value_dim
            elif quantize_mode == "int8":
                prec = "int8"
                q_dv, v_scales, v_g = _quantize_symmetric_int8(t_dv, group_size)
            elif quantize_mode == "graded":
                if d <= shallow_max_depth:
                    prec = "bf16"
                    q_dv = t_dv.to(torch.bfloat16)
                    v_scales = None
                    v_g = st_child.value_dim
                elif d <= mid_max_depth:
                    prec = "int8"
                    q_dv, v_scales, v_g = _quantize_symmetric_int8(t_dv, group_size)
                else:
                    prec = "int4"
                    q_dv, v_scales, v_g = _quantize_packed_int4(t_dv, group_size)
            else:
                raise ValueError(f"Unknown quantize_mode {quantize_mode!r}")

            d_levels[d] = SparseDeltaLevel(
                depth=d,
                coord_dim=st_child.coord_dim,
                value_dim=st_child.value_dim,
                packed_coords=t_coords,
                precision=prec,
                delta_values=q_dv,
                value_scales=v_scales,
                value_group_size=v_g,
                delta_mass=t_dm,
                sig_dim=sig_dim if t_dwsig is not None else 0,
                delta_weighted_sig=t_dwsig,
                delta_conflict=t_dconf,
            )

        delta_heads.append(
            SparseDeltaHead(
                head_id=hc.head_id,
                coord_dim=st_child.coord_dim,
                value_dim=st_child.value_dim,
                sig_dim=sig_dim,
                levels=d_levels,
            )
        )

    return SparseDeltaLattice(
        heads=delta_heads,
        coord_dim=st_child.coord_dim,
        value_dim=st_child.value_dim,
        depths=all_depths,
        sig_dim=sig_dim,
        eps=eps,
        router_fingerprint=st_child.router_fingerprint or st_parent.router_fingerprint,
    )


def _apply_signed_sparse_delta(
    base: LatticeState | LatticeHeadTable,
    delta: SparseDeltaLattice,
    *,
    sign: float,
    prune_zero_eps: float = 1e-7,
) -> LatticeState:
    st_base = coerce_lattice_state(base).clone()
    _check_compatible_lattices(st_base, delta)

    all_depths = tuple(sorted(set(st_base.depths) | set(delta.depths)))
    sig_dim = max(st_base.sig_dim, delta.sig_dim)

    for h_idx in range(st_base.num_heads):
        hb = st_base.heads[h_idx]
        hd = delta.heads[h_idx]
        device = next(
            (t.values.device for t in hb.levels.values()),
            next((lvl.packed_coords.device for lvl in hd.levels.values()), torch.device("cpu")),
        )

        for d in all_depths:
            dlvl = hd.levels.get(d)
            if dlvl is None or dlvl.num_touched == 0:
                continue

            btbl = hb.levels.get(d)
            b_coords = (
                btbl.coords.to(device)
                if btbl is not None and btbl.num_nodes > 0
                else torch.empty(0, dtype=torch.int64, device=device)
            )
            d_coords = dlvl.packed_coords.to(device)
            union = (
                _unique_1d_safe(torch.cat([b_coords, d_coords], dim=0), sorted=True)
                if b_coords.numel() > 0
                else _unique_1d_safe(d_coords, sorted=True)
            )
            u = int(union.shape[0])

            vals = torch.zeros((u, st_base.value_dim), dtype=torch.float32, device=device)
            mass = torch.zeros(u, dtype=torch.float32, device=device)
            conf = torch.zeros(u, dtype=torch.float32, device=device)
            has_sig = sig_dim > 0 and (
                (btbl is not None and btbl.signatures is not None)
                or dlvl.delta_weighted_sig is not None
            )
            wsig = torch.zeros((u, sig_dim), dtype=torch.float32, device=device) if has_sig else None

            if btbl is not None and btbl.num_nodes > 0:
                sb = sort_level_table(btbl)
                pos_b = torch.searchsorted(union, sb.coords.to(device))
                vals[pos_b] = sb.values.to(device=device, dtype=torch.float32)
                b_m = sb.mass.to(device=device, dtype=torch.float32)
                mass[pos_b] = b_m
                if sb.conflict is not None:
                    conf[pos_b] = sb.conflict.to(device=device, dtype=torch.float32)
                if wsig is not None and sb.signatures is not None:
                    wsig[pos_b] = sb.signatures.to(device=device, dtype=torch.float32) * b_m.unsqueeze(-1)

            pos_d = torch.searchsorted(union, d_coords)
            dv = dlvl.decode_delta_values(dtype=torch.float32).to(device)
            dm = dlvl.delta_mass.to(device=device, dtype=torch.float32)
            vals[pos_d] = vals[pos_d] + sign * dv
            mass[pos_d] = (mass[pos_d] + sign * dm).clamp_min(0.0)
            if dlvl.delta_conflict is not None:
                conf[pos_d] = (
                    conf[pos_d] + sign * dlvl.delta_conflict.to(device=device, dtype=torch.float32)
                ).clamp_min(0.0)
            if wsig is not None and dlvl.delta_weighted_sig is not None:
                wsig[pos_d] = wsig[pos_d] + sign * dlvl.delta_weighted_sig.to(
                    device=device, dtype=torch.float32
                )

            sigs: torch.Tensor | None = None
            if wsig is not None:
                sigs = torch.where(
                    mass.unsqueeze(-1) > 1e-8,
                    wsig / mass.clamp_min(1e-8).unsqueeze(-1),
                    torch.zeros_like(wsig),
                )

            # Prune coordinates that returned to exact zero (e.g. after unlearning a package delta)
            if prune_zero_eps > 0.0:
                val_norm = torch.linalg.vector_norm(vals, dim=-1)
                alive = (val_norm > prune_zero_eps) | (mass > prune_zero_eps)
                union = union[alive]
                vals = vals[alive]
                mass = mass[alive]
                conf = conf[alive]
                if sigs is not None:
                    sigs = sigs[alive]

            hb.levels[d] = LatticeLevelTable(
                depth=d,
                coords=union.contiguous(),
                values=vals.contiguous(),
                mass=mass.contiguous(),
                signatures=None if sigs is None else sigs.contiguous(),
                conflict=conf.contiguous(),
            )
            if d not in hb.level_scales:
                hb.level_scales[d] = 1.0
        hb.sig_dim = sig_dim

    st_base.depths = tuple(sorted(set(st_base.depths) | set(delta.depths)))
    st_base.sig_dim = sig_dim
    return st_base


def apply_sparse_delta(
    parent: LatticeState | LatticeHeadTable,
    delta: SparseDeltaLattice,
    *,
    prune_zero_eps: float = 1e-7,
) -> LatticeState:
    """Apply a sparse delta lattice ``Delta`` onto ``M_parent`` to produce ``M_parent + Delta``."""
    return _apply_signed_sparse_delta(parent, delta, sign=1.0, prune_zero_eps=prune_zero_eps)


def subtract_sparse_delta(
    child: LatticeState | LatticeHeadTable,
    delta: SparseDeltaLattice,
    *,
    prune_zero_eps: float = 1e-7,
) -> LatticeState:
    """Exact linear unlearning: subtract sparse delta ``Delta`` from ``M_child`` to recover ``M_parent``."""
    return _apply_signed_sparse_delta(child, delta, sign=-1.0, prune_zero_eps=prune_zero_eps)


__all__ = [
    "DEFAULT_DYADIC_DEPTHS",
    "DEFAULT_VALUE_DIM",
    "TIER_MAX_DEPTHS",
    "LatticeFootprint",
    "LatticeHeadTable",
    "LatticeLevelTable",
    "LatticeState",
    "PruningReport",
    "QuantizedHeadTable",
    "QuantizedLatticeState",
    "QuantizedLevelTable",
    "SparseDeltaHead",
    "SparseDeltaLattice",
    "SparseDeltaLevel",
    "apply_sparse_delta",
    "coerce_lattice_state",
    "compute_lattice_footprint",
    "dequantize_lattice_graded",
    "dyadic_parent_barycentric",
    "evaluate_lattice",
    "evaluate_lattice_head",
    "export_lattice_tier",
    "extract_sparse_delta",
    "from_lattice_memory_state",
    "kuhn_barycentric_lookup",
    "load_compressed_lattice",
    "pack_coords",
    "prune_lattice_by_energy",
    "quantize_lattice_graded",
    "save_compressed_lattice",
    "solve_lattice_head_pcg",
    "solve_lattice_pcg",
    "sort_level_table",
    "subtract_sparse_delta",
    "to_lattice_memory_state",
    "truncate_lattice_depth",
    "unpack_coords",
]
