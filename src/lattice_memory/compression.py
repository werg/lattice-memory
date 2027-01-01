"""Sparse checkpoints, graded quantization, pruning, and portable deltas for Lattice Memory v4.

Every level of the live lattice is an exact contiguous dense parameter array (fp32/bf16/fp16/int8/int4
or disk-backed mmap) with zero hashing. For compact disk storage and small session/package deltas,
``SparseDeltaLattice`` stores only the non-zero slot indices and values (strictly ``weights_only=True``-safe).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import Any

import torch

from lattice_memory.core import (
    LATTICE_V4_SCHEMA,
    DifferentiableLatticeMemory,
    LatticeConfig,
    _quantize_int8_rows,
    dequantize_int4_rows,
    quantize_int4_rows,
)

__all__ = [
    "LatticeFootprint",
    "PruningReport",
    "SparseLevelData",
    "SparseDeltaLattice",
    "compute_lattice_footprint",
    "prune_lattice_by_energy",
    "extract_sparse_delta",
    "apply_sparse_delta",
    "subtract_sparse_delta",
    "save_compressed_lattice",
    "load_compressed_lattice",
]


@dataclass(frozen=True)
class LatticeFootprint:
    total_slots: int
    active_slots: int
    dense_bytes: int
    sparse_bytes: int
    sparsity: float


@dataclass(frozen=True)
class PruningReport:
    before_active: int
    after_active: int
    pruned_slots: int
    retention_ratio: float


@dataclass
class SparseLevelData:
    """Compact non-zero entries for one dyadic depth of the shared lattice."""

    depth: int
    table_size: int
    indices: torch.Tensor  # (A,) int64
    masses: torch.Tensor  # (A,) float32
    val_sums: torch.Tensor  # (A, m) float32/bf16/fp16/int8 or (A, ceil(m/2)) uint8 when int4 quantized
    val_scales: torch.Tensor | None = None  # (A,) float32 per-row scale when int8 or int4 quantized
    value_dim: int | None = None  # exact unpacked value_dim (needed for odd value_dim int4)

    def dequantized_val_sums(
        self, dtype: torch.dtype = torch.float32, *, value_dim: int | None = None
    ) -> torch.Tensor:
        if self.val_scales is not None and self.val_sums.dtype == torch.uint8:
            v_dim = value_dim if value_dim is not None else (
                self.value_dim if self.value_dim is not None else int(self.val_sums.shape[-1]) * 2
            )
            return dequantize_int4_rows(self.val_sums, self.val_scales, v_dim).to(dtype=dtype)
        if self.val_scales is not None and self.val_sums.dtype == torch.int8:
            return (self.val_sums.float() * self.val_scales.float().unsqueeze(-1)).to(dtype=dtype)
        return self.val_sums.to(dtype=dtype)

    def to(self, device: torch.device | str) -> SparseLevelData:
        return SparseLevelData(
            depth=self.depth,
            table_size=self.table_size,
            indices=self.indices.to(device),
            masses=self.masses.to(device),
            val_sums=self.val_sums.to(device),
            val_scales=None if self.val_scales is None else self.val_scales.to(device),
            value_dim=self.value_dim,
        )


@dataclass
class SparseDeltaLattice:
    """Portable sparse memory or delta overlay over a shared graded lattice."""

    config: LatticeConfig
    levels: tuple[SparseLevelData, ...]
    schema: str = LATTICE_V4_SCHEMA
    metadata: dict[str, Any] | None = None

    @property
    def active_slots(self) -> int:
        return sum(int(lvl.indices.numel()) for lvl in self.levels)

    def to(self, device: torch.device | str) -> SparseDeltaLattice:
        return SparseDeltaLattice(
            config=self.config,
            levels=tuple(lvl.to(device) for lvl in self.levels),
            schema=self.schema,
            metadata=None if self.metadata is None else dict(self.metadata),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "config": self.config.to_dict(),
            "metadata": dict(self.metadata or {}),
            "levels": [
                {
                    "depth": lvl.depth,
                    "table_size": lvl.table_size,
                    "indices": lvl.indices.detach().cpu(),
                    "masses": lvl.masses.detach().cpu(),
                    "val_sums": lvl.val_sums.detach().cpu(),
                    "val_scales": None if lvl.val_scales is None else lvl.val_scales.detach().cpu(),
                }
                for lvl in self.levels
            ],
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any], *, device: torch.device | str | None = None) -> SparseDeltaLattice:
        cfg = LatticeConfig.from_dict(payload["config"])
        levels = tuple(
            SparseLevelData(
                depth=int(item["depth"]),
                table_size=int(item["table_size"]),
                indices=item["indices"].to(dtype=torch.int64),
                masses=item["masses"].to(dtype=torch.float32),
                val_sums=item["val_sums"],
                val_scales=item.get("val_scales"),
                value_dim=cfg.level_value_dim(lvl_i),
            )
            for lvl_i, item in enumerate(payload["levels"])
        )
        delta = cls(
            config=cfg,
            levels=levels,
            schema=str(payload.get("schema", LATTICE_V4_SCHEMA)),
            metadata=dict(payload.get("metadata") or {}),
        )
        return delta.to(device) if device is not None else delta


def compute_lattice_footprint(mem: DifferentiableLatticeMemory, *, eps: float = 1e-6) -> LatticeFootprint:
    total = sum(mem.table_sizes)
    counts = mem.active_slot_counts(eps=eps)
    active = sum(counts.values())
    elem_bytes = int(torch.tensor([], dtype=mem.storage_dtype).element_size())
    scale_bytes = 4 if (mem.config.is_int8 or mem.config.is_int4) else 0
    dense_bytes = sum(
        int(sz * (4 + scale_bytes + mem.config.packed_level_value_dim(i) * elem_bytes))
        for i, sz in enumerate(mem.table_sizes)
    )
    sparse_bytes = sum(
        int(counts[d] * (8 + 4 + scale_bytes + mem.config.packed_level_value_dim(i) * elem_bytes))
        for i, d in enumerate(mem.depths)
    )
    sparsity = 1.0 - (active / max(total, 1))
    return LatticeFootprint(
        total_slots=total,
        active_slots=active,
        dense_bytes=dense_bytes,
        sparse_bytes=sparse_bytes,
        sparsity=sparsity,
    )


@torch.no_grad()
def prune_lattice_by_energy(
    mem: DifferentiableLatticeMemory,
    *,
    keep_fraction: float = 0.5,
    min_mass: float = 1e-6,
    keep_coarsest: bool = True,
) -> PruningReport:
    """Prune lowest-energy nodes (``||val_sum||_2``) in-place across fine levels (dense, int4/int8, & mmap)."""
    keep_frac = float(keep_fraction)
    if not (0.0 <= keep_frac <= 1.0):
        raise ValueError(f"keep_fraction must be in [0.0, 1.0], got {keep_frac}")
    before = sum(mem.active_slot_counts(eps=min_mass).values())
    dev = mem.level_logits.device
    for lvl in range(mem.num_levels):
        if keep_coarsest and lvl == 0:
            continue
        active_idx = mem.active_indices(lvl, eps=min_mass, device=dev)
        n_active = int(active_idx.numel())
        if n_active <= 1 and keep_frac > 0.0:
            continue
        keep_n = 0 if keep_frac == 0.0 else max(1, int(round(n_active * keep_frac)))
        if keep_n >= n_active:
            continue
        if keep_n == 0:
            drop_slots = active_idx
        else:
            _, v_act = mem.read_rows_fp32(lvl, active_idx, device=dev)
            energy = v_act.norm(dim=-1)
            drop_local = torch.topk(energy, k=n_active - keep_n, largest=False).indices
            drop_slots = active_idx[drop_local]
        mem.clear_rows(lvl, drop_slots)

    after = sum(mem.active_slot_counts(eps=min_mass).values())
    return PruningReport(
        before_active=before,
        after_active=after,
        pruned_slots=max(0, before - after),
        retention_ratio=after / max(before, 1),
    )


@torch.no_grad()
def extract_sparse_delta(
    target: DifferentiableLatticeMemory,
    base: DifferentiableLatticeMemory | None = None,
    *,
    eps: float = 1e-6,
    quantize: str | None = None,  # None | "fp32" | "bf16" | "fp16" | "int8" | "int4"
    metadata: dict[str, Any] | None = None,
) -> SparseDeltaLattice:
    """Extract non-zero entries of ``target`` (or ``target - base`` when ``base`` is provided).

    Operates strictly on sparse active candidate rows so it never allocates full dense fp32 tables
    and works identically on fp32, bf16, fp16, int8, int4, and disk-backed mmap lattices.
    """
    if base is not None and (target.depths != base.depths or target.table_sizes != base.table_sizes):
        raise ValueError("extract_sparse_delta requires target and base with matching depths and table_sizes")
    dev = target.level_logits.device
    q_mode = None if quantize is None else quantize.lower()
    levels: list[SparseLevelData] = []

    for lvl, (d, size) in enumerate(zip(target.depths, target.table_sizes)):
        v_dim = target.config.level_value_dim(lvl)
        idx_t = target.active_indices(lvl, eps=0.0, device=dev)
        if base is not None:
            idx_b = base.active_indices(lvl, eps=0.0, device=dev)
            if idx_t.numel() == 0 and idx_b.numel() == 0:
                cand = idx_t
            elif idx_b.numel() == 0:
                cand = idx_t
            elif idx_t.numel() == 0:
                cand = idx_b
            else:
                cand = torch.unique(torch.cat([idx_t, idx_b], dim=0), sorted=True)
        else:
            cand = idx_t

        if cand.numel() > 0:
            m_cand, v_cand = target.read_rows_fp32(lvl, cand, device=dev)
            if base is not None:
                mb_cand, vb_cand = base.read_rows_fp32(lvl, cand, device=dev)
                m_cand = m_cand - mb_cand
                v_cand = v_cand - vb_cand
            keep = (m_cand.abs() > eps) | (v_cand.abs().amax(dim=-1) > eps)
            active = cand[keep]
            m_act = m_cand[keep]
            v_act = v_cand[keep]
        else:
            active = torch.empty((0,), dtype=torch.int64, device=dev)
            m_act = torch.empty((0,), dtype=torch.float32, device=dev)
            v_act = torch.empty((0, v_dim), dtype=torch.float32, device=dev)

        scales: torch.Tensor | None = None
        if q_mode == "int4" or (q_mode is None and target.config.is_int4):
            if active.numel() > 0:
                v_store, scales = quantize_int4_rows(v_act)
            else:
                v_store = torch.empty((0, (v_dim + 1) // 2), dtype=torch.uint8, device=dev)
                scales = torch.empty((0,), dtype=torch.float32, device=dev)
        elif q_mode == "int8" or (q_mode is None and target.config.is_int8):
            if active.numel() > 0:
                v_store, scales = _quantize_int8_rows(v_act)
            else:
                v_store = torch.empty((0, v_dim), dtype=torch.int8, device=dev)
                scales = torch.empty((0,), dtype=torch.float32, device=dev)
        elif q_mode in ("bf16", "bfloat16"):
            v_store = v_act.to(torch.bfloat16)
        elif q_mode in ("fp16", "float16"):
            v_store = v_act.to(torch.float16)
        elif q_mode in ("fp32", "float32"):
            v_store = v_act.to(torch.float32)
        elif q_mode is None:
            v_store = v_act.to(target.storage_dtype)
        else:
            raise ValueError(f"Unsupported quantize mode: {quantize!r}")

        levels.append(
            SparseLevelData(
                depth=d,
                table_size=size,
                indices=active.clone(),
                masses=m_act.clone(),
                val_sums=v_store.clone(),
                val_scales=scales,
                value_dim=v_dim,
            )
        )
    return SparseDeltaLattice(config=target.config, levels=tuple(levels), metadata=metadata)


@torch.no_grad()
def apply_sparse_delta(
    target: DifferentiableLatticeMemory, delta: SparseDeltaLattice, *, scale: float = 1.0
) -> DifferentiableLatticeMemory:
    """Add a ``SparseDeltaLattice`` directly into ``target`` in-place (sparse, zero full-table copy)."""
    if len(delta.levels) != target.num_levels:
        raise ValueError(f"Delta has {len(delta.levels)} levels, expected {target.num_levels}")
    dev = target.level_logits.device
    s = float(scale)
    for lvl, sp in enumerate(delta.levels):
        if sp.indices.numel() == 0:
            continue
        v_dim = target.config.level_value_dim(lvl)
        idx = sp.indices.to(device=dev, dtype=torch.int64)
        old_m, old_v = target.read_rows_fp32(lvl, idx, device=dev)
        new_m = (old_m + sp.masses.to(device=dev, dtype=torch.float32) * s).clamp(min=0.0)
        new_v = old_v + sp.dequantized_val_sums(torch.float32, value_dim=v_dim).to(device=dev) * s

        # Cleanly reset slots that return to blank (mass == 0 and ~zero value) so int4/int8 rows stay pristine
        blank_mask = (new_m == 0.0) & (new_v.abs().amax(dim=-1) <= 1e-6)
        if bool(blank_mask.any().item()):
            target.clear_rows(lvl, idx[blank_mask])
            keep = ~blank_mask
            if bool(keep.any().item()):
                target.write_rows_fp32(lvl, idx[keep], new_m[keep], new_v[keep])
        else:
            target.write_rows_fp32(lvl, idx, new_m, new_v)
    return target


@torch.no_grad()
def subtract_sparse_delta(
    target: DifferentiableLatticeMemory, delta: SparseDeltaLattice, *, scale: float = 1.0
) -> DifferentiableLatticeMemory:
    """Subtract a ``SparseDeltaLattice`` from ``target`` in-place."""
    return apply_sparse_delta(target, delta, scale=-float(scale))


@torch.no_grad()
def save_compressed_lattice(
    mem: DifferentiableLatticeMemory,
    path: str | Path,
    *,
    quantize: str | None = "bf16",
    include_router: bool = True,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a compact, atomic, ``weights_only=True``-safe sparse checkpoint of ``mem``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sparse = extract_sparse_delta(mem, quantize=quantize, metadata=metadata)
    payload: dict[str, Any] = sparse.to_payload()
    payload["level_logits"] = mem.level_logits.detach().cpu()
    if include_router:
        payload["router_state_dict"] = {k: v.detach().cpu() for k, v in mem.router.state_dict().items()}
        payload["walker_state_dict"] = {k: v.detach().cpu() for k, v in mem.walker.state_dict().items()}

    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        torch.save(payload, tmp)
        tmp.replace(out_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return out_path


@torch.no_grad()
def load_compressed_lattice(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
    mmap_dir: str | Path | None = None,
) -> DifferentiableLatticeMemory:
    """Load a compressed v4 lattice checkpoint strictly with ``weights_only=True``.

    For checkpoints originally saved from an mmap-offloaded lattice, pass ``mmap_dir`` to restore
    offloaded levels into that fresh directory; otherwise offloaded levels load cleanly into RAM
    on ``device`` without touching or aliasing the original checkpoint creator's ``mmap_dir``.
    """
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    delta = SparseDeltaLattice.from_payload(payload, device=device)
    cfg_dict = delta.config.to_dict()
    if mmap_dir is not None:
        cfg_dict["mmap_dir"] = str(Path(mmap_dir))
    elif cfg_dict.get("mmap_dir") is not None or cfg_dict.get("offload_min_depth") is not None:
        cfg_dict["offload_min_depth"] = None
        cfg_dict["mmap_dir"] = None
    load_cfg = LatticeConfig.from_dict(cfg_dict)

    mem = DifferentiableLatticeMemory(load_cfg).to(device)
    if mem._mmap_tables:
        # Ensure loading into an existing mmap_dir starts cleanly rather than doubling prior data
        mem.clear()
    if "router_state_dict" in payload and payload["router_state_dict"] is not None:
        mem.router.load_state_dict(payload["router_state_dict"], strict=False)
    if "walker_state_dict" in payload and payload["walker_state_dict"] is not None:
        mem.walker.load_state_dict(payload["walker_state_dict"], strict=False)
    if "level_logits" in payload and payload["level_logits"] is not None:
        mem.level_logits.copy_(payload["level_logits"].to(device))
    apply_sparse_delta(mem, delta, scale=1.0)
    return mem
