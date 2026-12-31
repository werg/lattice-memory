"""Sparse compression, graded quantization, pruning, and portable deltas for Lattice Memory v4.

Because every shared lattice node stores only ``(mass, val_sum)`` with exact residual levels,
sparse export, pruning, INT8/FP16 quantization, and portable ``SparseDeltaLattice`` overlays
require zero Krylov/PCG refit and serialize strictly with ``weights_only=True``-safe tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from lattice_memory.core import (
    LATTICE_V4_SCHEMA,
    DifferentiableLatticeMemory,
    LatticeConfig,
    LatticeMemoryState,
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
    val_sums: torch.Tensor  # (A, m) float32/bf16/fp16 or int8 when quantized
    val_scales: torch.Tensor | None = None  # (A,) float32 per-row scale when int8 quantized
    coords: torch.Tensor | None = None  # (A,) int64 packed coords for hashed depths

    def dequantized_val_sums(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self.val_scales is not None and self.val_sums.dtype == torch.int8:
            return self.val_sums.float() * self.val_scales.float().unsqueeze(-1)
        return self.val_sums.to(dtype=dtype)

    def to(self, device: torch.device | str) -> SparseLevelData:
        return SparseLevelData(
            depth=self.depth,
            table_size=self.table_size,
            indices=self.indices.to(device),
            masses=self.masses.to(device),
            val_sums=self.val_sums.to(device),
            val_scales=None if self.val_scales is None else self.val_scales.to(device),
            coords=None if self.coords is None else self.coords.to(device),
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
                    "coords": None if lvl.coords is None else lvl.coords.detach().cpu(),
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
                coords=item.get("coords"),
            )
            for item in payload["levels"]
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
    active = sum(mem.active_slot_counts(eps=eps).values())
    elem_bytes = torch.tensor([], dtype=mem.storage_dtype).element_size()
    dense_bytes = total * (4 + mem.config.value_dim * elem_bytes)
    sparse_bytes = active * (8 + 4 + mem.config.value_dim * elem_bytes)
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
    """Prune lowest-energy nodes (``mass * ||V||_2``) in-place across fine levels."""
    before = sum(mem.active_slot_counts(eps=min_mass).values())
    for lvl in range(mem.num_levels):
        if keep_coarsest and lvl == 0:
            continue
        mass = mem.mass_table(lvl)
        val_sum = mem.val_sum_table(lvl)
        active_idx = torch.nonzero(mass > min_mass, as_tuple=False).squeeze(-1)
        n_active = int(active_idx.numel())
        if n_active <= 1:
            continue
        keep_n = max(1, int(round(n_active * float(keep_fraction))))
        if keep_n >= n_active:
            continue
        # Energy = ||val_sum||_2 = mass * ||V||_2
        energy = val_sum[active_idx].float().norm(dim=-1)
        drop_n = n_active - keep_n
        drop_local = torch.topk(energy, k=drop_n, largest=False).indices
        drop_slots = active_idx[drop_local]
        mass[drop_slots] = 0.0
        val_sum[drop_slots] = 0.0
        if not mem.is_dense[lvl]:
            mem.coords_table(lvl)[drop_slots] = -1

    after = sum(mem.active_slot_counts(eps=min_mass).values())
    return PruningReport(
        before_active=before,
        after_active=after,
        pruned_slots=max(0, before - after),
        retention_ratio=after / max(before, 1),
    )


def _quantize_int8_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x32 = x.float()
    max_abs = x32.abs().amax(dim=-1).clamp(min=1e-8)
    scale = (max_abs / 127.0).to(torch.float32)
    q = torch.round(x32 / scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale


@torch.no_grad()
def extract_sparse_delta(
    target: DifferentiableLatticeMemory,
    base: DifferentiableLatticeMemory | None = None,
    *,
    eps: float = 1e-6,
    quantize: str | None = None,  # None | "bf16" | "fp16" | "int8"
    metadata: dict[str, Any] | None = None,
) -> SparseDeltaLattice:
    """Extract non-zero entries of ``target`` (or ``target - base`` when ``base`` is provided)."""
    levels: list[SparseLevelData] = []
    for lvl, (d, size) in enumerate(zip(target.depths, target.table_sizes)):
        m = target.mass_table(lvl).float()
        v = target.val_sum_table(lvl).float()
        if base is not None:
            m = m - base.mass_table(lvl).to(m.device).float()
            v = v - base.val_sum_table(lvl).to(v.device).float()
        active = torch.nonzero((m.abs() > eps) | (v.abs().amax(dim=-1) > eps), as_tuple=False).squeeze(-1)
        m_act = m[active]
        v_act = v[active]
        scales: torch.Tensor | None = None
        if quantize == "int8" and active.numel() > 0:
            v_store, scales = _quantize_int8_rows(v_act)
        elif quantize in ("bf16", "bfloat16"):
            v_store = v_act.to(torch.bfloat16)
        elif quantize in ("fp16", "float16"):
            v_store = v_act.to(torch.float16)
        else:
            v_store = v_act.to(target.storage_dtype)
        coords = None if target.is_dense[lvl] else target.coords_table(lvl)[active].clone()
        levels.append(
            SparseLevelData(
                depth=d,
                table_size=size,
                indices=active.clone(),
                masses=m_act.clone(),
                val_sums=v_store.clone(),
                val_scales=scales,
                coords=coords,
            )
        )
    return SparseDeltaLattice(config=target.config, levels=tuple(levels), metadata=metadata)


@torch.no_grad()
def apply_sparse_delta(
    target: DifferentiableLatticeMemory, delta: SparseDeltaLattice, *, scale: float = 1.0
) -> DifferentiableLatticeMemory:
    """Add a ``SparseDeltaLattice`` directly into ``target`` in-place."""
    dev = target.mass_table(0).device
    for lvl, sp in enumerate(delta.levels):
        if sp.indices.numel() == 0:
            continue
        idx = sp.indices.to(dev)
        dm = sp.masses.to(dev).float() * float(scale)
        dv = sp.dequantized_val_sums(torch.float32).to(dev) * float(scale)
        m_tbl = target.mass_table(lvl)
        v_tbl = target.val_sum_table(lvl)
        m_tbl[idx] = (m_tbl[idx].float() + dm).clamp(min=0.0)
        v_tbl[idx] = (v_tbl[idx].float() + dv).to(target.storage_dtype)
        if not target.is_dense[lvl] and sp.coords is not None:
            valid = sp.coords.to(dev) >= 0
            if bool(valid.any().item()):
                target.coords_table(lvl)[idx[valid]] = sp.coords.to(dev)[valid]
    return target


@torch.no_grad()
def subtract_sparse_delta(
    target: DifferentiableLatticeMemory, delta: SparseDeltaLattice, *, scale: float = 1.0
) -> DifferentiableLatticeMemory:
    """Subtract a ``SparseDeltaLattice`` from ``target`` in-place (exact unlearn of a delta)."""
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
    """Save a compact, ``weights_only=True``-safe sparse checkpoint of ``mem``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sparse = extract_sparse_delta(mem, quantize=quantize, metadata=metadata)
    payload: dict[str, Any] = sparse.to_payload()
    payload["level_logits"] = mem.level_logits.detach().cpu()
    if include_router:
        payload["router_state_dict"] = {k: v.detach().cpu() for k, v in mem.router.state_dict().items()}
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)
    return out_path


@torch.no_grad()
def load_compressed_lattice(
    path: str | Path, *, device: torch.device | str = "cpu"
) -> DifferentiableLatticeMemory:
    """Load a compressed v4 lattice checkpoint strictly with ``weights_only=True``."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    delta = SparseDeltaLattice.from_payload(payload, device=device)
    mem = DifferentiableLatticeMemory(delta.config).to(device)
    if "router_state_dict" in payload and payload["router_state_dict"] is not None:
        mem.router.load_state_dict(payload["router_state_dict"])
    if "level_logits" in payload and payload["level_logits"] is not None:
        mem.level_logits.copy_(payload["level_logits"].to(device))
    apply_sparse_delta(mem, delta, scale=1.0)
    return mem
