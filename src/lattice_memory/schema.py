"""Pure-PyTorch schema containers for Differentiable Lattice Memory."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class RetrievedBank:
    """Admitted candidate memory slots returned for a batch of queries `(B, T, K, ...)`.

    All tensors share `(B, T, K)` leading dimensions. `valid_mask` is `False` for padded
    or abstained slots; an all-False mask (or `K == 0`) produces exact zero residuals.
    """

    keys_r: torch.Tensor  # (B, T, K, key_dim) unit-L2 normalized lookup prototypes
    scores: torch.Tensor  # (B, T, K) retrieval confidence scores (differentiable)
    shared_payloads: torch.Tensor  # (B, T, K, shared_payload_dim)
    native_k: dict[int, torch.Tensor] = field(default_factory=dict)
    native_v: dict[int, torch.Tensor] = field(default_factory=dict)
    valid_mask: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.bool))
    record_ids: torch.Tensor | None = None
    ngram_order: int = 1
    slot_usefulness: torch.Tensor | None = None
    slot_depths: torch.Tensor | None = None

    @property
    def is_empty(self) -> bool:
        return self.keys_r.numel() == 0 or not bool(self.valid_mask.any().item())


@dataclass(frozen=True)
class KBByteAccounting:
    """Explicit byte-footprint accounting for fixed-byte capacity benchmarks."""

    num_records: int
    bytes_per_record: int
    total_payload_bytes: int
    metadata_bytes: int
    index_overhead_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.total_payload_bytes + self.metadata_bytes + self.index_overhead_bytes

    @property
    def total_megabytes(self) -> float:
        return self.total_bytes / (1024.0 * 1024.0)

    @classmethod
    def estimate(
        cls,
        *,
        num_records: int,
        key_dim: int,
        shared_payload_dim: int,
        num_expander_sites: int = 0,
        value_dim: int = 0,
        dtype_bytes: int = 2,
        store_materialized_site_kv: bool = False,
    ) -> KBByteAccounting:
        if store_materialized_site_kv:
            per_rec = (key_dim + 2 * num_expander_sites * value_dim) * dtype_bytes
        else:
            per_rec = (key_dim + shared_payload_dim) * dtype_bytes
        meta_per_rec = 32
        index_overhead = int(num_records * key_dim * dtype_bytes * 0.15)
        return cls(
            num_records=num_records,
            bytes_per_record=per_rec,
            total_payload_bytes=num_records * per_rec,
            metadata_bytes=num_records * meta_per_rec,
            index_overhead_bytes=index_overhead,
        )
