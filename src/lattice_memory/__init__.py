"""Standalone pure-PyTorch Shared-Parameter Multi-Path Graded Lattice Memory (v4)."""

from __future__ import annotations

from lattice_memory import compression, core, episodic, merger, schema
from lattice_memory.episodic import (
    CausalDocMomentum,
    ContinuousCopyGate,
    DeltaNetUnifiedKeySpace,
    ExactKVBank,
    FP32SparseDeltaMetaKB,
    GatedDeltaNetBlock,
    HybridCopyGate,
    KeyEchoCodec,
    MultiHopBridgeRefiner,
    NegativeKeyQueue,
    UnifiedKeySpace,
    WalkTrajectoryDeltaNet,
    retrieval_infonce_loss,
)
from lattice_memory.compression import (
    LatticeFootprint,
    PruningReport,
    SparseDeltaLattice,
    SparseLevelData,
    apply_sparse_delta,
    compute_lattice_footprint,
    extract_sparse_delta,
    load_compressed_lattice,
    prune_lattice_by_energy,
    save_compressed_lattice,
    subtract_sparse_delta,
)
from lattice_memory.core import (
    DEFAULT_CONSECUTIVE_DEPTHS,
    LATTICE_V4_SCHEMA,
    DifferentiableLatticeMemory,
    LatticeConfig,
    LatticeMemoryState,
    LatticeReadout,
    LatticeValueWalker,
    LayeredLatticeBank,
    MultiOrderLatticeBank,
    MultiQueryLatticeProjector,
    SharedSimplexRouter,
    SparseLatticeOverlay,
    SparseNodeRMSUpdater,
    build_binomial_table,
    combinatorial_rank,
    combinatorial_unrank,
    kuhn_barycentric_triangulate,
    kuhn_rank_and_weights_level,
    level_cardinality,
    promote_delta_into,
    quantize_int4_rows,
    dequantize_int4_rows,
)
from lattice_memory.merger import (
    MergeDiagnostics,
    ResidualLatticeMerger,
    calibrate_merged_lattice,
    merge_many,
    merge_mass_weighted,
    merge_memories,
)
from lattice_memory.schema import KBByteAccounting, RetrievedBank

__all__ = [
    "core",
    "episodic",
    "merger",
    "compression",
    "schema",
    "KBByteAccounting",
    "RetrievedBank",
    *core.__all__,
    *episodic.__all__,
    *merger.__all__,
    *compression.__all__,
]
