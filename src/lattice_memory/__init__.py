"""Standalone pure-PyTorch Shared-Parameter Multi-Path Graded Lattice Memory (v4)."""

from __future__ import annotations

from lattice_memory import compression, core, merger, schema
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
    LATTICE_V4_SCHEMA,
    DifferentiableLatticeMemory,
    LatticeConfig,
    LatticeMemoryState,
    LatticeReadout,
    LayeredLatticeBank,
    MultiOrderLatticeBank,
    SharedSimplexRouter,
    build_binomial_table,
    combinatorial_rank,
    combinatorial_unrank,
    hash_packed_coords,
    kuhn_barycentric_triangulate,
    level_cardinality,
    pack_lattice_coords,
    promote_delta_into,
    unpack_lattice_coords,
)
from lattice_memory.merger import (
    MergeDiagnostics,
    merge_many,
    merge_mass_weighted,
    merge_memories,
)
from lattice_memory.schema import KBByteAccounting, RetrievedBank

__all__ = [
    "core",
    "merger",
    "compression",
    "schema",
    "KBByteAccounting",
    "RetrievedBank",
    *core.__all__,
    *merger.__all__,
    *compression.__all__,
]
