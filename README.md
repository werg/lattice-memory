# lattice-memory

Standalone, pure-PyTorch **Differentiable Lattice Memory** library shared across [Chunky](https://github.com/werg/chunky) and [NatLang](https://github.com/werg/natlang).

## Architecture

- **Hierarchical Simplex Lattice Core** (`lattice_memory.core`):
  - Dyadic multi-scale Kuhn barycentric triangulation (no root smudging; `d = 1, 2, 4, ..., 128`).
  - Matrix-free Jacobi-PCG with mixed-precision `bf16` cuSPARSE SpMM + `fp32` Krylov + `O(1)`-memory shared-across-heads `LatticePCGImplicitSolve` (`torch.compile(fullgraph=True)` / XLA-TPU static-shape ready).
  - Precision-anchored continual learning (`alpha_d + existing_mass[node]`) with mass-only decay (never decaying stored values), precision-weighted diagonal-RLS online writes, unbounded lossless compact KV replay log, auto-compaction, and real delete/unlearn.
  - Cumulative Matryoshka multi-scale readout (preserving head-group and coarse-to-fine separation while keeping every readout slot self-contained).
  - Exact `0 -> 0` blank-memory and cross-head signature OOD abstention, overflow-to-slot injection, and strict `weights_only=True` serialization.
- **Universal Opaque Merger** (`lattice_memory.merger`):
  - Value- and scale-equivariant, strictly commutative `VCycleLatticeMerger` v2 (55K parameters, 229 KB) for merging opaque memories without raw logs, plus precision-anchored replay promotion when raw logs are available.
- **Sparse Quantized Compression** (`lattice_memory.compression`):
  - Graded per-depth quantization, energy-based pruning with parent absorption, exact byte accounting, and `.clm` serialization.

## Installation

```bash
pip install -e .
```
