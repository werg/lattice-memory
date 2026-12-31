# lattice-memory

Pure-PyTorch **Shared-Parameter Multi-Path Graded Lattice Memory** (`v4`).

## Architecture

- **True Graded Simplex Lattice ($\mathcal{L} = \mathbb{N}_0^k$, $d(x) = \sum_{i=1}^k x_i$):**
  Polynomial layer growth $|\mathcal{L}_d| = \binom{d+k-1}{k-1} \propto d^{k-1}$ across wide dyadic depths
  (default $k=4$, $\mathcal{D} = (8, 16, 32, 64, 128) \implies 165 \to 969 \to 6{,}545 \to 47{,}905 \to 366{,}145$ nodes; `421,729` total nodes).
- **Zero Spatial Hashing — Plain Contiguous (Quantized) Parameter Tables:**
  Because all $P$ paths share ONE lattice, every depth fits cleanly as a plain contiguous dense parameter tensor indexed algebraically via `combinatorial_rank` — zero hash tables, zero hash collisions (`863 MB` in `bfloat16` or `432 MB` in native per-row `int8` at `m=1024`).
- **True Parameter Sharing & Path Superposition:**
  A one-shot router maps each key $h \in \mathbb{R}^{d_k}$ to $P$ distinct points $p^{(1)}, \dots, p^{(P)}$ on the same $(k-1)$-simplex. All $P$ paths read from and write into the **same shared lattice nodes**, storing only `(mass, val_sum)` — no stored key vectors, no cosine checks, no conflict scalars, no overflow cache.
- **Exact Kuhn Barycentric Triangulation (strict `fp32`):**
  Every simplex point interpolates cleanly across its $k$ enclosing lattice vertices with smooth non-zero gradients and zero `bf16` coordinate rounding error.
- **Single-Pass Top-Down Residual Writes:**
  Coarse layers absorb shared structure; each finer dyadic depth receives the exact remaining residual in one static-shape `scatter_add` pass (identical on TPU XLA, GPU, CPU, C++, and WASM — no Cholesky/PCG solver or separate TPU bucket codepath).
- **Opaque Merging: Exact Analytical Dyadic Pushdown + Optional Zero-Init `ResidualLatticeMerger`:**
  `merge_memories` / `merge_many` exploit the exact algebraic parent-child coordinates (`combinatorial_unrank`) to push coarse merge shifts down to finer levels analytically. For genuine overlapping conflicts at the finest depth or long chained compactions, `ResidualLatticeMerger` wraps analytical pushdown with a zero-initialized learned residual corrector (`M_merged = analytical_pushdown(A, B) + g_phi(A, B)`), guaranteeing exact analytical quality at step 0 and monotonic improvement with training.
- **Sparse Checkpoints & Portable Deltas:**
  Energy-based pruning, `bf16`/`fp16`/`int8` quantization, `SparseDeltaLattice` extract/apply/subtract, and strict `weights_only=True` checkpoints.
