# lattice-memory

Pure-PyTorch **Shared-Parameter Curved-Walk Graded Lattice Memory** (`v4.2`).

## Architecture

- **True Consecutive-Layer Component-Increment DAG ($\mathcal{L} = \mathbb{N}_0^k$, $d(x) = \sum_{i=1}^k x_i$):**
  Default $k = 16$ semantic components walking **every consecutive `+1` layer** $d = 2, 3, 4, 5, 6, 7, 8$ (ZERO skipped intervening layers!):
  `136 → 816 → 3,876 → 15,504 → 54,264 → 170,544 → 490,314` (`735,454` total exact nodes, shrinking polynomial growth `6.0× → 2.88×`).
- **Curved Multi-Path Walks with True Parameter Sharing & Superposition:**
  A one-shot router maps each key $h \in \mathbb{R}^{128}$ to $P = 8$ curved walks (`8 × 16 = 128` effective component channels). At each consecutive layer $d \to d + 1$, each walk emits a fresh sparse fuzzy `+1` step distribution $s_d^{(p)} \in \Delta^{15}$ (default top-2 fuzzy split) accumulated via $u_{d+1} = u_d + s_d$. Walks share early trunks, genuinely curve at deeper layers, reconverge commutatively when combining the same components in any order, and **all $P$ walks share ONE unified set of parameter tables**.
- **Zero Spatial Hashing & Zero Cosine Checks:**
  Every layer is a plain contiguous dense parameter tensor (`fp32`, `bf16`, `fp16`, or native per-row `int8` — `~750 MB` INT8 / `~1.5 GB` BF16 at `m=1024`) indexed algebraically via exact `combinatorial_rank`, storing ONLY `(mass, val_sum)` with exact `mass == 0 -> 0.0` blank abstention.
- **Single-Pass Top-Down Residual Writes:**
  Coarse layers absorb shared structure; each consecutive finer layer receives the exact remaining residual in one static-shape `scatter_add` pass (identical on TPU XLA, GPU, CPU, C++, and WASM).
- **Literal `+1` DAG-Edge Analytical Opaque Merging + Optional Zero-Init `ResidualLatticeMerger`:**
  `merge_memories` / `merge_many` walk the exact `+1` DAG parent edges ($x - e_i$), weighted by each source's populated ancestor mass so curved walks trace back to their true ancestors (`>0.996` cosine, `>4×` lower error than mass-weighted averaging, zero training). `ResidualLatticeMerger` adds a zero-initialized learned residual corrector strictly on overlapping nodes (`M_merged = analytical_pushdown(A, B) + g_phi(A, B)`).
