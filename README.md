# lattice-memory

Pure-PyTorch **Shared-Parameter Multi-Path Graded Lattice Memory** (`v4`).

## Architecture

- **True Graded Simplex Lattice ($\mathcal{L} = \mathbb{N}_0^k$, $d(x) = \sum_{i=1}^k x_i$):**
  Polynomial layer growth $|\mathcal{L}_d| = \binom{d+k-1}{k-1} \propto d^{k-1}$ across wide dyadic depths
  (default $k=4$, $\mathcal{D} = (8, 16, 32, 64, 128) \implies 165 \to 969 \to 6{,}545 \to 47{,}905 \to 366{,}145$ nodes).
- **True Parameter Sharing & Path Superposition:**
  A one-shot router maps each key $h \in \mathbb{R}^{d_k}$ to $P$ distinct points $p^{(1)}, \dots, p^{(P)}$ on the same $(k-1)$-simplex.
  All $P$ paths read from and write into the **same shared lattice tables** (each node stores only `(mass, val_sum)` — no stored key vectors, no cosine checks, no per-head table duplication).
- **Exact Kuhn Barycentric Triangulation (strict `fp32`):**
  Every simplex point interpolates cleanly across its $k$ enclosing lattice vertices with smooth non-zero gradients and zero `bf16` coordinate rounding error.
- **Single-Pass Top-Down Residual Writes:**
  Coarse layers absorb shared structure; each finer dyadic depth receives the exact remaining residual in one static-shape `scatter_add` pass (works identically on TPU XLA, GPU, CPU, C++, and WASM — no Cholesky/PCG solver or separate TPU bucket codepath).
- **Exact Blank-Memory Abstention & Gentle Decay:**
  Each node gates by `mass / (mass + alpha)` (`mass == 0 -> exact 0.0`), with optional per-depth exponential staleness decay on finer layers.
- **Exact Analytical Opaque Merging (`merge_memories` / `merge_many`):**
  Exploits the lattice's algebraic parent-child coordinates ($x_c / d_{\text{child}}$ Kuhn-triangulated onto $d_{\text{parent}}$) to push coarse mass-weighted merge shifts down to finer levels analytically — zero neural merger, zero training, zero original keys.
- **Sparse Compression & Portable Deltas:**
  Energy-based pruning, `bf16`/`fp16`/`int8` quantization, `SparseDeltaLattice` extract/apply/subtract, and strict `weights_only=True` checkpoints.

## Quickstart

```python
import torch
from lattice_memory import DifferentiableLatticeMemory, LatticeConfig, merge_memories

cfg = LatticeConfig(key_dim=128, value_dim=1024, num_paths=8)
mem = DifferentiableLatticeMemory(cfg)

keys = torch.randn(64, 128)
values = torch.randn(64, 1024)
mem.write(keys, values)
readout = mem.read(keys)  # readout.values: (64, 1024), readout.confidence: (64,)
```
