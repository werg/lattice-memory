# AutoResearch: Externalizing Agent Knowledge Beyond the Parametric Frontier

A self-contained, computationally inexpensive (<30 min on a single workstation GPU) reproducible research study demonstrating how a tiny **2026 NanoChat backbone** (`~5M–10M` active params) paired with **`werg/lattice-memory`** (a `31M–1.13B+` curved-walk graded lattice with 5-channel injection, `mode="rich_sum"`, 2-stage iterative KB reads, Hindsight OPSD, Seesaw direct-node scaling, and opaque DAG merging) breaks past the dense parametric frontier on real pretraining text and executable coding / knowledge-work agent tasks.

## Structure
- [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) — Chronological AutoResearch lab notebook (hypotheses, architectural discoveries, quantitative before/after results, exact git commits, JSON receipts).
- [`PAPER.md`](PAPER.md) — Complete publication-ready technical report with full tables, ablations, plateau decomposition, and honest limitations.
- [`run_all.sh`](run_all.sh) — Single-command reproducible runner regenerating all JSON receipts in `results/`.
- `results/` — Immutable JSON experimental receipts from every controlled run.
