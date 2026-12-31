# AutoResearch Experiment Log (`werg/lattice-memory`)

All runs execute on a single NVIDIA GB10 workstation GPU (2026 NanoChat backbone: `resid_lambdas` + `x0_lambdas`, gated `value_embeds`, QK-Norm, RoPE, ReLU², `SSSL` sliding/global attention, logit softcap `15`, Muon + AdamW with trapezoidal LR).

---

## Discovery 0 — Pre-Study Architectural Findings (Baseline Iteration)
1. **O(U) Differentiable `SparseLatticeOverlay` (`4acc685`):** Replaced stale background-table co-training at `1.13B INT4` scale (`3,003 ms/step`, `5.7 GB` RAM, `fact_swap_gap = -0.0001`) with exact `O(U)` differentiable sparse overlays -> **`879.8 ms/step` (`3.4x` faster)**, **`2.8 GB` peak RAM (`2.0x` leaner)**, positive `fact_swap_gap`, `0.00e+00` blank-KB diff, and `40.5%` Seesaw wipe-regen retention.
2. **`mode="rich_sum"` (`1 + L + P` slots prepending exact residual sum, `1116f0f`):** Controlled 3-way GPU X-ray revealed `mode="rich"` (`L + P` fragmented slots) forced softmax attention over pieces that must be summed (`v = sum_l r_l`). Prepending `out.values` as slot 0 of every query jumped 150-step `fact_swap_gap` **+49%**, 350-step 4-domain paraphrase EM **33.4% -> 53.7% (+20.3 pp)**, and Domain D procedural EM **29.7% -> 72.7% (+43.0 pp)**.
3. **Multi-Pair Regularized `ResidualLatticeMerger` (`7b6e8ee`):** Training `ResidualLatticeMerger` across 6 diverse sub-sampled overlapping pairs via `O(U)` `prepare_overlay_base` / `compute_overlay_from_base` with delta L2 regularization eliminated single-pair overfitting and outperformed both Naive Avg and Analytical DAG Pushdown zero-shot on **both** Disjoint (`0.9575` vs `0.9569` vs `0.9148`) and High-Conflict 50%-shared-entity merges (`0.9613` vs `0.9607` vs `0.9451`).
4. **Real FineWeb-Edu GPT-2 BPE Pretraining Win (`7b6e8ee`):** On `HuggingFaceFW/fineweb-edu` (`vocab=24,128`, 512-chunk persistent rolling KB, 250 steps), `NanoLattice` (`28.9M` active / `62.8M` mem) achieved **Val PPL `1182.5` (BPB `2.2105`)**, beating `NoKB` (`1283.8`, BPB `2.2362`), `ProductKey` (`1282.4`, BPB `2.2359`), and `Engram` (`1414.5`, BPB `2.2665`).

---

## Experiment 1 (Diagnostic Baseline — `exp1_micro_frontier.json`, commit `84b22c4`)
- **Setup:** `micro` (`807K` NoKB / `2.31M` NanoLattice active + `31.4M` bf16 KB), 500 tasks, 5 rounds (`120` OPSD + `60` Seesaw steps/round).
- **Result:** Unseen Transfer jumped `10.0% -> 25.0%` by Round 3, BUT Held-Out Eval peaked at `15.0%` and regressed to `8.3%` in Round 4 while `OracleCeiling` plateaued at `25.8%` (`kw_sql = 0%`, `kw_policy = 0%`).
- **4 Root Causes Diagnosed (AutoResearch Iteration):**
  1. Eval paraphrases introduced completely unseen delimiter tokens (`=> query :`) never present in training, collapsing `OracleCeiling` to `0%` on `kw_sql`/`kw_policy`.
  2. `code_repair` leaked `err_tag` inside the bare prompt, allowing `NoKB` to solve `45.8%` without external lookup.
  3. Per-round optimizer resets spiked LR back to `1.5e-2` on Rounds 4–5.
  4. Unanchored `SparseNodeRMSUpdater(lr=2e-2, anchor_weight=0.01)` overfitted coarse nodes to single-phrasing train prompts on `eval_tasks` while clean `write_two_pass` transfer stayed at `25.0%`.
- **Fixes Applied:** Removed answer-leaking `err_tag`, used in-vocab dual-phrasing train/eval swap (zero OOV delimiters), raised 3-hop action cardinality (`6 -> 18`), added persistent cross-round optimizer with smooth trapezoidal schedule, added Stage-2 key-alignment loss (`0.15 * align`), and anchored Seesaw (`lr=3e-3, anchor_weight=0.15, grad_clip=0.5`).
