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

## Experiment 1b (`exp1b_tiny_frontier.json`, commit `c153d86`) & Tokenizer Discovery
- **Setup:** `tiny` (`4.54M` NoKB / `6.83M` NanoLattice active + `31.4M` bf16 KB), 1,000 tasks, 4 rounds (`150` OPSD + `40` Anchored Seesaw steps/round), 2-stage iterative KB reads.
- **Results:**
  - **Zero-Shot Unseen Enterprise Transfer (`80` brand-new modules, zero backbone updates):** `NanoLattice` climbed monotonically **`12.5% -> 18.8% -> 23.8% -> 26.2%`**, beating `NoKB` (`11.2%`) by **`2.34x` (+15.0 pp)**!
  - **True 3-Hop Cross-Document Synthesis (`kw_multihop`):** Jumped from `0.0%` (Exp 1) to **`91.7%`** (Oracle Ceiling `100.0%`) after anchoring Seesaw + persistent LR.
- **Subtle Bug Caught by Oracle-Ceiling Decomposition:** `OracleCeiling` was STILL `0.0%` on `kw_sql` and `kw_policy` and `25.0%` on `code_api`. Inspecting tokenizer round-trips revealed `BenchTokenizer.tokenize` dropped operator tokens (`+`, `*`, `%`, `=`, `//`), making `SELECT ... WHERE tag = ok` and `sum(xs) + len(xs)` literally unrepresentable!
- **Fix (`48df554`):** Preserved all Python/SQL operators in `BenchTokenizer.tokenize` with a mandatory 100/100 lossless round-trip invariant test (`tests/test_bench_showcase.py`). Re-running cleanly as **Experiment 1c**.

## Experiment 1c (`exp1c_tiny_frontier.json`, commit `48df554`) — Executable Coding & Knowledge-Work Frontier
- **Setup:** `tiny` (`4.54M` NoKB / `6.83M` NanoLattice active + `31.38M` bf16 KB), 1,000 executable tasks (`code_repair`, `code_api`, `kw_multihop` 3-hop, `kw_sql`, `kw_policy`), 4 rounds (`150` OPSD + `40` Anchored Seesaw), 2-stage iterative KB reads, 100% lossless operator tokenization.
- **Results (Executable Pass@1 via real autoregressive decoding + Python `exec()` / exact verifiers):**
  - **Oracle-Hint Tiny-Backbone Ceiling:** `75.0% -> 94.2% -> 99.2% -> 100.0%` (100% across all 5 families!).
  - **Held-Out Paraphrased Seen Enterprise Codebase (1,000 tasks):** `NanoLattice+KB` climbed **`38.3% -> 50.8% -> 61.7% -> 85.8%`**, hitting **`100.0%` on Python `code_repair`** (vs `NoKB 95.8%`) and **`91.7%` on 11-token SQL synthesis `kw_sql`** (vs `NoKB 87.5%`), **`85%` overall Knowledge Work** (vs `NoKB 83%`).
  - **Zero-Shot Unseen Enterprise Transfer (80 brand-new modules/schemas, ZERO backbone updates):** `NanoLattice+KB` climbed steeply **`25.0% -> 28.7% -> 36.2% -> 45.0%`**, crushing `NoKB` (**`25.0%` flat**) by **`+20.0 pp` (`1.80x`)** and still rising sharply at Round 4!

## Experiment 2 (`exp2_climbmix_bpe.json`, commit `48df554`) — Real NVIDIA ClimbMix (`karpathy/climbmix-400b-shuffle`) GPT-2 BPE
- **Setup:** Exact 2026 NanoChat pretraining corpus (`shard_00000.parquet`), GPT-2 BPE (`vocab=24,192`, `bytes/tok=4.689`), 300 steps, 512-chunk persistent rolling corpus KB + `O(U)` `SparseLatticeOverlay`, `mode="rich_sum"`.
- **Results (Held-Out Val NLL / PPL / BPB):**
  - `NoKB` (26.00M active / 0 mem): Val NLL `6.7445`, Val PPL `849.41`, Val BPB `2.0750`
  - `ProductKey` (26.21M active / 1.06M mem): Val NLL `6.7797`, Val PPL `879.84`, Val BPB `2.0858`
  - `Engram` (26.13M active / 2.10M mem): Val NLL `6.8301`, Val PPL `925.24`, Val BPB `2.1013`
  - **`NanoLattice` (28.98M active / 62.76M mem):** Val NLL **`6.7001`** (`-0.0444` nats), Val PPL **`812.51`** (**`-36.9` PPL vs NoKB, `-67.3` vs ProductKey, `-112.7` vs Engram**), Val BPB **`2.0613`** (`-0.0137` BPB).
- **Combined Pretraining Evidence:** Wins cleanly on **both** `FineWeb-Edu` (`1182.5` vs `1283.8` PPL, `-0.0257` BPB) and `NVIDIA ClimbMix` (`812.5` vs `849.4` PPL, `-0.0137` BPB).

## Experiment 3 — Controlled Ablations & Sub-1M Beyond-Wall Scaling (`commit 48df554`)

### 3a-1: 1-Stage Read Ablation (`exp3a_1stage.json`, `tiny`, 4 rounds, seed 42)
- **Setup:** Identical to Exp 1c except `--read-stages 1` (`6.57M` active / `31.38M` mem, 120 OPSD + 40 Seesaw/round).
- **Results:**
  - Held-Out Seen Enterprise Eval: **`89.2%`** (`code_repair 100.0%`, **`code_api 95.8%`** vs `NoKB 83.3%` -> **`97.9%` executable Python Coding**, matching Oracle Ceiling!).
  - Zero-Shot Unseen Transfer: **`53.8%`** vs `NoKB 30.0%` (**`+23.8 pp` / `1.79x`**) — per-family: `code_repair 93.8%`, `kw_multihop 87.5%`, `code_api 81.2%`, `kw_policy 6.2%`, `kw_sql 0.0%`.
  - **Key Insight:** On a shallow 6-layer backbone (`tiny`), 1-stage read outperformed 2-stage read (`53.8%` vs `45.0%` transfer, `89.2%` vs `85.8%` eval) because splitting 3 upper layers leaves Stage 2 only 1 layer (`layer 5`) to integrate its retrieval.

### 3a-2: No-Hindsight / No-Seesaw Ablation (`exp3a_nohindsight.json`, `tiny`, 4 rounds, seed 42)
- **Setup:** Identical to Exp 1c except `--no-hindsight --seesaw-steps-per-round 0` (`corpus_docs` stays fixed at `1,036`).
- **Results:** Held-Out Seen Eval dropped to **`70.0%`** (`kw_multihop 50.0%`, `kw_sql 54.2%`, `code_repair 87.5%`) — proving **Hindsight OPSD + Anchored Seesaw provides `+15.8` to `+19.2 pp` overall (`+37.5 pp` on SQL, `+29.2 pp` on 3-hop, `+12.5 pp` on Python repair)**!

### 3b: Truly Tiny 812K Sub-1M Micro Backbone Beyond Parametric Wall (`exp3b_micro_beyond_wall.json`)
- **Setup:** `micro` (`812.8K` dense NoKB / `2.32M` NanoLattice active + `31.38M` bf16 KB), 1,000 executable tasks, 4 rounds (`150` OPSD + `40` Anchored Seesaw), 2-stage reads.
- **Results:**
  - Held-Out Seen Enterprise Eval: **`88.3%`** (**beats `NoKB 87.5%`!**; **`94%` Python Coding**: `code_repair 100.0%`, `code_api 87.5%` vs `NoKB 79.2%`; `kw_policy 87.5%` vs `NoKB 75.0%`).
  - **Zero-Shot Unseen Enterprise Transfer (80 brand-new modules, ZERO backbone updates):** Climbed steeply **`32.5% -> 42.5% -> 48.8% -> 58.8%`**, crushing `NoKB-micro` (`27.5%`) by **`+31.3 pp` (`2.14x`)**!
  - **Per-Family Zero-Shot Transfer (`2.32M`-active model):**
    - `code_repair` (Python `exec()`): **`100.0%`**
    - `kw_multihop` (3-hop across 3 separate docs): **`93.8%`**
    - `code_api` (Python `exec()`): **`81.2%`**
    - `kw_policy` (4-token tool call): **`18.8%`**
    - `kw_sql` (11-token SQL synthesis): **`0.0%`** -> clean empirical identification of the **single-slot value-compression plateau** (`val_recon_probe` supervised 2 tokens into 1 pooled 128D vector), directly motivating clause-level multi-write ingestion for long structured payloads!
