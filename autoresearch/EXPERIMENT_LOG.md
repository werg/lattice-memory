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

---

## Experiment 4 — Honest Audit, True Reverse-Causal Hindsight, Wide Channels, Two-Speed Memory & Pretrained `OmniDeBERTa-300M-A115M-Base` (`1.51B INT4`)

### 4.1 Audit Fixes & Performance Engineering
- **Dropped legacy oracle-hint hindsight & `hindsight_note` shortcut write-back (`6a52da8`):** Replaced `bench/hindsight.py` with true **full-resolution unpooled reverse-causal suffix hindsight** (`k_c >= q_c`, exact `0.0` prefix leak from `k_c < q_c`, strictly `use_suffix=False` at ingestion/eval), matching `hindsight-kb` and `chunky`.
- **Replaced v1 template benchmark with non-cheatable `bench/agent_v2.py`:** Live in-memory `sqlite3` SQL execution (`12–22` tok multi-clause SQL), compositional per-module Python `exec()`, 100% disjoint 3-hop `team/tier/act` bridges, and 14-token mock tool calls (fixed `k % 2` 4-family phrasing parity bug and raised `--distractors` to `64`).
- **Bit-exact kernel & VRAM optimizations:**
  - `src/lattice_memory/core.py`: `O(N*P*L*k)` Pascal-delta `_batched_kuhn_and_rank` (`2.9x` faster); sparse mass + `searchsorted` pre-filtering in `sparse_overlay` read (**`1835.6 ms -> 373.0 ms`**, **4.92×** faster); zero-materialization `F.embedding_bag` in `sparse_leaves` (**`>106 GB OOM -> 9.03 GB`**, `>12×` less VRAM, `1.49e-7` to `2.38e-7` parity across `fp32`/`bf16`/`int4`).
  - `bench/baselines.py`: Eliminated 4× redundant `bf16 -> fp32 -> bf16` casts of `(B, T, S, value_dim)` slots; `FULL TOT` at `1.51B INT4, Q=8, 2-stage` dropped `4774 ms -> 3018 ms`, and `753M INT4` training ran at `631.6 ms/step`.
- **Unified shared-backbone attention modes (`bench/nano_lm.py`, `bench/baselines.py`):** Added `attn_mode` (`causal` | `bidir_chunk` | `reverse_causal_suffix` | `prefix_bidir`), `share_backbone_writer=True` running **all layers** (`0..n_layer-1`, zero duplicate writer attention stack), and parallel chunk drafting (`chunk_draft_loss` / `chunk_draft_generate`, `R=1,2,4`).
- **5-Channel Wide-Injection Overhaul (fixing old `MTR` monopoly):** Removed `min(256, ...)` `channel_context_dim` cap (`512D`), upgraded `KBFFNHyperLoRA` to `mode="direct"` per-token nonlinear rank-`R` fast weights `(A_kb, B_kb)` with LoRA-lite `b_gen=0.02/sqrt(ctx)`, balanced `init_gate` across all 5 channels, ReZero-lite output projection inits (`0.20–0.25/sqrt(ctx)`), `Q=8`, `8` virtual KV prefix tokens, QK-Norm on `prefix_k`, zero-centered `prefix_sink_logit`, and `channel_dropout_prob=0.20`.
- **Two-Speed Writable Memory (`ExactKVBank` + `DifferentiableLatticeMemory`):** Collision-free verbatim cosine `top_k=16` store fused into the same `(slots, scores)` bank read by all 5 channels alongside the `376.6M–1.51B INT4` graded lattice (with `--exact-kv-dropout 0.30` so the graded lattice retains OOD generalization).

### 4.2 `Agent v2` Receipts (`bench/agent_v2.py`)
| Receipt | Arm | Active / Mem | Seen Eval | Zero-Shot Transfer | Transfer NLL ↓ |
|---|---|---:|---:|---:|---:|
| [`v2_tiny_pooled_vs_pertoken.json`](results/v2_tiny_pooled_vs_pertoken.json) *(pre-phrasing-fix)* | `NoKB` | 4.61M / 0 | 77.5% | 0.0% | 1.5187 |
| | `doc_pooled` | 7.86M / 62.8M | 52.5% | 0.0% | 1.0558 |
| | `per_token` | 7.86M / 62.8M | 23.3% | **31.25%** (`sql 50%`, `py 50%`, `tool 25%`) | **0.3778** |
| [`v2_tiny_pertoken_d8.json`](results/v2_tiny_pertoken_d8.json) *(pre-phrasing-fix, `d=2..8`)* | `per_token` | 7.92M / 188.3M | 5.8% | 21.25% | — |
| [`v2_small_3stage_pertoken.json`](results/v2_small_3stage_pertoken.json) *(pre-phrasing-fix, 3-stage)* | `NoKB` / `doc_pooled` / `per_token` | 29.6M / 38.0M / 38.0M | 80.0% / 71.7% / 29.2% (`mh 76.7%`) | 0.0% / 0.0% / **5.0%** | 1.9155 / 1.4343 / **0.8691** |
| [`v2_tiny_wide_balanced_lattice_only.json`](results/v2_tiny_wide_balanced_lattice_only.json) *(fixed phrasing, `dist=64`, wide 512D)* | `NoKB` | 4.61M / 0 | 73.3% | 0.0% | 1.4786 |
| | `doc_pooled` | 13.54M / 376.6M | **87.5%** (`mh 100%`) | 0.0% | 1.2154 |
| | `per_token` (lattice only) | 13.54M / 376.6M | 18.3% | **6.25%** (`py 25%`) | **0.6547** |
| [`v2_tiny_wide_balanced_twospeed.json`](results/v2_tiny_wide_balanced_twospeed.json) *(fixed phrasing, `ExactKV top_k=16`)* | `per_token` (Two-Speed) | 13.54M / 376.6M | **75.8%** (**`+57.5 pp`** vs lattice-only!) | 2.5% (`py 10%`) | 1.0280 |

### 4.3 Real-World GPT-2 BPE NanoChat (`ClimbMix + FineMath + OpenCoder + HotpotQA + SQuAD v2 + BIRD-SQL`)
- **[`real_general_dense_vs_753m_unified.json`](results/real_general_dense_vs_753m_unified.json)** (`vocab=36,672`, 240 steps, `share_backbone_writer=True`, pre-LoRA-lite): `R=1` chunk drafting ran **23.8× faster** than AR (`698.5` vs `29.3 tok/s`); `continual_meta_kb` touched `920` nodes with `0.0001` LM drift. Identified random `b_gen` noise (`lora_core_norm=19.77`) hurting `ffn_hyperlora`.
- **[`real_general_753m_twospeed_v2.json`](results/real_general_753m_twospeed_v2.json)** (`vocab=31,360`, 450 steps, LoRA-lite + ReZero-lite + Two-Speed `ExactKVBank`):
  - **`lattice:tiny` (`43.2M active / 753.1M INT4`) beat `nokb:medium` (`171.8M`, 4× larger!)** on unseen **`BIRD-SQL F1` (`0.379` vs `0.306`)**, unseen **`HotpotQA NLL` (`8.021` vs `8.070`, `-0.0095` below `blank_kb`)**, and **`echo_nll` (`12.064` vs `12.278`)** (`R=1` chunk draft **36.0× faster** than AR: `629.4` vs `17.5 tok/s`).
  - **MTR Monopoly Broken (`HotpotQA` leave-one-out / single-channel-only):** **4 of 5 channels simultaneously alive & helping**, led by **`prefix_kv` (`+0.0054` LOO / `-0.0053` only)** and **`ffn_hyperlora` (`+0.0033` / `-0.0036`)**, ahead of `memory_token_reader` (`+0.0013` / `-0.0017`) and `kv_edits` (`+0.0012` / `-0.0007`).

### 4.4 Pretrained `knowledgator/OmniDeBERTa-300M-A115M-Base` + `1.51B INT4` Two-Speed KB
Implemented [`bench/omnideberta_lattice.py`](../bench/omnideberta_lattice.py) and [`bench/run_omnideberta_eval.py`](../bench/run_omnideberta_eval.py): Apache-2.0 `115M` text-active (`16` full-attention DeBERTa layers, `D=768`, EmbeddingGemma-2-aligned space), **`--writer-depth full`** (all 16 layers shared for `bidir_chunk` & full-res `reverse_causal_suffix`), **`SoftDraftCarry`** (continuous 768D state + top-64 sparse soft word embedding + draft-position embedding), **loop-0 KB query reuse** (`reuse_kb=True`), rolling chunk loop (`generate_rolling_chunks`), and **exact `0.00e+00` blank-KB parity** with vanilla pretrained `OmniDebertaForMaskedLM`.

- **[`omnideberta_1p5b_twospeed_v1.json`](results/omnideberta_1p5b_twospeed_v1.json)** (`init_gate=0.25, lr=1e-3`, 250 steps): Diagnosed two bugs — non-zero gates smashed Post-LN residuals (`LM kb_on = 8.365` vs `2.388` blank), and ~80% `[BLANK]` padding collapsed QA NLL without improving EM/F1.
- **[`omnideberta_1p5b_twospeed_v2.json`](results/omnideberta_1p5b_twospeed_v2.json)** (ReZero `init_gate=0.0`, `lr=4e-4`, `0.15×` `[BLANK]` weight, fixed `mtr_norm`, 250 steps): Eliminated Post-LN blowup (`LM kb_on = 2.452`, **`rare/echo_nll = 4.241` vs `4.320` blank**); **`HotpotQA ans_nll = 8.271` vs `9.401` blank (`-1.130`)**; **`SQuAD v2 ans_nll = 5.808` vs `9.302` (`-3.494`)**; **`BIRD-SQL ans_nll = 5.731` vs `8.247` (`-2.516`), `F1 = 0.125` vs `0.001`**; **ALL 5 channels individually beat `blank_kb`** (`ffn_hyperlora -1.599`, `control_vectors -1.261`, `kv_edits -0.690`, `prefix_kv -0.644`, `mtr -0.167`).
- **[`omnideberta_1p5b_twospeed_v3_600.json`](results/omnideberta_1p5b_twospeed_v3_600.json)** (600 steps, `repetition_penalty=3.0`, `backbone_lr_scale=0.08`):
  - **Real LM (`ClimbMix + FineMath + OpenCoder`):** **`mlm_nll = 2.2589`** (vs `2.3685` blank & `2.4020` vanilla — **`-0.1096` nats!**), **`rare/echo_nll = 3.8462`** (vs `4.2298` blank & `4.3782` vanilla — **`-0.3836` nats!**).
  - **`HotpotQA` (unseen articles):** `ans_nll = 8.0751` vs `9.2417` blank (**`-1.167` nats**).
  - **`SQuAD v2` (unseen articles):** `ans_nll = 4.9458` vs `9.1263` blank (**`-4.180` nats**), `F1 = 0.0139` vs `0.0083` (note: 4-token `NO_ANSWER` string leaked into `'NO___'` predictions — replace with single abstention token next!).
  - **`BIRD-SQL` (unseen `db_id`s, zero answer leak):** `ans_nll = 5.7011` vs `8.0413` blank (**`-2.340` nats**), **`F1 = 0.1926` vs `0.0024` (`80×–96×` jump**, generating schema-grounded clauses like `SELECT T T_1.Height ... LEFT JOIN`).
  - **All 5 channels individually help on `HotpotQA ans_nll` vs `9.2417` blank:** `control_vectors 7.8432 (-1.3985)`, `ffn_hyperlora 7.8558 (-1.3859)`, `prefix_kv 8.4441 (-0.7976)`, `kv_edits 8.4575 (-0.7842)`, `memory_token_reader 9.0853 (-0.1564)`.
  - **Continual writable meta-KB (100% frozen `OmniDeBERTa` trunk, `1,880` nodes = `0.25%` of DAG):** `adapt ans_nll 8.1112 -> 8.1099`, `hold F1 0.0000 -> 0.0104`.
- **[`omnideberta_1p5b_twospeed_v4_agent_300.json`](results/omnideberta_1p5b_twospeed_v4_agent_300.json)** *(300 steps, `grad_accum=2`, `qa_batch_size=2`, `216.37M` text-active / `1.51B INT4`, `scratchpad_dim=256`, `walker_ffn_mult=1.0`, `walker_lr_scale=0.15`, `channel_norm_mode="inv_sqrt_active"`, single-token `[UNUSED0]=128008` abstention, exact `O(W)` prefix KV caching, ledger-admitted `--budget-gb 24`, `peak_cuda_gb=23.12 GiB`, `parity_step0_max_diff=0.0`, `0` skipped non-finite steps)*:
  - **All 4 follow-up upgrades verified end-to-end:**
    1. **Single-token `[UNUSED0]` abstention (`128008`):** 100% eliminated `'NO___'` / `'NO_NO_A_'` leakage across all decoded samples (`HotpotQA ans_nll` dropped further from `v3_600`'s `8.0751` → **`7.5962`**, **`-1.468` nats** vs `9.0644` blank, in half the steps).
    2. **`1 / sqrt(active_channels)` normalization + fixed Phase 5 `eval()` `mtr_norm`:** All 5 channel norms live and balanced (`prefix=0.1337`, `kv_delta=0.1016`, `lora_core=0.3558`, `control=0.2330`, `mtr=0.0667`); all 5 individually beat `blank_kb` (`ffn_hyperlora 7.5576`, `control_vectors 7.8036`, `prefix_kv 7.8651`, `kv_edits 8.1994`, `mtr 8.8486` vs `9.0644` blank); fixed `v3_600`'s all-5 `ans_nll` overshoot so dropping `mtr` (`+0.0975`), `prefix_kv` (`+0.0125`), or `kv_edits` (`+0.0107`) now hurts `ans_nll` in leave-one-out.
    3. **Exact `O(W)` prefix KV caching (`use_prefix_kv_cache=True`):** Bit-verified exact parity (`<1e-4` fp32 logit/hidden diff, identical generated tokens across all 5 channels + `SoftDraftCarry` + padded prompts); **`3.726×` refinement-only speedup** (`r >= 1`) and `1.108×` total speedup on `P=512, D=24, R=8`.
    4. **Multi-turn coding, SQL-agent & tool-use scaling (`bench/agent_datasets.py`, strict zero-group-overlap splits, zero answer leakage):** All 8 unseen QA/SQL/agent/coding benchmarks improved `ans_nll` over `blank_kb`:
       - `HotpotQA` (unseen): `ans_nll 7.5962` vs `9.0644` (**`-1.468`**)
       - `SQuAD v2` (unseen): `ans_nll 7.6680` vs `9.7305` (**`-2.063`**)
       - `BIRD-SQL` (unseen DBs): `ans_nll 5.9738` vs `8.1691` (**`-2.195`**), `F1 0.0734` vs `0.0019` (`sql_tok_f1 0.0576` vs `0.0012`)
       - `AgentTraj-L sqlgym` (unseen DBs): `ans_nll 6.0077` vs `8.3545` (**`-2.347`**), `F1 0.0935` vs `0.0000`, `sql_tok_f1 0.0767` vs `0.0013`
       - `Dolci-Tool` (unseen trajectories, env obs in KB only): `ans_nll 8.8245` vs `10.2283` (**`-1.404`**)
       - `AgentTraj-L tool_*` (unseen trajectories, 7.5 KB tool manual offloaded to KB): `ans_nll 6.3041` vs `7.6302` (**`-1.326`**), `F1 0.0306` vs `0.0000`
       - `SWE-PolyBench_Verified` (unseen repos): `ans_nll 6.8760` vs `7.5866` (**`-0.711`**), `F1 0.0119` vs `0.0000`
       - `BigCodeBench-Hard` (unseen Python tasks): `ans_nll 6.9612` vs `7.5366` (**`-0.575`**), `F1 0.0019` vs `0.0000`
       - `ClimbMix + FineMath + OpenCoder` LM: `mlm_nll 2.4475` vs `2.4484` blank & `2.4658` vanilla (`rare_nll`/`echo_nll` `4.5828`/`4.4428` vs `4.4146`/`4.1271` blank due to 8 competing QA/agent families sharing 300 steps).
  - **System note:** Added automatic `NATLANG_CUDA_MEMORY_GB` enforcement + gradient checkpointing around `retrieve_multi_query_bank` + `walker_lr_scale=0.15` so `OmniDeBERTa + 1.51B INT4` with the v4.5 closed-loop walker runs cleanly inside `24 GiB` via `memory_ledger.py`.
- **[`omnideberta_1p5b_optA_focused_1200.json`](results/omnideberta_1p5b_optA_focused_1200.json)** *(Option A: `1,200` focused steps on `HotpotQA + BIRD-SQL + SQLGym`, `kb_query_scope="draft_only"`, `Q=4`, `read_stages=1`, `212.2M` active / `1.51B INT4`, `596.3 ms/step`, **`peak_cuda_gb=8.04 GiB`**, matched iso-step Dense `OmniDeBERTa` control, isolated lattice meta-KB)*:
  - **5.6× faster training & 2.9× less VRAM (`8.04 GiB` peak!)**; `P=512, D=24, R=8` cached decoding jumped `14.3×` (`11.6 → 165.4 tok/s`, `1.48×` total speedup); `HotpotQA r1 = 373.6 tok/s`.
  - **Beats iso-step Dense `OmniDeBERTa` control on all 3 unseen tasks:**
    - `BIRD-SQL` (unseen DBs): `F1 0.2428` vs `0.1865` (**+30%**), `sql_tok_f1 0.2416` vs `0.1801` (**+34%**), `ans_nll 5.1952` vs `5.4874`.
    - `AgentTraj-L SQLGym` (unseen DBs): `F1 0.2268` vs `0.1686` (**+35%**), `sql_tok_f1 0.2149` vs `0.1450` (**+48%**), `ans_nll 5.0409` vs `5.3504`.
    - `HotpotQA` (unseen): `F1 0.0250` vs `0.0156`, `ans_nll 7.5118` vs `7.9826`.
  - **First 5-for-5 positive leave-one-out sweep on `HotpotQA ans_nll` (`7.5118` all-5):** dropping *any* channel worsens `ans_nll` (`ffn_hyperlora +0.3431`, `mtr +0.1257`, `control +0.0885`, `prefix_kv +0.0761`, `kv_edits +0.0335`), all 5 norms balanced (`0.172–0.615`).
  - **Isolated lattice meta-KB (`40` steps, `lr=0.03`, `anchor=0.05`, `797` nodes = `0.11%` of DAG):** `adapt ans_nll 7.7279 → 7.7141` (`twospeed 7.7107`), `hold ans_nll 7.1212 → 7.1081` (zero forgetting).

### 4.5 Option B: Pretrained `allenai/olmicro-275m-base` (Nov 2026) + `1.51B INT4` & `UnifiedKeySpace`
Grafted the Two-Speed `1.51B INT4` writable KB + all 5 wide injection channels (`prefix_kv`/`kv_edits` on NoPE full-attention layers `4, 9`; `ffn_hyperlora`/`control_vectors` on all upper layers `4..9`; `mtr` post-norm; exact reverse-chunk suffix hindsight with `0.0` prefix leak; native `OlmicroDynamicCache` AR decoding) onto `allenai/olmicro-275m-base` (`327.4M` active / `1.51B INT4`, `parity_step0_max_diff=0.0`, ledger-admitted `--budget-gb 24`, `peak_cuda_gb=17.4–17.8 GiB`).
- **[`olmicro275m_1p5b_optB_1000.json`](results/olmicro275m_1p5b_optB_1000.json)** *(1,000 steps + matched iso-step Dense `Olmicro-275M` control, pre-`UnifiedKeySpace`)*:
  - **`AgentTraj-L Tools` (unseen trajectories, 7.5 KB tool manual in KB only):** **`EM 46.88% / F1 84.61% / tool_name_acc 62.5%` (`ans_nll 0.1575`)** vs `0.0% / 13.24% / 0.0%` (`2.1441`) blank and **`40.62% / 83.74% / 56.25%` (`0.2779`) iso-step Dense control** (**+6.3 pp EM & tool accuracy, 43% lower NLL!**).
  - **Real LM (`ClimbMix + FineMath + OpenCoder`):** `val_nll 3.4115 (ppl 30.31)` beats vanilla `3.4176 (30.50)` and iso-step Dense control `3.4255 (30.74)`.
  - **`BIRD-SQL`:** `ans_nll 1.4828` vs `1.5774` blank & `1.5022` dense (`F1 0.3992` vs `0.3960` dense); **`SQLGym`:** `ans_nll 1.5714` vs `1.7535` blank & `1.5775` dense (`F1 0.4639` vs `0.3537` blank); **`HotpotQA`:** `ans_nll 2.5401` vs `3.0205` blank & `2.5614` dense (`EM 6.25%`, `F1 13.18%`).
  - **4 of 5 channels strictly positive in LOO** (`ffn_hyperlora +0.085`, `mtr +0.016`, `kv_edits +0.015`, `prefix_kv +0.006`), all 5 single channels beat `blank_kb`; isolated meta-KB (`40` steps, `14,578` nodes): `adapt 2.5836 → 2.5683`, `hold 2.4572 → 2.4559` (`EM 21.9%`, zero forgetting).
- **[`olmicro275m_1p5b_optB_unified_key_1000.json`](results/olmicro275m_1p5b_optB_unified_key_1000.json)** *(1,000 steps with **`UnifiedKeySpace`** — single canonical `base_proj` at matched `query_layer` depth for all writes, stage-0 reads, multi-query offsets, and stage > 0 hops; step-0 `cos(write_key, read_q0) == 1.000`)*:
  - **Improves LM, `BIRD-SQL`, `SQLGym`, `HotpotQA F1`, and KB reliance simultaneously:**
    - Real LM: **`val_nll 3.4060 (ppl 30.14)`** (`rare_nll 5.1428`, `echo_nll 5.1558`), beating pre-unified (`3.4115`), vanilla (`3.4176`), and iso-step Dense (`3.4255`).
    - `BIRD-SQL`: **`ans_nll 1.4694`** (`sql_tok_f1 0.3816`) vs `1.4828` pre-unified & `1.5022` dense.
    - `SQLGym`: **`ans_nll 1.5655`** vs `1.5714` pre-unified & `1.5775` dense (`blank - kb` gap widened to `-0.2019`).
    - `HotpotQA`: **`F1 0.1395`** (beats both pre-unified `0.1318` AND iso-step Dense `0.1336`; `blank - kb` gap widened `-0.480 → -0.544` nats; `ffn_hyperlora` LOO lift jumped `+0.085 → +0.148` nats).
    - `AgentTraj-L Tools`: `EM 43.75% / F1 84.44% / tool_name_acc 59.38%` (`ans_nll 0.1618` vs `2.2130` blank & `0.2779` dense).
    - Isolated meta-KB touched **`76,128` nodes (`5.2×` richer lattice utilization)**, `adapt ans_nll 2.5813 → 2.5693`.


### 10. Moves #1, #2, #3 & Frozen-Backbone Counterfactual Scoreboard (Jan 1, 2027)
- **Move #1 + Move #2 (`autoresearch/results/olmicro275m_1p5b_m12_1000.json`, 1,000 steps, `read_stages=2`, `exact_salience_top_k=0`, `kv_salience_top_k=48`, `exact_kv_top_k=32`, `FP32SparseDeltaMetaKB`, `peak_cuda_gb=21.11 GiB`, `parity=0.00e+00`):**
  - **Move #2 (`FP32SparseDeltaMetaKB`) broke the INT4 quantization rounding stall (`22×` gain with ZERO backbone updates!):**
    - Unseen `HotpotQA` (`25,824` touched nodes): `lattice_adapt_before -> fp32_delta_adapt_after` **`2.6104 -> 2.3492` (`-0.2612` nats)** vs `-0.012` nats direct INT4; **`int4_consolidated_adapt_after = 2.3558` (`97.5%` retained in 4-bit INT4!)**; Two-Speed `2.5942 -> 2.4526`.
    - Unseen-DB `BIRD-SQL` (`12,086` touched nodes): `lattice_adapt_before -> fp32_delta_adapt_after` **`1.6353 -> 1.3727` (`-0.2626` nats)**, **`F1 0.3921 -> 0.4121` (`0.4190` INT4 consolidated!)**, **`sql_tok_f1 0.3731 -> 0.3956` (`0.4057` INT4 consolidated, `+3.26 pp`!)**, and **positive transfer to held-out queries (`lattice_hold_before -> after: 1.3704 -> 1.1537`, `-0.2167` nats!)**.
  - **Move #1 (Full verbatim `ExactKVBank` + `retrieval_recall@K`):**
    - `HotpotQA`: `kb_on` now beats `blank_kb` on BOTH EM (`9.38%` vs `3.12%`, **3×**) and F1 (`0.1492` vs `0.1426`), with **`write_coverage = 99.52%`, `recall@32 = 77.40%`, `end_to_end_recall = 77.03%`** across `33,854` exact entries.
    - `SQLGym`: new best **`F1 0.4873 / sql_tok_f1 0.5048`** (`+14.8 pp` over blank `0.3571`).
    - `AgentTraj-L Tools`: `EM 43.75% / F1 83.37% / tool_name_acc 53.12%` (`ans_nll 0.1665` vs `2.8039` blank).
- **Move #3 (`autoresearch/results/olmicro_dense_ladder_1000.json`, matched 1,000-step `allenai/olmicro` `275M / 450M / 810M / 1.4B` dense ladder + Document-in-Prompt Oracle & BM25 Text-RAG ceilings):**
  - `275M` (`3.17G`): LM ppl `30.74`, HP F1 `0.1336` (BM25 `0.3310`, Oracle `0.3726`), BIRD F1 `0.3960` (Oracle `0.3931`), SQLGym F1 `0.4868` (Oracle `0.4708`), Tools EM `40.62%` (Oracle `37.50%`, BM25 `15.62%`).
  - `450M` (`4.09G`): LM ppl `26.73`, HP F1 `0.1763` (Oracle `0.5172`), BIRD F1 `0.4388`, SQLGym F1 `0.4872`, Tools EM `43.75%`.
  - `810M` (`6.19G`): LM ppl `23.02`, HP F1 `0.1878` (Oracle `0.4196`), BIRD F1 `0.4136`, SQLGym F1 `0.4884`, Tools EM `46.88%`.
  - `1.4B` (`9.44G`): LM ppl `20.12`, HP F1 `0.1679` (Oracle `0.4926`), BIRD F1 `0.3962`, SQLGym F1 `0.4983`, Tools EM `53.12%`.
  - **Equivalent Dense Parameter Multipliers (`olmicro-275m + 1.51B INT4` vs ladder):** `AgentTraj-L Tools ans_nll = 2.89× (793M)`, `Tools EM = 1.63× (449M)` (`116.7%` of 275M Oracle ceiling), `SQLGym F1 = 1.45× (397M)` (`103.5%` of 275M Oracle ceiling), `BIRD F1 = 99.6%` of 275M Oracle ceiling, `HotpotQA F1 = 40.0%` of 275M Oracle ceiling (`0.1492` vs `0.3310` BM25), `LM val_nll = 1.03× (282M)`.
- **Frozen-Backbone Counterfactual Swap & Capacity Scoreboard (`autoresearch/results/olmicro275m_kb_scoreboard_frozen_400.json`, `--unfreeze-mode none`, `400` steps, `peak=16.8G`, `N=10..5,000`):**
  - On zero-prior synthetic vault codes + weight-contradicting overrides: `blank_kb` `ans_nll = 6.7183 / EM = 0.0%`; `oracle_in_prompt` & `bm25_rag` `ans_nll = 0.43–0.52 / EM = 60.0–81.3%`; `two_speed` dropped `ans_nll` by **`-3.94` nats** (`6.718 → 2.779`) and achieved **`100.0%` `"NONE"` abstention**, **yet exact recall remained `0.0%`** across `N=10..5,000` and swap-following (`swap_follow_em = 0.0%`).
  - **Root cause exposed:** Layer-3 local-token keys (`"...Vault-X is"` vs `"...Vault-X?\nAnswer:"`) are dominated by the trailing token, so queries retrieved genuine values from the episode's pool attached to the *wrong* entity (`"Zentir"`, `"QAB-202"`). Proves NLL alone cannot validate exact factual recall; sharp entity-bound contrastive key-query alignment + high-temperature slot attention (`scale >= 12`) is the #1 next architectural lever.

### 11. Breakthrough: Post-Full-Attention Asymmetric `UnifiedKeySpace`, InfoNCE & Two-Path Architectural Split (Jan 1, 2027)
Promoted `UnifiedKeySpace`, `retrieval_infonce_loss`, `ExactKVBank`, and `FP32SparseDeltaMetaKB` into first-class `src/lattice_memory/episodic.py` (reused directly by `bench/`, `chunky`, and `natlang`), fixing all 4 root causes exposed by the v1 scoreboard:
1. **Post-full-attention key tap (`query_layer = 4`):** Moved key extraction *after* `olmicro-275m`'s first global softmax attention layer (`layer 4`) instead of pre-global recurrent `layer 3`.
2. **Causal context-binding + zero-init asymmetric adapters (`UnifiedKeySpace`):** Shared strictly-causal `_bind_context` + zero-init `write_adapter` / `read_adapter` preserve exact `step-0 cos = 1.000` while letting document phrasing (`"...Vault-X is"`) and question phrasing (`"...Vault-X?\nAnswer:"`) separate cleanly.
3. **Direct entity-bound multi-positive InfoNCE (`tau=16.0`) + absent-query repulsion (`margin=0.20`)** + sharpened `cos.clamp(0,1)^2` / `score_scale = 6.0` slot contrast + strict gold-document provenance (`doc_ids`: `doc_hit@1/@K`, `strict_tok_recall@1/@K`).
4. **Direct kNN-LM verbatim copy head (`ExactKVBank.knn_interpolate_logits`):** Isolates exact retrieval from continuous vector-to-token decoding.

- **Receipt A — Frozen-Backbone Counterfactual Swap & Capacity Breakthrough ([`olmicro275m_kb_scoreboard_v3_frozen_400.json`](results/olmicro275m_kb_scoreboard_v3_frozen_400.json), `--unfreeze-mode none`, `400` steps, `peak=16.77 GiB`):**
  - **Strict Gold-Document Retrieval (zero wrong-doc credit):** `N=10`: **`100.0% top-1 / 100.0% @32`**, `N=50`: **`96.7% / 100.0%`**, `N=200`: **`90.6% / 100.0%`**, `N=1,000`: **`79.4% / 99.4%`**, `N=5,000` (`78,576` entries): **`64.3% / 98.1%`**.
  - **Exact Recall (`knn_lm_copy` beats `oracle_in_prompt` on a 100% frozen backbone!):**
    - `N=10`: **`90.0%` EM (`ans_nll 0.348`)** vs `60.0%` `oracle_in_prompt` and `0.0%` `blank_kb`!
    - `N=50`: **`84.4%` EM (`ans_nll 0.604`)** vs `43.8%` `oracle_in_prompt`!
    - `N=200`: **`50.0%` EM** vs `15.6%` `oracle_in_prompt`!
    - `N=1,000 / 5,000`: `6.3% / 3.1%` with `top_k=32, temp=16` (subsequently tightened to `top_k=8, temp=32.0` so distractors cannot outvote the #1 hit).
  - **Counterfactual Swap A → B (`N=50`):** **`81.3%` Set A → `71.9%` exact swap-following on Set B with `0.0%` stale answers!**
  - **Controlled Negative Result (`exact_kv_only`, `lattice_only`, `two_speed`):** Continuous 5-channel decoding remained `0.0%` EM even with `100%` strict gold-doc `top-1` retrieval, proving zero-prior opaque strings need direct token/native-KV copy rather than compressed continuous decoding.

- **Receipt B — 100% Frozen-Backbone Real-World Multi-Domain Eval ([`olmicro275m_frozen_knn_infonce_600.json`](results/olmicro275m_frozen_knn_infonce_600.json), `--unfreeze-mode none`, ZERO backbone updates, `600` steps, `parity=0.00e+00`, `peak=17.66 GiB`, `n=80` evals / `64` gen):**
  - **Unseen-DB `BIRD-SQL` (`kb_on`):** **`F1 = 0.4603 / sql_tok_f1 = 0.4556`** (`ans_nll 1.6145` vs `2.1142` vanilla `0.2666 / 0.2688`, **`+19.4 pp`**) — **beating EVERY 1,000-step fine-tuned dense model in `olmicro_dense_ladder_1000.json` up to `1.4B` (`0.396–0.439`) AND `275M` Oracle-in-Prompt (`0.3931`) with ZERO backbone weight updates!**
  - **Unseen `AgentTraj-L Tools` (`kb_on`, 7.5 KB tool manual in KB only):** **`EM = 40.62% / F1 = 86.24% / tool_name_acc = 64.06%`** (`ans_nll 0.1708` vs `4.4873` vanilla `0.0% / 9.03% / 0.0%`, **`-4.32` nats**), new best F1 and tool-name accuracy; strict gold-doc **`doc_hit@32 = 99.6%` / `strict_tok_recall@1 = 62.2%` / `@32 = 98.7%`**.
  - **Unseen `SQLGym` (`kb_on`):** **`F1 = 0.4740 / sql_tok_f1 = 0.4831`** (`ans_nll 1.5945` vs `2.3975` vanilla `0.1198 / 0.1252`), matching `275M` Oracle-in-Prompt (`0.4708`); strict gold-doc `doc_hit@32 = 85.7%` / `strict_tok_recall@32 = 60.9%`.
  - **Unseen `HotpotQA` (`kb_on`, `33,854` exact entries):** **`EM = 9.38%` (`6×` vanilla `1.56%`) / `F1 = 0.1424` (`2×` vanilla `0.0702`, beating 1,000-step fine-tuned `275M` dense `0.1336`)**, `ans_nll 2.5444` vs `4.5494` vanilla (`-2.005` nats); strict gold-doc **`write_coverage = 99.52%`, `doc_hit@1 = 36.84%`, `doc_hit@32 = 86.12%`, `strict_tok_recall@1 = 25.48%`, `strict_tok_recall@32 = 62.50%`**.
  - **Critical Contrast (`knn_lm_copy` on real synthesis tasks):** Raw uncalibrated `knn_lm_copy` blended onto `blank_kb` logits scored `0.0% EM / 0.00–0.02 F1` on real SQL/Tools/QA (where `write_coverage` for synthesized SQL syntax is `16–21%` and `strict_tok_recall@1` is `13–25%`), whereas wide neural KB channels (`kb_on`) powered by the *same* post-`full_attn` InfoNCE keys soared to `46.0% BIRD / 47.4% SQLGym / 86.2% Tools F1` (**4 of 5 channels strictly positive in LOO**: `ffn_hyperlora +0.420`, `kv_edits +0.016`, `prefix_kv +0.013`, `mtr +0.006`).
  - **Unifying Architecture Takeaway:** Wide neural KB channels (`ffn_hyperlora`, `prefix_kv`, `kv_edits`, `control_vectors`, `mtr`) fed by Two-Speed `(Lattice + ExactKV)` + post-`full_attn` asymmetric InfoNCE `UnifiedKeySpace` + `score_scale=6.0` drive **synthesis, schema grounding, tool calling, and continual consolidation** (beating fine-tuned `1.4B` dense while 100% frozen), while **high-confidence gated kNN-LM / native-KV copy** (layered *on top of* `kb_on`, never replacing it) supplies **zero-prior exact verbatim recall** (`90.0%` EM, `71.9%` swap-following).

### 12. Unified `HybridCopyGate`, Lifelong Updates, Multi-Session Aggregation & Zero-Drift Frozen LM (Jan 1, 2027)
Implemented a 6-parameter differentiable `HybridCopyGate` (`src/lattice_memory/episodic.py`) layered **on top of** full 5-channel `kb_on` logits (exact `0.00e+00` empty-bank parity, `top_k=8, temp=32.0`) plus key-superseding `ExactKVBank.append_entries(..., overwrite=True)` and evaluated on 100% frozen `allenai/olmicro-275m-base` (`--unfreeze-mode none`):

- **Receipt A — 6-Phase Frozen Counterfactual, Capacity, Interference, Lifelong Update & Multi-Session Scoreboard ([`olmicro275m_kb_scoreboard_v4_hybrid_240.json`](results/olmicro275m_kb_scoreboard_v4_hybrid_240.json), `240` steps, `peak=16.94 GiB`):**
  - **Capacity Curve (`N = 10` to `N = 5,000` facts / `78,576` stored tokens):**
    - `N=10 / 50 / 200 / 1,000`: **`100.0%` strict `doc@1 / tok@1`**, **`100.0%` `hybrid_copy` EM** (`ans_nll 0.086–0.193`), **`100.0%` `"NONE"` abstention** (beating `oracle_in_prompt` `60.0% / 43.8% / 15.6% / 25.0%` by up to `6.4×`!).
    - `N=5,000` (`78,576` tokens): **`99.36%` strict `doc@1 / tok@1` (`100.0% @32`)**, **`87.5%` `hybrid_copy` EM / `96.88%` `knn_lm_copy` EM**, **`100.0%` abstention** (vs `43.8%` `oracle_in_prompt`).
  - **Counterfactual Swap A → B (`N=50`):** **`100.0% → 100.0%` exact swap-following (`0.0%` stale, `ans_nll 0.118`)**.
  - **Interference Retention (`+0 → +2,000` appended distractors, zero wipe):** `hybrid_copy` **`100.0% → 96.9% (+100) → 93.8% (+500) → 90.6% (+2,000)`**; `knn_lm_copy` **`100.0%` across all levels**.
  - **Lifelong Fact Updates (25/50 facts overwritten in-place via `overwrite=True`, zero wipe):** **`100.0%` new EM, `0.0%` stale EM, `100.0%` unchanged retained EM**.
  - **Multi-Session Majority Aggregation (24 users × 12 noisy sessions, 75% majority):** `knn_lm_copy` hit **`100.0%` EM** vs `4.2%` `bm25_top1_in_prompt`; exposed that slot-level `margin = peak_cos - rest_cos.mean()` drops to `0.0` when repeated sessions share the same entity (`hybrid_copy = 0.0%`), immediately fixed in `HybridCopyGate` via token-level consensus peak mass `p_knn.amax(dim=-1)` (verified by unit test).

- **Receipt B — 100% Frozen 2-Stage + `HybridCopyGate` + Mixed LM/QA Real Eval ([`olmicro275m_frozen_hybrid_2stage_600.json`](results/olmicro275m_frozen_hybrid_2stage_600.json), `600` steps, `parity=0.00e+00`, `peak=18.07 GiB`):**
  - **General LM Drift Eliminated (beats vanilla pretrained `olmicro-275m` with 0 backbone updates!):** `general_lm kb_on = 3.4066 nll (ppl 30.16)` vs `blank_kb / vanilla = 3.4176 (ppl 30.50)` (`-0.34` PPL, fixing the `40.54` ppl drift from `--qa-only-steps`!).
  - **`hybrid_copy` preserves full neural synthesis (zero syntax corruption vs raw `knn_lm_copy`'s `0.006–0.048` collapse!):**
    - `BIRD-SQL` (unseen DBs): **`F1 = 0.4600` (`kb_on 0.4612`, new frozen best!) / `sql_tok_f1 = 0.4464`**, beating every 1,000-step fine-tuned dense model up to `1.4B` (`0.396–0.439`) and `275M` Oracle (`0.393`).
    - `SQLGym` (unseen DBs): **`F1 = 0.4776` (`kb_on 0.4776`, new frozen best!) / `sql_tok_f1 = 0.4840`**, beating `275M` Oracle (`0.471`).
    - `AgentTraj-L Tools`: **`EM = 34.38% / F1 = 82.27% / tool_name_acc = 57.81%`** (exact parity with `kb_on`).
    - `HotpotQA`: `F1 = 0.0999` (`kb_on 0.1107`, `doc_hit@1 = 13.4%` with 400 QA steps + unsupervised Stage-1 hop query vs `36.8%` with 600 QA steps — directly identifying **Stage-1 hop-2 InfoNCE supervision + coarse passage-level pre-filtering** as the cleanest next lever for multi-hop `HotpotQA`).

### 2027-01-02 — Zero-Leakage Hard-Memory Suite (`LongMemEval` + `MuSiQue` + `HotpotQA` + `Eviction Wall`) & Correlational Contextual Retrieval Progression

All 4 matched runs use 100%-frozen `allenai/olmicro-275m-base` (`--unfreeze-mode none`, `read_stages=2`, `1.51B` INT4 memory, `600` steps, `seed=42`, `skip=0`), Union-Find zero-overlap `LongMemEval` (`1,911` session chunks / `265,529` exact entries), shuffled 2/3/4-hop `MuSiQue` (`748` docs / `78,387` entries), `HotpotQA` (`320` docs / `33,854` entries), disjoint `val_lm`, and strictly unsupervised raw-doc `Eviction Wall` consolidation:

- **Arm A (Clean Baseline):** `autoresearch/results/olmicro275m_hard_ab_clean_base_600.json` (`1,444 ms/step`, `18.52 GiB`)
  - LongMemEval: `kb_on F1 = 0.1771 / EM = 6.25%` (`doc@1 = 20.1%`, `doc@K = 56.3%`, beats `blank 0.1014`, `bm25 0.0985`, `oracle 0.0942`), `hybrid_copy F1 = 0.0867` (over-fired on 265K pool).
  - HotpotQA: `kb_on F1 = 0.1223 / EM = 7.81%` (`doc@1 = 41.9%`, `doc@K = 87.1%`), `hybrid_copy = 0.0659`.
  - MuSiQue: `kb_on F1 = 0.0281` (`doc@1 = 15.8%`, `doc@K = 61.2%`), `hybrid_copy = 0.0133`.
  - Eviction Wall: `consolidated_lattice_delta = -0.4823` nats.
- **Arm B (Unanchored Value-Space `WalkTrajectoryDeltaNet`):** `autoresearch/results/olmicro275m_hard_ab_clean_cursor_600.json` (`1,726 ms/step`, `18.30 GiB`)
  - Regressed `doc@1` across all 3 benchmarks (`-2.9` to `-11.5` pp) because adding a randomly initialized `2048 -> 512` delta to all 4 query heads perturbed canonical `q_0`, though it already lifted LongMemEval `knowledge-update` (`+7.2` F1) and `multi-session` (`+5.2` F1).
- **Run C (`contrast_margin` `HybridCopyGate` + `KeyEchoCodec` + Surprisal-Write + Stale 16K `NegativeKeyQueue`):** `autoresearch/results/olmicro275m_hard_v2_contextual_levers_600.json` (`1,376 ms/step`, `16.04 GiB`)
  - Proved `contrast_margin` `HybridCopyGate` (`+9.02` F1 on HotpotQA `0.1561`, `+7.31` F1 on LongMemEval `0.1598`, `+2.01` F1 on MuSiQue `0.0334` — zero degradation vs `kb_on`!) and `KeyEchoCodec` + surprisal-guided writing (flipped zero-leak Eviction Wall positive to `+0.1501` nats!).
  - Exposed stale detached `NegativeKeyQueue` (no momentum encoder) collapsing InfoNCE `doc@1` to `2.4%–5.3%`.
- **Run D (Full Correlational Contextual Retrieval — Mean-Centered `CausalDocMomentum` + Rocchio PRF `k_prf` & Same-Doc Successor `k_next` Anchor-Preserving `WalkTrajectoryDeltaNet` + Bidirectional/Inverse-Causal Write-Key Mask + Two-Speed Suffix Hindsight + `KeyEchoCodec` + Surprisal + `contrast_margin` `HybridCopyGate`, Zero Stale Queue):** `autoresearch/results/olmicro275m_hard_v3_correlational_warmstart_600.json` (`1,630 ms/step`, `17.44 GiB`)
  - **LongMemEval (`1,911` chunks / `265K` entries):** `doc@1` jumped **`20.1% -> 27.0%` (`+6.9` pp / `+34.5%` rel)**, `doc@K` **`56.3% -> 62.8%` (`+6.5` pp)**, `EM` jumped **`6.25% -> 9.38%` (`+50%`, vs `0.0%` blank/bm25/oracle)**, `knowledge-update` **`2.0×` (`0.071 -> 0.143`)**, `multi-session` **`4.1×` (`0.017 -> 0.069`)**, `single-session-user` held **`0.267`** (`0.0` regression!), `hybrid_copy` **`+6.55` F1 / `-0.459` nats** (`0.087 -> 0.152`, `EM 9.38%`).
  - **HotpotQA (`320` docs):** `kb_on F1 = 0.1522 / EM = 10.94%` (`+2.99` F1, beats `oracle 0.1468`), `hybrid_copy F1 = 0.1496 / EM = 9.38% / NLL = 2.416` (`+8.37` F1, `-0.285` nats, beats both `kb_on` and `oracle` NLL!).
  - **MuSiQue (`748` docs):** First non-zero `3hop1` (`0.0237`) and `4hop3` (`0.0370`) answers; `hybrid_copy NLL = 2.981` (`-0.477` nats over Arm A).
  - **Zero-Leak Eviction Wall:** Positive `consolidated_lattice_delta = +0.0593` nats (vs Arm A `-0.4823`).
- **Run E (3-Stage Diagnostic — `read_stages=3` after `[6, 8]`, `doc_evidence=None` at Stage > 0, Bridge-Token Stage-0 Supervision, `1,200` steps):** `autoresearch/results/olmicro275m_hard_v4_multihop_eviction_1200.json` (`1,957 ms/step`, `18.62 GiB`)
  - LongMemEval `kb_on F1` jumped to `0.2474` (`knowledge-update 0.2857` EM, `temporal-reasoning 0.4903` F1, `nll 1.891`), **but** exposed two exact regressions: dropping `doc_evidence` at Stage > 0 + moving the final stage to frozen layer 8 (4 DeltaNet layers past `query_layer=4`) cut `doc@1` across all 3 suites (`LME 0.270 -> 0.191`, `HotpotQA 0.356 -> 0.162`, `MuSiQue 0.140 -> 0.063`), and a 40s diagnostic showed `d=8` already held `v_cos = 0.965–0.986` on 800 INT4 facts while linear `scores_lat` (`0.37` at `d=8` vs `1.00` at collided `d=2`) drowned clean deep cells.
- **Run F (Presence-Saturated `KeyEchoCodec(echo_floor=0.35)` + `tanh(4*score)` + Live `copy_scale=0.15` + Deep `d=6..8` Slot Priors + Format-Prior-Free Swap-Controlled Eviction Wall, `800` steps):** `autoresearch/results/olmicro275m_hard_v5_bridge_speed1_800.json` (`1,507 ms/step`, `18.08 GiB`)
  - LongMemEval: `kb_on F1 = 0.1902` (`nll 2.034`), `hybrid_copy F1 = 0.1600` (`+7.33` over Arm A); HotpotQA Stage-0 `doc@1 = 0.4006`; General LM `27.17` ppl.
  - **First-ever Speed-1 Eviction Wall win over `exact_evicted` BOTH zero-shot & INT4** (`lattice_before 3.416`, `lattice_int4 3.380` vs `exact_evicted 3.440`) with positive swap-reliance gap (`+0.0332` nats consolidated, `-0.0033` zero-shot), exposing that `memory.router` at `0.15×` LR lacked direct simplex-cell alignment (`router(q_read) -> router(k_write)`).
- **Run G (Proven `v6` Default Stack — Direct Simplex-Router Alignment `router_align_weight=0.50` + `memory.router` at `1.0×` LR + Full Stage-0 `UnifiedKeySpace`/`CausalDocMomentum` + Sharp Stage-1 Final-Hop Focus + Presence-Saturated `KeyEchoCodec(echo_floor=0.35)`, `800` steps):** `autoresearch/results/olmicro275m_hard_v6_router_align_800.json` (`1,500 ms/step`, `17.73 GiB`)
  - **First-ever positive Stage 0 → Stage 1 multi-hop `doc@1` lift on BOTH multi-hop suites:** HotpotQA `s0 0.3365 -> fin 0.3654` (`+2.9 pp`, `doc@K = 0.8284`, `tok@K = 0.4719`); MuSiQue `s0 0.1209 -> fin 0.1360` (`+1.5 pp`, `tok@K = 0.2744`, all-time best `hybrid_copy NLL = 2.9428`, `kb_on NLL = 2.9668`, `2hop EM = 6.67%`).
  - **7.7× larger format-prior-free Speed-1 Eviction Wall swap-reliance gap & first-ever positive zero-shot swap reliance:** `zero_shot_swap_reliance_gap_nll = +0.0271` nats (vs Run F `-0.0033`); `consolidated_swap_reliance_gap_nll = +0.2545` nats (vs Run F `+0.0332`, strictly unsupervised raw-doc adaptation, INT4 `3.5162` beating FP32 `3.5282`!).
  - **First-ever General LM `echo_nll` beating `blank_kb` on frozen `olmicro-275m`:** `echo_nll = 4.7111` vs `blank_kb 4.7464` (`-0.0353` nats on repeated/rare corpus tokens!).
  - **All-time high LongMemEval `hybrid_copy`:** `F1 = 0.1734 / EM = 9.38% / NLL = 2.0840` (`+8.67` F1 over Arm A `0.0867`, exceeding `kb_on 0.1710`!).
  - **Promoted as the breaking default across `lattice-memory`, `chunky`, and `natlang`.**
