# NanoLattice Showcase & Iteration Bench (`bench/`)

A clean, self-contained, hackable **NanoChat-inspired showcase and iteration bench** for `werg/lattice-memory`.

Every comparison arm shares the **exact same 2026 `karpathy/nanochat` leaderboard backbone** (`bench/nano_lm.py`):
- Per-layer `resid_lambdas` (init `1.0`) and `x0_lambdas` (init `0.1`) blending `x0` into every layer (own AdamW param group),
- Alternating-layer gated `value_embeds` (`2 * sigmoid(ve_gate(x)) * ve`),
- Parameter-free `rms_norm`, QK-Norm, RoPE, GQA, alternating sliding-window / global causal attention (`SSSL`, last layer always global),
- ReLU² MLP (`F.relu(x).square()`), untied `wte` / `lm_head`, zero-init `c_proj` / `lm_head`, logit softcap `15 * tanh(logits / 15)`,
- **Muon** (quintic Newton-Schulz orthogonalized momentum) on 2D hidden matrices + **AdamW** on embeddings, `lm_head`, `value_embeds`, `resid_lambdas`/`x0_lambdas`, and KB/router projections, with trapezoidal warmup + linear warmdown.

## Module Layout

- [`bench/nano_lm.py`](nano_lm.py) — 2026 NanoChat tiny Transformer backbone (`micro`, `tiny`, `small`, `nanochat-small`, `medium` / `nanochat-d12`), 5-channel KB injection hooks, and `MuonAdamW`.
- [`bench/baselines.py`](baselines.py) — Head-to-head comparison arms on the exact same backbone:
  - `NoKBModel`: Dense 2026 NanoChat baseline.
  - `EngramBaseline`: DeepSeek Conditional Memory style O(1) multi-head hashed bigram + trigram table lookup with context-aware sigmoid gating + causal depthwise conv1d.
  - `ProductKeyBaseline`: Meta FAIR Memory Layers at Scale style flat 2-factor (`sqrt(C) x sqrt(C)`) product-key top-k lookup with SwiGLU-gated value sum.
  - `NanoLatticeModel`: Full `werg/lattice-memory` (`DifferentiableLatticeMemory`, `k=16` consecutive DAG, state-conditioned residual `SharedSimplexRouter`, `Q=4` `MultiQueryLatticeProjector`, rich `Q * (L + P)` slots, **all 5 injection channels** — Direct KV prefix, pre-RoPE KV edits, FFN HyperLoRA, full-lattice control vectors, and post-`final_norm` FWEM uncertainty-gated Memory-Token Reader — with note-count sink normalization and trainable `LatticeSourceWriter` MLP).
- [`bench/tasks.py`](tasks.py) — 4-domain offline benchmark (**Domain A** Science, **Domain B** API Specs, **Domain C** True 2-Document Multi-Hop `entity -> guild` + separate `guild -> protocol`, **Domain D** Procedural / API Rule Externalization with novel runtime inputs stressing FFN HyperLoRA & Control Vectors) with strict train/eval paraphrase separation + unseen Hot-Swap, Seesaw, Disjoint Expert A/B, High-Conflict 50%-Shared-Entity Expert A/B, and Disjoint Merger Training splits.
- [`bench/text_shards.py`](text_shards.py) — Real pretraining text & BPE shard loader (`tiktoken` `gpt2`/`cl100k_base`/`o200k_base`, headered `nanochat`/`modded-nanogpt` `.bin`, `.parquet`, `.npy`, `.pt`, `.jsonl`, `.txt`), 1-shard HuggingFace fetcher (`--hf-dataset climbmix|fineweb-edu`), persistent rolling corpus KB ingestion, Bits-per-Byte (BPB), and **Long-Tail / Rare-Entity Recall** evaluation.
- [`bench/run_showcase.py`](run_showcase.py) — Complete 5-part runner (Head-to-Head + per-domain breakdown, Counterfactual `fact_swap` + `0 -> 0` blank check, Leave-One-Channel-Out 5-channel ablation, 2-Phase Seesaw cycle, Disjoint + High-Conflict Opaque Merge with trained `ResidualLatticeMerger`) outputting Markdown tables and `--out-json`.
- [`bench/pareto_sweep.py`](pareto_sweep.py) — Iso-Active-Param / Equivalent-Dense-Size Pareto Sweep comparing the dense 2026 NanoChat frontier (`micro` -> `tiny` -> `small` -> `nanochat-d12`) against `NanoLattice` (`100M` / `1.13B int4` / `10B+ mmap-int4`) on `4k–50k` facts and computing the headline **Equivalent Dense Parameter Multiplier**.
- [`bench/hindsight.py`](hindsight.py) & [`bench/capability_frontier.py`](capability_frontier.py) — True **reverse-causal suffix hindsight** (`k_c >= q_c`, exact `0.0` prefix leak, strictly `use_suffix=False` at ingestion/eval; legacy oracle-hint/shortcut write-back removed) + Anchored Seesaw direct-KB updates.
- [`bench/agent_v2.py`](agent_v2.py) — Non-cheatable executable Agent v2 suite (live in-memory `sqlite3`, compositional Python `exec()`, 100% disjoint 3-hop bridges, 14-token mock tool runtime) with phrasing-balanced splits, `--distractors 64`, and `--exact-kv-top-k`.
- [`bench/real_general_eval.py`](real_general_eval.py) — Real GPT-2 BPE multi-domain benchmark (`ClimbMix` + `FineMath` + `OpenCoder` + `HotpotQA` + `SQuAD v2` + unseen-`db_id` `BIRD-SQL`) comparing `NoKB` (`tiny`/`small`/`medium-d12`) vs unified shared-backbone `NanoLattice` (`753M–1.51B INT4`, Two-Speed `ExactKVBank`, `AR` vs `R=1/2/4` parallel chunk drafting, 5-channel ablations, frozen-backbone continual sparse-KB meta-learning).
- [`bench/omnideberta_lattice.py`](omnideberta_lattice.py), [`bench/agent_datasets.py`](agent_datasets.py) & [`bench/run_omnideberta_eval.py`](run_omnideberta_eval.py) — Pretrained Apache-2.0 **`knowledgator/OmniDeBERTa-300M-A115M-Base`** (`115M` text-active, 16 full-attention layers shared via `--writer-depth full`) + Two-Speed `1.51B INT4` writable KB, `UnifiedKeySpace` (single canonical write/read key space at matched `query_layer` depth), all 5 wide injection channels (ReZero `init_gate=0.0`, `--channel-norm-mode inv_sqrt_active`), `--kb-query-scope draft_only` (`5.6×` faster, `8.0 GiB` peak), single-token `[UNUSED0]` abstention, exact `O(W)` prefix KV caching (`use_prefix_kv_cache=True`), `SoftDraftCarry` + loop-0 KB reuse, rolling multi-chunk generation, automatic `NATLANG_CUDA_MEMORY_GB` capping, iso-step dense control, and zero-leak multi-turn coding/tool/SWE evaluation.
- [`bench/olmicro_lattice.py`](olmicro_lattice.py) & [`bench/run_olmicro_eval.py`](run_olmicro_eval.py) — Pretrained Apache-2.0 **`allenai/olmicro-275m-base`** (Nov 2026 hybrid Gated DeltaNet + NoPE full attention at layers `4, 9`) + Two-Speed `1.51B INT4` writable KB, `UnifiedKeySpace`, all 5 wide injection channels, exact reverse-chunk suffix hindsight (`0.0` prefix leak), native `OlmicroDynamicCache` AR generation, isolated lattice meta-KB eval, and iso-step dense control.

## Quick Start

### 1. Live GPU Showcase (~2 Minutes on GB10, All 5 Parts)

```bash
python -m bench.run_showcase \
  --preset tiny \
  --device cuda \
  --steps 350 \
  --out-json /tmp/nanolattice_showcase.json
```

### 2. Fast CPU Smoke (~15s)

```bash
python -m bench.run_showcase --preset micro --device cpu --steps 60
```

### 3. Scale External Lattice Memory to `1B–10B+` Parameters (`int4` + Optional Tiered Disk `mmap`)

Because `DifferentiableLatticeMemory` stores contiguous exact dense tables (`bf16`/`int8`/`int4` + tiered `mmap`) with zero hashing and `train_nanolattice_model` runs true online Seesaw co-training (`SparseNodeRMSUpdater` + value supervision + periodic writer catch-up & 2-pass rebuild), you can scale external stored memory beyond **1.13B parameters** (`735,454` nodes × `1536` dim = `1.13B` params, **~565 MB in INT4!**) directly from the CLI:

```bash
python -m bench.run_showcase \
  --preset small \
  --device cuda \
  --mem-depths 2,3,4,5,6,7,8 \
  --key-dim 256 \
  --value-dim 1536 \
  --num-paths 16 \
  --step-top-k 3 \
  --hyper-lora-rank 32 \
  --mem-dtype int4 \
  --n-train-facts 4096 \
  --steps 300 \
  --skip-baselines
```

### 4. Real Pretraining Text & BPE Shard Mode (NVIDIA ClimbMix / FineWeb-Edu + Rolling Corpus KB)

Pass `--hf-dataset climbmix` or `--hf-dataset fineweb-edu` (downloads 1 real pretraining parquet shard via `huggingface_hub` and caches it locally) or `--text-file` with any `.parquet`, `.jsonl`, `.txt`, `.npy`, `.pt`, or headered `nanochat` / `modded-nanogpt` `.bin` shard. Reports held-out **Val NLL**, **Val PPL**, **Bits-per-Byte (BPB)**, and **Long-Tail Rare-Entity Recall NLL** with a persistent multi-thousand-chunk rolling corpus KB:

```bash
python -m bench.run_showcase \
  --preset tiny \
  --device cuda \
  --hf-dataset fineweb-edu \
  --tokenizer gpt2 \
  --compact-vocab \
  --max-tokens 300000 \
  --corpus-chunks 512 \
  --steps 250 \
  --out-json /tmp/nanolattice_fineweb_bpe.json
```

### 5. Iso-Active-Param / Equivalent-Dense-Size Pareto Sweep (`bench.pareto_sweep`)

Compare the dense 2026 NanoChat frontier (`micro` -> `tiny` -> `small` -> `nanochat-d12`) against `NanoLattice` (`125M` / `1.13B int4` / `10B+ mmap-int4`) on `4k–50k` facts where dense models hit a hard parametric capacity wall, fitting a dense log-linear scaling law to compute the headline **Equivalent Dense Parameter Multiplier**:

```bash
# Quick ~3-5 min GPU Pareto sweep on 4,096 facts
python -m bench.pareto_sweep \
  --mode quick \
  --device cuda \
  --n-train-facts 4096 \
  --steps 300 \
  --out-json /tmp/pareto_quick.json

# Full 10k-50k fact sweep including nanochat-d12 (85M active) and 10B+ disk-mmap NanoLattice
python -m bench.pareto_sweep \
  --mode full \
  --device cuda \
  --n-train-facts 16384 \
  --mmap-dir /tmp/pareto_mmap_10b \
  --steps 400 \
  --out-json /tmp/pareto_full.json
```

## Iterating Quickly on KB Architectures

- Use `--skip-baselines` to iterate on `NanoLattice` alone in ~20 seconds.
- Tune `--num-queries` (`Q=1..8`), `--hyper-lora-rank` (`16..32`), `--mem-depths`, `--value-dim`, and `--mem-dtype` (`fp32|bf16|fp16|int8|int4`) from the command line while holding the 2026 NanoChat backbone and evaluation splits fixed.
- Run the unit test suite (`tests/test_bench_showcase.py`) to verify all 4 injection channel gradients, `0 -> 0` blank abstention, `fact_swap` sensitivity, Seesaw `O(U)` rollback + regeneration, and Opaque DAG Merge invariants after any edit.


### 6. Pretrained `allenai/olmicro` Two-Speed KB, Dense Ladder & Counterfactual Scoreboard

- **First-Class Episodic Primitives (`src/lattice_memory/episodic.py`):** Exports `UnifiedKeySpace` (shared causal `_bind_context` + zero-init asymmetric `write_adapter`/`read_adapter`, step-0 `cos=1.000`), `retrieval_infonce_loss` (static-shape XLA/TPU-safe multi-positive InfoNCE + absent repulsion), `ExactKVBank` (sharpened `cos.clamp(0,1)^2`, `doc_ids` strict gold-doc recall, `knn_interpolate_logits`), and `FP32SparseDeltaMetaKB` (persistent FP32 sparse delta overlay + single-shot INT4 consolidation) as ONE shared implementation across `bench/`, `chunky`, and `natlang`.
- **Two-Speed `olmicro-275m` + `1.51B INT4` + `FP32SparseDeltaMetaKB` (`bench.run_olmicro_eval`):** Runs full verbatim `ExactKVBank` (`--exact-salience-top-k 0`) + graded lattice (`--kv-salience-top-k 48`), post-`full_attn` `query_layer=4`, asymmetric `UnifiedKeySpace`, `--infonce-weight`, strict gold-document `doc_hit@1/@K` & `strict_tok_recall@1/@K`, `knn_lm_copy`, 5-channel LOO, and FP32 sparse delta meta-KB + INT4 consolidation.
- **Matched Dense `olmicro` Scaling Ladder + BM25/Oracle Ceilings (`bench.run_olmicro_ladder`):** Benchmarks `275M / 450M / 810M / 1.4B` with Document-in-Prompt Oracle and BM25 Text-RAG bars and computes Equivalent Dense Parameter Multipliers against any `--kb-receipt`.
- **Frozen-Backbone Counterfactual Swap & Capacity Scoreboard (`bench.run_kb_scoreboard`):** Zero-prior vault/override facts + `"NONE"` abstention, episodic write-then-read InfoNCE + swap-margin training (`--unfreeze-mode none`), `knn_lm_copy` vs `exact_kv_only` vs `lattice_only` vs `two_speed` decomposition, strict gold-doc recall, swap-following rate (`81.3% -> 71.9%`, `0%` stale), and capacity/interference curves (`N=10..5,000+`).
