#!/usr/bin/env bash
# Single-command reproducible runner for the werg/lattice-memory AutoResearch study.
# Executes all controlled experiments on a single workstation GPU (~35 min total).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${NATLANG_PYTHON:-python3}"
OUT_DIR="${REPO_ROOT}/autoresearch/results"
mkdir -p "${OUT_DIR}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${PYTHONPATH:-}"

echo "[1/7] 4-Domain Showcase + 5-Channel Ablation + Seesaw + Disjoint & High-Conflict ResidualLatticeMerger"
"${PY}" -m bench.run_showcase \
  --preset tiny --device cuda --steps 350 --batch-size 32 --n-train-facts 1024 \
  --residual-merger-steps 60 --out-json "${OUT_DIR}/showcase_4domain_merger_v2.json"

echo "[2/7] 1.13B INT4 External Memory Scaling (O(U) SparseLatticeOverlay + 5-Channel + Seesaw)"
"${PY}" -m bench.run_showcase \
  --preset tiny --device cuda --mem-depths 2,3,4,5,6,7,8 --key-dim 256 --value-dim 1536 \
  --num-paths 16 --step-top-k 3 --hyper-lora-rank 32 --mem-dtype int4 --steps 200 \
  --skip-baselines --out-json "${OUT_DIR}/nanolattice_1b_5ch_overlay.json"

echo "[3/7] Real Pretraining Text Benchmark #1 — FineWeb-Edu (GPT-2 BPE + 512-Chunk Rolling KB)"
"${PY}" -m bench.run_showcase \
  --preset tiny --device cuda --hf-dataset fineweb-edu --tokenizer gpt2 --compact-vocab \
  --max-tokens 300000 --corpus-chunks 512 --steps 250 --batch-size 32 \
  --out-json "${OUT_DIR}/showcase_climbmix_bpe.json"

echo "[4/7] Real Pretraining Text Benchmark #2 — NVIDIA ClimbMix (2026 NanoChat Distribution)"
"${PY}" -m bench.run_showcase \
  --preset tiny --device cuda --hf-dataset climbmix --tokenizer gpt2 --compact-vocab \
  --max-tokens 350000 --corpus-chunks 512 --steps 300 --batch-size 32 \
  --out-json "${OUT_DIR}/exp2_climbmix_bpe.json"

echo "[5/7] Executable Coding & Knowledge-Work Capability Frontier (tiny 4.5M + 31.4M KB, 2-Stage + Hindsight OPSD + Seesaw)"
"${PY}" -m bench.capability_frontier \
  --preset tiny --device cuda --rounds 4 --opsd-steps-per-round 150 --seesaw-steps-per-round 40 \
  --batch-size 32 --read-stages 2 --mem-depths 2,3,4,5,6,7 --value-dim 128 --mem-dtype bf16 \
  --n-train-tasks 1000 --n-eval-tasks 120 --n-transfer-tasks 80 --seed 42 \
  --out-json "${OUT_DIR}/exp1c_tiny_frontier.json"

echo "[6/7] Controlled Ablations: 1-Stage Read & No-Hindsight / No-Seesaw"
"${PY}" -m bench.capability_frontier \
  --preset tiny --device cuda --rounds 4 --opsd-steps-per-round 120 --seesaw-steps-per-round 40 \
  --batch-size 32 --read-stages 1 --mem-depths 2,3,4,5,6,7 --value-dim 128 --mem-dtype bf16 \
  --n-train-tasks 1000 --n-eval-tasks 120 --n-transfer-tasks 80 --seed 42 \
  --out-json "${OUT_DIR}/exp3a_1stage.json"

"${PY}" -m bench.capability_frontier \
  --preset tiny --device cuda --rounds 4 --opsd-steps-per-round 120 --seesaw-steps-per-round 0 \
  --no-hindsight --batch-size 32 --read-stages 2 --mem-depths 2,3,4,5,6,7 --value-dim 128 --mem-dtype bf16 \
  --n-train-tasks 1000 --n-eval-tasks 120 --n-transfer-tasks 80 --seed 42 \
  --out-json "${OUT_DIR}/exp3a_nohindsight.json"

echo "[7/7] Truly Tiny 807K Micro Backbone Beyond Parametric Wall (1,000 Executable Tasks)"
"${PY}" -m bench.capability_frontier \
  --preset micro --device cuda --rounds 4 --opsd-steps-per-round 150 --seesaw-steps-per-round 40 \
  --batch-size 32 --read-stages 2 --mem-depths 2,3,4,5,6,7 --value-dim 128 --mem-dtype bf16 \
  --n-train-tasks 1000 --n-eval-tasks 120 --n-transfer-tasks 80 --seed 42 \
  --out-json "${OUT_DIR}/exp3b_micro_beyond_wall.json"

echo "ALL AUTORESEARCH EXPERIMENTS COMPLETE. Results saved under ${OUT_DIR}."
