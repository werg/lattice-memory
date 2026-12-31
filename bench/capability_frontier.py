"""Tiny-Model + Giant-KB Capability Frontier & Plateau Bench (``bench.capability_frontier``).

Directly answers the core research question:
  *How far can we take a truly tiny active model (1M-10M active params) toward being a capable
  coding & knowledge-work agent just by leaning heavily into a large trained lattice knowledge base
  (2-stage iterative KB reads + Hindsight OPSD + Seesaw direct-node compute scaling), and WHERE
  does it eventually plateau?*

Evaluates 3 curves across increasing compute rounds (``R = 0 -> 1 -> 2 -> 4 -> 8+``) using genuine
autoregressive decoding + **executable Python & structured programmatic verifiers**:
1. **NoKB (Tiny Backbone Alone):** Dense 2026 NanoChat baseline without external memory.
2. **NanoLattice + Hindsight + Seesaw (Ours, 2-Stage Reads, Zero Hints in Prompt):** Same tiny
   active backbone leaning maximally into a large external lattice KB (`31M` / `125M` / `1.13B INT4`).
3. **Oracle-Hint Upper Bound (Same Tiny Backbone + Oracle Rule/Doc In-Context):** Directly measures
   the theoretical ceiling of that tiny active backbone so every remaining failure cleanly decomposes
   into **KB Retrieval/Capacity Headroom** vs **True Tiny-Backbone Reasoning Ceiling**!

Usage:
  # Fast ~3-4 min live GPU capability frontier sweep (5 compute rounds, tiny backbone + 125M KB)
  python -m bench.capability_frontier --preset tiny --device cuda --rounds 4 --out-json /tmp/frontier_tiny.json

  # Push a 1.13B INT4 KB with 8 hindsight+seesaw compute rounds
  python -m bench.capability_frontier --preset tiny --device cuda --mem-depths 2,3,4,5,6,7,8 \
    --value-dim 1536 --mem-dtype int4 --rounds 8 --out-json /tmp/frontier_1b.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import time
from typing import Any, Sequence

import torch

from bench.baselines import NanoLatticeModel, NoKBModel
from bench.hindsight import (
    HindsightTask,
    encode_corpus_docs,
    encode_task_batch,
    evaluate_frontier_tasks,
    run_hindsight_kb_round,
)
from bench.nano_lm import PRESETS, NanoLMConfig, build_muon_adamw, trapezoidal_lr_scale
from bench.run_showcase import _autocast_ctx, _fmt_params, _normalize_mem_dtype, _parse_depths, _resolve_device
from bench.tasks import BenchTokenizer
from lattice_memory import LatticeConfig

__all__ = [
    "CapabilityFrontierBenchmark",
    "build_arg_parser",
    "run_capability_frontier",
]

_MOD_A = [
    "auth", "bill", "cache", "cron", "data", "edge", "feed", "gate",
    "hash", "idx", "job", "kv", "log", "mesh", "node", "ops",
    "pay", "qps", "rate", "sync", "task", "uri", "vault", "wire",
]
_MOD_B = [
    "core", "svc", "lib", "api", "mgr", "ctl", "eng", "hub",
    "io", "net", "ops", "pro", "run", "sdk", "sys", "v2",
]
_TEAMS = [
    "atlas", "boreal", "cygnus", "delphi", "equinox", "foundry",
    "graviton", "horizon", "isomer", "janus", "kepler", "meridian",
    "nimbus", "obsidian", "prism", "quasar", "solstice", "zenith",
]
_TIERS = [f"tier_{i}" for i in range(1, 19)]
_ACTIONS = [
    "audit_7d", "audit_30d", "encrypt_90d", "purge_14d", "seal_365d", "mirror_60d",
    "vault_180d", "sign_24h", "redact_7d", "escrow_90d", "verify_12h", "rotate_30d",
    "freeze_14d", "backup_60d", "alert_1h", "quarantine_7d", "attest_90d", "shred_3d",
]
_TABLES = [
    "orders", "events", "invoices", "sessions", "metrics", "shipments",
    "tickets", "ledgers", "claims", "alerts", "builds", "payouts",
]
_COLS = ["amount", "latency", "retries", "bytes", "score", "units", "cost", "duration"]
_AGGS = ["SUM", "AVG", "MAX", "MIN", "COUNT"]
_FILTERS = ["ok", "warn", "err", "vip", "eu", "us", "ap", "beta"]
_POLICY_ACTIONS = [
    "allow_fast", "queue_review", "block_403", "escalate_l2",
    "throttle_429", "require_mfa", "redact_pii", "archive_cold",
]

# Reusable Python expression repair / API contract templates: (buggy_expr, fixed_expr, arg_spec, test_cases, err_tag)
_CODE_REPAIR_TEMPLATES: list[tuple[str, str, str, tuple[tuple[Any, Any], ...], str]] = [
    ("x + 1", "x + 2", "x", ((0, 2), (5, 7), (-1, 1)), "off_by_one_inc"),
    ("x - 1", "max ( 0 , x - 1 )", "x", ((0, 0), (5, 4), (-3, 0)), "neg_underflow"),
    ("x * 2", "x * 2 + 1", "x", ((0, 1), (3, 7), (10, 21)), "odd_stride"),
    ("a / b", "a // max ( 1 , b )", "a, b", (((10, 2), 5), ((7, 0), 7), ((9, 3), 3)), "zero_div"),
    ("a + b", "min ( 100 , a + b )", "a, b", (((40, 30), 70), ((80, 50), 100), ((0, 10), 10)), "cap_100"),
    ("a - b", "abs ( a - b )", "a, b", (((3, 8), 5), ((9, 2), 7), ((4, 4), 0)), "signed_diff"),
    ("x % 10", "( x + 1 ) % 10", "x", ((0, 1), (9, 0), (14, 5)), "ring_wrap"),
    ("len ( xs )", "sum ( xs )", "xs", ((([1, 2, 3],), 6), (([0, 5],), 5), (([],), 0)), "sum_not_len"),
    ("min ( xs )", "max ( xs ) - min ( xs )", "xs", ((([2, 9, 4],), 7), (([5, 5],), 0), (([1, 10],), 9)), "span_range"),
    ("a * b", "a * b + 3", "a, b", (((2, 4), 11), ((0, 5), 3), ((3, 3), 12)), "bias_offset"),
    ("x // 2", "( x + 1 ) // 2", "x", ((0, 0), (1, 1), (5, 3), (6, 3)), "ceil_half"),
    ("a + b", "a * 2 + b", "a, b", (((3, 1), 7), ((0, 5), 5), ((4, 2), 10)), "weight_a2"),
]

# API contract formula templates: (op_desc, expr, arg_spec, test_cases)
_CODE_API_TEMPLATES: list[tuple[str, str, str, tuple[tuple[Any, Any], ...]]] = [
    ("backoff_ms", "min ( 64 , x * 4 )", "x", ((1, 4), (10, 40), (20, 64))),
    ("quota_rem", "max ( 0 , a - b )", "a, b", (((10, 3), 7), ((2, 5), 0), ((4, 4), 0))),
    ("shard_key", "( a + b ) % 8", "a, b", (((3, 4), 7), ((5, 6), 3), ((0, 8), 0))),
    ("fee_cents", "x * 3 + 5", "x", ((0, 5), (4, 17), (10, 35))),
    ("window_hi", "min ( 50 , x * 5 )", "x", ((2, 10), (10, 50), (15, 50))),
    ("burst_cap", "max ( 4 , x // 2 )", "x", ((2, 4), (8, 4), (20, 10))),
    ("score_mix", "a * 3 - b", "a, b", (((4, 2), 10), ((1, 3), 0), ((5, 1), 14))),
    ("batch_cnt", "( x + 3 ) // 4", "x", ((1, 1), (4, 1), (5, 2), (9, 3))),
    ("list_tail", "sum ( xs ) + len ( xs )", "xs", ((([1, 2],), 5), (([5],), 6), (([],), 0))),
    ("norm_diff", "abs ( a - b ) * 2", "a, b", (((2, 5), 6), ((8, 3), 10), ((4, 4), 0))),
]


class CapabilityFrontierBenchmark:
    """Executable Coding + Knowledge-Work Agent Frontier Benchmark with strict train/eval splits."""

    def __init__(
        self,
        *,
        n_train_tasks: int = 320,
        n_eval_tasks: int = 120,
        n_transfer_tasks: int = 80,
        seed: int = 42,
    ) -> None:
        self.seed = int(seed)
        rng = random.Random(seed)

        # Stable multi-hop org graph: team -> tier, tier -> action (split across 3 separate docs!)
        team_to_tier = {t: _TIERS[i % len(_TIERS)] for i, t in enumerate(_TEAMS)}
        tier_to_action = {tr: _ACTIONS[i % len(_ACTIONS)] for i, tr in enumerate(_TIERS)}

        # Generate unique compositional module IDs (`auth core 12`, `pay sdk 47`, ...)
        all_mods: list[str] = []
        for a in _MOD_A:
            for b in _MOD_B:
                for num in range(1, 17):
                    all_mods.append(f"{a} {b} {num}")
        rng.shuffle(all_mods)

        def _make_split(prefix: str, start_idx: int, count: int) -> list[HindsightTask]:
            tasks: list[HindsightTask] = []
            families = ("code_repair", "code_api", "kw_multihop", "kw_sql", "kw_policy")
            for k in range(count):
                mod = all_mods[(start_idx + k) % len(all_mods)]
                fam = families[k % len(families)]
                tid = f"{prefix}_{fam}_{k:04d}"

                if fam == "code_repair":
                    buggy, fixed, arg_spec, tests, err_tag = _CODE_REPAIR_TEMPLATES[
                        rng.randrange(len(_CODE_REPAIR_TEMPLATES))
                    ]
                    # Do NOT leak err_tag in bare prompt: agent MUST look up module's contract in the codebase KB!
                    doc = f"doc | code_repair | mod : {mod} | bug : {buggy} | val : {fixed} ."
                    note = f"hindsight | code_repair | mod : {mod} | fix : {buggy} | val : {fixed} ."
                    prompt = (
                        f"fix python {mod} args {arg_spec} buggy {buggy} -> code :"
                        if (k % 2 == 0)
                        else f"repair module {mod} args {arg_spec} buggy {buggy} -> code :"
                    )
                    oracle = f"hint {mod} fix {fixed} | {prompt}"
                    tasks.append(
                        HindsightTask(
                            task_id=tid,
                            category="coding",
                            family=fam,
                            prompt=prompt,
                            oracle_hint_prompt=oracle,
                            target_solution=fixed,
                            source_docs=(doc,),
                            hindsight_note=note,
                            verifier_kind="python_exec",
                            verifier_spec={"fn_name": "solve", "args": arg_spec, "tests": tests},
                        )
                    )
                elif fam == "code_api":
                    op_desc, expr, arg_spec, tests = _CODE_API_TEMPLATES[rng.randrange(len(_CODE_API_TEMPLATES))]
                    # Do NOT leak op_desc formula in bare prompt: agent MUST look up mod's API spec in KB!
                    doc = f"doc | code_api | mod : {mod} | op : {op_desc} | val : {expr} ."
                    note = f"hindsight | code_api | mod : {mod} | val : {expr} ."
                    prompt = (
                        f"impl python {mod} args {arg_spec} -> code :"
                        if (k % 2 == 0)
                        else f"build module {mod} args {arg_spec} -> code :"
                    )
                    oracle = f"hint {mod} {expr} | {prompt}"
                    tasks.append(
                        HindsightTask(
                            task_id=tid,
                            category="coding",
                            family=fam,
                            prompt=prompt,
                            oracle_hint_prompt=oracle,
                            target_solution=expr,
                            source_docs=(doc,),
                            hindsight_note=note,
                            verifier_kind="python_exec",
                            verifier_spec={"fn_name": "solve", "args": arg_spec, "tests": tests},
                        )
                    )
                elif fam == "kw_multihop":
                    # True 3-hop chain split across 3 separate KB docs! (mod -> team, team -> tier, tier -> action)
                    team = _TEAMS[rng.randrange(len(_TEAMS))]
                    tier = team_to_tier[team]
                    act = tier_to_action[tier]
                    doc1 = f"doc | org_owner | svc : {mod} | val : {team} ."
                    doc2 = f"doc | org_tier | team : {team} | val : {tier} ."
                    doc3 = f"doc | org_action | tier : {tier} | val : {act} ."
                    note = f"hindsight | kw_multihop | svc : {mod} | team : {team} | tier : {tier} | val : {act} ."
                    prompt = (
                        f"compliance action for service {mod} -> ans :"
                        if (k % 2 == 0)
                        else f"audit policy for service {mod} -> ans :"
                    )
                    oracle = f"hint {mod} {team} {tier} {act} | {prompt}"
                    tasks.append(
                        HindsightTask(
                            task_id=tid,
                            category="knowledge_work",
                            family=fam,
                            prompt=prompt,
                            oracle_hint_prompt=oracle,
                            target_solution=act,
                            source_docs=(doc1, doc2, doc3),
                            hindsight_note=note,
                            verifier_kind="exact_norm",
                            verifier_spec={"expected": act},
                        )
                    )
                elif fam == "kw_sql":
                    tbl = _TABLES[rng.randrange(len(_TABLES))]
                    col = _COLS[rng.randrange(len(_COLS))]
                    agg = _AGGS[rng.randrange(len(_AGGS))]
                    flt = _FILTERS[rng.randrange(len(_FILTERS))]
                    sql = f"SELECT {agg} ( {col} ) FROM {tbl} WHERE tag = {flt}"
                    doc = f"doc | sql_schema | metric : {mod} | val : {sql} ."
                    note = f"hindsight | kw_sql | metric : {mod} | val : {sql} ."
                    prompt = (
                        f"write sql query for metric {mod} -> sql :"
                        if (k % 2 == 0)
                        else f"sql report for metric {mod} -> sql :"
                    )
                    oracle = f"hint {mod} {sql} | {prompt}"
                    tasks.append(
                        HindsightTask(
                            task_id=tid,
                            category="knowledge_work",
                            family=fam,
                            prompt=prompt,
                            oracle_hint_prompt=oracle,
                            target_solution=sql,
                            source_docs=(doc,),
                            hindsight_note=note,
                            verifier_kind="exact_norm",
                            verifier_spec={"expected": sql},
                        )
                    )
                else:
                    # kw_policy: enterprise compliance / tool-call routing policy
                    act = _POLICY_ACTIONS[rng.randrange(len(_POLICY_ACTIONS))]
                    flt = _FILTERS[rng.randrange(len(_FILTERS))]
                    out_str = f"action = {act} scope = {flt}"
                    doc = f"doc | policy_spec | rule : {mod} | val : {out_str} ."
                    note = f"hindsight | kw_policy | rule : {mod} | val : {out_str} ."
                    prompt = (
                        f"execute policy tool for {mod} -> tool :"
                        if (k % 2 == 0)
                        else f"run policy rule for {mod} -> tool :"
                    )
                    oracle = f"hint {mod} {out_str} | {prompt}"
                    tasks.append(
                        HindsightTask(
                            task_id=tid,
                            category="knowledge_work",
                            family=fam,
                            prompt=prompt,
                            oracle_hint_prompt=oracle,
                            target_solution=out_str,
                            source_docs=(doc,),
                            hindsight_note=note,
                            verifier_kind="exact_norm",
                            verifier_spec={"expected": out_str},
                        )
                    )
            return tasks

        self.train_tasks = _make_split("tr", 0, n_train_tasks)
        # Held-out paraphrase/re-worded evaluation over the trained enterprise codebase & KB!
        self.eval_tasks = self._make_paraphrased_eval(self.train_tasks[: min(len(self.train_tasks), n_eval_tasks)])
        # Completely brand-new unseen modules/policies (never trained on; ingested zero-shot into KB!)
        self.transfer_tasks = _make_split("xf", n_train_tasks + 100, n_transfer_tasks)

        # Build zero-OOV compositional tokenizer over all splits + docs + solutions
        tok = BenchTokenizer()
        for split in (self.train_tasks, self.eval_tasks, self.transfer_tasks):
            for t in split:
                for text in (t.prompt, t.oracle_hint_prompt, t.target_solution, t.hindsight_note, *t.source_docs):
                    for w in tok.tokenize(text):
                        tok.add_token(w)
        self.tokenizer = tok

    @staticmethod
    def _make_paraphrased_eval(base_tasks: Sequence[HindsightTask]) -> list[HindsightTask]:
        """Swap between seen phrasing styles (zero OOV delimiter tokens!) so semantic lookup is tested cleanly."""
        out: list[HindsightTask] = []
        for t in base_tasks:
            p = t.prompt
            if t.family == "code_repair":
                p2 = p.replace("fix python", "repair module") if "fix python" in p else p.replace("repair module", "fix python")
            elif t.family == "code_api":
                p2 = p.replace("impl python", "build module") if "impl python" in p else p.replace("build module", "impl python")
            elif t.family == "kw_multihop":
                p2 = (
                    p.replace("compliance action for", "audit policy for")
                    if "compliance action for" in p
                    else p.replace("audit policy for", "compliance action for")
                )
            elif t.family == "kw_sql":
                p2 = (
                    p.replace("write sql query for", "sql report for")
                    if "write sql query for" in p
                    else p.replace("sql report for", "write sql query for")
                )
            else:
                p2 = (
                    p.replace("execute policy tool for", "run policy rule for")
                    if "execute policy tool for" in p
                    else p.replace("run policy rule for", "execute policy tool for")
                )
            hint_prefix = t.oracle_hint_prompt.split(" | ", 1)[0]
            out.append(
                HindsightTask(
                    task_id=t.task_id + "_para",
                    category=t.category,
                    family=t.family,
                    prompt=p2,
                    oracle_hint_prompt=f"{hint_prefix} | {p2}",
                    target_solution=t.target_solution,
                    source_docs=t.source_docs,
                    hindsight_note=t.hindsight_note,
                    verifier_kind=t.verifier_kind,
                    verifier_spec=t.verifier_spec,
                )
            )
        return out

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size

    def base_corpus_docs(self, tasks: Sequence[HindsightTask]) -> list[str]:
        docs: list[str] = []
        seen: set[str] = set()
        for t in tasks:
            for d in t.source_docs:
                if d not in seen:
                    seen.add(d)
                    docs.append(d)
        return docs


def _train_nokb_round(
    model: NoKBModel,
    tokenizer: BenchTokenizer,
    train_tasks: Sequence[HindsightTask],
    corpus_docs: Sequence[str],
    *,
    steps: int,
    batch_size: int,
    muon_lr: float,
    adamw_lr: float,
    device: torch.device,
    max_seq_len: int = 128,
    seed: int = 42,
    opt: Any | None = None,
    global_step_offset: int = 0,
    total_planned_steps: int | None = None,
) -> dict[str, Any]:
    """Train NoKB dense baseline for one matched compute round (bare prompts + oracle-hint + corpus LM)."""
    rng = random.Random(seed)
    model.to(device)
    model.train()
    if opt is None:
        opt = build_muon_adamw(model, muon_lr=muon_lr, adamw_lr=adamw_lr, weight_decay=0.01)
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    corp_ids, _, _ = encode_corpus_docs(corpus_docs, tokenizer, device=device)
    corp_inp = corp_ids[:, :-1]
    corp_tgt = corp_ids[:, 1:].clone()
    corp_tgt[corp_tgt == tokenizer.pad_id] = -100
    n_tasks = len(train_tasks)
    last_loss = 0.0
    step_base = max(0, int(global_step_offset))
    total_steps_eff = max(step_base + max(1, int(steps)), int(total_planned_steps or 0))
    for step in range(max(1, int(steps))):
        opt.set_lr_scale(trapezoidal_lr_scale(step_base + step, total_steps_eff))
        batch = [train_tasks[rng.randrange(n_tasks)] for _ in range(min(batch_size, n_tasks))]
        qx, qy = encode_task_batch(batch, tokenizer, use_oracle_hint=False, device=device, max_seq_len=max_seq_len)
        hx, hy = encode_task_batch(batch, tokenizer, use_oracle_hint=True, device=device, max_seq_len=max_seq_len)
        c_idx = [rng.randrange(corp_ids.shape[0]) for _ in range(min(batch_size, corp_ids.shape[0]))]
        c_t = torch.tensor(c_idx, dtype=torch.long, device=device)
        opt.zero_grad()
        with _autocast_ctx(device, amp_dt):
            oq = model(qx, qy)
            oh = model(hx, hy)
            oc = model(corp_inp[c_t], corp_tgt[c_t])
            assert oq.loss is not None and oh.loss is not None and oc.loss is not None
            loss = oq.loss + 0.30 * oh.loss + 0.20 * oc.loss
        loss.backward()
        opt.clip_grad_norm_(2.0)
        opt.step()
        last_loss = float(oq.loss.detach().item())
    return {"final_loss": round(last_loss, 4)}


def format_frontier_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    lines: list[str] = [
        f"# Tiny-Model + Giant-KB Capability Frontier (`{meta['preset']}` | `{meta['device']}` | "
        f"`{meta['n_train_tasks']}` tasks | `{meta['read_stages']}`-stage KB reads)",
        f"Active Params: `NoKB={_fmt_params(meta['nokb_active_params'])}` vs "
        f"`NanoLattice={_fmt_params(meta['lattice_active_params'])}` | "
        f"External Lattice Memory: **`{_fmt_params(meta['lattice_stored_params'])}`** (`{meta['mem_dtype']}`)",
        "",
        "## Compute-Scaling Trajectory (Held-Out Paraphrased Executable Pass@1)",
        "| Round | Cum. Steps | Hindsight Docs | NoKB Eval (Code / KW) | **NanoLattice Eval (Code / KW)** | Oracle Ceiling | NoKB Transfer | **NanoLattice Transfer** |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["trajectory"]:
        nk = row["nokb_eval"]
        nl = row["lattice_eval"]
        orc = row["oracle_ceiling_eval"]
        nk_xf = row.get("nokb_transfer", {"pass_at_1": 0.0})
        xf = row["lattice_transfer"]
        lines.append(
            f"| {row['round']} | {row['cumulative_steps']} | {row['corpus_docs']} | "
            f"{nk['pass_at_1'] * 100:.1f}% ({nk['by_category'].get('coding', 0)*100:.0f}% / {nk['by_category'].get('knowledge_work', 0)*100:.0f}%) | "
            f"**{nl['pass_at_1'] * 100:.1f}%** ({nl['by_category'].get('coding', 0)*100:.0f}% / {nl['by_category'].get('knowledge_work', 0)*100:.0f}%) | "
            f"{orc['pass_at_1'] * 100:.1f}% | {nk_xf['pass_at_1'] * 100:.1f}% | **{xf['pass_at_1'] * 100:.1f}%** |"
        )
    last = report["trajectory"][-1]
    lines.append("")
    lines.append("## Final Round Per-Family Executable Pass@1 Breakdown (NanoLattice vs NoKB vs Oracle Ceiling)")
    lines.append("| Task Family | Category | NoKB | **NanoLattice + Hindsight KB** | Oracle-Hint Ceiling |")
    lines.append("|---|---|---:|---:|---:|")
    fams = sorted(last["lattice_eval"]["by_family"].keys())
    for f in fams:
        cat = "coding" if f.startswith("code_") else "knowledge_work"
        lines.append(
            f"| `{f}` | {cat} | {last['nokb_eval']['by_family'].get(f, 0)*100:.1f}% | "
            f"**{last['lattice_eval']['by_family'].get(f, 0)*100:.1f}%** | "
            f"{last['oracle_ceiling_eval']['by_family'].get(f, 0)*100:.1f}% |"
        )
    lines.append("")
    lines.append(
        f"**Plateau Diagnosis (Final Round):** Tiny backbone Oracle-Hint ceiling = **`{last['oracle_ceiling_eval']['pass_at_1']*100:.1f}%`** "
        f"(backbone reasoning gap = `{last['backbone_ceiling_gap']*100:.1f}%`), "
        f"KB-to-Oracle remaining headroom = **`{last['kb_remaining_headroom']*100:.1f}%`**, "
        f"Hindsight KB capture of theoretical ceiling = **`{last['kb_capture_ratio']*100:.1f}%`**."
    )
    return "\n".join(lines)


def run_capability_frontier(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = _resolve_device(args.device)

    bench = CapabilityFrontierBenchmark(
        n_train_tasks=args.n_train_tasks,
        n_eval_tasks=args.n_eval_tasks,
        n_transfer_tasks=args.n_transfer_tasks,
        seed=args.seed,
    )
    preset_kw = dict(PRESETS[args.preset])
    preset_kw["max_seq_len"] = max(128, int(preset_kw.get("max_seq_len", 128)))
    lm_cfg = NanoLMConfig(vocab_size=bench.vocab_size, **preset_kw)  # type: ignore[arg-type]

    depths = _parse_depths(args.mem_depths)
    mem_dtype = _normalize_mem_dtype(args.mem_dtype)
    key_dim = args.key_dim if args.key_dim is not None else min(256, lm_cfg.n_embd)
    val_dim = args.value_dim if args.value_dim is not None else min(256, lm_cfg.n_embd)
    lat_cfg = LatticeConfig(
        key_dim=key_dim,
        value_dim=val_dim,
        simplex_dim=16,
        num_paths=args.num_paths,
        dyadic_depths=depths,
        router_hidden_dim=min(2048, max(512, lm_cfg.n_embd * 2)),
        router_num_layers=2,
        state_conditioned_router=True,
        dtype=mem_dtype,
        offload_min_depth=args.offload_min_depth,
        mmap_dir=args.mmap_dir,
        seed=args.seed,
    )

    nokb = NoKBModel(lm_cfg).to(device)
    lattice_model = NanoLatticeModel(
        lm_cfg,
        lattice_config=lat_cfg,
        num_queries=args.num_queries,
        hyper_lora_rank=args.hyper_lora_rank,
        num_read_stages=args.read_stages,
        seed=args.seed,
    ).to(device)

    corpus_docs = bench.base_corpus_docs(bench.train_tasks)
    transfer_docs = bench.base_corpus_docs(bench.transfer_tasks)
    xf_ids, xf_cue, xf_end = encode_corpus_docs(transfer_docs, bench.tokenizer, device=device)

    trajectory: list[dict[str, Any]] = []
    cum_steps = 0
    nokb_opt = build_muon_adamw(nokb, muon_lr=args.muon_lr, adamw_lr=args.lr, weight_decay=0.01)
    lattice_opt = build_muon_adamw(lattice_model, muon_lr=args.muon_lr, adamw_lr=args.lr, weight_decay=0.01)
    total_nokb_steps = int(args.rounds) * (int(args.opsd_steps_per_round) + int(args.seesaw_steps_per_round))
    total_opsd_steps = int(args.rounds) * int(args.opsd_steps_per_round)
    nokb_step_off = 0
    opsd_step_off = 0

    for r in range(1, int(args.rounds) + 1):
        print(
            f"[frontier] Round {r}/{args.rounds} | opsd_steps={args.opsd_steps_per_round} "
            f"+ seesaw_kb_steps={args.seesaw_steps_per_round} | corpus_docs={len(corpus_docs)} ...",
            flush=True,
        )
        # 1. Matched compute round on NoKB baseline (persistent optimizer across rounds!)
        nk_round_steps = args.opsd_steps_per_round + args.seesaw_steps_per_round
        nk_tr = _train_nokb_round(
            nokb,
            bench.tokenizer,
            bench.train_tasks,
            corpus_docs,
            steps=nk_round_steps,
            batch_size=args.batch_size,
            muon_lr=args.muon_lr,
            adamw_lr=args.lr,
            device=device,
            max_seq_len=lm_cfg.max_seq_len,
            seed=args.seed + r * 31,
            opt=nokb_opt,
            global_step_offset=nokb_step_off,
            total_planned_steps=total_nokb_steps,
        )
        nokb_step_off += nk_round_steps
        # 2. Hindsight OPSD + Direct Seesaw KB Compute Round on NanoLattice (persistent optimizer!)
        nl_tr = run_hindsight_kb_round(
            lattice_model,
            bench.tokenizer,
            bench.train_tasks,
            corpus_docs,
            device=device,
            opsd_steps=args.opsd_steps_per_round,
            seesaw_kb_steps=args.seesaw_steps_per_round,
            batch_size=args.batch_size,
            muon_lr=args.muon_lr,
            adamw_lr=args.lr,
            max_seq_len=lm_cfg.max_seq_len,
            seed=args.seed + r * 31,
            opt=lattice_opt,
            global_step_offset=opsd_step_off,
            total_planned_steps=total_opsd_steps,
            enable_hindsight=(not args.no_hindsight),
        )
        opsd_step_off += args.opsd_steps_per_round
        cum_steps += nk_round_steps

        # 3. Evaluate all 3 frontier curves + Unseen Transfer (NoKB vs NanoLattice) using executable verifiers!
        nk_eval = evaluate_frontier_tasks(
            nokb, bench.tokenizer, bench.eval_tasks, device=device, use_oracle_hint=False, max_seq_len=lm_cfg.max_seq_len
        )
        nk_xf = evaluate_frontier_tasks(
            nokb, bench.tokenizer, bench.transfer_tasks, device=device, use_oracle_hint=False, max_seq_len=lm_cfg.max_seq_len
        )
        nl_eval = evaluate_frontier_tasks(
            lattice_model, bench.tokenizer, bench.eval_tasks, device=device, use_oracle_hint=False, max_seq_len=lm_cfg.max_seq_len
        )
        # Oracle-Hint Ceiling: exact same tiny active backbone given the verified hint directly in-context (blank_kb=True!)
        oracle_eval = evaluate_frontier_tasks(
            lattice_model, bench.tokenizer, bench.eval_tasks, device=device, use_oracle_hint=True, blank_kb=True, max_seq_len=lm_cfg.max_seq_len
        )
        # Zero-Shot Unseen Codebase Transfer: isolate transfer docs in a blank clone without touching trained Seesaw state!
        orig_mem = lattice_model.memory
        xf_mem = orig_mem.clone_detached(blank=True)
        lattice_model.ingest_documents(xf_ids, xf_cue, xf_end, pad_id=bench.tokenizer.pad_id, clear_first=True, target_memory=xf_mem)
        lattice_model.memory = xf_mem
        try:
            nl_xf = evaluate_frontier_tasks(
                lattice_model, bench.tokenizer, bench.transfer_tasks, device=device, use_oracle_hint=False, max_seq_len=lm_cfg.max_seq_len
            )
        finally:
            lattice_model.memory = orig_mem
            del xf_mem

        p_nk = float(nk_eval["pass_at_1"])
        p_nl = float(nl_eval["pass_at_1"])
        p_orc = float(oracle_eval["pass_at_1"])
        capture = (p_nl - p_nk) / max(p_orc - p_nk, 1e-4) if p_orc > p_nk else (1.0 if p_nl >= p_orc else 0.0)
        row = {
            "round": r,
            "cumulative_steps": cum_steps,
            "corpus_docs": len(corpus_docs),
            "nokb_train": nk_tr,
            "lattice_round": nl_tr,
            "nokb_eval": nk_eval,
            "nokb_transfer": nk_xf,
            "lattice_eval": nl_eval,
            "oracle_ceiling_eval": oracle_eval,
            "lattice_transfer": nl_xf,
            "kb_capture_ratio": round(max(0.0, min(2.0, capture)), 4),
            "kb_remaining_headroom": round(max(0.0, p_orc - p_nl), 4),
            "backbone_ceiling_gap": round(max(0.0, 1.0 - p_orc), 4),
        }
        trajectory.append(row)
        print(
            f"  [Round {r}] NoKB={p_nk*100:.1f}% | NanoLattice+KB={p_nl*100:.1f}% | "
            f"OracleCeiling={p_orc*100:.1f}% | NoKB_Xfer={nk_xf['pass_at_1']*100:.1f}% | "
            f"Lattice_Xfer={nl_xf['pass_at_1']*100:.1f}% | hindsight_added={nl_tr['hindsight_notes_added']}",
            flush=True,
        )

    report: dict[str, Any] = {
        "meta": {
            "preset": args.preset,
            "device": str(device),
            "rounds": int(args.rounds),
            "opsd_steps_per_round": int(args.opsd_steps_per_round),
            "seesaw_steps_per_round": int(args.seesaw_steps_per_round),
            "read_stages": int(args.read_stages),
            "n_train_tasks": int(args.n_train_tasks),
            "n_eval_tasks": int(args.n_eval_tasks),
            "n_transfer_tasks": int(args.n_transfer_tasks),
            "mem_depths": list(depths),
            "mem_dtype": mem_dtype,
            "value_dim": val_dim,
            "nokb_active_params": nokb.active_param_count(),
            "lattice_active_params": lattice_model.active_param_count(),
            "lattice_stored_params": lattice_model.stored_memory_param_count(),
        },
        "trajectory": trajectory,
    }
    print("\n" + format_frontier_markdown(report) + "\n", flush=True)
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[frontier] Wrote JSON report to {p}", flush=True)
    lattice_model.memory.close_mmap()
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Tiny-Model + Giant-KB Coding & Knowledge-Work Capability Frontier Bench")
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default="tiny")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--rounds", type=int, default=4, help="Number of Hindsight OPSD + Seesaw KB compute rounds")
    ap.add_argument("--opsd-steps-per-round", type=int, default=120)
    ap.add_argument("--seesaw-steps-per-round", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--muon-lr", type=float, default=1.5e-2)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--read-stages", type=int, default=2, choices=(1, 2), help="Iterative KB read stages per forward pass (1 or 2)")
    ap.add_argument("--no-hindsight", action="store_true", help="Ablation: disable hindsight write-back & OPSD KL distillation")
    ap.add_argument("--mem-depths", default="2,3,4,5,6,7")
    ap.add_argument("--key-dim", type=int, default=None)
    ap.add_argument("--value-dim", type=int, default=128)
    ap.add_argument("--num-paths", type=int, default=8)
    ap.add_argument("--num-queries", type=int, default=4)
    ap.add_argument("--hyper-lora-rank", type=int, default=16)
    ap.add_argument("--mem-dtype", default="bf16")
    ap.add_argument("--offload-min-depth", type=int, default=None)
    ap.add_argument("--mmap-dir", default=None)
    ap.add_argument("--n-train-tasks", type=int, default=320)
    ap.add_argument("--n-eval-tasks", type=int, default=100)
    ap.add_argument("--n-transfer-tasks", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default=None)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    run_capability_frontier(args)


if __name__ == "__main__":
    main()
