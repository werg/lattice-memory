"""Non-Cheatable Executable Agent Benchmark v2 (``bench.agent_v2``).

Addresses every shortcoming of the v1 template frontier benchmark (``bench.capability_frontier``):
1. **``sql_sqlite`` (Live ``sqlite3`` Execution):** 12-22 token multi-clause SQL queries across 5
   distinct clause shapes (filtered aggregate, compound ``AND``, ``GROUP BY``, ``ORDER BY ... LIMIT``,
   and multi-table ``JOIN``) executed against a real populated in-memory SQLite database!
2. **``py_func_exec`` (Compositional Multi-Clause Python + KB-Only Constants via ``exec()``):**
   Generates unique per-module Python logic combining 6 multi-clause templates with module-specific
   numeric thresholds, weights, caps, biases, and KB-invariant bug repairs — preventing ``NoKB``
   from memorizing 12 fixed expressions!
3. **``multihop_unseen`` (100% Disjoint-Bridge 3-Hop Cross-Document Reasoning):** Transfer tasks
   use completely disjoint ``team``, ``tier``, AND ``action`` bridge entities never paired or seen
   in training — so the backbone cannot memorize hops 2 or 3 and must traverse all 3 KB docs!
4. **``tool_exec`` (Multi-Argument Structured Tool Call Runtime):** 10-token structured tool calls
   grounded in unseen runbook docs, parsed and executed against a deterministic mock tool runner.

Also directly compares:
- ``NoKB`` (2026 NanoChat backbone alone)
- ``NanoLattice (doc_pooled)`` (legacy 1-vector-per-document pooled ingestion)
- ``NanoLattice (per_token)`` (Chunky-style per-token causal KV lattice ingestion with
  all-position ``per_token_val_recon_loss`` and all-position dual-encoder key alignment!)
- ``OracleCeiling`` (same active backbone with verified doc(s) in-context, ``blank_kb=True``)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sqlite3
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from bench.baselines import NanoLatticeModel, NoKBModel
from bench.hindsight import (
    HindsightTask,
    encode_corpus_docs,
    encode_task_batch,
    greedy_generate,
)
from bench.nano_lm import PRESETS, NanoLMConfig, build_muon_adamw, trapezoidal_lr_scale
from bench.run_showcase import (
    _autocast_ctx,
    _fmt_params,
    _key_alignment_loss,
    _normalize_mem_dtype,
    _parse_depths,
    _resolve_device,
    _sync_device,
)
from bench.tasks import BenchTokenizer
from lattice_memory import LatticeConfig, SparseNodeRMSUpdater

__all__ = [
    "SQLiteWorld",
    "AgentV2Benchmark",
    "verify_agent_v2_prediction",
    "per_token_key_align_loss",
    "evaluate_agent_v2",
    "build_arg_parser",
    "run_agent_v2",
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

_REGIONS = ("eu", "us", "ap", "uk", "ca", "jp")
_STATUSES = ("ok", "warn", "err", "vip")
_SEVS = ("low", "med", "high", "crit")
_TIERS_DB = ("free", "pro", "gold", "ent")
_AGGS = ("SUM", "AVG", "MAX", "MIN", "COUNT")
_TOOL_NAMES = ("deploy", "rollback", "drain", "rotate", "audit", "snapshot", "throttle", "failover")
_ENDPOINTS = ("/v1/sync", "/v1/flush", "/v2/route", "/v2/lease", "/v2/audit", "/v3/shard", "/v3/verify", "/v3/merge")
_SCOPES = ("prod_eu", "prod_us", "stage_ap", "edge_uk", "core_ca", "vault_jp")
_MODES = ("strict", "canary", "dryrun", "async", "atomic", "quorum")
_RETRIES = (1, 2, 3, 4, 5, 6)

# Rich numeric pools for compositional per-module Python specs (cannot be memorized without KB!)
_WEIGHTS = (2, 3, 4, 5, 6, 7)
_BIASES = (1, 2, 3, 4, 5, 7, 9, 11)
_THRS = (3, 5, 8, 10, 12, 15)
_CAPS = (20, 30, 40, 50, 60, 80, 100)
_FLOORS = (0, 2, 4, 6, 8)
_DIVS = (2, 3, 4, 5)


class SQLiteWorld:
    """Deterministic populated in-memory SQLite DB for live execution verification of generated SQL."""

    def __init__(self, seed: int = 2026) -> None:
        self.conn = sqlite3.connect(":memory:")
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE customers (id INTEGER PRIMARY KEY, region TEXT, tier TEXT, score INTEGER);
            CREATE TABLE orders (id INTEGER PRIMARY KEY, cust_id INTEGER, amount INTEGER, units INTEGER, region TEXT, status TEXT);
            CREATE TABLE events (id INTEGER PRIMARY KEY, svc_id INTEGER, latency INTEGER, bytes INTEGER, region TEXT, status TEXT);
            CREATE TABLE tickets (id INTEGER PRIMARY KEY, cust_id INTEGER, cost INTEGER, duration INTEGER, sev TEXT, status TEXT);
            """
        )
        rng = random.Random(seed)
        for i in range(1, 61):
            reg = _REGIONS[i % len(_REGIONS)]
            tier = _TIERS_DB[(i * 3 + rng.randrange(4)) % len(_TIERS_DB)]
            cur.execute("INSERT INTO customers VALUES (?, ?, ?, ?)", (i, reg, tier, 10 + (i * 7) % 90))
        for i in range(1, 181):
            cid = 1 + (i * 5 + rng.randrange(7)) % 60
            reg = _REGIONS[(i + rng.randrange(2)) % len(_REGIONS)]
            st = _STATUSES[(i * 3 + rng.randrange(3)) % len(_STATUSES)]
            cur.execute("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", (i, cid, 5 + (i * 13) % 240, 1 + i % 12, reg, st))
        for i in range(1, 181):
            sid = 1 + (i * 7 + rng.randrange(5)) % 60
            reg = _REGIONS[(i * 2 + rng.randrange(2)) % len(_REGIONS)]
            st = _STATUSES[(i + rng.randrange(4)) % len(_STATUSES)]
            cur.execute("INSERT INTO events VALUES (?, ?, ?, ?, ?, ?)", (i, sid, 10 + (i * 17) % 500, 100 + (i * 29) % 2000, reg, st))
        for i in range(1, 151):
            cid = 1 + (i * 11 + rng.randrange(5)) % 60
            sev = _SEVS[(i + rng.randrange(3)) % len(_SEVS)]
            st = _STATUSES[(i * 2 + rng.randrange(2)) % len(_STATUSES)]
            cur.execute("INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?)", (i, cid, 20 + (i * 19) % 300, 5 + (i * 13) % 180, sev, st))
        self.conn.commit()

    def execute(self, sql_text: str) -> tuple[bool, Any]:
        # Re-join tokenized spaced SQL cleanly (`SUM ( amount )` -> `SUM(amount)`, `'ok'` quoting for text literals)
        s = sql_text.strip().rstrip(".")
        if not s.upper().startswith("SELECT "):
            return False, "must_start_with_select"
        # Quote known string enum values so SQLite treats bare token literals like `eu` / `ok` / `gold` properly
        tokens = s.split()
        rebuilt: list[str] = []
        str_lits = set(_REGIONS) | set(_STATUSES) | set(_SEVS) | set(_TIERS_DB)
        for idx, tok in enumerate(tokens):
            if idx > 0 and tokens[idx - 1] in ("=", "!=", "<>") and tok in str_lits:
                rebuilt.append(f"'{tok}'")
            else:
                rebuilt.append(tok)
        clean_sql = " ".join(rebuilt).replace("( ", "(").replace(" )", ")").replace(" ,", ",").replace(" . ", ".")
        try:
            rows = self.conn.execute(clean_sql).fetchall()
            # Normalize floats to 4 decimals so AVG rounding matches stably
            norm = tuple(
                tuple(round(x, 4) if isinstance(x, float) else x for x in row)
                for row in rows
            )
            return True, norm
        except Exception as exc:
            return False, f"sql_err:{type(exc).__name__}:{exc}"

    def close(self) -> None:
        self.conn.close()


def _verify_tool_call(pred_text: str, expected_spec: dict[str, Any]) -> tuple[bool, str]:
    toks = pred_text.strip().rstrip(".").split()
    # Expected canonical format: call <tool> endpoint = <ep> scope = <sc> retry = <n> mode = <md> (14 tokens)
    if len(toks) != 14 or toks[0] != "call":
        return False, f"bad_tool_fmt:{len(toks)}"
    parsed: dict[str, str] = {"tool": toks[1]}
    i = 2
    while i + 2 < len(toks):
        if toks[i + 1] != "=":
            return False, "missing_eq"
        parsed[toks[i]] = toks[i + 2]
        i += 3
    for k, exp_v in expected_spec.items():
        if str(parsed.get(k)) != str(exp_v):
            return False, f"arg_mismatch:{k}({parsed.get(k)}!={exp_v})"
    return True, "pass"


def verify_agent_v2_prediction(task: HindsightTask, pred_text: str, *, sqlite_world: SQLiteWorld | None = None) -> tuple[bool, str]:
    """Execute and verify any Agent v2 task (live ``sqlite3``, Python ``exec()``, mock tool runner, or exact 3-hop)."""
    pred_clean = " ".join(pred_text.strip().split())
    if not pred_clean:
        return False, "empty_output"
    if task.verifier_kind == "sqlite_exec":
        if sqlite_world is None:
            return False, "missing_sqlite_world"
        ok_p, res_p = sqlite_world.execute(pred_clean)
        if not ok_p:
            return False, str(res_p)
        ok_e, res_e = sqlite_world.execute(str(task.verifier_spec["expected_sql"]))
        if not ok_e:
            return False, f"bad_ref_sql:{res_e}"
        return (True, "pass") if res_p == res_e else (False, "sql_result_mismatch")
    if task.verifier_kind == "tool_runtime":
        return _verify_tool_call(pred_clean, task.verifier_spec["expected_args"])
    # Reuse safe python_exec and exact_norm verifiers from bench.hindsight
    from bench.hindsight import verify_prediction

    return verify_prediction(task, pred_clean)


def _eval_py_spec(expr: str, arg_spec: str, test_inputs: Sequence[Any]) -> tuple[tuple[Any, Any], ...]:
    safe_b = {
        "abs": abs, "len": len, "max": max, "min": min, "sum": sum, "int": int, "float": float,
    }
    ns: dict[str, Any] = {"__builtins__": safe_b}
    exec(compile(f"def solve({arg_spec}):\n    return ({expr})\n", "<spec>", "exec"), ns, ns)
    fn = ns["solve"]
    out: list[tuple[Any, Any]] = []
    for inp in test_inputs:
        val = fn(*inp) if isinstance(inp, tuple) else fn(inp)
        out.append((inp, val))
    return tuple(out)


def _build_sql_task(
    tid: str, mod: str, k: int, rng: random.Random, world: SQLiteWorld
) -> HindsightTask:
    """Build a non-trivial 12-22 token SQL task verified live in SQLite (non-empty result guaranteed!)."""
    for _ in range(32):
        shape = (k + rng.randrange(5)) % 5
        agg = _AGGS[rng.randrange(len(_AGGS))]
        reg = _REGIONS[rng.randrange(len(_REGIONS))]
        st = _STATUSES[rng.randrange(len(_STATUSES))]
        tier = _TIERS_DB[rng.randrange(len(_TIERS_DB))]
        sev = _SEVS[rng.randrange(len(_SEVS))]
        if shape == 0:
            # Filtered aggregate with numeric threshold (15 tokens)
            tbl, col, n_col = ("orders", "amount", "units") if k % 2 == 0 else ("events", "latency", "bytes")
            thr = 3 if tbl == "orders" else 400
            sql = f"SELECT {agg} ( {col} ) FROM {tbl} WHERE region = {reg} AND {n_col} >= {thr}"
        elif shape == 1:
            # Compound region + status filter (15 tokens)
            tbl, col = ("orders", "amount") if k % 2 == 0 else ("events", "bytes")
            sql = f"SELECT {agg} ( {col} ) FROM {tbl} WHERE region = {reg} AND status = {st}"
        elif shape == 2:
            # GROUP BY + ORDER BY DESC LIMIT (17 tokens)
            tbl, col, grp = ("tickets", "cost", "sev") if k % 2 == 0 else ("orders", "units", "status")
            lim = 2 + (rng.randrange(2))
            sql = f"SELECT {grp} , {agg} ( {col} ) FROM {tbl} GROUP BY {grp} ORDER BY {grp} DESC LIMIT {lim}"
        elif shape == 3:
            # Multi-table JOIN across orders/customers or tickets/customers (17 tokens)
            if k % 2 == 0:
                sql = f"SELECT {agg} ( orders . amount ) FROM orders JOIN customers ON orders . cust_id = customers . id WHERE customers . tier = {tier}"
            else:
                sql = f"SELECT {agg} ( tickets . cost ) FROM tickets JOIN customers ON tickets . cust_id = customers . id WHERE customers . region = {reg}"
        else:
            # Ticket severity + status compound filter (15 tokens)
            col = "cost" if k % 2 == 0 else "duration"
            sql = f"SELECT {agg} ( {col} ) FROM tickets WHERE sev = {sev} AND status = {st}"
        ok, rows = world.execute(sql)
        if ok and rows:
            doc = f"doc | sql_schema | metric : {mod} | val : {sql} ."
            prompt = (
                f"write sqlite query for metric {mod} -> sql :"
                if (k // 4) % 2 == 0
                else f"sql report query for {mod} -> sql :"
            )
            return HindsightTask(
                task_id=tid,
                category="sql",
                family="sql_sqlite",
                prompt=prompt,
                target_solution=sql,
                source_docs=(doc,),
                verifier_kind="sqlite_exec",
                verifier_spec={"expected_sql": sql},
            )
    raise RuntimeError("Failed to synthesize non-empty SQLite query")


def _build_py_func_task(
    tid: str, mod: str, k: int, rng: random.Random, *, is_transfer: bool
) -> HindsightTask:
    """Compositional Python spec/repair where unique KB constants prevent template memorization!"""
    w = _WEIGHTS[rng.randrange(len(_WEIGHTS))]
    b = _BIASES[rng.randrange(len(_BIASES))]
    thr = _THRS[rng.randrange(len(_THRS))]
    cap = _CAPS[rng.randrange(len(_CAPS))]
    flr = _FLOORS[rng.randrange(len(_FLOORS))]
    dv = _DIVS[rng.randrange(len(_DIVS))]
    shape = k % 6

    if shape == 0:
        expr = f"min ( {cap} , max ( {flr} , x * {w} + {b} ) )"
        arg_spec = "x"
        tests = _eval_py_spec(expr, arg_spec, (0, 2, 7, 25))
        buggy = "x + 1"
    elif shape == 1:
        expr = f"x * {w} + {b} if x >= {thr} else max ( {flr} , x - {b} )"
        arg_spec = "x"
        tests = _eval_py_spec(expr, arg_spec, (0, thr - 1, thr, thr + 6))
        buggy = "x * 2"
    elif shape == 2:
        expr = f"sum ( [ v for v in xs if v >= {thr} ] ) + {b}"
        arg_spec = "xs"
        tests = _eval_py_spec(expr, arg_spec, ([1, thr, thr + 4], [0, 2], [thr + 1, thr + 2]))
        buggy = "sum ( xs )"
    elif shape == 3:
        expr = f"a // max ( 1 , b ) * {w} + {b}"
        arg_spec = "a, b"
        tests = _eval_py_spec(expr, arg_spec, ((10, 2), (7, 0), (15, 4)))
        buggy = "a / b"
    elif shape == 4:
        expr = f"min ( {cap} , abs ( a - b ) * {w} + {b} )"
        arg_spec = "a, b"
        tests = _eval_py_spec(expr, arg_spec, ((3, 8), (12, 2), (5, 5)))
        buggy = "a - b"
    else:
        expr = f"max ( {flr} , ( x + {b} ) // {dv} ) * {w}"
        arg_spec = "x"
        tests = _eval_py_spec(expr, arg_spec, (0, 3, 9, 17))
        buggy = "x // 2"

    # Half are spec implementations, half are KB-constant-dependent bug repairs (NoKB cannot guess w/b/thr/cap!)
    if (k // 6) % 2 == 0:
        doc = f"doc | py_spec | mod : {mod} | args : {arg_spec} | val : {expr} ."
        prompt = (
            f"impl python func {mod} args {arg_spec} -> code :"
            if (k // 12) % 2 == 0
            else f"build python spec {mod} args {arg_spec} -> code :"
        )
    else:
        doc = f"doc | py_fix | mod : {mod} | bug : {buggy} | val : {expr} ."
        prompt = (
            f"fix python func {mod} args {arg_spec} buggy {buggy} -> code :"
            if (k // 12) % 2 == 0
            else f"repair python spec {mod} args {arg_spec} buggy {buggy} -> code :"
        )
    del is_transfer
    return HindsightTask(
        task_id=tid,
        category="coding",
        family="py_func_exec",
        prompt=prompt,
        target_solution=expr,
        source_docs=(doc,),
        verifier_kind="python_exec",
        verifier_spec={"fn_name": "solve", "args": arg_spec, "tests": tests},
    )


class AgentV2Benchmark:
    """Non-cheatable Agent v2 Benchmark with live SQLite, compositional Python, disjoint 3-hop & mock tools."""

    def __init__(
        self,
        *,
        n_train_tasks: int = 800,
        n_eval_tasks: int = 120,
        n_transfer_tasks: int = 80,
        seed: int = 42,
    ) -> None:
        self.seed = int(seed)
        self.sqlite_world = SQLiteWorld(seed=seed + 1000)
        rng = random.Random(seed)

        # 100% DISJOINT bridge pools for train vs transfer 3-hop (backbone CANNOT memorize hop 2 or hop 3!)
        tr_teams = [f"team_a{i}" for i in range(18)]
        tr_tiers = [f"tier_a{i}" for i in range(18)]
        tr_acts = [f"act_a{i}" for i in range(18)]
        xf_teams = [f"team_z{i}" for i in range(18)]
        xf_tiers = [f"tier_z{i}" for i in range(18)]
        xf_acts = [f"act_z{i}" for i in range(18)]

        tr_t2r = {t: tr_tiers[(i * 5 + 3) % len(tr_tiers)] for i, t in enumerate(tr_teams)}
        tr_r2a = {r: tr_acts[(i * 7 + 2) % len(tr_acts)] for i, r in enumerate(tr_tiers)}
        xf_t2r = {t: xf_tiers[(i * 11 + 5) % len(xf_tiers)] for i, t in enumerate(xf_teams)}
        xf_r2a = {r: xf_acts[(i * 13 + 1) % len(xf_acts)] for i, r in enumerate(xf_tiers)}

        all_mods = [f"{a} {b} {num}" for a in _MOD_A for b in _MOD_B for num in range(1, 17)]
        rng.shuffle(all_mods)

        def _make_split(prefix: str, start_idx: int, count: int, *, is_transfer: bool) -> list[HindsightTask]:
            tasks: list[HindsightTask] = []
            families = ("sql_sqlite", "py_func_exec", "multihop_unseen", "tool_exec")
            teams = xf_teams if is_transfer else tr_teams
            t2r = xf_t2r if is_transfer else tr_t2r
            r2a = xf_r2a if is_transfer else tr_r2a
            for k in range(count):
                mod = all_mods[(start_idx + k) % len(all_mods)]
                fam = families[k % len(families)]
                tid = f"{prefix}_{fam}_{k:04d}"
                if fam == "sql_sqlite":
                    tasks.append(_build_sql_task(tid, mod, k, rng, self.sqlite_world))
                elif fam == "py_func_exec":
                    tasks.append(_build_py_func_task(tid, mod, k, rng, is_transfer=is_transfer))
                elif fam == "multihop_unseen":
                    team = teams[rng.randrange(len(teams))]
                    tier = t2r[team]
                    act = r2a[tier]
                    d1 = f"doc | org_owner | svc : {mod} | val : {team} ."
                    d2 = f"doc | org_tier | team : {team} | val : {tier} ."
                    d3 = f"doc | org_action | tier : {tier} | val : {act} ."
                    prompt = (
                        f"compliance action for service {mod} -> ans :"
                        if (k // 4) % 2 == 0
                        else f"audit policy for service {mod} -> ans :"
                    )
                    tasks.append(
                        HindsightTask(
                            task_id=tid,
                            category="knowledge_work",
                            family=fam,
                            prompt=prompt,
                            target_solution=act,
                            source_docs=(d1, d2, d3),
                            verifier_kind="exact_norm",
                            verifier_spec={"expected": act},
                        )
                    )
                else:
                    tool = _TOOL_NAMES[rng.randrange(len(_TOOL_NAMES))]
                    ep = _ENDPOINTS[rng.randrange(len(_ENDPOINTS))]
                    sc = _SCOPES[rng.randrange(len(_SCOPES))]
                    rt = _RETRIES[rng.randrange(len(_RETRIES))]
                    md = _MODES[rng.randrange(len(_MODES))]
                    sol = f"call {tool} endpoint = {ep} scope = {sc} retry = {rt} mode = {md}"
                    doc = f"doc | runbook | svc : {mod} | val : {sol} ."
                    prompt = (
                        f"invoke runbook tool for {mod} -> tool :"
                        if (k // 4) % 2 == 0
                        else f"execute ops call for {mod} -> tool :"
                    )
                    tasks.append(
                        HindsightTask(
                            task_id=tid,
                            category="tool_use",
                            family=fam,
                            prompt=prompt,
                            target_solution=sol,
                            source_docs=(doc,),
                            verifier_kind="tool_runtime",
                            verifier_spec={"expected_args": {"tool": tool, "endpoint": ep, "scope": sc, "retry": rt, "mode": md}},
                        )
                    )
            return tasks

        self.train_tasks = _make_split("tr", 0, n_train_tasks, is_transfer=False)
        self.eval_tasks = self._make_paraphrased_eval(self.train_tasks[: min(len(self.train_tasks), n_eval_tasks)])
        # Build transfer tasks with consistent seen phrasing (zero OOV!) and 100% unseen modules + disjoint 3-hop bridges!
        self.transfer_tasks = self._make_paraphrased_eval(_make_split("xf", n_train_tasks + 200, n_transfer_tasks, is_transfer=True), force_primary=True)

        tok = BenchTokenizer()
        for split in (self.train_tasks, self.eval_tasks, self.transfer_tasks):
            for t in split:
                for txt in (t.prompt, t.target_solution, *t.source_docs):
                    for w in tok.tokenize(txt):
                        tok.add_token(w)
        # Ensure all numeric constants & disjoint bridge names are in tokenizer vocab cleanly
        for extra_w in (*tr_teams, *tr_tiers, *tr_acts, *xf_teams, *xf_tiers, *xf_acts):
            tok.add_token(extra_w)
        self.tokenizer = tok

    @staticmethod
    def _make_paraphrased_eval(base_tasks: Sequence[HindsightTask], *, force_primary: bool = False) -> list[HindsightTask]:
        out: list[HindsightTask] = []
        for t in base_tasks:
            p = t.prompt
            if force_primary:
                p2 = p.replace("build python spec", "impl python func").replace("repair python spec", "fix python func")
            elif t.family == "sql_sqlite":
                p2 = p.replace("write sqlite query for metric", "sql report query for") if "write sqlite query for metric" in p else p.replace("sql report query for", "write sqlite query for metric")
            elif t.family == "py_func_exec":
                if "impl python func" in p:
                    p2 = p.replace("impl python func", "build python spec")
                elif "build python spec" in p:
                    p2 = p.replace("build python spec", "impl python func")
                elif "fix python func" in p:
                    p2 = p.replace("fix python func", "repair python spec")
                else:
                    p2 = p.replace("repair python spec", "fix python func")
            elif t.family == "multihop_unseen":
                p2 = p.replace("compliance action for", "audit policy for") if "compliance action for" in p else p.replace("audit policy for", "compliance action for")
            else:
                p2 = p.replace("invoke runbook tool for", "execute ops call for") if "invoke runbook tool for" in p else p.replace("execute ops call for", "invoke runbook tool for")
            out.append(
                HindsightTask(
                    task_id=t.task_id + ("" if force_primary else "_para"),
                    category=t.category,
                    family=t.family,
                    prompt=p2,
                    target_solution=t.target_solution,
                    source_docs=t.source_docs,
                    verifier_kind=t.verifier_kind,
                    verifier_spec=t.verifier_spec,
                )
            )
        return out

    @property
    def vocab_size(self) -> int:
        return ((self.tokenizer.vocab_size + 63) // 64) * 64

    def base_corpus_docs(self, tasks: Sequence[HindsightTask]) -> list[str]:
        docs: list[str] = []
        seen: set[str] = set()
        for t in tasks:
            for d in t.source_docs:
                if d not in seen:
                    seen.add(d)
                    docs.append(d)
        return docs

    def close(self) -> None:
        self.sqlite_world.close()


def per_token_key_align_loss(
    multi_q: torch.Tensor,  # (B, T_q, Q, key_dim)
    q_tgt: torch.Tensor,  # (B, T_q)
    w_keys: torch.Tensor,  # (B, E, key_dim)
    w_mask: torch.Tensor,  # (B, E) bool
    *,
    temperature: float = 0.08,
) -> torch.Tensor:
    """All-position dual-encoder alignment pairing EVERY answer query ``q_{b,s}`` with its write key ``k_{b,s}``!

    Unlike single-slot ``_key_alignment_loss`` (which pools all answer tokens to 1 doc key), this
    directly trains exact associative token-by-token KV lookup across 15-30+ token SQL, Python,
    and tool-call payloads!
    """
    bsz = multi_q.shape[0]
    q_pairs: list[torch.Tensor] = []
    k_pairs: list[torch.Tensor] = []
    q0_all = F.normalize(multi_q[:, :, 0, :].float(), dim=-1, eps=1e-6)
    wk_all = F.normalize(w_keys.float(), dim=-1, eps=1e-6)
    for b in range(bsz):
        q_pos = torch.nonzero(q_tgt[b] != -100, as_tuple=False).squeeze(-1)
        k_pos = torch.nonzero(w_mask[b], as_tuple=False).squeeze(-1)
        n_pair = min(int(q_pos.numel()), int(k_pos.numel()))
        if n_pair > 0:
            q_pairs.append(q0_all[b, q_pos[:n_pair]])
            k_pairs.append(wk_all[b, k_pos[:n_pair]])
    if not q_pairs:
        return multi_q.new_zeros(())
    q_cat = torch.cat(q_pairs, dim=0)  # (M, D)
    k_cat = torch.cat(k_pairs, dim=0)  # (M, D)
    # Cap pair pool at 256 to keep InfoNCE matmul fast and razor-sharp
    if q_cat.shape[0] > 256:
        idx = torch.linspace(0, q_cat.shape[0] - 1, steps=256, device=q_cat.device).long()
        q_cat = q_cat[idx]
        k_cat = k_cat[idx]
    m_cnt = q_cat.shape[0]
    labels = torch.arange(m_cnt, device=q_cat.device)
    logits = (q_cat @ k_cat.T) / float(temperature)
    loss_infonce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    loss_pull = (1.0 - (q_cat * k_cat).sum(dim=-1)).mean()
    return 0.5 * loss_infonce + 2.5 * loss_pull


@torch.no_grad()
def evaluate_agent_v2(
    model: Any,
    tokenizer: BenchTokenizer,
    tasks: Sequence[HindsightTask],
    *,
    sqlite_world: SQLiteWorld,
    device: torch.device,
    use_raw_context: bool = False,
    blank_kb: bool = False,
    max_new_tokens: int = 28,
    max_seq_len: int = 160,
) -> dict[str, Any]:
    """Evaluate exact live-execution Pass@1 across SQLite, Python exec, disjoint 3-hop & mock tools."""
    was_train = model.training
    model.eval()
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    try:
        total_loss = 0.0
        total_toks = 0
        for start in range(0, len(tasks), 32):
            sub = tasks[start : start + 32]
            x, y = encode_task_batch(sub, tokenizer, use_raw_context=use_raw_context, device=device, max_seq_len=max_seq_len)
            with _autocast_ctx(device, amp_dt):
                out = model(x, y, blank_kb=blank_kb)
            mask = y != -100
            n_m = int(mask.sum().item())
            if n_m > 0 and out.loss is not None:
                total_loss += float(out.loss.item()) * n_m
                total_toks += n_m
        nll = total_loss / max(total_toks, 1)

        prompts = [t.raw_context_prompt() if use_raw_context else t.prompt for t in tasks]
        preds = greedy_generate(
            model,
            tokenizer,
            prompts,
            max_new_tokens=max_new_tokens,
            device=device,
            blank_kb=blank_kb,
            max_seq_len=max_seq_len,
        )
        passed = 0
        by_fam: dict[str, list[int]] = {}
        failed_ids: list[str] = []
        for task, pred in zip(tasks, preds):
            ok, _ = verify_agent_v2_prediction(task, pred, sqlite_world=sqlite_world)
            by_fam.setdefault(task.family, [0, 0])
            by_fam[task.family][1] += 1
            if ok:
                passed += 1
                by_fam[task.family][0] += 1
            else:
                failed_ids.append(task.task_id)
        return {
            "pass_at_1": round(passed / max(len(tasks), 1), 4),
            "passed": passed,
            "total": len(tasks),
            "nll": round(nll, 4),
            "by_family": {k: round(v[0] / max(v[1], 1), 4) for k, v in sorted(by_fam.items())},
            "failed_task_ids": failed_ids,
        }
    finally:
        if was_train:
            model.train()


def _train_nokb_v2(
    model: NoKBModel,
    bench: AgentV2Benchmark,
    corpus_docs: Sequence[str],
    *,
    steps: int,
    batch_size: int,
    muon_lr: float,
    adamw_lr: float,
    device: torch.device,
    max_seq_len: int,
    seed: int,
    n_distractors: int = 16,
) -> dict[str, Any]:
    rng = random.Random(seed)
    opt = build_muon_adamw(model, muon_lr=muon_lr, adamw_lr=adamw_lr, weight_decay=0.01)
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    corp_ids, _, _ = encode_corpus_docs(corpus_docs, bench.tokenizer, device=device)
    c_inp = corp_ids[:, :-1]
    c_tgt = corp_ids[:, 1:].clone()
    c_tgt[c_tgt == bench.tokenizer.pad_id] = -100
    tasks = bench.train_tasks
    n_t = len(tasks)
    t0 = time.perf_counter()
    model.train()
    last_loss = 0.0
    for step in range(steps):
        opt.set_lr_scale(trapezoidal_lr_scale(step, steps))
        batch = [tasks[rng.randrange(n_t)] for _ in range(min(batch_size, n_t))]
        qx, qy = encode_task_batch(batch, bench.tokenizer, device=device, max_seq_len=max_seq_len)
        c_idx = torch.tensor([rng.randrange(c_inp.shape[0]) for _ in range(min(batch_size, c_inp.shape[0]))], device=device)
        opt.zero_grad()
        with _autocast_ctx(device, amp_dt):
            oq = model(qx, qy)
            oc = model(c_inp[c_idx], c_tgt[c_idx])
            assert oq.loss is not None and oc.loss is not None
            loss = oq.loss + 0.25 * oc.loss
        loss.backward()
        opt.clip_grad_norm_(2.0)
        opt.step()
        last_loss = float(oq.loss.detach().item())
    _sync_device(device)
    return {"final_loss": round(last_loss, 4), "step_ms": round((time.perf_counter() - t0) * 1000.0 / max(steps, 1), 2)}


def _train_lattice_v2(
    model: NanoLatticeModel,
    bench: AgentV2Benchmark,
    corpus_docs: Sequence[str],
    *,
    steps: int,
    seesaw_steps: int,
    batch_size: int,
    muon_lr: float,
    adamw_lr: float,
    device: torch.device,
    max_seq_len: int,
    seed: int,
    n_distractors: int = 16,
) -> dict[str, Any]:
    rng = random.Random(seed)
    opt = build_muon_adamw(model, muon_lr=muon_lr, adamw_lr=adamw_lr, weight_decay=0.01)
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    pad_id = bench.tokenizer.pad_id
    tasks = bench.train_tasks
    n_t = len(tasks)
    prim_docs = [t.source_docs[0] for t in tasks]
    aux_docs: list[str] = []
    seen_aux: set[str] = set()
    for t in tasks:
        for d in t.source_docs[1:]:
            if d not in seen_aux:
                seen_aux.add(d)
                aux_docs.append(d)
    prim_ids, prim_cue, prim_end = encode_corpus_docs(prim_docs, bench.tokenizer, device=device)
    aux_ids, aux_cue, aux_end = encode_corpus_docs(aux_docs, bench.tokenizer, device=device) if aux_docs else (None, None, None)
    corp_ids, corp_cue, corp_end = encode_corpus_docs(corpus_docs, bench.tokenizer, device=device)
    c_inp = corp_ids[:, :-1]
    c_tgt = corp_ids[:, 1:].clone()
    c_tgt[c_tgt == pad_id] = -100

    is_pt = model.writer_mode == "per_token"
    mh_indices = [i for i, t in enumerate(tasks) if len(t.source_docs) >= 2]
    mh_doc_len = max((len(t.source_docs) for t in tasks), default=1)
    model.memory.clear()
    model.train()
    t0 = time.perf_counter()
    last_loss = 0.0
    last_recon = 0.0
    last_align = 0.0
    suffix_steps = 0

    for step in range(steps):
        opt.set_lr_scale(trapezoidal_lr_scale(step, steps))
        chosen = rng.sample(range(n_t), min(batch_size, n_t))
        idx_t = torch.tensor(chosen, dtype=torch.long, device=device)
        batch = [tasks[i] for i in chosen]
        qx, qy = encode_task_batch(batch, bench.tokenizer, device=device, max_seq_len=max_seq_len)
        dist_pool = [i for i in range(n_t) if i not in set(chosen)]
        d_idx = rng.sample(dist_pool, min(max(0, int(n_distractors)), len(dist_pool)))
        d_t = torch.tensor(d_idx, dtype=torch.long, device=device) if d_idx else None

        use_suf_step = bool(is_pt and mh_indices and mh_doc_len >= 2 and rng.random() < 0.50)
        if use_suf_step:
            suffix_steps += 1

        opt.zero_grad()
        with _autocast_ctx(device, amp_dt):
            k_parts: list[torch.Tensor] = []
            v_parts: list[torch.Tensor] = []
            if is_pt:
                if d_t is not None and d_t.numel() > 0:
                    with torch.no_grad():
                        dk, dv, dm, _, _ = model.encode_per_token_kv(prim_ids[d_t], prim_cue[d_t], prim_end[d_t], pad_id=pad_id, use_suffix=False)
                    if bool(dm.any().item()):
                        k_parts.append(dk[dm].detach())
                        v_parts.append(dv[dm].detach())
                if use_suf_step:
                    # True inverse-causal suffix encoding across ordered multi-doc chains [d_0, d_1, d_2]
                    mh_draw = [mh_indices[rng.randrange(len(mh_indices))] for _ in range(min(8, len(mh_indices)))]
                    chain_docs = [d for mi in mh_draw for d in tasks[mi].source_docs[:mh_doc_len]]
                    c_ids, c_cue, c_end = encode_corpus_docs(chain_docs, bench.tokenizer, device=device)
                    sk, sv, sm, _, _ = model.encode_per_token_kv(
                        c_ids, c_cue, c_end, pad_id=pad_id, num_chunks_per_seq=mh_doc_len, use_suffix=True
                    )
                    if bool(sm.any().item()):
                        k_parts.append(sk[sm])
                        v_parts.append(sv[sm])
                elif aux_ids is not None and aux_ids.shape[0] > 0:
                    with torch.no_grad():
                        ak, av, am, _, _ = model.encode_per_token_kv(aux_ids, aux_cue, aux_end, pad_id=pad_id, use_suffix=False)
                    if bool(am.any().item()):
                        k_parts.append(ak[am].detach())
                        v_parts.append(av[am].detach())
                wk, wv, wm, wtgt, _ = model.encode_per_token_kv(prim_ids[idx_t], prim_cue[idx_t], prim_end[idx_t], pad_id=pad_id, use_suffix=False)
                if bool(wm.any().item()):
                    k_parts.append(wk[wm])
                    v_parts.append(wv[wm])
            else:
                if d_t is not None and d_t.numel() > 0:
                    with torch.no_grad():
                        dk, dv = model.encode_source_kv(prim_ids[d_t], prim_cue[d_t], prim_end[d_t], pad_id=pad_id)
                    k_parts.append(dk.detach())
                    v_parts.append(dv.detach())
                if aux_ids is not None and aux_ids.shape[0] > 0:
                    with torch.no_grad():
                        ak, av = model.encode_source_kv(aux_ids, aux_cue, aux_end, pad_id=pad_id)
                    k_parts.append(ak.detach())
                    v_parts.append(av.detach())
                wk, wv = model.encode_source_kv(prim_ids[idx_t], prim_cue[idx_t], prim_end[idx_t], pad_id=pad_id)
                k_parts.append(wk)
                v_parts.append(wv)

            all_k = torch.cat(k_parts, dim=0)
            all_v = torch.cat(v_parts, dim=0)
            ov = model.memory.write_sparse_overlay(all_k, all_v, differentiable=True)
            out_stu = model(qx, qy, kb_dropout=0.10, blank_kb=False, sparse_overlay=ov, exact_kv=(all_k, all_v))
            c_idx = torch.tensor([rng.randrange(c_inp.shape[0]) for _ in range(min(batch_size, c_inp.shape[0]))], device=device)
            out_corp = model(c_inp[c_idx], c_tgt[c_idx], blank_kb=True)
            assert out_stu.loss is not None and out_corp.loss is not None

            loss = out_stu.loss + 0.25 * out_corp.loss + 0.03 * out_stu.aux_loss
            mq = out_stu.extras.get("multi_q")
            if is_pt:
                recon_l = model.per_token_val_recon_loss(wv, wtgt, wm)
                align_l = per_token_key_align_loss(mq, qy, wk, wm) if mq is not None else out_stu.loss.new_zeros(())
                loss = loss + 0.25 * recon_l + 0.30 * align_l
                for s_i in (2, 3):
                    mq_s = out_stu.extras.get(f"multi_q_stage{s_i}")
                    if mq_s is not None:
                        loss = loss + 0.15 * per_token_key_align_loss(mq_s, qy, wk, wm)
                last_recon = float(recon_l.detach().item())
                last_align = float(align_l.detach().item())
            else:
                recon_l = model.value_span_recon_loss(wv, prim_ids[idx_t], prim_cue[idx_t]) if wv.shape[0] > 1 else out_stu.loss.new_zeros(())
                align_l = _key_alignment_loss(mq, qy, wk) if mq is not None else out_stu.loss.new_zeros(())
                loss = loss + 0.20 * recon_l + 0.25 * align_l
                for s_i in (2, 3):
                    mq_s = out_stu.extras.get(f"multi_q_stage{s_i}")
                    if mq_s is not None:
                        loss = loss + 0.15 * _key_alignment_loss(mq_s, qy, wk)
                last_recon = float(recon_l.detach().item())
                last_align = float(align_l.detach().item())

        loss.backward()
        opt.clip_grad_norm_(2.0)
        opt.step()
        last_loss = float(out_stu.loss.detach().item())

    _sync_device(device)
    train_step_ms = ((time.perf_counter() - t0) * 1000.0) / max(steps, 1)

    # Full 2-pass persistent KB ingestion (counting total lattice KV entries!)
    if is_pt:
        n_entries = model.ingest_per_token_documents(corp_ids, corp_cue, corp_end, pad_id=pad_id, clear_first=True)
    else:
        model.ingest_documents(corp_ids, corp_cue, corp_end, pad_id=pad_id, clear_first=True)
        n_entries = int(corp_ids.shape[0])

    raw_kb_eval = evaluate_agent_v2(
        model, bench.tokenizer, bench.eval_tasks, sqlite_world=bench.sqlite_world, device=device, max_seq_len=max_seq_len
    )
    print(
        f"    [pre-seesaw raw KB] seen={raw_kb_eval['pass_at_1']*100:.1f}% {raw_kb_eval['by_family']} | entries={n_entries}",
        flush=True,
    )

    touched_nodes = 0
    if seesaw_steps > 0:
        saved_req = {n: p.requires_grad for n, p in model.named_parameters()}
        for p in model.parameters():
            p.requires_grad_(False)
        # Gentler LR for dense per-token KV tables so shared nodes do not drift across 10K+ entries
        ss_lr = 1e-3 if is_pt else 3e-3
        updater = SparseNodeRMSUpdater(model.memory, lr=ss_lr, beta=0.95, anchor_weight=0.25, grad_clip=0.5, capture_anchor=True)
        model.eval()
        try:
            for _ in range(int(seesaw_steps)):
                sb_idx = rng.sample(range(n_t), min(batch_size, n_t))
                sb = [tasks[i] for i in sb_idx]
                sx, sy = encode_task_batch(sb, bench.tokenizer, device=device, max_seq_len=max_seq_len)
                leaves: list[tuple[int, torch.Tensor, torch.Tensor]] = []
                with _autocast_ctx(device, amp_dt):
                    out_ss = model(sx, sy, blank_kb=False, sparse_leaves=leaves)
                assert out_ss.loss is not None
                if not leaves:
                    continue
                out_ss.loss.backward()
                updater.step_leaves(leaves, preserve_blank_rows=True)
            touched_nodes = updater.touched_node_count
        finally:
            for n, p in model.named_parameters():
                p.requires_grad_(saved_req[n])

    return {
        "final_loss": round(last_loss, 4),
        "val_recon_loss": round(last_recon, 4),
        "key_align_loss": round(last_align, 4),
        "kb_entries_written": n_entries,
        "suffix_hindsight_steps": suffix_steps,
        "seesaw_touched_nodes": touched_nodes,
        "seen_eval_raw_kb_pre_seesaw": raw_kb_eval["pass_at_1"],
        "seen_eval_raw_kb_by_family": raw_kb_eval["by_family"],
        "step_ms": round(train_step_ms, 2),
    }


def _eval_zero_shot_transfer(
    model: NanoLatticeModel,
    bench: AgentV2Benchmark,
    xf_ids: torch.Tensor,
    xf_cue: torch.Tensor,
    xf_end: torch.Tensor,
    *,
    device: torch.device,
    max_seq_len: int,
) -> tuple[dict[str, Any], int]:
    from bench.baselines import ExactKVBank

    orig_mem = model.memory
    orig_ex = model.exact_kv_bank
    xf_mem = orig_mem.clone_detached(blank=True)
    xf_ex = ExactKVBank()
    if model.writer_mode == "per_token":
        n_xf_entries = model.ingest_per_token_documents(
            xf_ids, xf_cue, xf_end, pad_id=bench.tokenizer.pad_id, clear_first=True,
            target_memory=xf_mem, target_exact_bank=xf_ex,
        )
    else:
        model.ingest_documents(
            xf_ids, xf_cue, xf_end, pad_id=bench.tokenizer.pad_id, clear_first=True, target_memory=xf_mem
        )
        n_xf_entries = int(xf_ids.shape[0])
    model.memory = xf_mem
    model.exact_kv_bank = xf_ex
    try:
        res = evaluate_agent_v2(
            model,
            bench.tokenizer,
            bench.transfer_tasks,
            sqlite_world=bench.sqlite_world,
            device=device,
            max_seq_len=max_seq_len,
        )
        return res, n_xf_entries
    finally:
        model.memory = orig_mem
        model.exact_kv_bank = orig_ex
        del xf_mem, xf_ex


def run_agent_v2(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = _resolve_device(args.device)
    bench = AgentV2Benchmark(
        n_train_tasks=args.n_train_tasks,
        n_eval_tasks=args.n_eval_tasks,
        n_transfer_tasks=args.n_transfer_tasks,
        seed=args.seed,
    )
    try:
        preset_kw = dict(PRESETS[args.preset])
        preset_kw["max_seq_len"] = max(160, int(preset_kw.get("max_seq_len", 160)))
        lm_cfg = NanoLMConfig(vocab_size=bench.vocab_size, **preset_kw)  # type: ignore[arg-type]
        depths = _parse_depths(args.mem_depths)
        mem_dtype = _normalize_mem_dtype(args.mem_dtype)
        key_dim = args.key_dim if args.key_dim is not None else min(256, lm_cfg.n_embd)
        val_dim = args.value_dim if args.value_dim is not None else min(256, lm_cfg.n_embd)

        corpus_docs = bench.base_corpus_docs(bench.train_tasks)
        transfer_docs = bench.base_corpus_docs(bench.transfer_tasks)
        xf_ids, xf_cue, xf_end = encode_corpus_docs(transfer_docs, bench.tokenizer, device=device)

        arms_out: dict[str, Any] = {}
        modes = [m.strip() for m in args.arms.split(",") if m.strip()]

        for arm in modes:
            torch.manual_seed(args.seed)
            random.seed(args.seed)
            if arm == "nokb":
                nk = NoKBModel(lm_cfg).to(device)
                print(f"[agent_v2] Training NoKB ({_fmt_params(nk.active_param_count())} active) ...", flush=True)
                tr = _train_nokb_v2(
                    nk, bench, corpus_docs,
                    steps=args.steps + args.seesaw_steps,
                    batch_size=args.batch_size,
                    muon_lr=args.muon_lr,
                    adamw_lr=args.lr,
                    device=device,
                    max_seq_len=lm_cfg.max_seq_len,
                    seed=args.seed,
                )
                ev = evaluate_agent_v2(nk, bench.tokenizer, bench.eval_tasks, sqlite_world=bench.sqlite_world, device=device, max_seq_len=lm_cfg.max_seq_len)
                xf = evaluate_agent_v2(nk, bench.tokenizer, bench.transfer_tasks, sqlite_world=bench.sqlite_world, device=device, max_seq_len=lm_cfg.max_seq_len)
                arms_out[arm] = {
                    "active_params": nk.active_param_count(),
                    "stored_memory_params": 0,
                    "train": tr,
                    "seen_eval": ev,
                    "zero_shot_transfer": xf,
                }
                print(f"  [nokb] seen={ev['pass_at_1']*100:.1f}% {ev['by_family']} | xfer={xf['pass_at_1']*100:.1f}% {xf['by_family']}", flush=True)
                continue

            w_mode = "per_token" if arm.startswith("per_token") else "doc_pooled"
            lat_cfg = LatticeConfig(
                key_dim=key_dim,
                value_dim=val_dim,
                simplex_dim=16,
                num_paths=args.num_paths,
                dyadic_depths=depths,
                router_hidden_dim=min(2048, max(512, lm_cfg.n_embd * 2)),
                router_num_layers=2,
                dtype=mem_dtype,
                seed=args.seed,
            )
            m = NanoLatticeModel(
                lm_cfg,
                lattice_config=lat_cfg,
                num_queries=args.num_queries,
                num_kv_prefix_tokens=args.num_kv_prefix_tokens,
                channel_context_dim=args.channel_context_dim,
                hyper_lora_rank=args.hyper_lora_rank,
                hyper_lora_mode=args.hyper_lora_mode,
                channel_dropout_prob=args.channel_dropout,
                num_read_stages=args.read_stages,
                writer_mode=w_mode,
                exact_kv_top_k=int(args.exact_kv_top_k) if w_mode == "per_token" else 0,
                kv_salience_top_k=args.kv_salience_top_k if w_mode == "per_token" else 0,
                kv_slots_per_entry=args.kv_slots_per_entry if w_mode == "per_token" else 1,
                seed=args.seed,
            ).to(device)
            print(
                f"[agent_v2] Training {arm} (writer={w_mode}, stages={m.num_read_stages}, "
                f"{_fmt_params(m.active_param_count())} active / {_fmt_params(m.stored_memory_param_count())} mem) ...",
                flush=True,
            )
            tr = _train_lattice_v2(
                m, bench, corpus_docs,
                steps=args.steps,
                seesaw_steps=args.seesaw_steps,
                batch_size=args.batch_size,
                muon_lr=args.muon_lr,
                adamw_lr=args.lr,
                device=device,
                max_seq_len=lm_cfg.max_seq_len,
                seed=args.seed,
                n_distractors=args.distractors,
            )
            ev = evaluate_agent_v2(m, bench.tokenizer, bench.eval_tasks, sqlite_world=bench.sqlite_world, device=device, max_seq_len=lm_cfg.max_seq_len)
            orc = evaluate_agent_v2(m, bench.tokenizer, bench.eval_tasks, sqlite_world=bench.sqlite_world, device=device, use_raw_context=True, blank_kb=True, max_seq_len=lm_cfg.max_seq_len)
            xf, n_xf_entries = _eval_zero_shot_transfer(m, bench, xf_ids, xf_cue, xf_end, device=device, max_seq_len=lm_cfg.max_seq_len)
            arms_out[arm] = {
                "writer_mode": w_mode,
                "read_stages": m.num_read_stages,
                "active_params": m.active_param_count(),
                "stored_memory_params": m.stored_memory_param_count(),
                "transfer_kb_entries": n_xf_entries,
                "train": tr,
                "seen_eval": ev,
                "oracle_ceiling": orc,
                "zero_shot_transfer": xf,
            }
            print(
                f"  [{arm}] seen={ev['pass_at_1']*100:.1f}% {ev['by_family']} | "
                f"xfer={xf['pass_at_1']*100:.1f}% {xf['by_family']} | "
                f"oracle={orc['pass_at_1']*100:.1f}% | entries={tr['kb_entries_written']} step={tr['step_ms']:.1f}ms",
                flush=True,
            )
            m.memory.close_mmap()

        report = {
            "meta": {
                "preset": args.preset,
                "device": str(device),
                "n_layer": lm_cfg.n_layer,
                "n_embd": lm_cfg.n_embd,
                "vocab_size": bench.vocab_size,
                "steps": args.steps,
                "seesaw_steps": args.seesaw_steps,
                "read_stages": args.read_stages,
                "num_queries": args.num_queries,
                "num_kv_prefix_tokens": args.num_kv_prefix_tokens,
                "channel_context_dim": args.channel_context_dim,
                "hyper_lora_mode": args.hyper_lora_mode,
                "channel_dropout": args.channel_dropout,
                "mem_depths": list(depths),
                "mem_dtype": mem_dtype,
                "key_dim": key_dim,
                "value_dim": val_dim,
                "kv_slots_per_entry": args.kv_slots_per_entry,
                "n_train_tasks": args.n_train_tasks,
                "n_eval_tasks": args.n_eval_tasks,
                "n_transfer_tasks": args.n_transfer_tasks,
                "seed": args.seed,
            },
            "arms": arms_out,
        }
        if args.out_json:
            p = Path(args.out_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(report, indent=2) + "\n")
            print(f"[agent_v2] Wrote JSON report to {p}", flush=True)
        return report
    finally:
        bench.close()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Non-Cheatable Executable Agent Benchmark v2 (SQLite + Python + Disjoint 3-Hop + Tool Calls)")
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default="tiny")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--arms", default="nokb,doc_pooled,per_token", help="Comma-separated arms: nokb,doc_pooled,per_token")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seesaw-steps", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--muon-lr", type=float, default=1.5e-2)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--read-stages", type=int, default=2, choices=(1, 2, 3))
    ap.add_argument("--mem-depths", default="2,3,4,5,6,7")
    ap.add_argument("--key-dim", type=int, default=None)
    ap.add_argument("--value-dim", type=int, default=256)
    ap.add_argument("--num-paths", type=int, default=8)
    ap.add_argument("--num-queries", type=int, default=4)
    ap.add_argument("--num-kv-prefix-tokens", type=int, default=4)
    ap.add_argument("--channel-context-dim", type=int, default=None)
    ap.add_argument("--hyper-lora-rank", type=int, default=16)
    ap.add_argument("--hyper-lora-mode", choices=("direct", "shared_basis"), default="direct")
    ap.add_argument("--channel-dropout", type=float, default=0.20)
    ap.add_argument("--kv-salience-top-k", type=int, default=0)
    ap.add_argument("--exact-kv-top-k", type=int, default=0, help="Two-speed memory: top-K collision-free exact KV slots fused with graded lattice")
    ap.add_argument("--kv-slots-per-entry", type=int, default=1)
    ap.add_argument("--distractors", type=int, default=64, help="Extra distractor docs in each training overlay (train-vs-eval KB density parity)")
    ap.add_argument("--mem-dtype", default="bf16")
    ap.add_argument("--n-train-tasks", type=int, default=800)
    ap.add_argument("--n-eval-tasks", type=int, default=120)
    ap.add_argument("--n-transfer-tasks", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default=None)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    run_agent_v2(build_arg_parser().parse_args(argv))


if __name__ == "__main__":
    main()
