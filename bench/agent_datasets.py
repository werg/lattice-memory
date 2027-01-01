"""Real Multi-Turn Tool-Use, SQL-Agent & Coding Dataset Loaders (``bench.agent_datasets``).

Parses cached HuggingFace shards with **strict zero-answer-leakage** separation between:
- **External Writable KB Docs** (tool API specs, SQLite schemas, prior environment evidence,
  repo issue background/hints, library docstrings — NEVER the target answer/SQL/patch!),
- **Multi-Turn Frontier Prompt** (active user goal + recent `(action, observation)` turns), and
- **Target Next-Turn Action / SQL / Patch** (concise 24-32 token draft target).

Supported datasets (all cached locally under ``~/.cache/lattice-memory/shards`` or ``~/.cache/huggingface/hub``):
1. ``allenai/Dolci-Think-SFT-Olmo-Hybrid-Tool-Use-SA`` (``dolci_tool``): ID-disjoint split.
2. ``AgentGym/AgentTraj-L``:
   - ``sqlgym`` (DB-disjoint split! schema in KB, SQL query target).
   - ``tool_weather`` / ``tool_todo`` / ``tool_movie`` (trajectory-disjoint split! 7.5 KB tool manual
     split into per-action KB docs instead of bloating every prompt!).
3. ``AmazonScience/SWE-PolyBench_Verified`` (``swe_polybench``): **repo-disjoint** split across
   20 real GitHub repos (Java, JS, Python, TS); targets primary modified file path + first `+` patch hunk.
4. ``bigcode/bigcodebench-hard`` (``bigcodebench``): task-disjoint split; ``libs`` + ``doc_struct``
   in KB, function signature in prompt, leading ``canonical_solution`` target.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Sequence

import pyarrow.parquet as pq

from bench.real_general_eval import RealQAExample, _SHARD_ROOT

__all__ = [
    "load_agent_datasets",
    "tool_name_match",
    "file_hit_match",
    "sql_exec_tokens_f1",
]

csv.field_size_limit(sys.maxsize)

_ACTION_RE = re.compile(r"Action\s*:\s*([A-Za-z0-9_.\-]+)(?:\s+with\s+Action\s+Input\s*:\s*(.*))?", re.DOTALL)
_FC_RE = re.compile(r"<function_call[^>]*>(.*?)</function_call>|<tool_call[^>]*>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_SQL_BLOCK_RE = re.compile(r"```(?:sql)?\s*(SELECT|WITH|INSERT|UPDATE|DELETE)(.*?)```", re.DOTALL | re.IGNORECASE)
_DIFF_FILE_RE = re.compile(r"^diff --git a/(\S+)\s+b/(\S+)", re.MULTILINE)


def _extract_action_name(text: str) -> str:
    m = _ACTION_RE.search(text)
    if m:
        return m.group(1).strip().lower()
    m_fn = re.search(r'"name"\s*:\s*"([^"]+)"', text)
    if m_fn:
        return m_fn.group(1).strip().lower()
    m_tag = re.search(r"([a-z_][a-z0-9_]{2,})\s*\(", text, re.IGNORECASE)
    if m_tag:
        return m_tag.group(1).strip().lower()
    return ""


def tool_name_match(pred: str, gold: str) -> float:
    gp = _extract_action_name(gold)
    pp = _extract_action_name(pred)
    if not gp:
        return 0.0
    return 1.0 if (pp == gp or gp in pred.lower()) else 0.0


def file_hit_match(pred: str, gold: str) -> float:
    g_line = gold.splitlines()[0].split("::", 1)[0].strip().lower() if gold.strip() else ""
    if not g_line:
        return 0.0
    g_base = Path(g_line).name
    p_low = pred.lower()
    return 1.0 if (g_line in p_low or (len(g_base) >= 4 and g_base in p_low)) else 0.0


def sql_exec_tokens_f1(pred: str, gold: str) -> float:
    tok_re = re.compile(r"[a-zA-Z_][a-zA-Z0-9_.]*|[0-9]+(?:\.[0-9]+)?|[(),=<>!+\-*/]")
    pt = [t.lower() for t in tok_re.findall(pred)]
    gt = [t.lower() for t in tok_re.findall(gold)]
    if not pt or not gt:
        return 0.0
    from collections import Counter

    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        return 0.0
    return (2.0 * common) / (len(pt) + len(gt))


def _load_dolci_tool(max_train: int, max_eval: int, *, seed: int) -> tuple[list[RealQAExample], list[RealQAExample]]:
    p = _SHARD_ROOT / "allenai__Dolci-Think-SFT-Olmo-Hybrid-Tool-Use-SA/data/train-00000-of-00001.parquet"
    if not p.exists():
        return [], []
    rows = pq.read_table(p).to_pylist()
    rng = random.Random(seed)
    rng.shuffle(rows)
    exs: list[RealQAExample] = []
    for r in rows:
        msgs = r.get("messages") or []
        if len(msgs) < 3:
            continue
        sys_txt = str(msgs[0].get("content", "")) if msgs[0].get("role") == "system" else ""
        # Split tool catalog / signatures into compact KB docs (never leaked target!)
        fn_docs: list[str] = []
        if "<functions>" in sys_txt:
            inner = sys_txt.split("<functions>", 1)[1].split("</functions>", 1)[0].strip()
            for chunk_i in range(0, min(len(inner), 1800), 450):
                piece = inner[chunk_i : chunk_i + 450].strip()
                if piece:
                    fn_docs.append(f"[TOOL_SPEC] {piece}")
        elif sys_txt:
            fn_docs.append(f"[TOOL_SPEC] {sys_txt[:450]}")

        user_q = next((str(m.get("content", "")).strip() for m in msgs if m.get("role") == "user"), "")
        if not user_q:
            continue

        # Collect prior assistant/environment turns up to the FIRST crisp tool-call or final-answer target
        env_docs: list[str] = []
        hist: list[str] = [f"User: {user_q[:240]}"]
        for m in msgs[1:]:
            role = str(m.get("role", ""))
            content = str(m.get("content", "")).strip()
            if role == "user":
                continue
            if role == "environment":
                # Retrieved search/tool evidence strictly belongs in the external KB!
                clean_env = " ".join(content.split())[:520]
                if clean_env:
                    env_docs.append(f"[ENV_OBS] {clean_env}")
                    hist.append("Env: [obs stored in KB]")
                continue
            if role == "assistant":
                no_think = _THINK_RE.sub("", content).strip()
                m_fc = _FC_RE.search(no_think)
                target = ""
                if m_fc:
                    target = (m_fc.group(1) or m_fc.group(2) or "").strip()
                else:
                    target = " ".join(no_think.split())
                    m_bx = re.fullmatch(r"\\boxed\{(.+)\}", target)
                    if m_bx:
                        target = m_bx.group(1).strip()
                if len(target) >= 6:
                    kb_docs = tuple((env_docs[-2:] + fn_docs[:2])[:4])
                    if kb_docs:
                        exs.append(
                            RealQAExample(
                                ex_id=f"dolci_{r.get('id', len(exs))}_{len(hist)}",
                                family="dolci_tool",
                                prompt=f"[TOOL_TURN] {' | '.join(hist[-3:])}\nNext:".strip(),
                                answer=" ".join(target.split())[:220],
                                docs=kb_docs,
                                group_key=str(r.get("id", len(exs))),
                            )
                        )
                    break
                if len(exs) >= max_train + max_eval:
                    break
        if len(exs) >= max_train + max_eval:
            break
    # Strict trajectory ID-disjoint split
    groups: dict[str, list[RealQAExample]] = {}
    for e in exs:
        groups.setdefault(e.group_key, []).append(e)
    gids = sorted(groups.keys())
    rng.shuffle(gids)
    cut = max(1, int(len(gids) * 0.80))
    tr = [e for k in gids[:cut] for e in groups[k]][:max_train]
    ev = [e for k in gids[cut:] for e in groups[k]][:max_eval]
    return tr, ev


def _load_agenttraj_sqlgym(max_train: int, max_eval: int, *, seed: int) -> tuple[list[RealQAExample], list[RealQAExample]]:
    p = _SHARD_ROOT / "AgentGym__AgentTraj-L/sqlgym_train.json"
    if not p.exists():
        return [], []
    rows = json.loads(p.read_text())
    by_db: dict[str, list[RealQAExample]] = {}
    for idx, r in enumerate(rows):
        convs = r.get("conversations") or []
        if len(convs) < 4:
            continue
        setup = str(convs[2].get("value", "")).strip()
        ans_raw = str(convs[3].get("value", "")).strip()
        # Separate schema description (KB) from question (prompt) — zero answer leak!
        if "Question:" in setup:
            schema, q = setup.split("Question:", 1)
        elif "\n\n" in setup:
            parts = setup.rsplit("\n\n", 1)
            schema, q = parts[0], parts[1]
        else:
            continue
        schema = " ".join(schema.split()).strip()
        q = " ".join(q.split()).strip()
        db_id = schema.split()[0].strip(":.,") if schema else f"db_{idx}"

        m_sql = _SQL_BLOCK_RE.search(ans_raw)
        if m_sql:
            sql = " ".join((m_sql.group(1) + m_sql.group(2)).split())
        elif "Action Input:" in ans_raw:
            sql = " ".join(ans_raw.split("Action Input:", 1)[1].split())
        elif "SELECT " in ans_raw.upper():
            st = ans_raw.upper().index("SELECT ")
            sql = " ".join(ans_raw[st:].splitlines()[0].split())
        else:
            continue
        sql = sql.strip("` ;")[:240]
        if not schema or not q or not sql:
            continue
        # Split long schema into 2 compact KB docs so per_token writer captures all table columns!
        s_docs = [f"[SQL_SCHEMA] {schema[:520]}"]
        if len(schema) > 520:
            s_docs.append(f"[SQL_SCHEMA] db={db_id} {schema[520:1040]}")
        ex = RealQAExample(
            ex_id=f"sqlgym_{r.get('item_id', idx)}",
            family="sqlgym",
            prompt=f"[SQLGYM] db={db_id} Q: {q[:260]}\nSQL:",
            answer=sql,
            docs=tuple(s_docs),
            group_key=db_id,
        )
        by_db.setdefault(db_id, []).append(ex)
    dbs = sorted(by_db.keys())
    if not dbs:
        return [], []
    rng = random.Random(seed)
    rng.shuffle(dbs)
    cut = max(1, int(len(dbs) * 0.78))
    tr = [e for k in dbs[:cut] for e in by_db[k]]
    ev = [e for k in dbs[cut:] for e in by_db[k]]
    rng.shuffle(tr)
    rng.shuffle(ev)
    return tr[:max_train], ev[:max_eval]


def _load_agenttraj_tools(max_train: int, max_eval: int, *, seed: int) -> tuple[list[RealQAExample], list[RealQAExample]]:
    root = _SHARD_ROOT / "AgentGym__AgentTraj-L"
    files = ["tool_weather_train.json", "tool_todo_train.json", "tool_movie_train.json"]
    groups: dict[str, list[RealQAExample]] = {}
    for fn in files:
        p = root / fn
        if not p.exists():
            continue
        domain = fn.replace("_train.json", "")
        rows = json.loads(p.read_text())
        for idx, r in enumerate(rows):
            convs = r.get("conversations") or []
            if len(convs) < 4:
                continue
            manual = str(convs[0].get("value", ""))
            # Split the giant 7.5 KB tool manual into per-action KB docs (classic KB offloading!)
            action_docs = [f"[API_DOC] {' '.join(blk.split())[:360]}" for blk in manual.split("Name:")[1:] if blk.strip()]
            if not action_docs:
                continue
            gkey = f"{domain}_{r.get('item_id', idx)}"
            hist: list[str] = []
            for ti in range(2, len(convs) - 1, 2):
                hum = str(convs[ti].get("value", "")).strip()
                gpt = str(convs[ti + 1].get("value", "")).strip()
                m_act = _ACTION_RE.search(gpt)
                if not m_act:
                    continue
                act_name = m_act.group(1).strip()
                act_in = " ".join((m_act.group(2) or "{}").split())[:120]
                target = f"Action: {act_name} with Action Input: {act_in}"
                # Keep docs relevant to this action + 2 distractors so KB retrieval is genuinely exercised!
                rel = [d for d in action_docs if act_name.lower() in d.lower()][:2]
                dist = [d for d in action_docs if d not in rel][:2]
                docs = tuple((rel + dist)[:4])
                hum_short = " ".join(hum.replace("Now new trial starts. You should perform actions to accomplish the goal:", "").split())[:220]
                hist.append(hum_short)
                groups.setdefault(gkey, []).append(
                    RealQAExample(
                        ex_id=f"{gkey}_t{ti}",
                        family="agent_tool",
                        prompt=f"[{domain.upper()}] {' | '.join(hist[-2:])}\nNext:".strip(),
                        answer=target,
                        docs=docs,
                        group_key=gkey,
                    )
                )
                hist.append(f"{act_name}({act_in[:40]})")
                if len(groups[gkey]) >= 2:
                    break
    gkeys = sorted(groups.keys())
    if not gkeys:
        return [], []
    rng = random.Random(seed)
    rng.shuffle(gkeys)
    cut = max(1, int(len(gkeys) * 0.80))
    tr = [e for k in gkeys[:cut] for e in groups[k]]
    ev = [e for k in gkeys[cut:] for e in groups[k]]
    rng.shuffle(tr)
    rng.shuffle(ev)
    return tr[:max_train], ev[:max_eval]


def _load_swe_polybench(max_train: int, max_eval: int, *, seed: int) -> tuple[list[RealQAExample], list[RealQAExample]]:
    p = _SHARD_ROOT / "AmazonScience__SWE-PolyBench_Verified/test.csv"
    if not p.exists():
        return [], []
    by_repo: dict[str, list[RealQAExample]] = {}
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            repo = str(r.get("repo", "")).strip()
            lang = str(r.get("language", "")).strip()
            issue = " ".join(str(r.get("problem_statement", "")).split()).strip()
            hints = " ".join(str(r.get("hints_text", "")).split()).strip()
            patch = str(r.get("patch", ""))
            m_df = _DIFF_FILE_RE.search(patch)
            if not repo or not issue or not m_df:
                continue
            target_file = m_df.group(2).strip()
            added_lines = [
                ln[1:].strip()
                for ln in patch.splitlines()
                if ln.startswith("+") and not ln.startswith("+++") and len(ln[1:].strip()) >= 8
            ]
            first_add = added_lines[0][:120] if added_lines else ""
            target = f"{target_file} :: {first_add}".strip(" :")[:200]
            # KB docs hold ONLY issue details + hints (strictly ZERO patch/modified_nodes leakage!)
            docs = [f"[SWE_ISSUE] repo={repo} lang={lang}: {issue[:540]}"]
            if hints and hints.lower() != "none":
                docs.append(f"[SWE_HINT] {hints[:500]}")
            by_repo.setdefault(repo, []).append(
                RealQAExample(
                    ex_id=str(r.get("instance_id", len(by_repo))),
                    family="swe_polybench",
                    prompt=f"[SWE_FIX] repo={repo} lang={lang} Issue: {issue[:220]}\nFix:",
                    answer=target,
                    docs=tuple(docs),
                    group_key=repo,
                )
            )
    repos = sorted(by_repo.keys())
    if not repos:
        return [], []
    rng = random.Random(seed)
    rng.shuffle(repos)
    cut = max(1, int(len(repos) * 0.72))
    tr = [e for k in repos[:cut] for e in by_repo[k]]
    ev = [e for k in repos[cut:] for e in by_repo[k]]
    rng.shuffle(tr)
    rng.shuffle(ev)
    return tr[:max_train], ev[:max_eval]


def _load_bigcodebench(max_train: int, max_eval: int, *, seed: int) -> tuple[list[RealQAExample], list[RealQAExample]]:
    hub = Path.home() / ".cache/huggingface/hub/datasets--bigcode--bigcodebench-hard"
    pq_files = list(hub.rglob("*.parquet"))
    if not pq_files:
        return [], []
    rows = pq.read_table(pq_files[0]).to_pylist()
    rng = random.Random(seed)
    rng.shuffle(rows)
    exs: list[RealQAExample] = []
    for r in rows:
        tid = str(r.get("task_id", ""))
        code_p = str(r.get("code_prompt", "")).strip()
        sol = str(r.get("canonical_solution", "")).strip()
        doc_s = str(r.get("doc_struct", "")).strip()
        libs = str(r.get("libs", "")).strip()
        if not code_p or not sol:
            continue
        sol_short = " ; ".join(ln.strip() for ln in sol.splitlines() if ln.strip() and not ln.strip().startswith("#"))[:200]
        if not sol_short:
            continue
        docs = (f"[PY_SPEC] libs={libs} {doc_s[:520]}",)
        exs.append(
            RealQAExample(
                ex_id=tid,
                family="bigcodebench",
                prompt=f"[PY_CODE] {code_p[:260]}\nBody:",
                answer=sol_short,
                docs=docs,
                group_key=tid,
            )
        )
    cut = max(1, int(len(exs) * 0.72))
    return exs[:cut][:max_train], exs[cut:][:max_eval]


def load_agent_datasets(
    *,
    max_train_per_family: int = 320,
    max_eval_per_family: int = 80,
    families: Sequence[str] = ("dolci_tool", "sqlgym", "agent_tool", "swe_polybench", "bigcodebench"),
    seed: int = 42,
) -> tuple[list[RealQAExample], dict[str, list[RealQAExample]]]:
    """Load real multi-turn coding/tool/SWE datasets with strict unseen-group eval splits."""
    fset = set(families)
    tr_all: list[RealQAExample] = []
    ev_map: dict[str, list[RealQAExample]] = {}
    loaders: dict[str, Any] = {
        "dolci_tool": _load_dolci_tool,
        "sqlgym": _load_agenttraj_sqlgym,
        "agent_tool": _load_agenttraj_tools,
        "swe_polybench": _load_swe_polybench,
        "bigcodebench": _load_bigcodebench,
    }
    for name, fn in loaders.items():
        if name not in fset:
            continue
        tr, ev = fn(max_train_per_family, max_eval_per_family, seed=seed)
        if tr:
            tr_all.extend(tr)
        if ev:
            ev_map[name] = ev
    return tr_all, ev_map
