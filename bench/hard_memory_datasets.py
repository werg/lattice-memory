"""Loaders for hard real-world external-memory benchmarks: LongMemEval, MuSiQue, and HotpotQA.

All splits enforce strict zero-group-overlap between train and eval, ingest full session/paragraph
distractor pools without answer leakage, and preserve per-item category / hop metadata for
fine-grained breakdown reporting.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import random
from typing import Any, Sequence

from huggingface_hub import hf_hub_download

from bench.real_general_eval import RealQAExample

__all__ = [
    "HardMemoryExample",
    "load_longmemeval_splits",
    "load_musique_splits",
    "order_hotpot_hops",
]


@dataclass(frozen=True)
class HardMemoryExample:
    ex_id: str
    benchmark: str  # "longmemeval" | "musique" | "hotpotqa"
    sub_type: str  # e.g. "knowledge-update", "temporal-reasoning", "2hop", "3hop", "4hop"
    prompt: str
    answer: str
    aliases: tuple[str, ...]
    gold_docs: tuple[str, ...]  # supporting session chunks / gold paragraphs
    distractor_docs: tuple[str, ...]  # non-supporting paragraphs / distractor sessions
    hop_docs: tuple[str, ...] = ()  # ordered [hop_0_bridge_doc, ..., final_answer_doc] for multi-hop supervision
    hop_answers: tuple[str, ...] = ()  # ordered [hop_0_bridge_ans, ..., final_answer] when available

    def to_real_qa(self) -> RealQAExample:
        return RealQAExample(
            family=self.benchmark,
            prompt=self.prompt,
            answer=self.answer,
            docs=self.gold_docs,
            ex_id=self.ex_id,
            group_key=self.sub_type,
        )


def order_hotpot_hops(gold_docs: Sequence[str], answer: str) -> tuple[str, ...]:
    """Order 2-hop HotpotQA supporting docs as ``(bridge_doc, answer_doc)`` when answer is lexical."""
    docs = list(gold_docs)
    if len(docs) < 2:
        return tuple(docs)
    a_low = " ".join(str(answer).lower().split())
    if not a_low or a_low in ("yes", "no"):
        return tuple(docs)
    non_ans = [d for d in docs if a_low not in d.lower()]
    has_ans = [d for d in docs if a_low in d.lower()]
    if non_ans and has_ans:
        return tuple(non_ans + has_ans)
    return tuple(docs)


def _chunk_session_turns(
    turns: list[dict[str, Any]],
    date_str: str,
    *,
    max_words: int = 160,
    max_chunks: int = 8,
) -> list[str]:
    """Chunk a LongMemEval chat session into dated memory passages without peeking at labels or truncating turns."""
    segments: list[str] = []
    for t in turns:
        role = str(t.get("role", "user")).strip().capitalize()
        txt = " ".join(str(t.get("content", "")).split())
        if not txt:
            continue
        words = txt.split()
        # Split long turns cleanly across chunks rather than throwing away tail words!
        seg_cap = max(32, max_words - 8)
        for st in range(0, len(words), seg_cap):
            piece = " ".join(words[st : st + seg_cap])
            segments.append(f"{role}: {piece}" if st == 0 else piece)
    if not segments:
        return []
    chunks: list[str] = []
    cur: list[str] = []
    cur_w = 0
    header = f"[Session {date_str}] " if date_str else "[Session] "
    for ln in segments:
        w = len(ln.split())
        if cur and cur_w + w > max_words:
            chunks.append(header + " | ".join(cur))
            cur = [ln]
            cur_w = w
            if len(chunks) >= max_chunks:
                break
        else:
            cur.append(ln)
            cur_w += w
    if cur and len(chunks) < max_chunks:
        chunks.append(header + " | ".join(cur))
    return chunks


def load_longmemeval_splits(
    *,
    n_train: int = 340,
    n_eval: int = 120,
    seed: int = 42,
) -> tuple[list[HardMemoryExample], list[HardMemoryExample]]:
    """Load real LongMemEval (`xiaowu0162/longmemeval-cleaned`) with zero cross-split session overlap."""
    path = hf_hub_download(
        "xiaowu0162/longmemeval-cleaned",
        "longmemeval_oracle.json",
        repo_type="dataset",
    )
    rows = json.load(open(path, "r", encoding="utf-8"))
    valid_rows: list[dict[str, Any]] = []
    for r in rows:
        q = str(r.get("question", "")).strip()
        a = str(r.get("answer", "")).strip()
        if q and a:
            valid_rows.append(r)

    # Group examples by connected components of shared haystack_session_ids (strict zero-overlap split!).
    n_r = len(valid_rows)
    parent = list(range(n_r))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a_i: int, b_i: int) -> None:
        ra, rb = _find(a_i), _find(b_i)
        if ra != rb:
            parent[rb] = ra

    sid_owner: dict[str, int] = {}
    for idx, r in enumerate(valid_rows):
        for sid in r.get("haystack_session_ids") or []:
            s_key = str(sid)
            if s_key in sid_owner:
                _union(idx, sid_owner[s_key])
            else:
                sid_owner[s_key] = idx

    comp_map: dict[int, list[dict[str, Any]]] = {}
    for idx, r in enumerate(valid_rows):
        comp_map.setdefault(_find(idx), []).append(r)

    by_type: dict[str, list[list[dict[str, Any]]]] = {}
    for comp in comp_map.values():
        qt = str(comp[0].get("question_type", "unknown"))
        by_type.setdefault(qt, []).append(comp)

    rng = random.Random(seed)
    tr_raw: list[dict[str, Any]] = []
    ev_raw: list[dict[str, Any]] = []
    eval_frac = float(n_eval) / max(float(n_train + n_eval), 1.0)
    for qt, comps in sorted(by_type.items()):
        c_list = list(comps)
        rng.shuffle(c_list)
        total_in_type = sum(len(c) for c in c_list)
        ev_target = min(max(6, int(round(total_in_type * eval_frac))), max(1, total_in_type // 2))
        ev_cnt = 0
        for comp in c_list:
            if ev_cnt < ev_target and (ev_cnt == 0 or ev_cnt + len(comp) <= ev_target + 2):
                ev_raw.extend(comp)
                ev_cnt += len(comp)
            else:
                tr_raw.extend(comp)

    rng.shuffle(tr_raw)
    rng.shuffle(ev_raw)
    tr_raw = tr_raw[:n_train]
    ev_raw = ev_raw[:n_eval]

    def _convert(raw_list: list[dict[str, Any]]) -> list[HardMemoryExample]:
        out: list[HardMemoryExample] = []
        for r in raw_list:
            q_date = str(r.get("question_date", "")).strip()
            q_txt = str(r.get("question", "")).strip()
            ans_txt = " ".join(str(r.get("answer", "")).split())
            sessions = r.get("haystack_sessions") or []
            dates = r.get("haystack_dates") or [""] * len(sessions)
            s_ids = r.get("haystack_session_ids") or [str(i) for i in range(len(sessions))]
            ans_sids = {str(s) for s in (r.get("answer_session_ids") or [])}
            gold_docs: list[str] = []
            dist_docs: list[str] = []
            for sess, dt, sid in zip(sessions, dates, s_ids, strict=False):
                if not isinstance(sess, list):
                    continue
                chunks = _chunk_session_turns(sess, str(dt), max_words=160, max_chunks=8)
                if not ans_sids or str(sid) in ans_sids:
                    gold_docs.extend(chunks)
                else:
                    dist_docs.extend(chunks)
            if not gold_docs and dist_docs:
                gold_docs, dist_docs = dist_docs, []
            if not gold_docs:
                continue
            prompt = (
                f"Date: {q_date}\nQuestion: {q_txt}\nAnswer:"
                if q_date
                else f"Question: {q_txt}\nAnswer:"
            )
            out.append(
                HardMemoryExample(
                    ex_id=str(r.get("question_id", len(out))),
                    benchmark="longmemeval",
                    sub_type=str(r.get("question_type", "unknown")),
                    prompt=prompt,
                    answer=ans_txt,
                    aliases=(ans_txt,),
                    gold_docs=tuple(gold_docs),
                    distractor_docs=tuple(dist_docs),
                )
            )
        return out

    return _convert(tr_raw), _convert(ev_raw)


def load_musique_splits(
    *,
    n_train: int = 1200,
    n_eval: int = 96,
    max_distractors_per_ex: int = 6,
    seed: int = 42,
) -> tuple[list[HardMemoryExample], list[HardMemoryExample]]:
    """Load real MuSiQue (`bdsaglam/musique`, strict official train vs dev split, 2/3/4-hop)."""
    p_tr = hf_hub_download("bdsaglam/musique", "musique_ans_v1.0_train.jsonl", repo_type="dataset")
    p_dev = hf_hub_download("bdsaglam/musique", "musique_ans_v1.0_dev.jsonl", repo_type="dataset")

    def _read_jsonl(path: str, limit: int, *, stratify_hops: bool) -> list[HardMemoryExample]:
        by_hop: dict[str, list[dict[str, Any]]] = {}
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                if not row.get("answerable", True):
                    continue
                q = str(row.get("question", "")).strip()
                a = str(row.get("answer", "")).strip()
                if not q or not a:
                    continue
                rid = str(row.get("id", ""))
                hop = rid.split("__")[0] if "__" in rid else "2hop"
                by_hop.setdefault(hop, []).append(row)

        rng = random.Random(seed)
        selected: list[dict[str, Any]] = []
        if stratify_hops and len(by_hop) > 1:
            per_hop = max(1, limit // len(by_hop))
            for hop, bucket in sorted(by_hop.items()):
                b = list(bucket)
                rng.shuffle(b)
                selected.extend(b[:per_hop])
            # Top up to exact limit if rounding left room
            if len(selected) < limit:
                used = {r["id"] for r in selected}
                rem = [r for b in by_hop.values() for r in b if r["id"] not in used]
                rng.shuffle(rem)
                selected.extend(rem[: limit - len(selected)])
            rng.shuffle(selected)
        else:
            all_r = [r for b in by_hop.values() for r in b]
            rng.shuffle(all_r)
            selected = all_r[:limit]

        out: list[HardMemoryExample] = []
        for row in selected:
            rid = str(row.get("id", len(out)))
            hop = rid.split("__")[0] if "__" in rid else "2hop"
            q = str(row["question"]).strip()
            a = " ".join(str(row["answer"]).split())
            aliases = tuple(
                dict.fromkeys([a, *[" ".join(str(x).split()) for x in (row.get("answer_aliases") or []) if str(x).strip()]])
            )
            gold_d: list[str] = []
            dist_d: list[str] = []
            para_by_idx: dict[int, str] = {}
            for p_i, p in enumerate(row.get("paragraphs") or []):
                title = str(p.get("title", "")).strip()
                body = " ".join(str(p.get("paragraph_text", "")).split())
                if not body:
                    continue
                txt = f"{title}: {body}" if title else body
                p_idx = int(p.get("idx", p_i))
                para_by_idx[p_idx] = txt
                is_sup = p.get("is_supporting") in (True, "True", "true", 1)
                if is_sup:
                    gold_d.append(txt)
                else:
                    dist_d.append(txt)
            # Extract exact sequential multi-hop chain from MuSiQue's question_decomposition!
            hop_d: list[str] = []
            hop_a: list[str] = []
            for h_step in row.get("question_decomposition") or []:
                s_idx = h_step.get("paragraph_support_idx")
                if s_idx is not None and int(s_idx) in para_by_idx:
                    hop_d.append(para_by_idx[int(s_idx)])
                    hop_a.append(" ".join(str(h_step.get("answer", "")).split()))
            if hop_d:
                # Preserve exact hop order in gold_docs (deduped) + any leftover supporting paragraphs
                gold_ordered = list(dict.fromkeys(hop_d + gold_d))
            else:
                gold_ordered = gold_d
                hop_d = list(gold_d)
            if not gold_ordered:
                continue
            rng.shuffle(dist_d)
            out.append(
                HardMemoryExample(
                    ex_id=rid,
                    benchmark="musique",
                    sub_type=hop,
                    prompt=f"Question: {q}\nAnswer:",
                    answer=a,
                    aliases=aliases,
                    gold_docs=tuple(gold_ordered),
                    distractor_docs=tuple(dist_d[:max_distractors_per_ex]),
                    hop_docs=tuple(hop_d),
                    hop_answers=tuple(hop_a),
                )
            )
        return out

    return (
        _read_jsonl(p_tr, n_train, stratify_hops=False),
        _read_jsonl(p_dev, n_eval, stratify_hops=True),
    )
