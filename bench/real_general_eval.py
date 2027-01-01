"""Real-World General-Capability Giant-KB & Wide-Channel Benchmark (``bench.real_general_eval``).

Directly tests the core research thesis on **100% real human data** (zero synthetic templates,
zero fake SQL strings, zero pre-authored hint notes):

  *Can a much smaller core Transformer (``tiny`` / ``small``) coupled to a very large writable,
   meta-learnable external lattice KB (``188M -> 753M -> 1.51B INT4``) with very wide injection
   channels (``512D`` ctx, ``Q=8``, ``8`` virtual KV prefix tokens, direct nonlinear FFN fast
   weights ``(A_kb, B_kb)``, balanced gates + independent channel dropout) rival a much larger
   dense model (``medium`` / ``nanochat-d12``) across genuinely diverse general tasks?*

Real task families (GPT-2 BPE via ``tiktoken``, strict unseen-article / unseen-``db_id`` splits):
1. **``climbmix`` / ``finemath`` / ``code`` (General LM + Echo Recall):**
   Real web/math/code streams trained with full-resolution unpooled **reverse-causal suffix
   hindsight** (``k_c >= q_c``, annealed to strictly causal ``use_suffix=False``). Measures
   held-out NLL, PPL, BPB, ``rare_entity_nll``, and ``corpus_echo_nll``.
2. **``hotpotqa`` (Real Multi-Hop Wikipedia QA):**
   Supporting & distractor Wikipedia paragraphs ingested ONLY into the external writable KB
   (never in the prompt!). Evaluates real autoregressive **Exact Match**, **Token F1**, NLL,
   and **``KB-on`` vs ``blank_kb``** gap on unseen validation articles.
3. **``squad_v2`` (Real Reading Comprehension + Unanswerable Abstention):**
   Context paragraphs in the KB only; tests answer extraction (EM/F1) AND ``<no_answer>``
   abstention on unanswerable questions.
4. **``bird_sql`` (Real Enterprise Text-to-SQL on Unseen Databases):**
   Real schema/evidence notes ingested into the external KB only; strict split by ``db_id`` so
   eval databases are 100% unseen during training.
5. **Continual Writable Meta-Learning Check:**
   Freezes the core active backbone 100%, ingests unseen eval docs into the giant writable KB,
   measures **Step 0** (zero-shot KB write) vs **Step K** (anchored ``SparseNodeRMSUpdater``
   meta-updates on the sparse KB alone), plus retention on general LM (zero forgetting!).
6. **Full 5-Channel Wide Diagnostic:**
   Reports ``leave_one_out``, ``single_channel_only``, and ``live_channel_norms`` on real QA/SQL
   so every channel's true lift is measured cleanly.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
import string
import time
from typing import Any, Sequence

import pyarrow.parquet as pq
import tiktoken
import torch
import torch.nn.functional as F

from bench.baselines import ALL_KB_CHANNELS, NanoLatticeModel, NoKBModel
from bench.hindsight import run_suffix_hindsight_lm_step
from bench.nano_lm import PRESETS, NanoLMConfig, build_muon_adamw, trapezoidal_lr_scale
from bench.run_showcase import _autocast_ctx, _fmt_params, _normalize_mem_dtype, _parse_depths, _resolve_device, _sync_device
from lattice_memory import LatticeConfig, SparseNodeRMSUpdater

__all__ = [
    "RealQAExample",
    "RealGeneralSuite",
    "qa_exact_and_f1",
    "build_arg_parser",
    "run_real_general_eval",
]

_SHARD_ROOT = Path.home() / ".cache" / "lattice-memory" / "shards"
_NO_ANSWER_STR = "NO_ANSWER"


@dataclass(frozen=True)
class RealQAExample:
    ex_id: str
    family: str  # "hotpotqa" | "squad_v2" | "bird_sql"
    prompt: str
    answer: str
    docs: tuple[str, ...]
    group_key: str  # db_id for BIRD-SQL, article title/id for QA


def _norm_ans(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_exact_and_f1(pred: str, gold: str) -> tuple[float, float]:
    pn = _norm_ans(pred)
    gn = _norm_ans(gold)
    if not pn and not gn:
        return 1.0, 1.0
    if not pn or not gn:
        return 0.0, 0.0
    em = 1.0 if pn == gn else 0.0
    pt, gt = pn.split(), gn.split()
    common = Counter(pt) & Counter(gt)
    n_same = sum(common.values())
    if n_same == 0:
        return em, 0.0
    prec = n_same / len(pt)
    rec = n_same / len(gt)
    return em, (2.0 * prec * rec) / (prec + rec)


def _load_hotpot(path: Path, max_n: int, *, seed: int) -> list[RealQAExample]:
    rows = pq.read_table(path).to_pylist()
    rng = random.Random(seed)
    rng.shuffle(rows)
    out: list[RealQAExample] = []
    for r in rows:
        if len(out) >= max_n:
            break
        q = str(r.get("question", "")).strip()
        a = str(r.get("answer", "")).strip()
        ctx = r.get("context") or {}
        titles = ctx.get("title") or []
        sents = ctx.get("sentences") or []
        sup = set((r.get("supporting_facts") or {}).get("title") or [])
        if not q or not a or not titles:
            continue
        # Prioritize supporting paragraphs first + up to 2 distractors (keeps KB realistic & multi-hop!)
        sup_docs: list[str] = []
        dist_docs: list[str] = []
        for t, s_list in zip(titles, sents):
            body = " ".join(str(x).strip() for x in s_list).strip()
            if not body:
                continue
            txt = f"[WIKI] {t}: {body}"[:600]
            if t in sup:
                sup_docs.append(txt)
            else:
                dist_docs.append(txt)
        docs = tuple((sup_docs + dist_docs[:2])[:4])
        if not docs:
            continue
        out.append(RealQAExample(str(r.get("id", len(out))), "hotpotqa", f"[HOTPOT] Q: {q}\nA:", a, docs, str(r.get("id", len(out)))))
    return out


def _load_squad_v2(path: Path, max_n: int, *, seed: int) -> list[RealQAExample]:
    rows = pq.read_table(path).to_pylist()
    rng = random.Random(seed)
    rng.shuffle(rows)
    out: list[RealQAExample] = []
    for r in rows:
        if len(out) >= max_n:
            break
        q = str(r.get("question", "")).strip()
        ctx = str(r.get("context", "")).strip()
        title = str(r.get("title", "article")).strip()
        ans_d = r.get("answers") or {}
        texts = ans_d.get("text") or []
        a = str(texts[0]).strip() if texts else _NO_ANSWER_STR
        if not q or not ctx:
            continue
        doc = f"[SQUAD] {title}: {ctx}"[:650]
        out.append(RealQAExample(str(r.get("id", len(out))), "squad_v2", f"[SQUAD] Q: {q}\nA:", a, (doc,), title))
    return out


def _load_bird_sql(seed: int) -> tuple[list[RealQAExample], list[RealQAExample]]:
    d = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--birdsql--bird_sql_dev_20251106"
    f = next(d.rglob("dev_20251106*.json"), None)
    if f is None:
        return [], []
    rows = json.loads(f.read_text())
    by_db: dict[str, list[RealQAExample]] = {}
    for r in rows:
        db_id = str(r.get("db_id", "unknown"))
        q = str(r.get("question", "")).strip()
        ev = str(r.get("evidence", "")).strip()
        sql = " ".join(str(r.get("SQL", "")).split())[:300]
        if not q or not sql or not ev:
            continue
        # Store strictly question-free / answer-free domain rules & schema evidence in the KB!
        kb_doc = f"[DB_SCHEMA] db={db_id}. Domain rules: {ev}"[:500]
        ex = RealQAExample(
            ex_id=str(r.get("question_id", len(by_db))),
            family="bird_sql",
            prompt=f"[BIRD_SQL] db={db_id} Q: {q}\nSQL:",
            answer=sql,
            docs=(kb_doc,),
            group_key=db_id,
        )
        by_db.setdefault(db_id, []).append(ex)
    db_ids = sorted(by_db.keys())
    rng = random.Random(seed)
    rng.shuffle(db_ids)
    # Strict database-disjoint split: ~30% unseen db_ids held out!
    cut = max(1, int(len(db_ids) * 0.70))
    tr_out = [e for k in db_ids[:cut] for e in by_db[k]]
    ev_out = [e for k in db_ids[cut:] for e in by_db[k]]
    return tr_out, ev_out


def _read_text_column(path: Path, max_chars: int) -> list[str]:
    pf = pq.ParquetFile(path)
    col_name = next((c for c in ("text", "content", "document", "body") if c in pf.schema.names), pf.schema.names[0])
    docs: list[str] = []
    tot = 0
    for rg in range(pf.num_row_groups):
        for item in pf.read_row_group(rg, columns=[col_name]).column(0).to_pylist():
            if not item:
                continue
            s = str(item)
            docs.append(s)
            tot += len(s)
            if tot >= max_chars:
                return docs
    return docs


class RealGeneralSuite:
    """Unified GPT-2 BPE multi-domain benchmark: ClimbMix + FineMath + Code + HotpotQA + SQuAD v2 + BIRD-SQL."""

    def __init__(
        self,
        *,
        seq_len: int = 128,
        max_lm_tokens: int = 400_000,
        n_hotpot_train: int = 1200,
        n_hotpot_eval: int = 120,
        n_squad_train: int = 800,
        n_squad_eval: int = 120,
        seed: int = 42,
    ) -> None:
        self.seq_len = int(seq_len)
        self.enc = tiktoken.get_encoding("gpt2")
        self.eot = int(self.enc.eot_token)
        self.pad_id = 0  # remapped cleanly below if compact_vocab is used

        # 1. Load real QA / SQL datasets (strictly split by unseen article / db_id!)
        hp_tr = _load_hotpot(_SHARD_ROOT / "hotpotqa__hotpot_qa/distractor/train-00000-of-00002.parquet", n_hotpot_train, seed=seed)
        hp_ev = _load_hotpot(_SHARD_ROOT / "hotpotqa__hotpot_qa/distractor/validation-00000-of-00001.parquet", n_hotpot_eval, seed=seed + 1)
        sq_tr = _load_squad_v2(_SHARD_ROOT / "rajpurkar__squad_v2/squad_v2/train-00000-of-00001.parquet", n_squad_train, seed=seed)
        sq_ev = _load_squad_v2(_SHARD_ROOT / "rajpurkar__squad_v2/squad_v2/validation-00000-of-00001.parquet", n_squad_eval, seed=seed + 1)
        bird_tr, bird_ev = _load_bird_sql(seed=seed)

        self.qa_train: list[RealQAExample] = hp_tr + sq_tr + bird_tr
        self.hotpot_eval = hp_ev
        self.squad_eval = sq_ev
        self.bird_eval = bird_ev[:120]

        # 2. Load real pretraining streams (ClimbMix + optional FineMath + optional Code)
        lm_texts: list[str] = []
        total_bytes = 0
        lm_sources = [
            _SHARD_ROOT / "karpathy__climbmix-400b-shuffle/shard_00000.parquet",
            _SHARD_ROOT / "HuggingFaceTB__finemath/finemath-3plus/train-00000-of-00128.parquet",
            _SHARD_ROOT / "OpenCoder-LLM__opc-fineweb-code-corpus/data/train-00000-of-00510.parquet",
        ]
        present = [p for p in lm_sources if p.exists()]
        per_src_chars = max(200_000, (max_lm_tokens * 5) // max(len(present), 1))
        for p in present:
            lm_texts.extend(_read_text_column(p, max_chars=per_src_chars))
        rng = random.Random(seed)
        rng.shuffle(lm_texts)

        raw_lm_ids: list[int] = []
        for d in lm_texts:
            total_bytes += len(d.encode("utf-8", errors="ignore"))
            toks = self.enc.encode_ordinary(d)
            if toks:
                raw_lm_ids.extend(toks)
                raw_lm_ids.append(self.eot)
            if len(raw_lm_ids) >= max_lm_tokens:
                break
        raw_lm_ids = raw_lm_ids[:max_lm_tokens]
        self.bytes_per_token = float(total_bytes) / max(len(raw_lm_ids), 1)
        self.lm_sources_used = [p.parent.name for p in present]

        # Build compact GPT-2 BPE vocab across ALL active tokens in LM + QA + SQL (zero OOV!)
        used_ids: set[int] = set(raw_lm_ids)
        used_ids.add(self.eot)
        for split in (self.qa_train, self.hotpot_eval, self.squad_eval, self.bird_eval):
            for ex in split:
                for txt in (ex.prompt, ex.answer, *ex.docs):
                    used_ids.update(self.enc.encode_ordinary(txt))
        sorted_used = sorted(used_ids)
        # Reserve id 0 for pad_id
        self.orig_to_compact = {orig: i + 1 for i, orig in enumerate(sorted_used)}
        self.compact_to_orig = [self.eot] + sorted_used
        self.eos_id = self.orig_to_compact[self.eot]
        self._vocab_raw = len(self.compact_to_orig)

        lm_compact = torch.tensor([self.orig_to_compact[x] for x in raw_lm_ids], dtype=torch.long)
        cut = int(len(lm_compact) * 0.88)
        self.train_lm = lm_compact[:cut]
        self.val_lm = lm_compact[cut:]

        counts = Counter(self.train_lm.tolist())
        self._rare_table = torch.zeros(self.vocab_size, dtype=torch.bool)
        for tid in range(self.vocab_size):
            if counts.get(tid, 0) <= 3:
                self._rare_table[tid] = True

    @property
    def vocab_size(self) -> int:
        return ((self._vocab_raw + 63) // 64) * 64

    def encode_text(self, text: str, *, add_eos: bool = False) -> list[int]:
        ids = [self.orig_to_compact[x] for x in self.enc.encode_ordinary(text) if x in self.orig_to_compact]
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode_ids(self, ids: Sequence[int]) -> str:
        raw = [self.compact_to_orig[i] for i in ids if 0 < i < len(self.compact_to_orig) and i != self.eos_id]
        return self.enc.decode(raw)

    def nll_to_bpb(self, nll: float) -> float:
        import math

        return float(nll) / (math.log(2.0) * max(self.bytes_per_token, 1e-6))

    def encode_qa_batch(
        self, exs: Sequence[RealQAExample], *, device: torch.device, max_seq_len: int = 192
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inp_rows: list[list[int]] = []
        tgt_rows: list[list[int]] = []
        for ex in exs:
            p_ids = [self.eos_id] + self.encode_text(ex.prompt)
            a_ids = self.encode_text(ex.answer, add_eos=True)[:48]
            if not a_ids:
                a_ids = [self.eos_id]
            budget_p = max(8, max_seq_len - len(a_ids))
            if len(p_ids) > budget_p:
                p_ids = [p_ids[0]] + p_ids[-(budget_p - 1) :]
            full = p_ids + a_ids
            inp_rows.append(full[:-1])
            tgt_rows.append([-100] * (len(p_ids) - 1) + a_ids)
        max_l = max(len(r) for r in inp_rows)
        inp_t = torch.full((len(exs), max_l), self.pad_id, dtype=torch.long)
        tgt_t = torch.full((len(exs), max_l), -100, dtype=torch.long)
        for i, (ir, tr) in enumerate(zip(inp_rows, tgt_rows)):
            inp_t[i, : len(ir)] = torch.tensor(ir, dtype=torch.long)
            tgt_t[i, : len(tr)] = torch.tensor(tr, dtype=torch.long)
        return inp_t.to(device), tgt_t.to(device)

    def encode_docs(self, docs: Sequence[str], *, device: torch.device, max_doc_len: int = 160) -> torch.Tensor:
        if not docs:
            return torch.zeros((0, 8), dtype=torch.long, device=device)
        seqs = [([self.eos_id] + self.encode_text(d, add_eos=True))[:max_doc_len] for d in docs]
        max_l = max(max(len(s) for s in seqs), 4)
        out = torch.full((len(seqs), max_l), self.pad_id, dtype=torch.long)
        for i, s in enumerate(seqs):
            out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        return out.to(device)

    def sample_lm_multichunk(self, split: str, batch_size: int, num_chunks: int, rng: random.Random, device: torch.device) -> torch.Tensor:
        stream = self.train_lm if split == "train" else self.val_lm
        span = num_chunks * self.seq_len
        max_st = max(0, len(stream) - span)
        rows = [stream[rng.randint(0, max_st) :][:span].view(num_chunks, self.seq_len) for _ in range(batch_size)]
        return torch.stack(rows, dim=0).to(device)

    def val_corpus_chunks(self, n_chunks: int, device: torch.device) -> torch.Tensor:
        import numpy as np

        max_st = max(0, len(self.val_lm) - self.seq_len)
        starts = list(range(0, max_st + 1, self.seq_len))
        if len(starts) > n_chunks:
            lin = np.linspace(0, len(starts) - 1, num=n_chunks, dtype=np.int64)
            starts = [starts[int(i)] for i in lin]
        return torch.stack([self.val_lm[s : s + self.seq_len] for s in starts], dim=0).to(device)

    def corpus_echo_mask(self, tgt: torch.Tensor, corpus_chunks: torch.Tensor) -> torch.Tensor:
        in_c = torch.zeros(self.vocab_size, dtype=torch.bool, device=tgt.device)
        if corpus_chunks.numel() > 0:
            in_c.scatter_(0, corpus_chunks.to(tgt.device).clamp(0, self.vocab_size - 1).reshape(-1), True)
        rt = self._rare_table.to(tgt.device)
        safe = tgt.clamp(0, self.vocab_size - 1)
        return (tgt >= 0) & rt[safe] & in_c[safe]


@torch.no_grad()
def _eval_lm(
    model: Any,
    suite: RealGeneralSuite,
    corpus_chunks: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 16,
    batches: int = 12,
    blank_kb: bool = False,
) -> dict[str, Any]:
    import math

    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    was_train = model.training
    model.eval()
    if isinstance(model, NanoLatticeModel) and not blank_kb:
        model.ingest_per_token_documents(corpus_chunks, pad_id=-1, clear_first=True)
    rng = random.Random(999)
    tot_loss = tot_tok = rare_loss = rare_tok = echo_loss = echo_tok = 0.0
    try:
        for _ in range(batches):
            mc = suite.sample_lm_multichunk("val", batch_size, 2, rng, device=device)
            prev_c, curr_c = mc[:, 0, :], mc[:, 1, :]
            inp, tgt = curr_c[:, :-1], curr_c[:, 1:]
            with _autocast_ctx(device, amp_dt):
                if isinstance(model, NanoLatticeModel) and not blank_kb:
                    wk, wv, wm, _, _ = model.encode_per_token_kv(prev_c, pad_id=-1, use_suffix=False)
                    ov = model.memory.write_sparse_overlay(wk[wm], wv[wm], differentiable=False)
                    out = model(inp, tgt, sparse_overlay=ov, exact_kv=(wk[wm], wv[wm]))
                else:
                    out = model(inp, tgt, blank_kb=blank_kb)
            per_tok = F.cross_entropy(out.logits.float().reshape(-1, out.logits.shape[-1]), tgt.reshape(-1), reduction="none").reshape_as(tgt)
            tot_loss += float(per_tok.sum().item())
            tot_tok += float(tgt.numel())
            rm = suite._rare_table.to(device)[tgt.clamp(0, suite.vocab_size - 1)]
            if bool(rm.any().item()):
                rare_loss += float(per_tok[rm].sum().item())
                rare_tok += float(rm.sum().item())
            em = suite.corpus_echo_mask(tgt, corpus_chunks)
            if bool(em.any().item()):
                echo_loss += float(per_tok[em].sum().item())
                echo_tok += float(em.sum().item())
        v_nll = tot_loss / max(tot_tok, 1.0)
        r_nll = rare_loss / max(rare_tok, 1.0) if rare_tok > 0 else v_nll
        e_nll = echo_loss / max(echo_tok, 1.0) if echo_tok > 0 else v_nll
        return {
            "val_nll": round(v_nll, 4),
            "val_ppl": round(math.exp(min(v_nll, 20.0)), 2),
            "val_bpb": round(suite.nll_to_bpb(v_nll), 4),
            "rare_nll": round(r_nll, 4),
            "echo_nll": round(e_nll, 4),
            "echo_tokens": int(echo_tok),
        }
    finally:
        if was_train:
            model.train()


def _encode_qa_prompt_and_target(
    suite: RealGeneralSuite,
    exs: Sequence[RealQAExample],
    *,
    device: torch.device,
    max_seq_len: int = 192,
    draft_len: int = 24,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed-width ``(prompt_ids [B, P], target_ids [B, D])`` for parallel chunk-draft training."""
    p_rows: list[list[int]] = []
    t_rows: list[list[int]] = []
    max_p = max(8, max_seq_len - draft_len)
    for ex in exs:
        p = [suite.eos_id] + suite.encode_text(ex.prompt)
        if len(p) > max_p:
            p = [p[0]] + p[-(max_p - 1) :]
        a = suite.encode_text(ex.answer, add_eos=True)[:draft_len]
        if not a:
            a = [suite.eos_id]
        p_rows.append(p)
        t_rows.append(a)
    p_len = max(len(r) for r in p_rows)
    d_len = max(len(r) for r in t_rows)
    p_t = torch.full((len(exs), p_len), suite.pad_id, dtype=torch.long)
    t_t = torch.full((len(exs), d_len), -100, dtype=torch.long)
    for i, (pr, tr) in enumerate(zip(p_rows, t_rows)):
        p_t[i, : len(pr)] = torch.tensor(pr, dtype=torch.long)
        t_t[i, : len(tr)] = torch.tensor(tr, dtype=torch.long)
    return p_t.to(device), t_t.to(device)


@torch.no_grad()
def _eval_qa_chunk_draft(
    model: Any,
    suite: RealGeneralSuite,
    exs: Sequence[RealQAExample],
    *,
    device: torch.device,
    draft_len: int = 24,
    refine_steps: int = 1,
    max_seq_len: int = 192,
    max_gen_eval: int = 64,
    blank_kb: bool = False,
    ingest_docs: bool = False,
) -> dict[str, Any]:
    if not exs:
        return {"em": 0.0, "f1": 0.0, "tok_per_s": 0.0, "ms_per_ex": 0.0}
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    was_train = model.training
    model.eval()
    try:
        if isinstance(model, NanoLatticeModel) and not blank_kb and ingest_docs:
            all_docs = list({d for ex in exs for d in ex.docs})
            d_ids = suite.encode_docs(all_docs, device=device)
            model.ingest_per_token_documents(d_ids, pad_id=suite.pad_id, clear_first=True)
        eval_gen = exs[: min(len(exs), max(0, int(max_gen_eval)))]
        em_sum = f1_sum = 0.0
        abst_ok = abst_tot = 0
        tot_tok = 0
        _sync_device(device)
        t0 = time.perf_counter()
        for ex in eval_gen:
            ids = [suite.eos_id] + suite.encode_text(ex.prompt)
            ids = ids[-(max_seq_len - draft_len) :]
            cur = torch.tensor([ids], dtype=torch.long, device=device)
            with _autocast_ctx(device, amp_dt):
                draft = model.chunk_draft_generate(
                    cur, draft_len=draft_len, refine_steps=refine_steps, eos_id=suite.eos_id, blank_kb=blank_kb
                )
            gen: list[int] = []
            for tid in draft[0].tolist():
                if tid == suite.eos_id or tid == suite.pad_id:
                    break
                gen.append(int(tid))
            tot_tok += draft_len
            pred = suite.decode_ids(gen)
            em, f1 = qa_exact_and_f1(pred, ex.answer)
            em_sum += em
            f1_sum += f1
            if ex.answer == _NO_ANSWER_STR:
                abst_tot += 1
                if _NO_ANSWER_STR.lower() in pred.lower():
                    abst_ok += 1
        _sync_device(device)
        dt_s = max(time.perf_counter() - t0, 1e-6)
        res: dict[str, Any] = {
            "refine_steps": int(refine_steps),
            "em": round(em_sum / max(len(eval_gen), 1), 4),
            "f1": round(f1_sum / max(len(eval_gen), 1), 4),
            "tok_per_s": round(tot_tok / dt_s, 1),
            "ms_per_ex": round((dt_s * 1000.0) / max(len(eval_gen), 1), 2),
        }
        if abst_tot > 0:
            res["abstention_acc"] = round(abst_ok / abst_tot, 4)
        return res
    finally:
        if was_train:
            model.train()


@torch.no_grad()
def _eval_qa(
    model: Any,
    suite: RealGeneralSuite,
    exs: Sequence[RealQAExample],
    *,
    device: torch.device,
    max_new_tokens: int = 24,
    max_seq_len: int = 192,
    max_gen_eval: int = 64,
    blank_kb: bool = False,
    disabled_channels: Sequence[str] | None = None,
    ingest_docs: bool = True,
) -> dict[str, Any]:
    if not exs:
        return {"nll": 0.0, "em": 0.0, "f1": 0.0, "total": 0}
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    was_train = model.training
    model.eval()
    try:
        if isinstance(model, NanoLatticeModel) and not blank_kb and ingest_docs:
            all_docs = list({d for ex in exs for d in ex.docs})
            d_ids = suite.encode_docs(all_docs, device=device)
            model.ingest_per_token_documents(d_ids, pad_id=suite.pad_id, clear_first=True)
        tot_loss = 0.0
        tot_tok = 0
        for st in range(0, len(exs), 16):
            sub = exs[st : st + 16]
            x, y = suite.encode_qa_batch(sub, device=device, max_seq_len=max_seq_len)
            with _autocast_ctx(device, amp_dt):
                out = model(x, y, blank_kb=blank_kb, disabled_channels=disabled_channels)
            m = y != -100
            nm = int(m.sum().item())
            if nm > 0 and out.loss is not None:
                tot_loss += float(out.loss.item()) * nm
                tot_tok += nm
        nll = tot_loss / max(tot_tok, 1)

        em_sum = f1_sum = 0.0
        abst_ok = abst_tot = 0
        eval_gen = exs[: min(len(exs), max(0, int(max_gen_eval)))]
        tot_gen_toks = 0
        _sync_device(device)
        t_gen0 = time.perf_counter()
        for ex in eval_gen:
            ids = [suite.eos_id] + suite.encode_text(ex.prompt)
            ids = ids[-(max_seq_len - max_new_tokens) :]
            cur = torch.tensor([ids], dtype=torch.long, device=device)
            gen: list[int] = []
            for _ in range(max_new_tokens):
                with _autocast_ctx(device, amp_dt):
                    out = model(cur, blank_kb=blank_kb, disabled_channels=disabled_channels)
                nxt = int(out.logits[0, -1, :].float().argmax(dim=-1).item())
                if nxt == suite.eos_id or nxt == suite.pad_id:
                    break
                gen.append(nxt)
                cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
                if cur.shape[1] >= max_seq_len:
                    break
            tot_gen_toks += max(1, len(gen))
            pred = suite.decode_ids(gen)
            em, f1 = qa_exact_and_f1(pred, ex.answer)
            em_sum += em
            f1_sum += f1
            if ex.answer == _NO_ANSWER_STR:
                abst_tot += 1
                if _NO_ANSWER_STR.lower() in pred.lower():
                    abst_ok += 1
        _sync_device(device)
        gen_s = max(time.perf_counter() - t_gen0, 1e-6)
        res: dict[str, Any] = {
            "nll": round(nll, 4),
            "em": round(em_sum / max(len(eval_gen), 1), 4),
            "f1": round(f1_sum / max(len(eval_gen), 1), 4),
            "tok_per_s": round(tot_gen_toks / gen_s, 1) if eval_gen else 0.0,
            "ms_per_ex": round((gen_s * 1000.0) / max(len(eval_gen), 1), 2) if eval_gen else 0.0,
            "total": len(exs),
        }
        if abst_tot > 0:
            res["abstention_acc"] = round(abst_ok / abst_tot, 4)
        return res
    finally:
        if was_train:
            model.train()


def run_real_general_eval(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = _resolve_device(args.device)
    suite = RealGeneralSuite(
        seq_len=args.seq_len,
        max_lm_tokens=args.max_lm_tokens,
        n_hotpot_train=args.n_hotpot_train,
        n_hotpot_eval=args.n_hotpot_eval,
        n_squad_train=args.n_squad_train,
        n_squad_eval=args.n_squad_eval,
        seed=args.seed,
    )
    print(
        f"[real_eval] Loaded GPT-2 BPE suite: vocab={suite.vocab_size} | lm_sources={suite.lm_sources_used} "
        f"| train_lm={len(suite.train_lm)} val_lm={len(suite.val_lm)} | qa_train={len(suite.qa_train)} "
        f"| hotpot_ev={len(suite.hotpot_eval)} squad_ev={len(suite.squad_eval)} bird_ev={len(suite.bird_eval)}",
        flush=True,
    )
    depths = _parse_depths(args.mem_depths)
    mem_dtype = _normalize_mem_dtype(args.mem_dtype)
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    val_corpus = suite.val_corpus_chunks(args.corpus_chunks, device=device)

    results: dict[str, Any] = {}
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        # Arm format: "nokb:<preset>" | "lattice:<preset>"
        kind, preset = arm.split(":", 1) if ":" in arm else ("lattice", arm)
        preset_kw = dict(PRESETS[preset])
        preset_kw["max_seq_len"] = max(192, args.seq_len)
        lm_cfg = NanoLMConfig(vocab_size=suite.vocab_size, **preset_kw)  # type: ignore[arg-type]

        if kind == "nokb":
            model: Any = NoKBModel(lm_cfg).to(device)
        else:
            key_dim = args.key_dim if args.key_dim is not None else min(512, lm_cfg.n_embd)
            ctx_dim = args.channel_context_dim if args.channel_context_dim is not None else min(512, lm_cfg.n_embd)
            lat_cfg = LatticeConfig(
                key_dim=key_dim,
                value_dim=args.value_dim,
                simplex_dim=16,
                num_paths=args.num_paths,
                dyadic_depths=depths,
                router_hidden_dim=min(2048, max(512, lm_cfg.n_embd * 2)),
                router_num_layers=2,
                dtype=mem_dtype,
                seed=args.seed,
            )
            model = NanoLatticeModel(
                lm_cfg,
                lattice_config=lat_cfg,
                num_queries=args.num_queries,
                num_kv_prefix_tokens=args.num_kv_prefix_tokens,
                hyper_lora_rank=args.hyper_lora_rank,
                hyper_lora_mode=args.hyper_lora_mode,
                channel_dropout_prob=args.channel_dropout,
                channel_context_dim=ctx_dim,
                num_read_stages=args.read_stages,
                writer_mode="per_token",
                share_backbone_writer=bool(args.share_backbone_writer),
                exact_kv_top_k=int(args.exact_kv_top_k),
                kv_salience_top_k=args.kv_salience_top_k,
                seed=args.seed,
            ).to(device)

        print(
            f"[real_eval] Training {arm} ({_fmt_params(model.active_param_count())} active / "
            f"{_fmt_params(model.stored_memory_param_count())} mem) for {args.steps} steps ...",
            flush=True,
        )
        opt = build_muon_adamw(model, muon_lr=args.muon_lr, adamw_lr=args.lr, weight_decay=0.01)
        rng = random.Random(args.seed)
        model.train()
        if isinstance(model, NanoLatticeModel):
            model.memory.clear()
        t0 = time.perf_counter()
        last_lm = last_qa = 0.0

        for step in range(args.steps):
            opt.set_lr_scale(trapezoidal_lr_scale(step, args.steps))
            opt.zero_grad()
            with _autocast_ctx(device, amp_dt):
                # Mix: (1) real general LM w/ shared reverse-causal suffix hindsight + causal overlay,
                #      (2) real QA/SQL autoregressive, and (3) real QA/SQL parallel bidir chunk draft!
                slot = step % 3 if args.train_chunk_draft else (step % 2)
                if slot == 0:
                    h_c = max(2, int(args.hindsight_chunks))
                    mc = suite.sample_lm_multichunk("train", max(2, args.batch_size // h_c), h_c, rng, device=device)
                    if isinstance(model, NanoLatticeModel):
                        prog = float(step) / max(1.0, float(args.steps))
                        use_h = rng.random() < (0.7 * max(0.0, 1.0 - prog / 0.75))
                        if use_h:
                            bg = suite.sample_lm_multichunk("train", 2, 1, rng, device=device).squeeze(1)
                            loss, st_lm = run_suffix_hindsight_lm_step(
                                model, mc, kb_dropout=0.10, bg_chunks=bg
                            )
                            last_lm = st_lm["ce_loss"]
                        else:
                            # Strictly causal prefix -> next-chunk through the graded lattice overlay
                            # so router, lattice keys/values, and all 5 injection channels train on real LM.
                            prev_c, curr_c = mc[:, 0, :], mc[:, 1, :]
                            wk, wv, wm, wtgt, _ = model.encode_per_token_kv(
                                prev_c, pad_id=-1, use_suffix=False
                            )
                            ov = model.memory.write_sparse_overlay(wk[wm], wv[wm], differentiable=True)
                            out_lm = model(curr_c[:, :-1], curr_c[:, 1:], kb_dropout=0.10, sparse_overlay=ov, exact_kv=(wk[wm], wv[wm]))
                            assert out_lm.loss is not None
                            recon_lm = model.per_token_val_recon_loss(wv, wtgt, wm)
                            loss = out_lm.loss + 0.03 * out_lm.aux_loss + 0.10 * recon_lm
                            last_lm = float(out_lm.loss.detach().item())
                    else:
                        seq = mc.reshape(-1, suite.seq_len)
                        out_lm = model(seq[:, :-1], seq[:, 1:])
                        assert out_lm.loss is not None
                        loss = out_lm.loss
                        last_lm = float(loss.detach().item())
                elif slot == 1:
                    sub = [suite.qa_train[rng.randrange(len(suite.qa_train))] for _ in range(min(args.qa_batch_size, len(suite.qa_train)))]
                    qx, qy = suite.encode_qa_batch(sub, device=device, max_seq_len=lm_cfg.max_seq_len)
                    if isinstance(model, NanoLatticeModel):
                        all_d = [d for ex in sub for d in ex.docs[:2]]
                        d_ids = suite.encode_docs(all_d, device=device)
                        wk, wv, wm, wtgt, _ = model.encode_per_token_kv(d_ids, pad_id=suite.pad_id, use_suffix=False)
                        ov = model.memory.write_sparse_overlay(wk[wm], wv[wm], differentiable=True)
                        out_q = model(qx, qy, kb_dropout=0.10, sparse_overlay=ov, exact_kv=(wk[wm], wv[wm]))
                        assert out_q.loss is not None
                        recon_q = model.per_token_val_recon_loss(wv, wtgt, wm)
                        loss = out_q.loss + 0.03 * out_q.aux_loss + 0.10 * recon_q
                        last_qa = float(out_q.loss.detach().item())
                    else:
                        out_q = model(qx, qy)
                        assert out_q.loss is not None
                        loss = out_q.loss
                        last_qa = float(loss.detach().item())
                else:
                    sub = [suite.qa_train[rng.randrange(len(suite.qa_train))] for _ in range(min(args.qa_batch_size, len(suite.qa_train)))]
                    px, ty = _encode_qa_prompt_and_target(suite, sub, device=device, max_seq_len=lm_cfg.max_seq_len, draft_len=24)
                    if isinstance(model, NanoLatticeModel):
                        all_d = [d for ex in sub for d in ex.docs[:2]]
                        d_ids = suite.encode_docs(all_d, device=device)
                        wk, wv, wm, wtgt, _ = model.encode_per_token_kv(d_ids, pad_id=suite.pad_id, use_suffix=False)
                        ov = model.memory.write_sparse_overlay(wk[wm], wv[wm], differentiable=True)
                        out_d = model.chunk_draft_loss(px, ty, kb_dropout=0.10, sparse_overlay=ov, exact_kv=(wk[wm], wv[wm]))
                        assert out_d.loss is not None
                        recon_d = model.per_token_val_recon_loss(wv, wtgt, wm)
                        loss = out_d.loss + 0.03 * out_d.aux_loss + 0.10 * recon_d
                        last_qa = float(out_d.loss.detach().item())
                    else:
                        out_d = model.chunk_draft_loss(px, ty)
                        assert out_d.loss is not None
                        loss = out_d.loss
                        last_qa = float(loss.detach().item())
            loss.backward()
            opt.clip_grad_norm_(1.5)
            opt.step()
            if (step + 1) % max(1, args.steps // 4) == 0 or (step + 1) == args.steps:
                ms = ((time.perf_counter() - t0) * 1000.0) / (step + 1)
                print(f"  [{arm}] step {step+1}/{args.steps} | lm={last_lm:.3f} qa={last_qa:.3f} | {ms:.1f} ms/step", flush=True)

        _sync_device(device)
        step_ms = ((time.perf_counter() - t0) * 1000.0) / max(args.steps, 1)

        # Evaluate across ALL 4 real domains!
        lm_ev = _eval_lm(model, suite, val_corpus, device=device, batch_size=max(4, args.batch_size // 2))
        hp_ev = _eval_qa(model, suite, suite.hotpot_eval, device=device, max_seq_len=lm_cfg.max_seq_len, max_gen_eval=args.eval_gen_limit)
        hp_draft: dict[str, Any] = {}
        if args.eval_chunk_draft:
            for r_s in (1, 2, 4):
                hp_draft[f"R{r_s}"] = _eval_qa_chunk_draft(
                    model, suite, suite.hotpot_eval, device=device, draft_len=24,
                    refine_steps=r_s, max_seq_len=lm_cfg.max_seq_len, max_gen_eval=args.eval_gen_limit,
                    ingest_docs=False,
                )
        sq_ev = _eval_qa(model, suite, suite.squad_eval, device=device, max_seq_len=lm_cfg.max_seq_len, max_gen_eval=args.eval_gen_limit)
        bd_ev = _eval_qa(model, suite, suite.bird_eval, device=device, max_new_tokens=32, max_seq_len=lm_cfg.max_seq_len, max_gen_eval=args.eval_gen_limit)

        entry: dict[str, Any] = {
            "active_params": model.active_param_count(),
            "stored_memory_params": model.stored_memory_param_count(),
            "step_ms": round(step_ms, 2),
            "general_lm": lm_ev,
            "hotpotqa_unseen": hp_ev,
            "hotpotqa_chunk_draft": hp_draft,
            "squad_v2_unseen": sq_ev,
            "bird_sql_unseen_dbs": bd_ev,
        }

        if isinstance(model, NanoLatticeModel):
            # Counterfactual blank_kb + Full 5-Channel Diagnostic on unseen HotpotQA!
            hp_blank = _eval_qa(model, suite, suite.hotpot_eval, device=device, max_seq_len=lm_cfg.max_seq_len, blank_kb=True, ingest_docs=False)
            hp_all_docs = list({d for ex in suite.hotpot_eval for d in ex.docs})
            d_hp = suite.encode_docs(hp_all_docs, device=device)
            model.ingest_per_token_documents(d_hp, pad_id=suite.pad_id, clear_first=True)
            with torch.no_grad():
                sx, _ = suite.encode_qa_batch(suite.hotpot_eval[:8], device=device, max_seq_len=lm_cfg.max_seq_len)
                o_live = model(sx, blank_kb=False)
                live_norms = {k: round(float(v.item()), 4) for k, v in o_live.extras.items() if k.endswith("_norm")}
            ch_loo: dict[str, Any] = {}
            ch_only: dict[str, Any] = {}
            for ch in ALL_KB_CHANNELS:
                ch_loo[ch] = _eval_qa(
                    model, suite, suite.hotpot_eval, device=device, max_seq_len=lm_cfg.max_seq_len,
                    max_gen_eval=args.ablation_gen_eval, disabled_channels=(ch,), ingest_docs=False,
                )
                others = tuple(c for c in ALL_KB_CHANNELS if c != ch)
                ch_only[ch] = _eval_qa(
                    model, suite, suite.hotpot_eval, device=device, max_seq_len=lm_cfg.max_seq_len,
                    max_gen_eval=args.ablation_gen_eval, disabled_channels=others, ingest_docs=False,
                )
            entry["hotpotqa_blank_kb"] = hp_blank
            entry["channel_diag_hotpotqa"] = {"live_norms": live_norms, "leave_one_out": ch_loo, "single_channel_only": ch_only}

            # Continual Writable Meta-Learning Stress Test (100% frozen core backbone, sparse KB-only updates!)
            if args.meta_kb_steps > 0 and suite.hotpot_eval:
                adapt_set = suite.hotpot_eval[: min(48, len(suite.hotpot_eval))]
                hold_set = suite.hotpot_eval[min(48, len(suite.hotpot_eval)) :]
                adapt_before = _eval_qa(model, suite, adapt_set, device=device, max_seq_len=lm_cfg.max_seq_len, ingest_docs=False)
                hold_before = _eval_qa(model, suite, hold_set, device=device, max_seq_len=lm_cfg.max_seq_len, ingest_docs=False) if hold_set else {}
                saved_req = {n: p.requires_grad for n, p in model.named_parameters()}
                for p in model.parameters():
                    p.requires_grad_(False)
                updater = SparseNodeRMSUpdater(model.memory, lr=2e-3, beta=0.95, anchor_weight=0.20, grad_clip=0.5, capture_anchor=True)
                model.eval()
                try:
                    for _ in range(args.meta_kb_steps):
                        mb = [adapt_set[rng.randrange(len(adapt_set))] for _ in range(min(8, len(adapt_set)))]
                        mx, my = suite.encode_qa_batch(mb, device=device, max_seq_len=lm_cfg.max_seq_len)
                        leaves: list[tuple[int, torch.Tensor, torch.Tensor]] = []
                        with _autocast_ctx(device, amp_dt):
                            om = model(mx, my, blank_kb=False, sparse_leaves=leaves)
                        assert om.loss is not None
                        if leaves:
                            om.loss.backward()
                            updater.step_leaves(leaves, preserve_blank_rows=True)
                finally:
                    for n, p in model.named_parameters():
                        p.requires_grad_(saved_req[n])
                adapt_after = _eval_qa(model, suite, adapt_set, device=device, max_seq_len=lm_cfg.max_seq_len, ingest_docs=False)
                hold_after = _eval_qa(model, suite, hold_set, device=device, max_seq_len=lm_cfg.max_seq_len, ingest_docs=False) if hold_set else {}
                # Measure base general-LM retention after sparse KB continual adaptation (expect ~0 forgetting!)
                lm_after_meta = _eval_lm(model, suite, val_corpus, device=device, batch_size=max(4, args.batch_size // 2))
                entry["continual_meta_kb"] = {
                    "meta_steps": args.meta_kb_steps,
                    "touched_nodes": updater.touched_node_count,
                    "adapted_subset_before": adapt_before,
                    "adapted_subset_after": adapt_after,
                    "heldout_subset_before": hold_before,
                    "heldout_subset_after": hold_after,
                    "general_lm_after_meta": lm_after_meta,
                }
            model.memory.close_mmap()

        results[arm] = entry
        print(
            f"  ==> [{arm}] LM: ppl={lm_ev['val_ppl']} bpb={lm_ev['val_bpb']} echo={lm_ev['echo_nll']} | "
            f"Hotpot: f1={hp_ev['f1']:.3f} em={hp_ev['em']:.3f} nll={hp_ev['nll']:.3f} | "
            f"SQuAD: f1={sq_ev['f1']:.3f} abst={sq_ev.get('abstention_acc', 0):.3f} | "
            f"BIRD: nll={bd_ev['nll']:.3f} f1={bd_ev['f1']:.3f}",
            flush=True,
        )

    report = {
        "meta": {
            "arms": args.arms,
            "lm_sources": suite.lm_sources_used,
            "vocab_size": suite.vocab_size,
            "steps": args.steps,
            "mem_depths": list(depths),
            "value_dim": args.value_dim,
            "mem_dtype": mem_dtype,
            "num_queries": args.num_queries,
            "num_kv_prefix_tokens": args.num_kv_prefix_tokens,
            "channel_context_dim": args.channel_context_dim,
            "hyper_lora_mode": args.hyper_lora_mode,
            "hyper_lora_rank": args.hyper_lora_rank,
            "channel_dropout": args.channel_dropout,
            "share_backbone_writer": bool(args.share_backbone_writer),
            "exact_kv_top_k": int(args.exact_kv_top_k),
            "train_chunk_draft": bool(args.train_chunk_draft),
            "read_stages": args.read_stages,
            "hindsight_chunks": args.hindsight_chunks,
        },
        "results": results,
    }
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[real_eval] Wrote JSON report to {p}", flush=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Real-World General-Capability Giant-KB & Wide-Channel Benchmark")
    ap.add_argument("--arms", default="nokb:tiny,lattice:tiny,nokb:small,lattice:small")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--qa-batch-size", type=int, default=12)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--max-lm-tokens", type=int, default=400_000)
    ap.add_argument("--corpus-chunks", type=int, default=256)
    ap.add_argument("--n-hotpot-train", type=int, default=1200)
    ap.add_argument("--n-hotpot-eval", type=int, default=120)
    ap.add_argument("--n-squad-train", type=int, default=800)
    ap.add_argument("--n-squad-eval", type=int, default=120)
    ap.add_argument("--muon-lr", type=float, default=1.5e-2)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--mem-depths", default="2,3,4,5,6,7,8")
    ap.add_argument("--key-dim", type=int, default=None)
    ap.add_argument("--value-dim", type=int, default=1024)
    ap.add_argument("--mem-dtype", default="int4")
    ap.add_argument("--num-paths", type=int, default=8)
    ap.add_argument("--num-queries", type=int, default=8)
    ap.add_argument("--num-kv-prefix-tokens", type=int, default=8)
    ap.add_argument("--channel-context-dim", type=int, default=512)
    ap.add_argument("--hyper-lora-mode", choices=("direct", "shared_basis"), default="direct")
    ap.add_argument("--hyper-lora-rank", type=int, default=16)
    ap.add_argument("--channel-dropout", type=float, default=0.20)
    ap.add_argument("--read-stages", type=int, default=2, choices=(1, 2, 3))
    ap.add_argument("--kv-salience-top-k", type=int, default=16)
    ap.add_argument("--exact-kv-top-k", type=int, default=0, help="Two-speed memory: top-K collision-free exact KV slots fused with graded lattice (>0 enables)")
    ap.add_argument("--hindsight-chunks", type=int, default=4)
    ap.add_argument("--meta-kb-steps", type=int, default=24)
    ap.add_argument("--eval-gen-limit", type=int, default=48)
    ap.add_argument("--ablation-gen-eval", type=int, default=12)
    ap.add_argument("--share-backbone-writer", action="store_true", help="Eliminate side writer attention; share NanoTransformer via attn_mode")
    ap.add_argument("--train-chunk-draft", action="store_true", help="Mix hybrid causal-prefix + bidir simultaneous chunk draft training")
    ap.add_argument("--eval-chunk-draft", action="store_true", help="Benchmark simultaneous chunk draft decoding (R=1,2,4) vs AR")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default=None)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    run_real_general_eval(build_arg_parser().parse_args(argv))


if __name__ == "__main__":
    main()
