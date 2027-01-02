"""End-to-End Real-World Eval & Training for Pretrained ``OmniDeBERTa-300M-A115M-Base`` + Giant Two-Speed KB.

Tests our full north-star thesis on 100% real human data using the Apache-2.0 pretrained
``knowledgator/OmniDeBERTa-300M-A115M-Base`` (115M active text trunk, 16 full-attention layers,
EmbeddingGemma-2-aligned vector space) paired with a ``753M -> 1.51B+ INT4`` writable graded lattice
+ collision-free ``ExactKVBank`` + all 5 wide injection channels + full-resolution reverse-causal
suffix hindsight!
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import time
from typing import Any, Sequence

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from bench.agent_datasets import (
    file_hit_match,
    load_agent_datasets,
    sql_exec_tokens_f1,
    tool_name_match,
)
from bench.baselines import ALL_KB_CHANNELS
from bench.omnideberta_lattice import (
    OMNIDEBERTA_MODEL_ID,
    OmniDeBERTaLatticeModel,
    load_omnideberta_tokenizer,
)
from bench.real_general_eval import (
    RealQAExample,
    _NO_ANSWER_STR,
    _SHARD_ROOT,
    _load_bird_sql,
    _load_hotpot,
    _load_squad_v2,
    _read_text_column,
    qa_exact_and_f1,
)
from bench.run_showcase import (
    _autocast_ctx,
    _fmt_params,
    _normalize_mem_dtype,
    _parse_depths,
    _resolve_device,
    _sync_device,
)
from lattice_memory import LatticeConfig, SparseNodeRMSUpdater

__all__ = ["OmniRealSuite", "build_arg_parser", "run_omnideberta_eval"]


class OmniRealSuite:
    """Real multi-domain suite tokenized directly with OmniDeBERTa's native 128K tokenizer."""

    def __init__(
        self,
        tok: Any,
        *,
        seq_len: int = 128,
        max_lm_tokens: int = 300_000,
        n_hotpot_train: int = 1200,
        n_hotpot_eval: int = 120,
        n_squad_train: int = 800,
        n_squad_eval: int = 120,
        include_agent_tasks: bool = False,
        agent_train_per_family: int = 320,
        agent_eval_per_family: int = 80,
        agent_families: Sequence[str] = ("dolci_tool", "sqlgym", "agent_tool", "swe_polybench", "bigcodebench"),
        focused_tasks: Sequence[str] = (),
        seed: int = 42,
    ) -> None:
        self.tok = tok
        self.seq_len = int(seq_len)
        self.pad_id = int(tok.pad_token_id or 0)
        self.bos_id = int(tok.cls_token_id or tok.bos_token_id or 1)
        self.eos_id = int(tok.sep_token_id or tok.eos_token_id or 2)
        self.mask_id = int(tok.mask_token_id or 128000)

        hp_tr = _load_hotpot(_SHARD_ROOT / "hotpotqa__hotpot_qa/distractor/train-00000-of-00002.parquet", n_hotpot_train, seed=seed)
        hp_ev = _load_hotpot(_SHARD_ROOT / "hotpotqa__hotpot_qa/distractor/validation-00000-of-00001.parquet", n_hotpot_eval, seed=seed + 1)
        sq_tr = _load_squad_v2(_SHARD_ROOT / "rajpurkar__squad_v2/squad_v2/train-00000-of-00001.parquet", n_squad_train, seed=seed)
        sq_ev = _load_squad_v2(_SHARD_ROOT / "rajpurkar__squad_v2/squad_v2/validation-00000-of-00001.parquet", n_squad_eval, seed=seed + 1)
        bird_tr, bird_ev = _load_bird_sql(seed=seed)

        self.qa_train: list[RealQAExample] = hp_tr + sq_tr + bird_tr
        self.hotpot_eval = hp_ev
        self.squad_eval = sq_ev
        self.bird_eval = bird_ev[:120]
        self.agent_eval: dict[str, list[RealQAExample]] = {}
        if include_agent_tasks:
            ag_tr, ag_ev = load_agent_datasets(
                max_train_per_family=agent_train_per_family,
                max_eval_per_family=agent_eval_per_family,
                families=agent_families,
                seed=seed,
            )
            self.qa_train.extend(ag_tr)
            self.agent_eval = ag_ev
        if focused_tasks:
            f_keep = {f.strip() for f in focused_tasks if f.strip()}
            self.qa_train = [e for e in self.qa_train if e.family in f_keep]
            self.agent_eval = {k: v for k, v in self.agent_eval.items() if k in f_keep}

        lm_sources = [
            _SHARD_ROOT / "karpathy__climbmix-400b-shuffle/shard_00000.parquet",
            _SHARD_ROOT / "HuggingFaceTB__finemath/finemath-3plus/train-00000-of-00128.parquet",
            _SHARD_ROOT / "OpenCoder-LLM__opc-fineweb-code-corpus/data/train-00000-of-00510.parquet",
        ]
        present = [p for p in lm_sources if p.exists()]
        lm_texts: list[str] = []
        per_chars = max(200_000, (max_lm_tokens * 5) // max(len(present), 1))
        for p in present:
            # Verify parquet readable
            _ = pq.ParquetFile(p).num_row_groups
            lm_texts.extend(_read_text_column(p, max_chars=per_chars))
        rng = random.Random(seed)
        rng.shuffle(lm_texts)

        all_ids: list[int] = []
        for d in lm_texts:
            ids = tok.encode(d, add_special_tokens=False)
            if ids:
                all_ids.extend(ids)
                all_ids.append(self.eos_id)
            if len(all_ids) >= max_lm_tokens:
                break
        lm_t = torch.tensor(all_ids[:max_lm_tokens], dtype=torch.long)
        cut = int(len(lm_t) * 0.88)
        self.train_lm = lm_t[:cut]
        self.val_lm = lm_t[cut:]
        self.lm_sources = [p.parent.name for p in present]

        counts = Counter(self.train_lm.tolist())
        self.vocab_size = int(getattr(tok, "vocab_size", 128100))
        self.rare_set = {tid for tid, c in counts.items() if c <= 3}

    def sample_lm_multichunk(self, split: str, batch_size: int, n_chunks: int, rng: random.Random, device: torch.device) -> torch.Tensor:
        stream = self.train_lm if split == "train" else self.val_lm
        span = n_chunks * self.seq_len
        max_st = max(0, len(stream) - span)
        rows = [stream[rng.randint(0, max_st) :][:span].view(n_chunks, self.seq_len) for _ in range(batch_size)]
        return torch.stack(rows, dim=0).to(device)

    def val_corpus_chunks(self, n_chunks: int, device: torch.device) -> torch.Tensor:
        import numpy as np

        max_st = max(0, len(self.val_lm) - self.seq_len)
        starts = list(range(0, max_st + 1, self.seq_len))
        if len(starts) > n_chunks:
            lin = np.linspace(0, len(starts) - 1, num=n_chunks, dtype=np.int64)
            starts = [starts[int(i)] for i in lin]
        return torch.stack([self.val_lm[s : s + self.seq_len] for s in starts], dim=0).to(device)

    def encode_docs(self, docs: Sequence[str], *, device: torch.device, max_doc_len: int = 160) -> torch.Tensor:
        if not docs:
            return torch.zeros((0, 8), dtype=torch.long, device=device)
        seqs = [([self.bos_id] + self.tok.encode(d, add_special_tokens=False) + [self.eos_id])[:max_doc_len] for d in docs]
        ml = max(max(len(s) for s in seqs), 4)
        out = torch.full((len(seqs), ml), self.pad_id, dtype=torch.long)
        for i, s in enumerate(seqs):
            out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        return out.to(device)

    def encode_qa_mlm_batch(
        self,
        exs: Sequence[RealQAExample],
        *,
        device: torch.device,
        max_prompt_len: int = 96,
        draft_len: int = 16,
        mask_prob_range: tuple[float, float] = (0.35, 1.0),
        blank_id: int = 128005,
        no_answer_token_id: int = 128008,
        always_full_mask: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Format ``[CLS] prompt [ans_or_BLANK slots] [SEP]`` -> ``(inp_ids, labels, prefix_len_t)``."""
        p_rows: list[list[int]] = []
        a_rows: list[list[int]] = []
        for ex in exs:
            p = ([self.bos_id] + self.tok.encode(ex.prompt, add_special_tokens=False))[:max_prompt_len]
            if ex.answer == _NO_ANSWER_STR and no_answer_token_id >= 0:
                a_raw = [int(no_answer_token_id)]
            else:
                a_raw = self.tok.encode(ex.answer, add_special_tokens=False)[: draft_len - 1]
            # Pad answer with [SEP] then [BLANK] (native OmniDeBERTa slot-removal convention!)
            a = a_raw + [self.eos_id]
            while len(a) < draft_len:
                a.append(blank_id)
            p_rows.append(p)
            a_rows.append(a[:draft_len])
        max_p = max(len(r) for r in p_rows)
        # Left-pad or right-pad prompt? Right-pad prompt with PAD (prefix_len = max_p, masked in attention_mask!)
        inp = torch.full((len(exs), max_p + draft_len + 1), self.pad_id, dtype=torch.long)
        lbl = torch.full((len(exs), max_p + draft_len + 1), -100, dtype=torch.long)
        lo, hi = float(mask_prob_range[0]), float(mask_prob_range[1])
        for i, (pr, ar) in enumerate(zip(p_rows, a_rows)):
            inp[i, : len(pr)] = torch.tensor(pr, dtype=torch.long)
            p_end = max_p
            ans_t = torch.tensor(ar, dtype=torch.long)
            if always_full_mask:
                m_ans = torch.ones(draft_len, dtype=torch.bool)
            else:
                mp = random.uniform(lo, hi)
                m_ans = torch.rand(draft_len) < mp
                if not bool(m_ans.any().item()):
                    m_ans[0] = True
            inp_ans = torch.where(m_ans, torch.full_like(ans_t, self.mask_id), ans_t)
            inp[i, p_end : p_end + draft_len] = inp_ans
            inp[i, p_end + draft_len] = self.eos_id
            lbl[i, p_end : p_end + draft_len] = torch.where(m_ans, ans_t, torch.full_like(ans_t, -100))
        return inp.to(device), lbl.to(device), torch.tensor([max_p], dtype=torch.long, device=device)


@torch.no_grad()
def _eval_lm_echo(
    model: OmniDeBERTaLatticeModel,
    suite: OmniRealSuite,
    corpus_chunks: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 8,
    batches: int = 8,
    blank_kb: bool = False,
) -> dict[str, Any]:
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    was_t = model.training
    model.eval()
    try:
        if not blank_kb:
            model.ingest_per_token_documents(corpus_chunks, clear_first=True)
        in_corpus = set(corpus_chunks.reshape(-1).tolist())
        rng = random.Random(999)
        tot_l = tot_n = rare_l = rare_n = echo_l = echo_n = 0.0
        for _ in range(batches):
            mc = suite.sample_lm_multichunk("val", batch_size, 2, rng, device=device)
            prev_c, curr_c = mc[:, 0, :], mc[:, 1, :]
            # Deterministic cloze mask (~20% of non-special tokens) to measure exact MLM NLL & echo recall!
            m_pos = (torch.arange(curr_c.shape[1], device=device) % 5 == 2)[None, :].expand_as(curr_c)
            m_pos = m_pos & (curr_c != suite.pad_id) & (curr_c != suite.eos_id) & (curr_c != suite.bos_id)
            inp = curr_c.masked_fill(m_pos, suite.mask_id)
            lbl = curr_c.masked_fill(~m_pos, -100)
            with _autocast_ctx(device, amp_dt):
                if not blank_kb:
                    wk, wv, wm, _, _ = model.encode_per_token_kv(prev_c, pad_id=-1, use_suffix=False)
                    ov = model.memory.write_sparse_overlay(wk[wm], wv[wm], differentiable=False)
                    out = model(inp, attn_mode="bidir_chunk", sparse_overlay=ov, exact_kv=(wk[wm], wv[wm]))
                else:
                    out = model(inp, attn_mode="bidir_chunk", blank_kb=True)
            lg = out["logits"].float()
            pt = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), lbl.reshape(-1), ignore_index=-100, reduction="none").reshape_as(lbl)
            valid = lbl != -100
            tot_l += float(pt[valid].sum().item())
            tot_n += float(valid.sum().item())
            # Exact token-level rare vs corpus_echo breakdown
            lbl_cpu = lbl.cpu().tolist()
            pt_cpu = pt.cpu().tolist()
            for r_ids, r_ls in zip(lbl_cpu, pt_cpu):
                for tid, lv in zip(r_ids, r_ls):
                    if tid < 0:
                        continue
                    if tid not in suite.rare_set and tid in in_corpus:
                        continue
                    if tid in suite.rare_set:
                        rare_l += lv
                        rare_n += 1.0
                        if tid in in_corpus:
                            echo_l += lv
                            echo_n += 1.0
        v_nll = tot_l / max(tot_n, 1.0)
        return {
            "mlm_nll": round(v_nll, 4),
            "rare_nll": round(rare_l / max(rare_n, 1.0), 4) if rare_n > 0 else round(v_nll, 4),
            "echo_nll": round(echo_l / max(echo_n, 1.0), 4) if echo_n > 0 else round(v_nll, 4),
            "rare_tokens": int(rare_n),
            "echo_tokens": int(echo_n),
        }
    finally:
        if was_t:
            model.train()


@torch.no_grad()
def _eval_qa_omni(
    model: OmniDeBERTaLatticeModel,
    suite: OmniRealSuite,
    exs: Sequence[RealQAExample],
    *,
    device: torch.device,
    draft_len: int = 16,
    max_prompt_len: int = 128,
    refine_steps: int = 4,
    block_size: int = 0,
    max_gen_eval: int = 48,
    use_prefix_kv_cache: bool = True,
    blank_kb: bool = False,
    disabled_channels: Sequence[str] | None = None,
    ingest_docs: bool = True,
) -> dict[str, Any]:
    if not exs:
        return {"nll": 0.0, "em": 0.0, "f1": 0.0, "tok_per_s": 0.0}
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    was_t = model.training
    model.eval()
    try:
        if not blank_kb and ingest_docs:
            all_docs = list({d for ex in exs for d in ex.docs})
            d_ids = suite.encode_docs(all_docs, device=device)
            model.ingest_per_token_documents(d_ids, clear_first=True)
        tot_l = tot_n = ans_l = ans_n = 0.0
        for st in range(0, len(exs), 12):
            sub = exs[st : st + 12]
            inp, lbl, p_t = suite.encode_qa_mlm_batch(
                sub, device=device, max_prompt_len=max_prompt_len, draft_len=draft_len,
                blank_id=model.blank_token_id, no_answer_token_id=model.no_answer_token_id, always_full_mask=True,
            )
            with _autocast_ctx(device, amp_dt):
                out = model(inp, lbl, attn_mode="prefix_bidir", prefix_len=int(p_t.item()), blank_kb=blank_kb, disabled_channels=disabled_channels)
            lg = out["logits"].float()
            pt = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), lbl.reshape(-1), ignore_index=-100, reduction="none").reshape_as(lbl)
            m = lbl != -100
            nm = float(m.sum().item())
            if nm > 0:
                tot_l += float(pt[m].sum().item())
                tot_n += nm
            # Non-[BLANK] real content answer + [SEP] NLL (prevents [BLANK] collapse from masking real quality!)
            ma = m & (lbl != model.blank_token_id)
            na = float(ma.sum().item())
            if na > 0:
                ans_l += float(pt[ma].sum().item())
                ans_n += na
        nll = tot_l / max(tot_n, 1.0)
        ans_nll = ans_l / max(ans_n, 1.0) if ans_n > 0 else nll

        eval_gen = exs[: min(len(exs), max(0, int(max_gen_eval)))]
        em_sum = f1_sum = tool_sum = file_sum = sql_f1_sum = 0.0
        tool_tot = file_tot = sql_tot = 0
        abst_ok = abst_tot = 0
        tot_tok = 0
        samples: list[dict[str, str]] = []
        _sync_device(device)
        t0 = time.perf_counter()
        for idx_g, ex in enumerate(eval_gen):
            p_ids = ([suite.bos_id] + suite.tok.encode(ex.prompt, add_special_tokens=False))[:max_prompt_len]
            pt_in = torch.tensor([p_ids], dtype=torch.long, device=device)
            with _autocast_ctx(device, amp_dt):
                gen = model.generate_mask_predict(
                    pt_in, draft_len=draft_len, refine_steps=refine_steps, block_size=block_size,
                    use_prefix_kv_cache=use_prefix_kv_cache,
                    blank_kb=blank_kb, disabled_channels=disabled_channels,
                )
            pred = model.decode_generated(suite.tok, gen[0])
            em, f1 = qa_exact_and_f1(pred, ex.answer)
            em_sum += em
            f1_sum += f1
            if ex.family in ("agent_tool", "dolci_tool"):
                tool_sum += tool_name_match(pred, ex.answer)
                tool_tot += 1
            if ex.family == "swe_polybench":
                file_sum += file_hit_match(pred, ex.answer)
                file_tot += 1
            if ex.family in ("bird_sql", "sqlgym"):
                sql_f1_sum += sql_exec_tokens_f1(pred, ex.answer)
                sql_tot += 1
            tot_tok += draft_len
            if idx_g < 4:
                samples.append({"gold": ex.answer[:80], "pred": pred[:80]})
            if ex.answer == _NO_ANSWER_STR:
                abst_tot += 1
                if pred.strip() == _NO_ANSWER_STR:
                    abst_ok += 1
        _sync_device(device)
        dt = max(time.perf_counter() - t0, 1e-6)
        res: dict[str, Any] = {
            "nll": round(nll, 4),
            "ans_nll": round(ans_nll, 4),
            "em": round(em_sum / max(len(eval_gen), 1), 4),
            "f1": round(f1_sum / max(len(eval_gen), 1), 4),
            "refine_steps": int(refine_steps),
            "block_size": int(block_size),
            "tok_per_s": round(tot_tok / dt, 1) if eval_gen else 0.0,
            "total": len(exs),
        }
        if samples and ingest_docs:
            res["samples"] = samples
        if abst_tot > 0:
            res["abstention_acc"] = round(abst_ok / abst_tot, 4)
        if tool_tot > 0:
            res["tool_name_acc"] = round(tool_sum / tool_tot, 4)
        if file_tot > 0:
            res["file_hit_acc"] = round(file_sum / file_tot, 4)
        if sql_tot > 0:
            res["sql_tok_f1"] = round(sql_f1_sum / sql_tot, 4)
        return res
    finally:
        if was_t:
            model.train()


def _apply_cuda_memory_cap(device: torch.device, memory_gb: float | None = None) -> float | None:
    """Honor ``NATLANG_CUDA_MEMORY_GB`` (from ``memory_ledger.py``) or explicit ``--cuda-memory-gb``."""
    gb = memory_gb
    if gb is None:
        env_v = os.environ.get("NATLANG_CUDA_MEMORY_GB")
        if env_v:
            try:
                gb = float(env_v)
            except ValueError:
                gb = None
    if gb and gb > 0.0 and device.type == "cuda" and torch.cuda.is_available():
        dev_idx = int(device.index) if device.index is not None else int(torch.cuda.current_device())
        total = float(torch.cuda.get_device_properties(dev_idx).total_memory)
        frac = max(0.05, min(0.95, (gb * float(1 << 30)) / max(total, 1.0)))
        torch.cuda.set_per_process_memory_fraction(frac, device=dev_idx)
        return float(gb)
    return None


def run_omnideberta_eval(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = _resolve_device(args.device)
    capped_gb = _apply_cuda_memory_cap(device, args.cuda_memory_gb)
    if capped_gb is not None:
        print(f"[omni] Enforced CUDA memory cap: {capped_gb:.1f} GiB (NATLANG_CUDA_MEMORY_GB)", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok = load_omnideberta_tokenizer(args.model_id)
    agent_fams = tuple(x.strip() for x in args.agent_families.split(",") if x.strip())
    focused_fams = tuple(x.strip() for x in args.focused_tasks.split(",") if x.strip())
    suite = OmniRealSuite(
        tok,
        seq_len=args.seq_len,
        max_lm_tokens=args.max_lm_tokens,
        n_hotpot_train=args.n_hotpot_train,
        n_hotpot_eval=args.n_hotpot_eval,
        n_squad_train=args.n_squad_train,
        n_squad_eval=args.n_squad_eval,
        include_agent_tasks=args.include_agent_tasks,
        agent_train_per_family=args.agent_train_per_family,
        agent_eval_per_family=args.agent_eval_per_family,
        agent_families=agent_fams,
        focused_tasks=focused_fams,
        seed=args.seed,
    )
    print(
        f"[omni] Loaded OmniDeBERTa suite: vocab={suite.vocab_size} lm={suite.lm_sources} "
        f"train_lm={len(suite.train_lm)} val_lm={len(suite.val_lm)} qa_train={len(suite.qa_train)} "
        f"hp_ev={len(suite.hotpot_eval)} sq_ev={len(suite.squad_eval)} bird_ev={len(suite.bird_eval)} "
        f"agent_ev={{ {', '.join(f'{k}:{len(v)}' for k, v in suite.agent_eval.items())} }}",
        flush=True,
    )
    depths = _parse_depths(args.mem_depths)
    mem_dtype = _normalize_mem_dtype(args.mem_dtype)
    lat_cfg = LatticeConfig(
        key_dim=args.key_dim,
        value_dim=args.value_dim,
        simplex_dim=16,
        num_paths=args.num_paths,
        dyadic_depths=depths,
        router_hidden_dim=1024,
        router_num_layers=2,
        scratchpad_dim=args.scratchpad_dim,
        walker_ffn_mult=args.walker_ffn_mult,
        dtype=mem_dtype,
        seed=args.seed,
    )
    model = OmniDeBERTaLatticeModel(
        model_id=args.model_id,
        lattice_config=lat_cfg,
        query_layer=args.query_layer,
        num_queries=args.num_queries,
        num_kv_prefix_tokens=args.num_kv_prefix_tokens,
        channel_context_dim=args.channel_context_dim,
        hyper_lora_rank=args.hyper_lora_rank,
        hyper_lora_mode=args.hyper_lora_mode,
        channel_dropout_prob=args.channel_dropout,
        channel_norm_mode=args.channel_norm_mode,
        kb_query_scope=args.kb_query_scope,
        num_read_stages=args.read_stages,
        writer_depth=args.writer_depth,
        init_gate=args.init_gate,
        kv_salience_top_k=args.kv_salience_top_k,
        exact_kv_top_k=args.exact_kv_top_k,
        unfreeze_mode=args.unfreeze_mode,
        dtype=amp_dt,
        seed=args.seed,
    ).to(device)
    print(
        f"[omni] Built OmniDeBERTaLattice ({_fmt_params(model.active_param_count())} text-active / "
        f"{_fmt_params(model.stored_memory_param_count())} mem, exact_kv={args.exact_kv_top_k}, "
        f"ch_norm={args.channel_norm_mode}, unfreeze={args.unfreeze_mode}, stages={model.num_read_stages})",
        flush=True,
    )

    # 1. Exact step-0 blank-KB parity invariant vs pretrained OmniDeBERTaForMaskedLM!
    model.eval()
    model.memory.clear()
    model.exact_kv_bank.clear()
    with torch.no_grad():
        px, _, pt = suite.encode_qa_mlm_batch(suite.hotpot_eval[:2], device=device, draft_len=16, blank_id=model.blank_token_id, always_full_mask=True)
        with _autocast_ctx(device, amp_dt):
            lb = model(px, attn_mode="prefix_bidir", prefix_len=int(pt.item()), blank_kb=True)["logits"]
            le = model(px, attn_mode="prefix_bidir", prefix_len=int(pt.item()), blank_kb=False)["logits"]
        parity_diff = float((lb.float() - le.float()).abs().max().item())
        print(f"[omni] Step-0 blank-KB parity max_diff={parity_diff:.2e}", flush=True)
        assert parity_diff == 0.0, f"Blank-KB parity violated: {parity_diff}"

    val_corpus = suite.val_corpus_chunks(args.corpus_chunks, device=device)
    # 2. Pretrained vanilla baseline (blank_kb=True before training)
    base_lm = _eval_lm_echo(model, suite, val_corpus, device=device, batch_size=max(2, args.batch_size // 2), blank_kb=True)
    base_hp = _eval_qa_omni(model, suite, suite.hotpot_eval, device=device, draft_len=16, refine_steps=4, max_gen_eval=args.eval_gen_limit, blank_kb=True, ingest_docs=False)
    print(f"[omni] Vanilla baseline (blank_kb): LM={base_lm} | Hotpot={base_hp}", flush=True)

    # 3. Joint training (LM reverse-causal suffix hindsight + causal overlay + QA/SQL mask-predict!)
    opt = model.build_optimizer(base_lr=args.lr, backbone_lr_scale=args.backbone_lr_scale, weight_decay=0.01)
    rng = random.Random(args.seed)
    model.train()
    model.memory.clear()
    model.exact_kv_bank.clear()
    t0 = time.perf_counter()
    last_lm = last_qa = 0.0
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    skipped_nonfinite = 0
    for step in range(args.steps):
        # Smooth warmup + cosine decay
        prog = float(step) / max(1.0, float(args.steps))
        warm = min(1.0, float(step + 1) / max(1.0, 0.08 * args.steps))
        import math

        lr_s = warm * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            base = float(g.get("base_lr", args.lr))
            g["lr"] = base * lr_s

        opt.zero_grad(set_to_none=True)
        g_acc = max(1, int(args.grad_accum))
        step_ok = True
        for _acc_i in range(g_acc):
            with _autocast_ctx(device, amp_dt):
                if step % 2 == 0 and not args.qa_only_steps:
                    hc = max(2, int(args.hindsight_chunks))
                    mc = suite.sample_lm_multichunk("train", max(1, args.batch_size // hc), hc, rng, device=device)
                    use_h = rng.random() < (0.7 * max(0.0, 1.0 - prog / 0.75))
                    if use_h:
                        bg = suite.sample_lm_multichunk("train", 2, 1, rng, device=device).squeeze(1)
                        loss, st_l = model.run_suffix_hindsight_step(mc, kb_dropout=0.10, bg_chunks=bg)
                        last_lm = st_l["ce_loss"]
                    else:
                        prev_c, curr_c = mc[:, 0, :], mc[:, 1, :]
                        wk, wv, wm, wtgt, _ = model.encode_per_token_kv(prev_c, pad_id=-1, use_suffix=False)
                        ov = model.memory.write_sparse_overlay(wk[wm], wv[wm], differentiable=True)
                        ex_arg = (wk[wm], wv[wm]) if (args.exact_kv_top_k > 0 and rng.random() >= args.exact_kv_dropout) else None
                        m_pos = (torch.rand_like(curr_c.float()) < 0.25) & (curr_c != suite.pad_id) & (curr_c != suite.eos_id)
                        if not bool(m_pos.any().item()):
                            m_pos[:, 1] = True
                        inp_lm = curr_c.masked_fill(m_pos, suite.mask_id)
                        lbl_lm = curr_c.masked_fill(~m_pos, -100)
                        o_lm = model(inp_lm, lbl_lm, attn_mode="bidir_chunk", kb_dropout=0.10, sparse_overlay=ov, exact_kv=ex_arg)
                        recon = model.per_token_val_recon_loss(wv, wtgt, wm)
                        loss = o_lm["loss"] + 0.03 * o_lm["aux_loss"] + 0.15 * recon
                        last_lm = float(o_lm["loss"].detach().item())
                else:
                    sub = [suite.qa_train[rng.randrange(len(suite.qa_train))] for _ in range(min(args.qa_batch_size, len(suite.qa_train)))]
                    d_len = 24 if any(e.family in ("bird_sql", "sqlgym", "agent_tool", "dolci_tool", "swe_polybench", "bigcodebench") for e in sub) else 16
                    qx, qy, qt = suite.encode_qa_mlm_batch(
                        sub, device=device, max_prompt_len=args.max_prompt_len, draft_len=d_len,
                        blank_id=model.blank_token_id, no_answer_token_id=model.no_answer_token_id,
                    )
                    all_d = [d for ex in sub for d in ex.docs[:2]]
                    d_ids = suite.encode_docs(all_d, device=device)
                    wk, wv, wm, wtgt, _ = model.encode_per_token_kv(d_ids, use_suffix=False)
                    ov = model.memory.write_sparse_overlay(wk[wm], wv[wm], differentiable=True)
                    ex_arg = (wk[wm], wv[wm]) if (args.exact_kv_top_k > 0 and rng.random() >= args.exact_kv_dropout) else None
                    if rng.random() < 0.50:
                        # 2-pass continuous self-conditioning trains SoftDraftCarry AND loop-0 KB query reuse!
                        o_q = model.forward_self_cond_draft(
                            qx, qy, prefix_len=int(qt.item()), draft_len=d_len,
                            kb_dropout=0.10, sparse_overlay=ov, exact_kv=ex_arg, reuse_kb=True,
                        )
                    else:
                        o_q = model(
                            qx, qy, attn_mode="prefix_bidir", prefix_len=int(qt.item()),
                            kb_dropout=0.10, sparse_overlay=ov, exact_kv=ex_arg,
                        )
                    # Downweight [BLANK] padding targets (0.15x) so QA loss focuses on real answer tokens + [SEP]!
                    ql_f = o_q["logits"].float()
                    q_pt = F.cross_entropy(ql_f.reshape(-1, ql_f.shape[-1]), qy.reshape(-1), ignore_index=-100, reduction="none").reshape_as(qy)
                    q_valid = (qy != -100).float()
                    q_w = torch.where(qy == model.blank_token_id, q_valid * 0.15, q_valid)
                    qa_ce = (q_pt * q_w).sum() / q_w.sum().clamp(min=1.0)
                    recon_q = model.per_token_val_recon_loss(wv, wtgt, wm)
                    loss = qa_ce + 0.03 * o_q["aux_loss"] + 0.15 * recon_q
                    last_qa = float(qa_ce.detach().item())
            if not bool(torch.isfinite(loss).item()):
                step_ok = False
                break
            (loss / float(g_acc)).backward()
        if step_ok:
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            if bool(torch.isfinite(grad_norm).item()):
                opt.step()
            else:
                skipped_nonfinite += 1
                opt.zero_grad(set_to_none=True)
        else:
            skipped_nonfinite += 1
            grad_norm = torch.tensor(float("nan"))
            opt.zero_grad(set_to_none=True)
        log_every = max(1, min(25, args.steps // 5))
        if (step + 1) % log_every == 0 or (step + 1) == args.steps:
            ms = ((time.perf_counter() - t0) * 1000.0) / (step + 1)
            pk_gb = (float(torch.cuda.max_memory_allocated(device)) / float(1 << 30)) if device.type == "cuda" else 0.0
            print(
                f"  [omni] step {step+1}/{args.steps} | lm={last_lm:.3f} qa={last_qa:.3f} "
                f"| gnorm={float(grad_norm):.2f} skip={skipped_nonfinite} peak={pk_gb:.1f}G | {ms:.1f} ms/step",
                flush=True,
            )

    _sync_device(device)
    step_ms = ((time.perf_counter() - t0) * 1000.0) / max(args.steps, 1)

    # 4. Complete Post-Training Real-World Evaluation!
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("[omni] Phase 4: Evaluating LM / HotpotQA / SQuAD v2 / BIRD-SQL ...", flush=True)
    lm_kb = _eval_lm_echo(model, suite, val_corpus, device=device, batch_size=max(2, args.batch_size // 2), blank_kb=False)
    lm_0 = _eval_lm_echo(model, suite, val_corpus, device=device, batch_size=max(2, args.batch_size // 2), blank_kb=True)

    hp_kb = _eval_qa_omni(model, suite, suite.hotpot_eval, device=device, draft_len=16, refine_steps=4, max_gen_eval=args.eval_gen_limit, blank_kb=False, ingest_docs=True)
    hp_r1 = _eval_qa_omni(model, suite, suite.hotpot_eval, device=device, draft_len=16, refine_steps=1, max_gen_eval=args.eval_gen_limit, blank_kb=False, ingest_docs=False)
    hp_blk = _eval_qa_omni(model, suite, suite.hotpot_eval, device=device, draft_len=16, refine_steps=4, block_size=4, max_gen_eval=args.eval_gen_limit, blank_kb=False, ingest_docs=False)
    hp_0 = _eval_qa_omni(model, suite, suite.hotpot_eval, device=device, draft_len=16, refine_steps=4, max_gen_eval=args.eval_gen_limit, blank_kb=True, ingest_docs=False)
    # Also evaluate true Chunky-style rolling multi-chunk loop generation (with SoftDraftCarry tail shift!)
    roll_em = roll_f1 = 0.0
    roll_n = min(len(suite.hotpot_eval), max(1, int(args.eval_gen_limit)))
    with torch.no_grad():
        for ex in suite.hotpot_eval[:roll_n]:
            p_ids = ([suite.bos_id] + suite.tok.encode(ex.prompt, add_special_tokens=False))[:96]
            pt = torch.tensor([p_ids], dtype=torch.long, device=device)
            with _autocast_ctx(device, amp_dt):
                rg = model.generate_rolling_chunks(pt, window_len=12, commit_stride=6, max_chunks=3, refine_steps=2, blank_kb=False)
            pred_r = model.decode_generated(suite.tok, rg[0])
            em_r, f1_r = qa_exact_and_f1(pred_r, ex.answer)
            roll_em += em_r
            roll_f1 += f1_r
    hp_roll = {"em": round(roll_em / roll_n, 4), "f1": round(roll_f1 / roll_n, 4), "n": roll_n}

    sq_kb = _eval_qa_omni(model, suite, suite.squad_eval, device=device, draft_len=16, refine_steps=4, max_gen_eval=args.eval_gen_limit, blank_kb=False, ingest_docs=True)
    sq_0 = _eval_qa_omni(model, suite, suite.squad_eval, device=device, draft_len=16, refine_steps=4, max_gen_eval=args.eval_gen_limit, blank_kb=True, ingest_docs=False)

    bd_kb = _eval_qa_omni(model, suite, suite.bird_eval, device=device, draft_len=24, max_prompt_len=args.max_prompt_len, refine_steps=6, block_size=6, max_gen_eval=args.eval_gen_limit, blank_kb=False, ingest_docs=True)
    bd_0 = _eval_qa_omni(model, suite, suite.bird_eval, device=device, draft_len=24, max_prompt_len=args.max_prompt_len, refine_steps=6, block_size=6, max_gen_eval=args.eval_gen_limit, blank_kb=True, ingest_docs=False)

    # Multi-turn agent / coding / tool / SWE-PolyBench unseen-group evaluations!
    agent_reports: dict[str, Any] = {}
    for fam, exs_f in suite.agent_eval.items():
        if not exs_f:
            continue
        f_kb = _eval_qa_omni(model, suite, exs_f, device=device, draft_len=24, max_prompt_len=args.max_prompt_len, refine_steps=6, block_size=6, max_gen_eval=args.eval_gen_limit, blank_kb=False, ingest_docs=True)
        f_0 = _eval_qa_omni(model, suite, exs_f, device=device, draft_len=24, max_prompt_len=args.max_prompt_len, refine_steps=6, block_size=6, max_gen_eval=args.eval_gen_limit, blank_kb=True, ingest_docs=False)
        agent_reports[fam] = {"kb_on": f_kb, "blank_kb": f_0}

    # Exact O(W) prefix KV cache speedup benchmark on long multi-turn prompts (P=512, D=24, R=8)!
    p_bench = 512
    d_bench = 24
    r_bench = 8
    long_p = torch.randint(10, 5000, (1, p_bench), device=device)
    long_p[0, 0] = suite.bos_id
    model.eval()
    with torch.no_grad():
        with _autocast_ctx(device, amp_dt):
            _ = model.generate_mask_predict(long_p, draft_len=d_bench, refine_steps=r_bench, use_prefix_kv_cache=True)
            _ = model.generate_mask_predict(long_p, draft_len=d_bench, refine_steps=r_bench, use_prefix_kv_cache=False)
            _ = model.generate_mask_predict(long_p, draft_len=d_bench, refine_steps=1, use_prefix_kv_cache=True)
        _sync_device(device)
        t_r0 = time.perf_counter()
        for _ in range(6):
            with _autocast_ctx(device, amp_dt):
                _ = model.generate_mask_predict(long_p, draft_len=d_bench, refine_steps=1, use_prefix_kv_cache=True)
        _sync_device(device)
        dt_loop0 = max(time.perf_counter() - t_r0, 1e-6)
        t_c0 = time.perf_counter()
        for _ in range(6):
            with _autocast_ctx(device, amp_dt):
                _ = model.generate_mask_predict(long_p, draft_len=d_bench, refine_steps=r_bench, use_prefix_kv_cache=True)
        _sync_device(device)
        dt_cached = max(time.perf_counter() - t_c0, 1e-6)
        t_u0 = time.perf_counter()
        for _ in range(6):
            with _autocast_ctx(device, amp_dt):
                _ = model.generate_mask_predict(long_p, draft_len=d_bench, refine_steps=r_bench, use_prefix_kv_cache=False)
        _sync_device(device)
        dt_uncached = max(time.perf_counter() - t_u0, 1e-6)
    dt_ref_c = max(dt_cached - dt_loop0, 1e-6)
    dt_ref_u = max(dt_uncached - dt_loop0, 1e-6)
    prefix_cache_bench = {
        "prompt_len": p_bench,
        "draft_len": d_bench,
        "refine_steps": r_bench,
        "cached_tok_per_s": round((6 * d_bench) / dt_cached, 1),
        "uncached_tok_per_s": round((6 * d_bench) / dt_uncached, 1),
        "total_speedup_x": round(dt_uncached / dt_cached, 3),
        "refine_only_speedup_x": round(dt_ref_u / dt_ref_c, 3),
    }

    # 5. Full 5-Channel Diagnostics on Unseen HotpotQA (strict eval mode -> zero channel_dropout!)
    print("[omni] Phase 5: 5-Channel leave-one-out / single-channel diagnostics ...", flush=True)
    hp_docs = list({d for ex in suite.hotpot_eval for d in ex.docs})
    model.ingest_per_token_documents(suite.encode_docs(hp_docs, device=device), clear_first=True)
    was_t_diag = model.training
    model.eval()
    try:
        with torch.no_grad():
            sx, _, st_p = suite.encode_qa_mlm_batch(
                suite.hotpot_eval[:8], device=device, draft_len=16,
                blank_id=model.blank_token_id, no_answer_token_id=model.no_answer_token_id, always_full_mask=True,
            )
            with _autocast_ctx(device, amp_dt):
                o_l = model(sx, attn_mode="prefix_bidir", prefix_len=int(st_p.item()), blank_kb=False)
            live_norms = {k: round(float(v.item()), 4) for k, v in o_l["extras"].items() if k.endswith("_norm")}
    finally:
        if was_t_diag:
            model.train()
    ch_loo: dict[str, Any] = {}
    ch_only: dict[str, Any] = {}
    for ch in ALL_KB_CHANNELS:
        ch_loo[ch] = _eval_qa_omni(model, suite, suite.hotpot_eval, device=device, draft_len=16, refine_steps=4, max_gen_eval=args.ablation_gen_eval, disabled_channels=(ch,), ingest_docs=False)
        others = tuple(c for c in ALL_KB_CHANNELS if c != ch)
        ch_only[ch] = _eval_qa_omni(model, suite, suite.hotpot_eval, device=device, draft_len=16, refine_steps=4, max_gen_eval=args.ablation_gen_eval, disabled_channels=others, ingest_docs=False)

    # 6. Continual Writable Meta-Learning (100% frozen pretrained OmniDeBERTa trunk!)
    # Tests BOTH pure graded-lattice plasticity (ExactKVBank muted so gradients drive 100% of reads!)
    # and full Two-Speed retention + zero LM forgetting.
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("[omni] Phase 6: Continual writable meta-KB (isolated lattice plasticity + Two-Speed) ...", flush=True)
    meta_out: dict[str, Any] = {}
    if args.meta_kb_steps > 0:
        adapt_s = suite.hotpot_eval[: min(48, len(suite.hotpot_eval))]
        hold_s = suite.hotpot_eval[min(48, len(suite.hotpot_eval)) :]
        saved_ex_k, saved_ex_v = model.exact_kv_bank.keys_u, model.exact_kv_bank.vals
        # Mute ExactKVBank so sparse meta-updates directly test writable graded-lattice plasticity!
        model.exact_kv_bank.clear()
        ab_lat = _eval_qa_omni(model, suite, adapt_s, device=device, draft_len=16, refine_steps=4, max_gen_eval=args.eval_gen_limit, ingest_docs=False)
        hb_lat = _eval_qa_omni(model, suite, hold_s, device=device, draft_len=16, refine_steps=4, max_gen_eval=args.eval_gen_limit, ingest_docs=False) if hold_s else {}
        saved_req = {n: p.requires_grad for n, p in model.named_parameters()}
        for p in model.parameters():
            p.requires_grad_(False)
        updater = SparseNodeRMSUpdater(
            model.memory, lr=args.meta_kb_lr, beta=0.95, anchor_weight=args.meta_kb_anchor, grad_clip=1.0, capture_anchor=True
        )
        model.eval()
        try:
            for _ in range(args.meta_kb_steps):
                mb = [adapt_s[rng.randrange(len(adapt_s))] for _ in range(min(4, len(adapt_s)))]
                mx, my, mp = suite.encode_qa_mlm_batch(
                    mb, device=device, draft_len=16, blank_id=model.blank_token_id,
                    no_answer_token_id=model.no_answer_token_id, always_full_mask=True,
                )
                leaves: list[tuple[int, torch.Tensor, torch.Tensor]] = []
                with _autocast_ctx(device, amp_dt):
                    om = model(mx, my, attn_mode="prefix_bidir", prefix_len=int(mp.item()), blank_kb=False, sparse_leaves=leaves)
                if leaves and om["loss"] is not None:
                    # Focus meta-KB update on real content answer tokens + [SEP] (downweight [BLANK] 0.15x!)
                    ol_f = om["logits"].float()
                    o_pt = F.cross_entropy(ol_f.reshape(-1, ol_f.shape[-1]), my.reshape(-1), ignore_index=-100, reduction="none").reshape_as(my)
                    o_v = (my != -100).float()
                    o_w = torch.where(my == model.blank_token_id, o_v * 0.15, o_v)
                    m_loss = (o_pt * o_w).sum() / o_w.sum().clamp(min=1.0)
                    m_loss.backward()
                    updater.step_leaves(leaves, preserve_blank_rows=True)
                del om, leaves
        finally:
            for n, p in model.named_parameters():
                p.requires_grad_(saved_req[n])
        aa_lat = _eval_qa_omni(model, suite, adapt_s, device=device, draft_len=16, refine_steps=4, max_gen_eval=args.eval_gen_limit, ingest_docs=False)
        ha_lat = _eval_qa_omni(model, suite, hold_s, device=device, draft_len=16, refine_steps=4, max_gen_eval=args.eval_gen_limit, ingest_docs=False) if hold_s else {}
        # Restore ExactKVBank and also report Two-Speed post-meta scores
        model.exact_kv_bank.keys_u, model.exact_kv_bank.vals = saved_ex_k, saved_ex_v
        aa_ts = _eval_qa_omni(model, suite, adapt_s, device=device, draft_len=16, refine_steps=4, max_gen_eval=args.eval_gen_limit, ingest_docs=False)
        meta_out = {
            "meta_steps": args.meta_kb_steps,
            "meta_lr": args.meta_kb_lr,
            "meta_anchor": args.meta_kb_anchor,
            "touched_nodes": updater.touched_node_count,
            "lattice_adapt_before": ab_lat,
            "lattice_adapt_after": aa_lat,
            "lattice_hold_before": hb_lat,
            "lattice_hold_after": ha_lat,
            "twospeed_adapt_after": aa_ts,
        }

    # 7. Optional Iso-Step Dense OmniDeBERTa Control (strictly blank_kb=True, same steps & upper unfreeze!)
    dense_ctrl_out: dict[str, Any] = {}
    if args.train_dense_control:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[omni] Phase 7: Training matched iso-step Dense OmniDeBERTa control ({args.steps} steps, blank_kb=True) ...", flush=True)
        d_cfg = LatticeConfig(key_dim=64, value_dim=64, dyadic_depths=(2, 3), router_hidden_dim=64, dtype="float32", seed=args.seed)
        d_model = OmniDeBERTaLatticeModel(
            model_id=args.model_id,
            lattice_config=d_cfg,
            query_layer=args.query_layer,
            num_queries=1,
            num_kv_prefix_tokens=0,
            channel_context_dim=64,
            hyper_lora_rank=4,
            channel_dropout_prob=0.0,
            num_read_stages=1,
            writer_depth="lower",
            init_gate=0.0,
            kv_salience_top_k=0,
            exact_kv_top_k=0,
            unfreeze_mode=args.unfreeze_mode,
            dtype=amp_dt,
            seed=args.seed,
        ).to(device)
        d_opt = d_model.build_optimizer(base_lr=args.lr, backbone_lr_scale=args.backbone_lr_scale, weight_decay=0.01)
        d_rng = random.Random(args.seed)
        d_model.train()
        d_params = [p for p in d_model.parameters() if p.requires_grad]
        import math as _m

        for step in range(args.steps):
            prog = float(step) / max(1.0, float(args.steps))
            warm = min(1.0, float(step + 1) / max(1.0, 0.08 * args.steps))
            lr_s = warm * (0.1 + 0.9 * 0.5 * (1.0 + _m.cos(_m.pi * prog)))
            for g in d_opt.param_groups:
                g["lr"] = float(g.get("base_lr", args.lr)) * lr_s
            d_opt.zero_grad(set_to_none=True)
            g_acc = max(1, int(args.grad_accum))
            for _ in range(g_acc):
                with _autocast_ctx(device, amp_dt):
                    if step % 2 == 0 and not args.qa_only_steps:
                        mc = suite.sample_lm_multichunk("train", max(1, args.batch_size // 2), 2, d_rng, device=device)
                        curr_c = mc[:, 1, :]
                        m_pos = (torch.rand_like(curr_c.float()) < 0.25) & (curr_c != suite.pad_id) & (curr_c != suite.eos_id)
                        if not bool(m_pos.any().item()):
                            m_pos[:, 1] = True
                        o_d = d_model(curr_c.masked_fill(m_pos, suite.mask_id), curr_c.masked_fill(~m_pos, -100), attn_mode="bidir_chunk", blank_kb=True)
                        d_loss = o_d["loss"]
                    else:
                        sub = [suite.qa_train[d_rng.randrange(len(suite.qa_train))] for _ in range(min(args.qa_batch_size, len(suite.qa_train)))]
                        d_len = 24 if any(e.family in ("bird_sql", "sqlgym", "agent_tool", "dolci_tool", "swe_polybench", "bigcodebench") for e in sub) else 16
                        qx, qy, qt = suite.encode_qa_mlm_batch(
                            sub, device=device, max_prompt_len=args.max_prompt_len, draft_len=d_len,
                            blank_id=d_model.blank_token_id, no_answer_token_id=d_model.no_answer_token_id,
                        )
                        o_d = d_model(qx, qy, attn_mode="prefix_bidir", prefix_len=int(qt.item()), blank_kb=True)
                        ql_f = o_d["logits"].float()
                        q_pt = F.cross_entropy(ql_f.reshape(-1, ql_f.shape[-1]), qy.reshape(-1), ignore_index=-100, reduction="none").reshape_as(qy)
                        q_v = (qy != -100).float()
                        q_w = torch.where(qy == d_model.blank_token_id, q_v * 0.15, q_v)
                        d_loss = (q_pt * q_w).sum() / q_w.sum().clamp(min=1.0)
                if bool(torch.isfinite(d_loss).item()):
                    (d_loss / float(g_acc)).backward()
            gn = torch.nn.utils.clip_grad_norm_(d_params, 1.0)
            if bool(torch.isfinite(gn).item()):
                d_opt.step()
        dense_ctrl_out = {
            "hotpotqa": _eval_qa_omni(d_model, suite, suite.hotpot_eval, device=device, draft_len=16, refine_steps=4, max_gen_eval=args.eval_gen_limit, blank_kb=True, ingest_docs=False),
            "bird_sql": _eval_qa_omni(d_model, suite, suite.bird_eval, device=device, draft_len=24, max_prompt_len=args.max_prompt_len, refine_steps=6, block_size=6, max_gen_eval=args.eval_gen_limit, blank_kb=True, ingest_docs=False),
        }
        for fam, exs_f in suite.agent_eval.items():
            if exs_f:
                dense_ctrl_out[fam] = _eval_qa_omni(d_model, suite, exs_f, device=device, draft_len=24, max_prompt_len=args.max_prompt_len, refine_steps=6, block_size=6, max_gen_eval=args.eval_gen_limit, blank_kb=True, ingest_docs=False)
        del d_model, d_opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report = {
        "meta": {
            "model_id": args.model_id,
            "active_text_params": model.active_param_count(),
            "stored_memory_params": model.stored_memory_param_count(),
            "mem_depths": list(depths),
            "key_dim": args.key_dim,
            "value_dim": args.value_dim,
            "mem_dtype": mem_dtype,
            "exact_kv_top_k": args.exact_kv_top_k,
            "exact_kv_dropout": args.exact_kv_dropout,
            "num_queries": args.num_queries,
            "scratchpad_dim": lat_cfg.resolved_scratchpad_dim,
            "walker_ffn_mult": args.walker_ffn_mult,
            "num_kv_prefix_tokens": args.num_kv_prefix_tokens,
            "channel_context_dim": args.channel_context_dim,
            "hyper_lora_mode": args.hyper_lora_mode,
            "channel_dropout": args.channel_dropout,
            "channel_norm_mode": args.channel_norm_mode,
            "kb_query_scope": args.kb_query_scope,
            "focused_tasks": list(focused_fams),
            "no_answer_token_id": model.no_answer_token_id,
            "include_agent_tasks": bool(args.include_agent_tasks),
            "read_stages": model.num_read_stages,
            "writer_depth": model.writer_depth,
            "unfreeze_mode": args.unfreeze_mode,
            "steps": args.steps,
            "grad_accum": max(1, int(args.grad_accum)),
            "step_ms": round(step_ms, 2),
            "peak_cuda_gb": round(float(torch.cuda.max_memory_allocated(device)) / float(1 << 30), 2) if device.type == "cuda" else 0.0,
            "parity_step0_max_diff": parity_diff,
        },
        "vanilla_baseline_blank_kb": {"lm": base_lm, "hotpotqa": base_hp},
        "general_lm": {"kb_on": lm_kb, "blank_kb": lm_0},
        "hotpotqa_unseen": {"kb_r4": hp_kb, "kb_r1": hp_r1, "kb_block4": hp_blk, "kb_rolling": hp_roll, "blank_kb": hp_0},
        "squad_v2_unseen": {"kb_on": sq_kb, "blank_kb": sq_0},
        "bird_sql_unseen_dbs": {"kb_on": bd_kb, "blank_kb": bd_0},
        "agent_tasks_unseen": agent_reports,
        "prefix_kv_cache_bench": prefix_cache_bench,
        "channel_diag_hotpotqa": {"live_norms": live_norms, "leave_one_out": ch_loo, "single_channel_only": ch_only},
        "continual_meta_kb": meta_out,
        "iso_step_dense_control": dense_ctrl_out,
    }
    agent_lines = "".join(
        f"\n  AGENT[{k}] kb={v['kb_on']['f1']:.3f} ans_nll={v['kb_on']['ans_nll']:.3f} vs blank={v['blank_kb']['f1']:.3f} ans_nll={v['blank_kb']['ans_nll']:.3f}"
        + (f" tool={v['kb_on']['tool_name_acc']:.3f}" if "tool_name_acc" in v["kb_on"] else "")
        + (f" file={v['kb_on']['file_hit_acc']:.3f}" if "file_hit_acc" in v["kb_on"] else "")
        + (f" sql_f1={v['kb_on']['sql_tok_f1']:.3f}" if "sql_tok_f1" in v["kb_on"] else "")
        for k, v in agent_reports.items()
    )
    print(
        f"[omni] DONE! LM kb={lm_kb} vs blank={lm_0}\n"
        f"  Hotpot kb_r4={hp_kb['f1']:.3f} nll={hp_kb['nll']:.3f} ans_nll={hp_kb['ans_nll']:.3f} vs blank={hp_0['f1']:.3f} ans_nll={hp_0['ans_nll']:.3f} "
        f"| r1={hp_r1['tok_per_s']}t/s blk4={hp_blk['f1']:.3f} roll={hp_roll['f1']:.3f}\n"
        f"  SQuAD  kb={sq_kb['f1']:.3f} ans_nll={sq_kb['ans_nll']:.3f} abst={sq_kb.get('abstention_acc', 0):.3f} vs blank={sq_0['f1']:.3f} ans_nll={sq_0['ans_nll']:.3f}\n"
        f"  BIRD   kb={bd_kb['f1']:.3f} ans_nll={bd_kb['ans_nll']:.3f} vs blank={bd_0['f1']:.3f} ans_nll={bd_0['ans_nll']:.3f}"
        f"{agent_lines}\n"
        f"  CACHE  {prefix_cache_bench}\n"
        f"  NORMS  {live_norms}",
        flush=True,
    )
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[omni] Wrote JSON report to {p}", flush=True)
    model.memory.close_mmap()
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="OmniDeBERTa-300M-A115M-Base + Giant Writable Two-Speed Lattice KB")
    ap.add_argument("--model-id", default=OMNIDEBERTA_MODEL_ID)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--qa-batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1, help="Microbatch gradient accumulation steps (keeps VRAM tight on GB10!)")
    ap.add_argument("--cuda-memory-gb", type=float, default=None, help="Explicit CUDA memory cap in GiB (defaults to NATLANG_CUDA_MEMORY_GB)")
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--max-lm-tokens", type=int, default=300_000)
    ap.add_argument("--corpus-chunks", type=int, default=256)
    ap.add_argument("--n-hotpot-train", type=int, default=1200)
    ap.add_argument("--n-hotpot-eval", type=int, default=120)
    ap.add_argument("--n-squad-train", type=int, default=800)
    ap.add_argument("--n-squad-eval", type=int, default=120)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--backbone-lr-scale", type=float, default=0.05)
    ap.add_argument("--init-gate", type=float, default=0.0, help="ReZero gate init (0.0 preserves exact pretrained Post-LN LM at step 0)")
    ap.add_argument("--unfreeze-mode", choices=("none", "upper", "all"), default="upper")
    ap.add_argument("--query-layer", type=int, default=7)
    ap.add_argument("--mem-depths", default="2,3,4,5,6,7,8")
    ap.add_argument("--key-dim", type=int, default=512)
    ap.add_argument("--value-dim", type=int, default=1024)
    ap.add_argument("--mem-dtype", default="int4")
    ap.add_argument("--num-paths", type=int, default=8)
    ap.add_argument("--scratchpad-dim", type=int, default=256, help="Closed-loop walker scratchpad width (keeps VRAM compact at value_dim=2048!)")
    ap.add_argument("--walker-ffn-mult", type=float, default=1.0, help="Closed-loop walker SwiGLU FFN expansion ratio")
    ap.add_argument("--num-queries", type=int, default=8)
    ap.add_argument("--num-kv-prefix-tokens", type=int, default=8)
    ap.add_argument("--channel-context-dim", type=int, default=512)
    ap.add_argument("--hyper-lora-mode", choices=("direct", "shared_basis"), default="direct")
    ap.add_argument("--hyper-lora-rank", type=int, default=16)
    ap.add_argument("--channel-dropout", type=float, default=0.20)
    ap.add_argument("--channel-norm-mode", choices=("none", "inv_sqrt_active"), default="inv_sqrt_active")
    ap.add_argument("--kb-query-scope", choices=("all", "draft_only"), default="all", help="draft_only queries giant lattice only at draft tokens in prefix_bidir (6-10x faster!)")
    ap.add_argument("--focused-tasks", default="", help="Optional comma-separated subset of QA/agent families for focused high-step runs (e.g. hotpotqa,bird_sql,sqlgym)")
    ap.add_argument("--qa-only-steps", action="store_true", help="Spend 100% of training steps on focused QA/agent tasks (skipping alternating LM steps)")
    ap.add_argument("--train-dense-control", action="store_true", help="Also train an iso-step Dense OmniDeBERTa control (blank_kb=True) for apples-to-apples comparison")
    ap.add_argument("--meta-kb-lr", type=float, default=2e-2)
    ap.add_argument("--meta-kb-anchor", type=float, default=0.05)
    ap.add_argument("--max-prompt-len", type=int, default=128)
    ap.add_argument("--include-agent-tasks", action="store_true", help="Include Dolci-Tool, AgentTraj-L (SQLGym + Tools), SWE-PolyBench_Verified, BigCodeBench-Hard")
    ap.add_argument("--agent-train-per-family", type=int, default=320)
    ap.add_argument("--agent-eval-per-family", type=int, default=80)
    ap.add_argument("--agent-families", default="dolci_tool,sqlgym,agent_tool,swe_polybench,bigcodebench")
    ap.add_argument("--read-stages", type=int, default=2, choices=(1, 2, 3))
    ap.add_argument("--writer-depth", choices=("full", "lower"), default="full", help="full = all 16 pretrained OmniDeBERTa layers (EmbeddingGemma-2 semantic depth)")
    ap.add_argument("--kv-salience-top-k", type=int, default=16)
    ap.add_argument("--exact-kv-top-k", type=int, default=16)
    ap.add_argument("--exact-kv-dropout", type=float, default=0.30, help="Drop ExactKVBank during training so the graded lattice stays OOD-generalizable")
    ap.add_argument("--hindsight-chunks", type=int, default=4)
    ap.add_argument("--meta-kb-steps", type=int, default=24)
    ap.add_argument("--eval-gen-limit", type=int, default=48)
    ap.add_argument("--ablation-gen-eval", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default=None)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    run_omnideberta_eval(build_arg_parser().parse_args(argv))


if __name__ == "__main__":
    main()
