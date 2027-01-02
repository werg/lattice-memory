"""End-to-End Real-World Eval & Training for Pretrained ``allenai/olmicro-275m-base`` + Giant Two-Speed KB.

Tests Option B (fluent small causal generative core from Nov 2026 + 1.51B INT4 writable Two-Speed KB
+ all 5 wide channels) head-to-head against BOTH vanilla ``olmicro-275m-base`` AND an iso-step
fine-tuned **Dense ``olmicro-275m-base`` control** across real causal LM, unseen HotpotQA,
unseen-DB BIRD-SQL & AgentTraj-L SQLGym, unseen-trajectory AgentTraj-L Tools, and unseen-repo
SWE-PolyBench_Verified!
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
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
from bench.olmicro_lattice import (
    FP32SparseDeltaMetaKB,
    OLMICRO_MODEL_ID,
    OlmicroLatticeModel,
    load_olmicro_tokenizer,
)
from bench.real_general_eval import (
    RealQAExample,
    _SHARD_ROOT,
    _load_bird_sql,
    _load_hotpot,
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
from lattice_memory import LatticeConfig

__all__ = ["OlmicroRealSuite", "build_arg_parser", "run_olmicro_eval"]


def _apply_cuda_memory_cap(device: torch.device, memory_gb: float | None = None) -> float | None:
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


class OlmicroRealSuite:
    """Real multi-domain suite tokenized with ``allenai/olmicro-275m-base``'s native 100K tokenizer."""

    def __init__(
        self,
        tok: Any,
        *,
        seq_len: int = 128,
        max_lm_tokens: int = 300_000,
        n_hotpot_train: int = 1000,
        n_hotpot_eval: int = 80,
        agent_train_per_family: int = 500,
        agent_eval_per_family: int = 60,
        agent_families: Sequence[str] = ("sqlgym", "agent_tool", "swe_polybench"),
        seed: int = 42,
    ) -> None:
        self.tok = tok
        self.seq_len = int(seq_len)
        self.eos_id = int(tok.eos_token_id)
        self.pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else self.eos_id)
        nl_ids = tok.encode("\n", add_special_tokens=False)
        self.nl_id = int(nl_ids[-1]) if nl_ids else self.eos_id

        hp_tr = _load_hotpot(_SHARD_ROOT / "hotpotqa__hotpot_qa/distractor/train-00000-of-00002.parquet", n_hotpot_train, seed=seed)
        hp_ev = _load_hotpot(_SHARD_ROOT / "hotpotqa__hotpot_qa/distractor/validation-00000-of-00001.parquet", n_hotpot_eval, seed=seed + 1)
        bird_tr, bird_ev = _load_bird_sql(seed=seed)
        ag_tr, ag_ev = load_agent_datasets(
            max_train_per_family=agent_train_per_family,
            max_eval_per_family=agent_eval_per_family,
            families=agent_families,
            seed=seed,
        )

        self.qa_train: list[RealQAExample] = hp_tr + bird_tr + ag_tr
        self.hotpot_eval = hp_ev
        self.bird_eval = bird_ev[:80]
        self.agent_eval = ag_ev

        lm_sources = [
            _SHARD_ROOT / "karpathy__climbmix-400b-shuffle/shard_00000.parquet",
            _SHARD_ROOT / "HuggingFaceTB__finemath/finemath-3plus/train-00000-of-00128.parquet",
            _SHARD_ROOT / "OpenCoder-LLM__opc-fineweb-code-corpus/data/train-00000-of-00510.parquet",
        ]
        present = [p for p in lm_sources if p.exists()]
        lm_texts: list[str] = []
        per_chars = max(200_000, (max_lm_tokens * 5) // max(len(present), 1))
        for p in present:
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
        # Strictly disjoint halves: corpus ingested into KB NEVER overlaps val evaluation queries!
        val_mid = max(self.seq_len * 2, len(self.val_lm) // 2)
        self.val_corpus_lm = self.val_lm[:val_mid]
        self.val_eval_lm = self.val_lm[val_mid:]
        self.lm_sources = [p.parent.name for p in present]
        counts = Counter(self.train_lm.tolist())
        self.rare_set = {tid for tid, c in counts.items() if c <= 3}

    def sample_lm_multichunk(self, split: str, batch_size: int, n_chunks: int, rng: random.Random, device: torch.device) -> torch.Tensor:
        stream = self.train_lm if split == "train" else self.val_eval_lm
        span = n_chunks * self.seq_len
        max_st = max(0, len(stream) - span)
        rows = [stream[rng.randint(0, max_st) :][:span].view(n_chunks, self.seq_len) for _ in range(batch_size)]
        return torch.stack(rows, dim=0).to(device)

    def val_corpus_chunks(self, n_chunks: int, device: torch.device) -> torch.Tensor:
        import numpy as np

        max_st = max(0, len(self.val_corpus_lm) - self.seq_len)
        starts = list(range(0, max_st + 1, self.seq_len))
        if len(starts) > n_chunks:
            lin = np.linspace(0, len(starts) - 1, num=n_chunks, dtype=np.int64)
            starts = [starts[int(i)] for i in lin]
        return torch.stack([self.val_corpus_lm[s : s + self.seq_len] for s in starts], dim=0).to(device)

    def encode_docs(self, docs: Sequence[str], *, device: torch.device, max_doc_len: int = 160) -> torch.Tensor:
        if not docs:
            return torch.zeros((0, 8), dtype=torch.long, device=device)
        seqs = [(self.tok.encode(d, add_special_tokens=False) + [self.eos_id])[:max_doc_len] for d in docs]
        ml = max(max(len(s) for s in seqs), 4)
        out = torch.full((len(seqs), ml), self.pad_id, dtype=torch.long)
        for i, s in enumerate(seqs):
            out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        return out.to(device)

    def encode_qa_causal_batch(
        self,
        exs: Sequence[RealQAExample],
        *,
        device: torch.device,
        max_prompt_len: int = 128,
        max_ans_len: int = 36,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Right-pad causal ``prompt + ' ' + answer + [EOS]`` -> ``(inp, labels, attn_mask, min_p_len)``."""
        rows_x: list[list[int]] = []
        rows_y: list[list[int]] = []
        p_lens: list[int] = []
        for ex in exs:
            p = self.tok.encode(ex.prompt, add_special_tokens=False)[:max_prompt_len]
            a = self.tok.encode(" " + ex.answer, add_special_tokens=False)[: max_ans_len - 1] + [self.eos_id]
            if not p:
                p = [self.eos_id]
            seq = p + a
            lbl = [-100] * len(p) + a
            rows_x.append(seq)
            rows_y.append(lbl)
            p_lens.append(len(p))
        ml = max(len(r) for r in rows_x)
        inp = torch.full((len(exs), ml), self.pad_id, dtype=torch.long)
        lbl = torch.full((len(exs), ml), -100, dtype=torch.long)
        am = torch.zeros((len(exs), ml), dtype=torch.long)
        for i, (rx, ry) in enumerate(zip(rows_x, rows_y)):
            inp[i, : len(rx)] = torch.tensor(rx, dtype=torch.long)
            lbl[i, : len(ry)] = torch.tensor(ry, dtype=torch.long)
            am[i, : len(rx)] = 1
        # Start KB queries at (min_prompt_len - 1) so EVERY answer token & its predicting prompt-end token gets KB!
        kb_start = max(0, min(p_lens) - 1)
        return inp.to(device), lbl.to(device), am.to(device), kb_start


@torch.no_grad()
def _eval_lm_olmicro(
    model: OlmicroLatticeModel,
    suite: OlmicroRealSuite,
    corpus_chunks: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 4,
    batches: int = 8,
    blank_kb: bool = False,
) -> dict[str, Any]:
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    was_t = model.training
    model.eval()
    try:
        if not blank_kb:
            model.ingest_per_token_documents(corpus_chunks, pad_id=-1, clear_first=True)
        in_corpus = set(corpus_chunks.reshape(-1).tolist())
        rng = random.Random(999)
        tot_l = tot_n = rare_l = rare_n = echo_l = echo_n = 0.0
        for _ in range(batches):
            mc = suite.sample_lm_multichunk("val", batch_size, 2, rng, device=device)
            prev_c, curr_c = mc[:, 0, :], mc[:, 1, :]
            with _autocast_ctx(device, amp_dt):
                if not blank_kb:
                    wk, wv, wm, _, _ = model.encode_per_token_kv(prev_c, pad_id=-1, use_suffix=False)
                    ov = model.write_lattice_overlay(wk[wm], wv[wm], differentiable=False)
                    out = model(curr_c, sparse_overlay=ov, exact_kv=(wk[wm], wv[wm]))
                else:
                    out = model(curr_c, blank_kb=True)
            sl = out["logits"][:, :-1, :].float()
            sy = curr_c[:, 1:]
            pt = F.cross_entropy(sl.reshape(-1, sl.shape[-1]), sy.reshape(-1), reduction="none").reshape_as(sy)
            tot_l += float(pt.sum().item())
            tot_n += float(sy.numel())
            for r_ids, r_ls in zip(sy.cpu().tolist(), pt.cpu().tolist()):
                for tid, lv in zip(r_ids, r_ls):
                    if tid in suite.rare_set:
                        rare_l += lv
                        rare_n += 1.0
                        if tid in in_corpus:
                            echo_l += lv
                            echo_n += 1.0
        v_nll = tot_l / max(tot_n, 1.0)
        return {
            "val_nll": round(v_nll, 4),
            "ppl": round(math.exp(min(v_nll, 20.0)), 2),
            "rare_nll": round(rare_l / max(rare_n, 1.0), 4) if rare_n > 0 else round(v_nll, 4),
            "echo_nll": round(echo_l / max(echo_n, 1.0), 4) if echo_n > 0 else round(v_nll, 4),
            "rare_tokens": int(rare_n),
            "echo_tokens": int(echo_n),
        }
    finally:
        if was_t:
            model.train()


@torch.no_grad()
def _eval_retrieval_recall(
    model: OlmicroLatticeModel,
    suite: OlmicroRealSuite,
    exs: Sequence[RealQAExample],
    *,
    device: torch.device,
    doc_to_id: dict[str, int] | None = None,
    max_prompt_len: int = 128,
    max_ans_len: int = 36,
    top_k: int = 32,
) -> dict[str, Any]:
    """Strictly measure gold-document write_coverage, doc_hit@1/@K, and gold-doc tok_recall@1/@K."""
    if not exs or model.exact_kv_bank.target_ids is None or len(model.exact_kv_bank) == 0:
        return {"write_coverage": 0.0, "doc_hit_at_1": 0.0, "strict_tok_recall_at_k": 0.0, "bank_entries": len(model.exact_kv_bank)}
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    written_tids = model.exact_kv_bank.target_ids.detach().cpu().tolist()
    written_dids = model.exact_kv_bank.doc_ids.detach().cpu().tolist() if model.exact_kv_bank.doc_ids is not None else None
    written_by_doc: dict[int, set[int]] = {}
    if written_dids is not None:
        for d_i, t_i in zip(written_dids, written_tids, strict=False):
            written_by_doc.setdefault(int(d_i), set()).add(int(t_i))
    written_any = set(written_tids)
    was_t = model.training
    model.eval()
    tot_tok = cov_tok = dh1 = dhk = strict_h1 = strict_hk = 0
    try:
        for st in range(0, min(len(exs), 48), 8):
            sub = exs[st : st + 8]
            inp, lbl, am, kb_st = suite.encode_qa_causal_batch(sub, device=device, max_prompt_len=max_prompt_len, max_ans_len=max_ans_len)
            with _autocast_ctx(device, amp_dt):
                _, h_tap = model._encode_trunk_with_tap(inp, am)
                mq = model.mq_projector.encode_read_queries(h_tap, stage_idx=0, slice_start=kb_st)
                pack = model.exact_kv_bank.lookup_target_and_doc_ids(mq, top_k=top_k)
            if pack is None:
                continue
            ret_cpu = pack[0].cpu().tolist()
            rd_cpu = pack[1].cpu().tolist() if pack[1] is not None else None
            lbl_cpu = lbl.cpu().tolist()
            for bi, ex in enumerate(sub):
                gold_docs = {doc_to_id[d] for d in ex.docs if doc_to_id is not None and d in doc_to_id}
                for rel_j in range(len(ret_cpu[bi])):
                    abs_pos = kb_st + rel_j
                    if abs_pos + 1 >= len(lbl_cpu[bi]):
                        break
                    gold_tid = int(lbl_cpu[bi][abs_pos + 1])
                    if gold_tid < 0 or gold_tid == suite.eos_id:
                        continue
                    tot_tok += 1
                    in_gold = any(gold_tid in written_by_doc.get(gd, ()) for gd in gold_docs) if gold_docs else (gold_tid in written_any)
                    if rd_cpu is not None and gold_docs:
                        if rd_cpu[bi][rel_j][0] in gold_docs:
                            dh1 += 1
                        if any(rd in gold_docs for rd in rd_cpu[bi][rel_j]):
                            dhk += 1
                    if in_gold:
                        cov_tok += 1
                        if rd_cpu is not None and gold_docs:
                            if rd_cpu[bi][rel_j][0] in gold_docs and ret_cpu[bi][rel_j][0] == gold_tid:
                                strict_h1 += 1
                            if any(rd in gold_docs and rt == gold_tid for rd, rt in zip(rd_cpu[bi][rel_j], ret_cpu[bi][rel_j], strict=False)):
                                strict_hk += 1
                        elif gold_tid in ret_cpu[bi][rel_j]:
                            strict_hk += 1
        return {
            "write_coverage": round(cov_tok / max(tot_tok, 1), 4),
            "doc_hit_at_1": round(dh1 / max(tot_tok, 1), 4),
            "doc_hit_at_k": round(dhk / max(tot_tok, 1), 4),
            "strict_tok_recall_at_1": round(strict_h1 / max(cov_tok, 1), 4),
            "strict_tok_recall_at_k": round(strict_hk / max(cov_tok, 1), 4),
            "end_to_end_strict_recall": round(strict_hk / max(tot_tok, 1), 4),
            "top_k": int(top_k),
            "bank_entries": len(model.exact_kv_bank),
            "eval_tokens": tot_tok,
        }
    finally:
        if was_t:
            model.train()


@torch.no_grad()
def _eval_qa_olmicro(
    model: OlmicroLatticeModel,
    suite: OlmicroRealSuite,
    exs: Sequence[RealQAExample],
    *,
    device: torch.device,
    max_prompt_len: int = 128,
    max_new_tokens: int = 32,
    max_gen_eval: int = 32,
    blank_kb: bool = False,
    sparse_overlay: Any | None = None,
    disabled_channels: Sequence[str] | None = None,
    kb_source: str = "both",
    ingest_docs: bool = True,
    measure_recall: bool = False,
) -> dict[str, Any]:
    if not exs:
        return {"ans_nll": 0.0, "em": 0.0, "f1": 0.0, "tok_per_s": 0.0}
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    was_t = model.training
    model.eval()
    try:
        doc_to_id: dict[str, int] | None = None
        if not blank_kb and ingest_docs:
            all_docs = list({d for ex in exs for d in ex.docs})
            doc_to_id = {d: i for i, d in enumerate(all_docs)}
            d_ids = suite.encode_docs(all_docs, device=device)
            model.ingest_per_token_documents(d_ids, clear_first=True)
        tot_l = tot_n = 0.0
        for st in range(0, len(exs), 8):
            sub = exs[st : st + 8]
            inp, lbl, am, kb_st = suite.encode_qa_causal_batch(sub, device=device, max_prompt_len=max_prompt_len, max_ans_len=max_new_tokens)
            with _autocast_ctx(device, amp_dt):
                out = model(
                    inp, lbl, attention_mask=am, kb_slice_start=kb_st,
                    blank_kb=blank_kb, sparse_overlay=sparse_overlay, disabled_channels=disabled_channels,
                    kb_source=kb_source,
                )
            sl = out["logits"][:, :-1, :].float()
            sy = lbl[:, 1:]
            pt = F.cross_entropy(sl.reshape(-1, sl.shape[-1]), sy.reshape(-1), ignore_index=-100, reduction="none").reshape_as(sy)
            m = sy != -100
            nm = float(m.sum().item())
            if nm > 0:
                tot_l += float(pt[m].sum().item())
                tot_n += nm
        ans_nll = tot_l / max(tot_n, 1.0)

        eval_gen = exs[: min(len(exs), max(0, int(max_gen_eval)))]
        em_sum = f1_sum = tool_sum = file_sum = sql_f1_sum = 0.0
        tool_tot = file_tot = sql_tot = 0
        tot_tok = 0
        samples: list[dict[str, str]] = []
        _sync_device(device)
        t0 = time.perf_counter()
        for idx_g, ex in enumerate(eval_gen):
            p_ids = suite.tok.encode(ex.prompt, add_special_tokens=False)[:max_prompt_len]
            if not p_ids:
                p_ids = [suite.eos_id]
            pt_in = torch.tensor([p_ids], dtype=torch.long, device=device)
            with _autocast_ctx(device, amp_dt):
                gen = model.generate_ar(
                    pt_in, max_new_tokens=max_new_tokens, blank_kb=blank_kb,
                    sparse_overlay=sparse_overlay,
                    disabled_channels=disabled_channels, kb_source=kb_source, stop_token_ids=(suite.eos_id, suite.nl_id),
                )
            g_ids = []
            for tid in gen[0].tolist():
                if tid in (suite.eos_id, suite.nl_id):
                    break
                g_ids.append(int(tid))
            pred = suite.tok.decode(g_ids, skip_special_tokens=True).strip()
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
            tot_tok += max(1, int(gen.shape[1]))
            if idx_g < 4:
                samples.append({"gold": ex.answer[:80], "pred": pred[:80]})
        _sync_device(device)
        dt = max(time.perf_counter() - t0, 1e-6)
        res: dict[str, Any] = {
            "ans_nll": round(ans_nll, 4),
            "em": round(em_sum / max(len(eval_gen), 1), 4),
            "f1": round(f1_sum / max(len(eval_gen), 1), 4),
            "tok_per_s": round(tot_tok / dt, 1) if eval_gen else 0.0,
            "total": len(exs),
        }
        if samples and ingest_docs:
            res["samples"] = samples
        if tool_tot > 0:
            res["tool_name_acc"] = round(tool_sum / tool_tot, 4)
        if file_tot > 0:
            res["file_hit_acc"] = round(file_sum / file_tot, 4)
        if sql_tot > 0:
            res["sql_tok_f1"] = round(sql_f1_sum / sql_tot, 4)
        if measure_recall and not blank_kb and model.exact_kv_top_k > 0:
            res["retrieval"] = _eval_retrieval_recall(
                model, suite, exs, device=device, doc_to_id=doc_to_id, max_prompt_len=max_prompt_len, max_ans_len=max_new_tokens, top_k=model.exact_kv_top_k
            )
        return res
    finally:
        if was_t:
            model.train()


def run_olmicro_eval(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = _resolve_device(args.device)
    capped_gb = _apply_cuda_memory_cap(device, args.cuda_memory_gb)
    if capped_gb is not None:
        print(f"[olmicro] Enforced CUDA memory cap: {capped_gb:.1f} GiB (NATLANG_CUDA_MEMORY_GB)", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32

    tok = load_olmicro_tokenizer(args.model_id)
    agent_fams = tuple(x.strip() for x in args.agent_families.split(",") if x.strip())
    suite = OlmicroRealSuite(
        tok,
        seq_len=args.seq_len,
        max_lm_tokens=args.max_lm_tokens,
        n_hotpot_train=args.n_hotpot_train,
        n_hotpot_eval=args.n_hotpot_eval,
        agent_train_per_family=args.agent_train_per_family,
        agent_eval_per_family=args.agent_eval_per_family,
        agent_families=agent_fams,
        seed=args.seed,
    )
    print(
        f"[olmicro] Loaded suite: lm={suite.lm_sources} qa_train={len(suite.qa_train)} "
        f"hp_ev={len(suite.hotpot_eval)} bird_ev={len(suite.bird_eval)} "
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
    model = OlmicroLatticeModel(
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
        init_gate=args.init_gate,
        num_read_stages=args.read_stages,
        kv_salience_top_k=args.kv_salience_top_k,
        exact_salience_top_k=args.exact_salience_top_k,
        exact_kv_top_k=args.exact_kv_top_k,
        doc_boost=float(getattr(args, "doc_boost", 0.0)),
        unfreeze_mode=args.unfreeze_mode,
        dtype=amp_dt,
        seed=args.seed,
    ).to(device)
    print(
        f"[olmicro] Built OlmicroLattice ({_fmt_params(model.active_param_count())} active / "
        f"{_fmt_params(model.stored_memory_param_count())} mem, exact_kv={args.exact_kv_top_k}, "
        f"full_attn_upper={model.full_attn_upper_layers}, stages={model.num_read_stages})",
        flush=True,
    )

    # 1. Exact step-0 blank-KB parity check vs vanilla OlmicroForCausalLM!
    model.eval()
    model.memory.clear()
    model.exact_kv_bank.clear()
    with torch.no_grad():
        px, _, am, kb_st = suite.encode_qa_causal_batch(suite.hotpot_eval[:2], device=device, max_prompt_len=64, max_ans_len=16)
        with _autocast_ctx(device, amp_dt):
            lb = model(px, attention_mask=am, kb_slice_start=kb_st, blank_kb=True)["logits"]
            le = model(px, attention_mask=am, kb_slice_start=kb_st, blank_kb=False)["logits"]
        parity_diff = float((lb.float() - le.float()).abs().max().item())
        print(f"[olmicro] Step-0 blank-KB parity max_diff={parity_diff:.2e}", flush=True)
        assert parity_diff == 0.0, f"Blank-KB parity violated: {parity_diff}"

    # 2. Vanilla pretrained baseline (blank_kb=True before training)
    val_corpus = suite.val_corpus_chunks(args.corpus_chunks, device=device)
    base_lm = _eval_lm_olmicro(model, suite, val_corpus, device=device, batch_size=max(2, args.batch_size // 2), blank_kb=True)
    base_hp = _eval_qa_olmicro(model, suite, suite.hotpot_eval, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=20, max_gen_eval=args.eval_gen_limit, blank_kb=True, ingest_docs=False)
    base_bd = _eval_qa_olmicro(model, suite, suite.bird_eval, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=36, max_gen_eval=args.eval_gen_limit, blank_kb=True, ingest_docs=False)
    print(f"[olmicro] Vanilla baseline: LM={base_lm} | HP={base_hp} | BIRD={base_bd}", flush=True)

    # 3. Joint training (reverse-chunk suffix hindsight + causal overlay + QA/SQL/Tool/SWE causal SFT!)
    opt = model.build_optimizer(base_lr=args.lr, backbone_lr_scale=args.backbone_lr_scale, weight_decay=0.01)
    rng = random.Random(args.seed)
    model.train()
    model.memory.clear()
    model.exact_kv_bank.clear()
    trainable = [p for p in model.parameters() if p.requires_grad]
    t0 = time.perf_counter()
    last_lm = last_qa = 0.0
    skipped = 0
    for step in range(args.steps):
        prog = float(step) / max(1.0, float(args.steps))
        warm = min(1.0, float(step + 1) / max(1.0, 0.08 * args.steps))
        lr_s = warm * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = float(g.get("base_lr", args.lr)) * lr_s

        opt.zero_grad(set_to_none=True)
        g_acc = max(1, int(args.grad_accum))
        step_ok = True
        for _ in range(g_acc):
            with _autocast_ctx(device, amp_dt):
                if step % 3 == 0 and not args.qa_only_steps:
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
                        ex_tids = wtgt[wm] if ex_arg is not None else None
                        o_lm = model(
                            curr_c, curr_c, kb_dropout=0.10, sparse_overlay=ov, exact_kv=ex_arg,
                            exact_tids=ex_tids, kb_source=("hybrid_copy" if ex_arg is not None else "both"),
                        )
                        recon = model.per_token_val_recon_loss(wv, wtgt, wm)
                        loss = o_lm["loss"] + 0.03 * o_lm["aux_loss"] + 0.15 * recon
                        last_lm = float(o_lm["loss"].detach().item())
                else:
                    sub = [suite.qa_train[rng.randrange(len(suite.qa_train))] for _ in range(min(args.qa_batch_size, len(suite.qa_train)))]
                    qx, qy, qam, kb_st = suite.encode_qa_causal_batch(sub, device=device, max_prompt_len=args.max_prompt_len, max_ans_len=36)
                    all_d: list[str] = []
                    doc_ex_ids: list[int] = []
                    for ex_i, ex in enumerate(sub):
                        for d_txt in ex.docs[:2]:
                            all_d.append(d_txt)
                            doc_ex_ids.append(ex_i)
                    d_ids = suite.encode_docs(all_d, device=device)
                    emit_k = 0 if args.exact_salience_top_k == 0 else max(args.kv_salience_top_k, args.exact_salience_top_k)
                    wk, wv, wm, wtgt, wsal = model.encode_per_token_kv(d_ids, salience_top_k=emit_k, use_suffix=False)
                    doc_grp = torch.tensor(doc_ex_ids, dtype=torch.long, device=device).unsqueeze(1).expand_as(wm)[wm]
                    q_grp = torch.arange(len(sub), dtype=torch.long, device=device)
                    # Graded lattice uses top-kv_salience_top_k; ExactKVBank gets full verbatim coverage!
                    if args.kv_salience_top_k > 0 and wk.shape[1] > args.kv_salience_top_k:
                        sel_l = torch.topk(wsal.masked_fill(~wm, -1e9), k=args.kv_salience_top_k, dim=-1).indices
                        ml = torch.gather(wm, 1, sel_l)
                        kl = torch.gather(wk, 1, sel_l.unsqueeze(-1).expand(-1, -1, wk.shape[-1]))[ml]
                        vl = torch.gather(wv, 1, sel_l.unsqueeze(-1).expand(-1, -1, wv.shape[-1]))[ml]
                    else:
                        kl, vl = wk[wm], wv[wm]
                    ov = model.memory.write_sparse_overlay(kl, vl, differentiable=True)
                    ex_arg = (wk[wm], wv[wm]) if (args.exact_kv_top_k > 0 and rng.random() >= args.exact_kv_dropout) else None
                    ex_tids = wtgt[wm] if ex_arg is not None else None
                    o_q = model(
                        qx, qy, attention_mask=qam, kb_slice_start=kb_st, kb_dropout=0.10,
                        sparse_overlay=ov, exact_kv=ex_arg, exact_tids=ex_tids,
                        kb_source=("hybrid_copy" if ex_arg is not None else "both"),
                    )
                    recon_q = model.per_token_val_recon_loss(wv, wtgt, wm)
                    q_stages = o_q.get("q_read_stages") or [o_q["q_read"]]
                    info_terms = []
                    for q_st in q_stages:
                        i_st, _ = model.retrieval_infonce_loss(
                            q_st[:, :-1], qy[:, kb_st + 1 :], wk[wm], wtgt[wm],
                            q_doc_group=q_grp, doc_group=doc_grp, tau=16.0,
                        )
                        info_terms.append(i_st)
                    info_q = sum(info_terms) / float(max(len(info_terms), 1))
                    loss = o_q["loss"] + 0.03 * o_q["aux_loss"] + 0.50 * recon_q + float(args.infonce_weight) * info_q
                    last_qa = float(o_q["loss"].detach().item())
            if not bool(torch.isfinite(loss).item()):
                step_ok = False
                break
            (loss / float(g_acc)).backward()
        if step_ok:
            gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            if bool(torch.isfinite(gn).item()):
                opt.step()
            else:
                skipped += 1
                opt.zero_grad(set_to_none=True)
        else:
            skipped += 1
            gn = torch.tensor(float("nan"))
            opt.zero_grad(set_to_none=True)
        log_every = max(1, min(100, args.steps // 5))
        if (step + 1) % log_every == 0 or (step + 1) == args.steps:
            ms = ((time.perf_counter() - t0) * 1000.0) / (step + 1)
            pk_gb = (float(torch.cuda.max_memory_allocated(device)) / float(1 << 30)) if device.type == "cuda" else 0.0
            print(
                f"  [olmicro] step {step+1}/{args.steps} | lm={last_lm:.3f} qa={last_qa:.3f} "
                f"| gnorm={float(gn):.2f} skip={skipped} peak={pk_gb:.1f}G | {ms:.1f} ms/step",
                flush=True,
            )

    _sync_device(device)
    step_ms = ((time.perf_counter() - t0) * 1000.0) / max(args.steps, 1)

    # 4. Full Post-Training Evaluation
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("[olmicro] Phase 4: Evaluating LM / HotpotQA / BIRD-SQL / Agent tasks ...", flush=True)
    lm_kb = _eval_lm_olmicro(model, suite, val_corpus, device=device, batch_size=max(2, args.batch_size // 2), blank_kb=False)
    lm_0 = _eval_lm_olmicro(model, suite, val_corpus, device=device, batch_size=max(2, args.batch_size // 2), blank_kb=True)

    hp_kb = _eval_qa_olmicro(model, suite, suite.hotpot_eval, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=20, max_gen_eval=args.eval_gen_limit, blank_kb=False, ingest_docs=True, measure_recall=True)
    hp_hyb = _eval_qa_olmicro(model, suite, suite.hotpot_eval, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=20, max_gen_eval=args.eval_gen_limit, blank_kb=False, kb_source="hybrid_copy", ingest_docs=False)
    hp_knn = _eval_qa_olmicro(model, suite, suite.hotpot_eval, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=20, max_gen_eval=args.eval_gen_limit, blank_kb=False, kb_source="knn_lm_copy", ingest_docs=False)
    hp_0 = _eval_qa_olmicro(model, suite, suite.hotpot_eval, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=20, max_gen_eval=args.eval_gen_limit, blank_kb=True, ingest_docs=False)

    bd_kb = _eval_qa_olmicro(model, suite, suite.bird_eval, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=36, max_gen_eval=args.eval_gen_limit, blank_kb=False, ingest_docs=True, measure_recall=True)
    bd_hyb = _eval_qa_olmicro(model, suite, suite.bird_eval, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=36, max_gen_eval=args.eval_gen_limit, blank_kb=False, kb_source="hybrid_copy", ingest_docs=False)
    bd_knn = _eval_qa_olmicro(model, suite, suite.bird_eval, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=36, max_gen_eval=args.eval_gen_limit, blank_kb=False, kb_source="knn_lm_copy", ingest_docs=False)
    bd_0 = _eval_qa_olmicro(model, suite, suite.bird_eval, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=36, max_gen_eval=args.eval_gen_limit, blank_kb=True, ingest_docs=False)

    agent_reports: dict[str, Any] = {}
    for fam, exs_f in suite.agent_eval.items():
        if not exs_f:
            continue
        f_kb = _eval_qa_olmicro(model, suite, exs_f, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=36, max_gen_eval=args.eval_gen_limit, blank_kb=False, ingest_docs=True, measure_recall=True)
        f_hyb = _eval_qa_olmicro(model, suite, exs_f, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=36, max_gen_eval=args.eval_gen_limit, blank_kb=False, kb_source="hybrid_copy", ingest_docs=False)
        f_knn = _eval_qa_olmicro(model, suite, exs_f, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=36, max_gen_eval=args.eval_gen_limit, blank_kb=False, kb_source="knn_lm_copy", ingest_docs=False)
        f_0 = _eval_qa_olmicro(model, suite, exs_f, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=36, max_gen_eval=args.eval_gen_limit, blank_kb=True, ingest_docs=False)
        agent_reports[fam] = {"kb_on": f_kb, "hybrid_copy": f_hyb, "knn_lm_copy": f_knn, "blank_kb": f_0}

    # 5. 5-Channel Diagnostics on Unseen HotpotQA (strict eval mode)
    print("[olmicro] Phase 5: 5-Channel leave-one-out / single-channel diagnostics ...", flush=True)
    hp_docs = list({d for ex in suite.hotpot_eval for d in ex.docs})
    model.ingest_per_token_documents(suite.encode_docs(hp_docs, device=device), clear_first=True)
    model.eval()
    with torch.no_grad():
        sx, _, sam, skb = suite.encode_qa_causal_batch(suite.hotpot_eval[:8], device=device, max_prompt_len=args.max_prompt_len, max_ans_len=20)
        with _autocast_ctx(device, amp_dt):
            o_l = model(sx, attention_mask=sam, kb_slice_start=skb, blank_kb=False)
        live_norms = {k: round(float(v.item()), 4) for k, v in o_l["extras"].items() if k.endswith("_norm")}
    ch_loo: dict[str, Any] = {}
    ch_only: dict[str, Any] = {}
    for ch in ALL_KB_CHANNELS:
        ch_loo[ch] = _eval_qa_olmicro(model, suite, suite.hotpot_eval, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=20, max_gen_eval=args.ablation_gen_eval, disabled_channels=(ch,), ingest_docs=False)
        others = tuple(c for c in ALL_KB_CHANNELS if c != ch)
        ch_only[ch] = _eval_qa_olmicro(model, suite, suite.hotpot_eval, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=20, max_gen_eval=args.ablation_gen_eval, disabled_channels=others, ingest_docs=False)

    # 6. Continual Writable Meta-KB (FP32 persistent sparse delta overlay over frozen 1.51B INT4 DAG!)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("[olmicro] Phase 6: Continual writable meta-KB (FP32 sparse delta overlay over frozen INT4) ...", flush=True)
    meta_out: dict[str, Any] = {}
    if args.meta_kb_steps > 0:
        def _run_fp32_meta_domain(domain_exs: Sequence[RealQAExample], max_new_t: int) -> dict[str, Any]:
            all_docs_d = list({d for ex in domain_exs for d in ex.docs})
            model.ingest_per_token_documents(suite.encode_docs(all_docs_d, device=device), clear_first=True)
            adapt_s = domain_exs[: min(48, len(domain_exs))]
            hold_s = domain_exs[min(48, len(domain_exs)) :]
            saved_bank = model.exact_kv_bank.clone()
            ab_ts = _eval_qa_olmicro(model, suite, adapt_s, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=max_new_t, max_gen_eval=args.eval_gen_limit, ingest_docs=False)
            # Isolate lattice plasticity during meta-update so gradients drive 100% through the FP32 sparse delta!
            model.exact_kv_bank.clear()
            ab_lat = _eval_qa_olmicro(model, suite, adapt_s, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=max_new_t, max_gen_eval=args.eval_gen_limit, ingest_docs=False)
            hb_lat = _eval_qa_olmicro(model, suite, hold_s, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=max_new_t, max_gen_eval=args.eval_gen_limit, ingest_docs=False) if hold_s else {}
            saved_req = {n: p.requires_grad for n, p in model.named_parameters()}
            for p in model.parameters():
                p.requires_grad_(False)
            delta_kb = FP32SparseDeltaMetaKB(
                model.memory, lr=args.meta_kb_lr, beta=0.90, anchor_weight=args.meta_kb_anchor, grad_clip=1.0
            )
            model.eval()
            try:
                for _ in range(args.meta_kb_steps):
                    mb = [adapt_s[rng.randrange(len(adapt_s))] for _ in range(min(4, len(adapt_s)))]
                    mx, my, mam, mkb = suite.encode_qa_causal_batch(mb, device=device, max_prompt_len=args.max_prompt_len, max_ans_len=max_new_t)
                    probe_leaves: list[tuple[int, torch.Tensor, torch.Tensor]] = []
                    with torch.no_grad(), _autocast_ctx(device, amp_dt):
                        _ = model(mx, attention_mask=mam, kb_slice_start=mkb, blank_kb=False, sparse_leaves=probe_leaves)
                    act_ids = delta_kb._register_touched(probe_leaves)
                    ov_d, used_ids, d_vals = delta_kb.build_overlay(device, active_ids=act_ids, requires_grad=True)
                    with _autocast_ctx(device, amp_dt):
                        om = model(mx, my, attention_mask=mam, kb_slice_start=mkb, blank_kb=False, sparse_overlay=ov_d)
                    if om["loss"] is not None and om["loss"].requires_grad and bool(torch.isfinite(om["loss"]).item()):
                        om["loss"].backward()
                        delta_kb.apply_grads(used_ids, d_vals)
                    del om, ov_d, d_vals, probe_leaves
            finally:
                for n, p in model.named_parameters():
                    p.requires_grad_(saved_req[n])
            eval_ov, _, _ = delta_kb.build_overlay(device, requires_grad=False)
            aa_fp32 = _eval_qa_olmicro(model, suite, adapt_s, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=max_new_t, max_gen_eval=args.eval_gen_limit, sparse_overlay=eval_ov, ingest_docs=False)
            ha_fp32 = _eval_qa_olmicro(model, suite, hold_s, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=max_new_t, max_gen_eval=args.eval_gen_limit, sparse_overlay=eval_ov, ingest_docs=False) if hold_s else {}
            model.exact_kv_bank = saved_bank.clone()
            aa_ts_fp32 = _eval_qa_olmicro(model, suite, adapt_s, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=max_new_t, max_gen_eval=args.eval_gen_limit, sparse_overlay=eval_ov, ingest_docs=False)
            # Also test consolidating converged FP32 deltas into the base INT4 table!
            model.exact_kv_bank.clear()
            consolidated = delta_kb.consolidate_into_memory()
            aa_int4 = _eval_qa_olmicro(model, suite, adapt_s, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=max_new_t, max_gen_eval=args.eval_gen_limit, ingest_docs=False)
            model.exact_kv_bank = saved_bank.clone()
            return {
                "meta_steps": args.meta_kb_steps,
                "meta_lr": args.meta_kb_lr,
                "meta_anchor": args.meta_kb_anchor,
                "touched_nodes": delta_kb.touched_node_count,
                "consolidated_nodes": consolidated,
                "lattice_adapt_before": ab_lat,
                "fp32_delta_adapt_after": aa_fp32,
                "int4_consolidated_adapt_after": aa_int4,
                "lattice_hold_before": hb_lat,
                "fp32_delta_hold_after": ha_fp32,
                "twospeed_adapt_before": ab_ts,
                "twospeed_fp32_adapt_after": aa_ts_fp32,
            }

        meta_out = {
            "hotpotqa": _run_fp32_meta_domain(suite.hotpot_eval, 20),
            "bird_sql": _run_fp32_meta_domain(suite.bird_eval, 36),
        }

    # 7. Matched Iso-Step Dense Olmicro Control (blank_kb=True, same steps & upper unfreeze!)
    dense_ctrl: dict[str, Any] = {}
    if args.train_dense_control:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[olmicro] Phase 7: Training matched iso-step Dense Olmicro control ({args.steps} steps, blank_kb=True) ...", flush=True)
        d_cfg = LatticeConfig(key_dim=64, value_dim=64, dyadic_depths=(2, 3), router_hidden_dim=64, scratchpad_dim=64, dtype="float32", seed=args.seed)
        d_model = OlmicroLatticeModel(
            model_id=args.model_id,
            lattice_config=d_cfg,
            query_layer=args.query_layer,
            num_queries=1,
            num_kv_prefix_tokens=0,
            channel_context_dim=64,
            hyper_lora_rank=4,
            channel_dropout_prob=0.0,
            num_read_stages=1,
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
        has_bb_trainable = any(n.startswith("lm.") and p.requires_grad for n, p in d_model.named_parameters())
        for step in range(args.steps if has_bb_trainable else 0):
            prog = float(step) / max(1.0, float(args.steps))
            warm = min(1.0, float(step + 1) / max(1.0, 0.08 * args.steps))
            lr_s = warm * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for g in d_opt.param_groups:
                g["lr"] = float(g.get("base_lr", args.lr)) * lr_s
            d_opt.zero_grad(set_to_none=True)
            g_acc = max(1, int(args.grad_accum))
            for _ in range(g_acc):
                with _autocast_ctx(device, amp_dt):
                    if step % 3 == 0 and not args.qa_only_steps:
                        mc = suite.sample_lm_multichunk("train", max(1, args.batch_size // 2), 2, d_rng, device=device)
                        curr_c = mc[:, 1, :]
                        d_loss = d_model(curr_c, curr_c, blank_kb=True)["loss"]
                    else:
                        sub = [suite.qa_train[d_rng.randrange(len(suite.qa_train))] for _ in range(min(args.qa_batch_size, len(suite.qa_train)))]
                        qx, qy, qam, kb_st = suite.encode_qa_causal_batch(sub, device=device, max_prompt_len=args.max_prompt_len, max_ans_len=36)
                        d_loss = d_model(qx, qy, attention_mask=qam, kb_slice_start=kb_st, blank_kb=True)["loss"]
                if d_loss is not None and d_loss.requires_grad and bool(torch.isfinite(d_loss).item()):
                    (d_loss / float(g_acc)).backward()
            gn = torch.nn.utils.clip_grad_norm_(d_params, 1.0)
            if bool(torch.isfinite(gn).item()):
                d_opt.step()
        dense_ctrl = {
            "lm": _eval_lm_olmicro(d_model, suite, val_corpus, device=device, batch_size=max(2, args.batch_size // 2), blank_kb=True),
            "hotpotqa": _eval_qa_olmicro(d_model, suite, suite.hotpot_eval, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=20, max_gen_eval=args.eval_gen_limit, blank_kb=True, ingest_docs=False),
            "bird_sql": _eval_qa_olmicro(d_model, suite, suite.bird_eval, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=36, max_gen_eval=args.eval_gen_limit, blank_kb=True, ingest_docs=False),
        }
        for fam, exs_f in suite.agent_eval.items():
            if exs_f:
                dense_ctrl[fam] = _eval_qa_olmicro(d_model, suite, exs_f, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=36, max_gen_eval=args.eval_gen_limit, blank_kb=True, ingest_docs=False)
        del d_model, d_opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report = {
        "meta": {
            "model_id": args.model_id,
            "active_params": model.active_param_count(),
            "stored_memory_params": model.stored_memory_param_count(),
            "mem_depths": list(depths),
            "key_dim": args.key_dim,
            "value_dim": args.value_dim,
            "mem_dtype": mem_dtype,
            "exact_kv_top_k": args.exact_kv_top_k,
            "exact_kv_dropout": args.exact_kv_dropout,
            "kv_salience_top_k": args.kv_salience_top_k,
            "exact_salience_top_k": args.exact_salience_top_k,
            "num_queries": args.num_queries,
            "scratchpad_dim": lat_cfg.resolved_scratchpad_dim,
            "walker_ffn_mult": args.walker_ffn_mult,
            "num_kv_prefix_tokens": args.num_kv_prefix_tokens,
            "channel_context_dim": args.channel_context_dim,
            "hyper_lora_mode": args.hyper_lora_mode,
            "channel_dropout": args.channel_dropout,
            "channel_norm_mode": args.channel_norm_mode,
            "full_attn_upper_layers": list(model.full_attn_upper_layers),
            "read_stages": model.num_read_stages,
            "unfreeze_mode": args.unfreeze_mode,
            "steps": args.steps,
            "grad_accum": max(1, int(args.grad_accum)),
            "step_ms": round(step_ms, 2),
            "peak_cuda_gb": round(float(torch.cuda.max_memory_allocated(device)) / float(1 << 30), 2) if device.type == "cuda" else 0.0,
            "parity_step0_max_diff": parity_diff,
        },
        "vanilla_baseline": {"lm": base_lm, "hotpotqa": base_hp, "bird_sql": base_bd},
        "general_lm": {"kb_on": lm_kb, "blank_kb": lm_0},
        "hotpotqa_unseen": {"kb_on": hp_kb, "hybrid_copy": hp_hyb, "knn_lm_copy": hp_knn, "blank_kb": hp_0},
        "bird_sql_unseen_dbs": {"kb_on": bd_kb, "hybrid_copy": bd_hyb, "knn_lm_copy": bd_knn, "blank_kb": bd_0},
        "agent_tasks_unseen": agent_reports,
        "hybrid_copy_gate": {
            "feat_w": [round(float(x), 4) for x in model.hybrid_copy_gate.feat_w.detach().cpu().tolist()],
            "bias": round(float(model.hybrid_copy_gate.bias.detach().item()), 4),
            "temperature": round(float(model.hybrid_copy_gate.temperature.detach().item()), 3),
        },
        "channel_diag_hotpotqa": {"live_norms": live_norms, "leave_one_out": ch_loo, "single_channel_only": ch_only},
        "continual_meta_kb": meta_out,
        "iso_step_dense_control": dense_ctrl,
    }
    print(
        f"[olmicro] DONE! LM kb={lm_kb} vs blank={lm_0}\n"
        f"  Hotpot kb={hp_kb['f1']:.3f} em={hp_kb['em']:.3f} nll={hp_kb['ans_nll']:.3f} ({hp_kb['tok_per_s']}t/s) vs blank={hp_0['f1']:.3f} nll={hp_0['ans_nll']:.3f}\n"
        f"  BIRD   kb={bd_kb['f1']:.3f} sql_f1={bd_kb.get('sql_tok_f1',0):.3f} nll={bd_kb['ans_nll']:.3f} vs blank={bd_0['f1']:.3f} nll={bd_0['ans_nll']:.3f}\n"
        f"  NORMS  {live_norms}",
        flush=True,
    )
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[olmicro] Wrote JSON report to {p}", flush=True)
    model.memory.close_mmap()
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="allenai/olmicro-275m-base + Giant Writable Two-Speed Lattice KB")
    ap.add_argument("--model-id", default=OLMICRO_MODEL_ID)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cuda-memory-gb", type=float, default=None)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--qa-batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--max-prompt-len", type=int, default=128)
    ap.add_argument("--max-lm-tokens", type=int, default=300_000)
    ap.add_argument("--corpus-chunks", type=int, default=256)
    ap.add_argument("--n-hotpot-train", type=int, default=1000)
    ap.add_argument("--n-hotpot-eval", type=int, default=80)
    ap.add_argument("--agent-train-per-family", type=int, default=500)
    ap.add_argument("--agent-eval-per-family", type=int, default=60)
    ap.add_argument("--agent-families", default="sqlgym,agent_tool,swe_polybench")
    ap.add_argument("--qa-only-steps", action="store_true")
    ap.add_argument("--train-dense-control", action="store_true")
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--backbone-lr-scale", type=float, default=0.08)
    ap.add_argument("--init-gate", type=float, default=0.0)
    ap.add_argument("--unfreeze-mode", choices=("none", "upper", "all"), default="upper")
    ap.add_argument("--query-layer", type=int, default=4)
    ap.add_argument("--infonce-weight", type=float, default=0.5)
    ap.add_argument("--mem-depths", default="2,3,4,5,6,7,8")
    ap.add_argument("--key-dim", type=int, default=512)
    ap.add_argument("--value-dim", type=int, default=2048)
    ap.add_argument("--mem-dtype", default="int4")
    ap.add_argument("--num-paths", type=int, default=8)
    ap.add_argument("--scratchpad-dim", type=int, default=256)
    ap.add_argument("--walker-ffn-mult", type=float, default=1.0)
    ap.add_argument("--num-queries", type=int, default=4)
    ap.add_argument("--num-kv-prefix-tokens", type=int, default=8)
    ap.add_argument("--channel-context-dim", type=int, default=512)
    ap.add_argument("--hyper-lora-mode", choices=("direct", "shared_basis"), default="direct")
    ap.add_argument("--hyper-lora-rank", type=int, default=16)
    ap.add_argument("--channel-dropout", type=float, default=0.20)
    ap.add_argument("--channel-norm-mode", choices=("none", "inv_sqrt_active"), default="inv_sqrt_active")
    ap.add_argument("--read-stages", type=int, default=2, choices=(1, 2))
    ap.add_argument("--kv-salience-top-k", type=int, default=48)
    ap.add_argument("--exact-salience-top-k", type=int, default=0, help="0 = write ALL valid tokens into ExactKVBank (zero dropped columns/entities!)")
    ap.add_argument("--exact-kv-top-k", type=int, default=32)
    ap.add_argument("--exact-kv-dropout", type=float, default=0.30)
    ap.add_argument("--doc-boost", type=float, default=0.30, help="2-level coarse-to-fine document centroid boost weight in ExactKVBank")
    ap.add_argument("--hindsight-chunks", type=int, default=4)
    ap.add_argument("--meta-kb-steps", type=int, default=40)
    ap.add_argument("--meta-kb-lr", type=float, default=0.05)
    ap.add_argument("--meta-kb-anchor", type=float, default=0.02)
    ap.add_argument("--eval-gen-limit", type=int, default=32)
    ap.add_argument("--ablation-gen-eval", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default=None)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    run_olmicro_eval(build_arg_parser().parse_args(argv))


if __name__ == "__main__":
    main()
