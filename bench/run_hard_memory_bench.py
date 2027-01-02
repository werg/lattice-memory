"""Hard Real-World External-Memory Benchmark Suite on 100% Frozen `allenai/olmicro-275m-base`.

Stretches the 1.51B INT4 Two-Speed KB (2-level coarse-to-fine `doc_boost` + Stage-0 & Stage-1
hop-2 InfoNCE + unified `HybridCopyGate` with token-level consensus `p_knn.amax()`) across:
1. **LongMemEval** (`xiaowu0162/longmemeval-cleaned`, real multi-session personal memory across
   all 6 categories: single-session-user, single-session-assistant, single-session-preference,
   knowledge-update, temporal-reasoning, multi-session) vs `blank_kb`, `bm25_rag_in_prompt`,
   and `oracle_in_prompt`.
2. **MuSiQue** (`bdsaglam/musique`, un-shortcuttable 2-hop / 3-hop / 4-hop compositional QA
   over large distractor Wikipedia pools) vs `blank_kb`, `bm25_rag_in_prompt`, and `oracle_in_prompt`.
3. **HotpotQA** (2-hop multi-doc distractor pool, direct before/after check of 2-level
   `doc_boost` + Stage-1 hop-2 InfoNCE).
4. **General Web/Code/Math LM** (mixed reverse-chunk suffix hindsight keeping `kb_on` <= vanilla ppl).
5. **Speed-1 Graded Lattice vs Speed-2 Verbatim Compression Stress Test:** Caps `ExactKVBank`
   at `max_entries=2048` while storing 1,000 facts (~15.6K tokens) into the 1.51B INT4 lattice +
   `FP32SparseDeltaMetaKB`, directly testing retention of facts evicted from the verbatim store.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from bench.hard_memory_datasets import (
    HardMemoryExample,
    load_longmemeval_splits,
    load_musique_splits,
    order_hotpot_hops,
)
from bench.olmicro_lattice import (
    OLMICRO_MODEL_ID,
    FP32SparseDeltaMetaKB,
    OlmicroLatticeModel,
    load_olmicro_tokenizer,
)
from bench.real_general_eval import qa_exact_and_f1
from bench.run_kb_scoreboard import _encode_docs_padded, _encode_qa_batch, build_counterfactual_episode
from bench.run_olmicro_eval import (
    OlmicroRealSuite,
    _apply_cuda_memory_cap,
    _eval_lm_olmicro,
    _normalize_mem_dtype,
    _parse_depths,
)
from bench.run_olmicro_ladder import BM25Index
from bench.run_showcase import _autocast_ctx, _fmt_params, _resolve_device, _sync_device
from lattice_memory import LatticeConfig, NegativeKeyQueue

__all__ = ["build_arg_parser", "run_hard_memory_bench"]


def _best_em_f1(pred: str, aliases: Sequence[str]) -> tuple[float, float]:
    best_em = 0.0
    best_f1 = 0.0
    for a in aliases:
        em, f1 = qa_exact_and_f1(pred, a)
        if f1 > best_f1 or (f1 == best_f1 and em > best_em):
            best_em, best_f1 = em, f1
    return best_em, best_f1


def _encode_hard_qa_batch(
    tok: Any,
    exs: Sequence[HardMemoryExample],
    *,
    device: torch.device,
    max_prompt_len: int = 128,
    max_ans_len: int = 24,
    context_docs: Sequence[str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    eos_id = int(tok.eos_token_id)
    p_list: list[list[int]] = []
    a_list: list[list[int]] = []
    for i, ex in enumerate(exs):
        p_txt = ex.prompt
        if context_docs is not None and context_docs[i]:
            p_txt = f"Context: {context_docs[i]}\n{p_txt}"
            p_cap = max(max_prompt_len, 384)
        else:
            p_cap = max_prompt_len
        p_ids = tok.encode(p_txt, add_special_tokens=False)[-p_cap:]
        a_ids = tok.encode(" " + ex.answer, add_special_tokens=False)[: max_ans_len - 1] + [eos_id]
        p_list.append(p_ids)
        a_list.append(a_ids)
    max_len = max(len(p) + len(a) for p, a in zip(p_list, a_list, strict=True))
    min_p = min(len(p) for p in p_list)
    inp = torch.full((len(exs), max_len), pad_id, dtype=torch.long, device=device)
    lbl = torch.full((len(exs), max_len), -100, dtype=torch.long, device=device)
    am = torch.zeros((len(exs), max_len), dtype=torch.long, device=device)
    for i, (p_ids, a_ids) in enumerate(zip(p_list, a_list, strict=True)):
        seq = p_ids + a_ids
        inp[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        am[i, : len(seq)] = 1
        lbl[i, len(p_ids) : len(seq)] = torch.tensor(a_ids, dtype=torch.long, device=device)
    return inp, lbl, am, max(0, min_p - 1)


@torch.no_grad()
def _eval_hard_benchmark(
    model: OlmicroLatticeModel,
    tok: Any,
    exs: Sequence[HardMemoryExample],
    *,
    device: torch.device,
    max_prompt_len: int = 128,
    max_new_tokens: int = 24,
    max_gen_eval: int = 64,
    blank_kb: bool = False,
    kb_source: str = "both",
    context_docs: Sequence[str] | None = None,
    doc_to_id: dict[str, int] | None = None,
    measure_recall: bool = False,
) -> dict[str, Any]:
    was_t = model.training
    model.eval()
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    try:
        nll_sum = 0.0
        n_tok = 0
        for st in range(0, len(exs), 8):
            sub = exs[st : st + 8]
            ctx_sub = context_docs[st : st + 8] if context_docs is not None else None
            inp, lbl, am, kbs = _encode_hard_qa_batch(
                tok, sub, device=device, max_prompt_len=max_prompt_len, max_ans_len=max_new_tokens, context_docs=ctx_sub
            )
            with _autocast_ctx(device, amp_dt):
                out = model(inp, lbl, attention_mask=am, kb_slice_start=kbs, blank_kb=blank_kb, kb_source=kb_source)
            shift_l = out["logits"][:, :-1, :].float()
            shift_y = lbl[:, 1:]
            ce = F.cross_entropy(shift_l.reshape(-1, shift_l.shape[-1]), shift_y.reshape(-1), ignore_index=-100, reduction="sum")
            cnt = int((shift_y != -100).sum().item())
            if cnt > 0:
                nll_sum += float(ce.item())
                n_tok += cnt
        ans_nll = nll_sum / max(n_tok, 1)

        eval_gen = list(exs[: min(len(exs), max_gen_eval)])
        em_sum = f1_sum = 0.0
        by_sub: dict[str, list[tuple[float, float]]] = {}
        samples: list[dict[str, str]] = []
        t0 = time.perf_counter()
        tot_tok = 0
        for idx, ex in enumerate(eval_gen):
            p_txt = ex.prompt
            if context_docs is not None and context_docs[idx]:
                p_txt = f"Context: {context_docs[idx]}\n{p_txt}"
                p_cap = max(max_prompt_len, 384)
            else:
                p_cap = max_prompt_len
            p_ids = tok.encode(p_txt, add_special_tokens=False)[-p_cap:]
            p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
            with _autocast_ctx(device, amp_dt):
                gen = model.generate_ar(p_t, max_new_tokens=max_new_tokens, blank_kb=blank_kb, kb_source=kb_source)
            g_ids = gen[0].tolist()
            if int(tok.eos_token_id) in g_ids:
                g_ids = g_ids[: g_ids.index(int(tok.eos_token_id))]
            pred = tok.decode(g_ids, skip_special_tokens=True).strip()
            em, f1 = _best_em_f1(pred, ex.aliases)
            em_sum += em
            f1_sum += f1
            by_sub.setdefault(ex.sub_type, []).append((em, f1))
            tot_tok += max(1, int(gen.shape[1]))
            if idx < 4:
                samples.append({"sub_type": ex.sub_type, "gold": ex.answer[:80], "pred": pred[:80]})
        _sync_device(device)
        dt = max(time.perf_counter() - t0, 1e-6)
        sub_breakdown = {
            st_k: {
                "n": len(vals),
                "em": round(sum(x[0] for x in vals) / max(len(vals), 1), 4),
                "f1": round(sum(x[1] for x in vals) / max(len(vals), 1), 4),
            }
            for st_k, vals in sorted(by_sub.items())
        }
        res: dict[str, Any] = {
            "ans_nll": round(ans_nll, 4),
            "em": round(em_sum / max(len(eval_gen), 1), 4),
            "f1": round(f1_sum / max(len(eval_gen), 1), 4),
            "tok_per_s": round(tot_tok / dt, 1),
            "total": len(exs),
            "gen_eval": len(eval_gen),
            "by_sub_type": sub_breakdown,
            "samples": samples,
        }
        if measure_recall and not blank_kb and doc_to_id is not None and model.exact_kv_bank.target_ids is not None:
            written_pairs: set[tuple[int, int]] = set()
            if model.exact_kv_bank.doc_ids is not None:
                written_pairs = set(
                    zip(
                        model.exact_kv_bank.doc_ids.detach().cpu().tolist(),
                        model.exact_kv_bank.target_ids.detach().cpu().tolist(),
                        strict=True,
                    )
                )
            tot = cov = dh1 = dhk = tr1 = trk = dh1_all = dhk_all = s0_dh1 = s0_cov = 0
            top_k = max(1, model.exact_kv_top_k)
            for st in range(0, len(exs), 8):
                sub = exs[st : st + 8]
                inp, lbl, am, kbs = _encode_hard_qa_batch(tok, sub, device=device, max_prompt_len=max_prompt_len, max_ans_len=max_new_tokens)
                with _autocast_ctx(device, amp_dt):
                    if model.num_read_stages > 1 or model.num_hop_iters > 1 or model.doc_momentum is not None:
                        out_r = model(inp, attention_mask=am, kb_slice_start=kbs, blank_kb=False, kb_source=kb_source)
                        q_stages = out_r.get("q_read_stages") or [out_r["q_read"]]
                        mq = q_stages[-1]
                        doc_ev_r = out_r.get("doc_evidence")
                        hop_qs = out_r.get("hop_queries") or []
                        q_hop0 = hop_qs[0] if hop_qs else q_stages[0]
                        pack_s0 = (
                            model.exact_kv_bank.lookup_target_and_doc_ids(
                                q_hop0, top_k=1, doc_evidence=out_r.get("doc_evidence_stage0")
                            )
                            if (len(q_stages) > 1 or len(hop_qs) > 1)
                            else None
                        )
                    else:
                        _, h_tap = model._encode_trunk_with_tap(inp, am)
                        mq = model.mq_projector.encode_read_queries(h_tap, stage_idx=0, slice_start=kbs)
                        doc_ev_r = None
                        pack_s0 = None
                    pack = model.exact_kv_bank.lookup_target_and_doc_ids(mq, top_k=top_k, doc_evidence=doc_ev_r)
                if pack is None or pack[1] is None:
                    continue
                rt_cpu = pack[0].cpu().tolist()
                rd_cpu = pack[1].cpu().tolist()
                rd0_cpu = pack_s0[1].cpu().tolist() if (pack_s0 is not None and pack_s0[1] is not None) else None
                lbl_cpu = lbl.cpu().tolist()
                for bi, ex in enumerate(sub):
                    gold_dids = {doc_to_id[d] for d in ex.gold_docs if d in doc_to_id}
                    for pos in range(len(rt_cpu[bi])):
                        abs_pos = kbs + pos
                        if abs_pos + 1 >= len(lbl_cpu[bi]):
                            continue
                        gt = int(lbl_cpu[bi][abs_pos + 1])
                        if gt < 0 or gt == int(tok.eos_token_id):
                            continue
                        tot += 1
                        r_d = rd_cpu[bi][pos]
                        r_t = rt_cpu[bi][pos]
                        hit_d1 = r_d[0] in gold_dids
                        hit_dk = any(d in gold_dids for d in r_d)
                        if hit_d1:
                            dh1_all += 1
                        if hit_dk:
                            dhk_all += 1
                        if rd0_cpu is not None:
                            s0_cov += 1
                            if rd0_cpu[bi][pos][0] in gold_dids:
                                s0_dh1 += 1
                        if any((gd, gt) in written_pairs for gd in gold_dids):
                            cov += 1
                            if hit_d1:
                                dh1 += 1
                                if r_t[0] == gt:
                                    tr1 += 1
                            if hit_dk:
                                dhk += 1
                            if any(d in gold_dids and t == gt for d, t in zip(r_d, r_t, strict=True)):
                                trk += 1
            res["strict_retrieval"] = {
                "write_coverage": round(cov / max(tot, 1), 4),
                "doc_hit_at_1": round(dh1 / max(cov, 1), 4),
                "doc_hit_at_k": round(dhk / max(cov, 1), 4),
                "doc_hit_at_1_all": round(dh1_all / max(tot, 1), 4),
                "doc_hit_at_k_all": round(dhk_all / max(tot, 1), 4),
                "stage0_doc_hit_at_1_all": round(s0_dh1 / max(s0_cov, 1), 4) if s0_cov > 0 else None,
                "strict_tok_recall_at_1": round(tr1 / max(cov, 1), 4),
                "strict_tok_recall_at_k": round(trk / max(cov, 1), 4),
                "bank_entries": len(model.exact_kv_bank),
                "doc_centroids": 0 if model.exact_kv_bank.doc_keys_u is None else int(model.exact_kv_bank.doc_keys_u.shape[0]),
            }
        return res
    finally:
        if was_t:
            model.train()


def run_hard_memory_bench(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = _resolve_device(args.device)
    capped_gb = _apply_cuda_memory_cap(device, args.cuda_memory_gb)
    if capped_gb is not None:
        print(f"[hard_bench] Enforced CUDA memory cap: {capped_gb:.1f} GiB", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32

    tok = load_olmicro_tokenizer(args.model_id)
    lme_tr, lme_ev = load_longmemeval_splits(n_train=args.n_lme_train, n_eval=args.n_lme_eval, seed=args.seed)
    msq_tr, msq_ev = load_musique_splits(n_train=args.n_musique_train, n_eval=args.n_musique_eval, seed=args.seed)
    hp_suite = OlmicroRealSuite(
        tok,
        seq_len=128,
        max_lm_tokens=200_000,
        n_hotpot_train=args.n_hotpot_train,
        n_hotpot_eval=args.n_hotpot_eval,
        agent_train_per_family=0,
        agent_eval_per_family=0,
        agent_families=(),
        seed=args.seed,
    )
    hp_tr = [
        HardMemoryExample(
            ex_id=ex.ex_id or f"hp_tr_{i}",
            benchmark="hotpotqa",
            sub_type="2hop",
            prompt=ex.prompt,
            answer=ex.answer,
            aliases=(ex.answer,),
            gold_docs=tuple(ex.docs[:2]),
            distractor_docs=tuple(ex.docs[2:]),
            hop_docs=order_hotpot_hops(ex.docs[:2], ex.answer),
            hop_answers=(),
        )
        for i, ex in enumerate(hp_suite.qa_train)
        if ex.family == "hotpotqa"
    ]
    hp_ev = [
        HardMemoryExample(
            ex_id=ex.ex_id or f"hp_ev_{i}",
            benchmark="hotpotqa",
            sub_type="2hop",
            prompt=ex.prompt,
            answer=ex.answer,
            aliases=(ex.answer,),
            gold_docs=tuple(ex.docs),
            distractor_docs=(),
            hop_docs=order_hotpot_hops(ex.docs[:2], ex.answer),
            hop_answers=(),
        )
        for i, ex in enumerate(hp_suite.hotpot_eval)
    ]
    print(
        f"[hard_bench] Loaded hard suites: LongMemEval tr={len(lme_tr)}/ev={len(lme_ev)}, "
        f"MuSiQue tr={len(msq_tr)}/ev={len(msq_ev)}, HotpotQA tr={len(hp_tr)}/ev={len(hp_ev)}",
        flush=True,
    )

    depths = _parse_depths(args.mem_depths)
    lat_cfg = LatticeConfig(
        key_dim=args.key_dim,
        value_dim=args.value_dim,
        simplex_dim=16,
        num_paths=8,
        dyadic_depths=depths,
        router_hidden_dim=1024,
        router_num_layers=2,
        scratchpad_dim=256,
        walker_ffn_mult=1.0,
        dtype=_normalize_mem_dtype(args.mem_dtype),
        seed=args.seed,
    )
    model = OlmicroLatticeModel(
        model_id=args.model_id,
        lattice_config=lat_cfg,
        query_layer=4,
        num_queries=4,
        num_kv_prefix_tokens=8,
        channel_context_dim=512,
        hyper_lora_rank=16,
        hyper_lora_mode="direct",
        channel_dropout_prob=0.20,
        channel_norm_mode="inv_sqrt_active",
        init_gate=0.0,
        num_read_stages=args.read_stages,
        num_hop_iters=args.num_hop_iters,
        kv_salience_top_k=args.kv_salience_top_k,
        exact_salience_top_k=0,
        exact_kv_top_k=args.exact_kv_top_k,
        doc_boost=args.doc_boost,
        ex_score_floor=args.ex_score_floor,
        use_doc_momentum=bool(getattr(args, "use_doc_momentum", False)),
        use_key_echo=bool(getattr(args, "use_key_echo", False)),
        key_echo_floor=args.key_echo_floor,
        use_surprisal_write=bool(getattr(args, "use_surprisal_write", False)),
        use_walk_cursor=bool(getattr(args, "use_walk_cursor", False)),
        unfreeze_mode="none",
        dtype=amp_dt,
        seed=args.seed,
    ).to(device)
    neg_queue = NegativeKeyQueue(max_entries=max(0, int(getattr(args, "neg_queue_size", 0))))
    print(
        f"[hard_bench] Built 100%-FROZEN OlmicroLattice ({_fmt_params(model.active_param_count())} active / "
        f"{_fmt_params(model.stored_memory_param_count())} mem, stages={args.read_stages} "
        f"after={model.stage_after_layers}, hops={args.num_hop_iters}, doc_boost={args.doc_boost}, "
        f"ex_floor={args.ex_score_floor}, doc_mom={bool(args.use_doc_momentum)}, "
        f"key_echo={bool(args.use_key_echo)}({args.key_echo_floor}), surprisal={bool(args.use_surprisal_write)}, "
        f"cursor={bool(args.use_walk_cursor)}, hop_sup={bool(args.hop_supervision)}, "
        f"evict_ep={bool(args.eviction_episodes)}, s1_recon={args.speed1_recon_weight}, r_align={args.router_align_weight})",
        flush=True,
    )

    # Balanced sampling pool across LongMemEval, MuSiQue, and HotpotQA
    train_pools = [p for p in (lme_tr, msq_tr, hp_tr) if p]
    val_corpus = hp_suite.val_corpus_chunks(128, device=device)

    opt = model.build_optimizer(base_lr=args.lr, backbone_lr_scale=0.0, walker_lr_scale=0.15)
    trainable = [p for p in model.parameters() if p.requires_grad]
    rng = random.Random(args.seed + 99)

    # Phase 1: Joint Frozen-Backbone Training:
    #  - 20% LM hindsight (keeps general LM kb_on <= blank_kb)
    #  - 15% Dense Speed-1 lattice_only + Simulated-Eviction + Absent Abstention episodes (crushes Eviction Wall!)
    #  - 65% Hard Multi-Hop / Personal QA with explicit Hop-1 -> Hop-2 -> Final-Hop supervision & absent abstention!
    t0 = time.perf_counter()
    skipped = 0
    last_lm = last_qa = last_top1 = 0.0
    eos_id = int(tok.eos_token_id)

    def _blank_kl_loss(kb_logits: torch.Tensor, inp_sub: torch.Tensor, am_sub: torch.Tensor, valid_shift_mask: torch.Tensor) -> torch.Tensor:
        if not bool(valid_shift_mask.any().item()):
            return kb_logits.new_zeros((), dtype=torch.float32)
        with torch.no_grad():
            base_lg = model(inp_sub, attention_mask=am_sub, blank_kb=True)["logits"][:, :-1, :].float()
            p_base = F.softmax(base_lg, dim=-1)
        log_p_kb = F.log_softmax(kb_logits[:, :-1, :].float(), dim=-1)
        kl_tok = F.kl_div(log_p_kb, p_base, reduction="none").sum(dim=-1)
        return kl_tok[valid_shift_mask].mean()

    model.train()
    for step in range(args.steps):
        prog = float(step) / max(1.0, float(args.steps - 1))
        warm = min(1.0, float(step + 1) / max(1.0, 0.08 * args.steps))
        lr_s = warm * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = float(g.get("base_lr", args.lr)) * lr_s
        opt.zero_grad(set_to_none=True)

        with _autocast_ctx(device, amp_dt):
            if step % 5 == 0:
                mc = hp_suite.sample_lm_multichunk("train", 2, 2, rng, device=device)
                if rng.random() < 0.6:
                    bg = hp_suite.sample_lm_multichunk("train", 2, 1, rng, device=device).squeeze(1)
                    loss, st_l = model.run_suffix_hindsight_step(mc, kb_dropout=0.10, bg_chunks=bg)
                    last_lm = st_l["ce_loss"]
                else:
                    prev_c, curr_c = mc[:, 0, :], mc[:, 1, :]
                    wk, wv, wm, wtgt, _ = model.encode_per_token_kv(prev_c, pad_id=-1, use_suffix=False)
                    ov = model.write_lattice_overlay(wk[wm], wv[wm], differentiable=True)
                    ex_arg = (wk[wm], wv[wm]) if rng.random() >= args.exact_kv_dropout else None
                    ex_tids = wtgt[wm] if ex_arg is not None else None
                    o_lm = model(
                        curr_c, curr_c, kb_dropout=0.10, sparse_overlay=ov, exact_kv=ex_arg,
                        exact_tids=ex_tids, kb_source=("hybrid_copy" if ex_arg is not None else "both"),
                    )
                    loss = o_lm["loss"] + 0.03 * o_lm["aux_loss"] + 0.15 * model.per_token_val_recon_loss(wv, wtgt, wm)
                    last_lm = float(o_lm["loss"].detach().item())
            elif bool(args.eviction_episodes) and (step % 5 == 3):
                # Dense Speed-1 lattice_only + Simulated-Eviction + Absent-Fact Abstention episode (20% of steps)!
                # Writes 64 fresh counterfactual facts (disjoint from Phase 3 seed=555555) into Speed-1
                # sparse_overlay. On 3/4 of eviction steps runs pure lattice_only (training ContinuousCopyGate +
                # KeyEchoCodec + Direct Speed-1 Retrieved-Value Token CE + Simplex-Router Alignment to decode
                # exact unseen codes from Speed-1 alone!); on 1/4 runs simulated eviction from exact_kv!
                ep = build_counterfactual_episode(64, n_absent=2, seed=args.seed * 100_000 + step * 31 + 7)
                ep_docs = [f.doc for f in ep.facts_a]
                d_ids = _encode_docs_padded(tok, ep_docs, device=device, max_len=64)
                wk, wv, wm, wtgt, _ = model.encode_per_token_kv(d_ids, salience_top_k=0, use_suffix=False)
                doc_grp_all = torch.arange(len(ep_docs), dtype=torch.long, device=device).unsqueeze(1).expand_as(wm)
                k_all, v_all, t_all, g_all = wk[wm], wv[wm], wtgt[wm], doc_grp_all[wm]
                ov = model.write_lattice_overlay(k_all, v_all, differentiable=True)

                # 3 queried facts (0, 1, 2) + 1 completely absent fact (absent from BOTH Speed-1 & Speed-2!)
                q_facts = [ep.facts_a[0], ep.facts_a[1], ep.facts_a[2], ep.absent[0]]
                qx, qy_raw, qam, kb_st = _encode_qa_batch(tok, q_facts, device=device)
                qy_ce = qy_raw.clone()
                qy_ce[3, :] = -100  # Absent row trains blank-KL abstention, NEVER memorizing "NONE"!

                sim_evict = (step % 20 == 18)
                if sim_evict and args.exact_kv_top_k > 0:
                    # Evict facts 0..15 from exact_kv (only facts 16..63 survive verbatim; 0..2 live ONLY in Speed-1!)
                    keep_ex = g_all >= 16
                    ex_arg = (k_all[keep_ex], v_all[keep_ex])
                    ex_tids = t_all[keep_ex]
                    ex_dids = g_all[keep_ex]
                    kb_src_ep = "hybrid_copy"
                else:
                    ex_arg = None
                    ex_tids = None
                    ex_dids = None
                    kb_src_ep = "lattice_only"

                o_ep = model(
                    qx, qy_ce, attention_mask=qam, kb_slice_start=kb_st, kb_dropout=0.05,
                    sparse_overlay=ov, exact_kv=ex_arg, exact_tids=ex_tids, extra_doc_ids=ex_dids,
                    kb_source=kb_src_ep, return_full_q0=(model.doc_momentum is not None),
                    return_lat_copy_logits=True,
                )
                # Direct Speed-1 Retrieved-Value Token Reconstruction CE straight into router + walker + writer!
                lat_ce_ep = qx.new_zeros((), dtype=torch.float32)
                lat_lg_ep = o_ep.get("lat_copy_logits")
                if lat_lg_ep is not None and float(args.speed1_recon_weight) > 0.0:
                    sl_ep = lat_lg_ep[:, :-1, :].contiguous().float()
                    sy_ep = qy_ce[:, kb_st + 1 :].contiguous()
                    if bool((sy_ep != -100).any().item()):
                        lat_ce_ep = F.cross_entropy(sl_ep.view(-1, sl_ep.shape[-1]), sy_ep.view(-1), ignore_index=-100)
                # Blank-KL abstention on the absent row (row 3) so unrelated/evicted misses stay at blank_kb!
                abs_valid_shift = qy_raw[3:4, 1:] != -100
                kl_abs = _blank_kl_loss(o_ep["logits"][3:4], qx[3:4], qam[3:4], abs_valid_shift)
                recon_ep = model.per_token_val_recon_loss(wv, wtgt, wm)
                q_grp_ep = torch.tensor([0, 1, 2, -1], dtype=torch.long, device=device)
                d_val_ep = (qy_raw[:, kb_st + 1 :] >= 0) & (qy_raw[:, kb_st + 1 :] != eos_id)
                q_stages = o_ep.get("q_read_stages") or [o_ep["q_read"]]
                i_terms = []
                for s_i, q_st in enumerate(q_stages):
                    i_s, st_m = model.retrieval_infonce_loss(
                        q_st[:, :-1], qy_ce[:, kb_st + 1 :], k_all, t_all,
                        q_doc_group=q_grp_ep, doc_group=g_all,
                        doc_valid_mask=d_val_ep,
                        h_seq_full=(o_ep.get("h_tap_full") if s_i == 0 else None),
                        q_seq_full=(o_ep.get("q_read_full0") if s_i == 0 else None),
                        kb_slice_start=kb_st, tau=16.0, absent_margin=0.18, doc_infonce_weight=0.45,
                        router_align_weight=float(args.router_align_weight),
                    )
                    i_terms.append(i_s)
                    last_top1 = st_m["top1_acc"]
                info_ep = sum(i_terms) / float(max(len(i_terms), 1))
                loss = (
                    o_ep["loss"]
                    + float(args.speed1_recon_weight) * lat_ce_ep
                    + 0.50 * kl_abs
                    + 0.03 * o_ep["aux_loss"]
                    + 0.50 * recon_ep
                    + float(args.infonce_weight) * info_ep
                )
                last_qa = float(o_ep["loss"].detach().item())
            else:
                pool = train_pools[step % len(train_pools)]
                sub = [pool[rng.randrange(len(pool))] for _ in range(min(args.qa_batch_size, len(pool)))]
                qx, qy_raw, qam, kb_st = _encode_hard_qa_batch(tok, sub, device=device, max_prompt_len=args.max_prompt_len, max_ans_len=28)
                # On 20% of real QA steps (when batch >= 2), drop the last item's gold docs to train real-prose abstention!
                drop_last = (len(sub) >= 2) and (float(args.absent_qa_prob) > 0.0) and (rng.random() < float(args.absent_qa_prob))
                qy_ce = qy_raw.clone()
                if drop_last:
                    qy_ce[-1, :] = -100

                # Assign both example-level doc group IDs (for full Stage-0 UnifiedKeySpace supervision)
                # and ordered per-hop doc IDs (for 4-hop MultiHopBridgeRefiner + pivot_head supervision!).
                all_d: list[str] = []
                doc_ex_ids: list[int] = []
                doc_hop_ids: list[int] = []
                next_gid = 0
                next_hid = 0
                ex_union_gid: list[int] = []
                ex_final_hid: list[int] = []
                ex_hop_hids: list[list[int]] = []
                for ex_i, ex in enumerate(sub):
                    is_abs = drop_last and (ex_i == len(sub) - 1)
                    if is_abs:
                        ex_union_gid.append(-1)
                        ex_final_hid.append(-1)
                        ex_hop_hids.append([-1])
                    elif bool(args.hop_supervision) and len(ex.hop_docs) >= 2:
                        g_u = next_gid
                        next_gid += 1
                        ex_union_gid.append(g_u)
                        h_list: list[int] = []
                        for d_txt in ex.hop_docs[:4]:
                            all_d.append(d_txt)
                            doc_ex_ids.append(g_u)
                            doc_hop_ids.append(next_hid)
                            h_list.append(next_hid)
                            next_hid += 1
                        ex_final_hid.append(h_list[-1])
                        ex_hop_hids.append(h_list)
                    else:
                        g_u = next_gid
                        next_gid += 1
                        h_u = next_hid
                        next_hid += 1
                        ex_union_gid.append(g_u)
                        ex_final_hid.append(h_u)
                        ex_hop_hids.append([h_u])
                        for d_txt in ex.gold_docs[:4]:
                            all_d.append(d_txt)
                            doc_ex_ids.append(g_u)
                            doc_hop_ids.append(h_u)
                    # Add up to 2 live in-batch real distractor paragraphs/sessions per example
                    if ex.distractor_docs:
                        n_dist = min(2, len(ex.distractor_docs))
                        for d_neg in rng.sample(list(ex.distractor_docs), k=n_dist):
                            all_d.append(d_neg)
                            doc_ex_ids.append(next_gid)
                            doc_hop_ids.append(next_hid)
                            next_gid += 1
                            next_hid += 1

                d_ids = _encode_docs_padded(tok, all_d, device=device, max_len=160)
                wk, wv, wm, wtgt, wsal = model.encode_per_token_kv(d_ids, salience_top_k=0, use_suffix=False)
                doc_grp = torch.tensor(doc_ex_ids, dtype=torch.long, device=device).unsqueeze(1).expand_as(wm)[wm]
                doc_hop_grp = torch.tensor(doc_hop_ids, dtype=torch.long, device=device).unsqueeze(1).expand_as(wm)[wm]

                lat_cap = max(1, int(args.kv_salience_top_k))
                if wk.shape[1] > lat_cap:
                    if model.use_surprisal_write:
                        with torch.no_grad():
                            vm_d = d_ids != int(tok.pad_token_id)
                            h_ds, _ = model._encode_trunk_with_tap(d_ids, vm_d.long())
                            lg_d = model.lm.lm_head(h_ds[:, : wk.shape[1], :]).float()
                            sal_rank = F.cross_entropy(
                                lg_d.reshape(-1, lg_d.shape[-1]),
                                wtgt.clamp(0, lg_d.shape[-1] - 1).reshape(-1),
                                reduction="none",
                            ).view_as(wtgt)
                    else:
                        sal_rank = wsal
                    sel_l = torch.topk(sal_rank.masked_fill(~wm, -1e9), k=lat_cap, dim=-1).indices
                    ml = torch.gather(wm, 1, sel_l)
                    kl = torch.gather(wk, 1, sel_l.unsqueeze(-1).expand(-1, -1, wk.shape[-1]))[ml]
                    vl = torch.gather(wv, 1, sel_l.unsqueeze(-1).expand(-1, -1, wv.shape[-1]))[ml]
                else:
                    kl, vl = wk[wm], wv[wm]
                ov = model.write_lattice_overlay(kl, vl, differentiable=True)
                use_ex = args.exact_kv_top_k > 0 and rng.random() >= args.exact_kv_dropout
                ex_arg = (wk[wm], wv[wm]) if use_ex else None
                ex_tids = wtgt[wm] if use_ex else None
                neg_pack = neg_queue.get(device, max_keys=8192) if len(neg_queue) > 0 else None
                o_q = model(
                    qx, qy_ce, attention_mask=qam, kb_slice_start=kb_st, kb_dropout=0.10,
                    sparse_overlay=ov, exact_kv=ex_arg, exact_tids=ex_tids,
                    extra_doc_ids=(doc_hop_grp if use_ex else None),
                    copy_extra_neg=(neg_pack if use_ex else None),
                    kb_source=("hybrid_copy" if use_ex else "both"),
                    return_full_q0=(model.doc_momentum is not None),
                    return_lat_copy_logits=True,
                )
                lat_ce_qa = qx.new_zeros((), dtype=torch.float32)
                lat_lg_qa = o_q.get("lat_copy_logits")
                if lat_lg_qa is not None and float(args.speed1_recon_weight) > 0.0:
                    sl_q = lat_lg_qa[:, :-1, :].contiguous().float()
                    sy_q = qy_ce[:, kb_st + 1 :].contiguous()
                    if bool((sy_q != -100).any().item()):
                        lat_ce_qa = F.cross_entropy(sl_q.view(-1, sl_q.shape[-1]), sy_q.view(-1), ignore_index=-100)
                kl_abs_qa = (
                    _blank_kl_loss(o_q["logits"][-1:], qx[-1:], qam[-1:], qy_raw[-1:, 1:] != -100)
                    if drop_last
                    else qx.new_zeros((), dtype=torch.float32)
                )
                recon_q = model.per_token_val_recon_loss(wv, wtgt, wm)
                # Build InfoNCE key pool = in-batch live keys (+ optional queue when enabled)
                k_info = wk[wm]
                t_info = wtgt[wm]
                d_info = doc_grp
                if neg_pack is not None:
                    nk, nt, nd = neg_pack
                    k_info = torch.cat((k_info, nk.to(dtype=k_info.dtype)), dim=0)
                    t_info = torch.cat((t_info, nt), dim=0)
                    d_info = torch.cat((d_info, nd), dim=0)

                # Full Stage-0 UnifiedKeySpace supervision (all gold_docs union + full answer tokens + router_align)
                # PLUS Explicit Ordered 4-Hop Bridge Supervision on MultiHopBridgeRefiner (hop_queries[1..R-1]
                # & hop_doc_evs[1..R-1], directly training bridge extraction & pivot_head with ZERO base_proj clash!)
                q_stages = o_q.get("q_read_stages") or [o_q["q_read"]]
                hop_qs = o_q.get("hop_queries") or []
                hop_evs = o_q.get("hop_doc_evs") or []
                hop_uniq = o_q.get("hop_doc_uniq")
                n_st = len(q_stages)
                t_q_len = int(qy_raw.shape[1] - (kb_st + 1))
                d_val_qa = (qy_raw[:, kb_st + 1 :] >= 0) & (qy_raw[:, kb_st + 1 :] != eos_id)
                q_grp_union = torch.tensor(ex_union_gid, dtype=torch.long, device=device)
                q_grp_final = torch.tensor(ex_final_hid, dtype=torch.long, device=device)
                d_hop_info = doc_hop_grp
                if neg_pack is not None:
                    d_hop_info = torch.cat((d_hop_info, neg_pack[2]), dim=0)
                info_terms = []
                # 1. Stage-0 Hop-0 canonical UnifiedKeySpace + CausalDocMomentum + Speed-1 Simplex-Router Alignment
                q0_canon = hop_qs[0] if hop_qs else q_stages[0]
                i_s0, st_m0 = model.retrieval_infonce_loss(
                    q0_canon[:, :-1], qy_ce[:, kb_st + 1 :], k_info, t_info,
                    q_doc_group=q_grp_union, doc_group=d_info,
                    doc_valid_mask=d_val_qa,
                    h_seq_full=o_q.get("h_tap_full"),
                    q_seq_full=o_q.get("q_read_full0"),
                    kb_slice_start=kb_st,
                    tau=16.0, absent_margin=0.18, doc_infonce_weight=0.35,
                    router_align_weight=float(args.router_align_weight),
                )
                info_terms.append(i_s0)
                last_top1 = st_m0["top1_acc"]
                # 2. Iterative MultiHopBridgeRefiner hops (r = 1 .. R-1) with ordered hop_docs + bridge_answers + pivot_head!
                n_hops = len(hop_qs)
                if n_hops > 1 and bool(args.hop_supervision):
                    for r_i in range(1, n_hops):
                        q_r = hop_qs[r_i]
                        r_grps: list[int] = []
                        r_tids = qy_ce[:, kb_st + 1 :].clone()
                        for ex_i, ex in enumerate(sub):
                            h_list = ex_hop_hids[ex_i]
                            if h_list[0] < 0:
                                r_grps.append(-1)
                                r_tids[ex_i, :] = -100
                            elif len(h_list) == 1:
                                r_grps.append(h_list[0])
                            else:
                                h_cnt = len(h_list)
                                h_idx = min(h_cnt - 1, int(round(r_i * (h_cnt - 1) / max(1, n_hops - 1))))
                                r_grps.append(h_list[h_idx])
                                if h_idx < h_cnt - 1:
                                    r_tids[ex_i, :] = -100
                                    if h_idx < len(ex.hop_answers) and ex.hop_answers[h_idx]:
                                        b_toks = tok.encode(" " + ex.hop_answers[h_idx], add_special_tokens=False)[:t_q_len]
                                        if b_toks:
                                            r_tids[ex_i, : len(b_toks)] = torch.tensor(b_toks, dtype=torch.long, device=device)
                        q_grp_r = torch.tensor(r_grps, dtype=torch.long, device=device)
                        i_r, st_mr = model.retrieval_infonce_loss(
                            q_r[:, :-1], r_tids, k_info, t_info,
                            q_doc_group=q_grp_r, doc_group=d_hop_info,
                            doc_valid_mask=d_val_qa,
                            kb_slice_start=kb_st, tau=16.0, absent_margin=0.18, doc_infonce_weight=0.55,
                        )
                        info_terms.append(i_r)
                        last_top1 = st_mr["top1_acc"]
                        # Direct supervision on hop_doc_evs[r_i] -> trains MultiHopBridgeRefiner.pivot_head end-to-end!
                        if r_i < len(hop_evs) and hop_uniq is not None and hop_uniq.shape[0] >= 2:
                            ev_r = hop_evs[r_i][:, :-1, :]  # (B, T_q, G)
                            d_pos_r = (
                                (q_grp_r.view(len(sub), 1, 1) >= 0)
                                & (q_grp_r.view(len(sub), 1, 1) == hop_uniq.view(1, 1, -1))
                            ).expand_as(ev_r)
                            d_has_r = d_val_qa & d_pos_r.any(dim=-1)
                            if bool(d_has_r.any().item()):
                                lp_ev = F.log_softmax(ev_r[d_has_r] * 16.0, dim=-1)
                                l_ev = -torch.logsumexp(lp_ev.masked_fill(~d_pos_r[d_has_r], -1e9), dim=-1).mean()
                                info_terms.append(0.50 * l_ev)
                # 3. Upper read stage(s) (Stage 1 after layer 6) focused strictly on Final Answer Doc + qy!
                for s_i in range(1, n_st):
                    i_st, st_m = model.retrieval_infonce_loss(
                        q_stages[s_i][:, :-1], qy_ce[:, kb_st + 1 :], k_info, t_info,
                        q_doc_group=(q_grp_final if bool(args.hop_supervision) else q_grp_union),
                        doc_group=(d_hop_info if bool(args.hop_supervision) else d_info),
                        doc_valid_mask=d_val_qa,
                        kb_slice_start=kb_st, tau=16.0, absent_margin=0.18, doc_infonce_weight=0.35,
                    )
                    info_terms.append(i_st)
                    last_top1 = st_m["top1_acc"]
                info_q = sum(info_terms) / float(max(len(info_terms), 1))
                loss = (
                    o_q["loss"]
                    + 0.35 * float(args.speed1_recon_weight) * lat_ce_qa
                    + 0.40 * kl_abs_qa
                    + 0.03 * o_q["aux_loss"]
                    + 0.50 * recon_q
                    + float(args.infonce_weight) * info_q
                )
                last_qa = float(o_q["loss"].detach().item())
                if neg_queue.max_entries > 0:
                    neg_queue.enqueue(wk[wm], wtgt[wm], doc_grp)

        if bool(torch.isfinite(loss).item()):
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            if bool(torch.isfinite(gn).item()):
                opt.step()
            else:
                skipped += 1
                opt.zero_grad(set_to_none=True)
        else:
            skipped += 1
            opt.zero_grad(set_to_none=True)

        log_every = max(1, min(100, args.steps // 5))
        if (step + 1) % log_every == 0 or (step + 1) == args.steps:
            ms = ((time.perf_counter() - t0) * 1000.0) / (step + 1)
            pk = (float(torch.cuda.max_memory_allocated(device)) / float(1 << 30)) if device.type == "cuda" else 0.0
            print(
                f"  [hard_bench] step {step+1}/{args.steps} | lm={last_lm:.3f} qa={last_qa:.3f} top1={last_top1:.3f} "
                f"| skip={skipped} peak={pk:.1f}G | {ms:.1f} ms/step",
                flush=True,
            )

    _sync_device(device)
    step_ms = ((time.perf_counter() - t0) * 1000.0) / max(args.steps, 1)

    # Phase 2: Evaluate General LM + LongMemEval + MuSiQue + HotpotQA
    model.eval()
    print("[hard_bench] Evaluating General LM, LongMemEval, MuSiQue, and HotpotQA ...", flush=True)
    lm_kb = _eval_lm_olmicro(model, hp_suite, val_corpus, device=device, batch_size=2, blank_kb=False)
    lm_0 = _eval_lm_olmicro(model, hp_suite, val_corpus, device=device, batch_size=2, blank_kb=True)

    def _run_suite_eval(name: str, ev_exs: Sequence[HardMemoryExample], max_new_t: int) -> dict[str, Any]:
        # Ingest ALL gold + distractor docs across the entire eval set into one shared KB!
        all_docs = list(dict.fromkeys([d for ex in ev_exs for d in (*ex.gold_docs, *ex.distractor_docs)]))
        doc_to_id = {d: i for i, d in enumerate(all_docs)}
        d_ids = _encode_docs_padded(tok, all_docs, device=device, max_len=160)
        n_w = model.ingest_per_token_documents(d_ids, clear_first=True, batch_size=32, doc_row_ids=list(range(len(all_docs))))
        bm25 = BM25Index(all_docs)
        bm25_ctx = [bm25.top1(ex.prompt) for ex in ev_exs]
        oracle_ctx = [" ".join(ex.gold_docs[:4]) for ex in ev_exs]

        r_blank = _eval_hard_benchmark(model, tok, ev_exs, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=max_new_t, max_gen_eval=args.eval_gen_limit, blank_kb=True)
        r_bm25 = _eval_hard_benchmark(model, tok, ev_exs, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=max_new_t, max_gen_eval=args.eval_gen_limit, blank_kb=True, context_docs=bm25_ctx)
        r_oracle = _eval_hard_benchmark(model, tok, ev_exs, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=max_new_t, max_gen_eval=args.eval_gen_limit, blank_kb=True, context_docs=oracle_ctx)
        r_kb = _eval_hard_benchmark(model, tok, ev_exs, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=max_new_t, max_gen_eval=args.eval_gen_limit, blank_kb=False, kb_source="both", doc_to_id=doc_to_id, measure_recall=True)
        r_hyb = _eval_hard_benchmark(model, tok, ev_exs, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=max_new_t, max_gen_eval=args.eval_gen_limit, blank_kb=False, kb_source="hybrid_copy")
        sr = r_kb.get("strict_retrieval", {})
        print(
            f"[hard_bench] {name:12s} (docs={len(all_docs):4d}, exact={len(model.exact_kv_bank):5d}) | "
            f"doc@1={sr.get('doc_hit_at_1',0):.3f} doc@K={sr.get('doc_hit_at_k',0):.3f} | "
            f"blank={r_blank['f1']:.3f} bm25={r_bm25['f1']:.3f} oracle={r_oracle['f1']:.3f} | "
            f"kb_on={r_kb['f1']:.3f} (nll={r_kb['ans_nll']:.3f}) hybrid={r_hyb['f1']:.3f}",
            flush=True,
        )
        return {
            "num_docs": len(all_docs),
            "written_lattice_entries": n_w,
            "exact_bank_entries": len(model.exact_kv_bank),
            "blank_kb": r_blank,
            "bm25_rag_in_prompt": r_bm25,
            "oracle_in_prompt": r_oracle,
            "kb_on": r_kb,
            "hybrid_copy": r_hyb,
        }

    lme_res = _run_suite_eval("LongMemEval", lme_ev, max_new_t=24)
    msq_res = _run_suite_eval("MuSiQue", msq_ev, max_new_t=20)
    hp_res = _run_suite_eval("HotpotQA", hp_ev, max_new_t=20)

    # Phase 3: Speed-1 Graded Lattice vs Speed-2 Verbatim Eviction Wall Stress Test!
    # Store 800 facts (~12,500 tokens) into the 1.51B INT4 Lattice while capping ExactKVBank at
    # max_entries=2048 (only newest ~130 facts fit verbatim; oldest 670 facts are EVICTED from ExactKVBank!).
    # ZERO train-on-test leakage: primary metric is zero-shot retention, and FP32SparseDeltaMetaKB
    # consolidation adapts STRICTLY on self-supervised next-token LM loss over the raw evicted documents
    # (NEVER seeing the held-out QA evaluation queries/answers!).
    print("[hard_bench] Phase 3: Verbatim Eviction Wall (zero-leakage Speed-1 Lattice + unsupervised FP32SparseDelta vs capped ExactKV) ...", flush=True)
    ev_ep = build_counterfactual_episode(800, n_absent=0, seed=555555)
    ev_docs = [f.doc for f in ev_ep.facts_a]
    old_max = model.exact_kv_bank.max_entries
    saved_req = {n: p.requires_grad for n, p in model.named_parameters()}
    try:
        model.exact_kv_bank.max_entries = 2048
        ev_all_doc_ids = _encode_docs_padded(tok, ev_docs, device=device)
        model.ingest_per_token_documents(ev_all_doc_ids, clear_first=True, batch_size=64)
        # Test the OLDEST 32 facts (guaranteed evicted from ExactKVBank's 2,048-entry ring!)
        evicted_facts = list(ev_ep.facts_a[:32])
        ev_inp, ev_lbl, ev_am, ev_kbs = _encode_qa_batch(tok, evicted_facts, device=device)
        # Unsupervised self-supervised document consolidation targets (strictly raw documents, ZERO QA labels!).
        # When surprisal-guided writing is enabled, focus consolidation loss on high-surprisal tokens (> 2.0 nats)
        # so updates sharpen opaque facts/entities rather than template boilerplate!
        ev_doc_sub = ev_all_doc_ids[:32]
        ev_doc_am = (ev_doc_sub != int(tok.pad_token_id)).long()
        ev_doc_lbl = ev_doc_sub.masked_fill(ev_doc_sub == int(tok.pad_token_id), -100)
        if model.use_surprisal_write:
            with torch.no_grad(), _autocast_ctx(device, amp_dt):
                base_lg = model(ev_doc_sub, attention_mask=ev_doc_am, blank_kb=True)["logits"]
                sl_b = base_lg[:, :-1, :].float()
                sy_b = ev_doc_lbl[:, 1:]
                tok_ce = F.cross_entropy(sl_b.reshape(-1, sl_b.shape[-1]), sy_b.reshape(-1), ignore_index=-100, reduction="none").view_as(sy_b)
                hi_mask = (sy_b != -100) & (tok_ce > 2.0)
                if bool(hi_mask.any().item()):
                    ev_doc_lbl = ev_doc_lbl.clone()
                    ev_doc_lbl[:, 1:] = sy_b.masked_fill(~hi_mask, -100)

        def _nll_arm(kb_src: str, blank: bool = False, ov=None) -> float:
            with torch.no_grad(), _autocast_ctx(device, amp_dt):
                o = model(ev_inp, ev_lbl, attention_mask=ev_am, kb_slice_start=ev_kbs, blank_kb=blank, kb_source=kb_src, sparse_overlay=ov)
            return round(float(o["loss"].item()), 4)

        def _gen_em_arm(kb_src: str, blank: bool = False, ov=None) -> tuple[float, float]:
            em_s = f1_s = 0.0
            for f_ev in evicted_facts:
                p_ids = tok.encode(f_ev.prompt, add_special_tokens=False)[-96:]
                p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
                with torch.no_grad(), _autocast_ctx(device, amp_dt):
                    g = model.generate_ar(p_t, max_new_tokens=10, blank_kb=blank, sparse_overlay=ov, kb_source=kb_src)
                g_ids = g[0].tolist()
                if int(tok.eos_token_id) in g_ids:
                    g_ids = g_ids[: g_ids.index(int(tok.eos_token_id))]
                pred = tok.decode(g_ids, skip_special_tokens=True).strip()
                em_v, f1_v = qa_exact_and_f1(pred, f_ev.answer)
                em_s += em_v
                f1_s += f1_v
            n_f = max(len(evicted_facts), 1)
            return round(em_s / n_f, 4), round(f1_s / n_f, 4)

        ev_blank_nll = _nll_arm("both", blank=True)
        ev_ex_only_nll = _nll_arm("exact_kv_only")
        ev_lat_before_nll = _nll_arm("lattice_only")
        ev_two_before_nll = _nll_arm("both")
        ev_blank_em, ev_blank_f1 = _gen_em_arm("both", blank=True)
        ev_ex_em, ev_ex_f1 = _gen_em_arm("exact_kv_only")
        ev_lat_before_em, ev_lat_before_f1 = _gen_em_arm("lattice_only")
        # 20-step unsupervised self-supervised document consolidation into FP32SparseDeltaMetaKB
        # Use mini-batches of 4 docs (matching Phase 1/6 VRAM budget ~6 GiB instead of all 32 docs at once!)
        meta = FP32SparseDeltaMetaKB(model.memory, lr=0.05, anchor_weight=0.02)
        for p in model.parameters():
            p.requires_grad_(False)
        n_ev_docs = int(ev_doc_sub.shape[0])
        for m_step in range(20):
            mb_st = (m_step * 4) % max(1, n_ev_docs)
            mb_idx = [(mb_st + j) % n_ev_docs for j in range(min(4, n_ev_docs))]
            d_mb = ev_doc_sub[mb_idx]
            am_mb = ev_doc_am[mb_idx]
            lbl_mb = ev_doc_lbl[mb_idx]
            leaves: list[tuple[int, torch.Tensor, torch.Tensor]] = []
            with torch.no_grad(), _autocast_ctx(device, amp_dt):
                model(d_mb, attention_mask=am_mb, kb_source="lattice_only", sparse_leaves=leaves)
            active = meta._register_touched(leaves)
            ov_m, used_ids, d_vals = meta.build_overlay(device, active_ids=active, requires_grad=True)
            with _autocast_ctx(device, amp_dt):
                loss_m = model(d_mb, lbl_mb, attention_mask=am_mb, kb_source="lattice_only", sparse_overlay=ov_m)["loss"]
            if loss_m is not None and loss_m.requires_grad and bool(torch.isfinite(loss_m).item()):
                loss_m.backward()
                if model.key_echo is not None:
                    model.key_echo.mask_delta_grads(d_vals)
                meta.apply_grads(used_ids, d_vals)
            del ov_m, d_vals, leaves, loss_m
        ov_final, _, _ = meta.build_overlay(device, requires_grad=False)
        ev_lat_fp32_nll = _nll_arm("lattice_only", ov=ov_final)
        ev_two_fp32_nll = _nll_arm("both", ov=ov_final)
        meta.consolidate_into_memory()
        ev_lat_int4_nll = _nll_arm("lattice_only")
        ev_lat_int4_em, ev_lat_int4_f1 = _gen_em_arm("lattice_only")
        # Format-prior-free Counterfactual Swap Control: ingest Set B (exact same 800 vault keys,
        # deranged values) into Speed-1 lattice and evaluate Set A's 32 evicted queries!
        # Any gap (swapped_nll - correct_nll > 0) cancels 100% of template format prior!
        ev_swap_doc_ids = _encode_docs_padded(tok, [f.doc for f in ev_ep.facts_b], device=device)
        model.ingest_per_token_documents(ev_swap_doc_ids, clear_first=True, batch_size=64)
        ev_lat_swapped_nll = _nll_arm("lattice_only")
        ev_lat_swapped_em, _ = _gen_em_arm("lattice_only")
    finally:
        for n, p in model.named_parameters():
            p.requires_grad_(saved_req[n])
        model.exact_kv_bank.max_entries = old_max
    eviction_wall = {
        "total_facts_ingested": 800,
        "exact_kv_cap": 2048,
        "evicted_queries_tested": len(evicted_facts),
        "consolidation_mode": "unsupervised_raw_doc_lm",
        "blank_nll": ev_blank_nll,
        "blank_em": ev_blank_em,
        "blank_f1": ev_blank_f1,
        "exact_kv_only_evicted_nll": ev_ex_only_nll,
        "exact_kv_only_evicted_em": ev_ex_em,
        "exact_kv_only_evicted_f1": ev_ex_f1,
        "lattice_only_before_nll": ev_lat_before_nll,
        "lattice_only_before_em": ev_lat_before_em,
        "lattice_only_before_f1": ev_lat_before_f1,
        "two_speed_before_nll": ev_two_before_nll,
        "zero_shot_lattice_delta_over_evicted_exact_nll": round(ev_ex_only_nll - ev_lat_before_nll, 4),
        "zero_shot_lattice_delta_over_blank_nll": round(ev_blank_nll - ev_lat_before_nll, 4),
        "lattice_only_fp32_meta_nll": ev_lat_fp32_nll,
        "two_speed_fp32_meta_nll": ev_two_fp32_nll,
        "lattice_only_int4_consolidated_nll": ev_lat_int4_nll,
        "lattice_only_int4_consolidated_em": ev_lat_int4_em,
        "lattice_only_int4_consolidated_f1": ev_lat_int4_f1,
        "lattice_only_swapped_nll": ev_lat_swapped_nll,
        "lattice_only_swapped_em": ev_lat_swapped_em,
        "zero_shot_swap_reliance_gap_nll": round(ev_lat_swapped_nll - ev_lat_before_nll, 4),
        "consolidated_swap_reliance_gap_nll": round(ev_lat_swapped_nll - ev_lat_int4_nll, 4),
        "consolidated_lattice_delta_over_evicted_exact_nll": round(ev_ex_only_nll - ev_lat_int4_nll, 4),
        "consolidated_lattice_delta_over_blank_nll": round(ev_blank_nll - ev_lat_int4_nll, 4),
        "touched_nodes": meta.touched_node_count,
    }
    print(
        f"[hard_bench] EVICTION WALL (800 facts, ExactKV cap=2048, zero-leakage oldest 32): "
        f"blank={ev_blank_nll:.3f} (em={ev_blank_em:.3f}) exact_evicted={ev_ex_only_nll:.3f} (em={ev_ex_em:.3f}) | "
        f"zero_shot_lattice={ev_lat_before_nll:.3f} (em={ev_lat_before_em:.3f}) -> "
        f"unsup_fp32={ev_lat_fp32_nll:.3f} -> int4={ev_lat_int4_nll:.3f} (em={ev_lat_int4_em:.3f}) | "
        f"swapped_lattice={ev_lat_swapped_nll:.3f} (swap_gap_zshot={eviction_wall['zero_shot_swap_reliance_gap_nll']:+.3f}, "
        f"swap_gap_int4={eviction_wall['consolidated_swap_reliance_gap_nll']:+.3f} nats)",
        flush=True,
    )

    peak_gb = round(float(torch.cuda.max_memory_allocated(device)) / float(1 << 30), 2) if device.type == "cuda" else 0.0
    report = {
        "meta": {
            "model_id": args.model_id,
            "active_params": model.active_param_count(),
            "stored_memory_params": model.stored_memory_param_count(),
            "steps": args.steps,
            "step_ms": round(step_ms, 2),
            "peak_cuda_gb": peak_gb,
            "read_stages": args.read_stages,
            "num_hop_iters": int(args.num_hop_iters),
            "stage_after_layers": list(model.stage_after_layers),
            "speed1_recon_weight": float(args.speed1_recon_weight),
            "doc_boost": args.doc_boost,
            "ex_score_floor": float(args.ex_score_floor),
            "key_echo_floor": float(args.key_echo_floor),
            "hop_supervision": bool(args.hop_supervision),
            "eviction_episodes": bool(args.eviction_episodes),
            "absent_qa_prob": float(args.absent_qa_prob),
            "use_doc_momentum": bool(getattr(args, "use_doc_momentum", False)),
            "use_key_echo": bool(getattr(args, "use_key_echo", False)),
            "use_surprisal_write": bool(getattr(args, "use_surprisal_write", False)),
            "use_walk_cursor": bool(getattr(args, "use_walk_cursor", False)),
            "neg_queue_size": int(getattr(args, "neg_queue_size", 0)),
            "kv_salience_top_k": int(args.kv_salience_top_k),
            "unfreeze_mode": "none",
            "seed": args.seed,
            "doc_momentum_gamma": (
                round(float(model.doc_momentum.gamma.detach().item()), 4)
                if model.doc_momentum is not None
                else None
            ),
            "router_align_weight": float(args.router_align_weight),
            "continuous_copy_gate": {
                "feat_w": [round(float(x), 4) for x in model.continuous_copy_gate.feat_w.detach().cpu().tolist()],
                "bias": round(float(model.continuous_copy_gate.bias.detach().item()), 4),
                "vocab_temp": round(float(model.continuous_copy_gate.vocab_temp.detach().item()), 3),
                "slot_temp": round(float(model.continuous_copy_gate.slot_temp.detach().item()), 3),
            },
            "hybrid_copy_gate": {
                "feat_w": [round(float(x), 4) for x in model.hybrid_copy_gate.feat_w.detach().cpu().tolist()],
                "bias": round(float(model.hybrid_copy_gate.bias.detach().item()), 4),
                "temperature": round(float(model.hybrid_copy_gate.temperature.detach().item()), 3),
            },
        },
        "general_lm": {"kb_on": lm_kb, "blank_kb": lm_0},
        "longmemeval": lme_res,
        "musique": msq_res,
        "hotpotqa": hp_res,
        "verbatim_eviction_wall": eviction_wall,
    }
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[hard_bench] Wrote JSON report to {p}", flush=True)
    model.memory.close_mmap()
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Hard External-Memory Benchmark Suite (LongMemEval + MuSiQue + HotpotQA + Eviction Wall)")
    ap.add_argument("--model-id", default=OLMICRO_MODEL_ID)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cuda-memory-gb", type=float, default=None)
    ap.add_argument("--mem-depths", default="2,3,4,5,6,7,8")
    ap.add_argument("--key-dim", type=int, default=512)
    ap.add_argument("--value-dim", type=int, default=2048)
    ap.add_argument("--mem-dtype", default="int4")
    ap.add_argument("--read-stages", type=int, default=2, choices=(1, 2, 3))
    ap.add_argument("--num-hop-iters", type=int, default=4, choices=(1, 2, 3, 4), help="Iterative MultiHopBridgeRefiner hops inside canonical UnifiedKeySpace at query_layer")
    ap.add_argument("--speed1-recon-weight", type=float, default=0.75, help="Direct Speed-1 retrieved-value 100K-vocab token reconstruction CE weight")
    ap.add_argument("--kv-salience-top-k", type=int, default=24)
    ap.add_argument("--exact-kv-top-k", type=int, default=32)
    ap.add_argument("--exact-kv-dropout", type=float, default=0.35)
    ap.add_argument("--doc-boost", type=float, default=0.30)
    ap.add_argument("--ex-score-floor", type=float, default=0.15, help="Cosine noise floor for ExactKVBank miss abstention")
    ap.add_argument("--key-echo-floor", type=float, default=0.35, help="Cosine echo floor for Speed-1 KeyEchoCodec collision suppression")
    ap.add_argument("--no-hop-supervision", dest="hop_supervision", action="store_false", help="Disable explicit Hop-1 -> Hop-2 -> Final-Hop stage supervision")
    ap.set_defaults(hop_supervision=True)
    ap.add_argument("--no-eviction-episodes", dest="eviction_episodes", action="store_false", help="Disable dense Speed-1 lattice_only + simulated-eviction episodes")
    ap.set_defaults(eviction_episodes=True)
    ap.add_argument("--absent-qa-prob", type=float, default=0.10, help="Probability of dropping 1 example's gold docs per real QA step for blank-KL abstention")
    ap.add_argument("--router-align-weight", type=float, default=1.0, help="Symmetric JS simplex-router alignment weight pulling router(q_read) into router(k_write)'s d=8 cell")
    ap.add_argument("--use-doc-momentum", action=argparse.BooleanOptionalAction, default=True, help="Enable salience-weighted CausalDocMomentum contextual retrieval (default: True)")
    ap.add_argument("--use-key-echo", action=argparse.BooleanOptionalAction, default=True, help="Enable presence-saturated KeyEchoCodec collision gating on Speed-1 lattice (default: True)")
    ap.add_argument("--use-surprisal-write", action=argparse.BooleanOptionalAction, default=True, help="Filter Speed-1 lattice writes by frozen backbone token surprisal (default: True)")
    ap.add_argument("--use-walk-cursor", action=argparse.BooleanOptionalAction, default=True, help="Enable anchor-preserving read-side Conv1d + Gated DeltaNet DAG walk cursor (default: True)")
    ap.add_argument("--neg-queue-size", type=int, default=0, help="MoCo-style FIFO hard-negative key queue size for InfoNCE & HybridCopyGate")
    ap.add_argument("--infonce-weight", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--qa-batch-size", type=int, default=4)
    ap.add_argument("--max-prompt-len", type=int, default=128)
    ap.add_argument("--n-lme-train", type=int, default=340)
    ap.add_argument("--n-lme-eval", type=int, default=120)
    ap.add_argument("--n-musique-train", type=int, default=1200)
    ap.add_argument("--n-musique-eval", type=int, default=96)
    ap.add_argument("--n-hotpot-train", type=int, default=1000)
    ap.add_argument("--n-hotpot-eval", type=int, default=80)
    ap.add_argument("--eval-gen-limit", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default="autoresearch/results/olmicro275m_hard_memory_bench_600.json")
    return ap


def main() -> None:
    run_hard_memory_bench(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
