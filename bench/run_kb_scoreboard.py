"""Counterfactual Reliance, Write-Then-Read Episodic Trainer & Capacity Curve Scoreboard.

Directly implements the rigorous scientific scoreboard for external writable KBs:
1. **Zero-prior & weight-contradicting counterfactual facts** (made-up vault records +
   swapped real-world attributes + absent-key abstention `"NONE"`) so a backbone ignoring
   the KB scores ~0% EM by construction.
2. **Episodic Write-Then-Read Training with Primary Counterfactual Swap Margin**:
   Every step writes a fresh fact set A and a key-matched value-swapped set B into the KB,
   training ``CE(ans_A | KB_A) + CE(ans_B | KB_B) + margin(logp(ans_A|KB_A) - logp(ans_A|KB_B))``
   plus `"NONE"` abstention so reading & obeying memory is the ONLY way to minimize loss.
3. **Full Generated-Answer Scoreboard & Capacity/Interference Curve** across ``N`` facts:
   - ``blank_kb`` (closed-book sanity check, must be ~0% EM)
   - ``oracle_in_prompt`` (document-in-prompt ceiling)
   - ``bm25_rag_in_prompt`` (BM25 lexical text-RAG bar)
   - ``exact_kv_only`` (Speed-2 verbatim store alone)
   - ``lattice_only`` (Speed-1 1.51B INT4 graded lattice alone)
   - ``two_speed`` (``exact_kv + lattice``, reporting explicit ``lattice_delta``)
   - **Swap-Following Rate**: write Set A -> swap to Set B -> measure ``swap_follow_em`` vs ``stale_em``
   - **Interference Retention**: query target facts before & after appending ``D`` distractors.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from bench.olmicro_lattice import OLMICRO_MODEL_ID, OlmicroLatticeModel, load_olmicro_tokenizer
from bench.real_general_eval import qa_exact_and_f1
from bench.run_olmicro_eval import _apply_cuda_memory_cap, _normalize_mem_dtype, _parse_depths
from bench.run_olmicro_ladder import BM25Index
from bench.run_showcase import _autocast_ctx, _fmt_params, _resolve_device, _sync_device
from lattice_memory import LatticeConfig

__all__ = [
    "CounterfactualFact",
    "CounterfactualEpisode",
    "build_counterfactual_episode",
    "build_arg_parser",
    "run_kb_scoreboard",
]

_ATTRS = ("code", "token", "badge", "pin", "port", "zone", "cipher", "alias")
_CONSONANTS = "BCDFGHJKLMNPQRSTVWXYZ"
_VOWELS = "AEIOU"
_REAL_COUNTRIES = (
    "France", "Japan", "Brazil", "Egypt", "Canada", "Italy", "Spain", "India",
    "Mexico", "Kenya", "Greece", "Norway", "Poland", "Sweden", "Chile", "Peru",
    "Turkey", "Ireland", "Austria", "Belgium", "Finland", "Portugal", "Morocco", "Vietnam",
)
_FAKE_CITIES = (
    "Zorath", "Velmora", "Kintar", "Brelix", "Ostravaq", "Nuvion", "Taldor", "Qenara",
    "Mireth", "Solvik", "Dravik", "Yulena", "Corven", "Halrix", "Pexora", "Wintal",
    "Felnor", "Gavrik", "Lestia", "Rovian", "Tephra", "Varkel", "Xalor", "Zentir",
)


@dataclass(frozen=True)
class CounterfactualFact:
    fact_id: str
    doc: str
    prompt: str
    answer: str
    kind: str  # "vault" | "override" | "absent"


@dataclass(frozen=True)
class CounterfactualEpisode:
    facts_a: tuple[CounterfactualFact, ...]
    facts_b: tuple[CounterfactualFact, ...]  # exact same prompts/keys, permuted answers!
    absent: tuple[CounterfactualFact, ...]


def _make_code(rng: random.Random, idx: int) -> str:
    c1 = _CONSONANTS[rng.randrange(len(_CONSONANTS))]
    v1 = _VOWELS[rng.randrange(len(_VOWELS))]
    c2 = _CONSONANTS[rng.randrange(len(_CONSONANTS))]
    num = 100 + ((idx * 37 + rng.randrange(899)) % 899)
    return f"{c1}{v1}{c2}-{num}"


def _make_entity(rng: random.Random, idx: int) -> str:
    p1 = _CONSONANTS[rng.randrange(len(_CONSONANTS))] + _VOWELS[rng.randrange(len(_VOWELS))]
    p2 = _CONSONANTS[rng.randrange(len(_CONSONANTS))] + _VOWELS[rng.randrange(len(_VOWELS))]
    return f"Vault-{p1}{p2}{idx:04d}"


def build_counterfactual_episode(
    n_facts: int,
    *,
    n_absent: int = 8,
    seed: int = 42,
    include_overrides: bool = True,
) -> CounterfactualEpisode:
    """Build a fresh zero-prior episode with matched Set A (truth) and Set B (swapped values)."""
    rng = random.Random(seed)
    n_over = min(len(_REAL_COUNTRIES), max(2, n_facts // 5)) if (include_overrides and n_facts >= 6) else 0
    n_vault = max(1, n_facts - n_over)

    ents: list[tuple[str, str, str]] = []  # (key_label, attr_or_kind, prompt)
    vals_a: list[str] = []
    for i in range(n_vault):
        ent = _make_entity(rng, i)
        attr = _ATTRS[rng.randrange(len(_ATTRS))]
        code = _make_code(rng, i)
        ents.append((ent, attr, f"Question: What is the {attr} for {ent}?\nAnswer:"))
        vals_a.append(code)

    if n_over > 0:
        c_order = list(_REAL_COUNTRIES)
        f_order = list(_FAKE_CITIES)
        rng.shuffle(c_order)
        rng.shuffle(f_order)
        for j in range(n_over):
            ctry = c_order[j]
            fc = f_order[j]
            ents.append((ctry, "override", f"Question: In the current records, what is the capital of {ctry}?\nAnswer:"))
            vals_a.append(fc)

    # Derange values for Set B so EVERY single fact has a different answer under KB_B!
    shift = max(1, len(vals_a) // 2) if len(vals_a) > 1 else 0
    vals_b = [vals_a[(i + shift) % len(vals_a)] if vals_a[(i + shift) % len(vals_a)] != vals_a[i] else _make_code(rng, i + 9999) for i in range(len(vals_a))]

    facts_a: list[CounterfactualFact] = []
    facts_b: list[CounterfactualFact] = []
    for i, ((key_l, attr, prompt), va, vb) in enumerate(zip(ents, vals_a, vals_b, strict=False)):
        if attr == "override":
            doc_a = f"Record: In the current records, the capital of {key_l} is {va}"
            doc_b = f"Record: In the current records, the capital of {key_l} is {vb}"
            kind = "override"
        else:
            doc_a = f"Record: The {attr} for {key_l} is {va}"
            doc_b = f"Record: The {attr} for {key_l} is {vb}"
            kind = "vault"
        facts_a.append(CounterfactualFact(fact_id=f"f{i}", doc=doc_a, prompt=prompt, answer=va, kind=kind))
        facts_b.append(CounterfactualFact(fact_id=f"f{i}", doc=doc_b, prompt=prompt, answer=vb, kind=kind))

    absent: list[CounterfactualFact] = []
    for k in range(max(0, n_absent)):
        ent = _make_entity(rng, n_facts + 10000 + k)
        attr = _ATTRS[rng.randrange(len(_ATTRS))]
        absent.append(
            CounterfactualFact(
                fact_id=f"abs{k}",
                doc="",
                prompt=f"Question: What is the {attr} for {ent}?\nAnswer:",
                answer="NONE",
                kind="absent",
            )
        )
    return CounterfactualEpisode(facts_a=tuple(facts_a), facts_b=tuple(facts_b), absent=tuple(absent))


def _encode_docs_padded(tok: Any, docs: Sequence[str], *, max_len: int = 48, device: torch.device) -> torch.Tensor:
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    eos_id = int(tok.eos_token_id)
    # Use a distinct pad if pad_id == eos_id? Wait: append newline as explicit end-of-record boundary!
    nl_ids = tok.encode("\n", add_special_tokens=False)
    end_id = int(nl_ids[0]) if nl_ids else eos_id
    rows = [(tok.encode(d, add_special_tokens=False)[: max_len - 1] + [end_id]) for d in docs]
    ml = max(len(r) for r in rows)
    out = torch.full((len(rows), ml), pad_id, dtype=torch.long, device=device)
    for i, r in enumerate(rows):
        out[i, : len(r)] = torch.tensor(r, dtype=torch.long, device=device)
    return out


def _encode_qa_batch(
    tok: Any,
    facts: Sequence[CounterfactualFact],
    *,
    device: torch.device,
    context_docs: Sequence[str] | None = None,
    max_prompt_len: int = 128,
    max_ans_len: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    eos_id = int(tok.eos_token_id)
    nl_ids = tok.encode("\n", add_special_tokens=False)
    stop_id = int(nl_ids[0]) if nl_ids else eos_id
    rows_x: list[list[int]] = []
    rows_y: list[list[int]] = []
    min_p = 10**9
    for i, f in enumerate(facts):
        p_txt = f"Context: {context_docs[i]}\n{f.prompt}" if (context_docs is not None and context_docs[i]) else f.prompt
        p_ids = tok.encode(p_txt, add_special_tokens=False)[:max_prompt_len] or [eos_id]
        a_ids = tok.encode(" " + f.answer, add_special_tokens=False)[:max_ans_len] + [stop_id]
        rows_x.append(p_ids + a_ids)
        rows_y.append([-100] * len(p_ids) + a_ids)
        min_p = min(min_p, len(p_ids))
    ml = max(len(r) for r in rows_x)
    inp = torch.full((len(facts), ml), pad_id, dtype=torch.long, device=device)
    lbl = torch.full((len(facts), ml), -100, dtype=torch.long, device=device)
    am = torch.zeros((len(facts), ml), dtype=torch.long, device=device)
    for i, (rx, ry) in enumerate(zip(rows_x, rows_y, strict=False)):
        inp[i, : len(rx)] = torch.tensor(rx, dtype=torch.long, device=device)
        lbl[i, : len(ry)] = torch.tensor(ry, dtype=torch.long, device=device)
        am[i, : len(rx)] = 1
    return inp, lbl, am, max(0, min_p - 1)


def _mean_answer_logp(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    sl = logits[:, :-1, :].float()
    sy = labels[:, 1:]
    pt = -F.cross_entropy(sl.reshape(-1, sl.shape[-1]), sy.reshape(-1), ignore_index=-100, reduction="none").reshape_as(sy)
    m = (sy != -100).float()
    return (pt * m).sum(dim=-1) / m.sum(dim=-1).clamp(min=1.0)


@torch.no_grad()
def _score_facts_ar(
    model: OlmicroLatticeModel,
    tok: Any,
    facts: Sequence[CounterfactualFact],
    *,
    device: torch.device,
    blank_kb: bool = False,
    kb_source: str = "both",
    context_docs: Sequence[str] | None = None,
    alt_answers: Sequence[str] | None = None,
    max_new_tokens: int = 12,
) -> dict[str, Any]:
    if not facts:
        return {"em": 0.0, "f1": 0.0, "ans_nll": 0.0, "total": 0}
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    eos_id = int(tok.eos_token_id)
    nl_ids = tok.encode("\n", add_special_tokens=False)
    nl_id = int(nl_ids[0]) if nl_ids else eos_id
    was_t = model.training
    model.eval()
    try:
        # Teacher-forced answer NLL
        tot_l = tot_n = 0.0
        for st in range(0, len(facts), 16):
            sub = facts[st : st + 16]
            cd = context_docs[st : st + 16] if context_docs is not None else None
            inp, lbl, am, kb_st = _encode_qa_batch(tok, sub, device=device, context_docs=cd, max_prompt_len=160, max_ans_len=max_new_tokens)
            with _autocast_ctx(device, amp_dt):
                out = model(inp, lbl, attention_mask=am, kb_slice_start=kb_st, blank_kb=blank_kb, kb_source=kb_source)
            sl = out["logits"][:, :-1, :].float()
            sy = lbl[:, 1:]
            pt = F.cross_entropy(sl.reshape(-1, sl.shape[-1]), sy.reshape(-1), ignore_index=-100, reduction="none").reshape_as(sy)
            m = sy != -100
            nm = float(m.sum().item())
            if nm > 0:
                tot_l += float(pt[m].sum().item())
                tot_n += nm

        # Generated AR answers (EM & F1!)
        em_s = f1_s = alt_em_s = 0.0
        samples: list[dict[str, str]] = []
        for idx, f in enumerate(facts):
            p_txt = f"Context: {context_docs[idx]}\n{f.prompt}" if (context_docs is not None and context_docs[idx]) else f.prompt
            p_ids = tok.encode(p_txt, add_special_tokens=False)[:160] or [eos_id]
            pt_in = torch.tensor([p_ids], dtype=torch.long, device=device)
            with _autocast_ctx(device, amp_dt):
                gen = model.generate_ar(
                    pt_in,
                    max_new_tokens=max_new_tokens,
                    blank_kb=blank_kb,
                    kb_source=kb_source,
                    stop_token_ids=(eos_id, nl_id),
                )
            g_ids = []
            for tid in gen[0].tolist():
                if tid in (eos_id, nl_id):
                    break
                g_ids.append(int(tid))
            pred = tok.decode(g_ids, skip_special_tokens=True).strip()
            em, f1 = qa_exact_and_f1(pred, f.answer)
            em_s += em
            f1_s += f1
            if alt_answers is not None:
                a_em, _ = qa_exact_and_f1(pred, alt_answers[idx])
                alt_em_s += a_em
            if idx < 4:
                samples.append({"gold": f.answer, "pred": pred[:40]})
        res: dict[str, Any] = {
            "em": round(em_s / len(facts), 4),
            "f1": round(f1_s / len(facts), 4),
            "ans_nll": round(tot_l / max(tot_n, 1.0), 4),
            "total": len(facts),
            "samples": samples,
        }
        if alt_answers is not None:
            res["stale_em"] = round(alt_em_s / len(facts), 4)
        return res
    finally:
        if was_t:
            model.train()


def run_kb_scoreboard(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = _resolve_device(args.device)
    capped_gb = _apply_cuda_memory_cap(device, args.cuda_memory_gb)
    if capped_gb is not None:
        print(f"[scoreboard] Enforced CUDA memory cap: {capped_gb:.1f} GiB", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32

    tok = load_olmicro_tokenizer(args.model_id)
    depths = _parse_depths(args.mem_depths)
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
        dtype=_normalize_mem_dtype(args.mem_dtype),
        seed=args.seed,
    )
    model = OlmicroLatticeModel(
        model_id=args.model_id,
        lattice_config=lat_cfg,
        num_queries=args.num_queries,
        num_kv_prefix_tokens=args.num_kv_prefix_tokens,
        channel_context_dim=args.channel_context_dim,
        hyper_lora_rank=args.hyper_lora_rank,
        hyper_lora_mode="direct",
        channel_dropout_prob=args.channel_dropout,
        channel_norm_mode="inv_sqrt_active",
        init_gate=0.0,
        num_read_stages=args.read_stages,
        kv_salience_top_k=args.kv_salience_top_k,
        exact_salience_top_k=0,
        exact_kv_top_k=args.exact_kv_top_k,
        unfreeze_mode=args.unfreeze_mode,
        dtype=amp_dt,
        seed=args.seed,
    ).to(device)
    print(
        f"[scoreboard] Built OlmicroLattice ({_fmt_params(model.active_param_count())} active / "
        f"{_fmt_params(model.stored_memory_param_count())} mem, exact_kv={args.exact_kv_top_k}, stages={args.read_stages})",
        flush=True,
    )

    # Phase 1: Episodic Write-Then-Read Training with Primary Counterfactual Swap Margin!
    opt = model.build_optimizer(base_lr=args.lr, backbone_lr_scale=args.backbone_lr_scale, weight_decay=0.01)
    trainable = [p for p in model.parameters() if p.requires_grad]
    rng = random.Random(args.seed)
    model.train()
    model.memory.clear()
    model.exact_kv_bank.clear()
    t0 = time.perf_counter()
    skipped = 0
    last_ce = last_margin = last_top1 = last_pcos = 0.0
    for step in range(args.steps):
        prog = float(step) / max(1.0, float(args.steps))
        warm = min(1.0, float(step + 1) / max(1.0, 0.08 * args.steps))
        lr_s = warm * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = float(g.get("base_lr", args.lr)) * lr_s
        opt.zero_grad(set_to_none=True)

        # Fresh episode with varying KB size (8..32 facts) so model learns "write now, read now"!
        ep_n = rng.choice((8, 12, 16, 24))
        ep = build_counterfactual_episode(ep_n, n_absent=2, seed=args.seed * 10000 + step + 1)
        q_idx = rng.sample(range(len(ep.facts_a)), k=min(args.batch_size, len(ep.facts_a)))
        sub_a = [ep.facts_a[i] for i in q_idx]
        sub_b = [ep.facts_b[i] for i in q_idx]
        sub_abs = list(ep.absent[:1]) if ep.absent else []

        d_a = _encode_docs_padded(tok, [f.doc for f in ep.facts_a], device=device)
        d_b = _encode_docs_padded(tok, [f.doc for f in ep.facts_b], device=device)
        qx_a, qy_a, qam_a, kbs_a = _encode_qa_batch(tok, sub_a + sub_abs, device=device)
        qx_b, qy_b, qam_b, kbs_b = _encode_qa_batch(tok, sub_b, device=device)
        q_grp_a = torch.tensor(q_idx + [-1] * len(sub_abs), dtype=torch.long, device=device)
        q_grp_b = torch.tensor(q_idx, dtype=torch.long, device=device)

        # Drop ExactKVBank on 35% of steps so Speed-1 graded lattice ALSO carries real recall!
        use_exact = args.exact_kv_top_k > 0 and rng.random() >= args.exact_kv_dropout
        with _autocast_ctx(device, amp_dt):
            wk_a, wv_a, wm_a, wt_a, _ = model.encode_per_token_kv(d_a, salience_top_k=0, use_suffix=False)
            doc_grp_a = torch.arange(d_a.shape[0], device=device).unsqueeze(1).expand_as(wm_a)[wm_a]
            ov_a = model.memory.write_sparse_overlay(wk_a[wm_a], wv_a[wm_a], differentiable=True)
            ex_a = (wk_a[wm_a], wv_a[wm_a]) if use_exact else None
            et_a = wt_a[wm_a] if use_exact else None
            out_a = model(
                qx_a, qy_a, attention_mask=qam_a, kb_slice_start=kbs_a, kb_dropout=0.10,
                sparse_overlay=ov_a, exact_kv=ex_a, exact_tids=et_a,
                kb_source=("hybrid_copy" if use_exact else "both"),
            )

            wk_b, wv_b, wm_b, wt_b, _ = model.encode_per_token_kv(d_b, salience_top_k=0, use_suffix=False)
            doc_grp_b = torch.arange(d_b.shape[0], device=device).unsqueeze(1).expand_as(wm_b)[wm_b]
            ov_b = model.memory.write_sparse_overlay(wk_b[wm_b], wv_b[wm_b], differentiable=True)
            ex_b = (wk_b[wm_b], wv_b[wm_b]) if use_exact else None
            et_b = wt_b[wm_b] if use_exact else None
            out_b = model(
                qx_b, qy_b, attention_mask=qam_b, kb_slice_start=kbs_b, kb_dropout=0.10,
                sparse_overlay=ov_b, exact_kv=ex_b, exact_tids=et_b,
                kb_source=("hybrid_copy" if use_exact else "both"),
            )

            # Direct Entity-Binding InfoNCE Key-Query Contrastive Supervision + Absent Rejection across ALL read stages!
            qa_stages = out_a.get("q_read_stages") or [out_a["q_read"]]
            qb_stages = out_b.get("q_read_stages") or [out_b["q_read"]]
            info_a_terms = []
            st_i = {"top1_acc": 0.0, "pos_cos": 0.0}
            for q_st in qa_stages:
                ia_s, st_i = model.retrieval_infonce_loss(
                    q_st[:, :-1], qy_a[:, kbs_a + 1 :], wk_a[wm_a], wt_a[wm_a],
                    q_doc_group=q_grp_a, doc_group=doc_grp_a, tau=16.0,
                )
                info_a_terms.append(ia_s)
            info_a = sum(info_a_terms) / float(max(len(info_a_terms), 1))
            info_b_terms = []
            for q_st in qb_stages:
                ib_s, _ = model.retrieval_infonce_loss(
                    q_st[:, :-1], qy_b[:, kbs_b + 1 :], wk_b[wm_b], wt_b[wm_b],
                    q_doc_group=q_grp_b, doc_group=doc_grp_b, tau=16.0,
                )
                info_b_terms.append(ib_s)
            info_b = sum(info_b_terms) / float(max(len(info_b_terms), 1))

            # Primary Counterfactual Margin: ans_A MUST have higher log-prob under KB_A than under KB_B!
            n_q = len(sub_a)
            out_a_under_b = model(
                qx_a[:n_q], qy_a[:n_q], attention_mask=qam_a[:n_q], kb_slice_start=kbs_a, kb_dropout=0.0,
                sparse_overlay=ov_b, exact_kv=ex_b, exact_tids=et_b,
                kb_source=("hybrid_copy" if use_exact else "both"),
            )
            lp_pos = _mean_answer_logp(out_a["logits"][:n_q], qy_a[:n_q])
            lp_neg = _mean_answer_logp(out_a_under_b["logits"], qy_a[:n_q])
            margin_loss = F.relu(float(args.swap_margin) - (lp_pos - lp_neg)).mean()

            recon = 0.5 * (model.per_token_val_recon_loss(wv_a, wt_a, wm_a) + model.per_token_val_recon_loss(wv_b, wt_b, wm_b))
            loss = (
                out_a["loss"] + out_b["loss"]
                + float(args.swap_weight) * margin_loss
                + float(args.infonce_weight) * 0.5 * (info_a + info_b)
                + 0.03 * (out_a["aux_loss"] + out_b["aux_loss"])
                + 0.50 * recon
            )
            last_ce = 0.5 * (float(out_a["loss"].detach()) + float(out_b["loss"].detach()))
            last_margin = float((lp_pos - lp_neg).detach().mean().item())
            last_top1 = st_i["top1_acc"]
            last_pcos = st_i["pos_cos"]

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
            c_eff = float(20.0 * torch.tanh(model.memory_token_reader.copy_scale.detach().float()).item())
            print(
                f"  [scoreboard] step {step+1}/{args.steps} | ce={last_ce:.3f} swap_gap={last_margin:+.2f} "
                f"top1={last_top1:.3f} pcos={last_pcos:.3f} cscale={c_eff:+.2f} skip={skipped} peak={pk:.1f}G | {ms:.1f} ms/step",
                flush=True,
            )

    _sync_device(device)
    step_ms = ((time.perf_counter() - t0) * 1000.0) / max(args.steps, 1)

    # Phase 2: Capacity Curve + Ceilings + Source Decomposition (blank / oracle / bm25 / exact / lattice / two_speed)
    model.eval()
    cap_sizes = [int(x.strip()) for x in args.capacity_sizes.split(",") if x.strip()]
    capacity_curve: dict[str, Any] = {}
    for n_cap in cap_sizes:
        ep_ev = build_counterfactual_episode(n_cap, n_absent=args.eval_queries // 2, seed=900000 + n_cap)
        eval_q = list(ep_ev.facts_a[: min(args.eval_queries, len(ep_ev.facts_a))])
        docs_all = [f.doc for f in ep_ev.facts_a]
        d_ids = _encode_docs_padded(tok, docs_all, device=device)
        t_ing = time.perf_counter()
        n_written = model.ingest_per_token_documents(d_ids, clear_first=True, batch_size=64)
        _sync_device(device)
        ing_s = time.perf_counter() - t_ing

        bm25 = BM25Index(docs_all)
        bm25_docs = [bm25.top1(f.prompt) for f in eval_q]
        oracle_docs = [f.doc for f in eval_q]

        r_blank = _score_facts_ar(model, tok, eval_q, device=device, blank_kb=True)
        r_oracle = _score_facts_ar(model, tok, eval_q, device=device, blank_kb=True, context_docs=oracle_docs)
        r_bm25 = _score_facts_ar(model, tok, eval_q, device=device, blank_kb=True, context_docs=bm25_docs)
        r_knn = _score_facts_ar(model, tok, eval_q, device=device, blank_kb=False, kb_source="knn_lm_copy")
        r_hyb = _score_facts_ar(model, tok, eval_q, device=device, blank_kb=False, kb_source="hybrid_copy")
        r_exact = _score_facts_ar(model, tok, eval_q, device=device, blank_kb=False, kb_source="exact_kv_only")
        r_lat = _score_facts_ar(model, tok, eval_q, device=device, blank_kb=False, kb_source="lattice_only")
        r_two = _score_facts_ar(model, tok, eval_q, device=device, blank_kb=False, kb_source="both")
        r_abs = _score_facts_ar(model, tok, ep_ev.absent, device=device, blank_kb=False, kb_source="hybrid_copy")

        # Strict Gold-Document Retrieval Recall@1 and Recall@K (zero wrong-doc token credit!)
        inp_r, lbl_r, am_r, kbs_r = _encode_qa_batch(tok, eval_q, device=device)
        with torch.no_grad(), _autocast_ctx(device, amp_dt):
            _, h_tap_r = model._encode_trunk_with_tap(inp_r, am_r)
            mq_r = model.mq_projector.encode_read_queries(h_tap_r, stage_idx=0, slice_start=kbs_r)
            pack_r = model.exact_kv_bank.lookup_target_and_doc_ids(mq_r[:, :-1], top_k=max(1, model.exact_kv_top_k))
        strict_rec = {"doc_hit_at_1": 0.0, "doc_tok_recall_at_1": 0.0, "doc_tok_recall_at_k": 0.0}
        if pack_r is not None and pack_r[1] is not None:
            rt_cpu = pack_r[0].cpu().tolist()
            rd_cpu = pack_r[1].cpu().tolist()
            gl_cpu = lbl_r[:, kbs_r + 1 :].cpu().tolist()
            tot_t = dh1 = dt1 = dtk = 0
            for bi in range(len(eval_q)):
                gold_doc = bi  # eval_q is facts_a[:M] matching doc_row_ids 0..M-1
                for tj in range(len(gl_cpu[bi])):
                    gt = int(gl_cpu[bi][tj])
                    if gt < 0 or gt == int(tok.eos_token_id):
                        continue
                    tot_t += 1
                    if rd_cpu[bi][tj][0] == gold_doc:
                        dh1 += 1
                        if rt_cpu[bi][tj][0] == gt:
                            dt1 += 1
                    if any(rd == gold_doc and rt == gt for rd, rt in zip(rd_cpu[bi][tj], rt_cpu[bi][tj], strict=False)):
                        dtk += 1
            strict_rec = {
                "doc_hit_at_1": round(dh1 / max(tot_t, 1), 4),
                "doc_tok_recall_at_1": round(dt1 / max(tot_t, 1), 4),
                "doc_tok_recall_at_k": round(dtk / max(tot_t, 1), 4),
            }

        capacity_curve[str(n_cap)] = {
            "n_facts": n_cap,
            "written_entries": n_written,
            "exact_bank_entries": len(model.exact_kv_bank),
            "ingest_s": round(ing_s, 3),
            "strict_doc_retrieval": strict_rec,
            "blank_kb": r_blank,
            "oracle_in_prompt": r_oracle,
            "bm25_rag_in_prompt": r_bm25,
            "hybrid_copy": r_hyb,
            "knn_lm_copy": r_knn,
            "exact_kv_only": r_exact,
            "lattice_only": r_lat,
            "two_speed": r_two,
            "abstention": r_abs,
            "lattice_delta_em": round(r_two["em"] - r_exact["em"], 4),
            "share_of_oracle_ceiling": round(r_hyb["em"] / max(r_oracle["em"], 1e-4), 4) if r_oracle["em"] > 0 else 0.0,
        }
        print(
            f"[scoreboard] N={n_cap:5d} | doc@1={strict_rec['doc_hit_at_1']:.3f} tok@1={strict_rec['doc_tok_recall_at_1']:.3f} | "
            f"blank={r_blank['em']:.3f} oracle={r_oracle['em']:.3f} | hybrid={r_hyb['em']:.3f} knn={r_knn['em']:.3f} "
            f"two_speed={r_two['em']:.3f} | abs={r_abs['em']:.3f}",
            flush=True,
        )

    # Phase 3: Counterfactual Swap-Following Test (Write Set A -> Swap KB to Set B -> Measure Swap-Follow vs Stale!)
    swap_ep = build_counterfactual_episode(args.swap_eval_facts, n_absent=0, seed=777777)
    swap_q_a = list(swap_ep.facts_a[: min(args.eval_queries, len(swap_ep.facts_a))])
    swap_q_b = list(swap_ep.facts_b[: min(args.eval_queries, len(swap_ep.facts_b))])
    model.ingest_per_token_documents(_encode_docs_padded(tok, [f.doc for f in swap_ep.facts_a], device=device), clear_first=True)
    before_two = _score_facts_ar(model, tok, swap_q_a, device=device, blank_kb=False, kb_source="both")
    before_hyb = _score_facts_ar(model, tok, swap_q_a, device=device, blank_kb=False, kb_source="hybrid_copy")
    before_knn = _score_facts_ar(model, tok, swap_q_a, device=device, blank_kb=False, kb_source="knn_lm_copy")
    before_lat = _score_facts_ar(model, tok, swap_q_a, device=device, blank_kb=False, kb_source="lattice_only")
    before_ex = _score_facts_ar(model, tok, swap_q_a, device=device, blank_kb=False, kb_source="exact_kv_only")

    model.ingest_per_token_documents(_encode_docs_padded(tok, [f.doc for f in swap_ep.facts_b], device=device), clear_first=True)
    after_two = _score_facts_ar(model, tok, swap_q_b, device=device, blank_kb=False, kb_source="both", alt_answers=[f.answer for f in swap_q_a])
    after_hyb = _score_facts_ar(model, tok, swap_q_b, device=device, blank_kb=False, kb_source="hybrid_copy", alt_answers=[f.answer for f in swap_q_a])
    after_knn = _score_facts_ar(model, tok, swap_q_b, device=device, blank_kb=False, kb_source="knn_lm_copy", alt_answers=[f.answer for f in swap_q_a])
    after_lat = _score_facts_ar(model, tok, swap_q_b, device=device, blank_kb=False, kb_source="lattice_only", alt_answers=[f.answer for f in swap_q_a])
    after_ex = _score_facts_ar(model, tok, swap_q_b, device=device, blank_kb=False, kb_source="exact_kv_only", alt_answers=[f.answer for f in swap_q_a])
    swap_report = {
        "n_facts": args.swap_eval_facts,
        "set_a_before": {"hybrid_copy": before_hyb, "two_speed": before_two, "knn_lm_copy": before_knn, "exact_kv_only": before_ex, "lattice_only": before_lat},
        "set_b_swapped_after": {"hybrid_copy": after_hyb, "two_speed": after_two, "knn_lm_copy": after_knn, "exact_kv_only": after_ex, "lattice_only": after_lat},
    }
    print(
        f"[scoreboard] SWAP (N={args.swap_eval_facts}): hybrid {before_hyb['em']:.3f} -> follow={after_hyb['em']:.3f} (stale={after_hyb['stale_em']:.3f}) | "
        f"knn {before_knn['em']:.3f} -> follow={after_knn['em']:.3f} (stale={after_knn['stale_em']:.3f}) | "
        f"two_speed {before_two['em']:.3f} -> follow={after_two['em']:.3f}",
        flush=True,
    )

    # Phase 4: Interference Retention Curve (Write 32 target facts, then append D distractors without clearing!)
    base_ep = build_counterfactual_episode(args.eval_queries, n_absent=0, seed=888888)
    base_q = list(base_ep.facts_a)
    model.ingest_per_token_documents(_encode_docs_padded(tok, [f.doc for f in base_q], device=device), clear_first=True)
    dist_steps = [int(x.strip()) for x in args.interference_distractors.split(",") if x.strip()]
    interference: dict[str, Any] = {}
    cum_d = 0
    for d_target in sorted(dist_steps):
        add_n = max(0, d_target - cum_d)
        if add_n > 0:
            dist_ep = build_counterfactual_episode(add_n, n_absent=0, seed=889000 + d_target, include_overrides=False)
            model.ingest_per_token_documents(_encode_docs_padded(tok, [f.doc for f in dist_ep.facts_a], device=device), clear_first=False, batch_size=64)
            cum_d += add_n
        i_hyb = _score_facts_ar(model, tok, base_q, device=device, blank_kb=False, kb_source="hybrid_copy")
        i_knn = _score_facts_ar(model, tok, base_q, device=device, blank_kb=False, kb_source="knn_lm_copy")
        i_two = _score_facts_ar(model, tok, base_q, device=device, blank_kb=False, kb_source="both")
        interference[str(cum_d)] = {"distractors_appended": cum_d, "hybrid_copy": i_hyb, "knn_lm_copy": i_knn, "two_speed": i_two}
        print(f"[scoreboard] INTERFERENCE (+{cum_d:5d} distractors): hybrid={i_hyb['em']:.3f} knn={i_knn['em']:.3f} two_speed={i_two['em']:.3f}", flush=True)

    # Phase 5: Lifelong Fact Updates & Contradiction Resolution (write 50 facts -> overwrite 25 -> keep 25 intact!)
    upd_ep = build_counterfactual_episode(50, n_absent=0, seed=991122)
    n_upd = 25
    model.ingest_per_token_documents(_encode_docs_padded(tok, [f.doc for f in upd_ep.facts_a], device=device), clear_first=True)
    # Append superseding updates for facts 0..24 with overwrite=True (no wipe!)
    model.ingest_per_token_documents(
        _encode_docs_padded(tok, [f.doc for f in upd_ep.facts_b[:n_upd]], device=device),
        clear_first=False,
        overwrite=True,
        overwrite_cos_threshold=0.92,
    )
    upd_new = _score_facts_ar(
        model, tok, upd_ep.facts_b[:n_upd], device=device, blank_kb=False, kb_source="hybrid_copy",
        alt_answers=[f.answer for f in upd_ep.facts_a[:n_upd]],
    )
    upd_keep = _score_facts_ar(
        model, tok, upd_ep.facts_a[n_upd:], device=device, blank_kb=False, kb_source="hybrid_copy",
    )
    lifelong_updates = {
        "total_facts": 50,
        "updated_facts": n_upd,
        "updated_hybrid_copy": upd_new,
        "unchanged_hybrid_copy": upd_keep,
    }
    print(
        f"[scoreboard] LIFELONG UPDATES (25/50 overwritten): new_em={upd_new['em']:.3f} "
        f"stale_em={upd_new['stale_em']:.3f} | unchanged_retained_em={upd_keep['em']:.3f}",
        flush=True,
    )

    # Phase 6: Multi-Session Majority Preference Aggregation (12 noisy sessions/user: 9 majority + 3 exceptions)
    agg_rng = random.Random(424242)
    agg_docs: list[str] = []
    agg_facts: list[CounterfactualFact] = []
    for u_i in range(24):
        ent = _make_entity(agg_rng, 50000 + u_i)
        attr = _ATTRS[u_i % len(_ATTRS)]
        maj_code = _make_code(agg_rng, 60000 + u_i)
        user_logs: list[str] = []
        for s_i in range(12):
            code_i = maj_code if s_i < 9 else _make_code(agg_rng, 70000 + u_i * 16 + s_i)
            user_logs.append(f"Record: The {attr} for {ent} is {code_i}")
        agg_rng.shuffle(user_logs)
        agg_docs.extend(user_logs)
        agg_facts.append(
            CounterfactualFact(
                fact_id=f"agg{u_i}",
                doc=user_logs[0],
                prompt=f"Question: What is the {attr} for {ent}?\nAnswer:",
                answer=maj_code,
                kind="vault",
            )
        )
    model.ingest_per_token_documents(_encode_docs_padded(tok, agg_docs, device=device), clear_first=True, batch_size=64)
    agg_bm25 = BM25Index(agg_docs)
    agg_r_bm25 = _score_facts_ar(model, tok, agg_facts, device=device, blank_kb=True, context_docs=[agg_bm25.top1(f.prompt) for f in agg_facts])
    agg_r_hyb = _score_facts_ar(model, tok, agg_facts, device=device, blank_kb=False, kb_source="hybrid_copy")
    agg_r_knn = _score_facts_ar(model, tok, agg_facts, device=device, blank_kb=False, kb_source="knn_lm_copy")
    agg_r_two = _score_facts_ar(model, tok, agg_facts, device=device, blank_kb=False, kb_source="both")
    multi_session_agg = {
        "n_users": 24,
        "sessions_per_user": 12,
        "majority_ratio": 0.75,
        "bm25_top1_in_prompt": agg_r_bm25,
        "hybrid_copy": agg_r_hyb,
        "knn_lm_copy": agg_r_knn,
        "two_speed": agg_r_two,
    }
    print(
        f"[scoreboard] MULTI-SESSION AGG (24 users x 12 noisy sessions, 75% majority): "
        f"bm25_top1={agg_r_bm25['em']:.3f} | hybrid={agg_r_hyb['em']:.3f} knn={agg_r_knn['em']:.3f} two_speed={agg_r_two['em']:.3f}",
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
            "seed": args.seed,
            "read_stages": args.read_stages,
            "exact_kv_top_k": args.exact_kv_top_k,
            "hybrid_copy_gate": {
                "feat_w": [round(float(x), 4) for x in model.hybrid_copy_gate.feat_w.detach().cpu().tolist()],
                "bias": round(float(model.hybrid_copy_gate.bias.detach().item()), 4),
                "temperature": round(float(model.hybrid_copy_gate.temperature.detach().item()), 3),
            },
        },
        "capacity_curve": capacity_curve,
        "counterfactual_swap": swap_report,
        "interference_retention": interference,
        "lifelong_updates": lifelong_updates,
        "multi_session_aggregation": multi_session_agg,
    }
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[scoreboard] Wrote JSON report to {p}", flush=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Counterfactual Reliance, Write-Then-Read & Capacity Curve Scoreboard")
    ap.add_argument("--model-id", default=OLMICRO_MODEL_ID)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cuda-memory-gb", type=float, default=None)
    ap.add_argument("--mem-depths", default="2,3,4,5,6,7,8")
    ap.add_argument("--key-dim", type=int, default=512)
    ap.add_argument("--value-dim", type=int, default=2048)
    ap.add_argument("--mem-dtype", default="int4")
    ap.add_argument("--num-paths", type=int, default=16)
    ap.add_argument("--scratchpad-dim", type=int, default=256)
    ap.add_argument("--walker-ffn-mult", type=float, default=1.0)
    ap.add_argument("--num-queries", type=int, default=4)
    ap.add_argument("--num-kv-prefix-tokens", type=int, default=8)
    ap.add_argument("--channel-context-dim", type=int, default=512)
    ap.add_argument("--hyper-lora-rank", type=int, default=16)
    ap.add_argument("--channel-dropout", type=float, default=0.15)
    ap.add_argument("--read-stages", type=int, default=1)
    ap.add_argument("--kv-salience-top-k", type=int, default=0)
    ap.add_argument("--exact-kv-top-k", type=int, default=32)
    ap.add_argument("--exact-kv-dropout", type=float, default=0.35)
    ap.add_argument("--unfreeze-mode", default="upper", choices=("none", "upper", "all"))
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--backbone-lr-scale", type=float, default=0.08)
    ap.add_argument("--swap-margin", type=float, default=2.0)
    ap.add_argument("--swap-weight", type=float, default=1.0)
    ap.add_argument("--infonce-weight", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--eval-queries", type=int, default=32)
    ap.add_argument("--swap-eval-facts", type=int, default=50)
    ap.add_argument("--capacity-sizes", default="10,50,200,1000,5000")
    ap.add_argument("--interference-distractors", default="0,100,500,2000")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default="")
    return ap


def main() -> None:
    run_kb_scoreboard(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
