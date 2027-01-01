"""Complete 5-part iteration & showcase runner for ``werg/lattice-memory``.

Usage examples:
  # Default ~60-90s live GPU showcase (tiny 2026 NanoChat backbone + 4-channel NanoLattice)
  python -m bench.run_showcase --preset tiny --device cuda --steps 300 --out-json /tmp/showcase.json

  # Fast CPU smoke (~15s)
  python -m bench.run_showcase --preset micro --device cpu --steps 60

  # Scale external lattice memory to 1B+ parameters (735,454 nodes x 1536 dim in INT4 = ~565 MB!)
  python -m bench.run_showcase --preset tiny --device cuda --mem-depths 2,3,4,5,6,7,8 \
      --value-dim 1536 --mem-dtype int4 --steps 200

  # Optional Real-Text LM mode (ClimbMix / FineWeb / WikiText plain text or .npy/.bin/.pt shard)
  python -m bench.run_showcase --preset tiny --device cuda --text-file /path/to/shard.txt --steps 200
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from bench.baselines import (
    ALL_KB_CHANNELS,
    BaseBenchModel,
    EngramBaseline,
    NanoLatticeModel,
    NoKBModel,
    ProductKeyBaseline,
)
from bench.nano_lm import (
    PRESETS,
    NanoLMConfig,
    build_muon_adamw,
    trapezoidal_lr_scale,
)
from bench.tasks import FactItem, MultiDomainBenchmark
from bench.text_shards import HF_DATASET_PRESETS, RealTextShardBenchmark, fetch_hf_text_shard
from lattice_memory import (
    LatticeConfig,
    ResidualLatticeMerger,
    SparseNodeRMSUpdater,
    merge_mass_weighted,
    merge_memories,
)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _autocast_ctx(device: torch.device, dtype: torch.dtype) -> Any:
    if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16):
        return torch.amp.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def _parse_depths(raw: str) -> tuple[int, ...]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Empty --mem-depths: {raw!r}")
    return tuple(sorted(set(vals)))


def _normalize_mem_dtype(raw: str) -> str:
    m = {
        "fp32": "float32",
        "float32": "float32",
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
        "fp16": "float16",
        "float16": "float16",
        "int8": "int8",
        "int4": "int4",
    }
    key = raw.strip().lower()
    if key not in m:
        raise ValueError(f"Unsupported --mem-dtype {raw!r}; choose from fp32, bf16, fp16, int8, int4")
    return m[key]


def _resolve_device(raw: str) -> torch.device:
    if raw == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(raw)


def _fmt_params(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.2f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}K"
    return str(n)


@torch.no_grad()
def evaluate_queries(
    model: BaseBenchModel,
    bench: MultiDomainBenchmark,
    facts: Sequence[FactItem],
    *,
    style: str,
    device: torch.device,
    batch_size: int = 64,
    blank_kb: bool = False,
    swap_kb: bool = False,
    disabled_channels: Sequence[str] | None = None,
    measure_latency: bool = False,
) -> dict[str, float]:
    """Evaluate answer-span factual NLL, token accuracy, exact-match answer accuracy, and latency."""
    was_training = model.training
    model.eval()
    try:
        inp_all, tgt_all = bench.encode_queries(facts, style=style, device=device)
        total_loss = 0.0
        total_toks = 0
        correct_toks = 0
        exact_hits = 0
        total_seqs = inp_all.shape[0]
        total_eval_tokens = int(inp_all.numel())

        # Warmup pass for clean GPU latency timing
        if measure_latency and total_seqs > 0:
            _ = model(
                inp_all[: min(batch_size, total_seqs)],
                blank_kb=blank_kb,
                swap_kb=swap_kb,
                disabled_channels=disabled_channels,
            )
            _sync_device(device)

        t0 = time.perf_counter()
        amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
        for start in range(0, total_seqs, batch_size):
            end = min(start + batch_size, total_seqs)
            x = inp_all[start:end]
            y = tgt_all[start:end]
            with _autocast_ctx(device, amp_dt):
                out = model(x, blank_kb=blank_kb, swap_kb=swap_kb, disabled_channels=disabled_channels)
            logits = out.logits.float()
            mask = y != -100
            if bool(mask.any().item()):
                ce = F.cross_entropy(logits[mask], y[mask], reduction="sum")
                total_loss += float(ce.item())
                preds = logits.argmax(dim=-1)
                tok_ok = (preds == y) & mask
                correct_toks += int(tok_ok.sum().item())
                total_toks += int(mask.sum().item())
                # Exact match across all answer tokens of each sequence
                per_seq_ok = ((preds == y) | (~mask)).all(dim=-1)
                exact_hits += int(per_seq_ok.sum().item())
        _sync_device(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        nll = total_loss / max(total_toks, 1)
        tok_acc = correct_toks / max(total_toks, 1)
        em_acc = exact_hits / max(total_seqs, 1)
        ms_per_tok = elapsed_ms / max(total_eval_tokens, 1)
        return {
            "nll": round(nll, 4),
            "tok_acc": round(tok_acc, 4),
            "exact_acc": round(em_acc, 4),
            "ms_per_tok": round(ms_per_tok, 5),
        }
    finally:
        if was_training:
            model.train()


def _key_alignment_loss(
    multi_q: torch.Tensor,  # (B, T, Q, key_dim)
    targets: torch.Tensor,  # (B, T)
    write_keys: torch.Tensor,  # (B, key_dim) or (B, Q, key_dim)
    *,
    temperature: float = 0.08,
) -> torch.Tensor:
    """Dual-encoder InfoNCE + direct cosine pull aligning query read-keys tightly to source write-keys.

    InfoNCE separates distinct entities (``cos_neg -> 0``) while the direct ``1 - cos`` pull drives
    matched query/source keys to ``cos > 0.96`` so curved walks hit the exact fine-level nodes on
    exact, paraphrased, and zero-retrain hot-swapped facts!
    """
    ans_mask = targets != -100  # (B, T)
    if not bool(ans_mask.any().item()):
        return write_keys.new_zeros(())
    b_idx, t_idx = torch.nonzero(ans_mask, as_tuple=True)
    m_f = ans_mask.float()
    denom = m_f.sum(dim=1, keepdim=True).clamp(min=1.0)

    wk0 = write_keys[:, 0, :] if write_keys.ndim == 3 else write_keys  # (B, D)
    wk = F.normalize(wk0.float(), dim=-1, eps=1e-6)  # (B, D)
    q0_all = F.normalize(multi_q[:, :, 0, :].float(), dim=-1, eps=1e-6)  # (B, T, D)
    q0_ans = q0_all[b_idx, t_idx]  # (M, D)

    # 1. Symmetric InfoNCE for sharp cross-entity separation
    loss_q2k = F.cross_entropy((q0_ans @ wk.T) / float(temperature), b_idx)
    q0_pool = F.normalize((q0_all * m_f.unsqueeze(-1)).sum(dim=1) / denom, dim=-1, eps=1e-6)
    labels = torch.arange(wk.shape[0], device=wk.device)
    loss_k2q = F.cross_entropy(((q0_pool @ wk.T) / float(temperature)).T, labels)

    # 2. Direct cosine pull driving matched cos(q0, wk) -> ~0.98+ (critical for d=5,6 vertex overlap!)
    cos_pos = (q0_ans * wk[b_idx]).sum(dim=-1)
    loss_pull = (1.0 - cos_pos).mean()

    # 3. Soft neighborhood tether on auxiliary queries q_1..q_{Q-1} so they probe near the fact
    aux_pull = wk.new_zeros(())
    if multi_q.shape[2] > 1:
        q_aux = F.normalize(multi_q[:, :, 1:, :].float(), dim=-1, eps=1e-6)[b_idx, t_idx]  # (M, Q-1, D)
        aux_pull = (1.0 - (q_aux * wk[b_idx].unsqueeze(1)).sum(dim=-1)).mean()

    return 0.5 * (loss_q2k + loss_k2q) + 2.5 * loss_pull + 0.15 * aux_pull


def train_baseline_model(
    model: BaseBenchModel,
    bench: MultiDomainBenchmark,
    *,
    steps: int,
    batch_size: int,
    muon_lr: float,
    adamw_lr: float,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    """Train NoKB / Engram / ProductKey fairly on source documents + training query-answer pairs."""
    rng = random.Random(seed)
    model.to(device)
    model.train()
    opt = build_muon_adamw(model, muon_lr=muon_lr, adamw_lr=adamw_lr, weight_decay=0.01)
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    facts = bench.train_facts
    n_facts = len(facts)

        # Pre-encode ALL source documents (including both hop-1 & hop-2 multihop docs!) for fair baseline training
    all_doc_inp, all_doc_tgt = bench.encode_lm_documents(facts, device=device)
    n_lm_docs = int(all_doc_inp.shape[0])

    _sync_device(device)
    t_start = time.perf_counter()
    last_loss = 0.0
    for step in range(steps):
        opt.set_lr_scale(trapezoidal_lr_scale(step, steps))
        idx = [rng.randrange(n_facts) for _ in range(batch_size)]
        batch_facts = [facts[i] for i in idx]
        q_inp, q_tgt = bench.encode_queries(batch_facts, style="train_mix", rng=rng, device=device)
        d_idx = [rng.randrange(n_lm_docs) for _ in range(batch_size)]
        idx_t = torch.tensor(d_idx, dtype=torch.long, device=device)
        d_inp = all_doc_inp[idx_t]
        d_tgt = all_doc_tgt[idx_t]

        opt.zero_grad()
        with _autocast_ctx(device, amp_dt):
            out_q = model(q_inp, q_tgt)
            out_d = model(d_inp, d_tgt)
            assert out_q.loss is not None and out_d.loss is not None
            loss = out_q.loss + 0.35 * out_d.loss
        loss.backward()
        opt.clip_grad_norm_(1.0)
        opt.step()
        last_loss = float(out_q.loss.detach().item())

    _sync_device(device)
    step_ms = ((time.perf_counter() - t_start) * 1000.0) / max(steps, 1)
    return {"final_train_loss": round(last_loss, 4), "step_ms": round(step_ms, 2)}


def _large_scale_writer_catchup(
    model: NanoLatticeModel,
    doc_ids: torch.Tensor,
    cue_pos: torch.Tensor,
    end_pos: torch.Tensor,
    *,
    pad_id: int,
    steps: int = 12,
    sample_n: int = 128,
) -> None:
    """In-loop Phase 2 data-only Seesaw catch-up for 1B+ memory tables (zero dense clone!)."""
    n_total = doc_ids.shape[0]
    n_sub = min(n_total, int(sample_n))
    perm = torch.randperm(n_total, device=doc_ids.device)[:n_sub]
    d_sub, c_sub, e_sub = doc_ids[perm], cue_pos[perm], end_pos[perm]
    with torch.no_grad():
        h_cue, h_full = model.extract_source_spans(d_sub, c_sub, e_sub, pad_id=pad_id, detach_backbone=True)
        h_cue = h_cue.detach()
        h_full = h_full.detach()
        probe_k, _ = model.source_writer(h_cue, h_full, mq_projector=model.mq_projector)
        target_v = model.memory.read(probe_k).values.detach().float()
    saved_req = {n: p.requires_grad for n, p in model.source_writer.named_parameters()}
    for p in model.source_writer.parameters():
        p.requires_grad_(True)
    w_opt = torch.optim.AdamW(model.source_writer.parameters(), lr=5e-3, weight_decay=0.0)
    was_train = model.source_writer.training
    model.source_writer.train()
    try:
        for _ in range(max(1, int(steps))):
            w_opt.zero_grad()
            k_w, v_w = model.source_writer(h_cue, h_full, mq_projector=model.mq_projector)
            loss = F.mse_loss(v_w.float(), target_v) + 2.0 * F.mse_loss(k_w.float(), probe_k.detach().float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.source_writer.parameters(), 1.0)
            w_opt.step()
    finally:
        if not was_train:
            model.source_writer.eval()
        for n, p in model.source_writer.named_parameters():
            p.requires_grad_(saved_req[n])


def train_nanolattice_model(
    model: NanoLatticeModel,
    bench: MultiDomainBenchmark,
    *,
    steps: int,
    batch_size: int,
    muon_lr: float,
    adamw_lr: float,
    device: torch.device,
    seed: int,
    kb_dropout: float = 0.15,
    empty_call_prob: float = 0.15,
    swap_prob: float = 0.25,
    swap_margin: float = 2.5,
    grad_accum: int = 1,
    rebuild_every: int = 40,
    disabled_channels: Sequence[str] | None = None,
) -> dict[str, float]:
    """Train NanoLattice with ALL KB bells & whistles (5 channels, KB dropout, fact_swap, blank abstention, Muon)."""
    rng = random.Random(seed)
    model.to(device)
    model.train()
    opt = build_muon_adamw(model, muon_lr=muon_lr, adamw_lr=adamw_lr, weight_decay=0.01)
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    facts = bench.train_facts
    n_facts = len(facts)
    accum = max(1, int(grad_accum))

    # Pre-encode primary docs (1:1 with facts for aligned write-key supervision) AND expanded docs (with 2-doc multihop hop-2 rules!)
    all_doc_ids, all_cue_pos, all_end_pos = bench.encode_documents(facts, device=device, expand_multihop=False)
    exp_doc_ids, exp_cue_pos, exp_end_pos = bench.encode_documents(facts, device=device, expand_multihop=True)
    n_exp_docs = int(exp_doc_ids.shape[0])
    # Extra hop-2 guild-rule docs (always included as background/episodic context for 2-doc multihop!)
    hop2_only_facts = [f for f in facts if f.domain == "multihop"]
    if hop2_only_facts:
        h2_docs = []
        seen_h2: set[str] = set()
        for f in hop2_only_facts:
            d2 = f.source_documents()[1]
            if d2 not in seen_h2:
                seen_h2.add(d2)
                h2_docs.append(d2)
        h2_seqs = [bench.tokenizer.encode(s, add_bos=True, add_eos=True) for s in h2_docs]
        h2_max = max(len(s) for s in h2_seqs)
        h2_ids = torch.full((len(h2_seqs), h2_max), bench.tokenizer.pad_id, dtype=torch.long)
        h2_cues: list[int] = []
        h2_ends: list[int] = []
        for i, s in enumerate(h2_seqs):
            h2_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            c_idx = max(1, int(len(s) * 0.65))
            for j in range(len(s) - 1):
                if s[j] == bench._val_tok_id and s[j + 1] == bench._colon_tok_id:
                    c_idx = j + 1
                    break
            h2_cues.append(c_idx)
            h2_ends.append(len(s) - 1)
        hop2_ids = h2_ids.to(device)
        hop2_cue = torch.tensor(h2_cues, dtype=torch.long, device=device)
        hop2_end = torch.tensor(h2_ends, dtype=torch.long, device=device)
    else:
        hop2_ids = hop2_cue = hop2_end = None
    pad_id = bench.tokenizer.pad_id

    # Large-scale mode (e.g. 100M-100B+ params / mmap): ZERO full dense fp32 episodic tables!
    # Keep the backing 100M-100B+ table blank during episodic steps so O(U) differentiable SparseLatticeOverlay
    # has ZERO stale random-init dilution and exact parity with write_functional — while routing through the
    # full 100M-100B+ coordinate lattice! (Full corpus ingestion happens cleanly via write_two_pass at eval/Seesaw.)
    large_scale_mode = (
        model.memory.config.total_value_params() > 64_000_000
        or bool(model.memory._mmap_tables)
    )
    if large_scale_mode:
        model.memory.clear()

    # Pre-encode source-document LM pairs (same blank-KB LM signal as baselines, keeps backbone tokens sharp!)
    all_doc_inp = exp_doc_ids[:, :-1]
    all_doc_tgt = exp_doc_ids[:, 1:].clone()
    all_doc_tgt[all_doc_tgt == pad_id] = -100

    _sync_device(device)
    t_start = time.perf_counter()
    last_loss = 0.0
    distractor_n = min(32, max(0, n_facts - batch_size))

    for step in range(steps):
        lr_scale = trapezoidal_lr_scale(step, steps)
        opt.set_lr_scale(lr_scale)

        opt.zero_grad()
        step_loss_sum = 0.0

        for _micro in range(accum):
            # Sample unique batch facts so InfoNCE alignment & fact_swap always pair distinct entities
            idx = rng.sample(range(n_facts), min(batch_size, n_facts))
            batch_facts = [facts[i] for i in idx]
            idx_t = torch.tensor(idx, dtype=torch.long, device=device)
            b_doc_ids = all_doc_ids[idx_t]
            b_cue = all_cue_pos[idx_t]
            b_end = all_end_pos[idx_t]

            q_inp, q_tgt = bench.encode_queries(batch_facts, style="train_mix", rng=rng, device=device)

            with _autocast_ctx(device, amp_dt):
                # Sample fresh extra distractors from train_facts into the episodic lattice so routing stays sharp
                if distractor_n > 0:
                    idx_set = set(idx)
                    pool = [j for j in range(n_facts) if j not in idx_set]
                    d_idx = rng.sample(pool, min(distractor_n, len(pool)))
                    d_t = torch.tensor(d_idx, dtype=torch.long, device=device)
                    dist_ids, dist_cue, dist_end = all_doc_ids[d_t], all_cue_pos[d_t], all_end_pos[d_t]
                else:
                    dist_ids = dist_cue = dist_end = None

                if not large_scale_mode:
                    # Differentiable episodic lattice write from raw source documents (+ hop-2 guild rules!)
                    base_st = model.memory.blank_state(device=device, dtype=torch.float32)
                    if dist_ids is not None:
                        with torch.no_grad():
                            dk, dv = model.encode_source_kv(dist_ids, dist_cue, dist_end, pad_id=pad_id)
                        base_st = model.memory.write_functional(dk, dv, state=base_st, differentiable=False)
                    if hop2_ids is not None:
                        with torch.no_grad():
                            hk, hv = model.encode_source_kv(hop2_ids, hop2_cue, hop2_end, pad_id=pad_id)
                        base_st = model.memory.write_functional(hk, hv, state=base_st, differentiable=False)
                    w_keys, w_vals = model.encode_source_kv(b_doc_ids, b_cue, b_end, pad_id=pad_id)
                    ep_state = model.memory.write_functional(w_keys, w_vals, state=base_st, differentiable=True)
                    ep_overlay = None
                else:
                    # Pure O(U) differentiable SparseLatticeOverlay over the blank 100M-100B+ table:
                    # Zero stale background dilution, includes fresh detached distractors + hop-2 rules!
                    k_parts: list[torch.Tensor] = []
                    v_parts: list[torch.Tensor] = []
                    if dist_ids is not None:
                        with torch.no_grad():
                            dk, dv = model.encode_source_kv(dist_ids, dist_cue, dist_end, pad_id=pad_id)
                        k_parts.append(dk.detach())
                        v_parts.append(dv.detach())
                    if hop2_ids is not None:
                        with torch.no_grad():
                            hk, hv = model.encode_source_kv(hop2_ids, hop2_cue, hop2_end, pad_id=pad_id)
                        k_parts.append(hk.detach())
                        v_parts.append(hv.detach())
                    w_keys, w_vals = model.encode_source_kv(b_doc_ids, b_cue, b_end, pad_id=pad_id)
                    k_parts.append(w_keys)
                    v_parts.append(w_vals)
                    all_k_ov = torch.cat(k_parts, dim=0)
                    all_v_ov = torch.cat(v_parts, dim=0)
                    ep_state = None
                    ep_overlay = model.memory.write_sparse_overlay(all_k_ov, all_v_ov, differentiable=True)

                out_main = model(
                    q_inp,
                    q_tgt,
                    kb_dropout=kb_dropout,
                    blank_kb=False,
                    swap_kb=False,
                    kb_state=ep_state,
                    sparse_overlay=ep_overlay,
                    disabled_channels=disabled_channels,
                )
                assert out_main.loss is not None
                loss_total = out_main.loss + 0.03 * out_main.aux_loss

                # Balanced blank-KB source-doc LM loss (same token/grammar signal as dense baselines!)
                d_lm_idx = [rng.randrange(n_exp_docs) for _ in range(batch_size)]
                d_lm_t = torch.tensor(d_lm_idx, dtype=torch.long, device=device)
                out_doc_lm = model(all_doc_inp[d_lm_t], all_doc_tgt[d_lm_t], blank_kb=True, disabled_channels=disabled_channels)
                assert out_doc_lm.loss is not None
                loss_total = loss_total + 0.25 * out_doc_lm.loss

                # Cross-key walk separation (gentle weight so primary LM gradient is never starved!)
                if w_keys.shape[0] > 1:
                    wk_flat = w_keys.reshape(-1, model.lattice_config.key_dim)
                    w_walks = model.memory.router(wk_flat)  # (B, P, L, k)
                    w_vec = F.normalize(w_walks.reshape(w_walks.shape[0], -1), dim=-1, eps=1e-6)
                    gram_w = w_vec @ w_vec.T
                    eye_w = torch.eye(gram_w.shape[0], device=gram_w.device, dtype=gram_w.dtype)
                    loss_walk_sep = ((gram_w * (1.0 - eye_w)) ** 2).mean()
                    loss_total = loss_total + 0.12 * loss_walk_sep

                # Dual-encoder write-key / read-key alignment (reuses multi_q -> zero extra backbone pass!)
                multi_q_t = out_main.extras.get("multi_q")
                if multi_q_t is not None:
                    loss_align = _key_alignment_loss(multi_q_t, q_tgt, w_keys)
                    loss_total = loss_total + 0.20 * loss_align

                # Value-space self-supervised token preservation + anti-collapse uniformity
                if w_vals.shape[0] > 1:
                    loss_val_recon = model.value_span_recon_loss(w_vals, b_doc_ids, b_cue)
                    wv_base = w_vals[:, 0, :] if w_vals.ndim == 3 else w_vals
                    wv_u = F.normalize(wv_base.float(), dim=-1, eps=1e-6)
                    gram_v = wv_u @ wv_u.T
                    eye_v = torch.eye(gram_v.shape[0], device=gram_v.device, dtype=gram_v.dtype)
                    loss_val_div = ((gram_v - eye_v) ** 2).mean()
                    loss_total = loss_total + 0.18 * loss_val_recon + 0.05 * loss_val_div

                # Counterfactual fact_swap margin loss (forces genuine content-specific memory reading!)
                if swap_prob > 0.0 and rng.random() < swap_prob:
                    out_swap = model(
                        q_inp,
                        q_tgt,
                        blank_kb=False,
                        swap_kb=True,
                        kb_state=ep_state,
                        sparse_overlay=ep_overlay,
                        disabled_channels=disabled_channels,
                    )
                    assert out_swap.loss is not None
                    swap_margin_loss = F.relu(float(swap_margin) - (out_swap.loss - out_main.loss.detach()))
                    loss_total = loss_total + 0.20 * swap_margin_loss

                # Blank-KB abstention training (empty_call_prob: keeps base LM well-calibrated at 0 -> 0!)
                if empty_call_prob > 0.0 and rng.random() < empty_call_prob:
                    out_blank = model(q_inp, q_tgt, blank_kb=True, disabled_channels=disabled_channels)
                    assert out_blank.loss is not None
                    loss_total = loss_total + 0.10 * out_blank.loss

            (loss_total / float(accum)).backward()
            step_loss_sum += float(out_main.loss.detach().item())

        opt.clip_grad_norm_(2.0)
        opt.step()
        last_loss = step_loss_sum / float(accum)
        if (step + 1) % max(1, steps // 5) == 0 or (step + 1) == steps:
            elapsed_s = time.perf_counter() - t_start
            print(
                f"  [NanoLattice] step {step + 1}/{steps} | loss={last_loss:.4f} | "
                f"{(elapsed_s * 1000.0) / (step + 1):.1f} ms/step",
                flush=True,
            )

    _sync_device(device)
    step_ms = ((time.perf_counter() - t_start) * 1000.0) / max(steps, 1)
    return {"final_train_loss": round(last_loss, 4), "step_ms": round(step_ms, 2), "large_scale_mode": large_scale_mode}


def run_channel_ablation(
    model: NanoLatticeModel,
    bench: MultiDomainBenchmark,
    facts: Sequence[FactItem],
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Zero-retrain leave-one-channel-out ablation + live per-channel activation norms across all 5 channels."""
    all_on = evaluate_queries(model, bench, facts, style="paraphrase_eval", device=device)
    # Measure live per-channel peak norms on a populated batch
    model.eval()
    with torch.no_grad():
        sample_inp, _ = bench.encode_queries(facts[: min(16, len(facts))], style="paraphrase_eval", device=device)
        out_live = model(sample_inp, blank_kb=False)
        live_norms = {
            k: round(float(v.item()), 4)
            for k, v in out_live.extras.items()
            if k.endswith("_norm")
        }

    leave_one_out: dict[str, Any] = {}
    single_channel_only: dict[str, Any] = {}
    for ch in ALL_KB_CHANNELS:
        res = evaluate_queries(
            model, bench, facts, style="paraphrase_eval", device=device, disabled_channels=(ch,)
        )
        leave_one_out[ch] = {
            **res,
            "nll_delta_when_dropped": round(res["nll"] - all_on["nll"], 4),
            "em_delta_when_dropped": round(res["exact_acc"] - all_on["exact_acc"], 4),
        }
        other = tuple(c for c in ALL_KB_CHANNELS if c != ch)
        res_only = evaluate_queries(
            model, bench, facts, style="paraphrase_eval", device=device, disabled_channels=other
        )
        single_channel_only[ch] = res_only
    return {
        "all_5_channels": all_on,
        "live_channel_norms": live_norms,
        "leave_one_out": leave_one_out,
        "single_channel_only": single_channel_only,
    }


def run_counterfactual_and_blank_check(
    model: NanoLatticeModel,
    bench: MultiDomainBenchmark,
    facts: Sequence[FactItem],
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Part 3: Verify Matched vs Swapped vs Blank KB NLL + exact 0 -> 0 across all 5 channels."""
    doc_ids, cue_pos, end_pos = bench.encode_documents(facts, device=device)
    model.ingest_documents(doc_ids, cue_pos, end_pos, pad_id=bench.tokenizer.pad_id, clear_first=True)

    matched = evaluate_queries(model, bench, facts, style="paraphrase_eval", device=device, blank_kb=False, swap_kb=False)
    swapped = evaluate_queries(model, bench, facts, style="paraphrase_eval", device=device, blank_kb=False, swap_kb=True)
    blank = evaluate_queries(model, bench, facts, style="paraphrase_eval", device=device, blank_kb=True, swap_kb=False)

    # Exact bit-level 0 -> 0 check across all 5 injection channels on blank KB
    model.eval()
    with torch.no_grad():
        sample_inp, _ = bench.encode_queries(facts[: min(8, len(facts))], style="exact", device=device)
        out_blank = model(sample_inp, blank_kb=True)
        out_raw_bb = model.backbone(sample_inp)
        max_logit_diff = float((out_blank.logits.float() - out_raw_bb.float()).abs().max().item())
        norm_vals = [float(v.item()) for k, v in out_blank.extras.items() if k.endswith("_norm")]
        max_channel_delta = max(norm_vals) if norm_vals else 0.0

    return {
        "matched": matched,
        "swapped": swapped,
        "blank": blank,
        "fact_swap_gap": round(swapped["nll"] - matched["nll"], 4),
        "base_gain": round(blank["nll"] - matched["nll"], 4),
        "blank_max_channel_delta": max_channel_delta,
        "blank_max_logit_diff": max_logit_diff,
    }


def run_seesaw_cycle(
    model: NanoLatticeModel,
    bench: MultiDomainBenchmark,
    facts: Sequence[FactItem],
    *,
    device: torch.device,
    phase1_steps: int = 24,
    phase2_steps: int = 40,
    seed: int = 123,
) -> dict[str, Any]:
    """Part 4: Full 2-Phase Data-Reproducible Seesaw Cycle (Phase 1 SparseNodeRMS -> Phase 2 Writer Catch-Up -> Wipe-Regen)."""
    rng = random.Random(seed)
    doc_ids, cue_pos, end_pos = bench.encode_documents(facts, device=device)
    pad_id = bench.tokenizer.pad_id

    # Snapshot source_writer before Phase 2 so showcase doesn't mutate it unexpectedly for Part 5
    orig_writer_sd = {k: v.detach().cpu().clone() for k, v in model.source_writer.state_dict().items()}

    # Build M_0 purely from raw source documents via write_two_pass
    model.ingest_documents(doc_ids, cue_pos, end_pos, pad_id=pad_id, clear_first=True)
    eval_m0 = evaluate_queries(model, bench, facts, style="paraphrase_eval", device=device)

    # Save exact M_0 active values on a small probe to verify O(U) restore_anchor() rollback
    with torch.no_grad():
        probe_k, _ = model.encode_source_kv(doc_ids, cue_pos, end_pos, pad_id=pad_id, detach_backbone=True)
        m0_readout = model.memory.read(probe_k).values.detach().clone()

    # --- Phase 1: Working-set SparseNodeRMSUpdater (freeze backbone & channels!) ---
    saved_req_grad = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)

    updater = SparseNodeRMSUpdater(
        model.memory,
        lr=3e-2,
        beta=0.95,
        anchor_weight=0.02,
        grad_clip=1.0,
        capture_anchor=True,
    )
    adapt_inp, adapt_tgt = bench.encode_queries(facts, style="train_paraphrase", device=device)
    b_sz = min(32, len(facts))
    n_f = len(facts)
    model.eval()
    for _ in range(phase1_steps):
        idx = rng.sample(range(n_f), b_sz)
        idx_t = torch.tensor(idx, dtype=torch.long, device=device)
        leaves: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        out = model(adapt_inp[idx_t], adapt_tgt[idx_t], sparse_leaves=leaves)
        assert out.loss is not None
        out.loss.backward()
        updater.step_leaves(leaves, preserve_blank_rows=True)

    eval_m_star = evaluate_queries(model, bench, facts, style="paraphrase_eval", device=device)

    # Capture M* multi-level targets on BOTH write-keys AND multi-query source-cue keys (100% data-only!)
    from bench.nano_lm import rms_norm

    with torch.no_grad():
        h_cue, h_full = model.extract_source_spans(doc_ids, cue_pos, end_pos, pad_id=pad_id, detach_backbone=True)
        h_cue = h_cue.detach()
        h_full = h_full.detach()
        cue_mq = model.mq_projector(rms_norm(h_cue).to(h_cue.dtype)).detach()  # (N, Q, key_dim)
        probe_flat = probe_k.reshape(-1, probe_k.shape[-1])
        cue_flat = cue_mq.reshape(-1, cue_mq.shape[-1])
        eval_keys = torch.cat([probe_flat, cue_flat], dim=0)
        m_star_ro = model.memory.read(eval_keys, return_details=True)
        target_total = m_star_ro.values.detach().float().clone()
        target_levels = [lv.detach().float().clone() for lv in m_star_ro.level_values]
        m_star_probe = model.memory.read(probe_k).values.detach().float().clone()

    large_scale_mode = (
        model.memory.config.total_value_params() > 64_000_000
        or bool(model.memory._mmap_tables)
    )
    if not large_scale_mode:
        m_star_snapshot = model.memory.clone_detached()
    else:
        m_star_snapshot = None

    # Verify O(U) rollback via restore_anchor() -> exact restoration to M_0!
    restored_rows = updater.restore_anchor()
    with torch.no_grad():
        rollback_ro = model.memory.read(probe_k).values.detach()
        rollback_max_err = float((rollback_ro - m0_readout).abs().max().item())

    # Restore M* reference memory when needed (in large-scale mode we already captured target_total / m_star_probe!)
    if m_star_snapshot is not None:
        model.memory.load_memory_state(m_star_snapshot.current_state())

    # --- Phase 2: Data-Only LatticeSourceWriter Multi-Level Catch-Up & Wipe-Regen ---
    for p in model.source_writer.parameters():
        p.requires_grad_(True)
    writer_opt = torch.optim.AdamW(model.source_writer.parameters(), lr=8e-3, weight_decay=0.0)

    model.source_writer.train()
    for _ in range(phase2_steps):
        writer_opt.zero_grad()
        k_w, v_w = model.source_writer(h_cue, h_full, mq_projector=model.mq_projector)
        # Keep write keys anchored to M*'s keys while distilling values to match M*'s full
        # cumulative + per-level readouts across all Q+1 raw-source probe keys!
        loss_key = F.mse_loss(k_w, probe_k.detach())
        loss_val = F.mse_loss(v_w, m_star_probe)
        if not large_scale_mode:
            ro_sim, _ = model.memory.write_and_read(k_w, v_w, eval_keys.detach())
            ro_probe = ro_sim.values[: probe_flat.shape[0]].float()
            loss_probe = F.mse_loss(ro_probe, m_star_probe)
            loss_ro = F.mse_loss(ro_sim.values.float(), target_total)
            lvl_loss = sum(
                F.mse_loss(lv.float(), tlv) for lv, tlv in zip(ro_sim.level_values, target_levels)
            ) / max(len(target_levels), 1)
            loss_w = 2.0 * loss_probe + loss_ro + 0.5 * lvl_loss + 0.5 * loss_val + 2.0 * loss_key
        else:
            loss_w = loss_val + 2.0 * loss_key
        loss_w.backward()
        torch.nn.utils.clip_grad_norm_(model.source_writer.parameters(), 1.0)
        writer_opt.step()

    # Wipe memory completely and regenerate purely from raw source documents via write_two_pass!
    model.memory.clear()
    model.ingest_documents(doc_ids, cue_pos, end_pos, pad_id=pad_id, clear_first=True)
    eval_m_regen = evaluate_queries(model, bench, facts, style="paraphrase_eval", device=device)

    with torch.no_grad():
        regen_ro = model.memory.read(eval_keys).values.detach().float()
        readout_cos = float(F.cosine_similarity(regen_ro, target_total, dim=-1).mean().item())

    # Compute NLL gain retention ratio (clamped cleanly if M_0 already near floor)
    gain_star = eval_m0["nll"] - eval_m_star["nll"]
    gain_regen = eval_m0["nll"] - eval_m_regen["nll"]
    nll_retention = (gain_regen / gain_star) if gain_star > 1e-4 else (1.0 if gain_regen >= -1e-4 else 0.0)

    # Restore requires_grad flags and original source_writer weights
    model.source_writer.load_state_dict(orig_writer_sd)
    for n, p in model.named_parameters():
        p.requires_grad_(saved_req_grad[n])

    return {
        "m0": eval_m0,
        "m_star": eval_m_star,
        "m_regen": eval_m_regen,
        "nll_gain_phase1": round(gain_star, 4),
        "nll_gain_regen": round(gain_regen, 4),
        "nll_retention_ratio": round(nll_retention, 4),
        "readout_cosine": round(readout_cos, 4),
        "updater_state_kb": round(updater.state_bytes / 1024.0, 2),
        "touched_nodes": updater.touched_node_count,
        "rollback_restored_rows": restored_rows,
        "rollback_max_err": rollback_max_err,
    }


def evaluate_by_domain(
    model: BaseBenchModel,
    bench: MultiDomainBenchmark,
    facts: Sequence[FactItem],
    *,
    style: str,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Per-domain breakdown across science, api, 2-doc multihop, and procedural rules."""
    out: dict[str, dict[str, float]] = {}
    domains = sorted({f.domain for f in facts})
    for dom in domains:
        sub = [f for f in facts if f.domain == dom]
        if sub:
            out[dom] = evaluate_queries(model, bench, sub, style=style, device=device)
    return out


def run_opaque_merge_demo(
    model: NanoLatticeModel,
    bench: MultiDomainBenchmark,
    *,
    device: torch.device,
    residual_merger_steps: int = 30,
) -> dict[str, Any]:
    """Part 5: Disjoint (Science+API) AND High-Conflict Overlapping Expert Merges + Trained ResidualLatticeMerger."""
    pad_id = bench.tokenizer.pad_id

    def _run_pair(
        facts_a: Sequence[FactItem],
        facts_b: Sequence[FactItem],
        *,
        merger_mod: ResidualLatticeMerger | None = None,
    ) -> dict[str, Any]:
        doc_a, cue_a, end_a = bench.encode_documents(facts_a, device=device, expand_multihop=True)
        doc_b, cue_b, end_b = bench.encode_documents(facts_b, device=device, expand_multihop=True)
        joint_facts = list(facts_a) + list(facts_b)

        mem_a = model.memory.clone_detached(blank=True)
        mem_b = model.memory.clone_detached(blank=True)
        model.ingest_documents(doc_a, cue_a, end_a, pad_id=pad_id, clear_first=True, target_memory=mem_a)
        model.ingest_documents(doc_b, cue_b, end_b, pad_id=pad_id, clear_first=True, target_memory=mem_b)

        mem_pushdown = merge_memories(mem_a, mem_b, pushdown=True)
        mem_naive = merge_mass_weighted(mem_a, mem_b)
        mem_residual = merger_mod.merge(mem_a, mem_b) if merger_mod is not None else None

        with torch.no_grad():
            ka, _ = model.encode_source_kv(doc_a, cue_a, end_a, pad_id=pad_id, detach_backbone=True)
            kb, _ = model.encode_source_kv(doc_b, cue_b, end_b, pad_id=pad_id, detach_backbone=True)
            ref_a = mem_a.read(ka).values.float()
            ref_b = mem_b.read(kb).values.float()
            push_cos = 0.5 * (
                float(F.cosine_similarity(mem_pushdown.read(ka).values.float(), ref_a, dim=-1).mean().item())
                + float(F.cosine_similarity(mem_pushdown.read(kb).values.float(), ref_b, dim=-1).mean().item())
            )
            naive_cos = 0.5 * (
                float(F.cosine_similarity(mem_naive.read(ka).values.float(), ref_a, dim=-1).mean().item())
                + float(F.cosine_similarity(mem_naive.read(kb).values.float(), ref_b, dim=-1).mean().item())
            )
            res_cos = (
                0.5
                * (
                    float(F.cosine_similarity(mem_residual.read(ka).values.float(), ref_a, dim=-1).mean().item())
                    + float(F.cosine_similarity(mem_residual.read(kb).values.float(), ref_b, dim=-1).mean().item())
                )
                if mem_residual is not None
                else None
            )

        def eval_with_mem(mem_obj: Any) -> dict[str, Any]:
            orig_mem = model.memory
            model.memory = mem_obj
            try:
                ea = evaluate_queries(model, bench, facts_a, style="paraphrase_eval", device=device)
                eb = evaluate_queries(model, bench, facts_b, style="paraphrase_eval", device=device)
                ej = evaluate_queries(model, bench, joint_facts, style="paraphrase_eval", device=device)
                return {"domain_a": ea, "domain_b": eb, "joint": ej}
            finally:
                model.memory = orig_mem

        out_d: dict[str, Any] = {
            "expert_a_only": eval_with_mem(mem_a),
            "expert_b_only": eval_with_mem(mem_b),
            "naive_avg_merge": eval_with_mem(mem_naive),
            "dag_pushdown_merge": eval_with_mem(mem_pushdown),
            "readout_cosine_pushdown": round(push_cos, 4),
            "readout_cosine_naive": round(naive_cos, 4),
        }
        if mem_residual is not None and res_cos is not None:
            out_d["trained_residual_merger"] = eval_with_mem(mem_residual)
            out_d["readout_cosine_residual"] = round(res_cos, 4)
        return out_d

    # Train ResidualLatticeMerger strictly on disjoint merge_train_{a,b} high-conflict pairs (zero eval leakage!)
    merger = ResidualLatticeMerger(
        value_dim=model.lattice_config.value_dim,
        num_levels=model.memory.num_levels,
        hidden_dim=min(256, max(128, model.lattice_config.value_dim)),
    ).to(device)
    if residual_merger_steps > 0 and bench.merge_train_a_facts and bench.merge_train_b_facts:
        # Build multiple diverse sub-sampled overlapping pairs so ResidualLatticeMerger generalizes zero-shot
        # instead of memorizing a single static pair of colliding nodes!
        m_rng = random.Random(1337)
        pair_caches: list[tuple[Any, Any, torch.Tensor, torch.Tensor]] = []
        n_a = len(bench.merge_train_a_facts)
        n_b = len(bench.merge_train_b_facts)
        n_pairs = 6 if min(n_a, n_b) >= 12 else 2
        for p_idx in range(n_pairs):
            if p_idx == 0:
                sub_a = list(bench.merge_train_a_facts)
                sub_b = list(bench.merge_train_b_facts)
            else:
                ka_n = max(4, int(round(n_a * m_rng.uniform(0.55, 0.85))))
                kb_n = max(4, int(round(n_b * m_rng.uniform(0.55, 0.85))))
                sub_a = m_rng.sample(bench.merge_train_a_facts, ka_n)
                sub_b = m_rng.sample(bench.merge_train_b_facts, kb_n)
            tr_doc_a, tr_cue_a, tr_end_a = bench.encode_documents(sub_a, device=device)
            tr_doc_b, tr_cue_b, tr_end_b = bench.encode_documents(sub_b, device=device)
            tr_mem_a = model.memory.clone_detached(blank=True)
            tr_mem_b = model.memory.clone_detached(blank=True)
            model.ingest_documents(tr_doc_a, tr_cue_a, tr_end_a, pad_id=pad_id, clear_first=True, target_memory=tr_mem_a)
            model.ingest_documents(tr_doc_b, tr_cue_b, tr_end_b, pad_id=pad_id, clear_first=True, target_memory=tr_mem_b)
            with torch.no_grad():
                tr_ka, _ = model.encode_source_kv(tr_doc_a, tr_cue_a, tr_end_a, pad_id=pad_id, detach_backbone=True)
                tr_kb, _ = model.encode_source_kv(tr_doc_b, tr_cue_b, tr_end_b, pad_id=pad_id, detach_backbone=True)
                tr_ref_a = tr_mem_a.read(tr_ka).values.detach().float()
                tr_ref_b = tr_mem_b.read(tr_kb).values.detach().float()
                all_tr_k = torch.cat([tr_ka.reshape(-1, tr_ka.shape[-1]), tr_kb.reshape(-1, tr_kb.shape[-1])], dim=0)
                all_tr_ref = torch.cat([tr_ref_a.reshape(-1, tr_ref_a.shape[-1]), tr_ref_b.reshape(-1, tr_ref_b.shape[-1])], dim=0)
            base_m, base_levels = merger.prepare_overlay_base(tr_mem_a, tr_mem_b)
            pair_caches.append((base_m, base_levels, all_tr_k, all_tr_ref))

        m_opt = torch.optim.AdamW(merger.parameters(), lr=8e-4, weight_decay=1e-2)
        merger.train()
        for step_m in range(int(residual_merger_steps)):
            base_m, base_levels, all_tr_k, all_tr_ref = pair_caches[step_m % len(pair_caches)]
            m_opt.zero_grad()
            ov = merger.compute_overlay_from_base(base_levels)
            pred = base_m.read(all_tr_k, sparse_overlay=ov).values.float()
            delta_pen = sum(
                (dv.square().mean() for dv in ov.delta_val_sums if dv.numel() > 0),
                torch.zeros((), device=device),
            )
            loss_m = (
                F.mse_loss(pred, all_tr_ref)
                + 0.5 * (1.0 - F.cosine_similarity(pred, all_tr_ref, dim=-1)).mean()
                + 1e-2 * delta_pen
            )
            loss_m.backward()
            torch.nn.utils.clip_grad_norm_(merger.parameters(), 1.0)
            m_opt.step()
        merger.eval()

    # 1. Disjoint domain merge (Science + API)
    disjoint_res = _run_pair(bench.expert_a_facts, bench.expert_b_facts, merger_mod=merger)
    # 2. High-conflict overlapping merge (50% shared entities, colliding coarse/mid nodes, ZERO replay!)
    conflict_res = _run_pair(bench.conflict_expert_a_facts, bench.conflict_expert_b_facts, merger_mod=merger)
    disjoint_res["high_conflict"] = conflict_res
    return disjoint_res


def run_text_shard_mode(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    """Task Suite B: Real pretraining text/BPE LM mode (ClimbMix/FineWeb) with persistent corpus KB & rare-entity recall."""
    text_path = Path(args.text_file) if args.text_file else fetch_hf_text_shard(args.hf_dataset)
    seq_len = min(128, int(PRESETS[args.preset]["max_seq_len"]))
    shard = RealTextShardBenchmark(
        text_path,
        seq_len=seq_len,
        tokenizer=args.tokenizer,
        max_tokens=args.max_tokens,
        compact_vocab=args.compact_vocab,
    )
    preset_kw = dict(PRESETS[args.preset])
    lm_cfg = NanoLMConfig(vocab_size=shard.vocab_size, **preset_kw)  # type: ignore[arg-type]
    depths = _parse_depths(args.mem_depths)
    mem_dtype = _normalize_mem_dtype(args.mem_dtype)

    val_dim = args.value_dim if args.value_dim is not None else min(256, lm_cfg.n_embd)
    key_dim = args.key_dim if args.key_dim is not None else min(256, lm_cfg.n_embd)
    router_hidden = args.router_hidden_dim if args.router_hidden_dim is not None else min(2048, max(512, lm_cfg.n_embd * 2))

    writer_mode = str(getattr(args, "writer_mode", "doc_pooled"))
    kv_top_k = int(getattr(args, "kv_salience_top_k", 16))
    kv_slots = int(getattr(args, "kv_slots_per_entry", 1))
    models: dict[str, BaseBenchModel] = {
        "NoKB": NoKBModel(lm_cfg),
        "Engram": EngramBaseline(lm_cfg, table_size=8192, num_heads=4, ngram_dim=32),
        "ProductKey": ProductKeyBaseline(lm_cfg, subkey_count=64, key_dim=key_dim, value_dim=val_dim, top_k=16),
        "NanoLattice": NanoLatticeModel(
            lm_cfg,
            lattice_config=LatticeConfig(
                key_dim=key_dim,
                value_dim=val_dim,
                simplex_dim=16,
                num_paths=args.num_paths,
                step_top_k=args.step_top_k,
                dyadic_depths=depths,
                router_hidden_dim=router_hidden,
                router_num_layers=2,
                dtype=mem_dtype,
                offload_min_depth=args.offload_min_depth,
                mmap_dir=args.mmap_dir,
                seed=args.seed,
            ),
            num_queries=args.num_queries,
            num_kv_prefix_tokens=args.num_kv_prefix_tokens,
            hyper_lora_rank=args.hyper_lora_rank,
            hyper_lora_mode=args.hyper_lora_mode,
            channel_context_dim=args.channel_context_dim,
            channel_dropout_prob=args.channel_dropout,
            writer_mode=writer_mode,
            kv_salience_top_k=kv_top_k,
            kv_slots_per_entry=kv_slots,
            seed=args.seed,
        ),
    }
    if args.skip_baselines:
        models = {"NanoLattice": models["NanoLattice"]}

    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    corpus_n = max(0, int(args.corpus_chunks))
    v_corpus_ref = shard.build_corpus_chunks("val", max(64, corpus_n), device=device)
    results: dict[str, Any] = {}
    for name, m in models.items():
        print(
            f"[text-bench] Training {name} (writer={writer_mode if isinstance(m, NanoLatticeModel) else 'n/a'}, "
            f"{_fmt_params(m.active_param_count())} active / "
            f"{_fmt_params(m.stored_memory_param_count())} mem | vocab={shard.vocab_size}, tok={shard.tokenizer_name}) ...",
            flush=True,
        )
        rng = random.Random(args.seed)
        m.to(device)
        m.train()
        opt = build_muon_adamw(m, muon_lr=args.muon_lr, adamw_lr=args.lr)
        is_pt = isinstance(m, NanoLatticeModel) and m.writer_mode == "per_token"
        large_scale_mode = isinstance(m, NanoLatticeModel) and (
            m.memory.config.total_value_params() > 64_000_000 or bool(m.memory._mmap_tables)
        )
        if isinstance(m, NanoLatticeModel) and (large_scale_mode or corpus_n > 0):
            c_chunks = shard.build_corpus_chunks("train", max(64, corpus_n), device=device)
            if is_pt:
                m.ingest_per_token_documents(c_chunks, pad_id=-1, clear_first=True)
            else:
                m.ingest_documents(c_chunks, pad_id=-1, clear_first=True)
        t0 = time.perf_counter()
        for step in range(args.steps):
            lr_s = trapezoidal_lr_scale(step, args.steps)
            opt.set_lr_scale(lr_s)
            if (
                isinstance(m, NanoLatticeModel)
                and (large_scale_mode or corpus_n > 0)
                and step > 0
                and args.rebuild_every > 0
                and step % args.rebuild_every == 0
            ):
                c_chunks = shard.build_corpus_chunks("train", max(64, corpus_n), device=device)
                if is_pt:
                    m.ingest_per_token_documents(c_chunks, pad_id=-1, clear_first=True)
                else:
                    m.ingest_documents(c_chunks, pad_id=-1, clear_first=True)

            opt.zero_grad()
            with _autocast_ctx(device, amp_dt):
                if isinstance(m, NanoLatticeModel):
                    if is_pt:
                        from bench.hindsight import run_suffix_hindsight_lm_step

                        # Anneal reverse-causal suffix hindsight (direct_kv, crisp keyspace gradients)
                        # into strictly causal sparse_overlay steps so router + level_logits + all 5
                        # channels train end-to-end against the real graded lattice on ClimbMix!
                        h_chunks = int(getattr(args, "hindsight_chunks", 0))
                        prog = float(step) / max(1.0, float(args.steps))
                        h_prob = float(getattr(args, "suffix_hindsight_prob", 0.7)) * max(0.0, 1.0 - prog / 0.75)
                        use_h = h_chunks >= 2 and rng.random() < h_prob
                        if use_h:
                            mc_batch = shard.sample_multichunk_batch(
                                "train", max(2, args.batch_size // h_chunks), h_chunks, rng, device=device
                            )
                            bg_batch = shard.sample_multichunk_batch("train", 2, 2, rng, device=device)[:, -1, :]
                            loss, _ = run_suffix_hindsight_lm_step(
                                m,
                                mc_batch,
                                kb_dropout=0.1,
                                bg_chunks=bg_batch,
                            )
                        else:
                            prev_c, inp, tgt = shard.sample_batch("train", args.batch_size, rng, device=device)
                            wk_p, wv_p, wm_p, wtgt_p, _ = m.encode_per_token_kv(prev_c, pad_id=-1, use_suffix=False)
                            ov = m.memory.write_sparse_overlay(wk_p[wm_p], wv_p[wm_p], differentiable=True)
                            out = m(inp, tgt, kb_dropout=0.1, sparse_overlay=ov)
                            assert out.loss is not None
                            recon_l = m.per_token_val_recon_loss(wv_p, wtgt_p, wm_p)
                            loss = out.loss + 0.03 * out.aux_loss + 0.10 * recon_l
                    else:
                        # Doc-pooled mode: split contiguous chunk into (prefix, suffix) — encode
                        # strictly the SUFFIX into direct KV attention to edit/predict the PREFIX!
                        mc_batch = shard.sample_multichunk_batch("train", args.batch_size, 2, rng, device=device)
                        pref_c, suff_c = mc_batch[:, 0, :], mc_batch[:, 1, :]
                        h_suf = m.backbone.encode_hidden(suff_c)
                        mid_i = suff_c.shape[1] // 2
                        wk, wv = m.source_writer(
                            h_suf[:, :mid_i].mean(dim=1),
                            h_suf[:, mid_i:].mean(dim=1),
                            mq_projector=m.mq_projector,
                        )
                        out = m(pref_c[:, :-1], pref_c[:, 1:], kb_dropout=0.1, direct_kv=(wk, wv))
                        assert out.loss is not None
                        loss = out.loss + 0.05 * out.aux_loss
                else:
                    _, inp, tgt = shard.sample_batch("train", args.batch_size, rng, device=device)
                    out = m(inp, tgt)
                    assert out.loss is not None
                    loss = out.loss
            loss.backward()
            opt.clip_grad_norm_(1.0)
            opt.step()
        _sync_device(device)
        step_ms = ((time.perf_counter() - t0) * 1000.0) / max(args.steps, 1)

        m.eval()
        val_rng = random.Random(args.seed + 999)
        if isinstance(m, NanoLatticeModel) and (large_scale_mode or corpus_n > 0):
            # Ingest persistent held-out rolling corpus chunks (strictly causal prefix of val stream!)
            if is_pt:
                m.ingest_per_token_documents(v_corpus_ref, pad_id=-1, clear_first=True)
            else:
                m.ingest_documents(v_corpus_ref, pad_id=-1, clear_first=True)
        total_loss_sum = 0.0
        total_toks = 0
        rare_loss_sum = 0.0
        rare_toks = 0
        echo_loss_sum = 0.0
        echo_toks = 0
        with torch.no_grad():
            for _ in range(16):
                prev_c, inp, tgt = shard.sample_batch("val", args.batch_size, val_rng, device=device)
                with _autocast_ctx(device, amp_dt):
                    if isinstance(m, NanoLatticeModel):
                        if is_pt:
                            wk_p, wv_p, wm_p, _, _ = m.encode_per_token_kv(prev_c, pad_id=-1)
                            wk = wk_p[wm_p]
                            wv = wv_p[wm_p]
                        else:
                            h_prev = m.backbone.encode_hidden(prev_c)
                            mid_i = prev_c.shape[1] // 2
                            wk, wv = m.source_writer(
                                h_prev[:, :mid_i].mean(dim=1),
                                h_prev[:, mid_i:].mean(dim=1),
                                mq_projector=m.mq_projector,
                            )
                        if large_scale_mode or corpus_n > 0:
                            ov = m.memory.write_sparse_overlay(wk, wv, differentiable=False)
                            out = m(inp, tgt, sparse_overlay=ov)
                        else:
                            ep_st = m.memory.write_functional(
                                wk, wv, state=m.memory.blank_state(device=device, dtype=torch.float32), differentiable=False
                            )
                            out = m(inp, tgt, kb_state=ep_st)
                    else:
                        out = m(inp, tgt)
                logits_f = out.logits.float()
                per_tok = F.cross_entropy(
                    logits_f.reshape(-1, logits_f.shape[-1]), tgt.reshape(-1), reduction="none"
                ).reshape_as(tgt)
                total_loss_sum += float(per_tok.sum().item())
                total_toks += int(tgt.numel())
                r_mask = shard.rare_token_mask(tgt)
                if bool(r_mask.any().item()):
                    rare_loss_sum += float(per_tok[r_mask].sum().item())
                    rare_toks += int(r_mask.sum().item())
                e_mask = shard.corpus_echo_mask(tgt, v_corpus_ref)
                if bool(e_mask.any().item()):
                    echo_loss_sum += float(per_tok[e_mask].sum().item())
                    echo_toks += int(e_mask.sum().item())
        val_nll = total_loss_sum / max(total_toks, 1)
        rare_nll = rare_loss_sum / max(rare_toks, 1) if rare_toks > 0 else val_nll
        echo_nll = echo_loss_sum / max(echo_toks, 1) if echo_toks > 0 else val_nll
        results[name] = {
            "active_params": m.active_param_count(),
            "stored_memory_params": m.stored_memory_param_count(),
            "writer_mode": writer_mode if isinstance(m, NanoLatticeModel) else "n/a",
            "val_nll": round(val_nll, 4),
            "val_ppl": round(math.exp(min(val_nll, 20.0)), 2),
            "val_bpb": round(shard.nll_to_bpb(val_nll), 4),
            "rare_entity_nll": round(rare_nll, 4),
            "rare_entity_ppl": round(math.exp(min(rare_nll, 20.0)), 2),
            "rare_tokens_eval": rare_toks,
            "corpus_echo_nll": round(echo_nll, 4),
            "corpus_echo_ppl": round(math.exp(min(echo_nll, 20.0)), 2),
            "corpus_echo_tokens": echo_toks,
            "step_ms": round(step_ms, 2),
        }
    return {
        "mode": "text_shard",
        "shard": shard.summary(),
        "corpus_chunks": corpus_n,
        "preset": args.preset,
        "results": results,
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format the full 5-part showcase results into a clean, readable Markdown report."""
    lines: list[str] = []
    meta = report["meta"]
    lines.append(f"# NanoLattice Showcase ({meta['preset']} | {meta['device']} | {meta['steps']} steps)")
    lines.append(
        f"Backbone: **2026 NanoChat leaderboard** (`n_layer={meta['n_layer']}`, `n_embd={meta['n_embd']}`, "
        f"`relu2`, `resid_lambdas` + `x0_lambdas`, gated `value_embeds`, `window={meta['window_pattern']}`, "
        f"Muon+AdamW) | Lattice: `depths={meta['mem_depths']}`, `value_dim={meta['value_dim']}`, "
        f"`dtype={meta['mem_dtype']}`, `Q={meta['num_queries']}`, `HyperLoRA r={meta['hyper_lora_rank']}`"
    )
    lines.append("")

    # Part 2: Head-to-Head Table
    lines.append("## 1. Head-to-Head Comparison (Exact / Paraphrased / Zero-Retrain Hot-Swap)")
    lines.append(
        "| Model | Active Params | Stored Mem | Exact NLL (Acc) | Paraphrase NLL (Acc) | Hot-Swap NLL (Acc) | Step (ms) | Infer (ms/tok) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, row in report["head_to_head"].items():
        ex = row["exact"]
        pa = row["paraphrase"]
        hs = row["hotswap"]
        lines.append(
            f"| **{name}** | {_fmt_params(row['active_params'])} | {_fmt_params(row['stored_memory_params'])} | "
            f"{ex['nll']:.3f} ({ex['exact_acc'] * 100:.1f}%) | "
            f"{pa['nll']:.3f} ({pa['exact_acc'] * 100:.1f}%) | "
            f"{hs['nll']:.3f} ({hs['exact_acc'] * 100:.1f}%) | "
            f"{row['train']['step_ms']:.1f} | {pa['ms_per_tok']:.4f} |"
        )
    lines.append("")

    # Part 3: Counterfactual & Blank Abstention
    cf = report["counterfactual"]
    lines.append("## 2. Counterfactual `fact_swap` & Blank-KB (`0 -> 0`) Verification")
    lines.append(
        f"- **Matched KB:** NLL `{cf['matched']['nll']:.4f}` (EM `{cf['matched']['exact_acc'] * 100:.1f}%`)\n"
        f"- **Swapped KB (`fact_swap`):** NLL `{cf['swapped']['nll']:.4f}` (EM `{cf['swapped']['exact_acc'] * 100:.1f}%`) "
        f"-> **`fact_swap_gap = +{cf['fact_swap_gap']:.4f}` nats**\n"
        f"- **Blank KB (`0 -> 0`):** NLL `{cf['blank']['nll']:.4f}` (EM `{cf['blank']['exact_acc'] * 100:.1f}%`) "
        f"-> **`base_gain = +{cf['base_gain']:.4f}` nats** | "
        f"max channel delta `{cf['blank_max_channel_delta']:.2e}` | max logit diff vs bare backbone `{cf['blank_max_logit_diff']:.2e}`"
    )
    lines.append("")

    # Part 3B: Per-Channel Ablation (All 5 Injection Channels)
    if "channel_ablation" in report:
        ab = report["channel_ablation"]
        all5 = ab["all_5_channels"]
        lines.append("## 2b. Leave-One-Channel-Out Ablation (All 5 KB Injection Channels)")
        lines.append(
            f"All 5 channels active: NLL `{all5['nll']:.4f}` (EM `{all5['exact_acc'] * 100:.1f}%`) | "
            f"Live norms: `{ab['live_channel_norms']}`"
        )
        lines.append("| Dropped Channel | Paraphrase NLL (EM) | NLL Delta | EM Delta |")
        lines.append("|---|---:|---:|---:|")
        for ch, row in ab["leave_one_out"].items():
            lines.append(
                f"| without `{ch}` | {row['nll']:.4f} ({row['exact_acc'] * 100:.1f}%) | "
                f"{row['nll_delta_when_dropped']:+.4f} | {row['em_delta_when_dropped'] * 100:+.1f}% |"
            )
        lines.append("")

    # Part 4: 2-Phase Seesaw Cycle
    ss = report["seesaw"]
    lines.append("## 3. 2-Phase Data-Reproducible Seesaw Cycle (`SparseNodeRMSUpdater` -> `LatticeSourceWriter` Wipe-Regen)")
    lines.append(
        f"- **M_0 (raw text build):** NLL `{ss['m0']['nll']:.4f}` (EM `{ss['m0']['exact_acc'] * 100:.1f}%`)\n"
        f"- **Phase 1 M* (`SparseNodeRMSUpdater`):** NLL `{ss['m_star']['nll']:.4f}` (EM `{ss['m_star']['exact_acc'] * 100:.1f}%`) "
        f"| gain `{ss['nll_gain_phase1']:+.4f}` nats | optimizer state `{ss['updater_state_kb']:.1f} KB` | "
        f"touched `{ss['touched_nodes']}` nodes | `O(U)` rollback max err `{ss['rollback_max_err']:.2e}`\n"
        f"- **Phase 2 M_regen (wipe + `write_two_pass` from raw text):** NLL `{ss['m_regen']['nll']:.4f}` "
        f"(EM `{ss['m_regen']['exact_acc'] * 100:.1f}%`) | **`nll_retention_ratio = {ss['nll_retention_ratio'] * 100:.1f}%`** "
        f"| readout cosine `{ss['readout_cosine']:.4f}`"
    )
    lines.append("")

    # Part 5: Opaque Multi-Expert Merge (Disjoint + High-Conflict Overlapping + Trained ResidualLatticeMerger)
    mg = report["opaque_merge"]
    lines.append("## 4. Opaque Multi-Expert Merge (Zero Source Replay)")
    for section_title, block in (
        ("### 4a. Disjoint Domains (Expert A Science + Expert B API)", mg),
        ("### 4b. High-Conflict Overlapping Entities (50% Shared Entities, Colliding Coarse Nodes)", mg.get("high_conflict")),
    ):
        if not block:
            continue
        lines.append(section_title)
        lines.append("| Lattice | Domain A NLL (EM) | Domain B NLL (EM) | Joint A+B NLL (EM) |")
        lines.append("|---|---:|---:|---:|")
        rows_spec = [
            ("Expert A only", "expert_a_only"),
            ("Expert B only", "expert_b_only"),
            ("Naive Avg Merge (`pushdown=False`)", "naive_avg_merge"),
            ("**Analytical DAG Merge (`pushdown=True`)**", "dag_pushdown_merge"),
        ]
        if "trained_residual_merger" in block:
            rows_spec.append(("**DAG Pushdown + Trained `ResidualLatticeMerger`**", "trained_residual_merger"))
        for label, key in rows_spec:
            r = block[key]
            lines.append(
                f"| {label} | {r['domain_a']['nll']:.3f} ({r['domain_a']['exact_acc'] * 100:.1f}%) | "
                f"{r['domain_b']['nll']:.3f} ({r['domain_b']['exact_acc'] * 100:.1f}%) | "
                f"{r['joint']['nll']:.3f} ({r['joint']['exact_acc'] * 100:.1f}%) |"
            )
        cos_line = (
            f"\nReadout fidelity vs single experts: **DAG pushdown cosine `{block['readout_cosine_pushdown']:.4f}`** "
            f"vs naive `{block['readout_cosine_naive']:.4f}`"
        )
        if "readout_cosine_residual" in block:
            cos_line += f" | **Trained `ResidualLatticeMerger` cosine `{block['readout_cosine_residual']:.4f}`**"
        lines.append(cos_line + ".\n")

    if "by_domain" in report:
        lines.append("## 5. Per-Domain Paraphrase Breakdown (Science / API / 2-Doc Multi-Hop / Procedural Rules)")
        lines.append("| Domain | Paraphrase NLL | Token Acc | Exact Match |")
        lines.append("|---|---:|---:|---:|")
        for dom, row in report["by_domain"].items():
            lines.append(
                f"| `{dom}` | {row['nll']:.4f} | {row['tok_acc'] * 100:.1f}% | {row['exact_acc'] * 100:.1f}% |"
            )
        lines.append("")
    return "\n".join(lines)


def run_showcase(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the full 5-part showcase (or Task Suite B real-text BPE shard LM mode)."""
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = _resolve_device(args.device)

    if args.text_file or args.hf_dataset:
        report = run_text_shard_mode(args, device)
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return report

    bench = MultiDomainBenchmark(
        n_train_facts=args.n_train_facts,
        n_hotswap_facts=args.n_hotswap_facts,
        n_seesaw_facts=args.n_seesaw_facts,
        n_expert_facts=args.n_expert_facts,
        seed=args.seed,
    )
    preset_kw = dict(PRESETS[args.preset])
    lm_cfg = NanoLMConfig(vocab_size=bench.vocab_size, **preset_kw)  # type: ignore[arg-type]
    depths = _parse_depths(args.mem_depths)
    mem_dtype = _normalize_mem_dtype(args.mem_dtype)
    val_dim = args.value_dim if args.value_dim is not None else min(128, lm_cfg.n_embd)
    key_dim = args.key_dim if args.key_dim is not None else min(256, lm_cfg.n_embd)
    router_hidden = args.router_hidden_dim if args.router_hidden_dim is not None else min(2048, max(512, lm_cfg.n_embd * 2))
    disabled_ch = tuple(c.strip() for c in args.disable_channels.split(",") if c.strip()) if args.disable_channels else None

    lattice_cfg = LatticeConfig(
        key_dim=key_dim,
        value_dim=val_dim,
        simplex_dim=16,
        num_paths=args.num_paths,
        step_top_k=args.step_top_k,
        dyadic_depths=depths,
        router_hidden_dim=router_hidden,
        router_num_layers=2,
        dtype=mem_dtype,
        offload_min_depth=args.offload_min_depth,
        mmap_dir=args.mmap_dir,
        seed=args.seed,
    )

    # Size Engram & ProductKey tables cleanly to comparable multi-million external param capacity
    models: dict[str, BaseBenchModel] = {}
    if not args.skip_baselines:
        models["NoKB"] = NoKBModel(lm_cfg)
        models["Engram"] = EngramBaseline(lm_cfg, table_size=8192, num_heads=4, ngram_dim=64)
        models["ProductKey"] = ProductKeyBaseline(lm_cfg, subkey_count=128, key_dim=key_dim, value_dim=val_dim, top_k=16)

    nano_lattice = NanoLatticeModel(
        lm_cfg,
        lattice_config=lattice_cfg,
        num_queries=args.num_queries,
        num_kv_prefix_tokens=4,
        hyper_lora_rank=args.hyper_lora_rank,
        seed=args.seed,
    )
    if args.compile and hasattr(torch, "compile"):
        nano_lattice.backbone = torch.compile(nano_lattice.backbone)  # type: ignore[assignment]
    models["NanoLattice"] = nano_lattice

    head_to_head: dict[str, Any] = {}
    train_doc_ids, train_cue, train_end = bench.encode_documents(bench.train_facts, device=device, expand_multihop=True)
    hs_doc_ids, hs_cue, hs_end = bench.encode_documents(bench.hotswap_facts, device=device, expand_multihop=True)
    eval_train_facts = bench.train_facts[: min(len(bench.train_facts), 512)]
    pad_id = bench.tokenizer.pad_id

    for name, model in models.items():
        print(f"[bench] Training {name} ({_fmt_params(model.active_param_count())} active / {_fmt_params(model.stored_memory_param_count())} mem) ...", flush=True)
        if isinstance(model, NanoLatticeModel):
            train_stats = train_nanolattice_model(
                model,
                bench,
                steps=args.steps,
                batch_size=args.batch_size,
                muon_lr=args.muon_lr,
                adamw_lr=args.lr,
                device=device,
                seed=args.seed,
                grad_accum=args.grad_accum,
                rebuild_every=args.rebuild_every,
                disabled_channels=disabled_ch,
            )
            # Evaluate on full Train Fact Bank built purely from raw source documents via write_two_pass
            model.ingest_documents(train_doc_ids, train_cue, train_end, pad_id=pad_id, clear_first=True)
            exact_res = evaluate_queries(model, bench, eval_train_facts, style="exact", device=device, disabled_channels=disabled_ch)
            para_res = evaluate_queries(
                model,
                bench,
                eval_train_facts,
                style="paraphrase_eval",
                device=device,
                disabled_channels=disabled_ch,
                measure_latency=True,
            )
            # Zero-retrain Hot-Swap: wipe lattice & load brand-new unseen facts with FROZEN weights!
            model.ingest_documents(hs_doc_ids, hs_cue, hs_end, pad_id=pad_id, clear_first=True)
            hs_res = evaluate_queries(model, bench, bench.hotswap_facts, style="paraphrase_eval", device=device, disabled_channels=disabled_ch)
        else:
            train_stats = train_baseline_model(
                model,
                bench,
                steps=args.steps,
                batch_size=args.batch_size,
                muon_lr=args.muon_lr,
                adamw_lr=args.lr,
                device=device,
                seed=args.seed,
            )
            exact_res = evaluate_queries(model, bench, eval_train_facts, style="exact", device=device)
            para_res = evaluate_queries(
                model, bench, eval_train_facts, style="paraphrase_eval", device=device, measure_latency=True
            )
            hs_res = evaluate_queries(model, bench, bench.hotswap_facts, style="paraphrase_eval", device=device)

        head_to_head[name] = {
            "active_params": model.active_param_count(),
            "stored_memory_params": model.stored_memory_param_count(),
            "train": train_stats,
            "exact": exact_res,
            "paraphrase": para_res,
            "hotswap": hs_res,
        }

    print("[bench] Running Part 3: Counterfactual fact_swap & Blank-KB verification ...", flush=True)
    cf_res = run_counterfactual_and_blank_check(nano_lattice, bench, eval_train_facts, device=device)

    print("[bench] Running Part 3b: Per-channel leave-one-out ablation (all 5 channels) ...", flush=True)
    ablation_res = run_channel_ablation(nano_lattice, bench, eval_train_facts, device=device)
    by_domain_res = evaluate_by_domain(nano_lattice, bench, eval_train_facts, style="paraphrase_eval", device=device)

    print("[bench] Running Part 4: 2-Phase Data-Reproducible Seesaw Cycle ...", flush=True)
    seesaw_res = run_seesaw_cycle(
        nano_lattice,
        bench,
        bench.seesaw_facts,
        device=device,
        phase1_steps=args.seesaw_phase1_steps,
        phase2_steps=args.seesaw_phase2_steps,
        seed=args.seed + 17,
    )

    print("[bench] Running Part 5: Disjoint + High-Conflict Opaque Merge & ResidualLatticeMerger ...", flush=True)
    merge_res = run_opaque_merge_demo(
        nano_lattice, bench, device=device, residual_merger_steps=args.residual_merger_steps
    )

    report: dict[str, Any] = {
        "meta": {
            "preset": args.preset,
            "device": str(device),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "n_layer": lm_cfg.n_layer,
            "n_embd": lm_cfg.n_embd,
            "window_pattern": lm_cfg.window_pattern,
            "mem_depths": list(depths),
            "key_dim": key_dim,
            "value_dim": val_dim,
            "num_paths": args.num_paths,
            "step_top_k": args.step_top_k,
            "router_hidden_dim": router_hidden,
            "mem_dtype": mem_dtype,
            "offload_min_depth": args.offload_min_depth,
            "num_queries": args.num_queries,
            "hyper_lora_rank": args.hyper_lora_rank,
            "seed": args.seed,
        },
        "head_to_head": head_to_head,
        "by_domain": by_domain_res,
        "counterfactual": cf_res,
        "channel_ablation": ablation_res,
        "seesaw": seesaw_res,
        "opaque_merge": merge_res,
    }

    md = format_markdown_report(report)
    print("\n" + md + "\n", flush=True)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[bench] Wrote JSON report to {out_p}", flush=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="5-Part NanoChat + Lattice Memory Showcase & Iteration Bench")
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default="tiny")
    ap.add_argument("--device", default="auto", help="cuda | cpu | auto")
    ap.add_argument("--steps", type=int, default=350)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation micro-steps")
    ap.add_argument("--muon-lr", type=float, default=2e-2)
    ap.add_argument("--lr", type=float, default=3e-3, help="AdamW base LR")
    ap.add_argument("--mem-dtype", default="bf16", help="fp32 | bf16 | fp16 | int8 | int4")
    ap.add_argument("--mem-depths", default="2,3,4,5,6,7", help="Comma-separated consecutive DAG depths (e.g. 2,3,4,5,6,7,8)")
    ap.add_argument("--key-dim", type=int, default=None, help="Lattice key_dim (default: min(256, n_embd))")
    ap.add_argument("--value-dim", type=int, default=None, help="Lattice value_dim (default: min(128, n_embd); up to 1536-4096 for 1B-100B+ params)")
    ap.add_argument("--num-paths", type=int, default=8, help="Curved walks per query (default 8; scale to 16)")
    ap.add_argument("--step-top-k", type=int, default=2, help="Per-step simplex branching (2 or 3)")
    ap.add_argument("--router-hidden-dim", type=int, default=None, help="State-conditioned router width (default: min(2048, max(512, 2*n_embd)))")
    ap.add_argument("--offload-min-depth", type=int, default=None, help="Optional depth >= which tables offload to disk mmap for 10B-100B+ scale")
    ap.add_argument("--mmap-dir", default=None, help="Optional directory for tiered disk mmap tables")
    ap.add_argument("--num-queries", type=int, default=4)
    ap.add_argument("--num-kv-prefix-tokens", type=int, default=4)
    ap.add_argument("--channel-context-dim", type=int, default=None)
    ap.add_argument("--hyper-lora-rank", type=int, default=16)
    ap.add_argument("--hyper-lora-mode", choices=("direct", "shared_basis"), default="direct")
    ap.add_argument("--channel-dropout", type=float, default=0.20)
    ap.add_argument("--rebuild-every", type=int, default=40, help="Steps between online Seesaw writer catch-up & 2-pass rebuild in 1B+ mode")
    ap.add_argument("--disable-channels", default="", help="Comma-separated channels to ablate (prefix_kv,kv_edits,ffn_hyperlora,control_vectors,memory_token_reader)")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile on the NanoChat backbone")
    ap.add_argument("--n-train-facts", type=int, default=1280)
    ap.add_argument("--n-hotswap-facts", type=int, default=192)
    ap.add_argument("--n-seesaw-facts", type=int, default=96)
    ap.add_argument("--n-expert-facts", type=int, default=192)
    ap.add_argument("--seesaw-phase1-steps", type=int, default=24)
    ap.add_argument("--seesaw-phase2-steps", type=int, default=60)
    ap.add_argument("--residual-merger-steps", type=int, default=30, help="Training steps for ResidualLatticeMerger on disjoint high-conflict pairs")
    ap.add_argument("--text-file", default=None, help="Optional .txt/.parquet/.jsonl/.bin/.npy/.pt shard for Task Suite B real-text BPE LM mode")
    ap.add_argument("--hf-dataset", default=None, help=f"Auto-fetch 1 real pretraining shard from HuggingFace ({', '.join(sorted(HF_DATASET_PRESETS))} or repo:file)")
    ap.add_argument("--tokenizer", default="gpt2", help="Tokenizer for --text-file/--hf-dataset: gpt2 | cl100k_base | o200k_base | bytes")
    ap.add_argument("--max-tokens", type=int, default=400_000, help="Max tokens to load in --text-file/--hf-dataset mode")
    ap.add_argument("--compact-vocab", action="store_true", help="Remap shard active tokens into a compact vocab for tiny-model experiments")
    ap.add_argument("--corpus-chunks", type=int, default=0, help="Number of persistent multi-thousand rolling corpus chunks to ingest into the lattice in text mode")
    ap.add_argument("--writer-mode", choices=("doc_pooled", "per_token"), default="doc_pooled", help="KB writer granularity: doc_pooled (legacy) or per_token (Chunky-style salient per-token KV)")
    ap.add_argument("--kv-salience-top-k", type=int, default=16, help="Max salient KV entries retained per text chunk in per_token writer mode")
    ap.add_argument("--kv-slots-per-entry", type=int, default=1, help="Multi-token lookahead slots emitted per salient entry in per_token mode")
    ap.add_argument("--hindsight-chunks", type=int, default=0, help="Enable Chunky M4b reverse-causal suffix hindsight warmup over C contiguous chunks (0=off, e.g. 4)")
    ap.add_argument("--suffix-hindsight-prob", type=float, default=0.7, help="Initial reverse-causal suffix hindsight probability (annealed to 0 strictly causal)")
    ap.add_argument("--skip-baselines", action="store_true", help="Skip NoKB/Engram/ProductKey for fast NanoLattice iteration")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default=None, help="Optional path to write machine-readable JSON results")
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    run_showcase(args)


if __name__ == "__main__":
    main()
