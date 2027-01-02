"""Invariant tests for pretrained OmniDeBERTa-300M-A115M-Base + Two-Speed Lattice KB."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from bench.omnideberta_lattice import (
    OMNIDEBERTA_MODEL_ID,
    OmniDeBERTaLatticeModel,
    load_omnideberta_tokenizer,
)
from lattice_memory import LatticeConfig

_OMNI_CACHE = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / f"models--{OMNIDEBERTA_MODEL_ID.replace('/', '--')}"
)


@pytest.mark.skipif(not _OMNI_CACHE.exists(), reason="OmniDeBERTa-300M-A115M-Base not cached locally")
def test_omnideberta_lattice_zero_leak_and_blank_parity() -> None:
    tok = load_omnideberta_tokenizer()
    lat_cfg = LatticeConfig(
        key_dim=64,
        value_dim=64,
        simplex_dim=8,
        num_paths=4,
        dyadic_depths=(2, 3),
        router_hidden_dim=64,
        router_num_layers=2,
        dtype="float32",
        seed=42,
    )
    m = OmniDeBERTaLatticeModel(
        lattice_config=lat_cfg,
        num_queries=4,
        num_kv_prefix_tokens=4,
        channel_context_dim=128,
        hyper_lora_rank=8,
        channel_dropout_prob=0.0,
        init_gate=0.1,
        num_read_stages=2,
        writer_depth="full",
        kv_salience_top_k=4,
        exact_kv_top_k=4,
        unfreeze_mode="upper",
        dtype=torch.float32,
        seed=42,
    )
    assert m.writer_depth == "full"
    m.eval()
    m.memory.clear()
    m.exact_kv_bank.clear()

    ids = torch.tensor(
        [[m.bos_token_id] + tok.encode("The capital of France is", add_special_tokens=False) + [m.mask_token_id, m.eos_token_id]]
    )
    with torch.no_grad():
        raw_l = m.om(ids, attention_mask=torch.ones_like(ids)).logits
        ad_b = m(ids, attn_mode="bidir_chunk", blank_kb=True)["logits"]
        ad_e = m(ids, attn_mode="bidir_chunk", blank_kb=False)["logits"]
    assert float((raw_l - ad_b).abs().max().item()) == 0.0
    assert float((ad_b - ad_e).abs().max().item()) == 0.0

    # Exact 0.0 prefix leak in reverse_causal_suffix & non-zero suffix effect
    c_seq = torch.randint(10, 5000, (3, 6))
    c_pm = c_seq.clone()
    c_pm[0, 2] = 7777
    c_sm = c_seq.clone()
    c_sm[2, 4] = 8888
    with torch.no_grad():
        _, vb, _, _, _ = m.encode_per_token_kv(c_seq, pad_id=-1, num_chunks_per_seq=3, use_suffix=True)
        _, vp, _, _, _ = m.encode_per_token_kv(c_pm, pad_id=-1, num_chunks_per_seq=3, use_suffix=True)
        _, vs, _, _, _ = m.encode_per_token_kv(c_sm, pad_id=-1, num_chunks_per_seq=3, use_suffix=True)
    assert float((vb[1] - vp[1]).abs().max().item()) == 0.0
    assert float((vb[1] - vs[1]).abs().max().item()) > 0.0

    # Exact 0.0 draft->prompt leak in prefix_bidir & live bidirectional draft coupling
    pa = torch.randint(10, 5000, (1, 12))
    pb = pa.clone()
    pb[0, 9] = 9999
    with torch.no_grad():
        oa = m(pa, attn_mode="prefix_bidir", prefix_len=6, blank_kb=True)["logits"]
        ob = m(pb, attn_mode="prefix_bidir", prefix_len=6, blank_kb=True)["logits"]
    assert float((oa[:, :6] - ob[:, :6]).abs().max().item()) == 0.0
    assert float((oa[:, 6] - ob[:, 6]).abs().max().item()) > 0.0

    # Single-token [UNUSED0] abstention decode round-trip (zero 'NO___' subword pollution)
    assert m.no_answer_token_id == 128008
    assert m.decode_generated(tok, torch.tensor([m.no_answer_token_id, m.eos_token_id, m.blank_token_id])) == "NO_ANSWER"
    assert m.decode_generated(tok, torch.tensor([m.blank_token_id, m.no_answer_token_id, m.eos_token_id])) == "NO_ANSWER"

    # Step-0 Unified Single Key Space invariant: write key & read query q0 on identical context have cos == 1.000!
    with torch.no_grad():
        wk_id, _, _, _, _ = m.encode_per_token_kv(ids, pad_id=-1, salience_top_k=0, use_suffix=False)
        h_rd, _, _, _, _, _, _ = m._encode_lower(ids, torch.ones_like(ids, dtype=torch.bool), attn_mode="bidir_chunk")
        rq_id = m.mq_projector.encode_read_queries(h_rd[:, :-1, :], stage_idx=0)
        cos_0 = (wk_id.float() * rq_id[:, :, 0, :].float()).sum(dim=-1)
        assert float(cos_0.min().item()) > 0.9999, f"Expected step-0 exact key alignment, got min cos={cos_0.min().item()}"
        # Multi-query heads q_1..q_{Q-1} also start aligned in the same canonical key space!
        cos_all = (wk_id.unsqueeze(-2).float() * rq_id.float()).sum(dim=-1)
        assert float(cos_all.mean().item()) > 0.95, f"Expected Q heads aligned at step 0, got mean cos={cos_all.mean().item()}"

    # Live gradients through Two-Speed ExactKVBank + all 5 wide channels
    m.train()
    docs = torch.randint(10, 5000, (2, 8))
    wk, wv, wm, _, _ = m.encode_per_token_kv(docs, pad_id=-1)
    ov = m.memory.write_sparse_overlay(wk[wm], wv[wm], differentiable=True)
    lbl = ids.clone()
    lbl[:, :-2] = -100
    lbl[:, -1] = -100
    out = m(
        ids,
        lbl,
        attn_mode="prefix_bidir",
        prefix_len=ids.shape[1] - 2,
        sparse_overlay=ov,
        exact_kv=(wk[wm], wv[wm]),
    )
    assert out["loss"] is not None and torch.isfinite(out["loss"])
    out["loss"].backward()
    for mod_grad in (
        m.kv_editor.kv_projs["8"].weight.grad,
        m.kv_editor.prefix_kv_projs["8"].weight.grad,
        m.ffn_hyper_lora.b_gen["8"].weight.grad,
        m.control_projector.layer_projs["8"].weight.grad,
        m.memory_token_reader.out_proj.weight.grad,
        m.om.model.encoder.layer[15].attention.self.query_proj.weight.grad,
    ):
        assert mod_grad is not None and float(mod_grad.abs().sum().item()) > 0.0

    # Self-conditioned SoftDraftCarry (pass-1 gradient into gate_h, gate_e, slot_emb) + rolling loop
    m.zero_grad()
    wk2, wv2, wm2, _, _ = m.encode_per_token_kv(docs, pad_id=-1)
    ov_sc = m.memory.write_sparse_overlay(wk2[wm2], wv2[wm2], differentiable=True)
    sc_ids = torch.tensor([[m.bos_token_id, 50, 60, m.mask_token_id, m.mask_token_id, m.mask_token_id, m.eos_token_id]])
    sc_lbl = torch.tensor([[-100, -100, -100, 12, 34, 56, -100]])
    o_sc = m.forward_self_cond_draft(sc_ids, sc_lbl, prefix_len=3, draft_len=3, sparse_overlay=ov_sc, exact_kv=(wk2[wm2], wv2[wm2]), reuse_kb=True)
    assert o_sc["loss"] is not None and torch.isfinite(o_sc["loss"])
    o_sc["loss"].backward()
    for sg in (m.soft_draft_carry.gate_h.grad, m.soft_draft_carry.gate_e.grad, m.soft_draft_carry.slot_emb.weight.grad, m.mq_projector.proj.weight.grad):
        assert sg is not None and float(sg.abs().sum().item()) > 0.0
    m.eval()
    roll = m.generate_rolling_chunks(sc_ids[:, :3], window_len=4, commit_stride=2, max_chunks=2, refine_steps=2, blank_kb=True)
    assert roll.ndim == 2 and roll.shape[0] == 1


@pytest.mark.skipif(not _OMNI_CACHE.exists(), reason="OmniDeBERTa-300M-A115M-Base not cached locally")
def test_prefix_kv_cache_exact_parity_and_inv_sqrt_norm() -> None:
    lat_cfg = LatticeConfig(
        key_dim=64,
        value_dim=64,
        simplex_dim=8,
        num_paths=4,
        dyadic_depths=(2, 3),
        router_hidden_dim=64,
        router_num_layers=2,
        dtype="float32",
        seed=7,
    )
    m = OmniDeBERTaLatticeModel(
        lattice_config=lat_cfg,
        num_queries=4,
        num_kv_prefix_tokens=4,
        channel_context_dim=128,
        hyper_lora_rank=8,
        channel_dropout_prob=0.0,
        channel_norm_mode="inv_sqrt_active",
        init_gate=0.15,
        num_read_stages=2,
        writer_depth="full",
        kv_salience_top_k=4,
        exact_kv_top_k=4,
        unfreeze_mode="none",
        dtype=torch.float32,
        seed=7,
    )
    m.eval()
    m.memory.clear()
    m.exact_kv_bank.clear()

    # Exact 0.0 blank-KB parity preserved with channel_norm_mode="inv_sqrt_active"
    p_in = torch.tensor([[m.bos_token_id, 42, 108, 256, 512, 777, 888, 999, m.pad_token_id, m.pad_token_id]])
    with torch.no_grad():
        l_blank = m(p_in, attn_mode="bidir_chunk", blank_kb=True)["logits"]
        l_empty = m(p_in, attn_mode="bidir_chunk", blank_kb=False)["logits"]
    assert float((l_blank - l_empty).abs().max().item()) == 0.0

    # Populate Two-Speed KB + non-zero SoftDraftCarry gates so EVERY path runs during caching!
    with torch.no_grad():
        m.soft_draft_carry.gate_h.fill_(0.25)
        m.soft_draft_carry.gate_e.fill_(0.20)
        m.soft_draft_carry.slot_emb.weight.normal_(std=0.05)
        docs = torch.randint(10, 5000, (3, 10))
        m.ingest_per_token_documents(docs, clear_first=True)

        # Verify inv_sqrt_active scales stage-0 control residual by exact 1/sqrt(5) vs 1/sqrt(1)
        sx = torch.cat((p_in, torch.full((1, 4), m.mask_token_id), torch.tensor([[m.eos_token_id]])), dim=1)
        o_all = m(sx, attn_mode="prefix_bidir", prefix_len=p_in.shape[1], blank_kb=False, return_stage_packs=True)
        o_one = m(
            sx,
            attn_mode="prefix_bidir",
            prefix_len=p_in.shape[1],
            blank_kb=False,
            disabled_channels=("prefix_kv", "kv_edits", "ffn_hyperlora", "memory_token_reader"),
            return_stage_packs=True,
        )
        assert float(o_all["extras"]["mtr_norm"].item()) > 0.0
        c_all_0 = float(o_all["stage_packs"][-1]["control_deltas"][8].abs().max().item())
        c_one_0 = float(o_one["stage_packs"][-1]["control_deltas"][8].abs().max().item())
        ratio = c_all_0 / max(c_one_0, 1e-8)
        assert abs(ratio - (5.0 ** -0.5)) < 1e-5, f"Expected exact 1/sqrt(5) scaling at stage 0, got {ratio}"

        # Exact prefix KV cache parity across ALL 5 channels + SoftDraftCarry + padded prompt!
        g_c, h_c, l_c = m.generate_mask_predict(
            p_in, draft_len=6, refine_steps=3, use_soft_carry=True, reuse_kb=True, use_prefix_kv_cache=True, blank_kb=False, return_state=True
        )
        g_u, h_u, l_u = m.generate_mask_predict(
            p_in, draft_len=6, refine_steps=3, use_soft_carry=True, reuse_kb=True, use_prefix_kv_cache=False, blank_kb=False, return_state=True
        )
        diff_l = float((l_c - l_u).abs().max().item())
        diff_h = float((h_c - h_u).abs().max().item())
        assert diff_l < 1e-4, f"Prefix KV cache logit drift: {diff_l}"
        assert diff_h < 1e-4, f"Prefix KV cache hidden drift: {diff_h}"
        assert torch.equal(g_c, g_u), f"Prefix KV cache token mismatch: {g_c} vs {g_u}"

        # Also verify kb_query_scope="draft_only" preserves exact prefix KV cache parity & 0.0 prompt->KB overhead!
        m.kb_query_scope = "draft_only"
        g_dc, h_dc, l_dc = m.generate_mask_predict(
            p_in, draft_len=6, refine_steps=3, use_soft_carry=True, reuse_kb=True, use_prefix_kv_cache=True, blank_kb=False, return_state=True
        )
        g_du, h_du, l_du = m.generate_mask_predict(
            p_in, draft_len=6, refine_steps=3, use_soft_carry=True, reuse_kb=True, use_prefix_kv_cache=False, blank_kb=False, return_state=True
        )
        assert float((l_dc - l_du).abs().max().item()) < 1e-4
        assert float((h_dc - h_du).abs().max().item()) < 1e-4
        assert torch.equal(g_dc, g_du)
        m.kb_query_scope = "all"


def test_agent_datasets_zero_group_leak_and_metrics() -> None:
    from bench.agent_datasets import (
        file_hit_match,
        load_agent_datasets,
        sql_exec_tokens_f1,
        tool_name_match,
    )

    tr, ev = load_agent_datasets(max_train_per_family=200, max_eval_per_family=60, seed=42)
    assert tr and ev
    for fam, ev_exs in ev.items():
        tr_groups = {e.group_key for e in tr if e.family == fam}
        ev_groups = {e.group_key for e in ev_exs}
        assert ev_exs, f"Empty eval split for {fam}"
        assert not (tr_groups & ev_groups), f"Group leakage in {fam}: {tr_groups & ev_groups}"
    assert tool_name_match('Action: get_weather with Action Input: {"city": "NYC"}', "Action: get_weather with Action Input: {}") == 1.0
    assert file_hit_match("src/foo/bar.py :: return 1", "src/foo/bar.py :: return 2") == 1.0
    assert sql_exec_tokens_f1("SELECT name FROM users", "select name from users where id=1") > 0.6

