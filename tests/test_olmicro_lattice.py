"""Invariant tests for pretrained ``allenai/olmicro-275m-base`` + Two-Speed Lattice KB."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from bench.olmicro_lattice import (
    FP32SparseDeltaMetaKB,
    OLMICRO_MODEL_ID,
    OlmicroLatticeModel,
    load_olmicro_tokenizer,
)
from lattice_memory import LatticeConfig

_OLMICRO_CACHE = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / f"models--{OLMICRO_MODEL_ID.replace('/', '--')}"
)


@pytest.mark.skipif(not _OLMICRO_CACHE.exists(), reason="allenai/olmicro-275m-base not cached locally")
def test_olmicro_lattice_parity_zero_leak_and_grads() -> None:
    tok = load_olmicro_tokenizer()
    lat_cfg = LatticeConfig(
        key_dim=64,
        value_dim=64,
        simplex_dim=8,
        num_paths=4,
        dyadic_depths=(2, 3),
        router_hidden_dim=64,
        router_num_layers=2,
        scratchpad_dim=64,
        walker_ffn_mult=1.0,
        dtype="float32",
        seed=42,
    )
    m = OlmicroLatticeModel(
        lattice_config=lat_cfg,
        num_queries=4,
        num_kv_prefix_tokens=4,
        channel_context_dim=128,
        hyper_lora_rank=8,
        channel_dropout_prob=0.0,
        channel_norm_mode="inv_sqrt_active",
        init_gate=0.1,
        num_read_stages=1,
        kv_salience_top_k=4,
        exact_kv_top_k=4,
        unfreeze_mode="upper",
        dtype=torch.float32,
        seed=42,
    )
    assert m.full_attn_upper_layers == (9,)
    m.eval()
    m.memory.clear()
    m.exact_kv_bank.clear()

    # 1. Exact blank-KB parity vs vanilla pretrained OlmicroForCausalLM
    ids = torch.tensor([tok.encode("The capital of France is", add_special_tokens=False)], dtype=torch.long)
    with torch.no_grad():
        raw_l = m.lm(input_ids=ids, use_cache=False).logits
        ad_b = m(ids, blank_kb=True)["logits"]
        ad_e = m(ids, blank_kb=False)["logits"]
    assert float((raw_l - ad_b).abs().max().item()) < 1e-4
    assert float((ad_b - ad_e).abs().max().item()) == 0.0

    # 1b. Step-0 Unified Single Key Space invariant: write key & read query q0 on identical context have cos == 1.000!
    with torch.no_grad():
        wk_id, _, _, _, _ = m.encode_per_token_kv(ids, pad_id=-1, salience_top_k=0, use_suffix=False)
        _, h_tap = m._encode_trunk_with_tap(ids, torch.ones_like(ids, dtype=torch.long))
        rq_id = m.mq_projector.encode_read_queries(h_tap[:, :-1, :], stage_idx=0)
        cos_0 = (wk_id.float() * rq_id[:, :, 0, :].float()).sum(dim=-1)
        assert float(cos_0.min().item()) > 0.9999, f"Expected step-0 exact key alignment, got min cos={cos_0.min().item()}"
        cos_all = (wk_id.unsqueeze(-2).float() * rq_id.float()).sum(dim=-1)
        assert float(cos_all.mean().item()) > 0.95, f"Expected Q heads aligned at step 0, got mean cos={cos_all.mean().item()}"

    # 2. Exact 0.0 prefix leak in reverse-chunk suffix hindsight (chunk 1 NEVER sees chunk 0, DOES see chunk 2!)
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

    # 3. Live gradients through Two-Speed ExactKVBank + all 5 wide channels + upper Olmicro layer
    m.train()
    docs = torch.randint(10, 5000, (2, 8))
    wk, wv, wm, _, _ = m.encode_per_token_kv(docs, pad_id=-1)
    ov = m.memory.write_sparse_overlay(wk[wm], wv[wm], differentiable=True)
    out = m(ids, ids, kb_slice_start=max(0, ids.shape[1] - 3), sparse_overlay=ov, exact_kv=(wk[wm], wv[wm]))
    assert out["loss"] is not None and torch.isfinite(out["loss"])
    assert float(out["extras"]["mtr_norm"].item()) > 0.0
    out["loss"].backward()
    for g in (
        m.kv_editor.kv_projs["9"].weight.grad,
        m.kv_editor.prefix_kv_projs["9"].weight.grad,
        m.ffn_hyper_lora.b_gen["5"].weight.grad,
        m.control_projector.layer_projs["6"].weight.grad,
        m.memory_token_reader.out_proj.weight.grad,
        m.lm.model.layers[9].self_attn.q_proj.weight.grad,
    ):
        assert g is not None and float(g.abs().sum().item()) > 0.0

    # 4. Native OlmicroDynamicCache AR generation matches uncached multi-token prediction even with active ctx_attn!
    m.eval()
    with torch.no_grad():
        m.mq_projector.ctx_o.weight.fill_(0.02)
        m.memory_token_reader.copy_scale.fill_(2.0)
    m.ingest_per_token_documents(docs, clear_first=True, salience_top_k=4, exact_salience_top_k=0)
    # Full ExactKVBank coverage stores all valid transitions + target_ids for recall@K!
    assert len(m.exact_kv_bank) == int(docs.shape[0] * (docs.shape[1] - 1))
    assert m.exact_kv_bank.target_ids is not None
    assert m.exact_kv_bank.doc_ids is not None
    with torch.no_grad():
        gen_knn = m.generate_ar(ids, max_new_tokens=2, blank_kb=False, kb_source="knn_lm_copy")
    assert gen_knn.shape == (1, 2)
    with torch.no_grad():
        gen = m.generate_ar(ids, max_new_tokens=3, blank_kb=False)
        uncached_t0 = m(ids, kb_slice_start=ids.shape[1] - 1, blank_kb=False)["logits"][:, -1, :].argmax(dim=-1)
        seq_1 = torch.cat((ids, gen[:, :1]), dim=1)
        uncached_t1 = m(seq_1, kb_slice_start=ids.shape[1] - 1, blank_kb=False)["logits"][:, -1, :].argmax(dim=-1)
    assert gen.shape == (1, 3)
    assert int(gen[0, 0].item()) == int(uncached_t0[0].item())
    assert int(gen[0, 1].item()) == int(uncached_t1[0].item())

    # 4b. Direct retrieval_infonce_loss drives live gradients into UnifiedKeySpace causal binder!
    m.train()
    m.zero_grad(set_to_none=True)
    wk2, wv2, wm2, wt2, _ = m.encode_per_token_kv(docs, salience_top_k=0)
    o_q2 = m(docs[:1], docs[:1], blank_kb=False, exact_kv=(wk2[wm2], wv2[wm2]))
    info_l, st_i = m.retrieval_infonce_loss(
        o_q2["q_read"][:, :-1], docs[:1, 1:], wk2[wm2], wt2[wm2], tau=16.0
    )
    (o_q2["loss"] + info_l).backward()
    assert m.mq_projector.ctx_o.weight.grad is not None and float(m.mq_projector.ctx_o.weight.grad.abs().sum()) > 0.0
    assert m.memory_token_reader.copy_scale.grad is not None and float(m.memory_token_reader.copy_scale.grad.abs().sum()) > 0.0
    assert 0.0 <= st_i["top1_acc"] <= 1.0

    # 5. Move #2: FP32SparseDeltaMetaKB lowers loss on frozen trunk + frozen INT4 table without touching blank rows!
    m.memory.clear()
    lat_int4 = LatticeConfig(
        key_dim=64, value_dim=64, simplex_dim=8, num_paths=4, dyadic_depths=(2, 3),
        router_hidden_dim=64, router_num_layers=2, scratchpad_dim=64, walker_ffn_mult=1.0, dtype="int4", seed=42,
    )
    m_i4 = OlmicroLatticeModel(
        lattice_config=lat_int4, num_queries=2, num_kv_prefix_tokens=2, channel_context_dim=64,
        hyper_lora_rank=4, channel_dropout_prob=0.0, init_gate=0.25, num_read_stages=1,
        kv_salience_top_k=8, exact_salience_top_k=0, exact_kv_top_k=0, unfreeze_mode="none", dtype=torch.float32, seed=42,
    )
    m_i4.eval()
    m_i4.ingest_per_token_documents(docs, clear_first=True)
    for p in m_i4.parameters():
        p.requires_grad_(False)
    delta_kb = FP32SparseDeltaMetaKB(m_i4.memory, lr=0.1, anchor_weight=0.0)
    with torch.no_grad():
        loss_before = float(m_i4(ids, ids, blank_kb=False)["loss"].item())
    for _ in range(3):
        probe: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            _ = m_i4(ids, blank_kb=False, sparse_leaves=probe)
        act_ids = delta_kb._register_touched(probe)
        ov_d, u_ids, d_vals = delta_kb.build_overlay(ids.device, active_ids=act_ids, requires_grad=True)
        o_m = m_i4(ids, ids, blank_kb=False, sparse_overlay=ov_d)
        o_m["loss"].backward()
        delta_kb.apply_grads(u_ids, d_vals)
    assert delta_kb.touched_node_count > 0
    eval_ov, _, _ = delta_kb.build_overlay(ids.device, requires_grad=False)
    with torch.no_grad():
        loss_after = float(m_i4(ids, ids, blank_kb=False, sparse_overlay=eval_ov)["loss"].item())
    assert loss_after < loss_before, f"Expected FP32 sparse delta meta-KB to lower loss: {loss_before} -> {loss_after}"
    assert delta_kb.consolidate_into_memory() == delta_kb.touched_node_count
