"""Unit tests for first-class ``lattice_memory.episodic`` primitives."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from lattice_memory import (
    DeltaNetUnifiedKeySpace,
    DifferentiableLatticeMemory,
    ExactKVBank,
    FP32SparseDeltaMetaKB,
    GatedDeltaNetBlock,
    HybridCopyGate,
    LatticeConfig,
    UnifiedKeySpace,
    WalkTrajectoryDeltaNet,
    retrieval_infonce_loss,
)


def test_unified_key_space_step0_parity_causality_and_asymmetric_adapters() -> None:
    torch.manual_seed(7)
    ks = UnifiedKeySpace(in_dim=32, key_dim=32, num_queries=4, num_extra_stages=1, seed=7)
    x = torch.randn(2, 6, 32)
    kw = ks.encode_write_key(x)
    qr = ks.encode_read_queries(x, stage_idx=0)
    cos = (kw * qr[:, :, 0, :]).sum(dim=-1)
    assert float(cos.min().item()) > 0.99999

    # Strict causality in _bind_context even after non-zero ctx_o weights
    with torch.no_grad():
        ks.ctx_o.weight.normal_(std=0.2)
    x_mod = x.clone()
    x_mod[:, 4:, :] += 5.0
    assert torch.allclose(ks.encode_write_key(x)[:, :4], ks.encode_write_key(x_mod)[:, :4], atol=1e-5)

    # Inverse-causal suffix hindsight mask (k_c >= q_c across 2 chunks of length 3):
    # Chunk 1 (positions 3..5) MUST have exact 0.0 leak from Chunk 0 (positions 0..2),
    # while Chunk 0 CAN attend bidirectionally to Chunk 1!
    c_ids = torch.tensor([0, 0, 0, 1, 1, 1])
    rev_mask = (c_ids.unsqueeze(0) >= c_ids.unsqueeze(1)).unsqueeze(0).unsqueeze(0)  # (1, 1, 6, 6)
    x_pref_mod = x.clone()
    x_pref_mod[:, :3, :] += 9.0
    kw_rev_a = ks.encode_write_key(x, attn_mask=rev_mask)
    kw_rev_b = ks.encode_write_key(x_pref_mod, attn_mask=rev_mask)
    assert torch.allclose(kw_rev_a[:, 3:], kw_rev_b[:, 3:], atol=1e-5)
    assert float((kw_rev_a[:, :3] - kw_rev_b[:, :3]).abs().max().item()) > 1e-3

    # Asymmetric adapters let write & read keys separate cleanly when phrasing differs
    with torch.no_grad():
        ks.write_adapter.weight.normal_(std=0.1)
        ks.read_adapter.weight.normal_(std=0.1)
    kw2 = ks.encode_write_key(x)
    qr2 = ks.encode_read_queries(x, stage_idx=0)[:, :, 0, :]
    assert float((kw2 - qr2).abs().max().item()) > 1e-3


def test_retrieval_infonce_loss_and_absent_repulsion() -> None:
    torch.manual_seed(11)
    sims = torch.tensor(
        [
            [0.9, 0.1, -0.2, 0.0],
            [0.5, 0.4, 0.3, 0.0],
        ],
        requires_grad=True,
    )
    pos_mask = torch.tensor([[True, False, False, False], [False, False, False, False]])
    valid_mask = torch.tensor([[True, True, True, False], [True, True, True, False]])
    absent_mask = torch.tensor([False, True])
    loss, top1 = retrieval_infonce_loss(sims, pos_mask, valid_mask, absent_mask=absent_mask, tau=16.0, absent_margin=0.2)
    assert torch.isfinite(loss)
    assert float(top1.item()) == 1.0
    loss.backward()
    assert sims.grad is not None and torch.isfinite(sims.grad).all()
    # Absent query's highest-cosine slot (0.5 > 0.2 margin) must receive positive push-down grad
    assert float(sims.grad[1, 0].item()) > 0.0


def test_exact_kv_bank_strict_recall_knn_copy_and_payload_roundtrip() -> None:
    bank = ExactKVBank(max_entries=16)
    base_logits = torch.zeros(1, 2, 100)
    q_empty = F.normalize(torch.randn(1, 2, 2, 16), dim=-1)
    # Exact empty-bank parity
    assert torch.equal(bank.knn_interpolate_logits(base_logits, q_empty), base_logits)

    k0 = F.normalize(torch.tensor([1.0] + [0.0] * 15), dim=-1)
    k1 = F.normalize(torch.tensor([0.0, 1.0] + [0.0] * 14), dim=-1)
    keys = torch.stack([k0, k1], dim=0)
    vals = torch.randn(2, 24)
    # Both docs happen to contain token 42, but doc 0 is the gold doc for query 0 and doc 1 for query 1!
    tids = torch.tensor([42, 42], dtype=torch.long)
    dids = torch.tensor([10, 20], dtype=torch.long)
    bank.set_entries(keys, vals, target_ids=tids, doc_ids=dids)

    # Query matching k1 (doc 20) while asking for gold doc 10 -> MUST NOT get strict recall credit!
    q_wrong_doc = k1.view(1, 1, 1, 16)
    strict_miss = bank.measure_strict_recall(
        q_wrong_doc,
        gold_target_ids=torch.tensor([[42]]),
        gold_doc_ids=torch.tensor([[10]]),
        top_k=1,
    )
    assert strict_miss["doc_hit_at_1"] == 0.0
    assert strict_miss["strict_tok_recall_at_1"] == 0.0

    # Query matching k0 (doc 10) -> strict hit == 1.0 and kNN copy picks token 42
    q_right = k0.view(1, 1, 1, 16)
    strict_hit = bank.measure_strict_recall(
        q_right,
        gold_target_ids=torch.tensor([[42]]),
        gold_doc_ids=torch.tensor([[10]]),
        top_k=1,
    )
    assert strict_hit["doc_hit_at_1"] == 1.0
    assert strict_hit["strict_tok_recall_at_1"] == 1.0
    out_logits = bank.knn_interpolate_logits(torch.zeros(1, 1, 100), q_right, top_k=2, temp=32.0)
    assert int(out_logits.argmax(dim=-1).item()) == 42

    # Roundtrip payload & swap_payloads
    reloaded = ExactKVBank.from_payload(bank.to_payload())
    assert len(reloaded) == 2 and reloaded.doc_ids is not None
    assert torch.equal(reloaded.doc_ids, dids)
    swapped = bank.swap_payloads()
    assert swapped.doc_ids is not None and int(swapped.doc_ids[0].item()) == 20


def test_fp32_sparse_delta_meta_kb_int4_adaptation_and_consolidation() -> None:
    torch.manual_seed(3)
    cfg = LatticeConfig(
        key_dim=16,
        value_dim=16,
        simplex_dim=8,
        dyadic_depths=(2, 3),
        num_paths=4,
        step_top_k=2,
        dtype="int4",
    )
    mem = DifferentiableLatticeMemory(cfg)
    keys = F.normalize(torch.randn(12, 16), dim=-1)
    vals = torch.randn(12, 16)
    mem.write_two_pass([(keys, vals)])

    target = torch.ones(12, 16)
    meta = FP32SparseDeltaMetaKB(mem, lr=0.25, anchor_weight=0.0)
    before = F.mse_loss(mem.read(keys).values, target).item()
    for _ in range(15):
        probe_leaves: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            mem.read(keys, sparse_leaves=probe_leaves)
        active = meta._register_touched(probe_leaves)
        ov, used, d_vals = meta.build_overlay(keys.device, active_ids=active, requires_grad=True)
        out = mem.read(keys, sparse_overlay=ov).values
        loss = F.mse_loss(out, target)
        loss.backward()
        meta.apply_grads(used, d_vals)
    ov_after, _, _ = meta.build_overlay(keys.device, requires_grad=False)
    after_fp32 = F.mse_loss(mem.read(keys, sparse_overlay=ov_after).values, target).item()
    assert after_fp32 < before * 0.5
    assert meta.touched_node_count > 0

    consolidated = meta.consolidate_into_memory()
    assert consolidated == meta.touched_node_count
    after_int4 = F.mse_loss(mem.read(keys).values, target).item()
    assert after_int4 < before * 0.6


def test_hybrid_copy_gate_empty_parity_grads_and_overwrite() -> None:
    torch.manual_seed(19)
    gate = HybridCopyGate(top_k=4, init_temp=32.0, max_lambda=0.92)
    base_logits = torch.randn(2, 3, 64, requires_grad=True)
    q = F.normalize(torch.randn(2, 3, 2, 16), dim=-1)
    empty_bank = ExactKVBank()
    # Exact empty-bank parity
    assert torch.equal(gate(base_logits, q, bank=empty_bank), base_logits)

    # Populate bank, verify overwrite supersedes matching key cleanly
    k0 = F.normalize(torch.tensor([1.0] + [0.0] * 15), dim=-1)
    k1 = F.normalize(torch.tensor([0.0, 1.0] + [0.0] * 14), dim=-1)
    bank = ExactKVBank()
    bank.set_entries(torch.stack([k0, k1]), torch.randn(2, 16), target_ids=torch.tensor([11, 22]), doc_ids=torch.tensor([0, 1]))
    bank.append_entries(k0.unsqueeze(0), torch.randn(1, 16), target_ids=torch.tensor([55]), doc_ids=torch.tensor([2]), overwrite=True)
    assert len(bank) == 2
    assert bank.target_ids is not None and 55 in bank.target_ids.tolist() and 11 not in bank.target_ids.tolist()

    # Differentiable gate updates cleanly under CE
    out = gate(base_logits, k0.view(1, 1, 1, 16).expand(2, 3, 1, 16), bank=bank)
    loss = F.cross_entropy(out.reshape(-1, 64), torch.full((6,), 55, dtype=torch.long))
    loss.backward()
    assert gate.feat_w.grad is not None and torch.isfinite(gate.feat_w.grad).all()
    assert gate.bias.grad is not None and torch.isfinite(gate.bias.grad).all()

    # Repeated-session majority consensus: 6 copies of majority token 55 + 2 exceptions (77, 88) all at cos=1.0
    # MUST still fire the consensus gate strongly and predict 55!
    rep_bank = ExactKVBank()
    rep_k = k0.unsqueeze(0).expand(8, 16).clone()
    rep_t = torch.tensor([55, 55, 55, 55, 55, 55, 77, 88], dtype=torch.long)
    rep_bank.set_entries(rep_k, torch.randn(8, 16), target_ids=rep_t)
    with torch.no_grad():
        out_rep = gate(torch.zeros(1, 1, 64), k0.view(1, 1, 1, 16), bank=rep_bank)
    assert int(out_rep.argmax(dim=-1).item()) == 55
    assert gate._last_mean_lam > 0.70

    # 2-level coarse-to-fine doc_boost elevates same-document tokens over slightly closer wrong-doc distractors
    b_hier = ExactKVBank(doc_boost=0.40)
    # Doc 0 centroid points along e0; Doc 1 centroid points along e1.
    e0 = F.normalize(torch.tensor([1.0, 0.0] + [0.0] * 14), dim=-1)
    e1 = F.normalize(torch.tensor([0.0, 1.0] + [0.0] * 14), dim=-1)
    # Wrong-doc token in Doc 1 happens to have slightly higher raw token cos (0.85 vs 0.80) with q=e0,
    # while Doc 0's other tokens anchor Doc 0's centroid cleanly to e0!
    k_good = F.normalize(0.80 * e0 + 0.60 * e1, dim=-1)
    k_anchor = e0.clone()
    k_wrong = F.normalize(0.85 * e0 + 0.5268 * e1, dim=-1)
    k_wrong_anchor = e1.clone()
    keys_h = torch.stack([k_good, k_anchor, k_anchor, k_wrong, k_wrong_anchor, k_wrong_anchor])
    tids_h = torch.tensor([99, 1, 2, 88, 3, 4], dtype=torch.long)
    dids_h = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
    b_hier.set_entries(keys_h, torch.randn(6, 16), target_ids=tids_h, doc_ids=dids_h)
    pack_h = b_hier.lookup_target_and_doc_ids(e0.view(1, 1, 1, 16), top_k=2)
    assert pack_h is not None and pack_h[1] is not None
    assert int(pack_h[1][0, 0, 0].item()) == 0  # Doc 0 wins top-1 via coarse centroid boost!


def test_gated_deltanet_keyspace_and_walk_cursor_parity_causality_and_grads() -> None:
    torch.manual_seed(29)
    # Test chunk_size=8 across T=25 so chunked WY solve exercises multiple chunks AND exact O(1) AR parity!
    block = GatedDeltaNetBlock(dim=32, num_heads=4, kernel_size=4, chunk_size=8, seed=29)
    x = torch.randn(2, 25, 32)
    # Step-0 exact 0-delta identity
    y0, _ = block(x)
    assert torch.allclose(y0, x, atol=1e-6)

    # Non-zero out_proj: verify bit-exact chunked WY vs token-by-token O(1) AR state parity & strict causality
    with torch.no_grad():
        block.out_proj.weight.normal_(std=0.2)
    y_full, st_full = block(x)
    state = None
    step_outs = []
    for t in range(x.shape[1]):
        yt, state = block(x[:, t : t + 1, :], state=state)
        step_outs.append(yt)
    y_step = torch.cat(step_outs, dim=1)
    assert float((y_full - y_step).abs().max().item()) < 1e-4
    assert state is not None and float((st_full[1] - state[1]).abs().max().item()) < 1e-4

    # Strict causality
    x_fut = x.clone()
    x_fut[:, 12:, :] += 7.0
    y_fut, _ = block(x_fut)
    assert torch.allclose(y_full[:, :12], y_fut[:, :12], atol=1e-5)

    # DeltaNetUnifiedKeySpace: step-0 cos == 1.000
    dks = DeltaNetUnifiedKeySpace(in_dim=32, key_dim=32, num_queries=4, num_extra_stages=1, seed=29)
    kw = dks.encode_write_key(x)
    qr = dks.encode_read_queries(x, stage_idx=0)
    assert float((kw * qr[:, :, 0, :]).sum(dim=-1).min().item()) > 0.99999

    # WalkTrajectoryDeltaNet: step-0 exact identity + exact full-seq vs T=1 AR parity + live grads!
    cursor = WalkTrajectoryDeltaNet(key_dim=32, value_dim=24, cursor_dim=32, meta_dim=2, kernel_size=4, seed=29)
    ret_v = torch.randn(2, 11, 24)
    meta = torch.rand(2, 11, 2)
    qr11 = qr[:, :11]
    q_ref0, _ = cursor(qr11, ret_v, walk_meta=meta)
    assert torch.allclose(q_ref0, qr11, atol=1e-5)
    with torch.no_grad():
        cursor.delta_q_proj.weight.normal_(std=0.1)
    q_full, _ = cursor(qr11, ret_v, walk_meta=meta)
    w_st = None
    q_steps = []
    for t in range(11):
        qt, w_st = cursor(qr11[:, t : t + 1], ret_v[:, t : t + 1], walk_meta=meta[:, t : t + 1], state=w_st)
        q_steps.append(qt)
    assert float((q_full - torch.cat(q_steps, dim=1)).abs().max().item()) < 1e-4

    # Strict causality: changing ret_v[:, 6:] cannot affect t < 6
    ret_v_mod = ret_v.clone()
    ret_v_mod[:, 6:, :] += 5.0
    q_mod, _ = cursor(qr11, ret_v_mod, walk_meta=meta)
    assert torch.allclose(q_full[:, :6], q_mod[:, :6], atol=1e-5)
    q_full.sum().backward()
    assert cursor.delta_q_proj.weight.grad is not None and torch.isfinite(cursor.delta_q_proj.weight.grad).all()
    assert cursor.deltanet.out_proj.weight.grad is not None and float(cursor.deltanet.out_proj.weight.grad.abs().sum().item()) > 0.0


def test_audit_regressions_negative_tids_sink_grad_and_t1_parity() -> None:
    from bench.baselines import PerTokenKVWriter, _cross_attend_rich_slots

    torch.manual_seed(77)
    # 1. UnifiedKeySpace._bind_context T=1 must match t=0 of T>1 even with non-zero ctx_o!
    uks = UnifiedKeySpace(in_dim=16, key_dim=16, num_queries=2, seed=77)
    with torch.no_grad():
        uks.ctx_o.weight.normal_(std=0.2)
    x_seq = torch.randn(2, 5, 16)
    k_seq = uks.encode_write_key(x_seq)
    k_t1 = uks.encode_write_key(x_seq[:, :1, :])
    assert torch.allclose(k_t1[:, 0, :], k_seq[:, 0, :], atol=1e-5)

    # 2. ExactKVBank.knn_interpolate_logits & HybridCopyGate mask -1 target_ids and preserve exact base_logits on miss!
    bank = ExactKVBank(doc_boost=0.3)
    k0 = F.normalize(torch.tensor([[1.0] + [0.0] * 15]), dim=-1)
    bank.set_entries(k0, torch.randn(1, 16), target_ids=torch.tensor([-1]), doc_ids=torch.tensor([0]))
    base = torch.randn(1, 1, 32, requires_grad=True)
    out_knn = bank.knn_interpolate_logits(base.detach(), k0.view(1, 1, 1, 16), top_k=4)
    assert torch.equal(out_knn, base.detach())
    gate = HybridCopyGate(top_k=4)
    out_hyb = gate(base, k0.view(1, 1, 1, 16), bank=bank)
    assert torch.equal(out_hyb, base)
    # Anti-aligned query (peak_cos < 0) also returns exact base_logits with intact gradient!
    bank.set_entries(k0, torch.randn(1, 16), target_ids=torch.tensor([7]), doc_ids=torch.tensor([0]))
    out_neg = gate(base, (-k0).view(1, 1, 1, 16), bank=bank)
    assert torch.equal(out_neg, base)
    out_neg.sum().backward()
    assert base.grad is not None and torch.allclose(base.grad, torch.ones_like(base))

    # 3. Whole-document replacement when overwrite=True with overlapping doc_ids!
    k_doc0 = F.normalize(torch.randn(3, 16), dim=-1)
    k_doc1 = F.normalize(torch.randn(3, 16), dim=-1)
    bank.set_entries(
        torch.cat([k_doc0, k_doc1], dim=0),
        torch.randn(6, 16),
        target_ids=torch.tensor([1, 2, 3, 4, 5, 6]),
        doc_ids=torch.tensor([10, 10, 10, 20, 20, 20]),
    )
    k_doc0_new = F.normalize(torch.randn(2, 16), dim=-1)
    bank.append_entries(
        k_doc0_new,
        torch.randn(2, 16),
        target_ids=torch.tensor([99, 98]),
        doc_ids=torch.tensor([10, 10]),
        overwrite=True,
    )
    assert len(bank) == 5  # 3 entries from doc 20 + 2 new entries from doc 10 (all 3 old doc 10 evicted!)
    assert bank.target_ids is not None and sorted(bank.target_ids.tolist()) == [4, 5, 6, 98, 99]

    # 4. _cross_attend_rich_slots has live non-zero gradient on sink_logit (both multi-query & single-query!)
    for q_shape in ((2, 3, 4, 16), (2, 3, 16)):
        q_t = torch.randn(*q_shape)
        k_s = torch.randn(2, 3, 6, 16)
        v_s = torch.randn(2, 3, 6, 16)
        sc = torch.full((2, 3, 6), 0.7)
        prior = torch.zeros(6)
        sc_scale = torch.tensor(4.0)
        sink_p = torch.tensor(0.5, requires_grad=True)
        out_ca = _cross_attend_rich_slots(q_t, k_s, v_s, sc, prior, sc_scale, sink_p)
        out_ca.pow(2).sum().backward()
        assert sink_p.grad is not None and float(sink_p.grad.abs().item()) > 1e-4
        # Exact 0 -> 0 blank-KB abstention preserved!
        out_zero = _cross_attend_rich_slots(q_t, k_s, v_s, torch.zeros_like(sc), prior, sc_scale, sink_p.detach())
        assert float(out_zero.abs().max().item()) == 0.0

    # 5. PerTokenKVWriter.emit handles seq_len < 2 cleanly!
    writer = PerTokenKVWriter(hidden_dim=16, key_dim=16, value_dim=16)
    ek, ev, em, et, es = writer.emit(
        torch.randn(2, 1, 16), torch.ones(2, 1, dtype=torch.long), valid_mask=torch.ones(2, 1, dtype=torch.bool)
    )
    assert ek.shape == (2, 0, 16) and ev.shape == (2, 0, 16) and em.shape == (2, 0) and et.shape == (2, 0) and es.shape == (2, 0)


def test_contextual_retrieval_doc_momentum_key_echo_neg_queue_and_contrast_margin() -> None:
    from lattice_memory import CausalDocMomentum, KeyEchoCodec, NegativeKeyQueue

    torch.manual_seed(109)
    # 1. CausalDocMomentum: bit-exact parallel vs O(1) AR step parity + strict causality + live grads!
    mom = CausalDocMomentum(hidden_dim=24, init_gamma_logit=2.0)
    with torch.no_grad():
        mom.salience_proj.weight.normal_(std=0.2)
    h = torch.randn(2, 10, 24)
    q = F.normalize(torch.randn(2, 10, 3, 16), dim=-1)
    dk = F.normalize(torch.randn(7, 16), dim=-1)
    ev_full, st_full = mom(h, q, dk, slice_start=0)
    st = None
    step_evs = []
    for t in range(10):
        et, st = mom(h[:, t : t + 1], q[:, t : t + 1], dk, state=st)
        step_evs.append(et)
    ev_step = torch.cat(step_evs, dim=1)
    assert float((ev_full - ev_step).abs().max().item()) < 1e-5
    assert st is not None and float((st_full[0] - st[0]).abs().max().item()) < 1e-5
    # Strict causality: mutating t >= 5 cannot affect t < 5!
    h_mut = h.clone()
    h_mut[:, 5:, :] += 6.0
    ev_mut, _ = mom(h_mut, q, dk, slice_start=0)
    assert torch.allclose(ev_full[:, :5], ev_mut[:, :5], atol=1e-5)
    # Live gradients into salience_proj & raw_gamma
    ev_full.pow(2).sum().backward()
    assert mom.salience_proj.weight.grad is not None and float(mom.salience_proj.weight.grad.abs().sum().item()) > 0.0
    assert mom.raw_gamma.grad is not None and float(mom.raw_gamma.grad.abs().item()) > 0.0

    # 2. KeyEchoCodec: clean hit preserves high score, 32-fact collision collapses to exact 0 via echo_floor,
    #    presence-saturated tanh(4*score) ensures clean deep d=8 cell (score=0.37) beats collided d=2 (score=1.0)!
    codec = KeyEchoCodec(key_dim=64, value_dim=128, echo_dim=32, echo_floor=0.35, seed=109)
    k_match = F.normalize(torch.randn(1, 64), dim=-1)
    v_raw = torch.randn(1, 128)
    v_clean = codec.pack_write_values(k_match, v_raw)
    # Simulate 32 unrelated colliding facts averaged in one cell
    k_col = F.normalize(torch.randn(32, 64), dim=-1)
    v_col = codec.pack_write_values(k_col, torch.randn(32, 128)).mean(dim=0, keepdim=True)
    v_wrong = codec.pack_write_values(-k_match, torch.randn(1, 128))
    slots = torch.stack([v_clean[0], v_col[0], v_wrong[0], v_clean[0]], dim=0).view(1, 1, 4, 128)
    scores = torch.tensor([[[0.37, 1.0, 1.0, 0.0]]])
    slots_out, cal_sc = codec.calibrate_read_slots(k_match.view(1, 1, 1, 64), slots, scores, zero_echo_channels=True)
    assert float(cal_sc[0, 0, 0].item()) > 0.85  # clean deep d=8 cell (score=0.37) stays high (~0.90)!
    assert float(cal_sc[0, 0, 1].item()) < 0.05  # 32-fact collided d=2 cell (score=1.0) crushed near 0!
    assert float(cal_sc[0, 0, 2].item()) == 0.0  # anti-aligned wrong fact -> exact 0.0!
    assert float(cal_sc[0, 0, 3].item()) == 0.0  # empty cell (score=0.0) -> exact 0.0 blank-KB parity!
    assert float(slots_out[..., -32:].abs().max().item()) == 0.0  # echo channels zeroed before value readout!

    # 2b. ExactKVBank score_floor zeroes out low-cosine misses cleanly while keeping exact matches at 1.0!
    b_fl = ExactKVBank(score_floor=0.30)
    e0 = F.normalize(torch.tensor([[1.0] + [0.0] * 15]), dim=-1)
    e1 = F.normalize(torch.tensor([[0.20, 0.9798] + [0.0] * 14]), dim=-1)
    b_fl.set_entries(torch.cat([e0, e1], dim=0), torch.randn(2, 16), target_ids=torch.tensor([1, 2]))
    _, sc_fl_hit = b_fl.lookup(e0.view(1, 1, 1, 16), top_k=2)
    assert float(sc_fl_hit[0, 0, 0].item()) > 0.99  # exact hit unaffected
    assert float(sc_fl_hit[0, 0, 1].item()) == 0.0  # cos=0.20 < score_floor=0.30 -> exact 0.0!
    b_fl_rt = ExactKVBank.from_payload(b_fl.to_payload())
    assert abs(b_fl_rt.score_floor - 0.30) < 1e-6

    # 3. HybridCopyGate contrast_margin rejects noisy large-pool ties while firing on clean unique hits!
    gate = HybridCopyGate(top_k=8)
    q_t = F.normalize(torch.tensor([[1.0] + [0.0] * 15]), dim=-1)
    # Noisy pool: 8 competing DIFFERENT tokens all at cos ~ 0.65 (orthogonalized so contrast_margin == 0.0)
    r_raw = torch.randn(8, 16)
    r_orth = F.normalize(r_raw - (r_raw * q_t).sum(dim=-1, keepdim=True) * q_t, dim=-1)
    noise_k = F.normalize(0.65 * q_t.expand(8, -1) + 0.76 * r_orth, dim=-1)
    b_noise = ExactKVBank()
    b_noise.set_entries(noise_k, torch.randn(8, 16), target_ids=torch.arange(10, 18))
    with torch.no_grad():
        _ = gate(torch.zeros(1, 1, 64), q_t.view(1, 1, 1, 16), bank=b_noise)
        lam_noise = gate._last_mean_lam
    # Sharp hit: 1 exact match at cos = 0.95 vs 7 distractors at cos ~ 0.30 (contrast_margin ~ 0.65)
    sharp_k = torch.cat([q_t, F.normalize(torch.randn(7, 16), dim=-1)], dim=0)
    b_sharp = ExactKVBank()
    b_sharp.set_entries(sharp_k, torch.randn(8, 16), target_ids=torch.arange(20, 28))
    with torch.no_grad():
        out_sharp = gate(torch.zeros(1, 1, 64), q_t.view(1, 1, 1, 16), bank=b_sharp)
        lam_sharp = gate._last_mean_lam
    assert lam_noise < 0.25 and lam_sharp > 0.75 and int(out_sharp.argmax(dim=-1).item()) == 20

    # 4. WalkTrajectoryDeltaNet preserve_anchor_q0 keeps q0 bit-identical while steering q1..q3
    #    with Rocchio PRF (k_prf) + same-doc causal successor key (k_next) correlational warm start!
    cur = WalkTrajectoryDeltaNet(key_dim=16, value_dim=16, cursor_dim=16, meta_dim=2, preserve_anchor_q0=True, seed=109)
    q_multi = F.normalize(torch.randn(2, 6, 4, 16), dim=-1)
    k_prf = F.normalize(torch.randn(2, 6, 16), dim=-1)
    k_next = F.normalize(torch.randn(2, 6, 16), dim=-1)
    # Step-0 correlational warm start: q0 unchanged, q1 shifts toward k_prf, q2/q3 shift toward k_next!
    q_ws, _ = cur(q_multi, torch.randn(2, 6, 16), walk_meta=torch.rand(2, 6, 2), k_prf=k_prf, k_next=k_next)
    assert torch.equal(q_ws[:, :, 0, :], q_multi[:, :, 0, :])
    assert float((q_ws[:, :, 1, :] * k_prf).sum(dim=-1).mean().item()) > float((q_multi[:, :, 1, :] * k_prf).sum(dim=-1).mean().item())
    assert float((q_ws[:, :, 2, :] * k_next).sum(dim=-1).mean().item()) > float((q_multi[:, :, 2, :] * k_next).sum(dim=-1).mean().item())
    # ExactKVBank.lookup(return_key_feedback=True) returns valid k_prf & same-doc k_next!
    b_fb = ExactKVBank()
    k_seq_fb = F.normalize(torch.randn(4, 16), dim=-1)
    b_fb.set_entries(k_seq_fb, torch.randn(4, 16), target_ids=torch.arange(4), doc_ids=torch.tensor([0, 0, 1, 1]))
    _, _, fb_prf, fb_next = b_fb.lookup(k_seq_fb[:1].view(1, 1, 1, 16), top_k=1, return_key_feedback=True)
    assert float((fb_prf[0, 0] * k_seq_fb[0]).sum().item()) > 0.999
    assert float((fb_next[0, 0] * k_seq_fb[1]).sum().item()) > 0.999  # doc 0 slot 0 -> slot 1!
    _, _, fb_prf2, fb_next2 = b_fb.lookup(k_seq_fb[1:2].view(1, 1, 1, 16), top_k=1, return_key_feedback=True)
    assert float((fb_next2[0, 0] * k_seq_fb[1]).sum().item()) > 0.999  # doc boundary (0 -> 1) never leaks across docs!

    # 5. NegativeKeyQueue assigns monotonic non-overlapping doc IDs >= 1_000_000!
    nq = NegativeKeyQueue(max_entries=16, doc_id_base=1_000_000)
    nq.enqueue(torch.randn(6, 16), torch.arange(6), torch.tensor([0, 0, 1, 1, 2, 2]))
    nq.enqueue(torch.randn(6, 16), torch.arange(6), torch.tensor([0, 0, 1, 1, 2, 2]))
    pack_n = nq.get(torch.device("cpu"))
    assert pack_n is not None and len(nq) == 12
    assert int(pack_n[2].min().item()) >= 1_000_000 and len(set(pack_n[2].tolist())) == 6

    # 6. order_hotpot_hops puts bridge doc first and answer-bearing doc last!
    from bench.hard_memory_datasets import order_hotpot_hops

    d_ans = "[WIKI] PolyGram: PolyGram Filmed Entertainment was abolished in 1999."
    d_bridge = "[WIKI] The Game: The Game was distributed by PolyGram Filmed Entertainment."
    ordered = order_hotpot_hops([d_ans, d_bridge], "1999")
    assert ordered == (d_bridge, d_ans)

    # 7. ContinuousCopyGate: exact 0->0 blank parity, copies rare unseen token from continuous vector!
    from lattice_memory import ContinuousCopyGate, MultiHopBridgeRefiner

    ccg = ContinuousCopyGate(init_slot_temp=18.0, init_vocab_temp=18.0, max_lambda=0.92)
    probe = torch.nn.Linear(32, 16, bias=False)
    lm_w = F.normalize(torch.randn(100, 16), dim=-1)
    base_l = torch.zeros(1, 2, 100)
    base_l[0, :, 0] = 10.0  # strong wrong prior on token 0
    # Blank scores -> exact bit-identical base_l!
    out_b = ccg(base_l, torch.randn(1, 2, 4, 32), torch.zeros(1, 2, 4), probe, lm_w)
    assert torch.equal(out_b, base_l)
    # Construct slot 1 whose tok_recon_probe aligns with rare token 77 (lm logit=0 vs token 0 logit=10!)
    with torch.no_grad():
        v_77 = torch.linalg.pinv(probe.weight) @ lm_w[77]
        slots_c = torch.zeros(1, 2, 4, 32)
        slots_c[:, :, 1, :] = v_77
        scores_c = torch.tensor([[[0.9, 0.95, 0.0, 0.0], [0.9, 0.95, 0.0, 0.0]]])
        mask_c = torch.tensor([False, True, True, True])  # exclude slot 0 (rich_sum)
        # With high gate confidence, ContinuousCopyGate overrides strong token-0 prior and picks rare token 77!
        ccg.bias.fill_(2.0)
        out_c, lg_c = ccg(base_l, slots_c, scores_c, probe, lm_w, slot_mask=mask_c, return_copy_logits=True)
    assert int(out_c[0, 0].argmax().item()) == 77
    assert lg_c is not None and int(lg_c[0, 0].argmax().item()) == 77

    # 8. MultiHopBridgeRefiner: exact step-0 identity (q_next == q_prev), exact 0->0 on blank, live grads!
    ref = MultiHopBridgeRefiner(hidden_dim=24, key_dim=16, value_dim=32, num_queries=4, bridge_dim=32, seed=109)
    h_q = torch.randn(2, 5, 24)
    q_prev = F.normalize(torch.randn(2, 5, 4, 16), dim=-1)
    k_ret = F.normalize(torch.randn(2, 5, 6, 16), dim=-1)
    v_ret = torch.randn(2, 5, 6, 32)
    sc_ret = torch.rand(2, 5, 6)
    q_s0, p_s0 = ref(h_q, q_prev, k_ret, v_ret, sc_ret)
    assert torch.allclose(q_s0, q_prev, atol=1e-5)  # step-0 exact identity!
    _, p_blank = ref(h_q, q_prev, k_ret, v_ret, torch.zeros_like(sc_ret))
    assert float(p_blank.abs().max().item()) == 0.0  # exact 0->0 pivot on blank!
    with torch.no_grad():
        ref.ffn_fc2.weight.normal_(std=0.1)
    q_s1, p_s1 = ref(h_q, q_prev, k_ret, v_ret, sc_ret)
    (q_s1.pow(2).sum() + p_s1.sum()).backward()
    assert ref.ffn_fc2.weight.grad is not None and float(ref.ffn_fc2.weight.grad.abs().sum().item()) > 0.0
    assert ref.pivot_head.weight.grad is not None and torch.isfinite(ref.pivot_head.weight.grad).all()
