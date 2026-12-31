"""Tests for deep-layer gradient signal, blank/near-blank gating, opaque merge fidelity, and numerics."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import lattice_memory.core as lmc
from lattice_memory.compression import (
    LatticeHeadTable,
    LatticeLevelTable,
    LatticeState,
    dequantize_lattice_graded,
    evaluate_lattice,
    pack_coords,
    quantize_lattice_graded,
    solve_lattice_pcg,
)
from lattice_memory.merger import (
    VCycleLatticeMerger,
    generate_synthetic_episode,
    merge_mass_weighted,
    merge_multigrid_pushdown,
)


def _small_cfg(**overrides: object) -> lmc.LatticeConfig:
    defaults: dict[str, object] = {
        "key_dim": 32,
        "value_dim": 32,
        "shared_payload_dim": 32,
        "num_heads": 4,
        "simplex_dim": 4,
        "dyadic_depths": (1, 2, 4, 8, 16, 32, 64, 128),
        "dense_max_depth": 4,
        "deep_table_size": 4096,
        "signature_dim": 16,
        "num_paths_per_head": 2,
        "pcg_steps": 10,
        "num_slot_groups": 2,
        "auto_compact_threshold": 0,
    }
    defaults.update(overrides)
    return lmc.LatticeConfig(**defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 1. Deep-Layer Gradient Signal, bf16 Autocast Precision & Drift Decay
# ---------------------------------------------------------------------------


def test_kuhn_and_forward_batch_stay_precise_under_bf16_autocast() -> None:
    """Router simplex paths and Kuhn triangulation at d=128 stay FP32-accurate under bf16 autocast."""
    torch.manual_seed(101)
    p = F.softmax(torch.randn(128, 4), dim=-1)
    v32, w32 = lmc.kuhn_barycentric_triangulate(p, 128)
    p16 = p.bfloat16()
    p16_norm = p16.float() / p16.float().sum(dim=-1, keepdim=True)
    v16, w16 = lmc.kuhn_barycentric_triangulate(p16, 128)
    assert w16.dtype == torch.bfloat16
    assert torch.equal(v16.sum(dim=-1), torch.full_like(v16.sum(dim=-1), 128))
    recon32 = (w32.unsqueeze(-1) * v32.float()).sum(-2)
    w16_unit = w16.float() / w16.float().sum(dim=-1, keepdim=True)
    recon16 = (w16_unit.unsqueeze(-1) * v16.float()).sum(-2)
    assert float((recon32 - 128.0 * p).abs().max().item()) < 1e-4
    # Promoting bf16 inputs to fp32 internally keeps simplex reconstruction accurate (was 0.49!).
    assert float((recon16 - 128.0 * p16_norm).abs().max().item()) < 0.02

    # End-to-end forward_differentiable_batch + backward under bf16 autocast matches fp32 tightly
    cfg = _small_cfg()
    bank = lmc.DifferentiableLatticeMemory(cfg, allocate_state=False)
    sup_k = F.normalize(torch.randn(2, 24, cfg.key_dim), dim=-1)
    sup_v = torch.randn(2, 24, cfg.shared_payload_dim)
    qry_k = F.normalize(sup_k + 0.05 * torch.randn_like(sup_k), dim=-1)

    bank.eval()
    p_ref, bal_ref, aux_ref = bank.forward_differentiable_batch(
        sup_k, sup_v, qry_k, static_deep_buckets=64, stochastic=False
    )
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        p_ac, bal_ac, aux_ac = bank.forward_differentiable_batch(
            sup_k, sup_v, qry_k, static_deep_buckets=64, stochastic=False
        )

    assert aux_ac["support_paths"].dtype == torch.float32
    assert aux_ac["query_paths"].dtype == torch.float32
    assert aux_ac["scores"].dtype == torch.float32
    assert float((p_ref - p_ac.float()).abs().max().item()) < 1e-4
    assert float((aux_ref["scores"] - aux_ac["scores"]).abs().max().item()) < 1e-4
    assert float((bal_ref - bal_ac.float()).abs().item()) < 1e-5

    # Verify non-vanishing, finite gradients across ALL 3 router stages under bf16 autocast!
    bank.train()
    bank.zero_grad()
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        p_tr, bal_tr, aux_tr = bank.forward_differentiable_batch(
            sup_k, sup_v, qry_k, static_deep_buckets=64, stochastic=True
        )
        loss = (
            F.mse_loss(p_tr.float(), sup_v)
            + 0.1 * bal_tr.float()
            + 0.05 * aux_tr["slot_values"].float().pow(2).mean()
        )
    loss.backward()
    for name in (
        "router.mu_proj.weight",
        "router.stage2_delta_mu.weight",
        "router.stage3_delta_mu.weight",
    ):
        g = dict(bank.named_parameters())[name].grad
        assert g is not None and torch.isfinite(g).all()
        assert float(g.norm().item()) > 1e-3, f"Vanishing gradient on {name}: {g.norm().item()}"


def test_router_init_from_keys_filters_zero_padding_and_drift_decay_updates_overflow() -> None:
    """init_from_keys ignores zero-padded rows, and apply_drift_coupled_decay decays overflow_omegas."""
    torch.manual_seed(102)
    cfg = _small_cfg()
    bank = lmc.DifferentiableLatticeMemory(cfg)

    real_k = F.normalize(torch.randn(32, cfg.key_dim), dim=-1)
    padded_k = torch.cat([real_k, torch.zeros(16, cfg.key_dim)], dim=0)
    bank.router.init_from_keys(padded_k, num_iters=10, seed=0)
    assert torch.isfinite(bank.router.mu_proj.weight).all()
    assert torch.isfinite(bank.router.mu_proj.bias).all()

    # Populate dense, deep, and overflow entries, then simulate router drift.
    vals = F.normalize(torch.randn(16, cfg.shared_payload_dim), dim=-1) * 3.0
    bank.write_delta(real_k[:16], vals, check_overflow=False)
    bank.compact_delta(decay=1.0)
    bank.main_state.upsert_overflow(real_k[:4], vals[:4], torch.ones(4))
    ovf_before = bank.main_state.overflow_omegas[:4].clone()

    p0, m0 = bank.apply_drift_coupled_decay(real_k[:16], None, drift_coeff=1.0)
    assert m0["delta_p"] == 0.0
    with torch.no_grad():
        bank.router.mu_proj.weight.add_(0.05 * torch.randn_like(bank.router.mu_proj.weight))
    _, m1 = bank.apply_drift_coupled_decay(real_k[:16], p0, drift_coeff=1.0)
    assert m1["delta_p"] > 0.0
    # Deeper layers decay strictly faster than shallow layers!
    assert m1["gamma_d128"] < m1["gamma_d16"] < m1["gamma_d1"] < 1.0
    # Overflow omegas decayed consistently with finest depth gamma!
    expected_ovf = ovf_before * m1["gamma_d128"]
    assert torch.allclose(bank.main_state.overflow_omegas[:4], expected_ovf, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Blank & Near-Blank Memory Sensitivity + OOD Abstention Guard
# ---------------------------------------------------------------------------


def test_blank_and_near_blank_memory_gate_smoothly_to_zero_without_nans() -> None:
    """Zero-mass and tiny-mass banks cleanly attenuate toward zero with finite gradients."""
    torch.manual_seed(201)
    cfg = _small_cfg()
    bank = lmc.DifferentiableLatticeMemory(cfg)

    sup_k = F.normalize(torch.randn(2, 16, cfg.key_dim), dim=-1)
    sup_v = torch.randn(2, 16, cfg.shared_payload_dim) * 3.0
    qry_k = F.normalize(sup_k + 0.02 * torch.randn_like(sup_k), dim=-1).requires_grad_(True)

    # 1. Exact blank memory (support_omegas == 0) -> exact 0 outputs + finite gradients!
    bank.train()
    bank.zero_grad()
    pred0, bal0, aux0 = bank.forward_differentiable_batch(
        sup_k, sup_v, qry_k, support_omegas=torch.zeros(2, 16), static_deep_buckets=32
    )
    assert float(pred0.abs().max().item()) == 0.0
    assert float(aux0["slot_values"].abs().max().item()) == 0.0
    assert float(aux0["scores"].abs().max().item()) == 0.0
    assert not bool(aux0["valid_mask"].any().item())
    (pred0.sum() + aux0["slot_values"].sum() + aux0["scores"].sum() + bal0).backward()
    assert qry_k.grad is not None and torch.isfinite(qry_k.grad).all()
    for p in bank.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()

    # 2. Tiny-mass memory in differentiable batch (`support_omegas=1e-3`) attenuates `pred` AND `slot_values`!
    bank.eval()
    p_full, _, aux_full = bank.forward_differentiable_batch(
        sup_k, sup_v, sup_k, support_omegas=torch.ones(2, 16), static_deep_buckets=32, stochastic=False
    )
    p_tiny, _, aux_tiny = bank.forward_differentiable_batch(
        sup_k, sup_v, sup_k, support_omegas=torch.full((2, 16), 1e-3), static_deep_buckets=32, stochastic=False
    )
    full_norm = float(p_full.norm(dim=-1).mean().item())
    tiny_norm = float(p_tiny.norm(dim=-1).mean().item())
    assert tiny_norm < 0.35 * full_norm, (
        f"Expected tiny-mass pred to attenuate sharply: tiny={tiny_norm:.4f} vs full={full_norm:.4f}"
    )
    assert float(aux_tiny["slot_values"].norm(dim=-1).mean().item()) < 0.35 * float(
        aux_full["slot_values"].norm(dim=-1).mean().item()
    )

    # 3. Heavily-decayed tiny-mass memory (`5e-4`) in serving `read_uncollapsed` attenuates BOTH
    #    `reconstructed` AND `slot_values` sharply toward zero (was 99.87% full amplitude!).
    k_one = F.normalize(torch.randn(1, cfg.key_dim), dim=-1)
    v_one = F.normalize(torch.randn(1, cfg.shared_payload_dim), dim=-1) * 4.0
    bank.write_delta(k_one, v_one, check_overflow=False)
    bank.compact_delta(decay=1.0)
    ro_healthy = bank.read_uncollapsed(k_one)
    assert float(F.cosine_similarity(ro_healthy.reconstructed, v_one, dim=-1).item()) > 0.98
    assert abs(float(ro_healthy.reconstructed.norm().item()) - 4.0) < 0.2

    bank.main_state.decay_mass_(5e-4)
    ro_decayed = bank.read_uncollapsed(k_one)
    assert float(ro_decayed.reconstructed.norm().item()) < 0.20, (
        f"Tiny-mass read_uncollapsed emitted too much signal: {ro_decayed.reconstructed.norm().item():.4f}"
    )
    assert float(ro_decayed.slot_values.norm(dim=-1).max().item()) < 0.20

    # 4. Learned `sig_cos_tau` clamped strictly >= 0.15 (for default 0.20) -> orthogonal OOD ALWAYS abstains!
    cfg_ood = _small_cfg(key_dim=64, signature_dim=64, num_heads=8, num_slot_groups=4)
    bank_ood = lmc.DifferentiableLatticeMemory(cfg_ood, allocate_state=False)
    with torch.no_grad():
        bank_ood.sig_cos_tau.fill_(-0.5)
    assert (
        float(bank_ood.sig_tau_for_depths(cfg_ood.dyadic_depths, torch.device("cpu")).min().item())
        >= 0.15 - 1e-6
    )
    sk_id = torch.zeros(1, 24, cfg_ood.key_dim)
    sk_id[:, :, :32] = torch.randn(1, 24, 32)
    sk_id = F.normalize(sk_id, dim=-1)
    qk_ood = torch.zeros(1, 16, cfg_ood.key_dim)
    qk_ood[:, :, 32:] = torch.randn(1, 16, 32)
    qk_ood = F.normalize(qk_ood, dim=-1)
    p_ood, _, aux_ood = bank_ood.forward_differentiable_batch(
        sk_id, torch.randn(1, 24, cfg_ood.shared_payload_dim), qk_ood, static_deep_buckets=32, stochastic=False
    )
    assert float(p_ood.norm(dim=-1).mean().item()) < 0.05
    assert float(aux_ood["scores"].mean().item()) < 0.05


# ---------------------------------------------------------------------------
# 3. Opaque Merge Fidelity (`merge_multigrid_pushdown` + `VCycleLatticeMerger`)
# ---------------------------------------------------------------------------


def test_merge_multigrid_pushdown_invariants_and_opaque_topic_banks() -> None:
    """Analytical multigrid push-down merge cancels coarse interference with zero training."""
    torch.manual_seed(301)

    # Part A: 5-step chained synthetic rollout (zero training closes >= 80% of gap to exact PCG!)
    ep = generate_synthetic_episode(
        num_merge_steps=5,
        num_heads=1,
        coord_dim=2,
        value_dim=16,
        sig_dim=8,
        depths=(1, 2, 4, 8, 16),
        points_per_shard=16,
        cluster_std=0.06,
        ridge_lambda=5e-3,
        pcg_iters=25,
        seed=42,
    )
    m_mw = ep.shard_memories[0]
    m_mg = ep.shard_memories[0]
    for s in range(1, 6):
        m_mw = merge_mass_weighted(m_mw, ep.shard_memories[s])
        m_mg, diag = merge_multigrid_pushdown(m_mg, ep.shard_memories[s], return_diagnostics=True)
        assert diag.max_conservation_error < 1e-5
        assert diag.max_disjoint_residual == 0.0

    z_all = torch.cat(ep.shard_z, dim=0)
    v_all = torch.cat(ep.shard_v, dim=0)
    mse_gt = float(F.mse_loss(evaluate_lattice(ep.cumulative_targets[-1], z_all), v_all).item())
    mse_mw = float(F.mse_loss(evaluate_lattice(m_mw, z_all), v_all).item())
    mse_mg = float(F.mse_loss(evaluate_lattice(m_mg, z_all), v_all).item())
    gap_closed = 1.0 - (mse_mg - mse_gt) / max(mse_mw - mse_gt, 1e-8)
    assert gap_closed >= 0.80, (
        f"Expected merge_multigrid_pushdown to close >=80% gap to exact PCG: "
        f"gt={mse_gt:.5f}, mg={mse_mg:.5f}, mw={mse_mw:.5f} (closed={gap_closed:.2%})"
    )

    # Part B: Exact commutativity & orthogonal+scale equivariance
    st_a, st_b = ep.shard_memories[0], ep.shard_memories[1]
    m_ab = merge_multigrid_pushdown(st_a, st_b)
    m_ba = merge_multigrid_pushdown(st_b, st_a)
    for d in st_a.depths:
        assert torch.allclose(m_ab.heads[0].levels[d].values, m_ba.heads[0].levels[d].values, atol=1e-6)

    q_orth, _ = torch.linalg.qr(torch.randn(16, 16))
    scale = 2.75

    def _xform(st: LatticeState) -> LatticeState:
        out = st.clone()
        for h in out.heads:
            for tbl in h.levels.values():
                tbl.values = (tbl.values @ q_orth) * scale
        return out

    m_rot = merge_multigrid_pushdown(_xform(st_a), _xform(st_b))
    for d in st_a.depths:
        exp_v = (m_ab.heads[0].levels[d].values @ q_orth) * scale
        assert torch.allclose(m_rot.heads[0].levels[d].values, exp_v, atol=1e-4, rtol=1e-4)

    # Part C: Two opaque topic-clustered DifferentiableLatticeMemory banks merged via `merge_lattice_banks`
    cfg = _small_cfg()
    bank_a = lmc.DifferentiableLatticeMemory(cfg)
    bank_b = lmc.DifferentiableLatticeMemory(cfg, router=bank_a.router)
    bank_b.sig_proj.copy_(bank_a.sig_proj)

    c0 = F.normalize(torch.randn(1, cfg.key_dim), dim=-1)
    c_orth = F.normalize(torch.randn(1, cfg.key_dim), dim=-1)
    c_a = F.normalize(c0 + 0.5 * c_orth, dim=-1)
    c_b = F.normalize(c0 - 0.5 * c_orth, dim=-1)
    ka = F.normalize(c_a + 0.12 * torch.randn(40, cfg.key_dim), dim=-1)
    kb = F.normalize(c_b + 0.12 * torch.randn(40, cfg.key_dim), dim=-1)
    va = F.normalize(torch.randn(1, cfg.shared_payload_dim), dim=-1) * 3.0 + 0.15 * torch.randn(40, cfg.shared_payload_dim)
    vb = F.normalize(torch.randn(1, cfg.shared_payload_dim), dim=-1) * 3.0 + 0.15 * torch.randn(40, cfg.shared_payload_dim)
    bank_a.router.init_from_keys(torch.cat([ka, kb], dim=0))
    bank_a.write_delta(ka, va, check_overflow=False)
    bank_a.compact_delta(decay=1.0)
    bank_b.write_delta(kb, vb, check_overflow=False)
    bank_b.compact_delta(decay=1.0)
    bank_a.clear_kv_log()
    bank_b.clear_kv_log()

    merged_opaque, diag_op = lmc.merge_lattice_banks(bank_a, bank_b, return_diagnostics=True)
    assert diag_op["method"] == "multigrid_pushdown"
    assert diag_op["max_conservation_error"] < 1e-4
    ra = merged_opaque.read_uncollapsed(ka).reconstructed
    rb = merged_opaque.read_uncollapsed(kb).reconstructed
    err_a = float(((ra - va).norm(dim=-1) / va.norm(dim=-1)).mean().item())
    err_b = float(((rb - vb).norm(dim=-1) / vb.norm(dim=-1)).mean().item())
    assert err_a < 0.03 and err_b < 0.03, f"Opaque merge error too high: err_a={err_a:.4f}, err_b={err_b:.4f}"
    assert float(F.cosine_similarity(ra, va, dim=-1).mean().item()) > 0.995
    assert float(F.cosine_similarity(rb, vb, dim=-1).mean().item()) > 0.995


def test_vcycle_boundary_child_prolongation_and_pushdown_base_mode_and_autocast() -> None:
    """Verify boundary child does not suffer 2x residual over-injection and pushdown base_mode works."""
    torch.manual_seed(302)
    # Construct 1D/2D 2-level cube lattice:
    # Parent depth 2: node (0, 0) overlaps in A & B (va=2, vb=0 -> m_base=1, r_out_a=+1);
    #                 node (1, 0) is ONLY in A (disjoint, va=0, r_out_a=0).
    # Child depth 4:  node (1, 0) is midpoint of (0,0) and (1,0) -> exact Kuhn weights (0.5, 0.5)!
    # True parent error at child (1,0) is 0.5 * (+1) + 0.5 * 0 = +0.5 (NOT +1.0!).
    p_coords_a = pack_coords(torch.tensor([[0, 0], [1, 0]], dtype=torch.int64))
    p_coords_b = pack_coords(torch.tensor([[0, 0]], dtype=torch.int64))
    c_coords_a = pack_coords(torch.tensor([[1, 0]], dtype=torch.int64))
    c_coords_b = torch.empty(0, dtype=torch.int64)

    st_a = LatticeState(
        heads=[
            LatticeHeadTable(
                0,
                2,
                4,
                levels={
                    2: LatticeLevelTable(
                        2, p_coords_a, torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]), torch.ones(2)
                    ),
                    4: LatticeLevelTable(4, c_coords_a, torch.zeros((1, 4)), torch.ones(1)),
                },
            )
        ],
        coord_dim=2,
        value_dim=4,
        depths=(2, 4),
    )
    st_b = LatticeState(
        heads=[
            LatticeHeadTable(
                0,
                2,
                4,
                levels={
                    2: LatticeLevelTable(2, p_coords_b, torch.zeros((1, 4)), torch.ones(1)),
                    4: LatticeLevelTable(4, c_coords_b, torch.zeros((0, 4)), torch.zeros(0)),
                },
            )
        ],
        coord_dim=2,
        value_dim=4,
        depths=(2, 4),
    )

    # Check both analytical `merge_multigrid_pushdown` AND `VCycleLatticeMerger(base_mode="multigrid_pushdown")`!
    m_mg = merge_multigrid_pushdown(st_a, st_b)
    assert abs(float(m_mg.heads[0].levels[4].values[0, 0].item()) - 0.5) < 1e-6

    vc_pd = VCycleLatticeMerger(hidden_dim=32, depth_emb_dim=8, base_mode="multigrid_pushdown")
    vc_mw = VCycleLatticeMerger(hidden_dim=32, depth_emb_dim=8, base_mode="mass_weighted")
    # Parameter keys and shapes are 100% identical between base modes (checkpoint compatible!).
    assert list(vc_pd.state_dict().keys()) == list(vc_mw.state_dict().keys())

    m_vc_pd = vc_pd(st_a, st_b)
    assert abs(float(m_vc_pd.heads[0].levels[4].values[0, 0].item()) - 0.5) < 1e-6

    # Under bf16 autocast, VCycleLatticeMerger stays strictly FP32!
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        m_vc_ac = vc_pd(st_a, st_b)
    assert m_vc_ac.heads[0].levels[4].values.dtype == torch.float32
    assert torch.allclose(m_vc_ac.heads[0].levels[4].values, m_vc_pd.heads[0].levels[4].values, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Kernel Efficiency, Numerical Edge Cases & Compression Safety
# ---------------------------------------------------------------------------


def test_safe_cholesky_scale_aware_jitter_and_dense_sys_node_stats_bf16_autocast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scale-aware _safe_cholesky handles large-scale near-singular blocks; dense node stats stay FP32."""
    # Large-magnitude symmetric matrix with a small negative numerical eigenvalue (-1e-2 on 1e4 diag)
    n = 8
    q, _ = torch.linalg.qr(torch.randn(n, n))
    eigvals = torch.tensor([1e4, 5e3, 2e3, 1e3, 5e2, 1e2, 1.0, -1e-2], dtype=torch.float32)
    mat = (q * eigvals) @ q.T
    mat = 0.5 * (mat + mat.T)
    chol = lmc._safe_cholesky(mat.unsqueeze(0))
    assert torch.isfinite(chol).all()

    # Dense-block `node_mass`, `node_sig`, `node_group_mass` stay exact FP32 under bf16 autocast!
    torch.manual_seed(401)
    cfg = _small_cfg(dyadic_depths=(1, 2, 4, 8), num_heads=2)
    bank = lmc.DifferentiableLatticeMemory(cfg, allocate_state=False)
    bank.eval()
    orig_can = lmc._can_use_tpu_dense_block
    monkeypatch.setattr(
        lmc, "_can_use_tpu_dense_block", lambda *a, **kw: orig_can(*a, force=True, **kw)
    )
    sup_k = F.normalize(torch.randn(1, 16, cfg.key_dim), dim=-1)
    sup_v = torch.randn(1, 16, cfg.shared_payload_dim)
    sup_om = (torch.rand(2, 16) > 0.2).float()
    sup_gm = (torch.rand(2, 16) > 0.5).float()

    s_ref = bank.solve_differentiable_batch(
        sup_k, sup_v, support_omegas=sup_om, support_group_masks=sup_gm, static_deep_buckets=16, stochastic=False
    )
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        s_ac = bank.solve_differentiable_batch(
            sup_k, sup_v, support_omegas=sup_om, support_group_masks=sup_gm, static_deep_buckets=16, stochastic=False
        )
    assert torch.allclose(s_ac.node_mass, s_ref.node_mass, atol=1e-6, rtol=1e-5)
    assert torch.allclose(s_ac.node_sig, s_ref.node_sig, atol=1e-6, rtol=1e-5)
    assert s_ac.node_group_mass is not None and s_ref.node_group_mass is not None
    assert torch.allclose(s_ac.node_group_mass, s_ref.node_group_mass, atol=1e-6, rtol=1e-5)


def test_implicit_backward_respects_explicit_pcg_mode_without_calling_cholesky(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When forward uses DenseBlockSystem(mode='pcg'), backward must stay on PCG and not call cholesky."""
    torch.manual_seed(402)
    b_solve, nh, n_sup, blk_nodes, n_cols, m_dim = 2, 2, 12, 16, 4, 8
    num_blocks = b_solve * nh
    total_nodes = num_blocks * blk_nodes
    bh_off = torch.arange(num_blocks).view(num_blocks, 1, 1) * blk_nodes
    indices = (torch.randint(0, blk_nodes, (num_blocks, n_sup, n_cols)) + bh_off).reshape(-1, n_cols)
    w = torch.softmax(torch.randn(num_blocks * n_sup, n_cols), dim=-1).requires_grad_(True)
    v = torch.randn(b_solve * n_sup, m_dim, requires_grad=True)
    a = torch.full((total_nodes,), 0.05)
    om = torch.ones(num_blocks * n_sup)

    sys_pcg = lmc.build_dense_block_system(
        indices, w.detach(), om, a, total_nodes, num_blocks, num_heads=nh, use_cholesky=False
    )
    assert sys_pcg.mode == "pcg"

    def _forbid_cholesky(*_a: object, **_kw: object) -> torch.Tensor:
        raise AssertionError("cholesky must not be called when dense_mode == 'pcg'")

    monkeypatch.setattr(torch.linalg, "cholesky", _forbid_cholesky)
    out = lmc.LatticePCGImplicitSolve.apply(
        indices, w, v, a, om, total_nodes, 20, 0.0, num_blocks, nh,
        None, None, None, None, sys_pcg, False,
    )
    assert isinstance(out, torch.Tensor)
    out.sum().backward()
    assert w.grad is not None and torch.isfinite(w.grad).all()
    assert v.grad is not None and torch.isfinite(v.grad).all()


def test_compression_extreme_outlier_quantization_no_inf_or_nan() -> None:
    """Extreme outlier values (> fp16 max * 7) must not produce inf/NaN scales in int8/int4 quantization."""
    torch.manual_seed(403)
    z = torch.rand(12, 1, 2) * 0.8 + 0.1
    v = torch.randn(12, 32)
    v[0, 0] = 1e7  # exceeds fp16 max (65504) * 127
    st = solve_lattice_pcg(z, v, (1, 4, 8, 32), ridge_lambda=1e-3, max_iters=15)
    q = quantize_lattice_graded(st, shallow_max_depth=4, mid_max_depth=16)
    deq = dequantize_lattice_graded(q)
    for d in (1, 4, 8, 32):
        vals = deq.heads[0].levels[d].values
        assert torch.isfinite(vals).all(), f"Non-finite values after quant/dequant at depth {d}"


def test_checkpoint_state_dict_compatibility_unchanged() -> None:
    """Verify DifferentiableLatticeMemory has no breaking parameter/buffer key changes."""
    cfg = _small_cfg()
    bank = lmc.DifferentiableLatticeMemory(cfg, allocate_state=False)
    keys = set(bank.state_dict().keys())
    expected_core = {
        "sig_proj",
        "binom_table",
        "depth_alphas",
        "log_mass_tau",
        "sig_cos_tau",
        "router.mu_proj.weight",
        "router.mu_proj.bias",
        "router.log_sigma_proj.weight",
        "router.log_sigma_proj.bias",
        "router.stage2_key_proj.weight",
        "router.stage2_path_proj.weight",
        "router.stage2_path_proj.bias",
        "router.stage2_delta_mu.weight",
        "router.stage2_delta_mu.bias",
        "router.stage2_log_sigma.weight",
        "router.stage2_log_sigma.bias",
        "router.stage3_key_proj.weight",
        "router.stage3_path_proj.weight",
        "router.stage3_path_proj.bias",
        "router.stage3_delta_mu.weight",
        "router.stage3_delta_mu.bias",
        "router.stage3_log_sigma.weight",
        "router.stage3_log_sigma.bias",
        "router.path_weight_logits",
        "router.sigma_dirs",
    }
    assert keys == expected_core
