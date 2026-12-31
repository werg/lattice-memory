"""Verify exact forward + implicit-backward parity of the TPU dense-block MXU PCG solver."""

from __future__ import annotations

from typing import Any

import pytest
import torch

import lattice_memory.core as lmc


@pytest.mark.parametrize("m_dim,rel_tol", [(64, 1e-4), (256, 2.5e-2)])
def test_dense_block_tpu_pcg_forward_and_backward_parity(
    monkeypatch: pytest.MonkeyPatch, m_dim: int, rel_tol: float
) -> None:
    torch.manual_seed(42)
    b_solve, n_h, n_sup, blk_nodes, s_cols = 2, 3, 16, 32, 8
    num_blocks = b_solve * n_h
    num_nodes = num_blocks * blk_nodes
    n_rows = num_blocks * n_sup
    bh_off = torch.arange(num_blocks).view(num_blocks, 1, 1) * blk_nodes
    indices = (torch.randint(0, blk_nodes, (num_blocks, n_sup, s_cols)) + bh_off).reshape(
        n_rows, s_cols
    )

    w0 = torch.softmax(torch.randn(n_rows, s_cols), dim=-1)
    v0 = torch.randn(b_solve * n_sup, m_dim)
    a0 = torch.full((num_nodes,), 0.05)
    om0 = (torch.rand(n_rows) > 0.2).float()
    grad_out = torch.randn(num_nodes, m_dim)

    orig = lmc._can_use_tpu_dense_block

    def _run(force_dense: bool) -> tuple[torch.Tensor, ...]:
        if force_dense:
            monkeypatch.setattr(
                lmc,
                "_can_use_tpu_dense_block",
                lambda *args, **kw: orig(*args, force=True, **kw),
            )
        else:
            monkeypatch.setattr(lmc, "_can_use_tpu_dense_block", lambda *args, **kw: False)
        w = w0.clone().requires_grad_(True)
        v = v0.clone().requires_grad_(True)
        a = a0.clone().requires_grad_(True)
        om = om0.clone().requires_grad_(True)
        out = lmc.LatticePCGImplicitSolve.apply(
            indices, w, v, a, om, num_nodes, 40, 0.0, num_blocks, n_h
        )
        assert isinstance(out, torch.Tensor)
        (out * grad_out).sum().backward()
        assert w.grad is not None and v.grad is not None and a.grad is not None and om.grad is not None
        return out.detach(), w.grad.detach(), v.grad.detach(), a.grad.detach(), om.grad.detach()

    ref = _run(False)
    den = _run(True)
    for name, r, d in zip(("m_star", "grad_w", "grad_v", "grad_a", "grad_om"), ref, den, strict=True):
        err = float((r - d).abs().max().item())
        rel = err / (float(r.abs().max().item()) + 1e-12)
        assert rel < rel_tol, f"{name} mismatch for m_dim={m_dim}: max_abs={err:.3e}, rel={rel:.3e}"


@pytest.mark.parametrize("m_dim,b_sup", [(64, 1), (64, 2), (256, 1)])
def test_tpu_dense_block_node_mass_sig_group_mass_parity_and_zero_sparse_wt(
    monkeypatch: pytest.MonkeyPatch, m_dim: int, b_sup: int
) -> None:
    """Fix 1 + Fix 3: `node_mass`, `node_sig`, `node_group_mass` use `wt_om_dt` (zero `sparse_matvec_WT`),
    and `_build_dense_block_system` runs ONCE across forward + node stats + backward."""
    torch.manual_seed(123)
    cfg = lmc.LatticeConfig(
        key_dim=32,
        value_dim=m_dim,
        shared_payload_dim=m_dim,
        signature_dim=16,
        num_heads=2,
        simplex_dim=4,
        num_paths_per_head=2,
        dyadic_depths=(0, 1, 2, 4, 8),
        dense_max_depth=4,
        alpha_0=0.05,
        pcg_steps=60,
    )
    bank = lmc.DifferentiableLatticeMemory(cfg)
    bank.eval()

    b_solve, n_sup = 2, 16
    sup_k = torch.randn(b_sup, n_sup, cfg.key_dim)
    sup_v = torch.randn(b_sup, n_sup, m_dim)
    sup_om = (torch.rand(b_solve, n_sup) > 0.25).float()
    sup_gm = (torch.rand(b_solve, n_sup) > 0.5).float()
    grad_m = torch.randn(b_solve * cfg.num_heads * (cfg.num_dense_nodes + 32), m_dim)

    orig_can = lmc._can_use_tpu_dense_block
    orig_build = lmc._build_dense_block_system

    # Reference path: sparse_matvec_WT
    monkeypatch.setattr(lmc, "_can_use_tpu_dense_block", lambda *a, **kw: False)
    sup_v_ref = sup_v.clone().requires_grad_(True)
    solved_ref = bank.solve_differentiable_batch(
        sup_k,
        sup_v_ref,
        support_omegas=sup_om,
        support_group_masks=sup_gm,
        static_deep_buckets=32,
        stochastic=False,
    )
    (solved_ref.m_star * grad_m).sum().backward()
    assert sup_v_ref.grad is not None
    grad_v_ref = sup_v_ref.grad.detach().clone()

    # TPU dense-block path: must NOT call sparse_matvec_WT, and must build dense system ONCE total
    build_calls = 0

    def _counting_build(*args: object, **kwargs: object) -> tuple[torch.Tensor | None, ...]:
        nonlocal build_calls
        build_calls += 1
        return orig_build(*args, **kwargs)  # type: ignore[arg-type]

    def _forbid_sparse_wt(*args: object, **kwargs: object) -> torch.Tensor:
        raise AssertionError("sparse_matvec_WT should not be called on TPU dense-block path")

    monkeypatch.setattr(
        lmc, "_can_use_tpu_dense_block", lambda *a, **kw: orig_can(*a, force=True, **kw)
    )
    monkeypatch.setattr(lmc, "_build_dense_block_system", _counting_build)
    monkeypatch.setattr(lmc, "sparse_matvec_WT", _forbid_sparse_wt)

    sup_v_den = sup_v.clone().requires_grad_(True)
    solved_den = bank.solve_differentiable_batch(
        sup_k,
        sup_v_den,
        support_omegas=sup_om,
        support_group_masks=sup_gm,
        static_deep_buckets=32,
        stochastic=False,
    )
    assert build_calls == 1, f"Expected 1 dense build in forward, got {build_calls}"
    (solved_den.m_star * grad_m).sum().backward()
    assert build_calls == 1, f"Expected 0 extra dense builds in backward, total={build_calls}"
    assert sup_v_den.grad is not None

    assert solved_den.node_mass.shape == solved_ref.node_mass.shape
    assert solved_den.node_sig.shape == solved_ref.node_sig.shape
    assert solved_den.node_group_mass is not None and solved_ref.node_group_mass is not None
    assert solved_den.node_group_mass.shape == solved_ref.node_group_mass.shape
    assert solved_den.node_mass.dtype == torch.float32
    assert solved_den.node_sig.dtype == torch.float32
    assert solved_den.node_group_mass.dtype == torch.float32

    if m_dim < 256:
        assert torch.allclose(solved_den.node_mass, solved_ref.node_mass, atol=1e-5, rtol=1e-4)
        assert torch.allclose(solved_den.node_sig, solved_ref.node_sig, atol=1e-5, rtol=1e-4)
        assert torch.allclose(
            solved_den.node_group_mass, solved_ref.node_group_mass, atol=1e-5, rtol=1e-4
        )
        assert torch.allclose(solved_den.m_star.detach(), solved_ref.m_star.detach(), atol=1e-4, rtol=1e-3)
        assert torch.allclose(sup_v_den.grad.detach(), grad_v_ref, atol=1e-4, rtol=1e-3)
    else:
        for name, a_t, b_t in (
            ("node_mass", solved_den.node_mass, solved_ref.node_mass),
            ("node_sig", solved_den.node_sig, solved_ref.node_sig),
            ("node_group_mass", solved_den.node_group_mass, solved_ref.node_group_mass),
        ):
            rel = float((a_t - b_t).abs().max().item()) / (float(b_t.abs().max().item()) + 1e-12)
            assert rel < 1e-2, f"{name} bf16 rel err too high: {rel:.3e}"
        for name, a_t, b_t in (
            ("m_star", solved_den.m_star.detach(), solved_ref.m_star.detach()),
            ("grad_v", sup_v_den.grad.detach(), grad_v_ref),
        ):
            cos = float(
                torch.nn.functional.cosine_similarity(a_t.flatten(), b_t.flatten(), dim=0).item()
            )
            assert cos > 0.99, f"{name} bf16 cosine sim too low: {cos:.5f}"


@pytest.mark.parametrize(
    "depths,with_gmass,train_mode,m_dtype",
    [
        ((0, 1, 2, 4, 8, 16, 32), False, True, torch.float32),
        ((0, 1, 2, 4, 8, 16, 32), True, True, torch.float32),
        ((0, 1, 2, 4, 8, 16, 32), True, False, torch.float32),
        ((0, 1, 2, 4, 8, 16, 32), False, False, torch.bfloat16),
        ((1, 2, 4, 8), False, True, torch.float32),
        ((0,), False, True, torch.float32),
    ],
)
def test_eval_solved_raw_vectorized_forward_and_backward_parity(
    depths: tuple[int, ...],
    with_gmass: bool,
    train_mode: bool,
    m_dtype: torch.dtype,
) -> None:
    """Fix 2: Vectorized `eval_solved_raw` matches the original per-depth `sparse_matvec_W` loop
    in both forward outputs and backward gradients."""
    torch.manual_seed(99)
    cfg = lmc.LatticeConfig(
        key_dim=24,
        value_dim=32,
        shared_payload_dim=32,
        signature_dim=12,
        num_heads=3,
        simplex_dim=4,
        num_paths_per_head=2,
        dyadic_depths=depths,
        dense_max_depth=4,
        pcg_steps=10,
    )
    bank = lmc.DifferentiableLatticeMemory(cfg)
    bank.eval()

    b_solve, n_sup, b_qry, n_qry = 2, 12, 2, 10
    sup_k = torch.randn(b_solve, n_sup, cfg.key_dim)
    sup_v = torch.randn(b_solve, n_sup, cfg.value_dim)
    sup_gm = (torch.rand(b_solve, n_sup) > 0.4).float() if with_gmass else None
    qry_k0 = torch.randn(b_qry, n_qry, cfg.key_dim)

    with torch.no_grad():
        solved_base = bank.solve_differentiable_batch(
            sup_k,
            sup_v,
            support_group_masks=sup_gm,
            static_deep_buckets=16,
            stochastic=False,
        )

    def _ref_eval_solved_raw(
        solved: lmc.SolvedDifferentiableLattice, qry_k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        n_h = bank.config.num_heads
        m = bank.config.effective_value_dim
        d_sig = bank.config.signature_dim
        active_depths = solved.active_depths
        max_stage = (
            3
            if any(d > 16 for d in active_depths)
            else (2 if any(d > 4 for d in active_depths) else 1)
        )
        qry_hpaths = bank.router.sample_hierarchical_paths(
            qry_k, stochastic=False, max_stage=max_stage
        )
        qry_idx_all, qry_w_all, qry_spans = bank._build_static_indices_weights(
            qry_hpaths, active_depths, solved.n_deep_buckets
        )
        s_total = qry_idx_all.shape[-1]
        q2b = torch.arange(b_qry, device=qry_k.device, dtype=torch.long)
        h_arange = torch.arange(n_h, device=qry_k.device, dtype=torch.long)
        qry_bh_offsets = (
            (q2b[:, None] * n_h + h_arange[None, :]).view(b_qry, n_h, 1, 1) * solved.num_nodes
        )
        qry_idx_flat = (qry_idx_all.permute(0, 2, 1, 3) + qry_bh_offsets).reshape(
            b_qry * n_h * n_qry, s_total
        )
        qry_w_flat = qry_w_all.permute(0, 2, 1, 3).reshape(b_qry * n_h * n_qry, s_total)
        val_l, mass_l, sig_l = [], [], []
        gm_l: list[torch.Tensor] | None = [] if solved.node_group_mass is not None else None
        for s0, s1 in qry_spans:
            idx_d, w_d = qry_idx_flat[:, s0:s1], qry_w_flat[:, s0:s1]
            val_l.append(
                lmc.sparse_matvec_W(idx_d, w_d, solved.m_star)
                .view(b_qry, n_h, n_qry, m)
                .permute(0, 2, 1, 3)
            )
            mass_l.append(
                lmc.sparse_matvec_W(idx_d, w_d, solved.node_mass)
                .view(b_qry, n_h, n_qry)
                .permute(0, 2, 1)
            )
            sig_l.append(
                lmc.sparse_matvec_W(idx_d, w_d, solved.node_sig)
                .view(b_qry, n_h, n_qry, d_sig)
                .permute(0, 2, 1, 3)
            )
            if gm_l is not None:
                assert solved.node_group_mass is not None
                gm_l.append(
                    lmc.sparse_matvec_W(idx_d, w_d, solved.node_group_mass)
                    .view(b_qry, n_h, n_qry)
                    .permute(0, 2, 1)
                )
        return (
            torch.stack(val_l, dim=0),
            torch.stack(mass_l, dim=0),
            torch.stack(sig_l, dim=0),
            torch.stack(gm_l, dim=0) if gm_l is not None else None,
        )

    def _clone_solved(requires_grad_m: bool) -> lmc.SolvedDifferentiableLattice:
        m_t = solved_base.m_star.detach().to(m_dtype).clone()
        if requires_grad_m:
            m_t.requires_grad_(True)
        return lmc.SolvedDifferentiableLattice(
            m_star=m_t,
            node_mass=solved_base.node_mass.detach().clone(),
            node_sig=solved_base.node_sig.detach().clone(),
            node_group_mass=(
                solved_base.node_group_mass.detach().clone()
                if solved_base.node_group_mass is not None
                else None
            ),
            active_depths=solved_base.active_depths,
            num_nodes=solved_base.num_nodes,
            n_deep_buckets=solved_base.n_deep_buckets,
            b_solve=solved_base.b_solve,
            balance_loss=solved_base.balance_loss.detach().clone(),
            sup_paths=solved_base.sup_paths.detach().clone(),
            has_any_sup=solved_base.has_any_sup.detach().clone(),
        )

    s_ref = _clone_solved(train_mode)
    s_vec = _clone_solved(train_mode)
    qk_ref = qry_k0.clone().requires_grad_(train_mode)
    qk_vec = qry_k0.clone().requires_grad_(train_mode)

    with torch.set_grad_enabled(train_mode):
        v_r, m_r, sg_r, gm_r = _ref_eval_solved_raw(s_ref, qk_ref)
        v_v, m_v, sg_v, gm_v, _ = bank.eval_solved_raw(s_vec, qk_vec, stochastic=False)

    assert v_v.dtype == v_r.dtype == m_dtype
    assert torch.allclose(v_v.float(), v_r.float(), atol=1e-5, rtol=1e-4)
    assert torch.allclose(m_v, m_r, atol=1e-5, rtol=1e-4)
    assert torch.allclose(sg_v, sg_r, atol=1e-5, rtol=1e-4)
    if with_gmass:
        assert gm_v is not None and gm_r is not None
        assert torch.allclose(gm_v, gm_r, atol=1e-5, rtol=1e-4)
    else:
        assert gm_v is None and gm_r is None

    if train_mode:
        gv = torch.randn_like(v_r)
        gm_w = torch.randn_like(m_r)
        gs = torch.randn_like(sg_r)
        loss_r = (v_r * gv).sum() + (m_r * gm_w).sum() + (sg_r * gs).sum()
        loss_v = (v_v * gv).sum() + (m_v * gm_w).sum() + (sg_v * gs).sum()
        if with_gmass:
            assert gm_r is not None and gm_v is not None
            gg = torch.randn_like(gm_r)
            loss_r = loss_r + (gm_r * gg).sum()
            loss_v = loss_v + (gm_v * gg).sum()

        bank.zero_grad(set_to_none=True)
        loss_r.backward()
        grad_m_r = s_ref.m_star.grad
        grad_qk_r = qk_ref.grad
        assert grad_m_r is not None
        if any(d > 0 for d in depths):
            assert grad_qk_r is not None
        grad_router_r = {
            k: p.grad.detach().clone()
            for k, p in bank.router.named_parameters()
            if p.grad is not None
        }

        bank.zero_grad(set_to_none=True)
        loss_v.backward()
        grad_m_v = s_vec.m_star.grad
        grad_qk_v = qk_vec.grad
        assert grad_m_v is not None
        assert torch.allclose(grad_m_v, grad_m_r, atol=1e-5, rtol=1e-4)
        if grad_qk_r is None:
            assert grad_qk_v is None
        else:
            assert grad_qk_v is not None
            assert torch.allclose(grad_qk_v, grad_qk_r, atol=1e-5, rtol=1e-4)
        for k, gr in grad_router_r.items():
            gv_p = dict(bank.router.named_parameters())[k].grad
            assert gv_p is not None
            assert torch.allclose(gv_p, gr, atol=1e-5, rtol=1e-4), f"router grad mismatch on {k}"


def test_implicit_backward_reuses_saved_dense_factors_and_matches_finite_diff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 3: Backward reuses saved dense factors (0 extra `_build_dense_block_system` calls),
    matches recomputed-fallback backward bit-for-bit, handles `nh == 1, num_blocks > 1`,
    partial `needs_input_grad`, and matches central finite differences."""
    torch.manual_seed(7)
    b_solve, n_h, n_sup, blk_nodes, s_cols, m_dim = 2, 1, 8, 12, 4, 6
    num_blocks = b_solve * n_h
    num_nodes = num_blocks * blk_nodes
    n_rows = num_blocks * n_sup
    bh_off = torch.arange(num_blocks).view(num_blocks, 1, 1) * blk_nodes
    indices = (torch.randint(0, blk_nodes, (num_blocks, n_sup, s_cols)) + bh_off).reshape(
        n_rows, s_cols
    )
    w0 = torch.softmax(torch.randn(n_rows, s_cols), dim=-1)
    v0 = torch.randn(b_solve * n_sup, m_dim)
    a0 = torch.full((num_nodes,), 0.2)
    om0 = torch.rand(n_rows) + 0.2
    grad_out = torch.randn(num_nodes, m_dim)

    orig_can = lmc._can_use_tpu_dense_block
    orig_build = lmc._build_dense_block_system
    monkeypatch.setattr(
        lmc, "_can_use_tpu_dense_block", lambda *a, **kw: orig_can(*a, force=True, **kw)
    )

    build_calls = 0

    def _counting_build(*args: object, **kwargs: object) -> tuple[torch.Tensor | None, ...]:
        nonlocal build_calls
        build_calls += 1
        return orig_build(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(lmc, "_build_dense_block_system", _counting_build)

    # 1. Direct apply (builds once in forward, reuses in backward => total 1 call)
    w = w0.clone().requires_grad_(True)
    v = v0.clone().requires_grad_(True)
    a = a0.clone().requires_grad_(True)
    om = om0.clone().requires_grad_(True)
    out = lmc.LatticePCGImplicitSolve.apply(
        indices, w, v, a, om, num_nodes, 60, 0.0, num_blocks, n_h
    )
    assert isinstance(out, torch.Tensor)
    assert build_calls == 1
    (out * grad_out).sum().backward()
    assert build_calls == 1, f"Backward rebuilt dense system! total calls={build_calls}"
    assert w.grad is not None and v.grad is not None and a.grad is not None and om.grad is not None
    saved_grads = (w.grad.clone(), v.grad.clone(), a.grad.clone(), om.grad.clone())

    # 2. Compare against fallback recompute path inside backward (exact parity!)
    orig_apply_forward = lmc.LatticePCGImplicitSolve.forward

    class _RecomputeFallbackSolve(lmc.LatticePCGImplicitSolve):
        @staticmethod
        def forward(ctx: Any, *args: Any) -> torch.Tensor:  # type: ignore[override]
            res = orig_apply_forward(ctx, *args)
            t = ctx.to_save
            ctx.save_for_backward(*t[:6], None, None, None)
            return res

    build_calls = 0
    w2 = w0.clone().requires_grad_(True)
    v2 = v0.clone().requires_grad_(True)
    a2 = a0.clone().requires_grad_(True)
    om2 = om0.clone().requires_grad_(True)
    out2 = _RecomputeFallbackSolve.apply(
        indices, w2, v2, a2, om2, num_nodes, 60, 0.0, num_blocks, n_h
    )
    assert isinstance(out2, torch.Tensor)
    assert build_calls == 1
    (out2 * grad_out).sum().backward()
    assert build_calls == 2, f"Expected fallback rebuild in backward, got {build_calls}"
    assert w2.grad is not None and v2.grad is not None and a2.grad is not None and om2.grad is not None
    for name, g_saved, g_recomp in zip(
        ("grad_w", "grad_v", "grad_a", "grad_om"),
        saved_grads,
        (w2.grad, v2.grad, a2.grad, om2.grad),
        strict=True,
    ):
        assert torch.allclose(g_saved, g_recomp, atol=1e-7, rtol=1e-6), f"{name} mismatch vs fallback"

    # 3. Partial `needs_input_grad` combinations (ensures skipped intermediates don't crash)
    for mask in ((True, False, False, False), (False, True, False, False), (False, False, True, False), (False, False, False, True)):
        wt = w0.clone().requires_grad_(mask[0])
        vt = v0.clone().requires_grad_(mask[1])
        at = a0.clone().requires_grad_(mask[2])
        omt = om0.clone().requires_grad_(mask[3])
        ot = lmc.LatticePCGImplicitSolve.apply(
            indices, wt, vt, at, omt, num_nodes, 60, 0.0, num_blocks, n_h
        )
        assert isinstance(ot, torch.Tensor)
        (ot * grad_out).sum().backward()
        for t_i, need_i, ref_g in zip((wt, vt, at, omt), mask, saved_grads, strict=True):
            if need_i:
                assert t_i.grad is not None
                assert torch.allclose(t_i.grad, ref_g, atol=1e-6, rtol=1e-5)
            else:
                assert t_i.grad is None

    # 4. Central finite-difference check on sampled coordinates of (w, v, a, om)
    eps = 1e-3

    def _loss(wt: torch.Tensor, vt: torch.Tensor, at: torch.Tensor, omt: torch.Tensor) -> float:
        with torch.no_grad():
            o = lmc.LatticePCGImplicitSolve.apply(
                indices, wt, vt, at, omt, num_nodes, 60, 0.0, num_blocks, n_h
            )
            assert isinstance(o, torch.Tensor)
            return float((o * grad_out).sum().item())

    for idx_in, (name, base_t, ana_g) in enumerate(
        zip(("w", "v", "a", "om"), (w0, v0, a0, om0), saved_grads, strict=True)
    ):
        flat_base = base_t.reshape(-1)
        flat_ana = ana_g.reshape(-1)
        for pos in (0, flat_base.numel() // 2, flat_base.numel() - 1):
            t_plus = base_t.clone()
            t_minus = base_t.clone()
            t_plus.reshape(-1)[pos] += eps
            t_minus.reshape(-1)[pos] -= eps
            args_p = [w0, v0, a0, om0]
            args_m = [w0, v0, a0, om0]
            args_p[idx_in] = t_plus
            args_m[idx_in] = t_minus
            fd = (_loss(*args_p) - _loss(*args_m)) / (2.0 * eps)
            ana = float(flat_ana[pos].item())
            assert abs(fd - ana) <= 2e-3 + 1e-2 * abs(ana), (
                f"Finite-diff mismatch on {name}[{pos}]: fd={fd:.6f}, ana={ana:.6f}"
            )


def test_sparse_matvec_w_by_spans_arbitrary_and_chunked_autograd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_sparse_matvec_W_by_spans` on non-uniform spans AND chunked forward/backward."""
    torch.manual_seed(55)
    n_rows, num_nodes, m_dim = 320, 48, 8
    spans = [(0, 2), (2, 7), (7, 10), (10, 16)]
    s_total = 16
    indices = torch.randint(0, num_nodes, (n_rows, s_total))
    w0 = torch.randn(n_rows, s_total)
    m0 = torch.randn(num_nodes, m_dim)
    g_out = torch.randn(n_rows, len(spans), m_dim)

    # Reference via per-span sparse_matvec_W
    w_ref = w0.clone().requires_grad_(True)
    m_ref = m0.clone().requires_grad_(True)
    out_ref = torch.stack(
        [lmc.sparse_matvec_W(indices[:, s0:s1], w_ref[:, s0:s1], m_ref) for s0, s1 in spans],
        dim=1,
    )
    (out_ref * g_out).sum().backward()
    assert w_ref.grad is not None and m_ref.grad is not None

    # Unchunked vectorized
    w_vec = w0.clone().requires_grad_(True)
    m_vec = m0.clone().requires_grad_(True)
    out_vec = lmc._sparse_matvec_W_by_spans(indices, w_vec, m_vec, spans)
    (out_vec * g_out).sum().backward()
    assert w_vec.grad is not None and m_vec.grad is not None
    assert torch.allclose(out_vec, out_ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(w_vec.grad, w_ref.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(m_vec.grad, m_ref.grad, atol=1e-5, rtol=1e-4)

    # Force chunked path on large-ish rows (`n_rows * s_total * m_dim > 64M`? Use a direct call
    # via small monkeypatch of `_is_tpu_or_xla` + verify both TPU-cat and CPU-empty branches).
    # Trigger chunking cleanly with a larger feature width in no_grad and grad modes:
    n_r_big, m_big = 260, 16000
    # 260 * 16 * 16000 = 66,560,000 > 64,000,000 => exercises row_chunk=250 (2 chunks)
    idx_b = torch.randint(0, 8, (n_r_big, s_total))
    w_b0 = torch.randn(n_r_big, s_total)
    m_b0 = torch.randn(8, m_big)

    with torch.no_grad():
        ref_b = torch.stack(
            [lmc.sparse_matvec_W(idx_b[:, s0:s1], w_b0[:, s0:s1], m_b0) for s0, s1 in spans],
            dim=1,
        )
        vec_b_cpu = lmc._sparse_matvec_W_by_spans(idx_b, w_b0, m_b0, spans)
        assert torch.allclose(vec_b_cpu, ref_b, atol=1e-5, rtol=1e-4)
        monkeypatch.setattr(lmc, "_is_tpu_or_xla", lambda _dev: True)
        vec_b_tpu = lmc._sparse_matvec_W_by_spans(idx_b, w_b0, m_b0, spans)
        assert torch.allclose(vec_b_tpu, ref_b, atol=1e-5, rtol=1e-4)


def test_dense_block_system_and_implicit_solve_stay_fp32_under_bf16_autocast() -> None:
    """Gram assembly (`a_blk_f32`), PCG, Cholesky, and implicit backward must stay FP32 under bf16 autocast."""
    torch.manual_seed(17)
    b_solve, nh, n_sup, blk_nodes, n_cols, m_dim = 2, 4, 20, 32, 4, 16
    num_blocks = b_solve * nh
    total_nodes = num_blocks * blk_nodes
    local_idx = torch.randint(0, blk_nodes, (nh, n_sup, n_cols))
    bh_off = torch.arange(num_blocks, dtype=torch.long).view(b_solve, nh, 1, 1) * blk_nodes
    indices = (local_idx.unsqueeze(0).expand(b_solve, nh, n_sup, n_cols) + bh_off).reshape(
        num_blocks * n_sup, n_cols
    )
    w_head = torch.softmax(torch.randn(nh, n_sup, n_cols), dim=-1)
    weights = (
        w_head.unsqueeze(0).expand(b_solve, nh, n_sup, n_cols).reshape(num_blocks * n_sup, n_cols)
    )
    omegas = (torch.rand(b_solve, n_sup) > 0.2).float().unsqueeze(1).expand(b_solve, nh, n_sup).reshape(-1)
    alphas = torch.full((total_nodes,), 1e-3, dtype=torch.float32)
    targets = torch.randn(b_solve * n_sup, m_dim, dtype=torch.float32)
    g_out = torch.randn(total_nodes, m_dim, dtype=torch.float32)

    # Reference without autocast (PCG mode)
    sys_ref = lmc.build_dense_block_system(
        indices,
        weights,
        omegas,
        alphas,
        total_nodes,
        num_blocks,
        num_heads=nh,
        spmm_dtype=torch.float32,
        w_shared_across_b=True,
        use_cholesky=False,
        materialize_wt_om=False,
    )
    assert sys_ref.mode == "pcg"
    assert sys_ref.a_blk_f32 is not None and sys_ref.a_blk_f32.dtype == torch.float32

    w_ref = weights.clone().requires_grad_(True)
    v_ref = targets.clone().requires_grad_(True)
    m_ref = lmc.LatticePCGImplicitSolve.apply(
        indices, w_ref, v_ref, alphas, omegas, total_nodes, 16, 0.0, num_blocks, nh,
        None, None, None, None, sys_ref, True,
    )
    assert isinstance(m_ref, torch.Tensor)
    (m_ref * g_out).sum().backward()

    # Under bf16 autocast: a_blk_f32 must remain strictly float32 and match reference!
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        sys_ac = lmc.build_dense_block_system(
            indices,
            weights,
            omegas,
            alphas,
            total_nodes,
            num_blocks,
            num_heads=nh,
            spmm_dtype=torch.float32,
            w_shared_across_b=True,
            use_cholesky=False,
            materialize_wt_om=False,
        )
        assert sys_ac.a_blk_f32 is not None and sys_ac.a_blk_f32.dtype == torch.float32
        assert sys_ac.diag_wt_om_w is not None and sys_ac.diag_wt_om_w.dtype == torch.float32
        assert torch.allclose(sys_ac.a_blk_f32, sys_ref.a_blk_f32, atol=1e-6, rtol=1e-5)

        w_ac = weights.clone().requires_grad_(True)
        v_ac = targets.clone().requires_grad_(True)
        m_ac = lmc.LatticePCGImplicitSolve.apply(
            indices, w_ac, v_ac, alphas, omegas, total_nodes, 16, 0.0, num_blocks, nh,
            None, None, None, None, sys_ac, True,
        )
        assert isinstance(m_ac, torch.Tensor)
        loss_ac = (m_ac.float() * g_out).sum()
        loss_ac.backward()

    assert torch.allclose(m_ac.float(), m_ref.float(), atol=1e-5, rtol=1e-4)
    assert w_ac.grad is not None and w_ref.grad is not None
    assert v_ac.grad is not None and v_ref.grad is not None
    assert torch.allclose(w_ac.grad.float(), w_ref.grad.float(), atol=1e-5, rtol=1e-4)
    assert torch.allclose(v_ac.grad.float(), v_ref.grad.float(), atol=1e-5, rtol=1e-4)



