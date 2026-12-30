"""Comprehensive unit tests for P0 + P1 + P2 lattice-memory optimizations.

Covers:
1. Stateless `allocate_state=False` guards (`.to()`, `clone_lattice()`, telemetry, decay).
2. Strict FP32 Gram matrix + Primal Direct Cholesky + Dual Woodbury Cholesky +
   `torch.autograd.gradcheck` exact implicit gradients + PCG fallback hygiene.
3. Shared `W_head (n_h, n_sup, blk_nodes)` when `b_sup == 1` + backward `grad_weights` parity.
4. Batched `_build_static_indices_weights`, zero-scatter `kuhn_barycentric_triangulate`, and
   cached `node_alphas` bit-exact parity.
5. Zero-H2D / zero-gather `_finalize_batch_readout` + `prebuilt_qry` / `remap_deep_buckets_pow2`
   + no-copy `m_star` in `eval_solved_raw`.
6. Router `log_sigma` deduplication + vectorized deterministic sigma-points parity.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import lattice_memory.core as lmc

# ---------------------------------------------------------------------------
# 1. Stateless `allocate_state=False` HBM Guards
# ---------------------------------------------------------------------------


def test_stateless_lattice_to_and_helpers_never_allocate_state() -> None:
    cfg = lmc.LatticeConfig(
        key_dim=32,
        value_dim=64,
        shared_payload_dim=64,
        num_heads=4,
        simplex_dim=4,
        dyadic_depths=(0, 1, 2, 4, 8),
        dense_max_depth=4,
        deep_table_size=1024,
        signature_dim=16,
    )
    bank = lmc.DifferentiableLatticeMemory(cfg, device="cpu", allocate_state=False)
    assert bank._main_state is None
    assert bank._delta_state is None

    bank.to(device="cpu")
    bank.to(dtype=torch.float32)
    assert bank._main_state is None
    assert bank._delta_state is None

    assert bank.num_records == 0
    telem = bank.table_telemetry()
    assert telem["dense_populated_nodes"] == 0.0
    assert telem["delta_deep_populated_nodes"] == 0.0
    acct = bank.byte_accounting()
    assert acct.total_payload_bytes == 0
    assert bank._main_state is None and bank._delta_state is None

    cloned = bank.clone_lattice(share_router=True)
    assert cloned._main_state is None and cloned._delta_state is None
    assert bank._main_state is None and bank._delta_state is None

    probe_k = torch.randn(4, cfg.key_dim)
    p0, _ = bank.apply_drift_coupled_decay(probe_k, None)
    _, _ = bank.apply_drift_coupled_decay(probe_k, p0 + 0.1)
    assert bank._main_state is None and bank._delta_state is None


# ---------------------------------------------------------------------------
# 2. Strict FP32 Gram + Primal Direct Cholesky + Dual Woodbury + Gradcheck + PCG Hygiene
# ---------------------------------------------------------------------------


def test_dense_gram_never_cast_to_bf16_and_cholesky_residual_sub_1e4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(11)
    b_solve, n_h, n_sup, blk_nodes, s_cols, m_dim = 2, 3, 128, 64, 16, 256
    num_blocks = b_solve * n_h
    num_nodes = num_blocks * blk_nodes
    n_rows = num_blocks * n_sup
    bh_off = torch.arange(num_blocks).view(num_blocks, 1, 1) * blk_nodes
    indices = (torch.randint(0, blk_nodes, (num_blocks, n_sup, s_cols)) + bh_off).reshape(
        n_rows, s_cols
    )
    w = torch.softmax(torch.randn(n_rows, s_cols), dim=-1)
    v = torch.randn(b_solve * n_sup, m_dim)
    alphas = torch.full((num_nodes,), 1e-3)
    omegas = torch.ones(n_rows)

    # 1. Verify _build_dense_block_system NEVER casts A_blk to bfloat16 even when spmm_dtype=bf16
    _, _, _, a_blk_f32, _ = lmc._build_dense_block_system(
        indices, w, omegas, num_nodes, num_blocks, spmm_dtype=torch.bfloat16
    )
    assert a_blk_f32 is not None
    assert a_blk_f32.dtype == torch.float32
    assert torch.allclose(a_blk_f32, a_blk_f32.transpose(-1, -2), atol=0.0, rtol=0.0)

    # 2. Primal Direct Cholesky residual < 1e-4 (actually ~1e-6)
    orig_can = lmc._can_use_tpu_dense_block
    monkeypatch.setattr(
        lmc, "_can_use_tpu_dense_block", lambda *a, **kw: orig_can(*a, force=True, **kw)
    )
    sys_primal = lmc.build_dense_block_system(
        indices, w, omegas, alphas, num_nodes, num_blocks, num_heads=n_h
    )
    assert sys_primal.mode == "cholesky_primal"
    assert sys_primal.cholesky_L is not None
    assert sys_primal.cholesky_L.dtype == torch.float32

    sol_primal = lmc.solve_pcg_fp32(
        indices, w, v, alphas, omegas, num_nodes, steps=10, tol=0.0, num_blocks=num_blocks, num_heads=n_h
    )
    assert isinstance(sol_primal, torch.Tensor)
    v_exp = v.double().view(b_solve, 1, n_sup, m_dim).expand(b_solve, n_h, n_sup, m_dim).reshape(n_rows, m_dim)
    rhs64 = lmc.sparse_matvec_WT(indices, w.double(), omegas.double().unsqueeze(-1) * v_exp, num_nodes)
    ax64 = (
        lmc.sparse_matvec_WT(
            indices,
            w.double(),
            omegas.double().unsqueeze(-1) * lmc.sparse_matvec_W(indices, w.double(), sol_primal.double()),
            num_nodes,
        )
        + alphas.double().unsqueeze(-1) * sol_primal.double()
    )
    rel_res_primal = float((ax64 - rhs64).norm() / rhs64.norm().clamp_min(1e-12))
    assert rel_res_primal < 1e-4, f"Primal Cholesky residual too large: {rel_res_primal:.3e}"

    # 3. Dual Woodbury Cholesky residual < 1e-4 (n_sup <= 256 and n_sup < blk_nodes, incl. omega==0 rows)
    n_sup_d, blk_d = 32, 256
    num_nodes_d = num_blocks * blk_d
    n_rows_d = num_blocks * n_sup_d
    bh_off_d = torch.arange(num_blocks).view(num_blocks, 1, 1) * blk_d
    idx_d = (torch.randint(0, blk_d, (num_blocks, n_sup_d, s_cols)) + bh_off_d).reshape(n_rows_d, s_cols)
    w_d = torch.softmax(torch.randn(n_rows_d, s_cols), dim=-1)
    v_d = torch.randn(b_solve * n_sup_d, m_dim)
    a_d = torch.full((num_nodes_d,), 1e-3)
    om_d = (torch.rand(n_rows_d) > 0.25).float()

    sys_dual = lmc.build_dense_block_system(
        idx_d, w_d, om_d, a_d, num_nodes_d, num_blocks, num_heads=n_h
    )
    assert sys_dual.mode == "cholesky_dual"
    assert sys_dual.cholesky_L_dual is not None
    assert sys_dual.a_blk_f32 is None  # skips N x N Gram matrix!

    sol_dual, _ = lmc.solve_dense_block_values(sys_dual, v_d, a_d, om_d)
    v_exp_d = v_d.double().view(b_solve, 1, n_sup_d, m_dim).expand(b_solve, n_h, n_sup_d, m_dim).reshape(n_rows_d, m_dim)
    rhs64_d = lmc.sparse_matvec_WT(idx_d, w_d.double(), om_d.double().unsqueeze(-1) * v_exp_d, num_nodes_d)
    ax64_d = (
        lmc.sparse_matvec_WT(
            idx_d,
            w_d.double(),
            om_d.double().unsqueeze(-1) * lmc.sparse_matvec_W(idx_d, w_d.double(), sol_dual.double()),
            num_nodes_d,
        )
        + a_d.double().unsqueeze(-1) * sol_dual.double()
    )
    rel_res_dual = float((ax64_d - rhs64_d).norm() / rhs64_d.norm().clamp_min(1e-12))
    assert rel_res_dual < 1e-4, f"Dual Woodbury residual too large: {rel_res_dual:.3e}"

    # 4. LATTICE_FORCE_PCG=1 cleanly selects PCG fallback with strict FP32 Gram matrix
    monkeypatch.setenv("LATTICE_FORCE_PCG", "1")
    sys_pcg = lmc.build_dense_block_system(
        indices, w, omegas, alphas, num_nodes, num_blocks, num_heads=n_h
    )
    assert sys_pcg.mode == "pcg"
    assert sys_pcg.a_blk_f32 is not None and sys_pcg.a_blk_f32.dtype == torch.float32
    assert sys_pcg.cholesky_L is None and sys_pcg.cholesky_L_dual is None


@pytest.mark.parametrize(
    "regime,n_sup,blk_nodes,w_shared",
    [
        ("cholesky_primal", 10, 6, False),
        ("cholesky_primal", 10, 6, True),
        ("cholesky_dual", 5, 12, False),
        ("cholesky_dual", 5, 12, True),
    ],
)
def test_cholesky_primal_and_dual_implicit_gradcheck_and_zero_refactor(
    monkeypatch: pytest.MonkeyPatch,
    regime: str,
    n_sup: int,
    blk_nodes: int,
    w_shared: bool,
) -> None:
    """Verify machine-exact implicit gradients (`grad_w`, `grad_v`, `grad_alpha`, `grad_omega`)
    via `torch.autograd.gradcheck` in FP64 and 0 extra `cholesky` calls during backward."""
    torch.manual_seed(23)
    b_solve, n_h, s_cols, m_dim = 2, 2, 4, 3
    num_blocks = b_solve * n_h
    num_nodes = num_blocks * blk_nodes
    n_rows = num_blocks * n_sup

    if w_shared:
        idx_h = torch.randint(0, blk_nodes, (1, n_h, n_sup, s_cols)).expand(b_solve, n_h, n_sup, s_cols)
        w_base = torch.softmax(torch.randn(1, n_h, n_sup, s_cols, dtype=torch.float64), dim=-1)
    else:
        idx_h = torch.randint(0, blk_nodes, (b_solve, n_h, n_sup, s_cols))
        w_base = torch.softmax(torch.randn(b_solve, n_h, n_sup, s_cols, dtype=torch.float64), dim=-1)

    bh_off = torch.arange(num_blocks).view(b_solve, n_h, 1, 1) * blk_nodes
    indices = (idx_h + bh_off).reshape(n_rows, s_cols)
    v0 = torch.randn(b_solve * n_sup, m_dim, dtype=torch.float64, requires_grad=True)
    a0 = (torch.rand(num_nodes, dtype=torch.float64) * 0.3 + 0.1).requires_grad_(True)
    om0 = (torch.rand(n_rows, dtype=torch.float64) + 0.2).requires_grad_(True)
    w0 = w_base.clone().requires_grad_(True)

    orig_can = lmc._can_use_tpu_dense_block
    monkeypatch.setattr(
        lmc, "_can_use_tpu_dense_block", lambda *a, **kw: orig_can(*a, force=True, **kw)
    )

    assert lmc._select_dense_regime(blk_nodes, n_sup) == regime

    def _fn(
        w_in: torch.Tensor,
        v_in: torch.Tensor,
        a_in: torch.Tensor,
        om_in: torch.Tensor,
    ) -> torch.Tensor:
        w_flat = (
            w_in.expand(b_solve, n_h, n_sup, s_cols).reshape(n_rows, s_cols)
            if w_shared
            else w_in.reshape(n_rows, s_cols)
        )
        out = lmc.LatticePCGImplicitSolve.apply(
            indices, w_flat, v_in, a_in, om_in, num_nodes, 10, 0.0, num_blocks, n_h,
            None, None, None, None, None, w_shared,
        )
        assert isinstance(out, torch.Tensor)
        return out

    assert torch.autograd.gradcheck(_fn, (w0, v0, a0, om0), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Also verify cholesky is called ONCE in forward and ZERO times in backward!
    chol_calls = 0
    orig_chol = torch.linalg.cholesky

    def _counting_chol(mat: torch.Tensor) -> torch.Tensor:
        nonlocal chol_calls
        chol_calls += 1
        return orig_chol(mat)

    monkeypatch.setattr(torch.linalg, "cholesky", _counting_chol)
    w_t = w_base.clone().requires_grad_(True)
    v_t = v0.detach().clone().requires_grad_(True)
    a_t = a0.detach().clone().requires_grad_(True)
    om_t = om0.detach().clone().requires_grad_(True)
    out = _fn(w_t, v_t, a_t, om_t)
    assert chol_calls == 1, f"Expected 1 cholesky in forward for {regime}, got {chol_calls}"
    (out * torch.randn_like(out)).sum().backward()
    assert chol_calls == 1, f"Expected 0 cholesky calls in backward for {regime}, got {chol_calls}"


def test_pcg_fallback_hygiene_skips_apply_a_zeros_and_final_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(31)
    num_nodes, n_rows, s_cols, m_dim = 24, 32, 4, 8
    indices = torch.randint(0, num_nodes, (n_rows, s_cols))
    weights = torch.softmax(torch.randn(n_rows, s_cols), dim=-1)
    rhs = torch.randn(num_nodes, m_dim)
    alphas = torch.full((num_nodes,), 0.1)
    omegas = torch.ones(n_rows)

    matvec_calls = 0
    orig_w = lmc.sparse_matvec_W

    def _counting_w(*args: object, **kwargs: object) -> torch.Tensor:
        nonlocal matvec_calls
        matvec_calls += 1
        return orig_w(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(lmc, "sparse_matvec_W", _counting_w)
    steps = 5
    sol_zero, info_zero = lmc.solve_pcg_rhs(
        indices, weights, rhs, alphas, omegas, num_nodes, steps=steps, tol=0.0, x0=None
    )
    assert matvec_calls == steps, f"Expected exactly {steps} apply_A calls for x0=None, got {matvec_calls}"
    assert info_zero["steps"] == float(steps)

    # With x0=zeros explicit, must produce identical solution and do steps + 1 apply_A calls
    matvec_calls = 0
    sol_x0, _ = lmc.solve_pcg_rhs(
        indices,
        weights,
        rhs,
        alphas,
        omegas,
        num_nodes,
        steps=steps,
        tol=0.0,
        x0=torch.zeros_like(rhs),
    )
    assert matvec_calls == steps + 1
    assert torch.allclose(sol_zero, sol_x0, atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# 3. Shared W_head (n_h, n_sup, blk_nodes) When b_sup == 1 & Budget Unlock
# ---------------------------------------------------------------------------


def test_shared_w_head_unlocks_dense_budget_and_matches_unshared_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Check budget unlock for max_depth=128 / max_chunks=64 scale (`b_solve=2, n_h=12, n_sup=4096, blk_nodes=1073`)
    b_solve_big, n_h_big, n_sup_big, blk_big = 2, 12, 4096, 1073
    bh_big = b_solve_big * n_h_big
    dummy_idx = torch.empty((bh_big * n_sup_big, 1), dtype=torch.long)
    # Without sharing: 24 * 4096 * 1073 = 105.5M > 64M -> False
    assert not lmc._can_use_tpu_dense_block(
        dummy_idx, bh_big * blk_big, bh_big, torch.float32, force=True, num_heads=n_h_big, w_shared_across_b=False
    )
    # With sharing: 12 * 4096 * 1073 = 52.7M <= 64M (and 24 * 1073^2 = 27.6M <= 32M) -> True!
    assert lmc._can_use_tpu_dense_block(
        dummy_idx, bh_big * blk_big, bh_big, torch.float32, force=True, num_heads=n_h_big, w_shared_across_b=True
    )

    # Full forward + backward parity between w_shared_across_b=True and False for b_solve=3
    torch.manual_seed(47)
    b_solve, n_h, n_sup, blk_nodes, s_cols, m_dim = 3, 2, 24, 16, 6, 32
    bh = b_solve * n_h
    num_nodes = bh * blk_nodes
    n_rows = bh * n_sup
    idx_h = torch.randint(0, blk_nodes, (1, n_h, n_sup, s_cols)).expand(b_solve, n_h, n_sup, s_cols)
    bh_off = torch.arange(bh).view(b_solve, n_h, 1, 1) * blk_nodes
    indices = (idx_h + bh_off).reshape(n_rows, s_cols)
    w_base = torch.softmax(torch.randn(1, n_h, n_sup, s_cols), dim=-1)
    v0 = torch.randn(b_solve * n_sup, m_dim)
    a0 = torch.full((num_nodes,), 0.05)
    om0 = (torch.rand(n_rows) > 0.2).float()
    g_out = torch.randn(num_nodes, m_dim)

    sys_shared = lmc.build_dense_block_system(
        indices,
        w_base.expand(b_solve, n_h, n_sup, s_cols).reshape(n_rows, s_cols),
        om0,
        a0,
        num_nodes,
        bh,
        num_heads=n_h,
        w_shared_across_b=True,
    )
    assert sys_shared.w_blk.shape == (n_h, n_sup, blk_nodes)
    assert sys_shared.w_shared_across_b is True

    orig_can = lmc._can_use_tpu_dense_block
    monkeypatch.setattr(
        lmc, "_can_use_tpu_dense_block", lambda *a, **kw: orig_can(*a, force=True, **kw)
    )

    def _run(shared_flag: bool) -> tuple[torch.Tensor, ...]:
        w_t = w_base.clone().requires_grad_(True)
        v_t = v0.clone().requires_grad_(True)
        a_t = a0.clone().requires_grad_(True)
        om_t = om0.clone().requires_grad_(True)
        w_flat = w_t.expand(b_solve, n_h, n_sup, s_cols).reshape(n_rows, s_cols)
        out = lmc.LatticePCGImplicitSolve.apply(
            indices, w_flat, v_t, a_t, om_t, num_nodes, 10, 0.0, bh, n_h,
            None, None, None, None, None, shared_flag,
        )
        assert isinstance(out, torch.Tensor)
        (out * g_out).sum().backward()
        assert w_t.grad is not None and v_t.grad is not None and a_t.grad is not None and om_t.grad is not None
        return out.detach(), w_t.grad.detach(), v_t.grad.detach(), a_t.grad.detach(), om_t.grad.detach()

    res_unshared = _run(False)
    res_shared = _run(True)
    for name, u, s in zip(("m_star", "grad_w", "grad_v", "grad_a", "grad_om"), res_unshared, res_shared, strict=True):
        assert torch.allclose(u, s, atol=1e-5, rtol=1e-5), f"Shared vs unshared mismatch on {name}"


# ---------------------------------------------------------------------------
# 4. Batched `_build_static_indices_weights`, Zero-Scatter Kuhn, Cached `node_alphas`
# ---------------------------------------------------------------------------


def _ref_kuhn_scatter(p: torch.Tensor, depth: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Original scatter_-based Freudenthal-Kuhn triangulation for bit-exact verification."""
    k = p.shape[-1]
    batch_shape = p.shape[:-1]
    device = p.device
    if depth == 0:
        return (
            torch.zeros((*batch_shape, 1, k), dtype=torch.long, device=device),
            torch.ones((*batch_shape, 1), dtype=p.dtype, device=device),
        )
    m = k - 1
    u = p * float(depth)
    z = u[..., :-1].cumsum(dim=-1).clamp(0.0, float(depth))
    g = torch.floor(z.detach()).clamp(0.0, float(depth - 1)).to(torch.long)
    f = (z - g.to(z.dtype)).clamp(0.0, 1.0)
    f_rev = torch.flip(f, dims=[-1])
    f_sorted, rev_order = torch.sort(f_rev, dim=-1, descending=True, stable=True)
    order = (m - 1) - rev_order
    tri = torch.tril(torch.ones((k, m), dtype=torch.long, device=device), diagonal=-1)
    deltas = torch.zeros((*batch_shape, k, m), dtype=torch.long, device=device)
    deltas.scatter_(-1, order.unsqueeze(-2).expand(*batch_shape, k, m), tri.expand(*batch_shape, k, m))
    z_verts = g.unsqueeze(-2) + deltas
    zeros_col = torch.zeros((*batch_shape, k, 1), dtype=torch.long, device=device)
    d_col = torch.full((*batch_shape, k, 1), depth, dtype=torch.long, device=device)
    z_pad = torch.cat([zeros_col, z_verts, d_col], dim=-1)
    vertices = z_pad[..., 1:] - z_pad[..., :-1]
    ones_w = torch.ones((*batch_shape, 1), dtype=f_sorted.dtype, device=device)
    zeros_w = torch.zeros((*batch_shape, 1), dtype=f_sorted.dtype, device=device)
    f_pad = torch.cat([ones_w, f_sorted, zeros_w], dim=-1)
    weights = f_pad[..., :-1] - f_pad[..., 1:]
    return vertices, weights


@pytest.mark.parametrize("simplex_dim", [3, 4, 6])
@pytest.mark.parametrize("depths", [(0, 1, 2, 4, 8, 16, 32), (1, 2, 4), (0,), (8, 16)])
def test_batched_static_indices_weights_and_kuhn_bit_exact(
    simplex_dim: int, depths: tuple[int, ...]
) -> None:
    torch.manual_seed(61)
    cfg = lmc.LatticeConfig(
        key_dim=24,
        value_dim=16,
        shared_payload_dim=16,
        signature_dim=12,
        num_heads=3,
        simplex_dim=simplex_dim,
        num_paths_per_head=2,
        dyadic_depths=depths,
        dense_max_depth=4,
    )
    bank = lmc.DifferentiableLatticeMemory(cfg, allocate_state=False)
    bank.eval()
    keys = torch.randn(2, 20, cfg.key_dim)
    hp = bank.router.sample_hierarchical_paths(keys, stochastic=False, max_stage=3)

    # Also test exact ties & simplex corners in kuhn_barycentric_triangulate
    corners = torch.eye(simplex_dim)
    uniform = torch.full((1, simplex_dim), 1.0 / simplex_dim)
    p_edge = torch.cat([corners, uniform], dim=0)
    for d in depths:
        v_new, w_new = lmc.kuhn_barycentric_triangulate(p_edge, d)
        v_ref, w_ref = _ref_kuhn_scatter(p_edge, d)
        assert int((v_new - v_ref).abs().max().item()) == 0
        assert float((w_new - w_ref).abs().max().item()) == 0.0

    # Bit-exact parity of batched _build_static_indices_weights vs per-depth reference loop
    n_deep_buckets = 64
    idx_batched, w_batched, spans_batched = bank._build_static_indices_weights(
        hp, depths, n_deep_buckets
    )

    # Build reference using per-depth loop
    n_h = cfg.num_heads
    n_dense = cfg.num_dense_nodes
    idx_list, w_list, spans_ref = [], [], []
    cur, deep_pos = 0, 0
    for d in depths:
        paths_t = hp.for_depth(d)
        verts, bary_w = _ref_kuhn_scatter(paths_t, d)
        comb_w = (hp.path_weights.unsqueeze(-1) * bary_w).to(torch.float32)
        n_pv = comb_w.shape[3] * comb_w.shape[4]
        if d <= cfg.dense_max_depth:
            offset, _ = bank._dense_layout[d]
            node_idx = lmc.combinatorial_rank(verts, d, simplex_dim, bank.binom_table) + offset
        else:
            d_idx = bank._depth_to_idx[d]
            packed = lmc.pack_lattice_coords(verts, d_idx)
            h_ids = torch.arange(n_h, dtype=torch.long).view(1, 1, n_h, 1, 1)
            bucket = lmc.hash_packed_coords(packed, h_ids, n_deep_buckets)
            node_idx = bucket + (n_dense + deep_pos * n_deep_buckets)
            deep_pos += 1
        idx_list.append(node_idx.reshape(paths_t.shape[0], paths_t.shape[1], n_h, n_pv))
        w_list.append(comb_w.reshape(paths_t.shape[0], paths_t.shape[1], n_h, n_pv))
        spans_ref.append((cur, cur + n_pv))
        cur += n_pv
    idx_ref = torch.cat(idx_list, dim=-1)
    w_ref = torch.cat(w_list, dim=-1)

    assert spans_batched == spans_ref
    assert int((idx_batched - idx_ref).abs().max().item()) == 0
    assert float((w_batched - w_ref).abs().max().item()) == 0.0


def test_cached_node_alphas_bit_exact_including_inactive_dense() -> None:
    cfg = lmc.LatticeConfig(
        key_dim=16,
        value_dim=16,
        shared_payload_dim=16,
        num_heads=2,
        simplex_dim=4,
        dyadic_depths=(0, 1, 2, 4, 8, 16),
        dense_max_depth=4,
        alpha_0=0.01,
        alpha_rho=1.5,
    )
    bank = lmc.DifferentiableLatticeMemory(cfg, allocate_state=False)
    for max_d in (1, 2, 4, 8, 16):
        active = tuple(d for d in cfg.dyadic_depths if d <= max_d)
        deep_active = tuple(d for d in active if d > cfg.dense_max_depth)
        n_buckets = 32 if deep_active else 0
        num_nodes = cfg.num_dense_nodes + len(deep_active) * n_buckets
        ref = torch.full((num_nodes,), cfg.alpha_0, dtype=torch.float32)
        for d in active:
            if d <= cfg.dense_max_depth:
                off, cnt = bank._dense_layout[d]
                ref[off : off + cnt] = bank.depth_alphas[bank._depth_to_idx[d]]
        for i, d in enumerate(deep_active):
            s = cfg.num_dense_nodes + i * n_buckets
            ref[s : s + n_buckets] = bank.depth_alphas[bank._depth_to_idx[d]]
        got = bank._get_node_alphas(active, n_buckets, torch.device("cpu"))
        assert torch.equal(got, ref), f"node_alphas mismatch at max_d={max_d}"


# ---------------------------------------------------------------------------
# 5. Zero-H2D `_finalize_batch_readout` + `prebuilt_qry` / `remap_deep_buckets_pow2` / No-Copy `m_star`
# ---------------------------------------------------------------------------


def test_prebuilt_qry_pow2_remap_and_eval_no_copy_m_star_parity() -> None:
    torch.manual_seed(73)
    cfg = lmc.LatticeConfig(
        key_dim=32,
        value_dim=32,
        shared_payload_dim=32,
        signature_dim=16,
        num_heads=4,
        simplex_dim=4,
        num_paths_per_head=2,
        dyadic_depths=(0, 1, 2, 4, 8, 16, 32),
        dense_max_depth=4,
        pcg_steps=10,
    )
    bank = lmc.DifferentiableLatticeMemory(cfg, allocate_state=False)
    bank.eval()

    sup_k = torch.randn(2, 24, cfg.key_dim)
    sup_v = torch.randn(2, 24, cfg.value_dim)
    qry_k = torch.randn(2, 4, cfg.key_dim)  # small N_qry -> triggers n_rows * s_total < total_nodes!

    with torch.no_grad():
        solved_donor = bank.solve_differentiable_batch(
            sup_k, sup_v, max_depth=32, static_deep_buckets=256, stochastic=False
        )
        solved_prefix = bank.solve_differentiable_batch(
            sup_k, sup_v, max_depth=16, static_deep_buckets=64, stochastic=False
        )

        # Prebuild once on donor's (depths=..32, buckets=256) and reuse on BOTH donor & prefix!
        prebuilt = bank.prebuild_query_routing(
            qry_k, solved_donor.active_depths, solved_donor.n_deep_buckets, stochastic=False
        )
        v_d_ref, m_d_ref, s_d_ref, _, _ = bank.eval_solved_raw(solved_donor, qry_k, stochastic=False)
        v_d_pre, m_d_pre, s_d_pre, _, _ = bank.eval_solved_raw(
            solved_donor, qry_k, prebuilt_qry=prebuilt
        )
        assert torch.equal(v_d_pre, v_d_ref)
        assert torch.equal(m_d_pre, m_d_ref)
        assert torch.equal(s_d_pre, s_d_ref)

        # Remapped reuse on prefix (subset depths=..16, smaller pow2 buckets=64) -> bit-exact!
        v_p_ref, m_p_ref, s_p_ref, _, _ = bank.eval_solved_raw(solved_prefix, qry_k, stochastic=False)
        v_p_pre, m_p_pre, s_p_pre, _, _ = bank.eval_solved_raw(
            solved_prefix, qry_k, prebuilt_qry=prebuilt
        )
        assert torch.equal(v_p_pre, v_p_ref)
        assert torch.equal(m_p_pre, m_p_ref)
        assert torch.equal(s_p_pre, s_p_ref)

        # Also verify 3-tuple `(idx, w, spans)` form works
        v_d_t3, m_d_t3, s_d_t3, _, _ = bank.eval_solved_raw(
            solved_donor,
            qry_k,
            prebuilt_qry=(prebuilt.qry_idx_all, prebuilt.qry_w_all, prebuilt.qry_spans),
        )
        assert torch.equal(v_d_t3, v_d_ref)
        assert torch.equal(m_d_t3, m_d_ref)
        assert torch.equal(s_d_t3, s_d_ref)


@pytest.mark.parametrize("drop_shallow", [False, True])
@pytest.mark.parametrize("top_k", [None, 3])
def test_finalize_batch_readout_zero_gather_parity_and_caching(
    drop_shallow: bool, top_k: int | None
) -> None:
    torch.manual_seed(89)
    cfg = lmc.LatticeConfig(
        key_dim=24,
        value_dim=16,
        shared_payload_dim=32,
        signature_dim=12,
        num_heads=4,
        num_slot_groups=2,
        simplex_dim=4,
        dyadic_depths=(0, 1, 2, 4, 8, 16, 32),
        dense_max_depth=4,
    )
    bank = lmc.DifferentiableLatticeMemory(cfg, allocate_state=False)
    bank.eval()
    bsz, n_qry = 2, 8
    active_depths = cfg.dyadic_depths
    n_d = len(active_depths)
    val_d = torch.randn(n_d, bsz, n_qry, cfg.num_heads, cfg.effective_value_dim)
    mass_d = torch.rand(n_d, bsz, n_qry, cfg.num_heads) * 2.0
    sig_d = torch.randn(n_d, bsz, n_qry, cfg.num_heads, cfg.signature_dim)
    qry_k = torch.randn(bsz, n_qry, cfg.key_dim)

    pred, aux = bank._finalize_batch_readout(
        val_d, mass_d, sig_d, qry_k, active_depths, drop_shallow_depths=drop_shallow, top_k=top_k
    )
    # Reference computation via explicit per-tier indexing
    fmeta = bank._get_finalize_meta(active_depths, 4, qry_k.device)
    assert fmeta["all_prefix_contiguous"] is True
    # Force fallback branch by temporarily flipping all_prefix_contiguous=False and compare!
    fmeta["all_prefix_contiguous"] = False
    try:
        pred_ref, aux_ref = bank._finalize_batch_readout(
            val_d, mass_d, sig_d, qry_k, active_depths, drop_shallow_depths=drop_shallow, top_k=top_k
        )
    finally:
        fmeta["all_prefix_contiguous"] = True

    assert torch.allclose(pred, pred_ref, atol=1e-6, rtol=1e-5)
    for k_aux in ("slot_values", "slot_prototypes", "scores"):
        assert torch.allclose(aux[k_aux], aux_ref[k_aux], atol=1e-6, rtol=1e-5)
    assert torch.equal(aux["valid_mask"], aux_ref["valid_mask"])
    assert torch.equal(aux["depth_indices"], aux_ref["depth_indices"])


# ---------------------------------------------------------------------------
# 6. Router `log_sigma` Deduplication & Vectorized Deterministic Sigma-Points
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_paths", [1, 2, 3, 5])
def test_router_vectorized_sigma_points_and_dedup_parity(
    monkeypatch: pytest.MonkeyPatch, num_paths: int
) -> None:
    torch.manual_seed(101)
    cfg = lmc.LatticeConfig(
        key_dim=32,
        value_dim=16,
        shared_payload_dim=16,
        signature_dim=12,
        num_heads=4,
        simplex_dim=4,
        num_paths_per_head=num_paths,
        dyadic_depths=(1, 2, 4, 8, 16, 32),
        dense_max_depth=4,
    )
    bank = lmc.DifferentiableLatticeMemory(cfg, allocate_state=False)
    router = bank.router
    router.eval()

    keys = torch.randn(2, 12, cfg.key_dim, requires_grad=True)
    mu_ref, log_sigma_ref = router(keys)
    hp = router.sample_hierarchical_paths(keys, stochastic=False, max_stage=3)
    assert hp.log_sigma is not None
    assert torch.allclose(hp.log_sigma, log_sigma_ref, atol=1e-7, rtol=1e-7)

    # Verify stage 1 deterministic sigma points match explicit reference loop
    sigma = torch.exp(log_sigma_ref)
    n_dirs = router.sigma_dirs.shape[1]
    ref_list = [F.softmax(mu_ref, dim=-1)]
    for idx in range(1, num_paths):
        dir_idx = ((idx - 1) // 2) % n_dirs
        sign = 1.0 if (idx % 2 == 1) else -1.0
        ref_list.append(F.softmax(mu_ref + sign * sigma * router.sigma_dirs[:, dir_idx, :], dim=-1))
    p_coarse_ref = torch.stack(ref_list, dim=-2)
    assert torch.allclose(hp.p_coarse, p_coarse_ref, atol=1e-6, rtol=1e-6)

    # Verify solve_differentiable_batch calls router.mu_proj ONCE (no duplicate router(sup_k_safe)!)
    mu_calls = 0
    orig_mu_fwd = router.mu_proj.forward

    def _counting_mu(x: torch.Tensor) -> torch.Tensor:
        nonlocal mu_calls
        mu_calls += 1
        return orig_mu_fwd(x)

    monkeypatch.setattr(router.mu_proj, "forward", _counting_mu)
    sup_v = torch.randn(2, 12, cfg.value_dim)
    _ = bank.solve_differentiable_batch(keys.detach(), sup_v, static_deep_buckets=16, stochastic=False)
    assert mu_calls == 1, f"Expected router.mu_proj called ONCE in solve_differentiable_batch, got {mu_calls}"


def test_tpu_pcg_solve_multi_rhs_never_calls_cholesky(monkeypatch: pytest.MonkeyPatch) -> None:
    """On TPU/XLA devices, _pcg_solve_multi_rhs with prebuilt_dense_a MUST stay on strict-FP32 PCG
    and never invoke torch.linalg.cholesky (unimplemented aten::linalg_cholesky_ex.L on TorchTPU)."""
    torch.manual_seed(77)
    n_blk, blk_nodes, m_dim = 2, 12, 4
    num_nodes = n_blk * blk_nodes
    x = torch.randn(n_blk, blk_nodes, blk_nodes, dtype=torch.float32)
    a_blk = torch.bmm(x.transpose(-1, -2), x) * 0.1
    diag = a_blk.diagonal(dim1=-2, dim2=-1).reshape(num_nodes)
    alphas = torch.full((num_nodes,), 0.5, dtype=torch.float32)
    rhs = torch.randn(num_nodes, m_dim, dtype=torch.float32)
    dummy_idx = torch.zeros((n_blk * 4, 2), dtype=torch.long)
    dummy_w = torch.zeros((n_blk * 4, 2), dtype=torch.float32)
    dummy_om = torch.ones((n_blk * 4,), dtype=torch.float32)

    monkeypatch.setattr(lmc, "_is_tpu_or_xla", lambda _dev: True)

    def _boom(*_a, **_kw):
        raise AssertionError("torch.linalg.cholesky must NOT be called on TPU/XLA!")

    monkeypatch.setattr(torch.linalg, "cholesky", _boom)
    assert lmc._cholesky_enabled(True, device=rhs.device) is False
    assert lmc._select_dense_regime(blk_nodes, 8, use_cholesky=True, device=rhs.device) == "pcg"

    sol, stats = lmc.solve_pcg_rhs(
        dummy_idx,
        dummy_w,
        rhs,
        alphas,
        dummy_om,
        num_nodes=num_nodes,
        steps=32,
        tol=1e-6,
        num_blocks=n_blk,
        prebuilt_dense_a=(a_blk, diag, torch.float32),
        use_cholesky=True,
    )
    ref = torch.linalg.solve(
        a_blk + torch.diag_embed(alphas.view(n_blk, blk_nodes)),
        rhs.view(n_blk, blk_nodes, m_dim),
    ).reshape(num_nodes, m_dim)
    assert torch.allclose(sol, ref, atol=1e-4, rtol=1e-4)
    assert stats["rel_residual"] < 1e-4
