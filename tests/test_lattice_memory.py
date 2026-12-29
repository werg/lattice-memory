"""Comprehensive tests for Differentiable Lattice Memory Core (`lattice_memory.core`)."""

from __future__ import annotations

import itertools
import math
import time
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from lattice_memory.core import (
    DifferentiableLatticeMemory,
    DistributionalLatticeRouter,
    HierarchicalPaths,
    LatticeConfig,
    LatticeMemoryBank,
    LatticeMemoryState,
    LatticePCGImplicitSolve,
    LayeredLatticeBank,
    MultiOrderLatticeBank,
    build_binomial_table,
    combinatorial_rank,
    combinatorial_unrank,
    hash_packed_coords,
    kuhn_barycentric_triangulate,
    lattice_pcg_solve,
    merge_lattice_banks,
    pack_lattice_coords,
    parent_coords_dyadic,
    promote_delta_into,
    solve_pcg_fp32,
    sparse_matvec_W,
    sparse_matvec_WT,
    unpack_lattice_coords,
)
from lattice_memory.schema import RetrievedBank


def _make_small_config(**overrides: object) -> LatticeConfig:
    defaults: dict[str, object] = dict(
        key_dim=32,
        value_dim=64,
        shared_payload_dim=64,
        num_heads=4,
        simplex_dim=6,
        dyadic_depths=(1, 2, 4, 8, 16, 32, 64, 128),
        dense_max_depth=4,
        deep_table_size=4096,
        signature_dim=24,
        signature_cos_threshold=0.40,
        num_paths_per_head=2,
        pcg_steps=12,
        pcg_tol=1e-5,
        overflow_capacity=256,
        num_slot_groups=2,
    )
    defaults.update(overrides)
    return LatticeConfig(**defaults)  # type: ignore[arg-type]


def test_default_config_capacities_and_native_widths() -> None:
    cfg = LatticeConfig()
    # Default drops smudged d=0 root and extends up to d=128 with value_dim=1024.
    assert cfg.dyadic_depths == (1, 2, 4, 8, 16, 32, 64, 128)
    assert 0 not in cfg.dyadic_depths
    assert cfg.value_dim == 1024
    assert cfg.shared_payload_dim == 2048
    assert cfg.deep_table_size == 65536
    # 3 cumulative Matryoshka scale tiers (d<=4, d<=16, d<=128) x 4 head groups = 12 complete slots.
    assert cfg.num_readout_slots == 12
    assert cfg.readout_tier_depths() == (4, 16, 128)

    # Serving preset provides 524k/head (4.2M+ deep slots across 8 heads).
    srv = LatticeConfig.serving_default()
    assert srv.deep_table_size == 524288
    assert srv.num_heads * srv.deep_table_size == 4_194_304

    # Test both 1024-d bottleneck width and 2048-d native zero-bottleneck width!
    cfg_1024 = LatticeConfig(
        key_dim=32, value_dim=1024, shared_payload_dim=2048, num_heads=2, deep_table_size=256, overflow_capacity=16
    )
    bank_1024 = DifferentiableLatticeMemory(cfg_1024)
    assert isinstance(bank_1024.val_down, torch.nn.Linear)
    assert isinstance(bank_1024.val_up, torch.nn.Linear)

    cfg_2048 = LatticeConfig(
        key_dim=32, value_dim=2048, shared_payload_dim=2048, num_heads=2, deep_table_size=512, overflow_capacity=16
    )
    k = F.normalize(torch.randn(8, 32), dim=-1)
    v = torch.randn(8, 2048)
    bank_2048 = LatticeMemoryBank.from_existing_kv(None, k, v, config=cfg_2048, pcg_steps=10, populate_overflow=False)
    assert isinstance(bank_2048.val_down, torch.nn.Identity)
    assert isinstance(bank_2048.val_up, torch.nn.Identity)
    ro = bank_2048.read_uncollapsed(k)
    assert ro.reconstructed.shape == (8, 2048)
    assert F.cosine_similarity(ro.reconstructed, v, dim=-1).mean().item() > 0.98


# ---------------------------------------------------------------------------
# 1. Kuhn Barycentric Triangulation Exactness & Gradients
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [4, 6, 8])
@pytest.mark.parametrize("d", [0, 1, 2, 4, 8, 16, 32, 64, 128])
def test_kuhn_triangulation_exact_identities(k: int, d: int) -> None:
    torch.manual_seed(100 + k * 31 + d)

    # Random interior points (Dirichlet-like via exponential), corners, edges, faces, and ties.
    raw = torch.empty((2048, k), dtype=torch.float64).exponential_()
    p_rand = raw / raw.sum(dim=-1, keepdim=True)

    corners = torch.eye(k, dtype=torch.float64)
    edges = []
    for i in range(k):
        for j in range(i + 1, k):
            v = torch.zeros(k, dtype=torch.float64)
            v[i] = 0.5
            v[j] = 0.5
            edges.append(v)
    p_edges = torch.stack(edges, dim=0)
    p_uniform = torch.full((1, k), 1.0 / k, dtype=torch.float64)
    # Exact tie-heavy barycentric points
    p_ties = torch.tensor(
        [
            [0.25, 0.25, 0.25, 0.25] + [0.0] * (k - 4),
            [0.0] * (k - 3) + [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        ],
        dtype=torch.float64,
    )
    p_all = torch.cat([p_rand, corners, p_edges, p_uniform, p_ties], dim=0)

    verts, weights = kuhn_barycentric_triangulate(p_all, d)

    expected_v = 1 if d == 0 else k
    assert verts.shape == (p_all.shape[0], expected_v, k)
    assert weights.shape == (p_all.shape[0], expected_v)
    assert verts.dtype == torch.long

    # Every vertex (even 0-weight vertices!) must lie strictly in L_d.
    assert int(verts.min().item()) >= 0
    assert torch.equal(verts.sum(dim=-1), torch.full_like(verts.sum(dim=-1), d))

    # Weights must be non-negative and sum to 1.
    assert float(weights.min().item()) >= -1e-12
    assert float((weights.sum(dim=-1) - 1.0).abs().max().item()) < 1e-12

    # Exact barycentric reconstruction: sum_i w_i * v_i == d * p.
    recon = (weights.unsqueeze(-1) * verts.to(torch.float64)).sum(dim=-2)
    err = (recon - float(d) * p_all).abs().max().item()
    assert err < 1e-11, f"k={k}, d={d} max barycentric error={err}"

    # Verify tight unit-hypercube containment around u = d * p for d >= 1.
    if d >= 1:
        u = float(d) * p_all
        lo = torch.floor(u - 1e-9).clamp_min(0).to(torch.long).unsqueeze(-2)
        hi = torch.ceil(u + 1e-9).clamp_max(d).to(torch.long).unsqueeze(-2)
        assert bool(((verts >= lo) & (verts <= hi)).all().item())


def test_kuhn_triangulation_10k_fp32_and_exact_gradients() -> None:
    torch.manual_seed(42)
    k, d = 6, 32
    logits = torch.randn(10000, k, dtype=torch.float32) * 2.0
    p = F.softmax(logits, dim=-1)
    verts, weights = kuhn_barycentric_triangulate(p, d)
    recon = (weights.unsqueeze(-1) * verts.to(torch.float32)).sum(dim=-2)
    assert float((recon - float(d) * p).abs().max().item()) < 1e-5
    assert float((weights.sum(dim=-1) - 1.0).abs().max().item()) < 1e-6

    # Check exact piecewise-constant derivatives w.r.t. p inside interior cells via gradcheck.
    p_grad = F.softmax(torch.randn(16, k, dtype=torch.float64), dim=-1).detach().requires_grad_(True)
    node_vals = torch.randn(16, k, 5, dtype=torch.float64)

    def fn(p_in: torch.Tensor) -> torch.Tensor:
        _, w = kuhn_barycentric_triangulate(p_in, d)
        return (w.unsqueeze(-1) * node_vals).sum()

    assert torch.autograd.gradcheck(fn, (p_grad,), eps=1e-6, atol=1e-5, rtol=1e-4)
    # Confirm gradient is genuinely non-zero.
    out = fn(p_grad)
    out.backward()
    assert p_grad.grad is not None and float(p_grad.grad.abs().max().item()) > 1e-3


# ---------------------------------------------------------------------------
# 2. Packed Coordinates, Combinatorial Ranking & Dyadic Parent Helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [4, 6, 8])
def test_pack_unpack_roundtrip_all_depths(k: int) -> None:
    torch.manual_seed(7 + k)
    for d_idx, d in enumerate((0, 1, 2, 4, 8, 16, 32, 64, 128)):
        p = F.softmax(torch.randn(128, k), dim=-1)
        verts, _ = kuhn_barycentric_triangulate(p, d)
        packed = pack_lattice_coords(verts, d_idx)
        assert packed.dtype == torch.int64
        assert not bool((packed == -1).any().item())
        unpacked = unpack_lattice_coords(packed, k)
        assert torch.equal(unpacked, verts)


@pytest.mark.parametrize("k,d", [(6, 0), (6, 1), (6, 2), (6, 4), (4, 6)])
def test_combinatorial_rank_exact_bijection(k: int, d: int) -> None:
    # Enumerate ALL weak compositions of d into k parts.
    comps: list[tuple[int, ...]] = []

    def _gen(rem: int, slots: int, prefix: tuple[int, ...]) -> None:
        if slots == 1:
            comps.append(prefix + (rem,))
            return
        for v in range(rem + 1):
            _gen(rem - v, slots - 1, prefix + (v,))

    _gen(d, k, ())
    coords = torch.tensor(comps, dtype=torch.long)
    expected_count = math.comb(d + k - 1, k - 1)
    assert coords.shape[0] == expected_count

    binom = build_binomial_table(d + k + 2, k)
    ranks = combinatorial_rank(coords, d, k, binom)
    assert ranks.shape == (expected_count,)
    assert int(ranks.min().item()) == 0
    assert int(ranks.max().item()) == expected_count - 1
    assert torch.unique(ranks).numel() == expected_count

    # Exact inverse via combinatorial_unrank
    recovered = combinatorial_unrank(ranks, d, k, binom)
    assert torch.equal(recovered, coords)


@pytest.mark.parametrize("d", [1, 2, 4, 8, 16, 32, 64])
def test_parent_coords_dyadic_exactness(d: int) -> None:
    torch.manual_seed(99 + d)
    k = 6
    p = F.softmax(torch.randn(256, k), dim=-1)
    verts, _ = kuhn_barycentric_triangulate(p, d)
    coords = verts[:, 0, :]  # (256, k) in L_d

    parent_v, parent_w = parent_coords_dyadic(coords, d)
    parent_d = d // 2
    assert int(parent_v.min().item()) >= 0
    assert torch.equal(parent_v.sum(dim=-1), torch.full_like(parent_v.sum(dim=-1), parent_d))
    assert float((parent_w.sum(dim=-1) - 1.0).abs().max().item()) < 1e-6

    recon = (parent_w.unsqueeze(-1) * parent_v.to(torch.float32)).sum(dim=-2)
    expected = coords.to(torch.float32) * (float(parent_d) / float(d))
    assert float((recon - expected).abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# 3. Distributional Multi-Path Router
# ---------------------------------------------------------------------------


def test_distributional_router_stochastic_eval_init_and_balance() -> None:
    torch.manual_seed(123)
    cfg = _make_small_config(num_paths_per_head=3)
    router = DistributionalLatticeRouter(cfg)

    # Create clustered keys on unit sphere.
    centers = F.normalize(torch.randn(10, cfg.key_dim), dim=-1)
    keys = F.normalize(
        centers.repeat_interleave(40, dim=0) + 0.15 * torch.randn(400, cfg.key_dim), dim=-1
    )

    # Evaluate stochastic training paths & gradient flow to mu, log_sigma, path_weight_logits.
    router.train()
    mu, log_sigma = router(keys[:32])
    paths_s1, pw_s1 = router.sample_paths(keys[:32], stochastic=True)
    paths_s2, _ = router.sample_paths(keys[:32], stochastic=True)
    assert paths_s1.shape == (32, cfg.num_heads, 3, cfg.simplex_dim)
    assert pw_s1.shape == (32, cfg.num_heads, 3)
    assert float((paths_s1.sum(dim=-1) - 1.0).abs().max().item()) < 1e-6
    assert float((pw_s1.sum(dim=-1) - 1.0).abs().max().item()) < 1e-6
    # Path 0 is mean path (deterministic), paths 1..2 are stochastic samples!
    assert torch.allclose(paths_s1[:, :, 0], paths_s2[:, :, 0], atol=1e-6)
    assert float((paths_s1[:, :, 1:] - paths_s2[:, :, 1:]).abs().max().item()) > 1e-3

    loss = (paths_s1 * pw_s1.unsqueeze(-1)).pow(2).sum() + router.load_balance_loss(
        paths_s1, log_sigma
    )
    loss.backward()
    assert router.mu_proj.weight.grad is not None and router.mu_proj.weight.grad.abs().sum() > 0
    assert (
        router.log_sigma_proj.weight.grad is not None
        and router.log_sigma_proj.weight.grad.abs().sum() > 0
    )
    assert (
        router.path_weight_logits.grad is not None
        and router.path_weight_logits.grad.abs().sum() > 0
    )

    # Deterministic quasi-MC sigma-points in eval mode are reproducible and non-degenerate.
    router.eval()
    p_det1, w_det1 = router.sample_paths(keys[:32], stochastic=False)
    p_det2, w_det2 = router.sample_paths(keys[:32], stochastic=False)
    assert torch.equal(p_det1, p_det2)
    assert torch.equal(w_det1, w_det2)
    assert float((p_det1[:, :, 0] - p_det1[:, :, 1]).abs().max().item()) > 1e-3

    # Spherical k-means++ initialization improves simplex coverage & reduces load imbalance.
    router.init_from_keys(keys, num_iters=15, temperature=4.0, seed=0)
    paths_after, _ = router.sample_paths(keys, stochastic=False)
    bal_after = float(router.load_balance_loss(paths_after).item())
    assert bal_after < 0.08, f"Expected balanced simplex coverage after init_from_keys, got {bal_after}"

    # 3-Stage Block-Recurrent Hierarchical Path Sampling:
    # Enable non-zero Stage 2 & Stage 3 refinement weights and verify bounded nesting + gradient flow.
    with torch.no_grad():
        torch.nn.init.normal_(router.stage2_delta_mu.weight, std=0.5)
        torch.nn.init.normal_(router.stage3_delta_mu.weight, std=0.5)
    router.train()
    router.zero_grad()
    hp = router.sample_hierarchical_paths(keys[:16], stochastic=True, max_stage=3)
    assert isinstance(hp, HierarchicalPaths)
    assert hp.p_coarse.shape == (16, cfg.num_heads, 3, cfg.simplex_dim)
    assert hp.p_mid is not None and hp.p_mid.shape == hp.p_coarse.shape
    assert hp.p_deep is not None and hp.p_deep.shape == hp.p_coarse.shape
    assert float((hp.p_mid.sum(dim=-1) - 1.0).abs().max().item()) < 1e-6
    assert float((hp.p_deep.sum(dim=-1) - 1.0).abs().max().item()) < 1e-6
    # Refinements are genuinely active (non-identical to parent) yet cleanly bounded!
    assert float((hp.p_mid - hp.p_coarse).abs().max().item()) > 1e-3
    assert float((hp.p_deep - hp.p_mid).abs().max().item()) > 1e-3
    assert float((hp.p_mid - hp.p_coarse).abs().mean().item()) < 0.15
    assert float((hp.p_deep - hp.p_mid).abs().mean().item()) < 0.10

    h_loss = (hp.p_coarse.pow(2) + hp.p_mid.pow(2) + hp.p_deep.pow(2)).sum()
    h_loss.backward()
    assert router.stage2_delta_mu.weight.grad is not None and router.stage2_delta_mu.weight.grad.abs().sum() > 0
    assert router.stage3_delta_mu.weight.grad is not None and router.stage3_delta_mu.weight.grad.abs().sum() > 0

    # Strict memory-independence: deterministic eval paths depend ONLY on keys & router.
    router.eval()
    hp_a = router.sample_hierarchical_paths(keys[:16], stochastic=False, max_stage=3)
    hp_b = router.sample_hierarchical_paths(keys[:16], stochastic=False, max_stage=3)
    assert torch.equal(hp_a.p_coarse, hp_b.p_coarse)
    assert hp_a.p_mid is not None and hp_b.p_mid is not None and torch.equal(hp_a.p_mid, hp_b.p_mid)
    assert hp_a.p_deep is not None and hp_b.p_deep is not None and torch.equal(hp_a.p_deep, hp_b.p_deep)


# ---------------------------------------------------------------------------
# 4. fp32 Jacobi-PCG Convergence, bf16 Safety & Exact Implicit Backward
# ---------------------------------------------------------------------------


def test_pcg_fp32_convergence_beats_unpreconditioned_and_handles_bf16() -> None:
    torch.manual_seed(2026)
    # Real multi-resolution lattice incidence system across d in (0, 1, 2, 4, 8, 16, 32, 64)
    # where shallow root degree (~N) and deep degree (~1) span >250x diagonal scale!
    cfg = _make_small_config(
        key_dim=48,
        value_dim=48,
        shared_payload_dim=48,
        num_heads=1,
        num_paths_per_head=2,
    )
    router = DistributionalLatticeRouter(cfg)
    n_samples = 256
    keys = F.normalize(torch.randn(n_samples, cfg.key_dim), dim=-1)
    router.init_from_keys(keys)
    paths, pw = router.sample_paths(keys, stochastic=False)  # (N, 1, P, k)

    binom = build_binomial_table(cfg.dense_max_depth + cfg.simplex_dim + 2, cfg.simplex_dim)
    layout = cfg.dense_level_layout()
    n_dense = cfg.num_dense_nodes
    alphas_by_d = cfg.depth_alphas()

    idx_parts: list[torch.Tensor] = []
    w_parts: list[torch.Tensor] = []
    dense_alphas = torch.zeros(n_dense, dtype=torch.float32)
    deep_packed_parts: list[torch.Tensor] = []
    deep_didx_parts: list[torch.Tensor] = []
    deep_w_parts: list[torch.Tensor] = []

    for d_idx, d in enumerate(cfg.dyadic_depths):
        verts, bary_w = kuhn_barycentric_triangulate(paths[:, 0], d)
        comb_w = (pw[:, 0].unsqueeze(-1) * bary_w).reshape(n_samples, -1)
        if d <= cfg.dense_max_depth:
            offset, cnt = layout[d]
            dense_alphas[offset : offset + cnt] = alphas_by_d[d_idx]
            ranks = (combinatorial_rank(verts, d, cfg.simplex_dim, binom) + offset).reshape(
                n_samples, -1
            )
            idx_parts.append(ranks)
            w_parts.append(comb_w)
        else:
            packed = pack_lattice_coords(verts, d_idx).reshape(n_samples, -1)
            deep_packed_parts.append(packed)
            deep_didx_parts.append(torch.full_like(packed, d_idx))
            deep_w_parts.append(comb_w)

    dp_all = torch.cat(deep_packed_parts, dim=1)
    dd_all = torch.cat(deep_didx_parts, dim=1)
    dw_all = torch.cat(deep_w_parts, dim=1)
    uniq_p, inv_p = torch.unique(dp_all.reshape(-1), return_inverse=True)
    uniq_didx = torch.zeros(uniq_p.shape[0], dtype=torch.long)
    uniq_didx.scatter_(0, inv_p, dd_all.reshape(-1))
    alphas_t = torch.tensor(alphas_by_d, dtype=torch.float32)
    deep_alphas = alphas_t[uniq_didx]

    indices = torch.cat(idx_parts + [inv_p.view_as(dp_all) + n_dense], dim=1)
    weights = torch.cat(w_parts + [dw_all], dim=1)
    alphas = torch.cat([dense_alphas, deep_alphas], dim=0)
    num_nodes = alphas.shape[0]
    omegas = torch.exp(torch.randn(n_samples) * 0.5).clamp(0.25, 4.0)
    targets = torch.randn(n_samples, 48)

    # 1) Multi-scale degree-skewed ridge system (high-degree root + sparse deep nodes,
    #    100x+ diagonal scale spread): Jacobi-PCG hits < 1e-4 residual in <= 15 steps,
    #    decisively beats unpreconditioned CG, and matches exact torch.linalg.solve!
    n_s, n_m, d_v = 128, 200, 16
    idx_ms = torch.randint(1, n_m, (n_s, 4))
    idx_ms[:, 0] = 0  # high-degree shallow root touched by every row
    w_ms = torch.cat([torch.ones(n_s, 1), torch.rand(n_s, 3) * 0.5], dim=1)
    a_ms = torch.full((n_m,), 0.5)
    om_ms = torch.exp(torch.randn(n_s) * 0.5)
    t_ms = torch.randn(n_s, d_v)

    sol_pcg, info_pcg = solve_pcg_fp32(
        idx_ms, w_ms, t_ms, a_ms, om_ms, n_m, steps=15, tol=1e-8, use_preconditioner=True, return_info=True
    )
    _, info_cg = solve_pcg_fp32(
        idx_ms, w_ms, t_ms, a_ms, om_ms, n_m, steps=15, tol=1e-8, use_preconditioner=False, return_info=True
    )
    assert info_pcg["rel_residual"] < 1e-4, f"Jacobi-PCG residual too high: {info_pcg}"
    assert info_pcg["rel_residual"] < info_cg["rel_residual"] * 0.1, (
        f"Expected Jacobi-PCG ({info_pcg['rel_residual']}) to beat unpreconditioned CG ({info_cg['rel_residual']})"
    )
    w_dense = torch.zeros(n_s, n_m)
    w_dense.scatter_add_(1, idx_ms, w_ms)
    a_mat = w_dense.T @ (om_ms[:, None] * w_dense) + torch.diag(a_ms)
    b_mat = w_dense.T @ (om_ms[:, None] * t_ms)
    x_exact = torch.linalg.solve(a_mat, b_mat)
    assert float((sol_pcg - x_exact).abs().max().item()) < 1e-4

    # 2) Full 8-depth default alpha_0=1e-3 lattice: Jacobi-PCG achieves > 0.998 cosine fidelity in 10 steps
    #    and > 3x lower residual than unpreconditioned CG.
    sol_def_p, info_def_p = solve_pcg_fp32(
        indices, weights, targets, alphas, omegas, num_nodes, steps=10, tol=1e-6, return_info=True
    )
    _, info_def_c = solve_pcg_fp32(
        indices,
        weights,
        targets,
        alphas,
        omegas,
        num_nodes,
        steps=10,
        tol=1e-6,
        use_preconditioner=False,
        return_info=True,
    )
    assert info_def_p["rel_residual"] < info_def_c["rel_residual"] * 0.35
    assert F.cosine_similarity(sparse_matvec_W(indices, weights, sol_def_p), targets, dim=-1).mean().item() > 0.998

    # 3) Strict fp32 accumulation under bf16 inputs: zero NaNs and > 0.999 parity with fp32 solve.
    sol_bf16 = solve_pcg_fp32(
        idx_ms,
        w_ms.to(torch.bfloat16),
        t_ms.to(torch.bfloat16),
        a_ms.to(torch.bfloat16),
        om_ms.to(torch.bfloat16),
        n_m,
        steps=15,
        tol=1e-5,
    )
    assert isinstance(sol_bf16, torch.Tensor)
    assert sol_bf16.dtype == torch.float32
    assert torch.isfinite(sol_bf16).all()
    assert F.cosine_similarity(sol_bf16.flatten(), sol_pcg.flatten(), dim=0).item() > 0.999


def test_lattice_pcg_implicit_backward_gradcheck_float64() -> None:
    torch.manual_seed(77)
    n_samples = 10
    num_nodes = 14
    m_dim = 4

    # Deliberately include duplicate node indices within some rows to verify multi-path overlap!
    indices = torch.randint(0, num_nodes, (n_samples, 5), dtype=torch.long)
    indices[0, 1] = indices[0, 0]
    indices[3, 4] = indices[3, 2]

    weights = (torch.rand(n_samples, 5, dtype=torch.float64) + 0.1).requires_grad_(True)
    targets = torch.randn(n_samples, m_dim, dtype=torch.float64, requires_grad=True)
    alphas = (torch.rand(num_nodes, dtype=torch.float64) * 0.2 + 0.05).requires_grad_(True)
    omegas = (torch.rand(n_samples, dtype=torch.float64) + 0.5).requires_grad_(True)

    def fn(
        w: torch.Tensor, v: torch.Tensor, a: torch.Tensor, om: torch.Tensor
    ) -> torch.Tensor:
        return lattice_pcg_solve(indices, w, v, a, om, num_nodes, steps=60, tol=1e-12)

    assert torch.autograd.gradcheck(
        fn, (weights, targets, alphas, omegas), eps=1e-6, atol=1e-5, rtol=1e-4
    )


# ---------------------------------------------------------------------------
# 5. Open-Addressed Linear Probing, Collision Rejection & Telemetry
# ---------------------------------------------------------------------------


def test_open_addressed_linear_probing_and_collision_rejection() -> None:
    cfg = _make_small_config(num_heads=2, deep_table_size=32, max_probe_steps=8)
    state = LatticeMemoryState.empty(cfg)

    # Craft 6 distinct packed coordinates that ALL hash to the EXACT same home bucket on head 0!
    d_idx = 6  # depth 32
    colliding: list[int] = []
    target_bucket = 7
    for a in range(33):
        for b in range(33 - a):
            c = 32 - a - b
            coord = torch.tensor([[a, b, c, 0, 0, 0]], dtype=torch.long)
            p = pack_lattice_coords(coord, d_idx)
            if int(hash_packed_coords(p, 0, 32).item()) == target_bucket:
                colliding.append(int(p.item()))
            if len(colliding) >= 6:
                break
        if len(colliding) >= 6:
            break
    assert len(colliding) == 6

    # Insert first 5 colliding keys; keep the 6th UNSTORED to verify collision rejection!
    p_ins = torch.tensor(colliding[:5], dtype=torch.int64)
    d_ins = torch.full((5,), d_idx, dtype=torch.int16)
    slots = state.allocate_deep_slots_head(0, p_ins, d_ins, max_probe_steps=8)
    assert torch.unique(slots).numel() == 5
    # Verify consecutive linear probing around home bucket 7.
    expected_slots = torch.tensor([(target_bucket + i) % 32 for i in range(5)], dtype=torch.long)
    assert torch.equal(torch.sort(slots).values, torch.sort(expected_slots).values)

    # Lookup all 5 stored keys -> all found at exact slots!
    q_slots, found = state.lookup_deep(p_ins, torch.zeros_like(p_ins), max_probe_steps=8)
    assert bool(found.all().item())
    assert torch.equal(q_slots, slots)

    # Lookup the 6th UNSTORED key hashing to the same bucket -> MUST be rejected (found=False)!
    p_miss = torch.tensor([colliding[5]], dtype=torch.int64)
    _, miss_found = state.lookup_deep(p_miss, torch.zeros_like(p_miss), max_probe_steps=8)
    assert not bool(miss_found.any().item())

    # Telemetry reports exact load factor and probe displacement.
    telem = state.table_telemetry()
    assert telem["deep_populated_nodes"] == 5.0
    assert abs(telem["mean_probe_length"] - 2.0) < 1e-6  # (0+1+2+3+4)/5 = 2.0
    assert telem["max_probe_length"] == 4.0
    assert telem["collision_evictions"] == 0.0


# ---------------------------------------------------------------------------
# 6. Uncollapsed Readout, Matryoshka Truncation & 0 -> 0 Miss Abstention
# ---------------------------------------------------------------------------


def test_uncollapsed_readout_matryoshka_and_zero_to_zero_abstention() -> None:
    torch.manual_seed(303)
    cfg = _make_small_config(
        key_dim=64,
        value_dim=64,
        shared_payload_dim=64,
        num_heads=8,
        num_slot_groups=4,
        signature_dim=32,
        deep_table_size=8192,
    )
    # Empty bank -> exact 0 -> 0 on any query!
    empty_bank = DifferentiableLatticeMemory(cfg)
    q_any = F.normalize(torch.randn(16, cfg.key_dim), dim=-1)
    ro_empty = empty_bank.read_uncollapsed(q_any)
    assert ro_empty.slot_values.shape == (16, 3 * 4, 64)
    assert not bool(ro_empty.valid_mask.any().item())
    assert float(ro_empty.reconstructed.abs().max().item()) == 0.0
    assert float(ro_empty.slot_values.abs().max().item()) == 0.0
    assert float(ro_empty.scores.abs().max().item()) == 0.0

    # Ingest 200 structured keys confined to subspace [0..31], test OOD keys in orthogonal subspace [32..63]!
    n_store = 200
    keys_id = torch.zeros(n_store, cfg.key_dim)
    keys_id[:, :32] = torch.randn(n_store, 32)
    keys_id = F.normalize(keys_id, dim=-1)
    vals_id = torch.randn(n_store, cfg.shared_payload_dim)

    bank = LatticeMemoryBank.from_existing_kv(
        None, keys_id, vals_id, config=cfg, pcg_steps=15, populate_overflow=False
    )

    # Full uncollapsed cumulative readout: 3 cumulative tiers (d<=4, d<=16, d<=128) x 4 groups = 12 complete slots!
    ro_full = bank.read_uncollapsed(keys_id[:32])
    assert ro_full.slot_values.shape == (32, 12, cfg.shared_payload_dim)
    assert ro_full.depth_indices.shape == (12,)
    assert ro_full.head_group_indices.shape == (12,)
    assert tuple(sorted(set(ro_full.depth_indices.tolist()))) == (4, 16, 128)
    assert len(set(ro_full.head_group_indices.tolist())) == 4
    cos_full = F.cosine_similarity(ro_full.reconstructed, vals_id[:32], dim=-1).mean().item()
    assert cos_full > 0.96, f"Expected high in-distribution fidelity, got {cos_full}"

    # Matryoshka depth truncation: max_depth=4 (1 tier x 4 = 4 slots) vs 16 (2 tiers x 4 = 8 slots) vs 128 (12 slots).
    ro_d4 = bank.read_uncollapsed(keys_id[:32], max_depth=4)
    ro_d16 = bank.read_uncollapsed(keys_id[:32], max_depth=16)
    assert ro_d4.slot_values.shape == (32, 1 * 4, cfg.shared_payload_dim)
    assert ro_d16.slot_values.shape == (32, 2 * 4, cfg.shared_payload_dim)
    assert max(ro_d4.depths_evaluated) == 4
    assert max(ro_d16.depths_evaluated) == 16
    assert ro_d4.stages_evaluated == (1,)
    assert ro_d16.stages_evaluated == (1, 2)
    assert ro_full.stages_evaluated == (1, 2, 3)
    err_d4 = (ro_d4.reconstructed - vals_id[:32]).norm(dim=-1).mean().item()
    err_d16 = (ro_d16.reconstructed - vals_id[:32]).norm(dim=-1).mean().item()
    err_d128 = (ro_full.reconstructed - vals_id[:32]).norm(dim=-1).mean().item()
    assert err_d128 <= err_d16 + 1e-3 and err_d16 < err_d4, (
        f"Expected Matryoshka refinement err_d128 ({err_d128}) <= err_d16 ({err_d16}) < err_d4 ({err_d4})"
    )

    # Exact 0 -> 0 abstention on orthogonal OOD queries!
    keys_ood = torch.zeros(128, cfg.key_dim)
    keys_ood[:, 32:] = torch.randn(128, 32)
    keys_ood = F.normalize(keys_ood, dim=-1)
    ro_ood = bank.read_uncollapsed(keys_ood)
    ood_hit_rate = float(ro_ood.valid_mask.any(dim=-1).to(torch.float32).mean().item())
    ood_norm = float(ro_ood.reconstructed.norm(dim=-1).mean().item())
    assert ood_hit_rate == 0.0, f"Expected exact 0 OOD hit rate, got {ood_hit_rate}"
    assert ood_norm == 0.0, f"Expected exact 0 OOD norm, got {ood_norm}"


# ---------------------------------------------------------------------------
# 7. Conflict-Driven Iterative Deepening
# ---------------------------------------------------------------------------


def test_conflict_driven_iterative_deepening_skips_deep_tiers() -> None:
    torch.manual_seed(505)
    cfg = _make_small_config(
        key_dim=48,
        value_dim=48,
        shared_payload_dim=48,
        num_heads=4,
        signature_dim=24,
        deep_table_size=4096,
        conflict_tier1_threshold=0.2,
        conflict_tier2_threshold=0.5,
    )
    # Cluster A (smooth, ZERO conflict): 24 nearby keys sharing the exact same value.
    center_a = F.normalize(torch.randn(1, cfg.key_dim), dim=-1)
    keys_a = F.normalize(center_a + 0.03 * torch.randn(24, cfg.key_dim), dim=-1)
    val_a = F.normalize(torch.randn(1, cfg.shared_payload_dim), dim=-1) * 3.0
    vals_a = val_a.expand(24, -1).clone()

    # Cluster B (high conflict): 24 nearby keys with wildly opposite values!
    center_b = F.normalize(torch.randn(1, cfg.key_dim), dim=-1)
    center_b = F.normalize(center_b - (center_b @ center_a.T) * center_a, dim=-1)
    keys_b = F.normalize(center_b + 0.04 * torch.randn(24, cfg.key_dim), dim=-1)
    vals_b = torch.randn(24, cfg.shared_payload_dim) * 3.0

    keys = torch.cat([keys_a, keys_b], dim=0)
    vals = torch.cat([vals_a, vals_b], dim=0)

    bank = LatticeMemoryBank.from_existing_kv(
        None, keys, vals, config=cfg, pcg_steps=15, populate_overflow=False
    )

    # Smooth cluster queries -> should early-exit at Tier 0 with ZERO deep hash lookups
    # and NEVER invoke Stage 2 or Stage 3 router networks!
    ro_smooth = bank.read_uncollapsed(keys_a[:8], iterative_deepening=True)
    assert ro_smooth.deep_table_lookups == 0
    assert ro_smooth.stages_evaluated == (1,)
    assert int(ro_smooth.tier_reached.max().item()) == 0
    assert ro_smooth.early_exit_fraction == 1.0
    cos_smooth = F.cosine_similarity(ro_smooth.reconstructed, vals_a[:8], dim=-1).mean().item()
    assert cos_smooth > 0.97

    # High-conflict cluster queries -> MUST descend into deep tiers & Stage 2/3!
    ro_conflict = bank.read_uncollapsed(keys_b[:8], iterative_deepening=True)
    assert ro_conflict.deep_table_lookups > 0
    assert 2 in ro_conflict.stages_evaluated
    assert int(ro_conflict.tier_reached.max().item()) >= 1

    # Explicitly providing high uncertainty on smooth queries also forces Stage 3 deepening!
    high_unc = torch.full((8,), 0.9)
    ro_unc = bank.read_uncollapsed(keys_a[:8], iterative_deepening=True, uncertainty=high_unc)
    assert ro_unc.deep_table_lookups > 0
    assert ro_unc.stages_evaluated == (1, 2, 3)
    assert int(ro_unc.tier_reached.min().item()) == 2


# ---------------------------------------------------------------------------
# 8. LSM Delta Writes, Recency Overwrites, Overflow, Compaction, Layering & Unlearning
# ---------------------------------------------------------------------------


def test_lsm_delta_overwrite_overflow_compaction_and_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(808)
    cfg = _make_small_config(
        key_dim=32,
        value_dim=64,
        shared_payload_dim=64,
        num_heads=4,
        delta_lr=0.8,
        decay=0.99,
        overflow_threshold=0.5,
        overflow_capacity=64,
    )
    bank = DifferentiableLatticeMemory(cfg)

    k1 = F.normalize(torch.randn(1, cfg.key_dim), dim=-1)
    v1_old = F.normalize(torch.randn(1, cfg.shared_payload_dim), dim=-1) * 4.0
    v1_new = -v1_old

    # Initial delta write makes fact immediately readable.
    stats1 = bank.write_delta(k1, v1_old, omegas=torch.tensor([3.0]), check_overflow=False)
    assert stats1["num_written"] == 1.0
    ro1 = bank.read_uncollapsed(k1)
    assert F.cosine_similarity(ro1.reconstructed, v1_old, dim=-1).item() > 0.95

    # Overwrite with higher recency weight shifts readout strongly to v1_new!
    bank.write_delta(k1, v1_new, omegas=torch.tensor([12.0]), check_overflow=False)
    ro2 = bank.read_uncollapsed(k1)
    assert F.cosine_similarity(ro2.reconstructed, v1_new, dim=-1).item() > 0.90

    # Trigger exact overflow cache with a very small lr so post-write residual > overflow_threshold.
    k_ovf = F.normalize(torch.randn(1, cfg.key_dim), dim=-1)
    v_ovf = F.normalize(torch.randn(1, cfg.shared_payload_dim), dim=-1) * 5.0
    stats_ovf = bank.write_delta(k_ovf, v_ovf, lr=0.05, check_overflow=True)
    assert stats_ovf["overflow_added"] == 1.0
    assert bank.delta_state.overflow_count == 1
    ro_ovf = bank.read_uncollapsed(k_ovf)
    assert F.cosine_similarity(ro_ovf.reconstructed, v_ovf, dim=-1).item() > 0.99

    # Compact delta -> main via localized PCG; delta_state resets to empty while recall persists!
    # Because PCG now fits `k_ovf` accurately into `main_state`, it is no longer blindly copied
    # into `main_state.overflow`, while recall stays > 0.98!
    comp_stats = bank.compact_delta(decay=0.995)
    assert comp_stats["compacted_via_pcg"] == 1.0
    assert not bank.delta_state.has_writes
    assert bank.main_state.overflow_count == 0
    ro_after = bank.read_uncollapsed(k_ovf)
    assert F.cosine_similarity(ro_after.reconstructed, v_ovf, dim=-1).item() > 0.98

    # Custom merger callback hook works cleanly.
    merger_called = {"flag": False}

    def custom_merger(
        main_s: LatticeMemoryState, delta_s: LatticeMemoryState, c: LatticeConfig
    ) -> LatticeMemoryState:
        merger_called["flag"] = True
        merged = main_s.clone()
        merged.dense_values.add_(delta_s.dense_values)
        merged.dense_mass.add_(delta_s.dense_mass)
        merged.dense_signatures.add_(delta_s.dense_signatures)
        return merged

    k2 = F.normalize(torch.randn(1, cfg.key_dim), dim=-1)
    v2 = torch.randn(1, cfg.shared_payload_dim)
    bank.write_delta(k2, v2, check_overflow=False)
    bank.compact_delta(merger=custom_merger)
    assert merger_called["flag"]

    # Save / Load checkpoint exact round-trip (both standard and mmap=True!).
    ckpt_path = tmp_path / "lattice_bank.pt"
    bank.save(ckpt_path)
    loaded = DifferentiableLatticeMemory.load(ckpt_path)
    loaded_mmap = DifferentiableLatticeMemory.load(ckpt_path, mmap=True)
    q_test = torch.cat([k1, k_ovf, k2], dim=0)
    ref_out = bank.read_uncollapsed(q_test).reconstructed
    assert torch.allclose(ref_out, loaded.read_uncollapsed(q_test).reconstructed, atol=1e-5)
    assert torch.allclose(ref_out, loaded_mmap.read_uncollapsed(q_test).reconstructed, atol=1e-5)
    acct = loaded.byte_accounting()
    assert acct.total_bytes > 0


def test_layered_linear_composition_and_delta_subtraction_unlearning() -> None:
    torch.manual_seed(909)
    cfg = _make_small_config(
        key_dim=48,
        value_dim=64,
        shared_payload_dim=64,
        num_heads=4,
        signature_dim=24,
        deep_table_size=16384,
    )
    router = DistributionalLatticeRouter(cfg)
    k_base = F.normalize(torch.randn(32, cfg.key_dim), dim=-1)
    k_dom = F.normalize(torch.randn(32, cfg.key_dim), dim=-1)
    k_sess = F.normalize(torch.randn(16, cfg.key_dim), dim=-1)
    router.init_from_keys(torch.cat([k_base, k_dom, k_sess], dim=0))

    v_base = torch.randn(32, cfg.shared_payload_dim)
    v_dom = torch.randn(32, cfg.shared_payload_dim)
    v_sess = torch.randn(16, cfg.shared_payload_dim)

    bank_base = LatticeMemoryBank.from_existing_kv(
        router, k_base, v_base, config=cfg, populate_overflow=False
    )
    bank_dom = LatticeMemoryBank.from_existing_kv(
        router, k_dom, v_dom, config=cfg, populate_overflow=False
    )
    bank_sess = LatticeMemoryBank.from_existing_kv(
        router, k_sess, v_sess, config=cfg, populate_overflow=False
    )

    layered = LayeredLatticeBank([bank_base, bank_dom, bank_sess])
    q_all = torch.cat([k_base[:8], k_dom[:8], k_sess[:8]], dim=0)

    # LayeredLatticeBank.read_uncollapsed MUST match materialize().read_uncollapsed to < 1e-4
    # (pre-gate linear vertex accumulation + single gate on composed totals)!
    ro_layered = layered.read_uncollapsed(q_all)
    mat = layered.materialize()
    ro_mat = mat.read_uncollapsed(q_all)
    assert torch.allclose(ro_layered.reconstructed, ro_mat.reconstructed, atol=1e-4)
    assert torch.allclose(ro_layered.slot_values, ro_mat.slot_values, atol=1e-4)
    assert torch.allclose(ro_layered.scores, ro_mat.scores, atol=1e-4)

    # Also verify exact parity for negative unlearning layer_weights=[1.0, -1.0] AND sparse delta layers!
    sparse_delta = DifferentiableLatticeMemory(cfg, router=router)
    sparse_delta.write_delta(k_base[:2], v_base[:2] * 0.5, lr=0.5, check_overflow=False)
    layered_with_delta = LayeredLatticeBank([bank_base, sparse_delta])
    assert torch.allclose(
        layered_with_delta.read_uncollapsed(q_all).reconstructed,
        layered_with_delta.materialize().read_uncollapsed(q_all).reconstructed,
        atol=1e-4,
    )
    layered_unlearn = LayeredLatticeBank([mat, bank_sess], layer_weights=[1.0, -1.0])
    ro_unlearn_live = layered_unlearn.read_uncollapsed(q_all)
    ro_unlearn_mat = layered_unlearn.materialize().read_uncollapsed(q_all)
    assert torch.allclose(ro_unlearn_live.reconstructed, ro_unlearn_mat.reconstructed, atol=1e-4)

    assert F.cosine_similarity(
        mat.read_uncollapsed(k_sess).reconstructed, v_sess, dim=-1
    ).mean().item() > 0.90

    # Subtract session layer -> mat becomes algebraically equal to (base + domain) and
    # session payloads are completely unlearned!
    base_dom_ref = LayeredLatticeBank([bank_base, bank_dom]).materialize()
    mat.subtract_delta(bank_sess)
    assert torch.allclose(
        mat.read_uncollapsed(q_all).reconstructed,
        base_dom_ref.read_uncollapsed(q_all).reconstructed,
        atol=1e-4,
    )
    base_cos = F.cosine_similarity(
        mat.read_uncollapsed(k_base).reconstructed, v_base, dim=-1
    ).mean().item()
    assert base_cos > 0.90
    sess_after = mat.read_uncollapsed(k_sess).reconstructed
    sess_cos_after = F.cosine_similarity(sess_after, v_sess, dim=-1).mean().item()
    assert abs(sess_cos_after) < 0.15, f"Expected session payload unlearned, got cos={sess_cos_after}"

    # LayeredLatticeBank also implements Chunky retrieve_as_bank!
    ret = layered.retrieve_as_bank({1: q_all.unsqueeze(0)})
    assert 1 in ret and isinstance(ret[1], RetrievedBank)
    assert ret[1].keys_r.shape[:3] == (1, q_all.shape[0], cfg.num_readout_slots)


# ---------------------------------------------------------------------------
# 9. Chunky `retrieve_as_bank` & XLA/Static-Shape `forward_differentiable_batch`
# ---------------------------------------------------------------------------


def test_retrieve_as_bank_and_differentiable_static_batch() -> None:
    torch.manual_seed(1111)
    cfg = _make_small_config(
        key_dim=32,
        value_dim=48,
        shared_payload_dim=96,  # exercises orthogonal val_down / val_up projection!
        num_heads=4,
        num_slot_groups=2,
        deep_table_size=2048,
    )
    keys = F.normalize(torch.randn(64, cfg.key_dim), dim=-1)
    vals = torch.randn(64, cfg.shared_payload_dim)
    bank = LatticeMemoryBank.from_existing_kv(None, keys, vals, config=cfg)

    q1 = keys[:12].view(2, 6, cfg.key_dim)
    q2 = keys[12:24].view(2, 6, cfg.key_dim)
    ret = bank.retrieve_as_bank({1: q1, 2: q2}, top_k=4)
    assert set(ret.keys()) == {1, 2}
    for n_ord, rb in ret.items():
        assert isinstance(rb, RetrievedBank)
        assert rb.ngram_order == n_ord
        assert rb.keys_r.shape == (2, 6, 4, cfg.key_dim)
        assert rb.scores.shape == (2, 6, 4)
        assert rb.shared_payloads.shape == (2, 6, 4, cfg.shared_payload_dim)
        assert rb.valid_mask.shape == (2, 6, 4)
        assert rb.slot_usefulness is not None and rb.slot_usefulness.shape == (2, 6, 4)
        assert not rb.is_empty

    # End-to-end vectorized static-shape batch forward (ONE parallel block-diagonal PCG call
    # across all B * H heads, zero .item()/.nonzero(), differentiable miss-gated scores + OOD 0 -> 0!)
    bsz_d, n_sup_d = 4, 24
    sup_k_raw = torch.zeros(bsz_d, n_sup_d, cfg.key_dim)
    sup_k_raw[:, :, :16] = torch.randn(bsz_d, n_sup_d, 16)
    sup_k = F.normalize(sup_k_raw, dim=-1).detach().requires_grad_(True)
    sup_v = torch.randn(bsz_d, n_sup_d, cfg.shared_payload_dim, requires_grad=True)

    # Mix in-distribution queries (first half) + orthogonal OOD queries (second half).
    ood_q = torch.zeros(bsz_d, 12, cfg.key_dim)
    ood_q[:, :, 16:] = torch.randn(bsz_d, 12, 16)
    ood_q = F.normalize(ood_q, dim=-1)
    # Slightly jitter in-distribution queries so scores sit in the smooth differentiable ramp/interior.
    id_q = F.normalize(sup_k[:, :12].detach() + 0.05 * torch.randn(bsz_d, 12, cfg.key_dim), dim=-1)
    qry_k = torch.cat([id_q, ood_q], dim=1).detach().requires_grad_(True)

    bank.train()
    bank.zero_grad()
    t_fb = time.perf_counter()
    pred, bal_loss, aux = bank.forward_differentiable_batch(
        sup_k, sup_v, qry_k, pcg_steps=10, static_deep_buckets=256
    )
    fb_ms = (time.perf_counter() - t_fb) * 1000.0
    assert pred.shape == (bsz_d, 24, cfg.shared_payload_dim)
    assert aux["slot_values"].shape == (bsz_d, 24, cfg.num_readout_slots, cfg.shared_payload_dim)
    assert aux["slot_prototypes"].shape == (bsz_d, 24, cfg.num_readout_slots, cfg.key_dim)
    assert aux["scores"].shape == (bsz_d, 24, cfg.num_readout_slots)
    assert aux["valid_mask"].shape == (bsz_d, 24, cfg.num_readout_slots)
    assert aux["depth_indices"].shape == (cfg.num_readout_slots,)

    # Verify in-distribution queries hit cleanly and orthogonal OOD queries abstain (0 -> 0)!
    id_scores = aux["scores"][:, :12]
    ood_scores = aux["scores"][:, 12:]
    assert float(id_scores.mean().item()) > 0.25
    assert float(ood_scores.max().item()) < 0.05
    assert float(pred[:, 12:].norm(dim=-1).mean().item()) < 0.05 * float(
        pred[:, :12].norm(dim=-1).mean().item()
    )

    # Direct RetrievedBank construction from aux + end-to-end backward through pred AND scores!
    rb_diff = RetrievedBank(
        keys_r=aux["slot_prototypes"],
        scores=aux["scores"],
        shared_payloads=aux["slot_values"],
        valid_mask=aux["valid_mask"],
        ngram_order=1,
    )
    assert not rb_diff.is_empty
    loss = F.mse_loss(pred[:, :12], sup_v[:, :12]) + 0.1 * bal_loss - 0.05 * id_scores.mean()
    loss.backward()

    assert bank.router.mu_proj.weight.grad is not None
    assert bank.router.log_sigma_proj.weight.grad is not None
    assert sup_k.grad is not None and torch.isfinite(sup_k.grad).all()
    assert sup_v.grad is not None and torch.isfinite(sup_v.grad).all()
    assert qry_k.grad is not None and torch.isfinite(qry_k.grad).all()
    assert float(qry_k.grad[:, :12].abs().sum().item()) > 0.0
    assert float(bank.router.mu_proj.weight.grad.abs().sum().item()) > 0.0
    print(f"[vectorized forward_differentiable_batch B=4 H=4] {fb_ms:.1f}ms")


# ---------------------------------------------------------------------------
# 10. Production-Scale 10,000-KV Benchmark & 1,000 OOD Query Abstention Stress Test
# ---------------------------------------------------------------------------


def test_scale_10k_kv_fidelity_and_1000_ood_abstention() -> None:
    torch.manual_seed(202612)
    cfg = LatticeConfig(
        key_dim=128,
        value_dim=64,
        shared_payload_dim=64,
        num_heads=8,
        simplex_dim=6,
        dyadic_depths=(1, 2, 4, 8, 16, 32, 64, 128),
        dense_max_depth=4,
        deep_table_size=262144,
        signature_dim=32,
        signature_cos_threshold=0.40,
        num_paths_per_head=2,
        pcg_steps=10,
        pcg_tol=1e-4,
        overflow_capacity=2048,
        num_slot_groups=4,
        storage_dtype="bfloat16",
    )

    # Generate 10,000 keys living on a realistic 64-d semantic manifold inside R^128
    # (250 tight semantic clusters, leaving orthogonal directions for wrong-domain OOD testing).
    n_kv = 10000
    n_clusters = 250
    cluster_keys = torch.zeros(n_clusters, cfg.key_dim)
    cluster_keys[:, :64] = torch.randn(n_clusters, 64)
    cluster_keys = F.normalize(cluster_keys, dim=-1)
    cluster_vals = F.normalize(torch.randn(n_clusters, cfg.shared_payload_dim), dim=-1) * 4.0

    assign = torch.arange(n_kv) % n_clusters
    noise_k = torch.zeros(n_kv, cfg.key_dim)
    noise_k[:, :64] = torch.randn(n_kv, 64) * 0.03
    keys = F.normalize(cluster_keys[assign] + noise_k, dim=-1)
    vals = cluster_vals[assign] + 0.05 * torch.randn(n_kv, cfg.shared_payload_dim)

    t0 = time.perf_counter()
    bank = LatticeMemoryBank.from_existing_kv(
        None, keys, vals, config=cfg, chunk_size=2048, pcg_steps=10, populate_overflow=False
    )
    ingest_sec = time.perf_counter() - t0

    # In-distribution recall fidelity (512 stored keys).
    q_id = keys[:512]
    v_id = vals[:512]
    t1 = time.perf_counter()
    ro_id = bank.read_uncollapsed(q_id)
    query_sec = time.perf_counter() - t1

    cos_id = float(F.cosine_similarity(ro_id.reconstructed, v_id, dim=-1).mean().item())
    assert cos_id >= 0.95, f"Expected >= 0.95 cosine fidelity at 10k KV scale, got {cos_id:.4f}"

    # Cosine-jittered queries (cos(q_jit, k) ~ 0.995).
    jit_noise = torch.zeros_like(q_id)
    jit_noise[:, :64] = torch.randn(512, 64) * 0.012
    q_jit = F.normalize(q_id + jit_noise, dim=-1)
    ro_jit = bank.read_uncollapsed(q_jit)
    cos_jit = float(F.cosine_similarity(ro_jit.reconstructed, v_id, dim=-1).mean().item())
    assert cos_jit >= 0.95, f"Expected >= 0.95 cosine fidelity on jittered queries, got {cos_jit:.4f}"

    # 1,000 random OOD / wrong-domain queries -> near-zero hit rate & norm!
    q_ood = torch.zeros(1000, cfg.key_dim)
    q_ood[:, 64:] = torch.randn(1000, 64)
    q_ood = F.normalize(q_ood, dim=-1)
    ro_ood = bank.read_uncollapsed(q_ood)
    ood_hit_rate = float(ro_ood.valid_mask.any(dim=-1).to(torch.float32).mean().item())
    ood_norm = float(ro_ood.reconstructed.norm(dim=-1).mean().item())
    id_norm = float(ro_id.reconstructed.norm(dim=-1).mean().item())

    assert ood_hit_rate < 0.01, f"Expected < 1% OOD hit rate on 1000 OOD queries, got {ood_hit_rate:.4f}"
    assert ood_norm < 0.01 * id_norm, f"Expected near-zero OOD norm, got {ood_norm:.4f} vs id {id_norm:.4f}"

    # Verify table telemetry is healthy at 10k KV scale.
    telem = bank.table_telemetry()
    assert 0.0 < telem["deep_load_factor"] < 0.95
    assert telem["mean_probe_length"] < 3.0
    print(
        f"[10k-KV benchmark] ingest={ingest_sec:.2f}s query_512={query_sec*1000:.1f}ms "
        f"cos_id={cos_id:.4f} cos_jit={cos_jit:.4f} ood_hit={ood_hit_rate:.4f} "
        f"deep_load={telem['deep_load_factor']:.3f} mean_probe={telem['mean_probe_length']:.2f}"
    )


# ---------------------------------------------------------------------------
# 11. Quantitative Regression & Fix Verification Tests (C1, C2, C3, C4, C8, C10, C11, C12)
# ---------------------------------------------------------------------------


def _rel_l2_err(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(((pred - target).norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-8)).mean().item())


def test_c1_precision_anchored_continual_learning_and_c12_mass_only_decay() -> None:
    """Verify C1 precision-anchored continual learning (100+1 and 10x60=600) and C12 mass-only decay."""
    torch.manual_seed(4201)
    cfg = _make_small_config(
        key_dim=64,
        value_dim=64,
        shared_payload_dim=64,
        num_heads=8,
        simplex_dim=6,
        dyadic_depths=(1, 2, 4, 8, 16, 32, 64, 128),
        deep_table_size=32768,
        signature_dim=32,
        signature_cos_threshold=0.20,
        num_paths_per_head=2,
        pcg_steps=12,
        num_slot_groups=4,
        auto_compact_threshold=0,
    )
    # Part 1: Store 100 facts -> add 1 new fact + compact -> old error < 0.03, new error < 0.05!
    keys_100 = F.normalize(torch.randn(100, cfg.key_dim), dim=-1)
    vals_100 = F.normalize(torch.randn(100, cfg.shared_payload_dim), dim=-1) * 4.0
    bank = LatticeMemoryBank.from_existing_kv(
        None, keys_100, vals_100, config=cfg, pcg_steps=15, populate_overflow=False
    )
    err_before = _rel_l2_err(bank.read_uncollapsed(keys_100).reconstructed, vals_100)

    k_new = F.normalize(torch.randn(1, cfg.key_dim), dim=-1)
    v_new = F.normalize(torch.randn(1, cfg.shared_payload_dim), dim=-1) * 4.0
    bank.write_delta(k_new, v_new, check_overflow=False)
    bank.compact_delta(decay=1.0, pcg_steps=15)

    err_old_after = _rel_l2_err(bank.read_uncollapsed(keys_100).reconstructed, vals_100)
    err_new_after = _rel_l2_err(bank.read_uncollapsed(k_new).reconstructed, v_new)
    print(
        f"[C1 100+1] old_err_before={err_before:.4f} old_err_after={err_old_after:.4f} "
        f"new_err={err_new_after:.4f}"
    )
    assert err_old_after < 0.03, f"Old facts damaged after 100+1 compact: {err_old_after:.4f}"
    assert err_new_after < 0.05, f"New fact recall error too high: {err_new_after:.4f}"

    # Part 2: C12 mass-only decay NEVER shrinks stored values!
    dense_vals_before = bank.main_state.dense_values.clone()
    deep_vals_before = bank.main_state.deep_values.clone()
    mass_before = float(bank.main_state.dense_mass.sum().item())
    bank.compact_delta(decay=0.5)
    mass_after = float(bank.main_state.dense_mass.sum().item())
    assert abs(mass_after / max(mass_before, 1e-8) - 0.5) < 0.02
    # Surviving values must be strictly bit-for-bit unshrunk!
    surv_dense = bank.main_state.dense_mass > cfg.min_mass_threshold
    assert torch.equal(bank.main_state.dense_values[surv_dense], dense_vals_before[surv_dense])
    surv_deep = (bank.main_state.deep_packed_coords != -1) & (
        bank.main_state.deep_mass > cfg.min_mass_threshold
    )
    assert torch.equal(bank.main_state.deep_values[surv_deep], deep_vals_before[surv_deep])
    err_after_decay = _rel_l2_err(bank.read_uncollapsed(keys_100).reconstructed, vals_100)
    assert err_after_decay < 0.03, f"Mass-only decay shrank readout: err={err_after_decay:.4f}"

    # Part 3: Store 600 facts in 10 sequential batches of 60 -> oldest < 0.12, all < 0.08!
    keys_600 = F.normalize(torch.randn(600, cfg.key_dim), dim=-1)
    vals_600 = F.normalize(torch.randn(600, cfg.shared_payload_dim), dim=-1) * 4.0
    router_seq = DistributionalLatticeRouter(cfg)
    router_seq.init_from_keys(keys_600[:60])
    seq_bank = DifferentiableLatticeMemory(cfg, router=router_seq)
    for b in range(10):
        s, e = b * 60, (b + 1) * 60
        seq_bank.write_delta(keys_600[s:e], vals_600[s:e], check_overflow=False)
        seq_bank.compact_delta(decay=1.0, pcg_steps=12)

    pred_600 = seq_bank.read_uncollapsed(keys_600).reconstructed
    err_oldest = _rel_l2_err(pred_600[:60], vals_600[:60])
    err_all = _rel_l2_err(pred_600, vals_600)
    print(f"[C1 10x60=600] oldest_batch_err={err_oldest:.4f} all_600_err={err_all:.4f}")
    assert err_oldest < 0.12, f"Oldest batch forgot too much: {err_oldest:.4f}"
    assert err_all < 0.08, f"All-600 continual error too high: {err_all:.4f}"


def test_c2_oneshot_write_overflow_in_slots_5k_session_and_c8_saturation() -> None:
    """Verify C2(a) one-shot Kalman write, C2(b) overflow in slot_values, C2(c) 5k writes, C8 saturation."""
    torch.manual_seed(4202)
    cfg = _make_small_config(
        key_dim=48,
        value_dim=64,
        shared_payload_dim=64,
        num_heads=4,
        simplex_dim=6,
        dyadic_depths=(1, 2, 4, 8, 16, 32, 64, 128),
        deep_table_size=16384,
        signature_dim=24,
        signature_cos_threshold=0.20,
        num_slot_groups=2,
        overflow_threshold=0.5,
        overflow_capacity=256,
        auto_compact_threshold=0,
    )

    # C2(a): Single one-shot write_delta reaches > 0.70 amplitude (near 1.0) & low error immediately!
    bank = DifferentiableLatticeMemory(cfg)
    k1 = F.normalize(torch.randn(1, cfg.key_dim), dim=-1)
    v1 = F.normalize(torch.randn(1, cfg.shared_payload_dim), dim=-1) * 4.0
    bank.write_delta(k1, v1, check_overflow=False)
    ro1 = bank.read_uncollapsed(k1)
    amp_ratio = float((ro1.reconstructed.norm() / v1.norm()).item())
    rel_err_1 = _rel_l2_err(ro1.reconstructed, v1)
    fine_mask = ro1.depth_indices == ro1.depth_indices.max()
    fine_slot_err = _rel_l2_err(ro1.slot_values[:, fine_mask].mean(dim=1), v1)
    print(f"[C2a one-shot] amp_ratio={amp_ratio:.4f} recon_err={rel_err_1:.4f} fine_slot_err={fine_slot_err:.4f}")
    assert amp_ratio > 0.70, f"One-shot write amplitude too weak: {amp_ratio:.4f}"
    assert rel_err_1 < 0.10, f"One-shot write relative error too high: {rel_err_1:.4f}"
    assert fine_slot_err < 0.10, f"One-shot fine slot error too high: {fine_slot_err:.4f}"

    # C2(b): Overflow hit MUST reach slot_values, slot_prototypes, scores, valid_mask (error < 0.10)!
    k_ovf = F.normalize(torch.randn(1, cfg.key_dim), dim=-1)
    v_ovf = F.normalize(torch.randn(1, cfg.shared_payload_dim), dim=-1) * 5.0
    st_ovf = bank.write_delta(k_ovf, v_ovf, lr=0.05, check_overflow=True)
    assert st_ovf["overflow_added"] == 1.0
    ro_ovf = bank.read_uncollapsed(k_ovf)
    assert ro_ovf.slot_values.shape == (1, cfg.num_readout_slots, cfg.shared_payload_dim)
    ovf_recon_err = _rel_l2_err(ro_ovf.reconstructed, v_ovf)
    top_slot_idx = ro_ovf.scores.argmax(dim=-1)
    top_slot_val = ro_ovf.slot_values[0, top_slot_idx[0]]
    ovf_slot_err = _rel_l2_err(top_slot_val.unsqueeze(0), v_ovf)
    print(f"[C2b overflow-in-slots] recon_err={ovf_recon_err:.4f} top_slot_err={ovf_slot_err:.4f}")
    assert ovf_recon_err < 0.10
    assert ovf_slot_err < 0.10, f"Overflow hit missing from slot_values: err={ovf_slot_err:.4f}"
    assert bool(ro_ovf.valid_mask[0, top_slot_idx[0]].item())

    # C8: Silent saturation monitor scores residuals against ACTUAL stored table (post-eviction)!
    tiny_cfg = _make_small_config(
        key_dim=32,
        value_dim=32,
        shared_payload_dim=32,
        num_heads=2,
        simplex_dim=4,
        dyadic_depths=(1, 2, 4, 8, 16, 32),
        dense_max_depth=4,
        deep_table_size=32,  # Deliberately tiny -> heavy deep evictions!
        signature_dim=16,
        overflow_threshold=0.40,
        overflow_capacity=512,
    )
    k_sat = F.normalize(torch.randn(200, tiny_cfg.key_dim), dim=-1)
    v_sat = F.normalize(torch.randn(200, tiny_cfg.shared_payload_dim), dim=-1) * 4.0
    sat_bank = LatticeMemoryBank.from_existing_kv(
        None, k_sat, v_sat, config=tiny_cfg, pcg_steps=12, populate_overflow=True
    )
    print(
        f"[C8 saturation] evictions={sat_bank.main_state.collision_evictions} "
        f"overflow_detected={sat_bank.main_state.overflow_count}"
    )
    assert sat_bank.main_state.collision_evictions > 0
    assert sat_bank.main_state.overflow_count > 0, "C8 failed: evicted entries not routed to overflow!"
    # Overflow-rescued keys must read back accurately in BOTH reconstructed AND top slot_values!
    ovf_k0 = sat_bank.main_state.overflow_keys[:1]
    ovf_v0 = sat_bank.main_state.overflow_values[:1]
    ro_resc = sat_bank.read_uncollapsed(ovf_k0)
    top_i = ro_resc.scores.argmax(dim=-1)[0]
    assert _rel_l2_err(ro_resc.reconstructed, ovf_v0) < 0.10
    assert _rel_l2_err(ro_resc.slot_values[0, top_i].unsqueeze(0), ovf_v0) < 0.10

    # C2(c): 5,000-write session (past old 4,096 drop cap!) with auto_compact_threshold=512 -> top-1 > 0.90!
    sess_cfg = _make_small_config(
        key_dim=64,
        value_dim=64,
        shared_payload_dim=64,
        num_heads=4,
        simplex_dim=6,
        dyadic_depths=(1, 2, 4, 8, 16, 32, 64, 128),
        deep_table_size=65536,
        delta_table_size=4096,
        signature_dim=24,
        signature_cos_threshold=0.20,
        num_paths_per_head=1,
        pcg_steps=8,
        overflow_capacity=512,
        auto_compact_threshold=512,
    )
    n_writes = 5000
    keys_5k = F.normalize(torch.randn(n_writes, sess_cfg.key_dim), dim=-1)
    vals_5k = F.normalize(torch.randn(n_writes, sess_cfg.shared_payload_dim), dim=-1) * 4.0
    r_5k = DistributionalLatticeRouter(sess_cfg)
    r_5k.init_from_keys(keys_5k[:512])
    sess_bank = DifferentiableLatticeMemory(sess_cfg, router=r_5k)
    for s in range(0, n_writes, 250):
        sess_bank.write_delta(keys_5k[s : s + 250], vals_5k[s : s + 250], check_overflow=True)

    assert sess_bank._kv_log_count == n_writes
    # Check top-1 retrieval accuracy on the LATE writes (indices 4500..4999, well past 4,096!)
    late_k = keys_5k[4500:]
    late_v = vals_5k[4500:]
    pred_late = sess_bank.read_uncollapsed(late_k).reconstructed
    sims = F.normalize(pred_late, dim=-1) @ F.normalize(late_v, dim=-1).T
    top1_late = float((sims.argmax(dim=-1) == torch.arange(500)).to(torch.float32).mean().item())
    print(f"[C2c 5k writes] kv_log={sess_bank._kv_log_count} late_top1={top1_late:.4f}")
    assert top1_late > 0.90, f"5,000-write late recall top-1 too low: {top1_late:.4f}"


def test_c3_anchored_replay_promotion_and_c4_layered_residual_writes() -> None:
    """Verify C3 anchored replay promotion (1000 global + 50 session) and C4 layered overwrite/restatement."""
    torch.manual_seed(4203)
    cfg = _make_small_config(
        key_dim=64,
        value_dim=64,
        shared_payload_dim=64,
        num_heads=8,
        simplex_dim=6,
        dyadic_depths=(1, 2, 4, 8, 16, 32, 64, 128),
        deep_table_size=65536,
        signature_dim=32,
        signature_cos_threshold=0.20,
        num_paths_per_head=2,
        pcg_steps=12,
        num_slot_groups=4,
        auto_compact_threshold=0,
    )

    # C3: 1,000 global + 50 session promoted via promote_delta_into / merge_lattice_banks!
    k_glob = F.normalize(torch.randn(1000, cfg.key_dim), dim=-1)
    v_glob = F.normalize(torch.randn(1000, cfg.shared_payload_dim), dim=-1) * 4.0
    k_sess = F.normalize(torch.randn(50, cfg.key_dim), dim=-1)
    v_sess = F.normalize(torch.randn(50, cfg.shared_payload_dim), dim=-1) * 4.0

    router = DistributionalLatticeRouter(cfg)
    router.init_from_keys(k_glob)
    global_bank = LatticeMemoryBank.from_existing_kv(
        router, k_glob, v_glob, config=cfg, pcg_steps=12, populate_overflow=False
    )
    session_delta = DifferentiableLatticeMemory(cfg, router=router)
    session_delta.write_delta(k_sess, v_sess, check_overflow=False)

    promoted = promote_delta_into(global_bank, session_delta, pcg_steps=15)
    assert isinstance(promoted, DifferentiableLatticeMemory)
    err_sess_promo = _rel_l2_err(promoted.read_uncollapsed(k_sess).reconstructed, v_sess)
    err_glob_promo = _rel_l2_err(promoted.read_uncollapsed(k_glob[:200]).reconstructed, v_glob[:200])
    merged_rep, diag_rep = merge_lattice_banks(
        global_bank, session_delta, pcg_steps=15, return_diagnostics=True
    )
    assert diag_rep["method"] == "anchored_replay"
    err_sess_merge = _rel_l2_err(merged_rep.read_uncollapsed(k_sess).reconstructed, v_sess)
    print(
        f"[C3 1000+50 promotion] sess_err={err_sess_promo:.4f} glob_err={err_glob_promo:.4f} "
        f"merge_sess_err={err_sess_merge:.4f}"
    )
    assert err_sess_promo < 0.08, f"Promoted session error too high: {err_sess_promo:.4f}"
    assert err_sess_merge < 0.08
    assert err_glob_promo < 0.05, f"Global facts damaged by promotion: {err_glob_promo:.4f}"

    # C4: Residual-fitted LayeredLatticeBank & MultiOrderLatticeBank overwrite + restatement!
    k_base = F.normalize(torch.randn(80, cfg.key_dim), dim=-1)
    v_base = F.normalize(torch.randn(80, cfg.shared_payload_dim), dim=-1) * 4.0
    base_bank = LatticeMemoryBank.from_existing_kv(
        router, k_base, v_base, config=cfg, pcg_steps=15, populate_overflow=False
    )
    delta_layer = DifferentiableLatticeMemory(cfg, router=router)
    layered = LayeredLatticeBank([base_bank, delta_layer])

    # Overwrite fact 0 with orthogonal v_new -> reading base + delta returns v_new!
    v_old = v_base[0:1]
    v_orth = torch.randn_like(v_old)
    v_orth = v_orth - (v_orth @ v_old.T) / (v_old @ v_old.T) * v_old
    v_new = F.normalize(v_orth, dim=-1) * 4.0

    layered.write_delta(k_base[0:1], v_new, check_overflow=False)
    out_overwrite = layered.read_uncollapsed(k_base[0:1]).reconstructed
    cos_to_new = float(F.cosine_similarity(out_overwrite, v_new, dim=-1).item())
    cos_to_old = float(F.cosine_similarity(out_overwrite, v_old, dim=-1).item())
    # Other facts in base remain untouched!
    err_others = _rel_l2_err(layered.read_uncollapsed(k_base[2:]).reconstructed, v_base[2:])

    # Restate fact 1 with the SAME value v_base[1:2] -> magnitude stays 0.95..1.05x (NOT 1.97x)!
    mag_before = float(layered.read_uncollapsed(k_base[1:2]).reconstructed.norm().item())
    layered.write_delta(k_base[1:2], v_base[1:2], check_overflow=False)
    out_restate = layered.read_uncollapsed(k_base[1:2]).reconstructed
    mag_ratio = float(out_restate.norm().item()) / max(mag_before, 1e-8)

    # Also verify after compact_delta on layered!
    layered.compact_delta(decay=1.0, pcg_steps=15)
    out_ow_comp = layered.read_uncollapsed(k_base[0:1]).reconstructed
    cos_new_comp = float(F.cosine_similarity(out_ow_comp, v_new, dim=-1).item())
    cos_old_comp = float(F.cosine_similarity(out_ow_comp, v_old, dim=-1).item())
    mag_restate_comp = float(layered.read_uncollapsed(k_base[1:2]).reconstructed.norm().item()) / max(
        mag_before, 1e-8
    )
    print(
        f"[C4 layered] cos_new={cos_to_new:.4f} cos_old={cos_to_old:.4f} restate_mag={mag_ratio:.4f} "
        f"others_err={err_others:.4f} | post-compact cos_new={cos_new_comp:.4f} cos_old={cos_old_comp:.4f} "
        f"restate_mag={mag_restate_comp:.4f}"
    )
    assert cos_to_new > 0.95, f"Expected cos_to_new > 0.95, got {cos_to_new:.4f}"
    assert abs(cos_to_old) < 0.15, f"Expected |cos_to_old| < 0.15, got {cos_to_old:.4f}"
    assert 0.95 <= mag_ratio <= 1.05, f"Restatement magnitude drifted: {mag_ratio:.4f}x"
    assert err_others < 0.04
    assert cos_new_comp > 0.95 and abs(cos_old_comp) < 0.15
    assert 0.95 <= mag_restate_comp <= 1.05

    # Verify MultiOrderLatticeBank.write_delta(..., base_bank=...) works identically!
    mo_base = MultiOrderLatticeBank({1: base_bank})
    mo_delta = MultiOrderLatticeBank({1: DifferentiableLatticeMemory(cfg, router=router)})
    mo_delta.write_delta({1: k_base[0:1]}, v_new, base_bank=mo_base, check_overflow=False)
    mo_layered = mo_delta.layer_over(mo_base)
    rb_mo = mo_layered.retrieve_as_bank({1: k_base[0:1].unsqueeze(0)}, top_k=4)[1]
    assert F.cosine_similarity(rb_mo.shared_payloads[0, 0, 0], v_new[0], dim=0).item() > 0.95


def test_c10_cumulative_matryoshka_slots_c11_weights_only_and_c12_anticollapse(tmp_path: Path) -> None:
    """Verify C10 complete cumulative slots (<0.04 err), C11 weights_only=True, C12 anti-collapse & num_records."""
    torch.manual_seed(4204)
    cfg = _make_small_config(
        key_dim=64,
        value_dim=64,
        shared_payload_dim=64,
        num_heads=8,
        simplex_dim=6,
        dyadic_depths=(1, 2, 4, 8, 16, 32, 64, 128),
        deep_table_size=16384,
        signature_dim=32,
        signature_cos_threshold=0.20,
        num_paths_per_head=2,
        pcg_steps=15,
        num_slot_groups=4,
    )
    keys = F.normalize(torch.randn(100, cfg.key_dim), dim=-1)
    vals = F.normalize(torch.randn(100, cfg.shared_payload_dim), dim=-1) * 4.0
    bank = LatticeMemoryBank.from_existing_kv(
        None, keys, vals, config=cfg, pcg_steps=15, populate_overflow=False
    )

    # C10: 12 complete cumulative slots (3 tiers x 4 groups); every fine slot < 0.04 error on its own!
    ro = bank.read_uncollapsed(keys[:32])
    assert ro.slot_values.shape == (32, 12, cfg.shared_payload_dim)
    fine_mask = ro.depth_indices == 128
    coarse_mask = ro.depth_indices == 4
    assert int(fine_mask.sum().item()) == 4
    assert int(coarse_mask.sum().item()) == 4

    # Fine tier scores MUST strictly outrank coarse tier scores so top-6 selects all 4 fine slots!
    assert float(ro.scores[:, fine_mask].mean().item()) > float(ro.scores[:, coarse_mask].mean().item())
    single_slot_errs = [
        _rel_l2_err(ro.slot_values[:, idx], vals[:32])
        for idx in fine_mask.nonzero(as_tuple=False).squeeze(-1).tolist()
    ]
    max_single_err = max(single_slot_errs)

    # Simulate Chunky top-6 softmax reader on retrieve_as_bank(top_k=6)!
    rb = bank.retrieve_as_bank({1: keys[:32].unsqueeze(0)}, top_k=6)[1]
    attn = F.softmax(rb.scores[0] * 10.0, dim=-1).unsqueeze(-1)
    softmax_read = (attn * rb.shared_payloads[0]).sum(dim=1)
    softmax_err = _rel_l2_err(softmax_read, vals[:32])
    print(f"[C10 cumulative slots] max_fine_single_slot_err={max_single_err:.4f} top6_softmax_err={softmax_err:.4f}")
    assert max_single_err < 0.04, f"Fine single-slot error too high: {max_single_err:.4f}"
    assert softmax_err < 0.05, f"Top-6 softmax reader error too high: {softmax_err:.4f}"

    # Verify _finalize_batch_readout matches slot count & cumulative behavior identically!
    pred_b, _, aux_b = bank.forward_differentiable_batch(
        keys[:32], vals[:32], keys[:32], pcg_steps=15, static_deep_buckets=512, stochastic=False
    )
    assert aux_b["slot_values"].shape == (32, 12, cfg.shared_payload_dim)
    assert torch.equal(aux_b["depth_indices"], ro.depth_indices)
    batch_fine_err = _rel_l2_err(aux_b["slot_values"][:, fine_mask].mean(dim=1), vals[:32])
    assert batch_fine_err < 0.04, f"Differentiable batch fine slot error too high: {batch_fine_err:.4f}"

    # C11: Strict weights_only=True serialization round-trip for single and multi-order!
    p_single = tmp_path / "single_safe.pt"
    bank.save(p_single)
    raw_s = torch.load(p_single, map_location="cpu", weights_only=True)
    assert isinstance(raw_s, dict)
    loaded_s = DifferentiableLatticeMemory.load(p_single)
    assert isinstance(loaded_s, DifferentiableLatticeMemory)
    assert torch.allclose(
        bank.read_uncollapsed(keys[:8]).reconstructed,
        loaded_s.read_uncollapsed(keys[:8]).reconstructed,
        atol=1e-5,
    )

    mo_bank = MultiOrderLatticeBank({1: bank, 2: bank.clone_lattice(share_router=True)})
    p_multi = tmp_path / "multi_safe.pt"
    mo_bank.save(p_multi)
    raw_m = torch.load(p_multi, map_location="cpu", weights_only=True)
    assert isinstance(raw_m, dict) and raw_m["kind"] == "multi_order_lattice"
    loaded_m = MultiOrderLatticeBank.load(p_multi)
    assert isinstance(loaded_m, MultiOrderLatticeBank)
    loaded_m_mmap = MultiOrderLatticeBank.load(p_multi, mmap=True)
    assert torch.allclose(
        mo_bank.retrieve_as_bank({1: keys[:8].unsqueeze(0)})[1].shared_payloads,
        loaded_m.retrieve_as_bank({1: keys[:8].unsqueeze(0)})[1].shared_payloads,
        atol=1e-5,
    )
    assert torch.allclose(
        mo_bank.retrieve_as_bank({1: keys[:8].unsqueeze(0)})[1].shared_payloads,
        loaded_m_mmap.retrieve_as_bank({1: keys[:8].unsqueeze(0)})[1].shared_payloads,
        atol=1e-5,
    )

    # C12: Anti-collapse router balance penalty > 0.10 on uniform [1/k, ..., 1/k] collapse!
    collapsed_paths = torch.full(
        (32, cfg.num_heads, cfg.num_paths_per_head, cfg.simplex_dim),
        1.0 / float(cfg.simplex_dim),
        dtype=torch.float32,
    )
    collapse_loss = float(bank.router.load_balance_loss(collapsed_paths).item())
    # Also verify via solve_differentiable_batch with zeroed router weights (collapsed to uniform)!
    collapsed_bank = DifferentiableLatticeMemory(cfg)
    with torch.no_grad():
        collapsed_bank.router.mu_proj.weight.zero_()
        collapsed_bank.router.mu_proj.bias.zero_()
        collapsed_bank.router.log_sigma_proj.weight.zero_()
        collapsed_bank.router.log_sigma_proj.bias.fill_(-4.0)
    solved_col = collapsed_bank.solve_differentiable_batch(
        keys[:16].unsqueeze(0),
        vals[:16].unsqueeze(0),
        support_omegas=torch.ones(1, 16),
        pcg_steps=4,
        static_deep_buckets=64,
        stochastic=False,
    )
    batch_collapse_loss = float(solved_col.balance_loss.item())
    print(f"[C12 anti-collapse] direct={collapse_loss:.4f} batch_solve={batch_collapse_loss:.4f}")
    assert collapse_loss > 0.10, f"Collapsed uniform router got tiny loss: {collapse_loss:.4f}"
    assert batch_collapse_loss > 0.10, f"Batch collapsed router got tiny loss: {batch_collapse_loss:.4f}"

    # C12: num_records property on all lattice bank / wrapper classes!
    layered_b = LayeredLatticeBank([bank])
    for obj in (bank, layered_b, mo_bank):
        assert isinstance(obj.num_records, int) and obj.num_records > 0


# ---------------------------------------------------------------------------
# 11. Re-Review Regression Tests (Items 1, 2, 5, 6, 8 & Atomic Saves)
# ---------------------------------------------------------------------------


def test_r1_correct_cached_fact_batched_session_and_promote() -> None:
    """Item 1: Batched writes fit in table, and cached facts are cleanly corrected in session, compaction, and promotion."""
    torch.manual_seed(5101)
    cfg = _make_small_config(
        key_dim=64,
        value_dim=64,
        shared_payload_dim=64,
        num_heads=8,
        simplex_dim=4,
        dyadic_depths=(1, 2, 4, 8, 16, 32, 64, 128),
        deep_table_size=16384,
        signature_dim=32,
        num_paths_per_head=2,
        pcg_steps=10,
        overflow_capacity=4096,
    )
    base_k = F.normalize(torch.randn(200, cfg.key_dim), dim=-1)
    base_v = F.normalize(torch.randn(200, cfg.shared_payload_dim), dim=-1)
    router = DistributionalLatticeRouter(cfg)
    router.init_from_keys(base_k)

    # Part A: Batched write_delta (batch=64) fits accurately without dumping into overflow!
    g = DifferentiableLatticeMemory(cfg, router=router)
    g.eval()
    for s in range(0, 200, 64):
        g.write_delta(base_k[s : s + 64], base_v[s : s + 64])
    assert g.delta_state.overflow_count == 0
    g.compact_delta(decay=1.0)
    assert g.main_state.overflow_count == 0

    # Part B: Explicitly force all 20 target facts into `g.main_state.overflow` to test the
    # hardest cached-fact correction path (session view, session compaction, promotion, materialize)!
    k_corr = base_k[:20]
    v_old = base_v[:20]
    v_new = F.normalize(torch.randn(20, cfg.shared_payload_dim), dim=-1)
    g.main_state.upsert_overflow(k_corr, v_old, torch.ones(20))
    assert g.main_state.overflow_count == 20

    sess = DifferentiableLatticeMemory(cfg, router=router)
    sess.sig_proj.copy_(g.sig_proj)
    sess.eval()
    layered = LayeredLatticeBank([g, sess])
    for s in range(0, 20, 4):
        layered.write_delta(k_corr[s : s + 4], v_new[s : s + 4])

    # Read-only global bank `g` must remain completely unmutated!
    assert g.main_state.overflow_count == 20
    g_out = g.read_uncollapsed(k_corr).reconstructed
    assert int((F.cosine_similarity(g_out, v_old, dim=-1) > 0.95).sum().item()) == 20

    # Session view before compaction: 20/20 new, 0/20 old!
    out_sess = layered.read_uncollapsed(k_corr).reconstructed
    assert int((F.cosine_similarity(out_sess, v_new, dim=-1) > 0.90).sum().item()) == 20
    assert int((F.cosine_similarity(out_sess, v_old, dim=-1) > 0.90).sum().item()) == 0

    # Session view after session compaction: 20/20 new, 0/20 old!
    layered.compact_delta(decay=1.0)
    out_comp = layered.read_uncollapsed(k_corr).reconstructed
    assert int((F.cosine_similarity(out_comp, v_new, dim=-1) > 0.90).sum().item()) == 20
    assert int((F.cosine_similarity(out_comp, v_old, dim=-1) > 0.90).sum().item()) == 0

    # Materialized view: 20/20 new, 0/20 old!
    out_mat = layered.materialize().read_uncollapsed(k_corr).reconstructed
    assert int((F.cosine_similarity(out_mat, v_new, dim=-1) > 0.90).sum().item()) == 20
    assert int((F.cosine_similarity(out_mat, v_old, dim=-1) > 0.90).sum().item()) == 0

    # Global after promotion: 20/20 new, 0/20 old, and untouched facts preserved!
    promoted = promote_delta_into(g, sess)
    out_prom = promoted.read_uncollapsed(k_corr).reconstructed
    assert int((F.cosine_similarity(out_prom, v_new, dim=-1) > 0.90).sum().item()) == 20
    assert int((F.cosine_similarity(out_prom, v_old, dim=-1) > 0.90).sum().item()) == 0
    out_keep = promoted.read_uncollapsed(base_k[20:]).reconstructed
    assert float(F.cosine_similarity(out_keep, base_v[20:], dim=-1).mean().item()) > 0.95


def test_r2_unlearn_cached_fact_via_negative_layer() -> None:
    """Item 1: Negative-weight unlearning layer suppresses 100/100 cached package facts while keeping 100/100 kept facts."""
    torch.manual_seed(5102)
    cfg = _make_small_config(
        key_dim=64,
        value_dim=64,
        shared_payload_dim=64,
        num_heads=8,
        simplex_dim=4,
        dyadic_depths=(1, 2, 4, 8, 16, 32, 64, 128),
        deep_table_size=16384,
        signature_dim=32,
        num_paths_per_head=2,
        pcg_steps=10,
        overflow_capacity=4096,
    )
    keep_k = F.normalize(torch.randn(100, cfg.key_dim), dim=-1)
    keep_v = F.normalize(torch.randn(100, cfg.shared_payload_dim), dim=-1)
    pkg_k = F.normalize(torch.randn(100, cfg.key_dim), dim=-1)
    pkg_v = F.normalize(torch.randn(100, cfg.shared_payload_dim), dim=-1)

    router = DistributionalLatticeRouter(cfg)
    router.init_from_keys(torch.cat([keep_k, pkg_k], dim=0))

    g = DifferentiableLatticeMemory(cfg, router=router)
    g.eval()
    g.write_delta(pkg_k, pkg_v)
    g.write_delta(keep_k, keep_v)
    g.compact_delta(decay=1.0)
    # Explicitly populate g's overflow cache with ALL 100 package + 100 kept facts!
    g.main_state.upsert_overflow(pkg_k, pkg_v, torch.ones(100))
    g.main_state.upsert_overflow(keep_k, keep_v, torch.ones(100))
    assert g.main_state.overflow_count == 200

    pkg = DifferentiableLatticeMemory(cfg, router=router)
    pkg.sig_proj.copy_(g.sig_proj)
    pkg.eval()
    pkg.write_delta(pkg_k, pkg_v)
    pkg.compact_delta(decay=1.0)

    def _readable(bank: DifferentiableLatticeMemory | LayeredLatticeBank, k: torch.Tensor, v: torch.Tensor) -> int:
        out = bank.read_uncollapsed(k).reconstructed
        return int(((F.cosine_similarity(out, v, dim=-1) > 0.9) & (out.norm(dim=-1) > 0.5)).sum().item())

    minus = LayeredLatticeBank([g, pkg], layer_weights=[1.0, -1.0])
    assert _readable(minus, pkg_k, pkg_v) == 0
    assert _readable(minus, keep_k, keep_v) == 100

    mat = minus.materialize()
    assert _readable(mat, pkg_k, pkg_v) == 0
    assert _readable(mat, keep_k, keep_v) == 100

    # Also verify direct `subtract_delta` purges cached package facts cleanly!
    g_sub = g.clone_lattice(share_router=True)
    g_sub.subtract_delta(pkg)
    assert _readable(g_sub, pkg_k, pkg_v) == 0
    assert _readable(g_sub, keep_k, keep_v) == 100


def test_r3_merge_chain_with_partial_log_and_completeness_tracking(tmp_path: Path) -> None:
    """Item 2: `_kv_log_complete` prevents partial logs from dropping unlogged facts across merge/promote chains."""
    torch.manual_seed(5103)
    cfg = _make_small_config(
        key_dim=64,
        value_dim=64,
        shared_payload_dim=64,
        num_heads=8,
        simplex_dim=4,
        dyadic_depths=(1, 2, 4, 8, 16, 32, 64, 128),
        deep_table_size=16384,
        signature_dim=32,
        num_paths_per_head=2,
        pcg_steps=10,
        overflow_capacity=4096,
    )
    x_k, x_v = F.normalize(torch.randn(300, cfg.key_dim), dim=-1), F.normalize(torch.randn(300, cfg.shared_payload_dim), dim=-1)
    y_k, y_v = F.normalize(torch.randn(300, cfg.key_dim), dim=-1), F.normalize(torch.randn(300, cfg.shared_payload_dim), dim=-1)
    s_k, s_v = F.normalize(torch.randn(8, cfg.key_dim), dim=-1), F.normalize(torch.randn(8, cfg.shared_payload_dim), dim=-1)
    d_k, d_v = F.normalize(torch.randn(50, cfg.key_dim), dim=-1), F.normalize(torch.randn(50, cfg.shared_payload_dim), dim=-1)

    router = DistributionalLatticeRouter(cfg)
    router.init_from_keys(torch.cat([x_k, y_k, s_k, d_k], dim=0))
    proto = DifferentiableLatticeMemory(cfg, router=router)

    def _bank_with(k: torch.Tensor, v: torch.Tensor) -> DifferentiableLatticeMemory:
        b = DifferentiableLatticeMemory(cfg, router=router)
        b.sig_proj.copy_(proto.sig_proj)
        b.eval()
        b.write_delta(k, v)
        b.compact_delta(decay=1.0)
        return b

    def _cos(bank: DifferentiableLatticeMemory, k: torch.Tensor, v: torch.Tensor) -> float:
        return float(F.cosine_similarity(bank.read_uncollapsed(k).reconstructed, v, dim=-1).mean().item())

    # 1. Chain: 300 + 300 opaque merge -> promote 8-fact session -> merge into third bank!
    x, y = _bank_with(x_k, x_v), _bank_with(y_k, y_v)
    x.clear_kv_log()
    y.clear_kv_log()
    assert not x._kv_log_complete and not y._kv_log_complete
    merged = merge_lattice_banks(x, y)
    assert not merged._kv_log_complete
    assert _cos(merged, x_k, x_v) > 0.95
    assert _cos(merged, y_k, y_v) > 0.95

    merged = promote_delta_into(merged, _bank_with(s_k, s_v))
    assert not merged._kv_log_complete  # MUST remain False because x & y are unlogged!
    assert _cos(merged, s_k, s_v) > 0.95

    out = promote_delta_into(_bank_with(d_k, d_v), merged)
    assert not out._kv_log_complete
    assert _cos(out, x_k, x_v) > 0.95
    assert _cos(out, y_k, y_v) > 0.95
    assert _cos(out, s_k, s_v) > 0.95
    assert _cos(out, d_k, d_v) > 0.95

    # 2. Direct `_solve_state_from_kv` into `main_state` without log, then 10 writes, then merge!
    b_raw = DifferentiableLatticeMemory(cfg, router=router)
    b_raw.sig_proj.copy_(proto.sig_proj)
    b_raw.main_state = b_raw._solve_state_from_kv(x_k, x_v, torch.ones(300), target_state=b_raw.main_state)
    b_raw.eval()
    assert not b_raw._kv_log_complete
    b_raw.write_delta(s_k, s_v)
    b_raw.compact_delta(decay=1.0)
    assert not b_raw._kv_log_complete
    m2 = merge_lattice_banks(_bank_with(d_k, d_v), b_raw)
    assert _cos(m2, x_k, x_v) > 0.95
    assert _cos(m2, s_k, s_v) > 0.95
    assert _cos(m2, d_k, d_v) > 0.95

    # 3. `from_existing_kv` logs ALL entries past old 4,096 cap with `_kv_log_complete == True`!
    k_big = F.normalize(torch.randn(4200, cfg.key_dim), dim=-1)
    v_big = F.normalize(torch.randn(4200, cfg.shared_payload_dim), dim=-1)
    b_big = DifferentiableLatticeMemory.from_existing_kv(
        router, k_big, v_big, config=cfg, pcg_steps=4, populate_overflow=False
    )
    assert b_big._kv_log_complete is True
    assert b_big._kv_log_count == 4200

    # 4. Save/load preserves `_kv_log_complete`, and legacy checkpoints without key default to False!
    p_comp = tmp_path / "complete.pt"
    s_bank = _bank_with(s_k, s_v)
    s_bank.save(p_comp)
    assert DifferentiableLatticeMemory.load(p_comp)._kv_log_complete is True

    p_incomp = tmp_path / "incomplete.pt"
    merged.save(p_incomp)
    assert DifferentiableLatticeMemory.load(p_incomp)._kv_log_complete is False

    # Simulate legacy checkpoint missing `kv_log_complete` key.
    legacy_payload = s_bank._serialize_payload()
    legacy_payload.pop("kv_log_complete", None)
    p_leg = tmp_path / "legacy.pt"
    torch.save(legacy_payload, p_leg)
    assert DifferentiableLatticeMemory.load(p_leg)._kv_log_complete is False


def test_r4_strict_overflow_threshold_zero_false_hits() -> None:
    """Item 5: Strict `0.98–0.995` overflow gate gives exact 0.000 on never-stored neighbors up to cos 0.979."""
    torch.manual_seed(5104)
    cfg = _make_small_config(
        key_dim=64,
        value_dim=64,
        shared_payload_dim=64,
        num_heads=4,
        simplex_dim=4,
        overflow_capacity=256,
    )
    assert cfg.overflow_match_cos == 0.995
    bank = DifferentiableLatticeMemory(cfg)
    bank.eval()

    k_stored = F.normalize(torch.randn(32, cfg.key_dim), dim=-1)
    v_stored = F.normalize(torch.randn(32, cfg.shared_payload_dim), dim=-1)
    bank.main_state.upsert_overflow(k_stored, v_stored, torch.ones(32))

    # Construct orthogonal unit noise to dial exact cosine similarity to `k_stored`.
    noise = torch.randn(32, cfg.key_dim)
    noise = F.normalize(noise - (noise * k_stored).sum(dim=-1, keepdim=True) * k_stored, dim=-1)

    for cos_t in (0.70, 0.80, 0.85, 0.90, 0.95, 0.979):
        q = cos_t * k_stored + math.sqrt(1.0 - cos_t * cos_t) * noise
        _, gate = bank._query_overflow(q)
        assert float(gate.max().item()) == 0.0, f"Expected 0.0 gate at cos={cos_t}, got {gate.max().item()}"

    # Mid-ramp check at cos=0.9875 -> gate ~ 0.5; exact match >= 0.995 -> gate == 1.0!
    q_mid = 0.9875 * k_stored + math.sqrt(1.0 - 0.9875**2) * noise
    _, gate_mid = bank._query_overflow(q_mid)
    assert 0.45 < float(gate_mid.mean().item()) < 0.55

    vals_exact, gate_exact = bank._query_overflow(k_stored)
    assert float(gate_exact.min().item()) == 1.0
    assert float(F.cosine_similarity(vals_exact, v_stored, dim=-1).mean().item()) > 0.999


def test_r5_restated_fact_true_replacement_lattice_and_cache() -> None:
    """Item 6: Fact restated 10x then corrected once replaces cleanly (even with overflow_capacity=0) without hurting untouched facts."""
    torch.manual_seed(5105)
    base_k = F.normalize(torch.randn(200, 64), dim=-1)
    base_v = F.normalize(torch.randn(200, 64), dim=-1)
    tk = F.normalize(torch.randn(1, 64), dim=-1)
    v_old = F.normalize(torch.randn(1, 64), dim=-1)
    v_new = F.normalize(torch.randn(1, 64), dim=-1)

    for ovf_cap in (0, 256):
        cfg = _make_small_config(
            key_dim=64,
            value_dim=64,
            shared_payload_dim=64,
            num_heads=8,
            simplex_dim=4,
            dyadic_depths=(1, 2, 4, 8, 16, 32, 64, 128),
            deep_table_size=16384,
            signature_dim=32,
            num_paths_per_head=2,
            pcg_steps=10,
            overflow_capacity=ovf_cap,
        )
        router = DistributionalLatticeRouter(cfg)
        router.init_from_keys(base_k)
        bank = DifferentiableLatticeMemory(cfg, router=router)
        bank.eval()
        bank.write_delta(base_k, base_v)
        bank.compact_delta(decay=1.0)

        for _ in range(10):
            bank.write_delta(tk, v_old)
            bank.compact_delta(decay=1.0)

        bank.write_delta(tk, v_new)
        out_pre = bank.read_uncollapsed(tk).reconstructed
        assert float(F.cosine_similarity(out_pre, v_new, dim=-1).item()) > 0.90
        assert float(F.cosine_similarity(out_pre, v_old, dim=-1).item()) < 0.25

        bank.compact_delta(decay=1.0)
        out_post = bank.read_uncollapsed(tk).reconstructed
        assert float(F.cosine_similarity(out_post, v_new, dim=-1).item()) > 0.95
        assert float(F.cosine_similarity(out_post, v_old, dim=-1).item()) < 0.25

        # All 200 untouched base facts remain fully preserved!
        out_base = bank.read_uncollapsed(base_k).reconstructed
        assert float(F.cosine_similarity(out_base, base_v, dim=-1).mean().item()) > 0.95


def test_r6_balance_penalty_interior_and_atomic_concurrent_saves(tmp_path: Path) -> None:
    """Item 8 + Atomic Saves: Balance penalty vanishes on interior simplex point `[0.6, 0.2, 0.1, 0.1]`, fires >0.15 on uniform collapse, and concurrent saves never corrupt."""
    from concurrent.futures import ThreadPoolExecutor

    from lattice_memory.compression import (
        from_lattice_memory_state,
        load_compressed_lattice,
        save_compressed_lattice,
    )

    torch.manual_seed(5106)
    cfg = _make_small_config(
        key_dim=32,
        value_dim=32,
        shared_payload_dim=32,
        num_heads=4,
        simplex_dim=4,
        dyadic_depths=(1, 2, 4, 8),
        deep_table_size=256,
        signature_dim=16,
    )
    bank = DifferentiableLatticeMemory(cfg)

    # Interior well-spread simplex point `[0.6, 0.2, 0.1, 0.1]` cyclically balanced across 4 items -> exact 0.0!
    p_base = torch.tensor(
        [
            [0.6, 0.2, 0.1, 0.1],
            [0.1, 0.6, 0.2, 0.1],
            [0.1, 0.1, 0.6, 0.2],
            [0.2, 0.1, 0.1, 0.6],
        ],
        dtype=torch.float32,
    )
    interior_paths = p_base.view(4, 1, 1, 4).expand(4, cfg.num_heads, cfg.num_paths_per_head, 4)
    interior_loss = float(bank.router.load_balance_loss(interior_paths).item())
    interior_no_ac = float(
        bank.router.load_balance_loss(interior_paths, anti_collapse_weight=0.0).item()
    )
    assert interior_loss < 1e-12, f"Expected ~0.0 balance penalty on interior point, got {interior_loss}"
    assert interior_loss == interior_no_ac, (
        f"Anti-collapse term must be exact 0.0 on interior point, got {interior_loss - interior_no_ac}"
    )

    # Uniform collapse `[0.25, 0.25, 0.25, 0.25]` -> strong penalty > 0.15!
    uniform_paths = torch.full(
        (4, cfg.num_heads, cfg.num_paths_per_head, 4), 0.25, dtype=torch.float32
    )
    collapse_loss = float(bank.router.load_balance_loss(uniform_paths).item())
    assert collapse_loss > 0.15, f"Expected > 0.15 penalty on uniform collapse, got {collapse_loss}"

    # Atomic concurrent saves across 8 threads to the exact same path for single, multi-order, and compressed!
    k = F.normalize(torch.randn(16, cfg.key_dim), dim=-1)
    v = F.normalize(torch.randn(16, cfg.shared_payload_dim), dim=-1)
    bank.write_delta(k, v)
    bank.compact_delta(decay=1.0)
    mo_bank = MultiOrderLatticeBank({1: bank, 2: bank.clone_lattice(share_router=True)})
    l_state = from_lattice_memory_state(bank.main_state, cfg)

    p_single = tmp_path / "concurrent_single.pt"
    p_multi = tmp_path / "concurrent_multi.pt"
    p_comp = tmp_path / "concurrent_comp.pt"

    def _worker(tid: int) -> None:
        for _ in range(5):
            bank.save(p_single)
            mo_bank.save(p_multi)
            save_compressed_lattice(l_state, p_comp)

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_worker, i) for i in range(8)]
        for fut in futs:
            fut.result()

    # No leftover temp files and all 3 targets load cleanly with `weights_only=True`!
    leftovers = [p for p in tmp_path.iterdir() if ".tmp." in p.name]
    assert not leftovers, f"Leftover temp files found: {leftovers}"
    assert torch.allclose(
        bank.read_uncollapsed(k).reconstructed,
        DifferentiableLatticeMemory.load(p_single).read_uncollapsed(k).reconstructed,
        atol=1e-5,
    )
    assert MultiOrderLatticeBank.load(p_multi).ngram_orders == (1, 2)
    assert load_compressed_lattice(p_comp) is not None
