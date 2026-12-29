"""Comprehensive tests & quantitative benchmarks for lattice compression and V-Cycle merging."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from lattice_memory.core import (
    DifferentiableLatticeMemory,
    LatticeConfig,
    kuhn_barycentric_triangulate,
)
from lattice_memory.compression import (
    DEFAULT_DYADIC_DEPTHS,
    DEFAULT_VALUE_DIM,
    LatticeHeadTable,
    LatticeLevelTable,
    LatticeState,
    apply_sparse_delta,
    compute_lattice_footprint,
    dequantize_lattice_graded,
    dyadic_parent_barycentric,
    evaluate_lattice,
    export_lattice_tier,
    extract_sparse_delta,
    from_lattice_memory_state,
    kuhn_barycentric_lookup,
    load_compressed_lattice,
    pack_coords,
    prune_lattice_by_energy,
    quantize_lattice_graded,
    save_compressed_lattice,
    solve_lattice_pcg,
    subtract_sparse_delta,
    to_lattice_memory_state,
    truncate_lattice_depth,
    unpack_coords,
)
from lattice_memory.merger import (
    ChainedMergeRolloutTrainer,
    FrozenLatticeRouter,
    VCycleLatticeMerger,
    build_dyadic_union_graph,
    build_episode_from_kv_chunks,
    generate_synthetic_episode,
    merge_mass_weighted,
    merge_naive_average,
)


def _make_multiscale_dataset(
    *,
    n_points: int = 160,
    num_heads: int = 2,
    coord_dim: int = 3,
    value_dim: int = 64,
    sig_dim: int = 16,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.rand((n_points, num_heads, coord_dim), generator=gen) * 0.92 + 0.04
    # Multi-frequency smooth + localized target signal across scales
    z0 = z.mean(dim=1)  # (N, k)
    w_coarse = torch.randn((coord_dim, value_dim), generator=gen) * 1.1
    w_mid = torch.randn((coord_dim, value_dim), generator=gen) * 0.45
    w_fine = torch.randn((coord_dim, value_dim), generator=gen) * 0.25
    v = (
        torch.sin(math.pi * z0) @ w_coarse
        + torch.cos(4.0 * math.pi * z0) @ w_mid
        + torch.sin(10.0 * math.pi * z0) @ w_fine
    )
    sigs = F.normalize(torch.randn((n_points, sig_dim), generator=gen), dim=-1)
    return z, v, sigs


def test_pack_unpack_and_dyadic_parent_barycentric() -> None:
    """Verify exact 8-bit int64 packing (k=1..8) and exact Kuhn barycentric parent-child weights."""
    gen = torch.Generator(device="cpu").manual_seed(7)
    for k in range(1, 9):
        raw = torch.randint(0, 256, (64, k), generator=gen, dtype=torch.int64)
        # Include exact corners 0 and 255
        raw[0] = 0
        raw[1] = 255
        packed = pack_coords(raw)
        assert packed.dtype == torch.int64
        unpacked = unpack_coords(packed, k)
        assert torch.equal(raw, unpacked)

    # Exact Kuhn barycentric affine reproduction including boundary corners & edges
    z = torch.rand((80, 4), generator=gen)
    z[0] = 0.0
    z[1] = 1.0
    z[2] = torch.tensor([0.0, 1.0, 0.5, 0.25])
    for d in (0, 1, 2, 4, 8, 16, 32, 64):
        verts, weights = kuhn_barycentric_lookup(z, d)
        assert torch.all(weights >= -1e-7)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(z.shape[0]), atol=1e-6)
        if d > 0:
            recon = (verts.to(torch.float32) * weights.unsqueeze(-1)).sum(dim=-2)
            assert torch.allclose(recon, z * float(d), atol=1e-5)

    # Exact dyadic parent barycentric weights for cube geometry: sum_p w_p * v_p == (d/2) * (c/d)
    for d_child in (2, 4, 8, 16, 32, 64):
        d_parent = d_child // 2
        coords = torch.randint(0, d_child + 1, (100, 4), generator=gen, dtype=torch.int64)
        coords[0] = 0
        coords[1] = d_child
        c_packed = pack_coords(coords)
        c_idx, p_packed, w = dyadic_parent_barycentric(c_packed, d_child, d_parent, 4, geometry="cube")
        p_unp = unpack_coords(p_packed, 4).to(torch.float32)
        recon = torch.zeros((coords.shape[0], 4), dtype=torch.float32)
        w_sum = torch.zeros(coords.shape[0], dtype=torch.float32)
        recon.index_add_(0, c_idx, p_unp * w.unsqueeze(-1))
        w_sum.index_add_(0, c_idx, w)
        assert torch.allclose(w_sum, torch.ones_like(w_sum), atol=1e-6)
        assert torch.allclose(recon, coords.to(torch.float32) * 0.5, atol=1e-5)

    # Exact dyadic parent barycentric weights for simplex geometry (L_d = {x >= 0 : sum(x) = d})
    p_sim = F.softmax(torch.randn((60, 5), generator=gen), dim=-1)
    verts_16, _ = kuhn_barycentric_triangulate(p_sim, 16)
    flat_v = verts_16.reshape(-1, 5)
    c_packed_s = torch.unique(pack_coords(flat_v), sorted=True)
    c_unp_s = unpack_coords(c_packed_s, 5)
    assert torch.all(c_unp_s.sum(dim=-1) == 16)
    c_idx_s, p_packed_s, w_s = dyadic_parent_barycentric(c_packed_s, 16, 8, 5, geometry="simplex")
    p_unp_s = unpack_coords(p_packed_s, 5)
    assert torch.all(p_unp_s.sum(dim=-1) == 8)
    recon_s = torch.zeros((c_unp_s.shape[0], 5), dtype=torch.float32)
    recon_s.index_add_(0, c_idx_s, p_unp_s.to(torch.float32) * w_s.unsqueeze(-1))
    assert torch.allclose(recon_s, c_unp_s.to(torch.float32) * 0.5, atol=1e-5)


def test_progressive_depth_truncation_tiers() -> None:
    """Verify progressive depth truncation (d<=4, d<=16, d<=64, d<=128) byte reduction & exact prefix parity."""
    depths = DEFAULT_DYADIC_DEPTHS  # (1, 2, 4, 8, 16, 32, 64, 128), no d=0 root
    z, v, sigs = _make_multiscale_dataset(n_points=120, num_heads=2, coord_dim=3, value_dim=32, sig_dim=8)
    full = solve_lattice_pcg(z, v, depths, signatures=sigs, ridge_lambda=5e-3, max_iters=25)

    browser, fp_browser = export_lattice_tier(full, "browser")
    laptop, fp_laptop = export_lattice_tier(full, "laptop")
    server64, fp_server64 = export_lattice_tier(full, "server_64")
    server, fp_server = export_lattice_tier(full, "server")

    assert browser.depths == (1, 2, 4)
    assert laptop.depths == (1, 2, 4, 8, 16)
    assert server64.depths == (1, 2, 4, 8, 16, 32, 64)
    assert server.depths == depths

    # Strict monotonic byte reduction across tiers
    assert fp_browser.total_bytes < fp_laptop.total_bytes < fp_server64.total_bytes < fp_server.total_bytes
    assert fp_browser.mid_bytes == 0 and fp_browser.deep_bytes == 0
    assert fp_laptop.deep_bytes == 0 and fp_laptop.mid_bytes > 0
    assert fp_server.deep_bytes > fp_server64.deep_bytes > 0

    # Exact prefix readout parity
    for sub, d_max in ((browser, 4), (laptop, 16), (server64, 64), (server, 128)):
        y_trunc = evaluate_lattice(sub, z)
        y_pref = evaluate_lattice(full, z, max_depth=d_max)
        assert torch.allclose(y_trunc, y_pref, atol=1e-6), f"Prefix mismatch at d_max={d_max}"

    # Direct truncate_lattice_depth call at custom depth
    d8, fp_d8 = truncate_lattice_depth(full, max_depth=8)
    assert d8.depths == (1, 2, 4, 8)
    assert fp_browser.total_bytes < fp_d8.total_bytes < fp_laptop.total_bytes


def test_energy_pruning_with_parent_absorb_and_pcg() -> None:
    """Prove energy pruning + opaque parent absorb + localized PCG beats naive drop at 10%/25%/50%."""
    depths = (1, 2, 4, 8, 16, 32)
    z, v, sigs = _make_multiscale_dataset(
        n_points=140, num_heads=1, coord_dim=2, value_dim=24, sig_dim=8, seed=101
    )
    # Use a ridge schedule that puts substantial energy into deep levels so pruning matters strongly
    ridge = {1: 0.1, 2: 0.05, 4: 0.02, 8: 5e-3, 16: 2e-3, 32: 1e-3}
    full = solve_lattice_pcg(z, v, depths, signatures=sigs, ridge_lambda=ridge, max_iters=35)
    base_shallow_counts = {
        d: full.heads[0].levels[d].num_nodes for d in depths if d <= full.dense_max_depth
    }

    for density in (0.10, 0.25, 0.50):
        naive_st, _naive_rep = prune_lattice_by_energy(
            full, target_density=density, absorb_to_parent=False
        )
        absorb_st, absorb_rep = prune_lattice_by_energy(
            full, target_density=density, absorb_to_parent=True
        )
        pcg_st, pcg_rep = prune_lattice_by_energy(
            full,
            target_density=density,
            absorb_to_parent=True,
            calibration_z=z,
            calibration_v=v,
            pcg_steps=5,
            ridge_lambda=ridge,
        )

        # Shallow dense nodes remain 100% intact
        for st in (naive_st, absorb_st, pcg_st):
            for d, orig_n in base_shallow_counts.items():
                assert st.heads[0].levels[d].num_nodes == orig_n

        # Target deep density respected accurately
        assert abs(absorb_rep.achieved_deep_density - density) <= 0.03
        assert absorb_rep.absorbed_energy_l2 > 0.0
        assert pcg_rep.used_pcg_refine

        mse_naive = float(F.mse_loss(evaluate_lattice(naive_st, z), v).item())
        mse_absorb = float(F.mse_loss(evaluate_lattice(absorb_st, z), v).item())
        mse_pcg = float(F.mse_loss(evaluate_lattice(pcg_st, z), v).item())
        print(
            f"[prune density={density:.2f}] naive_mse={mse_naive:.5f} "
            f"absorb_mse={mse_absorb:.5f} pcg5_mse={mse_pcg:.5f}"
        )

        assert mse_absorb < mse_naive * 0.90, (
            f"Opaque parent absorb should beat naive drop at density={density}: "
            f"absorb={mse_absorb:.5f} vs naive={mse_naive:.5f}"
        )
        assert mse_pcg <= mse_absorb, (
            f"Localized 5-step PCG should refine absorbed state at density={density}: "
            f"pcg={mse_pcg:.5f} vs absorb={mse_absorb:.5f}"
        )

    # Also test explicit per-depth L2 energy thresholds
    thresh_st, thresh_rep = prune_lattice_by_energy(
        full, depth_thresholds={8: 0.5, 16: 0.5, 32: 0.5}, absorb_to_parent=True
    )
    assert thresh_rep.surviving_deep_nodes < thresh_rep.original_deep_nodes
    assert thresh_st.heads[0].levels[4].num_nodes == base_shallow_counts[4]


def test_depth_graded_quantization_and_serialization(tmp_path: Path) -> None:
    """Verify bf16/int8/packed-int4 quantization, >=3.5x compression ratio, high cosine parity, and disk I/O."""
    depths = DEFAULT_DYADIC_DEPTHS  # (1, 2, 4, 8, 16, 32, 64, 128)
    # Odd value_dim=65 exercises non-even nibble packing and partial group padding!
    z, v, sigs = _make_multiscale_dataset(
        n_points=180, num_heads=2, coord_dim=3, value_dim=65, sig_dim=16, seed=202
    )
    full = solve_lattice_pcg(z, v, depths, signatures=sigs, ridge_lambda=5e-3, max_iters=25)
    fp_raw = compute_lattice_footprint(full)

    qstate = quantize_lattice_graded(
        full,
        shallow_max_depth=4,
        mid_max_depth=16,
        shallow_dtype="bf16",
        int8_group_size=32,
        int4_group_size=32,
    )
    fp_q = compute_lattice_footprint(qstate)

    # Verify exact precision tier assignment & TRUE packed int4 (2 values per uint8 byte)
    for qh in qstate.heads:
        for d, qtbl in qh.levels.items():
            if d <= 4:
                assert qtbl.precision == "bf16"
                assert qtbl.q_values.dtype == torch.bfloat16
                assert qtbl.q_values.shape == (qtbl.num_nodes, 65)
            elif d <= 16:
                assert qtbl.precision == "int8"
                assert qtbl.q_values.dtype == torch.int8
                assert qtbl.q_values.shape == (qtbl.num_nodes, 65)
                assert qtbl.value_scales is not None and qtbl.value_scales.dtype == torch.float16
            else:
                assert qtbl.precision == "int4"
                assert qtbl.q_values.dtype == torch.uint8
                # Real 4-bit packing: ceil(65 / 2) == 33 bytes per node!
                assert qtbl.q_values.shape == (qtbl.num_nodes, 33)
                assert qtbl.value_scales is not None and qtbl.value_scales.dtype == torch.float16
            if qtbl.num_nodes > 0:
                assert qtbl.q_signatures is not None and qtbl.q_signatures.dtype == torch.int8

    # Compression ratio >= 3.5x both logically and on-disk!
    assert fp_q.compression_ratio >= 3.5, f"Expected >= 3.5x ratio, got {fp_q.compression_ratio:.2f}x"
    assert fp_q.total_bytes * 3.5 <= fp_raw.total_bytes

    # Safe save & load round-trip (weights_only=True)
    out_file = tmp_path / "compressed_lattice.pt"
    saved_fp = save_compressed_lattice(qstate, out_file)
    assert saved_fp.total_bytes == fp_q.total_bytes
    disk_bytes = out_file.stat().st_size
    disk_ratio = float(fp_raw.total_bytes) / float(disk_bytes)
    assert disk_ratio >= 3.5, f"Expected >= 3.5x on-disk compression, got {disk_ratio:.2f}x"

    reloaded = load_compressed_lattice(out_file, dequantize=True)
    assert isinstance(reloaded, LatticeState)
    deq = dequantize_lattice_graded(qstate)

    # Exact readout parity between in-memory dequant and disk-reloaded dequant
    y_full = evaluate_lattice(full, z)
    y_deq = evaluate_lattice(deq, z)
    y_reload = evaluate_lattice(reloaded, z)
    assert torch.allclose(y_deq, y_reload, atol=1e-6)

    cos_parity = float(F.cosine_similarity(y_full, y_deq, dim=-1).mean().item())
    rel_l2 = float(
        (torch.linalg.vector_norm(y_full - y_deq) / torch.linalg.vector_norm(y_full).clamp_min(1e-8)).item()
    )
    print(
        f"[quant graded] logical_ratio={fp_q.compression_ratio:.2f}x "
        f"disk_ratio={disk_ratio:.2f}x cos={cos_parity:.5f} rel_l2={rel_l2:.5f} "
        f"(raw={fp_raw.total_bytes}B q={fp_q.total_bytes}B disk={disk_bytes}B)"
    )
    assert cos_parity >= 0.99, f"Expected >= 0.99 readout cosine parity, got {cos_parity:.5f}"
    assert rel_l2 <= 0.12, f"Expected <= 0.12 relative L2 error, got {rel_l2:.5f}"

    # Verify depth-graded value error is tightest on shallow bf16 and bounded on int8/int4
    shallow_err = (full.heads[0].levels[4].values - deq.heads[0].levels[4].values).abs().max().item()
    mid_err = (full.heads[0].levels[8].values - deq.heads[0].levels[8].values).abs().max().item()
    assert shallow_err < 0.05
    assert mid_err < 0.10


def test_sparse_delta_and_exact_linear_unlearning() -> None:
    """Verify sparse delta extraction, application, and exact linear unlearning (support + readout)."""
    depths = (0, 1, 2, 4, 8, 16)
    gen = torch.Generator(device="cpu").manual_seed(303)
    # Parent occupies lower corner [0.05, 0.45]^2; localized package touches upper corner [0.65, 0.92]^2
    z_base = 0.05 + 0.38 * torch.rand((60, 1, 2), generator=gen)
    v_base = torch.randn((60, 16), generator=gen)
    s_base = F.normalize(torch.randn((60, 8), generator=gen), dim=-1)

    z_pkg = 0.68 + 0.22 * torch.rand((15, 1, 2), generator=gen)
    v_pkg = torch.randn((15, 16), generator=gen) + 2.0
    s_pkg = F.normalize(torch.randn((15, 8), generator=gen), dim=-1)

    m_parent = solve_lattice_pcg(
        z_base, v_base, depths, signatures=s_base, ridge_lambda=5e-3, router_fingerprint="fp-v1"
    )
    m_pkg = solve_lattice_pcg(
        z_pkg, v_pkg, depths, signatures=s_pkg, ridge_lambda=5e-3, router_fingerprint="fp-v1"
    )
    # Localized package overlay onto base KB: only shallow shared + pkg deep coordinates change!
    m_child = merge_mass_weighted(m_parent, m_pkg)

    delta_exact = extract_sparse_delta(m_child, m_parent, eps=1e-6, quantize_mode="none")
    assert delta_exact.total_touched > 0
    assert delta_exact.total_touched < m_child.total_nodes * 0.55, (
        f"Expected sparse package delta (<55% nodes), got {delta_exact.total_touched}/{m_child.total_nodes}"
    )

    # Apply delta to M_parent -> recovers M_child exactly
    reconstructed_child = apply_sparse_delta(m_parent, delta_exact)
    z_all = torch.cat([z_base, z_pkg], dim=0)
    assert torch.allclose(
        evaluate_lattice(reconstructed_child, z_all),
        evaluate_lattice(m_child, z_all),
        atol=1e-5,
    )

    # Exact linear unlearning: subtract delta from M_child -> recovers M_parent & prunes pkg nodes
    unlearned_parent = subtract_sparse_delta(m_child, delta_exact)
    assert torch.allclose(
        evaluate_lattice(unlearned_parent, z_all),
        evaluate_lattice(m_parent, z_all),
        atol=1e-5,
    )
    # Exact support restoration at deep levels where package added brand-new coordinates
    for d in depths:
        assert torch.equal(
            unlearned_parent.heads[0].levels[d].coords,
            m_parent.heads[0].levels[d].coords,
        )
        assert torch.allclose(
            unlearned_parent.heads[0].levels[d].mass,
            m_parent.heads[0].levels[d].mass,
            atol=1e-5,
        )
        assert torch.allclose(
            unlearned_parent.heads[0].levels[d].signatures,  # type: ignore[arg-type]
            m_parent.heads[0].levels[d].signatures,  # type: ignore[arg-type]
            atol=1e-4,
        )

    # Quantized sparse delta is compact and accurate
    delta_q = extract_sparse_delta(m_child, m_parent, eps=1e-5, quantize_mode="graded")
    assert delta_q.total_bytes() < delta_exact.total_bytes()
    q_child = apply_sparse_delta(m_parent, delta_q)
    cos_q = float(
        F.cosine_similarity(
            evaluate_lattice(q_child, z_all), evaluate_lattice(m_child, z_all), dim=-1
        )
        .mean()
        .item()
    )
    assert cos_q >= 0.99


def test_mass_weighted_merger_disjoint_and_conflict() -> None:
    """Verify closed-form mass-weighted merge is 100% lossless on disjoint subtrees & detects conflicts."""
    # Construct two completely disjoint subtrees at depth 8
    c_a = pack_coords(torch.tensor([[0, 0], [0, 1], [1, 0]], dtype=torch.int64))
    c_b = pack_coords(torch.tensor([[6, 6], [6, 7], [7, 7]], dtype=torch.int64))
    val_a = torch.tensor([[1.0, -2.0], [3.0, 0.5], [-1.0, 4.0]])
    val_b = torch.tensor([[5.0, 1.0], [-2.0, 2.0], [0.5, -3.0]])
    mass_a = torch.tensor([2.0, 1.5, 4.0])
    mass_b = torch.tensor([3.0, 2.5, 1.0])
    sig_a = F.normalize(torch.randn(3, 4), dim=-1)
    sig_b = F.normalize(torch.randn(3, 4), dim=-1)

    st_a = LatticeState(
        heads=[
            LatticeHeadTable(
                0,
                2,
                2,
                levels={8: LatticeLevelTable(8, c_a, val_a, mass_a, sig_a, torch.zeros(3))},
                sig_dim=4,
            )
        ],
        coord_dim=2,
        value_dim=2,
        depths=(8,),
        sig_dim=4,
    )
    st_b = LatticeState(
        heads=[
            LatticeHeadTable(
                0,
                2,
                2,
                levels={8: LatticeLevelTable(8, c_b, val_b, mass_b, sig_b, torch.zeros(3))},
                sig_dim=4,
            )
        ],
        coord_dim=2,
        value_dim=2,
        depths=(8,),
        sig_dim=4,
    )

    # Even with non-zero alpha_d, disjoint subtrees MUST be 100% lossless!
    merged = merge_mass_weighted(st_a, st_b, depth_damping=0.5)
    tbl = merged.heads[0].levels[8]
    assert tbl.num_nodes == 6
    assert torch.all(tbl.conflict == 0.0)
    ord_a = torch.argsort(c_a)
    ord_b = torch.argsort(c_b)
    assert torch.equal(tbl.coords[:3], c_a[ord_a])
    assert torch.equal(tbl.coords[3:], c_b[ord_b])
    assert torch.equal(tbl.values[:3], val_a[ord_a])
    assert torch.equal(tbl.values[3:], val_b[ord_b])
    assert torch.equal(tbl.mass[:3], mass_a[ord_a])
    assert torch.equal(tbl.mass[3:], mass_b[ord_b])
    assert tbl.signatures is not None
    assert torch.equal(tbl.signatures[:3], sig_a[ord_a])
    assert torch.equal(tbl.signatures[3:], sig_b[ord_b])

    # Overlapping conflict test + associativity (Welford/Chan exact parallel variance!)
    c_ov = pack_coords(torch.tensor([[2, 2], [2, 3]], dtype=torch.int64))
    va = torch.tensor([[2.0, 0.0], [1.0, 1.0]])
    vb = torch.tensor([[-2.0, 0.0], [1.0, 1.0]])  # node 0 conflicts strongly; node 1 agrees!
    vc = torch.tensor([[4.0, 2.0], [1.0, 1.0]])
    ma = torch.tensor([3.0, 2.0])
    mb = torch.tensor([1.0, 5.0])
    mc = torch.tensor([2.0, 1.0])

    def _mk(v: torch.Tensor, m: torch.Tensor) -> LatticeState:
        return LatticeState(
            heads=[LatticeHeadTable(0, 2, 2, levels={4: LatticeLevelTable(4, c_ov, v, m, None, torch.zeros(2))})],
            coord_dim=2,
            value_dim=2,
            depths=(4,),
        )

    sa, sb, sc = _mk(va, ma), _mk(vb, mb), _mk(vc, mc)
    m_ab = merge_mass_weighted(sa, sb)
    m_ba = merge_mass_weighted(sb, sa)
    assert torch.allclose(m_ab.heads[0].levels[4].values, m_ba.heads[0].levels[4].values, atol=1e-6)
    # Node 0 has exact conflict energy (3*1)/(3+1) * ||[2,0]-[-2,0]||^2 = 0.75 * 16 = 12.0
    assert m_ab.heads[0].levels[4].conflict is not None
    assert abs(float(m_ab.heads[0].levels[4].conflict[0].item()) - 12.0) < 1e-4
    # Node 1 agrees identically -> exact 0 conflict energy
    assert abs(float(m_ab.heads[0].levels[4].conflict[1].item())) < 1e-6

    # Naive average ignores mass (0.5*(2 + -2) = 0.0 vs mass-weighted (6 - 2)/4 = 1.0)
    m_na = merge_naive_average(sa, sb)
    assert abs(float(m_na.heads[0].levels[4].values[0, 0].item()) - 0.0) < 1e-6
    assert abs(float(m_ab.heads[0].levels[4].values[0, 0].item()) - 1.0) < 1e-6

    # Associativity: merge(merge(A, B), C) == merge(A, merge(B, C)) for values, mass, AND conflict!
    m_ab_c = merge_mass_weighted(m_ab, sc)
    m_a_bc = merge_mass_weighted(sa, merge_mass_weighted(sb, sc))
    assert torch.allclose(m_ab_c.heads[0].levels[4].values, m_a_bc.heads[0].levels[4].values, atol=1e-5)
    assert torch.allclose(m_ab_c.heads[0].levels[4].mass, m_a_bc.heads[0].levels[4].mass, atol=1e-5)
    assert torch.allclose(
        m_ab_c.heads[0].levels[4].conflict,  # type: ignore[arg-type]
        m_a_bc.heads[0].levels[4].conflict,  # type: ignore[arg-type]
        atol=1e-4,
    )


def test_vcycle_merger_invariants_and_5step_chained_rollout() -> None:
    """Verify VCycleLatticeMerger zero-init identity, residual conservation, overlap guard, and 5-step training (d=1..16, no d=0)."""
    torch.manual_seed(1234)
    depths = (1, 2, 4, 8, 16)
    value_dim = 12

    merger = VCycleLatticeMerger(value_dim=value_dim, hidden_dim=48, depth_emb_dim=12)

    # Generate 5-step chained rollout episodes (6 shards each)
    train_eps = [
        generate_synthetic_episode(
            num_merge_steps=5,
            num_heads=1,
            coord_dim=2,
            value_dim=value_dim,
            sig_dim=6,
            depths=depths,
            points_per_shard=16,
            cluster_std=0.06,
            ridge_lambda=5e-3,
            pcg_iters=25,
            seed=1000 + i,
        )
        for i in range(10)
    ]
    eval_eps = [
        generate_synthetic_episode(
            num_merge_steps=5,
            num_heads=1,
            coord_dim=2,
            value_dim=value_dim,
            sig_dim=6,
            depths=depths,
            points_per_shard=16,
            cluster_std=0.06,
            ridge_lambda=5e-3,
            pcg_iters=25,
            seed=2000 + i,
        )
        for i in range(4)
    ]

    # 1. Step-0 exact identity to closed-form merge_mass_weighted + exact residual conservation
    ep0 = eval_eps[0]
    m_base = merge_mass_weighted(ep0.shard_memories[0], ep0.shard_memories[1])
    m_step0, diag0 = merger(ep0.shard_memories[0], ep0.shard_memories[1], return_diagnostics=True)
    for d in depths:
        assert torch.allclose(
            m_step0.heads[0].levels[d].values, m_base.heads[0].levels[d].values, atol=0.0
        ), f"Step-0 VCycleLatticeMerger must match merge_mass_weighted identically at depth {d}"
    assert diag0.max_conservation_error < 1e-5
    assert diag0.max_disjoint_residual == 0.0

    # Verify exact overlap guard on completely disjoint lattices (no overlap at ANY depth)
    c_left = pack_coords(torch.tensor([[0, 0], [0, 1]], dtype=torch.int64))
    c_right = pack_coords(torch.tensor([[15, 15], [16, 16]], dtype=torch.int64))
    disj_a = LatticeState(
        heads=[
            LatticeHeadTable(
                0,
                2,
                value_dim,
                levels={16: LatticeLevelTable(16, c_left, torch.randn(2, value_dim), torch.ones(2))},
            )
        ],
        coord_dim=2,
        value_dim=value_dim,
        depths=(16,),
    )
    disj_b = LatticeState(
        heads=[
            LatticeHeadTable(
                0,
                2,
                value_dim,
                levels={16: LatticeLevelTable(16, c_right, torch.randn(2, value_dim), torch.ones(2))},
            )
        ],
        coord_dim=2,
        value_dim=value_dim,
        depths=(16,),
    )

    # 2. Train on 5-step chained rollouts against exact cumulative PCG ground truth
    trainer = ChainedMergeRolloutTrainer(
        merger,
        lr=4e-3,
        weight_decay=1e-4,
        readout_weight_mu=2.5,
        state_weight=1.0,
    )
    pre_eval = trainer.evaluate(eval_eps)
    # At step 0, merger readout MSE equals mass-weighted baseline
    assert abs(pre_eval.merger_readout_mse - pre_eval.mass_weighted_readout_mse) < 1e-6

    logs = trainer.fit(train_eps, epochs=18, batch_size=5)
    assert logs[-1]["loss"] < logs[0]["loss"] * 0.70

    post_eval = trainer.evaluate(eval_eps)
    print(
        f"[5-step rollout eval] merger_mse={post_eval.merger_readout_mse:.5f} "
        f"mw_mse={post_eval.mass_weighted_readout_mse:.5f} "
        f"naive_mse={post_eval.naive_avg_readout_mse:.5f} "
        f"pcg_mse={post_eval.exact_pcg_readout_mse:.5f} | "
        f"merger_cos={post_eval.merger_readout_cos:.4f} "
        f"mw_cos={post_eval.mass_weighted_readout_cos:.4f} "
        f"naive_cos={post_eval.naive_avg_readout_cos:.4f} | "
        f"reduction_vs_mw={post_eval.mse_reduction_vs_mass_weighted_pct:.1f}%"
    )
    # Trained VCycleLatticeMerger MUST materially beat BOTH naive average AND mass-weighted baseline!
    assert post_eval.merger_readout_mse < post_eval.mass_weighted_readout_mse * 0.65, (
        f"Expected VCycleLatticeMerger to cut 5-step readout MSE by >=35% vs mass-weighted: "
        f"merger={post_eval.merger_readout_mse:.5f} vs mw={post_eval.mass_weighted_readout_mse:.5f} "
        f"(naive={post_eval.naive_avg_readout_mse:.5f}, pcg={post_eval.exact_pcg_readout_mse:.5f})"
    )
    assert post_eval.merger_readout_mse < post_eval.naive_avg_readout_mse * 0.65
    assert post_eval.merger_readout_cos > post_eval.mass_weighted_readout_cos + 0.04
    assert post_eval.merger_readout_cos > post_eval.naive_avg_readout_cos + 0.04

    # 3. Verify exact residual conservation & exact overlap guard STILL hold after training!
    _, diag_post = merger(ep0.shard_memories[0], ep0.shard_memories[1], return_diagnostics=True)
    assert diag_post.max_conservation_error < 1e-5

    disj_merged, disj_diag = merger(disj_a, disj_b, return_diagnostics=True)
    disj_base = merge_mass_weighted(disj_a, disj_b)
    assert disj_diag.max_disjoint_residual == 0.0
    assert disj_diag.guarded_active_nodes == 0
    assert torch.equal(disj_merged.heads[0].levels[16].values, disj_base.heads[0].levels[16].values)


def test_kv_chunk_episode_and_differentiable_lattice_memory_bridge() -> None:
    """Verify real (K, V) chunk rollout training AND seamless integration with chunky.kb.lattice."""
    torch.manual_seed(77)

    # Part A: Real (K, V) chunks via FrozenLatticeRouter
    router = FrozenLatticeRouter(key_dim=32, num_heads=1, coord_dim=2, temperature=2.5, seed=9)
    kv_chunks = []
    for _s in range(4):
        topic = F.normalize(torch.randn(1, 32), dim=-1)
        keys = F.normalize(topic + 0.25 * torch.randn(14, 32), dim=-1)
        vals = torch.randn(1, 10) * 1.5 + 0.2 * torch.randn(14, 10)
        kv_chunks.append((keys, vals))

    ep_kv = build_episode_from_kv_chunks(
        kv_chunks, router, depths=(1, 2, 4, 8), ridge_lambda=5e-3, pcg_iters=25, sig_dim=8
    )
    assert ep_kv.num_merge_steps == 3
    merger_kv = VCycleLatticeMerger(value_dim=10, hidden_dim=32)
    trainer_kv = ChainedMergeRolloutTrainer(merger_kv, lr=5e-3)
    before_kv = trainer_kv.evaluate([ep_kv])
    trainer_kv.fit([ep_kv], epochs=12)
    after_kv = trainer_kv.evaluate([ep_kv])
    mw_gap = max(before_kv.mass_weighted_readout_mse - after_kv.exact_pcg_readout_mse, 1e-6)
    merger_gap = max(after_kv.merger_readout_mse - after_kv.exact_pcg_readout_mse, 0.0)
    gap_closed_pct = 100.0 * (1.0 - merger_gap / mw_gap)
    print(
        f"[kv-chunk 3-step rollout] merger_mse={after_kv.merger_readout_mse:.5f} "
        f"mw_mse={before_kv.mass_weighted_readout_mse:.5f} "
        f"naive_mse={after_kv.naive_avg_readout_mse:.5f} "
        f"pcg_mse={after_kv.exact_pcg_readout_mse:.5f} "
        f"gap_closed={gap_closed_pct:.1f}% "
        f"cos={after_kv.merger_readout_cos:.4f} vs mw_cos={before_kv.mass_weighted_readout_cos:.4f}"
    )
    assert after_kv.merger_readout_mse < before_kv.mass_weighted_readout_mse * 0.75
    assert merger_gap < mw_gap * 0.45
    assert after_kv.merger_readout_cos > before_kv.mass_weighted_readout_cos + 0.05

    # Part B: Direct integration with sibling chunky.kb.lattice.DifferentiableLatticeMemory
    cfg = LatticeConfig(
        key_dim=32,
        value_dim=16,
        shared_payload_dim=16,
        num_heads=2,
        simplex_dim=4,
        dyadic_depths=(1, 2, 4, 8, 16, 32),
        dense_max_depth=4,
        deep_table_size=2048,
        signature_dim=8,
        num_paths_per_head=1,
        num_slot_groups=2,
        pcg_steps=12,
    )
    mem_a = DifferentiableLatticeMemory(cfg)
    mem_b = DifferentiableLatticeMemory(cfg)
    mem_b.load_state_dict(mem_a.state_dict())  # share exact frozen router & projections

    keys_a = F.normalize(torch.randn(24, 32), dim=-1)
    vals_a = torch.randn(24, 16)
    keys_b = F.normalize(torch.randn(24, 32), dim=-1)
    vals_b = torch.randn(24, 16)
    omegas = torch.ones(24, dtype=torch.float32)

    mem_a.main_state = mem_a._solve_state_from_kv(keys_a, vals_a, omegas)
    mem_b.main_state = mem_b._solve_state_from_kv(keys_b, vals_b, omegas)

    # Convert LatticeMemoryState -> LatticeState (simplex geometry) -> back -> exact readout parity!
    st_a = from_lattice_memory_state(mem_a.main_state, cfg, router_fingerprint="dlm-test")
    st_b = from_lattice_memory_state(mem_b.main_state, cfg, router_fingerprint="dlm-test")
    assert st_a.geometry == "simplex"
    assert st_a.total_nodes > 0

    rebuilt_a = to_lattice_memory_state(st_a, cfg, template=mem_a.main_state)
    read_orig = mem_a.read_uncollapsed(keys_a.unsqueeze(0))
    mem_check = DifferentiableLatticeMemory(cfg)
    mem_check.load_state_dict(mem_a.state_dict())
    mem_check.main_state = rebuilt_a
    read_rebuilt = mem_check.read_uncollapsed(keys_a.unsqueeze(0))
    assert torch.allclose(read_orig.slot_values, read_rebuilt.slot_values, atol=1e-4)
    assert torch.allclose(read_orig.reconstructed, read_rebuilt.reconstructed, atol=1e-4)

    # Run dyadic union graph, closed-form merge, VCycleLatticeMerger, truncation, pruning, and quantization on simplex LatticeState!
    graph = build_dyadic_union_graph(st_a, st_b)
    assert graph.geometry == "simplex"
    assert graph.heads[0].edges[(4, 8)].num_edges > 0

    merged_mw = merge_mass_weighted(st_a, st_b)
    vcycle = VCycleLatticeMerger(value_dim=cfg.effective_value_dim, hidden_dim=32)
    merged_vc, diag_vc = vcycle(st_a, st_b, return_diagnostics=True)
    assert diag_vc.max_conservation_error < 1e-5
    assert merged_vc.geometry == "simplex"
    assert torch.allclose(
        merged_vc.heads[0].levels[8].values, merged_mw.heads[0].levels[8].values, atol=0.0
    )

    q_sim = quantize_lattice_graded(merged_mw, shallow_max_depth=4, mid_max_depth=8)
    deq_sim = dequantize_lattice_graded(q_sim)
    assert deq_sim.geometry == "simplex"

    pruned_sim, rep_sim = prune_lattice_by_energy(merged_mw, target_density=0.5, absorb_to_parent=True)
    assert pruned_sim.geometry == "simplex"
    assert rep_sim.surviving_deep_nodes < rep_sim.original_deep_nodes
    # Convert merged simplex state back into DifferentiableLatticeMemory cleanly
    mem_check.main_state = to_lattice_memory_state(merged_mw, cfg)
    read_merged = mem_check.read_uncollapsed(torch.cat([keys_a, keys_b], dim=0).unsqueeze(0))
    assert torch.isfinite(read_merged.slot_values).all()
    assert torch.isfinite(read_merged.reconstructed).all()


def test_high_dim_1024_and_2048_full_dyadic_1_to_128(tmp_path: Path) -> None:
    """Verify full default depths=(1..128) (no d=0) at value_dim=1024 and 2048 for compression & V-Cycle."""
    depths = DEFAULT_DYADIC_DEPTHS
    assert depths == (1, 2, 4, 8, 16, 32, 64, 128)
    assert DEFAULT_VALUE_DIM == 1024

    for vdim in (1024, 2048):
        z, v, sigs = _make_multiscale_dataset(
            n_points=64, num_heads=1, coord_dim=3, value_dim=vdim, sig_dim=32, seed=500 + vdim
        )
        st_a = solve_lattice_pcg(z[:36], v[:36], depths, signatures=sigs[:36], ridge_lambda=5e-3, max_iters=15)
        st_b = solve_lattice_pcg(z[28:], v[28:], depths, signatures=sigs[28:], ridge_lambda=5e-3, max_iters=15)

        # Depth-graded mixed precision at d in (1, 2, 4) bf16, (8, 16) int8, (32, 64, 128) packed int4
        fp_raw = compute_lattice_footprint(st_a)
        q_st = quantize_lattice_graded(st_a, shallow_max_depth=4, mid_max_depth=16, shallow_dtype="bf16")
        fp_q = compute_lattice_footprint(q_st)

        # Verify exact true 4-bit nibble packing on deep leaves (d=32, 64, 128)
        for deep_d in (32, 64, 128):
            qtbl = q_st.heads[0].levels[deep_d]
            assert qtbl.precision == "int4"
            assert qtbl.q_values.dtype == torch.uint8
            assert qtbl.q_values.shape == (qtbl.num_nodes, vdim // 2)

        disk_path = tmp_path / f"lattice_vdim_{vdim}.pt"
        save_compressed_lattice(q_st, disk_path)
        disk_bytes = disk_path.stat().st_size
        disk_ratio = float(fp_raw.total_bytes) / float(disk_bytes)

        deq = load_compressed_lattice(disk_path, dequantize=True)
        assert isinstance(deq, LatticeState)
        y_ref = evaluate_lattice(st_a, z[:36])
        y_deq = evaluate_lattice(deq, z[:36])
        cos_sim = float(F.cosine_similarity(y_ref, y_deq, dim=-1).mean().item())
        deep_raw_bytes = sum(fp_raw.bytes_by_depth[d] for d in (32, 64, 128))
        deep_q_bytes = sum(fp_q.bytes_by_depth[d] for d in (32, 64, 128))
        deep_ratio = float(deep_raw_bytes) / float(max(deep_q_bytes, 1))
        print(
            f"[high-dim vdim={vdim} d=1..128] logical_ratio={fp_q.compression_ratio:.2f}x "
            f"disk_ratio={disk_ratio:.2f}x deep_int4_ratio={deep_ratio:.2f}x cos={cos_sim:.5f} "
            f"(raw={fp_raw.total_bytes}B q={fp_q.total_bytes}B disk={disk_bytes}B)"
        )
        assert fp_q.compression_ratio >= 4.0
        assert disk_ratio >= 4.0
        assert deep_ratio >= 6.0
        assert cos_sim >= 0.995

        # Verify VCycleLatticeMerger (default value_dim=1024 and explicit 2048) on full 128->1->128 V-cycle
        merger = VCycleLatticeMerger() if vdim == 1024 else VCycleLatticeMerger(value_dim=vdim)
        merged_mw = merge_mass_weighted(st_a, st_b)
        merged_vc, diag_vc = merger(st_a, st_b, return_diagnostics=True)
        assert merged_vc.depths == depths
        assert diag_vc.max_conservation_error < 1e-5
        assert diag_vc.max_disjoint_residual == 0.0
        for d in depths:
            assert torch.allclose(
                merged_vc.heads[0].levels[d].values,
                merged_mw.heads[0].levels[d].values,
                atol=0.0,
            )


def test_vcycle_v2_commutativity_equivariance_ridge_and_zeroshot_dim_transfer() -> None:
    """Verify exact commutativity, orthogonal & scale equivariance, ridge correction, and cross-dim zero-shot transfer."""
    torch.manual_seed(2026)
    depths = (1, 2, 4, 8, 16)
    ridge_map = {d: 0.002 * (1.45 ** math.log2(d + 1)) for d in depths}

    # 1. Exact normal-equation ridge-corrected diagonal precision identity on overlapping node
    c_ov = pack_coords(torch.tensor([[1, 1]], dtype=torch.int64))
    alpha_d = 0.25
    v_true = torch.tensor([[3.0, -4.0, 2.0, 1.0]])
    ca, cb = torch.tensor([0.6]), torch.tensor([1.4])
    # Exact individual 1D ridge solutions: M_a = (c_a / (c_a + alpha)) * v, M_b = (c_b / (c_b + alpha)) * v
    ma_val = (ca / (ca + alpha_d)).unsqueeze(-1) * v_true
    mb_val = (cb / (cb + alpha_d)).unsqueeze(-1) * v_true
    m_joint_exact = ((ca + cb) / (ca + cb + alpha_d)).unsqueeze(-1) * v_true

    sa_r = LatticeState(
        heads=[LatticeHeadTable(0, 2, 4, levels={4: LatticeLevelTable(4, c_ov, ma_val, ca, None, torch.zeros(1))})],
        coord_dim=2, value_dim=4, depths=(4,),
    )
    sb_r = LatticeState(
        heads=[LatticeHeadTable(0, 2, 4, levels={4: LatticeLevelTable(4, c_ov, mb_val, cb, None, torch.zeros(1))})],
        coord_dim=2, value_dim=4, depths=(4,),
    )
    merged_ridge = merge_mass_weighted(sa_r, sb_r, ridge_by_depth={4: alpha_d})
    assert torch.allclose(merged_ridge.heads[0].levels[4].values, m_joint_exact, atol=1e-6), (
        "Ridge-corrected diagonal precision merge must recover exact joint ridge solution!"
    )

    # 2. Train universal v2 merger on value_dim=12 with mixed chain + tree topology
    train_eps = [
        generate_synthetic_episode(
            num_merge_steps=4, num_heads=1, coord_dim=2, value_dim=12, sig_dim=8,
            depths=depths, points_per_shard=16, cluster_std=0.06, ridge_lambda=5e-3,
            pcg_iters=25, seed=3100 + i,
        )
        for i in range(6)
    ]
    merger = VCycleLatticeMerger(hidden_dim=48, depth_emb_dim=12, ridge_by_depth=ridge_map, num_vcycles=2)
    trainer = ChainedMergeRolloutTrainer(
        merger, lr=4e-3, readout_weight_mu=2.5, state_weight=1.0,
        cos_weight=0.25, matryoshka_weight=0.20, merge_topology="mixed",
    )
    trainer.fit(train_eps, epochs=12, batch_size=3)
    merger.eval()

    # 3. Exact Commutativity AFTER training: ||G(A, B) - G(B, A)||_inf < 1e-5
    ep_test = generate_synthetic_episode(
        num_merge_steps=4, num_heads=1, coord_dim=2, value_dim=12, sig_dim=8,
        depths=depths, points_per_shard=16, cluster_std=0.06, ridge_lambda=5e-3,
        pcg_iters=25, seed=4200,
    )
    st_a, st_b = ep_test.shard_memories[0], ep_test.shard_memories[1]
    with torch.no_grad():
        m_ab = merger(st_a, st_b)
        m_ba = merger(st_b, st_a)
        for d in depths:
            diff = (m_ab.heads[0].levels[d].values - m_ba.heads[0].levels[d].values).abs().max().item()
            assert diff < 1e-5, f"Commutativity violated at depth {d}: max_diff={diff:.2e}"

        # 4. Exact Orthogonal & Scale Equivariance AFTER training!
        q_orth, _ = torch.linalg.qr(torch.randn(12, 12))
        lam = 3.7

        def _transform_state(st: LatticeState, mat: torch.Tensor, scale: float) -> LatticeState:
            out = st.clone()
            for h in out.heads:
                for tbl in h.levels.values():
                    tbl.values = (tbl.values @ mat) * scale
                    if tbl.conflict is not None:
                        tbl.conflict = tbl.conflict * (scale * scale)
            return out

        st_a_rot = _transform_state(st_a, q_orth, lam)
        st_b_rot = _transform_state(st_b, q_orth, lam)
        m_rot = merger(st_a_rot, st_b_rot)
        for d in depths:
            expected = (m_ab.heads[0].levels[d].values @ q_orth) * lam
            got = m_rot.heads[0].levels[d].values
            rel_err = (got - expected).abs().max().item() / expected.abs().max().clamp_min(1e-6).item()
            assert rel_err < 1e-4, f"Orthogonal/scale equivariance violated at depth {d}: rel_err={rel_err:.2e}"

        # 5. Zero-shot transfer from trained value_dim=12 -> unseen value_dim=64!
        ep_64 = generate_synthetic_episode(
            num_merge_steps=4, num_heads=1, coord_dim=2, value_dim=64, sig_dim=8,
            depths=depths, points_per_shard=16, cluster_std=0.06, ridge_lambda=5e-3,
            pcg_iters=25, seed=5300,
        )
        rep_64 = trainer.evaluate([ep_64])
        assert rep_64.merger_readout_mse < rep_64.mass_weighted_readout_mse * 0.70, (
            f"Zero-shot cross-dim transfer (12 -> 64) should beat mass-weighted by >=30%: "
            f"merger={rep_64.merger_readout_mse:.5f} vs mw={rep_64.mass_weighted_readout_mse:.5f}"
        )


def test_c3_merge_lattice_banks_opaque_vcycle_v2_and_replay_promotion() -> None:
    """Verify C3 `merge_lattice_banks` supports both anchored replay AND opaque VCycleLatticeMerger v2."""
    from lattice_memory.core import (
        DistributionalLatticeRouter,
        MultiOrderLatticeBank,
        merge_lattice_banks,
        promote_delta_into,
    )

    torch.manual_seed(2027)
    cfg = LatticeConfig(
        key_dim=32,
        value_dim=16,
        shared_payload_dim=16,
        num_heads=4,
        simplex_dim=4,
        dyadic_depths=(1, 2, 4, 8, 16, 32),
        dense_max_depth=4,
        deep_table_size=4096,
        signature_dim=16,
        num_paths_per_head=2,
        num_slot_groups=2,
        pcg_steps=12,
        auto_compact_threshold=0,
    )
    router = DistributionalLatticeRouter(cfg)
    k_a = F.normalize(torch.randn(120, 32), dim=-1)
    v_a = F.normalize(torch.randn(120, 16), dim=-1) * 3.0
    k_b = F.normalize(torch.randn(30, 32), dim=-1)
    v_b = F.normalize(torch.randn(30, 16), dim=-1) * 3.0
    router.init_from_keys(torch.cat([k_a, k_b], dim=0))

    bank_a = DifferentiableLatticeMemory.from_existing_kv(
        router, k_a, v_a, config=cfg, populate_overflow=False
    )
    bank_b = DifferentiableLatticeMemory(cfg, router=router)
    bank_b.write_delta(k_b, v_b, check_overflow=False)

    # 1. Anchored replay promotion via merge_lattice_banks (when b has KV log)
    merged_rep, diag_rep = merge_lattice_banks(bank_a, bank_b, return_diagnostics=True)
    assert diag_rep["method"] == "anchored_replay"
    err_b_rep = float(
        ((merged_rep.read_uncollapsed(k_b).reconstructed - v_b).norm(dim=-1) / v_b.norm(dim=-1)).mean().item()
    )
    err_a_rep = float(
        ((merged_rep.read_uncollapsed(k_a).reconstructed - v_a).norm(dim=-1) / v_a.norm(dim=-1)).mean().item()
    )
    assert err_b_rep < 0.08 and err_a_rep < 0.05

    # 2. Opaque merge via VCycleLatticeMerger v2 (even when KV logs are stripped / explicit merger passed)
    v2_merger = VCycleLatticeMerger(hidden_dim=32, depth_emb_dim=8, num_vcycles=2)
    merged_vc, diag_vc = merge_lattice_banks(
        bank_a, bank_b, vcycle_merger=v2_merger, return_diagnostics=True
    )
    assert diag_vc["method"] == "vcycle_merger"
    assert diag_vc["max_conservation_error"] < 1e-4
    assert torch.isfinite(merged_vc.read_uncollapsed(k_a).reconstructed).all()

    # 3. MultiOrderLatticeBank promotion via promote_delta_into
    mo_a = MultiOrderLatticeBank({1: bank_a})
    mo_b = MultiOrderLatticeBank({1: bank_b})
    mo_prom = promote_delta_into(mo_a, mo_b)
    assert isinstance(mo_prom, MultiOrderLatticeBank)
    rb_b = mo_prom.retrieve_as_bank({1: k_b.unsqueeze(0)}, top_k=2)[1]
    assert F.cosine_similarity(rb_b.shared_payloads[0, :, 0], v_b, dim=-1).mean().item() > 0.95



