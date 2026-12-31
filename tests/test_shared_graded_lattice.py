"""Comprehensive test suite for Shared-Parameter Multi-Path Graded Lattice Memory (v4)."""

from __future__ import annotations

from pathlib import Path
import time

import pytest
import torch
import torch.nn.functional as F

from lattice_memory import (
    LATTICE_V4_SCHEMA,
    DifferentiableLatticeMemory,
    LatticeConfig,
    LayeredLatticeBank,
    MultiOrderLatticeBank,
    ResidualLatticeMerger,
    SharedSimplexRouter,
    apply_sparse_delta,
    combinatorial_rank,
    combinatorial_unrank,
    compute_lattice_footprint,
    extract_sparse_delta,
    kuhn_barycentric_triangulate,
    level_cardinality,
    load_compressed_lattice,
    merge_many,
    merge_mass_weighted,
    merge_memories,
    promote_delta_into,
    prune_lattice_by_energy,
    save_compressed_lattice,
    subtract_sparse_delta,
)


def test_polynomial_level_growth_and_zero_hashing() -> None:
    cfg = LatticeConfig()
    assert cfg.dyadic_depths == (8, 16, 32, 64, 128)
    widths = [level_cardinality(d, cfg.simplex_dim) for d in cfg.dyadic_depths]
    assert widths == [165, 969, 6545, 47905, 366145]
    assert cfg.total_slots() == 421_729
    # Strictly polynomial O(d^{k-1}) doubling ratio <= 2^{k-1} = 8, never exponential
    for w_prev, w_next in zip(widths, widths[1:]):
        ratio = w_next / w_prev
        assert 4.0 < ratio <= 8.0, f"Expected polynomial doubling ratio <= 8, got {ratio:.2f}"


@pytest.mark.parametrize("k", [3, 4, 5, 6])
@pytest.mark.parametrize("d", [4, 8, 16])
def test_combinatorial_rank_unrank_bijection(k: int, d: int) -> None:
    n_total = level_cardinality(d, k)
    sample_n = min(n_total, 2000)
    ranks = torch.linspace(0, n_total - 1, steps=sample_n, dtype=torch.int64)
    coords = combinatorial_unrank(ranks, d, k)
    assert coords.shape == (sample_n, k)
    assert bool((coords >= 0).all().item())
    assert bool((coords.sum(dim=-1) == d).all().item())
    assert torch.equal(combinatorial_rank(coords, d), ranks)


@pytest.mark.parametrize("d", [8, 16, 32, 64, 128])
def test_kuhn_barycentric_exactness_and_bf16_safety(d: int) -> None:
    torch.manual_seed(42 + d)
    p = F.softmax(torch.randn(256, 4), dim=-1)
    verts, w = kuhn_barycentric_triangulate(p, d)
    assert verts.shape == (256, 4, 4)
    assert w.shape == (256, 4)
    assert bool((verts >= 0).all().item())
    assert bool((verts.sum(dim=-1) == d).all().item())
    assert bool((w >= -1e-7).all().item())
    assert torch.allclose(w.sum(dim=-1), torch.ones(256), atol=1e-5)
    recon = torch.einsum("nk,nkd->nd", w, verts.float())
    assert torch.allclose(recon, p * float(d), atol=1e-4)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        verts_ac, w_ac = kuhn_barycentric_triangulate(p, d)
        verts_bf, w_bf = kuhn_barycentric_triangulate(p.bfloat16(), d)
    assert torch.equal(verts_ac, verts)
    assert torch.allclose(w_ac, w, atol=1e-5)
    p_bf_norm = p.bfloat16().float()
    p_bf_norm = p_bf_norm / p_bf_norm.sum(dim=-1, keepdim=True)
    recon_bf = torch.einsum("nk,nkd->nd", w_bf, verts_bf.float())
    assert (recon_bf - p_bf_norm * float(d)).abs().max().item() < 1e-4


def test_true_parameter_sharing_and_path_superposition() -> None:
    cfg = LatticeConfig(key_dim=64, value_dim=32, num_paths=8, dyadic_depths=(8, 16, 32), dtype="float32")
    mem = DifferentiableLatticeMemory(cfg)
    assert mem.table_sizes == (165, 969, 6545)
    for lvl, expected_size in enumerate(mem.table_sizes):
        assert mem.mass_table(lvl).shape == (expected_size,)
        assert mem.val_sum_table(lvl).shape == (expected_size, 32)
        assert not hasattr(mem, f"key_sum_{lvl}")
        assert not hasattr(mem, f"coords_{lvl}")
        assert not hasattr(mem, "_raw_ood_taus")

    mem.write(torch.randn(1, 64), torch.randn(1, 32))
    assert mem.active_slot_counts()[16] > cfg.simplex_dim
    reg = mem.router.diversity_and_balance_loss(mem.router(torch.randn(32, 64)))
    assert torch.isfinite(reg) and reg.item() >= 0.0


def test_native_int8_quantized_dense_storage() -> None:
    torch.manual_seed(5)
    cfg_fp = LatticeConfig(key_dim=64, value_dim=64, num_paths=6, dyadic_depths=(8, 16, 32), dtype="float32")
    cfg_i8 = LatticeConfig(key_dim=64, value_dim=64, num_paths=6, dyadic_depths=(8, 16, 32), dtype="int8")
    mem_fp = DifferentiableLatticeMemory(cfg_fp)
    mem_i8 = DifferentiableLatticeMemory(cfg_i8, router=mem_fp.router)

    k = F.normalize(torch.randn(48, 64), dim=-1)
    v = torch.randn(48, 64)
    mem_fp.write(k, v)
    mem_i8.write(k, v)

    assert mem_i8.val_sum_table(0).dtype == torch.int8
    cos = F.cosine_similarity(mem_i8.read(k).values, mem_fp.read(k).values, dim=-1).mean().item()
    assert cos > 0.998, f"Expected >0.998 cosine for native int8 storage vs fp32, got {cos:.5f}"
    fp_fp = compute_lattice_footprint(mem_fp)
    fp_i8 = compute_lattice_footprint(mem_i8)
    assert fp_i8.dense_bytes < fp_fp.dense_bytes * 0.4


def test_exact_blank_abstention_and_decay_suppression() -> None:
    cfg = LatticeConfig(key_dim=64, value_dim=32, num_paths=8, dyadic_depths=(8, 16, 32, 64), dtype="float32")
    mem = DifferentiableLatticeMemory(cfg)
    q = torch.randn(16, 64)
    out = mem.read(q)
    assert torch.equal(out.values, torch.zeros(16, 32))
    assert torch.equal(out.occupancy, torch.zeros(16))
    assert torch.equal(out.confidence, torch.zeros(16))

    mem.write(q, torch.ones(16, 32) * 2.0)
    out_fresh = mem.read(q)
    assert out_fresh.values.norm(dim=-1).mean().item() > 5.0

    for _ in range(120):
        mem.apply_staleness_decay(decays=(0.94, 0.94, 0.94, 0.94))
    out_decayed = mem.read(q)
    assert out_decayed.values.norm(dim=-1).mean().item() < 0.25 * out_fresh.values.norm(dim=-1).mean().item()


def test_single_pass_residual_write_reconstruction() -> None:
    torch.manual_seed(7)
    cfg = LatticeConfig(
        key_dim=64,
        value_dim=64,
        num_paths=8,
        dyadic_depths=(8, 16, 32, 64, 128),
        alpha=0.05,
        dtype="bfloat16",
    )
    mem = DifferentiableLatticeMemory(cfg)
    keys = F.normalize(torch.randn(128, 64), dim=-1)
    vals = torch.randn(128, 64)
    mem.write(keys, vals)

    out = mem.read(keys)
    cos = F.cosine_similarity(out.values, vals, dim=-1).mean().item()
    rel_err = ((out.values - vals).norm(dim=-1) / vals.norm(dim=-1).clamp(min=1e-6)).mean().item()
    assert cos > 0.985, f"Expected >0.985 cosine on single-pass residual write, got {cos:.4f}"
    assert rel_err < 0.18, f"Expected <0.18 relative error on single-pass write, got {rel_err:.4f}"
    assert len(out.level_values) == 5
    assert out.deep_values.norm().item() > 0.0


def test_differentiable_write_and_read_gradients() -> None:
    torch.manual_seed(11)
    cfg = LatticeConfig(key_dim=32, value_dim=32, num_paths=6, dyadic_depths=(8, 16, 32), dtype="float32")
    mem = DifferentiableLatticeMemory(cfg)
    wk = torch.randn(16, 32, requires_grad=True)
    wv = torch.randn(16, 32, requires_grad=True)
    qk = (wk.detach() + 0.05 * torch.randn_like(wk)).requires_grad_(True)

    readout, _ = mem.write_and_read(wk, wv, qk)
    loss = F.mse_loss(readout.values, wv) + 0.01 * mem.router.diversity_and_balance_loss(readout.router_paths)
    loss.backward()

    for name, tensor in [
        ("wk", wk),
        ("wv", wv),
        ("qk", qk),
        ("fc1.weight", mem.router.fc1.weight),
        ("fc2.weight", mem.router.fc2.weight),
        ("level_logits", mem.level_logits),
    ]:
        assert tensor.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(tensor.grad).all().item(), f"Non-finite gradient on {name}"
        assert tensor.grad.abs().sum().item() > 0.0, f"Zero gradient on {name}"


def test_analytical_opaque_merge_and_residual_learned_merger() -> None:
    torch.manual_seed(19)
    cfg = LatticeConfig(
        key_dim=64,
        value_dim=48,
        num_paths=8,
        dyadic_depths=(8, 16, 32, 64),
        alpha=0.05,
        dtype="float32",
    )
    base_router = SharedSimplexRouter(cfg)

    topics = []
    mems = []
    for t in range(4):
        center = F.normalize(torch.randn(1, 64), dim=-1)
        keys = F.normalize(center + 0.25 * torch.randn(24, 64), dim=-1)
        vals = torch.randn(24, 48) + float(t - 1.5) * 1.5
        m = DifferentiableLatticeMemory(cfg, router=base_router)
        m.write(keys, vals)
        topics.append((keys, vals, m.read(keys).values.detach()))
        mems.append(m)

    merged_push = merge_memories(mems[0], mems[1], pushdown=True)
    merged_naive = merge_mass_weighted(mems[0], mems[1])

    def _eval_merge(merged: DifferentiableLatticeMemory, topic_indices: list[int]) -> tuple[float, float]:
        errs, coss = [], []
        for idx in topic_indices:
            k, _, orig_pred = topics[idx]
            pred = merged.read(k).values
            errs.append(((pred - orig_pred).norm(dim=-1) / orig_pred.norm(dim=-1).clamp(min=1e-6)).mean().item())
            coss.append(F.cosine_similarity(pred, orig_pred, dim=-1).mean().item())
        return sum(errs) / len(errs), sum(coss) / len(coss)

    err_push, cos_push = _eval_merge(merged_push, [0, 1])
    err_naive, _ = _eval_merge(merged_naive, [0, 1])
    assert cos_push > 0.99, f"Expected >0.99 cosine on 2-topic opaque merge, got {cos_push:.4f}"
    assert err_push < 0.08, f"Expected <8% relative error on 2-topic opaque merge, got {err_push:.4f}"
    assert err_push <= err_naive + 1e-4

    merged_4 = merge_many(mems, pushdown=True)
    err_4, cos_4 = _eval_merge(merged_4, [0, 1, 2, 3])
    assert cos_4 > 0.985
    assert err_4 < 0.12

    # ResidualLatticeMerger: exact zero-init identity over analytical pushdown, AND trainable on collisions!
    res_merger = ResidualLatticeMerger(value_dim=48, num_levels=4, hidden_dim=64)
    merged_res_init = res_merger.merge(mems[0], mems[1])
    k01 = torch.cat([topics[0][0], topics[1][0]], dim=0)
    assert torch.allclose(merged_res_init.read(k01).values, merged_push.read(k01).values, atol=1e-5)

    # Train 15 steps on overlapping facts -> loss decreases strictly and gradients are finite
    opt = torch.optim.Adam(res_merger.parameters(), lr=3e-3)
    target_01 = torch.cat([topics[0][1], topics[1][1]], dim=0)
    init_loss = None
    final_loss = None
    for step in range(15):
        opt.zero_grad()
        st = res_merger.forward_state(mems[0], mems[1])
        pred = mems[0].read(k01, state=st).values
        loss = F.mse_loss(pred, target_01)
        if step == 0:
            init_loss = float(loss.item())
        loss.backward()
        opt.step()
        final_loss = float(loss.item())
    assert init_loss is not None and final_loss is not None
    assert final_loss < init_loss, f"ResidualLatticeMerger failed to improve: {init_loss:.5f} -> {final_loss:.5f}"


def test_compression_pruning_sparse_delta_and_weights_only_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(23)
    cfg = LatticeConfig(key_dim=48, value_dim=32, num_paths=6, dyadic_depths=(8, 16, 32, 64), dtype="bfloat16")
    base = DifferentiableLatticeMemory(cfg)
    k_base = F.normalize(torch.randn(32, 48), dim=-1)
    base.write(k_base, torch.randn(32, 32))

    adapted = base.clone_detached()
    k_new = F.normalize(torch.randn(16, 48), dim=-1)
    adapted.write(k_new, torch.randn(16, 32))

    delta_bf16 = extract_sparse_delta(adapted, base=base, quantize="bf16", metadata={"scope": "session-1"})
    delta_int8 = extract_sparse_delta(adapted, base=base, quantize="int8")
    assert delta_bf16.active_slots > 0
    assert delta_int8.active_slots == delta_bf16.active_slots

    target = base.clone_detached()
    apply_sparse_delta(target, delta_bf16)
    assert F.cosine_similarity(target.read(k_new).values, adapted.read(k_new).values, dim=-1).mean().item() > 0.995
    subtract_sparse_delta(target, delta_bf16)
    assert torch.allclose(target.read(k_base).values, base.read(k_base).values, atol=5e-2)

    ckpt = tmp_path / "lattice_v4.pt"
    save_compressed_lattice(adapted, ckpt, quantize="bf16", metadata={"tag": "unit-test"})
    loaded = load_compressed_lattice(ckpt)
    assert F.cosine_similarity(loaded.read(k_base).values, adapted.read(k_base).values, dim=-1).mean().item() > 0.999
    assert F.cosine_similarity(loaded.read(k_new).values, adapted.read(k_new).values, dim=-1).mean().item() > 0.999

    fp_before = compute_lattice_footprint(loaded)
    assert fp_before.sparse_bytes < fp_before.dense_bytes
    rep = prune_lattice_by_energy(loaded, keep_fraction=0.5, keep_coarsest=True)
    assert rep.after_active < rep.before_active


def test_multi_order_layered_and_promote_delta() -> None:
    torch.manual_seed(31)
    cfg = LatticeConfig(key_dim=32, value_dim=24, num_paths=4, dyadic_depths=(8, 16, 32), dtype="float32")
    bank = MultiOrderLatticeBank(orders=(1, 2, 4), config=cfg, share_router=True)
    assert bank[1].router is bank[2].router is bank[4].router
    k = torch.randn(8, 32)
    v = torch.randn(8, 24)
    bank.write(2, k, v)
    assert bank.read(2, k).values.norm().item() > 0.0
    assert torch.equal(bank.read(1, k).values, torch.zeros(8, 24))

    delta = DifferentiableLatticeMemory(cfg, router=bank[1].router)
    delta.write(k, v)
    layered = LayeredLatticeBank(bank[1], overlays=[delta])
    assert F.cosine_similarity(layered.read(k).values, v, dim=-1).mean().item() > 0.95
    promote_delta_into(bank[1], delta)
    assert F.cosine_similarity(bank[1].read(k).values, v, dim=-1).mean().item() > 0.95
    assert bank[1].telemetry()["schema"] == LATTICE_V4_SCHEMA


def test_cpu_throughput_smoke() -> None:
    cfg = LatticeConfig(key_dim=128, value_dim=256, num_paths=8, dyadic_depths=(8, 16, 32, 64, 128), dtype="bfloat16")
    mem = DifferentiableLatticeMemory(cfg)
    k = torch.randn(256, 128)
    v = torch.randn(256, 256)
    t0 = time.perf_counter()
    mem.write(k, v)
    write_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    out = mem.read(k)
    read_ms = (time.perf_counter() - t1) * 1000.0
    assert out.values.shape == (256, 256)
    assert write_ms < 3000.0, f"Write unexpectedly slow: {write_ms:.1f} ms"
    assert read_ms < 1500.0, f"Read unexpectedly slow: {read_ms:.1f} ms"
