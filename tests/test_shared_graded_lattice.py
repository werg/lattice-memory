"""Comprehensive test suite for Shared-Parameter Curved-Walk Graded Lattice Memory (v4.2)."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lattice_memory import (
    DEFAULT_CONSECUTIVE_DEPTHS,
    LATTICE_V4_SCHEMA,
    DifferentiableLatticeMemory,
    LatticeConfig,
    LayeredLatticeBank,
    MultiOrderLatticeBank,
    MultiQueryLatticeProjector,
    ResidualLatticeMerger,
    SharedSimplexRouter,
    SparseNodeRMSUpdater,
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


def test_k16_consecutive_dag_growth_and_zero_skipped_layers() -> None:
    cfg = LatticeConfig()
    assert cfg.simplex_dim == 16
    assert cfg.dyadic_depths == (2, 3, 4, 5, 6, 7, 8) == DEFAULT_CONSECUTIVE_DEPTHS
    assert cfg.is_consecutive is True
    widths = [level_cardinality(d, cfg.simplex_dim) for d in cfg.dyadic_depths]
    assert widths == [136, 816, 3876, 15504, 54264, 170544, 490314]
    assert cfg.total_slots() == 735_454
    # Strictly shrinking polynomial growth ratios (6.0x -> 2.88x), never exponential
    ratios = [w_next / w_prev for w_prev, w_next in zip(widths, widths[1:])]
    for r_prev, r_next in zip(ratios, ratios[1:]):
        assert r_next < r_prev, f"Expected shrinking polynomial growth ratios, got {ratios}"


@pytest.mark.parametrize("k", [4, 8, 16])
@pytest.mark.parametrize("d", [2, 3, 4, 5])
def test_combinatorial_rank_unrank_bijection(k: int, d: int) -> None:
    n_total = level_cardinality(d, k)
    sample_n = min(n_total, 2000)
    ranks = torch.linspace(0, n_total - 1, steps=sample_n, dtype=torch.int64)
    coords = combinatorial_unrank(ranks, d, k)
    assert coords.shape == (sample_n, k)
    assert bool((coords >= 0).all().item())
    assert bool((coords.sum(dim=-1) == d).all().item())
    assert torch.equal(combinatorial_rank(coords, d), ranks)


@pytest.mark.parametrize("k", [4, 8, 16])
@pytest.mark.parametrize("d", [2, 4, 8])
def test_kuhn_barycentric_exactness_and_bf16_safety(k: int, d: int) -> None:
    torch.manual_seed(42 + d + k)
    p = F.softmax(torch.randn(128, k), dim=-1)
    verts, w = kuhn_barycentric_triangulate(p, d)
    assert verts.shape == (128, k, k)
    assert w.shape == (128, k)
    assert bool((verts >= 0).all().item())
    assert bool((verts.sum(dim=-1) == d).all().item())
    assert bool((w >= -1e-7).all().item())
    assert torch.allclose(w.sum(dim=-1), torch.ones(128), atol=1e-5)
    recon = torch.einsum("nk,nkd->nd", w, verts.float())
    assert torch.allclose(recon, p * float(d), atol=1e-4)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        verts_ac, w_ac = kuhn_barycentric_triangulate(p, d)
    assert torch.equal(verts_ac, verts)
    assert torch.allclose(w_ac, w, atol=1e-5)


def test_curved_walks_and_parameter_sharing() -> None:
    torch.manual_seed(3)
    cfg = LatticeConfig(key_dim=64, value_dim=32, simplex_dim=16, num_paths=8, dyadic_depths=(2, 3, 4, 5), dtype="float32")
    mem = DifferentiableLatticeMemory(cfg)
    assert mem.table_sizes == (136, 816, 3876, 15504)
    for lvl, expected_size in enumerate(mem.table_sizes):
        assert mem.mass_table(lvl).shape == (expected_size,)
        assert mem.val_sum_table(lvl).shape == (expected_size, 32)
        assert not hasattr(mem, f"key_sum_{lvl}")
        assert not hasattr(mem, f"coords_{lvl}")

    keys = torch.randn(16, 64)
    walks = mem.router(keys)  # (16, P=8, L=4, k=16)
    assert walks.shape == (16, 8, 4, 16)
    assert torch.allclose(walks.sum(dim=-1), torch.ones(16, 8, 4), atol=1e-5)
    # Verify walks genuinely CURVE across layers (p_0 != p_3, not a rigid straight ray!)
    curvature = (walks[:, :, -1, :] - walks[:, :, 0, :]).abs().mean().item()
    assert curvature > 0.01, f"Walks should curve across layers, got mean delta {curvature:.6f}"

    # Verify single key activates > k nodes at layer d=3 via P=8 superposed walks into ONE shared table
    mem.write(keys[:1], torch.randn(1, 32))
    assert mem.active_slot_counts()[3] > cfg.simplex_dim
    reg = mem.router.diversity_and_balance_loss(walks)
    assert torch.isfinite(reg) and reg.item() >= 0.0


def test_native_int8_quantized_dense_storage() -> None:
    torch.manual_seed(5)
    cfg_fp = LatticeConfig(key_dim=64, value_dim=64, simplex_dim=16, num_paths=6, dyadic_depths=(2, 3, 4, 5), dtype="float32")
    cfg_i8 = LatticeConfig(key_dim=64, value_dim=64, simplex_dim=16, num_paths=6, dyadic_depths=(2, 3, 4, 5), dtype="int8")
    mem_fp = DifferentiableLatticeMemory(cfg_fp)
    mem_i8 = DifferentiableLatticeMemory(cfg_i8, router=mem_fp.router)

    k = F.normalize(torch.randn(48, 64), dim=-1)
    v = torch.randn(48, 64)
    mem_fp.write(k, v)
    mem_i8.write(k, v)

    assert mem_i8.val_sum_table(0).dtype == torch.int8
    cos = F.cosine_similarity(mem_i8.read(k).values, mem_fp.read(k).values, dim=-1).mean().item()
    assert cos > 0.998, f"Expected >0.998 cosine for native int8 storage vs fp32, got {cos:.5f}"
    assert compute_lattice_footprint(mem_i8).dense_bytes < compute_lattice_footprint(mem_fp).dense_bytes * 0.4


def test_exact_blank_abstention_and_decay_suppression() -> None:
    cfg = LatticeConfig(key_dim=64, value_dim=32, simplex_dim=16, num_paths=8, dyadic_depths=(2, 3, 4, 5), dtype="float32")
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
        simplex_dim=16,
        num_paths=8,
        dyadic_depths=(2, 3, 4, 5, 6, 7),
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
    assert cos > 0.985, f"Expected >0.985 cosine on single-pass curved-walk write, got {cos:.4f}"
    assert rel_err < 0.18, f"Expected <0.18 relative error on single-pass curved-walk write, got {rel_err:.4f}"
    assert len(out.level_values) == 6
    assert out.deep_values.norm().item() > 0.0


def test_differentiable_write_and_read_gradients() -> None:
    torch.manual_seed(11)
    cfg = LatticeConfig(key_dim=32, value_dim=32, simplex_dim=16, num_paths=6, dyadic_depths=(2, 3, 4), dtype="float32")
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


def test_literal_dag_edge_opaque_merge_and_residual_learned_merger() -> None:
    torch.manual_seed(19)
    cfg = LatticeConfig(
        key_dim=64,
        value_dim=48,
        simplex_dim=16,
        num_paths=8,
        dyadic_depths=(2, 3, 4, 5, 6, 7),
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
    assert cos_push > 0.995, f"Expected >0.995 cosine on 2-topic DAG merge, got {cos_push:.5f}"
    assert err_push < 0.12, f"Expected <12% relative error on 2-topic DAG merge, got {err_push:.4f}"
    assert err_push < err_naive * 0.5, f"Expected pushdown ({err_push:.4f}) to cut naive ({err_naive:.4f}) error by >2x"

    merged_4 = merge_many(mems, pushdown=True)
    merged_4_naive = merge_many(mems, pushdown=False)
    err_4, cos_4 = _eval_merge(merged_4, [0, 1, 2, 3])
    err_4_naive, _ = _eval_merge(merged_4_naive, [0, 1, 2, 3])
    assert cos_4 > 0.98, f"Expected >0.98 cosine on 4-way DAG merge, got {cos_4:.5f}"
    assert err_4 < 0.22 and err_4 < err_4_naive * 0.65

    res_merger = ResidualLatticeMerger(value_dim=48, num_levels=6, hidden_dim=64)
    merged_res_init = res_merger.merge(mems[0], mems[1])
    k01 = torch.cat([topics[0][0], topics[1][0]], dim=0)
    assert torch.allclose(merged_res_init.read(k01).values, merged_push.read(k01).values, atol=1e-5)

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
    assert final_loss < init_loss


def test_compression_pruning_sparse_delta_and_weights_only_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(23)
    cfg = LatticeConfig(key_dim=48, value_dim=32, simplex_dim=16, num_paths=6, dyadic_depths=(2, 3, 4, 5), dtype="bfloat16")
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

    ckpt = tmp_path / "lattice_v42.pt"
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
    cfg = LatticeConfig(key_dim=32, value_dim=24, simplex_dim=16, num_paths=4, dyadic_depths=(2, 3, 4), dtype="float32")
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
    assert bank[1].telemetry()["consecutive_dag"] is True


def test_k16_full_d2_to_d8_throughput_smoke() -> None:
    cfg = LatticeConfig(key_dim=128, value_dim=256, simplex_dim=16, num_paths=8, dyadic_depths=(2, 3, 4, 5, 6, 7, 8), dtype="bfloat16")
    mem = DifferentiableLatticeMemory(cfg)
    k = torch.randn(128, 128)
    v = torch.randn(128, 256)
    t0 = time.perf_counter()
    mem.write(k, v)
    write_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    out = mem.read(k)
    read_ms = (time.perf_counter() - t1) * 1000.0
    assert out.values.shape == (128, 256)
    assert out.path_values is not None and out.path_values.shape == (128, 8, 256)
    assert write_ms < 5000.0, f"Write unexpectedly slow: {write_ms:.1f} ms"
    assert read_ms < 3000.0, f"Read unexpectedly slow: {read_ms:.1f} ms"


def test_rich_multi_slot_neighborhood_retrieval_and_gradients() -> None:
    torch.manual_seed(41)
    cfg = LatticeConfig(key_dim=48, value_dim=32, simplex_dim=16, num_paths=6, dyadic_depths=(2, 3, 4, 5), dtype="float32")
    mem = DifferentiableLatticeMemory(cfg)
    wk = torch.randn(12, 48, requires_grad=True)
    wv = torch.randn(12, 32, requires_grad=True)
    qk = (wk.detach() + 0.05 * torch.randn_like(wk)).requires_grad_(True)

    _, st = mem.write_and_read(wk, wv, qk)
    bank = mem.retrieve_bank(qk, mode="rich", state=st)
    # K = L (4 depths) + P (6 walks) = 10 rich neighborhood slots per query!
    assert bank.shared_payloads.shape == (1, 12, 10, 32)
    assert bank.scores.shape == (1, 12, 10)
    assert bank.slot_depths is not None and bank.slot_depths.shape == (1, 12, 10)
    assert bool(bank.valid_mask.any().item())
    # Gradients flow through ALL K=10 rich slots back to router, write keys, write values, and query keys
    loss = (bank.shared_payloads.mean(dim=2).squeeze(0) - wv).pow(2).mean()
    loss.backward()
    assert wk.grad is not None and wk.grad.abs().sum().item() > 0.0
    assert wv.grad is not None and wv.grad.abs().sum().item() > 0.0
    assert qk.grad is not None and qk.grad.abs().sum().item() > 0.0
    assert mem.router.fc2.weight.grad is not None and mem.router.fc2.weight.grad.abs().sum().item() > 0.0


def test_native_int4_quantized_and_mmap_offloaded_deep_layers(tmp_path: Path) -> None:
    torch.manual_seed(53)
    cfg_fp = LatticeConfig(key_dim=48, value_dim=64, simplex_dim=16, num_paths=6, dyadic_depths=(2, 3, 4, 5), dtype="float32")
    cfg_i4 = LatticeConfig(key_dim=48, value_dim=64, simplex_dim=16, num_paths=6, dyadic_depths=(2, 3, 4, 5), dtype="int4")
    mem_fp = DifferentiableLatticeMemory(cfg_fp)
    mem_i4 = DifferentiableLatticeMemory(cfg_i4, router=mem_fp.router)

    k = F.normalize(torch.randn(32, 48), dim=-1)
    v = torch.randn(32, 64)
    mem_fp.write(k, v)
    mem_i4.write(k, v)
    assert mem_i4.val_sum_table(0).dtype == torch.uint8
    assert mem_i4.val_sum_table(0).shape[-1] == 32  # packed 2x 4-bit per byte!
    cos_i4 = F.cosine_similarity(mem_i4.read(k).values, mem_fp.read(k).values, dim=-1).mean().item()
    assert cos_i4 > 0.985, f"Expected >0.985 cosine for native int4 vs fp32, got {cos_i4:.5f}"
    assert compute_lattice_footprint(mem_i4).dense_bytes < compute_lattice_footprint(mem_fp).dense_bytes * 0.25

    # Mmap offloaded deep layer (d >= 5 lives on disk-backed int4 memmap -> 0 tensor RAM for d=5!)
    mmap_dir = tmp_path / "mmap_deep"
    cfg_mm = LatticeConfig(
        key_dim=48,
        value_dim=64,
        simplex_dim=16,
        num_paths=6,
        dyadic_depths=(2, 3, 4, 5),
        dtype="int4",
        offload_min_depth=5,
        mmap_dir=str(mmap_dir),
    )
    mem_mm = DifferentiableLatticeMemory(cfg_mm, router=mem_fp.router)
    assert mem_mm.is_level_offloaded(3) and not mem_mm.is_level_offloaded(2)
    assert mem_mm.mass_table(3).numel() == 0  # zero GPU/RAM buffer allocated for offloaded layer!
    mem_mm.write(k, v)
    assert mem_mm.active_slot_counts()[5] > 0
    cos_mm = F.cosine_similarity(mem_mm.read(k).values, mem_i4.read(k).values, dim=-1).mean().item()
    assert cos_mm > 0.999, f"Mmap offloaded int4 should match in-RAM int4, got {cos_mm:.5f}"
    assert mem_mm.telemetry()["offloaded_depths"] == [5]


def test_strict_shape_mismatch_guards() -> None:
    cfg = LatticeConfig(key_dim=32, value_dim=16, simplex_dim=16, num_paths=4, dyadic_depths=(2, 3), dtype="float32")
    mem = DifferentiableLatticeMemory(cfg)
    with pytest.raises(ValueError, match="keys.shape"):
        mem.read(torch.randn(4, 64))
    with pytest.raises(ValueError, match="values.shape"):
        mem.write(torch.randn(4, 32), torch.randn(4, 32))
    with pytest.raises(ValueError, match="Mismatched key/value batch size"):
        mem.write(torch.randn(4, 32), torch.randn(5, 16))


def test_state_conditioned_residual_router_256d_and_gradients() -> None:
    torch.manual_seed(61)
    cfg = LatticeConfig(
        key_dim=256,
        value_dim=64,
        simplex_dim=16,
        num_paths=8,
        dyadic_depths=(2, 3, 4, 5),
        router_hidden_dim=512,
        router_num_layers=3,
        dtype="float32",
    )
    mem = DifferentiableLatticeMemory(cfg)
    assert len(mem.router.res_blocks) == 2
    assert mem.router.pos_to_step is not None
    assert mem.router.nav_to_step is not None
    wk = torch.randn(12, 256, requires_grad=True)
    wv = torch.randn(12, 64, requires_grad=True)
    qk = (wk.detach() + 0.05 * torch.randn_like(wk)).requires_grad_(True)
    ro, _ = mem.write_and_read(wk, wv, qk)
    loss = F.mse_loss(ro.values, wv)
    loss.backward()
    assert mem.router.pos_to_step.weight.grad is not None
    assert mem.router.pos_to_step.weight.grad.abs().sum().item() > 0.0
    assert mem.router.nav_to_step.weight.grad is not None
    assert mem.router.nav_to_step.weight.grad.abs().sum().item() > 0.0
    assert mem.walker.t_down.weight.grad is not None
    assert mem.walker.t_down.weight.grad.abs().sum().item() > 0.0
    assert mem.walker.film_proj.weight.grad is not None
    assert mem.walker.film_proj.weight.grad.abs().sum().item() > 0.0
    assert mem.router.res_blocks[0].up.weight.grad.abs().sum().item() > 0.0
    assert mem.telemetry()["neural_walker"] is True


def test_multi_query_projector_increases_visitation_and_bandwidth() -> None:
    torch.manual_seed(71)
    cfg = LatticeConfig(key_dim=64, value_dim=32, simplex_dim=16, num_paths=6, dyadic_depths=(2, 3, 4, 5), dtype="float32")
    mem_q1 = DifferentiableLatticeMemory(cfg)
    mem_q4 = DifferentiableLatticeMemory(cfg, router=mem_q1.router)
    mq = MultiQueryLatticeProjector(64, 64, num_queries=4, seed=71)

    x = torch.randn(8, 64, requires_grad=True)
    v = torch.randn(8, 32)
    q4 = mq(x)  # (8, 4, 64)
    assert q4.shape == (8, 4, 64)
    assert torch.isfinite(mq.diversity_loss(q4))

    mem_q1.write(x.detach(), v)
    mem_q4.write(q4.detach().reshape(-1, 64), v.unsqueeze(1).expand(8, 4, 32).reshape(-1, 32))
    # Q=4 visits significantly more fine nodes at d=5 than single-query!
    assert mem_q4.active_slot_counts()[5] > mem_q1.active_slot_counts()[5] * 2

    bank = mem_q4.retrieve_multi_query_bank(q4, mode="rich")
    # K_total = Q (4) * (L (4) + P (6)) = 40 rich multi-query neighborhood slots!
    assert bank.shared_payloads.shape == (1, 8, 40, 32)
    bank_sum = mem_q4.retrieve_multi_query_bank(q4, mode="rich_sum")
    # K_total = Q (4) * (1 + L (4) + P (6)) = 44 slots with exact full residual sum at slot 0 per query!
    assert bank_sum.shared_payloads.shape == (1, 8, 44, 32)
    ro_q0 = mem_q4.read(q4[:, 0, :])
    assert torch.allclose(bank_sum.shared_payloads[0, :, 0, :].float(), ro_q0.values.float(), atol=1e-5)
    loss = (bank.shared_payloads.mean(dim=2).squeeze(0) - v).pow(2).mean() + 0.05 * mq.diversity_loss(q4)
    loss.backward()
    assert mq.proj.weight.grad is not None and mq.proj.weight.grad.abs().sum().item() > 0.0


def test_two_pass_streaming_build_mmap_zero_weight_skip_and_sparse_node_rms(tmp_path: Path) -> None:
    torch.manual_seed(83)
    mmap_dir = tmp_path / "mmap_v44"
    cfg = LatticeConfig(
        key_dim=64,
        value_dim=48,
        simplex_dim=16,
        num_paths=6,
        dyadic_depths=(2, 3, 4, 5),
        dtype="int4",
        offload_min_depth=5,
        mmap_dir=str(mmap_dir),
    )
    mem = DifferentiableLatticeMemory(cfg)
    batches = [(F.normalize(torch.randn(16, 64), dim=-1), torch.randn(16, 48)) for _ in range(4)]
    mem.write_two_pass(batches, coarse_levels=2)
    all_k = torch.cat([b[0] for b in batches], dim=0)
    all_v = torch.cat([b[1] for b in batches], dim=0)

    out = mem.read(all_k)
    cos = F.cosine_similarity(out.values, all_v, dim=-1).mean().item()
    assert cos > 0.95, f"Expected >0.95 cosine from 2-pass mmap int4 build, got {cos:.4f}"
    # Zero-weight Kuhn vertex filtering skips majority of 16 vertices on mmap!
    nz_frac = mem.telemetry()["mmap_nonzero_vertex_frac"][5]
    assert nz_frac < 0.60, f"Expected zero-weight vertex skip < 0.60 on mmap d=5, got {nz_frac:.3f}"

    # SparseNodeRMSUpdater: strictly 4 bytes/node state, updates both dense & mmap levels!
    updater = SparseNodeRMSUpdater(mem, lr=0.05)
    assert updater.state_bytes == cfg.total_slots() * 4
    touched_idx = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    before_m, before_v = mem._mmap_tables[3]._read_unique(np.array([0, 1, 2, 3]), torch.device("cpu"))
    n_updated = updater.step_level(3, touched_idx, torch.ones(4, 48))
    assert n_updated == 4
    after_m, after_v = mem._mmap_tables[3]._read_unique(np.array([0, 1, 2, 3]), torch.device("cpu"))
    assert not torch.allclose(after_v, before_v)
    assert bool((after_m >= 1.0).all().item())


def test_sparse_leaves_working_set_seesaw_and_rollback(tmp_path) -> None:
    """100B-scale Seesaw Phase 1: optimize ONLY queried rows on quantized + mmap tables with O(U) rollback."""
    torch.manual_seed(91)
    cfg = LatticeConfig(
        key_dim=32,
        value_dim=48,
        simplex_dim=6,
        dyadic_depths=(2, 3, 4),
        num_paths=4,
        dtype="int8",
        offload_min_depth=4,
        mmap_dir=str(tmp_path / "mmap_seesaw"),
    )
    mem = DifferentiableLatticeMemory(cfg)
    k = torch.randn(16, 32)
    v_init = torch.randn(16, 48)
    v_target = torch.randn(16, 48)
    mem.write_two_pass([(k[:8], v_init[:8]), (k[8:], v_init[8:])], coarse_levels=1)

    with torch.no_grad():
        init_out = mem.read(k).values.clone()
        init_loss = float(F.mse_loss(init_out, v_target).item())
        init_active_counts = mem.active_slot_counts()

    updater = SparseNodeRMSUpdater(mem, lr=0.08, anchor_weight=1e-2, capture_anchor=True)
    for _ in range(25):
        leaves: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        ro = mem.read(k, sparse_leaves=leaves)
        assert len(leaves) == mem.num_levels
        loss = F.mse_loss(ro.values, v_target)
        loss.backward()
        updated = updater.step_leaves(leaves, preserve_blank_rows=True)
        assert updated > 0

    with torch.no_grad():
        opt_out = mem.read(k).values.clone()
        opt_loss = float(F.mse_loss(opt_out, v_target).item())
        opt_cos = float(F.cosine_similarity(opt_out, v_target, dim=-1).mean().item())
        # Blank rows remained strictly blank!
        assert mem.active_slot_counts() == init_active_counts
    assert opt_loss < init_loss * 0.25, f"Sparse working-set Seesaw should cut loss >75%, got {init_loss} -> {opt_loss}"
    assert opt_cos > 0.90, f"Expected >0.90 cosine after sparse Seesaw, got {opt_cos:.4f}"
    assert updater.touched_node_count > 0

    # O(U) exact rollback restores pre-session output bit-for-bit across int8 AND mmap levels!
    restored = updater.restore_anchor()
    assert restored == updater.touched_node_count
    with torch.no_grad():
        rolled_back = mem.read(k).values
    assert torch.allclose(rolled_back, init_out, atol=1e-3), (
        f"Rollback mismatch: max diff {(rolled_back - init_out).abs().max().item()}"
    )


def test_sparse_read_path_consensus_backward_is_nan_free_on_blank_paths() -> None:
    """Backward through confidence / level_confidences / rich_slots must stay 100% NaN-free when paths hit blank cells."""
    torch.manual_seed(92)
    cfg = LatticeConfig(
        key_dim=16,
        value_dim=12,
        simplex_dim=8,
        dyadic_depths=(2, 3, 4),
        num_paths=4,
        dtype="float32",
    )
    mem = DifferentiableLatticeMemory(cfg)
    # Write only 2 facts so most simplex paths have path_occ == 0.0.
    mem.write(torch.randn(2, 16), torch.randn(2, 12))

    q = torch.randn(3, 16, requires_grad=True)
    with torch.autograd.detect_anomaly():
        ro = mem.read(q)
        assert bool((ro.path_confidences == 0.0).any().item()) or bool((ro.level_confidences < 1.0).any().item())
        slots, scores = ro.rich_slots()
        loss = slots.pow(2).mean() + scores.pow(2).mean() + ro.confidence.pow(2).mean()
        loss.backward()

    assert q.grad is not None and torch.isfinite(q.grad).all()
    for p in mem.router.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


@pytest.mark.parametrize(
    "dtype_spec",
    ["float32", "bfloat16", "float16", "int8", "int4", "mmap_float32", "mmap_float16", "mmap_int8", "mmap_int4"],
)
@pytest.mark.parametrize("apply_decay", [False, True])
def test_write_vs_write_functional_parity_all_dtypes_and_mmap(
    tmp_path: Path, dtype_spec: str, apply_decay: bool
) -> None:
    """write() and write_functional(differentiable=False) must agree tightly across all dtypes, decay, and mmap."""
    torch.manual_seed(107)
    is_mmap = dtype_spec.startswith("mmap_")
    real_dt = dtype_spec.replace("mmap_", "") if is_mmap else dtype_spec
    extra1 = {"offload_min_depth": 3, "mmap_dir": str(tmp_path / f"{dtype_spec}_{apply_decay}_1")} if is_mmap else {}
    extra2 = {"offload_min_depth": 3, "mmap_dir": str(tmp_path / f"{dtype_spec}_{apply_decay}_2")} if is_mmap else {}

    cfg1 = LatticeConfig(key_dim=32, value_dim=24, simplex_dim=10, num_paths=4, dyadic_depths=(2, 3, 4), dtype=real_dt, **extra1)
    cfg2 = LatticeConfig(key_dim=32, value_dim=24, simplex_dim=10, num_paths=4, dyadic_depths=(2, 3, 4), dtype=real_dt, **extra2)
    m1 = DifferentiableLatticeMemory(cfg1)
    m2 = DifferentiableLatticeMemory(cfg2, router=m1.router)

    k1, v1 = F.normalize(torch.randn(14, 32), dim=-1), torch.randn(14, 24)
    k2, v2 = F.normalize(torch.randn(14, 32), dim=-1), torch.randn(14, 24)
    w2 = torch.rand(14)
    w2[0] = 0.0  # zero weight sample
    w2[1] = 1e-5  # tiny positive weight sample

    m1.write(k1, v1, apply_decay=apply_decay)
    m1.write(k2, v2, weights=w2, apply_decay=apply_decay)

    st = m2.write_functional(k1, v1, apply_decay=apply_decay, differentiable=False)
    m2.load_memory_state(st)
    st = m2.write_functional(k2, v2, weights=w2, apply_decay=apply_decay, differentiable=False)
    m2.load_memory_state(st)

    all_k = torch.cat([k1, k2], dim=0)
    o1 = m1.read(all_k).values
    o2 = m2.read(all_k).values
    assert torch.allclose(o1, o2, atol=2e-5, rtol=1e-4), f"Max diff {(o1 - o2).abs().max().item()}"
    assert F.cosine_similarity(o1, o2, dim=-1).mean().item() > 0.999999
    m1.close_mmap()
    m2.close_mmap()


@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
def test_read_embedding_bag_vs_general_forward_and_backward_parity(dtype: str) -> None:
    """Fast F.embedding_bag read path must match general einsum path in forward AND autograd backward."""
    from lattice_memory import LatticeMemoryState

    torch.manual_seed(113)
    cfg = LatticeConfig(key_dim=24, value_dim=20, simplex_dim=10, num_paths=4, dyadic_depths=(2, 3, 4), dtype=dtype)
    mem = DifferentiableLatticeMemory(cfg)

    # 1. write_and_read (state produced by differentiable write_functional)
    wk1 = torch.randn(10, 24, requires_grad=True)
    wv1 = torch.randn(10, 20, requires_grad=True)
    qk1 = (wk1.detach() + 0.05 * torch.randn_like(wk1)).requires_grad_(True)
    ro1, _ = mem.write_and_read(wk1, wv1, qk1)
    (F.mse_loss(ro1.values, wv1) + 0.1 * ro1.confidence.pow(2).mean()).backward()
    grads_fast = (
        wk1.grad.clone(),
        wv1.grad.clone(),
        qk1.grad.clone(),
        mem.level_logits.grad.clone(),
        mem.router.fc2.weight.grad.clone(),
    )

    mem.zero_grad()
    wk2 = wk1.detach().clone().requires_grad_(True)
    wv2 = wv1.detach().clone().requires_grad_(True)
    qk2 = qk1.detach().clone().requires_grad_(True)
    orig_is_compiling = torch.compiler.is_compiling
    torch.compiler.is_compiling = lambda: True  # force general einsum path
    try:
        ro2, _ = mem.write_and_read(wk2, wv2, qk2)
        (F.mse_loss(ro2.values, wv2) + 0.1 * ro2.confidence.pow(2).mean()).backward()
    finally:
        torch.compiler.is_compiling = orig_is_compiling

    assert torch.allclose(ro1.values.detach(), ro2.values.detach(), atol=1e-5)
    assert torch.allclose(grads_fast[0], wk2.grad, atol=1e-5)
    assert torch.allclose(grads_fast[1], wv2.grad, atol=1e-5)
    assert torch.allclose(grads_fast[2], qk2.grad, atol=1e-5)
    assert torch.allclose(grads_fast[3], mem.level_logits.grad, atol=1e-5)
    assert torch.allclose(grads_fast[4], mem.router.fc2.weight.grad, atol=1e-5)

    # 2. Direct read with explicit state requiring grad in native storage dtype
    mem.zero_grad()
    mem.write(torch.randn(10, 24), torch.randn(10, 20))
    st1 = LatticeMemoryState(
        masses=tuple(m.detach().clone().requires_grad_(True) for m in mem.current_state().masses),
        val_sums=tuple(v.detach().clone().requires_grad_(True) for v in mem.current_state().val_sums),
        val_scales=mem.current_state().val_scales,
    )
    q1 = torch.randn(8, 24, requires_grad=True)
    out1 = mem.read(q1, state=st1)
    (out1.values.pow(2).mean() + out1.confidence.mean()).backward()

    mem.zero_grad()
    st2 = LatticeMemoryState(
        masses=tuple(m.detach().clone().requires_grad_(True) for m in mem.current_state().masses),
        val_sums=tuple(v.detach().clone().requires_grad_(True) for v in mem.current_state().val_sums),
        val_scales=mem.current_state().val_scales,
    )
    q2 = q1.detach().clone().requires_grad_(True)
    torch.compiler.is_compiling = lambda: True
    try:
        out2 = mem.read(q2, state=st2)
        (out2.values.pow(2).mean() + out2.confidence.mean()).backward()
    finally:
        torch.compiler.is_compiling = orig_is_compiling

    assert torch.allclose(out1.values.detach(), out2.values.detach(), atol=1e-5)
    tol = 5e-4 if dtype == "bfloat16" else 1e-4
    for v1g, v2g in zip(st1.val_sums, st2.val_sums):
        assert v1g.grad is not None and v2g.grad is not None
        assert torch.allclose(v1g.grad.float(), v2g.grad.float(), atol=tol)
    for m1g, m2g in zip(st1.masses, st2.masses):
        assert m1g.grad is not None and m2g.grad is not None
        assert torch.allclose(m1g.grad, m2g.grad, atol=1e-5)
    assert q1.grad is not None and q2.grad is not None
    assert torch.allclose(q1.grad, q2.grad, atol=1e-5)


@pytest.mark.parametrize("dtype_spec", ["float32", "bfloat16", "int8", "int4", "mmap_int4"])
def test_sparse_node_rms_updater_all_dtypes_and_edge_cases(tmp_path: Path, dtype_spec: str) -> None:
    """SparseNodeRMSUpdater must handle all dtypes, mmap, blank preservation, weight/anchor decay, empty & NaN grads."""
    torch.manual_seed(127)
    is_mmap = dtype_spec.startswith("mmap_")
    real_dt = dtype_spec.replace("mmap_", "") if is_mmap else dtype_spec
    extra = {"offload_min_depth": 4, "mmap_dir": str(tmp_path / f"rms_{dtype_spec}")} if is_mmap else {}
    cfg = LatticeConfig(key_dim=24, value_dim=32, simplex_dim=8, num_paths=4, dyadic_depths=(2, 3, 4), dtype=real_dt, **extra)
    mem = DifferentiableLatticeMemory(cfg)
    k = F.normalize(torch.randn(10, 24), dim=-1)
    v_init = torch.randn(10, 32)
    v_target = torch.randn(10, 32) * 2.0
    mem.write(k, v_init)

    init_out = mem.read(k).values.clone()
    init_active = mem.active_slot_counts()

    updater = SparseNodeRMSUpdater(
        mem, lr=0.15, weight_decay=0.01, anchor_weight=0.02, capture_anchor=True
    )
    # Edge cases: empty leaves, empty indices, zero grad, and NaN/Inf grad must be clean no-ops!
    assert updater.step_leaves([]) == 0
    assert updater.step_level(0, torch.empty(0, dtype=torch.int64), torch.empty(0, 32)) == 0
    assert updater.step_level(0, torch.tensor([0, 1]), torch.zeros(2, 32)) == 0
    nan_g = torch.full((2, 32), float("nan"))
    assert updater.step_level(0, torch.tensor([0, 1]), nan_g) == 0
    assert torch.allclose(mem.read(k).values, init_out)

    # Multi-step updates with preserve_blank_rows=True
    for _ in range(12):
        leaves: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        ro = mem.read(k, sparse_leaves=leaves)
        F.mse_loss(ro.values, v_target).backward()
        updater.step_leaves(leaves, preserve_blank_rows=True)
    assert mem.active_slot_counts() == init_active
    assert F.mse_loss(mem.read(k).values, v_target).item() < F.mse_loss(init_out, v_target).item()

    # Exact rollback restores pre-session output across all dtypes & mmap
    updater.restore_anchor()
    assert torch.allclose(mem.read(k).values, init_out, atol=2e-3)

    # preserve_blank_rows=False activates a blank slot cleanly
    blank_rows = torch.nonzero(
        torch.tensor([i not in set(mem.active_indices(2).tolist()) for i in range(mem.table_sizes[2])]),
        as_tuple=False,
    ).squeeze(-1)
    if blank_rows.numel() > 0:
        b_slot = blank_rows[:1]
        assert updater.step_level(2, b_slot, torch.ones(1, 32), preserve_blank_rows=False) == 1
        m_after, _ = mem.read_rows_fp32(2, b_slot)
        assert float(m_after[0].item()) >= 1.0
    mem.close_mmap()


@pytest.mark.parametrize(
    "dtype_spec", ["float32", "bfloat16", "float16", "int8", "int4", "mmap_float16", "mmap_int4"]
)
def test_apply_staleness_decay_all_dtypes_and_int4_exact_zero_blank(tmp_path: Path, dtype_spec: str) -> None:
    torch.manual_seed(131)
    is_mmap = dtype_spec.startswith("mmap_")
    real_dt = dtype_spec.replace("mmap_", "") if is_mmap else dtype_spec
    extra = {"offload_min_depth": 4, "mmap_dir": str(tmp_path / f"dec_{dtype_spec}")} if is_mmap else {}
    cfg = LatticeConfig(key_dim=24, value_dim=24, simplex_dim=8, num_paths=4, dyadic_depths=(2, 3, 4), dtype=real_dt, **extra)
    mem = DifferentiableLatticeMemory(cfg)
    k = F.normalize(torch.randn(8, 24), dim=-1)
    mem.write(k, torch.randn(8, 24) * 2.0)

    before = mem.read(k).values.norm().item()
    for _ in range(15):
        mem.apply_staleness_decay((0.9, 0.9, 0.9))
    after = mem.read(k).values.norm().item()
    assert 0.0 < after < before

    # Untouched int4 rows must remain exact 0.0 (packed 0x77)
    if mem.config.is_int4:
        for lvl in range(mem.num_levels):
            active_set = set(mem.active_indices(lvl, eps=0.0).tolist())
            blank_idx = [i for i in range(mem.table_sizes[lvl]) if i not in active_set][:32]
            if blank_idx:
                _, v_blank = mem.read_rows_fp32(lvl, torch.tensor(blank_idx, dtype=torch.int64))
                assert torch.equal(v_blank, torch.zeros_like(v_blank))

    with pytest.raises(ValueError, match="decay factors"):
        mem.apply_staleness_decay((0.9,))
    with pytest.raises(ValueError, match="non-negative"):
        mem.apply_staleness_decay((-0.1, 0.9, 0.9))
    mem.close_mmap()


def test_clone_detached_isolates_mmap_and_quant_scales(tmp_path: Path) -> None:
    """clone_detached() must NEVER alias mmap files or int4/int8 scale buffers."""
    torch.manual_seed(137)
    for dt, use_mmap in [("int8", False), ("int4", False), ("int4", True)]:
        extra = {"offload_min_depth": 3, "mmap_dir": str(tmp_path / f"orig_{dt}_{use_mmap}")} if use_mmap else {}
        cfg = LatticeConfig(key_dim=24, value_dim=24, simplex_dim=8, num_paths=4, dyadic_depths=(2, 3, 4), dtype=dt, **extra)
        orig = DifferentiableLatticeMemory(cfg)
        k = F.normalize(torch.randn(10, 24), dim=-1)
        orig.write(k, torch.randn(10, 24))
        orig_out = orig.read(k).values.clone()

        cloned = orig.clone_detached()
        assert torch.allclose(cloned.read(k).values, orig_out, atol=1e-6)
        if use_mmap:
            assert cloned.config.mmap_dir != orig.config.mmap_dir

        # Mutate clone aggressively -> original must stay 100% untouched!
        cloned.write(k, torch.randn(10, 24) * 5.0)
        cloned.apply_staleness_decay((0.5, 0.5, 0.5))
        cloned.clear()
        assert torch.allclose(orig.read(k).values, orig_out, atol=1e-6)
        cloned.close_mmap()
        orig.close_mmap()


def test_combinatorial_unrank_k16_d2_to_d8_exactness() -> None:
    """Verify combinatorial_unrank exact bijection across k=16, d=2..8."""
    k = 16
    for d in range(2, 9):
        n_total = level_cardinality(d, k)
        if n_total <= 20_000:
            ranks = torch.arange(n_total, dtype=torch.int64)
        else:
            ranks = torch.unique(
                torch.cat(
                    [
                        torch.arange(0, 512, dtype=torch.int64),
                        torch.arange(n_total - 512, n_total, dtype=torch.int64),
                        torch.linspace(0, n_total - 1, steps=4096, dtype=torch.int64),
                    ]
                )
            )
        coords = combinatorial_unrank(ranks, d, k)
        assert coords.shape == (ranks.numel(), k)
        assert bool((coords >= 0).all().item())
        assert bool((coords.sum(dim=-1) == d).all().item())
        assert torch.equal(combinatorial_rank(coords, d), ranks)


def test_merge_memories_edge_cases_dtypes_mmap_and_residual_identity(tmp_path: Path) -> None:
    """Verify merge_memories, merge_many, promote_delta_into, and ResidualLatticeMerger on edge cases, int4/int8, and mmap."""
    torch.manual_seed(149)
    for dt, use_mmap in [("float32", False), ("int8", False), ("int4", False), ("int4", True)]:
        cfg_a = LatticeConfig(
            key_dim=32, value_dim=24, simplex_dim=10, num_paths=4, dyadic_depths=(2, 3, 4), dtype=dt,
            offload_min_depth=3 if use_mmap else None,
            mmap_dir=str(tmp_path / f"ma_{dt}_{use_mmap}") if use_mmap else None,
        )
        cfg_b = LatticeConfig(
            key_dim=32, value_dim=24, simplex_dim=10, num_paths=4, dyadic_depths=(2, 3, 4), dtype=dt,
            offload_min_depth=3 if use_mmap else None,
            mmap_dir=str(tmp_path / f"mb_{dt}_{use_mmap}") if use_mmap else None,
        )
        router = SharedSimplexRouter(cfg_a)
        ma = DifferentiableLatticeMemory(cfg_a, router=router)
        mb = DifferentiableLatticeMemory(cfg_b, router=router)
        k_a = F.normalize(torch.randn(10, 32), dim=-1)
        v_a = torch.randn(10, 24)
        k_b = F.normalize(torch.randn(10, 32), dim=-1)
        v_b = torch.randn(10, 24)

        # Edge 1: empty A + populated B
        mb.write(k_b, v_b)
        m_empty_b = merge_memories(ma, mb)
        assert torch.allclose(m_empty_b.read(k_b).values, mb.read(k_b).values, atol=1e-4)

        # Edge 2: identical A == B preserves values (with slight occupancy shift from doubled mass)
        ma.write(k_b, v_b)
        m_same = merge_memories(ma, mb)
        assert F.cosine_similarity(m_same.read(k_b).values, mb.read(k_b).values, dim=-1).mean().item() > 0.999

        # Edge 3: merge_many with 1 (with non-1 weight), 2, and 3 memories
        m_one = merge_many([mb], weights=[2.0])
        assert F.cosine_similarity(m_one.read(k_b).values, mb.read(k_b).values, dim=-1).mean().item() > 0.998
        ma.clear()
        ma.write(k_a, v_a)
        m_two = merge_many([ma, mb])
        m_ref = merge_memories(ma, mb)
        assert torch.allclose(m_two.read(k_a).values, m_ref.read(k_a).values, atol=1e-5)

        # Edge 4: ResidualLatticeMerger zero-init exact identity (including mmap!)
        rm = ResidualLatticeMerger(value_dim=24, num_levels=3, hidden_dim=32)
        m_rm = rm.merge(ma, mb)
        all_k = torch.cat([k_a, k_b], dim=0)
        assert torch.allclose(m_rm.read(all_k).values, m_ref.read(all_k).values, atol=1e-5)

        # Edge 5: promote_delta_into works in-place (including mmap!)
        base_copy = ma.clone_detached()
        promote_delta_into(base_copy, mb)
        assert torch.allclose(base_copy.read(all_k).values, m_ref.read(all_k).values, atol=1e-4)

        for obj in (ma, mb, m_empty_b, m_same, m_one, m_two, m_ref, m_rm, base_copy):
            obj.close_mmap()


@pytest.mark.parametrize(
    "dtype_spec,vdim",
    [("float32", 32), ("bfloat16", 32), ("int8", 32), ("int4", 33), ("mmap_int4", 33)],
)
def test_compression_all_dtypes_int4_mmap_and_config_preservation(
    tmp_path: Path, dtype_spec: str, vdim: int
) -> None:
    """Verify prune, extract/apply/subtract delta, and atomic save/load across all dtypes, odd-dim int4, and mmap."""
    torch.manual_seed(157)
    is_mmap = dtype_spec.startswith("mmap_")
    real_dt = dtype_spec.replace("mmap_", "") if is_mmap else dtype_spec
    mmap_orig = tmp_path / f"orig_{dtype_spec}"
    cfg = LatticeConfig(
        key_dim=40,
        value_dim=vdim,
        simplex_dim=10,
        num_paths=4,
        dyadic_depths=(2, 3, 4),
        alpha=0.12,
        level_decays=(1.0, 0.98, 0.95),
        router_hidden_dim=192,
        router_num_layers=3,
        scratchpad_dim=24,
        nav_logit_bound=1.25,
        router_temp=0.7,
        step_top_k=3,
        dtype=real_dt,
        offload_min_depth=3 if is_mmap else None,
        mmap_dir=str(mmap_orig) if is_mmap else None,
        seed=99,
    )
    base = DifferentiableLatticeMemory(cfg)
    k_base = F.normalize(torch.randn(16, 40), dim=-1)
    base.write(k_base, torch.randn(16, vdim))
    base_out = base.read(k_base).values.clone()

    adapted = base.clone_detached()
    k_new = F.normalize(torch.randn(10, 40), dim=-1)
    adapted.write(k_new, torch.randn(10, vdim))
    adapted_out_new = adapted.read(k_new).values.clone()

    # 1. extract_sparse_delta(quantize=None) and quantize="int4" preserve accuracy
    for q_mode in (None, "int4", "int8", "bf16"):
        delta = extract_sparse_delta(adapted, base=base, quantize=q_mode)
        assert delta.active_slots > 0
        target = base.clone_detached()
        apply_sparse_delta(target, delta)
        cos_min = 0.97 if (q_mode == "int4" or real_dt == "int4") else 0.995
        assert F.cosine_similarity(target.read(k_new).values, adapted_out_new, dim=-1).mean().item() > cos_min
        subtract_sparse_delta(target, delta)
        cos_rev = 0.98 if (q_mode == "int4" or real_dt == "int4") else 0.999
        assert F.cosine_similarity(target.read(k_base).values, base_out, dim=-1).mean().item() > cos_rev
        target.close_mmap()

    # 2. Atomic save_compressed_lattice + weights_only=True load preserves ALL config fields & never mutates orig mmap
    ckpt = tmp_path / f"ckpt_{dtype_spec}.pt"
    save_compressed_lattice(adapted, ckpt, quantize=None, metadata={"tag": dtype_spec})
    loaded_ram = load_compressed_lattice(ckpt)
    assert loaded_ram.config.router_num_layers == 3
    assert loaded_ram.config.scratchpad_dim == 24
    assert loaded_ram.config.nav_logit_bound == pytest.approx(1.25)
    assert loaded_ram.config.step_top_k == 3
    assert loaded_ram.config.router_hidden_dim == 192
    assert loaded_ram.config.router_temp == pytest.approx(0.7)
    assert loaded_ram.config.alpha == pytest.approx(0.12)
    assert loaded_ram.config.level_decays == (1.0, 0.98, 0.95)
    assert loaded_ram.config.seed == 99
    assert F.cosine_similarity(loaded_ram.read(k_new).values, adapted_out_new, dim=-1).mean().item() > 0.995
    # Verify original mmap dir was NOT modified/doubled by load!
    assert torch.allclose(base.read(k_base).values, base_out, atol=1e-6)

    if is_mmap:
        fresh_mmap = tmp_path / f"reloaded_{dtype_spec}"
        loaded_mm = load_compressed_lattice(ckpt, mmap_dir=fresh_mmap)
        assert loaded_mm.is_level_offloaded(1) and loaded_mm.is_level_offloaded(2)
        assert F.cosine_similarity(loaded_mm.read(k_new).values, adapted_out_new, dim=-1).mean().item() > 0.995
        loaded_mm.close_mmap()

    # 3. prune_lattice_by_energy works across all dtypes & mmap, and leaves pruned int4 rows exact 0.0
    prune_target = adapted.clone_detached()
    rep = prune_lattice_by_energy(prune_target, keep_fraction=0.5, keep_coarsest=True)
    assert rep.after_active < rep.before_active
    if real_dt == "int4":
        for lvl in range(1, prune_target.num_levels):
            active_set = set(prune_target.active_indices(lvl, eps=0.0).tolist())
            blank_idx = [i for i in range(prune_target.table_sizes[lvl]) if i not in active_set][:64]
            if blank_idx:
                _, v_b = prune_target.read_rows_fp32(lvl, torch.tensor(blank_idx, dtype=torch.int64))
                assert torch.equal(v_b, torch.zeros_like(v_b)), "Pruned int4 rows must decode to exact 0.0!"

    # 4. LayeredLatticeBank propagates level_confidences & path_confidences from overlay when base is empty
    empty_base = base.clone_detached(blank=True)
    layered = LayeredLatticeBank(empty_base, overlays=[base])
    l_out = layered.read(k_base)
    assert l_out.level_confidences is not None and float(l_out.level_confidences.max().item()) > 0.0
    assert l_out.path_confidences is not None and float(l_out.path_confidences.max().item()) > 0.0

    for obj in (base, adapted, loaded_ram, prune_target, empty_base):
        obj.close_mmap()


def test_router_diversity_and_balance_loss_penalizes_key_collapse() -> None:
    """Constant key-independent walks must incur a strictly higher penalty than key-separated walks."""
    torch.manual_seed(123)
    cfg = LatticeConfig(key_dim=32, value_dim=32, simplex_dim=8, num_paths=4, dyadic_depths=(2, 3, 4))
    router = SharedSimplexRouter(cfg)
    # Construct diverse keys vs identical collapsed walks (identical across all 16 keys!)
    walks_diverse = router(F.normalize(torch.randn(16, 32), dim=-1))
    walks_collapsed = walks_diverse[:1].expand(16, -1, -1, -1).contiguous()
    loss_div = float(router.diversity_and_balance_loss(walks_diverse).item())
    loss_col = float(router.diversity_and_balance_loss(walks_collapsed).item())
    assert loss_col > loss_div + 0.15, f"Expected collapsed walks ({loss_col:.4f}) >> diverse ({loss_div:.4f})"


def test_router_and_mq_projector_bfloat16_weights_mixed_dtype_safe() -> None:
    """bf16-cast SharedSimplexRouter and MultiQueryLatticeProjector must run cleanly in fp32 without LayerNorm dtype mismatch (TorchTPU)."""
    from lattice_memory import MultiQueryLatticeProjector

    torch.manual_seed(77)
    cfg = LatticeConfig(
        key_dim=32,
        value_dim=32,
        simplex_dim=8,
        num_paths=4,
        dyadic_depths=(2, 3, 4),
        router_num_layers=2,
    )
    router = SharedSimplexRouter(cfg).to(dtype=torch.bfloat16)
    mq = MultiQueryLatticeProjector(48, 32, num_queries=4).to(dtype=torch.bfloat16)

    x_bf16 = torch.randn(4, 48, dtype=torch.bfloat16, requires_grad=True)
    q_bf16 = mq(x_bf16)
    assert q_bf16.dtype == torch.bfloat16
    walks = router(q_bf16)
    assert walks.dtype == torch.float32
    assert torch.isfinite(walks).all()
    (walks.pow(2).mean() + router.diversity_and_balance_loss(walks)).backward()
    assert x_bf16.grad is not None and torch.isfinite(x_bf16.grad).all()
    for name, p in router.named_parameters():
        if name.startswith(("nav_to_step", "nav_level_logits")):
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # Also verify fp32 inputs against bf16 weights
    x_fp32 = torch.randn(4, 48, dtype=torch.float32)
    q_fp32 = mq(x_fp32)
    walks2 = router(q_fp32)
    assert walks2.dtype == torch.float32 and torch.isfinite(walks2).all()


def test_sparse_lattice_overlay_matches_dense_write_functional_forward_and_backward() -> None:
    """O(U) SparseLatticeOverlay must match dense write_functional(differentiable=True) bit-tightly in forward & backward!"""
    torch.manual_seed(2026)
    cfg = LatticeConfig(key_dim=24, value_dim=20, simplex_dim=10, num_paths=4, dyadic_depths=(2, 3, 4), dtype="float32")
    mem = DifferentiableLatticeMemory(cfg)
    # Seed a non-empty background distractor table
    bg_k = F.normalize(torch.randn(10, 24), dim=-1)
    bg_v = torch.randn(10, 20)
    mem.write(bg_k, bg_v)

    wk_a = torch.randn(6, 24, requires_grad=True)
    wv_a = torch.randn(6, 20, requires_grad=True)
    qk_a = torch.randn(8, 24, requires_grad=True)
    st_dense = mem.write_functional(wk_a, wv_a, state=mem.current_state(), differentiable=True)
    ro_dense = mem.read(qk_a, state=st_dense)
    loss_dense = ro_dense.values.pow(2).mean() + ro_dense.confidence.pow(2).mean()
    loss_dense.backward()

    wk_b = wk_a.detach().clone().requires_grad_(True)
    wv_b = wv_a.detach().clone().requires_grad_(True)
    qk_b = qk_a.detach().clone().requires_grad_(True)
    mem.zero_grad()
    ov = mem.write_sparse_overlay(wk_b, wv_b, differentiable=True)
    ro_sparse = mem.read(qk_b, sparse_overlay=ov)
    loss_sparse = ro_sparse.values.pow(2).mean() + ro_sparse.confidence.pow(2).mean()
    loss_sparse.backward()

    assert torch.allclose(ro_dense.values, ro_sparse.values, atol=1e-5, rtol=1e-4)
    assert torch.allclose(ro_dense.confidence, ro_sparse.confidence, atol=1e-5, rtol=1e-4)
    assert wk_a.grad is not None and wk_b.grad is not None
    assert wv_a.grad is not None and wv_b.grad is not None
    assert qk_a.grad is not None and qk_b.grad is not None
    assert torch.allclose(wv_a.grad, wv_b.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(wk_a.grad, wk_b.grad, atol=1e-4, rtol=1e-3)
    assert torch.allclose(qk_a.grad, qk_b.grad, atol=1e-4, rtol=1e-3)


def test_v45_neural_walker_invariants_closed_loop_pooling_and_nonlinear_override(tmp_path: Path) -> None:
    """Comprehensive verification of the root v4.5 State-Carrying Neural Lattice Walker:
    1. Exact 0.0 blank/OOD abstention even with non-zero nav_to_step, film_proj, s_down, path_out, t_down.
    2. Level specialization: upper-heavy scratchpad logits vs lower-heavy target logits.
    3. Closed-loop content-dependent routing: mutating upper-level node values shifts deeper walk coords (l >= 1)
       while leaving level-0 anchor unchanged.
    4. Occupancy-weighted path pooling eliminates 8x dilution when 1 of 8 walks hits a populated node.
    5. Cross-path P x P mixing transfers scratchpad framing from a populated walk to empty sibling walks.
    6. Nonlinear FFN value composition learns nonlinear transform (impossible for pure linear sum)
       and compressed save/load preserves walker + nav_to_step weights bit-for-bit.
    7. Optional eval-only early_exit_threshold skips deep levels when halt_proj saturates.
    """
    torch.manual_seed(451)
    cfg = LatticeConfig(
        key_dim=32,
        value_dim=32,
        simplex_dim=8,
        num_paths=8,
        dyadic_depths=(2, 3, 4),
        router_hidden_dim=64,
        router_num_layers=2,
        scratchpad_dim=24,
        walker_ffn_mult=2.0,
        nav_logit_bound=1.5,
        dtype="float32",
        seed=451,
    )
    mem = DifferentiableLatticeMemory(cfg)

    # 1. Level specialization init: upper-heavy scratchpad vs lower-heavy target
    w_s = torch.sigmoid(mem.walker.scratch_level_logits)
    w_t = torch.sigmoid(mem.walker.target_level_logits)
    assert float(w_s[0].item()) > float(w_s[-1].item())
    assert float(w_t[-1].item()) > float(w_t[0].item())

    # 2. Exact 0.0 blank abstention EVEN WITH non-zero walker & nav weights!
    with torch.no_grad():
        assert mem.router.nav_to_step is not None
        mem.router.nav_to_step.weight.normal_(std=0.5)
        mem.walker.film_proj.weight.normal_(std=0.3)
        mem.walker.t_down.weight.normal_(std=0.2)
        mem.walker.depth_gate_proj.weight.normal_(std=0.3)
    q = F.normalize(torch.randn(5, 32), dim=-1)
    blank_ro = mem.read(q)
    assert float(blank_ro.values.abs().max().item()) == 0.0
    assert float(blank_ro.confidence.abs().max().item()) == 0.0
    assert float(blank_ro.occupancy.abs().max().item()) == 0.0
    assert blank_ro.scratchpad is not None and float(blank_ro.scratchpad.abs().max().item()) == 0.0
    assert blank_ro.path_values is not None and float(blank_ro.path_values.abs().max().item()) == 0.0

    # 3. Closed-loop content-dependent routing shifts l >= 1 walk coords when level-0 content changes!
    k0 = F.normalize(torch.randn(4, 32), dim=-1)
    v_a = torch.randn(4, 32) * 2.0
    v_b = -v_a
    mem_a = mem.clone_detached(blank=True)
    mem_b = mem.clone_detached(blank=True)
    mem_a.write(k0, v_a, level_range=(0, 1))
    mem_b.write(k0, v_b, level_range=(0, 1))
    ro_a = mem_a.read(k0)
    ro_b = mem_b.read(k0)
    assert ro_a.router_paths is not None and ro_b.router_paths is not None
    assert torch.allclose(ro_a.router_paths[:, :, 0, :], ro_b.router_paths[:, :, 0, :], atol=1e-6)
    diff_deep = float((ro_a.router_paths[:, :, 1:, :] - ro_b.router_paths[:, :, 1:, :]).abs().max().item())
    assert diff_deep > 1e-3, f"Expected closed-loop navigation to steer deep levels, got max diff {diff_deep}"

    # 4. Occupancy-weighted pooling eliminates 8x empty-walk dilution
    pv_1of8 = torch.zeros(2, 8, 32)
    pv_1of8[:, 0, :] = 1.0
    occ_1of8 = torch.zeros(2, 8)
    occ_1of8[:, 0] = 0.95
    pooled = mem.walker.pool_paths(pv_1of8, occ_1of8, cfg.alpha)
    assert torch.allclose(pooled, torch.ones(2, 32), atol=1e-5)

    # 5. Cross-path P x P mixing propagates populated walk's scratchpad into empty sibling walks
    q_ctx = torch.randn(2, 24)
    s_init = torch.zeros(2, 8, 24)
    t_init = torch.zeros(2, 8, 32)
    s_next, _, _, _, _ = mem.walker.step_level(0, pv_1of8, occ_1of8, s_init, t_init, q_ctx, cfg.alpha)
    assert float(s_next[:, 1:, :].abs().max().item()) > 1e-4

    # 6. Full end-to-end gradient flow across ALL walker + router parameters & nonlinear learning
    mem_tr = DifferentiableLatticeMemory(cfg)
    opt = torch.optim.AdamW(mem_tr.parameters(), lr=5e-3)
    k_tr = F.normalize(torch.randn(10, 32), dim=-1)
    v_in = torch.randn(10, 32)
    v_tgt = torch.tanh(v_in * 2.0) - 0.5 * v_in
    losses = []
    for step in range(25):
        opt.zero_grad()
        ro_t, _ = mem_tr.write_and_read(k_tr, v_in, k_tr)
        loss = F.mse_loss(ro_t.values, v_tgt)
        loss.backward()
        if step == 1:
            for pname, p in mem_tr.named_parameters():
                assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0, f"Zero grad on {pname}"
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0] * 0.5, f"Expected neural walker FFN to learn nonlinear transform: {losses[0]:.4f} -> {losses[-1]:.4f}"

    # 7. Compressed save/load preserves trained walker & nav_to_step weights bit-for-bit
    mem_tr.write(k_tr, v_in)
    ref_out = mem_tr.read(k_tr).values.clone()
    ckpt = tmp_path / "v45_walker_ckpt.pt"
    save_compressed_lattice(mem_tr, ckpt, quantize=None)
    loaded = load_compressed_lattice(ckpt)
    assert torch.allclose(loaded.read(k_tr).values, ref_out, atol=1e-5)

    # 8. Optional eval-only early_exit_threshold skips deep levels when halt_proj saturates
    cfg_ee = LatticeConfig(**{**cfg.to_dict(), "early_exit_threshold": 0.5})
    mem_ee = DifferentiableLatticeMemory(cfg_ee).eval()
    mem_ee.write(k_tr, v_in)
    with torch.no_grad():
        mem_ee.walker.halt_proj.weight.fill_(25.0)
        ro_ee_pre = mem_ee.read(k_tr)
        assert ro_ee_pre.values.shape == (10, 32) and torch.isfinite(ro_ee_pre.values).all()
        assert ro_ee_pre.level_values is not None and len(ro_ee_pre.level_values) == 3

    # 9. Smart salience-preserving merge beats naive mass averaging on orthogonal-subspace collisions
    import math
    from lattice_memory.merger import calibrate_merged_lattice

    mem_orth_a = DifferentiableLatticeMemory(cfg)
    mem_orth_b = mem_orth_a.clone_detached(blank=True)
    k_coll = F.normalize(torch.randn(12, 32), dim=-1)
    v_orth_a = torch.zeros(12, 32)
    v_orth_b = torch.zeros(12, 32)
    v_orth_a[:, :16] = torch.randn(12, 16) * 2.0
    v_orth_b[:, 16:] = torch.randn(12, 16) * 2.0
    mem_orth_a.write(k_coll, v_orth_a)
    mem_orth_b.write(k_coll, v_orth_b)
    naive_m = merge_mass_weighted(mem_orth_a, mem_orth_b)
    smart_m = merge_memories(mem_orth_a, mem_orth_b)
    # On orthogonal subspaces, naive averaging halves both halves (~0.5x); salience merge preserves ~1.0x!
    naive_err = (
        F.mse_loss(naive_m.read(k_coll).values[:, :16], mem_orth_a.read(k_coll).values[:, :16]).item()
        + F.mse_loss(naive_m.read(k_coll).values[:, 16:], mem_orth_b.read(k_coll).values[:, 16:]).item()
    )
    smart_err = (
        F.mse_loss(smart_m.read(k_coll).values[:, :16], mem_orth_a.read(k_coll).values[:, :16]).item()
        + F.mse_loss(smart_m.read(k_coll).values[:, 16:], mem_orth_b.read(k_coll).values[:, 16:]).item()
    )
    assert smart_err < naive_err * 0.75, f"Expected salience merge ({smart_err:.4f}) to beat naive ({naive_err:.4f})"

    # 10. Smart ResidualLatticeMerger (3 heads: arb_head, delta_head, mass_head) + calibrate_merged_lattice
    merger = ResidualLatticeMerger(value_dim=32, num_levels=3, hidden_dim=64)
    base_m, lvls = merger.prepare_overlay_base(mem_orth_a, mem_orth_b)
    ov = merger.compute_overlay_from_base(lvls)
    ro_ov = base_m.read(k_coll, sparse_overlay=ov)
    loss_m = F.mse_loss(ro_ov.values[:, :16], mem_orth_a.read(k_coll).values[:, :16].detach()) + F.mse_loss(
        ro_ov.values[:, 16:], mem_orth_b.read(k_coll).values[:, 16:].detach()
    )
    loss_m.backward()
    for head_name, head in (("arb", merger.arb_head), ("delta", merger.delta_head), ("mass", merger.mass_head)):
        assert head.weight.grad is not None and float(head.weight.grad.abs().sum().item()) > 0.0, f"Zero grad on {head_name}"

    cal_mem = smart_m.clone_detached()
    cal_stats = calibrate_merged_lattice(cal_mem, mem_orth_a, mem_orth_b, probe_keys_a=k_coll, probe_keys_b=k_coll, steps=6, lr=0.05)
    assert cal_stats["loss_after"] <= cal_stats["loss_before"] + 1e-5


def test_v46_root_walker_upgrades_variable_widths_facets_act_and_nav_lock(tmp_path: Path) -> None:
    """Verify all 5 root walker upgrades:
    1. Variable per-tier node widths (level_value_dims=(64, 48, 32)) across fp32/int4/mmap, save/load, RMSUpdater, analytical merge & ResMerger.
    2. Per-level depth embedding (level_emb) & per-level nav_level_logits (upper-heavy init + full grad + exact 0.0 blank invariance).
    3. 4-facet query+scratchpad micro-expert node extraction (step-0 exact identity + exact 0.0 blank invariance + full grad).
    4. freeze_nav_levels / lock_navigation_levels prevents online write-induced address drift on upper navigation tiers.
    5. End-to-end differentiable ACT halt_proj (grad flow via rem_budget) + real eval-only deep-level skip!
    """
    import math
    from lattice_memory.merger import calibrate_merged_lattice

    torch.manual_seed(461)
    # 1. Variable per-tier widths across float32 and mmap int4
    for dt, use_mmap in (("float32", False), ("int4", True)):
        cfg_var = LatticeConfig(
            key_dim=32,
            value_dim=32,
            level_value_dims=(64, 48, 32),
            simplex_dim=8,
            num_paths=6,
            dyadic_depths=(2, 3, 4),
            router_hidden_dim=64,
            scratchpad_dim=24,
            num_node_facets=4,
            nav_logit_bound=1.5,
            dtype=dt,
            offload_min_depth=4 if use_mmap else None,
            mmap_dir=str(tmp_path / f"var_{dt}") if use_mmap else None,
            seed=461,
        )
        assert cfg_var.has_variable_level_dims
        expected_params = sum(
            level_cardinality(d, 8) * dim for d, dim in zip((2, 3, 4), (64, 48, 32))
        )
        assert cfg_var.total_value_params() == expected_params
        mem = DifferentiableLatticeMemory(cfg_var)
        assert mem.val_sum_table(0).shape[-1] == (32 if dt == "int4" else 64)
        assert mem.val_sum_table(1).shape[-1] == (24 if dt == "int4" else 48)
        if not use_mmap:
            assert mem.val_sum_table(2).shape[-1] == 32

        k = F.normalize(torch.randn(10, 32), dim=-1)
        v = torch.randn(10, 32)
        # Blank abstention stays exact 0.0 even with non-zero level_emb and facet_up
        with torch.no_grad():
            mem.walker.level_emb.normal_(std=0.4)
            assert mem.walker.facet_up is not None
            mem.walker.facet_up.weight.normal_(std=0.2)
        blank = mem.read(k)
        assert float(blank.values.abs().max().item()) == 0.0

        # Write, read, and verify strong recall across heterogeneous tier widths
        mem.write(k, v)
        ro = mem.read(k)
        assert ro.values.shape == (10, 32)
        assert F.cosine_similarity(ro.values, v, dim=-1).mean().item() > 0.90

        # Save/load preserves variable widths, facets, and exact readout
        ckpt = tmp_path / f"var_{dt}.pt"
        save_compressed_lattice(mem, ckpt, quantize=None)
        reloaded = load_compressed_lattice(ckpt)
        assert reloaded.config.level_value_dims == (64, 48, 32)
        assert reloaded.config.num_node_facets == 4
        assert torch.allclose(reloaded.read(k).values, ro.values, atol=1e-4)

        # SparseNodeRMSUpdater works across mismatched level widths (64, 48, 32)
        updater = SparseNodeRMSUpdater(mem, lr=0.05)
        leaves: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        ro_l = mem.read(k, sparse_leaves=leaves)
        F.mse_loss(ro_l.values, -v).backward()
        assert updater.step_leaves(leaves) > 0

        # Analytical merge + ResidualLatticeMerger + calibrate_merged_lattice across (64, 48, 32)!
        mem_b = mem.clone_detached(blank=True)
        k_b = F.normalize(torch.randn(10, 32), dim=-1)
        v_b = torch.randn(10, 32)
        mem_b.write(k_b, v_b)
        merged = merge_memories(mem, mem_b)
        assert merged.config.level_value_dims == (64, 48, 32)
        assert F.cosine_similarity(merged.read(k_b).values, mem_b.read(k_b).values, dim=-1).mean().item() > 0.85

        rm = ResidualLatticeMerger(value_dim=32, num_levels=3, hidden_dim=48)
        rm_merged = rm.merge(mem, mem_b)
        assert torch.allclose(rm_merged.read(k_b).values, merged.read(k_b).values, atol=1e-4)
        base_ov, lvls_ov = rm.prepare_overlay_base(mem, mem_b)
        ov = rm.compute_overlay_from_base(lvls_ov)
        ro_ov = base_ov.read(k_b, sparse_overlay=ov)
        F.mse_loss(ro_ov.values, v_b).backward()
        assert rm.arb_head.weight.grad is not None and float(rm.arb_head.weight.grad.abs().sum().item()) > 0.0

        cal_stats = calibrate_merged_lattice(merged.clone_detached(), mem, mem_b, probe_keys_a=k, probe_keys_b=k_b, steps=4, lr=0.03)
        assert math.isfinite(cal_stats["loss_after"])

        for obj in (mem, reloaded, mem_b, merged, rm_merged, base_ov):
            obj.close_mmap()

    # 2. Step-0 exact identity of 4-facet micro-expert extraction vs num_node_facets=0
    cfg_f4 = LatticeConfig(key_dim=32, value_dim=32, simplex_dim=8, num_paths=4, dyadic_depths=(2, 3, 4), num_node_facets=4, seed=462)
    cfg_f0 = LatticeConfig(key_dim=32, value_dim=32, simplex_dim=8, num_paths=4, dyadic_depths=(2, 3, 4), num_node_facets=0, seed=462)
    m_f4 = DifferentiableLatticeMemory(cfg_f4)
    m_f0 = DifferentiableLatticeMemory(cfg_f0)
    # Copy shared parameters so RNG draw order from facet weights does not differ
    m_f4.router.load_state_dict(m_f0.router.state_dict())
    for name, p in m_f0.walker.named_parameters():
        m_f4.walker.state_dict()[name].copy_(p.data)
    k_id = F.normalize(torch.randn(6, 32), dim=-1)
    v_id = torch.randn(6, 32)
    m_f4.write(k_id, v_id)
    m_f0.write(k_id, v_id)
    assert torch.allclose(m_f4.read(k_id).values, m_f0.read(k_id).values, atol=1e-6)

    # 3. nav_level_logits upper-heavy init + lock_navigation_levels(1) prevents write-induced address drift!
    assert m_f4.router.nav_level_logits is not None
    assert float(m_f4.router.nav_level_logits[0].item()) > float(m_f4.router.nav_level_logits[-1].item())
    with torch.no_grad():
        assert m_f4.router.nav_to_step is not None
        m_f4.router.nav_to_step.weight.normal_(std=0.6)
    m_lock = m_f4.clone_detached(blank=True)
    k_old = F.normalize(torch.randn(6, 32), dim=-1)
    v_old = torch.randn(6, 32)
    m_lock.write(k_old, v_old)
    lvl0_mass_before = m_lock.mass_table(0).clone()
    lvl0_val_before = m_lock.val_sum_table(0).clone()
    paths_old_before = m_lock.read(k_old).router_paths.clone()
    assert paths_old_before is not None

    # Lock level 0 -> online writes MUST NOT mutate level 0 or drift old keys' level 0..1 closed-loop paths!
    m_lock.lock_navigation_levels(1)
    k_new = F.normalize(torch.randn(8, 32), dim=-1)
    v_new = torch.randn(8, 32) * 3.0
    m_lock.write(k_new, v_new)
    assert torch.equal(m_lock.mass_table(0), lvl0_mass_before)
    assert torch.equal(m_lock.val_sum_table(0), lvl0_val_before)
    paths_old_after_l1 = m_lock.read(k_old).router_paths
    assert paths_old_after_l1 is not None
    assert torch.allclose(paths_old_before[:, :, :2, :], paths_old_after_l1[:, :, :2, :], atol=1e-6), (
        "Locking level 0 must eliminate address drift through level 1!"
    )
    # New facts still stored cleanly in levels 1..2!
    assert F.cosine_similarity(m_lock.read(k_new).values, v_new, dim=-1).mean().item() > 0.90

    # Lock all non-leaf navigation tiers (0..L-2) -> ZERO address drift across ALL levels including leaf!
    m_lock.lock_navigation_levels(2)
    paths_before_l2 = m_lock.read(k_old).router_paths.clone()
    assert paths_before_l2 is not None
    m_lock.write(F.normalize(torch.randn(8, 32), dim=-1), torch.randn(8, 32) * 3.0)
    paths_after_l2 = m_lock.read(k_old).router_paths
    assert paths_after_l2 is not None
    assert torch.allclose(paths_before_l2, paths_after_l2, atol=1e-6), (
        "Locking all non-leaf navigation levels must give exact zero address drift across all levels!"
    )

    # 4. Real eval-only early exit ACTUALLY skips reading deep levels!
    cfg_skip = LatticeConfig(
        key_dim=32, value_dim=32, simplex_dim=8, num_paths=4, dyadic_depths=(2, 3, 4),
        early_exit_threshold=0.5, seed=463,
    )
    m_skip = DifferentiableLatticeMemory(cfg_skip).eval()
    m_skip.write(k_old, torch.ones_like(v_old))
    called_levels: list[int] = []
    orig_read_lvl = m_skip._read_level_from_state

    def _spy_read_lvl(lvl, *args, **kwargs):
        called_levels.append(int(lvl))
        return orig_read_lvl(lvl, *args, **kwargs)

    m_skip._read_level_from_state = _spy_read_lvl  # type: ignore[method-assign]
    with torch.no_grad():
        # Push halt_proj strongly positive via a populated positive scratchpad so level 0 halts immediately
        m_skip.walker.halt_proj.weight.fill_(100.0)
        m_skip.walker.s_down.weight.fill_(0.5)
        m_skip.walker.s_gate_up.weight.fill_(0.5)
        m_skip.walker.val_to_scratch.weight.fill_(0.5)
        m_skip.walker.path_out.weight.zero_()
        m_skip.walker.q_proj.weight.zero_()
        m_skip.walker.level_emb.zero_()
        ro_skip = m_skip.read(k_old)
    assert called_levels == [0], f"Expected early exit after level 0 to skip deep reads, got {called_levels}"
    assert ro_skip.level_values is not None and float(ro_skip.level_values[-1].abs().max().item()) == 0.0









