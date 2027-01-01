"""Comprehensive unit tests for the NanoChat + Lattice Memory showcase & iteration bench."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from bench.baselines import (
    EngramBaseline,
    NanoLatticeModel,
    NoKBModel,
    ProductKeyBaseline,
)
from bench.nano_lm import (
    PRESETS,
    NanoLMConfig,
    NanoTransformer,
    build_muon_adamw,
    trapezoidal_lr_scale,
    zeropower_via_newtonschulz5,
)
from bench.run_showcase import (
    build_arg_parser,
    run_counterfactual_and_blank_check,
    run_opaque_merge_demo,
    run_seesaw_cycle,
    run_showcase,
)
from bench.tasks import MultiDomainBenchmark, TextShardBenchmark
from lattice_memory import LatticeConfig


def _tiny_bench_and_cfg() -> tuple[MultiDomainBenchmark, NanoLMConfig, LatticeConfig]:
    bench = MultiDomainBenchmark(
        n_train_facts=36,
        n_hotswap_facts=18,
        n_seesaw_facts=16,
        n_expert_facts=16,
        seed=11,
    )
    lm_cfg = NanoLMConfig(
        vocab_size=bench.vocab_size,
        max_seq_len=96,
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        n_embd=64,
        mlp_hidden=256,
        mlp_type="relu2",
        window_pattern="SL",
        sliding_window=16,
    )
    lat_cfg = LatticeConfig(
        key_dim=32,
        value_dim=32,
        simplex_dim=8,
        num_paths=4,
        dyadic_depths=(2, 3, 4),
        router_hidden_dim=64,
        router_num_layers=2,
        dtype="float32",
        seed=11,
    )
    return bench, lm_cfg, lat_cfg


def test_2026_nanochat_leaderboard_backbone_features_and_muon() -> None:
    for preset_name, kw in PRESETS.items():
        cfg = NanoLMConfig(vocab_size=256, **kw)  # type: ignore[arg-type]
        assert cfg.head_dim % 2 == 0, f"Invalid head_dim for preset {preset_name}"
    _, lm_cfg, _ = _tiny_bench_and_cfg()
    model = NanoTransformer(lm_cfg)

    # Verify authentic 2026 nanochat architectural features
    assert torch.allclose(model.resid_lambdas, torch.ones(lm_cfg.n_layer))
    assert torch.allclose(model.x0_lambdas, torch.full((lm_cfg.n_layer,), 0.1))
    assert model.lm_head.weight is not model.wte.weight  # untied
    assert float(model.lm_head.weight.abs().max().item()) == 0.0  # zero-init lm_head
    for blk in model.blocks:
        assert float(blk.attn.c_proj.weight.abs().max().item()) == 0.0
        assert float(blk.mlp.c_proj.weight.abs().max().item()) == 0.0
    # Final layer has value_embed and global attention window (None)
    assert str(lm_cfg.n_layer - 1) in model.value_embeds
    assert lm_cfg.layer_window_size(lm_cfg.n_layer - 1) is None
    assert lm_cfg.layer_window_size(0) == 16

    # Verify logit softcap stays strictly within (-15, 15)
    x = torch.randint(0, lm_cfg.vocab_size, (2, 24))
    with torch.no_grad():
        model.lm_head.weight.fill_(10.0)
        logits = model(x)
    assert logits.shape == (2, 24, lm_cfg.vocab_size)
    assert float(logits.abs().max().item()) <= lm_cfg.logit_softcap + 1e-4

    # Verify Newton-Schulz5 orthogonalization tightly compresses singular values & zeroes off-diagonals
    torch.manual_seed(0)
    g = torch.randn(32, 64)
    orth = zeropower_via_newtonschulz5(g, steps=5)
    assert orth.shape == g.shape
    sv = torch.linalg.svdvals(orth)
    assert float(sv.max() / sv.min().clamp(min=1e-6)) < 2.0
    gram = orth @ orth.T
    off_diag = gram - torch.diag(torch.diag(gram))
    assert float(off_diag.abs().mean().item()) < 0.05
    assert float(off_diag.abs().max().item()) < 0.25

    # Verify Muon + AdamW param partitioning keeps resid_lambdas / x0_lambdas strictly in AdamW, never Muon
    opt = build_muon_adamw(model, muon_lr=2e-2, adamw_lr=3e-3)
    muon_ids = {id(p) for p in opt.muon_params}
    assert id(model.resid_lambdas) not in muon_ids
    assert id(model.x0_lambdas) not in muon_ids
    assert id(model.wte.weight) not in muon_ids
    assert id(model.lm_head.weight) not in muon_ids
    assert len(opt.muon_params) > 0
    assert opt.adamw is not None
    lambda_groups = [g for g in opt.adamw.param_groups if g.get("name") == "lambdas"]
    assert len(lambda_groups) == 1
    assert {id(p) for p in lambda_groups[0]["params"]} == {id(model.resid_lambdas), id(model.x0_lambdas)}

    # Verify trapezoidal LR schedule
    assert trapezoidal_lr_scale(0, 100) < 1.0
    assert trapezoidal_lr_scale(30, 100) == pytest.approx(1.0)
    assert trapezoidal_lr_scale(100, 100) == pytest.approx(0.05)

    # Verify a MuonAdamW step actually updates both Muon and AdamW params
    w_before = model.blocks[0].attn.c_q.weight.detach().clone()
    lam_before = model.resid_lambdas.detach().clone()
    opt.zero_grad()
    tgt = torch.randint(0, lm_cfg.vocab_size, (2, 24))
    loss = torch.nn.functional.cross_entropy(model(x).reshape(-1, lm_cfg.vocab_size), tgt.reshape(-1))
    loss.backward()
    opt.step()
    assert not torch.equal(model.blocks[0].attn.c_q.weight, w_before)
    assert not torch.equal(model.resid_lambdas, lam_before)


def test_all_four_models_forward_and_param_accounting() -> None:
    bench, lm_cfg, lat_cfg = _tiny_bench_and_cfg()
    inp, tgt = bench.encode_queries(bench.train_facts[:8], style="exact")

    models = [
        NoKBModel(lm_cfg),
        EngramBaseline(lm_cfg, table_size=512, num_heads=4, ngram_dim=16),
        ProductKeyBaseline(lm_cfg, subkey_count=16, key_dim=32, value_dim=32, top_k=8),
        NanoLatticeModel(lm_cfg, lattice_config=lat_cfg, num_queries=4, hyper_lora_rank=16),
    ]
    for m in models:
        out = m(inp, tgt)
        assert out.logits.shape == (8, inp.shape[1], lm_cfg.vocab_size)
        assert out.loss is not None and torch.isfinite(out.loss)
        assert m.active_param_count() > 0
    assert models[0].stored_memory_param_count() == 0
    assert models[1].stored_memory_param_count() > 0
    assert models[2].stored_memory_param_count() > 0
    assert models[3].stored_memory_param_count() == lat_cfg.total_value_params()


def test_all_four_injection_channels_gradient_flow_and_exact_blank_abstention() -> None:
    bench, lm_cfg, lat_cfg = _tiny_bench_and_cfg()
    # Disable random channel dropout only in this deterministic connectivity check (all 5 must get grad in 1 step)
    model = NanoLatticeModel(
        lm_cfg,
        lattice_config=lat_cfg,
        num_queries=4,
        hyper_lora_rank=16,
        hyper_lora_mode="direct",
        channel_dropout_prob=0.0,
        init_gate=0.1,
    )
    # Give lm_head / c_proj small nonzero weights so gradients flow on step 0 without needing 1 prior step
    with torch.no_grad():
        torch.nn.init.normal_(model.backbone.lm_head.weight, std=0.05)
        for blk in model.backbone.blocks:
            torch.nn.init.normal_(blk.attn.c_proj.weight, std=0.05)
            torch.nn.init.normal_(blk.mlp.c_proj.weight, std=0.05)

    doc_ids, cue_pos, end_pos = bench.encode_documents(bench.train_facts[:8])
    inp, tgt = bench.encode_queries(bench.train_facts[:8], style="paraphrase_eval")

    # 1. Exact 0 -> 0 blank-KB abstention across all 5 channels (incl. FWEM Memory-Token Reader!)
    model.eval()
    with torch.no_grad():
        out_blank = model(inp, blank_kb=True)
        raw_logits = model.backbone(inp)
    assert torch.equal(out_blank.logits, raw_logits)
    for k, val in out_blank.extras.items():
        if k.endswith("_norm"):
            assert float(val.item()) == 0.0, f"Expected exact 0.0 blank delta for {k}, got {val.item()}"
    assert "mtr_norm" in out_blank.extras

    # 2. Gradient flow through ALL 5 injection channels + router + multi-query projector + LatticeSourceWriter
    model.train()
    ep_state = model.build_episodic_state(doc_ids, cue_pos, end_pos, pad_id=bench.tokenizer.pad_id)
    out = model(inp, tgt, kb_state=ep_state)
    assert out.loss is not None
    (out.loss + 0.05 * out.aux_loss).backward()

    # Channel 1: Direct virtual KB KV prefix tokens
    assert model.kv_editor.prefix_gate_v is not None and model.kv_editor.prefix_gate_v.grad is not None
    assert float(model.kv_editor.prefix_gate_v.grad.abs().sum().item()) > 0.0
    # Channel 2: Pre-RoPE KV-cache edits
    assert model.kv_editor.kv_gate_v.grad is not None
    assert float(model.kv_editor.kv_gate_v.grad.abs().sum().item()) > 0.0
    # Channel 3: Upper-layer FFN HyperLoRA
    assert model.ffn_hyper_lora.lora_gates.grad is not None
    assert float(model.ffn_hyper_lora.lora_gates.grad.abs().sum().item()) > 0.0
    # Channel 4: Full-lattice multi-layer control/steering projector
    assert model.control_projector.control_gates.grad is not None
    assert float(model.control_projector.control_gates.grad.abs().sum().item()) > 0.0
    # Channel 5: Post-final_norm FWEM uncertainty-gated Memory-Token Reader (MTR)
    assert model.memory_token_reader.mtr_gate.grad is not None
    assert float(model.memory_token_reader.mtr_gate.grad.abs().sum().item()) > 0.0
    assert model.memory_token_reader.out_proj.weight.grad is not None
    assert float(model.memory_token_reader.out_proj.weight.grad.abs().sum().item()) > 0.0
    # Verify per-channel ablation cleanly zeros out each individual channel
    model.eval()
    with torch.no_grad():
        out_no_mtr = model(inp, kb_state=ep_state, disabled_channels=("memory_token_reader",))
        assert float(out_no_mtr.extras["mtr_norm"].item()) == 0.0
        out_no_ctrl = model(inp, kb_state=ep_state, disabled_channels=("control_vectors",))
        assert float(out_no_ctrl.extras["control_norm"].item()) == 0.0
    # Upstream: MultiQueryLatticeProjector, SharedSimplexRouter, LatticeSourceWriter
    assert model.mq_projector.proj.weight.grad is not None
    assert float(model.mq_projector.proj.weight.grad.abs().sum().item()) > 0.0
    assert model.memory.router.fc2.weight.grad is not None
    assert float(model.memory.router.fc2.weight.grad.abs().sum().item()) > 0.0
    assert model.source_writer.val_head.weight.grad is not None
    assert float(model.source_writer.val_head.weight.grad.abs().sum().item()) > 0.0


def test_fact_swap_sensitivity_seesaw_and_opaque_merge() -> None:
    bench, lm_cfg, lat_cfg = _tiny_bench_and_cfg()
    model = NanoLatticeModel(lm_cfg, lattice_config=lat_cfg, num_queries=4, hyper_lora_rank=16, init_gate=0.15)
    with torch.no_grad():
        torch.nn.init.normal_(model.backbone.lm_head.weight, std=0.05)
        for blk in model.backbone.blocks:
            torch.nn.init.normal_(blk.attn.c_proj.weight, std=0.05)
            torch.nn.init.normal_(blk.mlp.c_proj.weight, std=0.05)

    dev = torch.device("cpu")
    # Counterfactual fact_swap & blank check
    cf = run_counterfactual_and_blank_check(model, bench, bench.train_facts[:12], device=dev)
    assert cf["blank_max_channel_delta"] == 0.0
    assert cf["blank_max_logit_diff"] == 0.0
    # Verify swapped KB genuinely perturbs logits relative to matched KB on the populated lattice
    inp_cf, _ = bench.encode_queries(bench.train_facts[:8], style="paraphrase_eval", device=dev)
    with torch.no_grad():
        logits_m = model(inp_cf, blank_kb=False, swap_kb=False).logits
        logits_s = model(inp_cf, blank_kb=False, swap_kb=True).logits
    assert float((logits_m - logits_s).abs().max().item()) > 1e-4

    # Seesaw Phase 1 + O(U) rollback + Phase 2 Wipe-Regen
    ss = run_seesaw_cycle(model, bench, bench.seesaw_facts[:12], device=dev, phase1_steps=4, phase2_steps=8)
    assert ss["touched_nodes"] > 0
    assert ss["rollback_restored_rows"] > 0
    assert ss["rollback_max_err"] < 1e-5
    assert ss["readout_cosine"] > 0.70

    # Opaque Multi-Expert Merge
    mg = run_opaque_merge_demo(model, bench, device=dev)
    assert mg["readout_cosine_pushdown"] > 0.90
    assert mg["readout_cosine_pushdown"] >= mg["readout_cosine_naive"] - 1e-3


def test_end_to_end_cli_showcase_and_text_shard_mode(tmp_path: Path) -> None:
    # 1. End-to-end 5-part showcase smoke on CPU
    out_json = tmp_path / "showcase.json"
    args = build_arg_parser().parse_args(
        [
            "--preset", "micro",
            "--device", "cpu",
            "--steps", "4",
            "--batch-size", "8",
            "--mem-depths", "2,3,4",
            "--mem-dtype", "fp32",
            "--value-dim", "32",
            "--n-train-facts", "24",
            "--n-hotswap-facts", "12",
            "--n-seesaw-facts", "12",
            "--n-expert-facts", "12",
            "--seesaw-phase1-steps", "3",
            "--seesaw-phase2-steps", "6",
            "--out-json", str(out_json),
        ]
    )
    report = run_showcase(args)
    assert out_json.exists()
    loaded = json.loads(out_json.read_text())
    assert set(loaded["head_to_head"].keys()) == {"NoKB", "Engram", "ProductKey", "NanoLattice"}
    assert loaded["counterfactual"]["blank_max_channel_delta"] == 0.0
    assert "leave_one_out" in loaded["channel_ablation"]
    assert set(loaded["channel_ablation"]["leave_one_out"].keys()) == {
        "prefix_kv", "kv_edits", "ffn_hyperlora", "control_vectors", "memory_token_reader"
    }
    assert loaded["seesaw"]["rollback_max_err"] < 1e-5
    assert "dag_pushdown_merge" in loaded["opaque_merge"]
    assert "high_conflict" in loaded["opaque_merge"]
    assert "trained_residual_merger" in loaded["opaque_merge"]["high_conflict"]
    assert set(loaded["by_domain"].keys()) == {
        "science", "api", "multihop", "procedural"
    }
    assert report["meta"]["preset"] == "micro"
    assert Path(out_json).exists()


def test_pascal_delta_kuhn_rank_exact_parity_and_boundaries() -> None:
    from lattice_memory import DifferentiableLatticeMemory, combinatorial_rank, kuhn_barycentric_triangulate

    for k_dim in (1, 4, 8, 16):
        cfg = LatticeConfig(
            key_dim=16,
            value_dim=16,
            simplex_dim=k_dim,
            num_paths=4,
            dyadic_depths=(2, 3, 4),
            router_hidden_dim=32,
            dtype="float32",
            seed=7,
        )
        mem = DifferentiableLatticeMemory(cfg)
        torch.manual_seed(k_dim)
        # Mix random interior points + degenerate boundary corners (where y_floor == d hits clamping!)
        p_rand = torch.softmax(torch.randn(16, 4, 3, k_dim), dim=-1)
        p_corner = torch.zeros_like(p_rand)
        p_corner[..., 0] = 1.0
        p_all = torch.cat([p_rand, p_corner], dim=0)
        for lvl, d in enumerate(mem.depths):
            sidx_l, bw_l = mem._kuhn_rank_level(p_all[:, :, lvl, :], lvl)
            rv, rw = kuhn_barycentric_triangulate(p_all[:, :, lvl, :], d)
            ri = combinatorial_rank(rv, d, mem._binom)
            assert torch.equal(sidx_l, ri), f"Rank mismatch k={k_dim}, d={d}"
            assert torch.allclose(bw_l, rw, atol=1e-6), f"Weight mismatch k={k_dim}, d={d}"


def test_per_token_kv_writer_multislot_and_3stage_reads() -> None:
    from bench.agent_v2 import per_token_key_align_loss
    from bench.hindsight import encode_corpus_docs

    bench, lm_cfg, lat_cfg = _tiny_bench_and_cfg()
    # 10-layer backbone to exercise 3-stage iterative KB reads (hop1 -> hop2 -> hop3!)
    lm_10 = NanoLMConfig(
        vocab_size=bench.vocab_size,
        max_seq_len=96,
        n_layer=10,
        n_head=4,
        n_kv_head=2,
        n_embd=64,
        mlp_hidden=256,
        window_pattern="SSSL",
        sliding_window=16,
    )
    model = NanoLatticeModel(
        lm_10,
        lattice_config=lat_cfg,
        num_queries=4,
        num_read_stages=3,
        writer_mode="per_token",
        kv_salience_top_k=0,
        kv_slots_per_entry=2,
        value_bottleneck_dim=32,
        init_gate=0.1,
    )
    assert model.num_read_stages == 3
    assert len(model.stage_after_layers) == 2

    docs = [f.source_document() for f in bench.train_facts[:6]]
    d_ids, d_cue, d_end = encode_corpus_docs(docs, bench.tokenizer)
    q_inp, q_tgt = bench.encode_queries(bench.train_facts[:6], style="exact")

    # Exact 0 -> 0 blank-KB abstention preserved with per_token writer + 3-stage reads!
    model.eval()
    with torch.no_grad():
        assert torch.equal(model(q_inp, blank_kb=True).logits, model.backbone(q_inp))

    # 2-pass per-token ingestion populates multiple KV entries per document
    n_entries = model.ingest_per_token_documents(d_ids, d_cue, d_end, pad_id=bench.tokenizer.pad_id, clear_first=True)
    assert n_entries > len(docs) * 2

    # Salience top-K bounding works cleanly
    wk_k, wv_k, wm_k, _, _ = model.encode_per_token_kv(d_ids, d_cue, d_end, pad_id=bench.tokenizer.pad_id, salience_top_k=3)
    assert wk_k.shape[1] == 3 * 2  # top_k=3 x kv_slots_per_entry=2

    # Full differentiable training step with SparseLatticeOverlay + per-token recon + per-token key alignment
    model.train()
    wk, wv, wm, wtgt, _ = model.encode_per_token_kv(d_ids, d_cue, d_end, pad_id=bench.tokenizer.pad_id)
    ov = model.memory.write_sparse_overlay(wk[wm], wv[wm], differentiable=True)
    out = model(q_inp, q_tgt, sparse_overlay=ov)
    assert out.loss is not None
    assert "multi_q_stage2" in out.extras and "multi_q_stage3" in out.extras
    l_recon = model.per_token_val_recon_loss(wv, wtgt, wm)
    l_align = per_token_key_align_loss(out.extras["multi_q"], q_tgt, wk, wm)
    total = out.loss + 0.2 * l_recon + 0.2 * l_align
    assert torch.isfinite(total)
    total.backward()
    assert model.per_token_writer is not None
    assert model.per_token_writer.v_bot.weight.grad is not None
    assert float(model.per_token_writer.v_bot.weight.grad.abs().sum().item()) > 0.0
    assert model.per_token_writer.salience_head.weight.grad is not None

    # Verify true Chunky-style reverse-causal suffix hindsight invariant:
    # mutating prefix chunk 0 MUST have exact 0.0 effect on chunk 1; mutating suffix chunk 2 MUST affect chunk 1!
    with torch.no_grad():
        torch.nn.init.normal_(model.per_token_writer.suffix_o.weight, std=0.1)
    model.eval()
    seq_3 = torch.randint(1, bench.vocab_size, (3, 12))
    seq_pref_mut = seq_3.clone()
    seq_pref_mut[0] = torch.randint(1, bench.vocab_size, (12,))
    seq_suff_mut = seq_3.clone()
    seq_suff_mut[2] = torch.randint(1, bench.vocab_size, (12,))
    with torch.no_grad():
        _, v_base, _, _, _ = model.encode_per_token_kv(seq_3, pad_id=0, num_chunks_per_seq=3, use_suffix=True)
        _, v_pref, _, _, _ = model.encode_per_token_kv(seq_pref_mut, pad_id=0, num_chunks_per_seq=3, use_suffix=True)
        _, v_suff, _, _, _ = model.encode_per_token_kv(seq_suff_mut, pad_id=0, num_chunks_per_seq=3, use_suffix=True)
        _, v_nosuf, _, _, _ = model.encode_per_token_kv(seq_suff_mut, pad_id=0, num_chunks_per_seq=3, use_suffix=False)
        _, v_nosuf_base, _, _, _ = model.encode_per_token_kv(seq_3, pad_id=0, num_chunks_per_seq=3, use_suffix=False)
    assert torch.allclose(v_base[1], v_pref[1], atol=0.0, rtol=0.0), "Prefix chunk leaked into reverse-causal hindsight!"
    assert not torch.allclose(v_base[1], v_suff[1], atol=1e-5), "Suffix chunk did not influence reverse-causal hindsight!"
    assert torch.allclose(v_nosuf_base[1], v_nosuf[1], atol=0.0, rtol=0.0), "use_suffix=False leaked suffix chunk!"


def test_agent_v2_live_sqlite_python_disjoint_3hop_and_tool_runtime(tmp_path: Path) -> None:
    from bench.agent_v2 import AgentV2Benchmark, run_agent_v2, build_arg_parser as v2_parser, verify_agent_v2_prediction
    from bench.text_shards import RealTextShardBenchmark

    bench = AgentV2Benchmark(n_train_tasks=40, n_eval_tasks=20, n_transfer_tasks=20, seed=7)
    try:
        # 1. Lossless operator tokenization round-trip across ALL splits (incl. >=, ., (), /, =)
        for split in (bench.train_tasks, bench.eval_tasks, bench.transfer_tasks):
            for t in split:
                enc = bench.tokenizer.encode(t.target_solution, add_bos=False, add_eos=False)
                assert bench.tokenizer.unk_id not in enc
                assert bench.tokenizer.decode(enc) == " ".join(t.target_solution.split())
                ok, reason = verify_agent_v2_prediction(t, t.target_solution, sqlite_world=bench.sqlite_world)
                assert ok, f"Gold solution failed verifier for {t.task_id}: {reason}"

        # 2. Negative checks: wrong SQLite query & syntax error & wrong tool arg MUST fail
        sql_t = next(t for t in bench.train_tasks if t.family == "sql_sqlite")
        assert not verify_agent_v2_prediction(sql_t, "SELECT * FROM nonexistent", sqlite_world=bench.sqlite_world)[0]
        tool_t = next(t for t in bench.train_tasks if t.family == "tool_exec")
        assert not verify_agent_v2_prediction(tool_t, tool_t.target_solution.replace("retry =", "retry = 99 bad"), sqlite_world=bench.sqlite_world)[0]

        # 3. Strict 100% disjoint bridge entities between train and transfer 3-hop tasks!
        tr_hops = {t.source_docs[1].split("team : ")[1].split(" |")[0] for t in bench.train_tasks if t.family == "multihop_unseen"}
        xf_hops = {t.source_docs[1].split("team : ")[1].split(" |")[0] for t in bench.transfer_tasks if t.family == "multihop_unseen"}
        assert tr_hops.isdisjoint(xf_hops), "Transfer 3-hop leaked bridge entities from train!"

        # 4. End-to-end smoke comparing nokb, doc_pooled, and per_token arms
        out_json = tmp_path / "agent_v2_smoke.json"
        rep = run_agent_v2(
            v2_parser().parse_args(
                [
                    "--preset", "micro",
                    "--device", "cpu",
                    "--arms", "nokb,doc_pooled,per_token",
                    "--steps", "2",
                    "--seesaw-steps", "1",
                    "--batch-size", "4",
                    "--mem-depths", "2,3",
                    "--value-dim", "32",
                    "--n-train-tasks", "16",
                    "--n-eval-tasks", "8",
                    "--n-transfer-tasks", "8",
                    "--out-json", str(out_json),
                ]
            )
        )
        assert out_json.exists()
        assert set(rep["arms"].keys()) == {"nokb", "doc_pooled", "per_token"}
        assert rep["arms"]["per_token"]["train"]["kb_entries_written"] > rep["arms"]["doc_pooled"]["train"]["kb_entries_written"]
    finally:
        bench.close()

    # 5. RealTextShardBenchmark.corpus_echo_mask marks rare tokens appearing in ingested corpus
    c_path = tmp_path / "echo.txt"
    c_path.write_text(("common word text alpha beta. " * 40) + "RareXylon99 appears once here. ")
    sh = RealTextShardBenchmark(c_path, seq_len=16, tokenizer="bytes", max_tokens=2048)
    tgt_t = sh.val_tokens[:16].unsqueeze(0)
    mask_hit = sh.corpus_echo_mask(tgt_t, tgt_t)
    mask_empty = sh.corpus_echo_mask(tgt_t, torch.empty((0, 16), dtype=torch.long))
    assert not bool(mask_empty.any().item())
    assert mask_hit.shape == tgt_t.shape

    # 2. Task Suite B real-text shard mode smoke (with tiktoken BPE + persistent rolling corpus KB + rare-entity recall)
    txt_file = tmp_path / "sample_corpus.txt"
    txt_file.write_text(
        (
            "The curved-walk graded lattice stores structured facts cleanly. "
            "Zirconium-947 resonates with Quasar-Helios-19 under cryogenic pressure. "
            "Protocol Xylon-42 enforces strict idempotency on distributed transactions. "
        )
        * 120
        + "\n"
    )
    shard = TextShardBenchmark(txt_file, seq_len=32)
    assert shard.vocab_size >= 256
    args_txt = build_arg_parser().parse_args(
        [
            "--preset", "micro",
            "--device", "cpu",
            "--steps", "2",
            "--batch-size", "4",
            "--mem-depths", "2,3",
            "--mem-dtype", "fp32",
            "--value-dim", "32",
            "--text-file", str(txt_file),
            "--tokenizer", "gpt2",
            "--compact-vocab",
            "--corpus-chunks", "16",
            "--skip-baselines",
        ]
    )
    rep_txt = run_showcase(args_txt)
    assert rep_txt["mode"] == "text_shard"
    assert rep_txt["results"]["NanoLattice"]["val_ppl"] > 0.0
    assert rep_txt["results"]["NanoLattice"]["val_bpb"] > 0.0
    assert rep_txt["results"]["NanoLattice"]["rare_entity_nll"] > 0.0


def test_four_scaleup_pillars_multihop_procedural_bpe_pareto_and_residual_merger(tmp_path: Path) -> None:
    from bench.pareto_sweep import (
        _fit_dense_scaling_law,
        build_arg_parser as pareto_parser,
        estimate_equivalent_dense_params,
        run_pareto_sweep,
    )
    from bench.text_shards import RealTextShardBenchmark
    from lattice_memory import ResidualLatticeMerger

    # Pillar 1: RealTextShardBenchmark with tiktoken BPE, compact_vocab, corpus_chunks, BPB & rare_token_mask
    corpus = tmp_path / "bpe_corpus.txt"
    base_p = (
        "Distributed systems combine consensus protocols with fault tolerant storage engines. "
        "Rare entity Vespera-9012 interacts with Cobalt-7741 in sector Omega-31. "
    )
    corpus.write_text(base_p * 80)
    bpe_bench = RealTextShardBenchmark(
        corpus, seq_len=24, tokenizer="gpt2", max_tokens=2048, compact_vocab=True
    )
    assert bpe_bench.tokenizer_name == "gpt2"
    assert bpe_bench.vocab_size <= 512
    assert bpe_bench.nll_to_bpb(1.0) > 0.0
    chunks = bpe_bench.build_corpus_chunks("train", 8)
    assert chunks.shape[1] == 24 and chunks.shape[0] >= 1
    prev_c, inp, tgt = bpe_bench.sample_batch("val", 4, __import__("random").Random(0))
    assert prev_c.shape == inp.shape == tgt.shape == (4, 24)
    rmask = bpe_bench.rare_token_mask(tgt)
    assert rmask.shape == tgt.shape and rmask.dtype == torch.bool

    # Pillar 2: True 2-document Multi-Hop (split entity->guild and guild->protocol) + Domain D Procedural rules
    bench, lm_cfg, lat_cfg = _tiny_bench_and_cfg()
    mh_facts = [f for f in bench.train_facts if f.domain == "multihop"]
    pr_facts = [f for f in bench.train_facts if f.domain == "procedural"]
    assert len(mh_facts) >= 4 and len(pr_facts) >= 4
    docs_mh = mh_facts[0].source_documents()
    assert len(docs_mh) == 2
    assert mh_facts[0].answer not in docs_mh[0]  # hop 1 doc does NOT contain final answer!
    assert mh_facts[0].answer in docs_mh[1]  # hop 2 doc holds the guild -> protocol answer!
    assert pr_facts[0].rule_op is not None and pr_facts[0].query_input is not None
    assert pr_facts[0].answer not in pr_facts[0].source_documents()[0]  # procedural rule doc does NOT contain novel runtime output!
    # encode_documents expands 2-doc multihop facts into 2 separate documents
    doc_ids, _, _ = bench.encode_documents(mh_facts[:4], expand_multihop=True)
    assert doc_ids.shape[0] == 8

    # Pillar 4: ResidualLatticeMerger.forward_overlay O(U) parity with merge() + High-Conflict 50% shared entities
    assert len(bench.conflict_expert_a_facts) > 0 and len(bench.conflict_expert_b_facts) > 0
    ent_a = {f.entity for f in bench.conflict_expert_a_facts}
    ent_b = {f.entity for f in bench.conflict_expert_b_facts}
    assert len(ent_a & ent_b) >= len(bench.conflict_expert_a_facts) // 3  # genuine high-overlap conflict!

    model = NanoLatticeModel(lm_cfg, lattice_config=lat_cfg, num_queries=4, hyper_lora_rank=16, init_gate=0.15)
    mem_a = model.memory.clone_detached(blank=True)
    mem_b = model.memory.clone_detached(blank=True)
    da, ca, ea = bench.encode_documents(bench.conflict_expert_a_facts[:8])
    db, cb, eb = bench.encode_documents(bench.conflict_expert_b_facts[:8])
    model.ingest_documents(da, ca, ea, pad_id=bench.tokenizer.pad_id, clear_first=True, target_memory=mem_a)
    model.ingest_documents(db, cb, eb, pad_id=bench.tokenizer.pad_id, clear_first=True, target_memory=mem_b)

    merger = ResidualLatticeMerger(value_dim=lat_cfg.value_dim, num_levels=model.memory.num_levels, hidden_dim=32)
    with torch.no_grad():
        # Give all 3 structured heads small nonzero weights to verify exact forward_overlay == merge parity
        merger.arb_head.weight.fill_(0.02)
        merger.delta_head.weight.fill_(0.02)
        merger.mass_head.weight.fill_(0.02)
    ka, _ = model.encode_source_kv(da, ca, ea, pad_id=bench.tokenizer.pad_id, detach_backbone=True)
    merged_mat = merger.merge(mem_a, mem_b)
    base_m, ov = merger.forward_overlay(mem_a, mem_b)
    out_mat = merged_mat.read(ka).values.float()
    out_ov = base_m.read(ka, sparse_overlay=ov).values.float()
    assert torch.allclose(out_mat, out_ov, atol=1e-4, rtol=1e-4)
    # Verify gradients flow through compute_overlay_from_base -> all 3 ResidualLatticeMerger heads
    out_ov.square().mean().backward()
    for head in (merger.arb_head, merger.delta_head, merger.mass_head):
        assert head.weight.grad is not None
        assert float(head.weight.grad.abs().sum().item()) > 0.0

    # Pillar 3: Iso-Active-Param Pareto Sweep smoke + scaling law math
    law = _fit_dense_scaling_law(
        [
            {"active_params": 1_000_000, "paraphrase": {"nll": 4.0}},
            {"active_params": 10_000_000, "paraphrase": {"nll": 3.0}},
        ]
    )
    assert law is not None
    assert estimate_equivalent_dense_params(2.0, law) == pytest.approx(100_000_000.0, rel=1e-4)

    pareto_json = tmp_path / "pareto_smoke.json"
    p_args = pareto_parser().parse_args(
        [
            "--mode", "smoke",
            "--device", "cpu",
            "--steps", "2",
            "--batch-size", "8",
            "--n-train-facts", "32",
            "--n-hotswap-facts", "16",
            "--out-json", str(pareto_json),
        ]
    )
    p_rep = run_pareto_sweep(p_args)
    assert pareto_json.exists()
    assert len(p_rep["points"]) == 3
    assert {pt["label"] for pt in p_rep["points"]} == {"NoKB-micro", "NoKB-tiny", "NanoLattice-micro-10M"}


def test_two_stage_iterative_kb_reads_hindsight_opsd_and_capability_frontier(tmp_path: Path) -> None:
    from bench.capability_frontier import (
        CapabilityFrontierBenchmark,
        build_arg_parser as frontier_parser,
        run_capability_frontier,
    )
    from bench.hindsight import verify_prediction

    # 1. Verify 2-stage iterative KB reads: exact 0 -> 0 blank abstention + gradient flow through Stage-2 projector
    bench, lm_cfg, lat_cfg = _tiny_bench_and_cfg()
    m2 = NanoLatticeModel(
        lm_cfg, lattice_config=lat_cfg, num_queries=4, hyper_lora_rank=16, init_gate=0.15, num_read_stages=2
    )
    assert m2.stage2_after_layer is not None
    assert m2.mq_projector_stage2 is not None
    with torch.no_grad():
        torch.nn.init.normal_(m2.backbone.lm_head.weight, std=0.05)
        for blk in m2.backbone.blocks:
            torch.nn.init.normal_(blk.attn.c_proj.weight, std=0.05)
            torch.nn.init.normal_(blk.mlp.c_proj.weight, std=0.05)

    doc_ids, cue_pos, end_pos = bench.encode_documents(bench.train_facts[:8])
    inp, tgt = bench.encode_queries(bench.train_facts[:8], style="paraphrase_eval")
    m2.eval()
    with torch.no_grad():
        out_b = m2(inp, blank_kb=True)
        raw_b = m2.backbone(inp)
    assert torch.equal(out_b.logits, raw_b)
    for k, val in out_b.extras.items():
        if k.endswith("_norm"):
            assert float(val.item()) == 0.0

    m2.train()
    ep_st = m2.build_episodic_state(doc_ids, cue_pos, end_pos, pad_id=bench.tokenizer.pad_id)
    out2 = m2(inp, tgt, kb_state=ep_st)
    assert out2.loss is not None
    assert "multi_q_stage2" in out2.extras
    (out2.loss + 0.05 * out2.aux_loss).backward()
    assert m2.mq_projector.proj.weight.grad is not None and float(m2.mq_projector.proj.weight.grad.abs().sum().item()) > 0.0
    assert (
        m2.mq_projector_stage2.proj.weight.grad is not None
        and float(m2.mq_projector_stage2.proj.weight.grad.abs().sum().item()) > 0.0
    )

    # 2. Verify executable Python & structured Knowledge-Work verifiers + 100% lossless tokenizer round-trip!
    fb = CapabilityFrontierBenchmark(n_train_tasks=40, n_eval_tasks=20, n_transfer_tasks=20, seed=7)
    for t in fb.train_tasks:
        rt = fb.tokenizer.decode(fb.tokenizer.encode(t.target_solution, add_bos=False, add_eos=False))
        ok_rt, r_rt = verify_prediction(t, rt)
        assert ok_rt, f"Tokenizer roundtrip broke {t.family} {t.target_solution!r} -> {rt!r} ({r_rt})"
    code_task = next(t for t in fb.train_tasks if t.verifier_kind == "python_exec")
    kw_task = next(t for t in fb.train_tasks if t.family == "kw_multihop")
    assert len(kw_task.source_docs) == 3  # true 3-hop chain across 3 separate docs!
    ok_good, _ = verify_prediction(code_task, code_task.target_solution)
    ok_bad, _ = verify_prediction(code_task, "999999")
    assert ok_good and not ok_bad
    ok_kw, _ = verify_prediction(kw_task, kw_task.target_solution)
    assert ok_kw

    # 3. End-to-end Capability Frontier CLI smoke (Hindsight OPSD + Seesaw + 3-curve plateau diagnosis)
    out_json = tmp_path / "frontier_smoke.json"
    f_args = frontier_parser().parse_args(
        [
            "--preset", "micro",
            "--device", "cpu",
            "--rounds", "1",
            "--opsd-steps-per-round", "2",
            "--seesaw-steps-per-round", "2",
            "--batch-size", "4",
            "--read-stages", "2",
            "--mem-depths", "2,3",
            "--mem-dtype", "fp32",
            "--value-dim", "32",
            "--n-train-tasks", "15",
            "--n-eval-tasks", "5",
            "--n-transfer-tasks", "5",
            "--out-json", str(out_json),
        ]
    )
    f_rep = run_capability_frontier(f_args)
    assert out_json.exists()
    assert len(f_rep["trajectory"]) == 1
    row = f_rep["trajectory"][0]
    assert "nokb_eval" in row and "lattice_eval" in row and "oracle_ceiling_eval" in row and "lattice_transfer" in row
    assert "suffix_hindsight_steps" in row["lattice_round"]
    assert row["lattice_round"]["seesaw_touched_nodes"] > 0

    # 4. Verify run_suffix_hindsight_lm_step (strictly reverse-causal suffix -> direct KV attention,
    # bypassing the lattice router for crisp keyspace gradients, with optional cross-doc background)
    from bench.hindsight import run_suffix_hindsight_lm_step

    pt_m = NanoLatticeModel(
        lm_cfg,
        lattice_config=lat_cfg,
        num_queries=4,
        writer_mode="per_token",
        kv_salience_top_k=4,
        init_gate=0.1,
    )
    chunks = torch.randint(1, bench.vocab_size, (2, 3, 12))
    bg = torch.randint(1, bench.vocab_size, (2, 12))
    loss_h, st_h = run_suffix_hindsight_lm_step(pt_m, chunks, bg_chunks=bg)
    assert torch.isfinite(loss_h) and st_h["hindsight_active"] == 1.0 and st_h["direct_kv"] == 1.0
    loss_h.backward()
    assert pt_m.per_token_writer is not None
    assert pt_m.per_token_writer.suffix_o.weight.grad is not None
    assert float(pt_m.per_token_writer.suffix_o.weight.grad.abs().sum().item()) > 0.0
    assert float(pt_m.mq_projector.proj.weight.grad.abs().sum().item()) > 0.0


def test_unified_attn_modes_shared_writer_and_chunk_draft() -> None:
    """Verify NanoTransformer attn_mode zero-leak invariants, shared-backbone writer, and chunk draft."""
    from bench.hindsight import run_suffix_hindsight_lm_step
    from bench.nano_lm import NanoLMConfig, NanoTransformer
    from lattice_memory import DifferentiableLatticeMemory, LatticeConfig, LatticeMemoryState
    from lattice_memory.core import dequantize_int4_rows

    torch.manual_seed(123)
    lm_cfg = NanoLMConfig(
        vocab_size=128,
        max_seq_len=64,
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        n_embd=64,
        mlp_hidden=128,
        window_pattern="SL",
        sliding_window=8,
    )
    bb = NanoTransformer(lm_cfg)
    # NanoChat zero-inits c_proj; randomize slightly so non-zero coupling checks genuinely test attention masks.
    with torch.no_grad():
        for blk in bb.blocks:
            blk.attn.c_proj.weight.normal_(std=0.1)
        bb.lm_head.weight.normal_(std=0.1)
    bb.eval()

    # 1. bidir_chunk: exact 0.0 cross-chunk leakage
    x2 = torch.randint(1, 100, (2, 10))
    x2_mod = x2.clone()
    x2_mod[0, 3] = (x2_mod[0, 3] % 90) + 10
    if x2_mod[0, 3] == x2[0, 3]:
        x2_mod[0, 3] += 1
    with torch.no_grad():
        h_a = bb.encode_hidden(x2, attn_mode="bidir_chunk")
        h_b = bb.encode_hidden(x2_mod, attn_mode="bidir_chunk")
    assert float((h_a[1] - h_b[1]).abs().max().item()) == 0.0
    assert float((h_a[0, 0] - h_b[0, 0]).abs().max().item()) > 0.0

    # 2. reverse_causal_suffix: chunk 1 ignores prefix chunk 0 (exact 0.0 diff!), sees suffix chunk 2 (> 0)
    c_seq = torch.randint(1, 100, (3, 6))  # 1 sequence x 3 chunks x 6 tokens
    c_pref_mod = c_seq.clone()
    c_pref_mod[0, 2] = ((c_pref_mod[0, 2] + 7) % 100) + 1
    c_suf_mod = c_seq.clone()
    c_suf_mod[2, 4] = ((c_suf_mod[2, 4] + 7) % 100) + 1
    with torch.no_grad():
        r_base = bb.encode_hidden(c_seq, attn_mode="reverse_causal_suffix", num_chunks_per_seq=3)
        r_pref = bb.encode_hidden(c_pref_mod, attn_mode="reverse_causal_suffix", num_chunks_per_seq=3)
        r_suf = bb.encode_hidden(c_suf_mod, attn_mode="reverse_causal_suffix", num_chunks_per_seq=3)
    assert float((r_base[1] - r_pref[1]).abs().max().item()) == 0.0
    assert float((r_base[2] - r_pref[2]).abs().max().item()) == 0.0
    assert float((r_base[1] - r_suf[1]).abs().max().item()) > 0.0
    assert float((r_base[0] - r_suf[0]).abs().max().item()) > 0.0

    # 3. prefix_bidir: zero draft -> prefix leakage; live bidirectional draft <-> draft coupling
    p_len = 6
    pb_a = torch.randint(1, 100, (1, 12))
    pb_b = pb_a.clone()
    pb_b[0, 9] = ((pb_b[0, 9] + 13) % 100) + 1
    with torch.no_grad():
        out_a = bb(pb_a, attn_mode="prefix_bidir", prefix_len=p_len)
        out_b = bb(pb_b, attn_mode="prefix_bidir", prefix_len=p_len)
    assert float((out_a[:, :p_len, :] - out_b[:, :p_len, :]).abs().max().item()) == 0.0
    assert float((out_a[:, p_len, :] - out_b[:, p_len, :]).abs().max().item()) > 0.0

    # 4. Shared-backbone writer (zero side attention weights!) + hindsight gradient + chunk_draft_loss/gen
    lat_cfg = LatticeConfig(
        key_dim=32, value_dim=32, simplex_dim=8, num_paths=4, dyadic_depths=(2, 3), router_hidden_dim=64, dtype="fp32", seed=5
    )
    m_uni = NanoLatticeModel(
        lm_cfg,
        lattice_config=lat_cfg,
        num_queries=4,
        writer_mode="per_token",
        share_backbone_writer=True,
        kv_salience_top_k=4,
        init_gate=0.1,
        channel_dropout_prob=0.0,
    )
    with torch.no_grad():
        for blk in m_uni.backbone.blocks:
            blk.attn.c_proj.weight.normal_(std=0.1)
        m_uni.backbone.lm_head.weight.normal_(std=0.1)
    assert m_uni.per_token_writer is not None
    assert m_uni.per_token_writer.v_qkv is None and m_uni.per_token_writer.suffix_q is None
    assert m_uni.per_token_writer.suffix_o is None

    # Verify exact 0.0 prefix leak inside shared-backbone encode_per_token_kv
    m_uni.eval()
    with torch.no_grad():
        _, v_base, _, _, _ = m_uni.encode_per_token_kv(c_seq, pad_id=0, num_chunks_per_seq=3, use_suffix=True)
        _, v_pmod, _, _, _ = m_uni.encode_per_token_kv(c_pref_mod, pad_id=0, num_chunks_per_seq=3, use_suffix=True)
        _, v_smod, _, _, _ = m_uni.encode_per_token_kv(c_suf_mod, pad_id=0, num_chunks_per_seq=3, use_suffix=True)
    assert float((v_base[1] - v_pmod[1]).abs().max().item()) == 0.0
    assert float((v_base[1] - v_smod[1]).abs().max().item()) > 0.0

    # Verify reverse-causal hindsight pushes gradients into shared backbone lower blocks
    m_uni.train()
    chunks = torch.randint(1, 100, (2, 3, 8))
    loss_h, st_h = run_suffix_hindsight_lm_step(m_uni, chunks)
    assert torch.isfinite(loss_h) and st_h["direct_kv"] == 1.0
    loss_h.backward()
    assert m_uni.backbone.blocks[0].attn.c_q.weight.grad is not None
    assert float(m_uni.backbone.blocks[0].attn.c_q.weight.grad.abs().sum().item()) > 0.0

    # Verify chunk_draft_loss & chunk_draft_generate (R=1, 2, 4) + exact 0 -> 0 blank-KB parity
    m_uni.zero_grad()
    pr = torch.randint(1, 100, (2, 8))
    tg = torch.randint(1, 100, (2, 6))
    d_out = m_uni.chunk_draft_loss(pr, tg, blank_kb=True)
    assert d_out.loss is not None and torch.isfinite(d_out.loss)
    d_out.loss.backward()
    assert m_uni.chunk_mask_embed.grad is not None and float(m_uni.chunk_mask_embed.grad.abs().sum().item()) > 0.0
    m_uni.eval()
    for r_steps in (1, 2, 4):
        gen = m_uni.chunk_draft_generate(pr[:1], draft_len=6, refine_steps=r_steps, blank_kb=True)
        assert gen.shape == (1, 6)
    with torch.no_grad():
        m_uni.memory.clear()
        full_ids, full_emb = m_uni._build_prefix_bidir_embeds(pr, tg, torch.ones_like(tg, dtype=torch.bool))
        l_blank = m_uni.forward_prefix_bidir(full_ids, pr.shape[1], inputs_embeds=full_emb, blank_kb=True).logits
        l_empty = m_uni.forward_prefix_bidir(full_ids, pr.shape[1], inputs_embeds=full_emb, blank_kb=False).logits
    assert float((l_blank - l_empty).abs().max().item()) == 0.0

    # 5. Sparse pre-filtered overlay parity across fp32 / bf16 / int4 (blank & populated bg)
    for dt in ("fp32", "bf16", "int4"):
        cfg_p = LatticeConfig(key_dim=16, value_dim=32, simplex_dim=8, num_paths=4, dyadic_depths=(2, 3), router_hidden_dim=32, dtype=dt, seed=9)
        mem = DifferentiableLatticeMemory(cfg_p)
        bk, bv = torch.randn(10, 16), torch.randn(10, 32)
        qk = torch.randn(6, 16)
        ov = mem.write_sparse_overlay(bk, bv, differentiable=True)
        ro_ov = mem.read(qk, sparse_overlay=ov)
        mem_ref = DifferentiableLatticeMemory(LatticeConfig(**{**cfg_p.__dict__, "dtype": "float32"}))
        mem_ref.router.load_state_dict(mem.router.state_dict())
        mem_ref.level_logits.data.copy_(mem.level_logits.data)
        st_ref = mem_ref.write_functional(bk, bv, state=mem_ref.blank_state(dtype=torch.float32), differentiable=False)
        ro_ref = mem_ref.read(qk, state=st_ref)
        assert float((ro_ov.values - ro_ref.values).abs().max().item()) < 1e-5

        # Populated background + overlay vs fp32 reference write_functional
        mem.write_two_pass([(torch.randn(12, 16), torch.randn(12, 32))], clear_first=True)
        bk2 = torch.randn(8, 16, requires_grad=True)
        bv2 = torch.randn(8, 32, requires_grad=True)
        ov2 = mem.write_sparse_overlay(bk2, bv2, differentiable=True)
        ro_ov2 = mem.read(qk, sparse_overlay=ov2)
        cur = mem.current_state()
        bg_m = [m.clone().float() for m in cur.masses]
        bg_v = [
            dequantize_int4_rows(v, cur.val_scales[li], 32) if v.dtype == torch.uint8 else v.clone().float()
            for li, v in enumerate(cur.val_sums)
        ]
        st_bg = LatticeMemoryState(masses=bg_m, val_sums=bg_v, val_scales=[None] * len(bg_m))
        st_ref2 = mem_ref.write_functional(bk2.detach(), bv2.detach(), state=st_bg, differentiable=False)
        ro_ref2 = mem_ref.read(qk, state=st_ref2)
        assert float((ro_ov2.values - ro_ref2.values).abs().max().item()) < 1e-5
        ro_ov2.values.pow(2).sum().backward()
        assert bv2.grad is not None and float(bv2.grad.abs().sum().item()) > 0.0

    # 6. Two-Speed Memory (ExactKVBank + DifferentiableLatticeMemory): exact 0 -> 0 blank abstention + live grads
    m_2spd = NanoLatticeModel(
        lm_cfg,
        lattice_config=lat_cfg,
        num_queries=4,
        writer_mode="per_token",
        share_backbone_writer=True,
        exact_kv_top_k=8,
        kv_salience_top_k=4,
        init_gate=0.1,
        channel_dropout_prob=0.0,
    )
    with torch.no_grad():
        for blk in m_2spd.backbone.blocks:
            blk.attn.c_proj.weight.normal_(std=0.1)
        m_2spd.backbone.lm_head.weight.normal_(std=0.1)
    m_2spd.eval()
    m_2spd.memory.clear()
    m_2spd.exact_kv_bank.clear()
    with torch.no_grad():
        o_b = m_2spd(pr, blank_kb=True).logits
        o_e = m_2spd(pr, blank_kb=False).logits
    assert float((o_b - o_e).abs().max().item()) == 0.0
    m_2spd.train()
    docs = torch.randint(1, 100, (3, 10))
    wk, wv, wm, _, _ = m_2spd.encode_per_token_kv(docs, pad_id=0)
    ov_2 = m_2spd.memory.write_sparse_overlay(wk[wm], wv[wm], differentiable=True)
    o_2 = m_2spd(pr, pr, sparse_overlay=ov_2, exact_kv=(wk[wm], wv[wm]))
    assert o_2.loss is not None and torch.isfinite(o_2.loss)
    o_2.loss.backward()
    assert m_2spd.ffn_hyper_lora.b_gen[str(lm_cfg.upper_layers[0])].weight.grad is not None
    assert float(m_2spd.ffn_hyper_lora.b_gen[str(lm_cfg.upper_layers[0])].weight.grad.abs().sum().item()) > 0.0
    m_2spd.eval()
    n_ing = m_2spd.ingest_per_token_documents(docs, pad_id=0, clear_first=True)
    assert len(m_2spd.exact_kv_bank) == n_ing and n_ing > 0


