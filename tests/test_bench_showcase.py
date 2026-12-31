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
        state_conditioned_router=True,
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
    model = NanoLatticeModel(lm_cfg, lattice_config=lat_cfg, num_queries=4, hyper_lora_rank=16, init_gate=0.1)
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
        # Give output head small nonzero weight to verify exact forward_overlay == merge parity
        merger.net[-1].weight.fill_(0.02)
    ka, _ = model.encode_source_kv(da, ca, ea, pad_id=bench.tokenizer.pad_id, detach_backbone=True)
    merged_mat = merger.merge(mem_a, mem_b)
    base_m, ov = merger.forward_overlay(mem_a, mem_b)
    out_mat = merged_mat.read(ka).values.float()
    out_ov = base_m.read(ka, sparse_overlay=ov).values.float()
    assert torch.allclose(out_mat, out_ov, atol=1e-4, rtol=1e-4)
    # Verify gradients flow through compute_overlay_from_base -> ResidualLatticeMerger parameters
    out_ov.square().mean().backward()
    assert merger.net[-1].weight.grad is not None
    assert float(merger.net[-1].weight.grad.abs().sum().item()) > 0.0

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
    assert row["lattice_round"]["hindsight_notes_added"] >= 0
    assert row["lattice_round"]["seesaw_touched_nodes"] > 0
