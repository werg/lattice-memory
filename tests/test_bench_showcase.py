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
    assert report["meta"]["preset"] == "micro"

    # 2. Task Suite B real-text shard mode smoke
    txt_file = tmp_path / "sample_corpus.txt"
    txt_file.write_text(("The curved-walk graded lattice stores structured facts cleanly. " * 200) + "\n")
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
            "--skip-baselines",
        ]
    )
    rep_txt = run_showcase(args_txt)
    assert rep_txt["mode"] == "text_shard"
    assert rep_txt["results"]["NanoLattice"]["val_ppl"] > 0.0
