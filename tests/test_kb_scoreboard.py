"""Unit tests for counterfactual swap scoreboard, BM25 RAG baseline, and kb_source decomposition."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from bench.olmicro_lattice import OLMICRO_MODEL_ID, OlmicroLatticeModel, load_olmicro_tokenizer
from bench.run_kb_scoreboard import build_counterfactual_episode
from bench.run_olmicro_ladder import BM25Index
from lattice_memory import LatticeConfig

_OLMICRO_CACHE = (
    Path.home() / ".cache/huggingface/hub/models--allenai--olmicro-275m-base"
)


def test_counterfactual_episode_and_bm25_invariants() -> None:
    ep = build_counterfactual_episode(24, n_absent=6, seed=123)
    assert len(ep.facts_a) == 24
    assert len(ep.facts_b) == 24
    assert len(ep.absent) == 6
    for fa, fb in zip(ep.facts_a, ep.facts_b, strict=False):
        assert fa.prompt == fb.prompt
        assert fa.answer != fb.answer, "Swapped episode must strictly contradict Set A!"
        assert fa.answer not in fa.prompt, "Answer must never leak into prompt!"
    for fab in ep.absent:
        assert fab.answer == "NONE"

    bm25 = BM25Index([f.doc for f in ep.facts_a])
    hits = sum(1 for f in ep.facts_a if bm25.top1(f.prompt) == f.doc)
    assert hits >= 22, f"Expected BM25 top-1 recall >= 22/24, got {hits}/24"


@pytest.mark.skipif(not _OLMICRO_CACHE.exists(), reason="allenai/olmicro-275m-base not cached locally")
def test_olmicro_kb_source_decomposition() -> None:
    torch.manual_seed(0)
    tok = load_olmicro_tokenizer(OLMICRO_MODEL_ID)
    cfg = LatticeConfig(
        key_dim=64,
        value_dim=64,
        simplex_dim=8,
        num_paths=4,
        dyadic_depths=(2, 3),
        router_hidden_dim=64,
        router_num_layers=2,
        scratchpad_dim=64,
        walker_ffn_mult=1.0,
        dtype="float32",
        seed=0,
    )
    m = OlmicroLatticeModel(
        lattice_config=cfg,
        num_queries=2,
        num_kv_prefix_tokens=2,
        channel_context_dim=64,
        hyper_lora_rank=4,
        channel_dropout_prob=0.0,
        init_gate=0.25,
        num_read_stages=1,
        kv_salience_top_k=0,
        exact_salience_top_k=0,
        exact_kv_top_k=8,
        unfreeze_mode="none",
        dtype=torch.float32,
        seed=0,
    )
    m.eval()
    docs = torch.tensor(
        [tok.encode("Record: The code for Vault-BABA0001 is ZOX-412.", add_special_tokens=False)[:16]],
        dtype=torch.long,
    )
    m.ingest_per_token_documents(docs, clear_first=True)
    q = torch.tensor(
        [tok.encode("Question: What is the code for Vault-BABA0001?\nAnswer:", add_special_tokens=False)[:16]],
        dtype=torch.long,
    )
    with torch.no_grad():
        l_blank = m(q, blank_kb=True)["logits"]
        l_exact = m(q, blank_kb=False, kb_source="exact_kv_only")["logits"]
        l_lat = m(q, blank_kb=False, kb_source="lattice_only")["logits"]
        l_both = m(q, blank_kb=False, kb_source="both")["logits"]
        g_exact = m.generate_ar(q, max_new_tokens=3, blank_kb=False, kb_source="exact_kv_only")
    assert g_exact.shape == (1, 3)
    assert float((l_exact - l_blank).abs().max().item()) > 1e-4
    assert float((l_lat - l_blank).abs().max().item()) > 1e-4
    assert float((l_both - l_exact).abs().max().item()) > 1e-4
