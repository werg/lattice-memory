"""Minimal, hackable NanoChat-style showcase and iteration bench for ``lattice-memory``."""

from __future__ import annotations

from bench.baselines import (
    BaseBenchModel,
    EngramBaseline,
    KBControlProjector,
    KBFFNHyperLoRA,
    KBKVEditor,
    LatticeSourceWriter,
    ModelOutput,
    NanoLatticeModel,
    NoKBModel,
    ProductKeyBaseline,
)
from bench.nano_lm import (
    PRESETS,
    KBInjectionPayload,
    MuonAdamW,
    NanoLMConfig,
    NanoTransformer,
    RMSNorm,
    build_muon_adamw,
    zeropower_via_newtonschulz5,
)
from bench.tasks import (
    BenchTokenizer,
    FactItem,
    MultiDomainBenchmark,
    TextShardBenchmark,
)

__all__ = [
    "PRESETS",
    "NanoLMConfig",
    "KBInjectionPayload",
    "RMSNorm",
    "NanoTransformer",
    "MuonAdamW",
    "build_muon_adamw",
    "zeropower_via_newtonschulz5",
    "ModelOutput",
    "BaseBenchModel",
    "NoKBModel",
    "EngramBaseline",
    "ProductKeyBaseline",
    "LatticeSourceWriter",
    "KBKVEditor",
    "KBFFNHyperLoRA",
    "KBControlProjector",
    "NanoLatticeModel",
    "BenchTokenizer",
    "FactItem",
    "MultiDomainBenchmark",
    "TextShardBenchmark",
]
