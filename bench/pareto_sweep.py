"""Iso-Active-Param / Equivalent-Dense-Size Pareto Sweep Runner (``bench.pareto_sweep``).

Compares the **Dense 2026 NanoChat Frontier** (``micro`` -> ``tiny`` -> ``small`` -> ``nanochat-d12``)
against **NanoLattice Externalization** at ``100M`` / ``1B`` / ``10B+`` stored parameters (`int4` +
optional tiered disk `mmap`) on ``10k–50k`` facts where dense models hit a hard parametric capacity wall.

Automatically fits a log-linear scaling law ``NLL = a - b * log10(ActiveParams)`` to the dense
``NoKB`` frontier and computes the headline **Equivalent Dense Parameter Multiplier** achieved by
externalizing knowledge into the shared curved-walk graded lattice at identical active FLOPs!

Usage:
  # Fast ~3-5 min GPU Pareto sweep on 4,096 facts (micro/tiny/small NoKB vs tiny+100M / tiny+1.13B NanoLattice)
  python -m bench.pareto_sweep --mode quick --device cuda --out-json /tmp/pareto_quick.json

  # Full 10k-50k fact scaling-law sweep including nanochat-d12 (85M active) and 10B+ mmap NanoLattice
  python -m bench.pareto_sweep --mode full --device cuda --mmap-dir /tmp/pareto_mmap_10b --out-json /tmp/pareto_full.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Sequence

import torch

from bench.baselines import NanoLatticeModel, NoKBModel
from bench.nano_lm import PRESETS, NanoLMConfig
from bench.run_showcase import (
    _fmt_params,
    _resolve_device,
    evaluate_queries,
    train_baseline_model,
    train_nanolattice_model,
)
from bench.tasks import MultiDomainBenchmark
from lattice_memory import LatticeConfig


@dataclass(frozen=True)
class SweepPoint:
    """One arm in the Iso-Active-Param / Equivalent-Dense-Size Pareto matrix."""

    label: str
    kind: str  # "dense" | "lattice"
    preset: str
    depths: tuple[int, ...] = (2, 3, 4, 5, 6, 7)
    key_dim: int | None = None
    value_dim: int | None = None
    mem_dtype: str = "bfloat16"
    offload_min_depth: int | None = None
    num_paths: int = 8
    hyper_lora_rank: int = 32


def _fit_dense_scaling_law(dense_points: Sequence[dict[str, Any]], metric: str = "paraphrase") -> tuple[float, float] | None:
    """Fit ``nll = a - b * log10(active_params)`` via ordinary least squares over >= 2 dense points."""
    xs = [math.log10(max(1, int(p["active_params"]))) for p in dense_points]
    ys = [float(p[metric]["nll"]) for p in dense_points]
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    var_x = sum((x - mx) ** 2 for x in xs)
    if var_x < 1e-9:
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var_x
    intercept = my - slope * mx
    # b = -slope (> 0 when larger dense models achieve lower NLL)
    return intercept, -slope


def estimate_equivalent_dense_params(
    nll: float,
    law: tuple[float, float] | None,
    *,
    max_cap_params: float = 1e12,
) -> float | None:
    """Invert ``nll = a - b * log10(P_eq)`` -> ``P_eq`` (clamped to ``max_cap_params``)."""
    if law is None:
        return None
    a, b = law
    if b <= 1e-4:
        return None
    log10_p = (a - float(nll)) / b
    log10_p = max(4.0, min(math.log10(max_cap_params), log10_p))
    return 10.0**log10_p


def build_sweep_points(mode: str, *, mmap_dir: str | None) -> list[SweepPoint]:
    if mode == "smoke":
        return [
            SweepPoint("NoKB-micro", "dense", "micro"),
            SweepPoint("NoKB-tiny", "dense", "tiny"),
            SweepPoint("NanoLattice-micro-10M", "lattice", "micro", depths=(2, 3, 4, 5), value_dim=64, mem_dtype="float32", hyper_lora_rank=16),
        ]
    if mode == "quick":
        return [
            SweepPoint("NoKB-micro", "dense", "micro"),
            SweepPoint("NoKB-tiny", "dense", "tiny"),
            SweepPoint("NoKB-small", "dense", "small"),
            SweepPoint(
                "NanoLattice-tiny-31M",
                "lattice",
                "tiny",
                depths=(2, 3, 4, 5, 6, 7),
                key_dim=256,
                value_dim=128,
                mem_dtype="bfloat16",
                hyper_lora_rank=16,
            ),
            SweepPoint(
                "NanoLattice-tiny-125M",
                "lattice",
                "tiny",
                depths=(2, 3, 4, 5, 6, 7),
                key_dim=256,
                value_dim=512,
                mem_dtype="bfloat16",
                hyper_lora_rank=32,
            ),
            SweepPoint(
                "NanoLattice-tiny-1.13B-int4",
                "lattice",
                "tiny",
                depths=(2, 3, 4, 5, 6, 7, 8),
                key_dim=256,
                value_dim=1536,
                mem_dtype="int4",
                hyper_lora_rank=32,
            ),
        ]
    # Full 4-point dense frontier (micro -> tiny -> small -> nanochat-d12) + 100M / 1.13B / 10.4B mmap lattice!
    return [
        SweepPoint("NoKB-micro", "dense", "micro"),
        SweepPoint("NoKB-tiny", "dense", "tiny"),
        SweepPoint("NoKB-small", "dense", "small"),
        SweepPoint("NoKB-nanochat-d12", "dense", "nanochat-d12"),
        SweepPoint(
            "NanoLattice-tiny-125M",
            "lattice",
            "tiny",
            depths=(2, 3, 4, 5, 6, 7),
            key_dim=256,
            value_dim=512,
            mem_dtype="bfloat16",
            hyper_lora_rank=32,
        ),
        SweepPoint(
            "NanoLattice-tiny-1.13B-int4",
            "lattice",
            "tiny",
            depths=(2, 3, 4, 5, 6, 7, 8),
            key_dim=256,
            value_dim=1536,
            mem_dtype="int4",
            hyper_lora_rank=32,
        ),
        SweepPoint(
            "NanoLattice-small-10.4B-mmap-int4",
            "lattice",
            "small",
            depths=(2, 3, 4, 5, 6, 7, 8, 9),
            key_dim=256,
            value_dim=4096 if mmap_dir else 2048,
            mem_dtype="int4",
            offload_min_depth=8 if mmap_dir else None,
            num_paths=16,
            hyper_lora_rank=32,
        ),
    ]


def format_pareto_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = report["meta"]
    lines.append(
        f"# NanoLattice Iso-Active-Param Pareto Sweep (`{meta['mode']}` | `{meta['n_train_facts']}` train facts | `{meta['steps']}` steps)"
    )
    if report.get("dense_scaling_law"):
        a, b = report["dense_scaling_law"]["intercept"], report["dense_scaling_law"]["slope_per_decade"]
        lines.append(f"Dense NanoChat scaling fit: `Paraphrase NLL = {a:.3f} - {b:.3f} * log10(ActiveParams)`\n")
    lines.append(
        "| Arm | Active Params | Stored Mem | Paraphrase NLL (EM) | Hot-Swap NLL (EM) | Equiv. Dense Size | Active Multiplier | Step (ms) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in report["points"]:
        pa = row["paraphrase"]
        hs = row["hotswap"]
        eq = _fmt_params(int(row["equiv_dense_params"])) if row.get("equiv_dense_params") else "-"
        mult = f"**{row['active_param_multiplier']:.1f}x**" if row.get("active_param_multiplier") else "-"
        lines.append(
            f"| **{row['label']}** | {_fmt_params(row['active_params'])} | {_fmt_params(row['stored_memory_params'])} | "
            f"{pa['nll']:.3f} ({pa['exact_acc'] * 100:.1f}%) | {hs['nll']:.3f} ({hs['exact_acc'] * 100:.1f}%) | "
            f"{eq} | {mult} | {row['train']['step_ms']:.1f} |"
        )
    return "\n".join(lines)


def run_pareto_sweep(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = _resolve_device(args.device)

    bench = MultiDomainBenchmark(
        n_train_facts=args.n_train_facts,
        n_hotswap_facts=args.n_hotswap_facts,
        n_seesaw_facts=32,
        n_expert_facts=32,
        seed=args.seed,
    )
    points_spec = build_sweep_points(args.mode, mmap_dir=args.mmap_dir)
    eval_train_facts = bench.train_facts[: min(len(bench.train_facts), 512)]
    train_doc_ids, train_cue, train_end = bench.encode_documents(bench.train_facts, device=device, expand_multihop=True)
    hs_doc_ids, hs_cue, hs_end = bench.encode_documents(bench.hotswap_facts, device=device, expand_multihop=True)
    pad_id = bench.tokenizer.pad_id

    results: list[dict[str, Any]] = []
    for sp in points_spec:
        preset_kw = dict(PRESETS[sp.preset])
        lm_cfg = NanoLMConfig(vocab_size=bench.vocab_size, **preset_kw)  # type: ignore[arg-type]
        if sp.kind == "dense":
            model = NoKBModel(lm_cfg)
            print(
                f"[pareto] Training {sp.label} ({_fmt_params(model.active_param_count())} active / 0 mem) ...",
                flush=True,
            )
            tr = train_baseline_model(
                model,
                bench,
                steps=args.steps,
                batch_size=args.batch_size,
                muon_lr=args.muon_lr,
                adamw_lr=args.lr,
                device=device,
                seed=args.seed,
            )
            para = evaluate_queries(model, bench, eval_train_facts, style="paraphrase_eval", device=device)
            hs = evaluate_queries(model, bench, bench.hotswap_facts, style="paraphrase_eval", device=device)
        else:
            key_d = sp.key_dim if sp.key_dim is not None else min(256, lm_cfg.n_embd)
            val_d = sp.value_dim if sp.value_dim is not None else min(256, lm_cfg.n_embd)
            mm_dir = str(Path(args.mmap_dir) / sp.label) if (args.mmap_dir and sp.offload_min_depth is not None) else None
            lat_cfg = LatticeConfig(
                key_dim=key_d,
                value_dim=val_d,
                simplex_dim=16,
                num_paths=sp.num_paths,
                dyadic_depths=sp.depths,
                router_hidden_dim=min(2048, max(512, lm_cfg.n_embd * 2)),
                router_num_layers=2,
                state_conditioned_router=True,
                dtype=sp.mem_dtype,
                offload_min_depth=sp.offload_min_depth,
                mmap_dir=mm_dir,
                seed=args.seed,
            )
            model = NanoLatticeModel(
                lm_cfg,
                lattice_config=lat_cfg,
                num_queries=4,
                hyper_lora_rank=sp.hyper_lora_rank,
                seed=args.seed,
            )
            print(
                f"[pareto] Training {sp.label} ({_fmt_params(model.active_param_count())} active / "
                f"{_fmt_params(model.stored_memory_param_count())} mem) ...",
                flush=True,
            )
            tr = train_nanolattice_model(
                model,
                bench,
                steps=args.steps,
                batch_size=args.batch_size,
                muon_lr=args.muon_lr,
                adamw_lr=args.lr,
                device=device,
                seed=args.seed,
            )
            model.ingest_documents(train_doc_ids, train_cue, train_end, pad_id=pad_id, clear_first=True)
            para = evaluate_queries(model, bench, eval_train_facts, style="paraphrase_eval", device=device)
            model.ingest_documents(hs_doc_ids, hs_cue, hs_end, pad_id=pad_id, clear_first=True)
            hs = evaluate_queries(model, bench, bench.hotswap_facts, style="paraphrase_eval", device=device)
            model.memory.close_mmap()

        results.append(
            {
                "label": sp.label,
                "kind": sp.kind,
                "preset": sp.preset,
                "active_params": model.active_param_count(),
                "stored_memory_params": model.stored_memory_param_count(),
                "train": tr,
                "paraphrase": para,
                "hotswap": hs,
            }
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    dense_rows = [r for r in results if r["kind"] == "dense"]
    law = _fit_dense_scaling_law(dense_rows, metric="paraphrase")
    for r in results:
        if r["kind"] == "lattice":
            eq_p = estimate_equivalent_dense_params(r["paraphrase"]["nll"], law)
            r["equiv_dense_params"] = eq_p
            r["active_param_multiplier"] = (eq_p / max(r["active_params"], 1)) if eq_p is not None else None
        else:
            r["equiv_dense_params"] = float(r["active_params"])
            r["active_param_multiplier"] = 1.0

    report: dict[str, Any] = {
        "meta": {
            "mode": args.mode,
            "device": str(device),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "n_train_facts": args.n_train_facts,
            "n_hotswap_facts": args.n_hotswap_facts,
            "seed": args.seed,
        },
        "dense_scaling_law": (
            {"intercept": round(law[0], 4), "slope_per_decade": round(law[1], 4)} if law is not None else None
        ),
        "points": results,
    }
    print("\n" + format_pareto_markdown(report) + "\n", flush=True)
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[pareto] Wrote JSON report to {p}", flush=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Iso-Active-Param / Equivalent-Dense-Size Pareto Sweep for NanoLattice")
    ap.add_argument("--mode", choices=("smoke", "quick", "full"), default="quick")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--muon-lr", type=float, default=2e-2)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--n-train-facts", type=int, default=4096)
    ap.add_argument("--n-hotswap-facts", type=int, default=192)
    ap.add_argument("--mmap-dir", default=None, help="Optional directory for 10B+ disk-mmap tables in --mode full")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default=None)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    run_pareto_sweep(args)


if __name__ == "__main__":
    main()
