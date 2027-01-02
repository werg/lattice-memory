"""Matched Dense ``allenai/olmicro`` Scaling Ladder Benchmark (``275M -> 450M -> 810M -> 1.4B``).

Trains and evaluates AllenAI's Nov-2026 matched dense model ladder (``olmicro-275m-base``,
``olmicro-450m-base``, ``olmicro-810m-base``, ``olmicro-1.4b-base``) on the **exact same**
seed-42 training stream, upper-layer unfreeze policy, optimizer, and unseen evaluation splits
as ``bench.run_olmicro_eval``, and compares every rung head-to-head against our
``olmicro-275m-base + 1.51B INT4`` Two-Speed Writable KB receipt to compute the exact
**Equivalent Dense Parameter Multiplier** per benchmark!
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import gc
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from bench.agent_datasets import file_hit_match, sql_exec_tokens_f1, tool_name_match
from bench.olmicro_lattice import OLMICRO_MODEL_ID, load_olmicro_tokenizer
from bench.real_general_eval import RealQAExample, qa_exact_and_f1
from bench.run_olmicro_eval import OlmicroRealSuite, _apply_cuda_memory_cap
from bench.run_showcase import _autocast_ctx, _fmt_params, _resolve_device, _sync_device

__all__ = ["BM25Index", "DEFAULT_LADDER", "build_arg_parser", "run_olmicro_ladder"]

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class BM25Index:
    """Zero-dependency BM25 lexical retriever over an eval document pool (text-RAG baseline)."""

    def __init__(self, docs: Sequence[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = list(docs)
        self.k1 = float(k1)
        self.b = float(b)
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        df: Counter[str] = Counter()
        for d in self.docs:
            toks = _TOKEN_RE.findall(d.lower())
            tf = Counter(toks)
            self._doc_tfs.append(tf)
            self._doc_lens.append(len(toks))
            for t in tf:
                df[t] += 1
        n_docs = max(1, len(self.docs))
        self._avgdl = sum(self._doc_lens) / float(n_docs) if self._doc_lens else 1.0
        self._idf = {t: math.log((n_docs - f + 0.5) / (f + 0.5) + 1.0) for t, f in df.items()}

    def top1(self, query: str) -> str:
        if not self.docs:
            return ""
        q_toks = _TOKEN_RE.findall(query.lower())
        best_i, best_s = 0, -1.0
        avgdl = max(self._avgdl, 1e-6)
        for i, tf in enumerate(self._doc_tfs):
            dl = self._doc_lens[i]
            s = 0.0
            for qt in q_toks:
                f = tf.get(qt, 0)
                if f > 0:
                    idf = self._idf.get(qt, 0.0)
                    s += idf * (f * (self.k1 + 1.0)) / (f + self.k1 * (1.0 - self.b + self.b * dl / avgdl))
            if s > best_s:
                best_s = s
                best_i = i
        return self.docs[best_i]


def _augment_with_context(
    exs: Sequence[RealQAExample],
    *,
    mode: str,
    bm25: BM25Index | None = None,
    max_doc_chars: int = 520,
) -> list[RealQAExample]:
    if mode == "none":
        return list(exs)
    out: list[RealQAExample] = []
    for ex in exs:
        if mode == "oracle":
            doc = ex.docs[0] if ex.docs else ""
        elif mode == "bm25":
            doc = bm25.top1(ex.prompt) if bm25 is not None else (ex.docs[0] if ex.docs else "")
        else:
            doc = ""
        doc_s = doc[:max_doc_chars].strip()
        p_new = f"Context: {doc_s}\n{ex.prompt}" if doc_s else ex.prompt
        out.append(replace(ex, prompt=p_new))
    return out

DEFAULT_LADDER: tuple[str, ...] = (
    "allenai/olmicro-275m-base",
    "allenai/olmicro-450m-base",
    "allenai/olmicro-810m-base",
    "allenai/olmicro-1.4b-base",
)


@torch.no_grad()
def _eval_dense_lm(
    lm: Any,
    suite: OlmicroRealSuite,
    corpus_chunks: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 4,
    batches: int = 8,
) -> dict[str, Any]:
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    lm.eval()
    in_corpus = set(corpus_chunks.reshape(-1).tolist())
    rng = random.Random(999)
    tot_l = tot_n = rare_l = rare_n = echo_l = echo_n = 0.0
    for _ in range(batches):
        mc = suite.sample_lm_multichunk("val", batch_size, 2, rng, device=device)
        curr_c = mc[:, 1, :]
        with _autocast_ctx(device, amp_dt):
            logits = lm(input_ids=curr_c, use_cache=False).logits
        sl = logits[:, :-1, :].float()
        sy = curr_c[:, 1:]
        pt = F.cross_entropy(sl.reshape(-1, sl.shape[-1]), sy.reshape(-1), reduction="none").reshape_as(sy)
        tot_l += float(pt.sum().item())
        tot_n += float(sy.numel())
        for r_ids, r_ls in zip(sy.cpu().tolist(), pt.cpu().tolist()):
            for tid, lv in zip(r_ids, r_ls):
                if tid in suite.rare_set:
                    rare_l += lv
                    rare_n += 1.0
                    if tid in in_corpus:
                        echo_l += lv
                        echo_n += 1.0
    v_nll = tot_l / max(tot_n, 1.0)
    return {
        "val_nll": round(v_nll, 4),
        "ppl": round(math.exp(min(v_nll, 20.0)), 2),
        "rare_nll": round(rare_l / max(rare_n, 1.0), 4) if rare_n > 0 else round(v_nll, 4),
        "echo_nll": round(echo_l / max(echo_n, 1.0), 4) if echo_n > 0 else round(v_nll, 4),
    }


@torch.no_grad()
def _generate_dense_ar(
    lm: Any,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_id: int,
    stop_ids: set[int],
) -> torch.Tensor:
    out = lm(input_ids=prompt_ids, use_cache=True)
    pkv = out.past_key_values
    nxt = out.logits[:, -1, :].float().argmax(dim=-1, keepdim=True)
    gen = [nxt]
    if int(nxt[0, 0].item()) in stop_ids:
        return nxt
    for _ in range(max(0, int(max_new_tokens) - 1)):
        out = lm(input_ids=nxt, past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        nxt = out.logits[:, -1, :].float().argmax(dim=-1, keepdim=True)
        gen.append(nxt)
        if int(nxt[0, 0].item()) in stop_ids:
            break
    return torch.cat(gen, dim=1)


@torch.no_grad()
def _eval_dense_qa(
    lm: Any,
    suite: OlmicroRealSuite,
    exs: Sequence[RealQAExample],
    *,
    device: torch.device,
    max_prompt_len: int = 128,
    max_new_tokens: int = 32,
    max_gen_eval: int = 32,
) -> dict[str, Any]:
    if not exs:
        return {"ans_nll": 0.0, "em": 0.0, "f1": 0.0}
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    lm.eval()
    tot_l = tot_n = 0.0
    for st in range(0, len(exs), 8):
        sub = exs[st : st + 8]
        inp, lbl, am, _ = suite.encode_qa_causal_batch(sub, device=device, max_prompt_len=max_prompt_len, max_ans_len=max_new_tokens)
        with _autocast_ctx(device, amp_dt):
            logits = lm(input_ids=inp, attention_mask=am, use_cache=False).logits
        sl = logits[:, :-1, :].float()
        sy = lbl[:, 1:]
        pt = F.cross_entropy(sl.reshape(-1, sl.shape[-1]), sy.reshape(-1), ignore_index=-100, reduction="none").reshape_as(sy)
        m = sy != -100
        nm = float(m.sum().item())
        if nm > 0:
            tot_l += float(pt[m].sum().item())
            tot_n += nm
    ans_nll = tot_l / max(tot_n, 1.0)

    eval_gen = exs[: min(len(exs), max(0, int(max_gen_eval)))]
    em_sum = f1_sum = tool_sum = file_sum = sql_f1_sum = 0.0
    tool_tot = file_tot = sql_tot = 0
    tot_tok = 0
    stops = {suite.eos_id, suite.nl_id}
    _sync_device(device)
    t0 = time.perf_counter()
    for ex in eval_gen:
        p_ids = suite.tok.encode(ex.prompt, add_special_tokens=False)[:max_prompt_len] or [suite.eos_id]
        pt_in = torch.tensor([p_ids], dtype=torch.long, device=device)
        with _autocast_ctx(device, amp_dt):
            gen = _generate_dense_ar(lm, pt_in, max_new_tokens=max_new_tokens, eos_id=suite.eos_id, stop_ids=stops)
        g_ids = [int(t) for t in gen[0].tolist() if int(t) not in stops]
        pred = suite.tok.decode(g_ids, skip_special_tokens=True).strip()
        em, f1 = qa_exact_and_f1(pred, ex.answer)
        em_sum += em
        f1_sum += f1
        if ex.family in ("agent_tool", "dolci_tool"):
            tool_sum += tool_name_match(pred, ex.answer)
            tool_tot += 1
        if ex.family == "swe_polybench":
            file_sum += file_hit_match(pred, ex.answer)
            file_tot += 1
        if ex.family in ("bird_sql", "sqlgym"):
            sql_f1_sum += sql_exec_tokens_f1(pred, ex.answer)
            sql_tot += 1
        tot_tok += max(1, int(gen.shape[1]))
    _sync_device(device)
    dt = max(time.perf_counter() - t0, 1e-6)
    res: dict[str, Any] = {
        "ans_nll": round(ans_nll, 4),
        "em": round(em_sum / max(len(eval_gen), 1), 4),
        "f1": round(f1_sum / max(len(eval_gen), 1), 4),
        "tok_per_s": round(tot_tok / dt, 1) if eval_gen else 0.0,
        "total": len(exs),
    }
    if tool_tot > 0:
        res["tool_name_acc"] = round(tool_sum / tool_tot, 4)
    if file_tot > 0:
        res["file_hit_acc"] = round(file_sum / file_tot, 4)
    if sql_tot > 0:
        res["sql_tok_f1"] = round(sql_f1_sum / sql_tot, 4)
    return res


def _fit_equiv_dense_params(points: list[tuple[int, float]], kb_val: float, *, lower_is_better: bool) -> dict[str, Any]:
    """Fit ``metric = a + b * log(params)`` over dense ladder rungs to estimate equivalent dense size."""
    if len(points) < 2:
        return {}
    xs = [math.log(float(p)) for p, _ in points]
    ys = [float(v) for _, v in points]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    if abs(den) < 1e-12:
        return {}
    slope = num / den
    intercept = my - slope * mx
    # Only extrapolate when the dense ladder actually improves monotonically with scale!
    valid_dir = (slope < -1e-4) if lower_is_better else (slope > 1e-4)
    out: dict[str, Any] = {"slope_per_ln_param": round(slope, 5), "kb_value": round(kb_val, 4)}
    if valid_dir:
        log_eq = max(math.log(1e7), min(math.log(1e12), (kb_val - intercept) / slope))
        eq_p = math.exp(log_eq)
        out["equiv_dense_params"] = int(round(eq_p))
        out["equiv_dense_str"] = _fmt_params(int(round(eq_p)))
        out["multiplier_vs_275m"] = round(eq_p / 275e6, 2)
    return out


def run_olmicro_ladder(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = _resolve_device(args.device)
    capped_gb = _apply_cuda_memory_cap(device, args.cuda_memory_gb)
    if capped_gb is not None:
        print(f"[ladder] Enforced CUDA memory cap: {capped_gb:.1f} GiB", flush=True)
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32

    tok = load_olmicro_tokenizer(OLMICRO_MODEL_ID)
    agent_fams = tuple(x.strip() for x in args.agent_families.split(",") if x.strip())
    suite = OlmicroRealSuite(
        tok,
        seq_len=args.seq_len,
        max_lm_tokens=args.max_lm_tokens,
        n_hotpot_train=args.n_hotpot_train,
        n_hotpot_eval=args.n_hotpot_eval,
        agent_train_per_family=args.agent_train_per_family,
        agent_eval_per_family=args.agent_eval_per_family,
        agent_families=agent_fams,
        seed=args.seed,
    )
    val_corpus = suite.val_corpus_chunks(args.corpus_chunks, device=device)
    models_list = [m.strip() for m in args.models.split(",") if m.strip()]
    rungs: dict[str, Any] = {}

    for model_id in models_list:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        print(f"[ladder] === Loading {model_id} ===", flush=True)
        lm = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, dtype=amp_dt).to(device)
        n_params = sum(p.numel() for p in lm.parameters())
        n_layers = int(lm.config.num_hidden_layers)
        # Match Olmicro-275M's exact ~60% upper-layer unfreeze fraction across the ladder!
        unfreeze_from = max(0, int(round(n_layers * 0.40)))
        for p in lm.parameters():
            p.requires_grad_(False)
        for li in range(unfreeze_from, n_layers):
            for p in lm.model.layers[li].parameters():
                p.requires_grad_(True)
        for p in lm.model.norm.parameters():
            p.requires_grad_(True)
        for p in lm.lm_head.parameters():
            p.requires_grad_(True)
        trainable = [p for p in lm.parameters() if p.requires_grad]

        # Vanilla zero-shot baseline before SFT
        van_lm = _eval_dense_lm(lm, suite, val_corpus, device=device, batch_size=2)
        van_hp = _eval_dense_qa(lm, suite, suite.hotpot_eval, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=20, max_gen_eval=args.eval_gen_limit)
        van_bd = _eval_dense_qa(lm, suite, suite.bird_eval, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=36, max_gen_eval=args.eval_gen_limit)
        print(f"[ladder] {model_id} ({_fmt_params(n_params)}, layers={n_layers}, unfreeze>={unfreeze_from}) vanilla LM={van_lm['ppl']} HP={van_hp['f1']:.3f} BIRD={van_bd['f1']:.3f}", flush=True)

        # Matched SFT on exact same seed-42 data stream & LR as OlmicroLattice backbone!
        base_lr = args.lr * args.backbone_lr_scale
        opt = torch.optim.AdamW(trainable, lr=base_lr, weight_decay=0.01, fused=device.type == "cuda")
        rng = random.Random(args.seed)
        lm.train()
        t0 = time.perf_counter()
        for step in range(args.steps):
            prog = float(step) / max(1.0, float(args.steps))
            warm = min(1.0, float(step + 1) / max(1.0, 0.08 * args.steps))
            lr_s = warm * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for g in opt.param_groups:
                g["lr"] = base_lr * lr_s
            opt.zero_grad(set_to_none=True)
            with _autocast_ctx(device, amp_dt):
                if step % 3 == 0:
                    mc = suite.sample_lm_multichunk("train", max(1, args.batch_size // 2), 2, rng, device=device)
                    curr_c = mc[:, 1, :]
                    logits = lm(input_ids=curr_c, use_cache=False).logits
                    sl = logits[:, :-1, :].float()
                    sy = curr_c[:, 1:]
                    loss = F.cross_entropy(sl.reshape(-1, sl.shape[-1]), sy.reshape(-1))
                else:
                    sub = [suite.qa_train[rng.randrange(len(suite.qa_train))] for _ in range(min(args.qa_batch_size, len(suite.qa_train)))]
                    qx, qy, qam, _ = suite.encode_qa_causal_batch(sub, device=device, max_prompt_len=args.max_prompt_len, max_ans_len=36)
                    logits = lm(input_ids=qx, attention_mask=qam, use_cache=False).logits
                    sl = logits[:, :-1, :].float()
                    sy = qy[:, 1:]
                    loss = F.cross_entropy(sl.reshape(-1, sl.shape[-1]), sy.reshape(-1), ignore_index=-100)
            if bool(torch.isfinite(loss).item()):
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                if bool(torch.isfinite(gn).item()):
                    opt.step()
            if (step + 1) % max(1, args.steps // 4) == 0 or (step + 1) == args.steps:
                ms = ((time.perf_counter() - t0) * 1000.0) / (step + 1)
                pk = (float(torch.cuda.max_memory_allocated(device)) / float(1 << 30)) if device.type == "cuda" else 0.0
                print(f"  [ladder] {model_id} step {step+1}/{args.steps} | loss={float(loss.detach()):.3f} peak={pk:.1f}G | {ms:.1f} ms/step", flush=True)
        _sync_device(device)
        step_ms = ((time.perf_counter() - t0) * 1000.0) / max(args.steps, 1)

        ft_lm = _eval_dense_lm(lm, suite, val_corpus, device=device, batch_size=2)
        ft_hp = _eval_dense_qa(lm, suite, suite.hotpot_eval, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=20, max_gen_eval=args.eval_gen_limit)
        ft_bd = _eval_dense_qa(lm, suite, suite.bird_eval, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=36, max_gen_eval=args.eval_gen_limit)
        # Document-in-prompt ceiling (oracle) + BM25 Text-RAG bar (honest non-handicapped reference!)
        hp_bm25 = BM25Index(list({d for ex in suite.hotpot_eval for d in ex.docs}))
        bd_bm25 = BM25Index(list({d for ex in suite.bird_eval for d in ex.docs}))
        ctx_plen = args.max_prompt_len + 160
        ft_hp_oracle = _eval_dense_qa(lm, suite, _augment_with_context(suite.hotpot_eval, mode="oracle"), device=device, max_prompt_len=ctx_plen, max_new_tokens=20, max_gen_eval=args.eval_gen_limit)
        ft_hp_bm25 = _eval_dense_qa(lm, suite, _augment_with_context(suite.hotpot_eval, mode="bm25", bm25=hp_bm25), device=device, max_prompt_len=ctx_plen, max_new_tokens=20, max_gen_eval=args.eval_gen_limit)
        ft_bd_oracle = _eval_dense_qa(lm, suite, _augment_with_context(suite.bird_eval, mode="oracle"), device=device, max_prompt_len=ctx_plen, max_new_tokens=36, max_gen_eval=args.eval_gen_limit)
        ft_bd_bm25 = _eval_dense_qa(lm, suite, _augment_with_context(suite.bird_eval, mode="bm25", bm25=bd_bm25), device=device, max_prompt_len=ctx_plen, max_new_tokens=36, max_gen_eval=args.eval_gen_limit)
        ft_ag: dict[str, Any] = {}
        ft_ag_oracle: dict[str, Any] = {}
        ft_ag_bm25: dict[str, Any] = {}
        for fam, exs_f in suite.agent_eval.items():
            ft_ag[fam] = _eval_dense_qa(lm, suite, exs_f, device=device, max_prompt_len=args.max_prompt_len, max_new_tokens=36, max_gen_eval=args.eval_gen_limit)
            ag_bm25 = BM25Index(list({d for ex in exs_f for d in ex.docs}))
            ft_ag_oracle[fam] = _eval_dense_qa(lm, suite, _augment_with_context(exs_f, mode="oracle"), device=device, max_prompt_len=ctx_plen, max_new_tokens=36, max_gen_eval=args.eval_gen_limit)
            ft_ag_bm25[fam] = _eval_dense_qa(lm, suite, _augment_with_context(exs_f, mode="bm25", bm25=ag_bm25), device=device, max_prompt_len=ctx_plen, max_new_tokens=36, max_gen_eval=args.eval_gen_limit)

        peak_gb = round(float(torch.cuda.max_memory_allocated(device)) / float(1 << 30), 2) if device.type == "cuda" else 0.0
        rungs[model_id] = {
            "params": n_params,
            "params_str": _fmt_params(n_params),
            "num_layers": n_layers,
            "step_ms": round(step_ms, 2),
            "peak_cuda_gb": peak_gb,
            "vanilla": {"lm": van_lm, "hotpotqa": van_hp, "bird_sql": van_bd},
            "finetuned": {
                "lm": ft_lm,
                "hotpotqa": ft_hp,
                "bird_sql": ft_bd,
                "agent_tasks": ft_ag,
                "oracle_in_prompt": {"hotpotqa": ft_hp_oracle, "bird_sql": ft_bd_oracle, "agent_tasks": ft_ag_oracle},
                "bm25_rag_in_prompt": {"hotpotqa": ft_hp_bm25, "bird_sql": ft_bd_bm25, "agent_tasks": ft_ag_bm25},
            },
        }
        print(
            f"[ladder] DONE {model_id}: LM ppl={ft_lm['ppl']} | HP f1={ft_hp['f1']:.3f} (bm25={ft_hp_bm25['f1']:.3f}, oracle={ft_hp_oracle['f1']:.3f}) | "
            f"BIRD f1={ft_bd['f1']:.3f} (bm25={ft_bd_bm25['f1']:.3f}, oracle={ft_bd_oracle['f1']:.3f}) | "
            f"SQLGym f1={ft_ag.get('sqlgym',{}).get('f1',0):.3f} (oracle={ft_ag_oracle.get('sqlgym',{}).get('f1',0):.3f}) | "
            f"Tools em={ft_ag.get('agent_tool',{}).get('em',0):.3f} (oracle={ft_ag_oracle.get('agent_tool',{}).get('em',0):.3f})",
            flush=True,
        )
        del lm, opt, trainable
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    equiv: dict[str, Any] = {}
    if args.kb_receipt and Path(args.kb_receipt).exists():
        kb = json.loads(Path(args.kb_receipt).read_text())
        equiv["kb_receipt"] = str(args.kb_receipt)
        equiv["lm_val_nll"] = _fit_equiv_dense_params(
            [(r["params"], r["finetuned"]["lm"]["val_nll"]) for r in rungs.values()],
            kb["general_lm"]["kb_on"]["val_nll"],
            lower_is_better=True,
        )
        equiv["hotpotqa_ans_nll"] = _fit_equiv_dense_params(
            [(r["params"], r["finetuned"]["hotpotqa"]["ans_nll"]) for r in rungs.values()],
            kb["hotpotqa_unseen"]["kb_on"]["ans_nll"],
            lower_is_better=True,
        )
        equiv["hotpotqa_f1"] = _fit_equiv_dense_params(
            [(r["params"], r["finetuned"]["hotpotqa"]["f1"]) for r in rungs.values()],
            kb["hotpotqa_unseen"]["kb_on"]["f1"],
            lower_is_better=False,
        )
        equiv["bird_sql_ans_nll"] = _fit_equiv_dense_params(
            [(r["params"], r["finetuned"]["bird_sql"]["ans_nll"]) for r in rungs.values()],
            kb["bird_sql_unseen_dbs"]["kb_on"]["ans_nll"],
            lower_is_better=True,
        )
        equiv["bird_sql_f1"] = _fit_equiv_dense_params(
            [(r["params"], r["finetuned"]["bird_sql"]["f1"]) for r in rungs.values()],
            kb["bird_sql_unseen_dbs"]["kb_on"]["f1"],
            lower_is_better=False,
        )
        if "sqlgym" in kb.get("agent_tasks_unseen", {}):
            equiv["sqlgym_ans_nll"] = _fit_equiv_dense_params(
                [(r["params"], r["finetuned"]["agent_tasks"]["sqlgym"]["ans_nll"]) for r in rungs.values() if "sqlgym" in r["finetuned"]["agent_tasks"]],
                kb["agent_tasks_unseen"]["sqlgym"]["kb_on"]["ans_nll"],
                lower_is_better=True,
            )
            equiv["sqlgym_f1"] = _fit_equiv_dense_params(
                [(r["params"], r["finetuned"]["agent_tasks"]["sqlgym"]["f1"]) for r in rungs.values() if "sqlgym" in r["finetuned"]["agent_tasks"]],
                kb["agent_tasks_unseen"]["sqlgym"]["kb_on"]["f1"],
                lower_is_better=False,
            )
        if "agent_tool" in kb.get("agent_tasks_unseen", {}):
            equiv["agent_tool_ans_nll"] = _fit_equiv_dense_params(
                [(r["params"], r["finetuned"]["agent_tasks"]["agent_tool"]["ans_nll"]) for r in rungs.values() if "agent_tool" in r["finetuned"]["agent_tasks"]],
                kb["agent_tasks_unseen"]["agent_tool"]["kb_on"]["ans_nll"],
                lower_is_better=True,
            )
            equiv["agent_tool_em"] = _fit_equiv_dense_params(
                [(r["params"], r["finetuned"]["agent_tasks"]["agent_tool"]["em"]) for r in rungs.values() if "agent_tool" in r["finetuned"]["agent_tasks"]],
                kb["agent_tasks_unseen"]["agent_tool"]["kb_on"]["em"],
                lower_is_better=False,
            )
            if "tool_name_acc" in kb["agent_tasks_unseen"]["agent_tool"]["kb_on"]:
                equiv["agent_tool_name_acc"] = _fit_equiv_dense_params(
                    [(r["params"], r["finetuned"]["agent_tasks"]["agent_tool"]["tool_name_acc"]) for r in rungs.values() if "agent_tool" in r["finetuned"]["agent_tasks"] and "tool_name_acc" in r["finetuned"]["agent_tasks"]["agent_tool"]],
                    kb["agent_tasks_unseen"]["agent_tool"]["kb_on"]["tool_name_acc"],
                    lower_is_better=False,
                )
        # Share of 275M Document-in-Prompt Oracle Ceiling & BM25 Text-RAG bar!
        r275 = rungs.get("allenai/olmicro-275m-base")
        if r275 and "oracle_in_prompt" in r275["finetuned"]:
            or275 = r275["finetuned"]["oracle_in_prompt"]
            bm275 = r275["finetuned"]["bm25_rag_in_prompt"]
            ceil_cmp: dict[str, Any] = {}
            for key, kb_m, or_m, bm_m, met in (
                ("hotpotqa_f1", kb["hotpotqa_unseen"]["kb_on"]["f1"], or275["hotpotqa"]["f1"], bm275["hotpotqa"]["f1"], "f1"),
                ("bird_sql_f1", kb["bird_sql_unseen_dbs"]["kb_on"]["f1"], or275["bird_sql"]["f1"], bm275["bird_sql"]["f1"], "f1"),
                ("sqlgym_f1", kb.get("agent_tasks_unseen", {}).get("sqlgym", {}).get("kb_on", {}).get("f1", 0.0), or275["agent_tasks"].get("sqlgym", {}).get("f1", 0.0), bm275["agent_tasks"].get("sqlgym", {}).get("f1", 0.0), "f1"),
                ("agent_tool_em", kb.get("agent_tasks_unseen", {}).get("agent_tool", {}).get("kb_on", {}).get("em", 0.0), or275["agent_tasks"].get("agent_tool", {}).get("em", 0.0), bm275["agent_tasks"].get("agent_tool", {}).get("em", 0.0), "em"),
            ):
                ceil_cmp[key] = {
                    "kb_val": round(float(kb_m), 4),
                    "bm25_rag_275m": round(float(bm_m), 4),
                    "oracle_in_prompt_275m": round(float(or_m), 4),
                    "share_of_oracle_ceiling": round(float(kb_m) / max(float(or_m), 1e-4), 4) if float(or_m) > 0 else 0.0,
                }
            equiv["vs_275m_ceilings"] = ceil_cmp

    report = {
        "meta": {
            "models": models_list,
            "steps": args.steps,
            "lr": args.lr,
            "backbone_lr_scale": args.backbone_lr_scale,
            "seed": args.seed,
        },
        "rungs": rungs,
        "equivalent_dense_vs_kb": equiv,
    }
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[ladder] Wrote JSON report to {p}", flush=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Matched Dense allenai/olmicro Scaling Ladder (275M -> 450M -> 810M -> 1.4B)")
    ap.add_argument("--models", default=",".join(DEFAULT_LADDER))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cuda-memory-gb", type=float, default=None)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--qa-batch-size", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--max-prompt-len", type=int, default=128)
    ap.add_argument("--max-lm-tokens", type=int, default=300_000)
    ap.add_argument("--corpus-chunks", type=int, default=256)
    ap.add_argument("--n-hotpot-train", type=int, default=1000)
    ap.add_argument("--n-hotpot-eval", type=int, default=80)
    ap.add_argument("--agent-train-per-family", type=int, default=600)
    ap.add_argument("--agent-eval-per-family", type=int, default=80)
    ap.add_argument("--agent-families", default="sqlgym,agent_tool")
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--backbone-lr-scale", type=float, default=0.08)
    ap.add_argument("--eval-gen-limit", type=int, default=32)
    ap.add_argument("--kb-receipt", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default=None)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    run_olmicro_ladder(build_arg_parser().parse_args(argv))


if __name__ == "__main__":
    main()
