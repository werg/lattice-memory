"""True Reverse-Causal Suffix Hindsight Encoding + Seesaw Engine for NanoLattice.

Matches ``chunky.kb.writer.HindsightWriter`` (``M4b`` warmup) and ``hindsight-kb`` inverse-mask
suffix encoding — with **zero** oracle-hint strings and **zero** pre-authored shortcut notes:

1. **Inverse-Causally Masked Suffix Encoding (``use_suffix=True`` during training):**
   Given a contiguous multi-chunk sequence ``[c_0, c_1, ..., c_{C-1}]`` (or multi-document chain
   ``[d_0, d_1, ..., d_{C-1}]``), the KB writer encodes chunk ``j`` using bidirectional intra-chunk
   attention plus **reverse-causal suffix cross-chunk attention** over chunks ``k >= j`` — **never**
   earlier prefix chunks ``k < j``.
2. **Causal Reader Retrieval Against Suffix-Encoded Memory:**
   The strictly causal NanoChat reader predicts tokens of prefix chunk(s) while querying the
   inverse-causally encoded suffix memory entries through the shared graded lattice DAG (``O(U)``
   differentiable ``SparseLatticeOverlay``), directly training the writer to pack forward-looking
   information that reduces causal prediction loss.
3. **Strictly Causal Evaluation & Inference (``use_suffix=False``):**
   All validation, held-out evaluation, and zero-shot transfer runs strictly disable suffix
   cross-chunk attention (``use_suffix=False``) and ingest only raw causal documents / prefix chunks
   via 2-pass ``write_two_pass`` — guaranteeing zero future leakage at inference.
4. **Anchored Seesaw Direct-KB Compute Scaling:**
   Freezes the active backbone and applies ``SparseNodeRMSUpdater`` directly to touched lattice
   nodes using only the bare prompt and raw corpus KB.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
import time
from typing import Any, Sequence

import torch

from bench.baselines import BaseBenchModel, NanoLatticeModel
from bench.nano_lm import build_muon_adamw, trapezoidal_lr_scale
from bench.run_showcase import _autocast_ctx, _key_alignment_loss, _sync_device
from bench.tasks import BenchTokenizer
from lattice_memory import SparseNodeRMSUpdater

__all__ = [
    "HindsightTask",
    "verify_prediction",
    "greedy_generate",
    "encode_task_batch",
    "encode_corpus_docs",
    "evaluate_frontier_tasks",
    "run_suffix_hindsight_lm_step",
    "run_suffix_hindsight_kb_round",
]


@dataclass(frozen=True)
class HindsightTask:
    """One executable coding or structured knowledge-work task backed strictly by raw source docs."""

    task_id: str
    category: str  # "coding" | "knowledge_work" | "sql" | "tool_use"
    family: str
    prompt: str  # bare agent prompt (NO hints!)
    target_solution: str  # canonical verified target output
    source_docs: tuple[str, ...]  # raw domain/codebase/org docs stored in the KB
    verifier_kind: str  # "python_exec" | "exact_norm" | "sqlite_exec" | "tool_runtime"
    verifier_spec: dict[str, Any] = field(default_factory=dict)

    def raw_context_prompt(self) -> str:
        """Diagnostic in-context upper-bound prompt using ONLY raw ``source_docs`` (no pre-authored hint strings)."""
        return " | ".join(self.source_docs) + " | " + self.prompt


def _normalize_text(s: str) -> str:
    return " ".join(s.strip().split())


def verify_prediction(task: HindsightTask, pred_text: str) -> tuple[bool, str]:
    """Programmatically verify an agent's generated solution (real Python exec or exact structured check)."""
    pred_clean = _normalize_text(pred_text)
    if not pred_clean:
        return False, "empty_output"

    if task.verifier_kind == "python_exec":
        spec = task.verifier_spec
        fn_name = str(spec.get("fn_name", "solve"))
        arg_names = str(spec.get("args", "x"))
        test_cases = spec.get("tests", ())
        body = pred_clean
        if body.startswith("return "):
            body = body[len("return ") :].strip()
        if body.endswith("."):
            body = body[:-1].strip()
        src = f"def {fn_name}({arg_names}):\n    return ({body})\n"
        safe_builtins = {
            "abs": abs,
            "all": all,
            "any": any,
            "bool": bool,
            "dict": dict,
            "enumerate": enumerate,
            "float": float,
            "int": int,
            "len": len,
            "list": list,
            "max": max,
            "min": min,
            "range": range,
            "round": round,
            "set": set,
            "sorted": sorted,
            "str": str,
            "sum": sum,
            "tuple": tuple,
            "zip": zip,
        }
        ns: dict[str, Any] = {"__builtins__": safe_builtins}
        try:
            exec(compile(src, "<agent_code>", "exec"), ns, ns)
            fn = ns[fn_name]
            for tc_args, expected in test_cases:
                got = fn(*tc_args) if isinstance(tc_args, (list, tuple)) else fn(tc_args)
                if got != expected:
                    return False, f"wrong_value(got={got!r},exp={expected!r})"
            return True, "pass"
        except SyntaxError as exc:
            return False, f"syntax_error:{exc.msg}"
        except Exception as exc:
            return False, f"runtime_error:{type(exc).__name__}"

    expected = _normalize_text(str(task.verifier_spec.get("expected", task.target_solution)))
    if pred_clean == expected or pred_clean.rstrip(" .") == expected.rstrip(" ."):
        return True, "pass"
    return False, f"mismatch(got={pred_clean!r},exp={expected!r})"


def encode_corpus_docs(
    docs: Sequence[str],
    tokenizer: BenchTokenizer,
    *,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode raw knowledge-base documents -> ``(doc_ids, cue_pos, end_pos)``."""
    if not docs:
        empty_d = torch.zeros((0, 4), dtype=torch.long, device=device)
        empty_p = torch.zeros((0,), dtype=torch.long, device=device)
        return empty_d, empty_p, empty_p
    val_tok = tokenizer.tok_to_id.get("val", -1)
    colon_tok = tokenizer.tok_to_id.get(":", -1)
    seqs = [tokenizer.encode(d, add_bos=True, add_eos=True) for d in docs]
    max_len = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), max_len), tokenizer.pad_id, dtype=torch.long)
    cues: list[int] = []
    ends: list[int] = []
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        c_idx = max(1, int(len(s) * 0.60))
        if val_tok >= 0 and colon_tok >= 0:
            for j in range(len(s) - 1):
                if s[j] == val_tok and s[j + 1] == colon_tok:
                    c_idx = j + 1
                    break
        cues.append(min(c_idx, max(1, len(s) - 2)))
        ends.append(max(1, len(s) - 1))
    cue_t = torch.tensor(cues, dtype=torch.long)
    end_t = torch.tensor(ends, dtype=torch.long)
    if device is not None:
        ids, cue_t, end_t = ids.to(device), cue_t.to(device), end_t.to(device)
    return ids, cue_t, end_t


def encode_task_batch(
    tasks: Sequence[HindsightTask],
    tokenizer: BenchTokenizer,
    *,
    use_raw_context: bool = False,
    device: torch.device | None = None,
    max_seq_len: int = 160,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode ``prompt + target_solution`` pairs with loss masked strictly to target solution tokens."""
    inp_rows: list[list[int]] = []
    tgt_rows: list[list[int]] = []
    for t in tasks:
        p_text = t.raw_context_prompt() if use_raw_context else t.prompt
        p_ids = tokenizer.encode(p_text, add_bos=True, add_eos=False)
        a_ids = tokenizer.encode(t.target_solution, add_bos=False, add_eos=True)
        budget_p = max(4, max_seq_len - len(a_ids))
        if len(p_ids) > budget_p:
            p_ids = [p_ids[0]] + p_ids[-(budget_p - 1) :]
        full = p_ids + a_ids
        inp = full[:-1]
        tgt = [-100] * (len(p_ids) - 1) + a_ids
        inp_rows.append(inp)
        tgt_rows.append(tgt)
    max_l = max(len(r) for r in inp_rows)
    inp_t = torch.full((len(tasks), max_l), tokenizer.pad_id, dtype=torch.long)
    tgt_t = torch.full((len(tasks), max_l), -100, dtype=torch.long)
    for i, (ir, tr) in enumerate(zip(inp_rows, tgt_rows)):
        inp_t[i, : len(ir)] = torch.tensor(ir, dtype=torch.long)
        tgt_t[i, : len(tr)] = torch.tensor(tr, dtype=torch.long)
    if device is not None:
        inp_t, tgt_t = inp_t.to(device), tgt_t.to(device)
    return inp_t, tgt_t


@torch.no_grad()
def greedy_generate(
    model: BaseBenchModel,
    tokenizer: BenchTokenizer,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 24,
    device: torch.device,
    blank_kb: bool = False,
    max_seq_len: int = 160,
) -> list[str]:
    """Greedy autoregressive decoding for real end-to-end executable verification."""
    was_train = model.training
    model.eval()
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    outputs: list[str] = []
    try:
        for p_text in prompts:
            ids = tokenizer.encode(p_text, add_bos=True, add_eos=False)
            if len(ids) > max_seq_len - max_new_tokens:
                ids = [ids[0]] + ids[-(max_seq_len - max_new_tokens - 1) :]
            cur = torch.tensor([ids], dtype=torch.long, device=device)
            gen_ids: list[int] = []
            for _ in range(max_new_tokens):
                with _autocast_ctx(device, amp_dt):
                    out = model(cur, blank_kb=blank_kb)
                nxt = int(out.logits[0, -1, :].float().argmax(dim=-1).item())
                if nxt == tokenizer.eos_id or nxt == tokenizer.pad_id:
                    break
                gen_ids.append(nxt)
                cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
                if cur.shape[1] >= max_seq_len:
                    break
            outputs.append(tokenizer.decode(gen_ids))
        return outputs
    finally:
        if was_train:
            model.train()


@torch.no_grad()
def evaluate_frontier_tasks(
    model: BaseBenchModel,
    tokenizer: BenchTokenizer,
    tasks: Sequence[HindsightTask],
    *,
    device: torch.device,
    use_raw_context: bool = False,
    blank_kb: bool = False,
    max_new_tokens: int = 20,
    max_seq_len: int = 160,
) -> dict[str, Any]:
    """Evaluate exact Pass@1 (real autoregressive decode + executable verifier) + teacher-forced NLL."""
    was_train = model.training
    model.eval()
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    try:
        total_loss = 0.0
        total_toks = 0
        for start in range(0, len(tasks), 32):
            sub = tasks[start : start + 32]
            x, y = encode_task_batch(sub, tokenizer, use_raw_context=use_raw_context, device=device, max_seq_len=max_seq_len)
            with _autocast_ctx(device, amp_dt):
                out = model(x, y, blank_kb=blank_kb)
            mask = y != -100
            n_m = int(mask.sum().item())
            if n_m > 0 and out.loss is not None:
                total_loss += float(out.loss.item()) * n_m
                total_toks += n_m
        nll = total_loss / max(total_toks, 1)

        prompts = [t.raw_context_prompt() if use_raw_context else t.prompt for t in tasks]
        preds = greedy_generate(
            model,
            tokenizer,
            prompts,
            max_new_tokens=max_new_tokens,
            device=device,
            blank_kb=blank_kb,
            max_seq_len=max_seq_len,
        )
        passed_total = 0
        by_cat: dict[str, list[int]] = {}
        by_fam: dict[str, list[int]] = {}
        failed_tasks: list[tuple[HindsightTask, str]] = []
        for task, pred in zip(tasks, preds):
            ok, reason = verify_prediction(task, pred)
            by_cat.setdefault(task.category, [0, 0])
            by_fam.setdefault(task.family, [0, 0])
            by_cat[task.category][1] += 1
            by_fam[task.family][1] += 1
            if ok:
                passed_total += 1
                by_cat[task.category][0] += 1
                by_fam[task.family][0] += 1
            else:
                failed_tasks.append((task, reason))

        return {
            "pass_at_1": round(passed_total / max(len(tasks), 1), 4),
            "passed": passed_total,
            "total": len(tasks),
            "nll": round(nll, 4),
            "by_category": {k: round(v[0] / max(v[1], 1), 4) for k, v in sorted(by_cat.items())},
            "by_family": {k: round(v[0] / max(v[1], 1), 4) for k, v in sorted(by_fam.items())},
            "failed_task_ids": [t.task_id for t, _ in failed_tasks],
        }
    finally:
        if was_train:
            model.train()


def run_suffix_hindsight_lm_step(
    model: NanoLatticeModel,
    chunk_seq: torch.Tensor,  # (B, C, W) contiguous real-text chunks
    *,
    kb_dropout: float = 0.10,
    bg_chunks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Reverse-causal suffix hindsight LM training step using direct suffix KV attention.

    - Encodes all ``C`` chunks with ``PerTokenKVWriter(..., use_suffix=True)`` under a strict
      **reverse-causal chunk mask** (chunk ``j`` sees suffix chunks ``j..C-1``, **never** its
      prefix ``0..j-1``).
    - Picks a prefix cut ``cut`` in ``[0, C-2]`` and feeds **ALL generated suffix KV encodings**
      from ``cut+1..C-1`` (plus optional unrelated background chunks ``bg_chunks``) **directly
      into downstream attention** via ``direct_kv`` (bypassing the lattice router for crisp
      keyspace gradients — zero prefix tokens ever enter the KB!).
    """
    bsz, n_chunks, win_len = chunk_seq.shape
    if n_chunks < 2:
        raise ValueError(f"run_suffix_hindsight_lm_step requires num_chunks >= 2, got {n_chunks}")
    if model.writer_mode != "per_token":
        raise RuntimeError("run_suffix_hindsight_lm_step requires NanoLatticeModel(writer_mode='per_token')")

    # Reverse-causal suffix encoding: chunk j attends strictly to j..C-1 (NEVER prefix 0..j-1!).
    flat_chunks = chunk_seq.reshape(bsz * n_chunks, win_len)
    wk_all, wv_all, wm_all, wtgt_all, _ = model.encode_per_token_kv(
        flat_chunks,
        pad_id=-1,
        num_chunks_per_seq=n_chunks,
        use_suffix=True,
    )
    e_len = wk_all.shape[1]
    cut = int(torch.randint(0, n_chunks - 1, (1,), device=chunk_seq.device).item()) if n_chunks > 2 else 0
    reader_chunk = chunk_seq[:, cut, :]
    wk_bc = wk_all.view(bsz, n_chunks, e_len, -1)[:, cut + 1 :, :, :]
    wv_bc = wv_all.view(bsz, n_chunks, e_len, -1)[:, cut + 1 :, :, :]
    wm_bc = wm_all.view(bsz, n_chunks, e_len)[:, cut + 1 :, :]
    wk_mem = wk_bc[wm_bc]
    wv_mem = wv_bc[wm_bc]
    recon_l = model.per_token_val_recon_loss(wv_all, wtgt_all, wm_all)

    if bg_chunks is not None and bg_chunks.numel() > 0:
        with torch.no_grad():
            bk, bv, bm, _, _ = model.encode_per_token_kv(bg_chunks, pad_id=-1, use_suffix=False)
        if bool(bm.any().item()):
            wk_mem = torch.cat((wk_mem, bk[bm].detach()), dim=0)
            wv_mem = torch.cat((wv_mem, bv[bm].detach()), dim=0)

    inp = reader_chunk[:, :-1]
    tgt = reader_chunk[:, 1:]
    # Direct KV attention over ALL generated suffix encodings (no lattice bottleneck in hindsight!).
    out = model(inp, tgt, kb_dropout=kb_dropout, direct_kv=(wk_mem, wv_mem))
    assert out.loss is not None
    total = out.loss + 0.05 * out.aux_loss + 0.15 * recon_l
    stats = {
        "ce_loss": float(out.loss.detach().item()),
        "recon_loss": float(recon_l.detach().item()),
        "entries_written": float(wk_mem.shape[0]),
        "hindsight_active": 1.0,
        "direct_kv": 1.0,
    }
    return total, stats


def run_suffix_hindsight_kb_round(
    model: NanoLatticeModel,
    tokenizer: BenchTokenizer,
    train_tasks: Sequence[HindsightTask],
    corpus_docs: Sequence[str],
    *,
    device: torch.device,
    train_steps: int = 120,
    seesaw_kb_steps: int = 40,
    batch_size: int = 24,
    muon_lr: float = 1.5e-2,
    adamw_lr: float = 2.5e-3,
    suffix_hindsight_prob: float = 0.50,
    freeze_backbone_in_seesaw: bool = True,
    max_seq_len: int = 160,
    seed: int = 42,
    opt: Any | None = None,
    global_step_offset: int = 0,
    total_planned_steps: int | None = None,
    enable_suffix_hindsight: bool = True,
) -> dict[str, Any]:
    """Run one clean round of raw-source + inverse-causal suffix hindsight training + anchored Seesaw.

    Zero pre-authored ``hindsight_note`` write-back and zero ``oracle_hint_prompt`` teacher strings.
    When ``model.writer_mode == 'per_token'`` and ``enable_suffix_hindsight=True``, multi-document
    tasks encode their ordered docs ``[d_0, d_1, ...]`` using reverse-causal suffix cross-chunk
    attention (``k >= j``, never ``k < j``), while eval/ingestion always runs strictly ``use_suffix=False``.
    """
    rng = random.Random(seed)
    pad_id = tokenizer.pad_id
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    t0 = time.perf_counter()
    is_pt = model.writer_mode == "per_token"

    prim_docs = [t.source_docs[0] for t in train_tasks]
    aux_docs: list[str] = []
    seen_aux: set[str] = set()
    for t in train_tasks:
        for d in t.source_docs[1:]:
            if d not in seen_aux:
                seen_aux.add(d)
                aux_docs.append(d)
    prim_ids, prim_cue, prim_end = encode_corpus_docs(prim_docs, tokenizer, device=device)
    aux_ids, aux_cue, aux_end = (
        encode_corpus_docs(aux_docs, tokenizer, device=device) if aux_docs else (None, None, None)
    )
    # Pre-encode multi-doc ordered chains (for true inverse-causal suffix hindsight across 3-hop docs!)
    mh_indices = [i for i, t in enumerate(train_tasks) if len(t.source_docs) >= 2]
    mh_doc_len = max((len(t.source_docs) for t in train_tasks), default=1)
    corp_ids, corp_cue, corp_end = encode_corpus_docs(corpus_docs, tokenizer, device=device)
    corp_lm_inp = corp_ids[:, :-1]
    corp_lm_tgt = corp_ids[:, 1:].clone()
    corp_lm_tgt[corp_lm_tgt == pad_id] = -100

    model.memory.clear()
    model.train()
    if opt is None:
        opt = build_muon_adamw(model, muon_lr=muon_lr, adamw_lr=adamw_lr, weight_decay=0.01)
    n_tasks = len(train_tasks)
    last_loss = 0.0
    last_recon = 0.0
    suffix_steps = 0
    step_base = max(0, int(global_step_offset))
    total_steps_eff = max(step_base + max(1, int(train_steps)), int(total_planned_steps or 0))

    for step in range(max(0, int(train_steps))):
        opt.set_lr_scale(trapezoidal_lr_scale(step_base + step, total_steps_eff))
        chosen_idx = rng.sample(range(n_tasks), min(batch_size, n_tasks))
        batch = [train_tasks[i] for i in chosen_idx]
        idx_t = torch.tensor(chosen_idx, dtype=torch.long, device=device)
        q_inp, q_tgt = encode_task_batch(batch, tokenizer, use_raw_context=False, device=device, max_seq_len=max_seq_len)

        dist_pool = [i for i in range(n_tasks) if i not in set(chosen_idx)]
        d_idx = rng.sample(dist_pool, min(16, len(dist_pool)))
        d_t = torch.tensor(d_idx, dtype=torch.long, device=device) if d_idx else None

        use_suf_this_step = bool(
            is_pt
            and enable_suffix_hindsight
            and mh_indices
            and mh_doc_len >= 2
            and rng.random() < float(suffix_hindsight_prob)
        )
        if use_suf_this_step:
            suffix_steps += 1

        opt.zero_grad()
        with _autocast_ctx(device, amp_dt):
            k_parts: list[torch.Tensor] = []
            v_parts: list[torch.Tensor] = []
            if is_pt:
                if d_t is not None and d_t.numel() > 0:
                    with torch.no_grad():
                        dk, dv, dm, _, _ = model.encode_per_token_kv(
                            prim_ids[d_t], prim_cue[d_t], prim_end[d_t], pad_id=pad_id, use_suffix=False
                        )
                    if bool(dm.any().item()):
                        k_parts.append(dk[dm].detach())
                        v_parts.append(dv[dm].detach())
                if use_suf_this_step:
                    # True inverse-causal suffix encoding across ordered multi-doc chains [d_0, d_1, d_2]:
                    # d_0 sees suffix docs (d_1, d_2); d_1 sees d_2; d_2 sees only itself (ZERO prefix leakage!).
                    mh_draw = [mh_indices[rng.randrange(len(mh_indices))] for _ in range(min(8, len(mh_indices)))]
                    chain_docs = [d for mi in mh_draw for d in train_tasks[mi].source_docs[:mh_doc_len]]
                    c_ids, c_cue, c_end = encode_corpus_docs(chain_docs, tokenizer, device=device)
                    sk, sv, sm, _, _ = model.encode_per_token_kv(
                        c_ids,
                        c_cue,
                        c_end,
                        pad_id=pad_id,
                        num_chunks_per_seq=mh_doc_len,
                        use_suffix=True,
                    )
                    if bool(sm.any().item()):
                        k_parts.append(sk[sm])
                        v_parts.append(sv[sm])
                elif aux_ids is not None and aux_ids.shape[0] > 0:
                    with torch.no_grad():
                        ak, av, am, _, _ = model.encode_per_token_kv(
                            aux_ids, aux_cue, aux_end, pad_id=pad_id, use_suffix=False
                        )
                    if bool(am.any().item()):
                        k_parts.append(ak[am].detach())
                        v_parts.append(av[am].detach())
                wk, wv, wm, wtgt, _ = model.encode_per_token_kv(
                    prim_ids[idx_t], prim_cue[idx_t], prim_end[idx_t], pad_id=pad_id, use_suffix=False
                )
                if bool(wm.any().item()):
                    k_parts.append(wk[wm])
                    v_parts.append(wv[wm])
                recon_l = model.per_token_val_recon_loss(wv, wtgt, wm)
            else:
                if d_t is not None and d_t.numel() > 0:
                    with torch.no_grad():
                        dk, dv = model.encode_source_kv(prim_ids[d_t], prim_cue[d_t], prim_end[d_t], pad_id=pad_id)
                    k_parts.append(dk.detach())
                    v_parts.append(dv.detach())
                if aux_ids is not None and aux_ids.shape[0] > 0:
                    with torch.no_grad():
                        hk, hv = model.encode_source_kv(aux_ids, aux_cue, aux_end, pad_id=pad_id)
                    k_parts.append(hk.detach())
                    v_parts.append(hv.detach())
                wk, wv = model.encode_source_kv(prim_ids[idx_t], prim_cue[idx_t], prim_end[idx_t], pad_id=pad_id)
                k_parts.append(wk)
                v_parts.append(wv)
                recon_l = (
                    model.value_span_recon_loss(wv, prim_ids[idx_t], prim_cue[idx_t])
                    if wv.shape[0] > 1
                    else q_inp.new_zeros((), dtype=torch.float32)
                )

            all_k = torch.cat(k_parts, dim=0)
            all_v = torch.cat(v_parts, dim=0)
            if use_suf_this_step:
                # Direct KV attention during reverse-causal suffix hindsight steps (no lattice
                # bottleneck -> crisp keyspace gradients straight into query + writer!).
                out_stu = model(q_inp, q_tgt, kb_dropout=0.10, blank_kb=False, direct_kv=(all_k, all_v))
            else:
                ov = model.memory.write_sparse_overlay(all_k, all_v, differentiable=True)
                out_stu = model(q_inp, q_tgt, kb_dropout=0.10, blank_kb=False, sparse_overlay=ov)
            c_idx = [rng.randrange(corp_ids.shape[0]) for _ in range(min(batch_size, corp_ids.shape[0]))]
            c_t = torch.tensor(c_idx, dtype=torch.long, device=device)
            out_corp = model(corp_lm_inp[c_t], corp_lm_tgt[c_t], blank_kb=True)
            assert out_stu.loss is not None and out_corp.loss is not None

            loss = out_stu.loss + 0.25 * out_corp.loss + 0.03 * out_stu.aux_loss + 0.20 * recon_l
            mq = out_stu.extras.get("multi_q")
            if mq is not None and not is_pt:
                loss = loss + 0.25 * _key_alignment_loss(mq, q_tgt, wk)
                for s_i in (2, 3):
                    mq_s = out_stu.extras.get(f"multi_q_stage{s_i}")
                    if mq_s is not None:
                        loss = loss + 0.15 * _key_alignment_loss(mq_s, q_tgt, wk)
            last_recon = float(recon_l.detach().item())

        loss.backward()
        opt.clip_grad_norm_(2.0)
        opt.step()
        last_loss = float(out_stu.loss.detach().item())

    # Strictly causal 2-pass persistent KB ingestion (use_suffix=False!)
    if is_pt:
        kb_entries = model.ingest_per_token_documents(corp_ids, corp_cue, corp_end, pad_id=pad_id, clear_first=True)
    else:
        model.ingest_documents(corp_ids, corp_cue, corp_end, pad_id=pad_id, clear_first=True)
        kb_entries = int(corp_ids.shape[0])

    touched_nodes = 0
    seesaw_loss = last_loss
    if seesaw_kb_steps > 0:
        saved_req = {n: p.requires_grad for n, p in model.named_parameters()}
        if freeze_backbone_in_seesaw:
            for p in model.parameters():
                p.requires_grad_(False)
        updater = SparseNodeRMSUpdater(
            model.memory, lr=3e-3, beta=0.95, anchor_weight=0.15, grad_clip=0.5, capture_anchor=True
        )
        model.eval()
        try:
            for _ in range(int(seesaw_kb_steps)):
                sb_idx = rng.sample(range(n_tasks), min(batch_size, n_tasks))
                sb = [train_tasks[i] for i in sb_idx]
                sx, sy = encode_task_batch(sb, tokenizer, use_raw_context=False, device=device, max_seq_len=max_seq_len)
                leaves: list[tuple[int, torch.Tensor, torch.Tensor]] = []
                with _autocast_ctx(device, amp_dt):
                    out_ss = model(sx, sy, blank_kb=False, sparse_leaves=leaves)
                assert out_ss.loss is not None
                if not leaves:
                    continue
                out_ss.loss.backward()
                updater.step_leaves(leaves, preserve_blank_rows=True)
                seesaw_loss = float(out_ss.loss.detach().item())
            touched_nodes = updater.touched_node_count
        finally:
            for n, p in model.named_parameters():
                p.requires_grad_(saved_req[n])

    _sync_device(device)
    elapsed_s = time.perf_counter() - t0
    return {
        "total_corpus_docs": len(corpus_docs),
        "kb_entries_written": kb_entries,
        "suffix_hindsight_steps": suffix_steps,
        "train_final_loss": round(last_loss, 4),
        "val_recon_loss": round(last_recon, 4),
        "seesaw_kb_steps": int(seesaw_kb_steps),
        "seesaw_final_loss": round(seesaw_loss, 4),
        "seesaw_touched_nodes": touched_nodes,
        "round_seconds": round(elapsed_s, 2),
    }
