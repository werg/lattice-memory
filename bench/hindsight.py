"""Hindsight Experience Distillation (OPSD) + Seesaw KB Compute-Scaling Engine for NanoLattice.

Implements the missing link for pushing a truly tiny active model (1M-15M active params) as far as
possible toward capable coding & knowledge-work agent behavior by pouring compute into a large
shared graded lattice knowledge base (100M-1B+ stored params):

1. **Attempt & Programmatic Verification:** Runs genuine autoregressive generation on coding &
   knowledge-work tasks and verifies outputs via Python execution or exact structured evaluators.
2. **Hindsight Write-Back:** Synthesizes structured hindsight lesson notes from verified failures
   (error signature + verified repair rule) and ingests them into the persistent lattice KB.
3. **Hindsight-Conditioned On-Policy Self-Distillation (OPSD):** Computes teacher logits from the
   model conditioned on the verified hindsight hint *in-context*, and distills (KL + CE) into the
   student seeing **only** the bare problem prompt while reading from the external lattice KB —
   literally compiling in-context hindsight into external lattice weights!
4. **Direct Large-KB Compute Investment (`SparseNodeRMSUpdater` + Writer Catch-Up):** Holds the
   tiny active backbone fixed and invests direct sparse-node gradient compute into the external
   lattice tables (O(U) RAM across bf16/int8/int4/mmap), measuring how far capability climbs with
   compute and where the tiny-backbone ceiling eventually plateaus.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F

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
    "run_hindsight_kb_round",
]


@dataclass(frozen=True)
class HindsightTask:
    """One executable coding or structured knowledge-work agent task."""

    task_id: str
    category: str  # "coding" | "knowledge_work"
    family: str  # "code_repair" | "code_api" | "kw_multihop" | "kw_sql" | "kw_policy"
    prompt: str  # bare agent prompt (NO hints!)
    oracle_hint_prompt: str  # same prompt with the verified relevant rule/doc in-context
    target_solution: str  # canonical verified target output
    source_docs: tuple[str, ...]  # domain/codebase docs stored in KB
    hindsight_note: str  # structured failure-to-fix lesson written back into KB after a miss
    verifier_kind: str  # "python_exec" | "exact_norm"
    verifier_spec: dict[str, Any] = field(default_factory=dict)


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
        # Model outputs either a pure Python expression `expr` or `return expr`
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
    if pred_clean == expected:
        return True, "pass"
    # Accept trailing period omission/inclusion cleanly
    if pred_clean.rstrip(" .") == expected.rstrip(" ."):
        return True, "pass"
    return False, f"mismatch(got={pred_clean!r},exp={expected!r})"


def encode_corpus_docs(
    docs: Sequence[str],
    tokenizer: BenchTokenizer,
    *,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode raw knowledge-base / hindsight documents -> ``(doc_ids, cue_pos, end_pos)``."""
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
    use_oracle_hint: bool = False,
    device: torch.device | None = None,
    max_seq_len: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode ``prompt + target_solution`` pairs with loss masked strictly to target solution tokens."""
    inp_rows: list[list[int]] = []
    tgt_rows: list[list[int]] = []
    for t in tasks:
        p_text = t.oracle_hint_prompt if use_oracle_hint else t.prompt
        p_ids = tokenizer.encode(p_text, add_bos=True, add_eos=False)
        a_ids = tokenizer.encode(t.target_solution, add_bos=False, add_eos=True)
        # Keep full target solution even if prompt must trim from the left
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
    max_new_tokens: int = 16,
    device: torch.device,
    blank_kb: bool = False,
    max_seq_len: int = 128,
) -> list[str]:
    """Batched greedy autoregressive decoding for real end-to-end executable verification."""
    was_train = model.training
    model.eval()
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    outputs: list[str] = []
    try:
        # Decode in small length-grouped micro-batches (no left-padding distortion on RoPE!)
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
    use_oracle_hint: bool = False,
    blank_kb: bool = False,
    max_new_tokens: int = 16,
    max_seq_len: int = 128,
) -> dict[str, Any]:
    """Evaluate exact Pass@1 (real autoregressive decode + executable verifier) + teacher-forced NLL."""
    was_train = model.training
    model.eval()
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    try:
        # 1. Teacher-forced NLL & token accuracy
        total_loss = 0.0
        total_toks = 0
        for start in range(0, len(tasks), 32):
            sub = tasks[start : start + 32]
            x, y = encode_task_batch(sub, tokenizer, use_oracle_hint=use_oracle_hint, device=device, max_seq_len=max_seq_len)
            with _autocast_ctx(device, amp_dt):
                out = model(x, y, blank_kb=blank_kb)
            mask = y != -100
            n_m = int(mask.sum().item())
            if n_m > 0 and out.loss is not None:
                total_loss += float(out.loss.item()) * n_m
                total_toks += n_m
        nll = total_loss / max(total_toks, 1)

        # 2. Genuine autoregressive Pass@1 via executable / structured verifiers
        prompts = [t.oracle_hint_prompt if use_oracle_hint else t.prompt for t in tasks]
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


def run_hindsight_kb_round(
    model: NanoLatticeModel,
    tokenizer: BenchTokenizer,
    train_tasks: Sequence[HindsightTask],
    corpus_docs: list[str],
    *,
    device: torch.device,
    opsd_steps: int = 120,
    seesaw_kb_steps: int = 40,
    batch_size: int = 24,
    muon_lr: float = 1.5e-2,
    adamw_lr: float = 2.5e-3,
    kl_weight: float = 0.50,
    kl_temp: float = 1.5,
    freeze_backbone_in_seesaw: bool = True,
    max_seq_len: int = 128,
    seed: int = 42,
    opt: Any | None = None,
    global_step_offset: int = 0,
    total_planned_steps: int | None = None,
    enable_hindsight: bool = True,
) -> dict[str, Any]:
    """Run one complete Hindsight Experience Distillation + Direct-KB Compute-Investment round.

    Steps:
    1. **Probe & Harvest Failures:** Evaluate current tiny agent on a sample of ``train_tasks`` using
       real autoregressive generation + programmatic verifiers.
    2. **Hindsight Write-Back:** Append verified ``hindsight_note`` lessons from failed attempts into
       ``corpus_docs`` (deduplicated) so the external lattice KB accumulates lived debugging &
       knowledge-work skills across rounds.
    3. **Hindsight OPSD Co-Training:** Distill hint-conditioned teacher logits (``oracle_hint_prompt``,
       ``blank_kb=True``) into the KB-only student (bare ``prompt``, reading from the lattice KB via
       O(U) differentiable ``SparseLatticeOverlay``) with KL + CE + write/read alignment + value recon.
    4. **Direct Large-KB Compute Scaling (`SparseNodeRMSUpdater`):** Hold the tiny active backbone
       frozen and pour direct sparse-node gradient compute into the external lattice tables, then
       run quick Phase-2 ``LatticeSourceWriter`` catch-up so the gains stay grounded in raw KB docs!
    """
    rng = random.Random(seed)
    pad_id = tokenizer.pad_id
    amp_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    t0 = time.perf_counter()

    # 1. Probe current agent on train tasks to discover live failures for hindsight write-back
    probe_n = min(len(train_tasks), 64)
    probe_tasks = rng.sample(list(train_tasks), probe_n)
    probe_res = evaluate_frontier_tasks(
        model, tokenizer, probe_tasks, device=device, use_oracle_hint=False, max_seq_len=max_seq_len
    )
    failed_id_set = set(probe_res["failed_task_ids"])
    failed_objs = [t for t in probe_tasks if t.task_id in failed_id_set]

    # 2. Hindsight Write-Back: add unique hindsight notes from failures into the persistent KB corpus
    existing = set(corpus_docs)
    added_hindsight = 0
    if enable_hindsight:
        for ft in failed_objs:
            if ft.hindsight_note and ft.hindsight_note not in existing:
                corpus_docs.append(ft.hindsight_note)
                existing.add(ft.hindsight_note)
                added_hindsight += 1

    # Pre-encode task primary docs + hindsight notes for fast O(U) episodic overlay
    all_primary_docs = [
        t.hindsight_note if (enable_hindsight and t.task_id in failed_id_set and t.hindsight_note) else t.source_docs[0]
        for t in train_tasks
    ]
    all_aux_docs: list[str] = []
    seen_aux: set[str] = set()
    for t in train_tasks:
        for d in t.source_docs[1:]:
            if d not in seen_aux:
                seen_aux.add(d)
                all_aux_docs.append(d)
    prim_ids, prim_cue, prim_end = encode_corpus_docs(all_primary_docs, tokenizer, device=device)
    aux_ids, aux_cue, aux_end = (
        encode_corpus_docs(all_aux_docs, tokenizer, device=device) if all_aux_docs else (None, None, None)
    )
    corp_ids, corp_cue, corp_end = encode_corpus_docs(corpus_docs, tokenizer, device=device)
    corp_lm_inp = corp_ids[:, :-1]
    corp_lm_tgt = corp_ids[:, 1:].clone()
    corp_lm_tgt[corp_lm_tgt == pad_id] = -100

    # 3. Hindsight OPSD Co-Training (Teacher = oracle_hint_prompt in-context -> Student = bare prompt + Lattice KB!)
    model.memory.clear()
    model.train()
    if opt is None:
        opt = build_muon_adamw(model, muon_lr=muon_lr, adamw_lr=adamw_lr, weight_decay=0.01)
    n_tasks = len(train_tasks)
    fail_indices = [i for i, t in enumerate(train_tasks) if t.task_id in failed_id_set]
    last_opsd_loss = 0.0
    last_kl = 0.0
    step_base = max(0, int(global_step_offset))
    total_steps_eff = max(step_base + max(1, int(opsd_steps)), int(total_planned_steps or 0))

    for step in range(max(0, int(opsd_steps))):
        opt.set_lr_scale(trapezoidal_lr_scale(step_base + step, total_steps_eff))
        # Over-sample failed tasks (up to 40% of batch) for concentrated hindsight repair!
        n_fail_draw = min(len(fail_indices), max(0, batch_size // 3)) if enable_hindsight else 0
        chosen_idx = rng.sample(fail_indices, n_fail_draw) if n_fail_draw > 0 else []
        chosen_set = set(chosen_idx)
        rem_pool = [i for i in range(n_tasks) if i not in chosen_set]
        chosen_idx.extend(rng.sample(rem_pool, min(batch_size - len(chosen_idx), len(rem_pool))))
        batch = [train_tasks[i] for i in chosen_idx]
        idx_t = torch.tensor(chosen_idx, dtype=torch.long, device=device)

        q_inp, q_tgt = encode_task_batch(batch, tokenizer, use_oracle_hint=False, device=device, max_seq_len=max_seq_len)
        h_inp, h_tgt = encode_task_batch(batch, tokenizer, use_oracle_hint=True, device=device, max_seq_len=max_seq_len)

        # Fresh O(U) SparseLatticeOverlay with batch docs + distractors + hop-2 aux docs!
        dist_pool = [i for i in range(n_tasks) if i not in set(chosen_idx)]
        d_idx = rng.sample(dist_pool, min(24, len(dist_pool)))
        d_t = torch.tensor(d_idx, dtype=torch.long, device=device) if d_idx else None

        opt.zero_grad()
        with _autocast_ctx(device, amp_dt):
            # Hindsight Teacher: same tiny backbone seeing verified oracle hint IN-CONTEXT (blank_kb=True!)
            with torch.no_grad():
                out_teacher = model(h_inp, h_tgt, blank_kb=True)

            k_parts: list[torch.Tensor] = []
            v_parts: list[torch.Tensor] = []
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
            w_keys, w_vals = model.encode_source_kv(prim_ids[idx_t], prim_cue[idx_t], prim_end[idx_t], pad_id=pad_id)
            k_parts.append(w_keys)
            v_parts.append(w_vals)
            ov = model.memory.write_sparse_overlay(torch.cat(k_parts, dim=0), torch.cat(v_parts, dim=0), differentiable=True)

            # Student: bare prompt (ZERO hint!) reading from the external lattice KB
            out_stu = model(q_inp, q_tgt, kb_dropout=0.10, blank_kb=False, sparse_overlay=ov)
            assert out_stu.loss is not None

            # Hindsight OPSD KL distillation strictly on aligned answer-token positions
            s_mask = q_tgt != -100
            t_mask = h_tgt != -100
            kl_loss = out_stu.loss.new_zeros(())
            if int(s_mask.sum().item()) > 0 and int(s_mask.sum().item()) == int(t_mask.sum().item()):
                s_log = out_stu.logits[s_mask].float() / float(kl_temp)
                t_log = out_teacher.logits[t_mask].detach().float() / float(kl_temp)
                kl_loss = F.kl_div(
                    F.log_softmax(s_log, dim=-1),
                    F.softmax(t_log, dim=-1),
                    reduction="batchmean",
                ) * (float(kl_temp) ** 2)

            # Also train the tiny backbone on the hint-conditioned prompt & raw KB corpus docs (blank_kb=True)
            # so the teacher itself gets sharper every round AND token embeddings stay crisp!
            out_hint_sup = model(h_inp, h_tgt, blank_kb=True)
            assert out_hint_sup.loss is not None
            c_idx = [rng.randrange(corp_ids.shape[0]) for _ in range(min(batch_size, corp_ids.shape[0]))]
            c_t = torch.tensor(c_idx, dtype=torch.long, device=device)
            out_corp = model(corp_lm_inp[c_t], corp_lm_tgt[c_t], blank_kb=True)
            assert out_corp.loss is not None

            loss = (
                out_stu.loss
                + (float(kl_weight) * kl_loss if enable_hindsight else 0.0)
                + 0.30 * out_hint_sup.loss
                + 0.20 * out_corp.loss
                + 0.03 * out_stu.aux_loss
            )
            mq = out_stu.extras.get("multi_q")
            if mq is not None:
                loss = loss + 0.25 * _key_alignment_loss(mq, q_tgt, w_keys)
            mq2 = out_stu.extras.get("multi_q_stage2")
            if mq2 is not None:
                loss = loss + 0.15 * _key_alignment_loss(mq2, q_tgt, w_keys)
            if w_vals.shape[0] > 1:
                loss = loss + 0.20 * model.value_span_recon_loss(w_vals, prim_ids[idx_t], prim_cue[idx_t])

        loss.backward()
        opt.clip_grad_norm_(2.0)
        opt.step()
        last_opsd_loss = float(out_stu.loss.detach().item())
        last_kl = float(kl_loss.detach().item())

    # 4. Ingest full persistent KB (domain docs + accumulated hindsight lessons) and invest direct KB compute!
    model.ingest_documents(corp_ids, corp_cue, corp_end, pad_id=pad_id, clear_first=True)
    touched_nodes = 0
    seesaw_loss = last_opsd_loss

    if seesaw_kb_steps > 0:
        saved_req = {n: p.requires_grad for n, p in model.named_parameters()}
        if freeze_backbone_in_seesaw:
            for p in model.parameters():
                p.requires_grad_(False)
        updater = SparseNodeRMSUpdater(
            model.memory,
            lr=3e-3,
            beta=0.95,
            anchor_weight=0.15,
            grad_clip=0.5,
            capture_anchor=True,
        )
        model.eval()
        try:
            for _ in range(int(seesaw_kb_steps)):
                # Sample tasks and push direct gradients into ALL touched KB nodes (both Stage 1 & Stage 2!)
                sb_idx = rng.sample(range(n_tasks), min(batch_size, n_tasks))
                sb = [train_tasks[i] for i in sb_idx]
                sx, sy = encode_task_batch(sb, tokenizer, use_oracle_hint=False, device=device, max_seq_len=max_seq_len)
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
        "probe_pass_at_1": probe_res["pass_at_1"],
        "hindsight_notes_added": added_hindsight,
        "total_corpus_docs": len(corpus_docs),
        "opsd_final_loss": round(last_opsd_loss, 4),
        "opsd_final_kl": round(last_kl, 4),
        "seesaw_kb_steps": int(seesaw_kb_steps),
        "seesaw_final_loss": round(seesaw_loss, 4),
        "seesaw_touched_nodes": touched_nodes,
        "round_seconds": round(elapsed_s, 2),
    }
