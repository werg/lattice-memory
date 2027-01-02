"""First-class Speed-2 episodic recall, unified asymmetric keyspace, and FP32 meta-KB primitives.

Promoted from verified ``werg/lattice-memory`` breakthroughs so every downstream consumer
(``bench/*``, ``chunky``, ``natlang``) shares ONE canonical implementation instead of diverging:

1. ``UnifiedKeySpace``: Single canonical write/read key space with a shared strictly-causal
   entity-binding attention block (``ctx_qkv`` + zero-init ``ctx_o``, TPU/XLA-safe head layout),
   near-identity shared ``base_proj``, and **asymmetric zero-init ``write_adapter`` /
   ``read_adapter``** — guaranteeing exact ``step-0 cos(write_key, read_q0) == 1.000`` while
   letting document-write phrasing ("...Vault-X is") and question-read phrasing
   ("...Vault-X?\\nAnswer:") separate cleanly under InfoNCE.
2. ``retrieval_infonce_loss``: Static-shape, zero-host-sync, XLA/TPU-safe multi-positive
   entity-bound InfoNCE + absent-query repulsion margin.
3. ``ExactKVBank``: Speed-2 collision-free verbatim episodic store with unit-normalized keys,
   full-resolution values, ``target_ids``, and ``doc_ids`` provenance; sharpened
   ``cos.clamp(0, 1)^2`` scoring; direct kNN-LM verbatim copy head (``knn_interpolate_logits``);
   and strict gold-document ``measure_strict_recall`` (zero wrong-document false credit).
4. ``FP32SparseDeltaMetaKB``: Persistent FP32 working sparse delta overlay over frozen quantized
   (INT4/INT8/BF16) ``DifferentiableLatticeMemory`` tables with mass-invariant anchored per-node
   RMSProp and single-shot ``consolidate_into_memory()`` (22x larger INT4 meta-KB adaptation
   with 97.5% consolidation retention and zero backbone updates).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from lattice_memory.core import (
    DifferentiableLatticeMemory,
    SparseLatticeOverlay,
    SparseNodeRMSUpdater,
)

__all__ = [
    "CausalDocMomentum",
    "ContinuousCopyGate",
    "DeltaNetUnifiedKeySpace",
    "ExactKVBank",
    "FP32SparseDeltaMetaKB",
    "GatedDeltaNetBlock",
    "HybridCopyGate",
    "KeyEchoCodec",
    "MultiHopBridgeRefiner",
    "NegativeKeyQueue",
    "UnifiedKeySpace",
    "WalkTrajectoryDeltaNet",
    "retrieval_infonce_loss",
]


def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


class UnifiedKeySpace(nn.Module):
    """Single canonical key space shared across ALL writing, reading, multi-query, and multi-stage paths.

    Combines:
      - Shared strictly-causal context-binding attention (``_bind_context``, zero-init ``ctx_o``)
        using XLA/TPU-safe ``split+stack`` / ``unbind+cat`` head layouts so trailing template
        tokens bind onto preceding entity/subject tokens identically on write and read paths.
      - Asymmetric zero-init ``write_adapter`` and ``read_adapter`` on top of ONE shared
        ``base_proj: in_dim -> key_dim`` so step-0 ``cos(write_key, read_q0) == 1.000`` on
        identical context while asymmetric document-vs-question phrasing separates cleanly under
        InfoNCE supervision.
      - Multi-query residual offsets (``q_1..q_{Q-1}``) and optional multi-stage hop adapters.
    """

    def __init__(
        self,
        in_dim: int,
        key_dim: int,
        *,
        num_queries: int = 4,
        num_extra_stages: int = 0,
        offset_init_std: float = 0.05,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.key_dim = int(key_dim)
        self.num_queries = max(1, int(num_queries))
        self.num_extra_stages = max(0, int(num_extra_stages))

        h_cand = 8
        while h_cand > 1 and (self.in_dim % h_cand != 0):
            h_cand -= 1
        self.ctx_num_heads = h_cand
        self.ctx_head_dim = self.in_dim // self.ctx_num_heads
        self.ctx_qkv = nn.Linear(self.in_dim, 3 * self.in_dim, bias=False)
        self.ctx_o = nn.Linear(self.in_dim, self.in_dim, bias=False)

        # Asymmetric zero-init adapters: exact step-0 cos=1.000 + clean document/question separation.
        self.write_adapter = nn.Linear(self.in_dim, self.in_dim, bias=False)
        self.read_adapter = nn.Linear(self.in_dim, self.in_dim, bias=False)

        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 4049)
        with torch.no_grad():
            nn.init.normal_(self.ctx_qkv.weight, std=1.0 / math.sqrt(self.in_dim), generator=gen)
            nn.init.zeros_(self.ctx_o.weight)
            nn.init.zeros_(self.write_adapter.weight)
            nn.init.zeros_(self.read_adapter.weight)

        self.base_proj = nn.Linear(self.in_dim, self.key_dim, bias=False)
        with torch.no_grad():
            w = torch.randn(self.key_dim, self.in_dim, generator=gen) / math.sqrt(self.in_dim)
            if self.in_dim == self.key_dim:
                w = 0.7 * torch.eye(self.key_dim) + 0.3 * w
            self.base_proj.weight.copy_(w)

        if self.num_queries > 1:
            self.query_offsets = nn.Linear(
                self.in_dim, (self.num_queries - 1) * self.key_dim, bias=False
            )
            with torch.no_grad():
                nn.init.normal_(
                    self.query_offsets.weight,
                    std=float(offset_init_std) / math.sqrt(self.in_dim),
                    generator=gen,
                )
        else:
            self.query_offsets = None

        self.stage_adapters = nn.ModuleList()
        for _ in range(self.num_extra_stages):
            ad = nn.Linear(self.in_dim, self.in_dim, bias=False)
            nn.init.zeros_(ad.weight)
            self.stage_adapters.append(ad)

    @property
    def proj(self) -> nn.Linear:
        return self.base_proj

    def _bind_context(
        self, x: torch.Tensor, *, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Context-binding attention over sequence dim (exact 0-delta at step 0).

        Uses strictly causal masking by default (``attn_mask is None``), OR accepts any explicit
        boolean/additive ``attn_mask`` so write-time encoding supports **bidirectional chunk** and
        **inverse-causal suffix hindsight** masking (``k_c >= q_c``, exact ``0.0`` prefix leak).
        """
        if x.ndim != 3 or x.shape[1] == 0:
            return x
        bsz, seq_len, dim = x.shape
        w_dt = self.ctx_qkv.weight.dtype
        xn = _rms_norm(x).to(w_dt)
        q_raw, k_raw, v_raw = self.ctx_qkv(xn).chunk(3, dim=-1)
        # Split+stack / unbind+cat keeps TorchTPU/XLA compile backward 100% contiguous.
        q = torch.stack(q_raw.split(self.ctx_head_dim, dim=-1), dim=1)
        k = torch.stack(k_raw.split(self.ctx_head_dim, dim=-1), dim=1)
        v = torch.stack(v_raw.split(self.ctx_head_dim, dim=-1), dim=1)
        if attn_mask is not None:
            mask = attn_mask.to(device=q.device)
            if mask.dtype != torch.bool:
                mask = mask.to(dtype=q.dtype)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False, dropout_p=0.0)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        out = torch.cat(out.unbind(dim=1), dim=-1).reshape(bsz, seq_len, dim)
        return x + self.ctx_o(out).to(x.dtype)

    def encode_write_key(
        self, x: torch.Tensor, *, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        xb = self._bind_context(x, attn_mask=attn_mask)
        xn = _rms_norm(xb).to(self.base_proj.weight.dtype)
        xn = xn + self.write_adapter(xn)
        return F.normalize(self.base_proj(xn).float(), dim=-1, eps=1e-6).to(x.dtype)

    def encode_read_queries(
        self,
        x: torch.Tensor,
        *,
        stage_idx: int = 0,
        slice_start: int = 0,
    ) -> torch.Tensor:
        xb = self._bind_context(x)
        if slice_start > 0 and xb.ndim == 3 and slice_start < xb.shape[1]:
            xb = xb[:, slice_start:, :]
        xn = _rms_norm(xb).to(self.base_proj.weight.dtype)
        xn = xn + self.read_adapter(xn)
        if stage_idx > 0 and (stage_idx - 1) < len(self.stage_adapters):
            xn = xn + self.stage_adapters[stage_idx - 1](xn)
        base = self.base_proj(xn).float()
        q0 = F.normalize(base, dim=-1, eps=1e-6)
        if self.query_offsets is None:
            return q0.unsqueeze(-2).to(x.dtype)
        offs = self.query_offsets(xn).float().reshape(*xb.shape[:-1], self.num_queries - 1, self.key_dim)
        q_rest = F.normalize(base.unsqueeze(-2) + offs, dim=-1, eps=1e-6)
        return torch.cat((q0.unsqueeze(-2), q_rest), dim=-2).to(x.dtype)

    def forward(self, x: torch.Tensor, *, stage_idx: int = 0) -> torch.Tensor:
        return self.encode_read_queries(x, stage_idx=stage_idx)

    def diversity_loss(self, queries: torch.Tensor) -> torch.Tensor:
        if self.num_queries <= 1:
            return queries.new_zeros((), dtype=torch.float32)
        q_flat = F.normalize(queries.float().reshape(-1, self.num_queries, self.key_dim), dim=-1, eps=1e-6)
        gram = torch.bmm(q_flat, q_flat.transpose(1, 2))
        eye = torch.eye(self.num_queries, device=queries.device, dtype=gram.dtype).unsqueeze(0)
        return ((gram * (1.0 - eye)) ** 2).sum(dim=(1, 2)).mean() / (self.num_queries * (self.num_queries - 1))


def retrieval_infonce_loss(
    sims: torch.Tensor,
    pos_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    absent_mask: torch.Tensor | None = None,
    tau: float = 16.0,
    absent_margin: float = 0.20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Static-shape, zero-host-sync multi-positive entity-bound InfoNCE + absent-query repulsion.

    Args:
        sims: ``(..., N_mem)`` query-key cosine similarities.
        pos_mask: ``(..., N_mem)`` bool mask marking gold same-document, same-target write keys.
        valid_mask: ``(..., N_mem)`` bool mask marking valid entries in the bank.
        absent_mask: Optional ``(...)`` bool mask marking unanswerable queries whose max cosine
            should stay below ``absent_margin``.
        tau: Inverse softmax temperature (default ``16.0``).
        absent_margin: Max allowed cosine for absent queries (default ``0.20``).

    Returns:
        ``(loss_scalar, top1_acc_detached)``.
    """
    sims_f = sims.float()
    v_m = valid_mask.bool()
    p_m = pos_mask.bool() & v_m
    has_pos = p_m.any(dim=-1)
    has_any = v_m.any(dim=-1)
    pos_rows = has_pos & has_any

    safe_v = torch.cat((v_m[..., :1] | ~has_any.unsqueeze(-1), v_m[..., 1:]), dim=-1)
    logits = (sims_f * float(tau)).masked_fill(~safe_v, -1e9)
    log_p = F.log_softmax(logits, dim=-1)

    safe_p = torch.cat((p_m[..., :1] | ~pos_rows.unsqueeze(-1), p_m[..., 1:]), dim=-1)
    pos_logp = torch.logsumexp(log_p.masked_fill(~safe_p, -1e9), dim=-1)
    pos_denom = pos_rows.float().sum().clamp_min(1.0)
    loss = (-pos_logp).masked_fill(~pos_rows, 0.0).sum() / pos_denom

    with torch.no_grad():
        top1_i = sims_f.masked_fill(~safe_v, -1e9).argmax(dim=-1, keepdim=True)
        top1_hit = p_m.gather(-1, top1_i).squeeze(-1) & pos_rows
        top1_acc = top1_hit.float().sum() / pos_denom

    if absent_mask is not None:
        abs_rows = absent_mask.bool() & has_any & (~has_pos)
        max_s = sims_f.masked_fill(~safe_v, -1e9).amax(dim=-1)
        abs_pen = F.relu(max_s - float(absent_margin)).masked_fill(~abs_rows, 0.0)
        abs_denom = abs_rows.float().sum().clamp_min(1.0)
        loss = loss + 2.0 * (abs_pen.sum() / abs_denom)

    return loss, top1_acc.detach()


class ExactKVBank:
    """Speed-2 collision-free content-addressable verbatim KV store paired with the graded lattice.

    Stores exact unit-normalized keys, full-resolution values, optional ``target_ids`` (for direct
    kNN-LM verbatim token copying), and optional ``doc_ids`` (for strict gold-document provenance).
    Uses sharpened ``cos.clamp(0, 1)^2`` scoring and preserves exact ``0 -> 0`` blank-KB parity.
    """

    def __init__(self, *, max_entries: int = 0, doc_boost: float = 0.0, score_floor: float = 0.0) -> None:
        self.max_entries = max(0, int(max_entries))
        self.doc_boost = max(0.0, min(0.8, float(doc_boost)))
        self.score_floor = max(0.0, min(0.95, float(score_floor)))
        self.keys_u: torch.Tensor | None = None
        self.vals: torch.Tensor | None = None
        self.target_ids: torch.Tensor | None = None
        self.doc_ids: torch.Tensor | None = None
        # Coarse passage/document centroids for 2-level coarse-to-fine retrieval (auto-built from doc_ids)
        self.doc_keys_u: torch.Tensor | None = None  # (N_doc, D_k)
        self.entry_doc_slots: torch.Tensor | None = None  # (N,) int64 index into doc_keys_u (-1 if none)

    def __len__(self) -> int:
        return 0 if self.keys_u is None else int(self.keys_u.shape[0])

    def clear(self) -> None:
        self.keys_u = None
        self.vals = None
        self.target_ids = None
        self.doc_ids = None
        self.doc_keys_u = None
        self.entry_doc_slots = None

    @torch.no_grad()
    def _rebuild_doc_centroids(self) -> None:
        """Build 1 unit-normalized coarse document centroid key per unique ``doc_id >= 0``."""
        if (
            self.keys_u is None
            or self.doc_ids is None
            or self.keys_u.shape[0] == 0
            or self.doc_ids.numel() == 0
        ):
            self.doc_keys_u = None
            self.entry_doc_slots = None
            return
        dids = self.doc_ids
        valid = dids >= 0
        if not bool(valid.any().item()):
            self.doc_keys_u = None
            self.entry_doc_slots = None
            return
        uniq_docs, inv = torch.unique(dids[valid], sorted=True, return_inverse=True)
        n_docs = int(uniq_docs.shape[0])
        d_k = int(self.keys_u.shape[-1])
        sums = torch.zeros((n_docs, d_k), device=self.keys_u.device, dtype=torch.float32)
        sums.index_add_(0, inv, self.keys_u[valid].float())
        self.doc_keys_u = F.normalize(sums, dim=-1, eps=1e-6).to(self.keys_u.dtype).contiguous()
        slots = torch.full_like(dids, -1)
        slots[valid] = inv
        self.entry_doc_slots = slots.contiguous()

    def _trim(self) -> None:
        if self.max_entries > 0 and self.keys_u is not None and self.keys_u.shape[0] > self.max_entries:
            self.keys_u = self.keys_u[-self.max_entries :].contiguous()
            if self.vals is not None:
                self.vals = self.vals[-self.max_entries :].contiguous()
            if self.target_ids is not None:
                self.target_ids = self.target_ids[-self.max_entries :].contiguous()
            if self.doc_ids is not None:
                self.doc_ids = self.doc_ids[-self.max_entries :].contiguous()
        self._rebuild_doc_centroids()

    @torch.no_grad()
    def set_entries(
        self,
        keys: torch.Tensor,
        vals: torch.Tensor,
        target_ids: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
    ) -> None:
        if keys.shape[0] == 0:
            self.clear()
            return
        store_dt = torch.bfloat16 if keys.device.type == "cuda" else torch.float32
        self.keys_u = F.normalize(keys.detach().float(), dim=-1, eps=1e-6).to(store_dt).contiguous()
        self.vals = vals.detach().to(store_dt).contiguous()
        self.target_ids = (
            target_ids.detach().to(device=keys.device, dtype=torch.long).contiguous()
            if target_ids is not None
            else None
        )
        self.doc_ids = (
            doc_ids.detach().to(device=keys.device, dtype=torch.long).contiguous()
            if doc_ids is not None
            else None
        )
        self._trim()

    @torch.no_grad()
    def append_entries(
        self,
        keys: torch.Tensor,
        vals: torch.Tensor,
        target_ids: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        *,
        overwrite: bool = False,
        overwrite_cos_threshold: float = 0.92,
    ) -> None:
        if keys.shape[0] == 0:
            return
        if self.keys_u is None or self.vals is None:
            self.set_entries(keys, vals, target_ids=target_ids, doc_ids=doc_ids)
            return
        dev = self.keys_u.device
        dt = self.keys_u.dtype
        ku_new = F.normalize(keys.detach().float(), dim=-1, eps=1e-6).to(device=dev, dtype=dt)
        v_new = vals.detach().to(device=dev, dtype=self.vals.dtype)
        old_k = self.keys_u
        old_v = self.vals
        old_t = self.target_ids
        old_d = self.doc_ids
        if overwrite and old_k.shape[0] > 0:
            # Prefer exact whole-document replacement when incoming non-negative doc_ids overlap existing
            # entries (zero collateral damage to unchanged facts, zero stale multi-token tails!).
            keep: torch.Tensor | None = None
            if old_d is not None and doc_ids is not None:
                d_new_dev = doc_ids.detach().to(device=dev, dtype=torch.long)
                pos_new_d = d_new_dev[d_new_dev >= 0]
                if pos_new_d.numel() > 0:
                    uniq_new_d = torch.unique(pos_new_d)
                    overlap = torch.isin(old_d, uniq_new_d)
                    if bool(overlap.any().item()):
                        keep = ~overlap
            if keep is None:
                # Fallback when doc_ids don't overlap: supersede stale matching keys by cosine similarity.
                sim = torch.matmul(old_k.float(), ku_new.float().transpose(0, 1))
                keep = sim.max(dim=-1).values < float(overwrite_cos_threshold)
            if not bool(keep.all().item()):
                old_k = old_k[keep]
                old_v = old_v[keep]
                if old_t is not None:
                    old_t = old_t[keep]
                if old_d is not None:
                    old_d = old_d[keep]
        n_old = int(old_k.shape[0])
        n_new = int(ku_new.shape[0])
        self.keys_u = torch.cat((old_k, ku_new), dim=0).contiguous()
        self.vals = torch.cat((old_v, v_new), dim=0).contiguous()
        if old_t is not None or target_ids is not None:
            t_old = (
                old_t
                if old_t is not None
                else torch.full((n_old,), -1, dtype=torch.long, device=dev)
            )
            t_new = (
                target_ids.detach().to(device=dev, dtype=torch.long)
                if target_ids is not None
                else torch.full((n_new,), -1, dtype=torch.long, device=dev)
            )
            self.target_ids = torch.cat((t_old, t_new), dim=0).contiguous()
        if old_d is not None or doc_ids is not None:
            d_old = (
                old_d
                if old_d is not None
                else torch.full((n_old,), -1, dtype=torch.long, device=dev)
            )
            d_new = (
                doc_ids.detach().to(device=dev, dtype=torch.long)
                if doc_ids is not None
                else torch.full((n_new,), -1, dtype=torch.long, device=dev)
            )
            self.doc_ids = torch.cat((d_old, d_new), dim=0).contiguous()
        self._trim()

    def clone(self) -> ExactKVBank:
        out = ExactKVBank(max_entries=self.max_entries, doc_boost=self.doc_boost, score_floor=self.score_floor)
        out.keys_u = None if self.keys_u is None else self.keys_u.clone()
        out.vals = None if self.vals is None else self.vals.clone()
        out.target_ids = None if self.target_ids is None else self.target_ids.clone()
        out.doc_ids = None if self.doc_ids is None else self.doc_ids.clone()
        out._rebuild_doc_centroids()
        return out

    def swap_payloads(self) -> ExactKVBank:
        """Roll values/targets/doc_ids across keys for counterfactual reliance tests."""
        out = self.clone()
        if out.vals is not None and out.vals.shape[0] > 1:
            shift = max(1, out.vals.shape[0] // 2)
            out.vals = torch.roll(out.vals, shifts=shift, dims=0).contiguous()
            if out.target_ids is not None:
                out.target_ids = torch.roll(out.target_ids, shifts=shift, dims=0).contiguous()
            if out.doc_ids is not None:
                out.doc_ids = torch.roll(out.doc_ids, shifts=shift, dims=0).contiguous()
            out._rebuild_doc_centroids()
        return out

    def to_payload(self) -> dict[str, Any]:
        return {
            "max_entries": int(self.max_entries),
            "doc_boost": float(self.doc_boost),
            "score_floor": float(self.score_floor),
            "keys_u": None if self.keys_u is None else self.keys_u.detach().cpu(),
            "vals": None if self.vals is None else self.vals.detach().cpu(),
            "target_ids": None if self.target_ids is None else self.target_ids.detach().cpu(),
            "doc_ids": None if self.doc_ids is None else self.doc_ids.detach().cpu(),
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any] | None, *, device: torch.device | str = "cpu") -> ExactKVBank:
        if not payload:
            return cls()
        out = cls(
            max_entries=int(payload.get("max_entries", 0)),
            doc_boost=float(payload.get("doc_boost", 0.0)),
            score_floor=float(payload.get("score_floor", 0.0)),
        )
        dev = torch.device(device)
        if payload.get("keys_u") is not None:
            out.keys_u = payload["keys_u"].to(dev).contiguous()
        if payload.get("vals") is not None:
            out.vals = payload["vals"].to(dev).contiguous()
        if payload.get("target_ids") is not None:
            out.target_ids = payload["target_ids"].to(device=dev, dtype=torch.long).contiguous()
        if payload.get("doc_ids") is not None:
            out.doc_ids = payload["doc_ids"].to(device=dev, dtype=torch.long).contiguous()
        out._rebuild_doc_centroids()
        return out

    def _apply_doc_boost(
        self,
        qb: torch.Tensor,  # (blk, Q, D_k)
        tok_cos: torch.Tensor,  # (blk, N)
        *,
        dev: torch.device,
        mm_dt: torch.dtype,
        doc_evidence: torch.Tensor | None = None,  # optional (blk, N_doc) causal trajectory evidence
    ) -> torch.Tensor:
        """2-level coarse-to-fine boost combining fine token cosine with coarse document affinity.

        When ``doc_evidence`` is provided (e.g. from ``CausalDocMomentum``), uses the full
        salience-weighted causal prompt/trajectory document posterior instead of single-token
        document similarity!
        """
        if (
            self.doc_boost <= 0.0
            or self.doc_keys_u is None
            or self.entry_doc_slots is None
            or self.doc_keys_u.shape[0] < 2
        ):
            return tok_cos
        n_base = int(self.entry_doc_slots.shape[0])
        if tok_cos.shape[-1] < n_base:
            return tok_cos
        if doc_evidence is not None and doc_evidence.shape[-1] == self.doc_keys_u.shape[0]:
            doc_cos = doc_evidence.to(device=dev, dtype=torch.float32)
        else:
            dk_all = self.doc_keys_u.to(device=dev, dtype=mm_dt)
            doc_cos = torch.einsum("mqd,nd->mqn", qb, dk_all).amax(dim=1).float()  # (blk, N_doc)
        slots = self.entry_doc_slots.to(device=dev)
        has_doc = slots >= 0
        safe_slots = slots.clamp_min(0)
        entry_dcos = doc_cos.index_select(1, safe_slots)
        alpha = float(self.doc_boost)
        blended = torch.where(
            has_doc.unsqueeze(0),
            (1.0 - alpha) * tok_cos[:, :n_base].float() + alpha * entry_dcos,
            tok_cos[:, :n_base].float(),
        )
        if tok_cos.shape[-1] == n_base:
            return blended
        return torch.cat((blended, tok_cos[:, n_base:].float()), dim=-1)

    @torch.no_grad()
    def lookup_target_and_doc_ids(
        self,
        multi_q: torch.Tensor,
        top_k: int,
        *,
        doc_evidence: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor] | None:
        """Return ``(ret_target_ids, ret_doc_ids, ret_cos)`` for strict gold-doc recall & kNN-LM."""
        k_req = int(top_k)
        if k_req <= 0 or self.keys_u is None or self.target_ids is None or self.keys_u.shape[0] == 0:
            return None
        dev = multi_q.device
        mm_dt = torch.bfloat16 if (dev.type == "cuda" and torch.is_autocast_enabled()) else torch.float32
        k_all = self.keys_u.to(device=dev, dtype=mm_dt)
        t_all = self.target_ids.to(device=dev)
        d_all = self.doc_ids.to(device=dev) if self.doc_ids is not None else None
        n_mem = int(k_all.shape[0])
        k_sel = min(k_req, n_mem)

        # Accept both (..., D_k) and (..., Q, D_k) where multi_q has shape (B, T, Q, D_k) or (..., Q, D_k)
        squeeze_q = False
        q_in = multi_q
        if q_in.ndim == 2:
            q_in = q_in.unsqueeze(0).unsqueeze(2)
            squeeze_q = True
        elif q_in.ndim == 3:
            q_in = q_in.unsqueeze(2)
            squeeze_q = True
        bsz, seq_len, n_q, d_k = q_in.shape
        q_flat = F.normalize(q_in.float(), dim=-1, eps=1e-6).to(mm_dt).reshape(bsz * seq_len, n_q, d_k)
        ev_flat = (
            doc_evidence.reshape(bsz * seq_len, -1)
            if doc_evidence is not None and doc_evidence.numel() > 0
            else None
        )
        out_t = torch.empty((bsz * seq_len, k_sel), dtype=torch.long, device=dev)
        out_d = torch.empty((bsz * seq_len, k_sel), dtype=torch.long, device=dev) if d_all is not None else None
        out_c = torch.empty((bsz * seq_len, k_sel), dtype=torch.float32, device=dev)
        q_blk = 256
        for st in range(0, bsz * seq_len, q_blk):
            ed = min(bsz * seq_len, st + q_blk)
            qb = q_flat[st:ed]
            ev_b = ev_flat[st:ed] if ev_flat is not None else None
            cos_max = torch.einsum("mqd,nd->mqn", qb, k_all).amax(dim=1)
            cos_max = self._apply_doc_boost(qb, cos_max, dev=dev, mm_dt=mm_dt, doc_evidence=ev_b)
            top_c, top_i = torch.topk(cos_max.float(), k=k_sel, dim=-1)
            out_t[st:ed] = t_all[top_i]
            out_c[st:ed] = top_c
            if out_d is not None and d_all is not None:
                out_d[st:ed] = d_all[top_i]
        lead = multi_q.shape[:-1] if squeeze_q else (bsz, seq_len)
        return (
            out_t.view(*lead, k_sel),
            out_d.view(*lead, k_sel) if out_d is not None else None,
            out_c.view(*lead, k_sel),
        )

    @torch.no_grad()
    def lookup_target_ids(self, multi_q: torch.Tensor, top_k: int) -> torch.Tensor | None:
        pack = self.lookup_target_and_doc_ids(multi_q, top_k)
        return None if pack is None else pack[0]

    @torch.no_grad()
    def knn_interpolate_logits(
        self,
        base_logits: torch.Tensor,
        multi_q: torch.Tensor,
        *,
        top_k: int = 8,
        temp: float = 32.0,
        max_lambda: float = 0.85,
        cos_threshold: float = 0.35,
    ) -> torch.Tensor:
        """kNN-LM direct target-ID probability interpolation with exact empty-bank parity."""
        pack = self.lookup_target_and_doc_ids(multi_q, top_k)
        if pack is None:
            return base_logits
        ret_tids, _, ret_cos = pack
        vocab = int(base_logits.shape[-1])
        valid_t = (ret_tids >= 0) & (ret_tids < vocab)
        any_valid = valid_t.any(dim=-1, keepdim=True)
        safe_cos = ret_cos.float().masked_fill(~valid_t, -1e9)
        p_lm = F.softmax(base_logits.float(), dim=-1)
        w_knn = F.softmax(safe_cos * float(temp), dim=-1)
        w_knn = torch.where(valid_t, w_knn, torch.zeros_like(w_knn))
        p_knn = torch.zeros_like(p_lm)
        p_knn.scatter_add_(-1, ret_tids.clamp(0, vocab - 1), w_knn)
        peak_cos = safe_cos.amax(dim=-1, keepdim=True)
        active = any_valid & (peak_cos > 0.0)
        lam = float(max_lambda) * torch.sigmoid(12.0 * (peak_cos - float(cos_threshold)))
        lam = torch.where(active, lam, torch.zeros_like(lam))
        p_mix = ((1.0 - lam) * p_lm + lam * p_knn).clamp(min=1e-12)
        return torch.where(active, torch.log(p_mix).to(base_logits.dtype), base_logits)

    @torch.no_grad()
    def measure_strict_recall(
        self,
        multi_q: torch.Tensor,
        gold_target_ids: torch.Tensor,
        *,
        gold_doc_ids: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        top_k: int = 32,
    ) -> dict[str, float]:
        """Measure strict gold-document recall (zero wrong-doc false credit when ``doc_ids`` exist)."""
        pack = self.lookup_target_and_doc_ids(multi_q, top_k=top_k)
        if pack is None or self.target_ids is None:
            return {
                "write_coverage": 0.0,
                "doc_hit_at_1": 0.0,
                "doc_hit_at_k": 0.0,
                "strict_tok_recall_at_1": 0.0,
                "strict_tok_recall_at_k": 0.0,
                "bank_entries": float(len(self)),
            }
        ret_t, ret_d, _ = pack
        k_eff = int(ret_t.shape[-1])
        g_t = gold_target_ids.detach().reshape(-1).cpu().tolist()
        r_t = ret_t.detach().reshape(-1, k_eff).cpu().tolist()
        r_d = ret_d.detach().reshape(-1, k_eff).cpu().tolist() if ret_d is not None else None
        g_d = gold_doc_ids.detach().reshape(-1).cpu().tolist() if gold_doc_ids is not None else None
        v_m = (
            valid_mask.detach().reshape(-1).cpu().tolist()
            if valid_mask is not None
            else [t >= 0 for t in g_t]
        )
        written_pairs: set[tuple[int, int]] | None = None
        written_tids = set(self.target_ids.detach().cpu().tolist())
        if self.doc_ids is not None and g_d is not None:
            written_pairs = set(
                zip(
                    self.doc_ids.detach().cpu().tolist(),
                    self.target_ids.detach().cpu().tolist(),
                    strict=True,
                )
            )
        tot = cov = dh1 = dhk = tr1 = trk = 0
        for idx, (gt, rt_row, ok) in enumerate(zip(g_t, r_t, v_m, strict=True)):
            if not ok or gt < 0:
                continue
            tot += 1
            gd = g_d[idx] if g_d is not None else -1
            rd_row = r_d[idx] if r_d is not None else None
            if written_pairs is not None and gd >= 0:
                if (gd, gt) not in written_pairs:
                    continue
                cov += 1
                if rd_row is not None and rd_row[0] == gd:
                    dh1 += 1
                    if rt_row[0] == gt:
                        tr1 += 1
                if rd_row is not None and any(d == gd for d in rd_row):
                    dhk += 1
                if rd_row is not None and any(d == gd and t == gt for d, t in zip(rd_row, rt_row, strict=True)):
                    trk += 1
            else:
                if gt not in written_tids:
                    continue
                cov += 1
                if rt_row[0] == gt:
                    tr1 += 1
                    dh1 += 1
                if gt in rt_row:
                    trk += 1
                    dhk += 1
        return {
            "write_coverage": round(cov / max(tot, 1), 4),
            "doc_hit_at_1": round(dh1 / max(cov, 1), 4),
            "doc_hit_at_k": round(dhk / max(cov, 1), 4),
            "strict_tok_recall_at_1": round(tr1 / max(cov, 1), 4),
            "strict_tok_recall_at_k": round(trk / max(cov, 1), 4),
            "bank_entries": float(len(self)),
        }

    def lookup(
        self,
        multi_q: torch.Tensor,
        top_k: int,
        *,
        extra_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        extra_doc_ids: torch.Tensor | None = None,
        doc_evidence: torch.Tensor | None = None,
        return_key_feedback: bool = False,
        return_ret_keys: bool = False,
    ) -> Any:
        k_req = int(top_k)
        if k_req <= 0:
            return None
        dev = multi_q.device
        mm_dt = torch.bfloat16 if (dev.type == "cuda" and torch.is_autocast_enabled()) else torch.float32
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        d_parts: list[torch.Tensor] = []
        has_docs = False
        if self.keys_u is not None and self.vals is not None and self.keys_u.shape[0] > 0:
            k_parts.append(self.keys_u.to(device=dev, dtype=mm_dt))
            v_parts.append(self.vals.to(device=dev, dtype=mm_dt))
            if self.doc_ids is not None and self.doc_ids.shape[0] == self.keys_u.shape[0]:
                d_parts.append(self.doc_ids.to(device=dev, dtype=torch.long))
                has_docs = True
            else:
                d_parts.append(torch.full((self.keys_u.shape[0],), -1, device=dev, dtype=torch.long))
        if extra_kv is not None and extra_kv[0].shape[0] > 0:
            ek, ev = extra_kv
            k_parts.append(F.normalize(ek.float(), dim=-1, eps=1e-6).to(device=dev, dtype=mm_dt))
            v_parts.append(ev.to(device=dev, dtype=mm_dt))
            if extra_doc_ids is not None and extra_doc_ids.shape[0] == ek.shape[0]:
                d_parts.append(extra_doc_ids.detach().to(device=dev, dtype=torch.long))
                has_docs = True
            else:
                d_parts.append(torch.full((ek.shape[0],), -1, device=dev, dtype=torch.long))
        if not k_parts:
            return None
        k_all = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=0)
        v_all = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=0)
        d_all = (d_parts[0] if len(d_parts) == 1 else torch.cat(d_parts, dim=0)) if has_docs else None
        n_mem = int(k_all.shape[0])
        k_sel = min(k_req, n_mem)

        bsz, seq_len, n_q, d_k = multi_q.shape
        q_flat = F.normalize(multi_q.float(), dim=-1, eps=1e-6).to(mm_dt).reshape(bsz * seq_len, n_q, d_k)
        ev_flat = (
            doc_evidence.reshape(bsz * seq_len, -1)
            if doc_evidence is not None and doc_evidence.numel() > 0
            else None
        )
        total_bt = bsz * seq_len
        block = 256 if n_mem > 4096 else 512
        sc_chunks: list[torch.Tensor] = []
        raw_sim_chunks: list[torch.Tensor] = []
        idx_chunks: list[torch.Tensor] = []
        k_t = k_all.transpose(0, 1)
        for st in range(0, total_bt, block):
            qb = q_flat[st : st + block]
            ev_b = ev_flat[st : st + block] if ev_flat is not None else None
            sim_q = torch.matmul(qb, k_t).amax(dim=1).float()
            sim_q = self._apply_doc_boost(qb, sim_q, dev=dev, mm_dt=mm_dt, doc_evidence=ev_b)
            top_sim, top_i = torch.topk(sim_q, k=k_sel, dim=-1)
            # Sharpened positive-cosine contrast with optional noise floor for clean miss abstention:
            # exact match -> 1.0, below score_floor / unrelated -> exact 0.0 (zero channel leakage!).
            if self.score_floor > 0.0:
                cal_sim = ((top_sim - self.score_floor) / max(1.0 - self.score_floor, 1e-4)).clamp(0.0, 1.0)
            else:
                cal_sim = top_sim.clamp(0.0, 1.0)
            sc_chunks.append(cal_sim.pow(2))
            if return_key_feedback:
                raw_sim_chunks.append(top_sim)
            idx_chunks.append(top_i)
        scores_ex = torch.cat(sc_chunks, dim=0).view(bsz, seq_len, k_sel)
        idx_ex = torch.cat(idx_chunks, dim=0).view(-1)
        slots_ex = v_all.index_select(0, idx_ex).view(bsz, seq_len, k_sel, v_all.shape[-1])
        if not return_key_feedback and not return_ret_keys:
            return slots_ex, scores_ex

        k_ret_t = k_all.index_select(0, idx_ex).view(bsz, seq_len, k_sel, d_k)
        if not return_key_feedback:
            return slots_ex, scores_ex, k_ret_t.to(multi_q.dtype)

        # Rocchio Pseudo-Relevance Feedback centroid (k_prf) + same-document causal successor key (k_next)!
        top_sim_all = torch.cat(raw_sim_chunks, dim=0).view(bsz, seq_len, k_sel)
        w_fb = F.softmax(top_sim_all * 24.0, dim=-1)
        k_ret = k_ret_t.float()
        k_prf_sum = (w_fb.unsqueeze(-1) * k_ret).sum(dim=-2)
        k_prf = F.normalize(k_prf_sum, dim=-1, eps=1e-6).to(multi_q.dtype)

        next_i = (idx_ex + 1).clamp(max=n_mem - 1)
        has_next = (idx_ex + 1) < n_mem
        if d_all is not None:
            has_next = has_next & (d_all[idx_ex] >= 0) & (d_all[next_i] == d_all[idx_ex])
        k_next_slots = k_all.index_select(0, next_i).view(bsz, seq_len, k_sel, d_k).float()
        w_next = w_fb * has_next.view(bsz, seq_len, k_sel).float()
        k_next_sum = (w_next.unsqueeze(-1) * k_next_slots).sum(dim=-2)
        has_any_next = k_next_sum.norm(dim=-1, keepdim=True) > 1e-6
        k_next = torch.where(has_any_next, F.normalize(k_next_sum, dim=-1, eps=1e-6), k_prf.float()).to(multi_q.dtype)
        if return_ret_keys:
            return slots_ex, scores_ex, k_prf, k_next, k_ret_t.to(multi_q.dtype)
        return slots_ex, scores_ex, k_prf, k_next


class HybridCopyGate(nn.Module):
    """Differentiable 7-parameter pool-size-invariant confidence gate unifying neural KB channels with kNN copy.

    Blends ``P_knn`` **on top of** full neural ``kb_on`` logits gated on 5 scale-invariant signals:
      1. ``peak_cos``: top-1 query-key cosine similarity in ``ExactKVBank``,
      2. ``contrast_margin``: ``peak_cos - max_cos(other_token_id)`` — invariant to bank size ``N``
         (rejects 265K-entry false-positive noise where competing tokens sit at the same cosine,
         while firing cleanly on BOTH unique ``N=5,000`` facts AND repeated-session majority hits!),
      3. ``consensus``: token-level peak kNN probability mass ``p_knn.max()``,
      4. ``kb_ent``: normalized entropy of ``P_kb`` (low on syntax -> OFF; high on opaque IDs -> ON),
      5. ``top1_agree``: ``P_kb(top1_tok)`` agreement signal.

    Preserves **exact ``0.00e+00`` empty-bank parity** (returns ``base_logits`` unchanged whenever
    no valid entries exist or ``peak_cos <= 0``).
    """

    def __init__(
        self,
        *,
        top_k: int = 8,
        init_temp: float = 32.0,
        max_lambda: float = 0.92,
    ) -> None:
        super().__init__()
        self.top_k = max(1, int(top_k))
        self.max_lambda = float(max_lambda)
        # Learnable weights [peak_cos, contrast_margin, consensus, kb_ent, top1_agree] + bias + inv temp.
        # Primary weight on pool-size-invariant contrast_margin (8.0) + conservative bias (-5.5) prevents
        # over-firing on large noisy corpora while firing decisively on true exact/majority hits!
        self.feat_w = nn.Parameter(torch.tensor([1.5, 8.0, 1.5, 1.5, -0.5], dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor(-5.5, dtype=torch.float32))
        init_raw = math.log(math.expm1(max(float(init_temp) - 4.0, 1.0)))
        self.raw_temp = nn.Parameter(torch.tensor(init_raw, dtype=torch.float32))
        self._last_mean_lam: float = 0.0

    @property
    def temperature(self) -> torch.Tensor:
        return F.softplus(self.raw_temp.float()) + 4.0

    def forward(
        self,
        base_logits: torch.Tensor,  # (B, T, V)
        multi_q: torch.Tensor,  # (B, T, Q, D_k) or (B, T, D_k)
        *,
        bank: ExactKVBank | None = None,
        extra_keys: torch.Tensor | None = None,  # (N, D_k)
        extra_tids: torch.Tensor | None = None,  # (N,) int64
        extra_doc_ids: torch.Tensor | None = None,  # (N,) int64 optional for consistent doc_boost
        doc_evidence: torch.Tensor | None = None,  # optional (B, T, N_doc) trajectory evidence
    ) -> torch.Tensor:
        dev = base_logits.device
        k_parts: list[torch.Tensor] = []
        t_parts: list[torch.Tensor] = []
        n_bank = 0
        if bank is not None and bank.keys_u is not None and bank.target_ids is not None and len(bank) > 0:
            k_parts.append(bank.keys_u.to(device=dev, dtype=torch.float32))
            t_parts.append(bank.target_ids.to(device=dev, dtype=torch.long))
            n_bank = int(bank.keys_u.shape[0])
        ex_doc_keys_u: torch.Tensor | None = None
        ex_doc_slots: torch.Tensor | None = None
        doc_boost_alpha = float(bank.doc_boost) if bank is not None else 0.0
        if extra_keys is not None and extra_tids is not None and extra_keys.shape[0] > 0:
            ek_u = F.normalize(extra_keys.detach().float(), dim=-1, eps=1e-6).to(dev)
            k_parts.append(ek_u)
            t_parts.append(extra_tids.detach().to(device=dev, dtype=torch.long))
            if doc_boost_alpha > 0.0 and extra_doc_ids is not None and extra_doc_ids.shape[0] == ek_u.shape[0]:
                ed = extra_doc_ids.detach().to(device=dev, dtype=torch.long)
                ed_valid = ed >= 0
                if bool(ed_valid.any().item()):
                    uniq_ed, inv_ed = torch.unique(ed[ed_valid], sorted=True, return_inverse=True)
                    if int(uniq_ed.shape[0]) >= 2:
                        sums = torch.zeros((int(uniq_ed.shape[0]), int(ek_u.shape[-1])), device=dev, dtype=torch.float32)
                        sums.index_add_(0, inv_ed, ek_u[ed_valid])
                        ex_doc_keys_u = F.normalize(sums, dim=-1, eps=1e-6)
                        slots_e = torch.full_like(ed, -1)
                        slots_e[ed_valid] = inv_ed
                        ex_doc_slots = slots_e
        if not k_parts:
            self._last_mean_lam = 0.0
            return base_logits

        k_all = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=0)
        t_all = t_parts[0] if len(t_parts) == 1 else torch.cat(t_parts, dim=0)
        n_mem = int(k_all.shape[0])
        k_sel = min(self.top_k, n_mem)

        q_in = multi_q.unsqueeze(2) if multi_q.ndim == 3 else multi_q
        bsz, seq_len, n_q, d_k = q_in.shape
        q_flat = F.normalize(q_in.detach().float(), dim=-1, eps=1e-6).reshape(bsz * seq_len, n_q, d_k)
        ev_flat = (
            doc_evidence.reshape(bsz * seq_len, -1)
            if doc_evidence is not None and doc_evidence.numel() > 0
            else None
        )

        ret_t = torch.empty((bsz * seq_len, k_sel), dtype=torch.long, device=dev)
        ret_c = torch.empty((bsz * seq_len, k_sel), dtype=torch.float32, device=dev)
        q_blk = 256
        for st in range(0, bsz * seq_len, q_blk):
            ed_i = min(bsz * seq_len, st + q_blk)
            qb = q_flat[st:ed_i]
            ev_b = ev_flat[st:ed_i] if ev_flat is not None else None
            cos_max = torch.einsum("mqd,nd->mqn", qb, k_all).amax(dim=1)
            if bank is not None and n_bank > 0:
                cos_max = bank._apply_doc_boost(qb, cos_max, dev=dev, mm_dt=torch.float32, doc_evidence=ev_b)
            if ex_doc_keys_u is not None and ex_doc_slots is not None:
                ex_dcos = torch.einsum("mqd,nd->mqn", qb, ex_doc_keys_u).amax(dim=1)
                has_ed = ex_doc_slots >= 0
                ent_ed = ex_dcos.index_select(1, ex_doc_slots.clamp_min(0))
                ex_slice = cos_max[:, n_bank:]
                blended_ex = torch.where(
                    has_ed.unsqueeze(0),
                    (1.0 - doc_boost_alpha) * ex_slice + doc_boost_alpha * ent_ed,
                    ex_slice,
                )
                cos_max = blended_ex if n_bank == 0 else torch.cat((cos_max[:, :n_bank], blended_ex), dim=-1)
            top_c, top_i = torch.topk(cos_max, k=k_sel, dim=-1)
            ret_c[st:ed_i] = top_c
            ret_t[st:ed_i] = t_all[top_i]
        ret_c = ret_c.view(bsz, seq_len, k_sel)
        ret_t = ret_t.view(bsz, seq_len, k_sel)

        vocab = int(base_logits.shape[-1])
        valid_t = (ret_t >= 0) & (ret_t < vocab)
        any_valid = valid_t.any(dim=-1)
        safe_c = ret_c.masked_fill(~valid_t, -1e9)

        log_p_kb = F.log_softmax(base_logits.float(), dim=-1)
        p_kb = log_p_kb.exp()
        kb_ent = (-(p_kb.detach() * log_p_kb.detach()).sum(dim=-1) / max(math.log(vocab), 1.0)).clamp(0.0, 1.0)
        peak_cos, top1_slot = safe_c.max(dim=-1)
        top1_tid = ret_t.gather(-1, top1_slot.unsqueeze(-1))
        # Pool-size-invariant contrast margin: gap between top-1 token cosine and best COMPETING token ID!
        other_mask = valid_t & (ret_t != top1_tid)
        other_cos = torch.where(other_mask, safe_c.clamp_min(0.0), torch.zeros_like(safe_c)).amax(dim=-1)
        contrast_margin = (peak_cos.clamp(0.0, 1.0) - other_cos).clamp(0.0, 1.0)

        w_knn = F.softmax(safe_c * self.temperature, dim=-1)
        w_knn = torch.where(valid_t, w_knn, torch.zeros_like(w_knn))
        p_knn = torch.zeros_like(p_kb)
        p_knn.scatter_add_(-1, ret_t.clamp(0, vocab - 1), w_knn)
        consensus = p_knn.detach().amax(dim=-1)
        top1_agree = torch.where(
            any_valid,
            p_kb.detach().gather(-1, top1_tid.clamp(0, vocab - 1)).squeeze(-1),
            torch.zeros_like(peak_cos),
        )

        active = any_valid & (peak_cos > 0.0)
        feats = torch.stack((peak_cos.clamp(-1.0, 1.0), contrast_margin, consensus, kb_ent, top1_agree), dim=-1)
        gate_logit = (feats * self.feat_w.float()).sum(dim=-1) + self.bias.float()
        lam = self.max_lambda * torch.sigmoid(gate_logit)
        lam = torch.where(active, lam, torch.zeros_like(lam))
        self._last_mean_lam = float(lam.detach().mean().item())

        lam_u = lam.unsqueeze(-1)
        p_mix = ((1.0 - lam_u) * p_kb + lam_u * p_knn).clamp(min=1e-12)
        log_mix = torch.log(p_mix).to(base_logits.dtype)
        return torch.where(active.unsqueeze(-1), log_mix, base_logits)


class CausalDocMomentum(nn.Module):
    """Salience-weighted causal document-evidence accumulator (ColBERT-style MaxSim in UnifiedKeySpace).

    Accumulates document centroid evidence across ALL preceding prompt and generated tokens:
        ``e_t = gamma * e_{t-1} + w_t * max_q(q_{t,q} @ doc_keys_u^T)+``
        ``z_t = gamma * z_{t-1} + w_t``
        ``bar_d_t = e_t / (z_t + eps)``
    with learned token salience ``w_t = sigmoid(salience_proj(rms_norm(h_t)))`` and learned decay
    ``gamma = sigmoid(raw_gamma)``. Runs as ONE parallel lower-triangular GEMM in training and exact
    ``O(1)`` per-token recurrence in cached AR generation (``<1e-5`` bit-exact parity!).
    """

    def __init__(self, hidden_dim: int, *, init_gamma_logit: float = 2.4) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.salience_proj = nn.Linear(self.hidden_dim, 1, bias=True)
        self.raw_gamma = nn.Parameter(torch.tensor(float(init_gamma_logit), dtype=torch.float32))
        with torch.no_grad():
            nn.init.zeros_(self.salience_proj.weight)
            nn.init.zeros_(self.salience_proj.bias)

    @property
    def gamma(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_gamma.float()).clamp(0.2, 0.99)

    def forward(
        self,
        h_seq: torch.Tensor,  # (B, T, H)
        q_seq: torch.Tensor,  # (B, T, Q, D_k) or (B, T, D_k)
        doc_keys_u: torch.Tensor,  # (N_doc, D_k)
        *,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
        slice_start: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Return ``(doc_evidence [B, T_out, N_doc], new_state=(e_last, z_last))``."""
        q_in = q_seq.unsqueeze(2) if q_seq.ndim == 3 else q_seq
        bsz, seq_len, n_q, d_k = q_in.shape
        n_doc = int(doc_keys_u.shape[0])
        dev = h_seq.device
        if n_doc == 0 or seq_len == 0:
            z_e = torch.zeros((bsz, max(0, seq_len - slice_start), n_doc), device=dev, dtype=torch.float32)
            st = state or (
                torch.zeros((bsz, n_doc), device=dev, dtype=torch.float32),
                torch.zeros((bsz, 1), device=dev, dtype=torch.float32),
            )
            return z_e, st

        w_dt = self.salience_proj.weight.dtype
        w_t = torch.sigmoid(self.salience_proj(_rms_norm(h_seq).to(w_dt)).float())  # (B, T, 1)
        q_u = F.normalize(q_in.float(), dim=-1, eps=1e-6)
        dk_u = F.normalize(doc_keys_u.to(device=dev).float(), dim=-1, eps=1e-6)
        d_raw = torch.einsum("btqd,nd->btqn", q_u, dk_u).amax(dim=-2)  # (B, T, N_doc)
        # Per-token mean-centering (TF-IDF-like spike filter): stopwords have flat cosine across all docs
        # (~0 after centering) while entity/date/keyword hits spike sharply onto matching documents!
        d_spike = (d_raw - d_raw.mean(dim=-1, keepdim=True)).clamp_min(0.0)
        wd = w_t * d_spike  # (B, T, N_doc)
        g = self.gamma

        if seq_len == 1:
            if state is not None:
                e_prev, z_prev = state
                e_cur = g * e_prev.to(device=dev, dtype=torch.float32) + wd[:, 0, :]
                z_cur = g * z_prev.to(device=dev, dtype=torch.float32) + w_t[:, 0, :]
            else:
                e_cur = wd[:, 0, :]
                z_cur = w_t[:, 0, :]
            bar_raw = (e_cur / z_cur.clamp_min(1e-6)).unsqueeze(1)
            bar_d = bar_raw / bar_raw.amax(dim=-1, keepdim=True).clamp_min(1e-4)
            return bar_d, (e_cur.detach(), z_cur.detach())

        # Parallel exact causal exponential decay via lower-triangular matrix L[t, s] = g^(t-s)
        idx = torch.arange(seq_len, device=dev, dtype=torch.float32)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # (T, T)
        causal = diff >= 0
        log_g = torch.log(g.clamp_min(1e-6))
        L = torch.where(causal, torch.exp(diff.clamp_min(0.0) * log_g), torch.zeros_like(diff))  # (T, T)
        e_seq = torch.einsum("ts,bsn->btn", L, wd)
        z_seq = torch.einsum("ts,bsk->btk", L, w_t)
        if state is not None:
            e_prev, z_prev = state
            decay_init = torch.exp((idx + 1.0) * log_g).view(1, seq_len, 1)  # (1, T, 1)
            e_seq = e_seq + decay_init * e_prev.to(device=dev, dtype=torch.float32).unsqueeze(1)
            z_seq = z_seq + decay_init * z_prev.to(device=dev, dtype=torch.float32).unsqueeze(1)
        bar_raw_full = e_seq / z_seq.clamp_min(1e-6)
        bar_d_full = bar_raw_full / bar_raw_full.amax(dim=-1, keepdim=True).clamp_min(1e-4)
        new_state = (e_seq[:, -1, :].detach(), z_seq[:, -1, :].detach())
        if slice_start > 0 and slice_start < seq_len:
            return bar_d_full[:, slice_start:, :], new_state
        return bar_d_full, new_state


class KeyEchoCodec(nn.Module):
    """Zero-core-edit Speed-1 graded lattice collision & misrouting detector via reserved key-echo channels.

    Reserves the last ``echo_dim`` channels of every Speed-1 lattice value vector to store a fixed
    unit-norm orthonormal projection ``k_echo = normalize(k @ P_echo)``. When ``M`` unrelated facts
    collide in a simplex cell, their averaged echo shrinks as ``||mean(k_echo)|| ~ 1/sqrt(M)``, and
    wrong-fact routing yields ``q_echo · s_echo <= 0`` — automatically silencing colliding or
    misrouted lattice cells while keeping clean deep hits sharp and exact ``0 -> 0`` blank parity!
    """

    def __init__(
        self,
        key_dim: int,
        value_dim: int,
        *,
        echo_dim: int = 64,
        echo_floor: float = 0.35,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.key_dim = int(key_dim)
        self.value_dim = int(value_dim)
        self.echo_dim = max(8, min(int(echo_dim), self.key_dim, self.value_dim // 4))
        self.echo_floor = max(0.0, min(0.95, float(echo_floor)))
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 13337)
        mat = torch.randn(self.key_dim, self.echo_dim, generator=gen)
        # Orthonormal columns so dot product preserves cosine similarity with minimal variance!
        q_mat, _ = torch.linalg.qr(mat)
        self.register_buffer("proj", q_mat[:, : self.echo_dim].contiguous())

    def encode_echo(self, keys: torch.Tensor) -> torch.Tensor:
        proj = self.proj.to(device=keys.device, dtype=torch.float32)
        k_u = F.normalize(keys.float(), dim=-1, eps=1e-6)
        return F.normalize(torch.matmul(k_u, proj), dim=-1, eps=1e-6)

    def pack_write_values(self, keys: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
        """Replace the last ``echo_dim`` channels of ``vals`` with unit-norm ``k_echo``."""
        echo = self.encode_echo(keys).to(device=vals.device, dtype=vals.dtype)
        return torch.cat((vals[..., : -self.echo_dim], echo), dim=-1)

    def calibrate_read_slots(
        self,
        multi_q: torch.Tensor,  # (B, T, Q, D_k)
        slots_lat: torch.Tensor,  # (B, T, Q * S_q, V)
        scores_lat: torch.Tensor,  # (B, T, Q * S_q) raw occupancy in [0, 1]
        *,
        zero_echo_channels: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Modulate lattice occupancy scores by un-normalized ``max(0, q_echo · s_echo)^2``."""
        bsz, seq_len, n_q, _ = multi_q.shape
        n_slots = int(slots_lat.shape[-2])
        if n_slots == 0 or n_slots % n_q != 0:
            return slots_lat, scores_lat
        s_per_q = n_slots // n_q
        q_echo = self.encode_echo(multi_q)  # (B, T, Q, E)
        s_echo = slots_lat[..., -self.echo_dim :].float().view(bsz, seq_len, n_q, s_per_q, self.echo_dim)
        # Clamp any summed multi-level slot's echo norm to <= 1.0 so rich_sum (sum of L levels)
        # CANNOT inflate echo_dot by Lx over clean single-level d=7/d=8 cells, while preserving exact
        # 1/sqrt(M) collision shrinkage for every cell with ||s_echo|| <= 1.0!
        # Use presence-saturated tanh(4 * scores_lat) (exact 0 -> 0 on empty cells!) so clean single-fact
        # deep d=7/d=8 cells (mass ~ 0.6, score ~ 0.37) are NOT drowned out by collided d=2 cells (mass ~ 700,
        # score ~ 1.0), while echo_floor zeroes out collided/unrelated dust cleanly!
        s_echo_clamped = s_echo / s_echo.norm(dim=-1, keepdim=True).clamp_min(1.0)
        echo_dot = (q_echo.unsqueeze(-2) * s_echo_clamped).sum(dim=-1)  # (B, T, Q, S_q)
        floor = float(self.echo_floor)
        if floor > 0.0:
            echo_cal = ((echo_dot - floor) / max(1.0 - floor, 1e-4)).clamp(0.0, 1.0)
        else:
            echo_cal = echo_dot.clamp(0.0, 1.0)
        presence = torch.tanh(4.0 * scores_lat.float().clamp_min(0.0))
        cal_scores = presence * echo_cal.reshape(bsz, seq_len, n_slots).pow(2)
        if zero_echo_channels:
            pad_z = torch.zeros_like(slots_lat[..., -self.echo_dim :])
            slots_out = torch.cat((slots_lat[..., : -self.echo_dim], pad_z), dim=-1)
        else:
            slots_out = slots_lat
        return slots_out, cal_scores

    def mask_delta_grads(self, d_vals: Sequence[torch.Tensor]) -> None:
        """Freeze echo channels during FP32SparseDeltaMetaKB updates so consolidation never cheats."""
        for dv in d_vals:
            if dv.grad is not None and dv.shape[-1] >= self.echo_dim:
                dv.grad[..., -self.echo_dim :].zero_()


class ContinuousCopyGate(nn.Module):
    """Probability-mixing continuous value-to-vocab copy gate for Speed-1 graded lattice vectors.

    Stores **zero discrete token IDs**: pools the sharpest active Speed-1 lattice slot vector
    ``v_copy`` (optionally excluding coarse ``rich_sum`` slots via ``slot_mask``), projects
    ``tok_recon_probe(v_copy)`` against ``lm_head.weight`` into a full-vocabulary distribution
    ``P_copy``, and mixes ``(1 - lam) * P_lm + lam * P_copy`` gated on 4 scale-invariant signals
    ``[peak_score, p_copy_max, lm_ent, top1_agree]``.

    Unlike weak additive logit shifts (which cannot overcome a -12 logit deficit on rare opaque
    codes across 100K vocab), probability mixing copies ANY unseen token cleanly when Speed-1
    retrieves a clean deep ``d=7/d=8`` cell while preserving **exact ``0.00e+00`` blank-KB parity**.
    """

    def __init__(
        self,
        *,
        init_slot_temp: float = 18.0,
        init_vocab_temp: float = 18.0,
        max_lambda: float = 0.92,
    ) -> None:
        super().__init__()
        self.max_lambda = float(max_lambda)
        self.slot_temp = nn.Parameter(torch.tensor(float(init_slot_temp), dtype=torch.float32))
        self.slot_sink = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        init_raw_vt = math.log(math.expm1(max(float(init_vocab_temp) - 4.0, 1.0)))
        self.raw_vocab_temp = nn.Parameter(torch.tensor(init_raw_vt, dtype=torch.float32))
        # Features: [peak_score, p_copy_max, lm_ent, top1_agree] + bias
        self.feat_w = nn.Parameter(torch.tensor([3.0, 6.0, 1.5, -0.5], dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor(-4.5, dtype=torch.float32))
        self._last_mean_lam: float = 0.0

    @property
    def vocab_temp(self) -> torch.Tensor:
        return F.softplus(self.raw_vocab_temp.float()) + 4.0

    def project_copy_logits(
        self,
        slots: torch.Tensor,  # (B, T, S, V_dim)
        scores: torch.Tensor,  # (B, T, S)
        tok_recon_probe: nn.Linear,
        lm_head_weight: torch.Tensor,  # (V, H)
        *,
        slot_mask: torch.Tensor | None = None,  # optional (S,) bool mask (False excludes rich_sum / coarse)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(copy_logits [B, T, V], peak_score [B, T], active [B, T])``."""
        sc = scores.float()
        if slot_mask is not None:
            m_s = slot_mask.to(device=sc.device, dtype=torch.bool)
            if m_s.ndim == 1:
                m_s = m_s.view(1, 1, -1)
            sc = sc.masked_fill(~m_s, 0.0)
        active_slot = sc > 0.0
        any_active = active_slot.any(dim=-1)  # (B, T)
        peak_score = sc.amax(dim=-1).clamp(0.0, 1.0)
        temp_s = self.slot_temp.float().clamp(2.0, 40.0)
        sink = self.slot_sink.float().clamp(-4.0, 8.0).reshape(1)
        w_logits = (temp_s * sc).masked_fill(~active_slot, -1e9)
        sink_col = sink.expand(*sc.shape[:-1], 1)
        w_slot = F.softmax(torch.cat((w_logits, sink_col), dim=-1), dim=-1)[..., :-1]
        w_slot = torch.where(any_active.unsqueeze(-1), w_slot, torch.zeros_like(w_slot))
        v_copy = torch.einsum("bts,btsd->btd", w_slot.to(slots.dtype), slots)
        e_copy = tok_recon_probe(v_copy.to(tok_recon_probe.weight.dtype)).float()
        e_unit = F.normalize(e_copy, dim=-1, eps=1e-6)
        mm_dt = torch.bfloat16 if (slots.device.type == "cuda" and torch.is_autocast_enabled()) else torch.float32
        w_vocab_u = F.normalize(lm_head_weight.detach().float(), dim=-1, eps=1e-6).to(mm_dt)
        copy_logits = torch.matmul(e_unit.to(mm_dt), w_vocab_u.T).float() * self.vocab_temp
        return copy_logits, peak_score, any_active

    def forward(
        self,
        base_logits: torch.Tensor,  # (B, T, V)
        slots: torch.Tensor,  # (B, T, S, V_dim)
        scores: torch.Tensor,  # (B, T, S)
        tok_recon_probe: nn.Linear,
        lm_head_weight: torch.Tensor,  # (V, H)
        *,
        slot_mask: torch.Tensor | None = None,
        return_copy_logits: bool = False,
    ) -> Any:
        if slots.shape[-2] == 0:
            self._last_mean_lam = 0.0
            return (base_logits, None) if return_copy_logits else base_logits
        copy_logits, peak_score, active = self.project_copy_logits(
            slots, scores, tok_recon_probe, lm_head_weight, slot_mask=slot_mask
        )
        if not bool(active.any().item()):
            self._last_mean_lam = 0.0
            return (base_logits, copy_logits) if return_copy_logits else base_logits

        vocab = int(base_logits.shape[-1])
        log_p_lm = F.log_softmax(base_logits.float(), dim=-1)
        p_lm = log_p_lm.exp()
        lm_ent = (-(p_lm.detach() * log_p_lm.detach()).sum(dim=-1) / max(math.log(vocab), 1.0)).clamp(0.0, 1.0)
        p_copy = F.softmax(copy_logits, dim=-1)
        p_copy_max, top1_copy = p_copy.detach().max(dim=-1)
        top1_agree = p_lm.detach().gather(-1, top1_copy.unsqueeze(-1)).squeeze(-1)

        feats = torch.stack((peak_score, p_copy_max, lm_ent, top1_agree), dim=-1)
        gate_logit = (feats * self.feat_w.float()).sum(dim=-1) + self.bias.float()
        lam = self.max_lambda * torch.sigmoid(gate_logit)
        lam = torch.where(active, lam, torch.zeros_like(lam))
        self._last_mean_lam = float(lam.detach().mean().item())

        lam_u = lam.unsqueeze(-1)
        p_mix = ((1.0 - lam_u) * p_lm + lam_u * p_copy).clamp(min=1e-12)
        out = torch.where(active.unsqueeze(-1), torch.log(p_mix).to(base_logits.dtype), base_logits)
        return (out, copy_logits) if return_copy_logits else out


class MultiHopBridgeRefiner(nn.Module):
    """Weight-shared iterative multi-hop bridge extractor & query refiner inside canonical UnifiedKeySpace.

    Runs ``R`` associative hops right at the model's canonical ``query_layer`` (zero frozen-upper-layer
    representation drift, exact O(1) per-token AR parity!). At each hop ``r``:
      1. Cross-attends from the question hidden state ``h_q`` + prior anchor query ``q_prev[:, :, 0]``
         over all ``K`` retrieved ``(k_ret, v_ret)`` slots weighted by ``scores_ret`` to extract the
         bridge entity representation ``b_ctx`` (exact ``0 -> 0`` on empty retrieval).
      2. Outputs a residual next-hop query ``q_next = normalize(q_prev + delta_q)`` (zero-init
         output projection -> exact step-0 identity!) AND a learned per-position ``pivot_prob``
         governing whether ``doc_evidence`` stays anchored on Hop 0 (single-hop) or pivots cleanly
         to Hop ``r``'s new document centroid (2/3/4-hop chains).
    """

    def __init__(
        self,
        hidden_dim: int,
        key_dim: int,
        value_dim: int,
        *,
        num_queries: int = 4,
        bridge_dim: int = 256,
        num_heads: int = 4,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.key_dim = int(key_dim)
        self.value_dim = int(value_dim)
        self.num_queries = max(1, int(num_queries))
        self.bridge_dim = int(bridge_dim)
        self.num_heads = max(1, int(num_heads))
        while self.bridge_dim % self.num_heads != 0 and self.num_heads > 1:
            self.num_heads -= 1
        self.head_dim = self.bridge_dim // self.num_heads

        self.q_proj = nn.Linear(self.hidden_dim + self.key_dim, self.bridge_dim, bias=False)
        self.k_proj = nn.Linear(self.key_dim + self.value_dim, self.bridge_dim, bias=False)
        self.v_proj = nn.Linear(self.key_dim + self.value_dim, self.bridge_dim, bias=False)
        self.score_scale = nn.Parameter(torch.tensor(6.0, dtype=torch.float32))
        self.ffn_fc1 = nn.Linear(self.hidden_dim + self.bridge_dim, self.bridge_dim * 2, bias=False)
        self.ffn_fc2 = nn.Linear(self.bridge_dim * 2, self.num_queries * self.key_dim, bias=False)
        self.pivot_head = nn.Linear(self.hidden_dim + self.bridge_dim, 1, bias=True)

        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 27183)
        with torch.no_grad():
            nn.init.normal_(self.q_proj.weight, std=1.0 / math.sqrt(self.hidden_dim + self.key_dim), generator=gen)
            nn.init.normal_(self.k_proj.weight, std=1.0 / math.sqrt(self.key_dim + self.value_dim), generator=gen)
            nn.init.normal_(self.v_proj.weight, std=1.0 / math.sqrt(self.key_dim + self.value_dim), generator=gen)
            nn.init.normal_(self.ffn_fc1.weight, std=1.0 / math.sqrt(self.hidden_dim + self.bridge_dim), generator=gen)
            # Zero-init output projection preserves exact step-0 identity (q_next == q_prev)!
            nn.init.zeros_(self.ffn_fc2.weight)
            nn.init.zeros_(self.pivot_head.weight)
            self.pivot_head.bias.fill_(-2.0)  # Conservative step-0 pivot (~0.12) preserves CausalDocMomentum!

    def forward(
        self,
        h_q: torch.Tensor,  # (B, T, H)
        q_prev: torch.Tensor,  # (B, T, Q, D_k)
        k_ret: torch.Tensor,  # (B, T, K, D_k)
        v_ret: torch.Tensor,  # (B, T, K, D_v)
        scores_ret: torch.Tensor,  # (B, T, K)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, n_q, d_k = q_prev.shape
        k_slots = int(scores_ret.shape[-1])
        if k_slots == 0:
            return q_prev, torch.zeros((bsz, seq_len, 1), device=h_q.device, dtype=torch.float32)

        w_dt = self.q_proj.weight.dtype
        hq_n = _rms_norm(h_q).to(w_dt)
        qp0_n = _rms_norm(q_prev[:, :, 0, :]).to(w_dt)
        q_vec = self.q_proj(torch.cat((hq_n, qp0_n), dim=-1)).float()  # (B, T, B_d)
        kv_in = torch.cat((_rms_norm(k_ret).to(w_dt), _rms_norm(v_ret).to(w_dt)), dim=-1)  # (B, T, K, D_k + D_v)
        k_vec = self.k_proj(kv_in).float()  # (B, T, K, B_d)
        v_vec = self.v_proj(kv_in).float()  # (B, T, K, B_d)

        qh = q_vec.view(bsz, seq_len, self.num_heads, self.head_dim)
        kh = k_vec.view(bsz, seq_len, k_slots, self.num_heads, self.head_dim)
        vh = v_vec.view(bsz, seq_len, k_slots, self.num_heads, self.head_dim)
        logits = torch.einsum("bthd,btkhd->bthk", qh, kh) * (self.head_dim ** -0.5)
        sc = scores_ret.float()
        logits = logits + self.score_scale.float() * sc.unsqueeze(-2)
        active = sc > 0.0
        any_active = active.any(dim=-1, keepdim=True)  # (B, T, 1)
        attn_w = F.softmax(logits.masked_fill(~active.unsqueeze(-2), -1e9), dim=-1)
        attn_w = torch.where(any_active.unsqueeze(-2), attn_w, torch.zeros_like(attn_w))
        b_ctx = torch.einsum("bthk,btkhd->bthd", attn_w, vh).reshape(bsz, seq_len, self.bridge_dim)
        b_ctx = b_ctx * sc.amax(dim=-1, keepdim=True).clamp(0.0, 1.0)  # exact 0 -> 0 on blank!

        fuse = torch.cat((hq_n, _rms_norm(b_ctx).to(w_dt)), dim=-1)
        hid = F.silu(self.ffn_fc1(fuse))
        dq = self.ffn_fc2(hid).float().view(bsz, seq_len, n_q, d_k)
        q_next = F.normalize(q_prev.float() + dq, dim=-1, eps=1e-6).to(q_prev.dtype)
        pivot_prob = torch.sigmoid(self.pivot_head(fuse).float()) * any_active.float()
        return q_next, pivot_prob


class NegativeKeyQueue:
    """MoCo-style FIFO rolling hard-negative key queue for InfoNCE & HybridCopyGate calibration.

    Exposes both ``retrieval_infonce_loss`` and ``HybridCopyGate`` to thousands of real-corpus
    distractor keys from recent steps at virtually zero compute cost (~8 MB VRAM for 16,384 keys).
    """

    def __init__(self, *, max_entries: int = 16_384, doc_id_base: int = 1_000_000) -> None:
        self.max_entries = max(0, int(max_entries))
        self._next_doc_id = int(doc_id_base)
        self.keys_u: torch.Tensor | None = None
        self.target_ids: torch.Tensor | None = None
        self.doc_ids: torch.Tensor | None = None

    def __len__(self) -> int:
        return 0 if self.keys_u is None else int(self.keys_u.shape[0])

    def clear(self) -> None:
        self.keys_u = None
        self.target_ids = None
        self.doc_ids = None

    @torch.no_grad()
    def enqueue(
        self,
        keys: torch.Tensor,
        target_ids: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
    ) -> None:
        if self.max_entries <= 0 or keys.shape[0] == 0:
            return
        ku = F.normalize(keys.detach().float(), dim=-1, eps=1e-6).to(torch.bfloat16 if keys.is_cuda else torch.float32)
        tids = target_ids.detach().to(device=keys.device, dtype=torch.long)
        if doc_ids is not None:
            raw_d = doc_ids.detach().to(device=keys.device, dtype=torch.long)
            uniq_d, inv_d = torch.unique(raw_d, sorted=True, return_inverse=True)
            dids = inv_d + self._next_doc_id
            self._next_doc_id += int(uniq_d.shape[0])
        else:
            dids = torch.full((keys.shape[0],), self._next_doc_id, device=keys.device, dtype=torch.long)
            self._next_doc_id += 1
        if self.keys_u is None or self.target_ids is None or self.doc_ids is None:
            self.keys_u = ku[-self.max_entries :].contiguous()
            self.target_ids = tids[-self.max_entries :].contiguous()
            self.doc_ids = dids[-self.max_entries :].contiguous()
        else:
            self.keys_u = torch.cat((self.keys_u, ku.to(self.keys_u.device, self.keys_u.dtype)), dim=0)[-self.max_entries :].contiguous()
            self.target_ids = torch.cat((self.target_ids, tids.to(self.target_ids.device)), dim=0)[-self.max_entries :].contiguous()
            self.doc_ids = torch.cat((self.doc_ids, dids.to(self.doc_ids.device)), dim=0)[-self.max_entries :].contiguous()

    @torch.no_grad()
    def get(self, device: torch.device, *, max_keys: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if self.keys_u is None or self.target_ids is None or self.doc_ids is None or self.keys_u.shape[0] == 0:
            return None
        n = int(self.keys_u.shape[0])
        if max_keys > 0 and n > max_keys:
            return (
                self.keys_u[-max_keys:].to(device),
                self.target_ids[-max_keys:].to(device),
                self.doc_ids[-max_keys:].to(device),
            )
        return self.keys_u.to(device), self.target_ids.to(device), self.doc_ids.to(device)


class GatedDeltaNetBlock(nn.Module):
    """Causal short-Conv1d + Gated DeltaNet linear-attention block with exact O(1) AR state parity.

    Implements the error-correcting Gated Delta Rule (Yang et al.):
        ``S_t = alpha_t * S_{t-1} + beta_t * k_t (v_t - S_{t-1}^T k_t)^T``
        ``o_t = S_t^T q_t``
    preceded by a causal depthwise ``Conv1d(kernel_size)`` over ``(q, k, v)`` so multi-token
    entities/phrases bind locally before linear-time associative state tracking. Zero-initialized
    ``out_proj`` guarantees exact ``0``-delta identity at step 0.
    """

    def __init__(
        self,
        dim: int,
        *,
        num_heads: int | None = None,
        kernel_size: int = 4,
        alpha_bias_init: float = 2.0,
        out_init_std: float = 0.0,
        chunk_size: int = 32,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        if num_heads is None:
            h_cand = 8
            while h_cand > 1 and (self.dim % h_cand != 0):
                h_cand -= 1
            self.num_heads = h_cand
        else:
            if self.dim % int(num_heads) != 0:
                raise ValueError(f"dim={self.dim} must be divisible by num_heads={num_heads}")
            self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.kernel_size = max(1, int(kernel_size))
        self.chunk_size = max(1, int(chunk_size))

        self.qkv_proj = nn.Linear(self.dim, 3 * self.dim, bias=False)
        self.dw_conv = nn.Conv1d(
            3 * self.dim,
            3 * self.dim,
            kernel_size=self.kernel_size,
            groups=3 * self.dim,
            bias=True,
        )
        self.ab_proj = nn.Linear(self.dim, 2 * self.num_heads, bias=True)
        self.g_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.out_proj = nn.Linear(self.dim, self.dim, bias=False)

        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7919)
        with torch.no_grad():
            std = 1.0 / math.sqrt(self.dim)
            nn.init.normal_(self.qkv_proj.weight, std=std, generator=gen)
            nn.init.normal_(self.g_proj.weight, std=std, generator=gen)
            nn.init.normal_(self.ab_proj.weight, std=0.05 * std, generator=gen)
            # Bias alpha high (~sigmoid(2.0)=0.88) for persistent context, beta moderate (~0.27)
            self.ab_proj.bias[: self.num_heads].fill_(float(alpha_bias_init))
            self.ab_proj.bias[self.num_heads :].fill_(-1.0)
            if float(out_init_std) > 0.0:
                nn.init.normal_(self.out_proj.weight, std=float(out_init_std), generator=gen)
            else:
                nn.init.zeros_(self.out_proj.weight)

    def _run_delta_chunked(
        self,
        q: torch.Tensor,  # (B, T, H, d) fp32
        k: torch.Tensor,  # (B, T, H, d) fp32
        v: torch.Tensor,  # (B, T, H, d) fp32
        alpha: torch.Tensor,  # (B, T, H) fp32 in (0, 1)
        beta: torch.Tensor,  # (B, T, H) fp32 in (0, 1)
        s_mat: torch.Tensor,  # (B, H, d, d) fp32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact chunk-parallel WY Gated DeltaNet (identical to sequential delta rule to <1e-5)."""
        bsz, seq_len, n_h, d_h = q.shape
        if seq_len <= 4:
            outs_s: list[torch.Tensor] = []
            for t in range(seq_len):
                k_t, v_t, q_t = k[:, t], v[:, t], q[:, t]
                s_mat = alpha[:, t].unsqueeze(-1).unsqueeze(-1) * s_mat
                v_pred = torch.einsum("bhkd,bhk->bhd", s_mat, k_t)
                delta = beta[:, t].unsqueeze(-1) * (v_t - v_pred)
                s_mat = s_mat + torch.einsum("bhk,bhd->bhkd", k_t, delta)
                outs_s.append(torch.einsum("bhkd,bhk->bhd", s_mat, q_t))
            return torch.stack(outs_s, dim=1), s_mat

        # Transpose to (B, H, T, d) for contiguous batched chunk matmuls
        qh = q.transpose(1, 2)
        kh = k.transpose(1, 2)
        vh = v.transpose(1, 2)
        log_a = torch.log(alpha.clamp(min=1e-6)).transpose(1, 2)  # (B, H, T)
        bh = beta.transpose(1, 2)  # (B, H, T)
        cs = self.chunk_size
        dev = q.device

        chunk_outs: list[torch.Tensor] = []
        for st in range(0, seq_len, cs):
            ed = min(seq_len, st + cs)
            c_len = ed - st
            qc = qh[:, :, st:ed, :]  # (B, H, C, d)
            kc = kh[:, :, st:ed, :]
            vc = vh[:, :, st:ed, :]
            la_c = log_a[:, :, st:ed]  # (B, H, C)
            bc = bh[:, :, st:ed]  # (B, H, C)

            g_cum = torch.cumsum(la_c, dim=-1)  # g_t = sum_{m=0}^t log(alpha_m)
            # In S_t = alpha_t * S_{t-1} + k_t * beta_t * (v_t - (alpha_t * S_{t-1})^T k_t),
            # the decayed state entering step t is exp(g_t) * S_0 + sum_{j<t} exp(g_t - g_j) k_j u_j^T!
            tril_strict = torch.tril(torch.ones((c_len, c_len), device=dev, dtype=torch.bool), diagonal=-1)
            tril_inc = torch.tril(torch.ones((c_len, c_len), device=dev, dtype=torch.bool), diagonal=0)
            diff_mat = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(-60.0, 60.0)
            decay_strict = torch.where(tril_strict, torch.exp(diff_mat), torch.zeros_like(diff_mat))
            kk = torch.matmul(kc, kc.transpose(-1, -2))  # (B, H, C, C)
            eye_c = torch.eye(c_len, device=dev, dtype=torch.float32)
            lhs = eye_c + bc.unsqueeze(-1) * decay_strict * kk

            # RHS_t = beta_t * (v_t - exp(g_t) * (k_t @ S_0))
            init_pred = torch.exp(g_cum).unsqueeze(-1) * torch.matmul(kc, s_mat)  # (B, H, C, d)
            rhs = bc.unsqueeze(-1) * (vc - init_pred)
            u_c = torch.linalg.solve_triangular(lhs, rhs, upper=False, unitriangular=True)  # (B, H, C, d)

            # Outputs o_t = exp(g_t) (q_t @ S_0) + sum_{j<=t} exp(g_t - g_j) (q_t @ k_j) u_j
            decay_inc = torch.where(tril_inc, torch.exp(diff_mat), torch.zeros_like(diff_mat))
            qk = torch.matmul(qc, kc.transpose(-1, -2))
            o_c = torch.exp(g_cum).unsqueeze(-1) * torch.matmul(qc, s_mat) + torch.matmul(decay_inc * qk, u_c)
            chunk_outs.append(o_c.transpose(1, 2))

            # State update S_C = exp(g_{C-1}) * S_0 + sum_j exp(g_{C-1} - g_j) k_j u_j^T
            g_last = g_cum[:, :, -1:]  # (B, H, 1)
            w_end = torch.exp((g_last - g_cum).clamp(-60.0, 60.0)).unsqueeze(-1)  # (B, H, C, 1)
            s_mat = torch.exp(g_last).unsqueeze(-1) * s_mat + torch.matmul((kc * w_end).transpose(-1, -2), u_c)

        return torch.cat(chunk_outs, dim=1), s_mat

    def forward(
        self,
        x: torch.Tensor,  # (B, T, D)
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Run causal Conv1d + exact chunked Gated DeltaNet recurrence; returns ``(y, new_state)``."""
        if x.ndim != 3:
            raise ValueError(f"GatedDeltaNetBlock expects (B, T, D), got {tuple(x.shape)}")
        bsz, seq_len, dim = x.shape
        w_dt = self.qkv_proj.weight.dtype
        xn = _rms_norm(x).to(w_dt)
        qkv_raw = self.qkv_proj(xn)  # (B, T, 3D)

        # Exact causal depthwise Conv1d with optional carry-over conv_state (B, 3D, K-1)
        qkv_t = qkv_raw.transpose(1, 2)  # (B, 3D, T)
        pad_k = self.kernel_size - 1
        if pad_k > 0:
            if state is not None:
                conv_prev = state[0].to(device=qkv_t.device, dtype=qkv_t.dtype)
            else:
                conv_prev = qkv_t.new_zeros((bsz, 3 * dim, pad_k))
            qkv_cat = torch.cat((conv_prev, qkv_t), dim=-1)
            new_conv_state = qkv_cat[:, :, -pad_k:].detach()
            qkv_conv = F.silu(self.dw_conv(qkv_cat)).transpose(1, 2)  # (B, T, 3D)
        else:
            new_conv_state = qkv_t.new_zeros((bsz, 3 * dim, 0))
            qkv_conv = F.silu(self.dw_conv(qkv_t)).transpose(1, 2)

        q_raw, k_raw, v_raw = qkv_conv.chunk(3, dim=-1)
        q = F.normalize(
            q_raw.float().view(bsz, seq_len, self.num_heads, self.head_dim), dim=-1, eps=1e-6
        )
        k = F.normalize(
            k_raw.float().view(bsz, seq_len, self.num_heads, self.head_dim), dim=-1, eps=1e-6
        )
        v = v_raw.float().view(bsz, seq_len, self.num_heads, self.head_dim)

        ab = self.ab_proj(xn).float()
        alpha = torch.sigmoid(ab[..., : self.num_heads])  # (B, T, H)
        beta = torch.sigmoid(ab[..., self.num_heads :])  # (B, T, H)

        if state is not None:
            s_mat = state[1].to(device=x.device, dtype=torch.float32)
        else:
            s_mat = torch.zeros(
                (bsz, self.num_heads, self.head_dim, self.head_dim),
                device=x.device,
                dtype=torch.float32,
            )

        o_seq, s_mat = self._run_delta_chunked(q, k, v, alpha, beta, s_mat)
        o_all = o_seq.reshape(bsz, seq_len, dim)
        o_norm = _rms_norm(o_all).to(w_dt)
        gated = o_norm * F.silu(self.g_proj(xn))
        y = x + self.out_proj(gated).to(x.dtype)
        return y, (new_conv_state, s_mat.detach())


class DeltaNetUnifiedKeySpace(nn.Module):
    """Linear-time O(T) / O(1)-AR-state UnifiedKeySpace using shared Conv1d + Gated DeltaNet.

    Drop-in replacement for quadratic-attention ``UnifiedKeySpace._bind_context``:
      - Short causal ``Conv1d(k=4)`` binds multi-token identifiers/phrases natively.
      - Shared ``GatedDeltaNetBlock`` tracks active entities/topics across arbitrarily long
        documents (resolving write-time coreference) AND multi-turn queries (read-time context)
        with exact ``O(1)`` AR decode state ``(conv_state, S)`` and zero growing KV cache!
      - Preserves exact ``step-0 cos(write_key, read_q0) == 1.000`` via zero-init ``out_proj``
        and zero-init asymmetric ``write_adapter`` / ``read_adapter``.
    """

    def __init__(
        self,
        in_dim: int,
        key_dim: int,
        *,
        num_queries: int = 4,
        num_extra_stages: int = 0,
        kernel_size: int = 4,
        offset_init_std: float = 0.05,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.key_dim = int(key_dim)
        self.num_queries = max(1, int(num_queries))
        self.num_extra_stages = max(0, int(num_extra_stages))

        self.ctx_deltanet = GatedDeltaNetBlock(
            self.in_dim, kernel_size=kernel_size, alpha_bias_init=2.0, seed=seed
        )
        self.write_adapter = nn.Linear(self.in_dim, self.in_dim, bias=False)
        self.read_adapter = nn.Linear(self.in_dim, self.in_dim, bias=False)

        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 4049)
        with torch.no_grad():
            nn.init.zeros_(self.write_adapter.weight)
            nn.init.zeros_(self.read_adapter.weight)

        self.base_proj = nn.Linear(self.in_dim, self.key_dim, bias=False)
        with torch.no_grad():
            w = torch.randn(self.key_dim, self.in_dim, generator=gen) / math.sqrt(self.in_dim)
            if self.in_dim == self.key_dim:
                w = 0.7 * torch.eye(self.key_dim) + 0.3 * w
            self.base_proj.weight.copy_(w)

        if self.num_queries > 1:
            self.query_offsets = nn.Linear(
                self.in_dim, (self.num_queries - 1) * self.key_dim, bias=False
            )
            with torch.no_grad():
                nn.init.normal_(
                    self.query_offsets.weight,
                    std=float(offset_init_std) / math.sqrt(self.in_dim),
                    generator=gen,
                )
        else:
            self.query_offsets = None

        self.stage_adapters = nn.ModuleList()
        for _ in range(self.num_extra_stages):
            ad = nn.Linear(self.in_dim, self.in_dim, bias=False)
            nn.init.zeros_(ad.weight)
            self.stage_adapters.append(ad)

    def _bind(
        self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        if x.ndim != 3:
            return x, state
        return self.ctx_deltanet(x, state=state)

    def encode_write_key(
        self,
        x: torch.Tensor,
        *,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_state: bool = False,
    ) -> Any:
        xb, new_state = self._bind(x, state=state)
        xn = _rms_norm(xb).to(self.base_proj.weight.dtype)
        xn = xn + self.write_adapter(xn)
        keys = F.normalize(self.base_proj(xn).float(), dim=-1, eps=1e-6).to(x.dtype)
        return (keys, new_state) if return_state else keys

    def encode_read_queries(
        self,
        x: torch.Tensor,
        *,
        stage_idx: int = 0,
        slice_start: int = 0,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_state: bool = False,
    ) -> Any:
        xb, new_state = self._bind(x, state=state)
        if slice_start > 0 and xb.ndim == 3 and slice_start < xb.shape[1]:
            xb = xb[:, slice_start:, :]
        xn = _rms_norm(xb).to(self.base_proj.weight.dtype)
        xn = xn + self.read_adapter(xn)
        if stage_idx > 0 and (stage_idx - 1) < len(self.stage_adapters):
            xn = xn + self.stage_adapters[stage_idx - 1](xn)
        base = self.base_proj(xn).float()
        q0 = F.normalize(base, dim=-1, eps=1e-6)
        if self.query_offsets is None:
            out = q0.unsqueeze(-2).to(x.dtype)
        else:
            offs = self.query_offsets(xn).float().reshape(*xb.shape[:-1], self.num_queries - 1, self.key_dim)
            q_rest = F.normalize(base.unsqueeze(-2) + offs, dim=-1, eps=1e-6)
            out = torch.cat((q0.unsqueeze(-2), q_rest), dim=-2).to(x.dtype)
        return (out, new_state) if return_state else out

    def diversity_loss(self, queries: torch.Tensor) -> torch.Tensor:
        if self.num_queries <= 1:
            return queries.new_zeros((), dtype=torch.float32)
        q_flat = F.normalize(queries.float().reshape(-1, self.num_queries, self.key_dim), dim=-1, eps=1e-6)
        gram = torch.bmm(q_flat, q_flat.transpose(1, 2))
        eye = torch.eye(self.num_queries, device=queries.device, dtype=gram.dtype).unsqueeze(0)
        return ((gram * (1.0 - eye)) ** 2).sum(dim=(1, 2)).mean() / (self.num_queries * (self.num_queries - 1))


class WalkTrajectoryDeltaNet(nn.Module):
    """Cross-token Gated DeltaNet memory-DAG cursor tracking traversal history & retrieved values.

    Maintains a persistent associative walk state ``S_walk`` across sequence positions ``t`` fed by
    BOTH the prior query/walk coordinates ``q_prev`` AND the retrieved lattice values ``val_prev``:
      - Zero-initialized residual query delta ``delta_q_t`` preserves exact step-0 argmax alignment.
      - Once trained, lets consecutive tokens glide along semantically correlated DAG neighborhoods
        (multi-token entity/SQL continuation) and pivot cleanly across multi-hop chains using the
        error-correcting delta rule without re-searching from scratch on every token.
    """

    def __init__(
        self,
        key_dim: int,
        value_dim: int,
        *,
        cursor_dim: int = 256,
        meta_dim: int = 1,
        kernel_size: int = 4,
        preserve_anchor_q0: bool = True,
        gate_bias_init: float = -2.0,
        prf_init: float = 0.15,
        next_init: float = 0.15,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.key_dim = int(key_dim)
        self.value_dim = int(value_dim)
        self.cursor_dim = int(cursor_dim)
        self.meta_dim = max(0, int(meta_dim))
        self.preserve_anchor_q0 = bool(preserve_anchor_q0)
        in_total = self.key_dim + self.value_dim + self.meta_dim
        self.in_proj = nn.Linear(in_total, self.cursor_dim, bias=False)
        # Optional key-space feedback projection for Rocchio PRF (k_prf) + same-doc successor key (k_next)
        self.key_fb_proj = nn.Linear(2 * self.key_dim, self.cursor_dim, bias=False)
        # Non-zero out_init_std inside deltanet avoids double-zero-init gradient stall:
        # delta_q_proj alone is zero-init so step-0 is exact identity while DeltaNet gets live grads!
        self.deltanet = GatedDeltaNetBlock(
            self.cursor_dim,
            kernel_size=kernel_size,
            alpha_bias_init=2.0,
            out_init_std=0.1 / math.sqrt(self.cursor_dim),
            seed=seed + 13,
        )
        self.delta_q_proj = nn.Linear(self.cursor_dim, self.key_dim, bias=False)
        self.gate_proj = nn.Linear(self.cursor_dim, 1, bias=True)
        # Correlational warm-start gains natively in key_dim: q1 gets Rocchio PRF, q2..q_{Q-1} get k_next!
        self.prf_alpha = nn.Parameter(torch.tensor(float(prf_init), dtype=torch.float32))
        self.next_alpha = nn.Parameter(torch.tensor(float(next_init), dtype=torch.float32))
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 9001)
        with torch.no_grad():
            nn.init.normal_(self.in_proj.weight, std=1.0 / math.sqrt(in_total), generator=gen)
            nn.init.normal_(self.key_fb_proj.weight, std=0.25 / math.sqrt(2 * self.key_dim), generator=gen)
            nn.init.zeros_(self.delta_q_proj.weight)
            nn.init.zeros_(self.gate_proj.weight)
            self.gate_proj.bias.fill_(float(gate_bias_init))

    def forward(
        self,
        q_cur: torch.Tensor,  # (B, T, Q, D_k) or (B, T, D_k)
        retrieved_val: torch.Tensor,  # (B, T, D_v) sharpened causal Stage-0 retrieved value summary
        *,
        walk_meta: torch.Tensor | None = None,  # optional (B, T, meta_dim) traversal confidence/margin
        k_prf: torch.Tensor | None = None,  # optional (B, T, D_k) Stage-0 Rocchio PRF retrieved key centroid
        k_next: torch.Tensor | None = None,  # optional (B, T, D_k) Stage-0 same-doc successor key centroid
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Refine associative query heads using key-space correlational warm start + Gated DeltaNet history.

        When ``preserve_anchor_q0=True`` and ``Q > 1``:
          - ``q_0`` stays 100% untouched (canonical single-hop ``UnifiedKeySpace`` anchor!),
          - ``q_1`` receives Rocchio PRF warm-start (``prf_alpha * k_prf``) + gated DeltaNet delta,
          - ``q_2..q_{Q-1}`` receive causal same-doc successor-key glide (``next_alpha * k_next``) + gated DeltaNet delta!
        """
        has_q = q_cur.ndim == 4
        q_anchor = q_cur[:, :, 0, :] if has_q else q_cur  # (B, T, D_k)
        w_dt = self.in_proj.weight.dtype
        parts = [_rms_norm(q_anchor).to(w_dt), _rms_norm(retrieved_val).to(w_dt)]
        if self.meta_dim > 0:
            if walk_meta is not None:
                m_t = walk_meta.to(device=q_anchor.device, dtype=w_dt)
                if m_t.ndim == 2:
                    m_t = m_t.unsqueeze(-1)
                if m_t.shape[-1] < self.meta_dim:
                    m_t = F.pad(m_t, (0, self.meta_dim - m_t.shape[-1]))
                elif m_t.shape[-1] > self.meta_dim:
                    m_t = m_t[..., : self.meta_dim]
                parts.append(m_t)
            else:
                parts.append(q_anchor.new_zeros((*q_anchor.shape[:2], self.meta_dim), dtype=w_dt))
        cue = self.in_proj(torch.cat(parts, dim=-1))
        if k_prf is not None or k_next is not None:
            kp = F.normalize(k_prf.float(), dim=-1, eps=1e-6).to(w_dt) if k_prf is not None else q_anchor.new_zeros(q_anchor.shape, dtype=w_dt)
            kn = F.normalize(k_next.float(), dim=-1, eps=1e-6).to(w_dt) if k_next is not None else kp
            cue = cue + self.key_fb_proj(torch.cat((kp, kn), dim=-1))
        h_walk, new_state = self.deltanet(cue, state=state)
        hw_n = _rms_norm(h_walk).to(w_dt)
        gate = torch.sigmoid(self.gate_proj(hw_n).float())  # (B, T, 1)
        dq = gate * self.delta_q_proj(hw_n).float()  # (B, T, D_k), exact 0 at step 0!
        if has_q:
            n_q = int(q_cur.shape[2])
            if self.preserve_anchor_q0 and n_q > 1:
                q0 = q_cur[:, :, :1, :]
                rest_list: list[torch.Tensor] = []
                prf_w = self.prf_alpha.float().clamp(-0.5, 0.5)
                next_w = self.next_alpha.float().clamp(-0.5, 0.5)
                q1_base = q_cur[:, :, 1, :].float() + dq
                if k_prf is not None:
                    q1_base = q1_base + prf_w * F.normalize(k_prf.float(), dim=-1, eps=1e-6)
                rest_list.append(F.normalize(q1_base, dim=-1, eps=1e-6).unsqueeze(2).to(q_cur.dtype))
                if n_q > 2:
                    qr_base = q_cur[:, :, 2:, :].float() + dq.unsqueeze(-2)
                    if k_next is not None:
                        qr_base = qr_base + next_w * F.normalize(k_next.float(), dim=-1, eps=1e-6).unsqueeze(-2)
                    elif k_prf is not None:
                        qr_base = qr_base + prf_w * F.normalize(k_prf.float(), dim=-1, eps=1e-6).unsqueeze(-2)
                    rest_list.append(F.normalize(qr_base, dim=-1, eps=1e-6).to(q_cur.dtype))
                q_out = torch.cat((q0, *rest_list), dim=2)
            else:
                q_out = F.normalize(q_cur.float() + dq.unsqueeze(-2), dim=-1, eps=1e-6).to(q_cur.dtype)
        else:
            q_out = F.normalize(q_cur.float() + dq, dim=-1, eps=1e-6).to(q_cur.dtype)
        return q_out, new_state


class FP32SparseDeltaMetaKB:
    """Persistent FP32 sparse delta overlay on top of a frozen quantized ``DifferentiableLatticeMemory``.

    Solves INT4 meta-learning rounding stall: small per-step gradient updates to INT4 tables get
    quantized back to their old 4-bit bucket every step. This overlay keeps exact FP32 deltas
    ``delta_val_sums[lvl][node_id]`` strictly for touched populated nodes, updates with
    mass-invariant anchored per-node RMSProp, and consolidates into the base table in one shot.
    """

    def __init__(
        self,
        memory: DifferentiableLatticeMemory,
        *,
        lr: float = 0.05,
        beta: float = 0.90,
        anchor_weight: float = 0.02,
        grad_clip: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        self.memory = memory
        self.num_levels = memory.num_levels
        self.value_dim = memory.config.value_dim
        self.lr = float(lr)
        self.beta = float(beta)
        self.anchor_weight = float(anchor_weight)
        self.grad_clip = float(grad_clip)
        self.eps = float(eps)
        self._deltas: list[dict[int, torch.Tensor]] = [{} for _ in range(self.num_levels)]
        self._rms: list[dict[int, float]] = [{} for _ in range(self.num_levels)]
        self._mass: list[dict[int, float]] = [{} for _ in range(self.num_levels)]

    @property
    def touched_node_count(self) -> int:
        return sum(len(d) for d in self._deltas)

    def clear(self) -> None:
        self._deltas = [{} for _ in range(self.num_levels)]
        self._rms = [{} for _ in range(self.num_levels)]
        self._mass = [{} for _ in range(self.num_levels)]

    def _register_touched(
        self, probe_leaves: Sequence[tuple[int, torch.Tensor, torch.Tensor]]
    ) -> list[list[int]]:
        """Ensure every populated node hit by the minibatch has an FP32 delta slot."""
        active_sets: list[set[int]] = [set() for _ in range(self.num_levels)]
        st = self.memory.current_state()
        for lvl, uniq_idx, _ in probe_leaves:
            lv = int(lvl)
            if uniq_idx.numel() == 0:
                continue
            m_tbl = st.masses[lv]
            ids_list = uniq_idx.detach().cpu().tolist()
            if m_tbl is not None:
                m_vals = m_tbl[uniq_idx].detach().float().cpu().tolist()
            else:
                m_vals = [1.0] * len(ids_list)
            d_map = self._deltas[lv]
            m_map = self._mass[lv]
            r_map = self._rms[lv]
            for nid, mv in zip(ids_list, m_vals, strict=True):
                if mv <= 1e-6:
                    continue
                active_sets[lv].add(int(nid))
                if nid not in d_map:
                    d_map[nid] = torch.zeros(self.value_dim, dtype=torch.float32)
                    r_map[nid] = 0.0
                    m_map[nid] = float(mv)
        return [sorted(s) for s in active_sets]

    def build_overlay(
        self,
        device: torch.device,
        *,
        active_ids: list[list[int]] | None = None,
        requires_grad: bool = False,
    ) -> tuple[SparseLatticeOverlay, list[list[int]], list[torch.Tensor]]:
        s_ids: list[torch.Tensor] = []
        d_masses: list[torch.Tensor] = []
        d_vals: list[torch.Tensor] = []
        used_ids: list[list[int]] = []
        for lv in range(self.num_levels):
            ids = active_ids[lv] if active_ids is not None else sorted(self._deltas[lv].keys())
            used_ids.append(ids)
            if not ids:
                s_ids.append(torch.empty(0, dtype=torch.int64, device=device))
                d_masses.append(torch.empty(0, dtype=torch.float32, device=device))
                dv = torch.empty((0, self.value_dim), dtype=torch.float32, device=device)
                d_vals.append(dv)
            else:
                s_ids.append(torch.tensor(ids, dtype=torch.int64, device=device))
                d_masses.append(torch.zeros(len(ids), dtype=torch.float32, device=device))
                dv = torch.stack([self._deltas[lv][nid] for nid in ids], dim=0).to(
                    device=device, dtype=torch.float32
                )
                if requires_grad:
                    dv = dv.detach().requires_grad_(True)
                d_vals.append(dv)
        return SparseLatticeOverlay(sorted_ids=s_ids, delta_masses=d_masses, delta_val_sums=d_vals), used_ids, d_vals

    @torch.no_grad()
    def apply_grads(self, used_ids: list[list[int]], d_vals: list[torch.Tensor]) -> int:
        updated = 0
        for lv in range(self.num_levels):
            ids = used_ids[lv]
            dv = d_vals[lv]
            if not ids or dv.grad is None:
                continue
            g = dv.grad.detach().float()
            if self.grad_clip > 0.0:
                gn = float(g.norm().item())
                if not math.isfinite(gn):
                    continue
                if gn > self.grad_clip:
                    g = g * (self.grad_clip / (gn + 1e-12))
            g_cpu = g.cpu()
            d_map = self._deltas[lv]
            r_map = self._rms[lv]
            m_map = self._mass[lv]
            for i, nid in enumerate(ids):
                gi = g_cpu[i]
                msq = float((gi * gi).mean().item())
                if msq <= 1e-24:
                    continue
                prev_r = r_map[nid]
                new_r = msq if prev_r == 0.0 else (self.beta * prev_r + (1.0 - self.beta) * msq)
                r_map[nid] = new_r
                denom = math.sqrt(new_r) + self.eps
                step = self.lr * max(m_map[nid], 1e-6) * (gi / denom)
                cur = d_map[nid]
                if self.anchor_weight > 0.0:
                    cur = cur * max(0.0, 1.0 - min(0.5, self.lr * self.anchor_weight))
                d_map[nid] = cur - step
                updated += 1
        return updated

    @torch.no_grad()
    def consolidate_into_memory(self) -> int:
        """Fold converged FP32 sparse deltas back into the base lattice table (INT4/BF16/FP32)."""
        helper = SparseNodeRMSUpdater(self.memory, lr=0.0, capture_anchor=False)
        dev = self.memory.level_logits.device
        total = 0
        for lv in range(self.num_levels):
            ids = sorted(self._deltas[lv].keys())
            if not ids:
                continue
            uniq_np = np.asarray(ids, dtype=np.int64)
            old_m, old_v = helper._read_rows_fp32(lv, uniq_np, dev)
            delta_t = torch.stack([self._deltas[lv][nid] for nid in ids], dim=0).to(
                device=dev, dtype=torch.float32
            )
            helper._write_rows_fp32(lv, uniq_np, old_m, old_v + delta_t)
            total += len(ids)
        return total
