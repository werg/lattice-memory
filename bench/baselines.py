"""Head-to-head fair memory baselines + full 4-channel ``NanoLatticeModel`` on one shared NanoChat backbone.

All 4 comparison arms share the **exact same 2026 NanoChat leaderboard backbone** (``NanoTransformer``):
1. ``NoKBModel`` — Dense 2026 NanoChat baseline (zero external memory).
2. ``EngramBaseline`` — DeepSeek Conditional Memory style O(1) multi-head hashed token n-gram
   (bigrams + trigrams) table lookup with context-aware sigmoid gating + causal depthwise conv1d.
3. ``ProductKeyBaseline`` — Meta FAIR Memory Layers at Scale style flat 2-factor product-key
   (``sqrt(C) x sqrt(C)``) top-k lookup with SwiGLU-gated sparse weighted value sum.
4. ``NanoLatticeModel`` — Full ``werg/lattice-memory`` (``DifferentiableLatticeMemory``, ``k=16``
   consecutive DAG, state-conditioned residual ``SharedSimplexRouter``, ``Q=4``
   ``MultiQueryLatticeProjector``, rich ``K = L + P`` depth & curved-walk slots, all 4 KB injection
   channels with note-count sink normalization, plus trainable ``LatticeSourceWriter`` MLP).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from bench.nano_lm import (
    KBInjectionPayload,
    NanoLMConfig,
    NanoTransformer,
    rms_norm,
)
from lattice_memory import (
    DifferentiableLatticeMemory,
    ExactKVBank,
    LatticeConfig,
    LatticeMemoryState,
    MultiQueryLatticeProjector,
    SparseLatticeOverlay,
    UnifiedKeySpace,
)

__all__ = [
    "ModelOutput",
    "BaseBenchModel",
    "NoKBModel",
    "EngramBaseline",
    "ProductKeyBaseline",
    "UnifiedKeySpace",
    "ExactKVBank",
    "LatticeSourceWriter",
    "PerTokenKVWriter",
    "KBKVEditor",
    "KBFFNHyperLoRA",
    "KBControlProjector",
    "KBMemoryTokenReader",
    "ALL_KB_CHANNELS",
    "NanoLatticeModel",
]


ALL_KB_CHANNELS: tuple[str, ...] = (
    "prefix_kv",
    "kv_edits",
    "ffn_hyperlora",
    "control_vectors",
    "memory_token_reader",
)


def _soft_rms_bound(x: torch.Tensor) -> torch.Tensor:
    """Smooth soft-RMS bound: exact ``0 -> 0`` on blanks/misses and RMS <= 1 everywhere."""
    xf = x.float()
    scale = xf.pow(2).mean(dim=-1, keepdim=True).add(1.0).sqrt()
    return (xf / scale).to(x.dtype)


def _autocast_mm_dtype(ref: torch.Tensor, fallback: torch.dtype) -> torch.dtype:
    """Avoid redundant bf16->fp32->bf16 copies of giant ``(B, T, S, value_dim)`` slot tensors."""
    if ref.device.type == "cuda" and torch.is_autocast_enabled():
        return torch.get_autocast_dtype("cuda")
    return fallback


def _slice_slot_prior(prior: torch.Tensor, k_slots: int) -> torch.Tensor:
    max_s = int(prior.shape[-1])
    if k_slots <= max_s:
        return prior[..., :k_slots]
    pad = prior.new_zeros((*prior.shape[:-1], k_slots - max_s))
    return torch.cat((prior, pad), dim=-1)


def _cross_attend_rich_slots(
    q: torch.Tensor,
    k_s: torch.Tensor,
    v_s: torch.Tensor,
    scores: torch.Tensor,
    slot_prior: torch.Tensor,
    score_scale: torch.Tensor,
    sink_logit: torch.Tensor,
) -> torch.Tensor:
    """Differentiable cross-attention over all ``S = Q * (1 + L + P)`` slots with note-count sink normalization.

    Runs the large ``Q @ K^T`` and ``W @ V`` contractions in tensor-core ``bfloat16``/``float16`` when CUDA
    autocast is active while keeping the compact ``(..., S)`` sink-normalized softmax strictly in ``fp32``.
    Preserves exact ``0 -> 0`` blank-memory abstention whenever ``scores <= 0`` everywhere.
    """
    mm_dt = _autocast_mm_dtype(q, torch.float32) if q.shape[-1] >= 16 else torch.float32
    q_mm = q.to(mm_dt)
    k_mm = k_s.to(mm_dt)
    v_mm = v_s.to(mm_dt)
    scores_f = scores.float()
    inv_sqrt_d = float(q.shape[-1]) ** -0.5

    if q.ndim == k_s.ndim:
        # Multi-query mode: q is (..., M, D), k_s/v_s are (..., S, D)
        logits = torch.matmul(q_mm, k_mm.transpose(-1, -2)).float() * inv_sqrt_d
        logits = logits + slot_prior.float() + score_scale.float() * scores_f.unsqueeze(-2)
        active = scores_f.unsqueeze(-2) > 0.0
        any_active = active.any(dim=-1, keepdim=True)
        n_active = active.float().sum(dim=-1, keepdim=True)
        masked_logits = logits.masked_fill(~active, -1e9)
        sink_bias = sink_logit.float().clamp(-4.0, 6.0).reshape(1)
        sink_col = (sink_bias - 0.25 * torch.log1p(n_active)).expand(*masked_logits.shape[:-1], 1)
        attn_w = F.softmax(torch.cat([masked_logits, sink_col], dim=-1), dim=-1)[..., :-1]
        keep_mass = attn_w.sum(dim=-1, keepdim=True)
        slot_conf = scores_f.clamp(0.0, 1.0).unsqueeze(-2)
        weighted = torch.where(any_active, attn_w * slot_conf, torch.zeros_like(attn_w))
        denom = weighted.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        peak_conf = slot_conf.amax(dim=-1, keepdim=True)
        eff_w = torch.where(any_active, (weighted / denom) * keep_mass * peak_conf, torch.zeros_like(weighted))
        return _soft_rms_bound(torch.matmul(eff_w.to(mm_dt), v_mm))

    # Single-query mode: q is (..., D), k_s/v_s are (..., S, D)
    logits = torch.matmul(q_mm.unsqueeze(-2), k_mm.transpose(-1, -2)).squeeze(-2).float() * inv_sqrt_d
    logits = logits + slot_prior.float() + score_scale.float() * scores_f
    active = scores_f > 0.0
    any_active = active.any(dim=-1, keepdim=True)
    n_active = active.float().sum(dim=-1, keepdim=True)
    masked_logits = logits.masked_fill(~active, -1e9)
    sink_bias = sink_logit.float().clamp(-4.0, 6.0).reshape(1)
    sink_col = (sink_bias - 0.25 * torch.log1p(n_active)).expand(*masked_logits.shape[:-1], 1)
    attn_w = F.softmax(torch.cat([masked_logits, sink_col], dim=-1), dim=-1)[..., :-1]
    keep_mass = attn_w.sum(dim=-1, keepdim=True)
    slot_conf = scores_f.clamp(0.0, 1.0)
    weighted = torch.where(any_active, attn_w * slot_conf, torch.zeros_like(attn_w))
    denom = weighted.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    peak_conf = slot_conf.amax(dim=-1, keepdim=True)
    eff_w = torch.where(any_active, (weighted / denom) * keep_mass * peak_conf, torch.zeros_like(weighted))
    return _soft_rms_bound(torch.matmul(eff_w.unsqueeze(-2).to(mm_dt), v_mm).squeeze(-2))


@dataclass
class ModelOutput:
    """Unified forward output for all 4 benchmark models."""

    logits: torch.Tensor  # (B, T, V)
    loss: torch.Tensor | None = None
    aux_loss: torch.Tensor = field(default_factory=lambda: torch.tensor(0.0))
    confidence: torch.Tensor | None = None
    extras: dict[str, Any] = field(default_factory=dict)


class BaseBenchModel(nn.Module):
    """Common interface for all 4 head-to-head benchmark models."""

    model_name: str = "Base"

    def __init__(self, lm_config: NanoLMConfig) -> None:
        super().__init__()
        self.lm_config = lm_config
        self.backbone = NanoTransformer(lm_config)
        # Shared masked-slot embedding for unified parallel bidirectional chunk drafting & refinement
        self.chunk_mask_embed = nn.Parameter(torch.zeros(1, 1, lm_config.n_embd))
        nn.init.normal_(self.chunk_mask_embed, std=0.02)

    def _build_prefix_bidir_embeds(
        self,
        prompt_ids: torch.Tensor,
        draft_ids: torch.Tensor,
        draft_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build ``(full_ids, inputs_embeds)`` for hybrid causal-prefix + bidir simultaneous draft."""
        p_emb = self.backbone.wte(prompt_ids)
        d_emb = self.backbone.wte(draft_ids)
        m_emb = self.chunk_mask_embed.to(device=d_emb.device, dtype=d_emb.dtype).expand_as(d_emb)
        d_emb_m = torch.where(draft_mask.unsqueeze(-1), m_emb, d_emb)
        # Zero out token IDs at masked slots so alternating value_embeds cannot leak gold tokens!
        d_ids_safe = draft_ids.masked_fill(draft_mask, 0)
        full_ids = torch.cat((prompt_ids, d_ids_safe), dim=1)
        full_emb = torch.cat((p_emb, d_emb_m), dim=1)
        return full_ids, full_emb

    def forward_prefix_bidir(
        self,
        input_ids: torch.Tensor,
        prefix_len: int,
        *,
        inputs_embeds: torch.Tensor | None = None,
        kb_dropout: float = 0.0,
        blank_kb: bool = False,
        sparse_overlay: SparseLatticeOverlay | None = None,
        direct_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        exact_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        disabled_channels: Sequence[str] | None = None,
    ) -> ModelOutput:
        logits = self.backbone(
            input_ids,
            inputs_embeds=inputs_embeds,
            attn_mode="prefix_bidir",
            prefix_len=int(prefix_len),
        )
        return ModelOutput(logits=logits, loss=None, aux_loss=logits.new_zeros(()))

    def chunk_draft_loss(
        self,
        prompt_ids: torch.Tensor,
        target_ids: torch.Tensor,
        *,
        mask_prob_range: tuple[float, float] = (0.30, 1.0),
        ignore_index: int = -100,
        kb_dropout: float = 0.0,
        blank_kb: bool = False,
        sparse_overlay: SparseLatticeOverlay | None = None,
        direct_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        exact_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> ModelOutput:
        """Train simultaneous parallel chunk drafting + iterative refinement in ONE shared backbone pass."""
        bsz, d_len = target_ids.shape
        dev = target_ids.device
        p_len = int(prompt_ids.shape[1])
        valid = target_ids != ignore_index
        lo, hi = float(mask_prob_range[0]), float(mask_prob_range[1])
        probs = torch.empty((bsz, 1), device=dev).uniform_(lo, hi)
        rand_m = (torch.rand((bsz, d_len), device=dev) < probs) & valid
        # Guarantee at least 1 masked token per row that has valid target tokens (prevents NaN CE!)
        need_one = valid.any(dim=-1) & (~rand_m.any(dim=-1))
        if bool(need_one.any().item()):
            first_v = valid.float().argmax(dim=-1)
            for b in torch.nonzero(need_one, as_tuple=False).squeeze(-1).tolist():
                rand_m[b, int(first_v[b].item())] = True
        safe_tgt = target_ids.masked_fill(~valid, 0)
        full_ids, full_emb = self._build_prefix_bidir_embeds(prompt_ids, safe_tgt, rand_m)
        out = self.forward_prefix_bidir(
            full_ids,
            p_len,
            inputs_embeds=full_emb,
            kb_dropout=kb_dropout,
            blank_kb=blank_kb,
            sparse_overlay=sparse_overlay,
            direct_kv=direct_kv,
            exact_kv=exact_kv,
        )
        d_logits = out.logits[:, p_len:, :]
        ce_tgt = target_ids.masked_fill(~rand_m, -100)
        loss = (
            F.cross_entropy(d_logits.reshape(-1, d_logits.shape[-1]), ce_tgt.reshape(-1), ignore_index=-100)
            if bool(rand_m.any().item())
            else d_logits.new_zeros(())
        )
        return ModelOutput(logits=d_logits, loss=loss, aux_loss=out.aux_loss, confidence=out.confidence, extras=out.extras)

    @torch.no_grad()
    def chunk_draft_generate(
        self,
        prompt_ids: torch.Tensor,
        draft_len: int,
        *,
        refine_steps: int = 1,
        eos_id: int | None = None,
        blank_kb: bool = False,
        disabled_channels: Sequence[str] | None = None,
    ) -> torch.Tensor:
        """Simultaneous parallel chunk draft generation with optional confidence-scheduled refinement.

        - ``refine_steps=1``: generates ALL ``draft_len`` tokens simultaneously in **1 forward pass**!
        - ``refine_steps=R > 1``: iteratively locks in top-confidence tokens and refines the rest
          bidirectionally so identifiers, SQL clauses, and tool args mutually condition each other!
        """
        bsz = prompt_ids.shape[0]
        d_len = max(1, int(draft_len))
        p_len = int(prompt_ids.shape[1])
        dev = prompt_ids.device
        steps = max(1, min(d_len, int(refine_steps)))
        draft = torch.zeros((bsz, d_len), dtype=torch.long, device=dev)
        masked = torch.ones((bsz, d_len), dtype=torch.bool, device=dev)
        for r in range(steps):
            full_ids, full_emb = self._build_prefix_bidir_embeds(prompt_ids, draft, masked)
            out = self.forward_prefix_bidir(
                full_ids,
                p_len,
                inputs_embeds=full_emb,
                blank_kb=blank_kb,
                disabled_channels=disabled_channels,
            )
            d_logits = out.logits[:, p_len:, :].float()
            probs = F.softmax(d_logits, dim=-1)
            conf, pred = probs.max(dim=-1)
            draft = torch.where(masked, pred, draft)
            if r == steps - 1:
                masked.zero_()
                break
            # Confidence-scheduled unmasking: lock in ceil(remaining / steps_left) highest-conf slots
            rem_left = steps - r
            for b in range(bsz):
                m_idx = torch.nonzero(masked[b], as_tuple=False).squeeze(-1)
                if m_idx.numel() == 0:
                    continue
                n_lock = max(1, (int(m_idx.numel()) + rem_left - 1) // rem_left)
                sub_c = conf[b, m_idx]
                top_local = torch.topk(sub_c, k=min(n_lock, int(m_idx.numel()))).indices
                masked[b, m_idx[top_local]] = False
        if eos_id is not None:
            for b in range(bsz):
                eos_pos = torch.nonzero(draft[b] == int(eos_id), as_tuple=False)
                if eos_pos.numel() > 0:
                    first_e = int(eos_pos[0, 0].item())
                    if first_e + 1 < d_len:
                        draft[b, first_e + 1 :] = int(eos_id)
        return draft

    def active_param_count(self) -> int:
        """Parameters actively executed per forward pass (excludes sparse external memory tables)."""
        return sum(p.numel() for p in self.backbone.parameters())

    def stored_memory_param_count(self) -> int:
        """Total parameters stored in external / sparse memory tables."""
        return 0

    def compute_loss(self, logits: torch.Tensor, targets: torch.Tensor | None) -> torch.Tensor | None:
        if targets is None:
            return None
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        kb_dropout: float = 0.0,
        blank_kb: bool = False,
        swap_kb: bool = False,
        kb_state: LatticeMemoryState | None = None,
        sparse_leaves: list[tuple[int, torch.Tensor, torch.Tensor]] | None = None,
        sparse_overlay: SparseLatticeOverlay | None = None,
        disabled_channels: Sequence[str] | None = None,
    ) -> ModelOutput:
        raise NotImplementedError


class NoKBModel(BaseBenchModel):
    """Arm 1: Pure 2026 NanoChat leaderboard dense Transformer baseline."""

    model_name: str = "NoKB (NanoChat)"

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        kb_dropout: float = 0.0,
        blank_kb: bool = False,
        swap_kb: bool = False,
        kb_state: LatticeMemoryState | None = None,
        sparse_leaves: list[tuple[int, torch.Tensor, torch.Tensor]] | None = None,
        sparse_overlay: SparseLatticeOverlay | None = None,
        disabled_channels: Sequence[str] | None = None,
    ) -> ModelOutput:
        logits = self.backbone(input_ids)
        loss = self.compute_loss(logits, targets)
        return ModelOutput(logits=logits, loss=loss, aux_loss=logits.new_zeros(()))


class EngramBaseline(BaseBenchModel):
    """Arm 2: DeepSeek Conditional Memory (Engram) — O(1) multi-head hashed n-gram lookup + context gating."""

    model_name: str = "Engram (N-gram)"

    def __init__(
        self,
        lm_config: NanoLMConfig,
        *,
        table_size: int = 8192,
        num_heads: int = 4,
        ngram_dim: int = 64,
    ) -> None:
        super().__init__(lm_config)
        self.table_size = int(table_size)
        self.num_heads = int(num_heads)
        self.ngram_dim = int(ngram_dim)

        # 2 n-gram orders (bigram + trigram) x H hash heads -> O(1) table lookup per token
        self.bigram_tables = nn.ModuleList(
            [nn.Embedding(self.table_size, self.ngram_dim) for _ in range(self.num_heads)]
        )
        self.trigram_tables = nn.ModuleList(
            [nn.Embedding(self.table_size, self.ngram_dim) for _ in range(self.num_heads)]
        )
        for tbl in (*self.bigram_tables, *self.trigram_tables):
            nn.init.normal_(tbl.weight, std=0.02)

        # Distinct large odd prime multipliers per hash head
        primes_bi = [(1315423911 + i * 2654435761, 2246822519 + i * 3266489917) for i in range(self.num_heads)]
        primes_tri = [
            (2654435761 + i * 668265263, 374761393 + i * 1597334677, 1442695041 + i * 2048144789)
            for i in range(self.num_heads)
        ]
        self.register_buffer("_p_bi", torch.tensor(primes_bi, dtype=torch.int64), persistent=False)
        self.register_buffer("_p_tri", torch.tensor(primes_tri, dtype=torch.int64), persistent=False)

        raw_dim = 2 * self.num_heads * self.ngram_dim
        self.w_k = nn.Linear(raw_dim, lm_config.n_embd, bias=False)
        self.w_v = nn.Linear(raw_dim, lm_config.n_embd, bias=False)
        # Causal depthwise conv1d (kernel=3) over gated Engram output, just like DeepSeek Engram
        self.short_conv = nn.Conv1d(
            lm_config.n_embd,
            lm_config.n_embd,
            kernel_size=3,
            groups=lm_config.n_embd,
            bias=False,
        )
        self.out_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        nn.init.normal_(self.w_k.weight, std=1.0 / math.sqrt(raw_dim))
        nn.init.normal_(self.w_v.weight, std=1.0 / math.sqrt(raw_dim))
        nn.init.zeros_(self.short_conv.weight)

    def active_param_count(self) -> int:
        # Backbone + active projections/conv (not the sparse hashed lookup tables)
        proj_params = (
            sum(p.numel() for p in self.w_k.parameters())
            + sum(p.numel() for p in self.w_v.parameters())
            + sum(p.numel() for p in self.short_conv.parameters())
            + self.out_scale.numel()
        )
        return super().active_param_count() + proj_params

    def stored_memory_param_count(self) -> int:
        return sum(t.weight.numel() for t in self.bigram_tables) + sum(t.weight.numel() for t in self.trigram_tables)

    def _engram_delta(self, h_mid: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        t0 = input_ids.to(torch.int64)
        t1 = F.pad(t0[:, :-1], (1, 0), value=0)
        t2 = F.pad(t0[:, :-2], (2, 0), value=0)

        parts: list[torch.Tensor] = []
        mod = self.table_size
        for h in range(self.num_heads):
            p0, p1 = self._p_bi[h, 0], self._p_bi[h, 1]
            bi_idx = torch.remainder((t0 * p0) ^ (t1 * p1), mod)
            parts.append(self.bigram_tables[h](bi_idx))
        for h in range(self.num_heads):
            p0, p1, p2 = self._p_tri[h, 0], self._p_tri[h, 1], self._p_tri[h, 2]
            tri_idx = torch.remainder((t0 * p0) ^ (t1 * p1) ^ (t2 * p2), mod)
            parts.append(self.trigram_tables[h](tri_idx))

        e = torch.cat(parts, dim=-1).to(dtype=h_mid.dtype)  # (B, T, raw_dim)
        k_e = self.w_k(e)
        v_e = self.w_v(e)

        # Context-aware scalar sigmoid gating: sigmoid(<RMSNorm(h), RMSNorm(k_e)> / sqrt(D))
        gate_logit = (rms_norm(h_mid).float() * rms_norm(k_e).float()).sum(dim=-1, keepdim=True) / math.sqrt(
            float(self.lm_config.n_embd)
        )
        gate = torch.sigmoid(gate_logit).to(dtype=v_e.dtype)
        gated = gate * v_e

        # Causal depthwise conv1d + residual refinement
        conv_in = F.pad(gated.transpose(1, 2), (2, 0))  # causal left-pad by kernel_size - 1
        conv_out = F.silu(self.short_conv(conv_in)).transpose(1, 2)
        return (gated + conv_out) * self.out_scale.to(dtype=gated.dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        kb_dropout: float = 0.0,
        blank_kb: bool = False,
        swap_kb: bool = False,
        kb_state: LatticeMemoryState | None = None,
        sparse_leaves: list[tuple[int, torch.Tensor, torch.Tensor]] | None = None,
        disabled_channels: Sequence[str] | None = None,
    ) -> ModelOutput:
        def hook(h_mid: torch.Tensor, ids: torch.Tensor) -> KBInjectionPayload | None:
            if blank_kb:
                return None
            delta = self._engram_delta(h_mid, ids)
            if swap_kb and delta.shape[0] > 1:
                delta = torch.roll(delta, shifts=1, dims=0)
            return KBInjectionPayload(split_residual_delta=delta)

        logits = self.backbone(input_ids, split_hook=hook)
        loss = self.compute_loss(logits, targets)
        return ModelOutput(logits=logits, loss=loss, aux_loss=logits.new_zeros(()))


class ProductKeyBaseline(BaseBenchModel):
    """Arm 3: Meta FAIR Memory Layers at Scale — flat 2-factor product-key top-k lookup + gated injection."""

    model_name: str = "ProductKey (PKM)"

    def __init__(
        self,
        lm_config: NanoLMConfig,
        *,
        subkey_count: int = 128,  # C = subkey_count^2 = 16,384 flat slots
        key_dim: int = 128,
        value_dim: int = 128,
        top_k: int = 16,
    ) -> None:
        super().__init__(lm_config)
        self.subkey_count = int(subkey_count)
        self.num_slots = self.subkey_count * self.subkey_count
        self.key_dim = int(key_dim)
        if self.key_dim % 2 != 0:
            raise ValueError("ProductKeyBaseline key_dim must be even")
        self.half_key_dim = self.key_dim // 2
        self.value_dim = int(value_dim)
        self.top_k = max(1, min(int(top_k), self.subkey_count))

        self.q_proj = nn.Linear(lm_config.n_embd, self.key_dim, bias=False)
        self.keys_1 = nn.Parameter(torch.randn(self.subkey_count, self.half_key_dim) / math.sqrt(self.half_key_dim))
        self.keys_2 = nn.Parameter(torch.randn(self.subkey_count, self.half_key_dim) / math.sqrt(self.half_key_dim))
        self.values = nn.Embedding(self.num_slots, self.value_dim)
        nn.init.normal_(self.values.weight, std=0.02)

        # SwiGLU-style input-conditioned gating into the residual stream (FAIR Memory Layers at Scale)
        self.gate_proj = nn.Linear(lm_config.n_embd, self.value_dim, bias=False)
        self.out_proj = nn.Linear(self.value_dim, lm_config.n_embd, bias=False)
        nn.init.normal_(self.gate_proj.weight, std=1.0 / math.sqrt(lm_config.n_embd))
        nn.init.normal_(self.out_proj.weight, std=0.5 / math.sqrt(self.value_dim))

    def active_param_count(self) -> int:
        active_p = (
            sum(p.numel() for p in self.q_proj.parameters())
            + self.keys_1.numel()
            + self.keys_2.numel()
            + sum(p.numel() for p in self.gate_proj.parameters())
            + sum(p.numel() for p in self.out_proj.parameters())
        )
        return super().active_param_count() + active_p

    def stored_memory_param_count(self) -> int:
        return self.values.weight.numel() + self.keys_1.numel() + self.keys_2.numel()

    def _pkm_delta(self, h_mid: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = h_mid.shape
        q = self.q_proj(rms_norm(h_mid))  # (B, T, key_dim)
        q1, q2 = q.chunk(2, dim=-1)
        q1 = rms_norm(q1).float()
        q2 = rms_norm(q2).float()
        k1 = rms_norm(self.keys_1).float()
        k2 = rms_norm(self.keys_2).float()

        s1 = torch.matmul(q1, k1.T)  # (B, T, M)
        s2 = torch.matmul(q2, k2.T)  # (B, T, M)
        cand_k = min(self.top_k, self.subkey_count)
        v1, i1 = torch.topk(s1, k=cand_k, dim=-1)  # (B, T, k)
        v2, i2 = torch.topk(s2, k=cand_k, dim=-1)  # (B, T, k)

        # Cartesian sum scores over cand_k x cand_k candidates -> global top_k
        comb_scores = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).reshape(bsz, seq_len, cand_k * cand_k)
        comb_idx = (i1.unsqueeze(-1) * self.subkey_count + i2.unsqueeze(-2)).reshape(bsz, seq_len, cand_k * cand_k)
        top_scores, top_pos = torch.topk(comb_scores, k=self.top_k, dim=-1)
        top_idx = torch.gather(comb_idx, -1, top_pos)  # (B, T, top_k)
        weights = F.softmax(top_scores, dim=-1).to(dtype=self.values.weight.dtype)  # (B, T, top_k)

        retrieved = self.values(top_idx)  # (B, T, top_k, value_dim)
        val_sum = (weights.unsqueeze(-1) * retrieved).sum(dim=-2)  # (B, T, value_dim)
        gated = F.silu(self.gate_proj(rms_norm(h_mid))) * val_sum.to(dtype=h_mid.dtype)
        return self.out_proj(gated)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        kb_dropout: float = 0.0,
        blank_kb: bool = False,
        swap_kb: bool = False,
        kb_state: LatticeMemoryState | None = None,
        sparse_leaves: list[tuple[int, torch.Tensor, torch.Tensor]] | None = None,
        disabled_channels: Sequence[str] | None = None,
    ) -> ModelOutput:
        def hook(h_mid: torch.Tensor, _ids: torch.Tensor) -> KBInjectionPayload | None:
            if blank_kb:
                return None
            delta = self._pkm_delta(h_mid)
            if swap_kb and delta.shape[0] > 1:
                delta = torch.roll(delta, shifts=1, dims=0)
            return KBInjectionPayload(split_residual_delta=delta)

        logits = self.backbone(input_ids, split_hook=hook)
        loss = self.compute_loss(logits, targets)
        return ModelOutput(logits=logits, loss=loss, aux_loss=logits.new_zeros(()))


class LatticeSourceWriter(nn.Module):
    """Trainable pre-norm residual MLP encoding source text chunk hidden states -> ``(unit_keys, values)``.

    Supports both:
    - Single-state mode ``writer(h)`` (causal chunk-level LM writes), and
    - Cue/full-state mode ``writer(h_cue, h_val)`` (fact & procedure source ingestion, where ``h_cue``
      summarizes the entity/attribute prefix and ``h_val`` summarizes the full document + value).
    Emits ``num_queries`` specialized unit keys ``(..., Q, key_dim)`` aligned 1-to-1 with
    ``MultiQueryLatticeProjector`` so every query head hits a dedicated curved-walk neighborhood!
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        key_dim: int,
        value_dim: int,
        num_queries: int = 1,
        mlp_dim: int | None = None,
        seed: int = 0x53575254,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.key_dim = int(key_dim)
        self.value_dim = int(value_dim)
        self.num_queries = max(1, int(num_queries))
        self.mlp_dim = (
            int(mlp_dim)
            if mlp_dim is not None and int(mlp_dim) > 0
            else max(self.hidden_dim * 2, min(1024, max(self.key_dim, self.value_dim) * 2))
        )
        gen = torch.Generator(device="cpu").manual_seed(int(seed))

        # Key encoder branch (residual cue refinement in hidden_dim -> projects cleanly into key_dim / mq_projector!)
        self.k_fc1 = nn.Linear(self.hidden_dim, self.mlp_dim, bias=False)
        self.k_fc2 = nn.Linear(self.mlp_dim, self.hidden_dim, bias=False)
        self.key_head = nn.Linear(self.hidden_dim, self.num_queries * self.key_dim, bias=False)

        # Value encoder branch
        self.v_fc1 = nn.Linear(self.hidden_dim, self.mlp_dim, bias=False)
        self.v_fc2 = nn.Linear(self.mlp_dim, self.mlp_dim, bias=False)
        self.v_skip = nn.Linear(self.hidden_dim, self.mlp_dim, bias=False)
        self.val_head = nn.Linear(self.mlp_dim, self.value_dim, bias=False)
        # Learnable per-channel gain (bounded cleanly) so Phase 2 Seesaw catch-up can match M* amplitude too!
        self.val_gain = nn.Parameter(torch.ones(self.value_dim, dtype=torch.float32))

        with torch.no_grad():
            nn.init.normal_(self.k_fc1.weight, std=1.0 / math.sqrt(self.hidden_dim), generator=gen)
            nn.init.zeros_(self.k_fc2.weight)  # starts as exact identity cue pass-through!
            nn.init.normal_(self.key_head.weight, std=1.0 / math.sqrt(self.hidden_dim), generator=gen)
            nn.init.normal_(self.v_fc1.weight, std=1.0 / math.sqrt(self.hidden_dim), generator=gen)
            nn.init.normal_(self.v_fc2.weight, std=0.5 / math.sqrt(self.mlp_dim), generator=gen)
            nn.init.normal_(self.v_skip.weight, std=1.0 / math.sqrt(self.hidden_dim), generator=gen)
            nn.init.normal_(self.val_head.weight, std=1.0 / math.sqrt(self.mlp_dim), generator=gen)

    def refine_cue(self, h_key: torch.Tensor) -> torch.Tensor:
        """Residual semantic cue refinement in ``hidden_dim`` space (identity at init!)."""
        w_dt = self.k_fc1.weight.dtype
        hn = rms_norm(h_key).to(w_dt)
        return rms_norm(hn + self.k_fc2(F.silu(self.k_fc1(hn)))).to(h_key.dtype)

    def encode_keys(
        self, h_key: torch.Tensor, *, mq_projector: MultiQueryLatticeProjector | None = None
    ) -> torch.Tensor:
        refined = self.refine_cue(h_key)
        if mq_projector is not None:
            mq = mq_projector(refined)  # (..., Q, key_dim)
            return mq[..., 0, :] if self.num_queries == 1 else mq
        raw_k = self.key_head(refined.to(self.key_head.weight.dtype)).float()
        if self.num_queries > 1:
            raw_k = raw_k.reshape(*h_key.shape[:-1], self.num_queries, self.key_dim)
        return F.normalize(raw_k, dim=-1, eps=1e-6)

    def encode_values(self, h_val: torch.Tensor) -> torch.Tensor:
        w_dt = self.v_fc1.weight.dtype
        hn = rms_norm(h_val).to(w_dt)
        feat = rms_norm(self.v_skip(hn) + self.v_fc2(F.silu(self.v_fc1(hn)))).to(w_dt)
        # Keep written memory values bounded in norm while letting Phase 2 Seesaw match M* amplitude
        gain = self.val_gain.float().clamp(-4.0, 4.0)
        return rms_norm(self.val_head(feat).float()) * gain

    def forward(
        self,
        h_key: torch.Tensor,
        h_val: torch.Tensor | None = None,
        *,
        mq_projector: MultiQueryLatticeProjector | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hv = h_key if h_val is None else h_val
        keys = self.encode_keys(h_key, mq_projector=mq_projector)
        vals = self.encode_values(hv)
        if keys.ndim == vals.ndim + 1:
            vals = vals.unsqueeze(-2).expand(*vals.shape[:-1], keys.shape[-2], self.value_dim)
        return keys, vals


class PerTokenKVWriter(nn.Module):
    """Chunky-style per-token contextualized KV lattice writer with causal next-token alignment.

    Mirrors ``chunky.kb.writer.HindsightWriter`` while staying pure PyTorch and strictly train-vs-serve
    aligned:
    - **Key branch** at position ``t`` sees only the strictly causal context ``doc[:t+1]`` (plus an
      optional document/entity cue anchor pooled over ``[1..cue_pos]`` for structured docs!) refined
      with multi-order causal depthwise convs (``k=2, 4``) so the write key ``k_t`` matches the
      autoregressive decoder's causal hidden state ``h_mid`` when predicting ``doc[t+1]``!
    - **Value branch** at position ``t`` encodes the **next token(s)** ``doc[t+1]`` (contextualized
      with intra-chunk bidirectional self-attention over the suffix, just like Chunky's
      ``HindsightWriter``!), supporting optional multi-slot lookahead (``kv_slots_per_entry >= 1``)
      and a low-rank bottleneck for wide ``value_dim`` (128 -> 1536+).
    - **Salience gate** learns per-token importance with straight-through gradients so high-token
      chunks (e.g. 128-512 BPE tokens) can retain the top-``K`` most informative KV entries cleanly.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        key_dim: int,
        value_dim: int,
        num_heads: int = 4,
        kv_slots_per_entry: int = 1,
        value_bottleneck_dim: int | None = None,
        use_external_context: bool = False,
        seed: int = 0x50544B56,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.key_dim = int(key_dim)
        self.value_dim = int(value_dim)
        self.kv_slots_per_entry = max(1, int(kv_slots_per_entry))
        self.use_external_context = bool(use_external_context)
        h = max(1, int(num_heads))
        while self.hidden_dim % h != 0 and h > 1:
            h -= 1
        self.num_heads = h
        self.head_dim = self.hidden_dim // self.num_heads
        self.mlp_dim = max(self.hidden_dim * 2, min(1024, self.hidden_dim * 4))
        self.v_bot_dim = (
            int(value_bottleneck_dim)
            if value_bottleneck_dim is not None and int(value_bottleneck_dim) > 0
            else (min(self.hidden_dim * 2, self.value_dim) if self.value_dim > self.hidden_dim * 2 else self.value_dim)
        )
        gen = torch.Generator(device="cpu").manual_seed(int(seed))

        # Key branch: multi-order causal convs (bigram k=2, 4-gram k=4) + optional entity cue anchor!
        self.k_conv2 = nn.Conv1d(self.hidden_dim, self.hidden_dim, kernel_size=2, groups=self.hidden_dim, bias=False)
        self.k_conv4 = nn.Conv1d(self.hidden_dim, self.hidden_dim, kernel_size=4, groups=self.hidden_dim, bias=False)
        self.k_fc1 = nn.Linear(self.hidden_dim, self.mlp_dim, bias=False)
        self.k_fc2 = nn.Linear(self.mlp_dim, self.hidden_dim, bias=False)
        self.k_anchor_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.key_head = nn.Linear(self.hidden_dim, self.key_dim, bias=False)

        # Value branch: when use_external_context=True (share_backbone_writer=True), the shared
        # NanoTransformer itself performs intra-chunk bidirectional AND reverse-causal suffix
        # cross-chunk attention with zero duplicate side-transformer attention weights!
        self.suffix_slots_per_chunk = 0  # 0 = full-resolution token-to-token K/V (exact, unpooled!)
        if self.use_external_context:
            self.v_qkv: nn.Linear | None = None
            self.v_attn_o: nn.Linear | None = None
            self.suffix_q: nn.Linear | None = None
            self.suffix_kv: nn.Linear | None = None
            self.suffix_o: nn.Linear | None = None
        else:
            self.v_qkv = nn.Linear(self.hidden_dim, 3 * self.hidden_dim, bias=False)
            self.v_attn_o = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
            self.suffix_q = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
            self.suffix_kv = nn.Linear(self.hidden_dim, 2 * self.hidden_dim, bias=False)
            self.suffix_o = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.v_mlp_fc1 = nn.Linear(self.hidden_dim, self.mlp_dim, bias=False)
        self.v_mlp_fc2 = nn.Linear(self.mlp_dim, self.hidden_dim, bias=False)
        self.v_slot_emb = nn.Parameter(torch.randn(self.kv_slots_per_entry, self.hidden_dim, generator=gen) * 0.02)
        self.v_bot = nn.Linear(self.hidden_dim, self.v_bot_dim, bias=False)
        self.val_head = (
            nn.Linear(self.v_bot_dim, self.value_dim, bias=False)
            if self.v_bot_dim != self.value_dim
            else nn.Identity()
        )
        self.val_gain = nn.Parameter(torch.ones(self.value_dim, dtype=torch.float32))
        self.salience_head = nn.Linear(self.v_bot_dim, 1, bias=True)

        # Also support pooled doc anchor summaries seamlessly
        self.cue_pool = nn.Linear(self.hidden_dim, 1, bias=False)

        with torch.no_grad():
            nn.init.zeros_(self.k_conv2.weight)
            nn.init.zeros_(self.k_conv4.weight)
            nn.init.normal_(self.k_fc1.weight, std=1.0 / math.sqrt(self.hidden_dim), generator=gen)
            nn.init.zeros_(self.k_fc2.weight)  # exact identity cue pass-through at init!
            nn.init.zeros_(self.k_anchor_proj.weight)  # zero-init anchor residual
            nn.init.normal_(self.key_head.weight, std=1.0 / math.sqrt(self.hidden_dim), generator=gen)
            if self.v_qkv is not None:
                nn.init.normal_(self.v_qkv.weight, std=1.0 / math.sqrt(self.hidden_dim), generator=gen)
            if self.v_attn_o is not None:
                nn.init.zeros_(self.v_attn_o.weight)
            if self.suffix_q is not None:
                nn.init.normal_(self.suffix_q.weight, std=1.0 / math.sqrt(self.hidden_dim), generator=gen)
            if self.suffix_kv is not None:
                nn.init.normal_(self.suffix_kv.weight, std=1.0 / math.sqrt(self.hidden_dim), generator=gen)
            if self.suffix_o is not None:
                nn.init.zeros_(self.suffix_o.weight)  # exact identity when single-chunk or use_suffix=False
            nn.init.normal_(self.v_mlp_fc1.weight, std=1.0 / math.sqrt(self.hidden_dim), generator=gen)
            nn.init.zeros_(self.v_mlp_fc2.weight)
            nn.init.normal_(self.v_bot.weight, std=1.0 / math.sqrt(self.hidden_dim), generator=gen)
            if isinstance(self.val_head, nn.Linear):
                nn.init.normal_(self.val_head.weight, std=1.0 / math.sqrt(self.v_bot_dim), generator=gen)
            nn.init.zeros_(self.salience_head.weight)
            nn.init.zeros_(self.salience_head.bias)
            nn.init.zeros_(self.cue_pool.weight)

    def _causal_multiorder_keys(
        self,
        h_causal: torch.Tensor,  # (N, T, D)
        anchor_vec: torch.Tensor | None = None,  # (N, D)
    ) -> torch.Tensor:
        w_dt = self.k_fc1.weight.dtype
        hn = rms_norm(h_causal).to(w_dt)
        ht = hn.transpose(1, 2)
        c2 = self.k_conv2(F.pad(ht, (1, 0))).transpose(1, 2)
        c4 = self.k_conv4(F.pad(ht, (3, 0))).transpose(1, 2)
        h_mo = hn + c2 + c4
        if anchor_vec is not None:
            anc = self.k_anchor_proj(rms_norm(anchor_vec).to(w_dt)).unsqueeze(1)
            h_mo = h_mo + anc
        return rms_norm(h_mo + self.k_fc2(F.silu(self.k_fc1(h_mo)))).to(h_causal.dtype)

    def _apply_reverse_causal_suffix(
        self,
        h_local: torch.Tensor,  # (B, C, W, D)
        valid_bcw: torch.Tensor,  # (B, C, W) bool
        *,
        use_suffix: bool = True,
    ) -> torch.Tensor:
        """Reverse-causal suffix cross-chunk attention: chunk j sees ONLY chunks k >= j (NEVER prefix k < j).

        Defaults to **full-resolution token-to-token K/V** (``suffix_slots_per_chunk == 0``, matching
        standard block-masked Transformers and ``hindsight-kb/models/encoders.py``) so identifiers,
        constants, and exact phrasing in future chunks are never blurred by mean pooling. When
        ``suffix_slots_per_chunk > 0``, uses Chunky's optional contiguous-bucket pooled K/V shortcut.
        """
        bsz, n_chunks, win_len, dim = h_local.shape
        if n_chunks <= 1 or not use_suffix:
            return h_local

        if self.suffix_slots_per_chunk > 0 and self.suffix_slots_per_chunk < win_len:
            n_slots = int(self.suffix_slots_per_chunk)
            slot_ids = (torch.arange(win_len, device=h_local.device) * n_slots) // win_len
            slot_oh = (slot_ids.unsqueeze(-1) == torch.arange(n_slots, device=h_local.device)).to(h_local.dtype)
            vf = valid_bcw.to(h_local.dtype)
            w = vf.unsqueeze(-1) * slot_oh[None, None, :, :]
            cnt = w.sum(dim=2)
            kv_valid = cnt > 0
            kv_src = torch.einsum("bcwd,bcws->bcsd", h_local, w) / cnt.clamp_min(1.0).unsqueeze(-1)
            kv_src = kv_src.masked_fill(~kv_valid[..., None], 0)
        else:
            # Full-resolution unpooled token-to-token K/V across all suffix chunks k >= j!
            n_slots = win_len
            kv_valid = valid_bcw
            kv_src = h_local.masked_fill(~kv_valid[..., None], 0)

        w_dt = self.suffix_q.weight.dtype
        q = self.suffix_q(rms_norm(h_local).to(w_dt).reshape(bsz, n_chunks * win_len, dim))
        q = q.view(bsz, n_chunks * win_len, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.suffix_kv(rms_norm(kv_src).to(w_dt).reshape(bsz, n_chunks * n_slots, dim))
        k, v = kv.view(bsz, n_chunks * n_slots, 2, self.num_heads, self.head_dim).unbind(dim=2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)

        q_c = torch.arange(n_chunks, device=h_local.device).repeat_interleave(win_len)
        k_c = torch.arange(n_chunks, device=h_local.device).repeat_interleave(n_slots)
        rev_causal = k_c[None, :] >= q_c[:, None]  # strictly future/self chunks k >= j (NEVER prefix k < j!)
        allow = rev_causal[None, None, :, :] & kv_valid.reshape(bsz, n_chunks * n_slots)[:, None, None, :]
        has_key = allow.any(dim=-1, keepdim=True)
        safe_allow = torch.cat([allow[..., :1] | ~has_key, allow[..., 1:]], dim=-1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_allow, dropout_p=0.0)
        out = out.transpose(1, 2).contiguous().view(bsz, n_chunks, win_len, dim)
        out = out.masked_fill(~has_key.squeeze(1).reshape(bsz, n_chunks, win_len)[..., None], 0)
        out = out.masked_fill(~valid_bcw[..., None], 0)
        return h_local + self.suffix_o(out.to(self.suffix_o.weight.dtype)).to(h_local.dtype)

    def _contextual_value_states(
        self,
        h_tok: torch.Tensor,  # (N, T, D)
        valid_mask: torch.Tensor,  # (N, T) bool
        *,
        num_chunks_per_seq: int = 1,
        use_suffix: bool = False,
    ) -> torch.Tensor:
        if self.use_external_context or self.v_qkv is None or self.v_attn_o is None:
            w_dt = self.v_mlp_fc1.weight.dtype
            h = h_tok.to(w_dt)
            h = h + self.v_mlp_fc2(F.silu(self.v_mlp_fc1(rms_norm(h))))
            return rms_norm(h).to(h_tok.dtype)
        bsz, seq_len, dim = h_tok.shape
        w_dt = self.v_qkv.weight.dtype
        xn = rms_norm(h_tok).to(w_dt)
        qkv = self.v_qkv(xn).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        # Bidirectional mask over valid tokens only (safe fallback on slot 0 for any all-pad row)
        has_any = valid_mask.any(dim=-1, keepdim=True)
        safe_valid = torch.cat([valid_mask[:, :1] | ~has_any, valid_mask[:, 1:]], dim=-1)
        attn_mask = safe_valid[:, None, None, :].expand(bsz, 1, seq_len, seq_len)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        h = h_tok.to(w_dt) + self.v_attn_o(attn_out)
        if use_suffix and num_chunks_per_seq > 1 and bsz % num_chunks_per_seq == 0:
            g_bsz = bsz // num_chunks_per_seq
            h = self._apply_reverse_causal_suffix(
                h.view(g_bsz, num_chunks_per_seq, seq_len, dim),
                valid_mask.view(g_bsz, num_chunks_per_seq, seq_len),
                use_suffix=True,
            ).view(bsz, seq_len, dim)
        h = h + self.v_mlp_fc2(F.silu(self.v_mlp_fc1(rms_norm(h))))
        return rms_norm(h).to(h_tok.dtype)

    def emit(
        self,
        h_doc: torch.Tensor,  # (N, T, D) full-depth backbone states for rich value encoding
        doc_ids: torch.Tensor,  # (N, T) token IDs
        *,
        valid_mask: torch.Tensor,  # (N, T) bool (non-pad tokens)
        cue_positions: torch.Tensor | None = None,  # (N,) structured cue end pos; None = full text chunk
        end_positions: torch.Tensor | None = None,  # (N,) EOS/end position
        mq_projector: MultiQueryLatticeProjector | UnifiedKeySpace | None = None,
        h_key_override: torch.Tensor | None = None,  # matched query_layer states for unified write/read key space!
        salience_top_k: int = 0,
        h_target_override: torch.Tensor | None = None,  # optional exact next-token embeddings for value clarity
        num_chunks_per_seq: int = 1,
        use_suffix: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Emit per-token KV entries aligned for strictly causal next-token retrieval.

        When ``mq_projector`` is a ``UnifiedKeySpace`` and ``h_key_override`` supplies the backbone
        states at the exact read ``query_layer``, write keys and read queries live in **one identical
        canonical key space** (zero layer-depth mismatch, zero asymmetric writer conv/MLP skew ->
        step-0 cosine = 1.000 on identical context!).
        """
        bsz, seq_len, dim = h_doc.shape
        dev = h_doc.device
        if seq_len < 2:
            return (
                h_doc.new_empty((bsz, 0, self.key_dim)),
                h_doc.new_empty((bsz, 0, self.value_dim)),
                torch.zeros((bsz, 0), dtype=torch.bool, device=dev),
                torch.zeros((bsz, 0), dtype=torch.long, device=dev),
                torch.zeros((bsz, 0), dtype=torch.float32, device=dev),
            )
        t_pos = seq_len - 1
        pos_arange = torch.arange(t_pos, device=dev).unsqueeze(0)  # (1, T-1)

        # Build doc/entity anchor for structured docs so every token transition stays bound to its entity!
        anchor_vec: torch.Tensor | None = None
        if cue_positions is not None:
            full_ar = torch.arange(seq_len, device=dev).unsqueeze(0)
            cp = cue_positions.to(device=dev, dtype=torch.long).clamp(1, max(1, seq_len - 2))
            cue_bool = (full_ar >= 1) & (full_ar <= cp.unsqueeze(1))
            cue_sc = self.cue_pool(rms_norm(h_doc)).squeeze(-1).float().masked_fill(~cue_bool, -1e9)
            cue_w = F.softmax(cue_sc, dim=-1)
            anchor_vec = (h_doc.float() * cue_w.unsqueeze(-1)).sum(dim=1).to(h_doc.dtype)

        # Key states at positions 0 .. T-2
        h_k_src = h_key_override if h_key_override is not None else h_doc
        h_k_raw = h_k_src[:, :t_pos, :]
        if isinstance(mq_projector, UnifiedKeySpace):
            h_k_in = h_k_raw
            if anchor_vec is not None:
                anc = self.k_anchor_proj(rms_norm(anchor_vec).to(self.k_anchor_proj.weight.dtype)).unsqueeze(1).to(h_k_raw.dtype)
                h_k_in = h_k_in + anc
            # Build exact write-side attention mask:
            # - Reverse-causal suffix hindsight (`use_suffix=True, num_chunks > 1`): k_c >= q_c (exact 0.0 prefix leak!)
            # - Document ingestion (`use_suffix=False`): full bidirectional intra-document mask over valid tokens!
            if use_suffix and num_chunks_per_seq > 1 and bsz % num_chunks_per_seq == 0:
                c_cnt = int(num_chunks_per_seq)
                b_seq = bsz // c_cnt
                ct_len = c_cnt * t_pos
                h_k_seq = h_k_in.reshape(b_seq, ct_len, dim)
                vm_seq = valid_mask[:, :t_pos].reshape(b_seq, ct_len)
                c_ids = torch.arange(ct_len, device=dev) // t_pos
                # Inverse-causal chunk mask: query in chunk q_c attends to key in chunk k_c iff k_c >= q_c!
                inv_c = c_ids.unsqueeze(0) >= c_ids.unsqueeze(1)  # (CT, CT)
                allow = inv_c.unsqueeze(0) & vm_seq.unsqueeze(1)  # (B_seq, CT, CT)
                has_any = allow.any(dim=-1, keepdim=True)
                eye_ct = torch.eye(ct_len, device=dev, dtype=torch.bool).unsqueeze(0)
                allow = torch.where(has_any, allow, eye_ct)
                base_keys = mq_projector.encode_write_key(h_k_seq, attn_mask=allow.unsqueeze(1)).reshape(bsz, t_pos, self.key_dim)
            else:
                vm_k = valid_mask[:, :t_pos]  # (B, t_pos)
                allow = vm_k[:, None, None, :].expand(bsz, 1, t_pos, t_pos)
                has_any = allow.any(dim=-1, keepdim=True)
                eye_t = torch.eye(t_pos, device=dev, dtype=torch.bool).view(1, 1, t_pos, t_pos)
                allow = torch.where(has_any, allow, eye_t)
                base_keys = mq_projector.encode_write_key(h_k_in, attn_mask=allow)
        else:
            h_k_ref = self._causal_multiorder_keys(h_k_raw, anchor_vec=anchor_vec)
            if mq_projector is not None:
                k_mq = mq_projector(h_k_ref)  # (N, T-1, Q, key_dim)
                base_keys = k_mq[..., 0, :]  # (N, T-1, key_dim) — aligned 1-to-1 with read query q0!
            else:
                base_keys = F.normalize(self.key_head(h_k_ref.to(self.key_head.weight.dtype)).float(), dim=-1, eps=1e-6)

        # Value states contextualized bidirectionally over the document (target token is at t+1!)
        # Optional reverse-causal suffix cross-chunk attention (M4b hindsight warmup: k >= j, NEVER k < j!)
        h_v_src = h_doc if h_target_override is None else (0.5 * h_doc + 0.5 * h_target_override)
        h_v_ctx = self._contextual_value_states(
            h_v_src,
            valid_mask,
            num_chunks_per_seq=num_chunks_per_seq,
            use_suffix=use_suffix,
        )
        h_v_next = h_v_ctx[:, 1 : t_pos + 1, :]  # aligned with target doc_ids[:, 1:t_pos+1]
        target_tok = doc_ids[:, 1 : t_pos + 1]

        # Build entry validity mask: structured docs emit [cue_pos .. end_pos-1]; unstructured emit all valid transitions
        if end_positions is not None:
            ep = end_positions.to(device=dev, dtype=torch.long).clamp(1, seq_len - 1)
            in_end = pos_arange < ep.unsqueeze(1)
        else:
            in_end = valid_mask[:, :t_pos] & valid_mask[:, 1 : t_pos + 1]
        if cue_positions is not None:
            cp = cue_positions.to(device=dev, dtype=torch.long).clamp(0, t_pos - 1)
            emit_mask = (pos_arange >= cp.unsqueeze(1)) & in_end
        else:
            emit_mask = in_end

        w_dt = self.v_bot.weight.dtype
        v_bot_base = F.silu(self.v_bot(rms_norm(h_v_next).to(w_dt)))  # (N, T-1, v_bot_dim)
        sal = torch.sigmoid(self.salience_head(v_bot_base).squeeze(-1).float())  # (N, T-1)
        # Straight-through salience modulation on value vectors (exact forward value, live gate gradient!)
        v_gated = v_bot_base.float() * (1.0 + (sal - sal.detach())).unsqueeze(-1)
        gain = self.val_gain.float().clamp(-4.0, 4.0)
        if isinstance(self.val_head, nn.Linear):
            raw_v = self.val_head(v_gated.to(self.val_head.weight.dtype)).float()
        else:
            raw_v = v_gated
        base_vals = rms_norm(raw_v) * gain  # (N, T-1, value_dim)

        # Optional Chunky-style salience top-K compression for long BPE text chunks (always keeps cue_pos!)
        if salience_top_k > 0 and t_pos > int(salience_top_k):
            k_sel = int(salience_top_k)
            sel_scores = sal.masked_fill(~emit_mask, -1e9)
            if cue_positions is not None:
                cp_c = cue_positions.to(device=dev, dtype=torch.long).clamp(0, t_pos - 1).unsqueeze(1)
                sel_scores = sel_scores.scatter(1, cp_c, 1e6)
            top_idx = torch.topk(sel_scores, k=k_sel, dim=-1).indices  # (N, K)
            top_idx, _ = torch.sort(top_idx, dim=-1)
            base_keys = torch.gather(base_keys, 1, top_idx.unsqueeze(-1).expand(-1, -1, base_keys.shape[-1]))
            base_vals = torch.gather(base_vals, 1, top_idx.unsqueeze(-1).expand(-1, -1, base_vals.shape[-1]))
            emit_mask = torch.gather(emit_mask, 1, top_idx)
            target_tok = torch.gather(target_tok, 1, top_idx)
            sal = torch.gather(sal, 1, top_idx)

        # Optional multi-slot expansion (kv_slots_per_entry > 1): emit lookahead sub-entries t+1, t+2, ...
        if self.kv_slots_per_entry > 1:
            e_len = base_vals.shape[1]
            s_cnt = self.kv_slots_per_entry
            slot_keys: list[torch.Tensor] = [base_keys]
            slot_vals: list[torch.Tensor] = [base_vals]
            slot_masks: list[torch.Tensor] = [emit_mask]
            slot_tgts: list[torch.Tensor] = [target_tok]
            slot_sals: list[torch.Tensor] = [sal]
            for s_i in range(1, s_cnt):
                # Shift target value by +s_i tokens for lookahead slot (paired with offset slot embedding on key)
                v_shift = torch.zeros_like(base_vals)
                t_shift = torch.zeros_like(target_tok)
                m_shift = torch.zeros_like(emit_mask)
                if s_i < e_len:
                    v_shift[:, :-s_i, :] = base_vals[:, s_i:, :]
                    t_shift[:, :-s_i] = target_tok[:, s_i:]
                    m_shift[:, :-s_i] = emit_mask[:, s_i:] & emit_mask[:, :-s_i]
                emb_s = self.v_slot_emb[s_i].to(dtype=h_k_src.dtype)
                # Keep sub-slot keys close to base key while separated cleanly inside the simplex
                k_sub_in = F.pad(emb_s.unsqueeze(0).unsqueeze(0).expand(bsz, e_len, -1), (0, max(0, base_keys.shape[-1] - dim)))[..., : base_keys.shape[-1]]
                k_sub = F.normalize(base_keys.float() + 0.15 * k_sub_in.float(), dim=-1, eps=1e-6).to(base_keys.dtype)
                slot_keys.append(k_sub)
                slot_vals.append(v_shift)
                slot_masks.append(m_shift)
                slot_tgts.append(t_shift)
                slot_sals.append(sal)
            base_keys = torch.cat(slot_keys, dim=1)
            base_vals = torch.cat(slot_vals, dim=1)
            emit_mask = torch.cat(slot_masks, dim=1)
            target_tok = torch.cat(slot_tgts, dim=1)
            sal = torch.cat(slot_sals, dim=1)

        return base_keys, base_vals, emit_mask, target_tok, sal


class KBKVEditor(nn.Module):
    """Channels 1 & 2: Direct virtual KB KV prefix tokens + pre-RoPE additive KV-cache edits."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        value_dim: int,
        num_kv_heads: int,
        head_dim: int,
        target_layers: Sequence[int],
        num_kv_prefix_tokens: int = 4,
        context_dim: int = 128,
        max_slots: int = 128,
        max_gate_scale: float = 1.5,
        init_gate: float = 0.25,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.value_dim = int(value_dim)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.target_layers = tuple(sorted(set(int(i) for i in target_layers)))
        self._layer_to_slot = {idx: s for s, idx in enumerate(self.target_layers)}
        self.num_layers = len(self.target_layers)
        self.num_kv_prefix_tokens = int(num_kv_prefix_tokens)
        self.context_dim = int(context_dim)
        self.max_slots = int(max_slots)
        self.max_gate_scale = float(max_gate_scale)

        gen = torch.Generator(device="cpu").manual_seed(0x4B564544)
        self.q_proj = nn.Linear(self.hidden_dim, self.context_dim, bias=False)
        self.k_proj = nn.Linear(self.value_dim, self.context_dim, bias=False)
        self.v_proj = nn.Linear(self.value_dim, self.context_dim, bias=False)
        nn.init.normal_(self.q_proj.weight, std=1.0 / math.sqrt(self.hidden_dim), generator=gen)
        nn.init.normal_(self.k_proj.weight, std=1.0 / math.sqrt(self.value_dim), generator=gen)
        nn.init.normal_(self.v_proj.weight, std=1.0 / math.sqrt(self.value_dim), generator=gen)

        self.slot_attn_logits = nn.Parameter(torch.zeros(self.num_layers, self.max_slots, dtype=torch.float32))
        self.score_scale = nn.Parameter(torch.full((1,), 6.0, dtype=torch.float32))
        self.slot_sink_logit = nn.Parameter(torch.full((1,), 0.5, dtype=torch.float32))

        kv_out_dim = 2 * self.num_kv_heads * self.head_dim
        proj_std = 1.0 / math.sqrt(self.context_dim)
        self.kv_projs = nn.ModuleDict()
        for layer_idx in self.target_layers:
            proj = nn.Linear(self.context_dim, kv_out_dim, bias=False)
            nn.init.normal_(proj.weight, std=0.20 * proj_std, generator=gen)
            self.kv_projs[str(layer_idx)] = proj

        raw_init = math.atanh(max(-0.95, min(0.95, float(init_gate) / max(self.max_gate_scale, 1e-6)))) if init_gate != 0.0 else 0.0
        self.kv_gate_k = nn.Parameter(torch.full((self.num_layers,), raw_init, dtype=torch.float32))
        self.kv_gate_v = nn.Parameter(torch.full((self.num_layers,), raw_init, dtype=torch.float32))

        if self.num_kv_prefix_tokens > 0:
            self.prefix_queries = nn.Parameter(
                torch.randn(self.num_kv_prefix_tokens, self.context_dim, generator=gen) * proj_std
            )
            self.prefix_slot_attn_logits = nn.Parameter(
                torch.zeros(self.num_layers, self.num_kv_prefix_tokens, self.max_slots, dtype=torch.float32)
            )
            self.prefix_kv_projs = nn.ModuleDict()
            for layer_idx in self.target_layers:
                pproj = nn.Linear(self.context_dim, kv_out_dim, bias=False)
                nn.init.normal_(pproj.weight, std=0.25 * proj_std, generator=gen)
                self.prefix_kv_projs[str(layer_idx)] = pproj
            self.prefix_gate_k = nn.Parameter(torch.full((self.num_layers,), raw_init, dtype=torch.float32))
            self.prefix_gate_v = nn.Parameter(torch.full((self.num_layers,), raw_init, dtype=torch.float32))
            self.prefix_sink_logits = nn.Parameter(torch.zeros(self.num_layers, dtype=torch.float32))
        else:
            self.prefix_queries = None
            self.prefix_slot_attn_logits = None
            self.prefix_kv_projs = nn.ModuleDict()
            self.prefix_gate_k = None
            self.prefix_gate_v = None
            self.prefix_sink_logits = None

    def _gate(self, g: torch.Tensor) -> torch.Tensor:
        return self.max_gate_scale * torch.tanh(g.float())

    def forward(
        self,
        slots: torch.Tensor,  # (B, T, S, value_dim)
        scores: torch.Tensor,  # (B, T, S)
        hidden: torch.Tensor,  # (B, T, hidden_dim)
        *,
        pre_bounded: bool = False,
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        lead_shape = hidden.shape[:-1]
        k_slots = int(slots.shape[-2])
        out_dt = hidden.dtype if hidden.is_floating_point() else torch.float32
        w_dt = _autocast_mm_dtype(hidden, self.q_proj.weight.dtype)

        q_base = self.q_proj(rms_norm(hidden).to(w_dt))
        s_bounded = (slots if pre_bounded else _soft_rms_bound(slots))
        if s_bounded.dtype != w_dt:
            s_bounded = s_bounded.to(w_dt)
        k_s = self.k_proj(s_bounded)
        v_s = self.v_proj(s_bounded)
        q_pref = (
            q_base.unsqueeze(-2) + self.prefix_queries.to(device=q_base.device, dtype=q_base.dtype)
            if self.prefix_queries is not None
            else None
        )

        delta_k: dict[int, torch.Tensor] = {}
        delta_v: dict[int, torch.Tensor] = {}
        prefix_k: dict[int, torch.Tensor] = {}
        prefix_v: dict[int, torch.Tensor] = {}
        prefix_sink: dict[int, torch.Tensor] = {}

        for layer_idx in self.target_layers:
            s_i = self._layer_to_slot[layer_idx]
            name = str(layer_idx)
            prior = _slice_slot_prior(self.slot_attn_logits[s_i], k_slots)
            ctx = _cross_attend_rich_slots(q_base, k_s, v_s, scores, prior, self.score_scale, self.slot_sink_logit)
            raw_kv = self.kv_projs[name](ctx.to(self.kv_projs[name].weight.dtype))
            rk, rv = raw_kv.view(*lead_shape, 2, self.num_kv_heads, self.head_dim).unbind(dim=-3)
            # Soft-RMS bound additive K/V edits before gating so delta_k survives QK-Norm without exploding
            # while strictly preserving exact 0 -> 0 blank-KB abstention!
            delta_k[layer_idx] = (_soft_rms_bound(rk).float() * self._gate(self.kv_gate_k[s_i])).to(out_dt)
            delta_v[layer_idx] = (_soft_rms_bound(rv).float() * self._gate(self.kv_gate_v[s_i])).to(out_dt)

            if (
                q_pref is not None
                and self.prefix_slot_attn_logits is not None
                and self.prefix_gate_k is not None
                and self.prefix_gate_v is not None
                and self.prefix_sink_logits is not None
            ):
                p_prior = _slice_slot_prior(self.prefix_slot_attn_logits[s_i], k_slots)
                p_ctx = _cross_attend_rich_slots(q_pref, k_s, v_s, scores, p_prior, self.score_scale, self.slot_sink_logit)
                raw_pkv = self.prefix_kv_projs[name](p_ctx.to(self.prefix_kv_projs[name].weight.dtype))
                rpk, rpv = raw_pkv.view(
                    *lead_shape, self.num_kv_prefix_tokens, 2, self.num_kv_heads, self.head_dim
                ).unbind(dim=-3)
                prefix_k[layer_idx] = (_soft_rms_bound(rpk).float() * self._gate(self.prefix_gate_k[s_i])).to(out_dt)
                prefix_v[layer_idx] = (_soft_rms_bound(rpv).float() * self._gate(self.prefix_gate_v[s_i])).to(out_dt)
                prefix_sink[layer_idx] = self.prefix_sink_logits[s_i]

        return delta_k, delta_v, prefix_k, prefix_v, prefix_sink


class KBFFNHyperLoRA(nn.Module):
    """Channel 3: Dynamic upper-layer FFN fast weights generated from the rich lattice bank.

    Supports two modes:
    - ``"direct"`` (default — mirrors Chunky's ``apply_direct_ffn_lora``): retrieved KB slots
      directly synthesize **per-token, per-example nonlinear fast weights** ``A_kb (B,T,R,D)``
      and ``B_kb (B,T,R,D)``, applying ``gate * silu((x @ A_kb^T) / sqrt(D)) @ (B_kb / sqrt(R))``
      so distinct KB entries instantiate genuinely distinct nonlinear FFN neurons instead of
      being trapped inside one fixed global rank-16 subspace! Exact ``0 -> 0`` on blank KB.
    - ``"shared_basis"`` (legacy): global ``W_down, W_up`` with KB-generated ``(R, R)`` core.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        value_dim: int,
        target_layers: Sequence[int],
        rank: int = 16,
        direct_rank: int = 8,
        mode: str = "direct",
        context_dim: int = 128,
        max_slots: int = 128,
        max_gate_scale: float = 1.5,
        init_gate: float = 0.25,
    ) -> None:
        super().__init__()
        if mode not in ("direct", "shared_basis"):
            raise ValueError(f"Unsupported KBFFNHyperLoRA mode: {mode!r}")
        self.hidden_dim = int(hidden_dim)
        self.value_dim = int(value_dim)
        self.target_layers = tuple(sorted(set(int(i) for i in target_layers)))
        self._layer_to_slot = {idx: s for s, idx in enumerate(self.target_layers)}
        self.num_layers = len(self.target_layers)
        self.mode = str(mode)
        self.rank = max(4, int(direct_rank if self.mode == "direct" else rank))
        self.context_dim = int(context_dim)
        self.max_slots = int(max_slots)
        self.max_gate_scale = float(max_gate_scale)

        gen = torch.Generator(device="cpu").manual_seed(0x484C4F52)
        self.q_proj = nn.Linear(self.hidden_dim, self.context_dim, bias=False)
        self.k_proj = nn.Linear(self.value_dim, self.context_dim, bias=False)
        self.v_proj = nn.Linear(self.value_dim, self.context_dim, bias=False)
        nn.init.normal_(self.q_proj.weight, std=1.0 / math.sqrt(self.hidden_dim), generator=gen)
        nn.init.normal_(self.k_proj.weight, std=1.0 / math.sqrt(self.value_dim), generator=gen)
        nn.init.normal_(self.v_proj.weight, std=1.0 / math.sqrt(self.value_dim), generator=gen)

        self.slot_attn_logits = nn.Parameter(torch.zeros(self.num_layers, self.max_slots, dtype=torch.float32))
        self.score_scale = nn.Parameter(torch.full((1,), 6.0, dtype=torch.float32))
        self.slot_sink_logit = nn.Parameter(torch.full((1,), 0.5, dtype=torch.float32))

        self.w_down = nn.ModuleDict()
        self.w_up = nn.ModuleDict()
        self.core_gen = nn.ModuleDict()
        self.a_gen = nn.ModuleDict()
        self.b_gen = nn.ModuleDict()
        for layer_idx in self.target_layers:
            key = str(layer_idx)
            if self.mode == "direct":
                # True per-token KB-synthesized rank-R nonlinear FFN fast weights (A_kb, B_kb)
                ag = nn.Linear(self.context_dim, self.rank * self.hidden_dim, bias=False)
                bg = nn.Linear(self.context_dim, self.rank * self.hidden_dim, bias=False)
                nn.init.normal_(ag.weight, std=1.0 / math.sqrt(self.context_dim), generator=gen)
                # Textbook LoRA-lite stability: tiny B init avoids step-0 random FFN noise while keeping
                # live step-0 gradients flowing into A, B, router, and writer simultaneously!
                nn.init.normal_(bg.weight, std=0.02 / math.sqrt(self.context_dim), generator=gen)
                self.a_gen[key] = ag
                self.b_gen[key] = bg
            else:
                down = nn.Linear(self.hidden_dim, self.rank, bias=False)
                up = nn.Linear(self.rank, self.hidden_dim, bias=False)
                core = nn.Linear(self.context_dim, self.rank * self.rank, bias=False)
                nn.init.normal_(down.weight, std=1.0 / math.sqrt(self.hidden_dim), generator=gen)
                nn.init.normal_(up.weight, std=1.0 / math.sqrt(self.rank), generator=gen)
                nn.init.normal_(core.weight, std=1.0 / math.sqrt(self.context_dim * self.rank), generator=gen)
                self.w_down[key] = down
                self.w_up[key] = up
                self.core_gen[key] = core

        raw_init = math.atanh(max(-0.95, min(0.95, float(init_gate) / max(self.max_gate_scale, 1e-6)))) if init_gate != 0.0 else 0.0
        self.lora_gates = nn.Parameter(torch.full((self.num_layers,), raw_init, dtype=torch.float32))

    def build_layer_fn(
        self,
        slots: torch.Tensor,  # (B, T, S, value_dim)
        scores: torch.Tensor,  # (B, T, S)
        hidden: torch.Tensor,  # (B, T, hidden_dim)
        *,
        pre_bounded: bool = False,
    ) -> dict[int, torch.Tensor | tuple[torch.Tensor, torch.Tensor]]:
        """Precompute per-layer dynamic fast weights (``(A_kb, B_kb)`` in direct mode, or ``core``)."""
        lead_shape = hidden.shape[:-1]
        k_slots = int(slots.shape[-2])
        w_dt = _autocast_mm_dtype(hidden, self.q_proj.weight.dtype)
        q_base = self.q_proj(rms_norm(hidden).to(w_dt))
        s_bounded = (slots if pre_bounded else _soft_rms_bound(slots))
        if s_bounded.dtype != w_dt:
            s_bounded = s_bounded.to(w_dt)
        k_s = self.k_proj(s_bounded)
        v_s = self.v_proj(s_bounded)

        cores: dict[int, torch.Tensor | tuple[torch.Tensor, torch.Tensor]] = {}
        for layer_idx in self.target_layers:
            s_i = self._layer_to_slot[layer_idx]
            key = str(layer_idx)
            prior = _slice_slot_prior(self.slot_attn_logits[s_i], k_slots)
            ctx = _cross_attend_rich_slots(q_base, k_s, v_s, scores, prior, self.score_scale, self.slot_sink_logit)
            if self.mode == "direct":
                ctx_w = ctx.to(self.a_gen[key].weight.dtype)
                a_kb = _soft_rms_bound(self.a_gen[key](ctx_w).view(*lead_shape, self.rank, self.hidden_dim))
                b_kb = _soft_rms_bound(self.b_gen[key](ctx_w).view(*lead_shape, self.rank, self.hidden_dim))
                cores[layer_idx] = (a_kb, b_kb)
            else:
                raw_core = self.core_gen[key](ctx.to(self.core_gen[key].weight.dtype))
                cores[layer_idx] = raw_core.view(*lead_shape, self.rank, self.rank)
        return cores

    def apply_layer(
        self,
        layer_idx: int,
        x_norm: torch.Tensor,
        cores: dict[int, torch.Tensor | tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor | None:
        pack = cores.get(layer_idx)
        if pack is None:
            return None
        s_i = self._layer_to_slot[layer_idx]
        gate = self.max_gate_scale * torch.tanh(self.lora_gates[s_i].float())
        if isinstance(pack, tuple):
            a_kb, b_kb = pack
            # Nonlinear direct rank-R fast weight FFN: exact 0 -> 0 when blank KB (a_kb == 0, b_kb == 0)!
            inv_d = self.hidden_dim ** -0.5
            inv_r = self.rank ** -0.5
            h = F.silu(torch.einsum("btd,btrd->btr", x_norm, a_kb.to(x_norm.dtype)) * inv_d)
            delta = torch.einsum("btr,btrd->btd", h, b_kb.to(x_norm.dtype)) * inv_r
            return (delta.float() * gate).to(dtype=x_norm.dtype)
        key = str(layer_idx)
        z = self.w_down[key](x_norm)  # (B, T, r)
        z_mod = torch.einsum("btr,btrs->bts", z.float(), pack.float()).to(dtype=z.dtype)
        delta = self.w_up[key](z_mod)
        return (delta.float() * gate).to(dtype=x_norm.dtype)


class KBControlProjector(nn.Module):
    """Channel 4: Full-lattice multi-layer control/steering vectors attending over ALL ``Q * (L + P)`` slots."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        value_dim: int,
        target_layers: Sequence[int],
        context_dim: int = 128,
        max_slots: int = 128,
        max_gate_scale: float = 2.0,
        init_gate: float = 0.35,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.value_dim = int(value_dim)
        self.target_layers = tuple(sorted(set(int(i) for i in target_layers)))
        self._layer_to_slot = {idx: s for s, idx in enumerate(self.target_layers)}
        self.num_layers = len(self.target_layers)
        self.context_dim = int(context_dim)
        self.max_slots = int(max_slots)
        self.max_gate_scale = float(max_gate_scale)

        gen = torch.Generator(device="cpu").manual_seed(0x4354524C)
        self.q_proj = nn.Linear(self.hidden_dim, self.context_dim, bias=False)
        self.k_proj = nn.Linear(self.value_dim, self.context_dim, bias=False)
        self.v_proj = nn.Linear(self.value_dim, self.context_dim, bias=False)
        nn.init.normal_(self.q_proj.weight, std=1.0 / math.sqrt(self.hidden_dim), generator=gen)
        nn.init.normal_(self.k_proj.weight, std=1.0 / math.sqrt(self.value_dim), generator=gen)
        nn.init.normal_(self.v_proj.weight, std=1.0 / math.sqrt(self.value_dim), generator=gen)

        self.slot_attn_logits = nn.Parameter(torch.zeros(self.num_layers, self.max_slots, dtype=torch.float32))
        self.score_scale = nn.Parameter(torch.full((1,), 6.0, dtype=torch.float32))
        self.slot_sink_logit = nn.Parameter(torch.full((1,), 0.5, dtype=torch.float32))

        proj_std = 0.20 / math.sqrt(self.context_dim)
        self.layer_projs = nn.ModuleDict()
        for layer_idx in self.target_layers:
            proj = nn.Linear(self.context_dim, self.hidden_dim, bias=False)
            nn.init.normal_(proj.weight, std=proj_std, generator=gen)
            self.layer_projs[str(layer_idx)] = proj

        raw_init = math.atanh(max(-0.95, min(0.95, float(init_gate) / max(self.max_gate_scale, 1e-6)))) if init_gate != 0.0 else 0.0
        self.control_gates = nn.Parameter(torch.full((self.num_layers,), raw_init, dtype=torch.float32))

    def forward(
        self,
        slots: torch.Tensor,  # (B, T, S, value_dim)
        scores: torch.Tensor,  # (B, T, S)
        hidden: torch.Tensor,  # (B, T, hidden_dim)
        *,
        pre_bounded: bool = False,
    ) -> dict[int, torch.Tensor]:
        k_slots = int(slots.shape[-2])
        out_dt = hidden.dtype if hidden.is_floating_point() else torch.float32
        w_dt = _autocast_mm_dtype(hidden, self.q_proj.weight.dtype)

        q_base = self.q_proj(rms_norm(hidden).to(w_dt))
        s_bounded = (slots if pre_bounded else _soft_rms_bound(slots))
        if s_bounded.dtype != w_dt:
            s_bounded = s_bounded.to(w_dt)
        k_s = self.k_proj(s_bounded)
        v_s = self.v_proj(s_bounded)

        deltas: dict[int, torch.Tensor] = {}
        for layer_idx in self.target_layers:
            s_i = self._layer_to_slot[layer_idx]
            key = str(layer_idx)
            prior = _slice_slot_prior(self.slot_attn_logits[s_i], k_slots)
            ctx = _cross_attend_rich_slots(q_base, k_s, v_s, scores, prior, self.score_scale, self.slot_sink_logit)
            raw = self.layer_projs[key](ctx.to(self.layer_projs[key].weight.dtype))
            gate = self.max_gate_scale * torch.tanh(self.control_gates[s_i].float())
            deltas[layer_idx] = (raw.float() * gate).to(out_dt)
        return deltas


class KBMemoryTokenReader(nn.Module):
    """Channel 5: Post-``final_norm`` FWEM uncertainty-gated Memory-Token Reader (MTR).

    Mirrors NatLang's ``UncertaintyGatedMemoryTokenReader``: computes token-level predictive
    entropy from preliminary ``lm_head(h_final)`` logits, softly gates by normalized entropy above
    a learned threshold, cross-attends over ALL ``Q * (L + P)`` lattice slots conditioned on
    ``h_final``, and injects an additive residual before the final ``lm_head`` projection.
    Preserves exact ``0 -> 0`` blank-KB abstention!
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        value_dim: int,
        context_dim: int = 128,
        max_slots: int = 128,
        entropy_threshold: float = 0.25,
        entropy_sharpness: float = 6.0,
        max_gate_scale: float = 1.5,
        init_gate: float = 0.25,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.value_dim = int(value_dim)
        self.context_dim = int(context_dim)
        self.max_slots = int(max_slots)
        self.entropy_sharpness = float(entropy_sharpness)
        self.max_gate_scale = float(max_gate_scale)

        gen = torch.Generator(device="cpu").manual_seed(0x4D545235)
        self.q_proj = nn.Linear(self.hidden_dim, self.context_dim, bias=False)
        self.k_proj = nn.Linear(self.value_dim, self.context_dim, bias=False)
        self.v_proj = nn.Linear(self.value_dim, self.context_dim, bias=False)
        self.out_proj = nn.Linear(self.context_dim, self.hidden_dim, bias=False)
        nn.init.normal_(self.q_proj.weight, std=1.0 / math.sqrt(self.hidden_dim), generator=gen)
        nn.init.normal_(self.k_proj.weight, std=1.0 / math.sqrt(self.value_dim), generator=gen)
        nn.init.normal_(self.v_proj.weight, std=1.0 / math.sqrt(self.value_dim), generator=gen)
        nn.init.normal_(self.out_proj.weight, std=0.25 / math.sqrt(self.context_dim), generator=gen)

        self.slot_attn_logits = nn.Parameter(torch.zeros(self.max_slots, dtype=torch.float32))
        self.score_scale = nn.Parameter(torch.full((1,), 6.0, dtype=torch.float32))
        self.slot_sink_logit = nn.Parameter(torch.full((1,), 0.5, dtype=torch.float32))
        self.entropy_threshold = nn.Parameter(torch.tensor(float(entropy_threshold), dtype=torch.float32))
        raw_init = (
            math.atanh(max(-0.95, min(0.95, float(init_gate) / max(self.max_gate_scale, 1e-6))))
            if init_gate != 0.0
            else 0.0
        )
        self.mtr_gate = nn.Parameter(torch.tensor(raw_init, dtype=torch.float32))
        # Direct continuous value-to-vocab copy gate (exact 0.00e+00 blank-KB parity via mass==0 when scores==0!).
        # Non-zero init (0.15 -> scale ~3.0) gives live gradient to Speed-1 lattice copying from step 0!
        self.copy_scale = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
        self.copy_temp = nn.Parameter(torch.tensor(14.0, dtype=torch.float32))
        self.copy_sink_logit = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))

    def compute_copy_logits(
        self,
        slots: torch.Tensor,  # (B, T, S, value_dim)
        scores: torch.Tensor,  # (B, T, S)
        tok_recon_probe: nn.Linear,
        lm_head_weight: torch.Tensor,  # (V, D)
    ) -> torch.Tensor:
        """Direct continuous value-to-vocab copy logits (zero discrete token IDs stored!).

        Uses sharp sink-normalized slot attention so confident hits sharpen directly onto the
        exact next-token direction in ``lm_head.weight`` while absent/low-score queries abstain
        cleanly to ``0.0``. Exact ``0 -> 0`` on blank KB or step-0 ``copy_scale == 0``.
        """
        scale = 20.0 * torch.tanh(self.copy_scale.float())
        active = scores > 0.0
        any_active = active.any(dim=-1, keepdim=True)
        temp = self.copy_temp.float().clamp(2.0, 32.0)
        sink = self.copy_sink_logit.float().clamp(-2.0, 12.0).reshape(1)
        w_logits = (temp * scores.float()).masked_fill(~active, -1e9)
        sink_col = sink.expand(*scores.shape[:-1], 1)
        w_slot = F.softmax(torch.cat((w_logits, sink_col), dim=-1), dim=-1)[..., :-1]
        w_slot = torch.where(any_active, w_slot, torch.zeros_like(w_slot))
        v_copy = torch.einsum("bts,btsd->btd", w_slot.to(slots.dtype), slots)
        e_copy = tok_recon_probe(v_copy.to(tok_recon_probe.weight.dtype)).float()
        mass = w_slot.sum(dim=-1, keepdim=True)
        e_unit = F.normalize(e_copy, dim=-1, eps=1e-6) * mass
        mm_dt = _autocast_mm_dtype(slots, torch.float32)
        w_vocab_u = F.normalize(lm_head_weight.detach().float(), dim=-1, eps=1e-6).to(mm_dt)
        return (torch.matmul(e_unit.to(mm_dt), w_vocab_u.T).float() * scale)

    def prepare_kv(self, slots: torch.Tensor, *, pre_bounded: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        w_dt = _autocast_mm_dtype(slots, self.k_proj.weight.dtype)
        s_bounded = (slots if pre_bounded else _soft_rms_bound(slots))
        if s_bounded.dtype != w_dt:
            s_bounded = s_bounded.to(w_dt)
        return self.k_proj(s_bounded), self.v_proj(s_bounded)

    def apply(
        self,
        h_final: torch.Tensor,  # (B, T, D) post-final_norm
        pre_logits: torch.Tensor,  # (B, T, V) float32
        k_s: torch.Tensor,  # (B, T, S, C)
        v_s: torch.Tensor,  # (B, T, S, C)
        scores: torch.Tensor,  # (B, T, S)
    ) -> torch.Tensor:
        k_slots = int(scores.shape[-1])
        out_dt = h_final.dtype if h_final.is_floating_point() else torch.float32
        w_dt = self.q_proj.weight.dtype
        q_final = self.q_proj(h_final.to(w_dt))
        prior = _slice_slot_prior(self.slot_attn_logits, k_slots)
        ctx = _cross_attend_rich_slots(q_final, k_s, v_s, scores, prior, self.score_scale, self.slot_sink_logit)

        # Normalized predictive entropy in [0, 1] -> uncertainty gate (detached logits for clean stability)
        with torch.no_grad():
            log_p = F.log_softmax(pre_logits.detach().float(), dim=-1)
            probs = log_p.exp()
            ent = -(probs * log_p).sum(dim=-1)  # (B, T)
            norm_ent = ent / max(math.log(float(pre_logits.shape[-1])), 1.0)
        thr = self.entropy_threshold.float().clamp(0.0, 0.9)
        u_gate = torch.sigmoid(self.entropy_sharpness * (norm_ent - thr)).unsqueeze(-1)  # (B, T, 1)
        gate = self.max_gate_scale * torch.tanh(self.mtr_gate.float())
        raw = self.out_proj(ctx.to(self.out_proj.weight.dtype))
        return (raw.float() * u_gate * gate).to(out_dt)


class NanoLatticeModel(BaseBenchModel):
    """Arm 4: Full ``werg/lattice-memory`` integrated onto the 2026 NanoChat backbone with all 5 KB channels."""

    model_name: str = "NanoLattice (Ours)"

    def __init__(
        self,
        lm_config: NanoLMConfig,
        *,
        lattice_config: LatticeConfig | None = None,
        num_queries: int = 4,
        num_kv_prefix_tokens: int = 4,
        hyper_lora_rank: int = 16,
        hyper_lora_mode: str = "direct",
        channel_dropout_prob: float = 0.20,
        channel_context_dim: int | None = None,
        init_gate: float = 0.25,
        num_read_stages: int = 1,
        writer_mode: str = "doc_pooled",
        share_backbone_writer: bool = False,
        exact_kv_top_k: int = 0,
        kv_salience_top_k: int = 0,
        kv_slots_per_entry: int = 1,
        value_bottleneck_dim: int | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__(lm_config)
        if writer_mode not in ("doc_pooled", "per_token"):
            raise ValueError(f"Unsupported writer_mode: {writer_mode!r}; expected 'doc_pooled' or 'per_token'")
        self.writer_mode = str(writer_mode)
        self.share_backbone_writer = bool(share_backbone_writer)
        self.exact_kv_top_k = max(0, int(exact_kv_top_k))
        self.exact_kv_bank = ExactKVBank()
        self.hyper_lora_mode = str(hyper_lora_mode)
        self.channel_dropout_prob = max(0.0, min(0.8, float(channel_dropout_prob)))
        self.kv_salience_top_k = max(0, int(kv_salience_top_k))
        self.kv_slots_per_entry = max(1, int(kv_slots_per_entry))
        self.num_read_stages = max(1, min(3, int(num_read_stages)))
        self.lattice_config = lattice_config or LatticeConfig(
            key_dim=min(128, lm_config.n_embd),
            value_dim=min(128, lm_config.n_embd),
            simplex_dim=16,
            num_paths=8,
            dyadic_depths=(2, 3, 4, 5, 6),
            router_hidden_dim=min(512, max(256, lm_config.n_embd * 2)),
            router_num_layers=2,
            dtype="bfloat16",
            seed=seed,
        )
        self.memory = DifferentiableLatticeMemory(self.lattice_config)
        self.num_queries = max(1, int(num_queries))
        upper = lm_config.upper_layers
        self.stage_after_layers: list[int] = []
        if self.num_read_stages >= 2 and len(upper) >= 2:
            if self.num_read_stages == 2 or len(upper) < 3:
                self.stage_after_layers = [upper[len(upper) // 2 - 1]]
            else:
                cut1 = upper[max(0, len(upper) // 3 - 1)]
                cut2 = upper[max(cut1 - upper[0] + 1, (2 * len(upper)) // 3 - 1)]
                self.stage_after_layers = [cut1, cut2] if cut2 > cut1 else [cut1]
        self.mq_projector = UnifiedKeySpace(
            lm_config.n_embd,
            self.lattice_config.key_dim,
            num_queries=self.num_queries,
            num_extra_stages=len(self.stage_after_layers),
            seed=seed,
        )
        self.stage_projectors = nn.ModuleList()
        self.stage2_after_layer: int | None = self.stage_after_layers[0] if self.stage_after_layers else None
        self.mq_projector_stage2: UnifiedKeySpace | None = (
            self.mq_projector if len(self.stage_after_layers) >= 1 else None
        )
        self.source_writer = LatticeSourceWriter(
            hidden_dim=lm_config.n_embd,
            key_dim=self.lattice_config.key_dim,
            value_dim=self.lattice_config.value_dim,
            num_queries=1,
            seed=seed + 101,
        )
        self.per_token_writer: PerTokenKVWriter | None = (
            PerTokenKVWriter(
                hidden_dim=lm_config.n_embd,
                key_dim=self.lattice_config.key_dim,
                value_dim=self.lattice_config.value_dim,
                num_heads=lm_config.n_head,
                kv_slots_per_entry=self.kv_slots_per_entry,
                value_bottleneck_dim=value_bottleneck_dim,
                use_external_context=self.share_backbone_writer,
                seed=seed + 303,
            )
            if self.writer_mode == "per_token"
            else None
        )
        # Position-aware offset embedding + learned salience pooling for value-span tokens
        self.val_span_pos_emb = nn.Embedding(32, lm_config.n_embd)
        nn.init.normal_(self.val_span_pos_emb.weight, std=0.05)
        self.cue_pool_proj = nn.Linear(lm_config.n_embd, 1, bias=False)
        self.val_pool_proj = nn.Linear(lm_config.n_embd, 1, bias=False)
        nn.init.zeros_(self.cue_pool_proj.weight)
        nn.init.zeros_(self.val_pool_proj.weight)
        # Training-only self-supervised value-span autoencoder probe:
        # - doc_pooled: 2 token slots -> hidden_dim (legacy compatibility)
        # - per_token: 1 token slot per KV entry -> hidden_dim (supervises EVERY emitted token!)
        self.val_recon_probe = nn.Linear(self.lattice_config.value_dim, 2 * lm_config.n_embd, bias=False)
        nn.init.normal_(self.val_recon_probe.weight, std=1.0 / math.sqrt(self.lattice_config.value_dim))
        self.tok_recon_probe: nn.Linear | None = (
            nn.Linear(self.lattice_config.value_dim, lm_config.n_embd, bias=False)
            if self.writer_mode == "per_token"
            else None
        )
        if self.tok_recon_probe is not None:
            nn.init.normal_(self.tok_recon_probe.weight, std=1.0 / math.sqrt(self.lattice_config.value_dim))

        target_layers = lm_config.upper_layers
        rich_k = self.num_queries * (1 + self.memory.num_levels + self.lattice_config.num_paths)
        max_slots = max(64, rich_k + self.exact_kv_top_k)
        # Remove hidden 256D channel bottleneck: allow full min(n_embd, value_dim) up to 768D when not specified!
        ctx_dim = (
            int(channel_context_dim)
            if channel_context_dim is not None
            else min(768, max(128, min(lm_config.n_embd, self.lattice_config.value_dim)))
        )

        # All 5 injection channels active simultaneously over ALL Q * (L + P) rich slots!
        self.kv_editor = KBKVEditor(
            hidden_dim=lm_config.n_embd,
            value_dim=self.lattice_config.value_dim,
            num_kv_heads=lm_config.n_kv_head,
            head_dim=lm_config.head_dim,
            target_layers=target_layers,
            num_kv_prefix_tokens=num_kv_prefix_tokens,
            context_dim=ctx_dim,
            max_slots=max_slots,
            init_gate=init_gate,
        )
        # Keep direct per-token fast-weight generator compact when ctx_dim is very wide (512-768D)
        lora_ctx = min(ctx_dim, 256) if self.hyper_lora_mode == "direct" else ctx_dim
        self.ffn_hyper_lora = KBFFNHyperLoRA(
            hidden_dim=lm_config.n_embd,
            value_dim=self.lattice_config.value_dim,
            target_layers=target_layers,
            rank=hyper_lora_rank,
            direct_rank=max(4, min(16, hyper_lora_rank // 2)),
            mode=self.hyper_lora_mode,
            context_dim=lora_ctx,
            max_slots=max_slots,
            init_gate=init_gate,
        )
        self.control_projector = KBControlProjector(
            hidden_dim=lm_config.n_embd,
            value_dim=self.lattice_config.value_dim,
            target_layers=target_layers,
            context_dim=ctx_dim,
            max_slots=max_slots,
            init_gate=init_gate,
        )
        # Match MTR init_gate with upstream channels (prevents 3x-gate logit short-circuit starving upstream channels!)
        self.memory_token_reader = KBMemoryTokenReader(
            hidden_dim=lm_config.n_embd,
            value_dim=self.lattice_config.value_dim,
            context_dim=ctx_dim,
            max_slots=max_slots,
            init_gate=init_gate,
        )

        # Warm-start slot priors toward the exact reconstructed full-lattice residual sum (slot 0 per query)
        # alongside cumulative curved-walk path facets, with query 0 prioritized at step 0 while all Q stay active.
        l_cnt = self.memory.num_levels
        p_cnt = self.lattice_config.num_paths
        per_q = 1 + l_cnt + p_cnt
        with torch.no_grad():
            for q_i in range(self.num_queries):
                sum_pos = q_i * per_q
                p_start = q_i * per_q + 1 + l_cnt
                p_end = min(max_slots, q_i * per_q + per_q)
                sum_bias = 2.0 if q_i == 0 else 0.8
                path_bias = 0.6 if q_i == 0 else 0.2
                if sum_pos < max_slots:
                    self.kv_editor.slot_attn_logits[:, sum_pos] = sum_bias
                    if self.kv_editor.prefix_slot_attn_logits is not None:
                        self.kv_editor.prefix_slot_attn_logits[:, :, sum_pos] = sum_bias
                    self.ffn_hyper_lora.slot_attn_logits[:, sum_pos] = sum_bias
                    self.control_projector.slot_attn_logits[:, sum_pos] = sum_bias
                    self.memory_token_reader.slot_attn_logits[sum_pos] = sum_bias
                if p_start < p_end:
                    self.kv_editor.slot_attn_logits[:, p_start:p_end] = path_bias
                    if self.kv_editor.prefix_slot_attn_logits is not None:
                        self.kv_editor.prefix_slot_attn_logits[:, :, p_start:p_end] = path_bias
                    self.ffn_hyper_lora.slot_attn_logits[:, p_start:p_end] = path_bias
                    self.control_projector.slot_attn_logits[:, p_start:p_end] = path_bias
                    self.memory_token_reader.slot_attn_logits[p_start:p_end] = path_bias

    def active_param_count(self) -> int:
        # Backbone + router + multi-query projector + 5 injection channels (excludes external lattice tables
        # and offline source_writer MLP which only runs at ingestion time).
        extra = (
            sum(p.numel() for p in self.memory.router.parameters())
            + sum(p.numel() for p in self.memory.walker.parameters())
            + self.memory.level_logits.numel()
            + sum(p.numel() for p in self.mq_projector.parameters())
            + sum(p.numel() for proj in self.stage_projectors for p in proj.parameters())
            + sum(p.numel() for p in self.kv_editor.parameters())
            + sum(p.numel() for p in self.ffn_hyper_lora.parameters())
            + sum(p.numel() for p in self.control_projector.parameters())
            + sum(p.numel() for p in self.memory_token_reader.parameters())
        )
        return super().active_param_count() + extra

    def stored_memory_param_count(self) -> int:
        return self.lattice_config.total_value_params()

    def extract_source_spans(
        self,
        doc_ids: torch.Tensor,  # (N, T_doc)
        cue_positions: torch.Tensor | None = None,  # (N,)
        end_positions: torch.Tensor | None = None,  # (N,)
        *,
        pad_id: int = 0,
        detach_backbone: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract span-pooled ``(h_cue, h_val)`` from lower backbone states of raw source documents."""
        if detach_backbone:
            with torch.no_grad():
                h_doc = self.backbone.encode_hidden(doc_ids)
        else:
            h_doc = self.backbone.encode_hidden(doc_ids)

        _, t_doc, _ = h_doc.shape
        dev = doc_ids.device
        pos_arange = torch.arange(t_doc, device=dev).unsqueeze(0)  # (1, T_doc)
        if end_positions is None:
            non_pad = (doc_ids != pad_id).long()
            lengths = non_pad.sum(dim=-1).clamp(min=2)
            end_pos = (lengths - 1).clamp(1, t_doc - 1)
        else:
            end_pos = end_positions.to(device=dev, dtype=torch.long).clamp(1, t_doc - 1)
        if cue_positions is None:
            cue_pos = (end_pos.float() * 0.60).long().clamp(1, t_doc - 2)
        else:
            cue_pos = cue_positions.to(device=dev, dtype=torch.long).clamp(1, t_doc - 2)

        cue_bool = (pos_arange >= 1) & (pos_arange <= cue_pos.unsqueeze(1))
        cue_scores = self.cue_pool_proj(rms_norm(h_doc)).squeeze(-1).float().masked_fill(~cue_bool, -1e9)
        cue_w = F.softmax(cue_scores, dim=-1)
        h_cue = (h_doc.float() * cue_w.unsqueeze(-1)).sum(dim=1)

        val_bool = (pos_arange > cue_pos.unsqueeze(1)) & (pos_arange <= end_pos.unsqueeze(1))
        rel_pos = (pos_arange - (cue_pos.unsqueeze(1) + 1)).clamp(0, self.val_span_pos_emb.num_embeddings - 1)
        h_val_tagged = h_doc.float() + self.val_span_pos_emb(rel_pos).float()
        val_scores = self.val_pool_proj(rms_norm(h_val_tagged.to(h_doc.dtype))).squeeze(-1).float().masked_fill(~val_bool, -1e9)
        val_w = F.softmax(val_scores, dim=-1)
        h_val = (h_val_tagged * val_w.unsqueeze(-1)).sum(dim=1)
        return h_cue.to(h_doc.dtype), h_val.to(h_doc.dtype)

    def encode_source_kv(
        self,
        doc_ids: torch.Tensor,  # (N, T_doc)
        cue_positions: torch.Tensor | None = None,  # (N,)
        end_positions: torch.Tensor | None = None,  # (N,)
        *,
        pad_id: int = 0,
        detach_backbone: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode raw source documents through lower backbone + ``LatticeSourceWriter`` -> ``(keys, vals)``."""
        h_cue, h_val = self.extract_source_spans(
            doc_ids, cue_positions, end_positions, pad_id=pad_id, detach_backbone=detach_backbone
        )
        return self.source_writer(h_cue, h_val, mq_projector=self.mq_projector)

    def encode_per_token_kv(
        self,
        doc_ids: torch.Tensor,  # (N, T_doc)
        cue_positions: torch.Tensor | None = None,  # (N,)
        end_positions: torch.Tensor | None = None,  # (N,)
        *,
        pad_id: int = 0,
        detach_backbone: bool = False,
        salience_top_k: int | None = None,
        num_chunks_per_seq: int = 1,
        use_suffix: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode raw docs/chunks into Chunky-style per-token causal KV entries.

        Returns ``(keys [N, E, Dk], vals [N, E, Dv], emit_mask [N, E], target_ids [N, E], salience [N, E])``.
        When ``use_suffix=True`` and ``num_chunks_per_seq > 1``, applies true Chunky-style reverse-causal
        suffix cross-chunk attention (chunk ``j`` sees chunks ``j..C-1``, never prefix ``0..j-1``).
        """
        if self.per_token_writer is None:
            raise RuntimeError("encode_per_token_kv requires NanoLatticeModel(..., writer_mode='per_token')")
        if self.share_backbone_writer:
            # Shared-parameter unified writer: NanoTransformer runs ALL layers for rich values,
            # while tapping exact query_layer states for ONE unified write/read key space!
            w_mode = "reverse_causal_suffix" if (use_suffix and num_chunks_per_seq > 1) else "bidir_chunk"
            end_l = self.lm_config.n_layer - 1
            ctx_w = torch.no_grad() if detach_backbone else torch.enable_grad()
            with ctx_w:
                h_key = self.backbone.encode_hidden(
                    doc_ids, attn_mode=w_mode, num_chunks_per_seq=num_chunks_per_seq, through_layer=self.lm_config.query_layer
                )
                h_doc = (
                    h_key
                    if end_l <= self.lm_config.query_layer
                    else self.backbone.encode_hidden(
                        doc_ids, attn_mode=w_mode, num_chunks_per_seq=num_chunks_per_seq, through_layer=end_l
                    )
                )
                tok_emb = rms_norm(self.backbone.wte(doc_ids))
        elif detach_backbone:
            with torch.no_grad():
                h_doc = self.backbone.encode_hidden(doc_ids)
                h_key = h_doc
                tok_emb = rms_norm(self.backbone.wte(doc_ids))
        else:
            h_doc = self.backbone.encode_hidden(doc_ids)
            h_key = h_doc
            tok_emb = rms_norm(self.backbone.wte(doc_ids))
        valid_mask = (doc_ids != pad_id) if pad_id >= 0 else torch.ones_like(doc_ids, dtype=torch.bool)
        top_k = self.kv_salience_top_k if salience_top_k is None else int(salience_top_k)
        return self.per_token_writer.emit(
            h_doc,
            doc_ids,
            valid_mask=valid_mask,
            cue_positions=cue_positions,
            end_positions=end_positions,
            mq_projector=self.mq_projector,
            h_key_override=h_key,
            salience_top_k=top_k,
            h_target_override=tok_emb,
            num_chunks_per_seq=num_chunks_per_seq,
            use_suffix=use_suffix,
        )

    def per_token_val_recon_loss(
        self,
        w_vals: torch.Tensor,  # (N, E, value_dim)
        target_ids: torch.Tensor,  # (N, E)
        emit_mask: torch.Tensor,  # (N, E) bool
    ) -> torch.Tensor:
        """All-position self-supervised value reconstruction: EVERY emitted KV value encodes ``doc[t+1]``."""
        if not bool(emit_mask.any().item()):
            return w_vals.new_zeros(())
        probe = self.tok_recon_probe if self.tok_recon_probe is not None else self.val_recon_probe
        v_flat = w_vals[emit_mask]  # (M, Dv)
        t_flat = target_ids[emit_mask].clamp(0, self.backbone.wte.weight.shape[0] - 1)  # (M,)
        pred_h = probe(v_flat.to(probe.weight.dtype))
        if pred_h.shape[-1] > self.lm_config.n_embd:
            pred_h = pred_h[..., : self.lm_config.n_embd]
        w_emb = F.normalize(self.backbone.wte.weight.float(), dim=-1, eps=1e-6)
        pred_u = F.normalize(pred_h.float(), dim=-1, eps=1e-6)
        logits = torch.matmul(pred_u, w_emb.T) * 12.0
        return F.cross_entropy(logits, t_flat)

    @torch.no_grad()
    def ingest_per_token_documents(
        self,
        doc_ids: torch.Tensor,
        cue_positions: torch.Tensor | None = None,
        end_positions: torch.Tensor | None = None,
        *,
        pad_id: int = 0,
        batch_size: int = 32,
        clear_first: bool = True,
        salience_top_k: int | None = None,
        target_memory: DifferentiableLatticeMemory | None = None,
        target_exact_bank: ExactKVBank | None = None,
    ) -> int:
        """2-pass streaming ingestion of per-token salient KV entries into the shared graded lattice."""
        mem = self.memory if target_memory is None else target_memory
        ex_bank = self.exact_kv_bank if target_memory is None else target_exact_bank
        was_training = self.training
        self.eval()
        total_entries = 0
        try:
            batches: list[tuple[torch.Tensor, torch.Tensor]] = []
            ex_t_list: list[torch.Tensor] = []
            ex_d_list: list[torch.Tensor] = []
            n_total = doc_ids.shape[0]
            dev = next(self.parameters()).device
            for start in range(0, n_total, batch_size):
                end = min(start + batch_size, n_total)
                b_ids = doc_ids[start:end].to(dev)
                b_cue = None if cue_positions is None else cue_positions[start:end].to(dev)
                b_end = None if end_positions is None else end_positions[start:end].to(dev)
                k_b, v_b, m_b, t_b, _ = self.encode_per_token_kv(
                    b_ids,
                    b_cue,
                    b_end,
                    pad_id=pad_id,
                    detach_backbone=True,
                    salience_top_k=salience_top_k,
                )
                d_b = torch.arange(start, end, device=dev, dtype=torch.long).unsqueeze(1).expand_as(m_b)
                valid_k = k_b[m_b]
                valid_v = v_b[m_b]
                if valid_k.shape[0] > 0:
                    batches.append((valid_k, valid_v))
                    ex_t_list.append(t_b[m_b])
                    ex_d_list.append(d_b[m_b])
                    total_entries += int(valid_k.shape[0])
            if batches:
                mem.write_two_pass(batches, clear_first=clear_first)
                if ex_bank is not None and self.exact_kv_top_k > 0:
                    all_ek = torch.cat([b[0] for b in batches], dim=0)
                    all_ev = torch.cat([b[1] for b in batches], dim=0)
                    all_et = torch.cat(ex_t_list, dim=0)
                    all_ed = torch.cat(ex_d_list, dim=0)
                    if clear_first or ex_bank.keys_u is None or ex_bank.vals is None:
                        ex_bank.set_entries(all_ek, all_ev, target_ids=all_et, doc_ids=all_ed)
                    else:
                        if ex_bank.doc_ids is not None and ex_bank.doc_ids.numel() > 0:
                            all_ed = all_ed + (int(ex_bank.doc_ids.max().item()) + 1)
                        ex_bank.append_entries(all_ek, all_ev, target_ids=all_et, doc_ids=all_ed)
            elif clear_first:
                mem.clear()
                if ex_bank is not None:
                    ex_bank.clear()
            return total_entries
        finally:
            if was_training:
                self.train()

    def value_span_recon_loss(
        self,
        w_vals: torch.Tensor,  # (N, Q, value_dim) or (N, value_dim)
        doc_ids: torch.Tensor,  # (N, T_doc)
        cue_positions: torch.Tensor,  # (N,)
    ) -> torch.Tensor:
        """Self-supervised loss ensuring ``LatticeSourceWriter`` preserves the first 2 tokens after ``cue_pos``."""
        v_base = w_vals[:, 0, :] if w_vals.ndim == 3 else w_vals  # (N, value_dim)
        n_docs, t_doc = doc_ids.shape
        dev = doc_ids.device
        row_idx = torch.arange(n_docs, device=dev)
        p0 = (cue_positions + 1).clamp(0, t_doc - 1)
        p1 = (cue_positions + 2).clamp(0, t_doc - 1)
        t0 = doc_ids[row_idx, p0]
        t1 = doc_ids[row_idx, p1]
        pred_h = self.val_recon_probe(v_base.to(self.val_recon_probe.weight.dtype)).view(
            n_docs, 2, self.lm_config.n_embd
        )
        # Project through backbone's unit-normalized embedding space (wte) so logits stay well-scaled!
        w_emb = F.normalize(self.backbone.wte.weight.float(), dim=-1, eps=1e-6)  # (V, D)
        pred_u = F.normalize(pred_h.float(), dim=-1, eps=1e-6)  # (N, 2, D)
        logits = torch.matmul(pred_u, w_emb.T) * 12.0  # (N, 2, V)
        return 0.5 * (F.cross_entropy(logits[:, 0, :], t0) + F.cross_entropy(logits[:, 1, :], t1))

    @torch.no_grad()
    def ingest_documents(
        self,
        doc_ids: torch.Tensor,
        cue_positions: torch.Tensor | None = None,
        end_positions: torch.Tensor | None = None,
        *,
        pad_id: int = 0,
        batch_size: int = 64,
        clear_first: bool = True,
        target_memory: DifferentiableLatticeMemory | None = None,
    ) -> None:
        """Pure raw-source 2-pass corpus ingestion into the shared graded lattice via ``write_two_pass``."""
        mem = self.memory if target_memory is None else target_memory
        was_training = self.training
        self.eval()
        try:
            batches: list[tuple[torch.Tensor, torch.Tensor]] = []
            n_total = doc_ids.shape[0]
            dev = next(self.parameters()).device
            for start in range(0, n_total, batch_size):
                end = min(start + batch_size, n_total)
                b_ids = doc_ids[start:end].to(dev)
                b_cue = None if cue_positions is None else cue_positions[start:end].to(dev)
                b_end = None if end_positions is None else end_positions[start:end].to(dev)
                k_b, v_b = self.encode_source_kv(b_ids, b_cue, b_end, pad_id=pad_id, detach_backbone=True)
                batches.append((k_b, v_b))
            mem.write_two_pass(batches, clear_first=clear_first)
        finally:
            if was_training:
                self.train()

    def build_episodic_state(
        self,
        doc_ids: torch.Tensor,
        cue_positions: torch.Tensor | None = None,
        end_positions: torch.Tensor | None = None,
        *,
        distractor_doc_ids: torch.Tensor | None = None,
        distractor_cue_positions: torch.Tensor | None = None,
        distractor_end_positions: torch.Tensor | None = None,
        pad_id: int = 0,
    ) -> LatticeMemoryState:
        """Build a differentiable episodic lattice state for end-to-end training of writer, router & 4 channels."""
        dev = doc_ids.device
        state = self.memory.blank_state(device=dev, dtype=torch.float32)
        if distractor_doc_ids is not None and distractor_doc_ids.numel() > 0:
            with torch.no_grad():
                dk, dv = self.encode_source_kv(
                    distractor_doc_ids, distractor_cue_positions, distractor_end_positions, pad_id=pad_id
                )
            state = self.memory.write_functional(dk, dv, state=state, differentiable=False)
        k_w, v_w = self.encode_source_kv(doc_ids, cue_positions, end_positions, pad_id=pad_id)
        return self.memory.write_functional(k_w, v_w, state=state, differentiable=True)

    def _build_kb_payload(
        self,
        h_mid: torch.Tensor,
        *,
        kb_dropout: float = 0.0,
        blank_kb: bool = False,
        swap_kb: bool = False,
        kb_state: LatticeMemoryState | None = None,
        sparse_leaves: list[tuple[int, torch.Tensor, torch.Tensor]] | None = None,
        sparse_overlay: SparseLatticeOverlay | None = None,
        direct_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        exact_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        disabled_channels: Sequence[str] | None = None,
        projector: MultiQueryLatticeProjector | UnifiedKeySpace | None = None,
        stage_idx: int = 0,
    ) -> tuple[KBInjectionPayload, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        bsz, seq_len, _ = h_mid.shape
        rich_k = self.num_queries * (1 + self.memory.num_levels + self.lattice_config.num_paths)
        off = frozenset(disabled_channels) if disabled_channels else frozenset()
        proj = self.mq_projector if projector is None else projector

        def _proj_q(x: torch.Tensor) -> torch.Tensor:
            if isinstance(proj, UnifiedKeySpace):
                return proj.encode_read_queries(x, stage_idx=stage_idx)
            return proj(rms_norm(x))

        if blank_kb:
            slots = h_mid.new_zeros((bsz, seq_len, rich_k, self.lattice_config.value_dim))
            scores = h_mid.new_zeros((bsz, seq_len, rich_k), dtype=torch.float32)
            aux_loss = h_mid.new_zeros((), dtype=torch.float32)
            conf = scores.mean(dim=-1)
            multi_q_out: torch.Tensor | None = None
        elif direct_kv is not None:
            # Direct differentiable KV attention for reverse-causal suffix hindsight training:
            # bypasses the lattice router so ALL generated suffix encodings enter downstream
            # attention directly with exact linear cosine scores `0.5 * (cos(q, k) + 1.0)`.
            k_mem, v_mem = direct_kv
            multi_q = _proj_q(h_mid)  # (B, T, Q, key_dim)
            multi_q_out = multi_q
            n_mem = int(k_mem.shape[0])
            if n_mem == 0:
                slots = h_mid.new_zeros((bsz, seq_len, 1, self.lattice_config.value_dim))
                scores = h_mid.new_zeros((bsz, seq_len, 1), dtype=torch.float32)
            else:
                q_norm = F.normalize(multi_q.float(), dim=-1, eps=1e-6)  # (B, T, Q, D_k)
                k_norm = F.normalize(k_mem.float(), dim=-1, eps=1e-6)  # (N, D_k)
                # Max-pool exact cosine across Q query heads so every memory entry's best-matching
                # query head provides direct keyspace gradients into both `proj` and the writer.
                cos_q = torch.einsum("btqd,nd->btqn", q_norm, k_norm)  # (B, T, Q, N)
                cos_max = cos_q.amax(dim=-2)  # (B, T, N)
                scores_all = 0.5 * (cos_max + 1.0)
                max_slots = max(rich_k, 128)
                if n_mem <= max_slots:
                    scores = scores_all
                    slots = (
                        v_mem.to(device=h_mid.device, dtype=h_mid.dtype)
                        .view(1, 1, n_mem, self.lattice_config.value_dim)
                        .expand(bsz, seq_len, n_mem, self.lattice_config.value_dim)
                    )
                else:
                    top_idx = torch.topk(scores_all.detach(), k=max_slots, dim=-1).indices
                    scores = scores_all.gather(-1, top_idx)
                    flat_v = v_mem.to(device=h_mid.device, dtype=h_mid.dtype)
                    slots = flat_v.index_select(0, top_idx.reshape(-1)).view(
                        bsz, seq_len, max_slots, self.lattice_config.value_dim
                    )
            aux_loss = (
                0.5 * proj.diversity_loss(multi_q)
                if self.training
                else h_mid.new_zeros((), dtype=torch.float32)
            )
            if swap_kb:
                if bsz > 1:
                    slots = torch.roll(slots, shifts=1, dims=0)
                    scores = torch.roll(scores, shifts=1, dims=0)
                elif seq_len > 1:
                    slots = torch.flip(slots, dims=[1])
                    scores = torch.flip(scores, dims=[1])
            if kb_dropout > 0.0 and self.training:
                keep_mask = (torch.rand_like(scores) >= float(kb_dropout)).float()
                slots = slots * keep_mask.unsqueeze(-1).to(slots.dtype)
                scores = scores * keep_mask
            conf = scores.mean(dim=-1)
        else:
            multi_q = _proj_q(h_mid)  # (B, T, Q, key_dim)
            multi_q_out = multi_q
            bank = self.memory.retrieve_multi_query_bank(
                multi_q,
                mode="rich_sum",
                state=kb_state,
                sparse_leaves=sparse_leaves,
                sparse_overlay=sparse_overlay,
            )
            slots = bank.shared_payloads  # (B, T, Q*(1+L+P), value_dim)
            scores = bank.scores.float()  # (B, T, Q*(1+L+P))

            # Speed-2 collision-free exact content-addressable KV lookup fused directly alongside
            # the graded lattice bank (verbatim rare token / entity / API / SQL recall + zero collisions!).
            if self.exact_kv_top_k > 0:
                ex_hit = self.exact_kv_bank.lookup(multi_q, self.exact_kv_top_k, extra_kv=exact_kv)
                if ex_hit is not None:
                    ex_slots, ex_scores = ex_hit
                    slots = torch.cat((slots, ex_slots.to(dtype=slots.dtype)), dim=-2)
                    scores = torch.cat((scores, ex_scores.to(dtype=scores.dtype)), dim=-1)

            # Router balance + path separation + cross-key separation + multi-query orthogonality (train-only!)
            if self.training:
                flat_q = multi_q.reshape(-1, self.lattice_config.key_dim)
                if flat_q.shape[0] > 512:
                    flat_q = flat_q[:512]
                walks = self.memory.router(flat_q)
                aux_loss = self.memory.router.diversity_and_balance_loss(walks) + 0.5 * proj.diversity_loss(
                    multi_q
                )
            else:
                aux_loss = h_mid.new_zeros((), dtype=torch.float32)

            if swap_kb:
                if bsz > 1:
                    slots = torch.roll(slots, shifts=1, dims=0)
                    scores = torch.roll(scores, shifts=1, dims=0)
                elif seq_len > 1:
                    slots = torch.flip(slots, dims=[1])
                    scores = torch.flip(scores, dims=[1])

            if kb_dropout > 0.0 and self.training:
                keep_mask = (torch.rand_like(scores) >= float(kb_dropout)).float()
                slots = slots * keep_mask.unsqueeze(-1).to(slots.dtype)
                scores = scores * keep_mask

            conf = scores.mean(dim=-1)

        # Independent per-channel dropout during training (Chunky M5a lesson!):
        # prevents last-mile MTR from cannibalizing prefix_kv, kv_edits, ffn_hyperlora, & control_vectors!
        use_kv_edits = "kv_edits" not in off
        use_prefix_kv = "prefix_kv" not in off
        use_ffn_lora = "ffn_hyperlora" not in off
        use_control = "control_vectors" not in off
        use_mtr = "memory_token_reader" not in off
        if self.training and not blank_kb and self.channel_dropout_prob > 0.0:
            active_names = [
                n for n, flag in (
                    ("prefix_kv", use_prefix_kv),
                    ("kv_edits", use_kv_edits),
                    ("ffn_hyperlora", use_ffn_lora),
                    ("control_vectors", use_control),
                    ("memory_token_reader", use_mtr),
                ) if flag
            ]
            if len(active_names) >= 2:
                kept = [n for n in active_names if float(torch.rand((), device=h_mid.device).item()) >= self.channel_dropout_prob]
                if not kept:
                    # Never drop all channels simultaneously on a non-blank step
                    kept = [active_names[int(torch.randint(0, len(active_names), (1,), device=h_mid.device).item())]]
                kept_set = set(kept)
                use_prefix_kv = use_prefix_kv and ("prefix_kv" in kept_set)
                use_kv_edits = use_kv_edits and ("kv_edits" in kept_set)
                use_ffn_lora = use_ffn_lora and ("ffn_hyperlora" in kept_set)
                use_control = use_control and ("control_vectors" in kept_set)
                use_mtr = use_mtr and ("memory_token_reader" in kept_set)
        slots_b = _soft_rms_bound(slots) if (use_kv_edits or use_prefix_kv or use_ffn_lora or use_control or use_mtr) else slots

        if use_kv_edits or use_prefix_kv:
            delta_k, delta_v, prefix_k, prefix_v, prefix_sink = self.kv_editor(slots_b, scores, h_mid, pre_bounded=True)
            if not use_kv_edits:
                delta_k, delta_v = {}, {}
            if not use_prefix_kv:
                prefix_k, prefix_v, prefix_sink = {}, {}, {}
        else:
            delta_k, delta_v, prefix_k, prefix_v, prefix_sink = {}, {}, {}, {}, {}

        if use_ffn_lora:
            lora_cores = self.ffn_hyper_lora.build_layer_fn(slots_b, scores, h_mid, pre_bounded=True)

            def ffn_lora_cb(layer_idx: int, x_norm: torch.Tensor) -> torch.Tensor | None:
                return self.ffn_hyper_lora.apply_layer(layer_idx, x_norm, lora_cores)
        else:
            lora_cores = {}
            ffn_lora_cb = None

        control_deltas = self.control_projector(slots_b, scores, h_mid, pre_bounded=True) if use_control else {}

        mtr_diag_holder: list[torch.Tensor] = []
        if use_mtr:
            mtr_k, mtr_v = self.memory_token_reader.prepare_kv(slots_b, pre_bounded=True)

            def mtr_cb(h_final: torch.Tensor, pre_logits: torch.Tensor) -> torch.Tensor | None:
                d_mtr = self.memory_token_reader.apply(h_final, pre_logits, mtr_k, mtr_v, scores)
                mtr_diag_holder.append(d_mtr.detach().float().abs().max())
                return d_mtr
        else:
            mtr_cb = None

        payload = KBInjectionPayload(
            prefix_k=prefix_k,
            prefix_v=prefix_v,
            prefix_sink_logit=prefix_sink,
            delta_k=delta_k,
            delta_v=delta_v,
            ffn_hyper_lora_fn=ffn_lora_cb,
            control_deltas=control_deltas,
            mtr_fn=mtr_cb,
        )
        diag: dict[str, Any] = {
            "prefix_norm": sum(v.detach().float().abs().max() for v in prefix_v.values())
            if prefix_v
            else h_mid.new_zeros(()),
            "kv_delta_norm": sum(v.detach().float().abs().max() for v in delta_v.values())
            if delta_v
            else h_mid.new_zeros(()),
            "lora_core_norm": sum(
                (c[0].detach().float().abs().max() * c[1].detach().float().abs().max() / math.sqrt(float(self.lm_config.n_embd * max(1, self.ffn_hyper_lora.rank))))
                if isinstance(c, tuple)
                else c.detach().float().abs().max()
                for c in lora_cores.values()
            )
            if lora_cores
            else h_mid.new_zeros(()),
            "control_norm": sum(c.detach().float().abs().max() for c in control_deltas.values())
            if control_deltas
            else h_mid.new_zeros(()),
            "_mtr_holder": mtr_diag_holder,
        }
        if multi_q_out is not None:
            diag["multi_q"] = multi_q_out
        return payload, aux_loss, conf, diag

    def forward_prefix_bidir(
        self,
        input_ids: torch.Tensor,
        prefix_len: int,
        *,
        inputs_embeds: torch.Tensor | None = None,
        kb_dropout: float = 0.0,
        blank_kb: bool = False,
        sparse_overlay: SparseLatticeOverlay | None = None,
        direct_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        exact_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        disabled_channels: Sequence[str] | None = None,
    ) -> ModelOutput:
        """Hybrid causal-prefix + bidirectional simultaneous draft block with ALL 5 KB channels active."""
        aux_holder: list[torch.Tensor] = []
        conf_holder: list[torch.Tensor] = []
        diag_holder: list[dict[str, Any]] = []

        def hook(h_mid: torch.Tensor, _ids: torch.Tensor) -> KBInjectionPayload:
            payload, aux, conf, diag = self._build_kb_payload(
                h_mid,
                kb_dropout=kb_dropout,
                blank_kb=blank_kb,
                sparse_overlay=sparse_overlay,
                direct_kv=direct_kv,
                exact_kv=exact_kv,
                disabled_channels=disabled_channels,
            )
            aux_holder.append(aux)
            conf_holder.append(conf)
            diag_holder.append(diag)
            return payload

        stage_hooks: dict[int, Callable[[torch.Tensor, torch.Tensor], KBInjectionPayload | None]] | None = None
        if self.stage_after_layers:
            stage_hooks = {}
            for s_idx, after_layer in enumerate(self.stage_after_layers):

                def _make_pb_stage(st_id: int) -> Callable[[torch.Tensor, torch.Tensor], KBInjectionPayload]:
                    def _hook_s(h_s: torch.Tensor, _ids: torch.Tensor) -> KBInjectionPayload:
                        payload_s, aux_s, conf_s, diag_s = self._build_kb_payload(
                            h_s,
                            kb_dropout=kb_dropout,
                            blank_kb=blank_kb,
                            sparse_overlay=sparse_overlay,
                            direct_kv=direct_kv,
                            exact_kv=exact_kv,
                            disabled_channels=disabled_channels,
                            stage_idx=st_id,
                        )
                        aux_holder.append(aux_s)
                        conf_holder.append(conf_s)
                        diag_holder.append(diag_s)
                        return payload_s

                    return _hook_s

                stage_hooks[after_layer] = _make_pb_stage(s_idx + 1)

        logits = self.backbone(
            input_ids,
            inputs_embeds=inputs_embeds,
            split_hook=hook,
            stage_hooks=stage_hooks,
            attn_mode="prefix_bidir",
            prefix_len=int(prefix_len),
        )
        aux_out = sum(aux_holder) / float(len(aux_holder)) if aux_holder else logits.new_zeros(())
        conf_out = sum(conf_holder) / float(len(conf_holder)) if conf_holder else None
        extras: dict[str, Any] = diag_holder[0] if diag_holder else {}
        return ModelOutput(logits=logits, loss=None, aux_loss=aux_out, confidence=conf_out, extras=extras)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        kb_dropout: float = 0.0,
        blank_kb: bool = False,
        swap_kb: bool = False,
        kb_state: LatticeMemoryState | None = None,
        sparse_leaves: list[tuple[int, torch.Tensor, torch.Tensor]] | None = None,
        sparse_overlay: SparseLatticeOverlay | None = None,
        direct_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        exact_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        disabled_channels: Sequence[str] | None = None,
    ) -> ModelOutput:
        aux_holder: list[torch.Tensor] = []
        conf_holder: list[torch.Tensor] = []
        diag_holder: list[dict[str, Any]] = []

        def hook(h_mid: torch.Tensor, _ids: torch.Tensor) -> KBInjectionPayload:
            payload, aux, conf, diag = self._build_kb_payload(
                h_mid,
                kb_dropout=kb_dropout,
                blank_kb=blank_kb,
                swap_kb=swap_kb,
                kb_state=kb_state,
                sparse_leaves=sparse_leaves,
                sparse_overlay=sparse_overlay,
                direct_kv=direct_kv,
                exact_kv=exact_kv,
                disabled_channels=disabled_channels,
            )
            aux_holder.append(aux)
            conf_holder.append(conf)
            diag_holder.append(diag)
            return payload

        stage_hooks: dict[int, Callable[[torch.Tensor, torch.Tensor], KBInjectionPayload | None]] | None = None
        if self.stage_after_layers:
            stage_hooks = {}
            for s_idx, after_layer in enumerate(self.stage_after_layers):

                def _make_stage_hook(st_id: int) -> Callable[[torch.Tensor, torch.Tensor], KBInjectionPayload]:
                    def _hook_s(h_s: torch.Tensor, _ids: torch.Tensor) -> KBInjectionPayload:
                        payload_s, aux_s, conf_s, diag_s = self._build_kb_payload(
                            h_s,
                            kb_dropout=kb_dropout,
                            blank_kb=blank_kb,
                            swap_kb=swap_kb,
                            kb_state=kb_state,
                            sparse_leaves=sparse_leaves,
                            sparse_overlay=sparse_overlay,
                            direct_kv=direct_kv,
                            exact_kv=exact_kv,
                            disabled_channels=disabled_channels,
                            stage_idx=st_id,
                        )
                        aux_holder.append(aux_s)
                        conf_holder.append(conf_s)
                        diag_holder.append(diag_s)
                        return payload_s

                    return _hook_s

                stage_hooks[after_layer] = _make_stage_hook(s_idx + 1)

        logits = self.backbone(input_ids, split_hook=hook, stage_hooks=stage_hooks)
        loss = self.compute_loss(logits, targets)
        extras: dict[str, Any] = {}
        if diag_holder:
            raw_d = diag_holder[0]
            mtr_h = raw_d.pop("_mtr_holder", [])
            if len(diag_holder) > 1:
                for st_i, raw_di in enumerate(diag_holder[1:], start=2):
                    mtr_hi = raw_di.pop("_mtr_holder", [])
                    if mtr_hi:
                        mtr_h = mtr_hi
                    if "multi_q" in raw_di:
                        raw_d[f"multi_q_stage{st_i}"] = raw_di["multi_q"]
                    for k_n in ("prefix_norm", "kv_delta_norm", "lora_core_norm", "control_norm"):
                        if k_n in raw_d and k_n in raw_di:
                            raw_d[k_n] = torch.maximum(raw_d[k_n], raw_di[k_n])
            raw_d["mtr_norm"] = mtr_h[0] if mtr_h else logits.new_zeros(())
            extras = raw_d
        aux_out = sum(aux_holder) / float(len(aux_holder)) if aux_holder else logits.new_zeros(())
        conf_out = sum(conf_holder) / float(len(conf_holder)) if conf_holder else None
        return ModelOutput(
            logits=logits,
            loss=loss,
            aux_loss=aux_out,
            confidence=conf_out,
            extras=extras,
        )
