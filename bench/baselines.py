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
    LatticeConfig,
    LatticeMemoryState,
    MultiQueryLatticeProjector,
    SparseLatticeOverlay,
)

__all__ = [
    "ModelOutput",
    "BaseBenchModel",
    "NoKBModel",
    "EngramBaseline",
    "ProductKeyBaseline",
    "LatticeSourceWriter",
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
    """Differentiable cross-attention over all ``S = Q * (L + P)`` slots with note-count sink normalization.

    Preserves exact ``0 -> 0`` blank-memory abstention whenever ``scores <= 0`` everywhere.
    """
    q_f = q.float()
    k_f = k_s.float()
    v_f = v_s.float()
    scores_f = scores.float()
    inv_sqrt_d = float(q_f.shape[-1]) ** -0.5

    if q_f.ndim == k_f.ndim:
        # Multi-query mode: q is (..., M, D), k_s/v_s are (..., S, D)
        logits = torch.einsum("...md,...sd->...ms", q_f, k_f) * inv_sqrt_d
        logits = logits + slot_prior.float() + score_scale.float() * scores_f.unsqueeze(-2)
        active = scores_f.unsqueeze(-2) > 0.0
        any_active = active.any(dim=-1, keepdim=True)
        n_active = active.float().sum(dim=-1, keepdim=True)
        masked_logits = logits.masked_fill(~active, -1e9)
        # Note-count sink normalization: bounded virtual sink scales gently with log1p(n_active)
        # while active weights renormalize by peak slot confidence (exact 0 -> 0 on blank KB!).
        sink_bias = sink_logit.float().clamp(-3.0, 0.5).reshape(1)
        sink_col = (sink_bias - 0.25 * torch.log1p(n_active)).expand(*masked_logits.shape[:-1], 1)
        attn_w = F.softmax(torch.cat([masked_logits, sink_col], dim=-1), dim=-1)[..., :-1]
        slot_conf = scores_f.clamp(0.0, 1.0).unsqueeze(-2)
        weighted = torch.where(any_active, attn_w * slot_conf, torch.zeros_like(attn_w))
        denom = weighted.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        peak_conf = slot_conf.amax(dim=-1, keepdim=True)
        eff_w = torch.where(any_active, (weighted / denom) * peak_conf, torch.zeros_like(weighted))
        return _soft_rms_bound(torch.einsum("...ms,...sd->...md", eff_w, v_f))

    # Single-query mode: q is (..., D), k_s/v_s are (..., S, D)
    logits = (q_f.unsqueeze(-2) * k_f).sum(dim=-1) * inv_sqrt_d
    logits = logits + slot_prior.float() + score_scale.float() * scores_f
    active = scores_f > 0.0
    any_active = active.any(dim=-1, keepdim=True)
    n_active = active.float().sum(dim=-1, keepdim=True)
    masked_logits = logits.masked_fill(~active, -1e9)
    sink_bias = sink_logit.float().clamp(-3.0, 0.5).reshape(1)
    sink_col = (sink_bias - 0.25 * torch.log1p(n_active)).expand(*masked_logits.shape[:-1], 1)
    attn_w = F.softmax(torch.cat([masked_logits, sink_col], dim=-1), dim=-1)[..., :-1]
    slot_conf = scores_f.clamp(0.0, 1.0)
    weighted = torch.where(any_active, attn_w * slot_conf, torch.zeros_like(attn_w))
    denom = weighted.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    peak_conf = slot_conf.amax(dim=-1, keepdim=True)
    eff_w = torch.where(any_active, (weighted / denom) * peak_conf, torch.zeros_like(weighted))
    return _soft_rms_bound((eff_w.unsqueeze(-1) * v_f).sum(dim=-2))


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
        self.score_scale = nn.Parameter(torch.full((1,), 0.25, dtype=torch.float32))
        self.slot_sink_logit = nn.Parameter(torch.full((1,), -2.0, dtype=torch.float32))

        kv_out_dim = 2 * self.num_kv_heads * self.head_dim
        proj_std = 1.0 / math.sqrt(self.context_dim)
        self.kv_projs = nn.ModuleDict()
        for layer_idx in self.target_layers:
            proj = nn.Linear(self.context_dim, kv_out_dim, bias=False)
            nn.init.normal_(proj.weight, std=proj_std, generator=gen)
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
                nn.init.normal_(pproj.weight, std=proj_std, generator=gen)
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
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        lead_shape = hidden.shape[:-1]
        k_slots = int(slots.shape[-2])
        out_dt = hidden.dtype if hidden.is_floating_point() else torch.float32
        w_dt = self.q_proj.weight.dtype

        q_base = self.q_proj(rms_norm(hidden).to(w_dt))
        s_bounded = _soft_rms_bound(slots).to(w_dt)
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
            delta_k[layer_idx] = (rk.float() * self._gate(self.kv_gate_k[s_i])).to(out_dt)
            delta_v[layer_idx] = (rv.float() * self._gate(self.kv_gate_v[s_i])).to(out_dt)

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
                prefix_k[layer_idx] = (rpk.float() * self._gate(self.prefix_gate_k[s_i])).to(out_dt)
                prefix_v[layer_idx] = (rpv.float() * self._gate(self.prefix_gate_v[s_i])).to(out_dt)
                prefix_sink[layer_idx] = self.prefix_sink_logits[s_i]

        return delta_k, delta_v, prefix_k, prefix_v, prefix_sink


class KBFFNHyperLoRA(nn.Module):
    """Channel 3: Dynamic upper-layer FFN HyperLoRA (rank 16-32) generated from the rich lattice bank.

    For each upper layer ``l``, cross-attends over all ``S = Q * (L + P)`` lattice slots to synthesize
    a per-token rank-``r`` linear operator ``M(ctx) in R^{r x r}`` sandwiched between learned bases
    ``W_down in R^{D x r}`` and ``W_up in R^{r x D}`` (exact ``0 -> 0`` on blank KB!).
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        value_dim: int,
        target_layers: Sequence[int],
        rank: int = 16,
        context_dim: int = 128,
        max_slots: int = 128,
        max_gate_scale: float = 1.5,
        init_gate: float = 0.25,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.value_dim = int(value_dim)
        self.target_layers = tuple(sorted(set(int(i) for i in target_layers)))
        self._layer_to_slot = {idx: s for s, idx in enumerate(self.target_layers)}
        self.num_layers = len(self.target_layers)
        self.rank = max(4, int(rank))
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
        self.score_scale = nn.Parameter(torch.full((1,), 0.25, dtype=torch.float32))
        self.slot_sink_logit = nn.Parameter(torch.full((1,), -2.0, dtype=torch.float32))

        self.w_down = nn.ModuleDict()
        self.w_up = nn.ModuleDict()
        self.core_gen = nn.ModuleDict()
        for layer_idx in self.target_layers:
            key = str(layer_idx)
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
    ) -> dict[int, torch.Tensor]:
        """Precompute per-layer dynamic rank-r core matrices ``cores[layer]: (B, T, r, r)``."""
        lead_shape = hidden.shape[:-1]
        k_slots = int(slots.shape[-2])
        w_dt = self.q_proj.weight.dtype
        q_base = self.q_proj(rms_norm(hidden).to(w_dt))
        s_bounded = _soft_rms_bound(slots).to(w_dt)
        k_s = self.k_proj(s_bounded)
        v_s = self.v_proj(s_bounded)

        cores: dict[int, torch.Tensor] = {}
        for layer_idx in self.target_layers:
            s_i = self._layer_to_slot[layer_idx]
            key = str(layer_idx)
            prior = _slice_slot_prior(self.slot_attn_logits[s_i], k_slots)
            ctx = _cross_attend_rich_slots(q_base, k_s, v_s, scores, prior, self.score_scale, self.slot_sink_logit)
            raw_core = self.core_gen[key](ctx.to(self.core_gen[key].weight.dtype))
            cores[layer_idx] = raw_core.view(*lead_shape, self.rank, self.rank)
        return cores

    def apply_layer(
        self, layer_idx: int, x_norm: torch.Tensor, cores: dict[int, torch.Tensor]
    ) -> torch.Tensor | None:
        core = cores.get(layer_idx)
        if core is None:
            return None
        key = str(layer_idx)
        s_i = self._layer_to_slot[layer_idx]
        gate = self.max_gate_scale * torch.tanh(self.lora_gates[s_i].float())
        z = self.w_down[key](x_norm)  # (B, T, r)
        z_mod = torch.einsum("btr,btrs->bts", z.float(), core.float()).to(dtype=z.dtype)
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
        self.score_scale = nn.Parameter(torch.full((1,), 0.25, dtype=torch.float32))
        self.slot_sink_logit = nn.Parameter(torch.full((1,), -2.0, dtype=torch.float32))

        proj_std = 1.0 / math.sqrt(self.context_dim)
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
    ) -> dict[int, torch.Tensor]:
        k_slots = int(slots.shape[-2])
        out_dt = hidden.dtype if hidden.is_floating_point() else torch.float32
        w_dt = self.q_proj.weight.dtype

        q_base = self.q_proj(rms_norm(hidden).to(w_dt))
        s_bounded = _soft_rms_bound(slots).to(w_dt)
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
        nn.init.normal_(self.out_proj.weight, std=1.0 / math.sqrt(self.context_dim), generator=gen)

        self.slot_attn_logits = nn.Parameter(torch.zeros(self.max_slots, dtype=torch.float32))
        self.score_scale = nn.Parameter(torch.full((1,), 0.25, dtype=torch.float32))
        self.slot_sink_logit = nn.Parameter(torch.full((1,), -2.0, dtype=torch.float32))
        self.entropy_threshold = nn.Parameter(torch.tensor(float(entropy_threshold), dtype=torch.float32))
        raw_init = (
            math.atanh(max(-0.95, min(0.95, float(init_gate) / max(self.max_gate_scale, 1e-6))))
            if init_gate != 0.0
            else 0.0
        )
        self.mtr_gate = nn.Parameter(torch.tensor(raw_init, dtype=torch.float32))

    def prepare_kv(self, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w_dt = self.k_proj.weight.dtype
        s_bounded = _soft_rms_bound(slots).to(w_dt)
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
        channel_context_dim: int | None = None,
        init_gate: float = 0.25,
        num_read_stages: int = 1,
        seed: int = 0,
    ) -> None:
        super().__init__(lm_config)
        self.num_read_stages = max(1, min(2, int(num_read_stages)))
        self.lattice_config = lattice_config or LatticeConfig(
            key_dim=min(128, lm_config.n_embd),
            value_dim=min(128, lm_config.n_embd),
            simplex_dim=16,
            num_paths=8,
            dyadic_depths=(2, 3, 4, 5, 6),
            router_hidden_dim=min(512, max(256, lm_config.n_embd * 2)),
            router_num_layers=2,
            state_conditioned_router=True,
            dtype="bfloat16",
            seed=seed,
        )
        self.memory = DifferentiableLatticeMemory(self.lattice_config)
        self.num_queries = max(1, int(num_queries))
        self.mq_projector = MultiQueryLatticeProjector(
            lm_config.n_embd,
            self.lattice_config.key_dim,
            num_queries=self.num_queries,
            seed=seed,
        )
        # Optional Stage-2 iterative KB re-query projector (read -> mid-layers think -> re-query lattice!)
        upper = lm_config.upper_layers
        if self.num_read_stages >= 2 and len(upper) >= 2:
            self.stage2_after_layer: int | None = upper[len(upper) // 2 - 1]
            self.mq_projector_stage2: MultiQueryLatticeProjector | None = MultiQueryLatticeProjector(
                lm_config.n_embd,
                self.lattice_config.key_dim,
                num_queries=self.num_queries,
                seed=seed + 7919,
            )
        else:
            self.stage2_after_layer = None
            self.mq_projector_stage2 = None
        self.source_writer = LatticeSourceWriter(
            hidden_dim=lm_config.n_embd,
            key_dim=self.lattice_config.key_dim,
            value_dim=self.lattice_config.value_dim,
            num_queries=1,
            seed=seed + 101,
        )
        # Position-aware offset embedding + learned salience pooling for value-span tokens
        self.val_span_pos_emb = nn.Embedding(32, lm_config.n_embd)
        nn.init.normal_(self.val_span_pos_emb.weight, std=0.05)
        self.cue_pool_proj = nn.Linear(lm_config.n_embd, 1, bias=False)
        self.val_pool_proj = nn.Linear(lm_config.n_embd, 1, bias=False)
        nn.init.zeros_(self.cue_pool_proj.weight)
        nn.init.zeros_(self.val_pool_proj.weight)
        # Training-only self-supervised value-span autoencoder probe (2 token slots -> hidden_dim,
        # never used at inference — teaches LatticeSourceWriter to preserve raw value tokens losslessly!)
        self.val_recon_probe = nn.Linear(self.lattice_config.value_dim, 2 * lm_config.n_embd, bias=False)
        nn.init.normal_(self.val_recon_probe.weight, std=1.0 / math.sqrt(self.lattice_config.value_dim))

        target_layers = lm_config.upper_layers
        rich_k = self.num_queries * (1 + self.memory.num_levels + self.lattice_config.num_paths)
        max_slots = max(64, rich_k)
        ctx_dim = (
            int(channel_context_dim)
            if channel_context_dim is not None
            else min(256, max(128, min(lm_config.n_embd, self.lattice_config.value_dim)))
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
        self.ffn_hyper_lora = KBFFNHyperLoRA(
            hidden_dim=lm_config.n_embd,
            value_dim=self.lattice_config.value_dim,
            target_layers=target_layers,
            rank=hyper_lora_rank,
            context_dim=ctx_dim,
            max_slots=max_slots,
            init_gate=init_gate,
        )
        self.control_projector = KBControlProjector(
            hidden_dim=lm_config.n_embd,
            value_dim=self.lattice_config.value_dim,
            target_layers=target_layers,
            context_dim=ctx_dim,
            max_slots=max_slots,
            init_gate=init_gate * 1.5,
        )
        self.memory_token_reader = KBMemoryTokenReader(
            hidden_dim=lm_config.n_embd,
            value_dim=self.lattice_config.value_dim,
            context_dim=ctx_dim,
            max_slots=max_slots,
            init_gate=max(0.50, init_gate * 3.0),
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
            + self.memory.level_logits.numel()
            + sum(p.numel() for p in self.mq_projector.parameters())
            + (sum(p.numel() for p in self.mq_projector_stage2.parameters()) if self.mq_projector_stage2 is not None else 0)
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
        disabled_channels: Sequence[str] | None = None,
        projector: MultiQueryLatticeProjector | None = None,
    ) -> tuple[KBInjectionPayload, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        bsz, seq_len, _ = h_mid.shape
        rich_k = self.num_queries * (1 + self.memory.num_levels + self.lattice_config.num_paths)
        off = frozenset(disabled_channels) if disabled_channels else frozenset()
        proj = self.mq_projector if projector is None else projector

        if blank_kb:
            slots = h_mid.new_zeros((bsz, seq_len, rich_k, self.lattice_config.value_dim))
            scores = h_mid.new_zeros((bsz, seq_len, rich_k), dtype=torch.float32)
            aux_loss = h_mid.new_zeros((), dtype=torch.float32)
            conf = scores.mean(dim=-1)
            multi_q_out: torch.Tensor | None = None
        else:
            multi_q = proj(rms_norm(h_mid))  # (B, T, Q, key_dim)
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

        # Compute ALL 5 injection channels from the exact same rich Q*(L+P) lattice bank!
        use_kv_edits = "kv_edits" not in off
        use_prefix_kv = "prefix_kv" not in off
        use_ffn_lora = "ffn_hyperlora" not in off
        use_control = "control_vectors" not in off
        use_mtr = "memory_token_reader" not in off

        if use_kv_edits or use_prefix_kv:
            delta_k, delta_v, prefix_k, prefix_v, prefix_sink = self.kv_editor(slots, scores, h_mid)
            if not use_kv_edits:
                delta_k, delta_v = {}, {}
            if not use_prefix_kv:
                prefix_k, prefix_v, prefix_sink = {}, {}, {}
        else:
            delta_k, delta_v, prefix_k, prefix_v, prefix_sink = {}, {}, {}, {}, {}

        if use_ffn_lora:
            lora_cores = self.ffn_hyper_lora.build_layer_fn(slots, scores, h_mid)

            def ffn_lora_cb(layer_idx: int, x_norm: torch.Tensor) -> torch.Tensor | None:
                return self.ffn_hyper_lora.apply_layer(layer_idx, x_norm, lora_cores)
        else:
            lora_cores = {}
            ffn_lora_cb = None

        control_deltas = self.control_projector(slots, scores, h_mid) if use_control else {}

        mtr_diag_holder: list[torch.Tensor] = []
        if use_mtr:
            mtr_k, mtr_v = self.memory_token_reader.prepare_kv(slots)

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
            "lora_core_norm": sum(c.detach().float().abs().max() for c in lora_cores.values())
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
                disabled_channels=disabled_channels,
            )
            aux_holder.append(aux)
            conf_holder.append(conf)
            diag_holder.append(diag)
            return payload

        stage_hooks: dict[int, Callable[[torch.Tensor, torch.Tensor], KBInjectionPayload | None]] | None = None
        if self.stage2_after_layer is not None and self.mq_projector_stage2 is not None:
            proj2 = self.mq_projector_stage2

            def hook_stage2(h_s2: torch.Tensor, _ids: torch.Tensor) -> KBInjectionPayload:
                payload2, aux2, conf2, diag2 = self._build_kb_payload(
                    h_s2,
                    kb_dropout=kb_dropout,
                    blank_kb=blank_kb,
                    swap_kb=swap_kb,
                    kb_state=kb_state,
                    sparse_leaves=sparse_leaves,
                    sparse_overlay=sparse_overlay,
                    disabled_channels=disabled_channels,
                    projector=proj2,
                )
                aux_holder.append(aux2)
                conf_holder.append(conf2)
                diag_holder.append(diag2)
                return payload2

            stage_hooks = {self.stage2_after_layer: hook_stage2}

        logits = self.backbone(input_ids, split_hook=hook, stage_hooks=stage_hooks)
        loss = self.compute_loss(logits, targets)
        extras: dict[str, Any] = {}
        if diag_holder:
            raw_d = diag_holder[0]
            mtr_h = raw_d.pop("_mtr_holder", [])
            if len(diag_holder) > 1:
                raw_d2 = diag_holder[-1]
                mtr_h = raw_d2.pop("_mtr_holder", []) or mtr_h
                if "multi_q" in raw_d2:
                    raw_d["multi_q_stage2"] = raw_d2["multi_q"]
                for k_n in ("prefix_norm", "kv_delta_norm", "lora_core_norm", "control_norm"):
                    if k_n in raw_d and k_n in raw_d2:
                        raw_d[k_n] = torch.maximum(raw_d[k_n], raw_d2[k_n])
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
