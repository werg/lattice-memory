"""Authentic 2026 ``karpathy/nanochat`` leaderboard tiny Transformer backbone (~1M-50M active params).

Architecture (faithful to 2026 ``nanochat/gpt.py``):
- Parameter-free RMSNorm (``rms_norm``), Rotary Positional Embeddings (RoPE), QK-Norm,
  Grouped-Query Attention (GQA), and alternating sliding-window / global causal attention
  (``window_pattern="SSSL"``, last layer always global).
- Per-layer ``resid_lambdas`` (init ``1.0``) and ``x0_lambdas`` (init ``0.1``) blending the
  normalized initial token embedding ``x0`` into every layer's residual stream
  (``x = resid_lambdas[i] * x + x0_lambdas[i] * x0``).
- Gated ``value_embeds`` (ResFormer / NanoChat alternating-layer token value embeddings with
  learned ``2 * sigmoid(ve_gate(x))`` modulation added to attention ``V``).
- ReLU^2 MLP (``F.relu(x).square()`` default; SwiGLU also supported), untied ``wte`` / ``lm_head``,
  zero-initialized ``o_proj`` / ``c_proj`` / ``lm_head``, and logit softcap
  (``15.0 * tanh(logits / 15.0)``).
- Clean zero-overhead split-layer hooks for all 5 external KB injection channels:
    1. Direct virtual KB KV prefix tokens (``prefix_k, prefix_v``) with note-count sink normalization,
    2. Pre-RoPE additive KV-cache edits (``delta_k, delta_v``) on upper attention layers,
    3. Dynamic upper-layer FFN HyperLoRA (rank 16-64) conditioned on retrieved lattice slots,
    4. Full-lattice multi-layer residual control/steering vectors (``control_deltas``),
    5. Post-``final_norm`` FWEM uncertainty-gated memory-token reader (``mtr_fn`` before ``lm_head``).
- Muon (quintic Newton-Schulz orthogonalized momentum) on 2D hidden Transformer matrices +
  per-group AdamW on embeddings, ``lm_head``, ``value_embeds``, ``resid_lambdas``/``x0_lambdas``,
  and lattice/KB projections, with NanoChat's trapezoidal warmup + linear warmdown schedule.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import torch
from torch import nn
import torch.nn.functional as F

__all__ = [
    "NanoLMConfig",
    "PRESETS",
    "KBInjectionPayload",
    "rms_norm",
    "RMSNorm",
    "RotaryEmbedding",
    "NanoAttention",
    "NanoMLP",
    "NanoBlock",
    "NanoTransformer",
    "zeropower_via_newtonschulz5",
    "trapezoidal_lr_scale",
    "MuonAdamW",
    "build_muon_adamw",
]


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free FP32-safe RMSNorm (matches 2026 ``karpathy/nanochat``)."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


class RMSNorm(nn.Module):
    """Thin module wrapper around parameter-free ``rms_norm`` (with optional learnable scale)."""

    def __init__(self, dim: int, eps: float = 1e-6, *, elementwise_affine: bool = False) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim)) if elementwise_affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = rms_norm(x, eps=self.eps)
        if self.weight is not None:
            out = (out.float() * self.weight.float()).to(x.dtype)
        return out


@dataclass
class NanoLMConfig:
    """Configuration for the 2026 NanoChat leaderboard tiny Transformer backbone."""

    vocab_size: int = 4096
    max_seq_len: int = 256
    n_layer: int = 6
    n_head: int = 4
    n_kv_head: int = 2
    n_embd: int = 256
    mlp_hidden: int = 1024  # 4x n_embd for ReLU^2 (just like nanochat!)
    mlp_type: str = "relu2"  # "relu2" (2026 nanochat default) | "swiglu"
    rope_theta: float = 10000.0
    qk_norm: bool = True
    tie_embeddings: bool = False  # untied wte / lm_head (2026 nanochat default)
    window_pattern: str = "SSSL"  # alternating sliding-window (S) / global (L); final layer always L
    sliding_window: int = 64  # short window size for 'S' attention layers
    ve_gate_channels: int = 32  # input channels into per-KV-head sigmoid value_embed gate
    logit_softcap: float = 15.0  # 15.0 * tanh(logits / 15.0)
    dropout: float = 0.0
    query_layer: int | None = None  # defaults to max(0, n_layer // 2 - 1)

    def __post_init__(self) -> None:
        self.vocab_size = int(self.vocab_size)
        self.max_seq_len = int(self.max_seq_len)
        self.n_layer = int(self.n_layer)
        self.n_head = int(self.n_head)
        self.n_kv_head = int(self.n_kv_head)
        self.n_embd = int(self.n_embd)
        self.mlp_hidden = int(self.mlp_hidden)
        self.mlp_type = str(self.mlp_type).lower()
        self.window_pattern = str(self.window_pattern).upper() or "L"
        self.sliding_window = max(8, int(self.sliding_window))
        self.ve_gate_channels = min(self.n_embd, max(4, int(self.ve_gate_channels)))
        self.logit_softcap = float(self.logit_softcap)
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(f"n_head ({self.n_head}) must be divisible by n_kv_head ({self.n_kv_head})")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")
        if self.mlp_type not in ("relu2", "swiglu"):
            raise ValueError(f"Unsupported mlp_type: {self.mlp_type!r}")
        if self.query_layer is None:
            self.query_layer = max(0, self.n_layer // 2 - 1)
        else:
            self.query_layer = max(0, min(self.n_layer - 1, int(self.query_layer)))

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def upper_layers(self) -> tuple[int, ...]:
        q = int(self.query_layer or 0)
        if q + 1 < self.n_layer:
            return tuple(range(q + 1, self.n_layer))
        return (self.n_layer - 1,)

    def has_value_embed(self, layer_idx: int) -> bool:
        """Alternating layers ending on the final layer receive gated value embeddings."""
        return (int(layer_idx) % 2) == ((self.n_layer - 1) % 2)

    def layer_window_size(self, layer_idx: int) -> int | None:
        """Return sliding window length for layer_idx, or ``None`` for full global causal attention."""
        idx = int(layer_idx)
        if idx == self.n_layer - 1:
            return None  # final layer is always global causal attention
        ch = self.window_pattern[idx % len(self.window_pattern)]
        return self.sliding_window if ch == "S" else None


PRESETS: dict[str, dict[str, int | str | float | bool]] = {
    "micro": {
        "n_layer": 4,
        "n_head": 4,
        "n_kv_head": 2,
        "n_embd": 128,
        "mlp_hidden": 512,
        "max_seq_len": 192,
        "sliding_window": 48,
        "mlp_type": "relu2",
        "window_pattern": "SL",
    },
    "tiny": {
        "n_layer": 6,
        "n_head": 4,
        "n_kv_head": 2,
        "n_embd": 256,
        "mlp_hidden": 1024,
        "max_seq_len": 256,
        "sliding_window": 64,
        "mlp_type": "relu2",
        "window_pattern": "SSSL",
    },
    "small": {
        "n_layer": 10,
        "n_head": 8,
        "n_kv_head": 4,
        "n_embd": 512,
        "mlp_hidden": 2048,
        "max_seq_len": 384,
        "sliding_window": 128,
        "mlp_type": "relu2",
        "window_pattern": "SSSL",
    },
    "nanochat-small": {
        "n_layer": 10,
        "n_head": 8,
        "n_kv_head": 4,
        "n_embd": 512,
        "mlp_hidden": 2048,
        "max_seq_len": 384,
        "sliding_window": 128,
        "mlp_type": "relu2",
        "window_pattern": "SSSL",
    },
    "medium": {
        "n_layer": 12,
        "n_head": 12,
        "n_kv_head": 4,
        "n_embd": 768,
        "mlp_hidden": 3072,
        "max_seq_len": 512,
        "sliding_window": 128,
        "mlp_type": "relu2",
        "window_pattern": "SSSL",
    },
    "nanochat-d12": {
        "n_layer": 12,
        "n_head": 12,
        "n_kv_head": 4,
        "n_embd": 768,
        "mlp_hidden": 3072,
        "max_seq_len": 512,
        "sliding_window": 128,
        "mlp_type": "relu2",
        "window_pattern": "SSSL",
    },
}


@dataclass
class KBInjectionPayload:
    """All 5 KB injection channels + optional split-layer residual delta fed into upper layers."""

    # Optional direct residual delta added at the split layer (used by Engram / ProductKey baselines)
    split_residual_delta: torch.Tensor | None = None
    # Channel 1: Direct virtual KB KV prefix tokens per upper layer: (B, T, M, Hkv, head_dim)
    prefix_k: dict[int, torch.Tensor] = field(default_factory=dict)
    prefix_v: dict[int, torch.Tensor] = field(default_factory=dict)
    prefix_sink_logit: dict[int, torch.Tensor] = field(default_factory=dict)
    # Channel 2: Pre-RoPE additive KV-cache edits per upper layer: (B, T, Hkv, head_dim)
    delta_k: dict[int, torch.Tensor] = field(default_factory=dict)
    delta_v: dict[int, torch.Tensor] = field(default_factory=dict)
    # Channel 3: Upper-layer FFN HyperLoRA callback: (layer_idx, x_norm) -> delta_ffn (B, T, D)
    ffn_hyper_lora_fn: Callable[[int, torch.Tensor], torch.Tensor | None] | None = None
    # Channel 4: Full-lattice multi-layer control/steering vectors per upper layer: (B, T, D)
    control_deltas: dict[int, torch.Tensor] = field(default_factory=dict)
    # Channel 5: Post-final_norm FWEM uncertainty-gated Memory-Token Reader: (h_final_norm, pre_logits) -> delta (B, T, D)
    mtr_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor | None] | None = None


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Positional Embeddings (RoPE)."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.max_seq_len = int(max_seq_len)
        inv_freq = 1.0 / (float(theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        self.register_buffer("_cos", freqs.cos(), persistent=False)
        self.register_buffer("_sin", freqs.sin(), persistent=False)

    def get_cos_sin(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self._cos.shape[0] or self._cos.device != device:
            self._build_cache(max(seq_len, self.max_seq_len), device=device)
        return self._cos[:seq_len], self._sin[:seq_len]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to ``x`` of shape ``(B, H, T, head_dim)`` in strict fp32."""
    xf = x.float()
    x1 = xf[..., 0::2]
    x2 = xf[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2).to(x.dtype)


def _reverse_causal_suffix_mask(
    num_chunks: int, chunk_len: int, device: torch.device
) -> torch.Tensor:
    """Boolean mask ``(1, 1, C*W, C*W)`` allowing chunk ``q_c`` to attend to ``k_c >= q_c`` (NEVER prefix ``k_c < q_c``!)."""
    tot = int(num_chunks) * int(chunk_len)
    c_idx = torch.arange(tot, device=device) // int(chunk_len)
    return (c_idx.unsqueeze(0) >= c_idx.unsqueeze(1)).unsqueeze(0).unsqueeze(0)


def _prefix_bidir_mask(
    seq_len: int, prefix_len: int, device: torch.device
) -> torch.Tensor:
    """Boolean mask ``(1, 1, T, T)``: prefix ``< P`` is strictly causal; draft ``>= P`` sees all prefix + bidir draft."""
    pos = torch.arange(seq_len, device=device)
    q_p = pos.unsqueeze(1)
    k_p = pos.unsqueeze(0)
    pref = max(0, min(int(seq_len), int(prefix_len)))
    is_prefix_q = q_p < pref
    causal_ok = k_p <= q_p
    draft_ok = (k_p < pref) | (k_p >= pref)  # draft attends to entire prefix AND bidirectionally within draft
    return torch.where(is_prefix_q, causal_ok, draft_ok).unsqueeze(0).unsqueeze(0)


def _sliding_window_causal_mask(seq_len: int, window_size: int, device: torch.device) -> torch.Tensor:
    """Boolean causal mask ``(1, 1, T, T)`` where True = allowed attention."""
    pos = torch.arange(seq_len, device=device)
    diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # q_pos - k_pos
    return ((diff >= 0) & (diff < int(window_size))).unsqueeze(0).unsqueeze(0)


def attend_kb_prefix(
    q: torch.Tensor,
    prefix_k: torch.Tensor,
    prefix_v: torch.Tensor,
    scale: float,
    sink_logit: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized GQA attention over per-position virtual KB KV prefix entries with sink normalization.

    Exact ``0.0`` output whenever ``prefix_v == 0`` (blank KB abstention), with a note-count
    virtual sink at ``log(1 + M) + sink_logit`` so attention weights smoothly adapt to prefix count.
    """
    bsz, h_q, seq_len, hd = q.shape
    h_kv = int(prefix_k.shape[3])
    groups = h_q // h_kv
    q_g = q.float().view(bsz, h_kv, groups, seq_len, hd)
    # Match QK-Norm scale on virtual KB keys so dot products live on the same unit-RMS scale as real tokens
    # (prevents small unnormalized prefix_k from getting drowned out by the virtual abstention sink!).
    pk = rms_norm(prefix_k.float()).permute(0, 3, 1, 2, 4).unsqueeze(2)  # (B, Hkv, 1, T, M, hd)
    pv = prefix_v.float().permute(0, 3, 1, 2, 4).unsqueeze(2)  # (B, Hkv, 1, T, M, hd)
    logits = (q_g.unsqueeze(-2) * pk).sum(dim=-1) * float(scale)  # (B, Hkv, G, T, M)

    # Zero-centered learnable sink (avoid +log(1+M)=+1.61 bias starving step-0 gradients).
    # Exact 0.0 output whenever prefix_v == 0 (blank KB abstention) is strictly preserved!
    if sink_logit is not None:
        sink_val = sink_logit.float().reshape(1, 1, 1, 1, 1)
    else:
        sink_val = logits.new_full((1, 1, 1, 1, 1), -0.5)
    sink_col = sink_val.expand(bsz, h_kv, groups, seq_len, 1)
    weights = F.softmax(torch.cat([logits, sink_col], dim=-1), dim=-1)[..., :-1]
    out = (weights.unsqueeze(-1) * pv).sum(dim=-2)  # (B, Hkv, G, T, hd)
    return out.reshape(bsz, h_q, seq_len, hd).to(q.dtype)


class NanoAttention(nn.Module):
    """2026 NanoChat GQA with QK-Norm, RoPE, sliding/global window, gated value_embeds, and KB Channels 1 & 2."""

    def __init__(self, cfg: NanoLMConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.head_dim
        self.n_groups = self.n_head // self.n_kv_head
        self.scale = self.head_dim**-0.5
        self.qk_norm = bool(cfg.qk_norm)
        self.window_size: int | None = cfg.layer_window_size(layer_idx)

        self.c_q = nn.Linear(cfg.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(cfg.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(cfg.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_head * self.head_dim, cfg.n_embd, bias=False)

        self.ve_gate_channels = cfg.ve_gate_channels
        if cfg.has_value_embed(layer_idx):
            self.ve_gate: nn.Linear | None = nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False)
        else:
            self.ve_gate = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        ve: torch.Tensor | None = None,
        kb: KBInjectionPayload | None = None,
        attn_mode: str = "causal",
        num_chunks_per_seq: int = 1,
        prefix_len: int | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.c_q(x).view(bsz, seq_len, self.n_head, self.head_dim)
        k = self.c_k(x).view(bsz, seq_len, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(bsz, seq_len, self.n_kv_head, self.head_dim)

        # NanoChat gated value_embeds (ResFormer-style input-conditioned value injection)
        if ve is not None and self.ve_gate is not None:
            ve_h = ve.view(bsz, seq_len, self.n_kv_head, self.head_dim)
            gate = 2.0 * torch.sigmoid(self.ve_gate(x[..., : self.ve_gate_channels]))  # (B, T, Hkv)
            v = v + gate.unsqueeze(-1).to(v.dtype) * ve_h.to(v.dtype)

        # Channel 2: Pre-RoPE additive KV-cache edits (delta_k, delta_v)
        if kb is not None:
            dk = kb.delta_k.get(self.layer_idx)
            dv = kb.delta_v.get(self.layer_idx)
            if dk is not None:
                k = k + dk.to(device=k.device, dtype=k.dtype)
            if dv is not None:
                v = v + dv.to(device=v.device, dtype=v.dtype)

        # RoPE (chunk-local 0..W-1 for reverse_causal_suffix so positions match causal ingestion!)
        # then parameter-free QK-Norm (exact 2026 nanochat order)
        q = apply_rope(q.transpose(1, 2), cos, sin)  # (B, Hq, T, hd)
        k = apply_rope(k.transpose(1, 2), cos, sin)  # (B, Hkv, T, hd)
        if self.qk_norm:
            q = rms_norm(q)
            k = rms_norm(k)
        v = v.transpose(1, 2)  # (B, Hkv, T, hd)

        if self.n_groups > 1:
            k_rep = k.repeat_interleave(self.n_groups, dim=1)
            v_rep = v.repeat_interleave(self.n_groups, dim=1)
        else:
            k_rep, v_rep = k, v

        if attn_mode == "bidir_chunk":
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=False)
        elif attn_mode == "reverse_causal_suffix" and num_chunks_per_seq > 1 and bsz % num_chunks_per_seq == 0:
            c_cnt = int(num_chunks_per_seq)
            b_seq = bsz // c_cnt
            # Reshape (B_seq*C, H, W, hd) -> (B_seq, H, C*W, hd): full-res unpooled token-to-token k_c >= q_c!
            q_s = q.view(b_seq, c_cnt, self.n_head, seq_len, self.head_dim).permute(0, 2, 1, 3, 4).reshape(
                b_seq, self.n_head, c_cnt * seq_len, self.head_dim
            )
            k_s = k_rep.view(b_seq, c_cnt, self.n_head, seq_len, self.head_dim).permute(0, 2, 1, 3, 4).reshape(
                b_seq, self.n_head, c_cnt * seq_len, self.head_dim
            )
            v_s = v_rep.view(b_seq, c_cnt, self.n_head, seq_len, self.head_dim).permute(0, 2, 1, 3, 4).reshape(
                b_seq, self.n_head, c_cnt * seq_len, self.head_dim
            )
            rc_mask = _reverse_causal_suffix_mask(c_cnt, seq_len, q.device)
            out_s = F.scaled_dot_product_attention(q_s, k_s, v_s, attn_mask=rc_mask, is_causal=False)
            attn_out = out_s.view(b_seq, self.n_head, c_cnt, seq_len, self.head_dim).permute(0, 2, 1, 3, 4).reshape(
                bsz, self.n_head, seq_len, self.head_dim
            )
        elif attn_mode == "prefix_bidir" and prefix_len is not None:
            pb_mask = _prefix_bidir_mask(seq_len, prefix_len, q.device)
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=pb_mask, is_causal=False)
        elif self.window_size is not None and seq_len > self.window_size:
            mask = _sliding_window_causal_mask(seq_len, self.window_size, q.device)
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask, is_causal=False)
        else:
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)

        # Channel 1: Direct virtual KB KV prefix tokens (prefix_k, prefix_v)
        if kb is not None:
            pk = kb.prefix_k.get(self.layer_idx)
            pv = kb.prefix_v.get(self.layer_idx)
            if pk is not None and pv is not None:
                sink = kb.prefix_sink_logit.get(self.layer_idx)
                attn_out = attn_out + attend_kb_prefix(q, pk, pv, self.scale, sink_logit=sink)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_head * self.head_dim)
        return self.c_proj(attn_out)


class NanoMLP(nn.Module):
    """2026 NanoChat ReLU^2 (or SwiGLU) feed-forward block with Channel-3 FFN HyperLoRA hook."""

    def __init__(self, cfg: NanoLMConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.mlp_type = cfg.mlp_type
        if self.mlp_type == "swiglu":
            self.c_gate: nn.Linear | None = nn.Linear(cfg.n_embd, cfg.mlp_hidden, bias=False)
            self.c_fc = nn.Linear(cfg.n_embd, cfg.mlp_hidden, bias=False)
            self.c_proj = nn.Linear(cfg.mlp_hidden, cfg.n_embd, bias=False)
        else:
            self.c_gate = None
            self.c_fc = nn.Linear(cfg.n_embd, cfg.mlp_hidden, bias=False)
            self.c_proj = nn.Linear(cfg.mlp_hidden, cfg.n_embd, bias=False)

    def forward(self, x_norm: torch.Tensor, *, kb: KBInjectionPayload | None = None) -> torch.Tensor:
        if self.mlp_type == "swiglu":
            assert self.c_gate is not None
            out = self.c_proj(F.silu(self.c_gate(x_norm)) * self.c_fc(x_norm))
        else:
            out = self.c_proj(F.relu(self.c_fc(x_norm)).square())

        # Channel 3: Dynamic upper-layer FFN HyperLoRA
        if kb is not None and kb.ffn_hyper_lora_fn is not None:
            delta = kb.ffn_hyper_lora_fn(self.layer_idx, x_norm)
            if delta is not None:
                out = out + delta.to(device=out.device, dtype=out.dtype)
        return out


class NanoBlock(nn.Module):
    """2026 NanoChat block with parameter-free pre-norm RMSNorm and all 4 KB injection hooks."""

    def __init__(self, cfg: NanoLMConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.attn = NanoAttention(cfg, layer_idx)
        self.mlp = NanoMLP(cfg, layer_idx)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        ve: torch.Tensor | None = None,
        kb: KBInjectionPayload | None = None,
        attn_mode: str = "causal",
        num_chunks_per_seq: int = 1,
        prefix_len: int | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(
            rms_norm(x),
            cos,
            sin,
            ve=ve,
            kb=kb,
            attn_mode=attn_mode,
            num_chunks_per_seq=num_chunks_per_seq,
            prefix_len=prefix_len,
        )
        x = x + self.mlp(rms_norm(x), kb=kb)
        # Channel 4: Full-lattice multi-layer control/steering vector
        if kb is not None:
            ctrl = kb.control_deltas.get(self.layer_idx)
            if ctrl is not None:
                x = x + ctrl.to(device=x.device, dtype=x.dtype)
        return x


class NanoTransformer(nn.Module):
    """Authentic 2026 ``karpathy/nanochat`` leaderboard backbone shared by all 4 comparison arms."""

    def __init__(self, config: NanoLMConfig) -> None:
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.rope = RotaryEmbedding(config.head_dim, config.max_seq_len, theta=config.rope_theta)
        self.blocks = nn.ModuleList([NanoBlock(config, i) for i in range(config.n_layer)])
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.wte.weight

        # 2026 NanoChat per-layer residual blending scalars (own AdamW group, never Muon!)
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer, dtype=torch.float32))
        self.x0_lambdas = nn.Parameter(torch.full((config.n_layer,), 0.1, dtype=torch.float32))

        # 2026 NanoChat alternating-layer gated value_embeds
        kv_dim = config.n_kv_head * config.head_dim
        self.value_embeds = nn.ModuleDict(
            {
                str(i): nn.Embedding(config.vocab_size, kv_dim)
                for i in range(config.n_layer)
                if config.has_value_embed(i)
            }
        )
        self._init_weights()

    def _init_weights(self) -> None:
        # Authentic nanochat init: uniform(-s, s) on attention/MLP input weights, zero-init c_proj & lm_head
        s = (3.0**0.5) * (self.config.n_embd**-0.5)
        nn.init.normal_(self.wte.weight, mean=0.0, std=0.02)
        if not self.config.tie_embeddings:
            nn.init.zeros_(self.lm_head.weight)
        for ve in self.value_embeds.values():
            nn.init.uniform_(ve.weight, -s, s)
        for blk in self.blocks:
            nn.init.uniform_(blk.attn.c_q.weight, -s, s)
            nn.init.uniform_(blk.attn.c_k.weight, -s, s)
            nn.init.uniform_(blk.attn.c_v.weight, -s, s)
            nn.init.zeros_(blk.attn.c_proj.weight)
            if blk.attn.ve_gate is not None:
                nn.init.zeros_(blk.attn.ve_gate.weight)
            nn.init.uniform_(blk.mlp.c_fc.weight, -s * 0.5, s * 0.5)
            if blk.mlp.c_gate is not None:
                nn.init.uniform_(blk.mlp.c_gate.weight, -s * 0.5, s * 0.5)
            nn.init.zeros_(blk.mlp.c_proj.weight)

    def _run_layer(
        self,
        layer_idx: int,
        x: torch.Tensor,
        x0: torch.Tensor,
        input_ids: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        kb: KBInjectionPayload | None = None,
        attn_mode: str = "causal",
        num_chunks_per_seq: int = 1,
        prefix_len: int | None = None,
    ) -> torch.Tensor:
        r_lam = self.resid_lambdas[layer_idx].to(dtype=x.dtype)
        x0_lam = self.x0_lambdas[layer_idx].to(dtype=x.dtype)
        x = r_lam * x + x0_lam * x0
        ve = self.value_embeds[str(layer_idx)](input_ids) if (input_ids is not None and str(layer_idx) in self.value_embeds) else None
        return self.blocks[layer_idx](
            x,
            cos,
            sin,
            ve=ve,
            kb=kb,
            attn_mode=attn_mode,
            num_chunks_per_seq=num_chunks_per_seq,
            prefix_len=prefix_len,
        )

    def encode_hidden_with_x0(
        self,
        input_ids: torch.Tensor,
        *,
        inputs_embeds: torch.Tensor | None = None,
        attn_mode: str = "causal",
        num_chunks_per_seq: int = 1,
        prefix_len: int | None = None,
        through_layer: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run ``wte`` (or ``inputs_embeds``) + layers ``0 .. through_layer`` (default ``query_layer``)."""
        raw_emb = inputs_embeds if inputs_embeds is not None else self.wte(input_ids)
        seq_len = raw_emb.shape[1]
        cos, sin = self.rope.get_cos_sin(seq_len, raw_emb.device)
        x0 = rms_norm(raw_emb)
        x = x0
        end_l = int(self.config.query_layer or 0) if through_layer is None else max(0, min(self.config.n_layer - 1, int(through_layer)))
        for i in range(end_l + 1):
            x = self._run_layer(
                i,
                x,
                x0,
                input_ids,
                cos,
                sin,
                kb=None,
                attn_mode=attn_mode,
                num_chunks_per_seq=num_chunks_per_seq,
                prefix_len=prefix_len,
            )
        return x, x0

    def encode_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        inputs_embeds: torch.Tensor | None = None,
        attn_mode: str = "causal",
        num_chunks_per_seq: int = 1,
        prefix_len: int | None = None,
        through_layer: int | None = None,
    ) -> torch.Tensor:
        """Run embedding + layers ``0 .. through_layer`` (default ``query_layer``) -> hidden states ``(B, T, D)``."""
        h_mid, _ = self.encode_hidden_with_x0(
            input_ids,
            inputs_embeds=inputs_embeds,
            attn_mode=attn_mode,
            num_chunks_per_seq=num_chunks_per_seq,
            prefix_len=prefix_len,
            through_layer=through_layer,
        )
        return h_mid

    def forward_from_mid(
        self,
        h_mid: torch.Tensor,
        *,
        x0: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        kb: KBInjectionPayload | None = None,
        stage_hooks: dict[int, Callable[[torch.Tensor, torch.Tensor], KBInjectionPayload | None]] | None = None,
        attn_mode: str = "causal",
        num_chunks_per_seq: int = 1,
        prefix_len: int | None = None,
    ) -> torch.Tensor:
        """Run upper layers ``query_layer + 1 .. n_layer - 1`` + ``lm_head`` + logit softcap.

        Optional ``stage_hooks`` maps a layer index ``i`` to a callback invoked right after layer ``i``
        returns, enabling **multi-stage iterative KB reads** (read -> think -> re-query the lattice ->
        inject refined memory into the upper layers + final MTR!) inside a single forward pass.
        """
        seq_len = h_mid.shape[1]
        cos, sin = self.rope.get_cos_sin(seq_len, h_mid.device)
        x = h_mid
        x0_eff = x0 if x0 is not None else rms_norm(h_mid)
        active_kb = kb
        if active_kb is not None and active_kb.split_residual_delta is not None:
            x = x + active_kb.split_residual_delta.to(device=x.device, dtype=x.dtype)
        q_layer = int(self.config.query_layer or 0)
        for i in range(q_layer + 1, self.config.n_layer):
            x = self._run_layer(
                i,
                x,
                x0_eff,
                input_ids,
                cos,
                sin,
                kb=active_kb,
                attn_mode=attn_mode,
                num_chunks_per_seq=num_chunks_per_seq,
                prefix_len=prefix_len,
            )
            if stage_hooks is not None and i in stage_hooks and input_ids is not None:
                next_kb = stage_hooks[i](x, input_ids)
                if next_kb is not None:
                    active_kb = next_kb
                    if active_kb.split_residual_delta is not None:
                        x = x + active_kb.split_residual_delta.to(device=x.device, dtype=x.dtype)
        h_final = rms_norm(x)
        pre_logits = self.lm_head(h_final).float()
        # Channel 5: Post-final_norm FWEM uncertainty-gated Memory-Token Reader (exact 0 -> 0 on blank KB!)
        if active_kb is not None and active_kb.mtr_fn is not None:
            mtr_delta = active_kb.mtr_fn(h_final, pre_logits)
            if mtr_delta is not None:
                logits = self.lm_head((h_final + mtr_delta.to(device=h_final.device, dtype=h_final.dtype))).float()
            else:
                logits = pre_logits
        else:
            logits = pre_logits
        if self.config.logit_softcap > 0.0:
            cap = self.config.logit_softcap
            logits = cap * torch.tanh(logits / cap)
        return logits

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        inputs_embeds: torch.Tensor | None = None,
        split_hook: Callable[[torch.Tensor, torch.Tensor], KBInjectionPayload | None] | None = None,
        stage_hooks: dict[int, Callable[[torch.Tensor, torch.Tensor], KBInjectionPayload | None]] | None = None,
        attn_mode: str = "causal",
        num_chunks_per_seq: int = 1,
        prefix_len: int | None = None,
    ) -> torch.Tensor:
        h_mid, x0 = self.encode_hidden_with_x0(
            input_ids,
            inputs_embeds=inputs_embeds,
            attn_mode=attn_mode,
            num_chunks_per_seq=num_chunks_per_seq,
            prefix_len=prefix_len,
        )
        kb = split_hook(h_mid, input_ids) if split_hook is not None else None
        return self.forward_from_mid(
            h_mid,
            x0=x0,
            input_ids=input_ids,
            kb=kb,
            stage_hooks=stage_hooks,
            attn_mode=attn_mode,
            num_chunks_per_seq=num_chunks_per_seq,
            prefix_len=prefix_len,
        )

    def param_groups_nanochat(self) -> dict[str, list[nn.Parameter]]:
        """Partition parameters into authentic 2026 NanoChat optimizer groups."""
        muon_matrix: list[nn.Parameter] = []
        embed_params: list[nn.Parameter] = []
        lm_head_params: list[nn.Parameter] = []
        scalar_lambda_params: list[nn.Parameter] = []
        other_adamw: list[nn.Parameter] = []
        seen: set[int] = set()

        for name, p in self.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if name in ("resid_lambdas", "x0_lambdas"):
                scalar_lambda_params.append(p)
            elif name.startswith("wte.") or name.startswith("value_embeds."):
                embed_params.append(p)
            elif name.startswith("lm_head."):
                lm_head_params.append(p)
            elif name.startswith("blocks.") and p.ndim == 2 and "ve_gate" not in name:
                muon_matrix.append(p)
            else:
                other_adamw.append(p)
        return {
            "muon": muon_matrix,
            "embed": embed_params,
            "lm_head": lm_head_params,
            "lambdas": scalar_lambda_params,
            "other": other_adamw,
        }


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization (``nanochat`` / ``modded-nanogpt`` Muon update)."""
    if G.ndim != 2:
        raise ValueError(f"Expected 2D matrix for Newton-Schulz, got shape {tuple(G.shape)}")
    a, b, c = (3.4445, -4.7750, 2.0315)
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(dtype=work_dtype)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(int(steps)):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(dtype=G.dtype)


def trapezoidal_lr_scale(
    step: int,
    total_steps: int,
    *,
    warmup_frac: float = 0.05,
    warmdown_frac: float = 0.35,
    final_lr_frac: float = 0.05,
) -> float:
    """Authentic ``nanochat`` trapezoidal schedule: linear warmup -> flat plateau -> linear warmdown."""
    total = max(1, int(total_steps))
    warmup_steps = max(1, int(round(total * float(warmup_frac))))
    warmdown_steps = max(1, int(round(total * float(warmdown_frac))))
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if step <= total - warmdown_steps:
        return 1.0
    progress = float(total - step) / float(max(1, warmdown_steps))
    progress = max(0.0, min(1.0, progress))
    return float(final_lr_frac) + (1.0 - float(final_lr_frac)) * progress


class MuonAdamW:
    """Unified 2026 NanoChat optimizer: Newton-Schulz Muon on 2D hidden weights + multi-group AdamW."""

    def __init__(
        self,
        muon_params: Iterable[nn.Parameter],
        adamw_groups: list[dict[str, object]],
        *,
        muon_lr: float = 2e-2,
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        ns_steps: int = 5,
        muon_weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.8, 0.95),
    ) -> None:
        self.muon_params: list[nn.Parameter] = [p for p in muon_params if p.requires_grad]
        self.base_muon_lr = float(muon_lr)
        self.muon_lr = float(muon_lr)
        self.muon_momentum = float(muon_momentum)
        self.muon_nesterov = bool(muon_nesterov)
        self.ns_steps = int(ns_steps)
        self.muon_weight_decay = float(muon_weight_decay)
        self._muon_buf: dict[int, torch.Tensor] = {}

        cleaned_groups: list[dict[str, object]] = []
        self._adamw_base_lrs: list[float] = []
        self.adamw_params: list[nn.Parameter] = []
        for g in adamw_groups:
            ps = [p for p in g["params"] if isinstance(p, nn.Parameter) and p.requires_grad]  # type: ignore[union-attr]
            if not ps:
                continue
            grp = dict(g)
            grp["params"] = ps
            cleaned_groups.append(grp)
            self._adamw_base_lrs.append(float(grp["lr"]))  # type: ignore[arg-type]
            self.adamw_params.extend(ps)

        if cleaned_groups:
            self.adamw: torch.optim.AdamW | None = torch.optim.AdamW(cleaned_groups, betas=betas)
        else:
            self.adamw = None

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.muon_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    def set_lr_scale(self, scale: float) -> None:
        s = float(scale)
        self.muon_lr = self.base_muon_lr * s
        if self.adamw is not None:
            for g, base_lr in zip(self.adamw.param_groups, self._adamw_base_lrs):
                g["lr"] = base_lr * s

    @torch.no_grad()
    def step(self) -> None:
        for p in self.muon_params:
            g = p.grad
            if g is None:
                continue
            pid = id(p)
            buf = self._muon_buf.get(pid)
            if buf is None or buf.shape != g.shape or buf.device != g.device:
                buf = torch.zeros_like(g)
                self._muon_buf[pid] = buf
            buf.mul_(self.muon_momentum).add_(g)
            update = g.add(buf, alpha=self.muon_momentum) if self.muon_nesterov else buf
            orth = zeropower_via_newtonschulz5(update, steps=self.ns_steps)
            aspect = max(1.0, float(p.shape[0]) / max(float(p.shape[1]), 1.0)) ** 0.5
            if self.muon_weight_decay > 0.0:
                p.mul_(1.0 - self.muon_lr * self.muon_weight_decay)
            p.add_(orth, alpha=-self.muon_lr * aspect)
        if self.adamw is not None:
            self.adamw.step()

    def clip_grad_norm_(self, max_norm: float = 1.0) -> float:
        all_p = self.muon_params + self.adamw_params
        if not all_p:
            return 0.0
        return float(torch.nn.utils.clip_grad_norm_(all_p, max_norm).item())


def build_muon_adamw(
    model: nn.Module,
    *,
    muon_lr: float = 2e-2,
    adamw_lr: float = 3e-3,
    weight_decay: float = 0.01,
) -> MuonAdamW:
    """Partition any benchmark model into authentic 2026 NanoChat Muon + per-role AdamW groups."""
    backbone = model if isinstance(model, NanoTransformer) else getattr(model, "backbone", None)
    if isinstance(backbone, NanoTransformer):
        groups = backbone.param_groups_nanochat()
        seen = {id(p) for ps in groups.values() for p in ps}
        # Put lattice router parameters in their own gentle-LR group so curved-walk geometry never collapses!
        router_params: list[nn.Parameter] = []
        mem_mod = getattr(model, "memory", None)
        router_mod = getattr(mem_mod, "router", None) if mem_mod is not None else None
        if isinstance(router_mod, nn.Module):
            for p in router_mod.parameters():
                if p.requires_grad and id(p) not in seen:
                    router_params.append(p)
                    seen.add(id(p))
        extra_kb = [p for p in model.parameters() if p.requires_grad and id(p) not in seen]
        d_scale = (backbone.config.n_embd / 256.0) ** -0.5
        val_dim = int(getattr(getattr(model, "lattice_config", None), "value_dim", 256))
        kb_scale = (max(256, val_dim) / 256.0) ** -0.5
        adamw_groups: list[dict[str, object]] = [
            {"name": "embed", "params": groups["embed"], "lr": adamw_lr * 2.0 * d_scale, "weight_decay": 0.0},
            {"name": "lm_head", "params": groups["lm_head"], "lr": adamw_lr * 1.0 * d_scale, "weight_decay": 0.0},
            {"name": "lambdas", "params": groups["lambdas"], "lr": adamw_lr * 0.5, "weight_decay": 0.0},
            {"name": "backbone_other", "params": groups["other"], "lr": adamw_lr, "weight_decay": 0.0},
            {"name": "lattice_router", "params": router_params, "lr": adamw_lr * 0.12, "weight_decay": 0.0},
            {"name": "kb_and_memory", "params": extra_kb, "lr": adamw_lr * 1.2 * kb_scale, "weight_decay": 1e-4},
        ]
        return MuonAdamW(
            groups["muon"],
            adamw_groups,
            muon_lr=muon_lr,
            muon_weight_decay=weight_decay,
        )

    muon_p = [p for p in model.parameters() if p.requires_grad and p.ndim == 2]
    adamw_p = [p for p in model.parameters() if p.requires_grad and p.ndim != 2]
    return MuonAdamW(
        muon_p,
        [{"name": "adamw", "params": adamw_p, "lr": adamw_lr, "weight_decay": weight_decay}],
        muon_lr=muon_lr,
        muon_weight_decay=weight_decay,
    )
