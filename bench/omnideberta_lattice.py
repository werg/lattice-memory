"""Pretrained ``knowledgator/OmniDeBERTa-300M-A115M-Base`` + Giant Writable Lattice KB & Two-Speed Memory.

Unifies the Apache-2.0 pretrained multimodal encoder-generator (``115M`` active text trunk,
``16`` full-attention DeBERTa-v2 disentangled-relative-position layers, ``D=768``, ``12`` heads,
``vocab=128,100``, native ``[MASK]``/``[BLANK]``/``[SEP]``/``[EMBED]`` tokens, EmbeddingGemma-2-aligned
vector space) with ``werg/lattice-memory``:

1. **Shared-Backbone Attention Modes (zero duplicate writer attention stack):**
   - ``"bidir_chunk"``: exact pretrained bidirectional intra-chunk encoding (0.0 cross-chunk leak).
   - ``"reverse_causal_suffix"``: full-resolution unpooled ``k_c >= q_c`` cross-chunk hindsight mask
     with chunk-local relative positions (exact 0.0 prefix leak from ``k_c < q_c``!).
   - ``"prefix_bidir"``: bidirectional prompt (``< P``) with exact 0.0 draft->prompt leak +
     bidirectional simultaneous draft block (``>= P``) for mask-predict / semi-AR block generation.
2. **Two-Speed Writable External Memory:**
   - Speed 1: Giant sparse graded lattice DAG (``753M -> 1.51B+ INT4``, ``d=2..8``, ``v=1024..2048``)
     supporting smooth hierarchical routing and continual sparse meta-learning (``SparseNodeRMSUpdater``).
   - Speed 2: Collision-free ``ExactKVBank`` storing verbatim salient ``(k, v)`` pairs (zero hashing
     collisions, zero simplex smoothing) fused straight into the same ``(slots, scores)`` bank.
3. **All 5 Wide Injection Channels across upper layers ``8..15`` (LoRA-lite + ReZero-lite inits):**
   - Channel 1: Direct virtual KB KV prefix tokens (``prefix_kv``) with zero-centered sink.
   - Channel 2: Additive KV edits (``kv_edits``) — DeBERTa has no RoPE rotation fighting ``delta_k``!
   - Channel 3: Direct per-token nonlinear rank-``R`` FFN fast weights ``(A_kb, B_kb)`` (``ffn_hyperlora``).
   - Channel 4: Full-lattice multi-layer control/steering vectors (``control_vectors``).
   - Channel 5: Post-encoder FWEM uncertainty-gated Memory-Token Reader (``memory_token_reader``).
   Preserves **exact ``0 -> 0`` blank-KB parity** with vanilla pretrained ``OmniDebertaForMaskedLM``!
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import AutoModelForMaskedLM, AutoTokenizer

from bench.baselines import (
    ALL_KB_CHANNELS,
    ExactKVBank,
    KBControlProjector,
    KBFFNHyperLoRA,
    KBKVEditor,
    KBMemoryTokenReader,
    PerTokenKVWriter,
    UnifiedKeySpace,
    _soft_rms_bound,
)
from bench.nano_lm import attend_kb_prefix, rms_norm
from lattice_memory import DifferentiableLatticeMemory, LatticeConfig, SparseLatticeOverlay

__all__ = [
    "OMNIDEBERTA_MODEL_ID",
    "OmniDeBERTaLatticeModel",
    "load_omnideberta_tokenizer",
]

OMNIDEBERTA_MODEL_ID = "knowledgator/OmniDeBERTa-300M-A115M-Base"


def load_omnideberta_tokenizer(model_id: str = OMNIDEBERTA_MODEL_ID) -> Any:
    return AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)


def _make_additive_mask(allow_bool: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Convert boolean ``(B, 1, Q, K)`` allow mask to additive bias ``0.0`` / ``finfo(dtype).min``."""
    min_val = torch.finfo(dtype).min if dtype.is_floating_point else -1e9
    # Use a safe large negative so position_bias + mask never overflows fp16/bf16 softmax
    neg = max(float(min_val), -1e4) if dtype == torch.float16 else -1e9
    out = torch.zeros(allow_bool.shape, dtype=dtype, device=allow_bool.device)
    return out.masked_fill(~allow_bool, neg)


def _rect_position_bias(
    attn_mod: Any,
    query: torch.Tensor,  # (B, H, Q, d_h)
    key: torch.Tensor,  # (B, H, K, d_h)
    c2p_index: torch.Tensor,  # (B, 1, Q, K)
    p2c_index: torch.Tensor,  # (B, 1, K, Q)
    rel_embeddings: torch.Tensor,
) -> torch.Tensor | None:
    """Exact rectangular DeBERTa-v2 disentangled relative position bias for prefix KV caching."""
    if not attn_mod.pos_att_type:
        return None
    span = attn_mod.pos_ebd_size
    rel_e = attn_mod.pos_dropout(rel_embeddings[: 2 * span])[None]
    bsz = query.shape[0]
    nh = attn_mod.num_attention_heads
    q_len = query.shape[-2]
    k_len = key.shape[-2]
    bias = None
    if "c2p" in attn_mod.pos_att_type:
        pos_key = attn_mod.split_heads((attn_mod.key_proj if attn_mod.share_att_key else attn_mod.pos_key_proj)(rel_e))
        pos_key = pos_key - pos_key.mean(-2, keepdim=True)
        c2p = torch.matmul(query, pos_key.transpose(-1, -2) / attn_mod.scale)
        bias = torch.gather(c2p, -1, c2p_index.expand(bsz, nh, q_len, k_len))
    if "p2c" in attn_mod.pos_att_type:
        pos_query = attn_mod.split_heads(
            (attn_mod.query_proj if attn_mod.share_att_key else attn_mod.pos_query_proj)(rel_e)
        )
        p2c = torch.matmul(key, pos_query.transpose(-1, -2) / attn_mod.scale)
        p2c = torch.gather(p2c, -1, p2c_index.expand(bsz, nh, k_len, q_len)).transpose(-1, -2)
        bias = p2c if bias is None else bias + p2c
    return bias


class SoftDraftCarry(nn.Module):
    """Lightweight single-trunk continuous self-conditioning for chunk-wise & looped generation.

    Replaces identical blank ``[MASK]`` vectors on open prediction slots with a gated blend of:
    1. Continuous prior contextual state ``h_prev`` (full 768D thought carried across passes/loops),
    2. Top-64 sparse soft expected token embedding ``sum_k p_k * embed_proj(wte[k])`` (exact
       pretrained OmniDeBERTa lexical space, 2,000x cheaper than a full 128K matmul!), and
    3. Learned per-slot relative offset embeddings ``slot_emb(0..W-1)``.

    Zero-initialized gates + slot embeddings preserve **exact ``0.00e+00`` step-0 parity** with
    vanilla pretrained ``OmniDebertaForMaskedLM`` while eliminating the need for a bloated
    multi-scale Chunky side expander!
    """

    def __init__(self, hidden_size: int, max_draft_slots: int = 64) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.h_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        nn.init.normal_(self.h_proj.weight, std=1.0 / math.sqrt(self.hidden_size))
        self.slot_emb = nn.Embedding(int(max_draft_slots), self.hidden_size)
        nn.init.zeros_(self.slot_emb.weight)
        self.gate_h = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.gate_e = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def build_embeds(
        self,
        base_draft_emb: torch.Tensor,  # (B, D, H)
        open_mask: torch.Tensor,  # (B, D) bool
        *,
        prev_hidden: torch.Tensor | None,
        prev_logits: torch.Tensor | None,
        word_embeddings: nn.Embedding,
        embed_proj: nn.Module | None,
        top_k: int = 64,
    ) -> torch.Tensor:
        bsz, d_len, _ = base_draft_emb.shape
        out_dt = base_draft_emb.dtype
        slot_ids = torch.arange(d_len, device=base_draft_emb.device).clamp(max=self.slot_emb.num_embeddings - 1)
        delta = self.slot_emb(slot_ids).unsqueeze(0).to(out_dt).expand(bsz, d_len, self.hidden_size)
        if prev_hidden is not None:
            gh = torch.tanh(self.gate_h.float()).to(out_dt)
            hp = self.h_proj(rms_norm(prev_hidden).to(self.h_proj.weight.dtype)).to(out_dt)
            has_h = (prev_hidden.detach().float().abs().amax(dim=-1, keepdim=True) > 0.0).to(out_dt)
            delta = delta + gh * hp * has_h
        if prev_logits is not None:
            ge = torch.tanh(self.gate_e.float()).to(out_dt)
            k_eff = min(int(top_k), int(prev_logits.shape[-1]))
            tv, ti = prev_logits.detach().float().topk(k_eff, dim=-1)
            probs = F.softmax(tv, dim=-1).to(word_embeddings.weight.dtype)
            soft_e = (probs.unsqueeze(-1) * word_embeddings(ti)).sum(dim=-2)
            if embed_proj is not None:
                soft_e = embed_proj(soft_e)
            # Zero out fresh padded tail slots so they stay clean [MASK] + slot_emb (no uniform 0..63 blend!)
            has_l = (prev_logits.detach().float().abs().amax(dim=-1, keepdim=True) > 0.0).to(out_dt)
            delta = delta + ge * soft_e.to(out_dt) * has_l
        return torch.where(open_mask.unsqueeze(-1), base_draft_emb + delta, base_draft_emb)


class OmniDeBERTaLatticeModel(nn.Module):
    """Pretrained ``OmniDeBERTa-300M-A115M-Base`` coupled to a giant writable Two-Speed Lattice KB."""

    def __init__(
        self,
        *,
        model_id: str = OMNIDEBERTA_MODEL_ID,
        lattice_config: LatticeConfig | None = None,
        query_layer: int = 7,
        num_queries: int = 8,
        num_kv_prefix_tokens: int = 8,
        channel_context_dim: int = 512,
        hyper_lora_rank: int = 16,
        hyper_lora_mode: str = "direct",
        channel_dropout_prob: float = 0.20,
        channel_norm_mode: str = "none",  # "none" | "inv_sqrt_active"
        kb_query_scope: str = "all",  # "all" | "draft_only" (queries only draft tokens in prefix_bidir -> 6-10x faster!)
        init_gate: float = 0.0,  # ReZero init: exact 0.0 step-0 noise on pretrained OmniDeBERTa Post-LN!
        num_read_stages: int = 2,
        writer_depth: str = "full",  # "full" (all 16 layers, EmbeddingGemma-2 semantic depth!) | "lower" (0..query_layer)
        kv_salience_top_k: int = 16,
        exact_kv_top_k: int = 16,
        no_answer_token_id: int = 128008,  # Dedicated single [UNUSED0] abstention token (no 'NO___' leakage!)
        unfreeze_mode: str = "upper",  # "none" | "upper" | "all"
        dtype: torch.dtype = torch.bfloat16,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.model_id = str(model_id)
        if writer_depth not in ("full", "lower"):
            raise ValueError(f"Unsupported writer_depth: {writer_depth!r}; expected 'full' or 'lower'")
        self.writer_depth = str(writer_depth)
        if channel_norm_mode not in ("none", "inv_sqrt_active"):
            raise ValueError(f"Unsupported channel_norm_mode: {channel_norm_mode!r}; expected 'none' or 'inv_sqrt_active'")
        self.channel_norm_mode = str(channel_norm_mode)
        if kb_query_scope not in ("all", "draft_only"):
            raise ValueError(f"Unsupported kb_query_scope: {kb_query_scope!r}; expected 'all' or 'draft_only'")
        self.kb_query_scope = str(kb_query_scope)
        self.unfreeze_mode = str(unfreeze_mode)
        if self.unfreeze_mode not in ("none", "upper", "all"):
            raise ValueError(f"Unsupported unfreeze_mode: {unfreeze_mode!r}")

        # Load pretrained Apache-2.0 OmniDeBERTa-300M-A115M-Base (only text trunk active: 115M!)
        self.om = AutoModelForMaskedLM.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            dtype=dtype,
        )
        # Ensure we use the text config cleanly
        cfg = self.om.config
        self.hidden_size = int(cfg.hidden_size)  # 768
        self.num_layers = int(cfg.num_hidden_layers)  # 16
        self.num_heads = int(cfg.num_attention_heads)  # 12
        self.head_dim = self.hidden_size // self.num_heads  # 64
        self.vocab_size = int(cfg.vocab_size)  # 128100
        self.pad_token_id = int(cfg.pad_token_id)
        self.mask_token_id = int(cfg.mask_token_id)
        self.blank_token_id = int(cfg.blank_token_id)
        self.eos_token_id = int(cfg.eos_token_id)
        self.bos_token_id = int(cfg.bos_token_id)
        self.embed_token_id = int(cfg.embed_token_id)
        self.no_answer_token_id = int(no_answer_token_id)

        self.query_layer = max(0, min(self.num_layers - 2, int(query_layer)))
        self.upper_layers = tuple(range(self.query_layer + 1, self.num_layers))
        self.num_queries = max(1, int(num_queries))
        self.kv_salience_top_k = max(0, int(kv_salience_top_k))
        self.exact_kv_top_k = max(0, int(exact_kv_top_k))
        self.channel_dropout_prob = max(0.0, min(0.8, float(channel_dropout_prob)))
        self.hyper_lora_mode = str(hyper_lora_mode)
        self.num_read_stages = max(1, min(3, int(num_read_stages)))

        # Apply selective unfreezing on the pretrained trunk (preserves pretrained knowledge!)
        self._apply_unfreeze_policy()

        # Giant external sparse graded lattice (Speed 1) + collision-free ExactKVBank (Speed 2)
        self.lattice_config = lattice_config or LatticeConfig(
            key_dim=512,
            value_dim=1024,
            simplex_dim=16,
            num_paths=8,
            dyadic_depths=(2, 3, 4, 5, 6, 7, 8),
            router_hidden_dim=1024,
            router_num_layers=2,
            dtype="int4",
            seed=seed,
        )
        self.memory = DifferentiableLatticeMemory(self.lattice_config)
        self.exact_kv_bank = ExactKVBank()

        self.stage_after_layers: list[int] = []
        if self.num_read_stages >= 2 and len(self.upper_layers) >= 2:
            if self.num_read_stages == 2 or len(self.upper_layers) < 3:
                self.stage_after_layers = [self.upper_layers[len(self.upper_layers) // 2 - 1]]
            else:
                c1 = self.upper_layers[max(0, len(self.upper_layers) // 3 - 1)]
                c2 = self.upper_layers[max(c1 - self.upper_layers[0] + 1, (2 * len(self.upper_layers)) // 3 - 1)]
                self.stage_after_layers = [c1, c2] if c2 > c1 else [c1]

        # ONE canonical key space shared across writing (at query_layer), reading (stage 0 & stage > 0),
        # multi-query offsets, ExactKVBank, and DifferentiableLatticeMemory!
        self.mq_projector = UnifiedKeySpace(
            self.hidden_size,
            self.lattice_config.key_dim,
            num_queries=self.num_queries,
            num_extra_stages=len(self.stage_after_layers),
            seed=seed,
        )
        self.stage_projectors = nn.ModuleList()  # kept empty for backward-compat attribute access

        # Shared-backbone per-token KV writer (ZERO duplicate attention layers! OmniDeBERTa ITSELF
        # runs bidir_chunk during causal ingestion and reverse_causal_suffix during hindsight!)
        self.per_token_writer = PerTokenKVWriter(
            hidden_dim=self.hidden_size,
            key_dim=self.lattice_config.key_dim,
            value_dim=self.lattice_config.value_dim,
            num_heads=self.num_heads,
            kv_slots_per_entry=1,
            use_external_context=True,
            seed=seed + 303,
        )
        # Compact self-supervised token reconstruction probe (value_dim -> embedding_size=256 tied wte!)
        emb_dim = int(cfg.embedding_size)
        self.tok_recon_probe = nn.Linear(self.lattice_config.value_dim, emb_dim, bias=False)
        nn.init.normal_(self.tok_recon_probe.weight, std=1.0 / math.sqrt(self.lattice_config.value_dim))
        # Lightweight single-trunk continuous self-conditioning for chunk-wise & rolling loop generation
        self.soft_draft_carry = SoftDraftCarry(self.hidden_size, max_draft_slots=64)

        # All 5 wide injection channels over ALL Q*(1+L+P) + exact_kv_top_k slots!
        rich_k = self.num_queries * (1 + self.memory.num_levels + self.lattice_config.num_paths)
        max_slots = max(64, rich_k + self.exact_kv_top_k)
        ctx_dim = int(channel_context_dim)
        self.kv_editor = KBKVEditor(
            hidden_dim=self.hidden_size,
            value_dim=self.lattice_config.value_dim,
            num_kv_heads=self.num_heads,  # DeBERTa uses MHA (12 KV heads)
            head_dim=self.head_dim,
            target_layers=self.upper_layers,
            num_kv_prefix_tokens=num_kv_prefix_tokens,
            context_dim=ctx_dim,
            max_slots=max_slots,
            init_gate=init_gate,
        )
        lora_ctx = min(ctx_dim, 256) if self.hyper_lora_mode == "direct" else ctx_dim
        self.ffn_hyper_lora = KBFFNHyperLoRA(
            hidden_dim=self.hidden_size,
            value_dim=self.lattice_config.value_dim,
            target_layers=self.upper_layers,
            rank=hyper_lora_rank,
            direct_rank=max(4, min(16, hyper_lora_rank // 2)),
            mode=self.hyper_lora_mode,
            context_dim=lora_ctx,
            max_slots=max_slots,
            init_gate=init_gate,
        )
        self.control_projector = KBControlProjector(
            hidden_dim=self.hidden_size,
            value_dim=self.lattice_config.value_dim,
            target_layers=self.upper_layers,
            context_dim=ctx_dim,
            max_slots=max_slots,
            init_gate=init_gate,
        )
        self.memory_token_reader = KBMemoryTokenReader(
            hidden_dim=self.hidden_size,
            value_dim=self.lattice_config.value_dim,
            context_dim=ctx_dim,
            max_slots=max_slots,
            init_gate=init_gate,
        )

        # Warm-start slot priors toward full-lattice sum + curved-walk paths (matching NanoLattice)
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

    def _apply_unfreeze_policy(self) -> None:
        # Always freeze unused vision/audio stems & image/audio experts in text-only runs!
        for p in self.om.parameters():
            p.requires_grad_(self.unfreeze_mode == "all")
        if self.unfreeze_mode == "upper":
            for li in self.upper_layers:
                lyr = self.om.model.encoder.layer[li]
                for p in lyr.attention.parameters():
                    p.requires_grad_(True)
                if lyr.intermediate is not None:
                    for p in lyr.intermediate.parameters():
                        p.requires_grad_(True)
                if lyr.output is not None:
                    for p in lyr.output.parameters():
                        p.requires_grad_(True)
            # Keep lm_head dense/LN gently trainable (decoder shares word_embeddings!)
            for name, p in self.om.lm_head.named_parameters():
                if "decoder" not in name:
                    p.requires_grad_(True)
        # Always freeze image/audio stems & experts when unused (prevents dead grad overhead)
        emb = self.om.model.embeddings
        if emb.image_stem is not None:
            for p in emb.image_stem.parameters():
                p.requires_grad_(False)
        if emb.audio_stem is not None:
            for p in emb.audio_stem.parameters():
                p.requires_grad_(False)
        for lyr in self.om.model.encoder.layer:
            for attr in ("image_intermediate", "image_output", "audio_intermediate", "audio_output"):
                mod = getattr(lyr, attr, None)
                if mod is not None:
                    for p in mod.parameters():
                        p.requires_grad_(False)

    def active_param_count(self) -> int:
        """Text-active OmniDeBERTa params (~115M) + router + projectors + 5 injection channels."""
        # Count text-path parameters of OmniDeBERTa (excludes image/audio stems & non-text FFN experts)
        om_text = 0
        for n, p in self.om.named_parameters():
            if any(k in n for k in ("image_stem", "audio_stem", "image_intermediate", "image_output", "audio_intermediate", "audio_output")):
                continue
            om_text += p.numel()
        kb_ctrl = (
            sum(p.numel() for p in self.memory.router.parameters())
            + sum(p.numel() for p in self.memory.walker.parameters())
            + self.memory.level_logits.numel()
            + sum(p.numel() for p in self.mq_projector.parameters())
            + sum(p.numel() for proj in self.stage_projectors for p in proj.parameters())
            + sum(p.numel() for p in self.kv_editor.parameters())
            + sum(p.numel() for p in self.ffn_hyper_lora.parameters())
            + sum(p.numel() for p in self.control_projector.parameters())
            + sum(p.numel() for p in self.memory_token_reader.parameters())
            + sum(p.numel() for p in self.soft_draft_carry.parameters())
        )
        return om_text + kb_ctrl

    def stored_memory_param_count(self) -> int:
        return self.lattice_config.total_value_params()

    def _build_rel_and_mask(
        self,
        attention_mask: torch.Tensor,  # (B, L) bool/int
        *,
        attn_mode: str = "bidir_chunk",
        num_chunks_per_seq: int = 1,
        prefix_len: int | None = None,
        dtype: torch.dtype,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor, tuple[int, int, int] | None]:
        """Return ``(relative_pos, additive_mask, rc_info)`` for OmniDebertaEncoder."""
        enc = self.om.model.encoder
        bsz, seq_len = attention_mask.shape
        dev = attention_mask.device
        valid = attention_mask.bool()
        rc_info: tuple[int, int, int] | None = None

        if attn_mode == "reverse_causal_suffix" and num_chunks_per_seq > 1 and bsz % num_chunks_per_seq == 0:
            c_cnt = int(num_chunks_per_seq)
            b_seq = bsz // c_cnt
            tot_l = c_cnt * seq_len
            rc_info = (b_seq, c_cnt, seq_len)
            # Chunk-local relative positions (0..W-1 repeated per chunk) so suffix positions align w/ causal ingestion!
            local_pos = (torch.arange(tot_l, device=dev) % seq_len)[None]
            rel_pos = None
            if enc.rel_embeddings is not None:
                from math import ceil  # noqa: F401
                # Reuse encoder's exact relative position bucketing helper
                span = enc.position_buckets if enc.position_buckets > 0 else enc.max_relative_positions
                rel_mat = local_pos[:, :, None] - local_pos[:, None, :]
                rel_mat = torch.clamp(rel_mat + span, 0, 2 * span - 1)
                rel_pos = (rel_mat[:, None], torch.clamp(-(local_pos[:, :, None] - local_pos[:, None, :]) + span, 0, 2 * span - 1)[:, None])

            c_idx = torch.arange(tot_l, device=dev) // seq_len
            rc_allow = (c_idx[None, :] >= c_idx[:, None])[None, None, :, :]  # k_c >= q_c (NEVER prefix k_c < q_c!)
            v_flat = valid.reshape(b_seq, tot_l)
            key_ok = v_flat[:, None, None, :]
            allow = rc_allow & key_ok
            # Guard any all-pad row against softmax NaN
            has_any = allow.any(dim=-1, keepdim=True)
            allow = torch.cat([allow[..., :1] | ~has_any, allow[..., 1:]], dim=-1)
            return rel_pos, _make_additive_mask(allow, dtype), rc_info

        # Standard seq_len path (bidir_chunk, prefix_bidir, causal)
        rel_pos = None
        if enc.rel_embeddings is not None:
            span = enc.position_buckets if enc.position_buckets > 0 else enc.max_relative_positions
            order = torch.arange(seq_len, device=dev)[None]
            diff = order[:, :, None] - order[:, None, :]
            # Match OmniDeBERTa log bucketing cleanly via exact signed clamp if within bucket mid, else log-bucket
            mid = span // 2
            abs_d = diff.abs()
            sign_d = torch.sign(diff)
            safe_abs = torch.where(abs_d < mid, torch.full_like(abs_d, max(1, mid - 1)), abs_d).float()
            denom = math.log(max(2.0, float(enc.max_relative_positions - 1) / max(1.0, float(mid))))
            log_d = torch.ceil(torch.log(safe_abs / max(1.0, float(mid))) / denom * max(1, mid - 1)) + mid
            bucket = torch.where(abs_d <= mid, diff, log_d.long() * sign_d)
            rel_pos = (
                torch.clamp(bucket + span, 0, 2 * span - 1)[:, None],
                torch.clamp(-bucket + span, 0, 2 * span - 1)[:, None],
            )

        key_ok = valid[:, None, None, :]
        if attn_mode == "prefix_bidir" and prefix_len is not None:
            pos = torch.arange(seq_len, device=dev)
            pref = max(0, min(seq_len, int(prefix_len)))
            # Exact pretrained bidirectional prompt (< P) with 0.0 draft->prompt leak + bidir draft (>= P)!
            is_pref_q = pos[:, None] < pref
            pb_allow = torch.where(is_pref_q, pos[None, :] < pref, torch.ones((seq_len, seq_len), dtype=torch.bool, device=dev))
            allow = pb_allow[None, None, :, :] & key_ok
        elif attn_mode == "causal":
            pos = torch.arange(seq_len, device=dev)
            c_allow = (pos[None, :] <= pos[:, None])[None, None, :, :]
            allow = c_allow & key_ok
        else:
            allow = key_ok.expand(bsz, 1, seq_len, seq_len)

        has_any = allow.any(dim=-1, keepdim=True)
        allow = torch.cat([allow[..., :1] | ~has_any, allow[..., 1:]], dim=-1)
        return rel_pos, _make_additive_mask(allow, dtype), None

    def _run_om_layer(
        self,
        layer_idx: int,
        hidden: torch.Tensor,
        add_mask: torch.Tensor,
        rel_pos: tuple[torch.Tensor, torch.Tensor] | None,
        rel_emb: torch.Tensor | None,
        routing: Any,
        *,
        kb_payload: dict[str, Any] | None = None,
        prefix_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        rect_rel_pos: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        layer = self.om.model.encoder.layer[layer_idx]
        attn_mod = layer.attention.self
        query = attn_mod.split_heads(attn_mod.query_proj(hidden))
        key = attn_mod.split_heads(attn_mod.key_proj(hidden))
        value = attn_mod.split_heads(attn_mod.value_proj(hidden))

        # Channel 2: Pre-bias additive K/V edits (no RoPE fighting delta_k in DeBERTa!)
        st_kb = int(kb_payload.get("slice_start", 0)) if kb_payload is not None else 0
        if kb_payload is not None:
            dk = kb_payload["delta_k"].get(layer_idx)
            dv = kb_payload["delta_v"].get(layer_idx)
            if dk is not None:
                dk_t = dk.transpose(1, 2).to(device=key.device, dtype=key.dtype)
                key = (key + dk_t) if st_kb == 0 else torch.cat((key[:, :, :st_kb, :], key[:, :, st_kb:, :] + dk_t), dim=2)
            if dv is not None:
                dv_t = dv.transpose(1, 2).to(device=value.device, dtype=value.dtype)
                value = (value + dv_t) if st_kb == 0 else torch.cat((value[:, :, :st_kb, :], value[:, :, st_kb:, :] + dv_t), dim=2)

        if prefix_kv is not None:
            pk_c, pv_c = prefix_kv
            key_all = torch.cat((pk_c.to(device=key.device, dtype=key.dtype), key), dim=2)
            val_all = torch.cat((pv_c.to(device=value.device, dtype=value.dtype), value), dim=2)
            pos_bias = (
                _rect_position_bias(attn_mod, query, key_all, rect_rel_pos[0], rect_rel_pos[1], rel_emb)
                if (rect_rel_pos is not None and rel_emb is not None)
                else None
            )
        else:
            key_all, val_all = key, value
            pos_bias = attn_mod.position_bias(query, key_all, rel_pos, rel_emb) if (rel_pos is not None and rel_emb is not None) else None

        full_bias = add_mask.to(query.dtype) if pos_bias is None else (pos_bias.to(query.dtype) + add_mask.to(query.dtype))
        attn_out = F.scaled_dot_product_attention(
            query, key_all, val_all, attn_mask=full_bias, dropout_p=0.0, scale=1.0 / attn_mod.scale
        )

        # Channel 1: Direct virtual KB KV prefix tokens (exact 0 -> 0 on blank KB!)
        if kb_payload is not None:
            pk = kb_payload["prefix_k"].get(layer_idx)
            pv = kb_payload["prefix_v"].get(layer_idx)
            if pk is not None and pv is not None:
                sink = kb_payload["prefix_sink"].get(layer_idx)
                if st_kb == 0:
                    attn_out = attn_out + attend_kb_prefix(query, pk, pv, 1.0 / attn_mod.scale, sink_logit=sink)
                else:
                    p_add = attend_kb_prefix(query[:, :, st_kb:, :], pk, pv, 1.0 / attn_mod.scale, sink_logit=sink)
                    attn_out = torch.cat((attn_out[:, :, :st_kb, :], attn_out[:, :, st_kb:, :] + p_add), dim=2)

        attn_out = attn_out.transpose(1, 2).contiguous().reshape(*hidden.shape[:-1], -1)
        attn_res = layer.attention.output(attn_out, hidden)

        # Modality-routed FFN (uses exact pretrained text/image/audio experts!)
        if routing is None:
            ffn_out = layer.output(layer.intermediate(attn_res), attn_res)
        else:
            shape = attn_res.shape
            groups = attn_res.reshape(-1, shape[-1])[routing.order].split(routing.counts)
            outs = []
            for expert, grp in zip(layer.experts(), groups):
                if expert is not None:
                    inter_m, out_m = expert
                    outs.append(out_m(inter_m(grp), grp))
            ffn_out = torch.cat(outs)[routing.inverse].view(shape)

        # Channel 3: Direct per-token nonlinear FFN fast weights (A_kb, B_kb)
        if kb_payload is not None and kb_payload["ffn_lora_cb"] is not None:
            xn_in = rms_norm(attn_res if st_kb == 0 else attn_res[:, st_kb:, :])
            d_ffn = kb_payload["ffn_lora_cb"](layer_idx, xn_in)
            if d_ffn is not None:
                d_ffn_t = d_ffn.to(device=ffn_out.device, dtype=ffn_out.dtype)
                ffn_out = (ffn_out + d_ffn_t) if st_kb == 0 else torch.cat((ffn_out[:, :st_kb, :], ffn_out[:, st_kb:, :] + d_ffn_t), dim=1)

        # Channel 4: Full-lattice multi-layer control/steering vectors
        if kb_payload is not None:
            ctrl = kb_payload["control_deltas"].get(layer_idx)
            if ctrl is not None:
                c_t = ctrl.to(device=ffn_out.device, dtype=ffn_out.dtype)
                ffn_out = (ffn_out + c_t) if st_kb == 0 else torch.cat((ffn_out[:, :st_kb, :], ffn_out[:, st_kb:, :] + c_t), dim=1)
        if return_kv:
            return ffn_out, key_all, val_all
        return ffn_out

    def _encode_lower(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        attn_mode: str = "bidir_chunk",
        num_chunks_per_seq: int = 1,
        prefix_len: int | None = None,
        through_layer: int | None = None,
        tap_layer: int | None = None,
        draft_override: tuple[int, torch.Tensor] | None = None,  # (start_idx, embeds [B, D, H])
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor | None, Any, tuple[int, int, int] | None, torch.Tensor | None]:
        if attention_mask is None:
            attention_mask = input_ids != self.pad_token_id
        mod_ids = self.om.model.get_modality_ids(input_ids)
        hidden = self.om.model.embeddings(input_ids, attention_mask, mod_ids)
        if draft_override is not None:
            d_st, d_emb = draft_override
            d_end = d_st + d_emb.shape[1]
            hidden = torch.cat((hidden[:, :d_st, :], d_emb.to(hidden.dtype), hidden[:, d_end:, :]), dim=1)
        routing = self.om.model.get_expert_routing(input_ids, mod_ids) if self.om.config.modal_experts else None
        rel_pos, add_mask, rc_info = self._build_rel_and_mask(
            attention_mask, attn_mode=attn_mode, num_chunks_per_seq=num_chunks_per_seq, prefix_len=prefix_len, dtype=hidden.dtype
        )
        rel_emb = self.om.model.encoder.get_rel_embedding()
        if rc_info is not None:
            b_seq, c_cnt, w_len = rc_info
            # Reshape (B_seq*C, W, D) -> (B_seq, C*W, D) for exact full-resolution cross-chunk attention!
            hidden = hidden.view(b_seq, c_cnt * w_len, self.hidden_size)
            routing = None  # text-only reverse-causal suffix hindsight
        end_li = self.query_layer if through_layer is None else max(0, min(self.num_layers - 1, int(through_layer)))
        tapped: torch.Tensor | None = None
        for li in range(end_li + 1):
            hidden = self._run_om_layer(li, hidden, add_mask, rel_pos, rel_emb, routing, kb_payload=None)
            if tap_layer is not None and li == int(tap_layer):
                tapped = hidden
        return hidden, add_mask, rel_pos, rel_emb, routing, rc_info, tapped

    def encode_per_token_kv(
        self,
        doc_ids: torch.Tensor,
        cue_positions: torch.Tensor | None = None,
        end_positions: torch.Tensor | None = None,
        *,
        pad_id: int | None = None,
        detach_backbone: bool = False,
        salience_top_k: int | None = None,
        num_chunks_per_seq: int = 1,
        use_suffix: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode docs/chunks using the shared OmniDeBERTa trunk:
        - **Keys** are tapped at exact ``query_layer`` (layer 7) through the single canonical
          ``UnifiedKeySpace`` so write keys and read queries live in ONE exact shared key space!
        - **Values** come from full depth (all 16 layers, EmbeddingGemma-2 semantic depth!)."""
        pid = self.pad_token_id if pad_id is None else int(pad_id)
        valid_mask = (doc_ids != pid) if pid >= 0 else torch.ones_like(doc_ids, dtype=torch.bool)
        mode = "reverse_causal_suffix" if (use_suffix and num_chunks_per_seq > 1) else "bidir_chunk"
        end_li = (self.num_layers - 1) if self.writer_depth == "full" else self.query_layer
        ctx = torch.no_grad() if detach_backbone else torch.enable_grad()
        with ctx:
            h_doc, _, _, _, _, rc_info, h_key = self._encode_lower(
                doc_ids,
                valid_mask,
                attn_mode=mode,
                num_chunks_per_seq=num_chunks_per_seq,
                through_layer=end_li,
                tap_layer=self.query_layer,
            )
            if h_key is None:
                h_key = h_doc
            if rc_info is not None:
                b_seq, c_cnt, w_len = rc_info
                h_doc = h_doc.view(b_seq * c_cnt, w_len, self.hidden_size)
                h_key = h_key.view(b_seq * c_cnt, w_len, self.hidden_size)
            emb_raw = self.om.model.embeddings.word_embeddings(doc_ids)
            if self.om.model.embeddings.embed_proj is not None:
                emb_proj = rms_norm(self.om.model.embeddings.embed_proj(emb_raw))
            else:
                emb_proj = rms_norm(emb_raw)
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
            h_target_override=emb_proj.to(h_doc.dtype),
            num_chunks_per_seq=num_chunks_per_seq,
            use_suffix=use_suffix,
        )

    def per_token_val_recon_loss(
        self,
        w_vals: torch.Tensor,
        target_ids: torch.Tensor,
        emit_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not bool(emit_mask.any().item()):
            return w_vals.new_zeros((), dtype=torch.float32)
        v_act = w_vals[emit_mask]
        t_act = target_ids[emit_mask]
        if v_act.shape[0] > 512:
            sel = torch.linspace(0, v_act.shape[0] - 1, steps=512, device=v_act.device).long()
            v_act, t_act = v_act[sel], t_act[sel]
        pred_e = F.normalize(self.tok_recon_probe(v_act.to(self.tok_recon_probe.weight.dtype)).float(), dim=-1, eps=1e-6)
        tgt_e = F.normalize(self.om.model.embeddings.word_embeddings(t_act).detach().float(), dim=-1, eps=1e-6)
        # In-batch InfoNCE avoids materializing a giant (512, 128100) logit matrix every step!
        logits = (pred_e @ tgt_e.T) * 14.0
        labels = torch.arange(logits.shape[0], device=logits.device)
        return F.cross_entropy(logits, labels)

    @torch.no_grad()
    def ingest_per_token_documents(
        self,
        doc_ids: torch.Tensor,
        *,
        batch_size: int = 32,
        clear_first: bool = True,
        salience_top_k: int | None = None,
    ) -> int:
        was_train = self.training
        self.eval()
        total = 0
        try:
            batches: list[tuple[torch.Tensor, torch.Tensor]] = []
            ex_t_list: list[torch.Tensor] = []
            ex_d_list: list[torch.Tensor] = []
            dev = next(self.parameters()).device
            for st in range(0, doc_ids.shape[0], batch_size):
                end = min(st + batch_size, doc_ids.shape[0])
                b_ids = doc_ids[st:end].to(dev)
                kb, vb, mb, tb, _ = self.encode_per_token_kv(
                    b_ids, detach_backbone=True, salience_top_k=salience_top_k, use_suffix=False
                )
                db = torch.arange(st, end, device=dev, dtype=torch.long).unsqueeze(1).expand_as(mb)
                vk, vv = kb[mb], vb[mb]
                if vk.shape[0] > 0:
                    batches.append((vk, vv))
                    ex_t_list.append(tb[mb])
                    ex_d_list.append(db[mb])
                    total += int(vk.shape[0])
            if batches:
                self.memory.write_two_pass(batches, clear_first=clear_first)
                if self.exact_kv_top_k > 0:
                    all_k = torch.cat([b[0] for b in batches], dim=0)
                    all_v = torch.cat([b[1] for b in batches], dim=0)
                    all_t = torch.cat(ex_t_list, dim=0)
                    all_d = torch.cat(ex_d_list, dim=0)
                    if clear_first or self.exact_kv_bank.keys_u is None or self.exact_kv_bank.vals is None:
                        self.exact_kv_bank.set_entries(all_k, all_v, target_ids=all_t, doc_ids=all_d)
                    else:
                        if self.exact_kv_bank.doc_ids is not None and self.exact_kv_bank.doc_ids.numel() > 0:
                            all_d = all_d + (int(self.exact_kv_bank.doc_ids.max().item()) + 1)
                        self.exact_kv_bank.append_entries(all_k, all_v, target_ids=all_t, doc_ids=all_d)
            elif clear_first:
                self.memory.clear()
                self.exact_kv_bank.clear()
            return total
        finally:
            if was_train:
                self.train()

    def _build_kb_payload(
        self,
        h_mid_full: torch.Tensor,
        *,
        slice_start: int = 0,
        kb_dropout: float = 0.0,
        blank_kb: bool = False,
        sparse_leaves: list[tuple[int, torch.Tensor, torch.Tensor]] | None = None,
        sparse_overlay: SparseLatticeOverlay | None = None,
        direct_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        exact_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        disabled_channels: Sequence[str] | None = None,
        stage_idx: int = 0,
    ) -> tuple[dict[str, Any], torch.Tensor, dict[str, torch.Tensor]]:
        h_mid = h_mid_full[:, slice_start:, :] if (slice_start > 0 and slice_start < h_mid_full.shape[1]) else h_mid_full
        bsz, seq_len, _ = h_mid.shape
        rich_k = self.num_queries * (1 + self.memory.num_levels + self.lattice_config.num_paths)
        off = frozenset(disabled_channels) if disabled_channels else frozenset()
        proj = self.mq_projector

        if blank_kb:
            slots = h_mid.new_zeros((bsz, seq_len, rich_k, self.lattice_config.value_dim))
            scores = h_mid.new_zeros((bsz, seq_len, rich_k), dtype=torch.float32)
            aux_loss = h_mid.new_zeros((), dtype=torch.float32)
        elif direct_kv is not None:
            k_mem, v_mem = direct_kv
            multi_q = proj.encode_read_queries(h_mid_full, stage_idx=stage_idx, slice_start=slice_start)
            n_mem = int(k_mem.shape[0])
            if n_mem == 0:
                slots = h_mid.new_zeros((bsz, seq_len, 1, self.lattice_config.value_dim))
                scores = h_mid.new_zeros((bsz, seq_len, 1), dtype=torch.float32)
            else:
                qn = F.normalize(multi_q.float(), dim=-1, eps=1e-6)
                kn = F.normalize(k_mem.float(), dim=-1, eps=1e-6)
                sc_all = 0.5 * (torch.einsum("btqd,nd->btqn", qn, kn).amax(dim=-2) + 1.0)
                cap = max(rich_k, 128)
                if n_mem <= cap:
                    scores = sc_all
                    slots = v_mem.to(device=h_mid.device, dtype=h_mid.dtype).view(1, 1, n_mem, -1).expand(bsz, seq_len, n_mem, -1)
                else:
                    top_idx = torch.topk(sc_all.detach(), k=cap, dim=-1).indices
                    scores = sc_all.gather(-1, top_idx)
                    slots = v_mem.to(device=h_mid.device, dtype=h_mid.dtype).index_select(0, top_idx.reshape(-1)).view(bsz, seq_len, cap, -1)
            aux_loss = 0.5 * proj.diversity_loss(multi_q) if self.training else h_mid.new_zeros(())
        else:
            multi_q = torch.nan_to_num(
                proj.encode_read_queries(h_mid_full, stage_idx=stage_idx, slice_start=slice_start),
                nan=0.0, posinf=10.0, neginf=-10.0,
            )
            if self.training and sparse_leaves is None and torch.is_grad_enabled() and h_mid.is_cuda:
                # Recompute closed-loop 7-level FP32 walker intermediates during backward instead of holding
                # ~25 GB of per-level (B*T*Q, P, value_dim) tensors simultaneously across stages!
                if sparse_overlay is not None:
                    n_lvl = len(sparse_overlay.delta_masses)
                    ov_tensors = (*sparse_overlay.delta_masses, *sparse_overlay.delta_val_sums)

                    def _ckpt_read_ov(mq: torch.Tensor, *ov_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                        ov_cur = SparseLatticeOverlay(
                            sorted_ids=sparse_overlay.sorted_ids,
                            delta_masses=list(ov_flat[:n_lvl]),
                            delta_val_sums=list(ov_flat[n_lvl:]),
                        )
                        b_cur = self.memory.retrieve_multi_query_bank(mq, mode="rich_sum", sparse_overlay=ov_cur)
                        return b_cur.shared_payloads, b_cur.scores.float()

                    slots, scores = grad_checkpoint(_ckpt_read_ov, multi_q, *ov_tensors, use_reentrant=True)
                else:
                    def _ckpt_read_plain(mq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                        b_cur = self.memory.retrieve_multi_query_bank(mq, mode="rich_sum")
                        return b_cur.shared_payloads, b_cur.scores.float()

                    slots, scores = grad_checkpoint(_ckpt_read_plain, multi_q, use_reentrant=True)
            else:
                bank = self.memory.retrieve_multi_query_bank(
                    multi_q, mode="rich_sum", sparse_leaves=sparse_leaves, sparse_overlay=sparse_overlay
                )
                slots = bank.shared_payloads
                scores = bank.scores.float()
            if self.exact_kv_top_k > 0:
                ex_hit = self.exact_kv_bank.lookup(multi_q, self.exact_kv_top_k, extra_kv=exact_kv)
                if ex_hit is not None:
                    ex_s, ex_sc = ex_hit
                    slots = torch.cat((slots, ex_s.to(dtype=slots.dtype)), dim=-2)
                    scores = torch.cat((scores, ex_sc.to(dtype=scores.dtype)), dim=-1)
            if self.training:
                fq = multi_q.reshape(-1, self.lattice_config.key_dim)[:512]
                aux_loss = self.memory.router.diversity_and_balance_loss(self.memory.router(fq)) + 0.5 * proj.diversity_loss(multi_q)
            else:
                aux_loss = h_mid.new_zeros(())
            if kb_dropout > 0.0 and self.training:
                km = (torch.rand_like(scores) >= float(kb_dropout)).float()
                slots = slots * km.unsqueeze(-1).to(slots.dtype)
                scores = scores * km

        use_kv_edits = "kv_edits" not in off
        use_prefix_kv = "prefix_kv" not in off
        use_ffn_lora = "ffn_hyperlora" not in off
        use_control = "control_vectors" not in off
        use_mtr = "memory_token_reader" not in off
        if self.training and not blank_kb and self.channel_dropout_prob > 0.0:
            active_n = [n for n, fl in (("prefix_kv", use_prefix_kv), ("kv_edits", use_kv_edits), ("ffn_hyperlora", use_ffn_lora), ("control_vectors", use_control), ("memory_token_reader", use_mtr)) if fl]
            if len(active_n) >= 2:
                kept = [n for n in active_n if float(torch.rand((), device=h_mid.device).item()) >= self.channel_dropout_prob]
                if not kept:
                    kept = [active_n[int(torch.randint(0, len(active_n), (1,), device=h_mid.device).item())]]
                ks = set(kept)
                use_prefix_kv = use_prefix_kv and ("prefix_kv" in ks)
                use_kv_edits = use_kv_edits and ("kv_edits" in ks)
                use_ffn_lora = use_ffn_lora and ("ffn_hyperlora" in ks)
                use_control = use_control and ("control_vectors" in ks)
                use_mtr = use_mtr and ("memory_token_reader" in ks)

        # Exact 0 -> 0 blank-KB check: skip all 5 channel ops completely when blank_kb=True!
        if blank_kb:
            return (
                {"delta_k": {}, "delta_v": {}, "prefix_k": {}, "prefix_v": {}, "prefix_sink": {}, "ffn_lora_cb": None, "control_deltas": {}, "mtr_cb": None, "mtr_holder": [], "_cores": {}, "_mtr_kv": None, "_scores": None, "_ch_scale": 1.0},
                aux_loss,
                {f"{c}_norm": h_mid.new_zeros(()) for c in ("prefix", "kv_delta", "lora_core", "control")},
            )

        n_act = sum(int(fl) for fl in (use_prefix_kv, use_kv_edits, use_ffn_lora, use_control, use_mtr))
        ch_scale = (1.0 / math.sqrt(float(max(1, n_act)))) if self.channel_norm_mode == "inv_sqrt_active" else 1.0

        slots_b = _soft_rms_bound(slots)
        if use_kv_edits or use_prefix_kv:
            dk, dv, pk, pv, ps = self.kv_editor(slots_b, scores, h_mid, pre_bounded=True)
            if not use_kv_edits:
                dk, dv = {}, {}
            elif ch_scale != 1.0:
                dk = {li: v * ch_scale for li, v in dk.items()}
                dv = {li: v * ch_scale for li, v in dv.items()}
            if not use_prefix_kv:
                pk, pv, ps = {}, {}, {}
            elif ch_scale != 1.0:
                # Scale value vectors (leave prefix_k sharpness intact!)
                pv = {li: v * ch_scale for li, v in pv.items()}
        else:
            dk, dv, pk, pv, ps = {}, {}, {}, {}, {}

        if use_ffn_lora:
            cores = self.ffn_hyper_lora.build_layer_fn(slots_b, scores, h_mid, pre_bounded=True)

            def ffn_cb(li: int, xn: torch.Tensor) -> torch.Tensor | None:
                d_f = self.ffn_hyper_lora.apply_layer(li, xn, cores)
                return (d_f * ch_scale) if (d_f is not None and ch_scale != 1.0) else d_f
        else:
            cores, ffn_cb = {}, None

        ctrl_d = self.control_projector(slots_b, scores, h_mid, pre_bounded=True) if use_control else {}
        if ch_scale != 1.0 and ctrl_d:
            ctrl_d = {li: v * ch_scale for li, v in ctrl_d.items()}
        mtr_holder: list[torch.Tensor] = []
        if use_mtr:
            mk, mv = self.memory_token_reader.prepare_kv(slots_b, pre_bounded=True)

            def mtr_cb(hf: torch.Tensor, pl: torch.Tensor) -> torch.Tensor | None:
                dm = self.memory_token_reader.apply(hf, pl, mk, mv, scores)
                if dm is not None and ch_scale != 1.0:
                    dm = dm * ch_scale
                mtr_holder.append(dm.detach().float().abs().max())
                return dm
            mtr_kv_ref: tuple[torch.Tensor, torch.Tensor] | None = (mk, mv)
        else:
            mtr_cb = None
            mtr_kv_ref = None

        diag = {
            "prefix_norm": sum(v.detach().float().abs().max() for v in pv.values()) if pv else h_mid.new_zeros(()),
            "kv_delta_norm": sum(v.detach().float().abs().max() for v in dv.values()) if dv else h_mid.new_zeros(()),
            "lora_core_norm": sum(
                (c[0].detach().float().abs().max() * c[1].detach().float().abs().max() * ch_scale / math.sqrt(float(self.hidden_size * max(1, self.ffn_hyper_lora.rank))))
                if isinstance(c, tuple)
                else c.detach().float().abs().max() * ch_scale
                for c in cores.values()
            ) if cores else h_mid.new_zeros(()),
            "control_norm": sum(c.detach().float().abs().max() for c in ctrl_d.values()) if ctrl_d else h_mid.new_zeros(()),
            "_mtr_holder": mtr_holder,
        }
        pack = {
            "delta_k": dk,
            "delta_v": dv,
            "prefix_k": pk,
            "prefix_v": pv,
            "prefix_sink": ps,
            "ffn_lora_cb": ffn_cb,
            "control_deltas": ctrl_d,
            "mtr_cb": mtr_cb,
            "mtr_holder": mtr_holder,
            "_cores": cores,
            "_mtr_kv": mtr_kv_ref,
            "_scores": scores,
            "_ch_scale": ch_scale,
        }
        return pack, aux_loss, diag

    def _slice_kb_pack_from(self, pack: dict[str, Any], start_idx: int) -> dict[str, Any]:
        """Slice per-position tensors of a cached ``kb_pack`` to ``[:, start_idx:, ...]`` for O(W) prefix KV caching."""
        if int(pack.get("slice_start", 0)) == int(start_idx):
            out_p = dict(pack)
            out_p["slice_start"] = 0
            return out_p
        dk = {li: v[:, start_idx:] for li, v in pack["delta_k"].items()}
        dv = {li: v[:, start_idx:] for li, v in pack["delta_v"].items()}
        pk = {li: v[:, start_idx:] for li, v in pack["prefix_k"].items()}
        pv = {li: v[:, start_idx:] for li, v in pack["prefix_v"].items()}
        ps = pack["prefix_sink"]
        ctrl_d = {li: v[:, start_idx:] for li, v in pack["control_deltas"].items()}
        ch_scale = float(pack.get("_ch_scale", 1.0))

        cores_full = pack.get("_cores") or {}
        if cores_full:
            cores_s = {
                li: (c[0][:, start_idx:], c[1][:, start_idx:]) if isinstance(c, tuple) else c[:, start_idx:]
                for li, c in cores_full.items()
            }

            def ffn_cb_s(li: int, xn: torch.Tensor) -> torch.Tensor | None:
                d_f = self.ffn_hyper_lora.apply_layer(li, xn, cores_s)
                return (d_f * ch_scale) if (d_f is not None and ch_scale != 1.0) else d_f
        else:
            cores_s, ffn_cb_s = {}, None

        mtr_kv = pack.get("_mtr_kv")
        sc_full = pack.get("_scores")
        mtr_holder_s: list[torch.Tensor] = []
        if mtr_kv is not None and sc_full is not None:
            mk_s = mtr_kv[0][:, start_idx:]
            mv_s = mtr_kv[1][:, start_idx:]
            sc_s = sc_full[:, start_idx:]

            def mtr_cb_s(hf: torch.Tensor, pl: torch.Tensor) -> torch.Tensor | None:
                dm = self.memory_token_reader.apply(hf, pl, mk_s, mv_s, sc_s)
                if dm is not None and ch_scale != 1.0:
                    dm = dm * ch_scale
                mtr_holder_s.append(dm.detach().float().abs().max())
                return dm
        else:
            mtr_cb_s = None

        return {
            "delta_k": dk,
            "delta_v": dv,
            "prefix_k": pk,
            "prefix_v": pv,
            "prefix_sink": ps,
            "ffn_lora_cb": ffn_cb_s,
            "control_deltas": ctrl_d,
            "mtr_cb": mtr_cb_s,
            "mtr_holder": mtr_holder_s,
            "_cores": cores_s,
            "_mtr_kv": (mk_s, mv_s) if mtr_kv is not None and sc_full is not None else None,
            "_scores": sc_s if mtr_kv is not None and sc_full is not None else None,
            "_ch_scale": ch_scale,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
        attn_mode: str = "bidir_chunk",
        prefix_len: int | None = None,
        kb_dropout: float = 0.0,
        blank_kb: bool = False,
        sparse_leaves: list[tuple[int, torch.Tensor, torch.Tensor]] | None = None,
        sparse_overlay: SparseLatticeOverlay | None = None,
        direct_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        exact_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        disabled_channels: Sequence[str] | None = None,
        draft_override: tuple[int, torch.Tensor] | None = None,
        cached_stage_packs: dict[int, dict[str, Any]] | None = None,
        return_stage_packs: bool = False,
        return_hidden: bool = False,
        return_prefix_kv: bool = False,
    ) -> dict[str, Any]:
        if attention_mask is None:
            attention_mask = input_ids != self.pad_token_id
        pref_k_cache: dict[int, torch.Tensor] = {}
        pref_v_cache: dict[int, torch.Tensor] = {}
        do_cache_pref = bool(return_prefix_kv and attn_mode == "prefix_bidir" and prefix_len is not None and prefix_len > 0)
        p_cut = int(prefix_len) if (do_cache_pref and prefix_len is not None) else 0

        if do_cache_pref:
            mod_ids = self.om.model.get_modality_ids(input_ids)
            hidden = self.om.model.embeddings(input_ids, attention_mask, mod_ids)
            if draft_override is not None:
                d_st, d_emb = draft_override
                d_end = d_st + d_emb.shape[1]
                hidden = torch.cat((hidden[:, :d_st, :], d_emb.to(hidden.dtype), hidden[:, d_end:, :]), dim=1)
            routing = self.om.model.get_expert_routing(input_ids, mod_ids) if self.om.config.modal_experts else None
            rel_pos, add_mask, _ = self._build_rel_and_mask(
                attention_mask, attn_mode=attn_mode, prefix_len=prefix_len, dtype=hidden.dtype
            )
            rel_emb = self.om.model.encoder.get_rel_embedding()
            for li in range(self.query_layer + 1):
                hidden, k_li, v_li = self._run_om_layer(li, hidden, add_mask, rel_pos, rel_emb, routing, kb_payload=None, return_kv=True)  # type: ignore[misc]
                pref_k_cache[li] = k_li[:, :, :p_cut, :].contiguous()
                pref_v_cache[li] = v_li[:, :, :p_cut, :].contiguous()
        else:
            hidden, add_mask, rel_pos, rel_emb, routing, _, _ = self._encode_lower(
                input_ids, attention_mask, attn_mode=attn_mode, prefix_len=prefix_len, draft_override=draft_override
            )
        stage_packs_out: dict[int, dict[str, Any]] | None = {} if (return_stage_packs or do_cache_pref) else None
        kb_slice_start = (
            int(prefix_len)
            if (self.kb_query_scope == "draft_only" and attn_mode == "prefix_bidir" and prefix_len is not None and 0 < int(prefix_len) < int(hidden.shape[1]))
            else 0
        )
        if cached_stage_packs is not None and -1 in cached_stage_packs:
            # Loop reuse: skip router, Kuhn, giant-lattice gather & ExactKVBank lookup — reuse loop-0 payload!
            kb_pack = cached_stage_packs[-1]
            aux_l = hidden.new_zeros((), dtype=torch.float32)
            diag: dict[str, Any] = {f"{c}_norm": hidden.new_zeros(()) for c in ("prefix", "kv_delta", "lora_core", "control")}
        else:
            kb_pack, aux_l, diag = self._build_kb_payload(
                hidden,
                slice_start=kb_slice_start,
                kb_dropout=kb_dropout,
                blank_kb=blank_kb,
                sparse_leaves=sparse_leaves,
                sparse_overlay=sparse_overlay,
                direct_kv=direct_kv,
                exact_kv=exact_kv,
                disabled_channels=disabled_channels,
            )
            if kb_slice_start > 0:
                kb_pack["slice_start"] = kb_slice_start
        if stage_packs_out is not None:
            stage_packs_out[-1] = kb_pack
        aux_list = [aux_l]
        stage_map = {li: idx for idx, li in enumerate(self.stage_after_layers)}
        for li in self.upper_layers:
            if do_cache_pref:
                hidden, k_li, v_li = self._run_om_layer(li, hidden, add_mask, rel_pos, rel_emb, routing, kb_payload=kb_pack, return_kv=True)  # type: ignore[misc]
                pref_k_cache[li] = k_li[:, :, :p_cut, :].contiguous()
                pref_v_cache[li] = v_li[:, :, :p_cut, :].contiguous()
            else:
                hidden = self._run_om_layer(li, hidden, add_mask, rel_pos, rel_emb, routing, kb_payload=kb_pack)
            if li in stage_map:
                if cached_stage_packs is not None and li in cached_stage_packs:
                    kb_pack = cached_stage_packs[li]
                    aux_s = hidden.new_zeros((), dtype=torch.float32)
                    diag_s: dict[str, Any] = {}
                else:
                    kb_pack, aux_s, diag_s = self._build_kb_payload(
                        hidden,
                        slice_start=kb_slice_start,
                        kb_dropout=kb_dropout,
                        blank_kb=blank_kb,
                        sparse_leaves=sparse_leaves,
                        sparse_overlay=sparse_overlay,
                        direct_kv=direct_kv,
                        exact_kv=exact_kv,
                        disabled_channels=disabled_channels,
                        stage_idx=stage_map[li] + 1,
                    )
                    if kb_slice_start > 0:
                        kb_pack["slice_start"] = kb_slice_start
                if stage_packs_out is not None:
                    stage_packs_out[li] = kb_pack
                aux_list.append(aux_s)
                if diag_s.get("_mtr_holder"):
                    diag["_mtr_holder"] = diag_s["_mtr_holder"]
                for k_n in ("prefix_norm", "kv_delta_norm", "lora_core_norm", "control_norm"):
                    if k_n in diag and k_n in diag_s:
                        diag[k_n] = torch.maximum(diag[k_n], diag_s[k_n])

        pre_logits = self.om.lm_head(hidden)
        mtr_cb = kb_pack["mtr_cb"]
        active_mtr_holder = kb_pack.get("mtr_holder", [])
        st_mtr = int(kb_pack.get("slice_start", 0))
        if mtr_cb is not None:
            if st_mtr == 0:
                d_mtr = mtr_cb(hidden, pre_logits.float())
                logits = self.om.lm_head(hidden + d_mtr.to(hidden.dtype)) if d_mtr is not None else pre_logits
            else:
                d_mtr = mtr_cb(hidden[:, st_mtr:, :], pre_logits[:, st_mtr:, :].float())
                if d_mtr is not None:
                    l_post = self.om.lm_head(hidden[:, st_mtr:, :] + d_mtr.to(hidden.dtype))
                    logits = torch.cat((pre_logits[:, :st_mtr, :], l_post), dim=1)
                else:
                    logits = pre_logits
        else:
            logits = pre_logits

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)
        diag.pop("_mtr_holder", None)
        diag["mtr_norm"] = active_mtr_holder[-1] if active_mtr_holder else logits.new_zeros(())
        res_out: dict[str, Any] = {
            "logits": logits,
            "loss": loss,
            "aux_loss": sum(aux_list) / float(len(aux_list)),
            "extras": diag,
        }
        if return_hidden:
            res_out["hidden"] = hidden
        if stage_packs_out is not None:
            res_out["stage_packs"] = stage_packs_out
        if do_cache_pref:
            rect_rp = (rel_pos[0][:, :, p_cut:, :].contiguous(), rel_pos[1][:, :, :, p_cut:].contiguous()) if rel_pos is not None else None
            res_out["prefix_kv_cache"] = {
                "pref_k": pref_k_cache,
                "pref_v": pref_v_cache,
                "pref_valid": attention_mask[:, :p_cut].contiguous(),
                "rect_rel_pos": rect_rp,
                "rel_emb": rel_emb,
                "prefix_len": p_cut,
                "draft_stage_packs": {k: self._slice_kb_pack_from(v, p_cut) for k, v in (stage_packs_out or {}).items()},
            }
        return res_out

    def _forward_draft_with_prefix_cache(
        self,
        draft_ids: torch.Tensor,  # (B, D+1) including trailing [SEP]
        draft_embeds_override: torch.Tensor | None,  # (B, D, H) for open/carried draft positions
        prefix_kv_cache: dict[str, Any],
        *,
        draft_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact O(W) refinement forward over ONLY ``D+1`` draft tokens using cached prompt KV."""
        pref_k = prefix_kv_cache["pref_k"]
        pref_v = prefix_kv_cache["pref_v"]
        pref_valid = prefix_kv_cache["pref_valid"]
        rect_rp = prefix_kv_cache["rect_rel_pos"]
        rel_emb = prefix_kv_cache["rel_emb"]
        draft_packs = prefix_kv_cache["draft_stage_packs"]

        draft_valid = draft_ids != self.pad_token_id
        mod_d = self.om.model.get_modality_ids(draft_ids)
        hidden = self.om.model.embeddings(draft_ids, draft_valid, mod_d)
        if draft_embeds_override is not None:
            hidden = torch.cat((draft_embeds_override.to(hidden.dtype), hidden[:, draft_len:, :]), dim=1)
        routing = self.om.model.get_expert_routing(draft_ids, mod_d) if self.om.config.modal_experts else None
        key_valid = torch.cat((pref_valid, draft_valid), dim=1)
        allow = key_valid[:, None, None, :].expand(draft_ids.shape[0], 1, draft_ids.shape[1], key_valid.shape[1])
        has_any = allow.any(dim=-1, keepdim=True)
        allow = torch.cat([allow[..., :1] | ~has_any, allow[..., 1:]], dim=-1)
        add_mask = _make_additive_mask(allow, hidden.dtype)

        for li in range(self.query_layer + 1):
            hidden = self._run_om_layer(
                li, hidden, add_mask, None, rel_emb, routing,
                kb_payload=None, prefix_kv=(pref_k[li], pref_v[li]), rect_rel_pos=rect_rp,
            )  # type: ignore[assignment]
        kb_pack = draft_packs[-1]
        stage_set = set(self.stage_after_layers)
        for li in self.upper_layers:
            hidden = self._run_om_layer(
                li, hidden, add_mask, None, rel_emb, routing,
                kb_payload=kb_pack, prefix_kv=(pref_k[li], pref_v[li]), rect_rel_pos=rect_rp,
            )  # type: ignore[assignment]
            if li in stage_set and li in draft_packs:
                kb_pack = draft_packs[li]

        pre_logits = self.om.lm_head(hidden)
        mtr_cb = kb_pack["mtr_cb"]
        if mtr_cb is not None:
            d_mtr = mtr_cb(hidden, pre_logits.float())
            logits = self.om.lm_head(hidden + d_mtr.to(hidden.dtype)) if d_mtr is not None else pre_logits
        else:
            logits = pre_logits
        return logits[:, :draft_len, :], hidden[:, :draft_len, :]

    def run_suffix_hindsight_step(
        self,
        chunk_seq: torch.Tensor,  # (B, C, W) contiguous real-text chunks
        *,
        kb_dropout: float = 0.10,
        bg_chunks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Full-res unpooled reverse-causal suffix hindsight (chunk j sees k_c >= j, NEVER prefix < j!)."""
        bsz, n_c, w_len = chunk_seq.shape
        if n_c < 2:
            raise ValueError(f"Expected num_chunks >= 2, got {n_c}")
        flat = chunk_seq.reshape(bsz * n_c, w_len)
        wk_all, wv_all, wm_all, wtgt_all, _ = self.encode_per_token_kv(
            flat, pad_id=-1, num_chunks_per_seq=n_c, use_suffix=True
        )
        e_len = wk_all.shape[1]
        cut = int(torch.randint(0, n_c - 1, (1,), device=chunk_seq.device).item()) if n_c > 2 else 0
        reader = chunk_seq[:, cut, :]
        wk_mem = wk_all.view(bsz, n_c, e_len, -1)[:, cut + 1 :, :, :][wm_all.view(bsz, n_c, e_len)[:, cut + 1 :, :]]
        wv_mem = wv_all.view(bsz, n_c, e_len, -1)[:, cut + 1 :, :, :][wm_all.view(bsz, n_c, e_len)[:, cut + 1 :, :]]
        if bg_chunks is not None and bg_chunks.numel() > 0:
            with torch.no_grad():
                bk, bv, bm, _, _ = self.encode_per_token_kv(bg_chunks, pad_id=-1, use_suffix=False)
            if bool(bm.any().item()):
                wk_mem = torch.cat((wk_mem, bk[bm].detach()), dim=0)
                wv_mem = torch.cat((wv_mem, bv[bm].detach()), dim=0)

        # Masked LM prediction on the prefix chunk conditioned on direct reverse-causal suffix KV!
        labels = reader.clone()
        m_prob = torch.empty((bsz, 1), device=reader.device).uniform_(0.25, 0.75)
        mask = (torch.rand_like(reader.float()) < m_prob) & (reader != self.pad_token_id) & (reader != self.bos_token_id) & (reader != self.eos_token_id)
        if not bool(mask.any().item()):
            mask[:, 1 : min(2, w_len)] = True
        inp = reader.masked_fill(mask, self.mask_token_id)
        labels = labels.masked_fill(~mask, -100)
        out = self(inp, labels, attn_mode="bidir_chunk", kb_dropout=kb_dropout, direct_kv=(wk_mem, wv_mem))
        recon_l = self.per_token_val_recon_loss(wv_all, wtgt_all, wm_all)
        loss = out["loss"] + 0.05 * out["aux_loss"] + 0.15 * recon_l
        return loss, {"ce_loss": float(out["loss"].detach().item()), "recon_loss": float(recon_l.detach().item())}

    def _build_draft_override(
        self,
        seq: torch.Tensor,
        prefix_len: int,
        draft_len: int,
        open_mask: torch.Tensor,
        prev_hidden: torch.Tensor | None,
        prev_logits: torch.Tensor | None,
    ) -> tuple[int, torch.Tensor]:
        d_ids = seq[:, prefix_len : prefix_len + draft_len]
        mod_d = self.om.model.get_modality_ids(d_ids)
        base_d = self.om.model.embeddings(d_ids, d_ids != self.pad_token_id, mod_d)
        blended = self.soft_draft_carry.build_embeds(
            base_d,
            open_mask,
            prev_hidden=prev_hidden,
            prev_logits=prev_logits,
            word_embeddings=self.om.model.embeddings.word_embeddings,
            embed_proj=self.om.model.embeddings.embed_proj,
        )
        return prefix_len, blended

    def forward_self_cond_draft(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        *,
        prefix_len: int,
        draft_len: int,
        kb_dropout: float = 0.10,
        sparse_overlay: SparseLatticeOverlay | None = None,
        exact_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        reuse_kb: bool = True,
    ) -> dict[str, Any]:
        """2-pass continuous self-conditioning draft step with loop-0 KB query reuse.

        When ``reuse_kb=True``, loop 0 formulates the multi-stage KB queries & retrieves
        ``stage_packs`` **once** (with live gradients into queries, router, writer, & ExactKV!),
        while loop 1 projects detached ``(h_prev, prev_logits)`` back into the input embedding
        space via ``SoftDraftCarry`` and **reuses** loop 0's exact retrieved KB payload — cutting
        KB lookup cost in half AND explicitly training loop 0 to formulate decisive KB queries!
        """
        open_m = input_ids[:, prefix_len : prefix_len + draft_len] == self.mask_token_id
        if reuse_kb:
            o0 = self(
                input_ids,
                attn_mode="prefix_bidir",
                prefix_len=prefix_len,
                kb_dropout=kb_dropout,
                sparse_overlay=sparse_overlay,
                exact_kv=exact_kv,
                return_hidden=True,
                return_stage_packs=True,
            )
            h_prev = o0["hidden"][:, prefix_len : prefix_len + draft_len, :].detach()
            l_prev = o0["logits"][:, prefix_len : prefix_len + draft_len, :].detach()
            cached_packs = o0["stage_packs"]
        else:
            with torch.no_grad():
                o0 = self(
                    input_ids,
                    attn_mode="prefix_bidir",
                    prefix_len=prefix_len,
                    sparse_overlay=sparse_overlay,
                    exact_kv=exact_kv,
                    return_hidden=True,
                )
                h_prev = o0["hidden"][:, prefix_len : prefix_len + draft_len, :].detach()
                l_prev = o0["logits"][:, prefix_len : prefix_len + draft_len, :].detach()
            cached_packs = None
        d_ovr = self._build_draft_override(input_ids, prefix_len, draft_len, open_m, h_prev, l_prev)
        out1 = self(
            input_ids,
            labels,
            attn_mode="prefix_bidir",
            prefix_len=prefix_len,
            kb_dropout=kb_dropout,
            sparse_overlay=sparse_overlay,
            exact_kv=exact_kv,
            draft_override=d_ovr,
            cached_stage_packs=cached_packs,
        )
        if reuse_kb:
            out1["aux_loss"] = o0["aux_loss"]
        return out1

    @torch.no_grad()
    def generate_mask_predict(
        self,
        prompt_ids: torch.Tensor,  # (B, P) without trailing [MASK]...[SEP]
        *,
        draft_len: int = 16,
        refine_steps: int = 4,
        block_size: int = 0,  # 0 = full parallel; >0 = semi-AR block mask-predict (matches OmniDeBERTa!)
        use_soft_carry: bool = True,
        reuse_kb: bool = True,
        use_prefix_kv_cache: bool = True,
        repetition_penalty: float = 3.0,
        init_prev_hidden: torch.Tensor | None = None,
        init_prev_logits: torch.Tensor | None = None,
        return_state: bool = False,
        blank_kb: bool = False,
        disabled_channels: Sequence[str] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Self-conditioned OmniDeBERTa mask-predict generation using ``SoftDraftCarry`` + loop-0 KB reuse + exact O(W) prefix KV caching."""
        bsz, p_len = prompt_ids.shape
        dev = prompt_ids.device
        d_len = max(1, int(draft_len))
        masks = torch.full((bsz, d_len), self.mask_token_id, dtype=torch.long, device=dev)
        eos_tail = torch.full((bsz, 1), self.eos_token_id, dtype=torch.long, device=dev)
        seq = torch.cat((prompt_ids, masks, eos_tail), dim=1)  # (B, P + D + 1)
        open_m = torch.ones((bsz, d_len), dtype=torch.bool, device=dev)
        n_steps = max(1, min(d_len, int(refine_steps)))
        special_from = self.mask_token_id
        prev_h = init_prev_hidden
        prev_l = init_prev_logits
        last_h = None
        last_l = None
        cached_packs: dict[int, dict[str, Any]] | None = None
        prefix_kv_cache: dict[str, Any] | None = None
        do_pref_cache = bool(use_prefix_kv_cache and reuse_kb and p_len > 0)

        for r in range(n_steps):
            d_ovr = (
                self._build_draft_override(seq, p_len, d_len, open_m, prev_h, prev_l)
                if (use_soft_carry and (prev_h is not None or prev_l is not None))
                else None
            )
            if do_pref_cache and r > 0 and prefix_kv_cache is not None:
                d_raw, h_d = self._forward_draft_with_prefix_cache(
                    seq[:, p_len:],
                    d_ovr[1] if d_ovr is not None else None,
                    prefix_kv_cache,
                    draft_len=d_len,
                )
                if use_soft_carry or return_state:
                    last_h = h_d
                    last_l = d_raw
            else:
                out = self(
                    seq,
                    attn_mode="prefix_bidir",
                    prefix_len=p_len,
                    blank_kb=blank_kb,
                    disabled_channels=disabled_channels,
                    draft_override=d_ovr,
                    cached_stage_packs=cached_packs if (reuse_kb and r > 0) else None,
                    return_stage_packs=bool(reuse_kb and r == 0),
                    return_hidden=use_soft_carry or return_state,
                    return_prefix_kv=bool(do_pref_cache and r == 0),
                )
                if reuse_kb and r == 0:
                    cached_packs = out["stage_packs"]
                if do_pref_cache and r == 0:
                    prefix_kv_cache = out["prefix_kv_cache"]
                d_raw = out["logits"][:, p_len : p_len + d_len, :]
                if use_soft_carry or return_state:
                    last_h = out["hidden"][:, p_len : p_len + d_len, :]
                    last_l = d_raw
            d_logits = d_raw.float()
            # Match OmniDeBERTaGenerationMixin: block special tokens >= mask_token_id (plus pad/bos) except [BLANK], [SEP], and [UNUSED0]!
            d_logits[..., special_from:] = -1e9
            if 0 <= self.pad_token_id < d_logits.shape[-1]:
                d_logits[..., self.pad_token_id] = -1e9
            if 0 <= self.bos_token_id < d_logits.shape[-1]:
                d_logits[..., self.bos_token_id] = -1e9
            d_logits[..., self.eos_token_id] = d_raw[..., self.eos_token_id].float()
            d_logits[..., self.blank_token_id] = d_raw[..., self.blank_token_id].float()
            if self.no_answer_token_id >= 0 and self.no_answer_token_id < d_logits.shape[-1]:
                d_logits[..., self.no_answer_token_id] = d_raw[..., self.no_answer_token_id].float()
            # Match OmniDeBERTaGenerationMixin: penalize already-locked adjacent duplicate tokens!
            if repetition_penalty > 1.0 and r > 0:
                log_pen = math.log(float(repetition_penalty))
                for b in range(bsz):
                    locked = (~open_m[b]).nonzero(as_tuple=False).squeeze(-1).tolist()
                    for lp in locked:
                        tok_l = int(seq[b, p_len + lp].item())
                        if tok_l in (self.blank_token_id, self.eos_token_id, self.pad_token_id, self.mask_token_id, self.no_answer_token_id):
                            continue
                        if lp > 0 and open_m[b, lp - 1]:
                            d_logits[b, lp - 1, tok_l] -= log_pen
                        if lp + 1 < d_len and open_m[b, lp + 1]:
                            d_logits[b, lp + 1, tok_l] -= log_pen
            probs = F.softmax(d_logits, dim=-1)
            conf, pred = probs.max(dim=-1)
            if r == n_steps - 1:
                seq[:, p_len : p_len + d_len] = torch.where(open_m, pred, seq[:, p_len : p_len + d_len])
                break
            rem_steps = n_steps - r
            for b in range(bsz):
                m_idx = torch.nonzero(open_m[b], as_tuple=False).squeeze(-1)
                if m_idx.numel() == 0:
                    continue
                cand = m_idx[:block_size] if (block_size > 0 and m_idx.numel() > block_size) else m_idx
                n_lock = min(max(1, (int(m_idx.numel()) + rem_steps - 1) // rem_steps), int(cand.numel()))
                top_loc = torch.topk(conf[b, cand], k=n_lock).indices
                lock_pos = cand[top_loc]
                seq[b, p_len + lock_pos] = pred[b, lock_pos]
                open_m[b, lock_pos] = False
            prev_h, prev_l = last_h, last_l
        gen = seq[:, p_len : p_len + d_len]
        if return_state:
            assert last_h is not None and last_l is not None
            return gen, last_h, last_l
        return gen

    @torch.no_grad()
    def generate_rolling_chunks(
        self,
        prompt_ids: torch.Tensor,  # (1, P)
        *,
        window_len: int = 16,
        commit_stride: int = 8,
        max_chunks: int = 4,
        refine_steps: int = 2,
        block_size: int = 0,
        max_ctx_len: int = 256,
        blank_kb: bool = False,
        write_committed_to_kb: bool = False,
    ) -> torch.Tensor:
        """Chunky-style rolling multi-chunk loop with shifted continuous ``SoftDraftCarry`` tail!

        Each iteration drafts ``window_len`` tokens using ``SoftDraftCarry`` from the previous
        chunk's surviving tail, commits up to ``[SEP]`` or ``commit_stride`` tokens, shifts the
        surviving continuous hidden states + soft logits left, and optionally writes newly
        committed chunks back into the live Two-Speed KB.
        """
        cur_ctx = prompt_ids
        committed: list[int] = []
        tail_h: torch.Tensor | None = None
        tail_l: torch.Tensor | None = None
        w = max(2, int(window_len))
        stride = max(1, min(w, int(commit_stride)))
        dev = prompt_ids.device

        for _ in range(max(1, int(max_chunks))):
            gen, h_out, l_out = self.generate_mask_predict(
                cur_ctx[:, -max_ctx_len:],
                draft_len=w,
                refine_steps=refine_steps,
                block_size=block_size,
                use_soft_carry=True,
                init_prev_hidden=tail_h,
                init_prev_logits=tail_l,
                return_state=True,
                blank_kb=blank_kb,
            )
            toks = gen[0].tolist()
            hit_eos = False
            step_toks: list[int] = []
            for t in toks[:stride]:
                ti = int(t)
                if ti == self.eos_token_id:
                    hit_eos = True
                    break
                if ti not in (self.blank_token_id, self.pad_token_id, self.mask_token_id, self.bos_token_id):
                    step_toks.append(ti)
            committed.extend(step_toks)
            if hit_eos or not step_toks:
                break
            step_t = torch.tensor([step_toks], dtype=torch.long, device=dev)
            cur_ctx = torch.cat((cur_ctx, step_t), dim=1)
            if write_committed_to_kb and not blank_kb and step_t.shape[1] >= 2:
                self.ingest_per_token_documents(step_t, clear_first=False)
            # Shift surviving (W - stride) continuous draft states & logits left for the next chunk!
            keep = w - stride
            if keep > 0:
                tail_h = F.pad(h_out[:, stride:, :], (0, 0, 0, stride))
                tail_l = F.pad(l_out[:, stride:, :], (0, 0, 0, stride))
            else:
                tail_h = None
                tail_l = None
        return torch.tensor([committed], dtype=torch.long, device=dev)

    def decode_generated(self, tok: Any, gen_ids: torch.Tensor) -> str:
        """Stop at first [SEP], drop [BLANK]/[PAD], map single-token [UNUSED0] abstention to ``NO_ANSWER``."""
        kept: list[int] = []
        for tid in gen_ids.tolist():
            t = int(tid)
            if t == self.eos_token_id:
                break
            if t in (self.blank_token_id, self.pad_token_id, self.mask_token_id, self.bos_token_id):
                continue
            if not kept and t == self.no_answer_token_id:
                return "NO_ANSWER"
            if t == self.no_answer_token_id:
                continue
            kept.append(t)
        return tok.decode(kept, skip_special_tokens=True).strip()

    def build_optimizer(
        self,
        *,
        base_lr: float = 1e-3,
        backbone_lr_scale: float = 0.05,
        walker_lr_scale: float = 0.15,
        weight_decay: float = 0.01,
    ) -> torch.optim.AdamW:
        bb_params: list[nn.Parameter] = []
        walk_params: list[nn.Parameter] = []
        kb_params: list[nn.Parameter] = []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith("om."):
                bb_params.append(p)
            elif n.startswith("memory.walker.") or n.startswith("memory.router."):
                walk_params.append(p)
            else:
                kb_params.append(p)
        groups = []
        if kb_params:
            groups.append({"params": kb_params, "lr": base_lr, "base_lr": base_lr, "weight_decay": weight_decay})
        if walk_params:
            w_lr = base_lr * walker_lr_scale
            groups.append({"params": walk_params, "lr": w_lr, "base_lr": w_lr, "weight_decay": weight_decay})
        if bb_params:
            b_lr = base_lr * backbone_lr_scale
            groups.append({"params": bb_params, "lr": b_lr, "base_lr": b_lr, "weight_decay": weight_decay})
        return torch.optim.AdamW(groups, fused=torch.cuda.is_available() and any(p.is_cuda for p in kb_params))


def assert_all_channels_valid(names: Sequence[str]) -> bool:
    return all(c in ALL_KB_CHANNELS for c in names)
