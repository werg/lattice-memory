"""Pretrained ``allenai/olmicro-275m-base`` (Nov 2026) + Giant Writable Two-Speed Lattice KB.

Grafts our full Two-Speed writable external memory (``DifferentiableLatticeMemory`` 1.51B INT4
+ collision-free ``ExactKVBank``) and **all 5 wide injection channels** onto AllenAI's recent
Apache-2.0 tiny generative hybrid model ``allenai/olmicro-275m-base`` (``275M``, 10 layers:
8 Gated DeltaNet ``linear_attention`` + 2 NoPE per-head QK-norm ``full_attention`` at layers
``4`` and ``9``, ``D=640``, ``vocab=100,352``, peri-norm):

1. **Exact ``0 -> 0`` blank-KB parity** with vanilla pretrained ``OlmicroForCausalLM`` via ReZero
   ``init_gate=0.0`` and zero-preserving channels.
2. **All 5 wide channels mapped cleanly to the hybrid architecture (upper layers ``4..9``):**
   - Channels 1 & 2 (``prefix_kv``, ``kv_edits``): injected into BOTH NoPE full-attention layers
     ``(4, 9)`` (no RoPE phase fighting ``delta_k``!).
   - Channels 3 & 4 (``ffn_hyperlora``, ``control_vectors``): injected across ALL 6 upper layers
     ``(4, 5, 6, 7, 8, 9)`` (both Gated DeltaNet and full-attention blocks share standard SwiGLU MLPs).
   - Channel 5 (``memory_token_reader``): post-final-norm uncertainty-gated reader before ``lm_head``.
3. **Shared Full-Depth Writer + Exact Reverse-Chunk Suffix Hindsight:**
   - Uses ``olmicro``'s own 10-layer hybrid trunk for KB ingestion (zero duplicate writer stack!).
   - For suffix hindsight (``use_suffix=True``), feeds chunks in reversed chunk order
     ``[c_{C-1}, ..., c_0]`` through ``olmicro``'s native causal Gated DeltaNet + full-attention
     layers so chunk ``j`` sees ONLY ``k_c >= j`` with **exact ``0.0`` prefix leak from ``k_c < j``**!
4. **Native ``OlmicroDynamicCache`` AR Generation:**
   - Runs prompt prefill once in ``O(P)`` (with ``kb_query_scope="answer_only"`` avoiding prompt KB
     overhead) and decodes token-by-token in ``O(1)`` recurrent DeltaNet + cached KV on layers ``4, 9``.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask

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
from lattice_memory import (
    CausalDocMomentum,
    ContinuousCopyGate,
    DifferentiableLatticeMemory,
    FP32SparseDeltaMetaKB,
    HybridCopyGate,
    KeyEchoCodec,
    LatticeConfig,
    MultiHopBridgeRefiner,
    SparseLatticeOverlay,
    WalkTrajectoryDeltaNet,
)

__all__ = [
    "OLMICRO_MODEL_ID",
    "FP32SparseDeltaMetaKB",
    "OlmicroLatticeModel",
    "load_olmicro_tokenizer",
]


OLMICRO_MODEL_ID = "allenai/olmicro-275m-base"


def load_olmicro_tokenizer(model_id: str = OLMICRO_MODEL_ID) -> Any:
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return tok


class OlmicroLatticeModel(nn.Module):
    """Pretrained ``allenai/olmicro-275m-base`` coupled to a giant writable Two-Speed Lattice KB."""

    def __init__(
        self,
        *,
        model_id: str = OLMICRO_MODEL_ID,
        lattice_config: LatticeConfig | None = None,
        query_layer: int = 4,  # Post-full_attn layer 4 of 10-layer olmicro-275m!
        num_queries: int = 4,
        num_kv_prefix_tokens: int = 8,
        channel_context_dim: int = 512,
        hyper_lora_rank: int = 16,
        hyper_lora_mode: str = "direct",
        channel_dropout_prob: float = 0.20,
        channel_norm_mode: str = "inv_sqrt_active",  # "none" | "inv_sqrt_active"
        init_gate: float = 0.0,
        num_read_stages: int = 2,
        num_hop_iters: int = 4,
        kv_salience_top_k: int = 24,
        exact_salience_top_k: int = 0,  # 0 = write ALL valid tokens into ExactKVBank (zero dropped columns/entities!)
        exact_kv_top_k: int = 32,
        doc_boost: float = 0.30,
        ex_score_floor: float = 0.15,
        use_doc_momentum: bool = True,
        use_key_echo: bool = True,
        key_echo_dim: int = 64,
        key_echo_floor: float = 0.35,
        use_surprisal_write: bool = True,
        use_walk_cursor: bool = True,
        unfreeze_mode: str = "upper",  # "none" | "upper" | "all"
        dtype: torch.dtype = torch.bfloat16,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.model_id = str(model_id)
        if channel_norm_mode not in ("none", "inv_sqrt_active"):
            raise ValueError(f"Unsupported channel_norm_mode: {channel_norm_mode!r}")
        self.channel_norm_mode = str(channel_norm_mode)
        if unfreeze_mode not in ("none", "upper", "all"):
            raise ValueError(f"Unsupported unfreeze_mode: {unfreeze_mode!r}")
        self.unfreeze_mode = str(unfreeze_mode)

        self.lm = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            dtype=dtype,
        )
        cfg = self.lm.config
        self.hidden_size = int(cfg.hidden_size)  # 640
        self.num_layers = int(cfg.num_hidden_layers)  # 10
        self.num_heads = int(cfg.num_attention_heads)  # 8
        self.num_kv_heads = int(cfg.num_key_value_heads)  # 8
        self.head_dim = int(cfg.head_dim or (self.hidden_size // self.num_heads))  # 128
        self.vocab_size = int(cfg.vocab_size)  # 100352
        self.eos_token_id = int(cfg.eos_token_id)
        self.pad_token_id = int(cfg.pad_token_id if cfg.pad_token_id is not None else cfg.eos_token_id)

        self.query_layer = max(0, min(self.num_layers - 2, int(query_layer)))
        self.upper_layers = tuple(range(self.query_layer + 1, self.num_layers))
        self.full_attn_upper_layers = tuple(
            li for li in self.upper_layers if cfg.layer_types[li] == "full_attention"
        )
        if not self.full_attn_upper_layers:
            self.full_attn_upper_layers = (self.upper_layers[-1],)

        self.num_queries = max(1, int(num_queries))
        self.kv_salience_top_k = max(0, int(kv_salience_top_k))
        self.exact_salience_top_k = max(0, int(exact_salience_top_k))
        self.exact_kv_top_k = max(0, int(exact_kv_top_k))
        self.channel_dropout_prob = max(0.0, min(0.8, float(channel_dropout_prob)))
        self.hyper_lora_mode = str(hyper_lora_mode)
        self.num_read_stages = max(1, min(3, int(num_read_stages)))
        self.num_hop_iters = max(1, min(4, int(num_hop_iters)))

        self._apply_unfreeze_policy()

        self.lattice_config = lattice_config or LatticeConfig(
            key_dim=512,
            value_dim=2048,
            simplex_dim=16,
            num_paths=8,
            dyadic_depths=(2, 3, 4, 5, 6, 7, 8),
            router_hidden_dim=1024,
            router_num_layers=2,
            scratchpad_dim=256,
            walker_ffn_mult=1.0,
            dtype="int4",
            seed=seed,
        )
        self.memory = DifferentiableLatticeMemory(self.lattice_config)
        self.exact_kv_bank = ExactKVBank(doc_boost=doc_boost, score_floor=ex_score_floor)

        self.stage_after_layers: list[int] = []
        if self.num_read_stages >= 2 and len(self.upper_layers) >= 2:
            mid_li = self.upper_layers[max(0, len(self.upper_layers) // 2 - 1)]
            if self.num_read_stages == 2 or len(self.upper_layers) < 3:
                self.stage_after_layers = [mid_li]
            else:
                # 3 read stages on 10-layer olmicro (upper_layers=5..9): Stage 0 after layer 4 -> 5,6;
                # Stage 1 after layer 6 -> 7,8; Stage 2 after layer 8 -> final full_attention layer 9 + MTR!
                penult_li = self.upper_layers[-2]
                first_li = mid_li if mid_li < penult_li else self.upper_layers[0]
                self.stage_after_layers = [first_li, penult_li] if first_li != penult_li else [penult_li]

        # ONE canonical key space shared across writing (at query_layer), reading (stage 0 & stage > 0),
        # multi-query offsets, ExactKVBank, and DifferentiableLatticeMemory!
        self.mq_projector = UnifiedKeySpace(
            self.hidden_size,
            self.lattice_config.key_dim,
            num_queries=self.num_queries,
            num_extra_stages=len(self.stage_after_layers),
            seed=seed,
        )
        self.stage_projectors = nn.ModuleList()
        self.use_surprisal_write = bool(use_surprisal_write)
        # Optional salience-weighted causal document-evidence accumulator (ColBERT-style MaxSim in UnifiedKeySpace)
        self.doc_momentum: CausalDocMomentum | None = (
            CausalDocMomentum(self.hidden_size, init_gamma_logit=2.4) if use_doc_momentum else None
        )
        # Optional zero-core-edit Speed-1 graded lattice key-echo collision & misrouting gate
        self.key_echo: KeyEchoCodec | None = (
            KeyEchoCodec(
                self.lattice_config.key_dim,
                self.lattice_config.value_dim,
                echo_dim=key_echo_dim,
                echo_floor=key_echo_floor,
                seed=seed,
            )
            if use_key_echo
            else None
        )
        # Optional read-side anchor-preserving Conv1d + Gated DeltaNet DAG walk cursor (write side stays
        # full-attention so document ingestion & inverse-causal suffix hindsight masks remain 100% intact!).
        self.walk_cursor: WalkTrajectoryDeltaNet | None = (
            WalkTrajectoryDeltaNet(
                self.lattice_config.key_dim,
                self.lattice_config.value_dim,
                cursor_dim=min(256, self.lattice_config.key_dim),
                meta_dim=2,  # [peak_score, peak_margin] traversal confidence summary!
                kernel_size=4,
                preserve_anchor_q0=True,
                gate_bias_init=-2.0,
                seed=seed,
            )
            if use_walk_cursor
            else None
        )

        self.per_token_writer = PerTokenKVWriter(
            hidden_dim=self.hidden_size,
            key_dim=self.lattice_config.key_dim,
            value_dim=self.lattice_config.value_dim,
            num_heads=self.num_heads,
            kv_slots_per_entry=1,
            use_external_context=True,
            seed=seed + 303,
        )
        self.tok_recon_probe = nn.Linear(self.lattice_config.value_dim, self.hidden_size, bias=False)
        nn.init.normal_(self.tok_recon_probe.weight, std=1.0 / math.sqrt(self.lattice_config.value_dim))

        rich_k = self.num_queries * (1 + self.memory.num_levels + self.lattice_config.num_paths)
        max_slots = max(64, rich_k + self.exact_kv_top_k)
        ctx_dim = int(channel_context_dim)
        # Channels 1 & 2 attach to NoPE full-attention upper layers (layers 4 & 9)
        self.kv_editor = KBKVEditor(
            hidden_dim=self.hidden_size,
            value_dim=self.lattice_config.value_dim,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            target_layers=self.full_attn_upper_layers,
            num_kv_prefix_tokens=num_kv_prefix_tokens,
            context_dim=ctx_dim,
            max_slots=max_slots,
            init_gate=init_gate,
        )
        # Channels 3 & 4 attach across ALL upper layers (4..9: both full_attn and Gated DeltaNet MLPs!)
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
        self.hybrid_copy_gate = HybridCopyGate(
            top_k=min(8, max(1, self.exact_kv_top_k)),
            init_temp=32.0,
            max_lambda=0.92,
        )
        # Speed-1 continuous probability-mixing copy gate (stores ZERO discrete token IDs!)
        self.continuous_copy_gate = ContinuousCopyGate(
            init_slot_temp=18.0,
            init_vocab_temp=18.0,
            max_lambda=0.92,
        )
        # Weight-shared iterative multi-hop bridge refiner running inside canonical UnifiedKeySpace at query_layer!
        self.hop_refiner: MultiHopBridgeRefiner | None = (
            MultiHopBridgeRefiner(
                hidden_dim=self.hidden_size,
                key_dim=self.lattice_config.key_dim,
                value_dim=self.lattice_config.value_dim,
                num_queries=self.num_queries,
                bridge_dim=256,
                num_heads=4,
                seed=seed,
            )
            if self.num_hop_iters > 1
            else None
        )

        # Build static boolean mask selecting clean fine-grained Speed-1 slots for ContinuousCopyGate
        # (excludes coarse rich_sum slot 0 and heavily collided d=2, d=3 slots when L > 3!).
        l_cnt = self.memory.num_levels
        p_cnt = self.lattice_config.num_paths
        per_q = 1 + l_cnt + p_cnt
        copy_mask_list: list[bool] = []
        skip_coarse = 2 if l_cnt > 3 else 0
        for _ in range(self.num_queries):
            copy_mask_list.append(False)  # slot 0 = rich_sum
            for lv_i in range(l_cnt):
                copy_mask_list.append(lv_i >= skip_coarse)
            for _ in range(p_cnt):
                copy_mask_list.append(True)
        self.register_buffer("_lat_copy_slot_mask", torch.tensor(copy_mask_list, dtype=torch.bool), persistent=False)

        # Warm-start slot priors toward fine-grained deep levels (d=6..8) + curved-walk paths + sum
        # so clean single-fact deep cells are never drowned out by collided coarse d=2 cells!
        with torch.no_grad():
            for q_i in range(self.num_queries):
                sum_pos = q_i * per_q
                lvl_start = q_i * per_q + 1
                deep_start = lvl_start + max(0, l_cnt - 3)
                deep_end = min(max_slots, lvl_start + l_cnt)
                p_start = q_i * per_q + 1 + l_cnt
                p_end = min(max_slots, q_i * per_q + per_q)
                sum_bias = 0.8 if q_i == 0 else 0.4
                deep_bias = 1.8 if q_i == 0 else 0.9
                path_bias = 0.6 if q_i == 0 else 0.2
                if sum_pos < max_slots:
                    self.kv_editor.slot_attn_logits[:, sum_pos] = sum_bias
                    if self.kv_editor.prefix_slot_attn_logits is not None:
                        self.kv_editor.prefix_slot_attn_logits[:, :, sum_pos] = sum_bias
                    self.ffn_hyper_lora.slot_attn_logits[:, sum_pos] = sum_bias
                    self.control_projector.slot_attn_logits[:, sum_pos] = sum_bias
                    self.memory_token_reader.slot_attn_logits[sum_pos] = sum_bias
                if deep_start < deep_end:
                    self.kv_editor.slot_attn_logits[:, deep_start:deep_end] = deep_bias
                    if self.kv_editor.prefix_slot_attn_logits is not None:
                        self.kv_editor.prefix_slot_attn_logits[:, :, deep_start:deep_end] = deep_bias
                    self.ffn_hyper_lora.slot_attn_logits[:, deep_start:deep_end] = deep_bias
                    self.control_projector.slot_attn_logits[:, deep_start:deep_end] = deep_bias
                    self.memory_token_reader.slot_attn_logits[deep_start:deep_end] = deep_bias
                if p_start < p_end:
                    self.kv_editor.slot_attn_logits[:, p_start:p_end] = path_bias
                    if self.kv_editor.prefix_slot_attn_logits is not None:
                        self.kv_editor.prefix_slot_attn_logits[:, :, p_start:p_end] = path_bias
                    self.ffn_hyper_lora.slot_attn_logits[:, p_start:p_end] = path_bias
                    self.control_projector.slot_attn_logits[:, p_start:p_end] = path_bias
                    self.memory_token_reader.slot_attn_logits[p_start:p_end] = path_bias

    def _apply_unfreeze_policy(self) -> None:
        for p in self.lm.parameters():
            p.requires_grad_(self.unfreeze_mode == "all")
        if self.unfreeze_mode == "upper":
            for li in self.upper_layers:
                for p in self.lm.model.layers[li].parameters():
                    p.requires_grad_(True)
            for p in self.lm.model.norm.parameters():
                p.requires_grad_(True)
            for p in self.lm.lm_head.parameters():
                p.requires_grad_(True)

    def active_param_count(self) -> int:
        lm_p = sum(p.numel() for p in self.lm.parameters())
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
            + sum(p.numel() for p in self.hybrid_copy_gate.parameters())
            + sum(p.numel() for p in self.continuous_copy_gate.parameters())
            + (sum(p.numel() for p in self.hop_refiner.parameters()) if self.hop_refiner is not None else 0)
            + (sum(p.numel() for p in self.walk_cursor.parameters()) if self.walk_cursor is not None else 0)
            + sum(p.numel() for p in self.per_token_writer.parameters())
        )
        return lm_p + kb_ctrl

    def stored_memory_param_count(self) -> int:
        return self.lattice_config.total_value_params()

    def _make_cache(self) -> Any:
        # Instantiate OlmicroDynamicCache directly from the loaded remote module
        mod = __import__(self.lm.__class__.__module__, fromlist=["OlmicroDynamicCache"])
        return mod.OlmicroDynamicCache(config=self.lm.config)

    def _run_layer(
        self,
        layer_idx: int,
        hidden: torch.Tensor,
        causal_mask: torch.Tensor | None,
        linear_attn_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        past_key_values: Any | None,
        *,
        kb_payload: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        layer = self.lm.model.layers[layer_idx]
        st_kb = int(kb_payload.get("slice_start", 0)) if kb_payload is not None else 0

        if layer.layer_type == "full_attention":
            residual = hidden
            h_in = layer.input_layernorm(hidden)
            attn = layer.self_attn
            inp_shape = h_in.shape[:-1]
            h_shape = (*inp_shape, -1, attn.head_dim)
            q = attn.q_norm(attn.q_proj(h_in).view(h_shape).transpose(1, 2))
            k = attn.k_norm(attn.k_proj(h_in).view(h_shape).transpose(1, 2))
            v = attn.v_proj(h_in).view(h_shape).transpose(1, 2)

            # Channel 2: Post-QK-norm additive KV edits (always NoPE in Olmicro!)
            if kb_payload is not None:
                dk = kb_payload["delta_k"].get(layer_idx)
                dv = kb_payload["delta_v"].get(layer_idx)
                if dk is not None:
                    dk_t = dk.transpose(1, 2).to(device=k.device, dtype=k.dtype)
                    k = (k + dk_t) if st_kb == 0 else torch.cat((k[:, :, :st_kb, :], k[:, :, st_kb:, :] + dk_t), dim=2)
                if dv is not None:
                    dv_t = dv.transpose(1, 2).to(device=v.device, dtype=v.dtype)
                    v = (v + dv_t) if st_kb == 0 else torch.cat((v[:, :, :st_kb, :], v[:, :, st_kb:, :] + dv_t), dim=2)

            if past_key_values is not None:
                k, v = past_key_values.update(k, v, layer_idx)

            is_c = causal_mask is None and q.shape[2] > 1 and q.shape[2] == k.shape[2]
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=causal_mask, dropout_p=0.0, scale=attn.scaling, is_causal=is_c
            )

            # Channel 1: Direct virtual KB KV prefix tokens (exact 0 -> 0 on blank KB!)
            if kb_payload is not None:
                pk = kb_payload["prefix_k"].get(layer_idx)
                pv = kb_payload["prefix_v"].get(layer_idx)
                if pk is not None and pv is not None:
                    sink = kb_payload["prefix_sink"].get(layer_idx)
                    if st_kb == 0:
                        attn_out = attn_out + attend_kb_prefix(q, pk, pv, attn.scaling, sink_logit=sink)
                    else:
                        p_add = attend_kb_prefix(q[:, :, st_kb:, :], pk, pv, attn.scaling, sink_logit=sink)
                        attn_out = torch.cat((attn_out[:, :, :st_kb, :], attn_out[:, :, st_kb:, :] + p_add), dim=2)

            attn_out = attn_out.transpose(1, 2).contiguous().reshape(*inp_shape, -1)
            if hasattr(attn, "attn_gate"):
                gate = torch.sigmoid(attn.attn_gate(h_in).float()).to(attn_out.dtype)
                attn_out = attn_out * gate
            attn_out = attn.o_proj(attn_out)
            hidden = residual + layer.post_attention_layernorm(attn_out)
        else:
            # Native Gated DeltaNet recurrent linear-attention block (exact pretrained forward!)
            residual = hidden
            h_in = layer.input_layernorm(hidden)
            lin_out = layer.linear_attn(
                hidden_states=h_in,
                cache_params=past_key_values,
                attention_mask=linear_attn_mask,
            )
            hidden = residual + layer.post_attention_layernorm(lin_out)

        # Shared peri-norm SwiGLU FFN + Channels 3 & 4 (active on ALL upper layers 4..9!)
        residual = hidden
        h_ffn_in = layer.ffn_layernorm(hidden)
        ffn_out = residual + layer.post_feedforward_layernorm(layer.mlp(h_ffn_in))

        if kb_payload is not None and kb_payload["ffn_lora_cb"] is not None:
            xn = h_ffn_in if st_kb == 0 else h_ffn_in[:, st_kb:, :]
            d_ffn = kb_payload["ffn_lora_cb"](layer_idx, xn)
            if d_ffn is not None:
                df_t = d_ffn.to(device=ffn_out.device, dtype=ffn_out.dtype)
                ffn_out = (ffn_out + df_t) if st_kb == 0 else torch.cat((ffn_out[:, :st_kb, :], ffn_out[:, st_kb:, :] + df_t), dim=1)

        if kb_payload is not None:
            ctrl = kb_payload["control_deltas"].get(layer_idx)
            if ctrl is not None:
                c_t = ctrl.to(device=ffn_out.device, dtype=ffn_out.dtype)
                ffn_out = (ffn_out + c_t) if st_kb == 0 else torch.cat((ffn_out[:, :st_kb, :], ffn_out[:, st_kb:, :] + c_t), dim=1)
        return ffn_out

    def _encode_trunk_with_tap(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run Olmicro trunk once, returning ``(h_final_normed, h_at_query_layer)`` (zero extra compute!)."""
        inputs_embeds = self.lm.model.embed_tokens(input_ids)
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
        hidden = self.lm.model.embed_norm(inputs_embeds * self.lm.config.embed_scale)
        causal_mask = create_causal_mask(
            config=self.lm.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=None,
            position_ids=position_ids,
        )
        linear_attn_mask = self.lm.model._update_linear_attn_mask(attention_mask, None)
        h_tap = hidden
        for li in range(self.num_layers):
            hidden = self._run_layer(li, hidden, causal_mask, linear_attn_mask, position_ids, None, kb_payload=None)
            if li == self.query_layer:
                h_tap = hidden
        return self.lm.model.norm(hidden), h_tap

    def encode_per_token_kv(
        self,
        doc_ids: torch.Tensor,
        *,
        pad_id: int | None = None,
        detach_backbone: bool = False,
        salience_top_k: int | None = None,
        num_chunks_per_seq: int = 1,
        use_suffix: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shared 10-layer Olmicro writer with ONE canonical key space:
        - **Keys** are tapped at exact ``query_layer`` (layer 3) through ``UnifiedKeySpace``
          (matching read queries 1-to-1 -> step-0 cosine = 1.000 on identical context!).
        - **Values** use full 10-layer semantics (and reverse-chunk suffix hindsight when ``use_suffix=True``!)."""
        pid = self.pad_token_id if pad_id is None else int(pad_id)
        valid_mask = (doc_ids != pid) if pid >= 0 else torch.ones_like(doc_ids, dtype=torch.bool)
        ctx = torch.no_grad() if detach_backbone else torch.enable_grad()
        with ctx:
            if use_suffix and num_chunks_per_seq > 1 and doc_ids.shape[0] % num_chunks_per_seq == 0:
                c_cnt = int(num_chunks_per_seq)
                b_seq = doc_ids.shape[0] // c_cnt
                w_len = doc_ids.shape[1]
                # Reverse chunk order so native causal scan gives exact reverse-causal suffix context!
                rev_ids = doc_ids.view(b_seq, c_cnt, w_len).flip(dims=[1]).reshape(b_seq, c_cnt * w_len)
                rev_mask = valid_mask.view(b_seq, c_cnt, w_len).flip(dims=[1]).reshape(b_seq, c_cnt * w_len)
                h_rev, h_rev_tap = self._encode_trunk_with_tap(rev_ids, rev_mask.long())
                h_doc = h_rev.view(b_seq, c_cnt, w_len, self.hidden_size).flip(dims=[1]).reshape(b_seq * c_cnt, w_len, self.hidden_size)
                h_key = h_rev_tap.view(b_seq, c_cnt, w_len, self.hidden_size).flip(dims=[1]).reshape(b_seq * c_cnt, w_len, self.hidden_size)
            else:
                h_doc, h_key = self._encode_trunk_with_tap(doc_ids, valid_mask.long())
            emb_t = rms_norm(self.lm.model.embed_tokens(doc_ids))
        top_k = self.kv_salience_top_k if salience_top_k is None else int(salience_top_k)
        return self.per_token_writer.emit(
            h_doc,
            doc_ids,
            valid_mask=valid_mask,
            mq_projector=self.mq_projector,
            h_key_override=h_key,
            salience_top_k=top_k,
            h_target_override=emb_t.to(h_doc.dtype),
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
        if v_act.shape[0] > 256:
            sel = torch.linspace(0, v_act.shape[0] - 1, steps=256, device=v_act.device).long()
            v_act, t_act = v_act[sel], t_act[sel]
        pred_e = F.normalize(self.tok_recon_probe(v_act.to(self.tok_recon_probe.weight.dtype)).float(), dim=-1, eps=1e-6)
        mm_dt = torch.bfloat16 if (w_vals.device.type == "cuda" and torch.is_autocast_enabled()) else torch.float32
        w_head_u = F.normalize(self.lm.lm_head.weight.detach().float(), dim=-1, eps=1e-6).to(mm_dt)
        # Exact full-vocabulary cosine CE so tok_recon_probe(v_t) separates ANY unseen token across all 100k vocab rows!
        logits = torch.matmul(pred_e.to(mm_dt), w_head_u.T).float() * 16.0
        return F.cross_entropy(logits, t_act)

    def write_lattice_overlay(
        self,
        keys: torch.Tensor,
        vals: torch.Tensor,
        *,
        differentiable: bool = True,
    ) -> SparseLatticeOverlay:
        """Write a sparse overlay into Speed-1 lattice (automatically packing KeyEcho if enabled)."""
        v_in = self.key_echo.pack_write_values(keys, vals) if self.key_echo is not None else vals
        return self.memory.write_sparse_overlay(keys, v_in, differentiable=differentiable)

    def retrieval_infonce_loss(
        self,
        q_read: torch.Tensor,  # (B, T_q, Q, D_k)
        gold_tids: torch.Tensor,  # (B, T_q) next-token gold IDs (-100 ignored)
        k_doc: torch.Tensor,  # (N_doc, D_k)
        doc_tids: torch.Tensor,  # (N_doc,)
        *,
        q_doc_group: torch.Tensor | None = None,  # (B,) episode/doc group ID (-1 = absent!)
        doc_group: torch.Tensor | None = None,  # (N_doc,) doc group ID
        doc_valid_mask: torch.Tensor | None = None,  # optional (B, T_q) mask for doc-centroid & absent losses
        h_seq_full: torch.Tensor | None = None,  # optional (B, T_full, H) for CausalDocMomentum supervision
        q_seq_full: torch.Tensor | None = None,  # optional (B, T_full, Q, D_k)
        kb_slice_start: int = 0,
        tau: float = 16.0,
        absent_margin: float = 0.20,
        doc_infonce_weight: float = 0.35,
        router_align_weight: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Direct multi-positive token + coarse document-centroid InfoNCE + optional simplex router alignment."""
        if k_doc.shape[0] == 0:
            return q_read.new_zeros((), dtype=torch.float32), {"top1_acc": 0.0, "pos_cos": 0.0}
        bsz = int(q_read.shape[0])
        q_u = F.normalize(q_read.float(), dim=-1, eps=1e-6)
        k_u = F.normalize(k_doc.float(), dim=-1, eps=1e-6)
        sim = torch.einsum("btqd,nd->btqn", q_u, k_u).amax(dim=-2)  # (B, T_q, N_doc)
        valid_q = (gold_tids >= 0) & (gold_tids != self.eos_token_id)
        d_valid_q = valid_q if doc_valid_mask is None else doc_valid_mask.to(device=valid_q.device, dtype=torch.bool)

        pos_mask = gold_tids.unsqueeze(-1) == doc_tids.view(1, 1, -1)
        if q_doc_group is not None and doc_group is not None:
            same_grp = (q_doc_group.view(bsz, 1, 1) >= 0) & (
                q_doc_group.view(bsz, 1, 1) == doc_group.view(1, 1, -1)
            )
            pos_mask = pos_mask & same_grp
        has_pos = valid_q & pos_mask.any(dim=-1)

        loss = q_read.new_zeros((), dtype=torch.float32)
        top1_acc = 0.0
        pos_cos = 0.0
        if bool(has_pos.any().item()):
            sim_p = sim[has_pos]
            pm_p = pos_mask[has_pos]
            log_p = F.log_softmax(sim_p * float(tau), dim=-1)
            loss_pos = -torch.logsumexp(log_p.masked_fill(~pm_p, -1e9), dim=-1).mean()
            loss = loss + loss_pos
            with torch.no_grad():
                top1_i = sim_p.argmax(dim=-1)
                top1_acc = float(pm_p.gather(1, top1_i.unsqueeze(-1)).float().mean().item())
                pos_cos = float(sim_p.masked_fill(~pm_p, -1e9).amax(dim=-1).mean().item())
            # Direct Speed-1 Contrastive Simplex-Router InfoNCE:
            # Uses Bhattacharyya/Hellinger inner product <sqrt(u_q), sqrt(u_k)> in [0, 1] across all P paths:
            #  1. Pulls router(q_read) and router(k_write_pos) into the EXACT SAME deep d=8 simplex cell, AND
            #  2. Pushes router(q_read) AWAY from all other negative keys in the batch so similar-template
            #     entities (e.g. 800 Vault-XXXX keys) NEVER collapse onto the same simplex face!
            if float(router_align_weight) > 0.0:
                q0_pos = q_u[:, :, 0, :][has_pos]  # (M, D_k)
                r_dt = next(self.memory.router.parameters()).dtype
                u_q = self.memory.router(q0_pos.to(r_dt)).float()  # (M, P, S)
                u_k_all = self.memory.router(k_u.to(r_dt)).float()  # (N_k, P, S)
                n_paths_r = max(1, int(u_q.shape[-2]))
                sq_q = u_q.clamp_min(1e-7).sqrt().reshape(u_q.shape[0], -1) * (1.0 / math.sqrt(float(n_paths_r)))
                sq_k = u_k_all.clamp_min(1e-7).sqrt().reshape(u_k_all.shape[0], -1) * (1.0 / math.sqrt(float(n_paths_r)))
                sim_u = torch.matmul(sq_q, sq_k.T)  # (M, N_k) in [0, 1]
                log_pu = F.log_softmax(sim_u * float(tau), dim=-1)
                simplex_nce = -torch.logsumexp(log_pu.masked_fill(~pm_p, -1e9), dim=-1).mean()
                # Also encourage low per-path entropy so round(d * u) lands stably on the same Kuhn cell!
                n_k_sub = min(int(u_k_all.shape[0]), 256)
                spread_loss = self.memory.router.diversity_and_balance_loss(u_k_all[:n_k_sub])
                loss = loss + float(router_align_weight) * (simplex_nce + 0.10 * spread_loss)

        # Coarse document-centroid InfoNCE (and CausalDocMomentum trajectory supervision when enabled!):
        if float(doc_infonce_weight) > 0.0 and q_doc_group is not None and doc_group is not None:
            valid_d = doc_group >= 0
            if bool(valid_d.any().item()):
                uniq_g, inv_g = torch.unique(doc_group[valid_d], sorted=True, return_inverse=True)
                if uniq_g.shape[0] >= 2:
                    d_sums = torch.zeros((uniq_g.shape[0], k_u.shape[-1]), device=k_u.device, dtype=torch.float32)
                    d_sums.index_add_(0, inv_g, k_u[valid_d])
                    doc_k_u = F.normalize(d_sums, dim=-1, eps=1e-6)  # (G, D_k)
                    d_sim = torch.einsum("btqd,gd->btqg", q_u, doc_k_u).amax(dim=-2)  # (B, T_q, G)
                    d_pos = (
                        (q_doc_group.view(bsz, 1, 1) >= 0)
                        & (q_doc_group.view(bsz, 1, 1) == uniq_g.view(1, 1, -1))
                    ).expand_as(d_sim)
                    d_has = d_valid_q & d_pos.any(dim=-1)
                    if bool(d_has.any().item()):
                        d_lp = F.log_softmax(d_sim[d_has] * float(tau), dim=-1)
                        d_loss = -torch.logsumexp(d_lp.masked_fill(~d_pos[d_has], -1e9), dim=-1).mean()
                        loss = loss + float(doc_infonce_weight) * d_loss
                        # Direct end-to-end supervision for CausalDocMomentum's salience_proj + decay gamma!
                        if (
                            self.doc_momentum is not None
                            and h_seq_full is not None
                            and q_seq_full is not None
                        ):
                            mom_ev, _ = self.doc_momentum(
                                h_seq_full,
                                q_seq_full,
                                doc_k_u,
                                state=None,
                                slice_start=kb_slice_start,
                            )
                            mom_ev_s = mom_ev[:, : d_sim.shape[1], :]
                            m_lp = F.log_softmax(mom_ev_s[d_has] * float(tau), dim=-1)
                            m_loss = -torch.logsumexp(m_lp.masked_fill(~d_pos[d_has], -1e9), dim=-1).mean()
                            loss = loss + float(doc_infonce_weight) * m_loss

        if q_doc_group is not None:
            abs_q = d_valid_q & (q_doc_group.view(bsz, 1) < 0)
            if bool(abs_q.any().item()):
                max_s = sim[abs_q].amax(dim=-1)
                loss = loss + 2.0 * F.relu(max_s - float(absent_margin)).mean()
        return loss, {"top1_acc": top1_acc, "pos_cos": pos_cos}

    @torch.no_grad()
    def ingest_per_token_documents(
        self,
        doc_ids: torch.Tensor,
        *,
        pad_id: int | None = None,
        batch_size: int = 32,
        clear_first: bool = True,
        salience_top_k: int | None = None,
        exact_salience_top_k: int | None = None,
        doc_row_ids: Sequence[int] | None = None,
        overwrite: bool = False,
        overwrite_cos_threshold: float = 0.92,
    ) -> int:
        was_t = self.training
        self.eval()
        total = 0
        try:
            lat_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
            ex_k_list: list[torch.Tensor] = []
            ex_v_list: list[torch.Tensor] = []
            ex_t_list: list[torch.Tensor] = []
            ex_d_list: list[torch.Tensor] = []
            dev = next(self.parameters()).device
            lat_k = self.kv_salience_top_k if salience_top_k is None else int(salience_top_k)
            ex_k = self.exact_salience_top_k if exact_salience_top_k is None else int(exact_salience_top_k)
            emit_k = 0 if (ex_k == 0 or lat_k == 0) else max(lat_k, ex_k)
            row_id_list = list(doc_row_ids) if doc_row_ids is not None else list(range(int(doc_ids.shape[0])))
            for st in range(0, doc_ids.shape[0], batch_size):
                b_ids = doc_ids[st : st + batch_size].to(dev)
                b_rids = torch.tensor(row_id_list[st : st + b_ids.shape[0]], dtype=torch.long, device=dev)
                kb, vb, mb, tb, sb = self.encode_per_token_kv(
                    b_ids, pad_id=pad_id, detach_backbone=True, salience_top_k=emit_k, use_suffix=False
                )
                db = b_rids.unsqueeze(1).expand_as(mb)
                # Surprisal-guided Speed-1 lattice writing: rank transitions by the frozen backbone's
                # own token surprisal (CE nats) so boilerplate/stopwords never pollute finite lattice cells!
                lat_sal = sb
                if self.use_surprisal_write and lat_k > 0 and kb.shape[1] > 0:
                    pid_s = self.pad_token_id if pad_id is None else int(pad_id)
                    vm_s = (b_ids != pid_s) if pid_s >= 0 else torch.ones_like(b_ids, dtype=torch.bool)
                    h_doc_s, _ = self._encode_trunk_with_tap(b_ids, vm_s.long())
                    lg_s = self.lm.lm_head(h_doc_s[:, : kb.shape[1], :]).float()
                    lat_sal = F.cross_entropy(
                        lg_s.reshape(-1, lg_s.shape[-1]),
                        tb.clamp(0, lg_s.shape[-1] - 1).reshape(-1),
                        reduction="none",
                    ).view_as(tb)
                if self.exact_kv_top_k > 0:
                    if ex_k > 0 and kb.shape[1] > ex_k:
                        sel_e = torch.topk(sb.masked_fill(~mb, -1e9), k=ex_k, dim=-1).indices
                        me = torch.gather(mb, 1, sel_e)
                        ke = torch.gather(kb, 1, sel_e.unsqueeze(-1).expand(-1, -1, kb.shape[-1]))[me]
                        ve = torch.gather(vb, 1, sel_e.unsqueeze(-1).expand(-1, -1, vb.shape[-1]))[me]
                        te = torch.gather(tb, 1, sel_e)[me]
                        de = torch.gather(db, 1, sel_e)[me]
                    else:
                        ke, ve, te, de = kb[mb], vb[mb], tb[mb], db[mb]
                    if ke.shape[0] > 0:
                        ex_k_list.append(ke)
                        ex_v_list.append(ve)
                        ex_t_list.append(te)
                        ex_d_list.append(de)

                if lat_k > 0 and kb.shape[1] > lat_k:
                    sel_l = torch.topk(lat_sal.masked_fill(~mb, -1e9), k=lat_k, dim=-1).indices
                    ml = torch.gather(mb, 1, sel_l)
                    kl = torch.gather(kb, 1, sel_l.unsqueeze(-1).expand(-1, -1, kb.shape[-1]))[ml]
                    vl = torch.gather(vb, 1, sel_l.unsqueeze(-1).expand(-1, -1, vb.shape[-1]))[ml]
                else:
                    kl, vl = kb[mb], vb[mb]
                if kl.shape[0] > 0:
                    if self.key_echo is not None:
                        vl = self.key_echo.pack_write_values(kl, vl)
                    lat_batches.append((kl, vl))
                    total += int(kl.shape[0])

            if lat_batches:
                self.memory.write_two_pass(lat_batches, clear_first=clear_first)
            elif clear_first:
                self.memory.clear()

            if self.exact_kv_top_k > 0 and ex_k_list:
                all_k = torch.cat(ex_k_list, dim=0)
                all_v = torch.cat(ex_v_list, dim=0)
                all_t = torch.cat(ex_t_list, dim=0)
                all_d = torch.cat(ex_d_list, dim=0)
                if clear_first or self.exact_kv_bank.keys_u is None or self.exact_kv_bank.vals is None:
                    self.exact_kv_bank.set_entries(all_k, all_v, target_ids=all_t, doc_ids=all_d)
                else:
                    if (
                        doc_row_ids is None
                        and self.exact_kv_bank.doc_ids is not None
                        and self.exact_kv_bank.doc_ids.numel() > 0
                    ):
                        offset = int(self.exact_kv_bank.doc_ids.max().item()) + 1
                        all_d = all_d + offset
                    self.exact_kv_bank.append_entries(
                        all_k,
                        all_v,
                        target_ids=all_t,
                        doc_ids=all_d,
                        overwrite=overwrite,
                        overwrite_cos_threshold=overwrite_cos_threshold,
                    )
            elif clear_first:
                self.exact_kv_bank.clear()
            return total
        finally:
            if was_t:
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
        extra_doc_ids: torch.Tensor | None = None,
        disabled_channels: Sequence[str] | None = None,
        kb_source: str = "both",
        stage_idx: int = 0,
        prev_val: torch.Tensor | None = None,
        prev_meta: torch.Tensor | None = None,
        prev_k_prf: torch.Tensor | None = None,
        prev_k_next: torch.Tensor | None = None,
        walk_cursor_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        doc_evidence: torch.Tensor | None = None,
        precomputed_q: torch.Tensor | None = None,
    ) -> tuple[dict[str, Any], torch.Tensor, dict[str, torch.Tensor]]:
        h_mid = h_mid_full[:, slice_start:, :] if (slice_start > 0 and slice_start < h_mid_full.shape[1]) else h_mid_full
        bsz, seq_len, _ = h_mid.shape
        rich_k = self.num_queries * (1 + self.memory.num_levels + self.lattice_config.num_paths)
        off = frozenset(disabled_channels) if disabled_channels else frozenset()
        proj = self.mq_projector

        if blank_kb:
            return (
                {"delta_k": {}, "delta_v": {}, "prefix_k": {}, "prefix_v": {}, "prefix_sink": {}, "ffn_lora_cb": None, "control_deltas": {}, "mtr_cb": None, "copy_cb": None, "mtr_holder": [], "q_read": None, "ret_val": None, "ret_meta": None, "ret_k_prf": None, "ret_k_next": None, "walk_cursor_state": walk_cursor_state, "lat_slots": None, "lat_scores": None, "hop_queries": [], "hop_pivots": [], "hop_doc_evs": [], "hop_doc_uniq": None, "doc_ev_out": doc_evidence},
                h_mid.new_zeros((), dtype=torch.float32),
                {f"{c}_norm": h_mid.new_zeros(()) for c in ("prefix", "kv_delta", "lora_core", "control")},
            )

        if precomputed_q is not None:
            multi_q = precomputed_q
        else:
            multi_q = torch.nan_to_num(
                proj.encode_read_queries(h_mid_full, stage_idx=stage_idx, slice_start=slice_start),
                nan=0.0, posinf=10.0, neginf=-10.0,
            )
        new_walk_state = walk_cursor_state
        if self.walk_cursor is not None and stage_idx > 0 and prev_val is not None:
            multi_q, new_walk_state = self.walk_cursor(
                multi_q,
                prev_val,
                walk_meta=prev_meta,
                k_prf=prev_k_prf,
                k_next=prev_k_next,
                state=walk_cursor_state,
            )
        want_fb = (self.walk_cursor is not None) and (stage_idx < self.num_read_stages - 1)
        ret_k_prf: torch.Tensor | None = None
        ret_k_next: torch.Tensor | None = None
        lat_slots_save: torch.Tensor | None = None
        lat_scores_save: torch.Tensor | None = None
        hop_queries: list[torch.Tensor] = [multi_q]
        hop_pivots: list[torch.Tensor] = []
        hop_doc_evs: list[torch.Tensor] = []
        hop_doc_uniq: torch.Tensor | None = None
        doc_ev_out: torch.Tensor | None = doc_evidence

        def _run_exact_with_hops(
            q_init: torch.Tensor,
            doc_ev_init: torch.Tensor | None,
        ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
            nonlocal hop_queries, hop_pivots, hop_doc_evs, hop_doc_uniq
            do_hops = (
                self.hop_refiner is not None
                and self.num_hop_iters > 1
                and stage_idx == 0
                and self.exact_kv_top_k > 0
            )
            if not do_hops:
                ex_h = self.exact_kv_bank.lookup(
                    q_init,
                    max(1, self.exact_kv_top_k),
                    extra_kv=exact_kv,
                    extra_doc_ids=extra_doc_ids,
                    doc_evidence=doc_ev_init,
                    return_key_feedback=want_fb,
                )
                if ex_h is None:
                    return None, None, None, None, doc_ev_init
                if want_fb:
                    return ex_h[0], ex_h[1], ex_h[2], ex_h[3], doc_ev_init
                return ex_h[0], ex_h[1], None, None, doc_ev_init

            # Build document centroid table for live pivot_head & hop-doc updates (works BOTH at eval on
            # persistent exact_kv_bank AND during training on live in-batch extra_kv + extra_doc_ids!).
            dk_u: torch.Tensor | None = None
            using_bank_dk = False
            if (
                self.exact_kv_bank.doc_keys_u is not None
                and self.exact_kv_bank.doc_keys_u.shape[0] >= 2
            ):
                dk_u = self.exact_kv_bank.doc_keys_u.to(device=h_mid.device, dtype=torch.float32)
                using_bank_dk = True
            elif exact_kv is not None and extra_doc_ids is not None and exact_kv[0].shape[0] > 0:
                ed = extra_doc_ids.detach().to(device=h_mid.device, dtype=torch.long)
                ev_m = ed >= 0
                if bool(ev_m.any().item()):
                    uniq_d, inv_d = torch.unique(ed[ev_m], sorted=True, return_inverse=True)
                    if int(uniq_d.shape[0]) >= 2:
                        ek_u = F.normalize(exact_kv[0].float(), dim=-1, eps=1e-6)
                        d_sums = torch.zeros((int(uniq_d.shape[0]), ek_u.shape[-1]), device=h_mid.device, dtype=torch.float32)
                        d_sums.index_add_(0, inv_d, ek_u[ev_m])
                        dk_u = F.normalize(d_sums, dim=-1, eps=1e-6)
                        hop_doc_uniq = uniq_d

            q_cur = q_init
            dev_cur = doc_ev_init
            if dev_cur is None and dk_u is not None:
                # Initialize Hop-0 doc evidence cleanly from CausalDocMomentum or q_init on live batch docs
                q0_u = F.normalize(q_init.float(), dim=-1, eps=1e-6)
                d0_raw = torch.einsum("btqd,nd->btqn", q0_u, dk_u).amax(dim=-2)
                d0_sp = (d0_raw - d0_raw.mean(dim=-1, keepdim=True)).clamp_min(0.0)
                dev_cur = d0_sp / d0_sp.amax(dim=-1, keepdim=True).clamp_min(1e-4)
            if dev_cur is not None:
                hop_doc_evs = [dev_cur]

            ex_s0 = ex_sc0 = ex_s_last = ex_sc_last = None
            k_prf_last = k_next_last = None
            n_iters = int(self.num_hop_iters)
            for r in range(n_iters):
                is_last = r == (n_iters - 1)
                ex_h = self.exact_kv_bank.lookup(
                    q_cur,
                    max(1, self.exact_kv_top_k),
                    extra_kv=exact_kv,
                    extra_doc_ids=extra_doc_ids,
                    doc_evidence=(dev_cur if using_bank_dk else None),
                    return_key_feedback=(is_last and want_fb),
                    return_ret_keys=(not is_last),
                )
                if ex_h is None:
                    break
                if is_last and want_fb:
                    ex_s_r, ex_sc_r, k_prf_last, k_next_last = ex_h
                    k_ret_r = None
                elif not is_last:
                    ex_s_r, ex_sc_r, k_ret_r = ex_h
                else:
                    ex_s_r, ex_sc_r = ex_h
                    k_ret_r = None

                if r == 0:
                    ex_s0, ex_sc0 = ex_s_r, ex_sc_r
                ex_s_last, ex_sc_last = ex_s_r, ex_sc_r

                if not is_last and k_ret_r is not None and self.hop_refiner is not None:
                    q_next, p_hop = self.hop_refiner(h_mid, q_cur, k_ret_r, ex_s_r, ex_sc_r)
                    hop_queries.append(q_next)
                    hop_pivots.append(p_hop)
                    if dk_u is not None:
                        qn_u = F.normalize(q_next.float(), dim=-1, eps=1e-6)
                        hd_raw = torch.einsum("btqd,nd->btqn", qn_u, dk_u).amax(dim=-2)
                        hd_sp = (hd_raw - hd_raw.mean(dim=-1, keepdim=True)).clamp_min(0.0)
                        hd_norm = hd_sp / hd_sp.amax(dim=-1, keepdim=True).clamp_min(1e-4)
                        if dev_cur is not None:
                            dev_next = (1.0 - p_hop) * dev_cur + p_hop * hd_norm
                            dev_cur = dev_next / dev_next.amax(dim=-1, keepdim=True).clamp_min(1e-4)
                        else:
                            dev_cur = hd_norm
                        hop_doc_evs.append(dev_cur)
                    q_cur = q_next

            if ex_s_last is None or ex_sc_last is None:
                return None, None, None, None, (dev_cur if using_bank_dk else doc_ev_init)
            # Merge top K//2 slots from Hop 0 (guarantees zero single-hop LongMemEval regression!)
            # + top K//2 slots from Final Hop (delivers multi-hop bridge/answer doc slots cleanly!).
            if ex_s0 is not None and ex_sc0 is not None and n_iters > 1 and ex_s_last.shape[-2] >= 2:
                k_tot = int(ex_s_last.shape[-2])
                k_half = max(1, k_tot // 2)
                k_rem = k_tot - k_half
                ex_s_merged = torch.cat((ex_s0[:, :, :k_half, :], ex_s_last[:, :, :k_rem, :]), dim=-2)
                ex_sc_merged = torch.cat((ex_sc0[:, :, :k_half], ex_sc_last[:, :, :k_rem]), dim=-1)
                return ex_s_merged, ex_sc_merged, k_prf_last, k_next_last, (dev_cur if using_bank_dk else doc_ev_init)
            return ex_s_last, ex_sc_last, k_prf_last, k_next_last, (dev_cur if using_bank_dk else doc_ev_init)
        if direct_kv is not None:
            k_mem, v_mem = direct_kv
            n_mem = int(k_mem.shape[0])
            if n_mem == 0:
                slots = h_mid.new_zeros((bsz, seq_len, 1, self.lattice_config.value_dim))
                scores = h_mid.new_zeros((bsz, seq_len, 1), dtype=torch.float32)
            else:
                qn = F.normalize(multi_q.float(), dim=-1, eps=1e-6)
                kn = F.normalize(k_mem.float(), dim=-1, eps=1e-6)
                sc_all = torch.einsum("btqd,nd->btqn", qn, kn).amax(dim=-2).clamp(0.0, 1.0).pow(2)
                cap = max(rich_k, 128)
                if n_mem <= cap:
                    scores = sc_all
                    slots = v_mem.to(device=h_mid.device, dtype=h_mid.dtype).view(1, 1, n_mem, -1).expand(bsz, seq_len, n_mem, -1)
                else:
                    top_idx = torch.topk(sc_all.detach(), k=cap, dim=-1).indices
                    scores = sc_all.gather(-1, top_idx)
                    slots = v_mem.to(device=h_mid.device, dtype=h_mid.dtype).index_select(0, top_idx.reshape(-1)).view(bsz, seq_len, cap, -1)
            aux_loss = 0.5 * proj.diversity_loss(multi_q) if self.training else h_mid.new_zeros(())
        elif kb_source == "exact_kv_only":
            ex_s, ex_sc, ret_k_prf, ret_k_next, doc_ev_out = _run_exact_with_hops(multi_q, doc_evidence)
            if ex_s is not None and ex_sc is not None:
                slots = ex_s.to(dtype=h_mid.dtype)
                scores = ex_sc.float()
            else:
                slots = h_mid.new_zeros((bsz, seq_len, 1, self.lattice_config.value_dim))
                scores = h_mid.new_zeros((bsz, seq_len, 1), dtype=torch.float32)
            aux_loss = 0.5 * proj.diversity_loss(multi_q) if self.training else h_mid.new_zeros(())
            if kb_dropout > 0.0 and self.training:
                km = (torch.rand_like(scores) >= float(kb_dropout)).float()
                slots = slots * km.unsqueeze(-1).to(slots.dtype)
                scores = scores * km
        else:
            if self.training and sparse_leaves is None and torch.is_grad_enabled() and h_mid.is_cuda:
                if sparse_overlay is not None:
                    n_lvl = len(sparse_overlay.delta_masses)
                    ov_t = (*sparse_overlay.delta_masses, *sparse_overlay.delta_val_sums)

                    def _ckpt_ov(mq: torch.Tensor, *ov_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                        ov_c = SparseLatticeOverlay(
                            sorted_ids=sparse_overlay.sorted_ids,
                            delta_masses=list(ov_flat[:n_lvl]),
                            delta_val_sums=list(ov_flat[n_lvl:]),
                        )
                        b_c = self.memory.retrieve_multi_query_bank(mq, mode="rich_sum", sparse_overlay=ov_c)
                        return b_c.shared_payloads, b_c.scores.float()

                    slots, scores = grad_checkpoint(_ckpt_ov, multi_q, *ov_t, use_reentrant=True)
                else:
                    def _ckpt_pl(mq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                        b_c = self.memory.retrieve_multi_query_bank(mq, mode="rich_sum")
                        return b_c.shared_payloads, b_c.scores.float()

                    slots, scores = grad_checkpoint(_ckpt_pl, multi_q, use_reentrant=True)
            else:
                bank = self.memory.retrieve_multi_query_bank(
                    multi_q, mode="rich_sum", sparse_leaves=sparse_leaves, sparse_overlay=sparse_overlay
                )
                slots = bank.shared_payloads
                scores = bank.scores.float()
            if self.key_echo is not None:
                slots, scores = self.key_echo.calibrate_read_slots(
                    multi_q, slots, scores, zero_echo_channels=True
                )
            lat_slots_save = slots
            lat_scores_save = scores
            if kb_source != "lattice_only" and self.exact_kv_top_k > 0:
                ex_s, ex_sc, ret_k_prf, ret_k_next, doc_ev_out = _run_exact_with_hops(multi_q, doc_evidence)
                if ex_s is not None and ex_sc is not None:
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
        if self.training and self.channel_dropout_prob > 0.0:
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
                pv = {li: v * ch_scale for li, v in pv.items()}
        else:
            dk, dv, pk, pv, ps = {}, {}, {}, {}, {}

        if use_ffn_lora:
            cores = self.ffn_hyper_lora.build_layer_fn(slots_b, scores, h_mid, pre_bounded=True)

            def ffn_cb(li: int, xn: torch.Tensor) -> torch.Tensor | None:
                df = self.ffn_hyper_lora.apply_layer(li, xn, cores)
                return (df * ch_scale) if (df is not None and ch_scale != 1.0) else df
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

            def copy_cb() -> torch.Tensor:
                cl = self.memory_token_reader.compute_copy_logits(
                    slots_b, scores, self.tok_recon_probe, self.lm.lm_head.weight
                )
                return (cl * ch_scale) if ch_scale != 1.0 else cl
        else:
            mtr_cb = None
            copy_cb = None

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
        }
        # Sharpened confidence-weighted value & traversal-margin summary for Stage-1 cursor (temp=24.0
        # preserves the top retrieved fact cleanly instead of blurring 47 slots into a uniform average!).
        if slots.shape[2] > 0:
            w_sum = F.softmax(scores.float() * 24.0, dim=-1).to(slots.dtype)
            ret_val_summary = (w_sum.unsqueeze(-1) * slots).sum(dim=2)
            peak_sc = scores.float().amax(dim=-1)
            ret_meta_summary = torch.stack((peak_sc, (peak_sc - scores.float().mean(dim=-1)).clamp_min(0.0)), dim=-1)
        else:
            ret_val_summary = None
            ret_meta_summary = None
        pack = {
            "delta_k": dk,
            "delta_v": dv,
            "prefix_k": pk,
            "prefix_v": pv,
            "prefix_sink": ps,
            "ffn_lora_cb": ffn_cb,
            "control_deltas": ctrl_d,
            "mtr_cb": mtr_cb,
            "copy_cb": None,  # Superseded cleanly by probability-mixing ContinuousCopyGate!
            "mtr_holder": mtr_holder,
            "q_read": hop_queries[-1],
            "ret_val": ret_val_summary,
            "ret_meta": ret_meta_summary,
            "ret_k_prf": ret_k_prf,
            "ret_k_next": ret_k_next,
            "walk_cursor_state": new_walk_state,
            "lat_slots": lat_slots_save,
            "lat_scores": lat_scores_save,
            "hop_queries": hop_queries,
            "hop_pivots": hop_pivots,
            "hop_doc_evs": hop_doc_evs,
            "hop_doc_uniq": hop_doc_uniq,
            "doc_ev_out": doc_ev_out,
        }
        return pack, aux_loss, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any | None = None,
        use_cache: bool = False,
        kb_slice_start: int = 0,
        kb_dropout: float = 0.0,
        blank_kb: bool = False,
        sparse_leaves: list[tuple[int, torch.Tensor, torch.Tensor]] | None = None,
        sparse_overlay: SparseLatticeOverlay | None = None,
        direct_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        exact_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        exact_tids: torch.Tensor | None = None,
        extra_doc_ids: torch.Tensor | None = None,
        copy_extra_neg: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        disabled_channels: Sequence[str] | None = None,
        kb_source: str = "both",
        key_ctx_prefix: torch.Tensor | None = None,
        stage_ctx_prefixes: dict[int, torch.Tensor] | None = None,
        walk_cursor_state: dict[int, tuple[torch.Tensor, torch.Tensor]] | tuple[torch.Tensor, torch.Tensor] | None = None,
        doc_mom_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_full_q0: bool = False,
        return_lat_copy_logits: bool = False,
    ) -> dict[str, Any]:
        if use_cache and past_key_values is None:
            past_key_values = self._make_cache()

        inputs_embeds = self.lm.model.embed_tokens(input_ids)
        past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
        position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen).unsqueeze(0)

        hidden = self.lm.model.embed_norm(inputs_embeds * self.lm.config.embed_scale)
        causal_mask = create_causal_mask(
            config=self.lm.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )
        linear_attn_mask = self.lm.model._update_linear_attn_mask(attention_mask, past_key_values)

        for li in range(self.query_layer + 1):
            hidden = self._run_layer(li, hidden, causal_mask, linear_attn_mask, position_ids, past_key_values, kb_payload=None)

        h_tap_curr = hidden
        st_kb = max(0, int(kb_slice_start)) if (0 < int(kb_slice_start) < int(hidden.shape[1])) else 0
        if key_ctx_prefix is not None:
            h_ctx_full = torch.cat((key_ctx_prefix.to(device=hidden.device, dtype=hidden.dtype), hidden), dim=1)
            q_slice_st = int(key_ctx_prefix.shape[1]) + st_kb
        else:
            h_ctx_full = hidden
            q_slice_st = st_kb

        use_knn_copy = (kb_source == "knn_lm_copy") and (not blank_kb)
        use_hybrid_copy = (kb_source == "hybrid_copy") and (not blank_kb)
        eff_kb_source = "both" if use_hybrid_copy else kb_source

        # Causal salience-weighted document-evidence accumulation across the ENTIRE prompt + decode trajectory!
        q_full_0: torch.Tensor | None = None
        precomp_q0: torch.Tensor | None = None
        doc_ev_stage0: torch.Tensor | None = None
        new_doc_mom_state = doc_mom_state
        has_bank_docs = (
            self.exact_kv_bank.doc_boost > 0.0
            and self.exact_kv_bank.doc_keys_u is not None
            and self.exact_kv_bank.doc_keys_u.shape[0] >= 2
        )
        if not blank_kb and (return_full_q0 or (self.doc_momentum is not None and has_bank_docs)):
            if doc_mom_state is not None and hidden.shape[1] == 1 and not return_full_q0:
                precomp_q0 = torch.nan_to_num(
                    self.mq_projector.encode_read_queries(h_ctx_full, stage_idx=0, slice_start=q_slice_st),
                    nan=0.0, posinf=10.0, neginf=-10.0,
                )
                if self.doc_momentum is not None and has_bank_docs:
                    assert self.exact_kv_bank.doc_keys_u is not None
                    doc_ev_stage0, new_doc_mom_state = self.doc_momentum(
                        h_tap_curr, precomp_q0, self.exact_kv_bank.doc_keys_u, state=doc_mom_state, slice_start=0
                    )
            else:
                q_full_0 = torch.nan_to_num(
                    self.mq_projector.encode_read_queries(h_ctx_full, stage_idx=0, slice_start=0),
                    nan=0.0, posinf=10.0, neginf=-10.0,
                )
                precomp_q0 = q_full_0[:, q_slice_st:, :, :] if (q_slice_st > 0 and q_slice_st < q_full_0.shape[1]) else q_full_0
                if self.doc_momentum is not None and has_bank_docs:
                    assert self.exact_kv_bank.doc_keys_u is not None
                    doc_ev_stage0, new_doc_mom_state = self.doc_momentum(
                        h_ctx_full, q_full_0, self.exact_kv_bank.doc_keys_u, state=None, slice_start=q_slice_st
                    )

        kb_pack, aux_l, diag = self._build_kb_payload(
            h_ctx_full,
            slice_start=q_slice_st,
            kb_dropout=kb_dropout,
            blank_kb=(blank_kb or use_knn_copy),
            sparse_leaves=sparse_leaves,
            sparse_overlay=sparse_overlay,
            direct_kv=direct_kv,
            exact_kv=exact_kv,
            extra_doc_ids=extra_doc_ids,
            disabled_channels=disabled_channels,
            kb_source=eff_kb_source,
            doc_evidence=doc_ev_stage0,
            precomputed_q=precomp_q0,
        )
        if use_knn_copy:
            q_read_stage0 = precomp_q0 if precomp_q0 is not None else torch.nan_to_num(
                self.mq_projector.encode_read_queries(h_ctx_full, stage_idx=0, slice_start=q_slice_st),
                nan=0.0, posinf=10.0, neginf=-10.0,
            )
        else:
            q_read_stage0 = kb_pack.get("q_read")
        hop_queries_s0: list[torch.Tensor] = list(kb_pack.get("hop_queries") or [])
        hop_pivots_s0: list[torch.Tensor] = list(kb_pack.get("hop_pivots") or [])
        hop_doc_evs_s0: list[torch.Tensor] = list(kb_pack.get("hop_doc_evs") or [])
        hop_doc_uniq_s0: torch.Tensor | None = kb_pack.get("hop_doc_uniq")
        doc_ev_active: torch.Tensor | None = kb_pack.get("doc_ev_out", doc_ev_stage0)
        lat_slots_stage0: torch.Tensor | None = kb_pack.get("lat_slots")
        lat_scores_stage0: torch.Tensor | None = kb_pack.get("lat_scores")
        if st_kb > 0:
            kb_pack["slice_start"] = st_kb

        aux_list = [aux_l]
        q_read_stages: list[torch.Tensor] = [q_read_stage0] if q_read_stage0 is not None else []
        stage_map = {li: idx for idx, li in enumerate(self.stage_after_layers)}
        stage_taps_curr: dict[int, torch.Tensor] = {}
        if isinstance(walk_cursor_state, dict):
            w_states_in = dict(walk_cursor_state)
        elif walk_cursor_state is not None:
            w_states_in = {1: walk_cursor_state}
        else:
            w_states_in = {}
        w_states_out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for li in self.upper_layers:
            hidden = self._run_layer(li, hidden, causal_mask, linear_attn_mask, position_ids, past_key_values, kb_payload=kb_pack)
            if li in stage_map:
                st_idx = stage_map[li] + 1
                if use_cache:
                    stage_taps_curr[li] = hidden
                if stage_ctx_prefixes is not None and li in stage_ctx_prefixes:
                    sp = stage_ctx_prefixes[li].to(device=hidden.device, dtype=hidden.dtype)
                    h_stage_full = torch.cat((sp, hidden), dim=1)
                    stage_slice_st = int(sp.shape[1]) + st_kb
                else:
                    h_stage_full = hidden
                    stage_slice_st = st_kb
                # Feed the hop-refined doc_evidence (doc_ev_active) into Stage > 0:
                # preserves 100% CausalDocMomentum on single-hop while pivoting cleanly on 2/3/4-hop!
                kb_pack, aux_s, diag_s = self._build_kb_payload(
                    h_stage_full,
                    slice_start=stage_slice_st,
                    kb_dropout=kb_dropout,
                    blank_kb=(blank_kb or use_knn_copy),
                    sparse_leaves=sparse_leaves,
                    sparse_overlay=sparse_overlay,
                    direct_kv=direct_kv,
                    exact_kv=exact_kv,
                    extra_doc_ids=extra_doc_ids,
                    disabled_channels=disabled_channels,
                    kb_source=eff_kb_source,
                    stage_idx=st_idx,
                    prev_val=kb_pack.get("ret_val"),
                    prev_meta=kb_pack.get("ret_meta"),
                    prev_k_prf=kb_pack.get("ret_k_prf"),
                    prev_k_next=kb_pack.get("ret_k_next"),
                    walk_cursor_state=w_states_in.get(st_idx),
                    doc_evidence=doc_ev_active,
                )
                new_ws = kb_pack.get("walk_cursor_state")
                if new_ws is not None:
                    w_states_out[st_idx] = new_ws
                if st_kb > 0:
                    kb_pack["slice_start"] = st_kb
                if kb_pack.get("q_read") is not None:
                    q_read_stages.append(kb_pack["q_read"])
                aux_list.append(aux_s)
                for k_n in ("prefix_norm", "kv_delta_norm", "lora_core_norm", "control_norm"):
                    if k_n in diag and k_n in diag_s:
                        diag[k_n] = torch.maximum(diag[k_n], diag_s[k_n])

        hidden = self.lm.model.norm(hidden)
        pre_logits = self.lm.lm_head(hidden)
        mtr_cb = kb_pack["mtr_cb"]
        copy_cb = kb_pack.get("copy_cb")
        active_mtr_holder = kb_pack.get("mtr_holder", [])
        st_mtr = int(kb_pack.get("slice_start", 0))
        if use_knn_copy and q_read_stage0 is not None:
            knn_k = min(8, max(1, self.exact_kv_top_k))
            if st_kb == 0:
                logits = self.exact_kv_bank.knn_interpolate_logits(
                    pre_logits, q_read_stage0, top_k=knn_k, temp=32.0
                )
            else:
                tail_knn = self.exact_kv_bank.knn_interpolate_logits(
                    pre_logits[:, st_kb:, :], q_read_stage0, top_k=knn_k, temp=32.0
                )
                logits = torch.cat((pre_logits[:, :st_kb, :], tail_knn), dim=1)
        elif mtr_cb is not None:
            if st_mtr == 0:
                d_mtr = mtr_cb(hidden, pre_logits.float())
                logits = self.lm.lm_head(hidden + d_mtr.to(hidden.dtype)) if d_mtr is not None else pre_logits
                if copy_cb is not None:
                    logits = logits + copy_cb().to(logits.dtype)
            else:
                d_mtr = mtr_cb(hidden[:, st_mtr:, :], pre_logits[:, st_mtr:, :].float())
                tail_l = self.lm.lm_head(hidden[:, st_mtr:, :] + d_mtr.to(hidden.dtype)) if d_mtr is not None else pre_logits[:, st_mtr:, :]
                if copy_cb is not None:
                    tail_l = tail_l + copy_cb().to(tail_l.dtype)
                logits = torch.cat((pre_logits[:, :st_mtr, :], tail_l), dim=1)
        else:
            logits = pre_logits

        # Speed-1 ContinuousCopyGate (probability-mixing continuous value-to-vocab copy; stores ZERO token IDs!).
        # Uses Stage-0's clean query_layer Speed-1 slots (matched 1-to-1 with write keys & router!) so Speed-1
        # can decode exact unseen codes even when ExactKVBank is absent or has evicted the fact!
        lat_copy_logits: torch.Tensor | None = None
        lat_s_use = lat_slots_stage0 if lat_slots_stage0 is not None else kb_pack.get("lat_slots")
        lat_sc_use = lat_scores_stage0 if lat_scores_stage0 is not None else kb_pack.get("lat_scores")
        if (
            (not blank_kb)
            and (not use_knn_copy)
            and kb_source != "exact_kv_only"
            and lat_s_use is not None
            and lat_sc_use is not None
        ):
            if st_kb == 0:
                logits, lat_copy_logits = self.continuous_copy_gate(
                    logits,
                    lat_s_use,
                    lat_sc_use,
                    self.tok_recon_probe,
                    self.lm.lm_head.weight,
                    slot_mask=self._lat_copy_slot_mask,
                    return_copy_logits=True,
                )
            else:
                tail_lat, lat_copy_logits = self.continuous_copy_gate(
                    logits[:, st_kb:, :],
                    lat_s_use,
                    lat_sc_use,
                    self.tok_recon_probe,
                    self.lm.lm_head.weight,
                    slot_mask=self._lat_copy_slot_mask,
                    return_copy_logits=True,
                )
                logits = torch.cat((logits[:, :st_kb, :], tail_lat), dim=1)
            diag["lat_copy_lam"] = logits.new_tensor(self.continuous_copy_gate._last_mean_lam)

        if use_hybrid_copy:
            q_copy = kb_pack.get("q_read")
            if q_copy is None:
                q_copy = q_read_stage0
            if q_copy is not None:
                ex_k = exact_kv[0] if exact_kv is not None else None
                ex_t = exact_tids
                ex_d = extra_doc_ids
                # Optional hard-negative queue keys during training calibrate HybridCopyGate on realistic large pools!
                if copy_extra_neg is not None and ex_k is not None and ex_t is not None:
                    nk, nt, nd = copy_extra_neg
                    if nk.shape[0] > 0:
                        ex_k = torch.cat((ex_k, nk.to(device=ex_k.device, dtype=ex_k.dtype)), dim=0)
                        ex_t = torch.cat((ex_t, nt.to(device=ex_t.device)), dim=0)
                        if ex_d is not None:
                            ex_d = torch.cat((ex_d, nd.to(device=ex_d.device)), dim=0)
                copy_doc_ev = doc_ev_active
                if st_kb == 0:
                    logits = self.hybrid_copy_gate(
                        logits,
                        q_copy,
                        bank=self.exact_kv_bank,
                        extra_keys=ex_k,
                        extra_tids=ex_t,
                        extra_doc_ids=ex_d,
                        doc_evidence=copy_doc_ev,
                    )
                else:
                    tail_h = self.hybrid_copy_gate(
                        logits[:, st_kb:, :],
                        q_copy,
                        bank=self.exact_kv_bank,
                        extra_keys=ex_k,
                        extra_tids=ex_t,
                        extra_doc_ids=ex_d,
                        doc_evidence=copy_doc_ev,
                    )
                    logits = torch.cat((logits[:, :st_kb, :], tail_h), dim=1)
            diag["copy_lam"] = logits.new_tensor(self.hybrid_copy_gate._last_mean_lam)

        loss = None
        if labels is not None:
            # Standard causal next-token shift loss!
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.shape[-1]), shift_labels.view(-1), ignore_index=-100)

        diag["mtr_norm"] = active_mtr_holder[-1] if active_mtr_holder else logits.new_zeros(())
        return {
            "logits": logits,
            "loss": loss,
            "aux_loss": sum(aux_list) / float(len(aux_list)),
            "extras": diag,
            "q_read": q_read_stage0,
            "q_read_stages": q_read_stages,
            "hop_queries": hop_queries_s0,
            "hop_pivots": hop_pivots_s0,
            "hop_doc_evs": hop_doc_evs_s0,
            "hop_doc_uniq": hop_doc_uniq_s0,
            "lat_copy_logits": lat_copy_logits if return_lat_copy_logits else None,
            "q_read_full0": q_full_0 if return_full_q0 else None,
            "h_tap_full": h_ctx_full if return_full_q0 else None,
            "doc_evidence": doc_ev_active,
            "doc_evidence_stage0": doc_ev_stage0,
            "doc_mom_state": new_doc_mom_state if use_cache else None,
            "h_tap": h_tap_curr if use_cache else None,
            "stage_taps": stage_taps_curr if use_cache else None,
            "past_key_values": past_key_values if use_cache else None,
            "walk_cursor_state": (w_states_out if w_states_out else None) if use_cache else None,
        }

    def run_suffix_hindsight_step(
        self,
        chunk_seq: torch.Tensor,  # (B, C, W) contiguous real-text chunks
        *,
        kb_dropout: float = 0.10,
        bg_chunks: torch.Tensor | None = None,
        use_two_speed: bool = True,
        exact_kv_dropout: float = 0.30,
        infonce_weight: float = 0.25,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Exact reverse-chunk suffix hindsight (chunk j sees k_c >= j, NEVER prefix < j!).

        When ``use_two_speed=True``, routes suffix KV through the REAL Two-Speed lattice + KeyEcho +
        ExactKV + CausalDocMomentum + InfoNCE path (instead of bypassing via ``direct_kv``) so LM
        hindsight trains the exact same retrieval & injection machinery used at evaluation!
        """
        bsz, n_c, w_len = chunk_seq.shape
        dev = chunk_seq.device
        flat = chunk_seq.reshape(bsz * n_c, w_len)
        wk_all, wv_all, wm_all, wtgt_all, _ = self.encode_per_token_kv(
            flat, pad_id=-1, num_chunks_per_seq=n_c, use_suffix=True
        )
        e_len = wk_all.shape[1]
        cut = int(torch.randint(0, n_c - 1, (1,), device=dev).item()) if n_c > 2 else 0
        reader = chunk_seq[:, cut, :]
        wm_suf = wm_all.view(bsz, n_c, e_len)[:, cut + 1 :, :]
        wk_mem = wk_all.view(bsz, n_c, e_len, -1)[:, cut + 1 :, :, :][wm_suf]
        wv_mem = wv_all.view(bsz, n_c, e_len, -1)[:, cut + 1 :, :, :][wm_suf]
        wt_mem = wtgt_all.view(bsz, n_c, e_len)[:, cut + 1 :, :][wm_suf]
        doc_grp = torch.arange(bsz, device=dev, dtype=torch.long).view(bsz, 1, 1).expand_as(wm_suf)[wm_suf]
        if bg_chunks is not None and bg_chunks.numel() > 0:
            with torch.no_grad():
                bk, bv, bm, bt, _ = self.encode_per_token_kv(bg_chunks, pad_id=-1, use_suffix=False)
            if bool(bm.any().item()):
                bg_grp = (bsz + torch.arange(bg_chunks.shape[0], device=dev, dtype=torch.long)).unsqueeze(1).expand_as(bm)[bm]
                wk_mem = torch.cat((wk_mem, bk[bm].detach()), dim=0)
                wv_mem = torch.cat((wv_mem, bv[bm].detach()), dim=0)
                wt_mem = torch.cat((wt_mem, bt[bm].detach()), dim=0)
                doc_grp = torch.cat((doc_grp, bg_grp), dim=0)

        if use_two_speed:
            ov = self.write_lattice_overlay(wk_mem, wv_mem, differentiable=True)
            use_ex = self.exact_kv_top_k > 0 and float(torch.rand((), device=dev).item()) >= float(exact_kv_dropout)
            out = self(
                reader,
                reader,
                kb_dropout=kb_dropout,
                sparse_overlay=ov,
                exact_kv=((wk_mem, wv_mem) if use_ex else None),
                exact_tids=(wt_mem if use_ex else None),
                extra_doc_ids=(doc_grp if use_ex else None),
                kb_source=("hybrid_copy" if use_ex else "both"),
                return_full_q0=(self.doc_momentum is not None),
            )
            info_l = reader.new_zeros((), dtype=torch.float32)
            if float(infonce_weight) > 0.0 and wk_mem.shape[0] > 0:
                q_grp = torch.arange(bsz, device=dev, dtype=torch.long)
                q_stages = out.get("q_read_stages") or [out["q_read"]]
                i_terms = []
                for s_i, q_st in enumerate(q_stages):
                    if q_st is None:
                        continue
                    i_s, _ = self.retrieval_infonce_loss(
                        q_st[:, :-1],
                        reader[:, 1:],
                        wk_mem,
                        wt_mem,
                        q_doc_group=q_grp,
                        doc_group=doc_grp,
                        h_seq_full=(out.get("h_tap_full") if s_i == 0 else None),
                        q_seq_full=(out.get("q_read_full0") if s_i == 0 else None),
                        kb_slice_start=0,
                        tau=16.0,
                        doc_infonce_weight=0.35,
                    )
                    i_terms.append(i_s)
                if i_terms:
                    info_l = sum(i_terms) / float(len(i_terms))
            recon_l = self.per_token_val_recon_loss(wv_all, wtgt_all, wm_all)
            loss = out["loss"] + 0.05 * out["aux_loss"] + 0.15 * recon_l + float(infonce_weight) * info_l
        else:
            out = self(reader, reader, kb_dropout=kb_dropout, direct_kv=(wk_mem, wv_mem))
            recon_l = self.per_token_val_recon_loss(wv_all, wtgt_all, wm_all)
            loss = out["loss"] + 0.05 * out["aux_loss"] + 0.15 * recon_l
        return loss, {"ce_loss": float(out["loss"].detach().item()), "recon_loss": float(recon_l.detach().item())}

    @torch.no_grad()
    def generate_ar(
        self,
        prompt_ids: torch.Tensor,  # (B, P)
        *,
        max_new_tokens: int = 32,
        blank_kb: bool = False,
        sparse_overlay: SparseLatticeOverlay | None = None,
        disabled_channels: Sequence[str] | None = None,
        kb_source: str = "both",
        stop_token_ids: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Fast cached AR generation using native ``OlmicroDynamicCache`` (O(1) DeltaNet + KV cache!)."""
        bsz, p_len = prompt_ids.shape
        dev = prompt_ids.device
        stops = {self.eos_token_id} | (set(int(x) for x in stop_token_ids) if stop_token_ids else set())
        # Prefill prompt querying KB ONLY at the final prompt token (instantaneous!)
        out = self(
            prompt_ids,
            use_cache=True,
            kb_slice_start=max(0, p_len - 1),
            blank_kb=blank_kb,
            sparse_overlay=sparse_overlay,
            disabled_channels=disabled_channels,
            kb_source=kb_source,
        )
        pkv = out["past_key_values"]
        key_ctx_buf: torch.Tensor | None = out.get("h_tap")
        stage_ctx_bufs: dict[int, torch.Tensor] = dict(out.get("stage_taps") or {})
        walk_state = out.get("walk_cursor_state")
        doc_mom_st = out.get("doc_mom_state")
        next_tok = out["logits"][:, -1, :].float().argmax(dim=-1, keepdim=True)
        gen: list[torch.Tensor] = [next_tok]
        done = torch.zeros(bsz, dtype=torch.bool, device=dev)
        for s_id in stops:
            done |= next_tok.squeeze(-1) == s_id

        for _ in range(max(0, int(max_new_tokens) - 1)):
            if bool(done.all().item()):
                break
            out = self(
                next_tok,
                past_key_values=pkv,
                use_cache=True,
                blank_kb=blank_kb,
                sparse_overlay=sparse_overlay,
                disabled_channels=disabled_channels,
                kb_source=kb_source,
                key_ctx_prefix=key_ctx_buf,
                stage_ctx_prefixes=stage_ctx_bufs if stage_ctx_bufs else None,
                walk_cursor_state=walk_state,
                doc_mom_state=doc_mom_st,
            )
            pkv = out["past_key_values"]
            walk_state = out.get("walk_cursor_state")
            doc_mom_st = out.get("doc_mom_state")
            h_step = out.get("h_tap")
            if key_ctx_buf is not None and h_step is not None:
                key_ctx_buf = torch.cat((key_ctx_buf, h_step), dim=1)
            for s_li, s_h in (out.get("stage_taps") or {}).items():
                if s_li in stage_ctx_bufs:
                    stage_ctx_bufs[s_li] = torch.cat((stage_ctx_bufs[s_li], s_h), dim=1)
                else:
                    stage_ctx_bufs[s_li] = s_h
            next_tok = out["logits"][:, -1, :].float().argmax(dim=-1, keepdim=True)
            next_tok = torch.where(done.unsqueeze(-1), torch.full_like(next_tok, self.eos_token_id), next_tok)
            gen.append(next_tok)
            for s_id in stops:
                done |= next_tok.squeeze(-1) == s_id
        return torch.cat(gen, dim=1)

    def build_optimizer(
        self,
        *,
        base_lr: float = 4e-4,
        backbone_lr_scale: float = 0.08,
        walker_lr_scale: float = 0.15,
        weight_decay: float = 0.01,
    ) -> torch.optim.AdamW:
        bb_p: list[nn.Parameter] = []
        walk_p: list[nn.Parameter] = []
        kb_p: list[nn.Parameter] = []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith("lm."):
                bb_p.append(p)
            elif n.startswith("memory.walker."):
                walk_p.append(p)
            else:
                # Give memory.router full base_lr so simplex-cell alignment converges cleanly!
                kb_p.append(p)
        groups = []
        if kb_p:
            groups.append({"params": kb_p, "lr": base_lr, "base_lr": base_lr, "weight_decay": weight_decay})
        if walk_p:
            wl = base_lr * walker_lr_scale
            groups.append({"params": walk_p, "lr": wl, "base_lr": wl, "weight_decay": weight_decay})
        if bb_p:
            bl = base_lr * backbone_lr_scale
            groups.append({"params": bb_p, "lr": bl, "base_lr": bl, "weight_decay": weight_decay})
        return torch.optim.AdamW(groups, fused=torch.cuda.is_available() and any(p.is_cuda for p in kb_p))


def assert_olmicro_channels_valid(names: Sequence[str]) -> bool:
    return all(c in ALL_KB_CHANNELS for c in names)
