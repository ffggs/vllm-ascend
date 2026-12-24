#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# from collections.abc import Iterable
# mypy: ignore-errors


import os
from functools import wraps
from itertools import islice

import torch
import torch.distributed as dist
import torch_npu
from vllm import envs
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.distributed.parallel_state import get_pcp_group, get_pp_group, get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention as _GDNBaseCls
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5ForCausalLM,
    Qwen3_5ForCausalLMBase,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeForCausalLM,
)
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention, Qwen3NextSparseMoeBlock

try:
    from vllm.model_executor.models.qwen3_5_mtp import Qwen3_5MultiTokenPredictor
    from vllm.sequence import IntermediateTensors
except ImportError:
    Qwen3_5MultiTokenPredictor = None
    IntermediateTensors = None
from vllm.model_executor.models.qwen3_next import Qwen3NextForCausalLM

from vllm.utils.torch_utils import direct_register_custom_op
from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention, initialize_packed_conv_weight
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.common.ops.fused_norm_quant import (
    get_ascend_input_quant_key,
    maybe_fused_add_norm_quant,
)
from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather, sp_reduce_scatter
from vllm_ascend.ops.layernorm import AscendGemmaRMSNorm
from vllm_ascend.ops.linear import row_linear_w8a8_sp_rs, set_adaptive_prefill_mmrs_ctx
from vllm_ascend.models.qwen_gdn_recoverssm import (
    _uses_gdn_recoverssm,
    gdn_mamba_state_dtype_from_config,
    gdn_mamba_state_shape_from_config,
)
from vllm_ascend.ops.gdn_checkpoint import initialize_gdn_checkpoints

_GDN_PATCH_TARGET = _GDNBaseCls
_GDN_ORIGINAL_INIT = _GDN_PATCH_TARGET.__init__


def _flashcomm_switch_enabled(vllm_config) -> bool:
    """Whether the user explicitly turned on the FlashComm switch.

    Mirrors the ``enable_flashcomm1`` read in
    ``AscendConfig.derive_and_validate`` (additional_config first, then the
    ``VLLM_ASCEND_ENABLE_FLASHCOMM1`` env var) so this predicate and the
    config-time resolution can never diverge.
    """
    additional_config = getattr(vllm_config, "additional_config", None) or {}
    switch = additional_config.get("enable_flashcomm1", False)
    if isinstance(switch, str):
        return switch.strip().lower() in ("1", "true")
    if bool(switch):
        return True
    return os.getenv("VLLM_ASCEND_ENABLE_FLASHCOMM1", "0").strip().lower() in ("1", "true")


# Dense (non-MoE) model families that run sequence parallelism through the
# FlashComm switch on Ascend. The Qwen3.5 dense family covers Qwen3.5-27B,
# Qwen3.6-27B and Qwen3.8-27B dense checkpoints (model_type "qwen3_5_text").
DENSE_SP_MODEL_TYPES = ("qwen3_5_text",)


def enable_dense_sp(vllm_config=None) -> bool:
    """Dense-model sequence parallelism for the Qwen3.5 dense family.

    Upstream gates sequence parallelism on ``use_sequence_parallel_moe``,
    which requires an MoE checkpoint with expert parallelism. On Ascend the
    FlashComm switch additionally covers the dense Qwen3.5 family: hidden
    states and the residual stay sequence-sharded across the whole decoder
    stack, attention (full and GDN) gathers before / reduce-scatters after its
    sequence-parallel output projection, and the dense MLP gathers around its
    TP-sharded weights. Enabled with TP > 1, PP == 1 and
    ``additional_config.enable_flashcomm1`` (or the
    ``VLLM_ASCEND_ENABLE_FLASHCOMM1`` env var).

    Active only where the standard worker patches load: this module installs
    the dense-SP decoder layout and ``patch/worker/__init__.py`` imports it
    exclusively under ``STANDARD_WORKER_PATCHES`` (310P wires its GDN stack
    through ``patch_idex_310`` instead).

    ``vllm_ascend.utils.enable_sp`` consults this predicate through a lazy
    import; keep this module importable without a live NPU (its UTs run on
    CPU).
    """
    if not get_current_hardware_profile().supports(HardwareCapability.STANDARD_WORKER_PATCHES):
        return False

    if vllm_config is None:
        try:
            from vllm.config import get_current_vllm_config

            vllm_config = get_current_vllm_config()
        except AssertionError:
            vllm_config = None

    if vllm_config is None:
        return False

    parallel_config = vllm_config.parallel_config
    tp_size = getattr(parallel_config, "tensor_parallel_size", 0)
    pp_size = getattr(parallel_config, "pipeline_parallel_size", 0)
    if tp_size <= 1 or pp_size != 1:
        return False

    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return False
    hf_text_config = getattr(model_config, "hf_text_config", None)
    if getattr(hf_text_config, "model_type", None) not in DENSE_SP_MODEL_TYPES:
        return False

    return _flashcomm_switch_enabled(vllm_config)


def _uses_multimodal_rope(attention: Qwen3NextAttention) -> bool:
    """Return whether a Qwen3.5 attention layer exposes multimodal RoPE."""
    return "qwen3_5" in attention.config.model_type and hasattr(attention.rotary_emb, "mrope_section")


class AscendQwen3NextAttention(Qwen3NextAttention):
    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor | QuantizedActivation, output: torch.Tensor = None
    ):
        qkv, _ = self.qkv_proj(hidden_states)
        if _uses_multimodal_rope(self):
            # MRV2 MTP uses 1D text positions; the fused kernel reads three planes.
            if positions.ndim == 1:
                positions = positions.unsqueeze(0).expand(3, -1)
            cos_sin_cache = getattr(self.rotary_emb, "_ascend_cos_sin_bf16", self.rotary_emb.cos_sin_cache)
            if (
                qkv.dtype == torch.bfloat16
                and cos_sin_cache.ndim == 2
                and cos_sin_cache.shape[0] > 0
                and cos_sin_cache.shape[1] == self.rotary_emb.rotary_dim
                and cos_sin_cache.stride(1) == 1
                and cos_sin_cache.dtype == qkv.dtype
                and cos_sin_cache.device == qkv.device
                and positions.device == qkv.device
                and positions.dtype in (torch.int32, torch.int64)
            ):
                q, k, v, gate = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(
                    qkv=qkv,
                    q_weight=self.q_norm.weight,
                    k_weight=self.k_norm.weight,
                    cos_sin=cos_sin_cache,
                    num_q_heads=self.num_heads,
                    num_kv_heads=self.num_kv_heads,
                    head_size=self.head_dim,
                    eps=self.config.rms_norm_eps,
                    mrope_section=self.rotary_emb.mrope_section,
                    is_interleaved=self.rotary_emb.mrope_interleaved,
                    rope_dim=self.rotary_emb.rotary_dim,
                    has_gate=self.attn_output_gate,
                    positions=positions,
                    weight_offset=1.0,
                )
            else:
                cos_sin = self.rotary_emb.cos_sin_cache[positions]
                if cos_sin.device != qkv.device:
                    cos_sin = cos_sin.to(qkv.device)
                if cos_sin.dtype != qkv.dtype:
                    cos_sin = cos_sin.to(qkv.dtype)

                q, k, v, gate = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(
                    qkv=qkv,
                    q_weight=1.0 + self.q_norm.weight,
                    k_weight=1.0 + self.k_norm.weight,
                    cos_sin=cos_sin,
                    num_q_heads=self.num_heads,
                    num_kv_heads=self.num_kv_heads,
                    head_size=self.head_dim,
                    eps=self.config.rms_norm_eps,
                    mrope_section=self.rotary_emb.mrope_section,
                    is_interleaved=self.rotary_emb.mrope_interleaved,
                    rope_dim=self.rotary_emb.rotary_dim,
                    has_gate=self.attn_output_gate,
                )
        else:
            if self.attn_output_gate:
                q_gate, k, v = qkv.split([self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
                orig_shape = q_gate.shape[:-1]
                q_gate = q_gate.view(*orig_shape, self.num_heads, -1)
                q, gate = torch.chunk(q_gate, 2, dim=-1)
                q = q.reshape(*orig_shape, -1)
                gate = gate.reshape(*orig_shape, -1)
            else:
                q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

            q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).view(-1, self.num_heads * self.head_dim)
            k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).view(-1, self.num_kv_heads * self.head_dim)

            q, k = self.rotary_emb(positions, q, k)

        attn_output = self.attn(q, k, v)

        if self.attn_output_gate:
            gate = torch.sigmoid(gate)
            attn_output = attn_output * gate

        out, _ = self.o_proj(attn_output)
        if output is not None:
            output[:] = out
        return out


def _sequence_parallel_dense_mlp_forward(mlp: torch.nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """Run a TP-sharded dense MLP on the sequence-parallel token shard.

    ``gate_up_proj``/``down_proj`` keep their TP weight shards, so every rank
    must see the same (padded) token rows: all-gather the shard, run the
    column-parallel / row-parallel GEMMs (``down_proj.reduce_results=False``
    leaves partial sums) and reduce-scatter back to the rank-local shard.
    """
    hidden_states = sp_all_gather(hidden_states)
    gate_up, _ = mlp.gate_up_proj(hidden_states)
    hidden_states = mlp.act_fn(gate_up)
    hidden_states, _ = mlp.down_proj(hidden_states)
    return sp_reduce_scatter(hidden_states)


def _ascend_swiglu_bf16_dynamic_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops._C_ascend.swiglu_bf16_dynamic_quant(x)


def _ascend_swiglu_bf16_dynamic_quant_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty((x.shape[0], x.shape[1] // 2), dtype=torch.int8, device=x.device),
        torch.empty((x.shape[0],), dtype=torch.float32, device=x.device),
    )


def _ascend_add_rms_norm_bf16_dynamic_quant(
    x1: torch.Tensor,
    x2: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops._C_ascend.add_rms_norm_bf16_dynamic_quant(x1, x2, gamma, eps)


def _ascend_add_rms_norm_bf16_dynamic_quant_fake(
    x1: torch.Tensor,
    x2: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty(x1.shape, dtype=torch.int8, device=x1.device),
        torch.empty((x1.shape[0],), dtype=torch.float32, device=x1.device),
        torch.empty_like(x1),
    )


direct_register_custom_op(
    op_name="ascend_swiglu_bf16_dynamic_quant",
    op_func=_ascend_swiglu_bf16_dynamic_quant,
    fake_impl=_ascend_swiglu_bf16_dynamic_quant_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="ascend_add_rms_norm_bf16_dynamic_quant",
    op_func=_ascend_add_rms_norm_bf16_dynamic_quant,
    fake_impl=_ascend_add_rms_norm_bf16_dynamic_quant_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def _supports_a3_0ulp_custom_op(op_name: str) -> bool:
    return (
        not envs.VLLM_BATCH_INVARIANT
        and get_current_hardware_profile().supports(HardwareCapability.QFA_INT8_PAGED_ATTENTION)
        and hasattr(torch.ops._C_ascend, op_name)
    )


def _can_use_gdn_add_rms_norm_dynamic_quant(
    layer: Qwen3_5DecoderLayer,
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
) -> bool:
    if (
        not _supports_a3_0ulp_custom_op("add_rms_norm_bf16_dynamic_quant")
        or hidden_states.ndim != 2
        or residual.ndim != 2
        or hidden_states.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or hidden_states.shape[1] != residual.shape[1]
        or hidden_states.shape[1] % 64 != 0
        or hidden_states.shape[1] > 8192
    ):
        return False
    in_proj_qkvz = getattr(layer.linear_attn, "in_proj_qkvz", None)
    in_proj_ba = getattr(layer.linear_attn, "in_proj_ba", None)
    return (
        in_proj_qkvz is not None
        and in_proj_ba is not None
        and getattr(in_proj_qkvz, "custom_op", None) is None
        and getattr(in_proj_ba, "custom_op", None) is None
        and get_ascend_input_quant_key(in_proj_qkvz) == kInt8DynamicTokenSym
        and get_ascend_input_quant_key(in_proj_ba) == kInt8DynamicTokenSym
    )


def _run_gdn_add_rms_norm_dynamic_quant(
    norm: torch.nn.Module,
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    weight = norm._weight_plus_one() if isinstance(norm, AscendGemmaRMSNorm) else norm.weight
    return torch.ops.vllm.ascend_add_rms_norm_bf16_dynamic_quant(
        hidden_states,
        residual,
        weight,
        norm.variance_epsilon,
    )


def _can_use_swiglu_dynamic_quant(down_proj: torch.nn.Module, gate_up: torch.Tensor) -> bool:
    return (
        _supports_a3_0ulp_custom_op("swiglu_bf16_dynamic_quant")
        and gate_up.ndim == 2
        and gate_up.dtype == torch.bfloat16
        and gate_up.shape[1] % 128 == 0
        and gate_up.shape[1] <= 32768
        and getattr(down_proj, "custom_op", None) is None
        and getattr(down_proj, "input_is_parallel", False)
        and get_ascend_input_quant_key(down_proj) == kInt8DynamicTokenSym
    )


def _dense_mlp_forward_maybe_fused_swiglu_quant(
    mlp: torch.nn.Module,
    hidden_states: torch.Tensor | QuantizedActivation,
) -> torch.Tensor:
    gate_up, _ = mlp.gate_up_proj(hidden_states)
    if _can_use_swiglu_dynamic_quant(mlp.down_proj, gate_up):
        q_act, s_act = torch.ops.vllm.ascend_swiglu_bf16_dynamic_quant(gate_up)
        orig_shape = (gate_up.shape[0], gate_up.shape[1] // 2)
        del gate_up
        act: torch.Tensor | QuantizedActivation = QuantizedActivation(
            data=q_act,
            scale=s_act,
            orig_dtype=torch.bfloat16,
            orig_shape=orig_shape,
            quant_key=kInt8DynamicTokenSym,
        )
    else:
        act = mlp.act_fn(gate_up)
        del gate_up
    out, _ = mlp.down_proj(act)
    return out


class AscendQwen3_5DecoderLayer(Qwen3_5DecoderLayer):
    """Sequence-parallel decoder layer for the Qwen3.5 family.

    Replicates upstream ``Qwen3NextDecoderLayer.forward`` and extends it for
    Ascend sequence parallelism: under SP the attention output projections
    (``o_proj`` / GDN ``out_proj``) leave TP partial sums that this layer
    completes with a reduce-scatter, and a dense ``Qwen3NextMLP`` gathers the
    full sequence around its TP-sharded weights. MoE blocks keep the upstream
    ``already_sequence_parallel=True`` contract. The layout is driven by
    ``use_attn_reduce_scatter_for_moe``, which the patched ``__init__`` below
    also raises for the dense Qwen3.5 family when the FlashComm switch
    enables dense SP.
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor = None,
        **kwargs: object,
    ):
        use_sp = getattr(self, "use_attn_reduce_scatter_for_moe", False)
        full_num_tokens = positions.shape[-1]

        is_gdn = self.layer_type == "linear_attention"
        in_proj = self.linear_attn.in_proj_qkvz if is_gdn else self.self_attn.qkv_proj

        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            if use_sp:
                hidden_states, residual = self.input_layernorm(hidden_states, residual)
            elif is_gdn:
                if _can_use_gdn_add_rms_norm_dynamic_quant(self, hidden_states, residual):
                    q_data, q_scale, residual = _run_gdn_add_rms_norm_dynamic_quant(
                        self.input_layernorm, hidden_states, residual
                    )
                    hidden_states = QuantizedActivation(
                        data=q_data,
                        scale=q_scale,
                        orig_dtype=torch.bfloat16,
                        orig_shape=residual.shape,
                        quant_key=kInt8DynamicTokenSym,
                    )
                else:
                    hidden_states, residual = self.input_layernorm(hidden_states, residual)
            else:
                hidden_states, residual = maybe_fused_add_norm_quant(
                    hidden_states,
                    residual,
                    self.input_layernorm,
                    in_proj,
                )

        if use_sp:
            # Attention (full and GDN) needs the full token sequence; the
            # sequence-parallel output projection above it leaves partial
            # sums that the reduce-scatter below completes on the shard.
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]

        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states=hidden_states)
        elif self.layer_type == "full_attention":
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                positions=positions,
            )
        else:
            raise ValueError("Invalid layer_type")

        if self.layer_scale:
            if len(hidden_states.shape) == 2:
                hidden_states = hidden_states * (self.attn_layer_scale.to(hidden_states.dtype)[0] + 1)
            else:
                hidden_states = hidden_states * (self.attn_layer_scale.to(hidden_states.dtype) + 1)

        if use_sp:
            hidden_states = sp_reduce_scatter(hidden_states)

        # Fully Connected
        if use_sp or isinstance(self.mlp, Qwen3NextSparseMoeBlock):
            hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        else:
            hidden_states, residual = maybe_fused_add_norm_quant(
                hidden_states,
                residual,
                self.post_attention_layernorm,
                self.mlp.gate_up_proj,
            )

        if use_sp:
            if isinstance(self.mlp, Qwen3NextSparseMoeBlock):
                hidden_states = self.mlp(hidden_states, already_sequence_parallel=True)
            else:
                # TP-sharded dense weights must see the same token rows on
                # every rank; restore the padded full sequence for the MLP,
                # then reduce its TP partial output back to the local shard.
                hidden_states = _sequence_parallel_dense_mlp_forward(self.mlp, hidden_states)
        elif isinstance(self.mlp, Qwen3NextSparseMoeBlock):
            hidden_states = self.mlp(hidden_states)
        else:
            hidden_states = _dense_mlp_forward_maybe_fused_swiglu_quant(self.mlp, hidden_states)

        if self.layer_scale:
            if len(hidden_states.shape) == 2:
                hidden_states = hidden_states * (self.ffn_layer_scale.to(hidden_states.dtype)[0] + 1)
            else:
                assert len(hidden_states.shape) == len(self.ffn_layer_scale.shape), (
                    f"shape must be the same {len(hidden_states.shape)}, {len(self.ffn_layer_scale.shape)}"
                )
                hidden_states = hidden_states * (self.ffn_layer_scale.to(hidden_states.dtype) + 1)

        return hidden_states, residual


_QWEN3_5_LAYER_ORIGINAL_INIT = Qwen3_5DecoderLayer.__init__


def _prepare_qwen3_5_layer_runtime_caches(layer: Qwen3_5DecoderLayer) -> None:
    """Pre-compute GemmaRMSNorm (1 + w) and BF16 rotary cache after weights load."""
    for norm_attr in ("input_layernorm", "post_attention_layernorm"):
        norm = getattr(layer, norm_attr, None)
        if isinstance(norm, AscendGemmaRMSNorm):
            norm.prepare_weight_plus_one()
    self_attn = getattr(layer, "self_attn", None)
    rotary_emb = getattr(self_attn, "rotary_emb", None)
    if rotary_emb is not None and hasattr(rotary_emb, "cos_sin_cache"):
        cs = rotary_emb.cos_sin_cache
        if cs.device.type == "npu" and cs.ndim == 2 and cs.dtype != torch.bfloat16:
            rotary_emb.register_buffer("_ascend_cos_sin_bf16", cs.to(torch.bfloat16).contiguous(), persistent=False)


def _qwen3_5_decoder_layer_init_with_dense_sp(
    self,
    vllm_config: VllmConfig,
    layer_type: str,
    prefix: str = "",
) -> None:
    _QWEN3_5_LAYER_ORIGINAL_INIT(self, vllm_config, layer_type, prefix=prefix)
    # Hook post-load weight processing on the MLP gate_up_proj (or attention proj)
    # to pre-cache GemmaRMSNorm (1 + w) and BF16 rotary cache before Dynamo/graph capture.
    hook_target = getattr(getattr(self, "mlp", None), "gate_up_proj", None)
    quant_method = getattr(hook_target, "quant_method", None)
    orig_process = getattr(quant_method, "process_weights_after_loading", None)
    if orig_process is not None and not getattr(orig_process, "_ascend_qwen35_cache_wrapped", False):
        layer_ref = self

        @wraps(orig_process)
        def _process_and_cache(*args, **kwargs):
            res = orig_process(*args, **kwargs)
            _prepare_qwen3_5_layer_runtime_caches(layer_ref)
            return res

        _process_and_cache._ascend_qwen35_cache_wrapped = True
        quant_method.process_weights_after_loading = _process_and_cache

    if not enable_dense_sp(vllm_config) or self.use_attn_reduce_scatter_for_moe:
        return
    # Dense FlashComm SP reuses the upstream SP-MoE layer contract: the flag
    # drives Qwen3NextModel's entry chunk / exit all-gather, the MTP head's
    # chunk / gather, and this patch's gather / scatter decoder layout.
    self.use_attn_reduce_scatter_for_moe = True
    # The output projections were built with reduce_results=True (the upstream
    # flag is False for dense checkpoints); under SP the decoder layer's
    # reduce-scatter completes the sum instead.
    if layer_type == "linear_attention":
        self.linear_attn.out_proj.reduce_results = False
    else:
        self.self_attn.o_proj.reduce_results = False
    if not isinstance(self.mlp, Qwen3NextSparseMoeBlock):
        self.mlp.down_proj.reduce_results = False


if Qwen3_5MultiTokenPredictor is not None:

    def qwen3_5_mtp_forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        # Backport upstream Qwen3.5 MTP behavior: the local drafter runs on the
        # last PP stage and should always combine token embeddings with the
        # target hidden states instead of consuming PP intermediate tensors.
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        assert hidden_states.shape[-1] == inputs_embeds.shape[-1]
        inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)
        hidden_states = self.pre_fc_norm_hidden(hidden_states)
        hidden_states = torch.cat([inputs_embeds, hidden_states], dim=-1)
        hidden_states = self.fc(hidden_states)
        residual = None

        current_step_idx = spec_step_idx % self.num_mtp_layers
        mtp_layer = self.layers[current_step_idx]
        if mtp_layer.use_attn_reduce_scatter_for_moe:
            # SP chunk before decoder to keep residual shape consistent with
            # reduced hidden_states after Qwen3NextDecoderLayer's reduce_scatter.
            from vllm.model_executor.models.utils import sequence_parallel_chunk

            assert hidden_states.shape[0] == positions.shape[-1]
            hidden_states = sequence_parallel_chunk(hidden_states)
            assert residual is None
        hidden_states, residual = mtp_layer(
            positions=positions,
            hidden_states=hidden_states,
            residual=residual,
        )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    "residual": residual,
                }
            )

        hidden_states, _ = self.norm(hidden_states, residual)
        if mtp_layer.use_attn_reduce_scatter_for_moe:
            hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
            hidden_states = hidden_states[: positions.shape[-1]]
        return hidden_states


@wraps(_GDN_ORIGINAL_INIT)
def _gdn_init_with_packed_weight(self, *args, **kwargs):
    _GDN_ORIGINAL_INIT(self, *args, **kwargs)
    initialize_packed_conv_weight(self)


def _patch_gdn_model_state_classmethods(target):
    # Delegate upstream text model entrypoints to the shared Ascend descriptors.
    if getattr(target, "_gdn_recoverssm_state_patched", False):
        return

    @classmethod
    def get_mamba_state_shape_from_config(cls, config):
        return gdn_mamba_state_shape_from_config(config)

    @classmethod
    def get_mamba_state_dtype_from_config(cls, config):
        return gdn_mamba_state_dtype_from_config(config)

    target.get_mamba_state_shape_from_config = get_mamba_state_shape_from_config
    target.get_mamba_state_dtype_from_config = get_mamba_state_dtype_from_config
    target._gdn_recoverssm_state_patched = True


_ADAPTIVE_PREFILL_SP_MIN_TOKENS = 4096
_ADAPTIVE_PREFILL_SP_TP_SIZES = (2, 4, 8)


def _has_prefill_forward_context() -> bool:
    if not is_forward_context_available():
        return False
    attn_meta = get_forward_context().attn_metadata
    if attn_meta is None:
        return False
    metas = attn_meta.values() if isinstance(attn_meta, dict) else (attn_meta,)
    saw_meta = False
    for meta in metas:
        if meta is None:
            continue
        if hasattr(meta, "num_prefills"):
            saw_meta = True
            if meta.num_prefills <= 0:
                return False
    return saw_meta


def _model_supports_adaptive_prefill_sp(model) -> bool:
    cached = getattr(model, "_ascend_adaptive_prefill_sp_ok", None)
    if cached is not None:
        return cached
    ok = True
    if (
        getattr(getattr(model, "config", None), "model_type", None) not in DENSE_SP_MODEL_TYPES
        or getattr(model, "use_sequence_parallel", False)
        or not get_current_hardware_profile().supports(HardwareCapability.QFA_INT8_PAGED_ATTENTION)
        or not callable(getattr(torch_npu, "npu_mm_reduce_scatter_base", None))
        or get_pp_group().world_size != 1
        or get_pcp_group().world_size != 1
        or get_tp_group().world_size not in _ADAPTIVE_PREFILL_SP_TP_SIZES
    ):
        ok = False
    else:
        for layer in islice(model.layers, model.start_layer, model.end_layer):
            if (
                not isinstance(layer, Qwen3_5DecoderLayer)
                or getattr(layer, "layer_scale", False)
                or isinstance(layer.mlp, Qwen3NextSparseMoeBlock)
            ):
                ok = False
                break
            attn_out_proj = (
                layer.linear_attn.out_proj if layer.layer_type == "linear_attention" else layer.self_attn.o_proj
            )
            for proj in (attn_out_proj, layer.mlp.down_proj):
                if (
                    getattr(proj, "custom_op", None) is not None
                    or getattr(proj, "bias", None) is not None
                    or not getattr(proj, "reduce_results", False)
                    or not getattr(proj, "input_is_parallel", False)
                    or not hasattr(proj, "weight_scale_fp32")
                    or getattr(getattr(proj, "weight", None), "dtype", None) != torch.int8
                ):
                    ok = False
                    break
            if not ok:
                break
    model._ascend_adaptive_prefill_sp_ok = ok
    return ok


def _all_gather_int8_activation(
    q_local: torch.Tensor,
    s_local: torch.Tensor,
    padded_tokens: int,
    full_num_tokens: int,
    device_group,
) -> QuantizedActivation:
    q_full = torch.empty((padded_tokens, q_local.shape[1]), dtype=torch.int8, device=q_local.device)
    s_full = torch.empty((padded_tokens,), dtype=torch.float32, device=s_local.device)
    dist.all_gather_into_tensor(q_full, q_local.contiguous(), group=device_group)
    dist.all_gather_into_tensor(s_full, s_local.contiguous(), group=device_group)
    if padded_tokens != full_num_tokens:
        q_full = q_full[:full_num_tokens]
        s_full = s_full[:full_num_tokens]
    return QuantizedActivation(
        data=q_full,
        scale=s_full,
        orig_dtype=torch.bfloat16,
        orig_shape=(full_num_tokens, q_local.shape[1]),
        quant_key=kInt8DynamicTokenSym,
    )


def _run_qwen3_5_model_maybe_adaptive_sp(
    model,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    intermediate_tensors: IntermediateTensors | None = None,
    inputs_embeds: torch.Tensor | None = None,
):
    if (
        intermediate_tensors is not None
        or getattr(model, "aux_hidden_state_layers", ())
        or envs.VLLM_BATCH_INVARIANT
        or torch.compiler.is_compiling()
        or not _model_supports_adaptive_prefill_sp(model)
    ):
        return model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    tp_group = get_tp_group()
    tp_size = tp_group.world_size
    full_num_tokens = positions.shape[-1]
    if (
        full_num_tokens < _ADAPTIVE_PREFILL_SP_MIN_TOKENS
        or full_num_tokens > 16384
        or torch.npu.is_current_stream_capturing()
        or not _has_prefill_forward_context()
    ):
        return model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    hidden_states = inputs_embeds if inputs_embeds is not None else model.embed_input_ids(input_ids)
    if (
        hidden_states.ndim != 2
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.shape[0] != full_num_tokens
    ):
        return model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=hidden_states,
        )

    # Always use QBM + reduce_scatter_tensor (use_fused_mmrs=False):
    # npu_mm_reduce_scatter_base triggers 10-20s per-shape CANN JIT/workspace
    # stalls on dynamic mixed-step token counts (e.g. T=32389/32592 on TP=2),
    # whereas QBM + reduce_scatter_tensor is 0-diff bit-exact with zero stalls.
    use_fused_mmrs = False
    logger.info_once(
        "Adaptive large-prefill SP + INT8 AllGather active (tp=%d, T=%d, fused_mmrs=%s)",
        tp_size,
        full_num_tokens,
        use_fused_mmrs,
    )
    tp_rank = tp_group.rank_in_group
    device_group = tp_group.device_group
    hcom = getattr(model, "_ascend_tp_hcom", None)
    if hcom is None:
        hcom = device_group._get_backend(torch.device("npu")).get_hccl_comm_name(tp_rank)
        model._ascend_tp_hcom = hcom

    sp_pad = (-full_num_tokens) % tp_size
    padded_tokens = full_num_tokens + sp_pad
    if sp_pad > 0:
        hidden_states = torch.nn.functional.pad(hidden_states, (0, 0, 0, sp_pad))
    chunk = padded_tokens // tp_size
    hidden_states = hidden_states[tp_rank * chunk : (tp_rank + 1) * chunk].contiguous()
    residual: torch.Tensor | None = None

    for layer in islice(model.layers, model.start_layer, model.end_layer):
        is_gdn = layer.layer_type == "linear_attention"
        if residual is None:
            residual = hidden_states
            h_local = layer.input_layernorm(hidden_states)
            q_local, s_local = torch_npu.npu_dynamic_quant(h_local, dst_type=torch.int8)
        elif is_gdn:
            if _can_use_gdn_add_rms_norm_dynamic_quant(layer, hidden_states, residual):
                q_local, s_local, residual = _run_gdn_add_rms_norm_dynamic_quant(
                    layer.input_layernorm, hidden_states, residual
                )
            else:
                h_local, residual = layer.input_layernorm(hidden_states, residual)
                q_local, s_local = torch_npu.npu_dynamic_quant(h_local, dst_type=torch.int8)
        else:
            norm_out, residual = maybe_fused_add_norm_quant(
                hidden_states, residual, layer.input_layernorm, layer.self_attn.qkv_proj
            )
            if isinstance(norm_out, QuantizedActivation):
                q_local, s_local = norm_out.data, norm_out.scale
            else:
                q_local, s_local = torch_npu.npu_dynamic_quant(norm_out, dst_type=torch.int8)

        qa_full = _all_gather_int8_activation(q_local, s_local, padded_tokens, full_num_tokens, device_group)
        del q_local, s_local

        prev_ctx = set_adaptive_prefill_mmrs_ctx((hcom, tp_size, device_group, use_fused_mmrs, sp_pad))
        try:
            if is_gdn:
                hidden_states = layer.linear_attn(hidden_states=qa_full)
            else:
                hidden_states = layer.self_attn(hidden_states=qa_full, positions=positions)
        finally:
            set_adaptive_prefill_mmrs_ctx(prev_ctx)
        del qa_full

        norm_out, residual = maybe_fused_add_norm_quant(
            hidden_states, residual, layer.post_attention_layernorm, layer.mlp.gate_up_proj
        )
        if isinstance(norm_out, QuantizedActivation):
            q_local, s_local = norm_out.data, norm_out.scale
        else:
            q_local, s_local = torch_npu.npu_dynamic_quant(norm_out, dst_type=torch.int8)
        del norm_out

        qa_full = _all_gather_int8_activation(q_local, s_local, padded_tokens, full_num_tokens, device_group)
        del q_local, s_local
        gate_up, _ = layer.mlp.gate_up_proj(qa_full)
        del qa_full
        if _can_use_swiglu_dynamic_quant(layer.mlp.down_proj, gate_up):
            q_act, s_act = torch.ops._C_ascend.swiglu_bf16_dynamic_quant(gate_up)
            orig_shape = (gate_up.shape[0], gate_up.shape[1] // 2)
            del gate_up
            act: torch.Tensor | QuantizedActivation = QuantizedActivation(
                data=q_act,
                scale=s_act,
                orig_dtype=torch.bfloat16,
                orig_shape=orig_shape,
                quant_key=kInt8DynamicTokenSym,
            )
        else:
            act = layer.mlp.act_fn(gate_up)
            del gate_up
        hidden_states = row_linear_w8a8_sp_rs(
            layer.mlp.down_proj,
            act,
            hcom,
            tp_size,
            device_group,
            use_fused_mmrs=use_fused_mmrs,
            sp_pad=sp_pad,
        )
        del act

    hidden_states, _ = model.norm(hidden_states, residual)
    out_full = torch.empty(
        (padded_tokens, hidden_states.shape[1]),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    dist.all_gather_into_tensor(out_full, hidden_states.contiguous(), group=device_group)
    return out_full[:full_num_tokens] if sp_pad > 0 else out_full


def _qwen3_5_causal_lm_forward_adaptive_sp(
    self,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    intermediate_tensors: IntermediateTensors | None = None,
    inputs_embeds: torch.Tensor | None = None,
    **kwargs: object,
):
    return _run_qwen3_5_model_maybe_adaptive_sp(
        self.model, input_ids, positions, intermediate_tensors, inputs_embeds
    )


def _qwen3_5_cond_gen_forward_adaptive_sp(
    self,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    intermediate_tensors: IntermediateTensors | None = None,
    inputs_embeds: torch.Tensor | None = None,
    **kwargs: object,
) -> torch.Tensor | IntermediateTensors:
    if intermediate_tensors is not None:
        inputs_embeds = None
    return _run_qwen3_5_model_maybe_adaptive_sp(
        self.language_model.model, input_ids, positions, intermediate_tensors, inputs_embeds
    )


# Apply this module's patches only where the standard worker patches load:
# patch/worker/__init__.py imports this module exclusively under
# STANDARD_WORKER_PATCHES, and utils.enable_sp reaches enable_dense_sp
# through a lazy import, so the guard keeps that import side-effect-free on
# devices that exclude this patch (310P wires its GDN stack through
# patch_idex_310 instead).
if get_current_hardware_profile().supports(HardwareCapability.STANDARD_WORKER_PATCHES):
    if Qwen3_5MultiTokenPredictor is not None:
        Qwen3_5MultiTokenPredictor.forward = qwen3_5_mtp_forward

    Qwen3NextAttention.forward = AscendQwen3NextAttention.forward
    # Sequence-parallel decoder layout (upstream SP-MoE contract plus the dense
    # Qwen3.5-family FlashComm SP extension) and the dense-SP layer wiring.
    Qwen3_5DecoderLayer.__init__ = _qwen3_5_decoder_layer_init_with_dense_sp
    Qwen3_5DecoderLayer.forward = AscendQwen3_5DecoderLayer.forward
    Qwen3_5ForCausalLMBase.forward = _qwen3_5_causal_lm_forward_adaptive_sp
    Qwen3_5ForConditionalGeneration.forward = _qwen3_5_cond_gen_forward_adaptive_sp

    for _model_cls in (Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM, Qwen3NextForCausalLM):
        _patch_gdn_model_state_classmethods(_model_cls)

    _GDN_PATCH_TARGET._split_ba_for_tp = AscendGatedDeltaNetAttention._split_ba_for_tp
    _GDN_PATCH_TARGET.get_state_shape = AscendGatedDeltaNetAttention.get_state_shape
    _GDN_PATCH_TARGET.get_state_dtype = AscendGatedDeltaNetAttention.get_state_dtype
    _GDN_PATCH_TARGET.get_attn_backend = AscendGatedDeltaNetAttention.get_attn_backend
    # STANDARD_WORKER_PATCHES hardware never carries the 310P-only
    # GDN_COMPATIBILITY capability, so the former 310P branch of the GDN
    # wiring was dead under this guard and is gone; 310P GDN is wired by
    # patch_idex_310.py.
    _GDN_PATCH_TARGET._pack_conv_weights = AscendGatedDeltaNetAttention._pack_conv_weights

    _gdn_replayssm_unsupported_reason = _GDN_PATCH_TARGET._replayssm_unsupported_reason

    def _ascend_gdn_replayssm_unsupported_reason(vllm_config: VllmConfig, beta_scale: float = 1.0) -> str | None:
        # The native ReplaySSM path only supports standard decode. Ascend
        # uses a separate RecoverSSM kernel for validated speculative config.
        if beta_scale == 1.0 and _uses_gdn_recoverssm(vllm_config):
            return None
        return _gdn_replayssm_unsupported_reason(vllm_config, beta_scale)

    _GDN_PATCH_TARGET._replayssm_unsupported_reason = staticmethod(_ascend_gdn_replayssm_unsupported_reason)

    @wraps(_GDN_ORIGINAL_INIT)
    def _gdn_init_with_packed_weight(self, *args, **kwargs):
        _GDN_ORIGINAL_INIT(self, *args, **kwargs)
        self.use_gdn_recoverssm = _uses_gdn_recoverssm(self.vllm_config)
        if self.use_gdn_recoverssm:
            self.use_replayssm = False
        initialize_packed_conv_weight(self)
        initialize_gdn_checkpoints(self)

    _GDN_PATCH_TARGET.__init__ = _gdn_init_with_packed_weight
    _GDN_PATCH_TARGET.forward = AscendGatedDeltaNetAttention.forward
    _GDN_PATCH_TARGET._forward_core = AscendGatedDeltaNetAttention._forward_core
    _GDN_PATCH_TARGET._warmup_prefill_kernels = AscendGatedDeltaNetAttention._warmup_prefill_kernels
