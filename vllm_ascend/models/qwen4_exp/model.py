# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ascend wrappers for the upstream Qwen4Exp model implementation."""

from collections.abc import Callable
from itertools import islice
from typing import TYPE_CHECKING
import weakref

import torch
from typing_extensions import Self
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.models.qwen3_vl import Qwen3VLDummyInputsBuilder
from vllm.models.qwen4_exp.amd import hyperconnection as upstream_hc
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_reduce_scatter,
    sp_shard,
)
from vllm_ascend.models.qwen3_5_vl import (
    AscendQwen3_5VLProcessor,
    _AscendProcessorMixin,
    _AscendVLPreprocessMixin,
)
from vllm_ascend.ops.mmrs import SequenceParallelMMReduceScatterOp
from vllm_ascend.ops.triton.qwen4_exp.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)

from . import ple_embedding  # noqa: F401 - register the OOT host embedding before model construction
from .hc_fused import AscendTextGatedResidual, prepare_model_textgr_weights
from .ple import AscendPCPPLELayer, patch_upstream_ple_short_conv
from .ple_embedding import ExternalPLEWeightsMixin, shared_ple_config
from .topk_buffer import share_target_topk_buffers

if TYPE_CHECKING:
    from torch import Tensor

# Keep the upstream model and weight loader authoritative. HyperConnection's
# CUDA glue functions are module globals, so replace them before importing the
# model classes that instantiate GatedResidual.
upstream_hc.grouped_gemma_rmsnorm = grouped_gemma_rmsnorm
upstream_hc.hc_combine = hc_combine
upstream_hc.hc_combine_norm = hc_combine_norm
upstream_hc.hc_gate_mix = hc_gate_mix
upstream_hc.hc_silu = hc_silu
upstream_hc.GatedResidual = AscendTextGatedResidual

# PLE's depthwise F.conv1d otherwise lowers to ACLop Conv2D when torch-npu
# internal formats are enabled. Scope the graph-safe option override to the
# upstream PLE custom op instead of changing it globally for the worker.
patch_upstream_ple_short_conv()

from vllm.models.qwen4_exp.amd import model as upstream_model  # noqa: E402
from vllm.models.qwen4_exp.amd import ple_layer as upstream_ple  # noqa: E402
from vllm.models.qwen4_exp.amd.ple_layer import Qwen4ExpPLELayer  # noqa: E402

from .qsa import AscendQwen4ExpQSAAttention  # noqa: E402

# vLLM owns Qwen4Exp PP, HC and SP control flow. Bind only the device-specific
# collectives and operators used by that upstream implementation.
upstream_model.sp_all_gather = sp_all_gather
upstream_model.sp_reduce_scatter = sp_reduce_scatter
upstream_model.sp_shard = sp_shard
upstream_ple.sp_all_gather = sp_all_gather
upstream_ple.sp_reduce_scatter = sp_reduce_scatter
upstream_ple.sp_shard = sp_shard
upstream_model.Qwen4ExpQSAAttention = AscendQwen4ExpQSAAttention
upstream_model.GatedResidual = AscendTextGatedResidual


def _build_ascend_ple(config, vllm_config: VllmConfig, **kwargs) -> Qwen4ExpPLELayer:
    # Choose the backend before PLE allocates its host table and registers
    # the layer in the static forward context.
    if vllm_config.parallel_config.prefill_context_parallel_size > 1:
        return AscendPCPPLELayer(config, vllm_config=vllm_config, **kwargs)
    return Qwen4ExpPLELayer(config, vllm_config=vllm_config, **kwargs)


# The upstream decoder resolves this module global when it creates each PLE.
upstream_model.Qwen4ExpPLELayer = _build_ascend_ple

_QWEN4_MMRS_MIN_TOKENS = 256
_QWEN4_MMRS_MAX_TOKENS = 32768


def _ascend_qwen4_ple_prefetch_start(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    token: torch.Tensor,
    layer_name: str,
) -> None:
    del token
    ple_layer = get_forward_context().no_compile_layers.get(layer_name)
    if ple_layer is None:
        return
    ple_emb_owner = getattr(ple_layer, "ple_embedding", None)
    ngram_emb = getattr(ple_emb_owner, "ngram_embedding", None)
    start_fn = getattr(ngram_emb, "start_ascend_prefetch", None)
    if start_fn is not None:
        start_fn(input_ids, query_start_loc, ngram_context, ple_emb_owner)


def _ascend_qwen4_ple_prefetch_start_fake(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    token: torch.Tensor,
    layer_name: str,
) -> None:
    del input_ids, query_start_loc, ngram_context, token, layer_name


direct_register_custom_op(
    op_name="ascend_qwen4_ple_prefetch_start",
    op_func=_ascend_qwen4_ple_prefetch_start,
    fake_impl=_ascend_qwen4_ple_prefetch_start_fake,
    mutates_args=["token"],
    dispatch_key="PrivateUse1",
)

# Registry of live AscendQwen4ExpModel instances owning `_mtp_hidden_buffer`.
# Writing via a custom op avoids TorchDynamo/npugraph_ex auto-functionalization
# cloning the entire [max_num_batched_tokens, hc_count*H] (335 MB) buffer 3x
# per decode step (~1.3-1.6 ms/step wasted on TensorMove) under
# enable_auto_functionalized_v2=False, while keeping static device addresses
# for FULL_DECODE_ONLY ACLGraph capture.
_MTP_HIDDEN_OWNERS: dict[int, weakref.ReferenceType] = {}
_MTP_HIDDEN_NEXT_SLOT = 0


def _ascend_qwen4_store_mtp_hidden(
    sample_hidden_states: torch.Tensor,
    multi_hidden: torch.Tensor,
    slot_id: int,
) -> torch.Tensor:
    owner_ref = _MTP_HIDDEN_OWNERS.get(slot_id)
    owner = owner_ref() if owner_ref is not None else None
    buf = getattr(owner, "_mtp_hidden_buffer", None) if owner is not None else None
    if buf is not None:
        buf[: multi_hidden.shape[0]].copy_(multi_hidden)
    return sample_hidden_states


def _ascend_qwen4_store_mtp_hidden_fake(
    sample_hidden_states: torch.Tensor,
    multi_hidden: torch.Tensor,
    slot_id: int,
) -> torch.Tensor:
    del multi_hidden, slot_id
    return sample_hidden_states


direct_register_custom_op(
    op_name="ascend_qwen4_store_mtp_hidden",
    op_func=_ascend_qwen4_store_mtp_hidden,
    fake_impl=_ascend_qwen4_store_mtp_hidden_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


class AscendQwen4ExpDecoderLayer(upstream_model.Qwen4ExpDecoderLayer):
    """Qwen4Exp decoder layer with fused MM+ReduceScatter on GDN out_proj."""

    def __init__(self, vllm_config: VllmConfig, layer_type: str, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, layer_type=layer_type, prefix=prefix)
        self._attn_owns_sp_reduce_scatter = False
        self._ascend_ple_prefetch_layers: tuple[str, ...] = ()
        self.register_buffer("_ascend_ple_prefetch_token", torch.zeros((1,), dtype=torch.int8), persistent=False)
        if self.use_hc_sequence_parallel and hasattr(self, "linear_attn"):
            # Fused AIV MM+ReduceScatter pays off for K_local >= 1024 (e.g.
            # 35B TP<=4, Flash TP<=4); smaller K_local=768 (Flash TP=8) is
            # faster on standalone NZ MatMul + ReduceScatter.
            if self.linear_attn.out_proj.input_size_per_partition >= 1024:
                mmrs_op = SequenceParallelMMReduceScatterOp(
                    self.linear_attn.out_proj,
                    attention_layer_name=self.linear_attn.prefix,
                    min_tokens=_QWEN4_MMRS_MIN_TOKENS,
                    max_tokens=_QWEN4_MMRS_MAX_TOKENS,
                    min_k=1024,
                )
                if mmrs_op.enabled:
                    self.linear_attn.out_proj.custom_op = mmrs_op
                    self.linear_attn.out_proj.skip_weight_nz_conversion = True
                    self._attn_owns_sp_reduce_scatter = True
        elif self.use_hc_sequence_parallel and hasattr(self, "self_attn") and hasattr(self.self_attn, "o_proj"):
            if self.self_attn.o_proj.input_size_per_partition >= 1024:
                mmrs_op = SequenceParallelMMReduceScatterOp(
                    self.self_attn.o_proj,
                    attention_layer_name=getattr(self.self_attn, "layer_name", f"{prefix}.self_attn"),
                    min_tokens=_QWEN4_MMRS_MIN_TOKENS,
                    max_tokens=_QWEN4_MMRS_MAX_TOKENS,
                    min_k=1024,
                )
                if mmrs_op.enabled:
                    self.self_attn.o_proj.custom_op = mmrs_op
                    self.self_attn.o_proj.skip_weight_nz_conversion = True
                    self._attn_owns_sp_reduce_scatter = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor | None,
        prev_injection: torch.Tensor | None,
        positions: torch.Tensor,
        *,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            self._ascend_ple_prefetch_layers
            and input_ids is not None
            and query_start_loc is not None
            and ngram_context is not None
        ):
            for ple_layer_name in self._ascend_ple_prefetch_layers:
                torch.ops.vllm.ascend_qwen4_ple_prefetch_start(
                    input_ids,
                    query_start_loc,
                    ngram_context,
                    self._ascend_ple_prefetch_token,
                    ple_layer_name,
                )
        attn_hc = self.attn_hyper_connection
        if self.ple is not None:
            if prev_block_output is not None and prev_injection is not None:
                hidden_states = attn_hc.combine(hidden_states, prev_block_output, prev_injection)
                prev_block_output = prev_injection = None

            if input_ids is None or query_start_loc is None or ngram_context is None:
                raise RuntimeError("PLE inputs were not prepared")
            hidden_states = self.ple(hidden_states, input_ids, query_start_loc, ngram_context)

        if prev_block_output is not None and prev_injection is not None:
            hidden_states, block_input, injection = attn_hc.combine_and_mix(
                hidden_states, prev_block_output, prev_injection
            )
        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)

        if self.use_hc_sequence_parallel:
            block_input = sp_all_gather(block_input)[: positions.shape[-1]]
        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(hidden_states=block_input)
        elif self.layer_type in upstream_model._QSA_LAYER_TYPES:
            attn_out = self.self_attn(hidden_states=block_input, positions=positions)
        else:
            raise ValueError("Invalid layer_type")

        mlp_hc = self.mlp_hyper_connection
        if self.use_hc_sequence_parallel and not self._attn_owns_sp_reduce_scatter:
            attn_out = sp_reduce_scatter(attn_out)
        hidden_states, block_input, injection = mlp_hc.combine_and_mix(hidden_states, attn_out, injection)
        if self.use_sequence_parallel:
            mlp_out = self.mlp(block_input, already_sequence_parallel=True)
        else:
            if self.use_hc_sequence_parallel:
                block_input = sp_all_gather(block_input)[: positions.shape[-1]]
            mlp_out = self.mlp(block_input)
            if self.use_hc_sequence_parallel:
                assert isinstance(self.mlp, upstream_model.Qwen4ExpSparseMoeBlock)
                reduce_output = self.mlp.experts.moe_config.skip_final_all_reduce
                mlp_out = sp_reduce_scatter(mlp_out) if reduce_output else sp_shard(mlp_out)
        return hidden_states, mlp_out, injection


upstream_model.Qwen4ExpDecoderLayer = AscendQwen4ExpDecoderLayer


class AscendQwen4ExpModel(upstream_model.Qwen4ExpModel):
    """Qwen4Exp backbone with Ascend-safe graph shape annotations."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        parallel = vllm_config.parallel_config
        use_pcp = parallel.prefill_context_parallel_size > 1
        if use_pcp:
            if parallel.decode_context_parallel_size != 1:
                raise NotImplementedError("Qwen4Exp PCP requires DCP=1")

            from vllm_ascend.ops.head_parallel import get_head_parallel_size

            text_config = vllm_config.model_config.hf_text_config
            head_shards = get_head_parallel_size(parallel)
            if text_config.linear_num_key_heads % head_shards or text_config.linear_num_value_heads % head_shards:
                raise ValueError("Qwen4Exp GDN key and value heads must be divisible by TP * PCP")
        # PCP has separate cache and graph paths. Keep its scratch buffers private.
        self._share_qsa_topk_buffers = not use_pcp and not parallel.use_ubatching
        with share_target_topk_buffers(self._share_qsa_topk_buffers):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        global _MTP_HIDDEN_NEXT_SLOT
        self._mtp_hidden_slot_id: int = -1
        if getattr(self, "_mtp_hidden_buffer", None) is not None:
            self._mtp_hidden_slot_id = _MTP_HIDDEN_NEXT_SLOT
            _MTP_HIDDEN_NEXT_SLOT += 1
            _MTP_HIDDEN_OWNERS[self._mtp_hidden_slot_id] = weakref.ref(self)
        if use_pcp:
            from vllm_ascend.attention.gdn import shard_gdn_heads_over_pcp

            for layer in self.layers[self.start_layer : self.end_layer]:
                if hasattr(layer, "linear_attn"):
                    shard_gdn_heads_over_pcp(layer.linear_attn, parallel)
        # Wire asynchronous CPU PLE prefetch at start_layer for downstream PLE layers
        # (e.g. ple_layer_ids=[2]) so host UVA lookup overlaps Layers 0 & 1.
        if self.start_layer < self.end_layer:
            prefetch_layers: list[str] = []
            for layer in self.layers[self.start_layer + 1 : self.end_layer]:
                ple = getattr(layer, "ple", None)
                emb = getattr(getattr(ple, "ple_embedding", None), "ngram_embedding", None)
                if isinstance(emb, ple_embedding.AscendPLEHostEmbedding) and emb.can_async_prefetch():
                    prefetch_layers.append(ple.prefix)
            if prefetch_layers:
                first_layer = self.layers[self.start_layer]
                if hasattr(first_layer, "_ascend_ple_prefetch_layers"):
                    first_layer._ascend_ple_prefetch_layers = tuple(prefetch_layers)
        # With max_num_seqs=1 the PLE query-start buffer has a static length of
        # two. Marking that length dynamic makes TorchDynamo reject the static
        # specialization used by PLE during FULL_DECODE_ONLY graph capture.
        dynamic_arg_dims = getattr(self, "_dynamic_arg_dims", None)
        if dynamic_arg_dims is not None:
            self._dynamic_arg_dims = {
                name: dims for name, dims in dynamic_arg_dims.items() if name != "query_start_loc"
            }

    def process_weights_after_loading(self) -> None:
        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if parent_hook is not None:
            parent_hook()
        prepare_model_textgr_weights(self)

    def _apply(self, fn: "Callable[[Tensor], Tensor]", recurse: bool = True) -> Self:
        if not recurse or not self._share_qsa_topk_buffers:
            return super()._apply(fn, recurse=recurse)

        # Module._apply normally converts each registered buffer independently.
        # Reuse conversions of the exact Top-K tensors within this backbone.
        topk_buffers = {}
        for module in self.modules():
            if isinstance(module, AscendQwen4ExpQSAAttention):
                buffer = module.topk_indices_buffer
                # Keep input tensors alive so their IDs cannot be reused during conversion.
                topk_buffers[id(buffer)] = buffer
        if not topk_buffers:
            return super()._apply(fn, recurse=recurse)

        converted: dict[int, Tensor] = {}

        def convert(tensor: "Tensor") -> "Tensor":
            key = id(tensor)
            if key not in topk_buffers:
                return fn(tensor)
            if key not in converted:
                converted[key] = fn(tensor)
            return converted[key]

        return super()._apply(convert, recurse=recurse)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        """Adapt the upstream PP boundary and avoid full-buffer functionalization
        copies on `_mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)`."""
        pp_group = get_pp_group()
        if not pp_group.is_first_rank and self.use_hc_sequence_parallel and intermediate_tensors is not None:
            hidden_states = intermediate_tensors["hidden_states"]
            intermediate_tensors = IntermediateTensors(
                {**intermediate_tensors.tensors, "hidden_states": sp_shard(hidden_states)}
            )

        if self._mtp_hidden_slot_id < 0 or self._mtp_hidden_buffer is None:
            output = super().forward(
                input_ids,
                positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                deepstack_input_embeds=deepstack_input_embeds,
            )
        else:
            if pp_group.is_first_rank:
                if inputs_embeds is not None:
                    hidden_states = inputs_embeds
                else:
                    if input_ids is None:
                        raise ValueError("input_ids or inputs_embeds is required")
                    hidden_states = self.embed_input_ids(input_ids)
                if self.use_hc_sequence_parallel:
                    hidden_states = sp_shard(hidden_states)
                hidden_states = hidden_states.repeat(1, self.config.hc_count)
            else:
                if intermediate_tensors is None:
                    raise ValueError("pipeline stage requires intermediate tensors")
                hidden_states = intermediate_tensors["hidden_states"]

            full_num_tokens = positions.shape[-1]
            block_output = None
            injection = None
            last_layer = None
            for layer_idx, layer in islice(enumerate(self.layers), self.start_layer, self.end_layer):
                last_layer = layer
                hidden_states, block_output, injection = layer(
                    hidden_states=hidden_states,
                    prev_block_output=block_output,
                    prev_injection=injection,
                    positions=positions,
                    input_ids=input_ids,
                    query_start_loc=query_start_loc,
                    ngram_context=ngram_context,
                )
                if deepstack_input_embeds is not None and layer_idx < len(deepstack_input_embeds):
                    deepstack_embed = deepstack_input_embeds[f"deepstack_input_embeds_{layer_idx}"]
                    if self.use_hc_sequence_parallel:
                        deepstack_embed = sp_shard(deepstack_embed)
                    deepstack_embed = (
                        deepstack_embed.unsqueeze(-2)
                        .expand(*deepstack_embed.shape[:-1], self.config.hc_count, self.config.hidden_size)
                        .flatten(-2)
                    )
                    hidden_states = layer.mlp_hyper_connection.combine(hidden_states, block_output, injection)
                    block_output = None
                    injection = None
                    hidden_states = hidden_states + deepstack_embed

            if not pp_group.is_last_rank:
                if last_layer is not None and block_output is not None:
                    hidden_states = last_layer.mlp_hyper_connection.combine(hidden_states, block_output, injection)
                output = IntermediateTensors({"hidden_states": hidden_states})
            else:
                final_mixer = self.hyper_connection_mixer
                assert final_mixer is not None
                multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
                    hidden_states, block_output, injection
                )
                if self.use_hc_sequence_parallel:
                    hidden_size = self.config.hidden_size
                    packed_hidden_states = torch.cat([sample_hidden_states, multi_hidden], dim=-1)
                    packed_hidden_states = sp_all_gather(packed_hidden_states)[:full_num_tokens]
                    sample_hidden_states, multi_hidden = packed_hidden_states.split(
                        [hidden_size, self.config.hc_count * hidden_size], dim=-1
                    )
                    sample_hidden_states = sample_hidden_states.contiguous()
                output = torch.ops.vllm.ascend_qwen4_store_mtp_hidden(
                    sample_hidden_states, multi_hidden, self._mtp_hidden_slot_id
                )

        if not pp_group.is_last_rank and self.use_hc_sequence_parallel:
            assert isinstance(output, IntermediateTensors)
            hidden_states = sp_all_gather(output["hidden_states"])
            output = IntermediateTensors({**output.tensors, "hidden_states": hidden_states[: positions.shape[-1]]})
        return output


# Qwen4ExpForCausalLM resolves this module global when it creates the backbone.
upstream_model.Qwen4ExpModel = AscendQwen4ExpModel


class AscendQwen4ExpForCausalLM(ExternalPLEWeightsMixin, upstream_model.Qwen4ExpForCausalLM):
    """Qwen3.8-Flash-Next text model using Ascend platform operators."""

    pp_intermediate_tensors_are_full_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        shared_ple_config(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def process_weights_after_loading(self) -> None:
        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if parent_hook is not None:
            parent_hook()
        prepare_model_textgr_weights(self)

    @classmethod
    def get_gdn_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        upstream_shape = super().get_gdn_mamba_state_shape_from_config
        if vllm_config.parallel_config.prefill_context_parallel_size == 1:
            return upstream_shape(vllm_config)
        from vllm_ascend.ops.head_parallel import get_head_sharded_state_shape

        return get_head_sharded_state_shape(vllm_config, upstream_shape)

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config: VllmConfig):
        # vLLM uses these specs to align attention pages. PLE has a private
        # dense bank; only GDN's complete conv+SSM state shares QSA pages.
        return tuple(spec for spec in super().get_mamba_specs_from_config(vllm_config) if len(spec.shapes) == 2)

    @staticmethod
    def get_model_state_cls():
        from .model_state import AscendQwen4ExpModelState

        return AscendQwen4ExpModelState


class AscendQwen4ExpProcessingInfo(_AscendProcessorMixin, upstream_model.Qwen4ExpProcessingInfo):
    """Preserve Qwen4Exp config handling while emitting raw image payloads."""

    pass


@MULTIMODAL_REGISTRY.register_processor(
    AscendQwen3_5VLProcessor,
    info=AscendQwen4ExpProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class AscendQwen4ExpForConditionalGeneration(
    ExternalPLEWeightsMixin, _AscendVLPreprocessMixin, upstream_model.Qwen4ExpForConditionalGeneration
):
    """Qwen3.8-Flash-Next multimodal model using Ascend operators."""

    pp_intermediate_tensors_are_full_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        shared_ple_config(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def process_weights_after_loading(self) -> None:
        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if parent_hook is not None:
            parent_hook()
        prepare_model_textgr_weights(self)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        return AscendQwen4ExpForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config: VllmConfig):
        return AscendQwen4ExpForCausalLM.get_mamba_specs_from_config(vllm_config)

    @staticmethod
    def get_model_state_cls():
        from .model_state import AscendQwen4ExpModelState

        return AscendQwen4ExpModelState


__all__ = [
    "AscendQwen4ExpForCausalLM",
    "AscendQwen4ExpForConditionalGeneration",
    "AscendQwen4ExpModel",
]
