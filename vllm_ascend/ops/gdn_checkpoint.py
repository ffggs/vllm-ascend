# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""GDN checkpoint export from FP32 chunk-start recurrent states."""

from functools import wraps
from types import SimpleNamespace

import torch
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule_checkpoint
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import _skips_eagle_block_drop
from vllm_ascend.utils import get_mamba_cache_mode, vllm_version_is

GDN_CHECKPOINT_ALIGNMENT = 64
_PATCHED_CHECKPOINT_BUILDER = False


def _ensure_checkpoint_builder_eagle_alignment() -> None:
    """Align MambaPrefillCheckpointBuilder.drop_eagle_block with Ascend's EAGLE drop suppression."""
    global _PATCHED_CHECKPOINT_BUILDER
    if _PATCHED_CHECKPOINT_BUILDER:
        return
    _PATCHED_CHECKPOINT_BUILDER = True
    try:
        from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointBuilder
    except ImportError:
        return
    orig_init = MambaPrefillCheckpointBuilder.__init__

    @wraps(orig_init)
    def _ascend_init(self, vllm_config, kv_cache_spec):
        orig_init(self, vllm_config, kv_cache_spec)
        if _skips_eagle_block_drop(getattr(vllm_config, "kv_transfer_config", None)):
            self.drop_eagle_block = False

    MambaPrefillCheckpointBuilder.__init__ = _ascend_init


def _supports_checkpoint_boundary_policy(config) -> bool:
    # Pure PD prefill producers and standalone instances suppress EAGLE
    # last-block drop in both MambaManager and Scheduler, so internal
    # checkpoints stay 100% aligned with the prefix-cache coordinator.
    kv_cfg = getattr(config, "kv_transfer_config", None)
    if kv_cfg is not None and not _skips_eagle_block_drop(kv_cfg):
        return False
    if not vllm_version_is("0.34.0"):
        return True
    if _skips_eagle_block_drop(kv_cfg):
        return True
    spec = config.speculative_config
    return spec is None or bool(getattr(config, "num_hash_lookahead_tokens", 0)) or not spec.use_eagle_block_drop()


def initialize_gdn_checkpoints(layer) -> None:
    if not get_ascend_config().gdn_internal_prefill_checkpoints:
        return
    # Do not advertise unsupported layers: the upstream all-layer capability
    # check keeps the scheduler's split fallback when any layer cannot export.
    config = layer.vllm_config
    if (
        get_mamba_cache_mode(config.cache_config) != "align"
        or config.parallel_config.prefill_context_parallel_size != 1
        or config.model_config.dtype != torch.bfloat16
        or config.parallel_config.use_ubatching
        or layer.head_k_dim != 128
        or layer.head_v_dim != 128
    ):
        return
    if not _supports_checkpoint_boundary_policy(config):
        logger.warning_once(
            "GDN internal prefill checkpoints use existing prefill scheduling with "
            "KV transfer or legacy EAGLE block dropping without lookahead hashes."
        )
        return
    from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter
    from vllm.v1.kv_cache_interface import MambaSpec

    if "num_prefill_checkpoint_blocks" not in MambaSpec.__dataclass_fields__:
        raise ValueError("GDN internal checkpoints require vLLM with PR #60050")
    _ensure_checkpoint_builder_eagle_alignment()
    layer._ascend_internal_checkpoint_enabled = True
    layer.register_buffer("_ascend_checkpoint_workspace", None, persistent=False)
    layer._checkpoint_alignment = GDN_CHECKPOINT_ALIGNMENT
    layer._max_num_batched_tokens = config.scheduler_config.max_num_batched_tokens
    layer._checkpoint_exporter = MambaPrefillCheckpointExporter(state_len=layer.conv_kernel_size - 1)


def ensure_gdn_checkpoint_workspace(layer, tensor):
    if getattr(layer, "_exports_checkpoints", False) and layer._ascend_checkpoint_workspace is None:
        # Allocate during the profiling forward, including when its metadata is
        # None, so KV-cache sizing accounts for the persistent FP32 snapshots.
        shape = (
            layer.vllm_config.scheduler_config.max_num_seqs,
            layer.num_v_heads // layer.tp_size,
            layer.head_v_dim,
            layer.head_k_dim,
        )
        # With ubatching excluded, layer export is ordered before the next
        # layer's recurrence on the worker stream. Share scratch, not KV state.
        context = getattr(layer.vllm_config.compilation_config, "static_forward_context", None) or {}
        for candidate in context.values():
            workspace = getattr(candidate, "_ascend_checkpoint_workspace", None)
            if (
                workspace is not None
                and getattr(candidate, "vllm_config", None) is layer.vllm_config
                and tuple(workspace.shape) == shape
                and workspace.dtype == torch.float32
                and workspace.device == tensor.device
            ):
                layer._ascend_checkpoint_workspace = workspace
                return
        layer._ascend_checkpoint_workspace = tensor.new_empty(shape, dtype=torch.float32)


def _build_fla_seg_meta(lengths: list[int]) -> SimpleNamespace:
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    chunk_indices = tuple(
        val
        for seq_idx, length in enumerate(lengths)
        for chunk_idx in range((length + 63) // 64)
        for val in (seq_idx, chunk_idx)
    )
    return SimpleNamespace(
        cu_seqlens_host=tuple(cu),
        chunk_indices_chunk64_host=chunk_indices,
        keep_meta=None,
    )


def _run_fla_gdn_checkpoint_prefill(
    layer,
    metadata,
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    states,
    fused_fwd,
):
    """Run internal-checkpoint GDN prefill using AscendC fla_gdn_prefill."""
    scale = k.shape[-1] ** -0.5
    checkpoint = metadata.checkpoint
    offsets = None if checkpoint is None else checkpoint.offsets
    if checkpoint is None or not offsets or not any(offsets):
        return DeviceOperator.fla_gdn_prefill(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            scale=scale,
            prebuilt_meta=metadata.non_spec_prefill_metadata.chunk,
            fused_fwd=fused_fwd,
        )

    cu_host = metadata.non_spec_prefill_metadata.chunk.cu_seqlens_host
    num_seqs = len(cu_host) - 1
    assert len(offsets) == num_seqs

    # Fast zero-copy path for the dominant single-prefill case (e.g. 8k / 16k / 128k90).
    if num_seqs == 1:
        qlen = cu_host[1] - cu_host[0]
        off = offsets[0]
        out1, ckpt_state = DeviceOperator.fla_gdn_prefill(
            q=q[:, :off],
            k=k[:, :off],
            v=v[:, :off],
            g=g[:, :off],
            beta=beta[:, :off],
            initial_state=initial_state,
            scale=scale,
            prebuilt_meta=_build_fla_seg_meta([off]),
            fused_fwd=fused_fwd,
        )
        states[0].copy_(ckpt_state[0].to(layer.kv_cache[1].dtype).to(states.dtype))
        out2, final_state = DeviceOperator.fla_gdn_prefill(
            q=q[:, off:qlen],
            k=k[:, off:qlen],
            v=v[:, off:qlen],
            g=g[:, off:qlen],
            beta=beta[:, off:qlen],
            initial_state=ckpt_state,
            scale=scale,
            prebuilt_meta=_build_fla_seg_meta([qlen - off]),
            fused_fwd=fused_fwd,
        )
        return torch.cat((out1, out2), dim=1), final_state

    # Multi-sequence batched path: 1 AscendC pass for prefix segments + 1 for suffix segments.
    p1_slices: list[tuple[int, int]] = []
    p1_lens: list[int] = []
    p2_seq_ids: list[int] = []
    p2_slices: list[tuple[int, int]] = []
    p2_lens: list[int] = []
    for i in range(num_seqs):
        s, e = cu_host[i], cu_host[i + 1]
        off = offsets[i]
        if off > 0:
            p1_slices.append((s, s + off))
            p1_lens.append(off)
            p2_seq_ids.append(i)
            p2_slices.append((s + off, e))
            p2_lens.append(e - (s + off))
        else:
            p1_slices.append((s, e))
            p1_lens.append(e - s)

    q1 = torch.cat([q[:, a:b] for a, b in p1_slices], dim=1)
    k1 = torch.cat([k[:, a:b] for a, b in p1_slices], dim=1)
    v1 = torch.cat([v[:, a:b] for a, b in p1_slices], dim=1)
    g1 = torch.cat([g[:, a:b] for a, b in p1_slices], dim=1)
    b1 = torch.cat([beta[:, a:b] for a, b in p1_slices], dim=1)
    out1_all, st1_all = DeviceOperator.fla_gdn_prefill(
        q=q1,
        k=k1,
        v=v1,
        g=g1,
        beta=b1,
        initial_state=initial_state,
        scale=scale,
        prebuilt_meta=_build_fla_seg_meta(p1_lens),
        fused_fwd=fused_fwd,
    )
    # Record checkpoint states for rows with off > 0.
    states.copy_(st1_all.to(layer.kv_cache[1].dtype).to(states.dtype))

    q2 = torch.cat([q[:, a:b] for a, b in p2_slices], dim=1)
    k2 = torch.cat([k[:, a:b] for a, b in p2_slices], dim=1)
    v2 = torch.cat([v[:, a:b] for a, b in p2_slices], dim=1)
    g2 = torch.cat([g[:, a:b] for a, b in p2_slices], dim=1)
    b2 = torch.cat([beta[:, a:b] for a, b in p2_slices], dim=1)
    p2_init = st1_all[p2_seq_ids]
    out2_all, st2_all = DeviceOperator.fla_gdn_prefill(
        q=q2,
        k=k2,
        v=v2,
        g=g2,
        beta=b2,
        initial_state=p2_init,
        scale=scale,
        prebuilt_meta=_build_fla_seg_meta(p2_lens),
        fused_fwd=fused_fwd,
    )

    output = torch.empty((1, cu_host[-1], v.shape[2], v.shape[3]), dtype=out1_all.dtype, device=v.device)
    final_state = st1_all.clone()
    p1_pos = 0
    p2_pos = 0
    p2_idx = 0
    for i in range(num_seqs):
        s, e = cu_host[i], cu_host[i + 1]
        l1 = p1_lens[i]
        output[:, s : s + l1].copy_(out1_all[:, p1_pos : p1_pos + l1])
        p1_pos += l1
        if offsets[i] > 0:
            l2 = p2_lens[p2_idx]
            output[:, s + l1 : e].copy_(out2_all[:, p2_pos : p2_pos + l2])
            final_state[i].copy_(st2_all[p2_idx])
            p2_pos += l2
            p2_idx += 1
    return output, final_state


def run_gdn_checkpoint_prefill(layer, metadata, raw_qkv, q, k, v, g, beta, initial_state):
    checkpoint = metadata.checkpoint
    cu_seqlens = metadata.prefill_query_start_loc
    states = None if checkpoint is None else layer._ascend_checkpoint_workspace[: initial_state.shape[0]]

    fused_fwd = None
    if q.dtype == torch.bfloat16 and get_current_hardware_profile().supports(HardwareCapability.FLA_GDN_PREFILL):
        from vllm_ascend.attention.gdn import _get_fla_gdn_prefill_op

        fused_fwd = _get_fla_gdn_prefill_op()

    if fused_fwd is not None:
        output, final_state = _run_fla_gdn_checkpoint_prefill(
            layer, metadata, q, k, v, g, beta, initial_state, states, fused_fwd
        )
    else:
        output, final_state = chunk_gated_delta_rule_checkpoint(
            q,
            k,
            v,
            g,
            beta,
            initial_state.transpose(-1, -2),
            cu_seqlens,
            metadata.non_spec_prefill_metadata.chunk,
            states,
            None if checkpoint is None else checkpoint.checkpoint_offsets,
            checkpoint_state_dtype=layer.kv_cache[1].dtype,
        )
        final_state = final_state.transpose(-1, -2).contiguous()

    if checkpoint is not None:
        # Ascend's conv state is [page, history, channel]; the shared exporter
        # accepts [page, channel, history]. Preserve its padded page strides.
        layer._checkpoint_exporter.export(
            checkpoint,
            raw_qkv=raw_qkv,
            conv_state=layer.kv_cache[0].transpose(-1, -2),
            recurrent_checkpoint=states,
            recurrent_state=layer.kv_cache[1],
            cu_seqlens=cu_seqlens,
        )
    return output, final_state
