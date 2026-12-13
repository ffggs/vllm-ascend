# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
"""Unified LightningIndexerV2 adapter for Qwen3.8 QSA (BF16 and A5 FP8 E4M3)."""

from __future__ import annotations

import os
from typing import Any, Protocol

import torch
import torch.distributed as dist
from vllm.distributed import get_tp_group
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

from vllm_ascend.ops.triton.qwen4_exp.lightning_v2_prepare import prepare_qsa_lightning_v2_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa import pack_qsa_group_indices_npu, quantize_qsa_indexer_rows

from .c8_formats import QSAIndexerFormat

_HEAD_DIM = 128
_QSA_TP_SHARD_LI_ENABLED = os.environ.get("VLLM_ASCEND_QSA_TP_SHARD_LI", "1") != "0"
_QSA_TP_SHARD_LI_MIN_TOKENS = 1024


def quantize_indexer_rows(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One FP32 dequantization scale per token and index head (A5 FP8 E4M3)."""
    if rows.device.type == "npu" and rows.dtype == torch.bfloat16 and rows.ndim == 3 and rows.shape[-1] == _HEAD_DIM:
        return quantize_qsa_indexer_rows(rows)
    values = rows.float()
    scale = values.abs().amax(dim=-1, keepdim=True) / torch.finfo(torch.float8_e4m3fn).max
    scale = torch.where(scale == 0, 1.0, scale)
    return (values / scale).to(torch.float8_e4m3fn), scale


def indexer_cache_views(
    packet: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return E4M3 key and FP32 scale views for planar or page-packed storage."""
    if isinstance(packet, tuple):
        keys, scales = packet
        return keys, scales.squeeze(-1)
    pages, states, heads, width = packet.shape
    if heads != 1 or width != _HEAD_DIM + 4 or packet.dtype != torch.uint8:
        raise ValueError("Invalid FP8 indexer cache packet")
    if packet.storage_offset() % 4 or (pages > 1 and packet.stride(0) % 4):
        raise ValueError("FP8 indexer cache packet must be 4-byte aligned")
    page = packet.view(pages, states * width)
    keys, scales = page.split((states * _HEAD_DIM, states * 4), dim=-1)
    return keys.view(torch.float8_e4m3fn).view(pages, states, 1, _HEAD_DIM), scales.view(torch.float32).view(
        pages, states, 1
    )


class QSAIndexerMetadataProtocol(Protocol):
    """Metadata fields consumed by the Ascend sparse QSA implementation."""

    num_actual_tokens: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    token_to_req: torch.Tensor
    logical_positions: torch.Tensor
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor


def qsa_select_paged_tokens_lightning_v2(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
    *,
    indexer_format: QSAIndexerFormat | None = None,
) -> torch.Tensor:
    """Select QSA groups with BF16 LightningIndexerV2 or FP8 QuantLightningIndexerV2."""
    # CANN checks even singleton-axis strides strictly. Cache views may have
    # an arbitrary stride on the size-one head axis; normalize metadata only,
    # preserving storage, storage offset and the physical stride between pages.
    if isinstance(compressed_key_cache, torch.Tensor):
        compressed_key_cache = canonicalize_singleton_dim_strides(compressed_key_cache)
    rows = query.shape[0]
    requests = attn_metadata.seq_lens.shape[0]
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=query.device)
    out.fill_(-1)
    if not rows:
        return out

    # Register CANN Torch operators lazily in the executing worker.
    import cann_ops_transformer  # noqa: F401

    lengths = attn_metadata.seq_lens[:requests]
    weights, cu_query, compressed_lengths, residual_lengths = prepare_qsa_lightning_v2_inputs(
        query, lengths, attn_metadata.query_start_loc, compress_ratio
    )
    common: dict[str, Any] = dict(
        cu_seqlens_q=cu_query,
        seqused_k=compressed_lengths,
        cmp_residual_k=residual_lengths,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=compress_ratio,
    )
    block_topk = token_topk // compress_ratio
    fp8_quantized = (
        indexer_format is QSAIndexerFormat.FP8_E4M3
        or isinstance(compressed_key_cache, tuple)
        or compressed_key_cache.dtype == torch.uint8
    )
    quant_args: tuple[torch.Tensor, ...] = ()
    quant_kwargs: dict[str, Any] = {}
    ops = torch.ops.cann_ops_transformer
    # Zig-Zag TP-sharded LightningIndexerV2 for single-request prefill:
    # Because index_qk_proj is replicated across all TP ranks, every TP rank
    # otherwise computes identical top-k indices for all rows. Splitting rows
    # into 2*TP balanced Zig-Zag chunks gives ~TPx speedup on long-context
    # prefill (up to 7.3x on TP=8 128k90) with exact top-k equivalence.
    use_tp_zigzag = False
    tp_group = None
    tp_size = 1
    if (
        _QSA_TP_SHARD_LI_ENABLED
        and requests == 1
        and rows >= _QSA_TP_SHARD_LI_MIN_TOKENS
        and rows == attn_metadata.num_actual_tokens
        and getattr(attn_metadata, "pcp_context", None) is None
        and dist.is_initialized()
    ):
        try:
            tp_group = get_tp_group()
            tp_size = tp_group.world_size
        except Exception:
            tp_size = 1
        if tp_size > 1 and rows % (2 * tp_size) == 0 and (rows // (2 * tp_size)) % compress_ratio == 0:
            use_tp_zigzag = True

    if use_tp_zigzag and tp_group is not None:
        tp_rank = tp_group.rank_in_group
        chunk = rows // (2 * tp_size)
        a_idx = tp_rank
        b_idx = 2 * tp_size - 1 - tp_rank
        sa, ea = a_idx * chunk, (a_idx + 1) * chunk
        sb, eb = b_idx * chunk, (b_idx + 1) * chunk

        q_local = torch.cat((query[sa:ea], query[sb:eb]), dim=0).contiguous()
        if fp8_quantized:
            compressed_key_cache, key_scale = indexer_cache_views(compressed_key_cache)
            q_local, q_local_scale = quantize_indexer_rows(q_local)
            quant_args = (q_local_scale.squeeze(-1), key_scale)
            quant_kwargs = {"quant_mode": 1}
            metadata_op = ops.quant_lightning_indexer_metadata
            indexer_op = ops.quant_lightning_indexer
        else:
            metadata_op = ops.lightning_indexer_metadata
            indexer_op = ops.lightning_indexer

        w_local = weights[: 2 * chunk]
        cu_q2 = torch.tensor([0, chunk, 2 * chunk], dtype=cu_query.dtype, device=query.device)
        offsets_end = torch.tensor([ea, eb], dtype=lengths.dtype, device=query.device)
        ends = (lengths[0] - rows + offsets_end).clamp(min=0)
        comp_l2 = torch.div(ends, compress_ratio, rounding_mode="floor")
        res_l2 = ends - comp_l2 * compress_ratio
        bt2 = attn_metadata.block_table[:1].expand(2, -1).contiguous()
        common2: dict[str, Any] = dict(
            cu_seqlens_q=cu_q2,
            seqused_k=comp_l2,
            cmp_residual_k=res_l2,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=compress_ratio,
        )
        cache_key = (fp8_quantized, rows, tp_size, block_topk, q_local.shape[1])
        zz_cache = getattr(attn_metadata, "_qsa_zigzag_li_v2_meta", None)
        if zz_cache is not None and zz_cache[0] == cache_key:
            meta2 = zz_cache[1]
        else:
            meta_kwargs = {"quant_mode": 1} if fp8_quantized else {}
            meta2 = metadata_op(q_local.shape[1], 1, _HEAD_DIM, block_topk, batch_size=2, **meta_kwargs, **common2)
            try:
                attn_metadata._qsa_zigzag_li_v2_meta = (cache_key, meta2)  # type: ignore[attr-defined]
            except Exception:
                pass
        groups_local, _ = indexer_op(
            q_local,
            compressed_key_cache,
            w_local,
            *quant_args,
            block_topk,
            **quant_kwargs,
            block_table=bt2,
            metadata=meta2,
            return_value=0,
            **common2,
        )
        groups_local = groups_local.squeeze(1).view(2, chunk, block_topk).contiguous()
        gathered = torch.empty(
            (tp_size, 2, chunk, block_topk), dtype=groups_local.dtype, device=groups_local.device
        )
        dist.all_gather_into_tensor(gathered, groups_local, group=tp_group.device_group)
        groups_2d = torch.cat((gathered[:, 0], gathered[:, 1].flip(0)), dim=0).reshape(rows, block_topk)
    else:
        if fp8_quantized:
            compressed_key_cache, key_scale = indexer_cache_views(compressed_key_cache)
            query, query_scale = quantize_indexer_rows(query)
            quant_args = (query_scale.squeeze(-1), key_scale)
            quant_kwargs = {"quant_mode": 1}
            metadata_op = ops.quant_lightning_indexer_metadata
            indexer_op = ops.quant_lightning_indexer
        else:
            metadata_op = ops.lightning_indexer_metadata
            indexer_op = ops.lightning_indexer

        field = "qsa_quant_lightning_v2_metadata" if fp8_quantized else "qsa_lightning_v2_metadata"
        metadata = getattr(attn_metadata, field, None)
        if metadata is None or rows != attn_metadata.num_actual_tokens:
            meta_kwargs = {"quant_mode": 1} if fp8_quantized else {}
            metadata = metadata_op(query.shape[1], 1, _HEAD_DIM, block_topk, batch_size=requests, **meta_kwargs, **common)
        groups, _ = indexer_op(
            query,
            compressed_key_cache,
            weights,
            *quant_args,
            block_topk,
            **quant_kwargs,
            block_table=attn_metadata.block_table[:requests],
            metadata=metadata,
            return_value=0,
            **common,
        )
        groups_2d = groups.squeeze(1)
    packed_width = block_topk + compress_ratio - 1
    pack_qsa_group_indices_npu(
        groups_2d,
        attn_metadata.logical_positions[:rows],
        lengths,
        attn_metadata.token_to_req[:rows],
        compress_ratio,
        token_topk,
        out[:rows, :packed_width],
    )
    return out
