# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Bridge vLLM 0.35.0 GDN and PLE builders to explicit checkpoint reservations."""

import torch
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointBuilder,
    MambaPrefillCheckpointMetadata,
)
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


class LegacyMambaCheckpointBuilder(MambaPrefillCheckpointBuilder):
    def build(self, m: CommonAttentionMetadata, request_rows: list[int]) -> MambaPrefillCheckpointMetadata | None:
        reservations = getattr(m, "legacy_mamba_checkpoints", None)
        if reservations is None:
            return super().build(m, request_rows)
        if reservations.keys().isdisjoint(request_rows):
            return None

        # GDN may drop padded rows and PLE may include non-spec decode rows.
        # Select in each backend's compact order using original batch indices.
        lengths = m.query_start_loc_cpu.diff().tolist()
        query_lens = [lengths[row] for row in request_rows]
        offsets = []
        pages = []
        for row, length in zip(request_rows, query_lens):
            offset, page = reservations.get(row, (0, NULL_BLOCK_ID))
            if offset and (offset >= length or page == NULL_BLOCK_ID):
                raise RuntimeError("Mamba checkpoint reservation does not match the prefill batch")
            offsets.append(offset)
            pages.append(page)

        device = m.query_start_loc.device
        return MambaPrefillCheckpointMetadata(
            checkpoint_offsets=async_tensor_h2d(offsets, dtype=torch.int32, device=device),
            state_indices=async_tensor_h2d(pages, dtype=torch.int32, device=device),
            offsets=offsets,
            query_lens=query_lens,
        )
