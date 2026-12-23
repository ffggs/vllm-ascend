# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Budget-based chunking for GDN prefill with sparse prefix checkpoints."""

from dataclasses import dataclass

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import get_reusable_prefix_length
from vllm.v1.request import Request

from vllm_ascend.utils import vllm_version_is


@dataclass(kw_only=True)
class _CheckpointSchedulerOutput(SchedulerOutput):
    # vLLM 0.35.0 has no per-step reservation field. Use the same coordinates
    # as main (query offset and physical page), but keep empty plans explicit.
    legacy_mamba_checkpoints: dict[int, dict[str, tuple[int, int]]]


class GDNScheduler(Scheduler):
    """Keep private intermediate states on the prefix hash grid."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        coordinator = self.kv_cache_manager.coordinator
        alignment = self.mamba_prefill_checkpoint_alignment
        self._budget_prefill = (
            self.mamba_has_prefill_checkpoint_blocks
            and self.mamba_partial_cache_hit
            and coordinator.retention_interval == 0
            and alignment is not None
            and self.hash_block_size % alignment == 0
        )
        self._legacy_managers = (
            tuple(mgr for mgr in coordinator.single_type_managers if isinstance(mgr, MambaManager))
            if self._budget_prefill and vllm_version_is("0.35.0")
            else ()
        )

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        start = request.num_computed_tokens + num_new_local_computed_tokens
        block_size = self.cache_config.block_size
        end = start + num_new_tokens
        if (
            self._budget_prefill
            and not num_external_computed_tokens
            and request.num_tokens == request.num_prompt_tokens
            and start % self.hash_block_size == 0
            and num_new_tokens >= block_size
            and not (start < request.shared_prefix_boundary <= request.num_prompt_tokens)
            and end
            < get_reusable_prefix_length(
                request.num_prompt_tokens,
                num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
                alignment_tokens=block_size,
            )
        ):
            # Upstream already applied the remaining batch and per-request
            # limits. The align pre-copy resumes this private state. MambaManager
            # excludes crossed mid-block input slots from full-block hashes.
            return num_new_tokens // self.hash_block_size * self.hash_block_size

        # Keep the last physical boundary available for checkpoint allocation,
        # and leave shared junctions, replay and final chunks to vLLM.
        return super()._mamba_block_aligned_split(
            request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens
        )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        output = super().schedule(throttle_prefills=throttle_prefills)
        if not self._legacy_managers or not output.num_scheduled_tokens:
            return output

        # 0.35.0 reserves a block-table column only on selected chunks. Its
        # worker cannot infer this from the chunk length. Snapshot the pages
        # now, before async scheduling changes the manager's next-step plan.
        checkpoints: dict[int, dict[str, tuple[int, int]]] = {}
        for manager in self._legacy_managers:
            group: dict[str, tuple[int, int]] = {}
            checkpoints[manager.kv_cache_group_id] = group
            for req_id, (position, column) in manager._checkpoints.items():
                count = output.num_scheduled_tokens.get(req_id)
                if count is None:
                    continue
                block = manager.req_to_blocks[req_id][column]
                # schedule() has already advanced the computed-token counter.
                offset = position - (self.requests[req_id].num_computed_tokens - count)
                if block.is_null or not 0 < offset < count:
                    raise RuntimeError("Invalid Mamba prefill checkpoint reservation")
                group[req_id] = (offset, block.block_id)
        return _CheckpointSchedulerOutput(**vars(output), legacy_mamba_checkpoints=checkpoints)


class AsyncGDNScheduler(AsyncScheduler, GDNScheduler):
    """Preserve upstream async token accounting and pipeline scheduling."""
