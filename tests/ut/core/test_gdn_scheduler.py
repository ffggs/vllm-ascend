# SPDX-License-Identifier: Apache-2.0
"""GDN chunk boundaries and per-step checkpoint reservations."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_ascend import platform
from vllm_ascend.attention.mamba_checkpoint import LegacyMambaCheckpointBuilder
from vllm_ascend.core.gdn_scheduler import AsyncGDNScheduler, GDNScheduler
from vllm_ascend.worker.v2 import input_batch


def make_scheduler(cls=GDNScheduler, block_size=1664):
    scheduler = cls.__new__(cls)
    scheduler._budget_prefill = True
    scheduler.cache_config = SimpleNamespace(block_size=block_size)
    scheduler.scheduler_config = SimpleNamespace(long_prefill_token_threshold=0)
    scheduler.block_size = block_size
    scheduler.hash_block_size = 128
    scheduler.mamba_partial_cache_hit = True
    scheduler.mamba_has_prefill_checkpoint_blocks = True
    scheduler.mamba_prefill_checkpoint_alignment = 64
    scheduler.mamba_shared_prefix_checkpoint = True
    scheduler.num_hash_lookahead_tokens = 1
    scheduler.max_num_scheduled_tokens = 8192
    return scheduler


def make_request(end=131123):
    return SimpleNamespace(num_prompt_tokens=end, num_tokens=end, num_computed_tokens=0, shared_prefix_boundary=0)


@pytest.mark.parametrize("cls", [GDNScheduler, AsyncGDNScheduler])
@pytest.mark.parametrize(
    "block_size,hit,end,expected",
    [
        (1664, 117760, 131123, [8192, 5171]),
        (1664, 117888, 131071, [8192, 4991]),
        (512, 117760, 131123, [8192, 5171]),
        (1664, 0, 131071, [8192] * 15 + [8191]),
    ],
)
def test_prefill_uses_available_budget(cls, block_size, hit, end, expected):
    scheduler = make_scheduler(cls, block_size)
    request = make_request(end)
    for size in expected:
        budget = min(8192, end - request.num_computed_tokens - hit)
        assert scheduler._mamba_block_aligned_split(request, budget, hit) == size
        request.num_computed_tokens += hit + size
        hit = 0
    assert request.num_computed_tokens == end
    if cls is AsyncGDNScheduler:
        assert cls._update_after_schedule is AsyncScheduler._update_after_schedule


def test_partial_budget_rounds_down_on_hash_grid():
    scheduler = make_scheduler()
    assert scheduler._mamba_block_aligned_split(make_request(), 4095, 117760) == 3968


@pytest.mark.parametrize("reason", ["disabled", "external", "junction", "replay", "unaligned", "narrow", "tail"])
def test_preserves_upstream_stops(reason):
    scheduler = make_scheduler()
    request = make_request()
    local, external, budget = 117760, 0, 8192
    if reason == "disabled":
        scheduler._budget_prefill = False
    elif reason == "external":
        local, external = 0, local
    elif reason == "junction":
        request.shared_prefix_boundary = 118144
    elif reason == "replay":
        request.num_tokens += 5
    elif reason == "unaligned":
        local += 1
    elif reason == "narrow":
        budget = 1024
    else:
        local, budget = 125952, 4096
    args = (request, budget, local, external)
    assert scheduler._mamba_block_aligned_split(*args) == Scheduler._mamba_block_aligned_split(scheduler, *args)


@pytest.mark.parametrize("async_scheduling", [True, False])
@pytest.mark.parametrize("custom", [None, "custom.Scheduler"])
def test_select_scheduler(monkeypatch, async_scheduling, custom):
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling, scheduler_cls=custom),
        cache_config=SimpleNamespace(
            enable_prefix_caching=True, prefix_cache_retention_interval=0, swa_bounded_replay=False
        ),
        kv_transfer_config=None,
        diffusion_config=None,
        parallel_config=SimpleNamespace(
            worker_cls="worker", prefill_context_parallel_size=1, decode_context_parallel_size=1, use_ubatching=False
        ),
    )
    ascend = SimpleNamespace(
        gdn_internal_prefill_checkpoints=True,
        scheduler_config=SimpleNamespace(
            dyntra_lb_config=SimpleNamespace(enabled=False),
            batch_job_sched_config=SimpleNamespace(enabled=False),
            decoder_append_prefill_enable=False,
            enable_balance_scheduling=False,
        ),
    )
    monkeypatch.setattr(platform, "refresh_block_size", Mock())
    profile = SimpleNamespace(device_adaptor_family=platform.DeviceAdaptorFamily.STANDARD)
    monkeypatch.setattr(platform, "get_current_hardware_profile", lambda: profile)
    platform._setup_worker_and_scheduler(config, ascend)
    cls = AsyncGDNScheduler if async_scheduling else GDNScheduler
    assert config.scheduler_config.scheduler_cls == (custom or f"{cls.__module__}.{cls.__name__}")


def test_legacy_reservations_follow_batch_reordering_and_compaction(monkeypatch):
    monkeypatch.setattr("vllm_ascend.attention.mamba_checkpoint.async_tensor_h2d", torch.tensor)
    scheduler = make_scheduler()
    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens = {"tail": 5171, "middle": 8192}
    output.total_num_scheduled_tokens = 13363
    monkeypatch.setattr(Scheduler, "schedule", Mock(return_value=output))
    scheduler.requests = {"tail": SimpleNamespace(num_computed_tokens=131123)}
    manager = SimpleNamespace(
        kv_cache_group_id=2,
        _checkpoints={"tail": (131072, 77), "stale": (256, 0)},
        req_to_blocks={"tail": [None] * 77 + [SimpleNamespace(block_id=43, is_null=False)]},
    )
    scheduler._legacy_managers = (manager,)
    step = scheduler.schedule()
    manager._checkpoints.clear()
    assert step.legacy_mamba_checkpoints == {2: {"tail": (5120, 43)}}

    monkeypatch.setattr(input_batch, "vllm_version_is", lambda _: True)
    fields = input_batch.mamba_prefill_checkpoint_fields(step, ["middle", "decode", "tail"])
    starts = torch.tensor([0, 8192, 8193, 13364], dtype=torch.int32)
    metadata = SimpleNamespace(
        legacy_mamba_checkpoints=fields["legacy_mamba_checkpoints"][2],
        query_start_loc=starts,
        query_start_loc_cpu=starts,
    )
    builder = LegacyMambaCheckpointBuilder.__new__(LegacyMambaCheckpointBuilder)
    assert builder.build(metadata, [0]) is None
    checkpoint = builder.build(metadata, [0, 2])
    assert checkpoint.offsets == [0, 5120]
    assert checkpoint.query_lens == [8192, 5171]
    assert checkpoint.state_indices.tolist() == [NULL_BLOCK_ID, 43]
    assert checkpoint.checkpoint_offsets.tolist() == checkpoint.offsets
    assert scheduler.schedule().legacy_mamba_checkpoints == {2: {}}
    manager._checkpoints["tail"] = (131072, 77)
    manager.req_to_blocks["tail"][77].is_null = True
    with pytest.raises(RuntimeError, match="Invalid Mamba prefill checkpoint"):
        scheduler.schedule()
