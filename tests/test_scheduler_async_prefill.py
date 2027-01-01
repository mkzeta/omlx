# SPDX-License-Identifier: Apache-2.0
"""Tests for asynchronous prefill scheduling.

The helper prefills waiting requests while the decode cap is full; finished
prompts wait in the prepared queue and enter decode without re-prefill. These
tests cover the queue accounting, the admission gates and the adoption
boundary of that pipeline.
"""

from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from omlx.scheduler import Scheduler, SchedulerConfig, _PrefillState


def _config(**overrides) -> SchedulerConfig:
    config = SchedulerConfig(max_num_seqs=4)
    config.async_prefill_enabled = True
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


class _KV:
    """A leaf cache whose keys and values each hold ``nbytes``."""

    def __init__(self, nbytes: int):
        self.keys = SimpleNamespace(nbytes=nbytes)
        self.values = SimpleNamespace(nbytes=nbytes)


def _cache(nbytes: int = 1000) -> list:
    return [_KV(nbytes)]


def _request(rid: str) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=rid,
        adapter=None,
        prompt_token_ids=[1, 2, 3],
        sampling_params=None,
    )


def _state(
    rid: str,
    *,
    async_prefill: bool = True,
    cache: list | None = None,
    last_token: list | None = None,
) -> tuple[_PrefillState, SimpleNamespace]:
    request = _request(rid)
    state = _PrefillState(
        request=request,
        cache=_cache() if cache is None else cache,
        tokens_remaining=[],
        last_token=[9] if last_token is None else last_token,
        tokens_processed=10,
        base_size=0,
        emitted_boundaries={},
        boundary_enabled=False,
        block_size=0,
        total_length=11,
    )
    state.async_prefill = async_prefill
    return state, request


@pytest.fixture
def scheduler():
    """A bare Scheduler with only the async prefill machinery seeded."""
    s = Scheduler.__new__(Scheduler)
    s.config = _config()
    s.waiting = deque()
    s.running = {}
    s.prefilling = deque()
    s.prepared = deque()
    s.requests = {}
    s._prefill_states = {}
    s._prepared_states = {}
    s._prepared_bytes = 0
    s._prefill_helper = object()
    s._memory_limit_bytes = 0
    s._current_usage_bytes = lambda *, refresh_mlx_active=True: 0
    s._serialize_requests = False
    s._generation_overflow_recovery_ids = set()
    s._memory_requeue_ids = set()
    s.model = None
    s.batch_generator = None
    s._lora_switch = None
    s._kept_turn_cache = None
    s._pending_async_removes = deque()
    s._deferred_clear_at = None
    s._pending_reclaim_request = False
    s._pending_pressure_clear = False
    s._inflight_store_futures = {}
    s._specprefill_active_request_id = None
    s.block_aware_cache = None
    s.paged_cache_manager = None
    s._boundary_cache_snapshots = {}
    s._boundary_snapshot_store = None
    s.request_id_to_uid = {}
    s.uid_to_request_id = {}
    s._current_sampler_params = None
    s._stream = None
    s._pending_memory_requeue = False
    return s


def _seed_prefilling(s, rids: list[str], *, async_prefill: bool = True) -> None:
    for rid in rids:
        state, request = _state(rid, async_prefill=async_prefill)
        s.prefilling.append(request)
        s._prefill_states[rid] = state
        s.requests[rid] = request


class TestAsyncPrefillRoom:
    def test_disabled_or_without_helper_has_no_room(self, scheduler):
        s = scheduler
        s.config.async_prefill_enabled = False
        assert s._async_prefill_room() is False
        s.config.async_prefill_enabled = True
        s._prefill_helper = None
        assert s._async_prefill_room() is False

    def test_inflight_cap_blocks(self, scheduler):
        s = scheduler
        s.config.async_prefill_max_inflight = 2
        _seed_prefilling(s, ["a", "b"])
        assert s._async_prefill_inflight() == 2
        assert s._async_prefill_room() is False
        # A non-async prefill does not consume the async budget.
        _seed_prefilling(s, ["c"], async_prefill=False)
        assert s._async_prefill_inflight() == 2
        assert s._async_prefill_room() is False
        s.prefilling.popleft()
        s._prefill_states.pop("a")
        assert s._async_prefill_inflight() == 1
        assert s._async_prefill_room() is True

    def test_queue_and_prepared_caps_block(self, scheduler):
        s = scheduler
        s.config.async_prefill_max_inflight = 4
        s.config.async_prefill_max_queue = 3
        s.config.async_prefill_max_prepared = 4
        _seed_prefilling(s, ["a", "b"])
        state, request = _state("p")
        s.prepared.append(request)
        s._prepared_states["p"] = state
        # inflight 2 + prepared 1 reaches the queue cap.
        assert s._async_prefill_room() is False
        s.config.async_prefill_max_queue = 8
        s.config.async_prefill_max_prepared = 1
        assert s._async_prefill_room() is False
        s.config.async_prefill_max_prepared = 2
        assert s._async_prefill_room() is True

    def test_configured_byte_cap_blocks(self, scheduler):
        s = scheduler
        s.config.async_prefill_max_prepared_bytes = 4000
        state, request = _state("p")
        s.prepared.append(request)
        s._prepared_states["p"] = state
        s._prepared_bytes = 2000  # one 1000-byte KV layer: keys + values
        assert s._async_prefill_room() is True
        s._prepared_bytes = 4000
        assert s._async_prefill_room() is False

    def test_adaptive_byte_cap_follows_memory_headroom(self, scheduler):
        s = scheduler
        s.config.async_prefill_max_prepared_bytes = 0
        s.config.async_prefill_backpressure = True
        s._memory_limit_bytes = 1000
        s._current_usage_bytes = lambda *, refresh_mlx_active=True: 200
        # (1000 - 200) // 2 = 400 bytes of headroom half.
        assert s._async_prepared_byte_limit() == 400
        state, request = _state("p")
        s.prepared.append(request)
        s._prepared_states["p"] = state
        s._prepared_bytes = 400
        assert s._async_prefill_room() is False
        # Without backpressure an unconfigured cap stays open.
        s.config.async_prefill_backpressure = False
        assert s._async_prepared_byte_limit() == 0
        assert s._async_prefill_room() is True


class TestPreparedQueueAccounting:
    def test_stage_and_drop(self, scheduler):
        s = scheduler
        first, req_a = _state("a")
        second, req_b = _state("b")
        s._stage_prepared_request(req_a, first)
        s._stage_prepared_request(req_b, second)
        assert [r.request_id for r in s.prepared] == ["a", "b"]
        assert set(s._prepared_states) == {"a", "b"}
        assert s._prepared_bytes == 4000  # two states, 2000 bytes each
        s._drop_prepared_request("a")
        assert [r.request_id for r in s.prepared] == ["b"]
        assert set(s._prepared_states) == {"b"}
        assert s._prepared_bytes == 2000
        s._drop_prepared_request("unknown")
        assert s._prepared_bytes == 2000

    def test_drop_releases_the_paged_cache(self, scheduler):
        s = scheduler
        released = []
        s._release_paged_cache_for_request = released.append
        s._drop_boundary_snapshots_for_request = lambda rid: None
        state, request = _state("a")
        s._stage_prepared_request(request, state)
        s._drop_prepared_request("a")
        assert released == ["a"]


class TestFinishPrefillBoundary:
    def test_async_finish_stages_when_cap_full(self, scheduler):
        s = scheduler
        for rid in ("r1", "r2", "r3", "r4"):
            s.running[rid] = _request(rid)
        state, request = _state("a")
        scheduled: list = []
        s._finish_prefill(request, state, scheduled)
        assert [r.request_id for r in s.prepared] == ["a"]
        assert s._prepared_bytes == 2000
        assert scheduled == []

    def test_async_finish_inserts_when_a_slot_is_free(self, scheduler):
        s = scheduler
        inserted = []
        s._insert_prefilled_request = lambda req, state, sched: inserted.append(
            (req, state, sched)
        )
        for rid in ("r1", "r2", "r3"):
            s.running[rid] = _request(rid)
        state, request = _state("a")
        scheduled: list = []
        s._finish_prefill(request, state, scheduled)
        assert inserted == [(request, state, scheduled)]
        assert not s.prepared

    def test_sync_prefill_never_stages(self, scheduler):
        # Regression guard: a request admitted below the cap keeps inserting
        # into the decode batch even when the cap fills mid-prefill.
        s = scheduler
        inserted = []
        s._insert_prefilled_request = lambda req, state, sched: inserted.append(req)
        for rid in ("r1", "r2", "r3", "r4"):
            s.running[rid] = _request(rid)
        state, request = _state("a", async_prefill=False)
        s._finish_prefill(request, state, [])
        assert inserted == [request]
        assert not s.prepared


class TestAdoptPreparedRequest:
    def _ready(self, s):
        state, request = _state("a")
        s.prepared.append(request)
        s._prepared_states["a"] = state
        s._prepared_bytes = 2000
        s.requests["a"] = request
        s.batch_generator = MagicMock()
        s._ensure_batch_generator = lambda params: None
        inserted = []
        s._insert_prefilled_request = lambda req, st, sched: inserted.append(
            (req, st, sched)
        )
        return state, request, inserted

    def test_adopts_into_decode_without_reprefill(self, scheduler):
        s = scheduler
        state, request, inserted = self._ready(s)
        scheduled: list = []
        rejected: list = []
        assert s._adopt_prepared_request(request, scheduled, rejected) is True
        assert inserted == [(request, state, scheduled)]
        assert not s.prepared
        assert not s._prepared_states
        assert s._prepared_bytes == 0
        assert rejected == []

    def test_without_a_batch_generator_it_waits(self, scheduler):
        s = scheduler
        _state, request, inserted = self._ready(s)
        s.batch_generator = None
        scheduled: list = []
        assert s._adopt_prepared_request(request, scheduled, []) is False
        assert [r.request_id for r in s.prepared] == ["a"]
        assert s._prepared_bytes == 2000
        assert inserted == []

    def test_lost_cache_requeues_for_a_normal_prefill(self, scheduler):
        s = scheduler
        _ready_state, request, inserted = self._ready(s)
        # A prepared request whose state is gone cannot cross into decode;
        # the queue and the state dict stay consistent through every drop.
        s._prepared_states.clear()
        scheduled: list = []
        assert s._adopt_prepared_request(request, scheduled, []) is True
        assert not s.prepared
        assert not s._prepared_states
        assert s._prepared_bytes == 2000  # accounting untouched: no state to subtract
        assert list(s.waiting) == [request]
        assert s.requests["a"] is request
        assert inserted == []

    def test_adapter_error_fails_the_request(self, scheduler):
        from omlx.lora_adapters import AdapterError

        s = scheduler
        _state, request, inserted = self._ready(s)
        request.adapter = "lora-x"
        s._lora_switch = MagicMock()
        s._lora_switch.select.side_effect = AdapterError("missing")
        s._clear_request_admission_bookkeeping = lambda rid: None
        rejected: list = []
        assert s._adopt_prepared_request(request, [], rejected) is True
        assert not s.prepared
        assert not s._prepared_states
        assert "a" not in s.requests
        assert len(rejected) == 1
        assert rejected[0].finished is True
        assert rejected[0].finish_reason == "error"
        assert inserted == []


class TestQueueIntegrations:
    def test_has_requests_sees_prepared(self, scheduler):
        s = scheduler
        assert s.has_requests() is False
        _prepared, request = _state("a")
        s.prepared.append(request)
        assert s.has_requests() is True

    def test_fail_all_requests_includes_prepared(self, scheduler, monkeypatch):
        import omlx.scheduler as scheduler_module

        s = scheduler
        s._clear_request_admission_bookkeeping = lambda rid: None
        s._cleanup_specprefill = lambda rid: None
        monkeypatch.setattr(
            scheduler_module, "_unregister_uid_rows_for_model", lambda model: None
        )
        state, prepared_request = _state("a")
        s.prepared.append(prepared_request)
        s._prepared_states["a"] = state
        s._prepared_bytes = 2000
        s.requests["a"] = prepared_request
        failed = s.fail_all_requests()
        assert "a" in failed
        assert not s.prepared
        assert not s._prepared_states
        assert s._prepared_bytes == 0
        assert "a" not in s.requests

    def test_memory_requeue_refuses_while_prepared(self, scheduler):
        s = scheduler
        prepared_state, request = _state("a")
        s.prepared.append(request)
        # A prepared KV cache cannot be stored and requeued; hard pressure
        # aborts instead.
        assert s.request_memory_requeue() == 0
        s.prepared.clear()
        waiter = MagicMock()
        waiter.request_id = "w"
        waiter.is_finished.return_value = False
        s.requests["w"] = waiter
        s.waiting.append(waiter)
        assert s.request_memory_requeue() == 1
