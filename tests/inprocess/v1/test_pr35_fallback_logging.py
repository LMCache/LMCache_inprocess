# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock
import logging

# First Party
from lmcache.inprocess.integration.vllm.tier_scheduler import (
    block_pool_has_free_block,
)
from lmcache.inprocess.integration.vllm.vllm_v1_adapter import LMCacheConnectorV1Impl
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from lmcache.inprocess.v1.event_manager import EventManager
from lmcache.inprocess.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.inprocess.v1.storage_backend.storage_manager import StorageManager


def fail(*_args, **_kwargs):
    raise RuntimeError("injected failure")


def test_allocation_fallbacks_log_unexpected_errors(caplog):
    caplog.set_level(logging.WARNING, logger="lmcache")
    backend = LocalCPUBackend.__new__(LocalCPUBackend)
    backend.metadata = object()
    backend.hot_cache = {"x": SimpleNamespace(get_physical_size=fail)}
    backend.get_full_chunk_size_bytes = fail
    assert backend._aligned_slot_bytes() is None
    assert "Failed to determine full chunk size" in caplog.text
    assert "Failed to read cached store chunk size" in caplog.text
    assert "injected failure" in caplog.text

    backend.aligned_preload_slot_bytes = fail
    manager = StorageManager.__new__(StorageManager)
    manager.local_cpu_backend = backend
    assert manager._aligned_chunk_bytes() is None
    assert "Failed to determine preload chunk alignment" in caplog.text
    backend.aligned_preload_slot_bytes = lambda: 64
    backend.host_allocatable_bytes = fail
    assert manager._preload_allocatable_bytes() is None
    assert "Failed to read preload allocatable bytes" in caplog.text

    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    connector._manager = SimpleNamespace(
        lmcache_engine=SimpleNamespace(
            storage_manager=SimpleNamespace(
                allocator_backend=SimpleNamespace(aligned_store_slot_bytes=fail)
            )
        )
    )
    assert connector._store_slot_bytes() == 0
    assert "Failed to determine aligned store slot size" in caplog.text


def test_scheduler_and_abort_fallbacks_log_errors(caplog):
    caplog.set_level(logging.WARNING, logger="lmcache")
    scheduler = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(
            block_pool=SimpleNamespace(get_num_free_blocks=fail)
        )
    )
    assert not block_pool_has_free_block(scheduler.kv_cache_manager.block_pool)
    assert "Failed to read free HBM block count" in caplog.text

    manager = StorageManager.__new__(StorageManager)
    manager._split_metadata_lookup_enabled = lambda: True
    manager.tier_queue = SimpleNamespace(has_waiting=lambda: True)
    manager.loop = SimpleNamespace(is_running=lambda: True, call_soon_threadsafe=fail)
    manager._schedule_tier_drain()
    assert "Failed to schedule tier queue drain" in caplog.text

    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.event_manager = EventManager()
    engine.storage_manager = SimpleNamespace(
        abort_tier_load=MagicMock(side_effect=fail)
    )
    engine.cleanup_memory_objs("r")
    assert "Tier abort failed for lookup_id=r" in caplog.text


def test_cleanup_reports_abort_failure_until_retry_succeeds(caplog):
    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.event_manager = EventManager()
    abort = MagicMock(side_effect=[RuntimeError("temporary abort failure"), False])
    engine.storage_manager = SimpleNamespace(abort_tier_load=abort)
    assert engine.cleanup_memory_objs("r", epoch=7) is False
    assert "Tier abort failed for lookup_id=r" in caplog.text
    assert engine.cleanup_memory_objs("r", epoch=7) is True
    assert abort.call_count == 2


def test_cleanup_reports_event_manager_exception(caplog):
    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.event_manager = SimpleNamespace(
        abandon_or_take_done=MagicMock(side_effect=fail)
    )
    engine.storage_manager = SimpleNamespace(
        abort_tier_load=MagicMock(return_value=False)
    )
    assert engine.cleanup_memory_objs("r", epoch=7) is False
    assert "Error during cleanup_memory_objs for lookup_id=r" in caplog.text
