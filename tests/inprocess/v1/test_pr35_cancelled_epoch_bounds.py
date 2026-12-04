# SPDX-License-Identifier: Apache-2.0
"""Bounded unmatched cancellation tracking, preserving active attempts."""

import multiprocessing
import os
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lmcache.inprocess.v1 import config as config_module
from lmcache.inprocess.v1.event_manager import EventManager
from lmcache.inprocess.v1.storage_backend import storage_manager as module
from lmcache.inprocess.v1.storage_backend.storage_manager import StorageManager


def manager_with_limits(limit=2, ttl=10):
    manager = StorageManager.__new__(StorageManager)
    manager._tier_state_lock = threading.RLock()
    manager._tier_cancelled = {}
    manager._tier_open = set()
    manager._tier_epoch_inflight = {}
    manager._tier_active_epochs = {}
    manager._tier_abort = {}
    manager._cancelled_epoch_limit = limit
    manager._cancelled_epoch_ttl_seconds = ttl
    return manager


def test_unmatched_capacity_and_expiry_preserve_active(caplog):
    manager = manager_with_limits()
    manager._tier_active_epochs = {"active": {7}}
    manager._remember_cancelled_epoch("active", 7)
    manager._remember_cancelled_epoch("a", 1)
    manager._remember_cancelled_epoch("a", 1)
    manager._remember_cancelled_epoch("a", 2)
    manager._remember_cancelled_epoch("b", 3)
    assert not manager._cancelled_epoch("a", 1)
    assert manager._cancelled_epoch("a", 2)
    assert manager._cancelled_epoch("b", 3)
    assert manager._cancelled_epoch("active", 7)
    assert len(manager._tier_unmatched_cancellations) == 2
    assert "unmatched tier cancellations" in caplog.text
    latest = max(manager._tier_unmatched_cancellations.values())
    with manager._tier_state_lock:
        manager._prune_unmatched_cancellations(latest + 11)
    assert manager._tier_cancelled == {"active": {7}}
    assert manager.tier_state_counts()["cancelled_epochs"] == 1
    assert manager._consume_cancelled_epoch("active", 7)
    assert not manager._tier_cancelled


def test_concurrent_unmatched_cancellations_remain_bounded():
    manager = manager_with_limits(limit=20, ttl=300)
    threads = [
        threading.Thread(
            target=lambda index=i: [
                manager._remember_cancelled_epoch(f"{index}-{n}", n) for n in range(40)
            ]
        )
        for i in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
        assert not thread.is_alive()
    counts = manager.tier_state_counts()
    assert counts["cancelled_epochs"] <= 20
    assert len(manager._tier_unmatched_cancellations) <= 20
    assert counts["open_lookups"] == counts["inflight_lookups"] == counts["aborts"] == 0


def test_tier_state_counts_are_bound_to_metrics(monkeypatch):
    manager = manager_with_limits()
    manager.metadata = None
    manager.config = SimpleNamespace()
    manager.event_manager = EventManager()
    metrics = MagicMock()
    monkeypatch.setattr(
        module.PrometheusLogger, "GetOrCreate", lambda *_args, **_kwargs: metrics
    )
    manager._remember_cancelled_epoch("r", 1)
    manager._tier_open.add("active")
    manager._tier_epoch_inflight["active"] = 2
    manager._tier_abort["active"] = 2
    manager._setup_metrics()
    for key in ("cancelled_epochs", "open_lookups", "inflight_lookups", "aborts"):
        gauge = getattr(metrics, f"tier_{key}_count")
        gauge.set.assert_called_with(1)
    manager._consume_cancelled_epoch("r", 1)
    metrics.tier_cancelled_epochs_count.set.assert_called_with(0)


@pytest.mark.parametrize(
    "field,value",
    [
        ("tier_cancelled_epoch_limit", 0),
        ("tier_cancelled_epoch_limit", True),
        ("tier_cancelled_epoch_ttl_seconds", -1),
        ("tier_cancelled_epoch_ttl_seconds", "5"),
    ],
)
def test_invalid_bounds_fail_before_storage_thread(monkeypatch, field, value):
    cfg = config_module.LMCacheEngineConfig.from_defaults(extra_config={field: value})
    thread = MagicMock()
    monkeypatch.setattr(module.threading, "Thread", thread)
    with pytest.raises(ValueError, match=field):
        StorageManager(cfg, MagicMock(), EventManager())
    thread.assert_not_called()


def _multiprocess_metric_writer(directory, connection):
    # The child inherits imports from the test runner. Select the multiprocess
    # value class before constructing its gauges, as a fresh process would.
    from prometheus_client import Gauge, values

    os.environ["PROMETHEUS_MULTIPROC_DIR"] = str(directory)
    values.ValueClass = values.MultiProcessValue()
    manager = manager_with_limits()
    names = ("cancelled_epochs", "open_lookups", "inflight_lookups", "aborts")
    manager._tier_metrics = {
        name: Gauge(f"pr35_test_{name}", "test", multiprocess_mode="sum")
        for name in names
    }
    manager._remember_cancelled_epoch("request", 1)
    connection.send("created")
    if connection.recv() == "clear":
        manager._consume_cancelled_epoch("request", 1)
        connection.send("cleared")
    connection.close()


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(), reason="requires fork"
)
def test_tier_gauge_across_processes(tmp_path):
    from prometheus_client import CollectorRegistry, multiprocess

    context = multiprocessing.get_context("fork")
    reader, writer = context.Pipe()
    process = context.Process(
        target=_multiprocess_metric_writer, args=(tmp_path, writer)
    )
    process.start()
    writer.close()
    try:
        assert reader.poll(15) and reader.recv() == "created"

        def value():
            registry = CollectorRegistry()
            multiprocess.MultiProcessCollector(registry, path=str(tmp_path))
            return registry.get_sample_value("pr35_test_cancelled_epochs")

        assert value() == 1
        reader.send("clear")
        assert reader.poll(15) and reader.recv() == "cleared"
        assert value() == 0
    finally:
        reader.close()
        process.join(timeout=15)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
    assert process.exitcode == 0
