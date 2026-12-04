# SPDX-License-Identifier: Apache-2.0
"""Bounded unmatched cancellation tracking, preserving active attempts."""

# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock
import os
import subprocess
import sys
import threading
import time

# Third Party
import pytest

# First Party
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


_METRIC_WRITER = r"""
from pathlib import Path
import sys
import time
import threading
from prometheus_client import Gauge
from lmcache.inprocess.v1.storage_backend.storage_manager import StorageManager
from lmcache.inprocess.v1.lookup_client.async_lookup_message import (
    LookupCleanupAckMsg, LookupResponseMsg,
)
from lmcache.inprocess.v1.event_manager import PrefetchReleaseQueue
from tests.inprocess.v1.lookup_client.test_split_lookup_send_failure import make_client

directory = Path(sys.argv[1])
m = StorageManager.__new__(StorageManager)
m._tier_state_lock = threading.RLock()
m._tier_cancelled = {}
m._tier_open = set()
m._tier_epoch_inflight = {}
m._tier_active_epochs = {}
m._tier_abort = {}
m._cancelled_epoch_limit = 2
m._cancelled_epoch_ttl_seconds = 30
names = ("cancelled_epochs", "open_lookups", "inflight_lookups", "aborts")
m._tier_metrics = {
    name: Gauge(f"pr35_test_{name}", "test", multiprocess_mode="sum")
    for name in names
}
m._remember_cancelled_epoch("request", 1)
client = make_client()
client.first_lookup_time = {}
client.reqs_status = {}
client._tier_metrics = {
    name: Gauge(f"pr35_test_scheduler_{name}", "test", multiprocess_mode="sum")
    for name in ("epochs", "partial_responses", "pending_cleanups")
}
client.submit_lookup([1, 2, 3, 4], "request")
client._collect_tier_response(
    LookupResponseMsg("request", 8, kind="lookup", epoch=1, worker_id=0)
)
client.push_sockets[0].send.side_effect = RuntimeError("injected cleanup failure")
with client.lock:
    client._record_tier_cleanup_locked("old-request", 7)
client._retry_tier_cleanups(force=True)
client._collect_cleanup_ack(LookupCleanupAckMsg("old-request", 7, 1))
class Owner:
    def __init__(self):
        self.calls = 0
    def release(self):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("injected")
class Object:
    def ref_count_down(self):
        pass
queue = PrefetchReleaseQueue()
queue.bind_metric(Gauge("pr35_test_pending_release", "test", multiprocess_mode="sum"))
queue.add([("key", Object(), Owner())])
(directory / "ready").touch()
end = time.monotonic() + 20
while not (directory / "clear").exists():
    if time.monotonic() > end:
        raise TimeoutError("parent did not request cleanup")
    time.sleep(0.01)
m._consume_cancelled_epoch("request", 1)
client.clear_lookup_status("request")
client.push_sockets[0].send.side_effect = None
client._retry_tier_cleanups(force=True)
client._collect_cleanup_ack(LookupCleanupAckMsg("old-request", 7, 0))
assert queue.retry()
(directory / "cleared").touch()
"""


def test_tier_gauge_across_processes(tmp_path):
    # Third Party
    from prometheus_client import CollectorRegistry, multiprocess

    metric_dir = tmp_path / "metrics"
    metric_dir.mkdir()
    env = dict(os.environ, PROMETHEUS_MULTIPROC_DIR=str(metric_dir))
    process = subprocess.Popen(
        [sys.executable, "-c", _METRIC_WRITER, str(tmp_path)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    def wait_for(name):
        end = time.monotonic() + 20
        while not (tmp_path / name).exists():
            if process.poll() is not None:
                raise AssertionError(process.stderr.read().decode(errors="replace"))
            if time.monotonic() > end:
                raise AssertionError(f"timed out waiting for {name}")
            time.sleep(0.01)

    def value(name):
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry, path=str(metric_dir))
        return registry.get_sample_value(name)

    try:
        wait_for("ready")
        names = (
            "pr35_test_cancelled_epochs",
            "pr35_test_scheduler_epochs",
            "pr35_test_scheduler_partial_responses",
            "pr35_test_pending_release",
            "pr35_test_scheduler_pending_cleanups",
        )
        assert [value(name) for name in names] == [1, 1, 1, 1, 1]
        (tmp_path / "clear").touch()
        wait_for("cleared")
        assert [value(name) for name in names] == [0, 0, 0, 0, 0]
        assert process.wait(timeout=20) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        if process.stderr is not None:
            process.stderr.close()
