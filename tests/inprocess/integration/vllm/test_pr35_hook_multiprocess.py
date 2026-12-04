# SPDX-License-Identifier: Apache-2.0
# Standard
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
import os
import subprocess
import sys
import threading
import time
import uuid

# Third Party
import msgspec
import pytest
import torch
import zmq

# First Party
from lmcache.inprocess.v1.config import LMCacheEngineConfig
from lmcache.inprocess.v1.lookup_client.async_lookup_message import (
    LookupCleanupAckMsg,
    LookupResponseMsg,
)
from lmcache.inprocess.v1.lookup_client.chunk_statistics_lookup_client import (
    ChunkStatisticsLookupClient,
)
from lmcache.inprocess.v1.lookup_client.hit_limit_lookup_client import (
    HitLimitLookupClient,
)
from lmcache.inprocess.v1.lookup_client.lmcache_async_lookup_client import (
    LMCacheAsyncLookupClient,
)
from lmcache.inprocess.v1.metadata import LMCacheMetadata
from lmcache.inprocess.v1.rpc_utils import get_zmq_rpc_path_lmcache
from lmcache.inprocess.v1.tier_pipeline import TierAdmission
from tests.inprocess.integration.vllm.test_pr35_public_schedule_hook import (
    make_impl,
    request,
)

WORKER = r"""
import os, sys
from pathlib import Path
from types import SimpleNamespace
import lmcache
lmcache.__path__.insert(0, os.path.abspath('lmcache'))
from lmcache.inprocess.v1.lookup_client.lmcache_async_lookup_client import (
    LMCacheAsyncLookupServer,
)

engine_id, directory = sys.argv[1:]
directory = Path(directory)
class Engine:
    def async_lookup_and_prefetch(
        self, lookup_id, hashes, offsets, pin, request_configs, epoch
    ):
        with (directory / 'requests').open('a') as f:
            f.write(f'{lookup_id}:{epoch}\n')
        self.server.send_response_to_scheduler(lookup_id, 8, 'lookup', epoch)
        self.server.send_response_to_scheduler(lookup_id, 8, 'preloaded', epoch)
    def cleanup_memory_objs(self, lookup_id, epoch=0):
        with (directory / 'cleanup').open('a') as f:
            f.write(f'{lookup_id}:{epoch}\n')

engine = Engine()
metadata = SimpleNamespace(
    kv_connector_extra_config={}, engine_id=engine_id, worker_id=0
)
server = LMCacheAsyncLookupServer(engine, metadata)
engine.server = server
(directory / 'ready').write_text('ready')
sys.stdin.read(1)
server.close()
"""


def wait_for_file(path, process, timeout=30):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if path.exists() and path.stat().st_size > 0:
            return
        assert process.poll() is None, "worker exited before producing expected file"
        time.sleep(0.01)
    raise AssertionError(f"worker did not produce {path.name}")


@pytest.mark.parametrize("hit_ratio", [None, 0.5, 1.0])
@pytest.mark.parametrize("statistics", [False, True])
@pytest.mark.parametrize("hbm_free", [False, True])
@pytest.mark.parametrize("skip_phase", [None, "pending", "ready"])
def test_request_hook_uses_real_ipc_across_processes(
    tmp_path, hbm_free, skip_phase, statistics, hit_ratio
):
    engine_id = "pr35_" + uuid.uuid4().hex[:12]
    context = zmq.Context()
    pull = context.socket(zmq.PULL)
    push = context.socket(zmq.PUSH)
    scheduler_path = get_zmq_rpc_path_lmcache(engine_id, "lookup_scheduler", 0, 0)
    worker_path = get_zmq_rpc_path_lmcache(engine_id, "lookup_worker", 0, 0)
    pull.bind("ipc://" + scheduler_path)
    push.connect("ipc://" + worker_path)
    process = subprocess.Popen(
        [sys.executable, "-u", "-c", WORKER, engine_id, str(tmp_path)],
        cwd=Path.cwd(),
        env=os.environ.copy(),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        wait_for_file(tmp_path / "ready", process)
        client = LMCacheAsyncLookupClient.__new__(LMCacheAsyncLookupClient)
        client.tier_admission = TierAdmission()
        client._tier_epoch = {}
        client._tier_parts = {}
        client.lock = threading.Lock()
        client.world_size = 1
        client.push_sockets = [push]
        client.token_database = type(
            "Tokens",
            (),
            {"process_tokens": lambda self, tokens, make_key: [(0, 4, 123)]},
        )()
        active_client = client
        if hit_ratio is not None:
            active_client = HitLimitLookupClient(
                active_client, SimpleNamespace(hit_miss_ratio=hit_ratio, chunk_size=4)
            )
        wrapper = None
        if statistics:
            wrapper = ChunkStatisticsLookupClient.__new__(ChunkStatisticsLookupClient)
            wrapper.actual_lookup_client = active_client
            wrapper.lock = threading.RLock()
            wrapper.enabled = True
            wrapper.request_seen = set()
            wrapper.lookup_time = 0.0
            wrapper.record_time = 0.0
            wrapper.check_exit_time = 0.0
            wrapper.recorder = SimpleNamespace(record_async=MagicMock())
            wrapper._check_exit_conditions = MagicMock()
        impl = make_impl(wrapper if wrapper is not None else active_client)
        if hbm_free:
            impl.bind_gpu_block_pool(SimpleNamespace(get_num_free_blocks=lambda: 1))
        req = request("request")
        assert impl.get_num_new_matched_tokens(req, 0) is None
        if not hbm_free:
            assert impl.get_num_new_matched_tokens(req, 0) is None
        epoch = client.tier_admission.generation("request")
        if skip_phase == "pending":
            req.skip_reading_prefix_cache = True
            assert impl.get_num_new_matched_tokens(req, 0) == 0
            assert impl.get_num_new_matched_tokens(req, 0) == 0
        for expected in ("lookup", "preloaded"):
            assert pull.poll(5000, zmq.POLLIN)
            response = msgspec.msgpack.decode(pull.recv(), type=LookupResponseMsg)
            assert response.kind == expected and response.epoch == epoch
            client._collect_tier_response(response)
        if skip_phase == "pending":
            assert client.lookup_phase("request") == "absent"
        else:
            expected = 8 if hit_ratio is None else (4 if hit_ratio == 0.5 else 0)
            assert impl.get_num_new_matched_tokens(req, 0) == expected
            if skip_phase == "ready":
                req.skip_reading_prefix_cache = True
                assert impl.get_num_new_matched_tokens(req, 0) == 0
                assert impl.get_num_new_matched_tokens(req, 0) == 0
        assert (tmp_path / "requests").read_text().splitlines() == [f"request:{epoch}"]
        if wrapper is not None:
            wrapper.recorder.record_async.assert_called_once_with(
                req.all_token_ids, "request"
            )
        if skip_phase is None and hit_ratio != 1.0:
            client.retire_lookup("request")
        wait_for_file(tmp_path / "cleanup", process)
        assert (tmp_path / "cleanup").read_text().splitlines() == [f"request:{epoch}"]
    finally:
        if process.stdin and process.poll() is None:
            try:
                process.stdin.write(b"\n")
                process.stdin.flush()
            except BrokenPipeError:
                pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=5)
        if process.stdin:
            process.stdin.close()
        worker_stderr = (
            process.stderr.read().decode(errors="replace") if process.stderr else ""
        )
        if process.stderr:
            process.stderr.close()
        push.close(linger=0)
        pull.close(linger=0)
        context.term()
    assert process.returncode == 0, worker_stderr
    assert (tmp_path / "cleanup").read_text().splitlines() == [f"request:{epoch}"]


def test_real_client_dispatcher_with_worker_process(tmp_path):
    engine_id = "pr35_actual_" + uuid.uuid4().hex[:12]
    process = subprocess.Popen(
        [sys.executable, "-u", "-c", WORKER, engine_id, str(tmp_path)],
        cwd=Path.cwd(),
        env=os.environ.copy(),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    client = None
    try:
        wait_for_file(tmp_path / "ready", process)
        config = LMCacheEngineConfig.from_defaults(
            chunk_size=4, enable_async_loading=True, split_metadata_lookup=True
        )
        metadata = LMCacheMetadata(
            model_name="test_model",
            world_size=1,
            local_world_size=1,
            worker_id=0,
            local_worker_id=0,
            kv_dtype=torch.bfloat16,
            kv_shape=(1, 2, 4, 1, 1),
            chunk_size=4,
            engine_id=engine_id,
        )
        client = LMCacheAsyncLookupClient(config, metadata)
        assert client.submit_lookup([1, 2, 3, 4], "request")
        epoch = client.tier_admission.generation("request")
        end = time.monotonic() + 10
        while client.lookup_phase("request") != "ready" and time.monotonic() < end:
            time.sleep(0.01)
        assert client.lookup_phase("request") == "ready"
        assert client.preloaded_tokens("request") == 8
        client.retire_lookup("request")
        wait_for_file(tmp_path / "cleanup", process)
        assert (tmp_path / "requests").read_text().splitlines() == [f"request:{epoch}"]
        assert (tmp_path / "cleanup").read_text().splitlines() == [f"request:{epoch}"]
        sender = client._push_dispatcher._thread
        client.close()
        assert not sender.is_alive() and not client.thread.is_alive()
    finally:
        if client is not None and client._push_dispatcher._thread.is_alive():
            client.close()
        if process.stdin and process.poll() is None:
            try:
                process.stdin.write(b"\n")
                process.stdin.flush()
            except BrokenPipeError:
                pass
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=5)
        if process.stdin:
            process.stdin.close()
        worker_stderr = (
            process.stderr.read().decode(errors="replace") if process.stderr else ""
        )
        if process.stderr:
            process.stderr.close()
    assert process.returncode == 0, worker_stderr


LEGACY_WORKER = r"""
import os, sys, time
from pathlib import Path
from types import SimpleNamespace
import lmcache
lmcache.__path__.insert(0, os.path.abspath('lmcache'))
from lmcache.inprocess.v1.lookup_client.lmcache_async_lookup_client import (
    LMCacheAsyncLookupServer,
)
engine_id, directory = sys.argv[1:]
directory = Path(directory)
class Engine:
    def async_lookup_and_prefetch(
        self, lookup_id, hashes, offsets, pin, request_configs, epoch
    ):
        with (directory / 'events').open('a') as f:
            f.write('query\n')
        while not (directory / 'release').exists():
            time.sleep(0.01)
        self.server.send_response_to_scheduler(lookup_id, 8, epoch=epoch)
    def cleanup_memory_objs(self, lookup_id, epoch=0):
        with (directory / 'events').open('a') as f:
            f.write('cleanup\n')
engine = Engine()
metadata = SimpleNamespace(
    kv_connector_extra_config={}, engine_id=engine_id, worker_id=0
)
server = LMCacheAsyncLookupServer(engine, metadata)
engine.server = server
(directory / 'ready').write_text('ready')
sys.stdin.read(1)
server.close()
"""


def test_legacy_late_response_cleanup_precedes_id_reuse(tmp_path):
    engine_id = "pr35_legacy_" + uuid.uuid4().hex[:12]
    process = subprocess.Popen(
        [sys.executable, "-u", "-c", LEGACY_WORKER, engine_id, str(tmp_path)],
        cwd=Path.cwd(),
        env=os.environ.copy(),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    client = None
    try:
        wait_for_file(tmp_path / "ready", process)
        config = LMCacheEngineConfig.from_defaults(
            chunk_size=4, enable_async_loading=True, split_metadata_lookup=False
        )
        metadata = LMCacheMetadata(
            model_name="test_model",
            world_size=1,
            local_world_size=1,
            worker_id=0,
            local_worker_id=0,
            kv_dtype=torch.bfloat16,
            kv_shape=(1, 2, 4, 1, 1),
            chunk_size=4,
            engine_id=engine_id,
        )
        client = LMCacheAsyncLookupClient(config, metadata)
        assert client.lookup_cache("request") == -1
        assert client.submit_lookup([1, 2, 3, 4], "request")
        wait_for_file(tmp_path / "events", process)
        assert client.abandon_pending_legacy_lookup("request")
        client.clear_lookup_status("request")
        (tmp_path / "release").write_text("ready")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with client.lock:
                retired = "request" not in client.reqs_status
            if retired:
                break
            time.sleep(0.01)
        assert retired, "late response did not trigger automatic cleanup"
        assert client.lookup_cache("request") == -1
        assert client.submit_lookup([1, 2, 3, 4], "request")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            events = (tmp_path / "events").read_text().splitlines()
            if len(events) >= 3:
                break
            time.sleep(0.01)
        assert events[:3] == ["query", "cleanup", "query"]
    finally:
        if client is not None:
            client.close()
        if process.stdin and process.poll() is None:
            process.stdin.write(b"\n")
            process.stdin.flush()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=5)
        if process.stdin:
            process.stdin.close()
        worker_stderr = (
            process.stderr.read().decode(errors="replace") if process.stderr else ""
        )
        if process.stderr:
            process.stderr.close()
    assert process.returncode == 0, worker_stderr


def test_two_worker_failure_cleans_both_over_real_ipc(tmp_path):
    engine_id = "pr35_fail_" + uuid.uuid4().hex[:12]
    context = zmq.Context()
    pull = context.socket(zmq.PULL)
    pull.bind("ipc://" + get_zmq_rpc_path_lmcache(engine_id, "lookup_scheduler", 0, 0))
    pushes = []
    workers = []
    worker_errors = []
    worker_code = (
        WORKER.replace(
            "engine_id, directory = sys.argv[1:]",
            "engine_id, directory, rank = sys.argv[1:]; rank = int(rank)",
        )
        .replace("worker_id=0", "worker_id=rank")
        .replace(
            "        self.server.send_response_to_scheduler("
            "lookup_id, 8, 'lookup', epoch)\n"
            "        self.server.send_response_to_scheduler("
            "lookup_id, 8, 'preloaded', epoch)",
            "        if rank == 0:\n"
            "            self.server.send_response_to_scheduler("
            "lookup_id, 0, 'failed', epoch)\n"
            "        else:\n"
            "            self.server.send_response_to_scheduler("
            "lookup_id, 8, 'lookup', epoch)",
        )
    )
    try:
        for rank in range(2):
            directory = tmp_path / str(rank)
            directory.mkdir()
            push = context.socket(zmq.PUSH)
            push.connect(
                "ipc://" + get_zmq_rpc_path_lmcache(engine_id, "lookup_worker", 0, rank)
            )
            pushes.append(push)
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-c",
                    worker_code,
                    engine_id,
                    str(directory),
                    str(rank),
                ],
                cwd=Path.cwd(),
                env=os.environ.copy(),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            workers.append(proc)
        for rank, proc in enumerate(workers):
            wait_for_file(tmp_path / str(rank) / "ready", proc)
        client = LMCacheAsyncLookupClient.__new__(LMCacheAsyncLookupClient)
        client.tier_admission = TierAdmission()
        client._tier_epoch = {}
        client._tier_parts = {}
        client.lock = threading.Lock()
        client.world_size = 2
        client.push_sockets = pushes
        client.token_database = type(
            "Tokens",
            (),
            {"process_tokens": lambda self, tokens, make_key: [(0, 4, 123)]},
        )()
        impl = make_impl(client)
        req = request("request")
        assert impl.get_num_new_matched_tokens(req, 0) is None
        epoch = client.tier_admission.generation("request")
        for _ in range(2):
            assert pull.poll(5000, zmq.POLLIN)
            response = msgspec.msgpack.decode(pull.recv(), type=LookupResponseMsg)
            client._collect_tier_response(response)
        assert client.lookup_phase("request") == "failed"
        assert impl.get_num_new_matched_tokens(req, 0) == 0
        for rank, proc in enumerate(workers):
            directory = tmp_path / str(rank)
            wait_for_file(directory / "cleanup", proc)
            assert (directory / "cleanup").read_text().splitlines() == [
                f"request:{epoch}"
            ]
        for _ in range(2):
            assert pull.poll(5000, zmq.POLLIN)
            ack = msgspec.msgpack.decode(pull.recv(), type=LookupCleanupAckMsg)
            client._collect_cleanup_ack(ack)
        assert not client._tier_cleanup_pending
    finally:
        for proc in workers:
            if proc.stdin and proc.poll() is None:
                try:
                    proc.stdin.write(b"\n")
                    proc.stdin.flush()
                except BrokenPipeError:
                    pass
        for proc in workers:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=5)
            if proc.stdin:
                proc.stdin.close()
            if proc.stderr:
                worker_errors.append(proc.stderr.read().decode(errors="replace"))
                proc.stderr.close()
        for push in pushes:
            push.close(linger=0)
        pull.close(linger=0)
        context.term()
    assert all(proc.returncode == 0 for proc in workers), worker_errors


@pytest.mark.parametrize("mode", ["lost_ack", "cleanup_rejected"])
def test_cleanup_ack_loss_retries_over_real_ipc(tmp_path, mode):
    engine_id = "pr35_ack_" + uuid.uuid4().hex[:12]
    context = zmq.Context()
    pull = context.socket(zmq.PULL)
    push = context.socket(zmq.PUSH)
    pull.bind("ipc://" + get_zmq_rpc_path_lmcache(engine_id, "lookup_scheduler", 0, 0))
    push.connect("ipc://" + get_zmq_rpc_path_lmcache(engine_id, "lookup_worker", 0, 0))
    if mode == "lost_ack":
        worker_code = ("import msgspec\n" + WORKER).replace(
            "engine.server = server\n(directory / 'ready').write_text('ready')",
            """engine.server = server
original_push = server.push_socket
class DropFirstAck:
    def __init__(self):
        self.dropped = False
    def send(self, payload, **kwargs):
        decoded = msgspec.msgpack.decode(payload)
        if decoded.get('type') == 'LookupCleanupAckMsg' and not self.dropped:
            self.dropped = True
            (directory / 'ack_dropped').write_text('dropped')
            return None
        return original_push.send(payload, **kwargs)
server.push_socket = DropFirstAck()
(directory / 'ready').write_text('ready')""",
        )
    else:
        original = (
            "    def cleanup_memory_objs(self, lookup_id, epoch=0):\n"
            "        with (directory / 'cleanup').open('a') as f:\n"
            "            f.write(f'{lookup_id}:{epoch}\\n')"
        )
        replacement = (
            original
            + """
        if not (directory / 'ack_dropped').exists():
            (directory / 'ack_dropped').write_text('rejected')
            return False
        return True"""
        )
        worker_code = WORKER.replace(original, replacement)
        assert worker_code != WORKER
    proc = subprocess.Popen(
        [sys.executable, "-u", "-c", worker_code, engine_id, str(tmp_path)],
        cwd=Path.cwd(),
        env=os.environ.copy(),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    error = ""
    try:
        wait_for_file(tmp_path / "ready", proc)
        client = LMCacheAsyncLookupClient.__new__(LMCacheAsyncLookupClient)
        client.tier_admission = TierAdmission()
        client._tier_epoch = {}
        client._tier_parts = {}
        client.lock = threading.Lock()
        client.world_size = 1
        client.push_sockets = [push]
        client.token_database = type(
            "Tokens",
            (),
            {"process_tokens": lambda self, tokens, make_key: [(0, 4, 123)]},
        )()
        assert client.submit_lookup([1, 2, 3, 4], "request")
        epoch = client._tier_epoch["request"]
        for _ in range(2):
            assert pull.poll(5000, zmq.POLLIN)
            response = msgspec.msgpack.decode(pull.recv(), type=LookupResponseMsg)
            client._collect_tier_response(response)
        client.cancel_lookup("request")
        wait_for_file(tmp_path / "ack_dropped", proc)
        assert client._tier_cleanup_pending == {("request", epoch): {0}}
        client._retry_tier_cleanups(force=True)
        assert pull.poll(5000, zmq.POLLIN)
        ack = msgspec.msgpack.decode(pull.recv(), type=LookupCleanupAckMsg)
        client._collect_cleanup_ack(ack)
        assert not client._tier_cleanup_pending
        assert (tmp_path / "cleanup").read_text().splitlines() == [
            f"request:{epoch}",
            f"request:{epoch}",
        ]
    finally:
        if proc.stdin and proc.poll() is None:
            try:
                proc.stdin.write(b"\n")
                proc.stdin.flush()
            except BrokenPipeError:
                pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=5)
        if proc.stdin:
            proc.stdin.close()
        if proc.stderr:
            error = proc.stderr.read().decode(errors="replace")
            proc.stderr.close()
        push.close(linger=0)
        pull.close(linger=0)
        context.term()
    assert proc.returncode == 0, error


@pytest.mark.parametrize("legacy", [False, True])
def test_split_duplicate_response_does_not_replace_other_worker_over_ipc(
    tmp_path, legacy
):
    engine_id = "pr35_" + uuid.uuid4().hex[:12]
    context = zmq.Context()
    pull = context.socket(zmq.PULL)
    pull.bind("ipc://" + get_zmq_rpc_path_lmcache(engine_id, "lookup_scheduler", 0, 0))
    pushes, workers = [], []
    worker_code = WORKER.replace("import os, sys", "import os, sys, time")
    worker_code = worker_code.replace(
        "engine_id, directory = sys.argv[1:]",
        "engine_id, directory, rank = sys.argv[1:]",
    ).replace("worker_id=0", "worker_id=int(rank)")
    worker_code = worker_code.replace(
        "        self.server.send_response_to_scheduler(lookup_id, 8, 'lookup', epoch)",
        "        if int(rank) == 1:\n"
        "            while not (directory.parent / 'allow-rank1').exists():\n"
        "                time.sleep(0.01)\n"
        "        self.server.send_response_to_scheduler(lookup_id, 8, 'lookup', epoch)",
    )
    if legacy:
        worker_code = worker_code.replace(
            "self.server.send_response_to_scheduler(lookup_id, 8, 'lookup', epoch)",
            "self.server.send_response_to_scheduler(lookup_id, 8)",
        ).replace(
            "        self.server.send_response_to_scheduler("
            "lookup_id, 8, 'preloaded', epoch)\n",
            "",
        )
    try:
        for rank in range(2):
            directory = tmp_path / str(rank)
            directory.mkdir()
            push = context.socket(zmq.PUSH)
            push.connect(
                "ipc://" + get_zmq_rpc_path_lmcache(engine_id, "lookup_worker", 0, rank)
            )
            pushes.append(push)
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-c",
                    worker_code,
                    engine_id,
                    str(directory),
                    str(rank),
                ],
                cwd=Path.cwd(),
                env=os.environ.copy(),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            workers.append(proc)
        for rank, proc in enumerate(workers):
            wait_for_file(tmp_path / str(rank) / "ready", proc)
        client = LMCacheAsyncLookupClient.__new__(LMCacheAsyncLookupClient)
        client.tier_admission = None if legacy else TierAdmission()
        client._tier_epoch = {}
        client._tier_parts = {}
        client.reqs_status = {}
        client.first_lookup_time = {}
        client.res_for_each_worker = {}
        client.aborted_lookups = set()
        client.lock = threading.Lock()
        client.world_size = 2
        client.push_sockets = pushes
        client.token_database = SimpleNamespace(
            process_tokens=lambda _tokens, make_key: [(0, 4, 123)]
        )
        assert client.submit_lookup([1, 2, 3, 4], "request")
        assert pull.poll(5000, zmq.POLLIN)
        first = msgspec.msgpack.decode(pull.recv(), type=LookupResponseMsg)
        assert first.worker_id == 0 and first.kind == ("" if legacy else "lookup")
        collect = (
            client._collect_legacy_response if legacy else client._collect_tier_response
        )
        collect(first)
        collect(first)
        if legacy:
            assert client.reqs_status["request"] is None
        else:
            assert client.lookup_phase("request") == "pending"
        (tmp_path / "allow-rank1").write_text("go")
        for _ in range(1 if legacy else 3):
            assert pull.poll(5000, zmq.POLLIN)
            collect(msgspec.msgpack.decode(pull.recv(), type=LookupResponseMsg))
        if legacy:
            assert client.reqs_status["request"] == 8
        else:
            assert client.lookup_phase("request") == "ready"
            assert client.preloaded_tokens("request") == 8
        client.clear_lookup_status("request")
        assert not client._tier_parts and not getattr(client, "_tier_completed", set())
        assert not getattr(client, "_legacy_worker_responses", {})
    finally:
        for proc in workers:
            if proc.stdin and proc.poll() is None:
                try:
                    proc.stdin.write(b"\n")
                    proc.stdin.flush()
                except BrokenPipeError:
                    pass
        for proc in workers:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            if proc.stderr:
                proc.stderr.close()
        for push in pushes:
            push.close(linger=0)
        pull.close(linger=0)
        context.term()
