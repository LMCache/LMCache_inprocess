# SPDX-License-Identifier: Apache-2.0
"""S3 repeat retrieval over a local HTTP endpoint using the real CRT client."""

# Standard
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from unittest.mock import MagicMock
from urllib.parse import unquote
import copy
import threading

# Third Party
import pytest

pytest.importorskip("awscrt")

# First Party
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from lmcache.inprocess.v1.event_manager import EventStatus, EventType
from lmcache.inprocess.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.v1.memory_allocators.ad_hoc_memory_allocator import AdHocMemoryAllocator
from tests.inprocess.integration.vllm.test_retrieve_pin_ownership import CHUNK_SIZE

pytest_plugins = ["tests.inprocess.integration.vllm.test_retrieve_pin_ownership"]


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_s3_repeat_engine_over_local_http(cache_case, monkeypatch, split, missing):
    payloads = [
        bytes([61 + i]) * len(obj.byte_array)
        for i, obj in enumerate(cache_case.memory_objs[:2])
    ]
    paths = {
        "/" + key.to_string().replace("/", "_"): payload
        for key, payload in zip(
            cache_case.keys[: 1 if missing else 2], payloads, strict=False
        )
    }

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def respond(self):
            body = paths.get(unquote(self.path))
            if body is None:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            requested = self.headers.get("Range")
            if requested:
                first, last = requested.removeprefix("bytes=").split("-")
                first = int(first)
                last = min(int(last) if last else len(body) - 1, len(body) - 1)
                data = body[first : last + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {first}-{last}/{len(body)}")
            else:
                data = body
                self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("ETag", '"test"')
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(data)

        def do_HEAD(self):
            self.respond()

        def do_GET(self):
            self.respond()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    original = cache_case.engine
    config = copy.copy(original.config)
    config.enable_async_loading = True
    config.split_metadata_lookup = split
    config.remote_url = f"s3://127.0.0.1:{server.server_port}"
    config.extra_config = {
        "s3_region": "us-east-1",
        "disable_tls": True,
        "s3_prefer_http2": False,
        "s3_num_io_threads": 1,
        "aws_access_key_id": "local",
        "aws_secret_access_key": "local",
    }
    monkeypatch.setattr(
        LocalCPUBackend,
        "initialize_allocator",
        lambda self, config, metadata: AdHocMemoryAllocator(device="cpu"),
    )
    engine = None
    try:
        engine = LMCacheEngine(
            config,
            original.metadata,
            original.token_database,
            cache_case.connector,
            MagicMock(),
            MagicMock(),
        )
        engine.post_init(async_lookup_server=MagicMock())
        assert engine._repeat_retrieval_leases is not None
        manager = engine.storage_manager
        allocated = []
        allocate = manager.local_cpu_backend.allocate

        def record(*args, **kwargs):
            obj = allocate(*args, **kwargs)
            if obj is not None:
                allocated.append(obj)
            return obj

        monkeypatch.setattr(manager.local_cpu_backend, "allocate", record)
        copies = []
        cache_case.connector.batched_to_gpu.side_effect = (
            lambda objs, *_a, **_kw: copies.append(
                [bytes(obj.byte_array) for obj in objs]
            )
        )
        epoch = 9 if split else 0
        engine.async_lookup_and_prefetch(
            "A",
            tokens=cache_case.tokens[: 2 * CHUNK_SIZE],
            search_range=["RemoteBackend"],
            pin=True,
            epoch=epoch,
        )
        for _ in range(500):
            if (
                engine.event_manager.get_event_status(EventType.LOADING, "A")
                == EventStatus.DONE
            ):
                break
            threading.Event().wait(0.01)
        assert (
            engine.event_manager.get_event_status(EventType.LOADING, "A")
            == EventStatus.DONE
        )
        hits = 1 if missing else 2
        for _ in range(2):
            mask = engine.retrieve(
                cache_case.tokens[: 2 * CHUNK_SIZE], req_id="A", lookup_epoch=epoch
            )
            assert mask.tolist() == [True] * (hits * CHUNK_SIZE) + [False] * (
                (2 - hits) * CHUNK_SIZE
            )
        assert copies == [payloads[:hits], payloads[:hits]]
        engine.lookup_unpin("A", epoch=epoch)
        assert len(allocated) == hits
        assert all(
            obj.get_ref_count() == 0 and obj.metadata.pin_count == 0
            for obj in allocated
        )
    finally:
        if engine is not None:
            engine.close()
        server.shutdown()
        server.server_close()
        thread.join(5)
