# SPDX-License-Identifier: Apache-2.0
"""MooncakestoreConnector.batched_get_non_blocking() goes through batched_get().

No Mooncake build needed: the connector is created without __init__ and
batched_get() or the store is stubbed.
"""

# Standard
from unittest.mock import MagicMock
import asyncio
import threading

# First Party
from lmcache.inprocess.v1.storage_backend.connector.mooncakestore_connector import (
    MooncakestoreConnector,
)
from lmcache.v1.memory_management import MemoryObj


def _connector(results):
    conn = object.__new__(MooncakestoreConnector)
    calls = []

    async def batched_get(keys):
        calls.append(list(keys))
        return results

    conn.batched_get = batched_get
    return conn, calls


def _obj():
    return MagicMock(spec=MemoryObj)


def test_one_batched_get_and_full_hit():
    objs = [_obj(), _obj(), _obj()]
    conn, calls = _connector(objs)
    keys = ["k0", "k1", "k2"]
    got = asyncio.run(conn.batched_get_non_blocking("lookup", keys))
    assert got == objs
    assert calls == [keys]
    for o in objs:
        o.ref_count_down.assert_not_called()


def test_prefix_until_first_miss_and_rest_released():
    a, b, c = _obj(), _obj(), _obj()
    conn, _ = _connector([a, b, None, c])
    got = asyncio.run(conn.batched_get_non_blocking("lookup", ["k0", "k1", "k2", "k3"]))
    assert got == [a, b]
    c.ref_count_down.assert_called_once()
    a.ref_count_down.assert_not_called()


def test_first_key_missing_returns_empty():
    b = _obj()
    conn, _ = _connector([None, b])
    got = asyncio.run(conn.batched_get_non_blocking("lookup", ["k0", "k1"]))
    assert got == []
    b.ref_count_down.assert_called_once()


CHUNK_BYTES = 64


class _FakeStore:
    """batch_get_into() returns ``codes``; blocks on ``gate`` first if given."""

    def __init__(self, codes, gate=None):
        self.codes = codes
        self.gate = gate
        self.started = threading.Event()

    def batch_get_into(self, key_strs, buffer_ptrs, buffer_sizes):
        self.started.set()
        if self.gate is not None:
            self.gate.wait()
        if isinstance(self.codes, Exception):
            raise self.codes
        return self.codes


def _real_connector(store):
    """A connector on the batch_get_into path, with a fake store and allocator."""
    conn = object.__new__(MooncakestoreConnector)
    conn.store = store
    conn.save_chunk_meta = False
    conn.meta_shapes = [(1,)]
    conn.meta_dtypes = ["uint8"]
    conn.meta_fmt = "fmt"
    conn.full_chunk_size_bytes = CHUNK_BYTES
    conn.single_token_size = 1
    allocated = []

    def allocate(shapes, dtypes, fmt):
        obj = _obj()
        obj.data_ptr = 0
        obj.get_size.return_value = CHUNK_BYTES
        allocated.append(obj)
        return obj

    conn.local_cpu_backend = MagicMock()
    conn.local_cpu_backend.allocate.side_effect = allocate
    return conn, allocated


def _key(name):
    key = MagicMock()
    key.to_string.return_value = name
    return key


def test_real_get_returns_prefix_and_releases_the_rest():
    # k2 fails in the store: k0, k1 are returned, k2 and k3 released once
    conn, allocated = _real_connector(_FakeStore([CHUNK_BYTES, CHUNK_BYTES, -1, 64]))
    keys = [_key(f"k{i}") for i in range(4)]
    got = asyncio.run(conn.batched_get_non_blocking("lookup", keys))
    assert got == allocated[:2]
    for obj in allocated[:2]:
        obj.ref_count_down.assert_not_called()
    for obj in allocated[2:]:
        obj.ref_count_down.assert_called_once()


def test_timeout_releases_buffers_after_the_read_finishes():
    gate = threading.Event()
    store = _FakeStore([CHUNK_BYTES] * 3, gate=gate)
    conn, allocated = _real_connector(store)
    keys = [_key(f"k{i}") for i in range(3)]

    async def run():
        try:
            await asyncio.wait_for(conn.batched_get_non_blocking("lookup", keys), 0.05)
        except asyncio.TimeoutError:
            pass
        else:
            raise AssertionError("expected a timeout")
        assert store.started.is_set()
        # The read still holds the buffers: nothing is released yet
        for obj in allocated:
            obj.ref_count_down.assert_not_called()
        gate.set()
        for _ in range(200):
            if all(obj.ref_count_down.called for obj in allocated):
                break
            await asyncio.sleep(0.01)

    try:
        asyncio.run(run())
    finally:
        gate.set()
    assert len(allocated) == 3
    for obj in allocated:
        obj.ref_count_down.assert_called_once()


def test_timeout_releases_buffers_when_the_read_then_fails():
    gate = threading.Event()
    store = _FakeStore(RuntimeError("store down"), gate=gate)
    conn, allocated = _real_connector(store)

    async def run():
        try:
            await asyncio.wait_for(
                conn.batched_get_non_blocking("lookup", [_key("k0")]), 0.05
            )
        except asyncio.TimeoutError:
            pass
        gate.set()
        for _ in range(200):
            if allocated[0].ref_count_down.called:
                break
            await asyncio.sleep(0.01)

    try:
        asyncio.run(run())
    finally:
        gate.set()
    allocated[0].ref_count_down.assert_called_once()
