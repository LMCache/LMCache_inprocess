# SPDX-License-Identifier: Apache-2.0
# Standard
import asyncio
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.v1.storage_backend.pd_backend import PDBackend
from lmcache.inprocess.v1.storage_backend.pd_backend_async import PDBackendAsync
from tests.inprocess.utils import create_test_memory_obj


@pytest.mark.parametrize("backend_type", [PDBackend, PDBackendAsync])
@pytest.mark.parametrize("borrowed", [False, True])
def test_pd_remove_with_and_without_borrowed_reference(backend_type, borrowed):
    obj = create_test_memory_obj(shape=torch.Size([2, 4, 1, 1]))
    backend = backend_type.__new__(backend_type)
    backend.data_lock = threading.Lock()
    backend.data = {"k": obj}
    if backend_type is PDBackendAsync:
        backend._get_free_chunks = lambda: 0
    if borrowed:
        obj.ref_count_up()
    assert backend.pin("k")
    assert backend.unpin("k")
    assert obj.metadata.pin_count == 0

    assert backend.remove("k")
    if backend_type is PDBackend:
        assert obj.get_ref_count() == (2 if borrowed else 1)
        assert ("k" in backend.data) is borrowed
    else:
        assert obj.get_ref_count() == (1 if borrowed else 0)
        assert ("k" in backend.data) is borrowed
    # Test teardown directly releases remaining references. The dictionary is
    # test-local and does not emulate PD's transport or producer ownership.
    backend.data.clear()
    while obj.get_ref_count():
        obj.ref_count_down()


def test_async_pd_remove_before_last_borrow_can_leave_dictionary_entry():
    obj = create_test_memory_obj(shape=torch.Size([2, 4, 1, 1]))
    obj.ref_count_up()
    backend = PDBackendAsync.__new__(PDBackendAsync)
    backend.data_lock = threading.Lock()
    backend.data = {"k": obj}
    backend._get_free_chunks = lambda: 0
    assert backend.remove("k")
    assert obj.get_ref_count() == 1 and backend.data["k"] is obj
    obj.ref_count_down()
    assert obj.get_ref_count() == 0 and backend.data["k"] is obj
    backend.data.clear()


@pytest.mark.parametrize("backend_type", [PDBackend, PDBackendAsync])
@pytest.mark.parametrize("borrowed", [False, True])
def test_identity_removal_detaches_once_and_preserves_borrow(backend_type, borrowed):
    obj = create_test_memory_obj(shape=torch.Size([2, 4, 1, 1]))
    backend = backend_type.__new__(backend_type)
    backend.data_lock = threading.Lock()
    backend.data = {"k": obj}
    if borrowed:
        obj.ref_count_up()
    assert backend.remove_if_owned("k", obj)
    assert "k" not in backend.data
    assert obj.get_ref_count() == (1 if borrowed else 0)
    assert not backend.remove_if_owned("k", obj)
    if borrowed:
        assert obj.tensor is not None
        obj.ref_count_down()
    assert obj.get_ref_count() == 0


@pytest.mark.parametrize("backend_type", [PDBackend, PDBackendAsync])
def test_identity_removal_does_not_touch_replacement(backend_type):
    old = create_test_memory_obj(shape=torch.Size([2, 4, 1, 1]))
    new = create_test_memory_obj(shape=torch.Size([2, 4, 1, 1]))
    backend = backend_type.__new__(backend_type)
    backend.data_lock = threading.Lock()
    backend.data = {"k": new}
    assert not backend.remove_if_owned("k", old)
    assert backend.data["k"] is new
    assert old.get_ref_count() == new.get_ref_count() == 1
    backend.data.clear()
    old.ref_count_down()
    new.ref_count_down()


@pytest.mark.parametrize("backend_type", [PDBackend, PDBackendAsync])
def test_concurrent_identity_removal_releases_owner_once(backend_type):
    obj = create_test_memory_obj(shape=torch.Size([2, 4, 1, 1]))
    backend = backend_type.__new__(backend_type)
    backend.data_lock = threading.Lock()
    backend.data = {"k": obj}
    barrier = threading.Barrier(2)
    results = []

    def remove():
        barrier.wait(timeout=5)
        results.append(backend.remove_if_owned("k", obj))

    threads = [threading.Thread(target=remove) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()
    assert sorted(results) == [False, True]
    assert obj.get_ref_count() == 0 and "k" not in backend.data


def test_async_identity_removal_notifies_waiter_when_memory_is_freed():
    obj = create_test_memory_obj(shape=torch.Size([2, 4, 1, 1]))
    backend = PDBackendAsync.__new__(PDBackendAsync)
    backend.data_lock = threading.Lock()
    backend.data = {"k": obj}
    backend._alloc_freed_condition = asyncio.Condition()
    backend._recv_loop = asyncio.new_event_loop()
    ready, notified = threading.Event(), threading.Event()

    async def waiter():
        async with backend._alloc_freed_condition:
            ready.set()
            await backend._alloc_freed_condition.wait()
            notified.set()

    thread = threading.Thread(target=backend._recv_loop.run_forever, daemon=True)
    thread.start()
    try:
        future = asyncio.run_coroutine_threadsafe(waiter(), backend._recv_loop)
        assert ready.wait(5)
        assert backend.remove_if_owned("k", obj)
        assert notified.wait(5)
        future.result(timeout=5)
        assert obj.get_ref_count() == 0
    finally:
        backend._recv_loop.call_soon_threadsafe(backend._recv_loop.stop)
        thread.join(timeout=5)
        backend._recv_loop.close()
