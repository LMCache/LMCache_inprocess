# SPDX-License-Identifier: Apache-2.0
import threading

import pytest
import torch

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
