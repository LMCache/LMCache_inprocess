# SPDX-License-Identifier: Apache-2.0
"""The MLA first-rank broadcast must use the KV-cache device, not worker_id."""

# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from tests.inprocess.utils import create_test_memory_obj
import lmcache.inprocess.v1.cache_engine as cache_engine_module

# Under vLLM DP every engine has worker_id 0; the KV cache is on local_worker_id.
WORKER_ID = 0
LOCAL_WORKER_ID = 3


def _engine(is_first_rank: bool) -> LMCacheEngine:
    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine.metadata = SimpleNamespace(
        is_first_rank=lambda: is_first_rank,
        first_rank=0,
        worker_id=WORKER_ID,
        local_worker_id=LOCAL_WORKER_ID,
    )
    engine.broadcast_fn = MagicMock()
    engine.broadcast_object_fn = MagicMock()
    return engine


@pytest.fixture(autouse=True)
def _device_reset_by_backend_init(monkeypatch: pytest.MonkeyPatch) -> None:
    """Model a PD/NIXL backend that called set_device(cuda:worker_id) during init."""
    device = MagicMock()
    device.current_device.return_value = WORKER_ID
    monkeypatch.setattr(cache_engine_module, "torch_dev", device)
    monkeypatch.setattr(cache_engine_module, "torch_device_type", "cuda")


def test_first_rank_copies_to_kv_cache_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cache_engine_module, "TensorMemoryObj", lambda **kw: kw)
    engine = _engine(is_first_rank=True)
    raw = MagicMock()
    memory_obj = SimpleNamespace(
        metadata=create_test_memory_obj().metadata, raw_tensor=raw
    )

    engine._broadcast_or_receive_memory_objs([(None, memory_obj, 0, 4)], None)

    raw.to.assert_called_once_with(f"cuda:{LOCAL_WORKER_ID}")


def test_other_rank_receives_on_kv_cache_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = create_test_memory_obj().metadata.to_dict()
    devices = []
    real_empty = torch.empty

    def recording_empty(size, dtype=None, device=None):
        devices.append(device)
        return real_empty(size, dtype=dtype)

    monkeypatch.setattr(cache_engine_module.torch, "empty", recording_empty)
    engine = _engine(is_first_rank=False)
    engine.broadcast_object_fn.side_effect = [1, (0, 4, metadata)]

    engine._broadcast_or_receive_memory_objs([], torch.zeros(8, dtype=torch.bool))

    assert devices == [f"cuda:{LOCAL_WORKER_ID}"]
