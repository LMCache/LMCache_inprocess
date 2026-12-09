# SPDX-License-Identifier: Apache-2.0
"""RemoteBackend connects to the "{rank}" instance of remote_url."""

# Standard
from typing import Any, Optional
from unittest import mock
import asyncio

# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.v1.config import LMCacheEngineConfig
from lmcache.inprocess.v1.metadata import LMCacheMetadata
from lmcache.inprocess.v1.storage_backend import remote_backend as remote_backend_mod
from lmcache.inprocess.v1.storage_backend.remote_backend import RemoteBackend

PER_RANK_URL = "resp://valkey-{rank}.ns.svc.cluster.local:6379"


def _backend(
    remote_url: str,
    worker_id: int,
    world_size: int = 4,
    use_mla: bool = False,
    extra_config: Optional[dict[str, Any]] = None,
) -> tuple[RemoteBackend, mock.MagicMock]:
    """Build a RemoteBackend whose connector is a mock.

    Returns the backend and the patched CreateConnector, whose calls carry the
    URL of every connection attempt.
    """
    config = LMCacheEngineConfig.from_defaults(
        chunk_size=256,
        remote_url=remote_url,
        remote_serde="naive",
        extra_config=extra_config,
    )
    metadata = LMCacheMetadata(
        model_name="test-model",
        kv_dtype=torch.float16,
        kv_shape=(32, 1 if use_mla else 2, 256, 8, 128),
        use_mla=use_mla,
        world_size=world_size,
        local_world_size=world_size,
        worker_id=worker_id,
        local_worker_id=worker_id,
    )
    loop = asyncio.new_event_loop()
    try:
        with mock.patch.object(remote_backend_mod, "CreateConnector") as create:
            backend = RemoteBackend(
                config=config, metadata=metadata, loop=loop, local_cpu_backend=None
            )
            # Lose the connection and reconnect.
            backend.connection = None
            backend.init_connection()
    finally:
        loop.close()
    return backend, create


def _connected_urls(create: mock.MagicMock) -> list[str]:
    return [call.args[0] for call in create.call_args_list]


def test_rank_substituted_on_connect_and_reconnect() -> None:
    backend, create = _backend(PER_RANK_URL, worker_id=3)
    url = "resp://valkey-3.ns.svc.cluster.local:6379"
    assert backend.remote_url == url
    assert _connected_urls(create) == [url, url]


def test_url_without_placeholder_unchanged() -> None:
    backend, create = _backend("resp://valkey:6379", worker_id=3)
    assert backend.remote_url == "resp://valkey:6379"
    assert _connected_urls(create) == ["resp://valkey:6379"] * 2


def test_mla_non_zero_worker_uses_its_own_instance_when_it_stores() -> None:
    backend, create = _backend(
        PER_RANK_URL,
        worker_id=1,
        world_size=2,
        use_mla=True,
        extra_config={"remote_enable_mla_worker_id_as0": False},
    )
    assert not backend._mla_worker_id_as0_mode
    assert _connected_urls(create) == ["resp://valkey-1.ns.svc.cluster.local:6379"] * 2


@pytest.mark.parametrize("worker_id", [0, 1])
def test_mla_worker_id_as0_mode_uses_the_instance_of_worker_0(worker_id: int) -> None:
    # In this mode workers other than 0 do not put and read the chunks of
    # worker 0, so they must read from the instance worker 0 writes to.
    backend, create = _backend(
        PER_RANK_URL, worker_id=worker_id, world_size=2, use_mla=True
    )
    assert bool(backend._mla_worker_id_as0_mode) == (worker_id != 0)
    assert _connected_urls(create) == ["resp://valkey-0.ns.svc.cluster.local:6379"] * 2
