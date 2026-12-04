# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lmcache.inprocess.integration.vllm.vllm_v1_adapter import LMCacheConnectorV1Impl
from lmcache.inprocess.integration.vllm import vllm_v1_adapter as adapter_module
from lmcache.inprocess.v1 import config as config_module
from lmcache.inprocess.v1.lookup_client.factory import LookupClientFactory


def config(**kwargs):
    values = dict(
        split_metadata_lookup=True,
        enable_async_loading=True,
        enable_scheduler_bypass_lookup=False,
        enable_chunk_statistics=False,
        hit_miss_ratio=None,
        external_lookup_client=None,
    )
    values.update(kwargs)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    "option,value",
    [
        ("enable_scheduler_bypass_lookup", True),
        ("enable_chunk_statistics", True),
        ("hit_miss_ratio", 0.5),
        ("external_lookup_client", "plugin"),
    ],
)
def test_split_rejects_unsupported_lookup_client_before_creation(option, value):
    cfg = config(**{option: value})
    with pytest.raises(ValueError, match="split_metadata_lookup"):
        LookupClientFactory.create_lookup_client(cfg, MagicMock())
    with pytest.raises(ValueError, match="split_metadata_lookup"):
        config_module.validate_split_lookup_config(cfg)
    with pytest.raises(ValueError, match="split_metadata_lookup"):
        LookupClientFactory.create_lookup_server(
            SimpleNamespace(config=cfg), MagicMock()
        )


@pytest.mark.parametrize("flags", [(False, True), (True, False), (False, False)])
def test_legacy_config_does_not_reject_wrappers(flags):
    config_module.validate_split_lookup_config(
        config(
            split_metadata_lookup=flags[0],
            enable_async_loading=flags[1],
            enable_chunk_statistics=True,
            hit_miss_ratio=0.5,
        )
    )


def test_scheduler_rejects_incomplete_client_capabilities():
    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    connector._manager = SimpleNamespace(
        lookup_client=SimpleNamespace(lookup_phase=lambda _: "pending")
    )
    with pytest.raises(ValueError, match="compatible lookup client"):
        connector._validate_split_lookup_client()


def test_scheduler_accepts_client_with_all_split_capabilities():
    methods = (
        "lookup_phase",
        "lookup_offered_at",
        "preloaded_tokens",
        "submit_lookup",
        "cancel_lookup",
    )
    admission = SimpleNamespace(
        **{
            name: MagicMock()
            for name in (
                "inflight",
                "queued",
                "phase",
                "retire",
                "has_ready",
                "generation",
            )
        }
    )
    client = SimpleNamespace(
        tier_admission=admission, **{name: MagicMock() for name in methods}
    )
    connector = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    connector._manager = SimpleNamespace(lookup_client=client)
    connector._validate_split_lookup_client()


def test_incompatible_scheduler_client_closes_manager_before_start(monkeypatch):
    cfg = config_module.LMCacheEngineConfig.from_defaults(
        split_metadata_lookup=True, enable_async_loading=True
    )
    manager = SimpleNamespace(
        lookup_client=SimpleNamespace(),
        stop_services=MagicMock(),
        start_services=MagicMock(),
    )
    monkeypatch.setattr(adapter_module, "lmcache_get_or_create_config", lambda: cfg)
    monkeypatch.setattr(adapter_module, "print_banner_once", lambda *_: None)
    monkeypatch.setattr(adapter_module, "VllmServiceFactory", lambda *_: object())
    monkeypatch.setattr(adapter_module, "LMCacheManager", lambda *_, **__: manager)
    monkeypatch.setattr(LMCacheConnectorV1Impl, "_apply_extra_config", lambda *_: None)
    vllm_config = SimpleNamespace(
        device_config=SimpleNamespace(device="cpu"),
        kv_transfer_config=SimpleNamespace(kv_role="kv_both"),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    with pytest.raises(ValueError, match="compatible lookup client"):
        LMCacheConnectorV1Impl(
            vllm_config, adapter_module.KVConnectorRole.SCHEDULER, object()
        )
    manager.stop_services.assert_called_once()
    manager.start_services.assert_not_called()
