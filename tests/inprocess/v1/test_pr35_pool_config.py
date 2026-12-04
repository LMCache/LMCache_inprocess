# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1.config import LMCacheEngineConfig
from lmcache.inprocess.v1.storage_backend import local_cpu_backend as cpu


def test_preload_pool_config_defaults_and_explicit_value():
    assert LMCacheEngineConfig.from_defaults().preload_pool_size == 0.0
    assert (
        LMCacheEngineConfig.from_defaults(preload_pool_size=12.0).preload_pool_size
        == 12.0
    )


@pytest.mark.parametrize("preload,expected", [(0.0, [20.0]), (12.0, [12.0, 8.0])])
def test_preload_pool_is_explicit(monkeypatch, preload, expected):
    config = LMCacheEngineConfig.from_defaults(
        max_local_cpu_size=20.0,
        local_cpu=True,
        enable_async_loading=True,
        split_metadata_lookup=True,
    )
    config.preload_pool_size = preload
    backend = object.__new__(cpu.LocalCPUBackend)
    backend._split_pools = False
    backend.preload_allocator = None
    monkeypatch.setattr(
        cpu.LocalCPUBackend, "_calculate_effective_cpu_size", lambda *a: 20
    )
    monkeypatch.setattr(
        cpu.LocalCPUBackend, "_resolve_local_cpu_allocator_alignment", lambda *a: None
    )
    monkeypatch.setattr(cpu.NUMADetector, "get_numa_mapping", lambda _: None)
    sizes = []
    monkeypatch.setattr(
        cpu,
        "MixedMemoryAllocator",
        lambda size, **kwargs: sizes.append(size / 1024**3) or object(),
    )
    backend.initialize_allocator(config)
    assert sizes == expected
    assert backend._split_pools is bool(preload)


@pytest.mark.parametrize("preload", [-1.0, float("inf"), float("nan"), 20.0, 21.0])
def test_invalid_preload_pool_size_rejected(monkeypatch, preload):
    config = LMCacheEngineConfig.from_defaults(
        max_local_cpu_size=20.0,
        local_cpu=True,
        enable_async_loading=True,
        split_metadata_lookup=True,
    )
    config.preload_pool_size = preload
    backend = object.__new__(cpu.LocalCPUBackend)
    monkeypatch.setattr(
        cpu.LocalCPUBackend, "_calculate_effective_cpu_size", lambda *a: 20
    )
    monkeypatch.setattr(
        cpu.LocalCPUBackend, "_resolve_local_cpu_allocator_alignment", lambda *a: None
    )
    monkeypatch.setattr(cpu.NUMADetector, "get_numa_mapping", lambda _: None)
    monkeypatch.setattr(cpu, "MixedMemoryAllocator", lambda *a, **kw: object())
    with pytest.raises(ValueError, match="preload_pool_size"):
        backend.initialize_allocator(config)


@pytest.mark.parametrize(
    "flag", ["local_cpu", "enable_async_loading", "split_metadata_lookup"]
)
def test_preload_pool_requires_feature_flags(flag):
    config = LMCacheEngineConfig.from_defaults(
        max_local_cpu_size=20.0,
        local_cpu=True,
        enable_async_loading=True,
        split_metadata_lookup=True,
    )
    config.preload_pool_size = 1.0
    setattr(config, flag, False)
    with pytest.raises(ValueError, match="preload_pool_size"):
        cpu.LocalCPUBackend(config, memory_allocator=object())


@pytest.mark.parametrize("mode", ["injected", "p2p", "nixl", "io_uring"])
def test_preload_pool_rejects_unsupported_allocator(monkeypatch, mode):
    config = LMCacheEngineConfig.from_defaults(
        max_local_cpu_size=20.0,
        local_cpu=True,
        enable_async_loading=True,
        split_metadata_lookup=True,
    )
    config.preload_pool_size = 1.0
    if mode == "injected":
        with pytest.raises(ValueError, match="preload_pool_size"):
            cpu.LocalCPUBackend(config, memory_allocator=object())
        return
    if mode == "p2p":
        config.enable_p2p = True
    elif mode == "nixl":
        config.extra_config = {"enable_nixl_storage": True}
        config.nixl_buffer_device = "cpu"
    else:
        config.extra_config = {"rust_raw_block.use_uring": True}
    backend = object.__new__(cpu.LocalCPUBackend)
    monkeypatch.setattr(
        cpu.LocalCPUBackend, "_calculate_effective_cpu_size", lambda *a: 20
    )
    monkeypatch.setattr(
        cpu.LocalCPUBackend, "_resolve_local_cpu_allocator_alignment", lambda *a: None
    )
    monkeypatch.setattr(cpu.NUMADetector, "get_numa_mapping", lambda _: None)
    with pytest.raises(ValueError, match="preload_pool_size"):
        backend.initialize_allocator(config, SimpleNamespace(use_mla=False))
