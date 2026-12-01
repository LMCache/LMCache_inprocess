# SPDX-License-Identifier: Apache-2.0
"""Each vLLM data-parallel engine gets its own controller instance and port."""

# Standard
from types import SimpleNamespace
from typing import Optional

# Third Party
import pytest

# First Party
from lmcache.inprocess.integration.vllm.utils import set_dp_rank_controller_identity
from lmcache.inprocess.v1.config import LMCacheEngineConfig

PORTS = [8001, 8002, 8003, 8004, 8005, 8006, 8007, 8008]


def _config(
    instance_id: str = "pod-a",
    ports: Optional[list[int]] = None,
    enable_controller: bool = True,
    worker_ids: Optional[list[int]] = None,
) -> LMCacheEngineConfig:
    return LMCacheEngineConfig.from_defaults(
        enable_controller=enable_controller,
        lmcache_instance_id=instance_id,
        lmcache_worker_ports=list(PORTS if ports is None else ports),
        lmcache_worker_ids=worker_ids,
    )


def _vllm_config(
    dp_size: int,
    dp_rank: int,
    engine_id: str = "abc",
    world_size: int = 1,
    local_rank: Optional[int] = -1,
    use_mla: bool = False,
) -> SimpleNamespace:
    # Stand-in for VllmConfig (vLLM is not a test dependency). local_rank=-1
    # means "same as dp_rank", as on a single host.
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=dp_size,
            data_parallel_rank=dp_rank,
            data_parallel_rank_local=dp_rank if local_rank == -1 else local_rank,
            world_size=world_size,
        ),
        model_config=SimpleNamespace(use_mla=use_mla),
        kv_transfer_config=SimpleNamespace(engine_id=engine_id),
    )


def _bound_ports(config: LMCacheEngineConfig, use_mla: bool, world_size: int) -> set:
    # The ports the workers of one engine bind: the cache controller worker
    # indexes lmcache_worker_ports by position in get_lmcache_worker_ids().
    worker_ids = config.get_lmcache_worker_ids(use_mla, world_size)
    return set(config.lmcache_worker_ports[: len(worker_ids)])


def test_no_data_parallelism_unchanged() -> None:
    config = _config()
    set_dp_rank_controller_identity(config, _vllm_config(dp_size=1, dp_rank=0))
    assert config.lmcache_instance_id == "pod-a"
    assert config.lmcache_worker_ports == PORTS


def test_controller_disabled_unchanged() -> None:
    config = _config(enable_controller=False)
    set_dp_rank_controller_identity(
        config, _vllm_config(dp_size=8, dp_rank=3, engine_id="abc_dp3")
    )
    assert config.lmcache_instance_id == "pod-a"
    assert config.lmcache_worker_ports == PORTS


def test_rank_from_engine_id_suffix() -> None:
    config = _config()
    set_dp_rank_controller_identity(
        config, _vllm_config(dp_size=8, dp_rank=0, engine_id="abc_dp3", local_rank=3)
    )
    assert config.lmcache_instance_id == "pod-a-dp3"
    assert config.lmcache_worker_ports[0] == 8004
    assert sorted(config.lmcache_worker_ports) == PORTS


def test_rank_from_parallel_config() -> None:
    config = _config()
    set_dp_rank_controller_identity(config, _vllm_config(dp_size=8, dp_rank=5))
    assert config.lmcache_instance_id == "pod-a-dp5"
    assert config.lmcache_worker_ports[0] == 8006


def test_applied_once_per_config() -> None:
    # Scheduler and worker roles may share one config singleton.
    config = _config()
    vllm_config = _vllm_config(dp_size=8, dp_rank=3, engine_id="abc_dp3")
    set_dp_rank_controller_identity(config, vllm_config)
    set_dp_rank_controller_identity(config, vllm_config)
    assert config.lmcache_instance_id == "pod-a-dp3"
    assert config.lmcache_worker_ports[0] == 8004


def test_instance_id_that_already_ends_with_the_rank_suffix() -> None:
    config = _config(instance_id="pod-dp1")
    set_dp_rank_controller_identity(
        config, _vllm_config(dp_size=8, dp_rank=1, engine_id="abc_dp1")
    )
    assert config.lmcache_instance_id == "pod-dp1-dp1"
    assert config.lmcache_worker_ports[0] == 8002


@pytest.mark.parametrize(
    "use_mla, world_size, worker_ids, ports_per_engine",
    [
        (False, 1, None, 1),
        # MLA: only worker 0 of each engine binds a port, whatever the TP size.
        (True, 8, None, 1),
        (True, 8, [0, 4], 2),
    ],
)
def test_all_local_ranks_bind_distinct_ports(
    use_mla: bool,
    world_size: int,
    worker_ids: Optional[list[int]],
    ports_per_engine: int,
) -> None:
    dp_size = len(PORTS) // ports_per_engine
    instance_ids = set()
    bound: list[int] = []
    for rank in range(dp_size):
        config = _config(worker_ids=worker_ids)
        set_dp_rank_controller_identity(
            config,
            _vllm_config(
                dp_size=dp_size,
                dp_rank=rank,
                engine_id=f"x_dp{rank}",
                world_size=world_size,
                use_mla=use_mla,
            ),
        )
        instance_ids.add(config.lmcache_instance_id)
        bound.extend(_bound_ports(config, use_mla, world_size))
    assert len(instance_ids) == dp_size
    assert sorted(bound) == PORTS


def test_tp_workers_offset_and_local_rank_used_for_ports() -> None:
    # DP rank 3 is local rank 1 on its host; TP=4: ports 8005..8008.
    config = _config()
    set_dp_rank_controller_identity(
        config,
        _vllm_config(
            dp_size=4, dp_rank=3, engine_id="x_dp3", world_size=4, local_rank=1
        ),
    )
    assert config.lmcache_instance_id == "pod-a-dp3"
    assert config.lmcache_worker_ports[:4] == [8005, 8006, 8007, 8008]


def test_too_few_ports_is_an_error() -> None:
    # Local rank 4 with 2 workers per engine needs ports[8:10].
    config = _config()
    with pytest.raises(ValueError, match="at least 10 port"):
        set_dp_rank_controller_identity(
            config,
            _vllm_config(dp_size=8, dp_rank=4, engine_id="x_dp4", world_size=2),
        )
    assert config.lmcache_instance_id == "pod-a"
    assert config.lmcache_worker_ports == PORTS


def test_missing_local_rank_is_an_error() -> None:
    config = _config()
    with pytest.raises(ValueError, match="data_parallel_rank_local"):
        set_dp_rank_controller_identity(
            config, _vllm_config(dp_size=8, dp_rank=2, local_rank=None)
        )
