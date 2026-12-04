# SPDX-License-Identifier: Apache-2.0
"""Run selected unmodified vLLM 0.33 method bodies against the candidate hook.

Sources are optional local audit artifacts, verified by hash before execution.
This is not a replacement for installing and running vLLM.
"""

# Standard
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock
import ast
import hashlib

# Third Party
import pytest

# First Party
from lmcache.inprocess.integration.vllm.lmcache_connector_v1 import (
    LMCacheConnectorV1Dynamic,
)
from tests.inprocess.integration.vllm.test_pr35_public_schedule_hook import (
    Client,
    make_impl,
    request,
)

SOURCES = {
    "base.py": "3af87e036c13ac36132471e4253cc10847be323891e3c18ce20b30c03aaac8f7",
    "multi_connector.py": (
        "1ea9f7634c7a32ae55604047a7ecf9922beb8b2dda7cca277b004c448f9bf9eb"
    ),
}


def source_method(filename, class_name, method_name):
    path = Path(".git/vllm-033-audit") / filename
    if not path.is_file():
        pytest.skip("Pinned vLLM audit source is not present")
    content = path.read_bytes()
    assert hashlib.sha256(content).hexdigest() == SOURCES[filename]
    module = ast.parse(content, filename=str(path))
    cls = next(
        node
        for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    method = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == method_name
    )
    isolated = ast.Module(body=[method], type_ignores=[])
    ast.fix_missing_locations(isolated)
    namespace = {}
    exec(compile(isolated, str(path), "exec"), namespace)
    return namespace[method_name]


def test_vllm_033_multiconnector_binding_and_pending_ready_sequence():
    base_bind = source_method("base.py", "KVConnectorBase_V1", "bind_kv_cache_manager")
    multi_bind = source_method(
        "multi_connector.py", "MultiConnector", "bind_kv_cache_manager"
    )
    multi_get = source_method(
        "multi_connector.py", "MultiConnector", "get_num_new_matched_tokens"
    )
    client = Client()
    impl = make_impl(client)
    connector = LMCacheConnectorV1Dynamic.__new__(LMCacheConnectorV1Dynamic)
    connector._lmcache_engine = impl
    connector.bind_kv_cache_manager = MethodType(base_bind, connector)
    other = SimpleNamespace(
        bind_kv_cache_manager=MagicMock(),
        get_num_new_matched_tokens=MagicMock(return_value=(0, False)),
    )
    multi = SimpleNamespace(_connectors=[other, connector], _requests_to_connector={})
    pool = SimpleNamespace(get_num_free_blocks=lambda: 0)
    manager = SimpleNamespace(block_pool=pool)
    multi_bind(multi, manager)
    other.bind_kv_cache_manager.assert_called_once_with(manager)
    assert impl._tier_block_pool is pool
    req = request("r")
    assert multi_get(multi, req, 0) == (None, False)
    assert client.sent == ["r"]
    client.tier_admission.note("r", "preloaded", 8)
    assert multi_get(multi, req, 0) == (8, False)
    assert multi._requests_to_connector == {"r": 1}


def test_vllm_033_earlier_pending_connector_delays_lmcache_lookup():
    multi_get = source_method(
        "multi_connector.py", "MultiConnector", "get_num_new_matched_tokens"
    )
    client = Client()
    connector = LMCacheConnectorV1Dynamic.__new__(LMCacheConnectorV1Dynamic)
    connector._lmcache_engine = make_impl(client)
    other = SimpleNamespace(
        get_num_new_matched_tokens=MagicMock(return_value=(None, False))
    )
    multi = SimpleNamespace(_connectors=[other, connector], _requests_to_connector={})
    assert multi_get(multi, request("r"), 0) == (None, False)
    assert client.sent == []
