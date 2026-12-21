# SPDX-License-Identifier: Apache-2.0
# Standard
from unittest.mock import Mock

# Third Party
import pytest

# First Party
from lmcache.inprocess.v1.lookup_client.factory import LookupClientFactory
from tests.inprocess.utils import create_test_config, create_test_metadata


@pytest.mark.no_shared_allocator
@pytest.mark.parametrize("blending", [False, True])
def test_bypass_scheduler_poll(blending):
    config = create_test_config()
    config.enable_scheduler_bypass_lookup = True
    config.enable_blending = blending
    engine = Mock()
    engine.token_database.process_tokens.return_value = [(0, 256, 42)]
    engine.lookup.return_value = 256
    client = LookupClientFactory.create_lookup_client(
        config, create_test_metadata(), engine
    )

    assert client.lookup_cache("req") == -1
    assert client.lookup(list(range(512)), "req") == 256
    # A worker cannot release pins in the scheduler's engine.
    assert engine.lookup.call_args.kwargs["pin"] is False
    client.clear_lookup_status("req")
    assert client.lookup_cache("req") == -1


@pytest.mark.no_shared_allocator
def test_bypass_rejects_async_loading():
    config = create_test_config()
    config.enable_scheduler_bypass_lookup = True
    config.enable_async_loading = True

    with pytest.raises(
        ValueError, match="enable_scheduler_bypass_lookup.*enable_async_loading"
    ):
        LookupClientFactory.create_lookup_client(config, create_test_metadata(), Mock())
