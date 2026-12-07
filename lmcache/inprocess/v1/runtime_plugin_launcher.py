# SPDX-License-Identifier: Apache-2.0
"""Compatibility import for the launcher moved in LMCache #7217."""

try:
    # First Party
    from lmcache.v1.server_common.plugin.runtime_plugin_launcher import (
        RuntimePluginLauncher,
    )
except ModuleNotFoundError as exc:
    if exc.name not in (
        "lmcache.v1.server_common",
        "lmcache.v1.server_common.plugin",
        "lmcache.v1.server_common.plugin.runtime_plugin_launcher",
    ):
        raise

    # First Party
    from lmcache.v1.plugin.runtime_plugin_launcher import RuntimePluginLauncher

__all__ = ["RuntimePluginLauncher"]
