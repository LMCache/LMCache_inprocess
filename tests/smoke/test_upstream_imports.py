# SPDX-License-Identifier: Apache-2.0
"""Every InProcess module resolves its LMCache imports.

LMCache moves shared modules between releases (for example ``lmcache.logging``
became ``lmcache.v1.common.logging``). A stale path breaks only the modules
that use it, so a smoke test that imports a few entry points reports the first
break and hides the rest. This test imports every module and reports every
module whose import fails on an ``lmcache.*`` path, in one run.

Missing optional third-party packages (vLLM, NIXL, Redis clients, and so on)
are not failures here: the CPU smoke environment does not install them.
"""

# Standard
from importlib import import_module
from pathlib import Path
import traceback

# Third Party
import pytest

# First Party
import lmcache.inprocess

# Native extensions that LMCache builds only with optional build flags. The
# modules that use them guard the import, but a bare import still names them.
_OPTIONAL_LMCACHE_MODULES = frozenset(
    {
        "lmcache.lmcache_aerospike",
        "lmcache.lmcache_redis",
    }
)


def _inprocess_modules() -> list[str]:
    root = Path(lmcache.inprocess.__file__).parent
    modules = []
    for path in sorted(root.rglob("*.py")):
        parts = list(path.relative_to(root).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        modules.append(".".join(["lmcache.inprocess", *parts]))
    return modules


def _is_upstream_break(exc: ImportError) -> bool:
    """True when the import failed on a path that LMCache should provide."""
    name = exc.name or ""
    if name in _OPTIONAL_LMCACHE_MODULES:
        return False
    if name == "lmcache" or name.startswith("lmcache."):
        return True
    # ``from lmcache.x import y`` where ``y`` was removed: ``exc.name`` is the
    # module, which the branch above already handles. Fall back to the message
    # for ImportErrors raised without a module name.
    return not name and "lmcache" in str(exc)


def test_every_module_resolves_lmcache_imports() -> None:
    failures: dict[str, str] = {}
    for module in _inprocess_modules():
        try:
            import_module(module)
        except ImportError as exc:
            if _is_upstream_break(exc):
                failures[module] = "".join(
                    traceback.format_exception_only(type(exc), exc)
                ).strip()
        except Exception:
            # Import-time failures unrelated to LMCache paths (no accelerator,
            # missing configuration) are covered by other tests.
            continue

    if failures:
        report = "\n".join(f"{mod}: {err}" for mod, err in failures.items())
        pytest.fail(
            f"{len(failures)} module(s) import a path that the installed "
            f"LMCache does not provide:\n{report}"
        )
