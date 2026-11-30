# SPDX-License-Identifier: Apache-2.0
# Standard
from importlib import import_module
from pathlib import Path
import traceback

# Third Party
import pytest

# First Party
import lmcache.inprocess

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
    name = exc.name or ""
    if name in _OPTIONAL_LMCACHE_MODULES:
        return False
    if name == "lmcache" or name.startswith("lmcache."):
        return True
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
            continue

    if failures:
        report = "\n".join(f"{mod}: {err}" for mod, err in failures.items())
        pytest.fail(
            f"{len(failures)} module(s) import a path that the installed "
            f"LMCache does not provide:\n{report}"
        )
