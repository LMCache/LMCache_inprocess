# SPDX-License-Identifier: Apache-2.0
"""Experimental ownership for repeatable reads; not wired into the engine."""

from threading import Lock
from typing import Any


class RetrievalLeases:
    """Hold request-generation results and lend independent references.

    Publication transfers one reference per entry and optionally one pin. Each
    successful borrow transfers one additional reference per entry to its
    caller, who must release those references. Retirement releases the original
    ownership; outstanding borrows remain valid.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._entries: dict[tuple[str, int], tuple[tuple[Any, Any, bool], ...]] = {}
        self._retiring: dict[tuple[str, int], list[list[Any]]] = {}

    def publish(self, req_id: str, epoch: int, entries) -> bool:
        """Transfer entries only on success; duplicates stay with the caller."""
        key = (req_id, epoch)
        owned = tuple(entries)
        with self._lock:
            if key in self._entries or key in self._retiring:
                return False
            self._entries[key] = owned
            return True

    def borrow(self, req_id: str, epoch: int):
        """Acquire independent references or return None for a missing lease."""
        with self._lock:
            entries = self._entries.get((req_id, epoch))
            if entries is None:
                return None
            acquired = []
            try:
                for _, obj, _ in entries:
                    obj.ref_count_up()
                    acquired.append(obj)
            except BaseException:
                for obj in reversed(acquired):
                    obj.ref_count_down()
                raise
            return tuple((key, obj) for key, obj, _ in entries)

    def retire(self, req_id: str, epoch: int) -> bool:
        """Retire this generation; retry failed releases on a later call."""
        key = (req_id, epoch)
        failures = []
        with self._lock:
            pending = self._retiring.get(key)
            if pending is None:
                entries = self._entries.pop(key, None)
                if entries is None:
                    return False
                pending = [[obj, owns_pin, True] for _, obj, owns_pin in entries]
                self._retiring[key] = pending
            for item in pending:
                obj, owns_pin, owns_ref = item
                if owns_pin:
                    try:
                        obj.unpin()
                        item[1] = False
                    except Exception as exc:
                        failures.append(exc)
                        continue
                if owns_ref:
                    try:
                        obj.ref_count_down()
                        item[2] = False
                    except Exception as exc:
                        failures.append(exc)
            if not failures:
                del self._retiring[key]
        if failures:
            raise RuntimeError("Failed to retire retrieval lease") from failures[0]
        return True
