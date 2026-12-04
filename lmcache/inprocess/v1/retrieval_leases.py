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

    def publish(self, req_id: str, epoch: int, entries) -> bool:
        """Transfer entries only on success; duplicates stay with the caller."""
        key = (req_id, epoch)
        owned = tuple(entries)
        with self._lock:
            if key in self._entries:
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
        """Remove exactly this generation and release its owned resources."""
        with self._lock:
            entries = self._entries.pop((req_id, epoch), None)
        if entries is None:
            return False
        for _, obj, owns_pin in entries:
            if owns_pin:
                obj.unpin()
            obj.ref_count_down()
        return True
