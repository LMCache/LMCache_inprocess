# SPDX-License-Identifier: Apache-2.0
"""Experimental ownership for repeatable reads, disabled by default."""

# Standard
from contextlib import contextmanager
from threading import Condition, RLock, get_ident
from typing import Any

# First Party
from lmcache.inprocess.v1.event_manager import (
    PREFETCH_PIN_OWNERSHIP_ATTR,
    EventType,
    prefetch_entry_owner,
)


class RetrievalLeases:
    """Hold request-generation results and lend independent references.

    Publication transfers one reference per entry and optionally one pin. Each
    successful borrow transfers one additional reference per entry to its
    caller, who must release those references. Retirement releases the original
    ownership; outstanding borrows remain valid.
    """

    def __init__(self) -> None:
        self._lock = RLock()
        self._condition = Condition(self._lock)
        self._closing = False
        self._readers = 0
        self._background = 0
        self._reader_threads: dict[int, int] = {}
        self._entries: dict[tuple[str, int], tuple[tuple[Any, Any, Any], ...]] = {}
        self._retiring: dict[tuple[str, int], list[list[Any]]] = {}
        self._retiring_remove: dict[tuple[str, int], Any] = {}
        self._pending: dict[tuple[str, int], list[bool]] = {}

    def begin_lookup(self, req_id: str, epoch: int):
        """Track only a currently scheduled lookup; reject duplicates."""
        key = (req_id, epoch)
        with self._lock:
            if (
                self._closing
                or key in self._pending
                or key in self._entries
                or key in self._retiring
            ):
                return None
            # cancelled, coroutine completed, prefetch callback outstanding
            token = [False, False, False]
            self._pending[key] = token
            return token

    def finish_lookup(self, req_id: str, epoch: int, token) -> None:
        """Forget a lookup only if the token still belongs to this attempt."""
        key = (req_id, epoch)
        with self._condition:
            if self._pending.get(key) is token:
                token[1] = True
                if not token[2]:
                    del self._pending[key]
                self._condition.notify_all()

    def finish_lookup_event(self, req_id: str, epoch: int, token) -> None:
        """Finish the result callback; the coroutine may still be exiting."""
        key = (req_id, epoch)
        with self._condition:
            if self._pending.get(key) is token:
                token[2] = False
                if token[1]:
                    del self._pending[key]
                self._condition.notify_all()

    def lookup_cancelled(self, token) -> bool:
        with self._lock:
            return token[0]

    def complete_lookup_event(
        self, event_manager, req_id: str, epoch: int, token, future, callback
    ) -> None:
        """Finish the callback atomically with the close/cancel decision."""
        with self._lock:
            if token[0]:
                event_manager.abandon_if_ongoing(EventType.LOADING, req_id, future)
            try:
                callback(future)
            finally:
                self.finish_lookup_event(req_id, epoch, token)

    def register_lookup_event(
        self, event_manager, req_id: str, epoch: int, token, future
    ):
        """Register only while the matching lookup has not been cancelled."""
        with self._lock:
            if self._pending.get((req_id, epoch)) is not token:
                return False, None
            token[2] = True
            if token[0]:
                return False, None
            return event_manager.add_event(EventType.LOADING, req_id, future)

    def publish(self, req_id: str, epoch: int, entries) -> bool:
        """Transfer entries only on success; duplicates stay with the caller."""
        key = (req_id, epoch)
        owned = tuple(entries)
        with self._lock:
            if self._closing or key in self._entries or key in self._retiring:
                return False
            self._entries[key] = owned
            return True

    @contextmanager
    def read_operation(self):
        """Keep storage alive across a complete retrieval and its cleanup."""
        ident = get_ident()
        with self._condition:
            if self._closing:
                raise RuntimeError("Retrieval leases are closing")
            self._readers += 1
            self._reader_threads[ident] = self._reader_threads.get(ident, 0) + 1
        try:
            yield
        finally:
            with self._condition:
                self._readers -= 1
                remaining = self._reader_threads[ident] - 1
                if remaining:
                    self._reader_threads[ident] = remaining
                else:
                    del self._reader_threads[ident]
                self._condition.notify_all()

    def begin_background(self) -> bool:
        """Keep storage open until an asynchronous result callback completes."""
        with self._condition:
            if self._closing:
                return False
            self._background += 1
            return True

    def finish_background(self) -> None:
        with self._condition:
            if self._background <= 0:
                raise RuntimeError("Unbalanced background activity")
            self._background -= 1
            self._condition.notify_all()

    def stop_and_wait(self, timeout: float | None = None) -> None:
        """Reject new reads and wait for admitted work, raising on timeout."""
        with self._condition:
            if self._reader_threads.get(get_ident(), 0):
                raise RuntimeError("Cannot close from an active retrieval")
            self._closing = True
            for token in self._pending.values():
                token[0] = True
            self._condition.notify_all()
            if not self._condition.wait_for(
                lambda: (
                    not self._readers and not self._pending and not self._background
                ),
                timeout=timeout,
            ):
                raise TimeoutError("Timed out waiting for retrieval work to finish")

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

    def take_or_borrow(self, event_manager, req_id: str, epoch: int, pin_binder=None):
        """Take a completed event once, then lend its retained results."""
        with self._lock:
            key = (req_id, epoch)
            if key in self._retiring:
                return None
            if key not in self._entries:
                future = event_manager.pop_event_if_done(
                    EventType.LOADING, req_id, epoch=epoch or None
                )
                if future is None:
                    return None
                tiers = future.result()
                entries = [
                    (entry[0], entry[1], prefetch_entry_owner(future, entry))
                    for tier in tiers
                    for entry in tier
                ]
                self._entries[key] = tuple(entries)
                ownership = getattr(future, PREFETCH_PIN_OWNERSHIP_ATTR, {})
                if pin_binder is not None:
                    for index, (item_key, obj, owns_pin) in enumerate(entries):
                        if (
                            item_key in ownership
                            and owns_pin
                            and not hasattr(owns_pin, "release")
                        ):
                            entries[index] = (item_key, obj, pin_binder(item_key, obj))
                            self._entries[key] = tuple(entries)
            return self.borrow(req_id, epoch)

    def _current_epoch_locked(self, req_id: str, epoch: int, event_manager) -> int:
        if epoch:
            return int(epoch)
        candidates = [
            candidate_epoch
            for states in (self._pending, self._entries, self._retiring)
            for candidate_id, candidate_epoch in states
            if candidate_id == req_id
        ]
        event_epoch = (
            event_manager.current_event_epoch(EventType.LOADING, req_id)
            if event_manager is not None
            else None
        )
        if event_epoch is not None:
            candidates.append(event_epoch)
        return max(candidates, default=0)

    def retire_current(
        self, event_manager, req_id: str, epoch: int, remove=None
    ) -> bool:
        """Retire a specified generation, or the current one when epoch is zero."""
        with self._lock:
            current = self._current_epoch_locked(req_id, epoch, event_manager)
            return self.retire(req_id, current, remove=remove)

    def retire_or_abandon(self, event_manager, req_id: str, epoch: int, remove=None):
        """Retire owned results or return a done event for caller cleanup."""
        with self._lock:
            current = self._current_epoch_locked(req_id, epoch, event_manager)
            key = (req_id, current)
            pending = self._pending.get(key)
            if pending is not None:
                pending[0] = True
            if key in self._entries or key in self._retiring:
                self.retire(req_id, current, remove=remove)
                return None
            return event_manager.abandon_or_take_done(
                EventType.LOADING, req_id, epoch=current
            )

    def retire_or_adopt_event(
        self, event_manager, req_id: str, epoch: int, remove=None, epoch_out=None
    ):
        """Retain unclaimed event ownership until all releases succeed.

        Append the selected generation to ``epoch_out`` when provided.
        """
        with self._lock:
            current = self._current_epoch_locked(req_id, epoch, event_manager)
            if epoch_out is not None:
                epoch_out.append(current)
            key = (req_id, current)
            pending = self._pending.get(key)
            if pending is not None:
                pending[0] = True
            if key in self._entries or key in self._retiring:
                self.retire(req_id, current, remove=remove)
                return True
            future = event_manager.abandon_or_take_done(
                EventType.LOADING, req_id, epoch=current
            )
            if future is None:
                return pending is not None
            tiers = future.result()
            self._retiring[key] = [
                [entry[1], prefetch_entry_owner(future, entry), True, entry[0], False]
                for tier in tiers
                for entry in tier
            ]
            self.retire(req_id, current)
            return True

    def retire(self, req_id: str, epoch: int, remove=None) -> bool:
        """Retire this generation; retry failed releases on a later call."""
        key = (req_id, epoch)
        failures = []
        with self._lock:
            pending = self._retiring.get(key)
            if pending is None:
                entries = self._entries.pop(key, None)
                if entries is None:
                    return False
                pending = [
                    [obj, owns_pin, True, item_key, remove is not None]
                    for item_key, obj, owns_pin in entries
                ]
                self._retiring[key] = pending
                if remove is not None:
                    self._retiring_remove[key] = remove
            remove = self._retiring_remove.get(key)
            for item in pending:
                obj, owns_pin, owns_ref, item_key, needs_remove = item
                if needs_remove:
                    try:
                        remove(item_key, obj)
                        item[4] = False
                    except Exception as exc:
                        failures.append(exc)
                        continue
                if owns_pin:
                    try:
                        release = getattr(owns_pin, "release", None)
                        if callable(release):
                            release()
                        elif obj.is_pinned:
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
                self._retiring_remove.pop(key, None)
        if failures:
            raise RuntimeError("Failed to retire retrieval lease") from failures[0]
        return True

    def retire_all(self, remove=None) -> None:
        """Attempt every currently owned or partially retired generation."""
        with self._lock:
            keys = set(self._entries) | set(self._retiring)
        failures = []
        for req_id, epoch in keys:
            try:
                self.retire(req_id, epoch, remove=remove)
            except Exception as exc:
                failures.append(exc)
        if failures:
            raise RuntimeError("Failed to retire all retrieval leases") from failures[0]

    def retire_detached(self, req_id: str, epoch: int, entries) -> None:
        """Take ownership of detached results during shutdown and release them."""
        key = (req_id, epoch)
        with self._lock:
            if not self._closing or key in self._entries or key in self._retiring:
                raise RuntimeError("Cannot adopt detached retrieval results")
            self._retiring[key] = [
                [obj, owns_pin, True, item_key, False]
                for item_key, obj, owns_pin in entries
            ]
        self.retire(req_id, epoch)
