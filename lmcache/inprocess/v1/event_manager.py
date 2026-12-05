# SPDX-License-Identifier: Apache-2.0
# Standard
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional
import asyncio
import threading

# First Party
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)

# Attribute stamped on a LOADING future. Cleanup releases the buffers only
# when this is absent or equal to the cleanup epoch.
LOADING_EPOCH_ATTR = "lmcache_epoch"
PREFETCH_PIN_OWNERSHIP_ATTR = "lmcache_prefetch_pin_ownership"


def prefetch_pin_owner(future: Optional[asyncio.Future], key: object):
    ownership = getattr(future, PREFETCH_PIN_OWNERSHIP_ATTR, {})
    return ownership.get(key, True)


class PrefetchEntry(tuple):
    """A key/object pair carrying ownership for this particular result."""

    def __new__(cls, key, obj, pin_owner):
        entry = super().__new__(cls, (key, obj))
        entry.pin_owner = pin_owner
        return entry


def prefetch_entry_owner(future: Optional[asyncio.Future], entry):
    if isinstance(entry, PrefetchEntry):
        return entry.pin_owner
    return prefetch_pin_owner(future, entry[0])


def prefetch_owns_pin(future: Optional[asyncio.Future], key: object) -> bool:
    return bool(prefetch_pin_owner(future, key))


def release_prefetch_pin(owner, memory_obj) -> None:
    release = getattr(owner, "release", None)
    if callable(release):
        release()
    elif owner and memory_obj.is_pinned:
        memory_obj.unpin()


class PrefetchReleaseQueue:
    """Retain failed pin/reference releases and retry even while idle."""

    _RETRY_INTERVAL = 1.0

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pending = []
        self._metric = None
        self._retry_thread = None

    def bind_metric(self, metric) -> None:
        with self._lock:
            self._metric = metric
            self._publish_locked()

    def _publish_locked(self) -> None:
        if self._metric is not None:
            try:
                self._metric.set(len(self._pending))
            except Exception:
                logger.warning(
                    "Failed to publish prefetch release count", exc_info=True
                )

    def add(self, entries, *, release_references: bool = True) -> None:
        with self._lock:
            self._pending.extend(
                [key, obj, owner, True, release_references]
                for key, obj, owner in entries
            )
            self._retry_locked()
            self._ensure_retry_locked()

    def retry(self) -> bool:
        with self._lock:
            done = self._retry_locked()
            self._ensure_retry_locked()
            return done

    def _ensure_retry_locked(self) -> None:
        if not self._pending or self._retry_thread is not None:
            return
        worker = threading.Thread(
            target=self._retry_in_background,
            name="lmcache-prefetch-release",
            daemon=True,
        )
        self._retry_thread = worker
        try:
            worker.start()
        except Exception:
            self._retry_thread = None
            raise

    def _retry_in_background(self) -> None:
        while True:
            threading.Event().wait(self._RETRY_INTERVAL)
            with self._lock:
                if not self._pending or self._retry_locked():
                    self._retry_thread = None
                    return

    def _retry_locked(self) -> bool:
        remaining = []
        for item in self._pending:
            key, obj, owner, owns_pin, owns_ref = item
            if owns_pin:
                try:
                    release_prefetch_pin(owner, obj)
                    item[3] = False
                except Exception:
                    logger.warning(
                        "Failed to release prefetch pin for key %s", key, exc_info=True
                    )
                    remaining.append(item)
                    continue
            if owns_ref:
                try:
                    obj.ref_count_down()
                    item[4] = False
                except Exception:
                    logger.warning(
                        "Failed to release prefetch reference for key %s",
                        key,
                        exc_info=True,
                    )
                    remaining.append(item)
        self._pending = remaining
        self._publish_locked()
        return not remaining

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)


class EventType(Enum):
    LOADING = auto()


class EventStatus(Enum):
    ONGOING = auto()
    DONE = auto()
    NOT_FOUND = auto()


@dataclass(eq=False)
class PendingLookup:
    abandoned: bool = False


class EventManager:
    """
    A thread-safe event manager to manage asynchronous events.
    Each event is identified by its type and a unique id.
    Events are organized by status for efficient counting.
    """

    def __init__(self) -> None:
        # Guard by lock
        # Structure: events[event_type][event_status][event_id] = future
        self.events: dict[EventType, dict[EventStatus, dict[str, asyncio.Future]]] = {
            et: {es: {} for es in EventStatus} for et in EventType
        }
        self.lock = threading.Lock()
        self._abandoned: set[asyncio.Future] = set()
        self._pending_lookups: dict[tuple[EventType, str], PendingLookup] = {}

    def reserve_lookup(
        self, event_type: EventType, event_id: str
    ) -> Optional[PendingLookup]:
        """Reserve an unversioned ID while its backend lookup is in flight."""
        with self.lock:
            key = (event_type, event_id)
            statuses = self.events[event_type]
            if key in self._pending_lookups or any(
                event_id in statuses[status]
                for status in (EventStatus.ONGOING, EventStatus.DONE)
            ):
                return None
            token = PendingLookup()
            self._pending_lookups[key] = token
            return token

    def finish_lookup(
        self, event_type: EventType, event_id: str, token: PendingLookup
    ) -> None:
        """Remove this reservation if it was not transferred to an event."""
        with self.lock:
            key = (event_type, event_id)
            if self._pending_lookups.get(key) is token:
                del self._pending_lookups[key]

    def register_reserved(
        self,
        event_type: EventType,
        event_id: str,
        token: PendingLookup,
        future: asyncio.Future,
    ) -> bool:
        """Transfer an unversioned reservation and cleanup state to a future."""
        with self.lock:
            key = (event_type, event_id)
            if self._pending_lookups.get(key) is not token:
                return False
            del self._pending_lookups[key]
            self.events[event_type][EventStatus.ONGOING][event_id] = future
            if token.abandoned:
                self._abandoned.add(future)
            return True

    def current_event_epoch(
        self, event_type: EventType, event_id: str
    ) -> Optional[int]:
        """Return the active event's epoch, or None when no event exists."""
        with self.lock:
            statuses = self.events[event_type]
            for status in (EventStatus.DONE, EventStatus.ONGOING):
                future = statuses[status].get(event_id)
                if future is not None:
                    return int(getattr(future, LOADING_EPOCH_ATTR, 0) or 0)
            if (event_type, event_id) in self._pending_lookups:
                return 0
            return None

    def abandon_or_take_done(
        self, event_type: EventType, event_id: str, epoch: Optional[int] = None
    ) -> Optional[asyncio.Future]:
        """Take a matching done event or mark its running future for cleanup."""
        with self.lock:
            statuses = self.events[event_type]
            for status in (EventStatus.DONE, EventStatus.ONGOING):
                future = statuses[status].get(event_id)
                if future is None:
                    continue
                stamped = getattr(future, LOADING_EPOCH_ATTR, None)
                if epoch is not None and stamped is not None and int(stamped) != epoch:
                    return None
                if status == EventStatus.DONE:
                    return statuses[status].pop(event_id)
                self._abandoned.add(future)
                return None
            if epoch is None or epoch == 0:
                pending = self._pending_lookups.get((event_type, event_id))
                if pending is not None:
                    pending.abandoned = True
            return None

    def abandon_if_ongoing(
        self, event_type: EventType, event_id: str, future: asyncio.Future
    ) -> bool:
        """Abandon exactly the specified ongoing future, if still current."""
        with self.lock:
            if self.events[event_type][EventStatus.ONGOING].get(event_id) is not future:
                return False
            self._abandoned.add(future)
            return True

    def publish_or_take_abandoned(
        self,
        event_type: EventType,
        event_id: str,
        future: asyncio.Future,
        force_take: bool = False,
    ) -> bool:
        """Publish this future or keep its result with the completion callback."""
        with self.lock:
            statuses = self.events[event_type]
            abandoned = future in self._abandoned
            self._abandoned.discard(future)
            if statuses[EventStatus.ONGOING].get(event_id) is not future:
                return True
            del statuses[EventStatus.ONGOING][event_id]
            if abandoned or force_take:
                return True
            statuses[EventStatus.DONE][event_id] = future
            return False

    def add_event(
        self,
        event_type: EventType,
        event_id: str,
        future: asyncio.Future,
    ) -> tuple[bool, Optional[asyncio.Future]]:
        """Register a future and transfer any displaced DONE result to caller.

        Returns ``(False, None)`` for a duplicate, older or unversioned future
        when an event already exists. The caller must release a displaced DONE
        result and clean up rejected or superseded ONGOING results when ready.
        """
        with self.lock:
            status_dict = self.events.get(event_type, None)
            assert status_dict is not None, (
                f"Invalid event type {event_type} in EventManager."
            )
            if (event_type, event_id) in self._pending_lookups:
                return False, None
            ongoing = status_dict[EventStatus.ONGOING].get(event_id)
            completed = status_dict[EventStatus.DONE].get(event_id)
            if ongoing is future or completed is future:
                return True, None
            incoming_epoch = int(getattr(future, LOADING_EPOCH_ATTR, 0) or 0)
            for existing in (ongoing, completed):
                if existing is None:
                    continue
                existing_epoch = int(getattr(existing, LOADING_EPOCH_ATTR, 0) or 0)
                if (
                    not incoming_epoch
                    or incoming_epoch == existing_epoch
                    or (existing_epoch and incoming_epoch < existing_epoch)
                ):
                    return False, None
            if ongoing is not None:
                self._abandoned.discard(ongoing)
            displaced = status_dict[EventStatus.DONE].pop(event_id, None)
            status_dict[EventStatus.ONGOING][event_id] = future
            return True, displaced

    def is_ongoing_future(
        self, event_type: EventType, event_id: str, future: asyncio.Future
    ) -> bool:
        with self.lock:
            return self.events[event_type][EventStatus.ONGOING].get(event_id) is future

    def pop_event(
        self,
        event_type: EventType,
        event_id: str,
    ) -> asyncio.Future:
        """
        Pop and return the event with the given type and id.
        """
        with self.lock:
            status_dict = self.events.get(event_type, None)
            assert status_dict is not None, (
                f"Invalid event type {event_type} in EventManager."
            )
            done_events = status_dict[EventStatus.DONE]
            assert event_id in done_events, (
                f"Event {event_id} of type {event_type} is not done or not found."
            )
            return done_events.pop(event_id)

    def update_event_status(
        self,
        event_type: EventType,
        event_id: str,
        status: EventStatus,
    ) -> None:
        """
        Update the status of the event with the given type and id.
        """
        with self.lock:
            status_dict = self.events.get(event_type, None)
            assert status_dict is not None, (
                f"Invalid event type {event_type} in EventManager."
            )
            # Find the event in any status dict
            event = None
            for s in EventStatus:
                if event_id in status_dict[s]:
                    event = status_dict[s].pop(event_id)
                    break

            if event is None:
                raise KeyError(f"Event {event_id} of type {event_type} not found.")

            # Move to new status dict
            status_dict[status][event_id] = event

    def get_event_status(
        self,
        event_type: EventType,
        event_id: str,
    ) -> EventStatus:
        """
        Get the status of the event with the given type and id.
        """
        with self.lock:
            status_dict = self.events.get(event_type, None)
            assert status_dict is not None, (
                f"Invalid event type {event_type} in EventManager."
            )
            for status in EventStatus:
                if event_id in status_dict[status]:
                    return status
            return EventStatus.NOT_FOUND

    def get_events_count_by_status(
        self,
        event_type: EventType,
        status: EventStatus,
    ) -> int:
        """
        Get the count of events for the given event type and status.
        This is a lightweight O(1) operation using dict length.
        """
        with self.lock:
            status_dict = self.events.get(event_type, None)
            if status_dict is None:
                return 0
            return len(status_dict[status])

    def pop_event_if_done(
        self,
        event_type: EventType,
        event_id: str,
        epoch: Optional[int] = None,
    ) -> Optional[asyncio.Future]:
        """Pop a DONE event, or leave it and return None.

        ``epoch`` None takes whatever is done. A finished prefetch and the
        cleanup that should release it then cannot both hold the future.
        When ``epoch`` is set and the future carries a different
        ``lmcache_epoch``, the event stays. A future with no epoch is
        eligible for any caller, which is the unstamped path.
        """
        with self.lock:
            status_dict = self.events.get(event_type, None)
            if status_dict is None:
                return None
            done_events = status_dict[EventStatus.DONE]
            future = done_events.get(event_id)
            if future is None:
                return None
            stamped = getattr(future, LOADING_EPOCH_ATTR, None)
            if epoch is not None and stamped is not None and int(stamped) != int(epoch):
                return None
            return done_events.pop(event_id)

    def pop_next_done(
        self, event_type: EventType
    ) -> Optional[tuple[str, asyncio.Future]]:
        """Take one completed event and its ID, or return None."""
        with self.lock:
            done_events = self.events[event_type][EventStatus.DONE]
            if not done_events:
                return None
            event_id = next(iter(done_events))
            return event_id, done_events.pop(event_id)

    def get_event_future(
        self,
        event_type: EventType,
        event_id: str,
    ) -> asyncio.Future:
        """
        Return the DONE event without removing it.
        """
        with self.lock:
            status_dict = self.events.get(event_type, None)
            assert status_dict is not None, (
                f"Invalid event type {event_type} in EventManager."
            )
            done_events = status_dict[EventStatus.DONE]
            assert event_id in done_events, (
                f"Event {event_id} of type {event_type} is not done or not found."
            )
            return done_events[event_id]
