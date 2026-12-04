# SPDX-License-Identifier: Apache-2.0
"""Thread-owned ordered sender for lookup worker sockets."""

# Standard
from concurrent.futures import Future
from queue import Queue
from threading import Lock, Thread, get_ident
from typing import Any, Callable, Sequence
import logging

logger = logging.getLogger(__name__)


class PushDispatcher:
    """Create, use and close worker sockets on a single dedicated thread."""

    def __init__(self, paths: Sequence[str], socket_factory: Callable[[str], Any]):
        self._queue: Queue[Any] = Queue()
        self._lock = Lock()
        self._closed = False
        self._ready: Future[None] = Future()
        self._thread = Thread(
            target=self._run,
            args=(tuple(paths), socket_factory),
            daemon=True,
            name="lmcache-lookup-push",
        )
        self._thread.start()
        self._ready.result()

    def _run(self, paths, socket_factory) -> None:
        sockets = []
        try:
            for path in paths:
                sockets.append(socket_factory(path))
            self._ready.set_result(None)
            while True:
                item = self._queue.get()
                if item is None:
                    break
                rank, payload, flags, copy, result = item
                try:
                    result.set_result(
                        sockets[rank].send(payload, flags=flags, copy=copy)
                    )
                except BaseException as exc:
                    result.set_exception(exc)
        except BaseException as exc:
            if not self._ready.done():
                for socket in sockets:
                    try:
                        socket.close(linger=0)
                    except Exception:
                        logger.warning("Failed to close lookup socket", exc_info=True)
                sockets.clear()
                self._ready.set_exception(exc)
            else:
                raise
        finally:
            for socket in sockets:
                socket.close(linger=0)

    def send(self, rank: int, payload: bytes, *, flags: int = 0, copy: bool = False):
        """Send in queue order and propagate the socket's result or exception."""
        if self._thread.ident == get_ident():
            raise RuntimeError("Cannot enqueue a send from the sender thread")
        result: Future[Any] = Future()
        with self._lock:
            if self._closed:
                raise RuntimeError("Lookup push dispatcher is closed")
            self._queue.put((rank, payload, flags, copy, result))
        return result.result()

    def close(self) -> None:
        """Drain queued sends, close sockets on their owner thread, and join."""
        if self._thread.ident == get_ident():
            raise RuntimeError("Cannot close the lookup push dispatcher from itself")
        with self._lock:
            if not self._closed:
                self._closed = True
                self._queue.put(None)
        self._thread.join()


class PushSocketProxy:
    """Preserve the per-rank send interface without exposing a ZMQ socket."""

    def __init__(self, dispatcher: PushDispatcher, rank: int):
        self._dispatcher = dispatcher
        self._rank = rank

    def send(self, payload, *, flags: int = 0, copy: bool = False):
        return self._dispatcher.send(self._rank, payload, flags=flags, copy=copy)
