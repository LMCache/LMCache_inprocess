# SPDX-License-Identifier: Apache-2.0
# Standard
from typing import List
import os
import threading

# Third Party
import msgspec
import zmq

# First Party
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from lmcache.inprocess.v1.offload_server.abstract_server import OffloadServerInterface
from lmcache.inprocess.v1.offload_server.message import OffloadMsg, OffloadRetMsg
from lmcache.inprocess.v1.rpc_utils import (
    get_zmq_context,
    get_zmq_rpc_path_lmcache,
    get_zmq_socket,
)
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)


class ZMQOffloadServer(OffloadServerInterface):
    """Serve offload requests over a ZMQ REP socket on a background thread.

    The thread answers each request with one ``OffloadRetMsg`` before receiving
    the next, because a REP socket cannot receive again until it has replied. A
    request that is not a single frame, or whose decoding or engine call raises
    an ``Exception``, is answered with ``success=False`` and does not stop the
    thread. The thread exits when a socket operation fails or when it finds
    ``running`` cleared between requests. A request in progress when the socket
    fails or is closed gets no reply.
    """

    def __init__(
        self,
        lmcache_engine: LMCacheEngine,
        tp_rank: int,
    ):
        metadata = lmcache_engine.metadata
        self.ctx = get_zmq_context(use_asyncio=False)
        offload_rpc_port = int(os.environ.get("LMCACHE_OFFLOAD_RPC_PORT", 100))
        engine_id = metadata.engine_id or "default"
        socket_path = get_zmq_rpc_path_lmcache(
            engine_id, "offload", offload_rpc_port, tp_rank
        )
        self.socket = get_zmq_socket(
            self.ctx,
            socket_path,
            "ipc",
            zmq.REP,  # type: ignore[attr-defined]
            "bind",
        )

        self.lmcache_engine = lmcache_engine
        self.running = True

        self.thread = threading.Thread(
            target=self._serve, daemon=True, name="offload-server-thread"
        )
        self.thread.start()

    def offload(
        self,
        hashes: List[int],
        slot_mapping: List[int],
        offsets: List[int],
    ) -> bool:
        self.lmcache_engine.store(
            hashes=hashes, slot_mapping=slot_mapping, offsets=offsets
        )
        return True

    def close(self) -> None:
        logger.info("Closing ZMQOffloadServer...")
        self.running = False

        # Close socket to interrupt blocking recv()
        try:
            self.socket.close(linger=0)
            logger.info("ZMQ socket closed")
        except Exception as e:
            logger.warning("Error closing ZMQ socket: %s", e)

        # Wait for thread with timeout to prevent deadlock
        if self.thread.is_alive():
            logger.info("Waiting for offload server thread to finish...")
            self.thread.join(timeout=5.0)

            if self.thread.is_alive():
                logger.warning(
                    "Offload server thread did not terminate within timeout. "
                    "Thread may be stuck in blocking recv(). "
                    "Proceeding with shutdown anyway."
                )
            else:
                logger.info("Offload server thread terminated successfully")
        else:
            logger.info("Offload server thread already stopped")

    def _serve(self) -> None:
        """Answer requests until a socket operation fails or ``running`` is cleared.

        ``running`` is checked between requests, so clearing it takes effect only
        after the thread has answered the request it is handling or waiting for.
        """
        try:
            while self.running:
                success = self._handle_request(self.socket.recv_multipart(copy=False))
                self.socket.send(msgspec.msgpack.encode(OffloadRetMsg(success=success)))
        except zmq.ZMQError:
            if self.running:
                logger.exception("ZMQ error in offload server")
            else:
                logger.info("ZMQ socket closed, exiting offload server thread")

    def _handle_request(self, frames: List[zmq.Frame]) -> bool:
        """Run one offload request and return the ``success`` to reply with.

        Any ``Exception`` from decoding or from the engine stays inside this
        method, so ``_serve`` sees only socket errors and a ``zmq.ZMQError``
        raised by the engine is still answered.
        """
        if len(frames) != 1:
            logger.error("Rejected offload request with %d frames", len(frames))
            return False
        try:
            request = msgspec.msgpack.decode(frames[0].buffer, type=OffloadMsg)
            return self.offload(request.hashes, request.slot_mapping, request.offsets)
        except Exception:
            logger.exception("Failed to process offload request")
            return False
