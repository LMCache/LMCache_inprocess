# SPDX-License-Identifier: Apache-2.0
# Standard
from typing import Dict, Literal, Optional

# Third Party
import msgspec

LookupResponseKind = Literal["", "lookup", "reading", "preloaded", "failed"]


def validate_response_kind(kind: str) -> None:
    """Reject unsupported ACK kinds before sending them on the wire."""
    if kind not in ("", "lookup", "reading", "preloaded", "failed"):
        raise ValueError(f"Unknown lookup response kind: {kind!r}")


class AsyncLookupMsg(msgspec.Struct, tag=True):  # type: ignore
    """Base class for async lookup messages"""

    def describe(self) -> str:
        return ""


class LookupRequestMsg(AsyncLookupMsg):
    """Async lookup request message from scheduler to worker"""

    lookup_id: str
    hashes: list[int]
    offsets: list[int]
    request_configs: Optional[Dict[str, str]] = None
    # Bumped when the scheduler retires a lookup. The worker echoes it so a
    # response from the previous prefix cannot be applied to the next one.
    epoch: int = 0
    # Actual lengths exclude gaps such as blending separators.
    chunk_lengths: Optional[list[int]] = None

    def describe(self) -> str:
        return (
            f"Async lookup request for lookup_id={self.lookup_id} "
            f"with {len(self.hashes)} hashes"
        )


class LookupResponseMsg(AsyncLookupMsg):
    """Async lookup response message from worker to scheduler.

    An empty ``kind`` is the legacy single response: the tokens are already
    in host memory. ``kind="lookup"`` is only the metadata hit length.
    ``kind="reading"`` means host GET has started and carries no length.
    ``kind="preloaded"`` means the body is in host memory.
    ``kind="failed"`` reports a worker failure for this lookup epoch.
    """

    lookup_id: str
    num_hit_tokens: int
    kind: LookupResponseKind = ""
    epoch: int = 0
    # Absent on older wire messages; required for safe split aggregation.
    worker_id: Optional[int] = None

    def describe(self) -> str:
        return (
            f"Async lookup response for lookup_id={self.lookup_id} "
            f"with {self.num_hit_tokens} hit tokens"
        )


class LookupCleanupMsg(AsyncLookupMsg):
    """Cleanup message from scheduler to worker to release memory objects"""

    lookup_id: str
    # The attempt being cancelled. 0 keeps the previous "cancel whatever is
    # current" behavior for lookups that were not started on the split path.
    epoch: int = 0

    def describe(self) -> str:
        return f"Cleanup memory for lookup_id={self.lookup_id}"


class LookupCleanupAckMsg(AsyncLookupMsg):
    """A worker accepted cleanup for this request and epoch."""

    lookup_id: str
    epoch: int
    worker_id: int

    def describe(self) -> str:
        return f"Cleanup acknowledged for lookup_id={self.lookup_id}"
