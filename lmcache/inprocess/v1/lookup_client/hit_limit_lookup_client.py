# SPDX-License-Identifier: Apache-2.0
# Standard
from typing import TYPE_CHECKING, Optional, Union
import threading

# First Party
from lmcache.inprocess.v1.lookup_client.abstract_client import (
    LegacyLookupWrapper,
    LookupClientInterface,
)
from lmcache.v1.common.logging import init_logger

if TYPE_CHECKING:
    # Third Party
    import torch

    # First Party
    from lmcache.inprocess.v1.config import LMCacheEngineConfig
    from lmcache.inprocess.v1.tier_pipeline import LookupPhase

logger = init_logger(__name__)


"""
HitLimitLookupClient now is used for test, when lookup is called, cal the cache hit,
- if the cache hit <= (1 - hit_miss_ratio), direct return the result
- if the cache hit > (1 - hit_miss_ratio), re-compute the result by hit_miss_ratio
"""


class HitLimitLookupClient(LegacyLookupWrapper, LookupClientInterface):
    def __init__(
        self, actual_lookup_client: LookupClientInterface, config: "LMCacheEngineConfig"
    ):
        assert config.hit_miss_ratio is not None and 0 <= config.hit_miss_ratio <= 1
        self.actual_lookup_client = actual_lookup_client
        self.config = config
        self._length_lock = threading.Lock()
        self._request_lengths: dict[str, int] = {}
        logger.info(
            "create HitLimitLookupClient succeed, "
            "the hit ratio upper is %s, chunk size is %s",
            1 - config.hit_miss_ratio,
            config.chunk_size,
        )

    def lookup_cache(self, lookup_id: str) -> Optional[int]:
        """Cap cached hits using the length recorded for this lookup.

        Preserve the underlying result if the lookup was started outside this
        wrapper and its original length is unavailable.
        """
        with self._length_lock:
            result = self.actual_lookup_client.lookup_cache(lookup_id)
            if result is None or result < 0:
                return result
            length = self._request_lengths.get(lookup_id)
            return self._limit(result, length) if length is not None else result

    def lookup(
        self,
        token_ids: Union["torch.Tensor", list[int]],
        lookup_id: str,
        request_configs: Optional[dict] = None,
    ) -> Optional[int]:
        with self._length_lock:
            inserted = lookup_id not in self._request_lengths
            if inserted:
                self._request_lengths[lookup_id] = len(token_ids)
            try:
                result = self.actual_lookup_client.lookup(
                    token_ids,
                    lookup_id,
                    request_configs,
                )
                return self._limit(result, self._request_lengths[lookup_id])
            except BaseException:
                if inserted:
                    self._request_lengths.pop(lookup_id, None)
                raise

    def _limit(self, result: Optional[int], token_count: int) -> Optional[int]:
        if result is None:
            return None
        assert result <= token_count
        hit_ratio_upper = 1 - self.config.hit_miss_ratio
        if token_count > 0 and result / token_count > hit_ratio_upper:
            cap = int(token_count * hit_ratio_upper) // self.config.chunk_size
            result = min(result, cap * self.config.chunk_size)
        return result

    @property
    def tier_admission(self):
        return self.actual_lookup_client.tier_admission

    def submit_lookup(
        self,
        token_ids: Union["torch.Tensor", list[int]],
        lookup_id: str,
        request_configs: Optional[dict] = None,
    ) -> bool:
        with self._length_lock:
            inserted = lookup_id not in self._request_lengths
            if inserted:
                self._request_lengths[lookup_id] = len(token_ids)
            try:
                accepted = self.actual_lookup_client.submit_lookup(
                    token_ids, lookup_id, request_configs
                )
            except BaseException:
                if inserted:
                    self._request_lengths.pop(lookup_id, None)
                raise
            if not accepted and inserted:
                self._request_lengths.pop(lookup_id, None)
            return accepted

    def lookup_phase(self, lookup_id: str) -> "LookupPhase":
        """Return the wrapped client's phase for this lookup."""
        return self.actual_lookup_client.lookup_phase(lookup_id)

    def lookup_offered_at(self, lookup_id: str) -> Optional[float]:
        """Return the wrapped offer time, or None if unavailable."""
        return self.actual_lookup_client.lookup_offered_at(lookup_id)

    def preloaded_tokens(self, lookup_id: str) -> int:
        """Return host-ready tokens subject to the configured hit limit."""
        value = self.actual_lookup_client.preloaded_tokens(lookup_id)
        with self._length_lock:
            length = self._request_lengths.get(lookup_id)
        if length is None:
            return 0
        return int(self._limit(value, length) or 0)

    def cancel_lookup(self, lookup_id: str) -> None:
        self.actual_lookup_client.cancel_lookup(lookup_id)
        with self._length_lock:
            self._request_lengths.pop(lookup_id, None)

    def retire_lookup(self, lookup_id: str) -> None:
        self.actual_lookup_client.retire_lookup(lookup_id)
        with self._length_lock:
            self._request_lengths.pop(lookup_id, None)

    def clear_lookup_status(self, lookup_id: str) -> None:
        self.actual_lookup_client.clear_lookup_status(lookup_id)
        with self._length_lock:
            self._request_lengths.pop(lookup_id, None)

    def forget_legacy_miss(self, lookup_id: str) -> None:
        super().forget_legacy_miss(lookup_id)
        with self._length_lock:
            self._request_lengths.pop(lookup_id, None)

    def supports_producer_reuse(self) -> bool:
        return self.actual_lookup_client.supports_producer_reuse()

    def close(self) -> None:
        self.actual_lookup_client.close()
        with self._length_lock:
            self._request_lengths.clear()
