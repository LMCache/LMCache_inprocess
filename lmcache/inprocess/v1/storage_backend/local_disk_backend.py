# SPDX-License-Identifier: Apache-2.0
# Standard
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Sequence
import asyncio
import os
import tempfile
import threading
import time

# Third Party
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.inprocess.observability import LMCStatsMonitor
from lmcache.inprocess.utils import CacheEngineKey
from lmcache.inprocess.v1.cache_controller.message import OpType
from lmcache.inprocess.v1.config import LMCacheEngineConfig
from lmcache.inprocess.v1.event_manager import PrefetchReleaseQueue
from lmcache.inprocess.v1.metadata import LMCacheMetadata
from lmcache.inprocess.v1.storage_backend.abstract_backend import (
    StorageBackendInterface,
)
from lmcache.inprocess.v1.storage_backend.batched_message_sender import (
    BatchedMessageSender,
)
from lmcache.inprocess.v1.storage_backend.cache_policy import get_cache_policy
from lmcache.inprocess.v1.storage_backend.job_executor.pq_executor import (
    AsyncPQThreadPoolExecutor,
)
from lmcache.inprocess.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.inprocess.v1.storage_backend.path_sharder import PathSharder
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.utils import _lmcache_nvtx_annotate
from lmcache.v1.distributed.utils import DiskCacheMetadata
from lmcache.v1.memory_management import MemoryFormat, MemoryObj

if TYPE_CHECKING:
    # First Party
    from lmcache.inprocess.v1.cache_controller.worker import LMCacheWorker

logger = init_logger(__name__)

_DEFAULT_THREAD_COUNT = 4


@dataclass
class DiskLookupPinLease:
    metadata: DiskCacheMetadata
    active: bool = True


@dataclass
class _DiskPinRelease:
    backend: "LocalDiskBackend"
    lease: DiskLookupPinLease

    def release(self) -> None:
        self.backend.release_lookup_pin_lease([self.lease])
        if self.lease.active:
            raise RuntimeError("Disk lookup pin lease is still active")


# TODO(Jiayi): handle cases where cache is repetitvely prefetched.
class LocalDiskWorker:
    def __init__(
        self, loop: asyncio.AbstractEventLoop, max_workers: int = _DEFAULT_THREAD_COUNT
    ) -> None:
        self.put_lock = threading.Lock()
        self.put_tasks: set[CacheEngineKey] = set()

        self.prefetch_lock = threading.Lock()
        self.prefetch_tasks: dict[CacheEngineKey, Future] = {}

        self.executor = AsyncPQThreadPoolExecutor(loop, max_workers=max_workers)
        # Puts must not wait for the storage event loop to enter write().
        # That loop runs one coroutine at a time; prefetch stays on it.
        self._write_pool = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="disk-put",
        )
        self.loop = loop
        self._put_thread = threading.local()
        self._close_condition = threading.Condition()
        self._close_started = False
        self._closing = False
        self._closed = False
        self._write_shutdown = False
        self._executor_shutdown = False

    async def submit_task(
        self,
        task_type: str,
        task: Callable,
        *args,
        **kwargs,
    ) -> Any:
        if task_type == "prefetch":
            priority = 0
            # self.insert_prefetch_task(kwargs["key"], None)
        elif task_type == "delete":
            priority = 1
        elif task_type == "put":
            priority = 2
        else:
            raise ValueError(f"Unknown task type: {task_type}")

        return await self.executor.submit_job(
            task,
            *args,
            priority=priority,
            **kwargs,
        )

    def submit_put(self, fn: Callable, /, *args: Any, **kwargs: Any) -> None:
        """Start a disk put on the write pool.

        The caller does not wait. The pool size is ``disk_io_threads``.
        A worker logs its own failure; an uncaught exception is also logged
        from the Future so it is not dropped.

        :param fn: Callable that performs the put.
        :param args: Positional arguments for ``fn``.
        :param kwargs: Keyword arguments for ``fn``.
        :raises RuntimeError: The worker has already been closed.
        """

        def run_put():
            self._put_thread.active = True
            try:
                return fn(*args, **kwargs)
            finally:
                self._put_thread.active = False

        with self._close_condition:
            if self._close_started:
                raise RuntimeError("LocalDiskWorker is closed")
            future = self._write_pool.submit(run_put)
        future.add_done_callback(self._log_write_future)

    def is_put_thread(self) -> bool:
        return bool(getattr(self._put_thread, "active", False))

    @staticmethod
    def _log_write_future(future: Future) -> None:
        try:
            future.result()
        except Exception:
            logger.exception("Disk put task failed")

    def remove_put_task(self, key: CacheEngineKey):
        with self.put_lock:
            if key in self.put_tasks:
                self.put_tasks.discard(key)
            else:
                logger.warning("Key %s not found in put tasks.", key)

    def try_insert_put_task(self, key: CacheEngineKey) -> bool:
        """Register a put task unless the key is already active.

        Args:
            key: Cache key for the pending disk write.

        Returns:
            True when the key was registered, or False when another put task
            for the same key is already active.
        """
        with self.put_lock:
            if key in self.put_tasks:
                return False
            self.put_tasks.add(key)
            return True

    def insert_put_task(self, key: CacheEngineKey):
        with self.put_lock:
            self.put_tasks.add(key)

    def exists_in_put_tasks(self, key: CacheEngineKey) -> bool:
        with self.put_lock:
            return key in self.put_tasks

    def check_close_context(self) -> None:
        if self.is_put_thread():
            raise RuntimeError("Cannot close disk worker from its put thread")
        if self._closed:
            return
        if not self.loop.is_running():
            raise RuntimeError("Cannot close disk worker while storage loop is stopped")
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        if current is self.loop:
            raise RuntimeError("Cannot close disk worker from storage loop thread")

    def close(self):
        self.check_close_context()
        with self._close_condition:
            while self._closing:
                self._close_condition.wait()
            if self._closed:
                return
            self._close_started = True
            self._closing = True
        try:
            if not self._write_shutdown:
                self._write_pool.shutdown(wait=True)
                self._write_shutdown = True
            if not self._executor_shutdown:
                self.executor.shutdown(wait=True)
                self._executor_shutdown = True
        except BaseException:
            with self._close_condition:
                self._closing = False
                self._close_condition.notify_all()
            raise
        with self._close_condition:
            self._closed = True
            self._closing = False
            self._close_condition.notify_all()


class LocalDiskBackend(StorageBackendInterface):
    def __init__(
        self,
        config: LMCacheEngineConfig,
        loop: asyncio.AbstractEventLoop,
        local_cpu_backend: LocalCPUBackend,
        dst_device: str = torch_device_type,
        lmcache_worker: Optional["LMCacheWorker"] = None,
        metadata: Optional[LMCacheMetadata] = None,
    ):
        if torch_dev.is_available():
            super().__init__(dst_device)
        else:
            super().__init__("cpu")

        prefetch_limit = config.get_extra_config_value("disk_prefetch_concurrency", 128)
        if (
            isinstance(prefetch_limit, bool)
            or not isinstance(prefetch_limit, int)
            or prefetch_limit <= 0
        ):
            raise ValueError("disk_prefetch_concurrency must be a positive integer")

        self.cache_policy = get_cache_policy(config.cache_policy)
        self.dict = self.cache_policy.init_mutable_mapping()

        self.dst_device = dst_device

        self.local_cpu_backend = local_cpu_backend

        self.disk_lock = threading.Lock()
        self._lifecycle_condition = threading.Condition()
        self._active_put_submissions = 0
        self._active_prefetches = 0
        self._active_lookups = 0
        self._prefetch_worker_context = threading.local()
        self._active_sync_reads = 0
        self._sync_read_threads: dict[int, int] = {}
        self._sync_read_worker_context = threading.local()
        self._put_submission_threads: dict[int, int] = {}
        self._close_started = False
        self._closing = False
        self._closed = False
        # Limit concurrent prefetch batches; disk_io_threads limits reads inside them.
        self._disk_prefetch_slots = asyncio.Semaphore(prefetch_limit)

        assert config.local_disk is not None

        sharder = PathSharder(
            raw_csv=config.local_disk,
            strategy=config.local_disk_path_sharding,
            dst_device=dst_device,
            create_dirs=True,
        )
        self.path: str = sharder.selected

        logger.info(
            "Local disk cache path: %s (device %s, %d path(s) configured)",
            self.path,
            dst_device,
            len(sharder.all_paths),
        )

        self.loop = loop

        self.use_local_cpu = config.local_cpu

        # Block size (for file system I/O)
        stat = os.statvfs(self.path)
        self.os_disk_bs = stat.f_bsize
        self.use_odirect = False

        if config.extra_config is not None:
            self.use_odirect = config.extra_config.get("use_odirect", False)
        logger.info("Using O_DIRECT for disk I/O: %s", self.use_odirect)

        thread_count = config.get_extra_config_value(
            "disk_io_threads", _DEFAULT_THREAD_COUNT
        )
        self.disk_worker = LocalDiskWorker(loop, max_workers=thread_count)

        # Plain ThreadPoolExecutor for batched_get_blocking (concurrent
        # synchronous reads). Puts use disk_worker's write pool. The
        # priority-queue executor still serves prefetches.
        self._read_thread_pool = ThreadPoolExecutor(
            max_workers=thread_count,
            thread_name_prefix="disk-read",
        )

        # TODO(Jiayi): We need a disk space allocator to avoid fragmentation
        # and hide the following details away from the backend.
        self.max_cache_size = int(config.max_local_disk_size * 1024**3)
        self.current_cache_size = 0.0

        # to help maintain suffix -> prefix order in the dict
        # assumption: only one request is looked up at a time
        # (only one worker per cache engine)
        self.keys_in_request: List[CacheEngineKey] = []

        self.lmcache_worker = lmcache_worker
        self.instance_id = config.lmcache_instance_id
        self.stats_monitor = LMCStatsMonitor.GetOrCreate()
        self.usage = 0

        # Batched message sender for controller communication
        self.batched_msg_sender: Optional[BatchedMessageSender] = None

        # Initialize batched message sender
        if lmcache_worker and metadata is not None:
            self.batched_msg_sender = BatchedMessageSender(
                metadata=metadata,
                config=config,
                location=str(self),
                lmcache_worker=lmcache_worker,
            )
        else:
            logger.warning("Controller message sender is not initialized")

    def __str__(self) -> str:
        return "LocalDiskBackend"

    def _key_to_path(
        self,
        key: CacheEngineKey,
    ) -> str:
        return os.path.join(self.path, key.to_string().replace("/", "-") + ".pt")

    def contains(self, key: CacheEngineKey, pin: bool = False) -> bool:
        with self.disk_lock:
            if key not in self.dict:
                return False
            if pin:
                self.dict[key].pin()
                # vllm lookup sets pin to True
                self.keys_in_request.append(key)
            return True

    def touch_cache(self):
        # flip the order of the keys in the request
        with self.disk_lock:
            for key in reversed(self.keys_in_request):
                self.cache_policy.update_on_hit(key, self.dict)
            self.keys_in_request = []

    def exists_in_put_tasks(self, key: CacheEngineKey) -> bool:
        return self.disk_worker.exists_in_put_tasks(key)

    def pin(
        self,
        key: CacheEngineKey,
    ) -> bool:
        with self.disk_lock:
            if key in self.dict:
                self.dict[key].pin()
                return True
            else:
                return False

    def unpin(
        self,
        key: CacheEngineKey,
    ) -> bool:
        with self.disk_lock:
            if key in self.dict:
                self.dict[key].unpin()
                return True
            else:
                return False

    def remove(
        self,
        key: CacheEngineKey,
        force: bool = True,
    ) -> bool:
        lock_context = self.disk_lock if force else nullcontext()
        with lock_context:
            if not (meta := self.dict.pop(key, None)):
                return False

            path = meta.path
            size = meta.size
            self.usage -= size
            self.stats_monitor.update_local_storage_usage(self.usage)

            # NOTE: The following code will cause deadlock
            # res = asyncio.run_coroutine_threadsafe(
            #     self.disk_worker.submit_task("delete", os.remove, path),
            #     self.loop,
            # )
            # res.result()

            os.remove(path)

            if force:
                self.cache_policy.update_on_force_evict(key)

        # Push kv evict msg with batching
        if self.batched_msg_sender is not None:
            self.batched_msg_sender.add_kv_op(
                op_type=OpType.EVICT,
                key=key.chunk_hash,
            )

        return True

    def insert_key(
        self,
        key: CacheEngineKey,
        size: int,
        shape: torch.Size,
        dtype: torch.dtype,
        fmt: MemoryFormat,
        cached_positions: Optional[torch.Tensor] = None,
        staged_path: Optional[str] = None,
    ) -> None:
        path = self._key_to_path(key)

        has_stored = False
        with self.disk_lock:
            if key in self.dict:
                if staged_path is not None:
                    raise FileExistsError("Disk key was published while writing")
                self.cache_policy.update_on_hit(key, self.dict)
                has_stored = True
            else:
                metadata = DiskCacheMetadata(
                    path, size, shape, dtype, cached_positions, fmt, 0
                )
                linked = False
                try:
                    if staged_path is not None:
                        os.link(staged_path, path)
                        linked = True
                    self.dict[key] = metadata
                except BaseException:
                    if linked:
                        try:
                            if os.path.samestat(os.stat(staged_path), os.stat(path)):
                                os.remove(path)
                        except FileNotFoundError:
                            pass
                        except OSError:
                            logger.exception(
                                "Failed to undo unpublished disk link %s", path
                            )
                    raise

        # Push kv admit msg with batching
        if self.batched_msg_sender is not None and not has_stored:
            try:
                self.batched_msg_sender.add_kv_op(
                    op_type=OpType.ADMIT,
                    key=key.chunk_hash,
                )
            except Exception as exc:
                logger.warning("Failed to send disk admit for key %s: %s", key, exc)

    def submit_put_task(
        self,
        key: CacheEngineKey,
        memory_obj: MemoryObj,
        on_complete_callback: Optional[Callable[[CacheEngineKey], None]] = None,
    ):
        ident = threading.get_ident()
        with self._lifecycle_condition:
            if self._close_started:
                return None
            self._active_put_submissions += 1
            self._put_submission_threads[ident] = (
                self._put_submission_threads.get(ident, 0) + 1
            )
        try:
            return self._submit_put_task(key, memory_obj, on_complete_callback)
        finally:
            with self._lifecycle_condition:
                self._active_put_submissions -= 1
                remaining = self._put_submission_threads[ident] - 1
                if remaining:
                    self._put_submission_threads[ident] = remaining
                else:
                    del self._put_submission_threads[ident]
                self._lifecycle_condition.notify_all()

    def _submit_put_task(
        self,
        key: CacheEngineKey,
        memory_obj: MemoryObj,
        on_complete_callback: Optional[Callable[[CacheEngineKey], None]] = None,
    ):
        """
        Submit a single put task to store KV cache to disk asynchronously.

        :param key: The cache key for this KV chunk.
        :param memory_obj: The memory object containing the KV data.
        :param on_complete_callback: Optional callback invoked once per key
            after the disk write completes. Callback exceptions are caught
            and logged.
        :returns: Always ``None``. The task is skipped when a write for this
            key is already in flight or when the key is already on disk.
        """
        assert memory_obj.tensor is not None

        with self.disk_lock:
            if key in self.dict:
                self.cache_policy.update_on_hit(key, self.dict)
                return None

        # TODO(Jiayi): Fragmentation is not considered here.
        required_size = memory_obj.get_physical_size()

        task_registered = False
        admission_succeeded = False
        try:
            with self.disk_lock:
                # Keep the resident re-check and registration in one critical
                # section so a completed write cannot expose a gap between
                # publishing the key and removing its in-flight marker.
                if key in self.dict:
                    self.cache_policy.update_on_hit(key, self.dict)
                    return None

                if required_size > self.max_cache_size:
                    logger.warning(
                        "Put task for %s requires %s bytes, exceeding disk cache "
                        "capacity %s bytes.",
                        key,
                        required_size,
                        self.max_cache_size,
                    )
                    return None

                if not self.disk_worker.try_insert_put_task(key):
                    logger.debug("Put task for %s is already in progress.", key)
                    return None
                task_registered = True

                required_eviction = (
                    self.current_cache_size + required_size - self.max_cache_size
                )
                if required_eviction > 0:
                    evictable_size = sum(
                        metadata.size
                        for metadata in self.dict.values()
                        if metadata.can_evict
                    )
                    if evictable_size < required_eviction:
                        logger.warning(
                            "Insufficient evictable disk cache space for %s: "
                            "need %s bytes, have %s bytes.",
                            key,
                            required_eviction,
                            evictable_size,
                        )
                        return None

                while self.current_cache_size + required_size > self.max_cache_size:
                    evict_keys = self.cache_policy.get_evict_candidates(
                        self.dict, num_candidates=1
                    )
                    if not evict_keys:
                        logger.warning(
                            "No eviction candidates found. Disk space under pressure."
                        )
                        return None

                    for evict_key in evict_keys:
                        self.current_cache_size -= self.dict[evict_key].size

                    self.batched_remove(evict_keys, force=False)

                self.current_cache_size += required_size
                try:
                    self.cache_policy.update_on_put(key)
                except BaseException:
                    self.current_cache_size -= required_size
                    try:
                        self.cache_policy.update_on_force_evict(key)
                    except Exception:
                        logger.warning("Failed to roll back disk policy", exc_info=True)
                    raise
                admission_succeeded = True
        finally:
            if task_registered and not admission_succeeded:
                self.disk_worker.remove_put_task(key)
        ref_acquired = False
        try:
            memory_obj.ref_count_up()
            ref_acquired = True
            self.disk_worker.submit_put(
                self.async_save_bytes_to_disk,
                key=key,
                memory_obj=memory_obj,
                on_complete_callback=on_complete_callback,
            )
        except Exception:
            logger.exception("Failed to submit disk put for key %s", key)
            with self.disk_lock:
                self.current_cache_size -= required_size
                try:
                    self.cache_policy.update_on_force_evict(key)
                except Exception:
                    logger.warning("Failed to roll back disk policy", exc_info=True)
                finally:
                    self.disk_worker.remove_put_task(key)
            if ref_acquired:
                self._release_disk_reference(key, memory_obj)

    # TODO(Jiayi): enable real batching
    def batched_submit_put_task(
        self,
        keys: Sequence[CacheEngineKey],
        memory_objs: List[MemoryObj],
        transfer_spec: Any = None,
        on_complete_callback: Optional[Callable[[CacheEngineKey], None]] = None,
    ) -> None:
        """
        Submit batched put tasks to store KV caches to disk asynchronously.

        :param keys: The cache keys for the KV chunks.
        :param memory_objs: The memory objects containing the KV data.
        :param transfer_spec: Optional transfer specification (unused).
        :param on_complete_callback: Optional callback invoked once per key
            after that key's disk write completes (not once per batch).
            Callback exceptions are caught and logged.
        """
        for key, memory_obj in zip(keys, memory_objs, strict=False):
            self.submit_put_task(
                key, memory_obj, on_complete_callback=on_complete_callback
            )

    @contextmanager
    def _sync_read_operation(self):
        ident = threading.get_ident()
        with self._lifecycle_condition:
            depth = self._sync_read_threads.get(ident, 0)
            if self._close_started and depth == 0:
                raise RuntimeError("Disk backend is closing")
            self._active_sync_reads += 1
            self._sync_read_threads[ident] = depth + 1
        try:
            yield
        finally:
            with self._lifecycle_condition:
                self._active_sync_reads -= 1
                depth = self._sync_read_threads[ident] - 1
                if depth:
                    self._sync_read_threads[ident] = depth
                else:
                    del self._sync_read_threads[ident]
                self._lifecycle_condition.notify_all()

    def get_blocking(self, key: CacheEngineKey) -> Optional[MemoryObj]:
        """Return one cached chunk, or None if it is missing or unreadable."""
        with self._sync_read_operation():
            return self._get_blocking_impl(key)

    def _get_blocking_impl(
        self,
        key: CacheEngineKey,
    ) -> Optional[MemoryObj]:
        """
        Load a cached KV chunk from disk synchronously.

        The cache policy is updated only after a successful load so that a
        failed load (``load_bytes_from_disk`` returning ``None``) does not
        record a phantom cache hit and skew future eviction decisions.

        :param key: The cache key identifying the KV chunk.
        :returns: A ``MemoryObj`` containing the loaded KV data, or ``None``
            if the key is not present or the load fails.
        """
        with self.disk_lock:
            if key not in self.dict:
                return None

            disk_meta = self.dict[key]
            path = disk_meta.path
            dtype = disk_meta.dtype
            shape = disk_meta.shape
            fmt = disk_meta.fmt
            assert dtype is not None
            assert shape is not None

        # Load is performed outside the lock: it can block for a non-trivial
        # amount of time (CPU staging pool allocation + memcpy from disk) and
        # must not hold disk_lock while waiting, or concurrent insert/evict
        # operations would deadlock.
        memory_obj = self.load_bytes_from_disk(
            key, path, dtype=dtype, shape=shape, fmt=fmt
        )

        if memory_obj is not None:
            # Re-acquire the lock to update the eviction policy.  The key
            # membership check guards against the entry being evicted between
            # the two lock regions � in that case the policy state is already
            # consistent and no update is needed.
            with self.disk_lock:
                if key in self.dict:
                    self.cache_policy.update_on_hit(key, self.dict)

        return memory_obj

    def batched_get_blocking(
        self, keys: List[CacheEngineKey]
    ) -> List[Optional[MemoryObj]]:
        """Return chunks in key order, using None for missing or failed reads."""
        with self._sync_read_operation():
            return self._batched_get_blocking_impl(keys)

    def _batched_get_blocking_impl(
        self,
        keys: List[CacheEngineKey],
    ) -> List[Optional[MemoryObj]]:
        """Load multiple KV chunks from disk with concurrent I/O.

        Metadata lookup and memory allocation are performed sequentially
        under the disk lock, then all file reads are dispatched to a
        ``ThreadPoolExecutor`` so they run in parallel.  The GIL is
        released during the underlying ``readinto`` syscall, so threads
        achieve true I/O parallelism.

        :param keys: Cache keys identifying the KV chunks to load.
        :returns: A list of ``MemoryObj`` (or ``None`` for missing keys),
            in the same order as *keys*.
        """
        if len(keys) <= 1:
            return [self.get_blocking(k) for k in keys]

        # --- 1. Batch metadata lookup (single lock acquisition) -----------
        with self.disk_lock:
            metas = [self.dict.get(key) for key in keys]

        def release(memory_obj):
            if memory_obj is None:
                return
            try:
                memory_obj.ref_count_down()
            except Exception:
                logger.warning("Failed to release disk read buffer", exc_info=True)

        # Record each successful allocation so a later failure can roll back.
        memory_objs: List[Optional[MemoryObj]] = []
        try:
            for meta in metas:
                memory_objs.append(
                    self.local_cpu_backend.allocate(
                        meta.shape, meta.dtype, meta.fmt, purpose="preload"
                    )
                    if meta is not None
                    else None
                )
        except BaseException:
            for memory_obj in memory_objs:
                release(memory_obj)
            raise

        paths = [meta.path if meta is not None else None for meta in metas]

        def read_chunk(key, path, memory_obj):
            self._sync_read_worker_context.active = True
            try:
                return self._load_chunk_into_memory(key, path, memory_obj)
            finally:
                self._sync_read_worker_context.active = False

        futures = []
        error: Optional[BaseException] = None
        try:
            for key, path, memory_obj in zip(keys, paths, memory_objs, strict=True):
                futures.append(
                    self._read_thread_pool.submit(read_chunk, key, path, memory_obj)
                )
        except BaseException as exc:
            error = exc

        results: List[Optional[MemoryObj]] = []
        for index, future in enumerate(futures):
            while True:
                try:
                    results.append(future.result())
                    break
                except BaseException as exc:
                    if error is None:
                        error = exc
                    if not future.done():
                        continue
                    if future.cancelled():
                        release(memory_objs[index])
                        results.append(None)
                    elif future.exception() is None:
                        # The wait was interrupted as the task completed.
                        results.append(future.result())
                    else:
                        # The worker reclaims its own buffer on failure.
                        results.append(None)
                    break

        if error is not None:
            # All submitted work has stopped before any successful buffer is freed.
            for memory_obj in results:
                release(memory_obj)
            for memory_obj in memory_objs[len(futures) :]:
                release(memory_obj)
            raise error

        try:
            with self.disk_lock:
                for key, memory_obj in zip(keys, results, strict=True):
                    if memory_obj is not None and key in self.dict:
                        self.cache_policy.update_on_hit(key, self.dict)
        except BaseException:
            for memory_obj in results:
                release(memory_obj)
            raise
        return results

    def _load_chunk_into_memory(
        self,
        key: CacheEngineKey,
        path: Optional[str],
        memory_obj: Optional[MemoryObj],
    ) -> Optional[MemoryObj]:
        """Read a single chunk from disk into a pre-allocated ``MemoryObj``.

        Designed to be called from a thread pool — each invocation is
        independent and performs a single blocking ``readinto`` syscall.

        :param key: Cache key (used for metadata recovery and error logging).
        :param path: File path to read from, or ``None`` if the key was not
            found during the metadata lookup phase.
        :param memory_obj: Pre-allocated staging buffer, or ``None`` if
            allocation failed.
        :returns: The populated ``MemoryObj``, or ``None`` on any failure.
        """
        if path is None or memory_obj is None:
            return None

        try:
            buffer = memory_obj.byte_array
            self.read_file(key, buffer, path)
            with self.disk_lock:
                disk_meta = self.dict.get(key)
                if disk_meta is None:
                    raise KeyError(f"Disk metadata disappeared for {key}")
                memory_obj.metadata.cached_positions = disk_meta.cached_positions
            return memory_obj
        except BaseException as exc:
            try:
                memory_obj.ref_count_down()
            except Exception:
                logger.warning("Failed to release disk read buffer", exc_info=True)
            if not isinstance(exc, Exception):
                raise
            logger.error("Failed to load chunk from disk for key %s: %s", key, exc)
            return None

    async def batched_get_non_blocking(
        self,
        lookup_id: str,
        keys: list[CacheEngineKey],
        transfer_spec: Any = None,
    ) -> list[MemoryObj]:
        leases = (
            transfer_spec.get("lookup_pin_lease")
            if isinstance(transfer_spec, dict)
            else None
        )
        with self._lifecycle_condition:
            rejected = self._close_started
            if not rejected:
                self._active_prefetches += 1
        if rejected:
            if leases is not None:
                self._release_owned_lookup_leases(lookup_id, leases)
            raise RuntimeError("Disk backend is closing")

        async def owned_read():
            try:
                return await self._batched_get_with_leases(lookup_id, keys, leases)
            finally:
                if leases is not None:
                    self._release_owned_lookup_leases(lookup_id, leases)

        try:
            coro = owned_read()
            try:
                task = asyncio.create_task(coro)
            except BaseException:
                coro.close()
                if leases is not None:
                    self._release_owned_lookup_leases(lookup_id, leases)
                raise
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                # Keep shutdown ownership until the protected read and its
                # cancellation cleanup have both finished.
                while not task.done():
                    try:
                        await asyncio.shield(task)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
                try:
                    objects = task.result()
                except (Exception, asyncio.CancelledError):
                    objects = []
                for obj in objects:
                    self._release_disk_buffer(lookup_id, obj)
                raise
        finally:
            with self._lifecycle_condition:
                self._active_prefetches -= 1
                self._lifecycle_condition.notify_all()

    async def _batched_get_with_leases(
        self,
        lookup_id: str,
        keys: list[CacheEngineKey],
        leases: Optional[list[DiskLookupPinLease]] = None,
    ) -> list[MemoryObj]:
        mem_objs: list[MemoryObj] = []
        paths: list[str] = []
        prefix_keys: list[CacheEngineKey] = []

        logger.debug(
            "lookup_id: %s; Prefetching %s keys from disk.", lookup_id, len(keys)
        )
        async with self._disk_prefetch_slots:
            pinned_metas = []
            pinned_buffers = []
            try:
                for index, key in enumerate(keys):
                    memory_obj = None
                    with self.disk_lock:
                        meta = self.dict.get(key)
                        if meta is None or (
                            leases is not None
                            and (
                                not leases[index].active
                                or leases[index].metadata is not meta
                            )
                        ):
                            logger.warning("Key %s disappeared before prefetch", key)
                            break
                        path = meta.path
                        dtype = meta.dtype
                        shape = meta.shape
                        fmt = meta.fmt
                        if dtype is None or shape is None:
                            raise ValueError(
                                f"Disk metadata lacks shape or dtype for {key}"
                            )
                        memory_obj = self.local_cpu_backend.allocate(
                            shape, dtype, fmt, busy_loop=False, purpose="preload"
                        )
                        if memory_obj is None:
                            logger.error(
                                "Memory allocation failed during async disk load for "
                                "key %s. Returning partial results.",
                                key,
                            )
                        else:
                            mem_objs.append(memory_obj)
                            meta.pin()
                            pinned_metas.append(meta)
                            self.cache_policy.update_on_hit(key, self.dict)
                    if memory_obj is None:
                        break
                    logger.debug("Prefetching %s from disk.", key)
                    memory_obj.pin()
                    pinned_buffers.append(memory_obj)
                    paths.append(path)
                    prefix_keys.append(key)
            except BaseException:
                self._release_disk_preparation(
                    lookup_id, pinned_metas, mem_objs, len(pinned_buffers)
                )
                raise

            if not mem_objs:
                return []

            started = threading.Event()

            def execute_read(**kwargs):
                started.set()
                self._prefetch_worker_context.active = True
                try:
                    try:
                        return self.batched_async_load_bytes_from_disk(**kwargs)
                    except Exception:
                        raise
                    except BaseException as exc:
                        raise RuntimeError("Disk prefetch worker terminated") from exc
                finally:
                    self._prefetch_worker_context.active = False

            try:
                return await self.disk_worker.submit_task(
                    "prefetch",
                    execute_read,
                    paths=paths,
                    keys=prefix_keys,
                    memory_objs=mem_objs,
                    pinned_metas=pinned_metas,
                )
            except BaseException:
                if not started.is_set():
                    self._release_disk_preparation(
                        lookup_id, pinned_metas, mem_objs, len(pinned_buffers)
                    )
                raise

    async def batched_async_contains(
        self,
        lookup_id: str,
        keys: list[CacheEngineKey],
        pin: bool = False,
    ) -> int:
        num_hit_counts = 0
        with self.disk_lock:
            for key in keys:
                if key not in self.dict:
                    return num_hit_counts
                if pin:
                    self.dict[key].pin()
                    self.keys_in_request.append(key)
                num_hit_counts += 1
        return num_hit_counts

    async def batched_async_contains_with_pin_lease(
        self, lookup_id: str, keys: list[CacheEngineKey]
    ) -> tuple[int, list[DiskLookupPinLease]]:
        leases: list[DiskLookupPinLease] = []
        failed_pins = []
        with self._lifecycle_condition:
            if self._close_started:
                raise RuntimeError("Disk backend is closing")
            self._active_lookups = getattr(self, "_active_lookups", 0) + 1
        try:
            try:
                with self.disk_lock:
                    try:
                        for key in keys:
                            meta = self.dict.get(key)
                            if meta is None:
                                break
                            meta.pin()
                            leases.append(DiskLookupPinLease(meta))
                    except BaseException:
                        for lease in reversed(leases):
                            try:
                                lease.metadata.unpin()
                                lease.active = False
                            except Exception:
                                logger.warning(
                                    "Failed to roll back disk pin", exc_info=True
                                )
                                failed_pins.append(lease)
                        raise
            finally:
                if failed_pins:
                    queue = self._disk_release_queue()
                    queue.add(
                        (
                            (lookup_id, None, _DiskPinRelease(self, lease))
                            for lease in failed_pins
                        ),
                        release_references=False,
                    )
            return len(leases), leases
        finally:
            with self._lifecycle_condition:
                self._active_lookups -= 1
                self._lifecycle_condition.notify_all()

    def _disk_release_queue(self) -> PrefetchReleaseQueue:
        with self._lifecycle_condition:
            queue = getattr(self, "_rollback_release_queue", None)
            if queue is None:
                cpu = getattr(self, "local_cpu_backend", None)
                queue = getattr(cpu, "prefetch_release_queue", None)
                if queue is None:
                    queue = PrefetchReleaseQueue()
                self._rollback_release_queue = queue
            return queue

    def _release_owned_lookup_leases(self, lookup_id, leases) -> None:
        self._disk_release_queue().add(
            [(lookup_id, None, _DiskPinRelease(self, lease)) for lease in leases],
            release_references=False,
        )

    def _release_disk_preparation(
        self, lookup_id, pinned_metas, memory_objs, pinned_buffer_count: int
    ) -> None:
        queue = self._disk_release_queue()
        queue.add(
            [
                (lookup_id, None, _DiskPinRelease(self, DiskLookupPinLease(meta)))
                for meta in pinned_metas
            ],
            release_references=False,
        )
        queue.add(
            [
                (lookup_id, obj, index < pinned_buffer_count)
                for index, obj in enumerate(memory_objs)
            ]
        )

    def _release_disk_io_pin(self, key, meta: DiskCacheMetadata) -> None:
        self._disk_release_queue().add(
            [(key, None, _DiskPinRelease(self, DiskLookupPinLease(meta)))],
            release_references=False,
        )

    def _release_disk_buffer(self, key, memory_obj: MemoryObj) -> None:
        self._disk_release_queue().add([(key, memory_obj, True)])

    def _release_disk_reference(self, key, memory_obj: MemoryObj) -> None:
        self._disk_release_queue().add([(key, memory_obj, False)])

    def release_lookup_pin_lease(self, leases: list[DiskLookupPinLease]) -> None:
        with self.disk_lock:
            for lease in leases:
                if lease.active:
                    try:
                        lease.metadata.unpin()
                        lease.active = False
                    except Exception:
                        logger.warning(
                            "Failed to release disk lookup pin", exc_info=True
                        )

    @_lmcache_nvtx_annotate
    @torch.inference_mode()
    def async_save_bytes_to_disk(
        self,
        key: CacheEngineKey,
        memory_obj: MemoryObj,
        on_complete_callback: Optional[Callable[[CacheEngineKey], None]] = None,
    ) -> None:
        """
        Convert KV to bytes and async store bytes to disk.

        :param on_complete_callback: Optional callback invoked after the disk
            write completes for this key. Callback exceptions are caught and
            logged.
        """
        size = 0
        usage_counted = False
        staged_path = None
        path = None

        def cleanup_staging():
            if staged_path is not None:
                try:
                    os.remove(staged_path)
                except FileNotFoundError:
                    pass
                except OSError:
                    logger.exception(
                        "Failed to remove disk staging file %s", staged_path
                    )

        try:
            kv_chunk = memory_obj.tensor
            if kv_chunk is None:
                raise ValueError(f"Cannot save disk key {key} without a tensor")
            buffer = memory_obj.byte_array
            path = self._key_to_path(key)
            size = len(buffer)
            with self.disk_lock:
                self.usage += size
                usage_counted = True
                self.stats_monitor.update_local_storage_usage(self.usage)

            descriptor, staged_path = tempfile.mkstemp(
                prefix=os.path.basename(path) + ".", suffix=".tmp", dir=self.path
            )
            os.close(descriptor)
            self.write_file(buffer, staged_path)
            physical_size = memory_obj.get_physical_size()
            shape = memory_obj.metadata.shape
            dtype = memory_obj.metadata.dtype
            fmt = memory_obj.metadata.fmt
            cached_positions = memory_obj.metadata.cached_positions
            self.insert_key(
                key,
                physical_size,
                shape,
                dtype,
                fmt,
                cached_positions=cached_positions,
                staged_path=staged_path,
            )
        except Exception:
            logger.exception("Disk put failed for key %s", key)
            with self.disk_lock:
                published = False
                if key in self.dict and staged_path is not None and path is not None:
                    try:
                        published = os.path.samefile(staged_path, path)
                    except OSError:
                        pass
                if not published:
                    if usage_counted:
                        self.usage -= size
                        try:
                            self.stats_monitor.update_local_storage_usage(self.usage)
                        except Exception:
                            logger.exception(
                                "Failed to update disk usage after put error"
                            )
                    self.current_cache_size -= memory_obj.get_physical_size()
                    if key not in self.dict:
                        self.cache_policy.update_on_force_evict(key)
            cleanup_staging()
            try:
                self._release_disk_reference(key, memory_obj)
            finally:
                self.disk_worker.remove_put_task(key)
            return

        cleanup_staging()
        try:
            self._release_disk_reference(key, memory_obj)
        finally:
            self.disk_worker.remove_put_task(key)

        # Call the completion callback if provided
        if on_complete_callback is not None:
            try:
                on_complete_callback(key)
            except Exception as e:
                logger.warning("on_complete_callback failed for key %s: %s", key, e)

    @_lmcache_nvtx_annotate
    def _finish_prefetched_chunk(
        self,
        path: str,
        key: CacheEngineKey,
        memory_obj: MemoryObj,
        pinned_meta: DiskCacheMetadata,
    ) -> Optional[MemoryObj]:
        """Read one prefetched chunk. Safe to run on the disk-read pool.

        The read itself does not hold ``disk_lock``. Metadata and the pin
        taken before the read are updated under that lock. A failed read
        drops the staging buffer and the pin, and returns ``None``.
        """
        failure: Optional[BaseException] = None
        try:
            self.read_file(key, memory_obj.byte_array, path)
            with self.disk_lock:
                meta = self.dict.get(key)
                if meta is not pinned_meta:
                    raise KeyError(f"Disk metadata changed for {key}")
                memory_obj.metadata.cached_positions = meta.cached_positions
        except BaseException as exc:
            failure = exc
        try:
            with self.disk_lock:
                pinned_meta.unpin()
        except Exception as exc:
            logger.warning("Failed to release disk I/O pin", exc_info=True)
            self._release_disk_io_pin(key, pinned_meta)
            if failure is None:
                failure = exc
        if failure is not None:
            self._release_disk_buffer(key, memory_obj)
            if not isinstance(failure, Exception):
                raise failure
            logger.warning("Disk prefetch failed for %s: %s", key, failure)
            return None
        return memory_obj

    def batched_async_load_bytes_from_disk(
        self,
        paths: list[str],
        keys: list[CacheEngineKey],
        memory_objs: list[MemoryObj],
        write_back: bool = False,
        pinned_metas: Optional[list[DiskCacheMetadata]] = None,
    ) -> list[MemoryObj]:
        """Load prefetched chunks on the disk-read pool.

        ``disk_io_threads`` workers read at once. The returned list is the
        contiguous prefix: a failed chunk is released, and any chunk after
        that hole is released too, even if its read finished.
        """
        del write_back
        if not memory_objs:
            return []
        if pinned_metas is None:
            with self.disk_lock:
                pinned_metas = [self.dict[key] for key in keys]
        logger.debug("Executing `async_load_bytes` from disk.")

        def read_one(path, key, memory_obj, pinned_meta):
            self._prefetch_worker_context.active = True
            try:
                try:
                    return self._finish_prefetched_chunk(
                        path, key, memory_obj, pinned_meta
                    ), None
                except BaseException as exc:
                    return None, exc
            finally:
                self._prefetch_worker_context.active = False

        def release_buffer(memory_obj):
            self._release_disk_buffer(None, memory_obj)

        futures = []
        error: Optional[BaseException] = None
        never_started = []
        try:
            if not (len(paths) == len(keys) == len(memory_objs) == len(pinned_metas)):
                raise ValueError("Disk prefetch inputs have different lengths")
            for path, key, memory_obj, pinned_meta in zip(
                paths, keys, memory_objs, pinned_metas, strict=True
            ):
                futures.append(
                    self._read_thread_pool.submit(
                        read_one, path, key, memory_obj, pinned_meta
                    )
                )
        except BaseException as exc:
            error = exc
            never_started.extend(
                range(len(futures), max(len(memory_objs), len(pinned_metas)))
            )

        loaded: list[Optional[MemoryObj]] = []
        for index, future in enumerate(futures):
            try:
                memory_obj, task_error = future.result()
            except BaseException as exc:
                if future.cancelled():
                    never_started.append(index)
                memory_obj, task_error = None, exc
            loaded.append(memory_obj)
            if error is None and task_error is not None:
                error = task_error

        # All submitted reads are finished before their buffers are reclaimed.
        for index in never_started:
            if index < len(pinned_metas):
                try:
                    with self.disk_lock:
                        pinned_metas[index].unpin()
                except Exception:
                    logger.warning("Failed to release disk I/O pin", exc_info=True)
                    key = keys[index] if index < len(keys) else None
                    self._release_disk_io_pin(key, pinned_metas[index])
            if index < len(memory_objs):
                release_buffer(memory_objs[index])

        prefix: list[MemoryObj] = []
        if error is None:
            for memory_obj in loaded:
                if memory_obj is None:
                    break
                prefix.append(memory_obj)
        for memory_obj in loaded[len(prefix) :]:
            if memory_obj is not None:
                release_buffer(memory_obj)
        if error is not None:
            raise RuntimeError("Disk prefetch worker terminated") from error
        return prefix

    def load_bytes_from_disk(
        self,
        key: CacheEngineKey,
        path: str,
        dtype: torch.dtype,
        shape: torch.Size,
        fmt: MemoryFormat,
    ) -> Optional[MemoryObj]:
        """
        Load bytearray from disk.
        """

        memory_obj = self.local_cpu_backend.allocate(
            shape, dtype, fmt, purpose="preload"
        )
        assert memory_obj is not None, "Memory allocation failed during disk load."

        try:
            buffer = memory_obj.byte_array
            self.read_file(key, buffer, path)
            with self.disk_lock:
                meta = self.dict.get(key)
                if meta is None or meta.path != path:
                    memory_obj.ref_count_down()
                    return None
                memory_obj.metadata.cached_positions = meta.cached_positions
            return memory_obj
        except Exception:
            logger.warning("Failed to load disk chunk %s", key, exc_info=True)
            memory_obj.ref_count_down()
            return None

    def write_file(self, buffer, path):
        start_time = time.time()
        size = len(buffer)
        if size % self.os_disk_bs != 0 or not self.use_odirect:
            with open(path, "wb") as f:
                written = f.write(buffer)
        else:
            fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_DIRECT, 0o644)
            try:
                written = os.write(fd, buffer)
            finally:
                os.close(fd)
        if written != size:
            raise OSError(f"Short disk write: wrote {written} of {size} bytes")
        disk_write_time = time.time() - start_time
        if disk_write_time > 0:
            logger.debug(
                "Disk write size: %s bytes, Bandwidth: %.2f MB/s",
                size,
                size / disk_write_time / 1e6,
            )
        else:
            logger.debug("Disk write size: %s bytes", size)

    @_lmcache_nvtx_annotate
    def read_file(self, key, buffer, path):
        start_time = time.time()
        size = len(buffer)
        fblock_aligned = size % self.os_disk_bs == 0
        if not fblock_aligned and self.use_odirect:
            logger.warning(
                "Cannot use O_DIRECT for this file, "
                "size is not aligned to disk block size."
            )

        if not fblock_aligned or not self.use_odirect:
            with open(path, "rb") as f:
                read_bytes = f.readinto(buffer)
        else:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
            with os.fdopen(fd, "rb", buffering=0) as fdo:
                read_bytes = fdo.readinto(buffer)
        if read_bytes != size:
            raise EOFError(f"Short disk read for {key}: {read_bytes} of {size} bytes")

        disk_read_time = time.time() - start_time
        if disk_read_time > 0:
            logger.debug(
                "Disk read size: %s bytes, Bandwidth: %.2f MB/s",
                size,
                size / disk_read_time / 1e6,
            )
        else:
            logger.debug("Disk read size: %s bytes", size)

    def get_allocator_backend(self) -> LocalCPUBackend:
        return self.local_cpu_backend

    def close(self) -> None:
        context = getattr(self, "_prefetch_worker_context", None)
        if context is not None and getattr(context, "active", False):
            raise RuntimeError("Cannot close disk backend from its prefetch thread")
        sync_context = getattr(self, "_sync_read_worker_context", None)
        if sync_context is not None and getattr(sync_context, "active", False):
            raise RuntimeError("Cannot close disk backend from its sync read thread")
        is_put_thread = getattr(self.disk_worker, "is_put_thread", None)
        if callable(is_put_thread) and is_put_thread() is True:
            raise RuntimeError("Cannot close disk backend from its put thread")
        check_context = getattr(self.disk_worker, "check_close_context", None)
        if callable(check_context):
            check_context()
        with self._lifecycle_condition:
            if getattr(self, "_sync_read_threads", {}).get(threading.get_ident(), 0):
                raise RuntimeError("Cannot close disk backend from an active sync read")
            if self._put_submission_threads.get(threading.get_ident(), 0):
                raise RuntimeError(
                    "Cannot close disk backend from an active put submission"
                )
            while self._closing:
                self._lifecycle_condition.wait()
            if self._closed:
                return
            self._close_started = True
            self._closing = True
            self._lifecycle_condition.wait_for(
                lambda: (
                    self._active_put_submissions == 0
                    and getattr(self, "_active_prefetches", 0) == 0
                    and getattr(self, "_active_lookups", 0) == 0
                    and getattr(self, "_active_sync_reads", 0) == 0
                )
            )
        try:
            queue = getattr(self, "_rollback_release_queue", None)
            if queue is not None and not queue.retry():
                raise RuntimeError("Cannot close with failed disk pin releases")
            self._read_thread_pool.shutdown(wait=True)
            self.disk_worker.close()
            # A put may have handed off a failed release while close waited.
            queue = getattr(self, "_rollback_release_queue", None)
            if queue is not None and not queue.retry():
                raise RuntimeError("Cannot close with failed disk pin releases")
            if self.batched_msg_sender is not None:
                self.batched_msg_sender.close()
        except BaseException:
            with self._lifecycle_condition:
                self._closing = False
                self._lifecycle_condition.notify_all()
            raise
        with self._lifecycle_condition:
            self._closed = True
            self._closing = False
            self._lifecycle_condition.notify_all()
