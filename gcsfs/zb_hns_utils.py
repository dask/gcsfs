import asyncio
import collections
import concurrent.futures
import contextlib
import ctypes
import datetime
import functools
import inspect
import logging
import os
import sys
import threading
import weakref
from io import BytesIO

from fsspec.asyn import FSTimeoutError
from google.api_core.exceptions import FailedPrecondition, NotFound
from google.cloud.storage import Blob, Bucket
from google.cloud.storage.asyncio.async_appendable_object_writer import (
    _DEFAULT_FLUSH_INTERVAL_BYTES,
    AsyncAppendableObjectWriter,
)
from google.cloud.storage.asyncio.async_multi_range_downloader import (
    AsyncMultiRangeDownloader,
)

from gcsfs.retry import GenerationMismatchError
from gcsfs.telemetry import manager as telemetry_manager
from gcsfs.telemetry.context import GRPC_METADATA_KEY

try:
    from google.cloud.storage.asyncio.async_appendable_object_writer import (
        Preconditions,
    )
except ImportError:  # releases before googleapis/google-cloud-python#18641
    Preconditions = None

MRD_MAX_RANGES = 1000  # MRD supports up to 1000 ranges per request
ZERO_COPY_BIDI_READ_ENV_VAR = "GCS_PYTHON_CLIENT_ZERO_COPY_BIDI_READ"
try:
    DEFAULT_CONCURRENCY = int(os.environ.get("DEFAULT_GCSFS_CONCURRENCY", "4"))
except ValueError:
    DEFAULT_CONCURRENCY = 4
MAX_PREFETCH_SIZE = 256 * 1024 * 1024
logger = logging.getLogger("gcsfs")

SUPPORTED_FIXED_KEY_METADATA = {
    "content_encoding": "contentEncoding",
    "cache_control": "cacheControl",
    "content_disposition": "contentDisposition",
    "content_language": "contentLanguage",
    "custom_time": "customTime",
}


try:
    # A private handle to the interpreter: ctypes.pythonapi shares one function
    # object per symbol with every other library in the process, so setting
    # argtypes there would be a process-wide mutation.
    _pythonapi = ctypes.PyDLL(ctypes.pythonapi._name, handle=ctypes.pythonapi._handle)

    PyBytes_FromStringAndSize = _pythonapi.PyBytes_FromStringAndSize
    PyBytes_FromStringAndSize.argtypes = (ctypes.c_void_p, ctypes.c_ssize_t)
    PyBytes_FromStringAndSize.restype = ctypes.py_object

    PyBytes_AsString = _pythonapi.PyBytes_AsString
    PyBytes_AsString.argtypes = (ctypes.py_object,)
    PyBytes_AsString.restype = ctypes.c_void_p

    class _PyBuffer(ctypes.Structure):
        _fields_ = [
            ("buf", ctypes.c_void_p),
            ("obj", ctypes.c_void_p),
            ("len", ctypes.c_ssize_t),
            ("itemsize", ctypes.c_ssize_t),
            ("readonly", ctypes.c_int),
            ("ndim", ctypes.c_int),
            ("format", ctypes.c_char_p),
            ("shape", ctypes.c_void_p),
            ("strides", ctypes.c_void_p),
            ("suboffsets", ctypes.c_void_p),
            ("internal", ctypes.c_void_p),
        ]

    # PyDLL raises the pending Python exception itself when a call returns -1,
    # so PyObject_GetBuffer needs no return-code check at the call site.
    PyObject_GetBuffer = _pythonapi.PyObject_GetBuffer
    PyObject_GetBuffer.argtypes = (
        ctypes.py_object,
        ctypes.POINTER(_PyBuffer),
        ctypes.c_int,
    )
    PyObject_GetBuffer.restype = ctypes.c_int
    PyBuffer_Release = _pythonapi.PyBuffer_Release
    PyBuffer_Release.argtypes = (ctypes.POINTER(_PyBuffer),)
    PyBuffer_Release.restype = None
    HAS_CPYTHON_API = True
except Exception:
    PyBytes_FromStringAndSize = None
    PyBytes_AsString = None
    PyObject_GetBuffer = None
    PyBuffer_Release = None
    HAS_CPYTHON_API = False


def _enable_zero_copy_bidi_read():
    """Opt into google-cloud-storage's zero-copy BidiReadObject parser unless already set."""
    os.environ.setdefault(ZERO_COPY_BIDI_READ_ENV_VAR, "1")


@functools.lru_cache(maxsize=32)
def _method_accepts_memoryview(download_ranges_attr):
    try:
        params = inspect.signature(download_ranges_attr).parameters
    except (TypeError, ValueError):
        return False
    return "accepts_memoryview" in params


def _download_ranges_kwargs(mrd_type):
    """Extra keyword arguments for ``mrd_type.download_ranges()``.

    google-cloud-storage releases with ``download_ranges(accepts_memoryview=)``
    can hand each chunk over as a memoryview of the received gRPC message
    instead of copying it into ``bytes`` first; the zonal read sinks
    (``BytesIO``, ``PartialView``, ``DirectMemmoveBuffer``) copy from any
    buffer, so ask for that. Older releases get no extra argument.
    """
    attr = getattr(mrd_type, "download_ranges", None)
    try:
        supported = _method_accepts_memoryview(attr)
    except TypeError:
        supported = False
    return {"accepts_memoryview": True} if supported else {}


async def init_mrd(
    grpc_client,
    bucket_name,
    object_name,
    generation=None,
    cache_type=None,
    cache_source=None,
):
    """
    Creates the AsyncMultiRangeDownloader using an existing client.
    Wraps Google API errors into standard Python exceptions.
    """
    from gcsfs.core import _get_cache_type_header_value

    _enable_zero_copy_bidi_read()

    metadata = []
    cache_val = _get_cache_type_header_value(cache_type, cache_source)
    if cache_val:
        metadata.append(("x-goog-api-client", cache_val))

    encoded = telemetry_manager.default_usage_tracker.encode_features()
    if encoded:
        metadata.append((GRPC_METADATA_KEY, encoded))

    kwargs = {}
    if metadata:
        kwargs["metadata"] = metadata

    try:
        return await AsyncMultiRangeDownloader.create_mrd(
            grpc_client, bucket_name, object_name, generation, **kwargs
        )
    except NotFound:
        # We wrap the error here to match standard Python error handling
        # and avoid leaking Google API exceptions to users.
        raise FileNotFoundError(f"{bucket_name}/{object_name}")


async def download_range(offset, length, mrd):
    """
    Downloads a byte range from the file asynchronously.
    """
    # If length = 0, mrd returns till end of file, so handle that case here
    if length == 0:
        return b""
    buffer = BytesIO()
    await mrd.download_ranges(
        [(offset, length, buffer)], **_download_ranges_kwargs(type(mrd))
    )
    data = buffer.getvalue()
    bytes_downloaded = len(data)

    if length != bytes_downloaded:
        logger.warning(
            f"Short read detected for {mrd.bucket_name}/{mrd.object_name}! "
            f"Requested {length} bytes but downloaded {bytes_downloaded} bytes."
        )

    logger.debug(
        f"Requested {length} bytes from offset {offset}, downloaded {bytes_downloaded} "
        f"bytes from mrd path: {mrd.bucket_name}/{mrd.object_name}"
    )
    return data


async def download_ranges(ranges, mrd):
    """
    Downloads multiple byte ranges from the file asynchronously in a single batch.

    Args:
        ranges: List of (offset, length) tuples to download. Max 1000 ranges allowed.
        mrd: AsyncMultiRangeDownloader instance

    Returns:
        List of bytes objects, one for each range
    """
    # Prepare tasks: Filter out empty ranges and create buffers immediately
    # Structure: (original_index, offset, length, buffer)
    # Calling MRD with length=0 returns till end of file. We handle zero-length
    # ranges by returning b"" without calling MRD. So only create tasks for length > 0

    if len(ranges) > MRD_MAX_RANGES:
        raise ValueError("Invalid input - number of ranges cannot be more than 1000")

    tasks = [
        (i, off, length, BytesIO())
        for i, (off, length) in enumerate(ranges)
        if length > 0
    ]

    # Execute Download
    if tasks:
        # The MRD expects list of (offset, length, buffer)
        # We extract these from our task list
        await mrd.download_ranges(
            [(off, length, buf) for _, off, length, buf in tasks],
            **_download_ranges_kwargs(type(mrd)),
        )

    # Map results back to their original positions
    results = [b""] * len(ranges)
    for i, _, _, buffer in tasks:
        results[i] = buffer.getvalue()

    # Log stats
    total_requested = sum(r[1] for r in ranges)
    total_downloaded = sum(len(r) for r in results)

    if total_requested != total_downloaded:
        logger.warning(
            f"Short read detected for {mrd.bucket_name}/{mrd.object_name}! "
            f"Requested {total_requested} bytes but downloaded {total_downloaded} bytes."
        )

    if logger.isEnabledFor(logging.DEBUG):
        requested_ranges_to_log = [(r[0], r[1]) for r in ranges]
        logger.debug(
            f"mrd path: {mrd.bucket_name}/{mrd.object_name} | "
            f"Requested {len(ranges)} ranges: {requested_ranges_to_log} | "
            f"total bytes requested: {total_requested} | "
            f"total bytes downloaded: {total_downloaded}"
        )

    return results


def _normalize_kms_generation(generation):
    """Validate and normalize ``generation`` to ``int`` when ``kms_key_name`` is set."""
    if isinstance(generation, bool) or not isinstance(generation, (int, str)):
        raise ValueError(
            f"generation must be a non-negative integer, got {generation!r}"
        )
    try:
        gen_int = int(generation)
    except ValueError as e:
        raise ValueError(
            f"generation must be a non-negative integer, got {generation!r}"
        ) from e
    if gen_int < 0:
        raise ValueError(
            f"generation must be a non-negative integer, got {generation!r}"
        )
    return gen_int


def build_blob(
    bucket,
    key,
    content_type,
    metadata,
    fixed_key_metadata,
    storage_class,
    kms_key_name,
    generation=None,
):
    """Returns the ``Blob`` describing the object to create.

    A value of ``None`` (or an empty ``metadata`` or ``kms_key_name``) leaves
    its field unset. ``metadata`` keys and values are sent as strings.
    ``fixed_key_metadata`` keys other than the ones in
    ``SUPPORTED_FIXED_KEY_METADATA`` are ignored.
    """
    blob = Blob(key, Bucket(None, bucket), generation=generation)
    if content_type is not None:
        blob.content_type = content_type
    if metadata:
        blob.metadata = {
            str(k): "" if v is None else str(v) for k, v in metadata.items()
        }
    if storage_class is not None:
        blob.storage_class = storage_class
    if kms_key_name:
        if "/cryptoKeyVersions/" in kms_key_name:
            raise ValueError(
                "kms_key_name must not include /cryptoKeyVersions/: GCS encrypts "
                "new objects with the key's primary version."
            )
        blob.kms_key_name = kms_key_name
    fixed_key_metadata = fixed_key_metadata or {}
    for name in SUPPORTED_FIXED_KEY_METADATA:
        value = fixed_key_metadata.get(name)
        if value is None:
            continue
        if name == "custom_time":
            if isinstance(value, str):
                value = datetime.datetime.fromisoformat(value)
            # Blob.custom_time expects UTC.
            if value.tzinfo is not None:
                value = value.astimezone(datetime.timezone.utc)
        setattr(blob, name, value)
    return blob


async def init_aaow(
    grpc_client,
    bucket_name,
    object_name,
    generation=None,
    flush_interval_bytes=None,
    if_generation_match=None,
    storage_class=None,
    kms_key_name=None,
    content_type=None,
    metadata=None,
    fixed_key_metadata=None,
):
    """
    Creates and opens the AsyncAppendableObjectWriter.

    ``if_generation_match=0`` creates the object only if it does not exist;
    a positive value overwrites only that generation (requires a
    google-cloud-storage release whose writer accepts ``preconditions``).
    A failed precondition raises ``FileExistsError`` for ``0`` and
    ``GenerationMismatchError`` otherwise; without ``if_generation_match`` the
    SDK's ``FailedPrecondition`` propagates unchanged.

    ``storage_class`` is passed to the writer only when set. RCU buckets
    default new objects to ``STANDARD``, which appendable writes reject, so
    writes to them must request ``"RAPID"``; Zonal buckets already default to
    ``RAPID`` and leave it unset.

    ``kms_key_name`` encrypts newly created or overwritten objects via
    ``AsyncAppendableObjectWriter.from_blob`` (requires a google-cloud-storage
    release whose ``AsyncAppendableObjectWriter.from_blob`` accepts
    ``Preconditions``). Combining ``kms_key_name`` with a positive
    ``generation`` raises ``ValueError`` because ``AppendObjectSpec`` resumes an
    existing object without reading ``Blob`` metadata.

    ``content_type``, ``metadata`` and ``fixed_key_metadata`` are set on the
    ``Blob`` of a newly created or overwritten object. Appends to an existing
    generation ignore them with a warning.
    """
    writer_options = {}
    # Only pass flush_interval_bytes if the user explicitly provided a
    # non-default flush interval.
    if flush_interval_bytes and flush_interval_bytes != _DEFAULT_FLUSH_INTERVAL_BYTES:
        writer_options["FLUSH_INTERVAL_BYTES"] = flush_interval_bytes
    kwargs = {}
    if generation is not None and if_generation_match is not None:
        # generation > 0 appends to an existing object and generation=0 already
        # means create-only, so a generation precondition cannot apply. Check
        # here because if_generation_match=0 is mapped to generation=0 below.
        raise ValueError(
            "if_generation_match cannot be combined with an explicit generation"
        )
    if kms_key_name and generation is not None:
        gen_int = _normalize_kms_generation(generation)
        if gen_int > 0:
            raise ValueError(
                "kms_key_name cannot be set for an existing object generation"
            )
        generation = gen_int
    if if_generation_match == 0:
        # Every SDK release maps generation=0 to WriteObjectSpec(if_generation_match=0).
        generation = 0
    elif if_generation_match is not None:
        if Preconditions is None:
            raise NotImplementedError(
                "if_generation_match > 0 on zonal and RCU buckets requires a google-cloud-storage "
                "release whose AsyncAppendableObjectWriter accepts Preconditions"
            )
        kwargs["preconditions"] = Preconditions(if_generation_match=if_generation_match)
    has_metadata = bool(content_type or metadata or fixed_key_metadata)
    if has_metadata and generation not in (None, 0, "0"):
        # AppendObjectSpec resumes the existing object and ignores the resource.
        ignored = {
            "content_type": content_type,
            "metadata": metadata,
            "fixed_key_metadata": fixed_key_metadata,
        }
        logger.warning(
            "%s ignored when appending to an existing object.",
            ", ".join(name for name, value in ignored.items() if value),
        )
        has_metadata = False
    if kms_key_name or has_metadata:
        if kms_key_name and Preconditions is None:
            raise NotImplementedError(
                "kms_key_name on Zonal buckets requires a google-cloud-storage "
                "release whose AsyncAppendableObjectWriter.from_blob accepts Preconditions."
            )
        # Released from_blob takes no generation argument and passes
        # blob.generation to the writer, so create-only puts 0 on the Blob.
        blob = build_blob(
            bucket_name,
            object_name,
            content_type,
            metadata,
            fixed_key_metadata,
            storage_class,
            kms_key_name,
            generation,
        )
        if kms_key_name:
            kwargs["generation"] = generation
        writer = AsyncAppendableObjectWriter.from_blob(
            client=grpc_client,
            blob=blob,
            writer_options=writer_options,
            **kwargs,
        )
    else:
        if storage_class is not None:
            kwargs["storage_class"] = storage_class
        writer = AsyncAppendableObjectWriter(
            client=grpc_client,
            bucket_name=bucket_name,
            object_name=object_name,
            generation=generation,
            writer_options=writer_options,
            **kwargs,
        )
    encoded = telemetry_manager.default_usage_tracker.encode_features()
    open_kwargs = {"metadata": [(GRPC_METADATA_KEY, encoded)]} if encoded else {}
    try:
        await writer.open(**open_kwargs)
    except FailedPrecondition as e:
        if if_generation_match is None:
            # No precondition was requested (e.g. appending to a finalized
            # object), so this is not a generation mismatch.
            raise
        if if_generation_match:
            raise GenerationMismatchError(
                f"{bucket_name}/{object_name}", if_generation_match
            ) from e
        raise FileExistsError(f"{bucket_name}/{object_name}") from e
    return writer


async def close_mrd(mrd):
    """
    Closes the AsyncMultiRangeDownloader gracefully.
    Logs a warning if closing fails, instead of raising an exception.
    """
    if mrd:
        try:
            await mrd.close()
        except Exception as e:
            logger.warning(
                f"Error closing AsyncMultiRangeDownloader for {mrd.bucket_name}/{mrd.object_name}: {e}"
            )


async def close_aaow(aaow, finalize_on_close=False):
    """
    Closes the AsyncAppendableObjectWriter.
    Logs a warning if closing fails, and re-raises the error when finalizing,
    so that a failed finalize is not reported as a successful write. Closes
    that do not finalize, such as the abort paths, stay best-effort.
    """
    if aaow:
        try:
            await aaow.close(finalize_on_close=finalize_on_close)
        except Exception as e:
            logger.warning(
                f"Error closing AsyncAppendableObjectWriter for {aaow.bucket_name}/{aaow.object_name}: {e}"
            )
            if finalize_on_close:
                raise


# Default timeout for synchronous teardowns when no explicit timeout is configured.
DEFAULT_TEARDOWN_TIMEOUT_SECONDS = 60.0

# Strong references for background tasks scheduled via loop.create_task().
# Without holding external references, Python's asyncio event loop may allow
# pending tasks to be garbage-collected mid-execution ("Task was destroyed but
# it is pending").
_deferred_close_tasks = set()
_deferred_close_lock = threading.Lock()


def _on_loop_thread(loop):
    """Returns True if the current thread is servicing the given event loop."""
    if loop is None:
        return False
    try:
        return asyncio.get_running_loop() is loop
    except RuntimeError:
        return False


def _defer_task(
    loop,
    coro,
    description="deferred task",
    logger=None,
    log_level=logging.WARNING,
):
    """Schedules a coroutine as a tracked background task on ``loop``.

    Retains a strong reference in ``_deferred_close_tasks`` until completion to
    prevent asyncio garbage collection from discarding pending tasks mid-flight,
    and ensures unhandled task exceptions are retrieved and logged.
    """
    task = loop.create_task(coro)
    with _deferred_close_lock:
        _deferred_close_tasks.add(task)

    def _on_done(t):
        with _deferred_close_lock:
            _deferred_close_tasks.discard(t)
        if not t.cancelled():
            exc = t.exception()
            if exc:
                log = logger or logging.getLogger("gcsfs")
                log.log(
                    log_level,
                    "%s failed during asynchronous execution: %s",
                    description,
                    exc,
                    exc_info=(type(exc), exc, exc.__traceback__),
                )

    task.add_done_callback(_on_done)
    return task


def sync_teardown(
    loop,
    func_or_coro,
    *args,
    timeout=None,
    description="teardown",
    **kwargs,
):
    """Safely runs an async teardown coroutine on ``loop`` from synchronous context.

    Schedules via :func:`asyncio.run_coroutine_threadsafe` or defers on the loop
    thread to prevent deadlocks.
    """
    coro = func_or_coro(*args, **kwargs) if callable(func_or_coro) else func_or_coro
    if not asyncio.iscoroutine(coro):
        return

    if sys.is_finalizing():
        coro.close()
        return

    if loop is None or not loop.is_running() or loop.is_closed():
        coro.close()
        raise RuntimeError(f"Skipping {description}: no usable IO loop available.")

    if _on_loop_thread(loop):
        _defer_task(loop, coro, description=description, log_level=logging.ERROR)
        return

    try:
        future = asyncio.run_coroutine_threadsafe(coro, loop)
    except RuntimeError:
        coro.close()
        raise RuntimeError(f"Skipping {description}: event loop is closed.")

    if timeout is not None and timeout <= 0:
        return

    try:
        return future.result(timeout)
    except concurrent.futures.TimeoutError:
        raise FSTimeoutError(f"{description} did not complete within {timeout}s.")


class PartialView:
    """A bounded memory writer providing robust overfill/underfill constraint validations."""

    def __init__(self, parent, start_offset, expected_size):
        self.parent = parent
        self.start_offset = start_offset
        self.expected_size = expected_size
        self.current_offset = 0
        self._view_lock = threading.Lock()

    def write(self, data):
        """
        Schedules a write operation to memory mapping.
        """
        owned_view = None
        if type(data) is not bytes:
            # Any C-contiguous buffer-protocol object, as an unsigned-byte view
            # so len() is the byte count the memmove and accounting rely on.
            try:
                with memoryview(data) as view:
                    if not view.c_contiguous:
                        raise TypeError("underlying buffer is not C-contiguous")
                    if view.nbytes == 0:
                        data = b""
                    elif (
                        view.nbytes == self.parent.expected_size
                        and view.nbytes
                        <= DirectMemmoveBuffer.THRESHOLD_BYTES_FOR_SCHEDULING
                    ):
                        # A small chunk covering the whole buffer: one copy into
                        # new bytes takes the bytes fastpath, which is cheaper
                        # than allocating and copying through ctypes.
                        data = view.tobytes()
                    else:
                        owned_view = view.cast("B")
                        data = owned_view
            except (TypeError, BufferError) as e:
                raise ValueError(
                    f"Expected a contiguous bytes-like object, but got {type(data)}: {e}"
                ) from None

        try:
            size = len(data)
            with self._view_lock:
                if self.current_offset + size > self.expected_size:
                    error_msg = (
                        f"Attempted to write {size} bytes "
                        f"at offset {self.current_offset}. "
                        f"Max capacity is {self.expected_size} bytes."
                    )
                    raise BufferError(error_msg)

                abs_offset = self.start_offset + self.current_offset
                self.current_offset += size

            return self.parent._submit_write(abs_offset, data, size)
        except BaseException:
            if owned_view is not None:
                owned_view.release()
            raise

    def close(self):
        """
        Validates boundaries enforcing complete local payload consistency.
        """
        if self.current_offset < self.expected_size:
            error_msg = (
                f"Expected {self.expected_size} bytes, "
                f"but only received {self.current_offset} bytes. "
                f"Buffer contains uninitialized data."
            )
            raise BufferError(error_msg)


class DirectMemmoveBuffer:
    """
    A buffer-like object that writes data directly to memory asynchronously.

    This class provides an interface that queues `ctypes.memmove` operations
    to a thread pool executor. It provides synchronous backpressure: if `max_pending`
    operations are currently writing, the `write()` call will safely block the
    calling thread (e.g., an asyncio loop) until capacity frees up.

    Memory allocation is natively deferred. If the payload precisely aligns
    with expected bounds sequentially, it gracefully overrides manual memmoves
    using true Zero-Copy payload replacement safely under the hood.

    A chunk handed to `write()` may be copied on an executor thread after the
    call returns, so its memory must stay valid and unchanged until the
    returned future completes. `bytes` chunks are immutable; the memoryview
    chunks of google-cloud-storage's zero-copy parser reference the received
    message, which is immutable and kept alive by the view (documented on
    `AsyncMultiRangeDownloader.download_ranges`).

    Note: This class is now strictly Thread-Safe
    """

    THRESHOLD_BYTES_FOR_SCHEDULING = 128 * 1024

    def __init__(self, expected_size, executor, max_pending=5):
        """
        Initializes the DirectMemmoveBuffer.

        Args:
            expected_size (int): The total amount of bytes expected to populate memory.
            executor (concurrent.futures.Executor): The thread pool executor to run the
                memmove operations. The lifecycle of this executor is managed by the caller.
            max_pending (int, optional): The maximum number of pending write operations
                allowed in the queue. Defaults to 5.
        """
        self.expected_size = expected_size
        self.executor = executor

        # Volatile state variables. Must only be amended while holding self._lock.
        self._pending_count = 0
        self._error = None
        self._total_bytes_written = 0
        self._stop_accepting_writes = False
        self._is_closed = False

        # Track allocated (start, end) intervals to prevent overlapping views.
        self._allocated_intervals = []

        # PyBytes Native Pointers & Allocation tracking natively handled
        self._result_bytes = None
        self._start_address = None

        # Primitives:
        # 1. semaphore: Provides backpressure by limiting the number of active tasks.
        # 2. _lock: Protects mutations to the volatile state variables above.
        # 3. _done_event: Signals when the queue of active background tasks reaches zero.
        self.semaphore = threading.Semaphore(max_pending)
        self._lock = threading.Lock()
        self._done_event = threading.Event()
        self._done_event.set()

    def get_view(self, offset, size):
        """Constructs secure mapped offset references correctly handling constraint layouts."""
        if offset < 0 or offset + size > self.expected_size:
            raise ValueError("Invalid view requested: exceeds physical boundaries!")

        start = offset
        end = offset + size

        with self._lock:
            if self._stop_accepting_writes or self._is_closed:
                raise ValueError("Cannot get view on a closed/closing buffer.")

            # Enforce Write-Once memory semantics: prevent overlapping views
            for a_start, a_end in self._allocated_intervals:
                if max(start, a_start) < min(end, a_end):
                    raise ValueError(
                        f"Overlapping view requested: [{start}, {end}) "
                        f"overlaps with already allocated view [{a_start}, {a_end})"
                    )

            self._allocated_intervals.append((start, end))

        return PartialView(self, offset, size)

    def _decrement_pending(self):
        """Helper to cleanly release concurrency primitives after a task finishes."""
        self.semaphore.release()
        with self._lock:
            self._pending_count -= 1
            if self._pending_count == 0:
                self._done_event.set()

    def _submit_write(self, dest_offset, data, size):
        if size == 0:
            with self._lock:
                if self._stop_accepting_writes or self._is_closed:
                    raise ValueError("I/O operation on closed buffer.")
                if self._error:
                    raise self._error

            fut = concurrent.futures.Future()
            fut.set_result(None)
            return fut

        self.semaphore.acquire()

        try:
            with self._lock:
                if self._stop_accepting_writes or self._is_closed:
                    raise ValueError("I/O operation on closed buffer.")

                if self._error:
                    raise self._error

                if self._result_bytes is None:
                    if (
                        dest_offset == 0
                        and size == self.expected_size
                        and type(data) is bytes
                    ):
                        # fastpath: a bytes chunk covering the whole buffer is the
                        # result itself. Not taken for memoryview chunks over the
                        # scheduling threshold, which alias the gRPC message.
                        self._result_bytes = data
                        self.semaphore.release()  # Release because we skip the executor
                        fut = concurrent.futures.Future()
                        fut.set_result(None)
                        self._total_bytes_written += size
                        return fut
                    if HAS_CPYTHON_API:
                        self._result_bytes = PyBytes_FromStringAndSize(
                            None, self.expected_size
                        )
                        self._start_address = PyBytes_AsString(self._result_bytes)
                    else:
                        self._result_bytes = bytearray(self.expected_size)
                        self._start_address = (
                            -1
                        )  # Dummy value to pass the defensive check below

                # Defensive programming: gracefully catch internal overwrite attempts
                if self._start_address is None:
                    raise BufferError(
                        "Attempted to execute standard write over a Zero-Copied payload."
                    )

                if self._pending_count == 0:
                    self._done_event.clear()
                self._pending_count += 1

        except BaseException:
            self.semaphore.release()
            raise

        if size <= self.THRESHOLD_BYTES_FOR_SCHEDULING:
            # Fast path, no need to send it to executor
            try:
                self._do_memmove(dest_offset, data, size)
            except BaseException:
                # The exception is already captured in self._error by _do_memmove
                pass

            fut = concurrent.futures.Future()
            local_err = self._error
            if local_err:
                fut.set_exception(local_err)
            else:
                fut.set_result(None)
            return fut
        else:
            try:
                # Slow path, schedule it on executor.
                return self.executor.submit(self._do_memmove, dest_offset, data, size)
            except BaseException as e:
                with self._lock:
                    self._error = e
                self._decrement_pending()
                raise e

    def _do_memmove(self, dest_offset, data, size):
        try:
            with self._lock:
                if self._error:
                    return

            # Isolate pointer math to CPython only.
            # PyPy uses memory-safe native slice assignment.
            if HAS_CPYTHON_API:
                dest = self._start_address + dest_offset
                if type(data) is bytes:
                    ctypes.memmove(dest, data, size)
                else:
                    # ctypes.memmove only accepts bytes; borrow the raw
                    # pointer of any other buffer via the buffer protocol
                    # (PyObject_GetBuffer raises if data does not support it).
                    view = _PyBuffer()
                    PyObject_GetBuffer(data, ctypes.byref(view), 0)
                    try:
                        ctypes.memmove(dest, view.buf, size)
                    finally:
                        PyBuffer_Release(ctypes.byref(view))
            else:
                memoryview(self._result_bytes)[dest_offset : dest_offset + size] = data

            with self._lock:
                self._total_bytes_written += size

        except BaseException as e:
            with self._lock:
                if self._error is None:
                    self._error = e
            raise
        finally:
            if isinstance(data, memoryview):
                # PartialView.write's private byte view: stop exporting the
                # source before the write future completes.
                data.release()
            self._decrement_pending()

    def get_value(self):
        with self._lock:
            if self._error:
                raise self._error
            if not self._is_closed:
                raise RuntimeError("Buffer is still not closed yet!")
            if self._result_bytes is None and self.expected_size == 0:
                return b""
            if self._total_bytes_written < self.expected_size:
                raise BufferError(
                    f"Buffer incomplete: Expected {self.expected_size} bytes but "
                    f"only populated {self._total_bytes_written}. Returning this "
                    f"payload would leak uninitialized memory."
                )

            if not isinstance(self._result_bytes, bytes):
                return bytes(self._result_bytes)

            return self._result_bytes

    def close(self):
        """
        Locks the buffer preventing further incoming writes, waits for all pending
        write operations to complete, and checks for errors.
        """
        with self._lock:
            self._stop_accepting_writes = True

        self._done_event.wait()
        with self._lock:
            self._is_closed = True
            if self._error:
                raise self._error


async def _close_mrds(mrds, raise_exception=False):
    """Close a list of MRDs asynchronously."""
    if not mrds:
        return
    results = await asyncio.gather(
        *(mrd.close() for mrd in mrds), return_exceptions=True
    )
    for r in results:
        if isinstance(r, Exception):
            if raise_exception:
                raise r
            logger.warning("Error closing MRD: %s", r)


class MRDPool:
    """Manages a pool of AsyncMultiRangeDownloader objects with on-demand scaling.

    When constructed by `MRDPoolCache`, the instance acts as a pool over a shared
    MRD queue and donates its MRDs back to that queue on close.
    """

    def __init__(
        self,
        gcsfs,
        bucket_name,
        object_name,
        generation,
        finalized,
        pool_size,
        cache=None,
        cache_type=None,
        cache_source=None,
    ):
        self.gcsfs = gcsfs
        self.bucket_name = bucket_name
        self.object_name = object_name
        self.generation = generation
        self._cache = cache
        self.cache_type = cache_type
        # Note: MRDPool is shared across requests with different cache configs.
        # self.cache_source reflects the originator of the pool. Dynamic scale-up
        # operations (_create_mrd) will emit this initial cache_source telemetry,
        # even if triggered by a request with a different cache_source.
        self.cache_source = cache_source
        cache_gen = str(generation) if generation is not None else None
        self._key = (bucket_name, object_name, cache_gen, cache_type)
        self.pool_size = pool_size
        self._free_mrds = asyncio.Queue(maxsize=pool_size)
        self._active_count = 0
        # Slots whose stream is still being opened outside the lock. They are
        # already counted in _active_count.
        self._creating_count = 0
        self._lock = asyncio.Lock()
        # Shares _lock. get_mrd() callers wait on it while streams are opening.
        self._cond = asyncio.Condition(self._lock)
        self.details = None
        self.persisted_size = None
        self.finalized = finalized
        self._initialized = False
        self._closed = False

        self._all_mrds = []
        self._rr_index = 0
        # Maps each checked-out AsyncMultiRangeDownloader to its number of active
        # get_mrd() holders. An MRD is only requeued into _free_mrds (or closed,
        # when the pool is closing) by whichever holder releases it LAST, so an
        # MRD still being driven by a round-robin sharer is never closed/requeued
        # out from under it.
        self._inflight = {}
        # Idle cached MRDs skipped because their persisted_size is stale (see
        # _is_stale). close() closes them; closing them in get_mrd() would need
        # an await, and a cancellation there leaks them.
        self._stale_mrds = []

    def _mark_inflight(self, mrd):
        """Record one more holder of `mrd`. Called under self._lock while the MRD
        is handed to exactly one get_mrd() caller."""
        self._inflight[mrd] = self._inflight.get(mrd, 0) + 1

    def _release_inflight(self, mrd):
        """Drop one holder of `mrd`; return True iff this was the LAST holder
        (so the caller must now requeue or close it).

        Both helpers only do synchronous dict mutations with no `await`, so they
        are atomic under asyncio even though get_mrd's finally runs WITHOUT
        self._lock."""
        count = self._inflight.get(mrd, 0) - 1
        if count > 0:
            self._inflight[mrd] = count
            return False
        self._inflight.pop(mrd, None)
        return True

    async def _notify_all(self):
        """Wake every get_mrd() caller waiting for a stream to finish opening.

        Callers wrap this in asyncio.shield() so that a cancellation while
        waiting for the lock cannot drop the wakeup.
        """
        async with self._cond:
            self._cond.notify_all()

    async def _create_mrd(self):
        await self.gcsfs._get_grpc_client()
        mrd = await init_mrd(
            self.gcsfs.grpc_client,
            self.bucket_name,
            self.object_name,
            self.generation,
            cache_type=self.cache_type,
            cache_source=self.cache_source,
        )
        return mrd

    def _is_stale(self, mrd):
        """True if an idle cached MRD has an out-of-date persisted size.

        Appends keep an unfinalized object's generation, and so does finalizing
        it afterwards, so the cache can hold idle MRDs under this pool's key
        whose persisted_size differs from the pool's. Reject any size mismatch
        once finalized, or smaller sizes while unfinalized.
        """
        if not (
            isinstance(self.persisted_size, int) and isinstance(mrd.persisted_size, int)
        ):
            return False
        if self.finalized:
            return mrd.persisted_size != self.persisted_size
        return mrd.persisted_size < self.persisted_size

    def _take_idle_mrd(self):
        """Pops the first idle cached MRD that is not stale, or returns None.

        Stale MRDs are parked in _stale_mrds until close().
        """
        if self._cache is None:
            return None
        while True:
            mrd = self._cache.get_idle_mrd(self._key)
            if mrd is None or not self._is_stale(mrd):
                return mrd
            self._stale_mrds.append(mrd)

    async def initialize(self):
        """Initializes the MRDPool by creating the first downloader instance."""
        async with self._cond:
            if self._closed:
                raise RuntimeError("Cannot initialize a closed MRDPool.")

            if not self._initialized and self._active_count == 0:
                if self.finalized:
                    # Reuse an idle cached MRD only when its persisted_size
                    # matches the finalized size.
                    size = (self.details or {}).get("size")
                    if isinstance(size, int):
                        self.persisted_size = size
                    mrd = self._take_idle_mrd() or await self._create_mrd()
                else:
                    # Always create a new MRD for unfinalized objects to get the up-to-date persisted_size
                    mrd = await self._create_mrd()
                self._all_mrds.append(mrd)
                if mrd.persisted_size is not None:
                    self.persisted_size = mrd.persisted_size
                self._free_mrds.put_nowait(mrd)
                self._active_count += 1

            self._initialized = True

    @contextlib.asynccontextmanager
    async def get_mrd(self):
        """
        Dynamically provisions MRDs using an async context manager.

        If a downloader is available in the pool, it is yielded immediately. If the
        pool is empty but hasn't reached `pool_size`, a new downloader is spawned
        on demand or fetched from the cache. Cached downloaders with a stale
        `persisted_size` (smaller when unfinalized, or different when finalized)
        are skipped. Automatically returns the downloader to the free queue upon
        exit.

        Yields:
            AsyncMultiRangeDownloader: An active downloader ready for requests.

        Raises:
            Exception: Bubbles up any exceptions encountered during MRD creation.
        """
        mrd = None
        create_new = False
        notify_waiters = False

        async with self._cond:
            while True:
                if self._closed:
                    raise RuntimeError("MRDPool is closed.")

                if not self._free_mrds.empty():
                    mrd = self._free_mrds.get_nowait()
                    break

                if self._active_count < self.pool_size:
                    # Scale up: reuse an idle stream from the cache if there
                    # is one, otherwise open a new one.
                    mrd = self._take_idle_mrd()
                    if mrd is not None:
                        self._active_count += 1
                        self._all_mrds.append(mrd)
                        break
                    # Reserve the slot now and open the stream below, outside
                    # the lock, so concurrent callers open streams in parallel.
                    self._active_count += 1
                    self._creating_count += 1
                    create_new = True
                    break

                if self._creating_count > 0:
                    # Every slot is taken and some streams are still opening.
                    # Wait for them so the round-robin below can spread
                    # callers over all pool_size streams.
                    await self._cond.wait()
                    continue

                if self._all_mrds:
                    # Pool is full and the queue is empty: share a busy MRD in
                    # round-robin fashion. The MRD now has multiple holders;
                    # refcounting ensures it is requeued/closed only once the
                    # LAST holder is done with it.
                    mrd = self._all_mrds[self._rr_index % len(self._all_mrds)]
                    self._rr_index = (self._rr_index + 1) % len(self._all_mrds)
                    break

                # If the queue was empty (pool is full and sharing is disabled), this blocks
                # until a holder returns an MRD.
                # NOTE: the lock is intentionally held across this await -- get_mrd's finally
                # returns MRDs via put_nowait WITHOUT the lock, so a waiter blocked
                # here is still unblocked by a concurrent release (no deadlock).
                mrd = await self._free_mrds.get()
                break

            # mrd is None only when this caller is opening a new stream. That
            # stream is marked in flight below, once it is open.
            if mrd is not None:
                self._mark_inflight(mrd)

        if create_new:
            # Open the stream outside the lock. The bookkeeping after it has no
            # await, so a cancellation cannot land between the stream opening
            # and the pool tracking it (or giving the slot back).
            try:
                mrd = await self._create_mrd()
            except BaseException:
                self._active_count -= 1
                self._creating_count -= 1
                # Let a waiter retry the freed slot.
                await asyncio.shield(self._notify_all())
                raise
            self._creating_count -= 1
            # Waiters wait for every in-flight open, so only the last one to
            # finish wakes them. No await between the decrement and this check,
            # so exactly one creator sees zero.
            notify_waiters = self._creating_count == 0
            if self._closed:
                # close() already woke every waiter.
                self._active_count -= 1
                await close_mrd(mrd)
                raise RuntimeError("MRDPool is closed.")
            self._all_mrds.append(mrd)
            self._mark_inflight(mrd)

        try:
            if notify_waiters:
                # Inside the try so a cancellation here still requeues the new
                # MRD via the finally below.
                await asyncio.shield(self._notify_all())
            yield mrd
        finally:
            # Intentionally lock-free (see note above). Only the holder that
            # releases the MRD last requeues or closes it, so a round-robin
            # sharer is never torn down by a peer or by close().
            if self._release_inflight(mrd):
                if self._closed:
                    await close_mrd(mrd)
                else:
                    self._free_mrds.put_nowait(mrd)

    async def close(self):
        """
        Cleanly shut down all MRDs.

        Iterates through all instantiated downloaders and releases them back to
        the cache if available, otherwise closes them.

        In-flight MRDs are not touched here; the last get_mrd() holder closes them on return once _closed is set.
        """
        async with self._cond:
            if self._closed:
                return
            self._closed = True
            # Waiters in get_mrd() wake up, see _closed and raise.
            self._cond.notify_all()

            free_mrds = []
            while not self._free_mrds.empty():
                free_mrds.append(self._free_mrds.get_nowait())
            stale_mrds, self._stale_mrds = self._stale_mrds, []

            try:
                if self._cache is not None:
                    await self._cache.release(self._key, free_mrds)
                else:
                    await _close_mrds(free_mrds, raise_exception=True)
            finally:
                self._all_mrds.clear()
                # Stale MRDs never go back to the cache. Errors closing them
                # are only logged so they cannot hide an error from above.
                await _close_mrds(stale_mrds, raise_exception=False)


def _drain_queue(q):
    if q is None:
        return []
    items = list(q)
    q.clear()
    return items


class MRDPoolCache:
    """Filesystem-level cache of MRD pools.

    Keyed by (bucket, object, generation). Idle pools are kept in an LRU cache
    and evicted when exceeding `max_idle_pools`.

    Lifecycle:
    1. `get()` returns an `MRDPool`.
    2. When the pool is closed, it returns its MRDs to this cache via `release()`.
    3. When a key's refcount hits zero, it becomes eligible for LRU eviction.
    """

    def __init__(self, gcsfs, max_idle_pools: int = 16, max_queue_size: int = 8):
        """
        Initializes the MRDPoolCache.

        Args:
            gcsfs (ExtendedGcsFileSystem): The filesystem instance.
            max_idle_pools (int, optional): Maximum number of idle pools to retain. Defaults to 16.
            max_queue_size (int, optional): Maximum number of idle MRDs per key. Defaults to 8.
        """
        self._gcsfs = weakref.ref(gcsfs)
        self._max_idle_pools = max_idle_pools
        self._max_queue_size = max_queue_size
        self._mrd_queues = {}
        self._refcounts = {}
        self._evictable_keys = collections.OrderedDict()
        self._closed = False

    def get_idle_mrd(self, key):
        """Gets an MRD from the queue for the given key."""
        if self._closed:
            return None
        queue = self._mrd_queues.get(key)
        if queue:
            return queue.popleft()
        return None

    def _incref(self, key):
        """Mark `key` as in use: ensure its queue exists, bump refcount,
        and remove the key from the evictable set so it can't be LRU'd out
        while a caller still holds the pool.
        """
        if key not in self._mrd_queues:
            self._mrd_queues[key] = collections.deque()
        self._refcounts[key] = self._refcounts.get(key, 0) + 1
        self._evictable_keys.pop(key, None)

    def _decref(self, key):
        """Release one reference on `key`. When the last reference goes,
        mark the key evictable and run LRU eviction. Returns MRDs whose
        keys were evicted and must be closed by the caller.
        """
        refcount = self._refcounts.get(key, 0) - 1
        if refcount > 0:
            self._refcounts[key] = refcount
            return []

        self._refcounts.pop(key, None)
        if self._closed:
            return []

        self._evictable_keys[key] = None
        mrds_to_close = []
        while len(self._evictable_keys) > self._max_idle_pools:
            evict_key, _ = self._evictable_keys.popitem(last=False)
            mrds_to_close.extend(_drain_queue(self._mrd_queues.pop(evict_key, None)))
        return mrds_to_close

    async def get(
        self,
        bucket_name,
        object_name,
        generation,
        pool_size,
        cache_type=None,
        cache_source=None,
    ):
        """
        Gets an MRDPool for the specified object.

        Args:
            bucket_name (str): Name of the bucket.
            object_name (str): Name of the object.
            generation (int): Object generation.
            pool_size (int): Requested pool size.
            cache_type (str, optional): The cache type string.
            cache_source (str, optional): The cache source string.

        Returns:
            MRDPool: An initialized MRDPool instance.
        """
        if self._closed:
            raise RuntimeError("MRDPoolCache is closed.")
        fs = self._gcsfs()
        if fs is None:
            raise RuntimeError("ExtendedGcsFileSystem has been garbage collected.")

        path = f"{bucket_name}/{object_name}"
        if fs.version_aware and generation is not None:
            # _info re-splits the path: keep a key ending in "#<digits>" intact
            # by making the generation the final selector.
            path = f"{path}#{generation}"
        info = await fs._info(path, generation=generation)
        if generation is None:
            generation = info.get("generation")
        cache_gen = str(generation) if generation is not None else None
        key = (bucket_name, object_name, cache_gen, cache_type)
        finalized = info.get("timeFinalized") is not None

        self._incref(key)
        mrd_pool = MRDPool(
            fs,
            bucket_name,
            object_name,
            generation,
            finalized,
            pool_size,
            cache=self,
            cache_type=cache_type,
            cache_source=cache_source,
        )
        if info is not None:
            mrd_pool.details = info

        try:
            await mrd_pool.initialize()
        except BaseException:
            # Init failed. `mrd_pool.close()` donates any partial MRDs back
            # via release() and drops the refcount we just took. If that was
            # the last reference, purge the key entirely.
            await mrd_pool.close()
            mrds_to_close = []
            if key not in self._refcounts:
                self._evictable_keys.pop(key, None)
                mrds_to_close = _drain_queue(self._mrd_queues.pop(key, None))
            await _close_mrds(mrds_to_close, raise_exception=False)
            raise

        return mrd_pool

    async def release(self, key, mrds):
        """
        Releases MRDs back to the cache or closes them if necessary.

        Args:
            key (tuple): Cache key (bucket, object, generation).
            mrds (list): List of MRDs to release.
        """
        mrds_to_close = []
        mrd_queue = self._mrd_queues.get(key)
        if mrd_queue is not None:
            for mrd in mrds:
                if len(mrd_queue) < self._max_queue_size:
                    mrd_queue.append(mrd)
                else:
                    mrds_to_close.append(mrd)
        else:
            mrds_to_close.extend(mrds)

        mrds_to_close.extend(self._decref(key))
        await _close_mrds(mrds_to_close, raise_exception=False)

    async def close(self):
        """
        Closes the cache and all pooled MRDs.
        """
        if self._closed:
            return
        mrds_to_close = []
        for q in self._mrd_queues.values():
            mrds_to_close.extend(_drain_queue(q))
        self._mrd_queues.clear()
        self._refcounts.clear()
        self._evictable_keys.clear()
        self._closed = True
        await _close_mrds(mrds_to_close, raise_exception=True)
