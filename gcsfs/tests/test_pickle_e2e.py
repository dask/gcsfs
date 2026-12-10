"""
End-to-end pickling tests: gcsfs objects are pickled in the test process,
unpickled in a fresh child process and used there for real I/O.

What a child does after unpickling: reads data, lists, gets info and writes a new
object, which the parent then reads back. The child records, inside its own
process, the ``X-Goog-Storage-Gcsfs-Features`` header of every HTTP request (at the
aiohttp layer) and the ``x-goog-storage-gcsfs-features`` gRPC metadata of every
read/write stream it opens and every Storage Control call. Reads and appends sent
on an already open stream carry no metadata of their own and are not recorded.
Each recorded value must decode and name a gcsfs method.

Where these run (every Cloud Build e2e suite, real GCS; see cloudbuild/run_tests.sh):
- The filesystem, read-file and mapper tests run on ``TEST_BUCKET`` in every
  suite: regional (``standard``, ``zonal``), HNS (``hns``), Zonal (``zonal-core``),
  RCU (``rcu``) and HNS RCU (``hns-rcu``). They look up the bucket layout and
  check the data path the child used: ZonalFile and gRPC reads on Zonal and RCU
  buckets, gRPC writes on Zonal buckets, HTTP otherwise.
- The HNS test runs where ``GCSFS_RUN_HNS_TESTS`` is set (``hns``, ``zonal``,
  ``hns-rcu``).
- The Zonal test runs where ``GCSFS_RUN_RAPID_TESTS`` is set, on the Zonal bucket
  (``zonal``) or the RCU bucket (``rcu``, ``hns-rcu``; there it also checks
  ``rcu_rapid_write=True``).
- The cross-zone RCU test runs where ``GCSFS_CROSS_ZONE_RCU_TEST_BUCKET`` is set
  (``rcu``).
- GitHub CI: the fake GCS emulator (HNS, Zonal and RCU tests are skipped).

Each test prints the bucket layout and the data path it checked
(``[pickle-e2e] ...``).

The cloudpickle cases are skipped when cloudpickle is not installed.

Start methods: ``spawn`` and ``forkserver`` (where available) only. ``fork`` is
not used: forking after ExtendedGcsFileSystem has made gRPC calls can hang the
child (gRPC is not fork-safe; see fsspec/gcsfs#379), and spawn/forkserver are what
DataLoader, Dask and multiprocessing default to on most platforms.
"""

from __future__ import annotations

import base64
import importlib.util
import logging
import multiprocessing
import os
import pickle
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from concurrent.futures.process import BrokenProcessPool
from urllib.parse import urlparse

import pytest

from gcsfs.tests.conftest import (
    _close_gcs,
    requires_hns,
    requires_rapid,
    requires_real_gcs,
)
from gcsfs.tests.settings import (
    TEST_BUCKET,
    TEST_CROSS_ZONE_RCU_BUCKET,
    TEST_HNS_BUCKET,
    TEST_ZONAL_BUCKET,
)

START_METHODS = [
    m for m in ("spawn", "forkserver") if m in multiprocessing.get_all_start_methods()
]
# The start method and the serializer are independent, so cloudpickle runs on
# spawn only; this keeps the real-GCS runtime down.
_NO_CLOUDPICKLE = pytest.mark.skipif(
    importlib.util.find_spec("cloudpickle") is None,
    reason="cloudpickle is not installed",
)
CASES = [
    pytest.param(
        m,
        ser,
        id=f"{m}-{ser}",
        marks=[_NO_CLOUDPICKLE] if ser == "cloudpickle" else [],
    )
    for m, ser in [
        ("spawn", "pickle"),
        ("spawn", "cloudpickle"),
        ("forkserver", "pickle"),
    ]
    if m in START_METHODS
]
CHILD_TIMEOUT = 120
DATA = b"0123456789abcdef" * 64  # 1 KiB
MID = 100  # read position at pickling time

# ---------------------------------------------------------------------------
# Child side. These run inside the worker process.
# ---------------------------------------------------------------------------

_records: list[dict] = []


def _feature_value(pairs, key):
    for k, v in pairs or ():
        if str(k).lower() == key:
            return v.decode() if isinstance(v, bytes) else v
    return ""


def _child_init(gcs_netloc):
    """Install request recorders in the worker process (runs once per worker)."""
    # Telemetry must be on in the child for the header assertions.
    os.environ.pop("DO_NOT_TRACK", None)
    os.environ.pop("GCSFS_NO_TELEMETRY", None)

    import aiohttp

    from gcsfs.telemetry.context import GRPC_METADATA_KEY, HTTP_HEADER_KEY

    http_key = HTTP_HEADER_KEY.lower()
    orig_request = aiohttp.ClientSession._request

    async def recording_request(self, method, str_or_url, *args, **kwargs):
        url = urlparse(str(str_or_url))
        if url.netloc == gcs_netloc:
            _records.append(
                {
                    "via": "http",
                    "call": f"{method} {url.path}",
                    "header": _feature_value(
                        (kwargs.get("headers") or {}).items(), http_key
                    ),
                }
            )
        return await orig_request(self, method, str_or_url, *args, **kwargs)

    aiohttp.ClientSession._request = recording_request

    try:
        import grpc
        from google.cloud import storage_control_v2
        from google.cloud.storage.asyncio.async_appendable_object_writer import (
            AsyncAppendableObjectWriter,
        )
        from google.cloud.storage.asyncio.async_multi_range_downloader import (
            AsyncMultiRangeDownloader,
        )
    except ImportError:
        return

    orig_create_mrd = AsyncMultiRangeDownloader.create_mrd  # bound classmethod

    async def create_mrd(*args, **kwargs):
        _records.append(
            {
                "via": "grpc",
                "call": "BidiReadObject",
                "header": _feature_value(kwargs.get("metadata"), GRPC_METADATA_KEY),
            }
        )
        return await orig_create_mrd(*args, **kwargs)

    AsyncMultiRangeDownloader.create_mrd = staticmethod(create_mrd)

    orig_open = AsyncAppendableObjectWriter.open

    async def writer_open(self, *args, **kwargs):
        _records.append(
            {
                "via": "grpc",
                "call": "BidiWriteObject",
                "header": _feature_value(kwargs.get("metadata"), GRPC_METADATA_KEY),
            }
        )
        return await orig_open(self, *args, **kwargs)

    AsyncAppendableObjectWriter.open = writer_open

    class _RecordingControlPlaneInterceptor(grpc.aio.UnaryUnaryClientInterceptor):
        async def intercept_unary_unary(
            self, continuation, client_call_details, request
        ):
            method = client_call_details.method
            _records.append(
                {
                    "via": "grpc",
                    "call": method.decode() if isinstance(method, bytes) else method,
                    "header": _feature_value(
                        client_call_details.metadata, GRPC_METADATA_KEY
                    ),
                }
            )
            return await continuation(client_call_details, request)

    transport_cls = storage_control_v2.StorageControlAsyncClient.get_transport_class(
        "grpc_asyncio"
    )
    orig_create_channel = transport_cls.create_channel

    def recording_create_channel(*args, **kwargs):
        interceptors = list(kwargs.get("interceptors") or [])
        interceptors.append(_RecordingControlPlaneInterceptor())
        kwargs["interceptors"] = interceptors
        return orig_create_channel(*args, **kwargs)

    transport_cls.create_channel = staticmethod(recording_create_channel)


def _loads(serializer, blob):
    """Start each task from a clean state, then unpickle."""
    from gcsfs.core import GCSFileSystem
    from gcsfs.extended_gcsfs import ExtendedGcsFileSystem

    # Workers are reused across tests; without this, unpickling could return a
    # filesystem cached by an earlier task instead of building a new one.
    GCSFileSystem.clear_instance_cache()
    ExtendedGcsFileSystem.clear_instance_cache()
    _records.clear()
    if serializer == "cloudpickle":
        import cloudpickle

        return cloudpickle.loads(blob)
    return pickle.loads(blob)


def _result(**kwargs):
    return {"pid": os.getpid(), "records": list(_records), **kwargs}


def _close_child_fs(fs):
    """Close the unpickled filesystem, so a reused worker does not accumulate
    aiohttp sessions and gRPC channels across tasks."""
    try:
        _close_gcs(fs)
    except Exception as e:  # best effort, the task result is already computed
        logging.warning(f"Failed to close child filesystem: {e}")


def _child_use_fs(serializer, blob, prefix, new_path, finalize):
    fs = _loads(serializer, blob)
    try:
        info = fs.info(f"{prefix}/data.bin")
        out = dict(
            cls=f"{type(fs).__module__}.{type(fs).__name__}",
            cat=fs.cat(f"{prefix}/data.bin"),
            ls=sorted(fs.ls(prefix, detail=False)),
            size=info["size"],
            generation=str(info.get("generation")),
        )
        kwargs = {"finalize_on_close": True} if finalize else {}
        fs.pipe(
            new_path,
            b"written-by-child-" + bytes(str(os.getpid()), "ascii"),
            **kwargs,
        )
    finally:
        _close_child_fs(fs)
    return _result(**out)


def _child_use_file(serializer, blob):
    f = _loads(serializer, blob)
    try:
        out = dict(
            cls=f"{type(f).__module__}.{type(f).__name__}",
            loc=f.loc,
            generation=str(f.generation),
            cache=f.cache.name,
            cache_source=f.cache_source,
            closed=f.closed,
            mode=f.mode,
        )
        out["rest"] = f.read()
        f.seek(0)
        out["head"] = f.read(MID)
    finally:
        f.close()
        _close_child_fs(f.fs)
    return _result(**out)


def _child_use_mapper(serializer, blob, new_key):
    # A mapper write takes no options, so on a Zonal bucket it uses gcsfs's
    # default and leaves the object unfinalized (still readable and removable).
    m = _loads(serializer, blob)
    try:
        out = dict(
            root=m.root,
            value=m["data.bin"],
            keys=sorted(m),
        )
        m[new_key] = b"mapper-written-by-child"
    finally:
        _close_child_fs(m.fs)
    return _result(**out)


def _child_use_hns(serializer, blob, prefix, folder, finalize):
    fs = _loads(serializer, blob)
    try:
        fs.mkdir(folder, create_parents=False)
        kwargs = {"finalize_on_close": True} if finalize else {}
        fs.pipe(f"{folder}/inner.bin", b"inner", **kwargs)
        out = dict(
            cls=f"{type(fs).__module__}.{type(fs).__name__}",
            cat=fs.cat(f"{prefix}/data.bin"),
            inner=fs.cat(f"{folder}/inner.bin"),
            ls=sorted(fs.ls(prefix, detail=False)),
            folder_type=fs.info(folder)["type"],
        )
    finally:
        _close_child_fs(fs)
    return _result(**out)


# ---------------------------------------------------------------------------
# Parent side.
# ---------------------------------------------------------------------------


class _Child:
    """A reusable worker process for one start method, with recorders installed.

    A task that times out keeps its worker busy, and a crashed worker breaks the
    pool; either way the worker is killed and the pool dropped, so the next task
    (and teardown) gets a fresh process instead of queueing behind it.
    """

    def __init__(self, start_method, netloc):
        self.start_method = start_method
        self._netloc = netloc
        self._executor = None

    def _pool(self):
        if self._executor is None:
            self._executor = ProcessPoolExecutor(
                max_workers=1,
                mp_context=multiprocessing.get_context(self.start_method),
                initializer=_child_init,
                initargs=(self._netloc,),
            )
        return self._executor

    def discard(self):
        """Kill the worker and drop the pool without waiting for its task."""
        executor, self._executor = self._executor, None
        if executor is None:
            return
        # ProcessPoolExecutor has no public way to stop a running task.
        for proc in list((getattr(executor, "_processes", None) or {}).values()):
            proc.kill()
        executor.shutdown(wait=False, cancel_futures=True)

    def close(self):
        executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    def run(self, fn, *args):
        future = self._pool().submit(fn, *args)
        try:
            res = future.result(timeout=CHILD_TIMEOUT)
        except BaseException as exc:
            if not future.done() or isinstance(
                exc, (FutureTimeoutError, BrokenProcessPool)
            ):
                self.discard()
            raise
        assert res["pid"] != os.getpid()
        return res


@pytest.fixture(scope="module")
def _workers():
    """One reusable worker process per (start method, endpoint netloc)."""
    children = {}

    def get(start_method, netloc):
        key = (start_method, netloc)
        if key not in children:
            children[key] = _Child(start_method, netloc)
        return children[key]

    try:
        yield get
    finally:
        for c in children.values():
            c.close()


@pytest.fixture
def child(_workers, start_method, request):
    for name in ("gcs", "gcs_hns", "extended_gcsfs"):
        if name in request.fixturenames:
            netloc = urlparse(request.getfixturevalue(name)._location).netloc
            break
    else:
        from gcsfs.core import _location

        netloc = urlparse(_location()).netloc
    return _workers(start_method, netloc)


def _dumps(serializer, obj):
    if serializer == "cloudpickle":
        import cloudpickle

        return cloudpickle.dumps(obj)
    return pickle.dumps(obj)


def _assert_requests_tagged(records, expect_grpc=False):
    from gcsfs.telemetry.features_proto import GcsfsFeatures, GcsfsMethod

    assert records, "the child sent no requests to GCS"
    for r in records:
        assert r["header"], f"{r['via']} request {r['call']} has no feature header"
        try:
            decoded = GcsfsFeatures.deserialize(base64.urlsafe_b64decode(r["header"]))
        except Exception as exc:  # pragma: no cover - failure path
            raise AssertionError(
                f"{r['via']} request {r['call']}: undecodable header {r['header']!r}"
            ) from exc
        assert (
            decoded.method != GcsfsMethod.GCSFS_METHOD_UNSPECIFIED
        ), f"{r['via']} request {r['call']} has no method in {decoded}"
    if expect_grpc:
        assert any(r["via"] == "grpc" for r in records), records


def _wait_for_cat(fs, path, deadline=30.0):
    """Read an object written by the child, retrying until a deadline."""
    end = time.monotonic() + deadline
    while True:
        fs.invalidate_cache()
        try:
            return fs.cat(path)
        except FileNotFoundError:
            if time.monotonic() > end:
                raise
            time.sleep(0.5)


def _prefix(bucket):
    # A single path level, so removing it leaves no empty parent folder behind on
    # HNS buckets.
    return f"{bucket}/pickle-e2e-{uuid.uuid4().hex}"


def _cleanup_prefix(fs, prefix):
    """Best-effort removal of a test prefix, like conftest's ``_cleanup_gcs``.

    A cleanup error is logged instead of raised, so it never replaces the test
    result; the tests check their data before cleanup runs.
    """
    try:
        fs.rm(prefix, recursive=True)
    except Exception as e:
        logging.warning(f"Failed to clean up {prefix}: {e}")


def _close_parent_fs(fs):
    """Close a filesystem built with ``skip_instance_cache=True`` by a test.

    The fixtures only close the instances they create; on real GCS each extra
    ExtendedGcsFileSystem holds an aiohttp session and gRPC channels.
    """
    try:
        _close_gcs(fs)
    except Exception as e:
        logging.warning(f"Failed to close filesystem: {e}")


@pytest.fixture
def populate_bucket():
    """Overrides the conftest fixture so ``gcs`` does not upload the shared
    sample files (or clear ``TEST_BUCKET``) around every test.

    These tests write only under their own prefix. ``gcs_hns`` (the HNS test)
    still clears the whole HNS test bucket before and after the test.
    """
    return False


@pytest.fixture
def seeded(gcs):
    prefix = _prefix(TEST_BUCKET)
    gcs.pipe(f"{prefix}/data.bin", DATA)
    gcs.invalidate_cache()
    try:
        yield prefix
    finally:
        _cleanup_prefix(gcs, prefix)


def _data_paths(fs, bucket):
    """Return (layout, grpc_read, grpc_write) for ``fs`` on ``bucket``.

    ``layout`` is None for the core GCSFileSystem, which uses HTTP on every bucket
    type (Zonal buckets included).
    ExtendedGcsFileSystem reads Zonal and RCU buckets over gRPC, and writes over
    gRPC to Zonal buckets (and to RCU buckets with ``rcu_rapid_write``).
    """
    lookup = getattr(fs, "_sync_lookup_bucket_layout", None)
    if lookup is None:
        return None, False, False
    layout = lookup(bucket)
    return layout, layout.uses_grpc_data_path, fs._uses_grpc_write_path(layout)


def _http_calls(records, method, marker):
    return [
        r["call"]
        for r in records
        if r["via"] == "http"
        and r["call"].startswith(f"{method} ")
        and marker in r["call"]
    ]


def _assert_data_paths(label, records, layout, grpc_read, grpc_write=None):
    """Check which data path the child used, and print a summary line.

    gRPC reads open a ``BidiReadObject`` stream; HTTP reads are media downloads
    (``GET .../download/...``). gRPC writes open a ``BidiWriteObject`` stream;
    HTTP writes are uploads (``POST .../upload/...``).
    """
    calls = [r["call"] for r in records]
    grpc_calls = sorted({r["call"] for r in records if r["via"] == "grpc"})
    http_reads = _http_calls(records, "GET", "/download/")
    http_writes = _http_calls(records, "POST", "/upload/")
    if layout is not None:
        layout = "/".join(
            str(getattr(v, "value", v))
            for v in (
                layout.storage_class,
                layout.caching_tier,
                layout.namespace_layout,
            )
        )
    report = (
        f"layout={layout} grpc_read={grpc_read} grpc_write={grpc_write} "
        f"http_requests={sum(r['via'] == 'http' for r in records)} "
        f"http_reads={len(http_reads)} http_writes={len(http_writes)} "
        f"grpc={grpc_calls}"
    )
    print(f"[pickle-e2e] {label}: {report}")
    assert ("BidiReadObject" in calls) == grpc_read, calls
    if not grpc_read:
        assert http_reads, f"expected an HTTP media download: {calls}"
    if grpc_write is not None:
        assert ("BidiWriteObject" in calls) == grpc_write, calls
        if not grpc_write:
            assert http_writes, f"expected an HTTP upload: {calls}"


@pytest.mark.parametrize("start_method,serializer", CASES)
@pytest.mark.parametrize("fs_kind", ["core", "default"])
def test_filesystem_pickled_to_child(gcs, seeded, child, fs_kind, serializer):
    from gcsfs.core import GCSFileSystem

    # gcsfs.GCSFileSystem: ExtendedGcsFileSystem unless the experimental support
    # flag is turned off, in which case it is the core class.
    cls = {"core": GCSFileSystem, "default": type(gcs)}[fs_kind]
    if fs_kind == "default" and cls is GCSFileSystem:
        pytest.skip("the default class is the core class (extended support is off)")
    fs = cls(**gcs.storage_options, skip_instance_cache=True)
    try:
        layout, grpc_read, grpc_write = _data_paths(fs, TEST_BUCKET)
        blob = _dumps(serializer, fs)
    finally:
        _close_parent_fs(fs)
    generation = gcs.info(f"{seeded}/data.bin").get("generation")
    assert generation
    new_path = f"{seeded}/from-child.bin"

    res = child.run(_child_use_fs, serializer, blob, seeded, new_path, grpc_write)

    assert res["cls"] == f"{cls.__module__}.{cls.__name__}"
    assert res["cat"] == DATA
    assert res["ls"] == [f"{seeded}/data.bin"]
    assert res["size"] == len(DATA)
    assert res["generation"] == str(generation)
    assert _wait_for_cat(gcs, new_path) == f"written-by-child-{res['pid']}".encode()
    _assert_requests_tagged(res["records"])
    _assert_data_paths(fs_kind, res["records"], layout, grpc_read, grpc_write)


@pytest.mark.parametrize("start_method,serializer", CASES)
@pytest.mark.parametrize(
    "cache_type,cache_source", [(None, "default"), ("readahead", "explicit")]
)
def test_read_file_pickled_to_child(
    gcs, seeded, child, cache_type, cache_source, serializer
):
    layout, grpc_read, _ = _data_paths(gcs, TEST_BUCKET)
    path = f"{seeded}/data.bin"
    generation = gcs.info(path).get("generation")
    assert generation
    kwargs = {"cache_type": cache_type} if cache_type else {}
    with gcs.open(path, "rb", generation=generation, **kwargs) as f:
        f.seek(MID)
        blob = _dumps(serializer, f)
        parent_cache = f.cache.name
        parent_cls = f"{type(f).__module__}.{type(f).__name__}"
        assert f.cache_source == cache_source
    expected_cls = "ZonalFile" if grpc_read else "GCSFile"
    assert parent_cls.endswith(f".{expected_cls}"), (parent_cls, layout)

    res = child.run(_child_use_file, serializer, blob)

    assert res["cls"] == parent_cls
    assert res["mode"] == "rb"
    assert not res["closed"]
    assert res["loc"] == MID
    assert res["generation"] == str(generation)
    # A default cache must stay a default after the reopen, not become explicit.
    assert (res["cache"], res["cache_source"]) == (parent_cache, cache_source)
    assert res["rest"] == DATA[MID:]
    assert res["head"] == DATA[:MID]
    _assert_requests_tagged(res["records"])
    _assert_data_paths(expected_cls, res["records"], layout, grpc_read)


@pytest.mark.parametrize("start_method,serializer", CASES)
def test_mapper_pickled_to_child(gcs, seeded, child, serializer):
    layout, grpc_read, grpc_write = _data_paths(gcs, TEST_BUCKET)
    m = gcs.get_mapper(seeded)
    blob = _dumps(serializer, m)

    res = child.run(_child_use_mapper, serializer, blob, "from-child")

    assert res["root"] == seeded
    assert res["value"] == DATA
    assert res["keys"] == ["data.bin"]
    assert _wait_for_cat(gcs, f"{seeded}/from-child") == b"mapper-written-by-child"
    _assert_requests_tagged(res["records"])
    _assert_data_paths("mapper", res["records"], layout, grpc_read, grpc_write)


@requires_real_gcs
@requires_hns
@pytest.mark.parametrize("start_method,serializer", CASES)
def test_hns_filesystem_pickled_to_child(gcs_hns, child, serializer):
    from gcsfs.extended_gcsfs import ExtendedGcsFileSystem

    fs = ExtendedGcsFileSystem(**gcs_hns.storage_options, skip_instance_cache=True)
    prefix = _prefix(TEST_HNS_BUCKET)
    try:
        layout, grpc_read, grpc_write = _data_paths(fs, TEST_HNS_BUCKET)
        assert layout.is_hierarchical, f"{TEST_HNS_BUCKET} is not HNS: {layout}"
        fs.mkdir(prefix, create_parents=False)
        fs.pipe(f"{prefix}/data.bin", DATA, finalize_on_close=True)
        folder = f"{prefix}/child-folder"
        blob = _dumps(serializer, fs)

        res = child.run(_child_use_hns, serializer, blob, prefix, folder, grpc_write)

        assert res["cls"] == "gcsfs.extended_gcsfs.ExtendedGcsFileSystem"
        assert res["cat"] == DATA
        assert res["inner"] == b"inner"
        assert res["ls"] == sorted([folder, f"{prefix}/data.bin"])
        assert res["folder_type"] == "directory"
        assert _wait_for_cat(fs, f"{folder}/inner.bin") == b"inner"
        # mkdir on an HNS bucket is a Storage Control CreateFolder RPC.
        assert any("CreateFolder" in r["call"] for r in res["records"]), res["records"]
        _assert_requests_tagged(res["records"], expect_grpc=True)
        _assert_data_paths("hns", res["records"], layout, grpc_read, grpc_write)
    finally:
        _cleanup_prefix(fs, prefix)
        _close_parent_fs(fs)


def _zonal_round_trip(fs, bucket, child, serializer, label):
    """Pickle a ZonalFile and ``fs``; read and write from the child on ``bucket``."""
    from gcsfs.zonal_file import ZonalFile

    layout, grpc_read, grpc_write = _data_paths(fs, bucket)
    assert grpc_read, f"{bucket} is neither Zonal nor RCU: {layout}"
    prefix = _prefix(bucket)
    path = f"{prefix}/data.bin"
    try:
        fs.pipe(path, DATA, finalize_on_close=True)
        fs.invalidate_cache()
        generation = fs.info(path).get("generation")
        assert generation
        with fs.open(path, "rb", generation=generation) as f:
            assert isinstance(f, ZonalFile)
            f.seek(MID)
            file_blob = _dumps(serializer, f)
        fs_blob = _dumps(serializer, fs)

        res = child.run(_child_use_file, serializer, file_blob)
        assert res["cls"] == "gcsfs.zonal_file.ZonalFile"
        assert res["loc"] == MID
        assert res["generation"] == str(generation)
        assert res["rest"] == DATA[MID:]
        assert res["head"] == DATA[:MID]
        _assert_requests_tagged(res["records"], expect_grpc=True)
        _assert_data_paths(f"{label} file", res["records"], layout, True)

        new_path = f"{prefix}/from-child.bin"
        res = child.run(
            _child_use_fs, serializer, fs_blob, prefix, new_path, grpc_write
        )
        assert res["cls"] == "gcsfs.extended_gcsfs.ExtendedGcsFileSystem"
        assert res["cat"] == DATA
        assert res["ls"] == [path]
        assert res["generation"] == str(generation)
        assert _wait_for_cat(fs, new_path) == f"written-by-child-{res['pid']}".encode()
        _assert_requests_tagged(res["records"], expect_grpc=True)
        _assert_data_paths(f"{label} fs", res["records"], layout, True, grpc_write)
    finally:
        _cleanup_prefix(fs, prefix)


@requires_real_gcs
@requires_rapid
@pytest.mark.parametrize("start_method,serializer", CASES)
def test_zonal_file_and_filesystem_pickled_to_child(extended_gcsfs, child, serializer):
    """ZonalFile and ExtendedGcsFileSystem on the Zonal (or RCU) test bucket.

    On an RCU bucket this also pickles a filesystem with ``rcu_rapid_write=True``,
    which must keep writing over gRPC in the child.
    """
    _zonal_round_trip(extended_gcsfs, TEST_ZONAL_BUCKET, child, serializer, "rapid")
    if _data_paths(extended_gcsfs, TEST_ZONAL_BUCKET)[0].is_rcu:
        from gcsfs.extended_gcsfs import ExtendedGcsFileSystem

        rapid_fs = ExtendedGcsFileSystem(
            **extended_gcsfs.storage_options,
            rcu_rapid_write=True,
            skip_instance_cache=True,
        )
        try:
            assert _data_paths(rapid_fs, TEST_ZONAL_BUCKET)[2]
            _zonal_round_trip(
                rapid_fs,
                TEST_ZONAL_BUCKET,
                child,
                serializer,
                "rcu_rapid_write",
            )
        finally:
            _close_parent_fs(rapid_fs)


@requires_real_gcs
@requires_rapid
@pytest.mark.skipif(
    not TEST_CROSS_ZONE_RCU_BUCKET,
    reason="GCSFS_CROSS_ZONE_RCU_TEST_BUCKET is not configured",
)
@pytest.mark.parametrize("start_method,serializer", CASES)
def test_cross_zone_rcu_pickled_to_child(extended_gcsfs, child, serializer):
    """ZonalFile and ExtendedGcsFileSystem on an RCU bucket cached in another zone."""
    _zonal_round_trip(
        extended_gcsfs,
        TEST_CROSS_ZONE_RCU_BUCKET,
        child,
        serializer,
        "cross-zone rcu",
    )
