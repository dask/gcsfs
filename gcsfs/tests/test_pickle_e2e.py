"""
End-to-end pickling tests: gcsfs objects are pickled in the test process,
unpickled in a fresh child process and used there for real I/O.

What a child does after unpickling: reads data, lists, gets info and writes a new
object, which the parent then reads back. Every request the child sends to GCS is
recorded inside the child: the ``X-Goog-Storage-Gcsfs-Features`` HTTP header at the
aiohttp layer, and the ``x-goog-storage-gcsfs-features`` gRPC metadata when a
read/write stream is opened or a Storage Control RPC is sent. Each one must decode
and name a gcsfs method.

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
import logging
import multiprocessing
import os
import pickle
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from urllib.parse import urlparse

import pytest

from gcsfs.tests.conftest import requires_hns, requires_rapid, requires_real_gcs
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
CASES = [
    pytest.param(m, ser, id=f"{m}-{ser}")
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
        from google.cloud.storage.asyncio.async_appendable_object_writer import (
            AsyncAppendableObjectWriter,
        )
        from google.cloud.storage.asyncio.async_multi_range_downloader import (
            AsyncMultiRangeDownloader,
        )

        from gcsfs.telemetry.grpc import ControlPlaneTelemetryInterceptor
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

    orig_intercept = ControlPlaneTelemetryInterceptor.intercept_unary_unary

    async def intercept(self, continuation, client_call_details, request):
        async def recording_continuation(details, req):
            method = details.method
            _records.append(
                {
                    "via": "grpc",
                    "call": method.decode() if isinstance(method, bytes) else method,
                    "header": _feature_value(details.metadata, GRPC_METADATA_KEY),
                }
            )
            return await continuation(details, req)

        return await orig_intercept(
            self, recording_continuation, client_call_details, request
        )

    ControlPlaneTelemetryInterceptor.intercept_unary_unary = intercept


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


def _child_use_fs(serializer, blob, prefix, new_path, finalize):
    fs = _loads(serializer, blob)
    info = fs.info(f"{prefix}/data.bin")
    out = dict(
        cls=f"{type(fs).__module__}.{type(fs).__name__}",
        cat=fs.cat(f"{prefix}/data.bin"),
        ls=sorted(fs.ls(prefix, detail=False)),
        size=info["size"],
        generation=str(info.get("generation")),
    )
    kwargs = {"finalize_on_close": True} if finalize else {}
    fs.pipe(new_path, b"written-by-child-" + bytes(str(os.getpid()), "ascii"), **kwargs)
    return _result(**out)


def _child_use_file(serializer, blob):
    f = _loads(serializer, blob)
    try:
        out = dict(
            cls=f"{type(f).__module__}.{type(f).__name__}",
            loc=f.loc,
            generation=str(f.generation),
            cache=f.cache.name,
            closed=f.closed,
            mode=f.mode,
        )
        out["rest"] = f.read()
        f.seek(0)
        out["head"] = f.read(MID)
    finally:
        f.close()
    return _result(**out)


def _child_use_mapper(serializer, blob, new_key):
    m = _loads(serializer, blob)
    out = dict(
        root=m.root,
        value=m["data.bin"],
        keys=sorted(m),
    )
    m[new_key] = b"mapper-written-by-child"
    return _result(**out)


def _child_use_hns(serializer, blob, prefix, folder):
    fs = _loads(serializer, blob)
    fs.mkdir(folder, create_parents=False)
    fs.pipe(f"{folder}/inner.bin", b"inner")
    out = dict(
        cls=f"{type(fs).__module__}.{type(fs).__name__}",
        cat=fs.cat(f"{prefix}/data.bin"),
        inner=fs.cat(f"{folder}/inner.bin"),
        ls=sorted(fs.ls(prefix, detail=False)),
        folder_type=fs.info(folder)["type"],
    )
    return _result(**out)


# ---------------------------------------------------------------------------
# Parent side.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _workers():
    """One reusable worker process per start method, with request recorders installed."""
    from gcsfs.core import _location

    executors = {}

    def get(start_method):
        if start_method not in executors:
            executors[start_method] = ProcessPoolExecutor(
                max_workers=1,
                mp_context=multiprocessing.get_context(start_method),
                initializer=_child_init,
                initargs=(urlparse(_location()).netloc,),
            )
        return executors[start_method]

    try:
        yield get
    finally:
        for ex in executors.values():
            ex.shutdown(wait=True, cancel_futures=True)


@pytest.fixture
def child(_workers, start_method):
    return _workers(start_method)


def _dumps(serializer, obj):
    if serializer == "cloudpickle":
        cloudpickle = pytest.importorskip("cloudpickle")
        return cloudpickle.dumps(obj)
    return pickle.dumps(obj)


def _run(child, fn, *args):
    res = child.submit(fn, *args).result(timeout=CHILD_TIMEOUT)
    assert res["pid"] != os.getpid()
    return res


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


@pytest.fixture
def populate_bucket():
    """Overrides the conftest fixture: these tests only use their own prefix.

    This skips uploading and deleting the shared sample files around every test.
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


def _filesystems(gcs):
    from gcsfs.core import GCSFileSystem

    return {
        "core": GCSFileSystem,
        # gcsfs.GCSFileSystem: ExtendedGcsFileSystem unless the experimental
        # support flag is turned off.
        "default": type(gcs),
    }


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


_current_node = None


@pytest.fixture(autouse=True)
def _remember_node(request):
    global _current_node
    _current_node = request.node
    yield
    _current_node = None


def _assert_data_paths(label, records, layout, grpc_read, grpc_write=None):
    """Check which data path the child used, and report it.

    The report is printed and added to the test's JUnit properties, so it is
    visible in CI even when pytest-xdist swallows stdout.
    """
    calls = [r["call"] for r in records]
    grpc_calls = sorted({r["call"] for r in records if r["via"] == "grpc"})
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
        f"http_requests={sum(r['via'] == 'http' for r in records)} grpc={grpc_calls}"
    )
    print(f"[pickle-e2e] {label}: {report}")
    if _current_node is not None:
        _current_node.user_properties.append((f"pickle-e2e {label}", report))
    assert ("BidiReadObject" in calls) == grpc_read, calls
    if grpc_write is not None:
        assert ("BidiWriteObject" in calls) == grpc_write, calls


@pytest.mark.parametrize("start_method,serializer", CASES)
@pytest.mark.parametrize("fs_kind", ["core", "default"])
def test_filesystem_pickled_to_child(gcs, seeded, child, fs_kind, serializer):
    cls = _filesystems(gcs)[fs_kind]
    fs = cls(**gcs.storage_options, skip_instance_cache=True)
    layout, grpc_read, grpc_write = _data_paths(fs, TEST_BUCKET)
    blob = _dumps(serializer, fs)
    new_path = f"{seeded}/from-child.bin"

    res = _run(child, _child_use_fs, serializer, blob, seeded, new_path, grpc_write)

    assert res["cls"] == f"{cls.__module__}.{cls.__name__}"
    assert res["cat"] == DATA
    assert res["ls"] == [f"{seeded}/data.bin"]
    assert res["size"] == len(DATA)
    assert res["generation"] == str(gcs.info(f"{seeded}/data.bin").get("generation"))
    assert _wait_for_cat(gcs, new_path) == f"written-by-child-{res['pid']}".encode()
    _assert_requests_tagged(res["records"])
    _assert_data_paths(fs_kind, res["records"], layout, grpc_read, grpc_write)


@pytest.mark.parametrize("start_method,serializer", CASES)
@pytest.mark.parametrize("cache_type", [None, "readahead"])
def test_read_file_pickled_to_child(gcs, seeded, child, cache_type, serializer):
    layout, grpc_read, _ = _data_paths(gcs, TEST_BUCKET)
    path = f"{seeded}/data.bin"
    generation = gcs.info(path).get("generation")
    kwargs = {"cache_type": cache_type} if cache_type else {}
    with gcs.open(path, "rb", generation=generation, **kwargs) as f:
        f.seek(MID)
        blob = _dumps(serializer, f)
        parent_cache = f.cache.name
        parent_cls = f"{type(f).__module__}.{type(f).__name__}"
    expected_cls = "ZonalFile" if grpc_read else "GCSFile"
    assert parent_cls.endswith(f".{expected_cls}"), (parent_cls, layout)

    res = _run(child, _child_use_file, serializer, blob)

    assert res["cls"] == parent_cls
    assert res["mode"] == "rb"
    assert not res["closed"]
    assert res["loc"] == MID
    assert res["generation"] == str(generation)
    assert res["cache"] == parent_cache
    assert res["rest"] == DATA[MID:]
    assert res["head"] == DATA[:MID]
    _assert_requests_tagged(res["records"])
    _assert_data_paths(expected_cls, res["records"], layout, grpc_read)


@pytest.mark.parametrize("start_method,serializer", CASES)
def test_mapper_pickled_to_child(gcs, seeded, child, serializer):
    layout, grpc_read, grpc_write = _data_paths(gcs, TEST_BUCKET)
    m = gcs.get_mapper(seeded)
    blob = _dumps(serializer, m)

    res = _run(child, _child_use_mapper, serializer, blob, "from-child")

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
    layout, grpc_read, grpc_write = _data_paths(fs, TEST_HNS_BUCKET)
    assert layout.is_hierarchical, f"{TEST_HNS_BUCKET} is not an HNS bucket: {layout}"
    prefix = _prefix(TEST_HNS_BUCKET)
    fs.mkdir(prefix, create_parents=False)
    fs.pipe(f"{prefix}/data.bin", DATA, finalize_on_close=True)
    folder = f"{prefix}/child-folder"
    try:
        blob = _dumps(serializer, fs)

        res = _run(child, _child_use_hns, serializer, blob, prefix, folder)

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


def _zonal_round_trip(fs, bucket, child, serializer, label):
    """Pickle a ZonalFile and ``fs``; read and write from the child on ``bucket``."""
    from gcsfs.zonal_file import ZonalFile

    layout, grpc_read, grpc_write = _data_paths(fs, bucket)
    assert grpc_read, f"{bucket} is neither Zonal nor RCU: {layout}"
    prefix = _prefix(bucket)
    path = f"{prefix}/data.bin"
    fs.pipe(path, DATA, finalize_on_close=True)
    fs.invalidate_cache()
    try:
        generation = fs.info(path).get("generation")
        with fs.open(path, "rb", generation=generation) as f:
            assert isinstance(f, ZonalFile)
            f.seek(MID)
            file_blob = _dumps(serializer, f)
        fs_blob = _dumps(serializer, fs)

        res = _run(child, _child_use_file, serializer, file_blob)
        assert res["cls"] == "gcsfs.zonal_file.ZonalFile"
        assert res["loc"] == MID
        assert res["generation"] == str(generation)
        assert res["rest"] == DATA[MID:]
        assert res["head"] == DATA[:MID]
        _assert_requests_tagged(res["records"], expect_grpc=True)
        _assert_data_paths(f"{label} file", res["records"], layout, True)

        new_path = f"{prefix}/from-child.bin"
        res = _run(
            child, _child_use_fs, serializer, fs_blob, prefix, new_path, grpc_write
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
        assert _data_paths(rapid_fs, TEST_ZONAL_BUCKET)[2]
        _zonal_round_trip(
            rapid_fs, TEST_ZONAL_BUCKET, child, serializer, "rcu_rapid_write"
        )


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
        extended_gcsfs, TEST_CROSS_ZONE_RCU_BUCKET, child, serializer, "cross-zone rcu"
    )
