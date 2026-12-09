"""Pickling the sync methods that the telemetry wrappers put on the filesystem class.

The class-level wrappers are named after the attribute they are stored under, so
unbound methods pickle by reference. Each instance holds plain functions closing
over the instance (as fsspec's ``mirror_sync_methods`` does): stdlib pickle
rejects them loudly, cloudpickle pickles them by value, and ``ray.remote``
accepts them. This is the behaviour of gcsfs before the telemetry wrappers.
"""

from __future__ import annotations

import base64
import inspect
import multiprocessing
import pickle
import types
import uuid
from urllib.parse import urlparse

import aiohttp
import pytest
from google.cloud.storage.asyncio.async_appendable_object_writer import (
    AsyncAppendableObjectWriter,
)
from google.cloud.storage.asyncio.async_multi_range_downloader import (
    AsyncMultiRangeDownloader,
)

from gcsfs.core import GCSFileSystem
from gcsfs.extended_gcsfs import ExtendedGcsFileSystem
from gcsfs.telemetry.context import GRPC_METADATA_KEY
from gcsfs.telemetry.features_proto import GcsfsFeatures, GcsfsMethod
from gcsfs.telemetry.grpc import ControlPlaneTelemetryInterceptor
from gcsfs.tests.settings import TEST_BUCKET

CLASSES = [GCSFileSystem, ExtendedGcsFileSystem]


def _path():
    return f"{TEST_BUCKET}/pickle-methods-{uuid.uuid4().hex}/obj.bin"


def _function_names(cls):
    """Names of all plain-function attributes of `cls` (own and inherited)."""
    return [
        name
        for name in dir(cls)
        if inspect.isfunction(inspect.getattr_static(cls, name, None))
    ]


def _class_bound_sync_wrappers(cls):
    """Sync wrappers left as ordinary methods (not stored per instance), e.g. `open`."""
    return [
        name
        for name in _function_names(cls)
        if getattr(getattr(cls, name), "_is_gcs_sync_wrapped", False) is True
        and name not in cls._gcs_sync_method_names
    ]


def _feature_value(pairs):
    return next((v for k, v in pairs if k.lower() == GRPC_METADATA_KEY), "")


@pytest.fixture
def feature_records(gcs, monkeypatch):
    """Record X-Goog-Storage-Gcsfs-Features as `(transport, value)` for every request.

    Transports: "http" (JSON API via aiohttp), "grpc-read" (multi-range downloader
    open), "grpc-write" (appendable writer open) and "grpc-control" (Storage Control).
    """
    netloc = urlparse(gcs._location).netloc
    records = []

    original_request = aiohttp.ClientSession._request

    async def recording_request(self, method, str_or_url, *args, **kwargs):
        if urlparse(str(str_or_url)).netloc == netloc:
            records.append(
                ("http", _feature_value((kwargs.get("headers") or {}).items()))
            )
        return await original_request(self, method, str_or_url, *args, **kwargs)

    original_create_mrd = AsyncMultiRangeDownloader.create_mrd

    async def recording_create_mrd(cls, *args, metadata=None, **kwargs):
        records.append(("grpc-read", _feature_value(metadata or ())))
        if metadata is not None:
            kwargs["metadata"] = metadata
        return await original_create_mrd(*args, **kwargs)

    original_writer_open = AsyncAppendableObjectWriter.open

    async def recording_writer_open(self, *args, metadata=None, **kwargs):
        records.append(("grpc-write", _feature_value(metadata or ())))
        if metadata is not None:
            kwargs["metadata"] = metadata
        return await original_writer_open(self, *args, **kwargs)

    original_intercept = ControlPlaneTelemetryInterceptor.intercept_unary_unary

    async def recording_intercept(self, continuation, client_call_details, request):
        async def recording_continuation(details, req):
            records.append(("grpc-control", _feature_value(details.metadata or ())))
            return await continuation(details, req)

        return await original_intercept(
            self, recording_continuation, client_call_details, request
        )

    monkeypatch.setattr(aiohttp.ClientSession, "_request", recording_request)
    monkeypatch.setattr(
        AsyncMultiRangeDownloader, "create_mrd", classmethod(recording_create_mrd)
    )
    monkeypatch.setattr(AsyncAppendableObjectWriter, "open", recording_writer_open)
    monkeypatch.setattr(
        ControlPlaneTelemetryInterceptor, "intercept_unary_unary", recording_intercept
    )
    return records


def _methods(records):
    assert records
    assert all(value for _, value in records), records
    return {
        GcsfsFeatures.deserialize(base64.urlsafe_b64decode(value)).method
        for _, value in records
    }


def _grpc_paths(fs, path):
    """`(writes_use_grpc, reads_use_grpc)` for the bucket of `path`."""
    if not isinstance(fs, ExtendedGcsFileSystem):
        return False, False
    layout = fs._sync_lookup_bucket_layout(path.split("/", 1)[0])
    return fs._uses_grpc_write_path(layout), layout.uses_grpc_data_path


@pytest.mark.parametrize("cls", CLASSES)
def test_unbound_methods_pickle_by_reference(cls):
    names = _function_names(cls)
    assert {"cat_file", "exists", "open", "open_async", "_cat"} <= set(names)
    for name in names:
        method = getattr(cls, name)
        assert pickle.loads(pickle.dumps(method)) is method, name


@pytest.mark.parametrize("cls", CLASSES)
def test_stdlib_pickle_of_bound_sync_method_fails_loudly(cls):
    fs = cls(token="anon", skip_instance_cache=True)
    names = sorted(cls._gcs_sync_method_names)
    assert {"cat_file", "pipe_file", "exists"} <= set(names)
    for name in names:
        method = getattr(fs, name)
        assert method.__name__ == name
        assert not inspect.iscoroutinefunction(method), name
        # Never a silent swap to the coroutine method `_<name>`.
        with pytest.raises(pickle.PicklingError):
            pickle.dumps(method)


@pytest.mark.parametrize("cls", CLASSES)
def test_stdlib_pickle_of_class_bound_sync_wrapper_stays_sync(cls):
    # Ordinary bound methods pickle as getattr(fs, __name__), so they come back as the
    # same sync method rather than the coroutine they wrap.
    fs = cls(token="anon", skip_instance_cache=True)
    names = _class_bound_sync_wrappers(cls)
    assert "open" in names
    if cls is ExtendedGcsFileSystem:
        assert {
            "_sync_lookup_bucket_layout",
            "sync_process_limits_to_offset_and_length",
        } <= set(names)
    for name in names:
        method = pickle.loads(pickle.dumps(getattr(fs, name)))
        assert method.__name__ == name
        assert not inspect.iscoroutinefunction(method), name
        assert method.__func__ is getattr(cls, name)


@pytest.mark.parametrize("cls", CLASSES)
def test_instance_sync_method_signatures_match_bound_methods(cls):
    fs = cls(token="anon", skip_instance_cache=True)
    for name in sorted(cls._gcs_sync_method_names):
        bound = types.MethodType(getattr(cls, name), fs)
        assert inspect.signature(getattr(fs, name)) == inspect.signature(bound), name


def test_pickled_methods_do_io(gcs):
    path = _path()
    gcs.pipe(path, b"hello")
    cat_file = pickle.loads(pickle.dumps(type(gcs).cat_file))
    assert cat_file(gcs, path) == b"hello"
    with pickle.loads(pickle.dumps(gcs.open))(path, "rb") as f:
        assert f.read() == b"hello"


@pytest.mark.skipif(
    "spawn" not in multiprocessing.get_all_start_methods(),
    reason="requires the 'spawn' multiprocessing start method",
)
def test_spawn_process_target_bound_method_fails_at_start(gcs):
    path = _path()
    proc = multiprocessing.get_context("spawn").Process(
        target=gcs.pipe_file, args=(path, b"from child")
    )
    try:
        with pytest.raises(pickle.PicklingError):
            proc.start()
    finally:
        if proc.pid is not None:
            proc.join(timeout=60)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)
    gcs.invalidate_cache()
    assert not gcs.exists(path)


def test_cloudpickled_bound_methods_do_io_and_report_method(gcs, feature_records):
    cloudpickle = pytest.importorskip("cloudpickle")
    path = _path()
    grpc_write, grpc_read = _grpc_paths(gcs, path)
    pipe_file = cloudpickle.loads(cloudpickle.dumps(gcs.pipe_file))
    cat_file = cloudpickle.loads(cloudpickle.dumps(gcs.cat_file))

    feature_records.clear()
    pipe_file(path, b"cloud")
    assert _methods(feature_records) == {GcsfsMethod.GCSFS_METHOD_PIPE_FILE}
    transports = {transport for transport, _ in feature_records}
    assert ("grpc-write" in transports) == grpc_write, feature_records
    if not grpc_write:
        assert "http" in transports, feature_records

    feature_records.clear()
    assert cat_file(path) == b"cloud"
    assert _methods(feature_records) == {GcsfsMethod.GCSFS_METHOD_CAT_FILE}
    transports = {transport for transport, _ in feature_records}
    assert ("grpc-read" in transports) == grpc_read, feature_records
    if not grpc_read:
        assert "http" in transports, feature_records


def test_ray_remote_bound_method(gcs):
    ray = pytest.importorskip("ray")
    path = _path()
    gcs.pipe(path, b"ray")

    remote_cat_file = ray.remote(gcs.cat_file)
    ray.init(num_cpus=1, include_dashboard=False, log_to_driver=False)
    try:
        assert ray.get(remote_cat_file.remote(path), timeout=120) == b"ray"
    finally:
        ray.shutdown()
