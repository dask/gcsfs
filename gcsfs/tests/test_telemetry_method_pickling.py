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

from gcsfs.core import GCSFileSystem
from gcsfs.extended_gcsfs import ExtendedGcsFileSystem
from gcsfs.telemetry.context import HTTP_HEADER_KEY
from gcsfs.telemetry.features_proto import GcsfsFeatures, GcsfsMethod
from gcsfs.telemetry.wrapper import _TRACKED_METHODS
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


@pytest.fixture
def feature_headers(gcs, monkeypatch):
    """Record X-Goog-Storage-Gcsfs-Features of requests to the GCS endpoint."""
    netloc = urlparse(gcs._location).netloc
    key = HTTP_HEADER_KEY.lower()
    seen = []
    original_request = aiohttp.ClientSession._request

    async def recording_request(self, method, str_or_url, *args, **kwargs):
        if urlparse(str(str_or_url)).netloc == netloc:
            headers = kwargs.get("headers") or {}
            seen.append(next((v for k, v in headers.items() if k.lower() == key), ""))
        return await original_request(self, method, str_or_url, *args, **kwargs)

    monkeypatch.setattr(aiohttp.ClientSession, "_request", recording_request)
    return seen


def _methods(headers):
    assert headers
    return {
        GcsfsFeatures.deserialize(base64.urlsafe_b64decode(h)).method for h in headers
    }


@pytest.mark.parametrize("cls", CLASSES)
def test_unbound_methods_pickle_by_reference(cls):
    names = _function_names(cls)
    assert {"cat_file", "exists", "open", "open_async", "_cat"} <= set(names)
    assert set(_TRACKED_METHODS) & set(names)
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


def test_cloudpickled_bound_methods_do_io_and_report_method(gcs, feature_headers):
    cloudpickle = pytest.importorskip("cloudpickle")
    path = _path()
    pipe_file = cloudpickle.loads(cloudpickle.dumps(gcs.pipe_file))
    cat_file = cloudpickle.loads(cloudpickle.dumps(gcs.cat_file))

    feature_headers.clear()
    pipe_file(path, b"cloud")
    assert _methods(feature_headers) == {GcsfsMethod.GCSFS_METHOD_PIPE_FILE}

    feature_headers.clear()
    assert cat_file(path) == b"cloud"
    assert _methods(feature_headers) == {GcsfsMethod.GCSFS_METHOD_CAT_FILE}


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
