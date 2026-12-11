"""Pickling the methods that the telemetry wrappers put on filesystem and file classes.

The class-level wrappers are named after the attribute they are stored under, so
unbound methods pickle by reference. Each instance holds plain functions closing
over the instance (as fsspec's ``mirror_sync_methods`` does): stdlib pickle
rejects them loudly, cloudpickle pickles them by value, and ``ray.remote``
accepts them; ``walk`` stays a generator function. This is the behaviour of
gcsfs before the telemetry wrappers.
"""

from __future__ import annotations

import base64
import functools
import inspect
import json
import multiprocessing
import os
import pickle
import subprocess
import sys
import textwrap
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

from gcsfs.core import GCSFile, GCSFileSystem
from gcsfs.extended_gcsfs import ExtendedGcsFileSystem
from gcsfs.telemetry.context import (
    GRPC_METADATA_KEY,
    Dimension,
    reset_telemetry_context,
    set_telemetry_context,
)
from gcsfs.telemetry.features_proto import GcsfsFeatures, GcsfsFramework, GcsfsMethod
from gcsfs.telemetry.grpc import ControlPlaneTelemetryInterceptor
from gcsfs.telemetry.wrapper import wrap_file_methods
from gcsfs.tests.settings import TEST_BUCKET
from gcsfs.zonal_file import ZonalFile

CLASSES = [GCSFileSystem, ExtendedGcsFileSystem]


class _UserFile(GCSFile):
    """A user subclass that overrides nothing."""


def _alias_init(self, *args, **kwargs):
    GCSFile.__init__(self, *args, **kwargs)


def _alias_path(self):
    return self.path


class _AliasFile(GCSFile):
    """Methods assigned from functions defined elsewhere, then wrapped as ZonalFile is."""

    __init__ = _alias_init
    alias_path = _alias_path


wrap_file_methods(_AliasFile)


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


@pytest.mark.parametrize("cls", [GCSFile, ZonalFile, _UserFile, _AliasFile])
def test_unbound_file_methods_pickle_by_reference(cls):
    names = _function_names(cls)
    assert {"__init__", "flush", "read", "_fetch_range"} <= set(names)
    for name in names:
        method = getattr(cls, name)
        assert pickle.loads(pickle.dumps(method)) is method, name


@pytest.mark.parametrize("cls", CLASSES)
def test_instance_walk_is_a_generator_function(cls):
    fs = cls(token="anon", skip_instance_cache=True)
    assert inspect.isgeneratorfunction(fs.walk)
    assert inspect.isgeneratorfunction(cls.walk)
    bound = types.MethodType(cls.walk, fs)
    assert inspect.signature(fs.walk) == inspect.signature(bound)


def test_cloudpickled_walk_returns_every_level(gcs, feature_records):
    cloudpickle = pytest.importorskip("cloudpickle")
    root = f"{TEST_BUCKET}/nested"
    expected = list(gcs.walk(root))
    assert len(expected) > 1

    walk = cloudpickle.loads(cloudpickle.dumps(gcs.walk))
    assert inspect.isgeneratorfunction(walk)
    gcs.invalidate_cache()
    feature_records.clear()
    assert list(walk(root)) == expected
    assert _methods(feature_records) == {GcsfsMethod.GCSFS_METHOD_WALK}


_WALK_AT_EXIT = """
import json, os
import walk_holder  # imported before gcsfs, so its globals are cleared later
import gcsfs
fs = gcsfs.GCSFileSystem(**json.loads(os.environ["GCSFS_TEST_STORAGE_OPTIONS"]))
walk = fs.walk(os.environ["GCSFS_TEST_WALK_ROOT"])
next(walk)
holder = {"early_module": walk_holder, "stdlib_module": os}.get(
    os.environ.get("GCSFS_TEST_HOLDER")
)
if holder is not None:
    holder.keep_walk = walk
    del walk
"""


@pytest.mark.parametrize("form", ["script", "command", "early_module", "stdlib_module"])
def test_partly_consumed_walk_does_not_hang_exit(gcs, tmp_path, form):
    # The generator is closed during interpreter finalization. A `__main__` without
    # functions (or `python -c`), a module imported before gcsfs, or a stdlib module
    # keeps it alive until then. Exit must be prompt and quiet.
    try:
        options = json.dumps(gcs.storage_options)
    except TypeError:
        pytest.skip("storage options are not JSON serializable")
    (tmp_path / "walk_holder.py").write_text("keep_walk = None\n")
    env = dict(
        os.environ,
        GCSFS_TEST_STORAGE_OPTIONS=options,
        GCSFS_TEST_WALK_ROOT=f"{TEST_BUCKET}/nested",
        PYTHONPATH=os.pathsep.join(
            p for p in (str(tmp_path), os.environ.get("PYTHONPATH")) if p
        ),
    )
    if form.endswith("_module"):
        env["GCSFS_TEST_HOLDER"] = form
    code = textwrap.dedent(_WALK_AT_EXIT)
    if form != "command":
        script = tmp_path / "walk_at_exit.py"
        script.write_text(code)
        cmd = [sys.executable, str(script)]
    else:
        cmd = [sys.executable, "-c", code]
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, timeout=60)
    except subprocess.TimeoutExpired:
        pytest.fail("process with a partly consumed fs.walk() did not exit")
    assert proc.returncode == 0, proc.stderr.decode()
    assert b"Exception ignored" not in proc.stderr, proc.stderr.decode()


def test_walk_close_during_finalization_does_not_use_the_loop(gcs, monkeypatch):
    from gcsfs.telemetry import wrapper

    calls = []
    run_sync = wrapper._run_sync

    def recording_run_sync(loop, func, *args, **kwargs):
        calls.append(getattr(func, "__name__", ""))
        return run_sync(loop, func, *args, **kwargs)

    monkeypatch.setattr(wrapper, "_run_sync", recording_run_sync)
    walk = gcs.walk(f"{TEST_BUCKET}/nested")
    next(walk)
    monkeypatch.setattr(sys, "is_finalizing", lambda: True)
    walk.close()
    monkeypatch.undo()
    assert calls == ["__anext__"]


def test_walk_close_ignores_aclose_errors(gcs, monkeypatch):
    from gcsfs.telemetry import wrapper

    run_sync = wrapper._run_sync
    attempted = []

    def failing_aclose(loop, func, *args, **kwargs):
        if getattr(func, "__name__", "") == "aclose":
            attempted.append(func)
            raise RuntimeError("loop is gone")
        return run_sync(loop, func, *args, **kwargs)

    monkeypatch.setattr(wrapper, "_run_sync", failing_aclose)
    walk = gcs.walk(f"{TEST_BUCKET}/nested")
    next(walk)
    walk.close()
    assert len(attempted) == 1
    # Close the inner generator for real, so it is not left for the GC.
    run_sync(gcs.loop, attempted[0])


@pytest.mark.parametrize("call", ["instance", "class"])
def test_walk_captures_telemetry_when_iteration_starts(gcs, feature_records, call):
    root = f"{TEST_BUCKET}/nested"
    walk = gcs.walk if call == "instance" else functools.partial(type(gcs).walk, gcs)

    def features():
        decoded = [
            GcsfsFeatures.deserialize(base64.urlsafe_b64decode(value))
            for _, value in feature_records
        ]
        return {(d.method, d.framework) for d in decoded}

    gcs.invalidate_cache()
    token = set_telemetry_context(
        {Dimension.FRAMEWORK.value: "jax", Dimension.METHOD.value: "find"}
    )
    try:
        created = walk(root)
        started = walk(root)
        next(started)
    finally:
        reset_telemetry_context(token)

    # Started inside the context: its first step reported FIND/JAX, and so do the rest.
    started_records = list(feature_records)
    feature_records.clear()
    gcs.invalidate_cache()
    list(started)
    started_records += feature_records
    assert started_records
    feature_records[:] = started_records
    assert features() == {
        (GcsfsMethod.GCSFS_METHOD_FIND, GcsfsFramework.GCSFS_FRAMEWORK_JAX)
    }

    # Created inside the context but first iterated outside it: reports WALK.
    gcs.invalidate_cache()
    feature_records.clear()
    list(created)
    assert features() == {
        (GcsfsMethod.GCSFS_METHOD_WALK, GcsfsFramework.GCSFS_FRAMEWORK_UNSPECIFIED)
    }


def test_walk_close_tolerates_cleared_module_globals(gcs, monkeypatch):
    # Late in interpreter finalization, module globals are set to None before
    # remaining generators are closed; closing must not raise then.
    from gcsfs.telemetry import wrapper

    walk = gcs.walk(f"{TEST_BUCKET}/nested")
    next(walk)
    monkeypatch.setattr(wrapper, "sys", None)
    walk.close()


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

    root = f"{TEST_BUCKET}/nested"
    expected_walk = list(gcs.walk(root))

    remote_cat_file = ray.remote(gcs.cat_file)
    remote_walk = ray.remote(gcs.walk)
    ray.init(num_cpus=1, include_dashboard=False, log_to_driver=False)
    try:
        assert ray.get(remote_cat_file.remote(path), timeout=120) == b"ray"
        # A generator task yields every walk level, not just the first one.
        refs = remote_walk.remote(root)
        assert [ray.get(ref, timeout=120) for ref in refs] == expected_walk
    finally:
        ray.shutdown()
