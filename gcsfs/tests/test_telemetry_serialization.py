"""
Telemetry across a real process boundary.

A filesystem, an "rb" file and a mapper are pickled in the test process and used
in a child started with the ``spawn`` method. The child is a fresh interpreter, so
the session-level telemetry stubs in ``conftest.py`` do not apply there: it runs
the real framework and environment detectors. Its environment probe goes to a fake
metadata server run by the test, and the child records the
``X-Goog-Storage-Gcsfs-Features`` header of every request it sends to the GCS
endpoint at the aiohttp layer.
"""

from __future__ import annotations

import base64
import http.server
import multiprocessing
import os
import pickle
import pickletools
import queue
import re
import threading
import time
import traceback
import uuid
from urllib.parse import urlparse

import pytest

from gcsfs.telemetry.context import (
    HTTP_HEADER_KEY,
    Dimension,
    reset_telemetry_context,
    set_telemetry_context,
)
from gcsfs.telemetry.detector import EnvironmentDetector
from gcsfs.telemetry.manager import default_usage_tracker
from gcsfs.tests.settings import TEST_BUCKET
from gcsfs.tests.utils import is_real_gcs

pytestmark = [
    pytest.mark.skipif(
        "spawn" not in multiprocessing.get_all_start_methods(),
        reason="requires the 'spawn' multiprocessing start method",
    ),
    pytest.mark.skipif(
        is_real_gcs(),
        reason="the child process points GCE_METADATA_HOST at a fake server",
    ),
]

_CHILD_TIMEOUT_SECONDS = 60
_ENV_WAIT_SECONDS = 10
_CLUSTER_NAME = "spawn-test-cluster"
_PARENT_FRAMEWORK_MODULE = "ray.sim"
_CHILD_FRAMEWORK_MODULE = "dask.sim"
_PAYLOAD = b"0123456789" * 10
# Phases of the child scenario that must each send at least one request.
_CHILD_PHASES = {"fs", "mapper", "file", "framework_file", "params", "after_params"}
# Method params the child's "params" phase passes, by method.
_PARAMS_PHASE_FLAGS = {"GCSFS_METHOD_FIND": ["withdirs"], "GCSFS_METHOD_LS": ["detail"]}

# Variables the child must not inherit from the test process: conftest sets
# NO_GCE_CHECK, and the others would change the environment verdict or opt out.
_CHILD_UNSET_ENV = (
    "NO_GCE_CHECK",
    "DO_NOT_TRACK",
    "GCSFS_NO_TELEMETRY",
    "GCE_METADATA_ROOT",
    "GCE_METADATA_IP",
    "KUBERNETES_SERVICE_HOST",
    "K_SERVICE",
    "K_REVISION",
    "CLOUD_RUN_JOB",
    "CLOUD_RUN_EXECUTION",
    "CLOUD_RUN_WORKER_POOL",
    "CLOUD_RUN_REVISION",
    "GAE_SERVICE",
    "GAE_INSTANCE",
)


class _FakeMetadataServer:
    """GCE metadata server that reports a GKE cluster and records every request."""

    def __init__(self):
        self.hits: list[tuple[str, str | None]] = []
        hits = self.hits

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                hits.append((self.path, self.headers.get("Metadata-Flavor")))
                body = _CLUSTER_NAME.encode()
                self.send_response(200)
                self.send_header("Metadata-Flavor", "Google")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                return

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.host = f"127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def metadata_server():
    server = _FakeMetadataServer()
    try:
        yield server
    finally:
        server.close()


def _make_framework_function(module_name: str, source: str, name: str):
    """Define a function whose frame reports `module_name` as its module.

    Framework detection only reads `__name__` from frame globals, so this stands in
    for code running inside that framework.
    """
    namespace = {"__name__": module_name, "pickle": pickle}
    exec(source, namespace)
    return namespace[name]


_PARENT_OPEN_SOURCE = """
def open_and_read(fs, path):
    f = fs.open(path, "rb", cache_type="none")
    f.read(1)
    return f
"""

_CHILD_LOAD_SOURCE = """
def load_and_read(file_payload, fs_payload, path):
    with pickle.loads(file_payload) as f:
        framework = f.caller_framework
        data = f.read()
    fs = pickle.loads(fs_payload)
    fs.cat(path)
    return framework, data
"""


def _child_entry(result_queue, env, payloads):
    """Spawned child: apply `env`, run `_child_scenario`, and report the result."""
    try:
        result_queue.put(("ok", _child_scenario(env, payloads)))
    except BaseException:
        result_queue.put(("error", traceback.format_exc()))


def _child_scenario(env, payloads):
    for name in _CHILD_UNSET_ENV:
        os.environ.pop(name, None)
    os.environ.update(env)

    import aiohttp
    import multidict

    from gcsfs.telemetry.features_proto import GcsfsFeatures

    # The child must run the real detector, not the conftest stub.
    assert EnvironmentDetector.detect.__module__ == "gcsfs.telemetry.detector"
    env_detector = next(
        d for d in default_usage_tracker.detectors if isinstance(d, EnvironmentDetector)
    )

    gcs_netloc = payloads["gcs_netloc"]
    header_key = HTTP_HEADER_KEY.lower()
    records: list[tuple[str, str, str | None]] = []
    phase = ["setup"]
    original_request = aiohttp.ClientSession._request

    async def recording_request(self, method, str_or_url, *args, **kwargs):
        if urlparse(str(str_or_url)).netloc == gcs_netloc:
            # CIMultiDict accepts any header form aiohttp does (mapping or pairs)
            # and looks names up case-insensitively.
            headers = multidict.CIMultiDict(kwargs.get("headers") or {})
            value = headers.get(header_key, "")
            records.append((phase[0], f"{method} {str_or_url}", value or None))
        return await original_request(self, method, str_or_url, *args, **kwargs)

    aiohttp.ClientSession._request = recording_request

    path = payloads["path"]
    fs = pickle.loads(payloads["fs"])
    # Unpickling runs GCSFileSystem.__init__, which must start the probe itself.
    probe_started_by_unpickle = (
        env_detector._probe_in_flight or env_detector._cached_env is not None
    )

    if payloads["wait_for_env"]:
        # Wait for that probe without calling detect(), which would start one itself.
        deadline = time.monotonic() + _ENV_WAIT_SECONDS
        while env_detector._cached_env is None and time.monotonic() < deadline:
            time.sleep(0.01)
    # Let any probe that was started finish, so the parent sees all its requests.
    future = env_detector._probe_future
    if future is not None:
        future.result(timeout=_ENV_WAIT_SECONDS)

    phase[0] = "fs"
    fs.info(path)
    fs.cat(path)
    fs.ls(path.rsplit("/", 1)[0])

    phase[0] = "mapper"
    mapper = pickle.loads(payloads["mapper"])
    mapper[path.rsplit("/", 1)[1]]

    phase[0] = "file"
    with pickle.loads(payloads["file"]) as f:
        file_framework = f.caller_framework
        file_data = f.read()

    phase[0] = "framework_file"
    load_and_read = _make_framework_function(
        _CHILD_FRAMEWORK_MODULE, _CHILD_LOAD_SOURCE, "load_and_read"
    )
    framework_file_framework, framework_file_data = load_and_read(
        payloads["file"], payloads["fs"], path
    )

    phase[0] = "params"
    directory = path.rsplit("/", 1)[0]
    fs.invalidate_cache()
    fs.find(directory, withdirs=True)
    fs.invalidate_cache()
    fs.ls(directory, detail=True)

    # Flags must not stick to later calls.
    phase[0] = "after_params"
    fs.invalidate_cache()
    fs.ls(directory)

    def decode(value):
        if value is None:
            return None
        features = GcsfsFeatures.deserialize(base64.urlsafe_b64decode(value))
        params = features.method_params
        return (
            features.method.name,
            features.framework.name,
            features.environment.name,
            sorted(
                name
                for name in GcsfsFeatures.MethodParams.meta.fields
                if getattr(params, name)
            ),
        )

    return {
        "records": [(p, request, decode(value)) for p, request, value in records],
        "file_framework": file_framework,
        "file_data": file_data,
        "framework_file_framework": framework_file_framework,
        "framework_file_data": framework_file_data,
        "cached_env": env_detector._cached_env,
        "probe_started_by_unpickle": probe_started_by_unpickle,
        "probe_in_flight": env_detector._probe_in_flight,
    }


def _run_spawned(env, payloads):
    ctx = multiprocessing.get_context("spawn")
    result_queue = ctx.Queue()
    proc = ctx.Process(target=_child_entry, args=(result_queue, env, payloads))
    proc.start()
    try:
        # Poll so a child that dies before reporting fails fast, with its exit code.
        deadline = time.monotonic() + _CHILD_TIMEOUT_SECONDS
        while True:
            try:
                status, result = result_queue.get(timeout=0.5)
                break
            except queue.Empty:
                if not proc.is_alive():
                    # The child may have reported just before exiting; drain once more.
                    try:
                        status, result = result_queue.get(timeout=1)
                        break
                    except queue.Empty:
                        pytest.fail(
                            f"spawned child exited with code {proc.exitcode} "
                            "before reporting"
                        )
                if time.monotonic() > deadline:
                    proc.kill()
                    pytest.fail(
                        f"spawned child did not report within {_CHILD_TIMEOUT_SECONDS}s"
                    )
    finally:
        proc.join(timeout=_CHILD_TIMEOUT_SECONDS)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)
        result_queue.close()
        result_queue.join_thread()
    assert status == "ok", f"spawned child failed:\n{result}"
    return result


def _pickled_strings(payload: bytes) -> set[str]:
    """Every text and byte-string argument in the pickle, as text."""
    strings = set()
    for _, arg, _ in pickletools.genops(payload):
        if isinstance(arg, (bytes, bytearray)):
            arg = bytes(arg).decode("utf-8", errors="ignore")
        if isinstance(arg, str) and arg:
            strings.add(arg)
    return strings


@pytest.fixture
def parent_payloads(gcs, monkeypatch):
    """Pickle fs, file and mapper in a parent with framework, context and env state."""
    # The parent must have telemetry on, even if the developer's shell opts out.
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.delenv("GCSFS_NO_TELEMETRY", raising=False)
    path = f"{TEST_BUCKET}/spawn-ser-{uuid.uuid4().hex}/obj.bin"
    gcs.pipe(path, _PAYLOAD)

    # The parent already resolved its environment ("oth"); the child must not reuse it.
    parent_env = next(
        d for d in default_usage_tracker.detectors if isinstance(d, EnvironmentDetector)
    )
    monkeypatch.setattr(parent_env, "_cached_env", "oth")

    open_and_read = _make_framework_function(
        _PARENT_FRAMEWORK_MODULE, _PARENT_OPEN_SOURCE, "open_and_read"
    )
    f = open_and_read(gcs, path)
    try:
        assert f.caller_framework == "ray"
        token = set_telemetry_context(
            {
                Dimension.FRAMEWORK.value: "pandas",
                Dimension.METHOD.value: "cat",
                Dimension.METHOD_PARAMS.value: "recursive",
            }
        )
        try:
            payloads = {
                "fs": pickle.dumps(gcs),
                "file": pickle.dumps(f),
                "mapper": pickle.dumps(gcs.get_mapper(path.rsplit("/", 1)[0])),
            }
        finally:
            reset_telemetry_context(token)
    finally:
        f.close()

    payloads["path"] = path
    payloads["gcs_netloc"] = urlparse(gcs._location).netloc
    payloads["wait_for_env"] = True
    return payloads


def _assert_no_telemetry_state(payloads):
    """The fs, file and mapper pickles hold no framework, env, params or opt-out state."""
    forbidden_tokens = {"ray", "pandas", "oth", "gce", "gke", "cat", "recursive"}
    forbidden_parts = (
        "telemetry",
        "caller_",
        "_cached_env",
        HTTP_HEADER_KEY.lower(),
        "no_track",
        "no_telemetry",
    )
    for name in ("fs", "file", "mapper"):
        strings = _pickled_strings(payloads[name])
        assert strings, name
        # Paths contain the configured bucket name, which could contain a forbidden
        # word: remove just the name, so the rest of each path is still checked.
        strings = {s.replace(TEST_BUCKET, "") for s in strings} - {""}
        # Compare whole words, so a token is caught even inside a longer string
        # (e.g. a path or query) without matching words like "cache".
        words = {w for s in strings for w in re.split(r"[^a-z0-9]+", s.lower()) if w}
        assert not words & forbidden_tokens, (name, words & forbidden_tokens)
        leaked = [s for s in strings if any(p in s.lower() for p in forbidden_parts)]
        assert not leaked, (name, leaked)


def test_pickled_objects_carry_no_telemetry_state(parent_payloads):
    """Pickles of fs, "rb" file and mapper hold no framework, env or opt-out state."""
    _assert_no_telemetry_state(parent_payloads)


def test_spawned_child_detects_its_own_telemetry(parent_payloads, metadata_server):
    """A spawn child re-detects framework and environment instead of inheriting the parent's."""
    result = _run_spawned({"GCE_METADATA_HOST": metadata_server.host}, parent_payloads)

    # The file was pickled after reading one byte, so it resumes at offset 1.
    assert result["file_data"] == _PAYLOAD[1:]
    assert result["framework_file_data"] == _PAYLOAD[1:]
    assert result["file_framework"] == ""
    assert result["framework_file_framework"] == "dask"
    assert result["probe_started_by_unpickle"] is True
    assert result["cached_env"] == "gke"
    assert result["probe_in_flight"] is False

    records = result["records"]
    phases = {p for p, _, _ in records}
    assert _CHILD_PHASES <= phases, phases
    for phase, request, decoded in records:
        if phase == "setup":
            continue
        assert decoded is not None, f"{phase}: no {HTTP_HEADER_KEY} on {request}"
        method, framework, environment, params = decoded
        assert method != "GCSFS_METHOD_UNSPECIFIED", (phase, request, decoded)
        assert environment == "GCSFS_ENVIRONMENT_GKE", (phase, request, decoded)
        assert framework not in (
            "GCSFS_FRAMEWORK_RAY",
            "GCSFS_FRAMEWORK_PANDAS",
        ), (phase, request, decoded)
        expected_framework = (
            "GCSFS_FRAMEWORK_DASK"
            if phase == "framework_file"
            else "GCSFS_FRAMEWORK_UNSPECIFIED"
        )
        assert framework == expected_framework, (phase, request, decoded)

        # Only the child's own flags are reported: none outside the "params" phase,
        # so nothing the parent passed when it opened or pickled leaks in.
        expected = _PARAMS_PHASE_FLAGS.get(method, []) if phase == "params" else []
        assert params == expected, (phase, request, decoded)

    file_methods = {d[0] for p, _, d in records if p == "file"}
    assert file_methods == {"GCSFS_METHOD_FILE_READ"}, file_methods
    params_methods = {d[0] for p, _, d in records if p == "params"}
    assert {"GCSFS_METHOD_FIND", "GCSFS_METHOD_LS"} <= params_methods, params_methods

    # Exactly one metadata server probe for the whole child process.
    assert metadata_server.hits == [
        ("/computeMetadata/v1/instance/attributes/cluster-name", "Google")
    ]


def test_spawned_child_opt_out_is_its_own(parent_payloads, metadata_server):
    """GCSFS_NO_TELEMETRY set only in the child: no header and no metadata probe."""
    parent_payloads["wait_for_env"] = False
    assert default_usage_tracker.is_enabled()
    result = _run_spawned(
        {"GCE_METADATA_HOST": metadata_server.host, "GCSFS_NO_TELEMETRY": "1"},
        parent_payloads,
    )

    records = result["records"]
    phases = {p for p, _, _ in records}
    assert _CHILD_PHASES <= phases, phases
    leaked = [(p, r, d) for p, r, d in records if d is not None]
    assert not leaked, leaked
    assert result["cached_env"] is None
    assert result["probe_in_flight"] is False
    assert metadata_server.hits == []


def test_parent_opt_out_does_not_reach_child(
    parent_payloads, metadata_server, gcs, monkeypatch
):
    """GCSFS_NO_TELEMETRY set only in the parent: the child still sends telemetry."""
    monkeypatch.setenv("GCSFS_NO_TELEMETRY", "1")
    assert not default_usage_tracker.is_enabled()
    path = parent_payloads["path"]
    # Build the filesystem while opted out, so state captured at construction counts.
    fs = type(gcs)(**{**gcs.storage_options, "skip_instance_cache": True})
    with fs.open(path, "rb", cache_type="none") as f:
        f.read(1)
        parent_payloads["file"] = pickle.dumps(f)
    parent_payloads["fs"] = pickle.dumps(fs)
    parent_payloads["mapper"] = pickle.dumps(fs.get_mapper(path.rsplit("/", 1)[0]))
    _assert_no_telemetry_state(parent_payloads)

    # The child clears GCSFS_NO_TELEMETRY before unpickling (see _CHILD_UNSET_ENV).
    result = _run_spawned({"GCE_METADATA_HOST": metadata_server.host}, parent_payloads)

    records = [(p, r, d) for p, r, d in result["records"] if p != "setup"]
    phases = {p for p, _, _ in records}
    assert _CHILD_PHASES <= phases, phases
    missing = [(p, r) for p, r, d in records if d is None]
    assert not missing, missing
    assert all(d[2] == "GCSFS_ENVIRONMENT_GKE" for _, _, d in records), records
    assert result["cached_env"] == "gke"
    assert metadata_server.hits == [
        ("/computeMetadata/v1/instance/attributes/cluster-name", "Google")
    ]
