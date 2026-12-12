"""Lightweight E2E smoke tests for gRPC telemetry plumbing and real EnvironmentDetector.

Covers the two telemetry integration boundaries that unit mocks cannot verify:
1. Real gRPC SDK plumbing on HNS (Storage Control) and Zonal/RCU (MRD + AAOW),
   verifying `x-goog-storage-gcsfs-features` is forwarded without SDK errors and
   omitted under `DO_NOT_TRACK=1`.
2. Unmocked `EnvironmentDetector` verification: real GCE detection (DMI +
   metadata server) on GCE VMs (such as Cloud Build), and zero-network `oth`
   detection on non-GCE hosts (such as GitHub Actions runners).
"""

from __future__ import annotations

import base64
import logging
import os
import sys
import uuid

import fsspec.asyn
import pytest

import gcsfs.telemetry.detector as detector_mod
from gcsfs.telemetry.context import GRPC_METADATA_KEY
from gcsfs.telemetry.detector import EnvironmentDetector
from gcsfs.telemetry.features_proto import (
    GcsfsEnvironment,
    GcsfsFeatures,
    GcsfsMethod,
)
from gcsfs.tests.conftest import (
    _close_gcs,
    requires_hns,
    requires_rapid,
    requires_real_gcs,
)
from gcsfs.tests.settings import TEST_HNS_BUCKET, TEST_ZONAL_BUCKET

# Captured at import time, before session conftest stubs EnvironmentDetector.detect.
_REAL_ENVIRONMENT_DETECT = EnvironmentDetector.detect


def _feature_value(pairs, key: str) -> str:
    if not pairs:
        return ""
    for k, v in pairs:
        if str(k).lower() == key:
            return v.decode() if isinstance(v, bytes) else v
    return ""


def _decode_feature(value: str) -> GcsfsFeatures:
    assert value, f"missing {GRPC_METADATA_KEY} metadata"
    return GcsfsFeatures.deserialize(base64.urlsafe_b64decode(value))


def _close_fs(fs) -> None:
    try:
        _close_gcs(fs)
    except Exception as exc:
        logging.warning("Failed to close test filesystem: %s", exc)


def _cleanup_prefix(fs, prefix: str) -> None:
    try:
        fs.rm(prefix, recursive=True)
    except Exception as exc:
        logging.warning("Failed to clean up %s: %s", prefix, exc)


@requires_real_gcs
@requires_hns
def test_hns_storage_control_telemetry_e2e(gcs_hns, monkeypatch):
    """Verify real Storage Control unary RPCs attach and omit feature metadata."""
    import grpc
    from google.cloud import storage_control_v2

    from gcsfs.extended_gcsfs import ExtendedGcsFileSystem

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.delenv("GCSFS_NO_TELEMETRY", raising=False)

    records: list[tuple[str, str]] = []

    class _RecordingInterceptor(grpc.aio.UnaryUnaryClientInterceptor):
        async def intercept_unary_unary(
            self, continuation, client_call_details, request
        ):
            method = client_call_details.method
            method_name = method.decode() if isinstance(method, bytes) else method
            records.append(
                (
                    method_name,
                    _feature_value(client_call_details.metadata, GRPC_METADATA_KEY),
                )
            )
            return await continuation(client_call_details, request)

    transport_cls = storage_control_v2.StorageControlAsyncClient.get_transport_class(
        "grpc_asyncio"
    )
    orig_create_channel = transport_cls.create_channel

    def recording_create_channel(*args, **kwargs):
        interceptors = list(kwargs.get("interceptors") or [])
        interceptors.append(_RecordingInterceptor())
        kwargs["interceptors"] = interceptors
        return orig_create_channel(*args, **kwargs)

    monkeypatch.setattr(
        transport_cls, "create_channel", staticmethod(recording_create_channel)
    )

    fs = ExtendedGcsFileSystem(**gcs_hns.storage_options, skip_instance_cache=True)
    prefix = f"{TEST_HNS_BUCKET}/telemetry-grpc-e2e-{uuid.uuid4().hex}"
    try:
        fs.mkdir(prefix, create_parents=False)
        create_calls = [hdr for method, hdr in records if "CreateFolder" in method]
        assert create_calls, f"expected CreateFolder RPC, got {records}"
        decoded = _decode_feature(create_calls[-1])
        assert decoded.method == GcsfsMethod.GCSFS_METHOD_MKDIR

        records.clear()
        monkeypatch.setenv("DO_NOT_TRACK", "1")
        fs.mkdir(f"{prefix}/optout", create_parents=False)
        optout_calls = [hdr for method, hdr in records if "CreateFolder" in method]
        assert (
            optout_calls
        ), f"expected CreateFolder RPC under DO_NOT_TRACK, got {records}"
        assert all(hdr == "" for hdr in optout_calls), optout_calls
    finally:
        monkeypatch.delenv("DO_NOT_TRACK", raising=False)
        _cleanup_prefix(fs, prefix)
        _close_fs(fs)


@requires_real_gcs
@requires_rapid
def test_rapid_data_plane_telemetry_e2e(extended_gcsfs, monkeypatch):
    """Verify real MRD read and AAOW write opens forward and omit feature metadata."""
    from google.cloud.storage.asyncio.async_appendable_object_writer import (
        AsyncAppendableObjectWriter,
    )
    from google.cloud.storage.asyncio.async_multi_range_downloader import (
        AsyncMultiRangeDownloader,
    )

    from gcsfs.extended_gcsfs import ExtendedGcsFileSystem

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.delenv("GCSFS_NO_TELEMETRY", raising=False)

    mrd_headers: list[str] = []
    aaow_headers: list[str] = []

    orig_create_mrd = AsyncMultiRangeDownloader.create_mrd
    orig_writer_open = AsyncAppendableObjectWriter.open

    async def recording_create_mrd(*args, **kwargs):
        mrd_headers.append(_feature_value(kwargs.get("metadata"), GRPC_METADATA_KEY))
        return await orig_create_mrd(*args, **kwargs)

    async def recording_writer_open(self, *args, **kwargs):
        aaow_headers.append(_feature_value(kwargs.get("metadata"), GRPC_METADATA_KEY))
        return await orig_writer_open(self, *args, **kwargs)

    monkeypatch.setattr(
        AsyncMultiRangeDownloader, "create_mrd", staticmethod(recording_create_mrd)
    )
    monkeypatch.setattr(AsyncAppendableObjectWriter, "open", recording_writer_open)

    layout = fsspec.asyn.sync(
        extended_gcsfs.loop, extended_gcsfs._get_bucket_layout, TEST_ZONAL_BUCKET
    )
    extra = {"rcu_rapid_write": True} if layout.is_rcu else {}

    prefix = f"{TEST_ZONAL_BUCKET}/telemetry-rapid-e2e-{uuid.uuid4().hex}"
    path_on = f"{prefix}/enabled.bin"
    path_off = f"{prefix}/optout.bin"
    payload = b"rapid-telemetry-smoke"

    fs_on = ExtendedGcsFileSystem(
        **extended_gcsfs.storage_options, skip_instance_cache=True, **extra
    )
    fs_off = None
    try:
        fs_on.pipe_file(path_on, payload, finalize_on_close=True)
        assert fs_on.cat_file(path_on) == payload
        assert aaow_headers, "expected AAOW open over gRPC"
        assert mrd_headers, "expected MRD open over gRPC"
        assert (
            _decode_feature(aaow_headers[-1]).method
            == GcsfsMethod.GCSFS_METHOD_PIPE_FILE
        )
        assert (
            _decode_feature(mrd_headers[-1]).method == GcsfsMethod.GCSFS_METHOD_CAT_FILE
        )

        aaow_headers.clear()
        mrd_headers.clear()
        monkeypatch.setenv("DO_NOT_TRACK", "1")
        fs_off = ExtendedGcsFileSystem(
            **extended_gcsfs.storage_options, skip_instance_cache=True, **extra
        )
        fs_off.pipe_file(path_off, payload, finalize_on_close=True)
        assert fs_off.cat_file(path_off) == payload
        assert aaow_headers, "expected AAOW open under DO_NOT_TRACK"
        assert mrd_headers, "expected MRD open under DO_NOT_TRACK"
        assert all(hdr == "" for hdr in aaow_headers), aaow_headers
        assert all(hdr == "" for hdr in mrd_headers), mrd_headers
    finally:
        monkeypatch.delenv("DO_NOT_TRACK", raising=False)
        _cleanup_prefix(fs_on, prefix)
        _close_fs(fs_on)
        if fs_off is not None:
            _close_fs(fs_off)


def test_environment_detector_unmocked_smoke(monkeypatch):
    """Verify unmocked EnvironmentDetector on real GCE VMs vs non-GCE hosts."""
    monkeypatch.setattr(EnvironmentDetector, "detect", _REAL_ENVIRONMENT_DETECT)
    for var in (
        "DO_NOT_TRACK",
        "GCSFS_NO_TELEMETRY",
        "NO_GCE_CHECK",
        "GCE_METADATA_HOST",
        "GCE_METADATA_ROOT",
        "GCE_METADATA_IP",
        "K_SERVICE",
        "K_REVISION",
        "CLOUD_RUN_JOB",
        "CLOUD_RUN_EXECUTION",
        "CLOUD_RUN_WORKER_POOL",
        "CLOUD_RUN_REVISION",
        "GAE_SERVICE",
        "GAE_INSTANCE",
    ):
        monkeypatch.delenv(var, raising=False)

    if sys.platform.startswith("linux"):
        product = detector_mod._read_linux_product_name()
    elif sys.platform == "win32":
        product = detector_mod._read_windows_product_name()
    else:
        product = None
    is_gce_vm = (product or "").strip() in detector_mod._GCP_PRODUCT_NAMES
    in_k8s = bool(os.environ.get("KUBERNETES_SERVICE_HOST")) or os.path.exists(
        detector_mod._K8S_SERVICE_ACCOUNT_PATH
    )

    if is_gce_vm and not in_k8s:
        detector = EnvironmentDetector()
        detector.detect()
        future = detector._probe_future
        if future is not None:
            future.result(timeout=25)
        result = detector.detect()
        assert result == detector_mod.ENV_GCE
        assert GcsfsEnvironment[f"GCSFS_ENVIRONMENT_{result.upper()}"] == (
            GcsfsEnvironment.GCSFS_ENVIRONMENT_GCE
        )
    elif not is_gce_vm:
        probe_calls: list[bool] = []
        orig_session = detector_mod._new_probe_session

        def spy_session():
            probe_calls.append(True)
            return orig_session()

        monkeypatch.setattr(detector_mod, "_new_probe_session", spy_session)
        detector = EnvironmentDetector()
        assert detector.detect() == detector_mod.ENV_OTHER
        assert detector._probe_future is None
        assert probe_calls == []
    else:
        pytest.skip("running inside Kubernetes on GCE; covered by GKE e2e tests")
