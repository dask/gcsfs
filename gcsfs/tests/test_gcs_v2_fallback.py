"""Tests verifying graceful fallback to standard GCSFileSystem when google-cloud-storage < 3."""

import builtins
import importlib
import json
import sys
from unittest import mock

import pytest

from gcsfs.core import GCSFileSystem, initiate_upload, simple_upload, upload_chunk


def _block_extended_imports(monkeypatch):
    """Make imports of extended_gcsfs and google.cloud.storage.asyncio raise ImportError."""
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if (
            name.startswith("google.cloud.storage.asyncio")
            or (name == "extended_gcsfs" and level > 0)
            or name.endswith(".extended_gcsfs")
        ):
            raise ImportError(f"Simulated missing module: {name}")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)


def test_zb_hns_utils_imports_without_google_cloud_storage_asyncio(monkeypatch):
    _block_extended_imports(monkeypatch)
    orig_mod = sys.modules.pop("gcsfs.zb_hns_utils", None)
    try:
        mod = importlib.import_module("gcsfs.zb_hns_utils")
        assert mod.AsyncAppendableObjectWriter is None
        assert mod.AsyncMultiRangeDownloader is None
        assert mod._DEFAULT_FLUSH_INTERVAL_BYTES is None
        assert mod.DEFAULT_CONCURRENCY > 0
        assert mod.MAX_PREFETCH_SIZE > 0
    finally:
        if orig_mod is not None:
            sys.modules["gcsfs.zb_hns_utils"] = orig_mod


def test_gcsfs_init_falls_back_to_core_gcsfilesystem(monkeypatch, caplog):
    import google.cloud.storage as gcs_sdk

    _block_extended_imports(monkeypatch)
    monkeypatch.setattr(gcs_sdk, "__version__", "3.14.1")
    monkeypatch.delenv("GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT", raising=False)
    orig_modules = {
        name: mod for name, mod in sys.modules.items() if name.startswith("gcsfs")
    }
    for name in list(orig_modules):
        sys.modules.pop(name, None)
    try:
        with caplog.at_level("WARNING", logger="gcsfs"):
            mod = importlib.import_module("gcsfs")
            assert mod.GCSFileSystem is mod.core.GCSFileSystem
        assert any("gcsfs[rapid]" in rec.message for rec in caplog.records)
    finally:
        for name in list(sys.modules):
            if name.startswith("gcsfs"):
                sys.modules.pop(name, None)
        sys.modules.update(orig_modules)


@pytest.mark.parametrize(
    "version_str", ["2.19.0", "3.11.0", "3.13.1", "3.14.0", "3.14.1.dev0"]
)
def test_gcsfs_init_falls_back_when_gcs_version_below_floor(
    monkeypatch, caplog, version_str
):
    import google.cloud.storage as gcs_sdk

    monkeypatch.setattr(gcs_sdk, "__version__", version_str)
    monkeypatch.delenv("GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT", raising=False)
    orig_modules = {
        name: mod for name, mod in sys.modules.items() if name.startswith("gcsfs")
    }
    for name in list(orig_modules):
        sys.modules.pop(name, None)
    try:
        with caplog.at_level("WARNING", logger="gcsfs"):
            mod = importlib.import_module("gcsfs")
            assert mod.GCSFileSystem is mod.core.GCSFileSystem
        assert any(
            version_str in rec.message and "gcsfs[rapid]" in rec.message
            for rec in caplog.records
        )
    finally:
        for name in list(sys.modules):
            if name.startswith("gcsfs"):
                sys.modules.pop(name, None)
        sys.modules.update(orig_modules)


@pytest.mark.parametrize("version_str", ["3.14.1", "3.18.1", "3.19.0.dev0"])
def test_is_gcs_version_supported_accepts_floor_and_newer(version_str):
    import gcsfs

    assert gcsfs._is_gcs_version_supported(version_str) is True


@pytest.mark.parametrize("version_str", [None, "", "unknown", "invalid"])
def test_is_gcs_version_supported_rejects_invalid(version_str):
    import gcsfs

    assert gcsfs._is_gcs_version_supported(version_str) is False


def test_get_gcs_version_falls_back_to_importlib_metadata():
    import gcsfs

    with mock.patch.dict("sys.modules", {"google.cloud.storage": None}):
        with mock.patch("importlib.metadata.version", return_value="3.14.1"):
            assert gcsfs._get_gcs_version() == "3.14.1"

        with mock.patch(
            "importlib.metadata.version", side_effect=ImportError("not installed")
        ):
            assert gcsfs._get_gcs_version() is None


@pytest.mark.asyncio
async def test_upload_chunk_falls_back_to_http_without_extended_gcsfs(monkeypatch):
    _block_extended_imports(monkeypatch)
    fs = mock.MagicMock(spec=GCSFileSystem)
    fs._call = mock.AsyncMock(return_value=({}, json.dumps({"size": "5"})))

    res = await upload_chunk(
        fs,
        "https://storage.googleapis.com/upload/session",
        b"hello",
        offset=0,
        size=5,
        content_type="application/octet-stream",
    )

    assert res == {"size": "5"}
    fs._call.assert_awaited_once()
    call_args = fs._call.await_args
    assert call_args.args == ("POST", "https://storage.googleapis.com/upload/session")
    assert call_args.kwargs["headers"]["Content-Range"] == "bytes 0-4/5"


@pytest.mark.asyncio
async def test_initiate_upload_falls_back_to_http_without_extended_gcsfs(monkeypatch):
    _block_extended_imports(monkeypatch)
    fs = mock.MagicMock(spec=GCSFileSystem)
    fs._location = "https://storage.googleapis.com"
    session_url = "https://storage.googleapis.com/upload/storage/v1/b/bkt/o?upload_id=abc123456789"
    fs._call = mock.AsyncMock(return_value=({"Location": session_url}, b""))

    loc = await initiate_upload(fs, "bkt", "dir/file.bin")

    assert loc == session_url
    fs._call.assert_awaited_once()
    assert fs._call.await_args.kwargs["uploadType"] == "resumable"


@pytest.mark.asyncio
async def test_simple_upload_falls_back_to_http_without_extended_gcsfs(monkeypatch):
    _block_extended_imports(monkeypatch)
    fs = mock.MagicMock(spec=GCSFileSystem)
    fs._location = "https://storage.googleapis.com"
    fs._call = mock.AsyncMock(return_value={"name": "dir/file.bin"})

    res = await simple_upload(fs, "bkt", "dir/file.bin", b"payload")

    assert res == {"name": "dir/file.bin"}
    fs._call.assert_awaited_once()
    assert fs._call.await_args.kwargs["uploadType"] == "multipart"
    assert fs._call.await_args.kwargs["json_out"] is True
