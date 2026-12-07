"""Tests for zonal write operations.

Test placement: keep zonal-specific write behavior here, including ZonalFile
tests and ExtendedGcsFileSystem zonal write routing tests. Standard filesystem
behavior belongs in test_core.py; HNS-specific behavior belongs in
test_hns_unit.py or test_hns.py.
"""

import array
import asyncio
import concurrent.futures
import logging
import os
import sys
import threading
from unittest import mock

import fsspec.asyn
import pytest
from fsspec.asyn import FSTimeoutError
from fsspec.callbacks import Callback
from fsspec.prefetcher import BackgroundPrefetcher
from google.api_core.exceptions import NotFound
from google.cloud.storage.asyncio.async_appendable_object_writer import (
    _DEFAULT_FLUSH_INTERVAL_BYTES,
)

from gcsfs import zb_hns_utils
from gcsfs.core import GCSFileSystem
from gcsfs.extended_gcsfs import CachingTier, ExtendedGcsFileSystem

_REAL_GCSFS_INFO = GCSFileSystem._info
# zonal_write_mocks patches init_aaow, so keep the real one for tests that
# mock the SDK writer under it.
_REAL_INIT_AAOW = zb_hns_utils.init_aaow
from gcsfs.retry import GenerationMismatchError, HttpError
from gcsfs.tests import layouts
from gcsfs.tests.conftest import RAPID_WRITE_LAYOUTS, requires_rapid
from gcsfs.tests.settings import TEST_ZONAL_BUCKET
from gcsfs.tests.utils import is_real_gcs, tempdir, tmpfile
from gcsfs.zb_hns_utils import DEFAULT_TEARDOWN_TIMEOUT_SECONDS
from gcsfs.zonal_file import ZonalFile

test_data = b"hello world"

pytestmark = [requires_rapid]


class TestZonalGcsFileSystemWriteFileCacheUpdate:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("bucket_layout", RAPID_WRITE_LAYOUTS)
    async def test_pipe_file_zonal_routes_through_write_cache_update(
        self, bucket_layout
    ):
        """The zonal pipe_file path routes through the shared cache updater."""
        fs = ExtendedGcsFileSystem(
            token="anon", skip_instance_cache=True, rcu_rapid_write=True
        )
        fs._grpc_client = mock.MagicMock()
        path = f"{TEST_ZONAL_BUCKET}/dir/file.txt"

        writer = mock.MagicMock()
        writer.append = mock.AsyncMock()

        with (
            mock.patch.object(
                fs,
                "_lookup_bucket_layout",
                new_callable=mock.AsyncMock,
                return_value=bucket_layout,
            ),
            mock.patch.object(fs, "_get_grpc_client", new_callable=mock.AsyncMock),
            mock.patch(
                "gcsfs.extended_gcsfs.zb_hns_utils.init_aaow",
                new_callable=mock.AsyncMock,
                return_value=writer,
            ) as mock_init_aaow,
            mock.patch(
                "gcsfs.extended_gcsfs.zb_hns_utils.close_aaow",
                new_callable=mock.AsyncMock,
            ) as mock_close_aaow,
            mock.patch.object(
                fs, "_write_file_cache_update", new_callable=mock.AsyncMock
            ) as mock_update,
        ):
            await fs._pipe_file(path, b"some-data")

        mock_update.assert_awaited_once_with(path)
        expected_rcu = bucket_layout.caching_tier == CachingTier.RAPID_CACHE_ULTRA
        assert mock_init_aaow.await_args.kwargs["storage_class"] == (
            "RAPID" if expected_rcu else None
        )
        mock_close_aaow.assert_awaited_once_with(writer, finalize_on_close=expected_rcu)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bucket_layout", RAPID_WRITE_LAYOUTS)
    async def test_put_file_zonal_routes_through_write_cache_update(
        self, bucket_layout
    ):
        """The zonal put_file path routes through the shared cache updater."""
        fs = ExtendedGcsFileSystem(
            token="anon", skip_instance_cache=True, rcu_rapid_write=True
        )
        fs._grpc_client = mock.MagicMock()
        rpath = f"{TEST_ZONAL_BUCKET}/dir/file.txt"

        writer = mock.MagicMock()
        writer.append = mock.AsyncMock()

        with tmpfile() as lpath:
            with open(lpath, "wb") as f:
                f.write(b"some-data")

            with (
                mock.patch.object(
                    fs,
                    "_lookup_bucket_layout",
                    new_callable=mock.AsyncMock,
                    return_value=bucket_layout,
                ),
                mock.patch.object(fs, "_get_grpc_client", new_callable=mock.AsyncMock),
                mock.patch(
                    "gcsfs.extended_gcsfs.zb_hns_utils.init_aaow",
                    new_callable=mock.AsyncMock,
                    return_value=writer,
                ) as mock_init_aaow,
                mock.patch(
                    "gcsfs.extended_gcsfs.zb_hns_utils.close_aaow",
                    new_callable=mock.AsyncMock,
                ) as mock_close_aaow,
                mock.patch.object(
                    fs, "_write_file_cache_update", new_callable=mock.AsyncMock
                ) as mock_update,
            ):
                await fs._put_file(lpath, rpath)

        mock_update.assert_awaited_once_with(rpath)
        expected_rcu = bucket_layout.caching_tier == CachingTier.RAPID_CACHE_ULTRA
        assert mock_init_aaow.await_args.kwargs["storage_class"] == (
            "RAPID" if expected_rcu else None
        )
        mock_close_aaow.assert_awaited_once_with(writer, finalize_on_close=expected_rcu)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "payload, expected_chunks, expected_updates",
        [
            (
                b"hello world",
                [b"hell", b"o wo", b"rld"],
                [(11, 0), (11, 4), (11, 8), (11, 11)],
            ),
            (b"", [], [(0, 0)]),
        ],
        ids=["chunked", "empty"],
    )
    @pytest.mark.parametrize("bucket_layout", RAPID_WRITE_LAYOUTS)
    async def test_put_file_updates_callback(
        self, bucket_layout, payload, expected_chunks, expected_updates
    ):
        """_put_file sets the callback size and updates progress after each chunk."""
        fs = ExtendedGcsFileSystem(
            token="anon", skip_instance_cache=True, rcu_rapid_write=True
        )
        fs._grpc_client = mock.MagicMock()
        rpath = f"{TEST_ZONAL_BUCKET}/dir/file.txt"

        writer = mock.MagicMock()
        writer.append = mock.AsyncMock()
        updates = []
        cb = Callback(
            hooks={"progress": lambda size, value, **_: updates.append((size, value))}
        )

        with tmpfile() as lpath:
            with open(lpath, "wb") as f:
                f.write(payload)

            with (
                mock.patch.object(
                    fs,
                    "_lookup_bucket_layout",
                    new_callable=mock.AsyncMock,
                    return_value=bucket_layout,
                ),
                mock.patch.object(fs, "_get_grpc_client", new_callable=mock.AsyncMock),
                mock.patch(
                    "gcsfs.extended_gcsfs.zb_hns_utils.init_aaow",
                    new_callable=mock.AsyncMock,
                    return_value=writer,
                ),
                mock.patch(
                    "gcsfs.extended_gcsfs.zb_hns_utils.close_aaow",
                    new_callable=mock.AsyncMock,
                ),
                mock.patch.object(
                    fs, "_write_file_cache_update", new_callable=mock.AsyncMock
                ),
            ):
                await fs._put_file(lpath, rpath, chunksize=4, callback=cb)

        assert cb.size == len(payload)
        assert cb.value == len(payload)
        assert updates == expected_updates
        assert [c.args[0] for c in writer.append.await_args_list] == expected_chunks

    @pytest.mark.asyncio
    @pytest.mark.parametrize("finalize_on_close", [None, True])
    @pytest.mark.parametrize("bucket_layout", RAPID_WRITE_LAYOUTS)
    async def test_pipe_file_failure_closes_without_finalizing(
        self, bucket_layout, finalize_on_close
    ):
        """A failed pipe_file closes the writer without finalizing the partial object and still updates the dircache."""
        fs = ExtendedGcsFileSystem(
            token="anon", skip_instance_cache=True, rcu_rapid_write=True
        )
        fs._grpc_client = mock.MagicMock()
        path = f"{TEST_ZONAL_BUCKET}/dir/file.txt"

        writer = mock.MagicMock()
        writer.append = mock.AsyncMock(side_effect=ConnectionError("append failed"))

        with (
            mock.patch.object(
                fs,
                "_lookup_bucket_layout",
                new_callable=mock.AsyncMock,
                return_value=bucket_layout,
            ),
            mock.patch.object(fs, "_get_grpc_client", new_callable=mock.AsyncMock),
            mock.patch(
                "gcsfs.extended_gcsfs.zb_hns_utils.init_aaow",
                new_callable=mock.AsyncMock,
                return_value=writer,
            ),
            mock.patch(
                "gcsfs.extended_gcsfs.zb_hns_utils.close_aaow",
                new_callable=mock.AsyncMock,
            ) as mock_close_aaow,
            mock.patch.object(
                fs, "_write_file_cache_update", new_callable=mock.AsyncMock
            ) as mock_update,
        ):
            with pytest.raises(ConnectionError, match="append failed"):
                await fs._pipe_file(
                    path, b"some-data", finalize_on_close=finalize_on_close
                )

        mock_close_aaow.assert_awaited_once_with(writer, finalize_on_close=False)
        mock_update.assert_awaited_once_with(path)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("finalize_on_close", [None, True])
    @pytest.mark.parametrize("bucket_layout", RAPID_WRITE_LAYOUTS)
    async def test_put_file_failure_closes_without_finalizing(
        self, bucket_layout, finalize_on_close
    ):
        """A failed put_file closes the writer without finalizing the partial object and still updates the dircache."""
        fs = ExtendedGcsFileSystem(
            token="anon", skip_instance_cache=True, rcu_rapid_write=True
        )
        fs._grpc_client = mock.MagicMock()
        rpath = f"{TEST_ZONAL_BUCKET}/dir/file.txt"

        writer = mock.MagicMock()
        writer.append = mock.AsyncMock(side_effect=ConnectionError("append failed"))

        with tmpfile() as lpath:
            with open(lpath, "wb") as f:
                f.write(b"some-data")

            with (
                mock.patch.object(
                    fs,
                    "_lookup_bucket_layout",
                    new_callable=mock.AsyncMock,
                    return_value=bucket_layout,
                ),
                mock.patch.object(fs, "_get_grpc_client", new_callable=mock.AsyncMock),
                mock.patch(
                    "gcsfs.extended_gcsfs.zb_hns_utils.init_aaow",
                    new_callable=mock.AsyncMock,
                    return_value=writer,
                ),
                mock.patch(
                    "gcsfs.extended_gcsfs.zb_hns_utils.close_aaow",
                    new_callable=mock.AsyncMock,
                ) as mock_close_aaow,
                mock.patch.object(
                    fs, "_write_file_cache_update", new_callable=mock.AsyncMock
                ) as mock_update,
            ):
                with pytest.raises(ConnectionError, match="append failed"):
                    await fs._put_file(
                        lpath, rpath, finalize_on_close=finalize_on_close
                    )

        mock_close_aaow.assert_awaited_once_with(writer, finalize_on_close=False)
        mock_update.assert_awaited_once_with(rpath)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bucket_layout", RAPID_WRITE_LAYOUTS)
    async def test_put_file_missing_lpath_does_not_open_writer(
        self, bucket_layout, tmp_path
    ):
        """A missing local file fails before the writer replaces the object."""
        fs = ExtendedGcsFileSystem(
            token="anon", skip_instance_cache=True, rcu_rapid_write=True
        )
        fs._grpc_client = mock.MagicMock()

        with (
            mock.patch.object(
                fs,
                "_lookup_bucket_layout",
                new_callable=mock.AsyncMock,
                return_value=bucket_layout,
            ),
            mock.patch.object(fs, "_get_grpc_client", new_callable=mock.AsyncMock),
            mock.patch(
                "gcsfs.extended_gcsfs.zb_hns_utils.init_aaow",
                new_callable=mock.AsyncMock,
            ) as mock_init_aaow,
        ):
            with pytest.raises(FileNotFoundError):
                await fs._put_file(
                    str(tmp_path / "missing"), f"{TEST_ZONAL_BUCKET}/dir/file.txt"
                )

        mock_init_aaow.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bucket_layout", RAPID_WRITE_LAYOUTS)
    @pytest.mark.parametrize(
        "data",
        ["text", memoryview(bytes(8))[::2]],
        ids=["str", "non_contiguous"],
    )
    async def test_pipe_file_rejected_data_does_not_open_writer(
        self, bucket_layout, data
    ):
        """Data that is not bytes-like fails before the writer replaces the
        object."""
        fs = ExtendedGcsFileSystem(
            token="anon", skip_instance_cache=True, rcu_rapid_write=True
        )
        fs._grpc_client = mock.MagicMock()

        with (
            mock.patch.object(
                fs,
                "_lookup_bucket_layout",
                new_callable=mock.AsyncMock,
                return_value=bucket_layout,
            ),
            mock.patch.object(fs, "_get_grpc_client", new_callable=mock.AsyncMock),
            mock.patch(
                "gcsfs.extended_gcsfs.zb_hns_utils.init_aaow",
                new_callable=mock.AsyncMock,
            ) as mock_init_aaow,
        ):
            with pytest.raises(TypeError):
                await fs._pipe_file(f"{TEST_ZONAL_BUCKET}/dir/file.txt", data)

        mock_init_aaow.assert_not_awaited()


@pytest.fixture
def mock_gcsfs():
    fs = mock.Mock()
    fs._split_path.return_value = ("test-bucket", "test-key", "123")
    fs.split_path.return_value = ("test-bucket", "test-key", "123")
    fs.info.return_value = {"size": 1000, "generation": "123", "name": "test-key"}
    fs.loop = mock.Mock()
    # Stub the MRDPoolCache so ZonalFile.__init__ doesn't try real RPCs.
    mock_pool = mock.Mock()
    mock_pool.persisted_size = 1000
    mock_pool.details = None
    fs._mrd_pool_cache = mock.Mock()
    fs._mrd_pool_cache.get = mock.AsyncMock(return_value=mock_pool)
    fs._cat_file = mock.AsyncMock(return_value=b"")
    fs._fetch_range_split = mock.AsyncMock(return_value=[b""])
    return fs


def test_zonal_file_generation_kwarg_handling(mock_gcsfs):
    """Test that ZonalFile explicitly provided generation kwarg is not dropped."""
    from gcsfs.zonal_file import ZonalFile

    mock_gcsfs.loop = fsspec.asyn.get_loop()
    # split_path returns None for generation when it's not in the path
    mock_gcsfs.split_path.return_value = ("test-bucket", "test-key", None)
    zf = ZonalFile(
        gcsfs=mock_gcsfs, path="gs://test-bucket/test-key", mode="rb", generation="456"
    )

    mock_gcsfs._mrd_pool_cache.get.assert_awaited_once_with(
        "test-bucket",
        "test-key",
        "456",
        pool_size=mock.ANY,
        cache_type=mock.ANY,
        cache_source=mock.ANY,
    )
    zf.close()


def test_zonal_file_generation_path_handling(mock_gcsfs):
    """Test that ZonalFile parses generation from the path when provided."""
    from gcsfs.zonal_file import ZonalFile

    mock_gcsfs.loop = fsspec.asyn.get_loop()
    mock_gcsfs.split_path.return_value = ("test-bucket", "test-key", "123")
    zf = ZonalFile(gcsfs=mock_gcsfs, path="gs://test-bucket/test-key#123", mode="rb")

    mock_gcsfs._mrd_pool_cache.get.assert_awaited_once_with(
        "test-bucket",
        "test-key",
        "123",
        pool_size=mock.ANY,
        cache_type=mock.ANY,
        cache_source=mock.ANY,
    )
    zf.close()


@pytest.mark.parametrize(
    "setup_action, error_match",
    [
        (lambda f: setattr(f, "mode", "rb"), "File not in write mode"),
        (lambda f: setattr(f, "closed", True), "I/O operation on closed file"),
        (
            lambda f: setattr(f, "forced", True),
            "This file has been force-flushed, can only close",
        ),
    ],
    ids=["not_writable", "closed", "force_flushed"],
)
def test_zonal_file_write_value_errors(
    extended_gcsfs, zonal_write_mocks, setup_action, error_match, file_path
):
    """Test ZonalFile.write raises ValueError for invalid states."""
    with extended_gcsfs.open(file_path, "wb") as f:
        setup_action(f)
        with pytest.raises(ValueError, match=error_match):
            f.write(test_data)


def test_zonal_file_write_success(extended_gcsfs, zonal_write_mocks, file_path):
    """Test that writing to a ZonalFile works (mock: calls append, real: writes data)."""
    data1 = b"first part "
    data2 = b"second part"
    with extended_gcsfs.open(file_path, "wb", finalize_on_close=True) as f:
        bytes_written1 = f.write(data1)
        assert bytes_written1 == len(data1)
        assert f.loc == len(data1)

        bytes_written2 = f.write(data2)
        assert bytes_written2 == len(data2)
        assert f.loc == len(data1) + len(data2)

    if zonal_write_mocks:
        zonal_write_mocks["aaow"].append.assert_has_awaits(
            [mock.call(data1), mock.call(data2)]
        )
    else:
        assert extended_gcsfs.cat(file_path) == data1 + data2


def _numpy():
    return pytest.importorskip("numpy")


@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
@pytest.mark.parametrize(
    "make_data",
    [
        lambda: bytearray(b"bytearray"),
        lambda: memoryview(b"memoryview"),
        lambda: array.array("i", [1, 2, 3]),
        lambda: memoryview(array.array("d", [1.5, 2.5])),
        lambda: _numpy().arange(5, dtype="int32"),
        # bool() of this array is False, so a writer given it as is would
        # silently drop its 4 bytes.
        lambda: _numpy().zeros(1, dtype="int32"),
        lambda: _numpy().arange(6, dtype="float32").reshape(2, 3),
        lambda: _numpy().zeros((0, 3), dtype="float32"),
    ],
    ids=[
        "bytearray",
        "memoryview",
        "typed_array",
        "typed_memoryview",
        "numpy",
        "numpy_single_zero",
        "numpy_2d",
        "numpy_empty_2d",
    ],
)
def test_zonal_file_write_accepts_any_bytes_like_object(
    extended_gcsfs, zonal_write_mocks, file_path, make_data
):
    """write() takes any bytes-like object, as a binary file does, and counts
    bytes: len() of a typed buffer counts its elements instead."""
    data = make_data()
    payload = bytes(memoryview(data))
    with extended_gcsfs.open(file_path, "wb", finalize_on_close=True) as f:
        assert f.write(data) == len(payload)
        assert f.loc == len(payload)

    if zonal_write_mocks:
        # The writer truth-tests and len()s what it is given, so it must get
        # the data as flat bytes.
        (appended,) = [
            c.args[0] for c in zonal_write_mocks["aaow"].append.await_args_list
        ]
        assert bool(appended) is bool(payload)
        assert len(appended) == len(payload)
        assert bytes(appended) == payload
    else:
        assert extended_gcsfs.cat(file_path) == payload


def test_zonal_file_write_passes_bytes_through(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """bytes reach the writer unwrapped: append() puts its argument in an
    io.BytesIO, which shares bytes but copies any other buffer."""
    if not zonal_write_mocks:
        pytest.skip("Inspects the arguments of the mocked writer.")
    data = b"x" * 100
    with extended_gcsfs.open(file_path, "wb", finalize_on_close=True) as f:
        f.write(data)

    (appended,) = [c.args[0] for c in zonal_write_mocks["aaow"].append.await_args_list]
    assert appended is data


@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_pipe_file_passes_bytes_through(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """bytes that fit in one chunk reach the writer unwrapped, as in
    ZonalFile.write; larger bytes are appended in chunksize slices."""
    if not zonal_write_mocks:
        pytest.skip("Inspects the arguments of the mocked writer.")
    data = b"x" * 100
    extended_gcsfs.pipe_file(file_path, data, chunksize=100, finalize_on_close=True)

    (appended,) = [c.args[0] for c in zonal_write_mocks["aaow"].append.await_args_list]
    assert appended is data

    zonal_write_mocks["aaow"].append.reset_mock()
    data = bytes(range(100))
    extended_gcsfs.pipe_file(file_path, data, chunksize=40, finalize_on_close=True)

    appended = [c.args[0] for c in zonal_write_mocks["aaow"].append.await_args_list]
    assert appended == [data[:40], data[40:80], data[80:]]
    assert all(type(chunk) is bytes for chunk in appended)


@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_pipe_file_chunks_typed_buffer_by_bytes(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """chunksize counts bytes even when the data is a typed buffer."""
    data = array.array("d", range(8))
    payload = bytes(memoryview(data))

    extended_gcsfs.pipe_file(file_path, data, chunksize=16, finalize_on_close=True)

    if zonal_write_mocks:
        appended = [
            bytes(c.args[0]) for c in zonal_write_mocks["aaow"].append.await_args_list
        ]
        assert appended == [payload[i : i + 16] for i in range(0, len(payload), 16)]
    else:
        assert extended_gcsfs.cat(file_path) == payload


@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_file_open_write_mode(extended_gcsfs, zonal_write_mocks, file_path):
    """Test that opening a ZonalFile in write mode initializes the writer."""
    bucket, key, _ = extended_gcsfs.split_path(file_path)
    with extended_gcsfs.open(file_path, "wb", finalize_on_close=True):
        pass

    if zonal_write_mocks:
        zonal_write_mocks["init_aaow"].assert_called_once_with(
            extended_gcsfs.grpc_client,
            bucket,
            key,
            None,
            _DEFAULT_FLUSH_INTERVAL_BYTES,
            if_generation_match=None,
            storage_class=zonal_write_mocks["storage_class"],
            content_type="application/octet-stream",
        )
    else:
        assert extended_gcsfs.exists(file_path)


@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_file_open_write_mode_with_custom_flush_interval_bytes(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """Test that opening a ZonalFile in write mode initializes the writer."""
    bucket, key, _ = extended_gcsfs.split_path(file_path)
    custom_flush_interval_bytes = 4 * 1024 * 1024
    with extended_gcsfs.open(
        file_path,
        "wb",
        finalize_on_close=True,
        flush_interval_bytes=custom_flush_interval_bytes,
    ):
        pass

    if zonal_write_mocks:
        zonal_write_mocks["init_aaow"].assert_called_once_with(
            extended_gcsfs.grpc_client,
            bucket,
            key,
            None,
            custom_flush_interval_bytes,
            if_generation_match=None,
            storage_class=zonal_write_mocks["storage_class"],
            content_type="application/octet-stream",
        )
    else:
        assert extended_gcsfs.exists(file_path)


@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_file_open_create_mode(extended_gcsfs, zonal_write_mocks, file_path):
    """mode="xb" opens the writer with the exclusive-create precondition."""
    bucket, key, _ = extended_gcsfs.split_path(file_path)
    with extended_gcsfs.open(file_path, "xb", finalize_on_close=True):
        pass

    if zonal_write_mocks:
        zonal_write_mocks["init_aaow"].assert_called_once_with(
            extended_gcsfs.grpc_client,
            bucket,
            key,
            None,
            _DEFAULT_FLUSH_INTERVAL_BYTES,
            if_generation_match=0,
            storage_class=zonal_write_mocks["storage_class"],
            content_type="application/octet-stream",
        )
    else:
        assert extended_gcsfs.exists(file_path)


@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_file_flush_failure_invalidates_cache(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """A failed closing flush still drops the cached parent listing of the replaced object."""
    if not zonal_write_mocks:
        pytest.skip("Unit test for closing-flush failures with mocks.")
    path = f"{file_path}/obj"
    extended_gcsfs.dircache[file_path] = [{"name": path, "type": "file", "size": 1}]
    zonal_write_mocks["aaow"].flush.side_effect = NotFound("flush failed")

    with pytest.raises(NotFound, match="flush failed"):
        with extended_gcsfs.open(path, "wb") as f:
            f.write(test_data)

    assert file_path not in extended_gcsfs.dircache


@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
@pytest.mark.parametrize(
    "failing_call, closes_stream",
    [("append", True), ("flush", True), ("finalize", True), ("flush", False)],
    ids=["append", "flush", "finalize", "flush-stream-left-open"],
)
def test_zonal_file_failed_writer_call_surfaces_its_error_without_finalizing(
    extended_gcsfs, zonal_write_mocks, file_path, failing_call, closes_stream
):
    """A failed append, flush or finalize raises its own error, and close() neither
    retries the call nor finalizes the partial object."""
    if not zonal_write_mocks:
        pytest.skip("Unit test for writer failures with mocks.")
    aaow = zonal_write_mocks["aaow"]
    calls = {"failed": False}

    async def closed_stream_flush():
        # The SDK refuses to flush a stream that a failed call has closed.
        if not aaow._is_stream_open:
            raise ValueError("Stream is not open. Call open() before flush().")

    async def fail_once(*args, **kwargs):
        if calls["failed"]:
            return await closed_stream_flush()
        calls["failed"] = True
        if closes_stream:
            aaow._is_stream_open = False
        raise NotFound("writer call failed")

    aaow.flush.side_effect = closed_stream_flush
    getattr(aaow, failing_call).side_effect = fail_once

    with pytest.raises(NotFound, match="writer call failed"):
        with extended_gcsfs.open(file_path, "wb") as f:
            f.write(test_data)
            if failing_call == "flush":
                f.flush()
            elif failing_call == "finalize":
                f.commit()

    assert getattr(aaow, failing_call).await_count == 1
    assert not any(
        c.kwargs.get("finalize_on_close") for c in aaow.close.await_args_list
    )


@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_file_text_mode_failed_write_surfaces_its_error(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """TextIOWrapper.close() calls flush(force=False) before close(), which must not
    call aaow.flush() on an aborted stream and mask the original write error."""
    if not zonal_write_mocks:
        pytest.skip("Unit test for text-mode writer failures with mocks.")
    aaow = zonal_write_mocks["aaow"]
    append_calls = 0

    async def closed_stream_flush():
        if not aaow._is_stream_open:
            raise ValueError("Stream is not open. Call open() before flush().")

    async def fail_second_append(data):
        nonlocal append_calls
        append_calls += 1
        if append_calls == 2:
            aaow._is_stream_open = False
            raise NotFound("second append failed")

    aaow.flush.side_effect = closed_stream_flush
    aaow.append.side_effect = fail_second_append

    with pytest.raises(NotFound, match="second append failed"):
        with extended_gcsfs.open(file_path, "w") as f:
            f.write("a" * 9000)
            f.write("b" * 9000)

    assert aaow.append.await_count == 2
    aaow.flush.assert_not_awaited()
    assert not any(
        c.kwargs.get("finalize_on_close") for c in aaow.close.await_args_list
    )


@pytest.mark.parametrize("mode", ["wb", "xb", "ab"])
@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_file_with_block_exception_closes_without_finalizing(
    extended_gcsfs, zonal_write_mocks, file_path, mode
):
    """An exception raised by other code inside the `with` block propagates, and
    the file is closed without the closing flush and without finalizing the
    partial object."""
    is_rcu = (
        zonal_write_mocks["storage_class"] == "RAPID"
        if zonal_write_mocks
        else extended_gcsfs._sync_lookup_bucket_layout(TEST_ZONAL_BUCKET).is_rcu
    )
    open_kwargs = {} if is_rcu else {"finalize_on_close": True}

    seed_gen = None
    if not zonal_write_mocks and mode == "ab":
        with extended_gcsfs.open(file_path, "wb", finalize_on_close=False) as seed:
            seed.write(b"seed-")
        extended_gcsfs.invalidate_cache(file_path)
        seed_gen = extended_gcsfs.info(file_path)["generation"]

    with pytest.raises(RuntimeError, match="caller failed"):
        with extended_gcsfs.open(file_path, mode, **open_kwargs) as f:
            assert f.finalize_on_close is True
            f.write(test_data)
            raise RuntimeError("caller failed")

    assert f.closed
    if zonal_write_mocks:
        zonal_write_mocks["aaow"].flush.assert_not_awaited()
        zonal_write_mocks["aaow"].close.assert_awaited_once_with(
            finalize_on_close=False
        )
    else:
        extended_gcsfs.invalidate_cache(file_path)
        info = extended_gcsfs.info(file_path)
        assert info.get("timeFinalized") is None
        if seed_gen is not None:
            assert info["generation"] == seed_gen


@pytest.mark.parametrize("mode", ["wb", "xb", "ab"])
@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_file_with_block_exception_before_write_does_not_open_writer(
    extended_gcsfs, zonal_write_mocks, file_path, mode
):
    """Raising before the first write() closes without opening the writer,
    leaving any existing object intact and the caller's exception unmasked."""
    parent = extended_gcsfs._parent(file_path)
    if zonal_write_mocks:
        zonal_write_mocks["init_aaow"].side_effect = FileExistsError("must not open")
        extended_gcsfs.dircache[parent] = []
    else:
        with extended_gcsfs.open(file_path, "wb", finalize_on_close=True) as existing:
            existing.write(test_data)
        extended_gcsfs.invalidate_cache(file_path)
        before_gen = extended_gcsfs.info(file_path)["generation"]

    with pytest.raises(RuntimeError, match="caller failed"):
        with extended_gcsfs.open(file_path, mode, finalize_on_close=True) as f:
            raise RuntimeError("caller failed")

    assert f.closed
    assert not f.forced
    if zonal_write_mocks:
        assert parent in extended_gcsfs.dircache
        zonal_write_mocks["init_aaow"].assert_not_awaited()
        zonal_write_mocks["aaow"].close.assert_not_awaited()
    else:
        extended_gcsfs.invalidate_cache(file_path)
        after_info = extended_gcsfs.info(file_path)
        assert after_info["generation"] == before_gen
        assert after_info.get("timeFinalized") is not None
        assert extended_gcsfs.cat(file_path) == test_data

        missing_path = f"{file_path}-missing"
        with pytest.raises(RuntimeError, match="caller failed"):
            with extended_gcsfs.open(missing_path, mode, finalize_on_close=True) as f2:
                raise RuntimeError("caller failed")
        assert f2.closed
        extended_gcsfs.invalidate_cache(missing_path)
        assert not extended_gcsfs.exists(missing_path)


@pytest.mark.parametrize(
    "teardown_error",
    [FSTimeoutError, concurrent.futures.CancelledError],
    ids=["failing", "cancelled"],
)
@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_file_with_block_exception_is_not_masked_by_close_error(
    extended_gcsfs, zonal_write_mocks, file_path, teardown_error, caplog
):
    """A close that fails or is cancelled after the `with` block raised is
    logged and does not replace the caller's exception."""
    if not zonal_write_mocks:
        pytest.skip("Unit test for close failures with mocks.")

    with (
        caplog.at_level(logging.WARNING, logger="gcsfs.zonal_file"),
        mock.patch(
            "gcsfs.zonal_file.sync_teardown", side_effect=teardown_error("close failed")
        ),
        pytest.raises(RuntimeError, match="caller failed"),
    ):
        with extended_gcsfs.open(file_path, "wb", finalize_on_close=True) as f:
            f.write(test_data)
            raise RuntimeError("caller failed")

    assert f.closed
    assert "Failed to close" in caplog.text


@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_file_with_block_exception_after_commit_keeps_object_finalized(
    extended_gcsfs, zonal_write_mocks, file_path, caplog
):
    """Raising after commit() leaves the finalized object as it is: no closing
    flush, no warning about one, and no second close of the stream."""
    if not zonal_write_mocks:
        pytest.skip("Unit test for raising after commit() with mocks.")
    aaow = zonal_write_mocks["aaow"]

    with (
        caplog.at_level(logging.WARNING, logger="gcsfs.zonal_file"),
        pytest.raises(RuntimeError, match="caller failed"),
    ):
        with extended_gcsfs.open(file_path, "wb", finalize_on_close=True) as f:
            f.write(test_data)
            f.commit()
            raise RuntimeError("caller failed")

    assert f.closed
    assert f.finalized
    aaow.finalize.assert_awaited_once()
    aaow.flush.assert_not_awaited()
    aaow.close.assert_not_awaited()
    assert "already finalized" not in caplog.text


@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_file_open_write_mode_with_if_generation_match(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """An explicit precondition is forwarded to the writer."""
    bucket, key, _ = extended_gcsfs.split_path(file_path)
    if zonal_write_mocks:
        with extended_gcsfs.open(
            file_path, "wb", finalize_on_close=True, if_generation_match=7
        ) as f:
            f.write(test_data)
        zonal_write_mocks["init_aaow"].assert_called_once_with(
            extended_gcsfs.grpc_client,
            bucket,
            key,
            None,
            _DEFAULT_FLUSH_INTERVAL_BYTES,
            if_generation_match=7,
            storage_class=zonal_write_mocks["storage_class"],
            content_type="application/octet-stream",
        )
    else:
        # file_path does not exist, so generation 7 cannot match.
        try:
            with pytest.raises(GenerationMismatchError):
                with extended_gcsfs.open(
                    file_path, "wb", finalize_on_close=True, if_generation_match=7
                ) as f:
                    f.write(test_data)
        except NotImplementedError:
            pytest.skip(
                "zonal CAS needs a google-cloud-storage release with Preconditions"
            )


@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
@pytest.mark.parametrize(
    "mode, kwargs, error",
    [
        ("xb", {}, FileExistsError("exists")),
        ("wb", {"if_generation_match": 7}, GenerationMismatchError("path", 7)),
        ("wb", {"if_generation_match": 7}, NotImplementedError("no Preconditions")),
    ],
)
def test_zonal_file_failed_writer_open_is_not_retried_on_close(
    extended_gcsfs, zonal_write_mocks, file_path, mode, kwargs, error
):
    """A writer that fails to open raises once; close() does not open it again."""
    if not zonal_write_mocks:
        pytest.skip("Unit test for writer open failures with mocks.")
    zonal_write_mocks["init_aaow"].side_effect = error

    with pytest.raises(type(error)):
        with extended_gcsfs.open(file_path, mode, **kwargs) as f:
            f.write(test_data)

    zonal_write_mocks["init_aaow"].assert_awaited_once()
    assert f.closed


@mock.patch("gcsfs.zonal_file.asyn.sync")
def test_zonal_file_rejects_if_generation_match_before_opening_pool(
    mock_sync, mock_gcsfs
):
    """A read-mode precondition is rejected before any MRD pool lookup."""
    mock_gcsfs.split_path.return_value = ("test-bucket", "test-key", None)
    with pytest.raises(ValueError, match="only valid for write modes"):
        ZonalFile(
            gcsfs=mock_gcsfs,
            path="gs://test-bucket/test-key",
            mode="rb",
            if_generation_match=5,
        )
    mock_sync.assert_not_called()


@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_file_open_append_mode(extended_gcsfs, zonal_write_mocks, file_path):
    """Test that opening a ZonalFile in append mode initializes the writer with generation."""
    bucket, key, _ = extended_gcsfs.split_path(file_path)

    with extended_gcsfs.open(file_path, "ab", finalize_on_close=True) as f:
        f.write(b"data")

    if zonal_write_mocks:
        # check _info is called to get the generation
        zonal_write_mocks["_gcsfs_info"].assert_awaited_once_with(file_path)
        zonal_write_mocks["init_aaow"].assert_called_once_with(
            extended_gcsfs.grpc_client,
            bucket,
            key,
            "12345",
            _DEFAULT_FLUSH_INTERVAL_BYTES,
            if_generation_match=None,
            storage_class=zonal_write_mocks["storage_class"],
        )
    else:
        assert extended_gcsfs.cat(file_path) == b"data"


@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_file_open_append_mode_nonexistent_file(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """Test that opening a non-existent ZonalFile in append mode initializes the writer without generation."""
    bucket, key, _ = extended_gcsfs.split_path(file_path)

    if zonal_write_mocks:
        # Configure _info to raise FileNotFoundError to simulate non-existent file
        extended_gcsfs._info.side_effect = FileNotFoundError
    else:
        try:
            extended_gcsfs.rm(file_path)
        except FileNotFoundError:
            pass

    with extended_gcsfs.open(file_path, "ab", finalize_on_close=True) as f:
        f.write(test_data)

    if zonal_write_mocks:
        # init_aaow should be called with generation=None
        zonal_write_mocks["init_aaow"].assert_called_once_with(
            extended_gcsfs.grpc_client,
            bucket,
            key,
            None,
            _DEFAULT_FLUSH_INTERVAL_BYTES,
            if_generation_match=None,
            storage_class=zonal_write_mocks["storage_class"],
            content_type="application/octet-stream",
        )
        # _info is called to get the generation, but it fails
        extended_gcsfs._info.assert_awaited_once()
    else:
        assert extended_gcsfs.cat(file_path) == test_data


@pytest.mark.parametrize("mode", ["wb", "xb", "ab"])
@pytest.mark.parametrize(
    "zonal_write_mocks",
    [layouts.STANDARD_RCU, layouts.HIERARCHICAL_RCU],
    indirect=True,
)
def test_open_write_modes_use_zonal_file_on_rcu_with_rcu_rapid_write(
    extended_gcsfs, zonal_write_mocks, file_path, mode
):
    """With rcu_rapid_write (set by zonal_write_mocks), every write mode on an RCU
    bucket opens a ZonalFile that writes RAPID and finalizes on close by default."""
    with extended_gcsfs.open(file_path, mode) as f:
        assert isinstance(f, ZonalFile)
        assert f.finalize_on_close is True
        f.write(test_data)

    if zonal_write_mocks:
        assert (
            zonal_write_mocks["init_aaow"].await_args.kwargs["storage_class"] == "RAPID"
        )
        zonal_write_mocks["aaow"].close.assert_awaited_once_with(finalize_on_close=True)
    else:
        info = extended_gcsfs.info(file_path)
        assert info.get("storageClass") == "RAPID"
        assert info.get("timeFinalized") is not None
        assert extended_gcsfs.cat(file_path) == test_data


@pytest.mark.parametrize(
    "write_path",
    ["open_wb", "pipe_file", "put_file", "simple_upload", "initiate_upload"],
)
@pytest.mark.parametrize(
    "kwargs, expected",
    [
        (
            {
                "content_type": "text/csv",
                "metadata": {"owner": "team-a"},
                "fixed_key_metadata": {"cache_control": "no-cache"},
            },
            ("text/csv", {"owner": "team-a"}, {"cache_control": "no-cache"}),
        ),
        (
            {"content_type": "application/octet-stream"},
            ("application/octet-stream", None, None),
        ),
        ({"content_type": None}, ("application/octet-stream", None, None)),
    ],
    ids=["metadata", "default_content_type", "none_content_type"],
)
@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_writes_forward_object_metadata(
    extended_gcsfs, zonal_write_mocks, file_path, tmp_path, write_path, kwargs, expected
):
    """Each gRPC write path forwards content_type, metadata and
    fixed_key_metadata to init_aaow, including the default content type, which
    Rapid writes otherwise leave unset."""
    if zonal_write_mocks is None:
        pytest.skip("Checks the mocked init_aaow.")
    from gcsfs.extended_gcsfs import initiate_upload, simple_upload

    bucket, key, _ = extended_gcsfs.split_path(file_path)
    if write_path == "open_wb":
        with extended_gcsfs.open(file_path, "wb", finalize_on_close=True, **kwargs):
            pass
    elif write_path == "pipe_file":
        extended_gcsfs.pipe_file(file_path, b"data", **kwargs)
    elif write_path == "put_file":
        lpath = tmp_path / "data"
        lpath.write_bytes(b"data")
        extended_gcsfs.put_file(str(lpath), file_path, **kwargs)
    elif write_path == "simple_upload":
        upload_kwargs = dict(kwargs)
        upload_kwargs["metadatain"] = upload_kwargs.pop("metadata", None)
        fsspec.asyn.sync(
            extended_gcsfs.loop,
            simple_upload,
            extended_gcsfs,
            bucket,
            key,
            b"data",
            **upload_kwargs,
        )
    else:
        fsspec.asyn.sync(
            extended_gcsfs.loop, initiate_upload, extended_gcsfs, bucket, key, **kwargs
        )
    call = zonal_write_mocks["init_aaow"].await_args
    assert call.args[1:3] == (bucket, key)
    sent = ("content_type", "metadata", "fixed_key_metadata")
    # ZonalFile sends empty dicts where the other paths send None.
    assert tuple(call.kwargs.get(name) or None for name in sent) == expected


@pytest.mark.parametrize(
    "filename, expected",
    [("notes.csv", "text/csv"), ("payload", "application/octet-stream")],
)
@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_put_file_guesses_content_type(
    extended_gcsfs, zonal_write_mocks, file_path, tmp_path, filename, expected
):
    """put_file guesses the content type from lpath like HTTP uploads do."""
    if zonal_write_mocks is None:
        pytest.skip("Checks the mocked init_aaow.")
    lpath = tmp_path / filename
    lpath.write_bytes(b"data")
    extended_gcsfs.put_file(str(lpath), file_path)
    assert zonal_write_mocks["init_aaow"].await_args.kwargs["content_type"] == expected


@pytest.mark.parametrize(
    "exists, kwargs, warned",
    [
        (True, {"metadata": {"owner": "team-a"}}, "metadata"),
        (True, {}, None),
        (False, {"metadata": {"owner": "team-b"}}, None),
    ],
    ids=["existing_explicit_metadata", "existing_plain", "missing_creates"],
)
@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_file_append_object_metadata(
    extended_gcsfs, zonal_write_mocks, file_path, caplog, exists, kwargs, warned
):
    """An append to an existing object warns once about the object metadata the
    caller passed and logs nothing for a plain append. An append that creates
    the object sends the metadata."""
    if zonal_write_mocks is None:
        pytest.skip("Checks the mocked SDK writer.")
    if not exists:
        zonal_write_mocks["_gcsfs_info"].side_effect = FileNotFoundError(file_path)
    writer = zonal_write_mocks["aaow"]
    writer_cls = mock.Mock(return_value=writer)
    writer_cls.from_blob.return_value = writer
    with (
        mock.patch.object(zb_hns_utils, "init_aaow", _REAL_INIT_AAOW),
        mock.patch.object(zb_hns_utils, "AsyncAppendableObjectWriter", writer_cls),
        caplog.at_level(logging.DEBUG, logger="gcsfs"),
    ):
        with extended_gcsfs.open(file_path, "ab", **kwargs) as f:
            f.write(b"data")

    if exists:
        writer_cls.from_blob.assert_not_called()
        assert writer_cls.call_args.kwargs["generation"] == "12345"
    else:
        writer_cls.assert_not_called()
        blob = writer_cls.from_blob.call_args.kwargs["blob"]
        assert blob.metadata == {"owner": "team-b"}
    ignored = [
        r for r in caplog.records if "appending to an existing object" in r.getMessage()
    ]
    if warned:
        assert [r.levelno for r in ignored] == [logging.WARNING]
        assert ignored[0].getMessage().startswith(f"{warned} ignored")
    else:
        assert ignored == []


@pytest.mark.parametrize("mode", ["wb", "ab", "xb"])
@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_file_write_modes_reject_kms_key_name_without_preconditions(
    extended_gcsfs, zonal_write_mocks, file_path, mode
):
    """When Preconditions is None (or on RCU), write modes raise NotImplementedError
    for kms_key_name without creating an object."""
    with mock.patch.object(zb_hns_utils, "Preconditions", None):
        with pytest.raises(NotImplementedError, match="kms_key_name"):
            extended_gcsfs.open(
                file_path,
                mode,
                kms_key_name="projects/p/locations/l/keyRings/r/cryptoKeys/k",
            )

    if zonal_write_mocks:
        zonal_write_mocks["init_aaow"].assert_not_called()
    else:
        assert not extended_gcsfs.exists(file_path)


@pytest.mark.skipif(is_real_gcs(), reason="Unit test using mocked Preconditions.")
@pytest.mark.parametrize(
    "mode, extra_kwargs, expected_match",
    [
        ("wb", {}, None),
        ("xb", {}, 0),
        ("wb", {"if_generation_match": 7}, 7),
    ],
    ids=["wb", "xb", "wb_cas"],
)
@pytest.mark.parametrize(
    "zonal_write_mocks", [layouts.ZONAL_HIERARCHICAL], indirect=True
)
def test_zonal_file_write_modes_forward_kms_key_name_when_preconditions_available(
    extended_gcsfs, zonal_write_mocks, file_path, mode, extra_kwargs, expected_match
):
    """On Zonal buckets with Preconditions available, write/create/CAS opens forward kms_key_name."""
    bucket, key, _ = extended_gcsfs.split_path(file_path)
    kms_key = "projects/p/locations/l/keyRings/r/cryptoKeys/k"
    with mock.patch.object(zb_hns_utils, "Preconditions", object()):
        with extended_gcsfs.open(
            file_path,
            mode,
            finalize_on_close=True,
            kms_key_name=kms_key,
            **extra_kwargs,
        ) as f:
            f.write(test_data)

    zonal_write_mocks["init_aaow"].assert_awaited_once_with(
        extended_gcsfs.grpc_client,
        bucket,
        key,
        None,
        _DEFAULT_FLUSH_INTERVAL_BYTES,
        if_generation_match=expected_match,
        storage_class=None,
        kms_key_name=kms_key,
        content_type="application/octet-stream",
    )


@pytest.mark.skipif(is_real_gcs(), reason="Unit test using mocked Preconditions.")
@pytest.mark.parametrize(
    "zonal_write_mocks", [layouts.ZONAL_HIERARCHICAL], indirect=True
)
def test_zonal_file_append_nonexistent_creates_with_kms_key_name(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """Appending to a missing Zonal object with kms_key_name creates it with kms_key_name,
    even when _info/dircache reports an HNS folder entry at the same path."""
    bucket, key, _ = extended_gcsfs.split_path(file_path)
    kms_key = "projects/p/locations/l/keyRings/r/cryptoKeys/k"
    parent = extended_gcsfs._parent(file_path)
    folder_entry = {
        "name": file_path,
        "size": 0,
        "type": "directory",
        "storageClass": "DIRECTORY",
    }
    zonal_write_mocks["_gcsfs_info"].return_value = folder_entry
    extended_gcsfs.dircache[parent] = [folder_entry]

    try:
        with (
            mock.patch.object(zb_hns_utils, "Preconditions", object()),
            mock.patch.object(
                extended_gcsfs,
                "_call",
                new_callable=mock.AsyncMock,
                side_effect=FileNotFoundError,
            ) as m_call,
        ):
            with extended_gcsfs.open(
                file_path, "ab", finalize_on_close=True, kms_key_name=kms_key
            ) as f:
                f.write(test_data)
    finally:
        extended_gcsfs.dircache.pop(parent, None)

    m_call.assert_awaited_once_with("GET", "b/{}/o/{}", bucket, key, json_out=True)
    zonal_write_mocks["_gcsfs_info"].assert_not_awaited()
    zonal_write_mocks["init_aaow"].assert_awaited_once_with(
        extended_gcsfs.grpc_client,
        bucket,
        key,
        None,
        _DEFAULT_FLUSH_INTERVAL_BYTES,
        if_generation_match=0,
        storage_class=None,
        kms_key_name=kms_key,
        content_type="application/octet-stream",
    )


@pytest.mark.skipif(is_real_gcs(), reason="Unit test using mocked Preconditions.")
@pytest.mark.parametrize(
    "zonal_write_mocks", [layouts.ZONAL_HIERARCHICAL], indirect=True
)
def test_zonal_file_append_kms_key_name_retries_concurrent_create_matching_key(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """If another writer creates a matching-key object between GET 404 and open(if_generation_match=0),
    ZonalFile._init_aaow re-checks GET and appends to the new generation."""
    bucket, key, _ = extended_gcsfs.split_path(file_path)
    kms_key = "projects/p/locations/l/keyRings/r/cryptoKeys/k"
    info_dict = {
        "generation": "999",
        "type": "file",
        "name": file_path,
        "kmsKeyName": f"{kms_key}/cryptoKeyVersions/5",
    }
    zonal_write_mocks["init_aaow"].side_effect = [
        FileExistsError(file_path),
        zonal_write_mocks["aaow"],
    ]

    with (
        mock.patch.object(zb_hns_utils, "Preconditions", object()),
        mock.patch.object(
            extended_gcsfs,
            "_call",
            new_callable=mock.AsyncMock,
            side_effect=[FileNotFoundError, info_dict],
        ) as m_call,
    ):
        with extended_gcsfs.open(
            file_path, "ab", finalize_on_close=True, kms_key_name=kms_key
        ) as f:
            f.write(test_data)

    assert m_call.await_args_list == [
        mock.call("GET", "b/{}/o/{}", bucket, key, json_out=True),
        mock.call("GET", "b/{}/o/{}", bucket, key, json_out=True),
    ]
    assert zonal_write_mocks["init_aaow"].await_args_list == [
        mock.call(
            extended_gcsfs.grpc_client,
            bucket,
            key,
            None,
            _DEFAULT_FLUSH_INTERVAL_BYTES,
            if_generation_match=0,
            storage_class=None,
            kms_key_name=kms_key,
            content_type="application/octet-stream",
        ),
        mock.call(
            extended_gcsfs.grpc_client,
            bucket,
            key,
            "999",
            _DEFAULT_FLUSH_INTERVAL_BYTES,
            if_generation_match=None,
            storage_class=None,
        ),
    ]


@pytest.mark.skipif(is_real_gcs(), reason="Unit test using mocked Preconditions.")
@pytest.mark.parametrize(
    "existing_kms_key",
    [None, "projects/p/locations/l/keyRings/r/cryptoKeys/other/cryptoKeyVersions/1"],
    ids=["unencrypted", "different_key"],
)
@pytest.mark.parametrize(
    "zonal_write_mocks", [layouts.ZONAL_HIERARCHICAL], indirect=True
)
def test_zonal_file_append_kms_key_name_concurrent_create_mismatched_key_raises(
    extended_gcsfs, zonal_write_mocks, file_path, existing_kms_key
):
    """If another writer creates an unencrypted or differently-encrypted object between GET 404
    and open(if_generation_match=0), the retry GET rejects the mismatched key."""
    bucket, key, _ = extended_gcsfs.split_path(file_path)
    kms_key = "projects/p/locations/l/keyRings/r/cryptoKeys/k"
    info_dict = {"generation": "999", "type": "file", "name": file_path}
    if existing_kms_key is not None:
        info_dict["kmsKeyName"] = existing_kms_key
    zonal_write_mocks["init_aaow"].side_effect = FileExistsError(file_path)

    with (
        mock.patch.object(zb_hns_utils, "Preconditions", object()),
        mock.patch.object(
            extended_gcsfs,
            "_call",
            new_callable=mock.AsyncMock,
            side_effect=[FileNotFoundError, info_dict],
        ) as m_call,
    ):
        with pytest.raises(ValueError, match="Cannot append with kms_key_name"):
            with extended_gcsfs.open(
                file_path, "ab", finalize_on_close=True, kms_key_name=kms_key
            ) as f:
                f.write(test_data)

    assert m_call.await_count == 2
    assert zonal_write_mocks["init_aaow"].await_count == 1
    assert f.closed


@pytest.mark.skipif(is_real_gcs(), reason="Unit test using mocked Preconditions.")
@pytest.mark.parametrize(
    "zonal_write_mocks", [layouts.ZONAL_HIERARCHICAL], indirect=True
)
def test_zonal_file_append_kms_key_name_second_file_exists_error_propagates(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """If both create-if-missing attempts hit FileExistsError, the second error propagates."""
    kms_key = "projects/p/locations/l/keyRings/r/cryptoKeys/k"
    zonal_write_mocks["init_aaow"].side_effect = FileExistsError(file_path)

    with (
        mock.patch.object(zb_hns_utils, "Preconditions", object()),
        mock.patch.object(
            extended_gcsfs,
            "_call",
            new_callable=mock.AsyncMock,
            side_effect=FileNotFoundError,
        ) as m_call,
    ):
        with pytest.raises(FileExistsError):
            with extended_gcsfs.open(
                file_path, "ab", finalize_on_close=True, kms_key_name=kms_key
            ) as f:
                f.write(test_data)

    assert m_call.await_count == 2
    assert zonal_write_mocks["init_aaow"].await_count == 2
    assert f.closed


@pytest.mark.skipif(is_real_gcs(), reason="Unit test using mocked Preconditions.")
@pytest.mark.parametrize(
    "existing_kms_key",
    [
        "projects/p/locations/l/keyRings/r/cryptoKeys/k",
        "projects/p/locations/l/keyRings/r/cryptoKeys/k/cryptoKeyVersions/3",
    ],
    ids=["exact_unversioned", "versioned_child"],
)
@pytest.mark.parametrize(
    "explicit_gen",
    [None, "12345", 12345],
    ids=["lookup_gen", "explicit_str_gen", "explicit_int_gen"],
)
@pytest.mark.parametrize(
    "zonal_write_mocks", [layouts.ZONAL_HIERARCHICAL], indirect=True
)
def test_zonal_file_append_existing_matching_kms_key_resumes_without_kms_kwarg(
    extended_gcsfs, zonal_write_mocks, file_path, existing_kms_key, explicit_gen
):
    """Appending to an existing Zonal object whose kmsKeyName matches resumes via
    AppendObjectSpec(generation=...) with kms_key_name omitted, even when parent
    dircache lists an HNS folder entry first or another generation."""
    bucket, key, _ = extended_gcsfs.split_path(file_path)
    kms_key = "projects/p/locations/l/keyRings/r/cryptoKeys/k"
    info_dict = {
        "generation": "12345",
        "type": "file",
        "name": file_path,
        "kmsKeyName": existing_kms_key,
    }
    parent = extended_gcsfs._parent(file_path)
    extended_gcsfs.dircache[parent] = [
        {
            "name": file_path,
            "size": 0,
            "type": "directory",
            "storageClass": "DIRECTORY",
        },
        {"name": file_path, "type": "file", "size": 10, "generation": "9999"},
    ]

    async def real_info(*a, **kw):
        return await _REAL_GCSFS_INFO(extended_gcsfs, *a, **kw)

    zonal_write_mocks["_gcsfs_info"].side_effect = real_info

    open_kwargs = {"finalize_on_close": True, "kms_key_name": kms_key}
    if explicit_gen is not None:
        open_kwargs["generation"] = explicit_gen

    try:
        with (
            mock.patch.object(zb_hns_utils, "Preconditions", object()),
            mock.patch.object(
                extended_gcsfs,
                "_call",
                new_callable=mock.AsyncMock,
                return_value=info_dict,
            ) as m_call,
        ):
            with extended_gcsfs.open(file_path, "ab", **open_kwargs) as f:
                f.write(test_data)
    finally:
        extended_gcsfs.dircache.pop(parent, None)

    expected_call_kwargs = {"json_out": True}
    if explicit_gen is not None:
        expected_call_kwargs["generation"] = "12345"
    m_call.assert_awaited_once_with(
        "GET", "b/{}/o/{}", bucket, key, **expected_call_kwargs
    )
    zonal_write_mocks["_gcsfs_info"].assert_not_awaited()
    expected_gen = "12345" if explicit_gen is None else explicit_gen
    zonal_write_mocks["init_aaow"].assert_awaited_once_with(
        extended_gcsfs.grpc_client,
        bucket,
        key,
        expected_gen,
        _DEFAULT_FLUSH_INTERVAL_BYTES,
        if_generation_match=None,
        storage_class=None,
    )


@pytest.mark.skipif(is_real_gcs(), reason="Unit test using mocked Preconditions.")
@pytest.mark.parametrize(
    "existing_kms_key",
    [
        None,
        "projects/p/locations/l/keyRings/r/cryptoKeys/other/cryptoKeyVersions/1",
        "projects/p/locations/l/keyRings/r/cryptoKeys/k2/cryptoKeyVersions/1",
    ],
    ids=["unencrypted", "different_key", "key_name_prefix_mismatch"],
)
@pytest.mark.parametrize(
    "explicit_gen",
    [None, "12345", 12345],
    ids=["lookup_gen", "explicit_str_gen", "explicit_int_gen"],
)
@pytest.mark.parametrize(
    "zonal_write_mocks", [layouts.ZONAL_HIERARCHICAL], indirect=True
)
def test_zonal_file_append_existing_mismatched_kms_key_raises_before_init_aaow(
    extended_gcsfs, zonal_write_mocks, file_path, existing_kms_key, explicit_gen
):
    """Appending with kms_key_name to an unencrypted or differently-encrypted object
    raises ValueError without opening AAOW or retrying on close."""
    bucket, key, _ = extended_gcsfs.split_path(file_path)
    kms_key = "projects/p/locations/l/keyRings/r/cryptoKeys/k"
    info_dict = {"generation": "12345", "type": "file", "name": file_path}
    if existing_kms_key is not None:
        info_dict["kmsKeyName"] = existing_kms_key

    open_kwargs = {"finalize_on_close": True, "kms_key_name": kms_key}
    if explicit_gen is not None:
        open_kwargs["generation"] = explicit_gen

    with (
        mock.patch.object(zb_hns_utils, "Preconditions", object()),
        mock.patch.object(
            extended_gcsfs,
            "_call",
            new_callable=mock.AsyncMock,
            return_value=info_dict,
        ) as m_call,
    ):
        with pytest.raises(ValueError, match="Cannot append with kms_key_name"):
            with extended_gcsfs.open(file_path, "ab", **open_kwargs) as f:
                f.write(test_data)

    expected_call_kwargs = {"json_out": True}
    if explicit_gen is not None:
        expected_call_kwargs["generation"] = "12345"
    m_call.assert_awaited_once_with(
        "GET", "b/{}/o/{}", bucket, key, **expected_call_kwargs
    )
    zonal_write_mocks["_gcsfs_info"].assert_not_awaited()
    zonal_write_mocks["init_aaow"].assert_not_awaited()
    assert f.closed


@pytest.mark.skipif(is_real_gcs(), reason="Unit test using mocked Preconditions.")
@pytest.mark.parametrize(
    "zonal_write_mocks", [layouts.ZONAL_HIERARCHICAL], indirect=True
)
def test_zonal_file_append_missing_explicit_generation_raises_not_found(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """Appending with kms_key_name and an explicit positive generation raises
    FileNotFoundError when that generation does not exist."""
    bucket, key, _ = extended_gcsfs.split_path(file_path)
    kms_key = "projects/p/locations/l/keyRings/r/cryptoKeys/k"

    with (
        mock.patch.object(zb_hns_utils, "Preconditions", object()),
        mock.patch.object(
            extended_gcsfs,
            "_call",
            new_callable=mock.AsyncMock,
            side_effect=FileNotFoundError,
        ) as m_call,
    ):
        with pytest.raises(FileNotFoundError):
            with extended_gcsfs.open(
                file_path,
                "ab",
                generation="12345",
                finalize_on_close=True,
                kms_key_name=kms_key,
            ) as f:
                f.write(test_data)

    m_call.assert_awaited_once_with(
        "GET", "b/{}/o/{}", bucket, key, json_out=True, generation="12345"
    )
    zonal_write_mocks["init_aaow"].assert_not_awaited()
    assert f.closed


@pytest.mark.skipif(is_real_gcs(), reason="Unit test using mocked Preconditions.")
@pytest.mark.parametrize("mode", ["wb", "ab"])
@pytest.mark.parametrize(
    "zero_source", [0, "0", "#0"], ids=["int_0", "str_0", "frag_0"]
)
@pytest.mark.parametrize(
    "zonal_write_mocks", [layouts.ZONAL_HIERARCHICAL], indirect=True
)
def test_zonal_file_kms_key_name_normalizes_zero_generation(
    extended_gcsfs, zonal_write_mocks, file_path, mode, zero_source
):
    """generation=0, generation='0', and '#0' paths normalize to integer 0 and forward kms_key_name."""
    bucket, key, _ = extended_gcsfs.split_path(file_path)
    kms_key = "projects/p/locations/l/keyRings/r/cryptoKeys/k"
    open_path = f"gs://{file_path}#0" if zero_source == "#0" else file_path
    open_kwargs = {"finalize_on_close": True, "kms_key_name": kms_key}
    if zero_source != "#0":
        open_kwargs["generation"] = zero_source

    with (
        mock.patch.object(zb_hns_utils, "Preconditions", object()),
        mock.patch.object(extended_gcsfs, "version_aware", zero_source == "#0"),
        mock.patch.object(
            extended_gcsfs, "_call", new_callable=mock.AsyncMock
        ) as m_call,
    ):
        with extended_gcsfs.open(open_path, mode, **open_kwargs) as f:
            f.write(test_data)

    m_call.assert_not_awaited()
    zonal_write_mocks["_gcsfs_info"].assert_not_awaited()
    zonal_write_mocks["init_aaow"].assert_awaited_once_with(
        extended_gcsfs.grpc_client,
        bucket,
        key,
        0,
        _DEFAULT_FLUSH_INTERVAL_BYTES,
        if_generation_match=None,
        storage_class=None,
        kms_key_name=kms_key,
        content_type="application/octet-stream",
    )
    assert type(zonal_write_mocks["init_aaow"].await_args.args[3]) is int


def test_zonal_file_flush(extended_gcsfs, zonal_write_mocks, file_path):
    """Test that flush calls the underlying writer's flush method."""
    with extended_gcsfs.open(file_path, "wb") as f:
        f.flush()

    if zonal_write_mocks:
        zonal_write_mocks["aaow"].flush.assert_awaited()


@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_file_lazy_init_creates_empty_file_on_close(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """Test that opening a file does not immediately create it on the server (lazy init),
    but empty file is created when the file is closed."""
    f = extended_gcsfs.open(file_path, "wb")
    assert f.aaow is None  # AAOW should not be initialized since no data is written

    if zonal_write_mocks:
        zonal_write_mocks["init_aaow"].assert_not_called()
    else:
        assert not extended_gcsfs.exists(file_path)
    f.close()

    if zonal_write_mocks:
        zonal_write_mocks["init_aaow"].assert_awaited_once()
        assert (
            zonal_write_mocks["init_aaow"].await_args.kwargs["storage_class"]
            == zonal_write_mocks["storage_class"]
        )
    else:
        assert extended_gcsfs.exists(file_path)


@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_file_commit(extended_gcsfs, zonal_write_mocks, file_path):
    """Test that commit finalizes the write, sets finalized to True and does not finalize on close."""
    with extended_gcsfs.open(file_path, "wb", finalize_on_close=True) as f:
        f.write(test_data)
        f.commit()
    if zonal_write_mocks:
        zonal_write_mocks["aaow"].finalize.assert_awaited_once()
        assert f.finalize_on_close is False
        assert f.finalized is True
        # commit already closes the writer, so close should
        # not be called again
        zonal_write_mocks["aaow"].close.assert_not_awaited()
    else:
        assert extended_gcsfs.cat(file_path) == test_data


def test_zonal_file_finalize_on_close_true(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """Test that finalize_on_close is correctly passed as True."""
    with extended_gcsfs.open(file_path, "wb", finalize_on_close=True) as f:
        assert f.finalize_on_close is True
    if zonal_write_mocks:
        zonal_write_mocks["aaow"].close.assert_awaited_with(finalize_on_close=True)


def test_zonal_file_finalize_on_close_default_false(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """Test default finalize_on_close (False for Zonal, True for RCU)."""
    expected = (
        False
        if zonal_write_mocks
        else extended_gcsfs._sync_lookup_bucket_layout(TEST_ZONAL_BUCKET).is_rcu
    )
    with extended_gcsfs.open(file_path, "wb") as f:
        assert f.finalize_on_close is expected
    if zonal_write_mocks:
        zonal_write_mocks["aaow"].close.assert_awaited_with(finalize_on_close=False)


@pytest.mark.parametrize(
    "zonal_write_mocks",
    [layouts.STANDARD_RCU, layouts.HIERARCHICAL_RCU],
    indirect=True,
)
def test_zonal_file_finalize_on_close_rcu_default_and_overrides(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """With rcu_rapid_write, finalize_on_close on RCU buckets defaults to True, but explicit False overrides it."""
    if not zonal_write_mocks:
        pytest.skip("Unit test for finalize_on_close resolution with mocks.")

    aaow = zonal_write_mocks["aaow"]

    # 1. Default via open() is True
    with extended_gcsfs.open(file_path, "wb") as f:
        assert f.finalize_on_close is True
    aaow.close.assert_awaited_once_with(finalize_on_close=True)

    # 2. Direct ZonalFile instantiation also defaults to True on RCU
    aaow.close.reset_mock()
    with ZonalFile(extended_gcsfs, file_path, mode="wb") as f_direct:
        assert f_direct.finalize_on_close is True
    aaow.close.assert_awaited_once_with(finalize_on_close=True)

    # 3. Per-call finalize_on_close=False overrides RCU default
    aaow.close.reset_mock()
    with extended_gcsfs.open(file_path, "wb", finalize_on_close=False) as f_false:
        assert f_false.finalize_on_close is False
    aaow.close.assert_awaited_once_with(finalize_on_close=False)

    # 4. Filesystem-level finalize_on_close=False overrides RCU default
    orig = getattr(extended_gcsfs, "finalize_on_close", None)
    try:
        extended_gcsfs.finalize_on_close = False
        aaow.close.reset_mock()
        with extended_gcsfs.open(file_path, "wb") as f_fs_false:
            assert f_fs_false.finalize_on_close is False
        aaow.close.assert_awaited_once_with(finalize_on_close=False)
    finally:
        extended_gcsfs.finalize_on_close = orig


@pytest.mark.parametrize("call_value", [None, True, False])
@pytest.mark.parametrize("fs_value", [None, True, False])
@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_file_finalize_on_close_precedence(
    extended_gcsfs, zonal_write_mocks, file_path, fs_value, call_value
):
    """A per-call finalize_on_close wins over the filesystem value, which wins over the bucket default."""
    if not zonal_write_mocks:
        pytest.skip("Unit test for finalize_on_close resolution with mocks.")
    if call_value is not None:
        expected = call_value
    elif fs_value is not None:
        expected = fs_value
    else:
        # Only RCU layouts finalize by default; they are also the only ones
        # for which zonal_write_mocks expects storage_class "RAPID".
        expected = zonal_write_mocks["storage_class"] == "RAPID"

    orig = getattr(extended_gcsfs, "finalize_on_close", None)
    try:
        extended_gcsfs.finalize_on_close = fs_value
        with extended_gcsfs.open(file_path, "wb", finalize_on_close=call_value) as f:
            assert f.finalize_on_close is expected
    finally:
        extended_gcsfs.finalize_on_close = orig
    zonal_write_mocks["aaow"].close.assert_awaited_once_with(finalize_on_close=expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("bucket_layout", RAPID_WRITE_LAYOUTS)
async def test_simple_upload_finalize_on_close_defaults_by_bucket_layout(bucket_layout):
    """simple_upload defaults finalize_on_close to True on RCU and False on Zonal, with override support."""
    from gcsfs.extended_gcsfs import simple_upload

    fs = ExtendedGcsFileSystem(
        token="anon", skip_instance_cache=True, rcu_rapid_write=True
    )
    fs._grpc_client = mock.MagicMock()
    writer = mock.MagicMock()
    writer.append = mock.AsyncMock()
    expected_rcu = bucket_layout.caching_tier == CachingTier.RAPID_CACHE_ULTRA

    with (
        mock.patch.object(
            fs,
            "_lookup_bucket_layout",
            new_callable=mock.AsyncMock,
            return_value=bucket_layout,
        ),
        mock.patch.object(fs, "_get_grpc_client", new_callable=mock.AsyncMock),
        mock.patch(
            "gcsfs.extended_gcsfs.zb_hns_utils.init_aaow",
            new_callable=mock.AsyncMock,
            return_value=writer,
        ),
        mock.patch(
            "gcsfs.extended_gcsfs.zb_hns_utils.close_aaow",
            new_callable=mock.AsyncMock,
        ) as mock_close_aaow,
    ):
        await simple_upload(fs, TEST_ZONAL_BUCKET, "k", b"data")
        mock_close_aaow.assert_awaited_once_with(writer, finalize_on_close=expected_rcu)

        mock_close_aaow.reset_mock()
        await simple_upload(
            fs, TEST_ZONAL_BUCKET, "k", b"data", finalize_on_close=not expected_rcu
        )
        mock_close_aaow.assert_awaited_once_with(
            writer, finalize_on_close=not expected_rcu
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("finalize_on_close", [None, True])
@pytest.mark.parametrize("bucket_layout", RAPID_WRITE_LAYOUTS)
async def test_simple_upload_failure_closes_without_finalizing(
    bucket_layout, finalize_on_close
):
    """A failed simple_upload closes the writer without finalizing the partial object."""
    from gcsfs.extended_gcsfs import simple_upload

    fs = ExtendedGcsFileSystem(
        token="anon", skip_instance_cache=True, rcu_rapid_write=True
    )
    fs._grpc_client = mock.MagicMock()
    writer = mock.MagicMock()
    writer.append = mock.AsyncMock(side_effect=ConnectionError("append failed"))

    with (
        mock.patch.object(
            fs,
            "_lookup_bucket_layout",
            new_callable=mock.AsyncMock,
            return_value=bucket_layout,
        ),
        mock.patch.object(fs, "_get_grpc_client", new_callable=mock.AsyncMock),
        mock.patch(
            "gcsfs.extended_gcsfs.zb_hns_utils.init_aaow",
            new_callable=mock.AsyncMock,
            return_value=writer,
        ),
        mock.patch(
            "gcsfs.extended_gcsfs.zb_hns_utils.close_aaow",
            new_callable=mock.AsyncMock,
        ) as mock_close_aaow,
    ):
        with pytest.raises(ConnectionError, match="append failed"):
            await simple_upload(
                fs,
                TEST_ZONAL_BUCKET,
                "k",
                b"data",
                finalize_on_close=finalize_on_close,
            )

    mock_close_aaow.assert_awaited_once_with(writer, finalize_on_close=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("helper", ["_put_file", "_pipe_file", "simple_upload"])
@pytest.mark.parametrize("bucket_layout", RAPID_WRITE_LAYOUTS)
async def test_write_helpers_propagate_finalize_failure(
    bucket_layout, helper, tmp_path
):
    """With the real close_aaow, a failed finalize propagates and the writer is closed once.

    _put_file and _pipe_file still update the dircache; simple_upload leaves it
    to its callers.
    """
    from gcsfs.extended_gcsfs import simple_upload

    fs = ExtendedGcsFileSystem(
        token="anon", skip_instance_cache=True, rcu_rapid_write=True
    )
    fs._grpc_client = mock.MagicMock()
    path = f"{TEST_ZONAL_BUCKET}/k"
    writer = mock.MagicMock(bucket_name=TEST_ZONAL_BUCKET, object_name="k")
    writer.append = mock.AsyncMock()
    writer.close = mock.AsyncMock(side_effect=NotFound("finalize failed"))
    lpath = tmp_path / "data"
    lpath.write_bytes(b"data")

    with (
        mock.patch.object(
            fs,
            "_lookup_bucket_layout",
            new_callable=mock.AsyncMock,
            return_value=bucket_layout,
        ),
        mock.patch.object(fs, "_get_grpc_client", new_callable=mock.AsyncMock),
        mock.patch(
            "gcsfs.extended_gcsfs.zb_hns_utils.init_aaow",
            new_callable=mock.AsyncMock,
            return_value=writer,
        ),
        mock.patch.object(
            fs, "_write_file_cache_update", new_callable=mock.AsyncMock
        ) as mock_update,
    ):
        with pytest.raises(NotFound, match="finalize failed"):
            if helper == "_put_file":
                await fs._put_file(str(lpath), path, finalize_on_close=True)
            elif helper == "_pipe_file":
                await fs._pipe_file(path, b"data", finalize_on_close=True)
            else:
                await simple_upload(
                    fs, TEST_ZONAL_BUCKET, "k", b"data", finalize_on_close=True
                )

    writer.close.assert_awaited_once_with(finalize_on_close=True)
    if helper != "simple_upload":
        mock_update.assert_awaited_once_with(path)


def test_zonal_file_flush_after_finalize_logs_warning(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """Test that flushing after finalizing logs a warning."""
    with mock.patch("gcsfs.zonal_file.logger") as mock_logger:
        with extended_gcsfs.open(file_path, "wb") as f:
            f.commit()
        # The file is closed automatically on exiting the 'with' block, which
        # triggers a final flush. This should log a warning.
        mock_logger.warning.assert_called_once_with(
            "File is already finalized. Ignoring flush call."
        )


def test_zonal_file_double_finalize_warning(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """Test that finalizing a file twice raises a ValueError."""
    with extended_gcsfs.open(file_path, "wb") as f:
        f.commit()
        with mock.patch("gcsfs.zonal_file.logger") as mock_logger:
            f.commit()
        mock_logger.warning.assert_called_once_with(
            "This file has already been finalized. Ignoring commit call."
        )


def test_zonal_file_commit_not_writable_warning(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """Test that calling commit on a non-writable file logs a warning."""
    with extended_gcsfs.open(file_path, "wb") as f:
        # Simulate file not being writable
        f.mode = "rb"
        with mock.patch("gcsfs.zonal_file.logger") as mock_logger:
            f.commit()
        mock_logger.warning.assert_called_once_with(
            "File not in write mode. Ignoring commit call."
        )


def test_zonal_file_discard(extended_gcsfs, zonal_write_mocks, file_path):
    """Test that discard on a ZonalFile logs a warning."""
    with mock.patch("gcsfs.zonal_file.logger") as mock_logger:
        with extended_gcsfs.open(file_path, "wb") as f:
            f.discard()
        mock_logger.warning.assert_called_once()
        assert (
            "Discard is not applicable for Zonal and RCU buckets"
            in mock_logger.warning.call_args[0][0]
        )


def test_zonal_file_not_implemented_methods(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """Test that some GCSFile methods are not implemented for ZonalFile."""
    method_name = "_upload_chunk"
    with extended_gcsfs.open(file_path, "wb") as f:
        method_to_call = getattr(f, method_name)
        with pytest.raises(NotImplementedError):
            method_to_call()


def test_zonal_file_overwrite(extended_gcsfs, zonal_write_mocks, file_path):
    """Tests simple writes to a ZonalFile and verifies the content is overwritten"""
    with extended_gcsfs.open(file_path, "wb", finalize_on_close=True) as f:
        f.write(test_data)
    with extended_gcsfs.open(
        file_path, "wb", content_type="text/plain", finalize_on_close=True
    ) as f:
        f.write(b"Sample text data.")

    if zonal_write_mocks:
        # Each open finalizes its own writer on close.
        assert (
            zonal_write_mocks["aaow"].close.await_args_list
            == [mock.call(finalize_on_close=True)] * 2
        )
    else:
        assert extended_gcsfs.cat(file_path) == b"Sample text data."


def test_zonal_file_large_upload(extended_gcsfs, zonal_write_mocks, file_path):
    """Tests writing a large chunk of data to a ZonalFile."""
    large_data = b"a" * (5 * 1024 * 1024)  # 5MB

    with extended_gcsfs.open(file_path, "wb", finalize_on_close=True) as f:
        f.write(large_data)

    if not zonal_write_mocks:
        assert extended_gcsfs.cat(file_path) == large_data


def test_zonal_file_append_multiple(extended_gcsfs, zonal_write_mocks, file_path):
    """Tests that append mode correctly adds data to an existing ZonalFile with multiple writes."""
    data1 = b"initial data. "
    data2 = b"appended data."
    data3 = b"more appended data."

    with extended_gcsfs.open(file_path, "wb", finalize_on_close=False) as f:
        f.write(data1)

    with extended_gcsfs.open(file_path, "ab", finalize_on_close=True) as f:
        f.write(data2)
        f.write(data3)

    if not zonal_write_mocks:
        assert extended_gcsfs.cat(file_path) == data1 + data2 + data3


def test_zonal_file_append_to_empty(extended_gcsfs, zonal_write_mocks, file_path):
    """Tests appending to an explicitly created empty file."""
    try:
        extended_gcsfs.rm(file_path)
    except FileNotFoundError:
        pass

    if not zonal_write_mocks:
        with extended_gcsfs.open(file_path, "wb", finalize_on_close=False) as f:
            f.write(b"")

    with extended_gcsfs.open(file_path, "ab", finalize_on_close=True) as f:
        f.write(test_data)

    if not zonal_write_mocks:
        assert extended_gcsfs.cat(file_path) == test_data


@pytest.mark.skipif(
    not is_real_gcs(),
    reason="This test class is for real GCS only.",
)
class TestZonalFileRealGCS:
    """
    Contains tests for ZonalFile write operations that run only against a
    real GCS backend. These tests validate end-to-end write behavior.
    `finalize_on_close` is set to `True` in these tests because the current
    implementation does not return the correct size for unfinalized objects,
    which would cause assertion failures in `cat()` when it checks the object's
    size using HTTP call. Live RCU runs opt into ``rcu_rapid_write=True`` so
    these tests continue exercising AAOW/ZonalFile writes.
    """

    @pytest.fixture(autouse=True)
    def _enable_rcu_rapid_write(self, extended_gcsfs):
        if extended_gcsfs._sync_lookup_bucket_layout(TEST_ZONAL_BUCKET).is_rcu:
            with mock.patch.object(extended_gcsfs, "rcu_rapid_write", True):
                yield
        else:
            yield

    def test_put_file_to_zonal_bucket(self, extended_gcsfs, file_path):
        """Test putting a large file to a Zonal bucket."""
        remote_path = file_path
        data = os.urandom(1 * 1024 * 1024)  # 1MB random data

        with tmpfile() as local_f:
            with open(local_f, "wb") as f:
                f.write(data)
            extended_gcsfs.put(local_f, remote_path, finalize_on_close=True)

        assert extended_gcsfs.exists(remote_path)
        assert extended_gcsfs.cat(remote_path) == data
        assert extended_gcsfs.du(remote_path) == len(data)

    def test_put_overwrite_in_zonal_bucket(self, extended_gcsfs, file_path):
        """Test that put overwrites an existing file in a Zonal bucket."""
        remote_path = file_path
        initial_data = b"initial data for put overwrite"
        overwrite_data = b"overwritten data for put"

        with tmpfile() as local_f:
            with open(local_f, "wb") as f:
                f.write(initial_data)
            extended_gcsfs.put(local_f, remote_path, finalize_on_close=True)

        assert extended_gcsfs.cat(remote_path) == initial_data

        with tmpfile() as local_f_overwrite:
            with open(local_f_overwrite, "wb") as f:
                f.write(overwrite_data)
            extended_gcsfs.put(local_f_overwrite, remote_path, finalize_on_close=True)

        assert extended_gcsfs.cat(remote_path) == overwrite_data

    def test_put_directory_to_zonal_bucket(self, extended_gcsfs, file_path):
        """Test putting a directory recursively to a Zonal bucket."""
        remote_dir = file_path + "_dir"
        data1 = b"file one content"
        data2 = b"file two content"

        with tempdir() as local_dir:
            # Create a local directory structure
            os.makedirs(os.path.join(local_dir, "subdir"))
            with open(os.path.join(local_dir, "subdir", "file1.txt"), "wb") as f:
                f.write(data1)
            with open(os.path.join(local_dir, "subdir", "file2.txt"), "wb") as f:
                f.write(data2)

            # Upload the directory
            extended_gcsfs.put(
                os.path.join(local_dir, "subdir"),
                remote_dir,
                recursive=True,
                finalize_on_close=True,
            )

        # Verify the upload
        assert extended_gcsfs.isdir(remote_dir)
        remote_files = extended_gcsfs.ls(remote_dir)
        assert len(remote_files) == 2
        assert f"{remote_dir}/file1.txt" in remote_files
        assert f"{remote_dir}/file2.txt" in remote_files

        assert extended_gcsfs.cat(f"{remote_dir}/file1.txt") == data1
        assert extended_gcsfs.cat(f"{remote_dir}/file2.txt") == data2

    def test_put_list_to_zonal_bucket(self, extended_gcsfs):
        """Test batch uploading a list of files."""
        # Setup: Create two local files
        with tmpfile() as l1, tmpfile() as l2:
            data1, data2 = b"batch1", b"batch2"
            with open(l1, "wb") as f:
                f.write(data1)
            with open(l2, "wb") as f:
                f.write(data2)

            r1 = f"{TEST_ZONAL_BUCKET}/batch_1"
            r2 = f"{TEST_ZONAL_BUCKET}/batch_2"

            # Action: Pass lists to put
            extended_gcsfs.put([l1, l2], [r1, r2], finalize_on_close=True)

            # Verify
            assert extended_gcsfs.cat(r1) == data1
            assert extended_gcsfs.cat(r2) == data2

    def test_put_file_into_zonal_directory_syntax(self, extended_gcsfs, file_path):
        """Test putting a file into a remote directory (implicit filename)."""
        data = b"implicit filename test"
        remote_dir = file_path + "/"  # The trailing slash indicates a directory

        with tmpfile() as local_path:
            with open(local_path, "wb") as f:
                f.write(data)

            # Action: Put 'local_path' into 'remote_dir/'
            # Should result in 'remote_dir/basename(local_path)'
            extended_gcsfs.put(local_path, remote_dir, finalize_on_close=True)

            expected_remote_path = f"{remote_dir}{os.path.basename(local_path)}"
            assert extended_gcsfs.cat(expected_remote_path) == data

    def test_pipe_data_to_zonal_bucket(self, extended_gcsfs, file_path):
        """Test piping a small amount of data to a Zonal bucket."""
        remote_path = file_path
        data = b"some small piped data"

        extended_gcsfs.pipe(remote_path, data, finalize_on_close=True)

        assert extended_gcsfs.exists(remote_path)
        assert extended_gcsfs.cat(remote_path) == data

    def test_pipe_overwrite_in_zonal_bucket(self, extended_gcsfs, file_path):
        """Test that pipe overwrites an existing file in a Zonal bucket."""
        remote_path = file_path
        initial_data = b"initial data for pipe overwrite"
        overwrite_data = b"overwritten piped data for pipe"

        extended_gcsfs.pipe(remote_path, initial_data, finalize_on_close=True)
        assert extended_gcsfs.cat(remote_path) == initial_data

        extended_gcsfs.pipe(remote_path, overwrite_data, finalize_on_close=True)
        assert extended_gcsfs.cat(remote_path) == overwrite_data


def test_zonal_file_fetch_range_without_prefetch_engine(mock_gcsfs):
    """Tests _fetch_range routing to the gcsfs underlying methods when no prefetch engine exists."""

    # We need a custom fake sync function to actually execute the inner `_do_fetch`
    # coroutine so we can assert the routing logic inside of it.
    def fake_sync(loop, func, *args, **kwargs):
        import asyncio
        import inspect

        res = func(*args, **kwargs)
        if inspect.iscoroutine(res):
            return asyncio.run(res)
        return res

    with mock.patch("gcsfs.zonal_file.asyn.sync", side_effect=fake_sync):
        zf = ZonalFile(gcsfs=mock_gcsfs, path="gs://test-bucket/test-key", mode="rb")

        # Explicitly initialize these as AsyncMocks so they can be awaited safely
        mock_gcsfs._fetch_range_split = mock.AsyncMock(return_value=[b"split_data"])
        mock_gcsfs._cat_file = mock.AsyncMock(return_value=b"cat_data")

        result = zf._fetch_range(start=10, chunk_lengths=[5])

        assert result == [b"split_data"]
        mock_gcsfs._fetch_range_split.assert_awaited_once_with(
            zf.path,
            concurrency=4,
            start=10,
            chunk_lengths=[5],
            size=zf.size,
            mrd=zf.mrd_pool,
            cache_type=mock.ANY,
            cache_source=mock.ANY,
        )

        result = zf._fetch_range(start=10, end=20)

        assert result == b"cat_data"
        mock_gcsfs._cat_file.assert_awaited_once_with(
            zf.path,
            start=10,
            end=20,
            concurrency=zf.pool_size,
            mrd=zf.mrd_pool,
            cache_type=mock.ANY,
            cache_source=mock.ANY,
        )

        # Test catch of "not satisfiable"
        mock_gcsfs._cat_file.side_effect = RuntimeError("not satisfiable")
        result = zf._fetch_range(start=10, end=20)
        assert result == b""

        zf.close()


@mock.patch("gcsfs.zonal_file.asyn.sync")
@pytest.mark.asyncio
async def test_zonal_file_async_fetch_range(mock_sync, mock_gcsfs):
    """Tests the native coroutine called by the BackgroundPrefetcher."""
    zf = ZonalFile(gcsfs=mock_gcsfs, path="gs://test-bucket/test-key", mode="rb")
    mock_gcsfs._concurrent_mrd_fetch = mock.AsyncMock(return_value=b"async data")
    result = await zf._async_fetch_range(start_offset=0, total_size=100, split_factor=2)
    assert result == b"async data"
    mock_gcsfs._concurrent_mrd_fetch.assert_awaited_once_with(0, 100, 2, zf.mrd_pool)
    zf.close()


def test_zonal_file_prefetcher_producer_fetcher_integration(mock_gcsfs):
    mock_gcsfs.loop = fsspec.asyn.get_loop()
    mock_pool = mock.Mock(persisted_size=1000, details=None)
    mock_gcsfs._mrd_pool_cache.get = mock.AsyncMock(return_value=mock_pool)
    zf = ZonalFile(gcsfs=mock_gcsfs, path="gs://test-bucket/test-key", mode="rb")
    prefetcher = getattr(zf.cache, "_prefetcher", None)
    assert prefetcher is not None
    assert prefetcher.producer.fetcher == zf._async_fetch_range
    zf.close()


@mock.patch("gcsfs.zonal_file.asyn.sync")
def test_zonal_file_pool_size_initialization(mock_sync, mock_gcsfs):
    """Tests that pool_size is correctly set based on kwargs and env vars."""
    zf1 = ZonalFile(
        gcsfs=mock_gcsfs, path="gs://test-bucket/test-key", mode="rb", pool_size=10
    )
    assert zf1.pool_size == 10
    zf1.close()

    zf2 = ZonalFile(
        gcsfs=mock_gcsfs,
        path="gs://test-bucket/test-key",
        mode="rb",
        concurrency=4,
    )
    assert zf2.pool_size == 4
    zf2.close()


@pytest.mark.parametrize(
    "env_setting,extra_kwargs",
    [("false", {}), (None, {"use_experimental_adaptive_prefetching": False})],
)
def test_zonal_file_opt_out_checks_out_readahead_pool(
    mock_gcsfs, monkeypatch, env_setting, extra_kwargs
):
    if env_setting is None:
        monkeypatch.delenv("USE_EXPERIMENTAL_ADAPTIVE_PREFETCHING", raising=False)
    else:
        monkeypatch.setenv("USE_EXPERIMENTAL_ADAPTIVE_PREFETCHING", env_setting)
    mock_gcsfs.loop = fsspec.asyn.get_loop()
    zf = ZonalFile(
        gcsfs=mock_gcsfs,
        path="gs://test-bucket/test-key",
        mode="rb",
        **extra_kwargs,
    )
    try:
        assert zf.cache_type == "readahead"
        pool_kwargs = mock_gcsfs._mrd_pool_cache.get.await_args.kwargs
        assert pool_kwargs["cache_type"] == "readahead"
        assert pool_kwargs["cache_source"] == "default"
    finally:
        zf.close()


@mock.patch("gcsfs.zonal_file.asyn.sync")
def test_zonal_file_cache_type_default_resolution(mock_sync, mock_gcsfs, monkeypatch):
    """Tests dynamic cache_type resolution for ZonalFile."""
    # 1. Default -> cache_type="adaptive", cache_source="default"
    zf_default = ZonalFile(
        gcsfs=mock_gcsfs, path="gs://test-bucket/test-key", mode="rb"
    )
    assert zf_default.cache_type == "adaptive"
    assert zf_default.cache_source == "default"
    zf_default.close()

    # 1b. Opt-out via kwarg -> cache_type="readahead", cache_source="default"
    zf_no_prefetch = ZonalFile(
        gcsfs=mock_gcsfs,
        path="gs://test-bucket/test-key",
        mode="rb",
        use_experimental_adaptive_prefetching=False,
    )
    assert zf_no_prefetch.cache_type == "readahead"
    assert zf_no_prefetch.cache_source == "default"
    zf_no_prefetch.close()

    # 1c. Opt-out via env var -> cache_type="readahead", cache_source="default"
    monkeypatch.setenv("USE_EXPERIMENTAL_ADAPTIVE_PREFETCHING", "false")
    zf_env_no_prefetch = ZonalFile(
        gcsfs=mock_gcsfs,
        path="gs://test-bucket/test-key",
        mode="rb",
    )
    assert zf_env_no_prefetch.cache_type == "readahead"
    assert zf_env_no_prefetch.cache_source == "default"
    zf_env_no_prefetch.close()
    monkeypatch.delenv("USE_EXPERIMENTAL_ADAPTIVE_PREFETCHING")

    # 2. Explicit cache_type="readahead" -> cache_type="readahead"
    zf_readahead = ZonalFile(
        gcsfs=mock_gcsfs,
        path="gs://test-bucket/test-key",
        mode="rb",
        cache_type="readahead",
    )
    assert zf_readahead.cache_type == "readahead"
    assert zf_readahead.cache_source == "explicit"
    zf_readahead.close()

    # 3. Explicit cache_type="readahead_chunked" -> cache_type="readahead_chunked"
    zf_chunked = ZonalFile(
        gcsfs=mock_gcsfs,
        path="gs://test-bucket/test-key",
        mode="rb",
        cache_type="readahead_chunked",
    )
    assert zf_chunked.cache_type == "readahead_chunked"
    zf_chunked.close()

    # 4. Explicit cache_type="none" -> cache_type="none"
    zf_explicit_none = ZonalFile(
        gcsfs=mock_gcsfs,
        path="gs://test-bucket/test-key",
        mode="rb",
        cache_type="none",
    )
    assert zf_explicit_none.cache_type == "none"
    zf_explicit_none.close()

    # 5. Explicit cache_type="bytes" -> cache_type="bytes"
    zf_bytes = ZonalFile(
        gcsfs=mock_gcsfs,
        path="gs://test-bucket/test-key",
        mode="rb",
        cache_type="bytes",
    )
    assert zf_bytes.cache_type == "bytes"
    zf_bytes.close()

    # 6. Explicit cache_type="all" -> cache_type="all"
    mock_pool = mock.Mock()
    mock_pool.persisted_size = 1000
    mock_pool.details = None
    mock_sync.return_value = mock_pool
    mock_gcsfs._cat_file = mock.AsyncMock(return_value=b"hello world")
    zf_all = ZonalFile(
        gcsfs=mock_gcsfs,
        path="gs://test-bucket/test-key",
        mode="rb",
        cache_type="all",
    )
    assert zf_all.cache_type == "all"
    zf_all.close()


@mock.patch("gcsfs.zonal_file.asyn.sync")
def test_zonal_file_fetch_range_mutually_exclusive(mock_sync, mock_gcsfs):
    """Tests that providing both end and chunk_lengths raises a ValueError."""
    zf = ZonalFile(gcsfs=mock_gcsfs, path="gs://test-bucket/test-key", mode="rb")
    with pytest.raises(
        ValueError, match="mutually exclusive and cannot be used together"
    ):
        zf._fetch_range(start=0, end=10, chunk_lengths=[10])
    zf.close()


@mock.patch("gcsfs.zonal_file.sync_teardown")
@mock.patch("gcsfs.zonal_file.asyn.sync")
def test_zonal_file_close_cleans_up_new_pools(mock_sync, mock_teardown, mock_gcsfs):
    """Tests that close() properly tears down the MRD pool."""
    zf = ZonalFile(gcsfs=mock_gcsfs, path="gs://test-bucket/test-key", mode="rb")
    mock_pool = mock.Mock()
    zf.mrd_pool = mock_pool
    zf.close()

    mock_teardown.assert_called_once_with(
        mock_gcsfs.loop,
        mock_pool.close,
        timeout=DEFAULT_TEARDOWN_TIMEOUT_SECONDS,
        description="closing mrd_pool for gs://test-bucket/test-key",
    )


def test_sync_teardown_skips_during_interpreter_finalization():
    """Mirrors the prefetcher's sys.is_finalizing() guard: never touch the
    IO loop once the interpreter itself is tearing down.
    """
    loop = fsspec.asyn.get_loop()
    calls = []

    async def coro():
        calls.append(1)

    with mock.patch.object(sys, "is_finalizing", return_value=True):
        zb_hns_utils.sync_teardown(loop, coro, description="test op")

    assert calls == []


def test_sync_teardown_raises_when_loop_not_running():
    loop = fsspec.asyn.get_loop()

    calls = []

    async def coro():
        calls.append(1)

    with mock.patch.object(loop, "is_running", return_value=False):
        with pytest.raises(RuntimeError, match="usable IO loop"):
            zb_hns_utils.sync_teardown(loop, coro, description="test op")

    assert calls == []


def test_sync_teardown_raises_when_loop_missing():
    calls = []

    async def coro():
        calls.append(1)

    with pytest.raises(RuntimeError, match="usable IO loop"):
        zb_hns_utils.sync_teardown(None, coro, description="test op")

    assert calls == []


def test_sync_teardown_runs_coroutine_on_healthy_loop():
    loop = fsspec.asyn.get_loop()

    calls = []

    async def coro():
        calls.append(1)

    zb_hns_utils.sync_teardown(loop, coro, description="test op")

    assert calls == [1]


def test_sync_teardown_passes_args_and_kwargs_through():
    loop = fsspec.asyn.get_loop()

    seen = {}

    async def coro(aaow, finalize_on_close=False):
        seen["aaow"] = aaow
        seen["finalize_on_close"] = finalize_on_close

    sentinel = object()
    zb_hns_utils.sync_teardown(
        loop, coro, sentinel, finalize_on_close=True, description="close_aaow"
    )

    assert seen == {"aaow": sentinel, "finalize_on_close": True}


def test_sync_teardown_on_loop_thread_schedules_task_instead_of_raising():
    """asyn.sync() raises NotImplementedError when called from the loop
    it's supposed to wait on -- this is the same class of bug the
    prefetcher fix addresses. Verify sync_teardown avoids it by scheduling
    a task instead of blocking.
    """
    loop = fsspec.asyn.get_loop()

    calls = []

    async def coro():
        calls.append(1)

    async def run_from_loop():
        zb_hns_utils.sync_teardown(loop, coro, description="test op")
        await asyncio.sleep(0.05)  # let the scheduled task complete

    fsspec.asyn.sync(loop, run_from_loop)

    assert calls == [1]


def test_sync_teardown_raises_on_timeout():
    """A hung teardown must not block the caller forever.
    Write finalization surfaces the timeout as an error the caller can see.
    """
    loop = fsspec.asyn.get_loop()

    async def coro():
        await asyncio.sleep(2.0)

    with pytest.raises(FSTimeoutError, match="slow op"):
        zb_hns_utils.sync_teardown(loop, coro, timeout=0.05, description="slow op")


def test_sync_teardown_reentrant_task_logs_exception(caplog):
    """Verify that when a reentrant teardown task on the IO loop thread
    raises an exception, it is logged with logger.error and not left unretrieved.
    """
    loop = fsspec.asyn.get_loop()

    async def boom():
        raise RuntimeError("reentrant teardown exploded")

    async def run_from_loop():
        zb_hns_utils.sync_teardown(loop, boom, description="failing op")
        await asyncio.sleep(0.05)

    with caplog.at_level(logging.ERROR, logger="gcsfs"):
        fsspec.asyn.sync(loop, run_from_loop)

    assert any(
        "failing op" in r.message and "reentrant teardown exploded" in r.message
        for r in caplog.records
    )


def test_sync_teardown_reraises_exception():
    """sync_teardown re-raises exceptions from the teardown coroutine."""
    loop = fsspec.asyn.get_loop()

    async def failing_op():
        raise ValueError("simulated failure")

    with pytest.raises(ValueError, match="simulated failure"):
        zb_hns_utils.sync_teardown(
            loop,
            failing_op,
            timeout=5.0,
            description="failing teardown",
        )


def test_sync_teardown_fire_and_forget_when_timeout_non_positive():
    """When timeout <= 0, scheduling is fire-and-forget and returns immediately."""
    loop = fsspec.asyn.get_loop()
    executed = threading.Event()

    async def bg_op():
        await asyncio.sleep(0.01)
        executed.set()

    zb_hns_utils.sync_teardown(
        loop,
        bg_op,
        timeout=0,
        description="fire-and-forget teardown",
    )
    assert executed.wait(timeout=5.0)


def test_sync_teardown_accepts_coroutine_object():
    """sync_teardown works with an already instantiated coroutine object."""
    loop = fsspec.asyn.get_loop()
    result = []

    async def coro_func():
        result.append("done")

    coro = coro_func()
    zb_hns_utils.sync_teardown(
        loop,
        coro,
        timeout=5.0,
        description="coro object teardown",
    )
    assert result == ["done"]


def test_zonal_file_failed_init_closes_mrd_pool(mock_gcsfs):
    """If GCSFile.__init__ fails after the MRD pool is checked out, the pool and prefetcher are closed."""
    mock_gcsfs.loop = fsspec.asyn.get_loop()
    pool = mock_gcsfs._mrd_pool_cache.get.return_value
    pool.close = mock.AsyncMock()
    zf = ZonalFile.__new__(ZonalFile)
    real_close = BackgroundPrefetcher.close

    with mock.patch.object(
        BackgroundPrefetcher, "close", autospec=True, side_effect=real_close
    ) as prefetcher_close:
        # An invalid fixed_key_metadata fails in GCSFile.__init__ after the cache is built.
        with pytest.raises(TypeError):
            zf.__init__(
                gcsfs=mock_gcsfs,
                path="gs://test-bucket/test-key",
                mode="rb",
                cache_type="adaptive",
                fixed_key_metadata=123,
            )

    mock_gcsfs._mrd_pool_cache.get.assert_awaited_once()
    pool.close.assert_awaited_once()
    prefetcher_close.assert_called_once()
    assert zf.mrd_pool is None
    assert zf.closed is True
    assert zf.cache is None


def test_zonal_file_failed_init_preserves_exception_when_pool_close_fails(
    mock_gcsfs, caplog
):
    """If MRD pool teardown fails during failed __init__, log a warning and propagate the init error."""
    mock_gcsfs.loop = fsspec.asyn.get_loop()
    pool = mock_gcsfs._mrd_pool_cache.get.return_value
    pool.close = mock.AsyncMock(side_effect=RuntimeError("pool close boom"))
    zf = ZonalFile.__new__(ZonalFile)

    with caplog.at_level(logging.WARNING, logger="gcsfs.zonal_file"):
        with pytest.raises(TypeError):
            zf.__init__(
                gcsfs=mock_gcsfs,
                path="gs://test-bucket/test-key",
                mode="rb",
                fixed_key_metadata=123,
            )

    pool.close.assert_awaited_once()
    assert zf.mrd_pool is None
    assert zf.closed is True
    assert any(
        r.levelno == logging.WARNING and "pool close boom" in r.message
        for r in caplog.records
    )


def test_zonal_file_interrupt_after_pool_checkout_closes_mrd_pool(mock_gcsfs):
    """A KeyboardInterrupt right after the MRD pool is checked out still releases the pool."""
    mock_gcsfs.loop = fsspec.asyn.get_loop()
    pool = mock_gcsfs._mrd_pool_cache.get.return_value
    pool.close = mock.AsyncMock()
    # Ctrl-C arriving while the pool's size is read, before GCSFile.__init__ runs.
    type(pool).persisted_size = mock.PropertyMock(side_effect=KeyboardInterrupt)
    zf = ZonalFile.__new__(ZonalFile)

    with pytest.raises(KeyboardInterrupt):
        zf.__init__(
            gcsfs=mock_gcsfs,
            path="gs://test-bucket/test-key",
            mode="rb",
        )

    pool.close.assert_awaited_once()
    assert zf.mrd_pool is None


@pytest.mark.parametrize(
    "checkout_finished", [False, True], ids=["during_checkout", "after_checkout"]
)
def test_zonal_file_interrupt_while_waiting_for_pool_checkout_closes_mrd_pool(
    mock_gcsfs, checkout_finished
):
    """A Ctrl-C while asyn.sync() waits for the pool checkout still releases the pool.

    asyn.sync() does not cancel the coroutine it scheduled, so the checkout can
    finish after the caller has already given up.
    """
    loop = fsspec.asyn.get_loop()
    mock_gcsfs.loop = loop
    pool = mock_gcsfs._mrd_pool_cache.get.return_value
    pool.close = mock.AsyncMock()
    release = asyncio.Event()

    async def slow_get(*args, **kwargs):
        await release.wait()
        return pool

    mock_gcsfs._mrd_pool_cache.get.side_effect = slow_get
    checkouts = []

    def interrupted_sync(loop, func, *args, **kwargs):
        # Like asyn.sync(), schedule the checkout, then get Ctrl-C while waiting.
        checkouts.append(asyncio.run_coroutine_threadsafe(func(*args, **kwargs), loop))
        if checkout_finished:
            loop.call_soon_threadsafe(release.set)
            checkouts[0].result(timeout=5)
        raise KeyboardInterrupt

    zf = ZonalFile.__new__(ZonalFile)
    with mock.patch("gcsfs.zonal_file.asyn.sync", side_effect=interrupted_sync):
        with pytest.raises(KeyboardInterrupt):
            zf.__init__(
                gcsfs=mock_gcsfs,
                path="gs://test-bucket/test-key",
                mode="rb",
            )

    # Let a checkout that is still running finish after the caller gave up.
    loop.call_soon_threadsafe(release.set)
    checkouts[0].result(timeout=5)
    pool.close.assert_awaited_once()
    assert zf.mrd_pool is None


def test_zonal_file_failed_write_init_is_marked_closed(mock_gcsfs):
    """A failed write-mode open is marked closed so __del__ never flushes (creates) the object."""
    mock_gcsfs.loop = fsspec.asyn.get_loop()
    mock_gcsfs.split_path.return_value = ("test-bucket", "test-key", None)
    zf = ZonalFile.__new__(ZonalFile)

    with pytest.raises(TypeError):
        zf.__init__(
            gcsfs=mock_gcsfs,
            path="gs://test-bucket/test-key",
            mode="wb",
            fixed_key_metadata=123,
        )

    mock_gcsfs._mrd_pool_cache.get.assert_not_called()
    # AbstractBufferedFile.__init__ already set _closed = False, so this is not the default.
    assert zf.closed is True


def test_zonal_file_unknown_cache_type_fails_before_pool_checkout(mock_gcsfs):
    """An unknown cache_type fails before checking out an MRD pool or arming __del__."""
    mock_gcsfs.loop = fsspec.asyn.get_loop()
    zf = ZonalFile.__new__(ZonalFile)

    with pytest.raises(KeyError, match="no-such-cache"):
        zf.__init__(
            gcsfs=mock_gcsfs,
            path="gs://test-bucket/test-key",
            mode="rb",
            cache_type="no-such-cache",
        )

    mock_gcsfs._mrd_pool_cache.get.assert_not_called()
    assert "_closed" not in zf.__dict__


@pytest.mark.parametrize(
    "mode",
    [
        "r+",
        "rb+",
        "r+b",
        "w+",
        "wb+",
        "w+b",
        "a+",
        "ab+",
        "a+b",
        "x+",
        "xb+",
        "x+b",
        "rwb",
    ],
)
def test_zonal_file_plus_modes_rejected_before_pool_or_super_init(mock_gcsfs, mode):
    """Unsupported modes ('+' modes or 'rwb') fail before checking out an MRD pool or arming __del__."""
    mock_gcsfs.loop = fsspec.asyn.get_loop()
    zf = ZonalFile.__new__(ZonalFile)

    with pytest.raises(NotImplementedError):
        zf.__init__(
            gcsfs=mock_gcsfs,
            path="gs://test-bucket/test-key",
            mode=mode,
        )

    mock_gcsfs._mrd_pool_cache.get.assert_not_called()
    assert "_closed" not in zf.__dict__


@pytest.mark.parametrize("mode", ["wb", "ab", "xb"])
def test_zonal_file_direct_write_modes_reject_kms_key_name_before_super_init(
    mock_gcsfs, mode
):
    """When Preconditions is None, direct ZonalFile write opens reject kms_key_name
    before super().__init__ arms __del__."""
    mock_gcsfs.loop = fsspec.asyn.get_loop()
    mock_gcsfs.split_path.return_value = ("test-bucket", "test-key", None)
    zf = ZonalFile.__new__(ZonalFile)

    with mock.patch.object(zb_hns_utils, "Preconditions", None):
        with pytest.raises(
            NotImplementedError,
            match="AsyncAppendableObjectWriter.from_blob accepts Preconditions",
        ):
            zf.__init__(
                gcsfs=mock_gcsfs,
                path="gs://test-bucket/test-key",
                mode=mode,
                kms_key_name="projects/p/locations/l/keyRings/r/cryptoKeys/k",
            )

    mock_gcsfs._mrd_pool_cache.get.assert_not_called()
    assert "_closed" not in zf.__dict__


def test_zonal_file_read_mode_ignores_kms_key_name_without_preconditions(mock_gcsfs):
    """Read mode opens cleanly even when Preconditions is None."""
    mock_gcsfs.loop = fsspec.asyn.get_loop()
    mock_gcsfs.split_path.return_value = ("test-bucket", "test-key", None)
    with mock.patch.object(zb_hns_utils, "Preconditions", None):
        zf = ZonalFile(
            gcsfs=mock_gcsfs,
            path="gs://test-bucket/test-key",
            mode="rb",
            kms_key_name="projects/p/locations/l/keyRings/r/cryptoKeys/k",
        )
    zf.close()


def test_zonal_file_direct_init_reuses_single_bucket_layout_lookup():
    """Direct ZonalFile construction with kms_key_name and finalize_on_close=None
    calls _sync_lookup_bucket_layout only once."""
    fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
    with (
        mock.patch.object(zb_hns_utils, "Preconditions", object()),
        mock.patch.object(
            fs, "_sync_lookup_bucket_layout", return_value=layouts.ZONAL_HIERARCHICAL
        ) as lookup,
    ):
        zf = ZonalFile(
            gcsfs=fs,
            path="gs://test-bucket/test-key",
            mode="wb",
            kms_key_name="projects/p/locations/l/keyRings/r/cryptoKeys/k",
        )
    lookup.assert_called_once_with("test-bucket")
    assert zf.finalize_on_close is False
    zf.closed = True


def test_zonal_file_write_mode_rejects_kms_key_name_with_explicit_generation(
    mock_gcsfs,
):
    """mode='wb' with an explicit positive generation rejects kms_key_name before super().__init__."""
    mock_gcsfs.loop = fsspec.asyn.get_loop()
    mock_gcsfs.split_path.return_value = ("test-bucket", "test-key", "123")
    zf = ZonalFile.__new__(ZonalFile)

    with mock.patch.object(zb_hns_utils, "Preconditions", object()):
        with pytest.raises(
            ValueError,
            match="kms_key_name cannot be set for an existing object generation",
        ):
            zf.__init__(
                gcsfs=mock_gcsfs,
                path="gs://test-bucket/test-key#123",
                mode="wb",
                kms_key_name="projects/p/locations/l/keyRings/r/cryptoKeys/k",
            )

    assert "_closed" not in zf.__dict__


@pytest.mark.parametrize("mode", ["wb", "ab"])
@pytest.mark.parametrize("bad_gen", [-1, "-5", True, False, 1.5, "not-an-int"])
def test_zonal_file_write_modes_reject_invalid_kms_generation_before_super_init(
    mock_gcsfs, mode, bad_gen
):
    """Negative, boolean, float, or non-numeric generations with kms_key_name raise
    ValueError before super().__init__."""
    mock_gcsfs.loop = fsspec.asyn.get_loop()
    mock_gcsfs.split_path.return_value = ("test-bucket", "test-key", None)
    zf = ZonalFile.__new__(ZonalFile)

    with mock.patch.object(zb_hns_utils, "Preconditions", object()):
        with pytest.raises(ValueError, match="generation"):
            zf.__init__(
                gcsfs=mock_gcsfs,
                path="gs://test-bucket/test-key",
                mode=mode,
                generation=bad_gen,
                kms_key_name="projects/p/locations/l/keyRings/r/cryptoKeys/k",
            )

    assert "_closed" not in zf.__dict__


@pytest.mark.parametrize(
    "mode, if_generation_match", [("r+b", 5), ("w+b", -1), ("x+b", 5)]
)
def test_zonal_file_unsupported_mode_checked_before_if_generation_match(
    mock_gcsfs, mode, if_generation_match
):
    """An unsupported mode raises NotImplementedError, not an if_generation_match error."""
    zf = ZonalFile.__new__(ZonalFile)

    with pytest.raises(NotImplementedError):
        zf.__init__(
            gcsfs=mock_gcsfs,
            path="gs://test-bucket/test-key",
            mode=mode,
            if_generation_match=if_generation_match,
        )


@mock.patch("gcsfs.zonal_file.asyn.sync")
def test_close_impl_mrd_pool_failure_does_not_skip_aaow(mock_sync, mock_gcsfs):
    """Verify that if mrd_pool.close fails, aaow teardown is still executed."""
    mock_gcsfs.loop = fsspec.asyn.get_loop()
    zf = ZonalFile(gcsfs=mock_gcsfs, path="gs://test-bucket/test-key", mode="rb")

    async def failing_mrd_close():
        raise RuntimeError("mrd pool failed")

    zf.mrd_pool = mock.Mock(close=failing_mrd_close)
    zf.aaow = mock.Mock(_is_stream_open=True)

    aaow_closed = []

    async def fake_close_aaow(aaow, finalize_on_close=False):
        aaow_closed.append(True)

    with mock.patch("gcsfs.zb_hns_utils.close_aaow", side_effect=fake_close_aaow):
        with pytest.raises(RuntimeError, match="mrd pool failed"):
            zf._close_impl()

    assert aaow_closed == [True]


@mock.patch("gcsfs.zonal_file.asyn.sync")
def test_close_impl_aaow_failure_raises(mock_sync, mock_gcsfs):
    """Verify that if close_aaow fails, the error is recorded and re-raised."""
    mock_gcsfs.loop = fsspec.asyn.get_loop()
    zf = ZonalFile(gcsfs=mock_gcsfs, path="gs://test-bucket/test-key", mode="rb")

    async def fake_mrd_close():
        pass

    zf.mrd_pool = mock.Mock(close=fake_mrd_close)
    zf.aaow = mock.Mock(_is_stream_open=True)

    async def failing_close_aaow(aaow, finalize_on_close=False):
        raise RuntimeError("aaow close failed")

    with mock.patch("gcsfs.zb_hns_utils.close_aaow", side_effect=failing_close_aaow):
        with pytest.raises(RuntimeError, match="aaow close failed"):
            zf._close_impl()


def test_close_impl_flush_failure_still_closes_aaow(mock_gcsfs):
    """If the closing flush fails, the writer is closed without finalizing and the flush error is raised."""
    mock_gcsfs.loop = fsspec.asyn.get_loop()
    mock_gcsfs.split_path.return_value = ("test-bucket", "test-key", None)
    zf = ZonalFile(
        gcsfs=mock_gcsfs,
        path="gs://test-bucket/test-key",
        mode="wb",
        finalize_on_close=True,
    )
    aaow = mock.Mock(_is_stream_open=True)
    aaow.flush = mock.AsyncMock(side_effect=RuntimeError("flush failed"))
    aaow.close = mock.AsyncMock()
    zf.aaow = aaow

    with pytest.raises(RuntimeError, match="flush failed"):
        zf.close()

    aaow.close.assert_awaited_once_with(finalize_on_close=False)
    assert zf.closed


def test_zonal_file_fetch_range_unhandled_runtime_error(mock_gcsfs):
    """Tests that a RuntimeError not containing 'not satisfiable' is re-raised."""

    def fake_sync(loop, func, *args, **kwargs):
        import asyncio
        import inspect

        res = func(*args, **kwargs)
        if inspect.iscoroutine(res):
            return asyncio.run(res)
        return res

    with mock.patch("gcsfs.zonal_file.asyn.sync", side_effect=fake_sync):
        zf = ZonalFile(gcsfs=mock_gcsfs, path="gs://test-bucket/test-key", mode="rb")
        mock_gcsfs._cat_file = mock.AsyncMock(
            side_effect=RuntimeError("A completely different error occurred")
        )
        mock_gcsfs._fetch_range_split = mock.AsyncMock(
            side_effect=RuntimeError("A completely different error occurred")
        )

        with pytest.raises(RuntimeError, match="A completely different error occurred"):
            zf._fetch_range(start=0, end=10)

        with pytest.raises(RuntimeError, match="A completely different error occurred"):
            zf._fetch_range(start=0, chunk_lengths=[10])

        zf.close()


def test_zonal_file_fetch_range_bounds_and_invalid_range(mock_gcsfs):
    """Tests boundary checks and InvalidRange HttpError handling in ZonalFile._fetch_range."""

    def fake_sync(loop, func, *args, **kwargs):
        import asyncio
        import inspect

        res = func(*args, **kwargs)
        if inspect.iscoroutine(res):
            return asyncio.run(res)
        return res

    with mock.patch("gcsfs.zonal_file.asyn.sync", side_effect=fake_sync):
        zf = ZonalFile(gcsfs=mock_gcsfs, path="gs://test-bucket/test-key", mode="rb")
        zf.size = 100

        # Boundary checks handled locally
        assert zf._fetch_range(start=10, end=5) == b""
        assert zf._fetch_range(start=0, end=0) == b""

        # HttpError handling
        # Out-of-bounds / InvalidRange handling via server error
        mock_gcsfs._cat_file = mock.AsyncMock(
            side_effect=HttpError({"code": 416, "message": "InvalidRange"})
        )
        assert zf._fetch_range(start=0, end=10) == b""
        assert zf._fetch_range(start=100, end=200) == b""

        mock_gcsfs._fetch_range_split = mock.AsyncMock(
            side_effect=RuntimeError("Request not satisfiable.")
        )
        assert zf._fetch_range(start=100, end=None, chunk_lengths=[10]) == [b""]

        zf.close()


@pytest.mark.asyncio
@mock.patch("gcsfs.zb_hns_utils.init_mrd", new_callable=mock.AsyncMock)
async def test_zonal_file_open_shares_idle_queue(init_mrd_mock):
    """Two ZonalFiles opened on the same path share idle MRDs."""

    mock_mrds = []

    async def mock_create_mrd(*_a, **_kw):
        m = mock.AsyncMock(persisted_size=0)
        mock_mrds.append(m)
        return m

    init_mrd_mock.side_effect = mock_create_mrd

    fs = mock.Mock()
    fs.loop = asyncio.new_event_loop()
    fs._get_grpc_client = mock.AsyncMock()
    fs.grpc_client = mock.Mock()
    fs._info = mock.AsyncMock(
        return_value={"generation": "1", "timeFinalized": "2026-06-17T00:00:00Z"}
    )

    from gcsfs.zb_hns_utils import MRDPoolCache

    fs._mrd_pool_cache = MRDPoolCache(fs, max_idle_pools=8)

    # Drive two opens through the real cache; bypass the rest of ZonalFile/GCSFile init.
    pool_a = await fs._mrd_pool_cache.get("bucket", "key", "1", pool_size=1)
    pool_b = await fs._mrd_pool_cache.get("bucket", "key", "1", pool_size=1)

    assert fs._mrd_pool_cache._refcounts[("bucket", "key", "1", None)] == 2
    assert init_mrd_mock.await_count == 2

    a_mrd = pool_a._all_mrds[0]
    b_mrd = pool_b._all_mrds[0]

    await pool_a.close()
    await pool_b.close()

    # Verify reuse after close
    pool_c = await fs._mrd_pool_cache.get("bucket", "key", "1", pool_size=2)

    assert (
        init_mrd_mock.await_count == 2
    )  # 2 from before, pool_c init reuses from cache

    async with pool_c.get_mrd() as m1:
        assert m1 is a_mrd  # Reused from cache during pool_c.initialize()

        async with pool_c.get_mrd() as m2:
            assert m2 is b_mrd  # Reused from cache during get_mrd()

    assert init_mrd_mock.await_count == 2  # No new calls at all

    await pool_c.close()
    await fs._mrd_pool_cache.close()
    fs.loop.close()


@pytest.mark.asyncio
async def test_mrd_pool_cache_sets_pool_details():
    fs = mock.Mock()
    fs._info = mock.AsyncMock(
        return_value={
            "generation": "123",
            "size": 100,
            "timeFinalized": "2026-06-17T00:00:00Z",
        }
    )

    from gcsfs.zb_hns_utils import MRDPoolCache

    cache = MRDPoolCache(fs)

    with mock.patch("gcsfs.zb_hns_utils.MRDPool") as mock_pool:
        # Prevent actually calling mrd_pool.initialize() which would fail on a mock
        mock_pool.return_value.initialize = mock.AsyncMock()
        pool = await cache.get("bucket", "key", generation=None, pool_size=1)

    assert pool.details == {
        "generation": "123",
        "size": 100,
        "timeFinalized": "2026-06-17T00:00:00Z",
    }


def test_zonal_file_adaptive_cache_reuses_fs_loop_after_reset_lock(mock_gcsfs):
    """Verify ZonalFile adaptive prefetcher uses gcsfs.loop after fsspec.asyn.reset_lock().

    Hugging Face datasets IterableDataset._iter_pytorch() calls fsspec.asyn.reset_lock()
    in each DataLoader worker, clearing fsspec.asyn.loop[0] = None while a cached
    ExtendedGcsFileSystem instance still has fs.loop (and its gRPC MRD stream futures)
    bound to the original event loop.
    """
    loop1 = fsspec.asyn.get_loop()
    orig_iothread = fsspec.asyn.iothread[0]
    mock_gcsfs.loop = loop1
    payload = b"zonal-adaptive-payload-" * 64
    mock_gcsfs._mrd_pool_cache.get.return_value.persisted_size = len(payload)

    async def fake_concurrent_mrd_fetch(start_offset, total_size, split_factor, mrd):
        # Simulate gRPC Cython _StreamMultiplexer._recv_loop awaiting a Future
        # explicitly attached to loop1 (mock_gcsfs.loop). If BackgroundPrefetcher
        # runs _async_fetch_range on a different loop, awaiting fut raises:
        # RuntimeError: Task ... got Future <Future pending> attached to a different loop
        fut = loop1.create_future()
        loop1.call_soon(
            fut.set_result, payload[start_offset : start_offset + total_size]
        )
        return await fut

    mock_gcsfs._concurrent_mrd_fetch = fake_concurrent_mrd_fetch

    loop2 = None
    thread2 = None
    try:
        fsspec.asyn.reset_lock()
        assert fsspec.asyn.loop[0] is None

        zf = ZonalFile(
            gcsfs=mock_gcsfs,
            path="gs://test-bucket/test-key",
            mode="rb",
            cache_type="adaptive",
        )
        # AdaptiveReadaheadCache called fsspec.asyn.get_loop(), which created a
        # second global loop; ZonalFile must rebind the prefetcher to gcsfs.loop.
        loop2 = fsspec.asyn.loop[0]
        thread2 = fsspec.asyn.iothread[0]
        try:
            assert loop2 is not loop1
            assert zf.cache._prefetcher is not None
            assert zf.cache._prefetcher.loop is loop1
            assert zf.read(128) == payload[:128]
            assert zf.read(128) == payload[128:256]
        finally:
            zf.close()
    finally:
        fsspec.asyn.loop[0] = loop1
        fsspec.asyn.iothread[0] = orig_iothread
        if loop2 is not None and loop2 is not loop1:
            if loop2.is_running():
                loop2.call_soon_threadsafe(loop2.stop)
            if thread2 is not None:
                thread2.join(timeout=5)
            if not loop2.is_running():
                loop2.close()


def test_zonal_file_adaptive_cache_rebinds_when_global_loop_differs_from_fs_loop(
    mock_gcsfs, monkeypatch
):
    """Verify ZonalFile adaptive prefetcher rebinds to gcsfs.loop when fsspec.asyn.loop[0] differs."""
    loop1 = fsspec.asyn.get_loop()
    orig_iothread = fsspec.asyn.iothread[0]
    mock_gcsfs.loop = loop1
    payload = b"zonal-custom-loop-data-" * 64
    mock_gcsfs._mrd_pool_cache.get.return_value.persisted_size = len(payload)

    async def fake_concurrent_mrd_fetch(start_offset, total_size, split_factor, mrd):
        fut = loop1.create_future()
        loop1.call_soon(
            fut.set_result, payload[start_offset : start_offset + total_size]
        )
        return await fut

    mock_gcsfs._concurrent_mrd_fetch = fake_concurrent_mrd_fetch

    # Simulate fsspec <= 2026.9.0 where AdaptiveReadaheadCache does not inspect
    # fetcher.__self__.fs.loop and instead binds its prefetcher to get_loop().
    orig_cache_init = fsspec.caching.AdaptiveReadaheadCache.__init__
    monkeypatch.setattr(
        fsspec.caching.AdaptiveReadaheadCache,
        "__init__",
        lambda self, blocksize, fetcher, size, *args, **kwargs: orig_cache_init(
            self, blocksize, lambda s, e: fetcher(s, e), size, *args, **kwargs
        ),
    )

    loop2 = None
    thread2 = None
    try:
        fsspec.asyn.reset_lock()
        # Force creation of a second global loop before ZonalFile is opened
        loop2 = fsspec.asyn.get_loop()
        thread2 = fsspec.asyn.iothread[0]
        assert loop2 is not loop1

        zf = ZonalFile(
            gcsfs=mock_gcsfs,
            path="gs://test-bucket/test-key",
            mode="rb",
            cache_type="adaptive",
        )
        try:
            assert zf.cache._prefetcher is not None
            assert zf.cache._prefetcher.loop is loop1
            assert zf.read(256) == payload[:256]
        finally:
            zf.close()
    finally:
        fsspec.asyn.loop[0] = loop1
        fsspec.asyn.iothread[0] = orig_iothread
        if loop2 is not None:
            if loop2.is_running():
                loop2.call_soon_threadsafe(loop2.stop)
            if thread2 is not None:
                thread2.join(timeout=5)
            if not loop2.is_running():
                loop2.close()
