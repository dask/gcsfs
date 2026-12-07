"""Integration tests for Zonal bucket support in ExtendedGcsFileSystem.
These tests exercise gRPC rapid plane features (MRD, AAOW) and require a live Zonal bucket.
"""

import asyncio
import contextlib
import io
import multiprocessing
import os
import pickle
import random
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from unittest import mock

import fsspec
import pytest
from google.api_core import exceptions as api_exceptions
from google.cloud.storage.asyncio.async_appendable_object_writer import (
    _DEFAULT_FLUSH_INTERVAL_BYTES,
    AsyncAppendableObjectWriter,
)
from google.cloud.storage.asyncio.async_multi_range_downloader import (
    AsyncMultiRangeDownloader,
)
from google.cloud.storage.exceptions import DataCorruption

from gcsfs import caching, zb_hns_utils
from gcsfs.extended_gcsfs import (
    ExtendedGcsFileSystem,
    _get_mrd_from_pool_or_mrd,
    _get_mrd_size,
    initiate_upload,
    simple_upload,
    upload_chunk,
)
from gcsfs.tests import layouts
from gcsfs.tests.conftest import (
    RAPID_WRITE_LAYOUTS,
    csv_files,
    files,
    requires_rapid,
    requires_real_gcs,
    text_files,
)
from gcsfs.tests.settings import TEST_BUCKET, TEST_KMS_KEY, TEST_ZONAL_BUCKET
from gcsfs.tests.utils import is_real_gcs, tempdir, tmpfile
from gcsfs.zb_hns_utils import MRDPool
from gcsfs.zonal_file import ZonalFile

file = "test/accounts.1.json"
file_path = f"{TEST_ZONAL_BUCKET}/{file}"
json_data = files[file]
lines = io.BytesIO(json_data).readlines()
file_size = len(json_data)

file2 = "test/accounts.2.json"
file2_path = f"{TEST_ZONAL_BUCKET}/{file2}"
json_data2 = files[file2]

a = TEST_ZONAL_BUCKET + "/zonal/test/a"
b = TEST_ZONAL_BUCKET + "/zonal/test/b"
c = TEST_ZONAL_BUCKET + "/zonal/test/c"

pytestmark = [requires_rapid]


@pytest.fixture(params=[bytes, memoryview], ids=["bytes", "memoryview"])
def gcs_bucket_mocks(request):
    """A factory fixture for mocking bucket functionality for different bucket types.

    The mocked downloader hands chunks over as ``bytes`` or, like the SDK's
    zero-copy parser, as ``memoryview`` objects.
    """
    chunk_type = request.param
    if is_real_gcs() and chunk_type is not bytes:
        pytest.skip("chunk type is the SDK's choice against a real bucket")

    @contextlib.contextmanager
    def _gcs_bucket_mocks_factory(file_data, bucket_type_val):
        """Creates mocks for a given file content and bucket type."""
        if is_real_gcs():
            yield None
            return
        patch_target_lookup_bucket_layout = (
            "gcsfs.extended_gcsfs.ExtendedGcsFileSystem._lookup_bucket_layout"
        )
        patch_target_sync_lookup_bucket_layout = (
            "gcsfs.extended_gcsfs.ExtendedGcsFileSystem._sync_lookup_bucket_layout"
        )
        patch_target_create_mrd = (
            "google.cloud.storage.asyncio.async_multi_range_downloader"
            ".AsyncMultiRangeDownloader.create_mrd"
        )
        patch_target_gcsfs_cat_file = "gcsfs.core.GCSFileSystem._cat_file"

        async def download_side_effect(read_requests, metadata=None):
            for param_offset, param_length, buffer_arg in read_requests:
                if hasattr(buffer_arg, "write"):
                    buffer_arg.write(
                        chunk_type(
                            file_data[param_offset : param_offset + param_length]
                        )
                    )

        mock_downloader = mock.Mock(spec=AsyncMultiRangeDownloader)
        mock_downloader.download_ranges = mock.AsyncMock(
            side_effect=download_side_effect
        )
        mock_downloader.persisted_size = None
        mock_downloader.bucket_name = "mock_bucket"
        mock_downloader.object_name = "mock_object"

        mock_create_mrd = mock.AsyncMock(return_value=mock_downloader)

        mock_pool = mock.AsyncMock(spec=MRDPool)
        mock_pool.persisted_size = len(file_data)
        mock_pool.details = {"size": len(file_data)}
        mock_pool.get_mrd.return_value.__aenter__.return_value = mock_downloader

        async def close_pool():
            await mock_downloader.close()

        mock_pool.close.side_effect = close_pool

        # On an HNS bucket, _info probes get_folder alongside the object lookup.
        # Answer it like the service does for an object so no real channel connects.
        mock_control_plane_client = mock.Mock()
        mock_control_plane_client.get_folder = mock.AsyncMock(
            side_effect=api_exceptions.NotFound("not a folder")
        )

        with (
            mock.patch(
                patch_target_sync_lookup_bucket_layout, return_value=bucket_type_val
            ) as mock_sync_lookup_bucket_layout,
            mock.patch(
                patch_target_lookup_bucket_layout,
                return_value=bucket_type_val,
            ),
            mock.patch(
                "gcsfs.extended_gcsfs.ExtendedGcsFileSystem._get_control_plane_client",
                new_callable=mock.AsyncMock,
                return_value=mock_control_plane_client,
            ),
            mock.patch(patch_target_create_mrd, mock_create_mrd),
            mock.patch(
                patch_target_gcsfs_cat_file, new_callable=mock.AsyncMock
            ) as mock_cat_file,
            mock.patch(
                "gcsfs.zb_hns_utils.MRDPoolCache.get", new_callable=mock.AsyncMock
            ) as mock_pool_cache_get,
        ):
            mock_pool_cache_get.return_value = mock_pool

            mocks = {
                "sync_lookup_bucket_layout": mock_sync_lookup_bucket_layout,
                "create_mrd": mock_create_mrd,
                "downloader": mock_downloader,
                "cat_file": mock_cat_file,
                "pool_cache_get": mock_pool_cache_get,
                "pool": mock_pool,
            }
            yield mocks
            # Common assertion for all tests using this mock
            mock_cat_file.assert_not_called()

    return _gcs_bucket_mocks_factory


read_block_params = [
    # Read specific chunk
    pytest.param(3, 10, None, json_data[3 : 3 + 10], id="offset=3, length=10"),
    # Read from beginning up to length
    pytest.param(0, 5, None, json_data[0:5], id="offset=0, length=5"),
    # Read from offset to end (simulate large length)
    pytest.param(15, 5000, None, json_data[15:], id="offset=15, length=large"),
    # Read beyond end of file (should return empty bytes)
    pytest.param(file_size + 10, 5, None, b"", id="offset>size, length=5"),
    # Read exactly at the end (zero length)
    pytest.param(file_size, 10, None, b"", id="offset=size, length=10"),
    # Read with delimiter
    pytest.param(1, 35, b"\n", lines[1], id="offset=1, length=35, delimiter=newline"),
    pytest.param(0, 30, b"\n", lines[0], id="offset=0, length=35, delimiter=newline"),
    pytest.param(
        0, 35, b"\n", lines[0] + lines[1], id="offset=0, length=35, delimiter=newline"
    ),
]


def test_read_small_zb(extended_gcsfs, gcs_bucket_mocks):
    csv_file = "2014-01-01.csv"
    csv_file_path = f"{TEST_ZONAL_BUCKET}/{csv_file}"
    csv_data = csv_files[csv_file]

    with gcs_bucket_mocks(
        csv_data, bucket_type_val=layouts.ZONAL_HIERARCHICAL
    ) as mocks:
        with extended_gcsfs.open(
            csv_file_path, "rb", block_size=10, cache_type="readahead_chunked"
        ) as f:
            out = []
            i = 1
            while True:
                i += 1
                data = f.read(3)
                if data == b"":
                    break
                out.append(data)
            assert extended_gcsfs.cat(csv_file_path) == b"".join(out)
            # cache drop
            assert len(f.cache.cache) < len(out)
            if mocks:
                mocks["sync_lookup_bucket_layout"].assert_called_once_with(
                    TEST_ZONAL_BUCKET
                )


def test_readline_zb(extended_gcsfs, gcs_bucket_mocks):
    all_items = chain.from_iterable(
        [files.items(), csv_files.items(), text_files.items()]
    )
    for k, data in all_items:
        with gcs_bucket_mocks(data, bucket_type_val=layouts.ZONAL_HIERARCHICAL):
            with extended_gcsfs.open("/".join([TEST_ZONAL_BUCKET, k]), "rb") as f:
                result = f.readline()
                expected = data.split(b"\n")[0] + (b"\n" if data.count(b"\n") else b"")
            assert result == expected


def test_flush_read_mode_is_noop_zb(extended_gcsfs, gcs_bucket_mocks):
    """flush() on a read handle is a no-op, including the flush that
    io.TextIOWrapper.close() makes at the end of a text-mode read."""
    with gcs_bucket_mocks(json_data, bucket_type_val=layouts.ZONAL_HIERARCHICAL):
        with extended_gcsfs.open(file_path, "rb") as f:
            f.flush()
            assert f.read() == json_data

        with extended_gcsfs.open(file_path, "r") as f:
            assert f.read() == json_data.decode()


def test_readline_from_cache_zb(extended_gcsfs, gcs_bucket_mocks):
    data = text_files["zonal/test/a"]
    with gcs_bucket_mocks(data, bucket_type_val=layouts.ZONAL_HIERARCHICAL):
        with extended_gcsfs.open(a, "rb", cache_type="readahead_chunked") as f:
            result = f.readline()
            assert result == b"a,b\n"
            assert f.loc == 4
            assert f.cache.cache == data

            result = f.readline()
            assert result == b"11,22\n"
            assert f.loc == 10
            assert f.cache.cache == data

            result = f.readline()
            assert result == b"3,4"
            assert f.loc == 13
            assert f.cache.cache == data


def test_readline_empty_zb(extended_gcsfs, gcs_bucket_mocks):
    data = text_files["zonal/test/b"]
    with gcs_bucket_mocks(data, bucket_type_val=layouts.ZONAL_HIERARCHICAL):
        with extended_gcsfs.open(b, "rb") as f:
            result = f.readline()
            assert result == data


def test_readline_blocksize_zb(extended_gcsfs, gcs_bucket_mocks):
    data = text_files["zonal/test/c"]
    with gcs_bucket_mocks(data, bucket_type_val=layouts.ZONAL_HIERARCHICAL):
        with extended_gcsfs.open(c, "rb", block_size=2**18) as f:
            result = f.readline()
            expected = b"ab\n"
            assert result == expected

            result = f.readline()
            expected = b"a" * (2**18) + b"\n"
            assert result == expected

            result = f.readline()
            expected = b"ab"
            assert result == expected


def test_open_with_size_zb(extended_gcsfs, gcs_bucket_mocks):
    """A caller-supplied size= is accepted, and the MRD's persisted_size takes precedence."""
    with gcs_bucket_mocks(json_data, bucket_type_val=layouts.ZONAL_HIERARCHICAL):
        # A wrong size must not truncate the read.
        with extended_gcsfs.open(file_path, "rb", size=1) as f:
            assert isinstance(f, ZonalFile)
            assert f.read() == json_data


def test_pickle_read_handle_zb(extended_gcsfs, gcs_bucket_mocks):
    """A zonal read handle can be pickled and reopened, as DataLoader and Dask do.

    The reopened handle keeps its position and the options it was opened with.
    """
    generation = extended_gcsfs.info(file_path)["generation"]
    with gcs_bucket_mocks(json_data, bucket_type_val=layouts.ZONAL_HIERARCHICAL):
        with extended_gcsfs.open(
            file_path, "rb", generation=generation, pool_size=2
        ) as f:
            assert isinstance(f, ZonalFile)
            assert f.read(10) == json_data[:10]
            with pickle.loads(pickle.dumps(f)) as f2:
                assert f2.tell() == 10
                assert f2.generation == generation
                assert f2.pool_size == 2
                assert f2.cache_source == "default"
                assert f2.read() == json_data[10:]


def _require_live_non_rcu_zonal(extended_gcsfs, request):
    if not extended_gcsfs.on_google:
        pytest.skip("Cannot simulate unfinalized files on mock GCS.")
    if extended_gcsfs._sync_lookup_bucket_layout(TEST_ZONAL_BUCKET).is_rcu:
        # Default RCU writes go over HTTP and finalize, so write RAPID objects.
        request.getfixturevalue("monkeypatch").setattr(
            extended_gcsfs, "rcu_rapid_write", True
        )
        request.applymarker(
            pytest.mark.xfail(
                strict=False,
                reason="RCU redirected MRD omits persisted_size, so unfinalized reads "
                "fall back to HTTP size 0.",
            )
        )


def test_read_unfinalized_file_using_mrd(extended_gcsfs, file_path, request):
    "Tests that mrd can read from an unfinalized file successfully"
    _require_live_non_rcu_zonal(extended_gcsfs, request)

    with extended_gcsfs.open(file_path, "wb", finalize_on_close=False) as f:
        f.write(b"Hello, ")
        f.write(b"world!")

    assert extended_gcsfs.info(file_path).get("timeFinalized") is None

    with extended_gcsfs.open(file_path, "rb") as f:
        assert f.read() == b"Hello, world!"
        f.seek(4)
        assert f.read() == b"o, world!"  # Check cache works as well


def test_cat_file_on_unfinalized_file(extended_gcsfs, file_path, request):
    """
    Tests that cat_file can read from an unfinalized file successfully
    """
    _require_live_non_rcu_zonal(extended_gcsfs, request)

    extended_gcsfs.pipe({file_path: b"Hello, world!"}, finalize_on_close=False)
    assert extended_gcsfs.info(file_path).get("timeFinalized") is None

    data = extended_gcsfs.cat(file_path)
    assert data == b"Hello, world!"


# ========================== Zonal Multithreaded Read Tests ===========================
_MULTI_THREADED_TEST_DATA_SIZE = 5 * 1024 * 1024  # 5MB
_MULTI_THREADED_TEST_FILE = "multi_threaded_test_file"
pattern = b"0123456789abcdef"
_MULTI_THREADED_TEST_DATA = (
    pattern * (_MULTI_THREADED_TEST_DATA_SIZE // len(pattern))
    + pattern[: _MULTI_THREADED_TEST_DATA_SIZE % len(pattern)]
)
_MULTI_THREADED_TEST_FILE_PATH = f"{TEST_ZONAL_BUCKET}/{_MULTI_THREADED_TEST_FILE}"


@pytest.fixture
def multi_threaded_test_file(extended_gcsfs):
    extended_gcsfs.pipe(_MULTI_THREADED_TEST_FILE_PATH, _MULTI_THREADED_TEST_DATA)


_TEST_BLOCK_SIZE_FOR_CHUNK_BOUNDARY = 1 * 1024 * 1024  # 1MB
_NUM_CONCURRENCY_THREADS = 10
_READ_LENGTH_CONCURRENCY = 1024  # 1KB
_NUM_FAIL_SURVIVE_THREADS = 5


def run_in_threads(func, args_list, num_threads):
    """Runs a function in multiple threads and collects results or exceptions."""
    results = []
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [executor.submit(func, *args) for args in args_list]
        for future in futures:
            results.append(
                future.result()
            )  # This will re-raise exceptions from threads
    return results


def _read_range_from_fs(fs, path, offset, length, block_size=None):
    """Helper function for Case when each thread opens its own file handle."""
    with fs.open(path, "rb", block_size=block_size) as f:
        f.seek(offset)
        return f.read(length)


def test_multithreaded_read_disjoint_ranges_zb(
    extended_gcsfs, gcs_bucket_mocks, multi_threaded_test_file
):
    """
    Tests concurrent reads of disjoint ranges from the same file.
    Verifies that different parts of the file can be fetched simultaneously without data mix-up.
    """
    with gcs_bucket_mocks(
        _MULTI_THREADED_TEST_DATA, bucket_type_val=layouts.ZONAL_HIERARCHICAL
    ) as mocks:
        read_tasks = [
            (extended_gcsfs, _MULTI_THREADED_TEST_FILE_PATH, 0, 1024),
            (extended_gcsfs, _MULTI_THREADED_TEST_FILE_PATH, 2048, 1024),
            (extended_gcsfs, _MULTI_THREADED_TEST_FILE_PATH, 4096, 1024),
        ]

        results = run_in_threads(
            _read_range_from_fs, read_tasks, num_threads=len(read_tasks)
        )

        assert results[0] == _MULTI_THREADED_TEST_DATA[0:1024]
        assert results[1] == _MULTI_THREADED_TEST_DATA[2048:3072]
        assert results[2] == _MULTI_THREADED_TEST_DATA[4096:5120]

        if mocks:
            assert mocks["pool_cache_get"].call_count == len(read_tasks)
            assert mocks["downloader"].download_ranges.call_count >= len(read_tasks)
            assert mocks["pool"].close.call_count == len(read_tasks)


def test_multithreaded_read_overlapping_ranges_zb(
    extended_gcsfs, gcs_bucket_mocks, multi_threaded_test_file
):
    """
    Tests concurrent reads of overlapping ranges from the same file.
    """
    with gcs_bucket_mocks(
        _MULTI_THREADED_TEST_DATA, bucket_type_val=layouts.ZONAL_HIERARCHICAL
    ) as mocks:
        read_tasks = [
            (extended_gcsfs, _MULTI_THREADED_TEST_FILE_PATH, 0, 2048),
            (
                extended_gcsfs,
                _MULTI_THREADED_TEST_FILE_PATH,
                1024,
                2048,
            ),  # Overlaps with first
            (
                extended_gcsfs,
                _MULTI_THREADED_TEST_FILE_PATH,
                0,
                2048,
            ),  # Identical to first
        ]

        results = run_in_threads(
            _read_range_from_fs, read_tasks, num_threads=len(read_tasks)
        )

        assert results[0] == _MULTI_THREADED_TEST_DATA[0:2048]
        assert results[1] == _MULTI_THREADED_TEST_DATA[1024:3072]
        assert results[2] == _MULTI_THREADED_TEST_DATA[0:2048]

        if mocks:
            assert mocks["pool_cache_get"].call_count == len(read_tasks)
            assert mocks["downloader"].download_ranges.call_count >= len(read_tasks)
            assert mocks["pool"].close.call_count == len(read_tasks)


def test_default_cache_is_none_with_prefetcher(extended_gcsfs, gcs_bucket_mocks):
    data = text_files["zonal/test/b"]
    with gcs_bucket_mocks(data, bucket_type_val=layouts.ZONAL_HIERARCHICAL):
        # 1. Default: cache_type not set -> adaptive cache is used
        with extended_gcsfs.open(b, "rb") as f:
            assert isinstance(f.cache, fsspec.caching.AdaptiveReadaheadCache)

        # 2. Explicit cache_type="readahead" -> cache is ReadAheadCache
        with extended_gcsfs.open(b, "rb", cache_type="readahead") as f:
            assert isinstance(f.cache, fsspec.caching.ReadAheadCache)

        # 3. Explicit cache_type="readahead_chunked" -> cache is ReadAheadChunked
        with extended_gcsfs.open(b, "rb", cache_type="readahead_chunked") as f:
            assert isinstance(f.cache, caching.ReadAheadChunked)
            assert (
                isinstance(f.cache, caching.ReadAheadChunked)
                or type(f.cache).__name__ == "ReadAheadChunked"
            )


def test_multithreaded_read_chunk_boundary_zb(
    extended_gcsfs, gcs_bucket_mocks, multi_threaded_test_file
):
    """
    Tests concurrent reads that straddle internal buffering chunk boundaries.
    Verifies correct stitching of data from multiple internal requests.
    """
    with gcs_bucket_mocks(
        _MULTI_THREADED_TEST_DATA, bucket_type_val=layouts.ZONAL_HIERARCHICAL
    ) as mocks:
        # Read ranges that straddle _TEST_BLOCK_SIZE boundaries
        read_tasks = [
            (
                extended_gcsfs,
                _MULTI_THREADED_TEST_FILE_PATH,
                _TEST_BLOCK_SIZE_FOR_CHUNK_BOUNDARY - 512,
                1024,
                _TEST_BLOCK_SIZE_FOR_CHUNK_BOUNDARY,
            ),  # Crosses 1MB boundary
            (
                extended_gcsfs,
                _MULTI_THREADED_TEST_FILE_PATH,
                _TEST_BLOCK_SIZE_FOR_CHUNK_BOUNDARY + 512,
                1024,
                _TEST_BLOCK_SIZE_FOR_CHUNK_BOUNDARY,
            ),  # Starts after 1MB boundary
            (
                extended_gcsfs,
                _MULTI_THREADED_TEST_FILE_PATH,
                _TEST_BLOCK_SIZE_FOR_CHUNK_BOUNDARY * 2 - 256,
                512,
                _TEST_BLOCK_SIZE_FOR_CHUNK_BOUNDARY,
            ),  # Crosses 2MB boundary
        ]

        results = run_in_threads(
            _read_range_from_fs, read_tasks, num_threads=len(read_tasks)
        )

        assert (
            results[0]
            == _MULTI_THREADED_TEST_DATA[
                _TEST_BLOCK_SIZE_FOR_CHUNK_BOUNDARY
                - 512 : _TEST_BLOCK_SIZE_FOR_CHUNK_BOUNDARY
                - 512
                + 1024
            ]
        )
        assert (
            results[1]
            == _MULTI_THREADED_TEST_DATA[
                _TEST_BLOCK_SIZE_FOR_CHUNK_BOUNDARY
                + 512 : _TEST_BLOCK_SIZE_FOR_CHUNK_BOUNDARY
                + 512
                + 1024
            ]
        )
        assert (
            results[2]
            == _MULTI_THREADED_TEST_DATA[
                _TEST_BLOCK_SIZE_FOR_CHUNK_BOUNDARY * 2
                - 256 : _TEST_BLOCK_SIZE_FOR_CHUNK_BOUNDARY * 2
                - 256
                + 512
            ]
        )

        if mocks:
            assert mocks["pool_cache_get"].call_count == len(read_tasks)
            assert mocks["downloader"].download_ranges.call_count >= len(read_tasks)
            assert mocks["pool"].close.call_count == len(read_tasks)


def _read_random_range(fs, path, file_size, read_length):
    """Helper function to read a random range from a file."""
    offset = random.randint(0, file_size - read_length)
    with fs.open(path, "rb") as f:
        f.seek(offset)
        return f.read(read_length)


def test_multithreaded_read_high_concurrency_zb(
    extended_gcsfs, gcs_bucket_mocks, multi_threaded_test_file
):
    """
    Tests high-concurrency reads to stress the connection pooling and handling.
    Verifies that many concurrent requests do not lead to crashes or deadlocks.
    """
    with gcs_bucket_mocks(
        _MULTI_THREADED_TEST_DATA, bucket_type_val=layouts.ZONAL_HIERARCHICAL
    ) as mocks:
        read_tasks = [
            (
                extended_gcsfs,
                _MULTI_THREADED_TEST_FILE_PATH,
                _MULTI_THREADED_TEST_DATA_SIZE,
                _READ_LENGTH_CONCURRENCY,
            )
            for _ in range(_NUM_CONCURRENCY_THREADS)
        ]

        results = run_in_threads(
            _read_random_range, read_tasks, num_threads=_NUM_CONCURRENCY_THREADS
        )

        assert len(results) == _NUM_CONCURRENCY_THREADS
        for res in results:
            assert len(res) == _READ_LENGTH_CONCURRENCY
            assert res in _MULTI_THREADED_TEST_DATA  # Ensure the content is valid

        if mocks:
            assert mocks["pool_cache_get"].call_count == _NUM_CONCURRENCY_THREADS
            assert (
                mocks["downloader"].download_ranges.call_count
                >= _NUM_CONCURRENCY_THREADS
            )
            assert mocks["pool"].close.call_count == _NUM_CONCURRENCY_THREADS


def test_multithreaded_read_one_fails_others_survive_zb(
    extended_gcsfs, gcs_bucket_mocks, multi_threaded_test_file
):
    """
    Tests fault tolerance: one thread's read operation fails, but others complete successfully.
    """
    if extended_gcsfs.on_google:
        pytest.skip("Cannot mock failures on real GCS")

    with gcs_bucket_mocks(
        _MULTI_THREADED_TEST_DATA, bucket_type_val=layouts.ZONAL_HIERARCHICAL
    ) as mocks:
        original_download_ranges_side_effect = mocks[
            "downloader"
        ].download_ranges.side_effect

        call_counter = 0
        counter_lock = threading.Lock()

        async def failing_download_ranges_side_effect(read_requests, metadata=None):
            nonlocal call_counter
            with counter_lock:
                current_call_idx = call_counter
                call_counter += 1
            if current_call_idx == 2:  # Make the 3rd call (index 2) fail
                raise DataCorruption(None, "Simulated data corruption for thread 3")

            await original_download_ranges_side_effect(read_requests, metadata=metadata)

        mocks["downloader"].download_ranges.side_effect = (
            failing_download_ranges_side_effect
        )

        read_tasks_args = [
            (extended_gcsfs, _MULTI_THREADED_TEST_FILE_PATH, i * 1024, 1024)
            for i in range(_NUM_FAIL_SURVIVE_THREADS)
        ]

        thread_results = [None] * _NUM_FAIL_SURVIVE_THREADS
        thread_exceptions = [None] * _NUM_FAIL_SURVIVE_THREADS

        def _run_task_and_store_result(task_idx, fs, path, offset, length):
            try:
                thread_results[task_idx] = _read_range_from_fs(fs, path, offset, length)
            except Exception as e:
                thread_exceptions[task_idx] = e

        with ThreadPoolExecutor(max_workers=_NUM_FAIL_SURVIVE_THREADS) as executor:
            futures = [
                executor.submit(_run_task_and_store_result, i, *read_tasks_args[i])
                for i in range(_NUM_FAIL_SURVIVE_THREADS)
            ]
            for future in futures:
                future.result()  # Wait for all threads to complete or for exceptions to be raised

        failed_count = sum(1 for exc in thread_exceptions if exc is not None)
        succeeded_count = sum(1 for exc in thread_exceptions if exc is None)

        assert failed_count == 1, f"Expected 1 failure, got {failed_count}"
        assert succeeded_count == _NUM_FAIL_SURVIVE_THREADS - 1

        failed_thread_idx = next(
            i for i, exc in enumerate(thread_exceptions) if exc is not None
        )

        for i in range(_NUM_FAIL_SURVIVE_THREADS):
            if i == failed_thread_idx:
                assert isinstance(thread_exceptions[i], DataCorruption)
                assert "Simulated data corruption" in str(thread_exceptions[i])
                assert thread_results[i] is None
            else:  # Other threads should have succeeded
                assert thread_exceptions[i] is None
                assert (
                    thread_results[i]
                    == _MULTI_THREADED_TEST_DATA[i * 1024 : i * 1024 + 1024]
                )

        assert mocks["pool_cache_get"].call_count == _NUM_FAIL_SURVIVE_THREADS
        assert (
            mocks["downloader"].download_ranges.call_count >= _NUM_FAIL_SURVIVE_THREADS
        )
        assert mocks["pool"].close.call_count == _NUM_FAIL_SURVIVE_THREADS


# =========================== Zonal Multiprocess Read Tests ===========================
def run_in_processes(func, args_list):
    """Runs a function in multiple processes and collects results."""
    # Use 'spawn' context to avoid deadlocks from libraries that are not fork-safe.
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=len(args_list)) as pool:
        results = pool.starmap(func, args_list)
    return results


def _read_range_and_get_pid(path, offset, length, block_size=None):
    """
    Helper function for multiprocessing tests. Creates a new fs instance
    in the new process and reads a range from a file.
    Returns the data and the process ID.
    """
    fs = ExtendedGcsFileSystem()
    with fs.open(path, "rb", block_size=block_size) as f:
        f.seek(offset)
        data = f.read(length)
    return data, os.getpid()


def test_multiprocess_read_disjoint_ranges_zb(extended_gcsfs, multi_threaded_test_file):
    """
    Tests concurrent reads of disjoint ranges from the same file in different processes.
    """
    if not extended_gcsfs.on_google:
        pytest.skip("Multiprocessing tests require a live GCS backend.")

    read_tasks = [
        (_MULTI_THREADED_TEST_FILE_PATH, 0, 1024),
        (_MULTI_THREADED_TEST_FILE_PATH, 2048, 1024),
        (_MULTI_THREADED_TEST_FILE_PATH, 4096, 1024),
    ]

    results = run_in_processes(_read_range_and_get_pid, read_tasks)

    # Unpack results
    read_data = [res[0] for res in results]
    pids = [res[1] for res in results]

    # Verify data correctness
    assert read_data[0] == _MULTI_THREADED_TEST_DATA[0:1024]
    assert read_data[1] == _MULTI_THREADED_TEST_DATA[2048:3072]
    assert read_data[2] == _MULTI_THREADED_TEST_DATA[4096:5120]

    # Verify that reads happened in different processes
    assert len(set(pids)) == len(read_tasks)
    assert os.getpid() not in pids


def test_multiprocess_read_overlapping_ranges_zb(
    extended_gcsfs, multi_threaded_test_file
):
    """
    Tests concurrent reads of overlapping ranges from the same file in different processes.
    """
    if not extended_gcsfs.on_google:
        pytest.skip("Multiprocessing tests require a live GCS backend.")

    read_tasks = [
        (_MULTI_THREADED_TEST_FILE_PATH, 0, 2048),
        (_MULTI_THREADED_TEST_FILE_PATH, 1024, 2048),  # Overlaps with first
        (_MULTI_THREADED_TEST_FILE_PATH, 0, 2048),  # Identical to first
    ]

    results = run_in_processes(_read_range_and_get_pid, read_tasks)

    # Unpack results
    read_data = [res[0] for res in results]
    pids = [res[1] for res in results]

    # Verify data correctness
    assert read_data[0] == _MULTI_THREADED_TEST_DATA[0:2048]
    assert read_data[1] == _MULTI_THREADED_TEST_DATA[1024:3072]
    assert read_data[2] == _MULTI_THREADED_TEST_DATA[0:2048]

    # Verify that reads happened in different processes
    assert len(set(pids)) == len(read_tasks)
    assert os.getpid() not in pids


def _read_with_passed_fs(fs, path, offset, length):
    """
    Worker that receives an existing FS instance.
    Tests if ExtendedGcsFileSystem can be shared correctly.
    """
    with fs.open(path, "rb") as f:
        f.seek(offset)
        return f.read(length)


def test_multiprocess_shared_fs_zb(extended_gcsfs, multi_threaded_test_file):
    """
    Tests passing the filesystem object itself to child processes.
    """
    if not extended_gcsfs.on_google:
        pytest.skip("Multiprocessing tests require a live GCS backend.")

    # Force initialization of the client/session beforehand
    # to ensure we test handling of active connections
    extended_gcsfs.ls(TEST_ZONAL_BUCKET)

    read_tasks = [
        (extended_gcsfs, _MULTI_THREADED_TEST_FILE_PATH, 0, 100),
        (extended_gcsfs, _MULTI_THREADED_TEST_FILE_PATH, 100, 100),
    ]

    results = run_in_processes(_read_with_passed_fs, read_tasks)

    assert results[0] == _MULTI_THREADED_TEST_DATA[0:100]
    assert results[1] == _MULTI_THREADED_TEST_DATA[100:200]


def _cat_file_worker(fs, path):
    """Simple worker to cat a file."""
    return fs.cat(path)


def test_multiprocess_shared_fs_read_multiple_files_zb(extended_gcsfs, file_path):
    """
    Tests reading completely different files in parallel using same filesystem.
    """
    if not extended_gcsfs.on_google:
        pytest.skip("Multiprocessing tests require a live GCS backend.")

    # Setup: Create 3 distinct files
    files = {
        f"{file_path}_1": b"data_one",
        f"{file_path}_2": b"data_two",
        f"{file_path}_3": b"data_three",
    }

    for path, data in files.items():
        extended_gcsfs.pipe(path, data, finalize_on_close=True)

    # Run list of paths in parallel
    task_args = [(extended_gcsfs, path) for path in files.keys()]
    results = run_in_processes(_cat_file_worker, task_args)

    # Verify we got the correct data for each file
    # Note: Results order matches input order in starmap
    assert results == [b"data_one", b"data_two", b"data_three"]


def test_multiprocess_error_handling_zb(extended_gcsfs):
    """
    Tests that exceptions in child processes are correctly raised in the parent.
    """
    if not extended_gcsfs.on_google:
        pytest.skip("Multiprocessing tests require a live GCS backend.")

    missing_file = f"{TEST_ZONAL_BUCKET}/this_does_not_exist"

    with pytest.raises(FileNotFoundError):
        run_in_processes(_cat_file_worker, [(extended_gcsfs, missing_file)])


# =========================== Zonal Upload Tests ===========================
# Write kwargs and the if_generation_match the caller must pass to init_aaow.
_generation_match_cases = pytest.mark.parametrize(
    "write_kwargs, expected_match",
    [({}, None), ({"mode": "create"}, 0), ({"if_generation_match": "7"}, 7)],
    ids=["default", "create", "if_generation_match"],
)


@pytest.mark.asyncio
@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
@_generation_match_cases
async def test_simple_upload_zonal(
    async_gcs, zonal_write_mocks, file_path, write_kwargs, expected_match
):
    """Test simple_upload for Zonal buckets calls the correct writer methods."""
    if write_kwargs and not zonal_write_mocks:
        pytest.skip("Precondition forwarding is checked with the mocked writer.")
    data = b"test data for simple_upload"
    bucket, object_name, _ = async_gcs.split_path(file_path)

    await simple_upload(
        async_gcs,
        bucket=bucket,
        key=object_name,
        datain=data,
        finalize_on_close=True,  # Finalize on close to make the object immediately readable
        **write_kwargs,
    )
    if zonal_write_mocks:
        zonal_write_mocks["init_aaow"].assert_awaited_once_with(
            async_gcs.grpc_client,
            bucket,
            object_name,
            None,
            None,
            if_generation_match=expected_match,
            storage_class=zonal_write_mocks["storage_class"],
            content_type="application/octet-stream",
        )
        zonal_write_mocks["aaow"].append.assert_awaited_once_with(data)
        zonal_write_mocks["aaow"].close.assert_awaited_once_with(finalize_on_close=True)
    else:
        assert await async_gcs._cat(file_path) == data


@pytest.mark.asyncio
@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
@_generation_match_cases
async def test_initiate_upload_zonal(
    async_gcs, zonal_write_mocks, file_path, write_kwargs, expected_match
):
    """Test initiate_upload for Zonal buckets returns a writer instance."""
    if write_kwargs and not zonal_write_mocks:
        pytest.skip("Precondition forwarding is checked with the mocked writer.")
    bucket, object_name, _ = async_gcs.split_path(file_path)
    writer = await initiate_upload(
        fs=async_gcs, bucket=bucket, key=object_name, **write_kwargs
    )
    if zonal_write_mocks:
        zonal_write_mocks["init_aaow"].assert_awaited_once_with(
            async_gcs.grpc_client,
            bucket,
            object_name,
            None,
            None,
            if_generation_match=expected_match,
            storage_class=zonal_write_mocks["storage_class"],
            content_type="application/octet-stream",
        )
        assert writer is zonal_write_mocks["aaow"]
    else:
        assert isinstance(writer, AsyncAppendableObjectWriter)
        # Close the writer to avoid leaving an open session.
        await writer.close()


@pytest.mark.asyncio
async def test_initiate_and_upload_chunk_zonal(async_gcs, zonal_write_mocks, file_path):
    """Test upload_chunk for Zonal buckets appends data."""
    size_in_bytes = 1024  # 1KB
    data1 = os.urandom(size_in_bytes - 1)
    data2 = os.urandom(size_in_bytes)
    bucket, object_name, _ = async_gcs.split_path(file_path)
    writer = await initiate_upload(fs=async_gcs, bucket=bucket, key=object_name)
    await upload_chunk(
        fs=async_gcs,
        location=writer,
        data=data1,
        offset=0,
        size=2048,
        content_type=None,
    )

    await upload_chunk(
        fs=async_gcs,
        location=writer,
        data=data2,
        offset=0,
        size=2048,
        content_type=None,
    )
    assert writer.offset == (len(data1) + len(data2))
    if zonal_write_mocks:
        assert writer.append.await_args_list == [mock.call(data1), mock.call(data2)]
        writer.close.assert_not_awaited()
    else:
        assert writer._is_stream_open
        # Finalizing is required to be able to read the object instantly
        await writer.close(finalize_on_close=True)
        assert await async_gcs._cat(file_path) == data1 + data2


@pytest.mark.asyncio
async def test_upload_chunk_zonal_final_chunk(async_gcs, zonal_write_mocks, file_path):
    """Test upload_chunk for Zonal buckets finalizes on the last chunk."""

    data = b"final chunk"
    bucket, object_name, _ = async_gcs.split_path(file_path)
    writer = await initiate_upload(fs=async_gcs, bucket=bucket, key=object_name)

    await upload_chunk(
        fs=async_gcs,
        location=writer,
        data=b"",
        offset=0,
        size=len(data),
        content_type=None,
    )  # Try uploading empty chunk
    await upload_chunk(
        fs=async_gcs,
        location=writer,
        data=data,
        offset=0,
        size=len(data),
        content_type=None,
    )  # stream should be closed now

    # The writer detects that (offset + len(data)) >= size, so it automatically
    # closes the stream here. Attempts to write again should fail.
    with pytest.raises(
        ValueError, match="Writer is closed. Please initiate a new upload."
    ):
        await upload_chunk(
            fs=async_gcs,
            location=writer,
            data=b"",
            offset=0,
            size=len(data),
            content_type=None,
        )
    if zonal_write_mocks:
        assert writer.append.await_args_list == [mock.call(b""), mock.call(data)]
        writer.close.assert_awaited_once_with(finalize_on_close=True)
    else:
        assert writer._is_stream_open is False
        assert await async_gcs._cat(file_path) == data


@pytest.mark.asyncio
@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
@_generation_match_cases
async def test_put_file_zonal(
    async_gcs, zonal_write_mocks, file_path, write_kwargs, expected_match
):
    """Test _put_file for Zonal buckets."""
    if write_kwargs and not zonal_write_mocks:
        pytest.skip("Precondition forwarding is checked with the mocked writer.")
    data = b"test data for put_file"
    bucket, object_name, _ = async_gcs.split_path(file_path)
    with tmpfile() as lpath:
        with open(lpath, "wb") as f:
            f.write(data)

        # Finalize on close to make the object immediately readable
        await async_gcs._put_file(
            lpath, file_path, finalize_on_close=True, **write_kwargs
        )

        if zonal_write_mocks:
            grpc_client = await async_gcs._get_grpc_client()
            zonal_write_mocks["init_aaow"].assert_awaited_once_with(
                grpc_client,
                bucket,
                object_name,
                None,
                None,
                if_generation_match=expected_match,
                storage_class=zonal_write_mocks["storage_class"],
                content_type="application/octet-stream",
            )
            zonal_write_mocks["aaow"].append.assert_awaited_once_with(data)

            zonal_write_mocks["aaow"].close.assert_awaited_once_with(
                finalize_on_close=True
            )
        else:
            assert await async_gcs._cat(file_path) == data


@pytest.mark.asyncio
@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
@_generation_match_cases
async def test_pipe_file_zonal(
    async_gcs, zonal_write_mocks, file_path, write_kwargs, expected_match
):
    """Test _pipe_file for Zonal buckets."""
    if write_kwargs and not zonal_write_mocks:
        pytest.skip("Precondition forwarding is checked with the mocked writer.")
    data = b"test data for pipe_file"
    bucket, object_name, _ = async_gcs.split_path(file_path)
    # Finalize on close to make the object immediately readable
    await async_gcs._pipe_file(file_path, data, finalize_on_close=True, **write_kwargs)

    if zonal_write_mocks:
        grpc_client = await async_gcs._get_grpc_client()
        zonal_write_mocks["init_aaow"].assert_awaited_once_with(
            grpc_client,
            bucket,
            object_name,
            None,
            None,
            if_generation_match=expected_match,
            storage_class=zonal_write_mocks["storage_class"],
            content_type="application/octet-stream",
        )
        zonal_write_mocks["aaow"].append.assert_awaited_once_with(data)
        zonal_write_mocks["aaow"].close.assert_awaited_once_with(finalize_on_close=True)
    else:
        assert await async_gcs._cat(file_path) == data


@pytest.mark.parametrize("zonal_write_mocks", RAPID_WRITE_LAYOUTS, indirect=True)
def test_zonal_kms_key_name(extended_gcsfs, zonal_write_mocks, file_path):
    """Zonal writes support kms_key_name when Preconditions is available and fail
    closed otherwise; RCU rapid writes always reject kms_key_name."""
    bucket, key, _ = extended_gcsfs.split_path(file_path)
    layout = extended_gcsfs._sync_lookup_bucket_layout(bucket)
    data = b"cmek-zonal-payload"

    if layout.is_rcu or zb_hns_utils.Preconditions is None:
        with pytest.raises(NotImplementedError, match="kms_key_name"):
            extended_gcsfs.open(
                file_path, "wb", finalize_on_close=True, kms_key_name=TEST_KMS_KEY
            )
        if zonal_write_mocks:
            zonal_write_mocks["init_aaow"].assert_not_called()
        else:
            assert not extended_gcsfs.exists(file_path)
        return

    if zonal_write_mocks:
        with extended_gcsfs.open(
            file_path, "wb", finalize_on_close=True, kms_key_name=TEST_KMS_KEY
        ) as f:
            f.write(data)
        zonal_write_mocks["init_aaow"].assert_awaited_once_with(
            extended_gcsfs.grpc_client,
            bucket,
            key,
            None,
            _DEFAULT_FLUSH_INTERVAL_BYTES,
            if_generation_match=None,
            storage_class=None,
            kms_key_name=TEST_KMS_KEY,
            content_type="application/octet-stream",
        )
    else:
        append_path = f"{file_path}-append"
        plain_path = f"{file_path}-plain"
        try:
            with extended_gcsfs.open(
                file_path, "wb", finalize_on_close=True, kms_key_name=TEST_KMS_KEY
            ) as f:
                f.write(data)
            assert extended_gcsfs.cat(file_path) == data
            assert TEST_KMS_KEY in extended_gcsfs.info(file_path)["kmsKeyName"]

            with extended_gcsfs.open(
                append_path, "ab", finalize_on_close=False, kms_key_name=TEST_KMS_KEY
            ) as f:
                f.write(b"part1-")
            with extended_gcsfs.open(
                append_path, "ab", finalize_on_close=True, kms_key_name=TEST_KMS_KEY
            ) as f:
                f.write(b"part2")
            assert extended_gcsfs.cat(append_path) == b"part1-part2"
            assert TEST_KMS_KEY in extended_gcsfs.info(append_path)["kmsKeyName"]

            with extended_gcsfs.open(plain_path, "wb", finalize_on_close=False) as f:
                f.write(b"plain")
            with pytest.raises(ValueError, match="Cannot append with kms_key_name"):
                with extended_gcsfs.open(
                    plain_path, "ab", kms_key_name=TEST_KMS_KEY
                ) as f:
                    f.write(b"-more")
        finally:
            for p in (file_path, append_path, plain_path):
                with contextlib.suppress(FileNotFoundError):
                    extended_gcsfs.rm_file(p)


@requires_real_gcs
def test_zonal_pipe_file_stores_object_metadata(
    extended_gcsfs, zonal_write_mocks, file_path
):
    """Rapid writes store content_type, metadata and fixed-key metadata, a
    second create-only write fails, and the default content type is stored,
    also for an explicit content_type=None."""
    default_path = f"{file_path}-default"
    none_path = f"{file_path}-none"
    try:
        extended_gcsfs.pipe_file(
            file_path,
            b"metadata-payload",
            mode="create",
            finalize_on_close=True,
            content_type="text/csv",
            metadata={"owner": "team-a"},
            fixed_key_metadata={"content_language": "fr", "cache_control": "no-cache"},
        )
        info = extended_gcsfs.info(file_path)
        assert info["contentType"] == "text/csv"
        assert info["metadata"] == {"owner": "team-a"}
        assert info["contentLanguage"] == "fr"
        assert info["cacheControl"] == "no-cache"
        assert extended_gcsfs.cat(file_path) == b"metadata-payload"

        with pytest.raises(FileExistsError):
            extended_gcsfs.pipe_file(
                file_path, b"second-payload", mode="create", content_type="text/plain"
            )
        assert extended_gcsfs.cat(file_path) == b"metadata-payload"

        extended_gcsfs.pipe_file(
            default_path, b"default-payload", finalize_on_close=True
        )
        info = extended_gcsfs.info(default_path)
        assert info["contentType"] == "application/octet-stream"

        extended_gcsfs.pipe_file(
            none_path, b"none-payload", finalize_on_close=True, content_type=None
        )
        info = extended_gcsfs.info(none_path)
        assert info["contentType"] == "application/octet-stream"
    finally:
        for p in (file_path, default_path, none_path):
            with contextlib.suppress(FileNotFoundError):
                extended_gcsfs.rm_file(p)


def test_get_file_from_zonal_bucket(extended_gcsfs, gcs_bucket_mocks):
    """Test getting a file from a Zonal bucket with mocks."""
    with gcs_bucket_mocks(
        json_data, bucket_type_val=layouts.ZONAL_HIERARCHICAL
    ) as mocks:
        bucket, key, _ = extended_gcsfs.split_path(file_path)

        with tmpfile() as local_f:
            extended_gcsfs.get(file_path, local_f)
            with open(local_f, "rb") as f:
                assert f.read() == json_data
        if mocks:
            mocks["downloader"].download_ranges.assert_awaited()
            mocks["downloader"].close.assert_awaited()


async def create_mrd_side_effect(
    client, bucket, object_name, generation, metadata=None
):
    """Side effect function to create a mocked AsyncMultiRangeDownloader."""
    file_data = files[object_name]

    async def download_side_effect(read_requests, metadata=None):
        for param_offset, param_length, buffer_arg in read_requests:
            if hasattr(buffer_arg, "write"):
                buffer_arg.write(file_data[param_offset : param_offset + param_length])

    downloader = mock.Mock(spec=AsyncMultiRangeDownloader)
    downloader.download_ranges = mock.AsyncMock(side_effect=download_side_effect)
    downloader.persisted_size = len(file_data)
    downloader.close = mock.AsyncMock()
    downloader.bucket_name = "bucket"
    downloader.object_name = object_name
    return downloader


def test_get_list_from_zonal_bucket(extended_gcsfs):
    """Test batch downloading a list of files with mocks."""
    if extended_gcsfs.on_google:
        with tmpfile() as l1, tmpfile() as l2:
            extended_gcsfs.get([file_path, file2_path], [l1, l2])

            with open(l1, "rb") as f:
                assert f.read() == files[file]
            with open(l2, "rb") as f:
                assert f.read() == files[file2]
        return

    mock_create_mrd = mock.AsyncMock(side_effect=create_mrd_side_effect)
    with (
        mock.patch(
            "gcsfs.extended_gcsfs.ExtendedGcsFileSystem._uses_grpc_data_path",
            return_value=True,
        ),
        mock.patch(
            "google.cloud.storage.asyncio."
            "async_multi_range_downloader.AsyncMultiRangeDownloader.create_mrd",
            mock_create_mrd,
        ),
    ):
        with tmpfile() as l1, tmpfile() as l2:
            extended_gcsfs.get([file_path, file2_path], [l1, l2])

            with open(l1, "rb") as f:
                assert f.read() == files[file]
            with open(l2, "rb") as f:
                assert f.read() == files[file2]

    assert mock_create_mrd.call_count == 4


def test_get_directory_from_zonal_bucket(extended_gcsfs):
    """Test getting a directory recursively from a Zonal bucket with mocks."""
    remote_dir = f"{TEST_ZONAL_BUCKET}/test"
    file1 = "test/accounts.1.json"
    file2 = "test/accounts.2.json"
    if extended_gcsfs.on_google:
        with tempdir() as tmp_root:
            # define a path that DOES NOT exist yet
            local_dir = os.path.join(tmp_root, "downloaded_data")

            # This should create 'downloaded_data' AND put files inside it
            extended_gcsfs.get(remote_dir, local_dir, recursive=True)

            # Assert folder was created
            assert os.path.isdir(local_dir)
            with open(os.path.join(local_dir, "accounts.1.json"), "rb") as f:
                assert f.read() == files[file1]
            with open(os.path.join(local_dir, "accounts.2.json"), "rb") as f:
                assert f.read() == files[file2]
        return

    mock_create_mrd = mock.AsyncMock(side_effect=create_mrd_side_effect)

    with (
        mock.patch(
            "gcsfs.extended_gcsfs.ExtendedGcsFileSystem._uses_grpc_data_path",
            return_value=True,
        ),
        mock.patch(
            "google.cloud.storage.asyncio."
            "async_multi_range_downloader.AsyncMultiRangeDownloader.create_mrd",
            mock_create_mrd,
        ),
    ):
        with tempdir() as tmp_root:
            local_dir = os.path.join(tmp_root, "downloaded_data")

            extended_gcsfs.get(remote_dir, local_dir, recursive=True)

            assert os.path.isdir(local_dir)
            with open(os.path.join(local_dir, "accounts.1.json"), "rb") as f:
                assert f.read() == files[file1]
            with open(os.path.join(local_dir, "accounts.2.json"), "rb") as f:
                assert f.read() == files[file2]

    assert mock_create_mrd.call_count == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source_bucket_type, dest_bucket_type, should_fail",
    [
        (layouts.ZONAL_HIERARCHICAL, layouts.ZONAL_HIERARCHICAL, True),
        (layouts.ZONAL_HIERARCHICAL, layouts.STANDARD, True),
        (layouts.STANDARD, layouts.ZONAL_HIERARCHICAL, True),
        (layouts.STANDARD, layouts.STANDARD, False),
    ],
)
async def test_cp_file_not_implemented_error(
    async_gcs, source_bucket_type, dest_bucket_type, should_fail
):
    source_bucket = TEST_ZONAL_BUCKET if source_bucket_type.is_zonal else TEST_BUCKET
    dest_bucket = TEST_ZONAL_BUCKET if dest_bucket_type.is_zonal else TEST_BUCKET
    """
    Tests _cp_file behavior for combinations of Zonal and Standard buckets.
    """
    if is_real_gcs() and not await async_gcs._is_zonal_bucket(TEST_ZONAL_BUCKET):
        pytest.skip("_cp_file NotImplementedError only applies to Zonal buckets")

    short_uuid = str(uuid.uuid4())[:8]
    source_path = f"{source_bucket}/source_{short_uuid}"
    dest_path = f"{dest_bucket}/dest_{short_uuid}"

    # Source file needs to exist for last case when super method is called for standard buckets
    if is_real_gcs():
        await async_gcs._pipe_file(source_path, b"test data", finalize_on_close=True)

    async def mock_is_zonal(bucket):
        return bucket == TEST_ZONAL_BUCKET

    is_zonal_patch_cm = (
        mock.patch.object(async_gcs, "_is_zonal_bucket", side_effect=mock_is_zonal)
        if not is_real_gcs()
        else contextlib.nullcontext()
    )

    with is_zonal_patch_cm:
        if should_fail:
            with pytest.raises(
                NotImplementedError,
                match=(
                    r"Server-side copy involving Zonal buckets is not supported. "
                    r"Zonal objects do not support rewrite."
                ),
            ):
                await async_gcs._cp_file(source_path, dest_path)
        else:  # Standard -> Standard
            if is_real_gcs():
                await async_gcs._cp_file(source_path, dest_path)
                assert await async_gcs._cat(dest_path) == b"test data"
            else:
                with mock.patch(
                    "gcsfs.core.GCSFileSystem._cp_file", new_callable=mock.AsyncMock
                ) as mock_super_cp:
                    await async_gcs._cp_file(source_path, dest_path)
                    mock_super_cp.assert_awaited_once()


def test_read_block_zb(extended_gcsfs, gcs_bucket_mocks, subtests):
    for param in read_block_params:
        with subtests.test(id=param.id):
            offset, length, delimiter, expected_data = param.values
            path = file_path

            with gcs_bucket_mocks(
                json_data, bucket_type_val=layouts.ZONAL_HIERARCHICAL
            ) as mocks:
                result = extended_gcsfs.read_block(path, offset, length, delimiter)

                assert result == expected_data

                if mocks:
                    mocks["sync_lookup_bucket_layout"].assert_called_once_with(
                        TEST_ZONAL_BUCKET
                    )

                    if expected_data:
                        call_args_list = mocks[
                            "downloader"
                        ].download_ranges.await_args_list
                        assert call_args_list, "download_ranges was not called"

                        # Aggregate all the ranges passed across concurrent calls
                        actual_ranges = []
                        for call in call_args_list:
                            actual_ranges.extend(call[0][0])

                        if delimiter:
                            # fsspec dynamically calculates read block offsets when hunting
                            # for delimiters. We just assert that it requested ranges.
                            assert len(actual_ranges) >= 1
                        else:
                            assert len(actual_ranges) >= 1
                            actual_offsets = sorted(
                                range_[0] for range_ in actual_ranges
                            )
                            expected_offsets = [offset]
                            if len(actual_ranges) == 2:
                                expected_offsets.append(offset + length)
                            assert actual_offsets == expected_offsets
                    else:
                        mocks["downloader"].download_ranges.assert_not_called()


def test_mrd_stream_cleanup(extended_gcsfs, gcs_bucket_mocks):
    """
    Tests that mrd stream is properly closed during file lifecycle.
    """
    with gcs_bucket_mocks(
        json_data, bucket_type_val=layouts.ZONAL_HIERARCHICAL
    ) as mocks:
        if not extended_gcsfs.on_google:

            def close_side_effect():
                mocks["downloader"].is_stream_open = False

            mocks["downloader"].close.side_effect = close_side_effect

        with extended_gcsfs.open(file_path, "rb") as f:
            # Triggering a read ensures the internal pool/mrd is used
            f.read()
            assert not f.closed

        assert f.closed
        if mocks and not extended_gcsfs.on_google:
            # Verify the downloader was properly shut down by the MRDPool context manager
            mocks["downloader"].close.assert_awaited()


def _mrd_pool_with_downloads(chunk_type=bytes):
    mock_pool = mock.AsyncMock(spec=MRDPool)
    mock_mrd = mock.AsyncMock(spec=AsyncMultiRangeDownloader)
    mock_mrd.object_name = "test_object"
    mock_pool.get_mrd.return_value.__aenter__.return_value = mock_mrd

    async def fake_download(ranges, metadata=None):
        for offset, length, buf in ranges:
            buf.write(chunk_type(b"A" * length))

    mock_mrd.download_ranges.side_effect = fake_download
    return mock_pool, mock_mrd


@pytest.mark.asyncio
@pytest.mark.parametrize("chunk_type", [bytes, memoryview], ids=["bytes", "memoryview"])
async def test_concurrent_mrd_fetch_success(extended_gcsfs, monkeypatch, chunk_type):
    """Tests that _concurrent_mrd_fetch successfully downloads and stitches chunks.

    The SDK's zero-copy read path hands chunks over as memoryview objects.
    """
    monkeypatch.setattr(extended_gcsfs, "MIN_CHUNK_SIZE_FOR_CONCURRENCY", 1)
    mock_pool, mock_mrd = _mrd_pool_with_downloads(chunk_type)

    result = await extended_gcsfs._concurrent_mrd_fetch(
        offset=0, length=4, concurrency=4, mrd_or_pool=mock_pool
    )

    assert result == b"A" * 4
    assert mock_mrd.download_ranges.call_count == 4


@pytest.mark.asyncio
async def test_concurrent_mrd_fetch_caps_tasks(extended_gcsfs, monkeypatch):
    """Tests that _concurrent_mrd_fetch caps concurrency to the number of chunks."""
    monkeypatch.setattr(extended_gcsfs, "MIN_CHUNK_SIZE_FOR_CONCURRENCY", 5)
    mock_pool, mock_mrd = _mrd_pool_with_downloads()

    result = await extended_gcsfs._concurrent_mrd_fetch(
        offset=0, length=20, concurrency=1000, mrd_or_pool=mock_pool
    )

    assert result == b"A" * 20
    assert mock_mrd.download_ranges.call_count == 4
    assert [
        call.args[0][0][:2] for call in mock_mrd.download_ranges.call_args_list
    ] == [(0, 5), (5, 5), (10, 5), (15, 5)]


@pytest.mark.asyncio
async def test_concurrent_mrd_fetch_exception_masking(extended_gcsfs, monkeypatch):
    """
    Tests that original exceptions in concurrent fetches are not masked by BufferErrors.
    """
    monkeypatch.setattr(extended_gcsfs, "MIN_CHUNK_SIZE_FOR_CONCURRENCY", 1)
    mock_pool = mock.AsyncMock(spec=MRDPool)
    mock_mrd = mock.AsyncMock(spec=AsyncMultiRangeDownloader)
    mock_mrd.object_name = "test_object"

    mock_pool.get_mrd.return_value.__aenter__.return_value = mock_mrd

    call_count = 0

    async def failing_download(ranges, metadata=None):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise DataCorruption(None, "Simulated Network Drop")
        for offset, length, buf in ranges:
            buf.write(b"A" * length)

    mock_mrd.download_ranges.side_effect = failing_download

    with pytest.raises(DataCorruption, match="Simulated Network Drop"):
        await extended_gcsfs._concurrent_mrd_fetch(
            offset=0, length=4, concurrency=4, mrd_or_pool=mock_pool
        )


@pytest.mark.asyncio
async def test_get_mrd_from_pool_or_mrd_with_pool():
    """Tests yielding an MRD when an MRDPool is provided."""
    mock_mrd = mock.AsyncMock(spec=AsyncMultiRangeDownloader)
    mock_pool = mock.AsyncMock(spec=MRDPool)
    # Set up the context manager mock return value for get_mrd()
    mock_pool.get_mrd.return_value.__aenter__.return_value = mock_mrd

    async with _get_mrd_from_pool_or_mrd(mock_pool) as mrd:
        assert mrd is mock_mrd

    mock_pool.get_mrd.assert_called_once()


@pytest.mark.asyncio
async def test_get_mrd_from_pool_or_mrd_with_mrd():
    """Tests yielding the MRD directly when a single AsyncMultiRangeDownloader is provided."""
    mock_mrd = mock.AsyncMock(spec=AsyncMultiRangeDownloader)

    async with _get_mrd_from_pool_or_mrd(mock_mrd) as mrd:
        assert mrd is mock_mrd


@pytest.mark.asyncio
async def test_get_mrd_from_pool_or_mrd_invalid_type():
    """Tests that a TypeError is raised when an unsupported type is passed."""
    with pytest.raises(
        TypeError, match="Expected MRDPool or AsyncMultiRangeDownloader"
    ):
        async with _get_mrd_from_pool_or_mrd("invalid_string_type") as _:
            pass


@pytest.mark.asyncio
async def test_get_mrd_size_with_pool():
    """Tests extracting persisted_size from an MRDPool."""
    mock_mrd = mock.AsyncMock(spec=AsyncMultiRangeDownloader)
    mock_mrd.persisted_size = 1024

    mock_pool = mock.AsyncMock(spec=MRDPool)
    mock_pool.get_mrd.return_value.__aenter__.return_value = mock_mrd

    size = await _get_mrd_size(mock_pool)
    assert size == 1024


@pytest.mark.asyncio
async def test_get_mrd_size_with_mrd():
    """Tests extracting persisted_size directly from an AsyncMultiRangeDownloader."""
    mock_mrd = mock.AsyncMock(spec=AsyncMultiRangeDownloader)
    mock_mrd.persisted_size = 2048

    size = await _get_mrd_size(mock_mrd)
    assert size == 2048


@pytest.mark.asyncio
async def test_fetch_range_split_out_of_bounds(extended_gcsfs):
    """Tests that _fetch_range_split raises an error if requested chunks exceed file size."""
    with mock.patch.object(
        extended_gcsfs, "_info", new_callable=mock.AsyncMock
    ) as mock_info:
        mock_info.return_value = {"size": 100}

        # Requesting 20 bytes starting at offset 90 exceeds the 100 byte file size
        with pytest.raises(RuntimeError, match="Request not satisfiable"):
            await extended_gcsfs._fetch_range_split(
                "bucket/obj", start=90, chunk_lengths=[20], concurrency=1
            )


@pytest.mark.asyncio
async def test_fetch_range_split_concurrent_success(extended_gcsfs):
    """Tests MRDPool creation, cleanup, and concurrent _cat_file dispatching."""
    mock_pool = mock.AsyncMock()
    extended_gcsfs._mrd_pool_cache.get = mock.AsyncMock(return_value=mock_pool)

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            mock.patch.object(extended_gcsfs, "_info", return_value={"size": 100})
        )

        mock_cat = stack.enter_context(
            mock.patch.object(extended_gcsfs, "_cat_file", new_callable=mock.AsyncMock)
        )
        mock_cat.side_effect = [b"chunk1", b"chunk2"]

        # Fetch two chunks: 5 bytes and 15 bytes, starting at offset 10
        result = await extended_gcsfs._fetch_range_split(
            "bucket/obj", start=10, chunk_lengths=[5, 15], concurrency=4
        )

        assert result == [b"chunk1", b"chunk2"]

        # Pool should be closed safely
        mock_pool.close.assert_awaited_once()

        # Verify _cat_file was called for each chunk with the correct bounds
        assert mock_cat.call_count == 2

        call_1_kwargs = mock_cat.call_args_list[0].kwargs
        assert call_1_kwargs["start"] == 10
        assert call_1_kwargs["end"] == 15
        assert call_1_kwargs["concurrency"] == 1  # Ensures we don't nest thread pools

        call_2_kwargs = mock_cat.call_args_list[1].kwargs
        assert call_2_kwargs["start"] == 15
        assert call_2_kwargs["end"] == 30
        assert call_2_kwargs["concurrency"] == 3


@pytest.mark.asyncio
async def test_fetch_range_split_concurrent_exception(extended_gcsfs):
    """Tests that exceptions in the concurrent tasks bubble up correctly."""
    mock_pool = mock.AsyncMock()
    extended_gcsfs._mrd_pool_cache.get = mock.AsyncMock(return_value=mock_pool)

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            mock.patch.object(extended_gcsfs, "_info", return_value={"size": 100})
        )

        mock_cat = stack.enter_context(
            mock.patch.object(extended_gcsfs, "_cat_file", new_callable=mock.AsyncMock)
        )

        # Simulate a crash on one of the chunks
        mock_cat.side_effect = [b"chunk1", DataCorruption(None, "Task failed")]

        with pytest.raises(DataCorruption, match="Task failed"):
            await extended_gcsfs._fetch_range_split(
                "bucket/obj", start=10, chunk_lengths=[5, 15], concurrency=4
            )

        # Pool must still be closed even if gathering the tasks raises an exception
        mock_pool.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_cat_file_zero_length_read(extended_gcsfs):
    """Tests that _cat_file returns empty bytes and cleans up if length resolves to 0."""
    mock_pool = mock.AsyncMock()
    extended_gcsfs._mrd_pool_cache.get = mock.AsyncMock(return_value=mock_pool)

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            mock.patch.object(extended_gcsfs, "_uses_grpc_data_path", return_value=True)
        )
        stack.enter_context(
            mock.patch("gcsfs.extended_gcsfs._get_mrd_size", return_value=100)
        )

        stack.enter_context(
            mock.patch.object(
                extended_gcsfs,
                "_process_limits_to_offset_and_length",
                return_value=(50, 0),  # Offset 50, Length 0
            )
        )
        mock_concurrent_fetch = stack.enter_context(
            mock.patch.object(
                extended_gcsfs, "_concurrent_mrd_fetch", new_callable=mock.AsyncMock
            )
        )

        result = await extended_gcsfs._cat_file("bucket/obj", start=50, end=50)

        assert result == b""

        # It should exit early before fetching anything
        mock_concurrent_fetch.assert_not_awaited()

        # Pool should still be closed safely
        mock_pool.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_cat_file_delegates_resolved_range_to_mrd_fetch(
    extended_gcsfs, monkeypatch
):
    """Tests that _cat_file delegates the resolved range to the concurrent fetcher."""
    monkeypatch.setattr(extended_gcsfs, "MIN_CHUNK_SIZE_FOR_CONCURRENCY", 1000)
    mock_pool = mock.AsyncMock()
    extended_gcsfs._mrd_pool_cache.get = mock.AsyncMock(return_value=mock_pool)

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            mock.patch.object(extended_gcsfs, "_uses_grpc_data_path", return_value=True)
        )
        stack.enter_context(
            mock.patch("gcsfs.extended_gcsfs._get_mrd_size", return_value=5000)
        )

        # Length 500 is less than threshold 1000
        stack.enter_context(
            mock.patch.object(
                extended_gcsfs,
                "_process_limits_to_offset_and_length",
                return_value=(0, 500),
            )
        )
        mock_concurrent_fetch = stack.enter_context(
            mock.patch.object(
                extended_gcsfs, "_concurrent_mrd_fetch", new_callable=mock.AsyncMock
            )
        )
        mock_concurrent_fetch.return_value = b"data"

        await extended_gcsfs._cat_file(
            "bucket/obj", concurrency=4, cache_type="readahead"
        )

        mock_concurrent_fetch.assert_awaited_once_with(
            0,
            500,
            4,
            mock_pool,
        )


@pytest.mark.asyncio
async def test_concurrent_mrd_fetch_base_exception_cancellation(
    extended_gcsfs, monkeypatch
):
    """Tests that pending tasks are cancelled if a BaseException occurs."""
    monkeypatch.setattr(extended_gcsfs, "MIN_CHUNK_SIZE_FOR_CONCURRENCY", 1)
    mock_pool = mock.AsyncMock(spec=MRDPool)

    # Create fake tasks to track cancellation
    mock_task1 = mock.Mock(spec=asyncio.Task)
    mock_task1.done.return_value = False  # Pending, should be cancelled

    mock_task2 = mock.Mock(spec=asyncio.Task)
    mock_task2.done.return_value = True  # Finished, should NOT be cancelled
    task_mocks = iter([mock_task1, mock_task2])

    def fake_create_task(coro):
        coro.close()
        return next(task_mocks)

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            mock.patch("asyncio.create_task", side_effect=fake_create_task)
        )
        mock_gather = stack.enter_context(
            mock.patch("asyncio.gather", new_callable=mock.AsyncMock)
        )
        # Force the BaseException path
        mock_gather.side_effect = KeyboardInterrupt()

        with pytest.raises(KeyboardInterrupt):
            await extended_gcsfs._concurrent_mrd_fetch(
                offset=0, length=2, concurrency=2, mrd_or_pool=mock_pool
            )

        # Assert exactly the logic: if not t.done(): t.cancel()
        mock_task1.cancel.assert_called_once()
        mock_task2.cancel.assert_not_called()


@pytest.mark.asyncio
async def test_concurrent_mrd_fetch_buffer_error_surfaced(extended_gcsfs):
    """Tests that BufferError is surfaced if tasks succeed but buffers are underfilled."""
    mock_pool = mock.AsyncMock(spec=MRDPool)
    mock_mrd = mock.AsyncMock(spec=AsyncMultiRangeDownloader)
    mock_mrd.object_name = "test_object"
    mock_pool.get_mrd.return_value.__aenter__.return_value = mock_mrd

    async def underfilling_download(ranges, metadata=None):
        for offset, length, buf in ranges:
            # We intentionally write 1 byte LESS than requested.
            # This causes no exception during the gather block (has_error = False),
            # but triggers a BufferError when buf.close() is called.
            buf.write(b"A" * (length - 1))

    mock_mrd.download_ranges.side_effect = underfilling_download

    # We expect the BufferError to be raised up to the caller
    with pytest.raises(BufferError, match="Buffer contains uninitialized data"):
        await extended_gcsfs._concurrent_mrd_fetch(
            offset=0, length=1024, concurrency=1, mrd_or_pool=mock_pool
        )


@pytest.mark.asyncio
async def test_cat_file_non_zonal_fallback(extended_gcsfs):
    """Tests that _cat_file delegates to the parent class for non-zonal buckets."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            mock.patch.object(
                extended_gcsfs, "_uses_grpc_data_path", return_value=False
            )
        )
        mock_super_cat = stack.enter_context(
            mock.patch(
                "gcsfs.core.GCSFileSystem._cat_file", new_callable=mock.AsyncMock
            )
        )
        mock_super_cat.return_value = b"standard_bucket_data"

        # Call with arbitrary arguments
        result = await extended_gcsfs._cat_file(
            "standard_bucket/obj", start=10, end=20, concurrency=2, custom_arg="val"
        )

        # Assert data matches superclass return value
        assert result == b"standard_bucket_data"

        # Assert the super method was given the exact arguments
        mock_super_cat.assert_awaited_once_with(
            "standard_bucket/obj", start=10, end=20, concurrency=2, custom_arg="val"
        )


def test_extended_gcsfs_garbage_collection():
    import gc
    import weakref

    fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
    ref = weakref.ref(fs)

    del fs
    gc.collect()

    assert ref() is None


def test_generation_pinned_reads_after_overwrite_zb(extended_gcsfs, tmp_path):
    """Pinned generation= reads return live version and raise FileNotFoundError on overwritten version."""
    if not extended_gcsfs.on_google:
        pytest.skip("Generation overwrite test requires a live GCS backend.")

    target = f"{TEST_ZONAL_BUCKET}/zonal/test/gen_overwrite_{uuid.uuid4().hex}"
    v1 = b"v1-initial-payload"
    v2 = b"v2-overwritten-longer-payload"
    try:
        extended_gcsfs.pipe_file(target, v1, finalize_on_close=True)
        gen1 = extended_gcsfs.info(target)["generation"]
        assert extended_gcsfs.cat_file(target, generation=gen1) == v1

        extended_gcsfs.pipe_file(target, v2, finalize_on_close=True)
        gen2 = extended_gcsfs.info(target)["generation"]
        assert gen2 != gen1

        assert extended_gcsfs.cat_file(target, generation=gen2) == v2
        assert extended_gcsfs.cat_ranges([target], [0], [10], generation=gen2) == [
            v2[:10]
        ]
        lpath = tmp_path / "gen2.bin"
        extended_gcsfs.get_file(target, str(lpath), generation=gen2)
        assert lpath.read_bytes() == v2

        with pytest.raises(FileNotFoundError):
            extended_gcsfs.cat_file(target, generation=gen1)
        err_res = extended_gcsfs.cat_ranges([target], [0], [5], generation=gen1)
        assert len(err_res) == 1 and isinstance(err_res[0], FileNotFoundError)
        with pytest.raises(FileNotFoundError):
            extended_gcsfs.cat_ranges(
                [target], [0], [5], on_error="raise", generation=gen1
            )
        with pytest.raises(FileNotFoundError):
            extended_gcsfs.get_file(target, str(tmp_path / "gen1.bin"), generation=gen1)
    finally:
        with contextlib.suppress(FileNotFoundError):
            extended_gcsfs.rm_file(target)


@pytest.mark.asyncio
async def test_anon_grpc_client_tls_reaches_real_gcs():
    """Anonymous gRPC calls to GCS must complete TLS and receive a GCS API error."""
    if not is_real_gcs():
        pytest.skip("Requires live GCS endpoint")

    fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
    try:
        client = await fs._get_grpc_client()
        nonexistent_bucket = f"gcsfs-anon-tls-check-{uuid.uuid4().hex}"
        with pytest.raises(
            api_exceptions.NotFound,
            match="The specified bucket does not exist",
        ):
            await asyncio.wait_for(
                client.get_object(nonexistent_bucket, "obj"),
                timeout=15.0,
            )
    finally:
        await fs._close_resources()
