"""
This module contains unit tests for the ExtendedGcsFileSystem, focusing on
Hierarchical Namespace (HNS) enabled features.

These tests are designed to run with mocked GCS backends to isolate and verify
the logic within the filesystem extension without making real API calls.

Test placement: keep HNS-specific ExtendedGcsFileSystem tests here. Standard
filesystem behavior belongs in test_core.py, pure dircache strategy tests belong
in test_dircache.py, and zonal-specific filesystem routing belongs in
test_zonal.py or test_zonal_file.py.
"""

import asyncio
import contextlib
import logging
import os
import sys
import uuid
from unittest import mock

import fsspec
import pytest
from fsspec.asyn import FSTimeoutError
from google.api_core import exceptions as api_exceptions
from google.auth.credentials import AnonymousCredentials
from google.cloud import storage_control_v2
from google.oauth2.credentials import Credentials
from google.rpc import code_pb2

from gcsfs import core as gcsfs_core
from gcsfs.credentials import GoogleCredentials
from gcsfs.extended_gcsfs import (
    DEFAULT_HNS_RM_CONCURRENCY,
    BucketLayout,
    CachingTier,
    ExtendedGcsFileSystem,
    NamespaceLayout,
    StorageClass,
    _classify_layout_error,
    _LayoutLookupOutcome,
)
from gcsfs.poller import _BACKGROUND_TASKS
from gcsfs.retry import DEFAULT_RETRY_CONFIG, HttpError
from gcsfs.tests import layouts
from gcsfs.tests.conftest import requires_hns
from gcsfs.tests.lro_fakes import operation_pb
from gcsfs.tests.settings import TEST_HNS_BUCKET
from gcsfs.tests.utils import is_real_gcs

pytestmark = [requires_hns]

FIXED_UUID = uuid.UUID("00000000-0000-0000-0000-000000000000")
FIXED_REQUEST_ID = str(FIXED_UUID)


def get_mock_folder(folder_path):
    """Helper to create a mock folder object from the Storage Control API."""
    mock_folder = mock.Mock()
    mock_folder.name = f"projects/_/buckets/{TEST_HNS_BUCKET}/folders/{folder_path}"
    return mock_folder


async def _mixed_bucket_layout(bucket):
    """Bucket-layout lookup used by the mixed flat/HNS ``rm`` tests."""
    return {
        "flat-bucket": layouts.STANDARD,
        "hns-bucket": layouts.STANDARD_HIERARCHICAL,
    }.get(bucket, BucketLayout.UNKNOWN)


class AsyncIter:
    """A helper class to simulate an async iterator from a list."""

    def __init__(self, items):
        self._items = items

    async def __aiter__(self):
        for item in self._items:
            yield item


@pytest.fixture
def gcs_hns_mocks():
    """A factory fixture for mocking bucket functionality for HNS tests."""

    @contextlib.contextmanager
    def _gcs_hns_mocks_factory(bucket_type_val, gcsfs):
        """Creates mocks for a given file content and bucket layout."""

        patch_target_lookup_bucket_layout = (
            "gcsfs.extended_gcsfs.ExtendedGcsFileSystem._lookup_bucket_layout"
        )
        patch_target_sync_lookup_bucket_layout = (
            "gcsfs.extended_gcsfs.ExtendedGcsFileSystem._sync_lookup_bucket_layout"
        )
        patch_target_super_mv = "gcsfs.core.GCSFileSystem._mv"
        patch_target_super_mkdir = "gcsfs.core.GCSFileSystem._mkdir"
        patch_target_super_makedirs = "gcsfs.core.GCSFileSystem._makedirs"
        patch_target_super_rmdir = "gcsfs.core.GCSFileSystem._rmdir"
        patch_target_super_find = "gcsfs.core.GCSFileSystem._find"
        patch_target_super_rm = "gcsfs.core.GCSFileSystem._rm"

        # Mock the async rename_folder method on the storage_control_client
        mock_rename_folder = mock.AsyncMock()
        mock_control_client_instance = mock.AsyncMock()
        mock_control_client_instance.list_folders = mock.AsyncMock()
        mock_control_client_instance.rename_folder = mock_rename_folder

        with (
            mock.patch(
                patch_target_lookup_bucket_layout, new_callable=mock.AsyncMock
            ) as mock_async_lookup_bucket_layout,
            mock.patch(
                patch_target_sync_lookup_bucket_layout
            ) as mock_sync_lookup_bucket_layout,
            mock.patch(
                "gcsfs.core.GCSFileSystem._info", new_callable=mock.AsyncMock
            ) as mock_info,
            mock.patch.object(
                gcsfs, "_storage_control_client", mock_control_client_instance
            ),
            mock.patch(
                patch_target_super_mv, new_callable=mock.AsyncMock
            ) as mock_super_mv,
            mock.patch(
                patch_target_super_mkdir, new_callable=mock.AsyncMock
            ) as mock_super_mkdir,
            mock.patch(
                patch_target_super_makedirs, new_callable=mock.AsyncMock
            ) as mock_super_makedirs,
            mock.patch(
                patch_target_super_rmdir, new_callable=mock.AsyncMock
            ) as mock_super_rmdir,
            mock.patch(
                patch_target_super_find, new_callable=mock.AsyncMock
            ) as mock_super_find,
            mock.patch(
                patch_target_super_rm, new_callable=mock.AsyncMock
            ) as mock_super_rm,
            mock.patch("gcsfs.extended_gcsfs.uuid.uuid4", return_value=FIXED_UUID),
            # Listings cache the layout they look up; dircache updates after a
            # move or delete read only that cached layout.
            mock.patch.dict(
                gcsfs._storage_layout_cache, {TEST_HNS_BUCKET: bucket_type_val}
            ),
        ):
            mock_async_lookup_bucket_layout.return_value = bucket_type_val
            mock_sync_lookup_bucket_layout.return_value = bucket_type_val
            mocks = {
                "async_lookup_bucket_layout": mock_async_lookup_bucket_layout,
                "sync_lookup_bucket_layout": mock_sync_lookup_bucket_layout,
                "info": mock_info,
                "control_client": mock_control_client_instance,
                "super_mv": mock_super_mv,
                "super_mkdir": mock_super_mkdir,
                "super_makedirs": mock_super_makedirs,
                "super_rmdir": mock_super_rmdir,
                "super_find": mock_super_find,
                "super_rm": mock_super_rm,
            }
            yield mocks

    return _gcs_hns_mocks_factory


class TestExtendedGcsFileSystemMv:
    """Unit tests for the _mv method in ExtendedGcsFileSystem."""

    def _get_rename_folder_request(self, path1, path2):
        """Constructs a RenameFolderRequest for testing."""
        path1_key = path1.split("/", 1)[1]
        path2_key = path2.split("/", 1)[1]
        return storage_control_v2.RenameFolderRequest(
            name=f"projects/_/buckets/{TEST_HNS_BUCKET}/folders/{path1_key}",
            destination_folder_id=path2_key,
            request_id=FIXED_REQUEST_ID,
        )

    rename_success_params = [
        pytest.param("old_dir", "new_dir", id="simple_rename_at_root"),
        pytest.param(
            "nested/old_dir",
            "nested/new_dir",
            id="rename_within_nested_dir",
        ),
    ]

    @pytest.mark.parametrize("path1, path2", rename_success_params)
    def test_hns_folder_rename_success(self, gcs_hns, gcs_hns_mocks, path1, path2):
        """Test successful HNS folder rename."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/{path1}"
        path2 = f"{TEST_HNS_BUCKET}/{path2}"

        # Setup a more complex directory structure
        file_in_root = f"{path1}/file1.txt"
        nested_file = f"{path1}/sub_dir/file2.txt"

        gcsfs.touch(file_in_root)
        gcsfs.touch(nested_file)

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            # Configure mocks
            # 1. First _info call in _mv on path1 should succeed.
            # 2. _info call in exists(path1) after mv should fail.
            # 3. _info call in exists(path2) after mv should succeed.
            # 4. _info call in exists(path2/file1.txt) after mv should succeed.
            # 5. _info call in exists(path2/sub_dir/file2.txt) after mv should succeed.
            mocks["info"].side_effect = [
                {"type": "directory", "name": path1},
                FileNotFoundError(path1),
                {"type": "directory", "name": path2},
                {"type": "file", "name": f"{path2}/file1.txt"},
                {"type": "file", "name": f"{path2}/sub_dir/file2.txt"},
            ]

            gcsfs.mv(path1, path2)

            # Verify that the old path no longer exist
            assert not gcsfs.exists(path1)

            # Verify that the new paths exist
            assert gcsfs.exists(path2)
            assert gcsfs.exists(f"{path2}/file1.txt")
            assert gcsfs.exists(f"{path2}/sub_dir/file2.txt")

            mocks["async_lookup_bucket_layout"].assert_called_once_with(TEST_HNS_BUCKET)
            # Verify the sequence of _info calls for mv and exists checks.
            expected_info_calls = [
                mock.call(path1),  # from mv
                mock.call(path1),  # from exists(path1)
                mock.call(path2),  # from exists(path2)
                mock.call(f"{path2}/file1.txt"),  # from exists(path2/file1.txt)
                mock.call(
                    f"{path2}/sub_dir/file2.txt"
                ),  # from exists(path2/sub_dir/file2.txt)
            ]
            mocks["info"].assert_has_awaits(expected_info_calls)

            expected_request = self._get_rename_folder_request(path1, path2)
            mocks["control_client"].rename_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )
            # Verify that the operation result was awaited
            mocks[
                "control_client"
            ].rename_folder.return_value.result.assert_awaited_once()
            mocks["super_mv"].assert_not_called()

    def test_hns_folder_rename_with_explicit_slash(self, gcs_hns, gcs_hns_mocks):
        source = f"{TEST_HNS_BUCKET}/shared"
        destination = f"{TEST_HNS_BUCKET}/destination"

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcs_hns) as mocks,
            mock.patch.object(
                gcs_hns, "_mv_file", new_callable=mock.AsyncMock
            ) as move_file,
        ):
            mocks["info"].return_value = {"type": "file", "name": source}

            gcs_hns.mv(f"{source}/", destination)

            client = mocks["control_client"]
            client.get_folder.assert_awaited_once()
            assert client.get_folder.await_args.kwargs["request"].name.endswith(
                "/folders/shared"
            )
            client.rename_folder.assert_awaited_once_with(
                request=self._get_rename_folder_request(source, destination),
                retry=mock.ANY,
                timeout=mock.ANY,
            )
            move_file.assert_not_awaited()

    def test_hns_folder_rename_with_protocol(self, gcs_hns, gcs_hns_mocks):
        """Test successful HNS folder rename when paths include the protocol."""
        gcsfs = gcs_hns
        path1_no_proto = f"{TEST_HNS_BUCKET}/old_dir_proto"
        path2_no_proto = f"{TEST_HNS_BUCKET}/new_dir_proto"
        path1 = f"gs://{path1_no_proto}"
        path2 = f"gs://{path2_no_proto}"

        file_in_root = f"{path1}/file1.txt"
        gcsfs.touch(file_in_root)

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            # The paths passed to info will be stripped of protocol
            mocks["info"].side_effect = [
                {"type": "directory", "name": path1},
                FileNotFoundError(path1),
                {"type": "directory", "name": path2},
            ]

            gcsfs.mv(path1, path2)

            assert not gcsfs.exists(path1)
            assert gcsfs.exists(path2)

            mocks["async_lookup_bucket_layout"].assert_called_once_with(TEST_HNS_BUCKET)
            expected_info_calls = [
                mock.call(path1),  # from _mv
                mock.call(path1),  # from exists(path1)
                mock.call(path2),  # from exists(path2)
            ]
            mocks["info"].assert_has_awaits(expected_info_calls)
            expected_request = self._get_rename_folder_request(
                path1_no_proto, path2_no_proto
            )
            mocks["control_client"].rename_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )
            # Verify that the operation result was awaited
            mocks[
                "control_client"
            ].rename_folder.return_value.result.assert_awaited_once()
            mocks["super_mv"].assert_not_called()

    def test_hns_empty_folder_rename_success(self, gcs_hns, gcs_hns_mocks):
        """Test successful HNS rename of an empty folder."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/empty_old_dir"
        path2 = f"{TEST_HNS_BUCKET}/empty_new_dir"

        gcsfs.mkdir(path1)

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            # Configure mocks for the sequence of calls
            mocks["info"].side_effect = [
                {"type": "directory", "name": path1},  # _mv check
                FileNotFoundError(path1),  # exists(path1) after move
                {"type": "directory", "name": path2},  # exists(path2) after move
            ]

            gcsfs.mv(path1, path2)

            assert not gcsfs.exists(path1)
            assert gcsfs.exists(path2)

            mocks["async_lookup_bucket_layout"].assert_called_once_with(TEST_HNS_BUCKET)
            expected_info_calls = [
                mock.call(path1),  # from _mv
                mock.call(path1),  # from exists(path1)
                mock.call(path2),  # from exists(path2)
            ]
            mocks["info"].assert_has_awaits(expected_info_calls)
            expected_request = self._get_rename_folder_request(path1, path2)
            mocks["control_client"].rename_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )
            # Verify that the operation result was awaited
            mocks[
                "control_client"
            ].rename_folder.return_value.result.assert_awaited_once()
            mocks["super_mv"].assert_not_called()

    def test_file_rename_delegates_to_mv_file(
        self,
        gcs_hns,
        gcs_hns_mocks,
    ):
        """Test that file rename in HNS bucket delegates to _mv_file."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/file.txt"
        path2 = f"{TEST_HNS_BUCKET}/new_file.txt"
        gcsfs.touch(path1)
        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(
                gcsfs, "_mv_file", new_callable=mock.AsyncMock
            ) as mock_mv_file,
        ):
            mocks["info"].side_effect = [
                {"type": "file"},
                FileNotFoundError(path1),
                {"type": "file", "name": path2},
            ]

            gcsfs.mv(path1, path2)

            assert not gcsfs.exists(path1)
            assert gcsfs.exists(path2)

            mocks["control_client"].rename_folder.assert_not_called()
            mock_mv_file.assert_awaited_once_with(path1, path2)
            mocks["super_mv"].assert_not_called()
            expected_info_calls = [
                mock.call(path1),  # from _mv
                mock.call(path1),  # from exists(path1)
                mock.call(path2),  # from exists(path2)
            ]
            mocks["info"].assert_has_awaits(expected_info_calls)

    @pytest.mark.parametrize(
        "bucket_type, info_return, path1, path2, reason",
        [
            (
                layouts.STANDARD,
                {"type": "directory"},
                "old_dir_non_hns",
                "new_dir_non_hns",
                "not an HNS bucket",
            ),
            pytest.param(
                layouts.STANDARD_HIERARCHICAL,
                {"type": "directory"},
                "cross_bucket_dir",
                "another-bucket/d",
                "different bucket",
                marks=pytest.mark.xfail(
                    reason="Cross-bucket move not fully supported in test setup"
                ),
            ),
        ],
    )
    def test_folder_rename_fallback_to_super_mv(
        self,
        gcs_hns,
        gcs_hns_mocks,
        bucket_type,
        info_return,
        path1,
        path2,
        reason,
    ):
        """Test scenarios that should fall back to the parent's mv method."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/test/{path1}"
        # Handle cross-bucket case where path2 already includes the bucket
        if "/" in path2:
            path2 = path2
        else:
            path2 = (
                f"{TEST_HNS_BUCKET}/{path2}" if path2 != "" else f"{TEST_HNS_BUCKET}/"
            )
        with gcs_hns_mocks(bucket_type, gcsfs) as mocks:
            if bucket_type.is_hierarchical:
                mocks["info"].side_effect = [
                    info_return,
                    FileNotFoundError(path1),
                    {"type": "directory", "name": path2},
                    {"type": "file", "name": f"{path2}/file1.txt"},
                ]
            else:
                mocks["info"].side_effect = [
                    FileNotFoundError(path1),
                    {"type": "directory", "name": path2},
                    {"type": "file", "name": f"{path2}/file1.txt"},
                ]

            gcsfs.touch(path1)
            gcsfs.mv(path1, path2)

            assert not gcsfs.exists(path1)
            assert gcsfs.exists(path2)

            mocks["control_client"].rename_folder.assert_not_called()
            mocks["super_mv"].assert_awaited_once_with(path1, path2)
            expected_info_calls = [
                mock.call(path1),  # from _mv
                mock.call(path1),  # from exists(path1)
                mock.call(path2),  # from exists(path2)
            ]
            if bucket_type not in [
                layouts.STANDARD_HIERARCHICAL,
                layouts.ZONAL_HIERARCHICAL,
            ]:
                expected_info_calls.pop(1)  # info is not called from mv for non-HNS

            mocks["info"].assert_has_awaits(expected_info_calls)

    @pytest.mark.parametrize("trailing_slash", ["", "/"])
    def test_folder_rename_to_root_directory(
        self,
        gcs_hns,
        gcs_hns_mocks,
        trailing_slash,
    ):
        """Test that folder rename to root directory uses HNS rename API and updates dircache."""
        gcsfs = gcs_hns
        dir_name = "root_dir"
        parent = f"{TEST_HNS_BUCKET}/test"
        path1 = f"{parent}/{dir_name}"
        path2 = f"{TEST_HNS_BUCKET}{trailing_slash}"
        expected_dst = f"{TEST_HNS_BUCKET}/{dir_name}"
        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["info"].side_effect = [
                {"type": "directory", "name": path1},
                FileNotFoundError(path1),
                {"type": "directory", "name": path2},
                {"type": "directory", "name": expected_dst},
                {"type": "file", "name": f"{expected_dst}/file.txt"},
            ]

            gcsfs.touch(f"{path1}/file.txt")
            gcsfs.dircache[parent] = [{"name": path1, "type": "directory"}]
            gcsfs.dircache[path1] = [{"name": f"{path1}/file.txt", "type": "file"}]
            gcsfs.dircache[TEST_HNS_BUCKET] = [{"name": parent, "type": "directory"}]

            gcsfs.mv(path1, path2, recursive=True)

            assert path1 not in gcsfs.dircache
            assert [e["name"] for e in gcsfs.dircache[parent]] == []
            assert [e["name"] for e in gcsfs.dircache[TEST_HNS_BUCKET]] == [
                parent,
                expected_dst,
            ]

            assert not gcsfs.exists(path1)
            assert gcsfs.exists(path2)
            assert gcsfs.exists(expected_dst)
            assert gcsfs.exists(f"{expected_dst}/file.txt")

            # Verify HNS rename was used
            expected_request = storage_control_v2.RenameFolderRequest(
                name=f"projects/_/buckets/{TEST_HNS_BUCKET}/folders/test/{dir_name}",
                destination_folder_id=dir_name,
                request_id=FIXED_REQUEST_ID,
            )
            mocks["control_client"].rename_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )
            # Verify that the operation result was awaited
            mocks[
                "control_client"
            ].rename_folder.return_value.result.assert_awaited_once()
            mocks["super_mv"].assert_not_called()
            expected_info_calls = [
                mock.call(path1),  # from _mv
                mock.call(path1),  # from exists(path1)
                mock.call(path2),  # from exists(path2)
                mock.call(expected_dst),  # from exists(path2/dir_name)
                mock.call(f"{expected_dst}/file.txt"),
            ]
            mocks["info"].assert_has_awaits(expected_info_calls)

    def test_mv_same_path_is_noop(self, gcs_hns, gcs_hns_mocks):
        """Test that mv with the same source and destination path is a no-op."""
        gcsfs = gcs_hns
        path = f"{TEST_HNS_BUCKET}/some_path"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            gcsfs.mv(path, path)

            mocks["async_lookup_bucket_layout"].assert_not_called()
            mocks["info"].assert_not_called()
            mocks["control_client"].rename_folder.assert_not_called()
            mocks["super_mv"].assert_not_called()

    def test_mv_list_fallback_to_super_mv(self, gcs_hns, gcs_hns_mocks):
        """Test that mv falls back to super_mv if path1 or path2 is a list."""
        gcsfs = gcs_hns
        path1 = [f"{TEST_HNS_BUCKET}/file1.txt", f"{TEST_HNS_BUCKET}/file2.txt"]
        path2 = f"{TEST_HNS_BUCKET}/new_dir/"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            gcsfs.mv(path1, path2)

            mocks["async_lookup_bucket_layout"].assert_not_called()
            mocks["info"].assert_not_called()
            mocks["control_client"].rename_folder.assert_not_called()
            mocks["super_mv"].assert_called_once_with(path1, path2)

    def test_mv_glob_fallback_to_super_mv(self, gcs_hns, gcs_hns_mocks):
        """Test that mv falls back to super_mv if path1 contains glob magic characters."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/*.txt"
        path2 = f"{TEST_HNS_BUCKET}/new_dir/"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            gcsfs.mv(path1, path2)

            mocks["async_lookup_bucket_layout"].assert_not_called()
            mocks["info"].assert_not_called()
            mocks["control_client"].rename_folder.assert_not_called()
            mocks["super_mv"].assert_called_once_with(path1, path2)

    def test_hns_rename_fails_if_parent_dne(self, gcs_hns, gcs_hns_mocks):
        """Test that HNS rename fails if the destination's parent does not exist."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/dir_to_move"
        path2 = f"{TEST_HNS_BUCKET}/new_parent/new_name"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            # Mocked environment assertions
            mocks["info"].return_value = {"type": "directory"}
            mocks["control_client"].rename_folder.side_effect = (
                api_exceptions.FailedPrecondition("The parent folder does not exist.")
            )

            gcsfs.touch(f"{path1}/file.txt")

            # The underlying API error includes the status code (400) in its string representation.
            expected_msg = "HNS rename failed: 400 The parent folder does not exist."
            with pytest.raises(OSError, match=expected_msg):
                gcsfs.mv(path1, path2)

            expected_request = self._get_rename_folder_request(path1, path2)
            mocks["control_client"].rename_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )
            mocks["info"].assert_awaited_with(path1)
            mocks["super_mv"].assert_not_called()

    def test_hns_rename_raises_file_not_found(self, gcs_hns, gcs_hns_mocks):
        """Test that NotFound from API raises FileNotFoundError."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/dne"
        path2 = f"{TEST_HNS_BUCKET}/new_dir"
        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["info"].side_effect = FileNotFoundError(path1)

            with pytest.raises(FileNotFoundError):
                gcsfs.mv(path1, path2)

            mocks["info"].assert_awaited_with(path1)
            mocks["super_mv"].assert_not_called()
            mocks["control_client"].rename_folder.assert_not_called()

    def test_hns_rename_raises_file_not_found_on_race_condition(
        self, gcs_hns, gcs_hns_mocks
    ):
        """Test that api_exceptions.NotFound from rename call raises FileNotFoundError."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/dir_disappears"
        path2 = f"{TEST_HNS_BUCKET}/new_dir"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            # Simulate _info finding the directory
            mocks["info"].return_value = {"type": "directory"}
            # Simulate the directory being gone when rename_folder is called
            mocks["control_client"].rename_folder.side_effect = api_exceptions.NotFound(
                "Folder not found during rename"
            )

            with pytest.raises(FileNotFoundError, match="Source .* not found"):
                gcsfs.mv(path1, path2)

            expected_request = self._get_rename_folder_request(path1, path2)
            mocks["control_client"].rename_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )
            mocks["info"].assert_awaited_with(path1)
            mocks["super_mv"].assert_not_called()

    def test_hns_rename_raises_os_error_if_destination_exists(
        self, gcs_hns, gcs_hns_mocks
    ):
        """Test that FailedPrecondition from API raises OSError."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/dir"
        path2 = f"{TEST_HNS_BUCKET}/existing_dir"

        gcsfs.touch(f"{path1}/file.txt")
        gcsfs.touch(f"{path2}/file.txt")

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["info"].return_value = {"type": "directory"}
            mocks["control_client"].rename_folder.side_effect = api_exceptions.Conflict(
                "HNS rename failed due to conflict for"
            )

            expected_msg = (
                f"HNS rename failed due to conflict for '{path1}' to '{path2}'"
            )
            with pytest.raises(FileExistsError, match=expected_msg):
                gcsfs.mv(path1, path2)

            expected_request = self._get_rename_folder_request(path1, path2)
            mocks["control_client"].rename_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )
            mocks["info"].assert_awaited_with(path1)
            mocks["super_mv"].assert_not_called()
            mocks["control_client"].rename_folder.assert_called()

    def test_hns_rename_polls_pending_operation_with_poll_lro(
        self, gcs_hns, gcs_hns_mocks, fake_lro, monkeypatch
    ):
        """A sync mv drives the real poll_lro: one GetOperation per poll, each
        without the GAPIC default retry, then the dircache is updated."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/src_dir"
        path2 = f"{TEST_HNS_BUCKET}/dst_dir"
        monkeypatch.setattr("gcsfs.poller._calculate_poll_delay", lambda elapsed: 0.0)
        lro = fake_lro.succeeded(after=2)

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["info"].return_value = {"type": "directory", "name": path1}
            mocks["control_client"].rename_folder.return_value = lro.op
            gcsfs.dircache[TEST_HNS_BUCKET] = [{"name": path1, "type": "directory"}]

            gcsfs.mv(path1, path2)

            assert [e["name"] for e in gcsfs.dircache[TEST_HNS_BUCKET]] == [path2]
            mocks["super_mv"].assert_not_called()

        assert lro.get_operation.await_count == 2
        for call in lro.get_operation.await_args_list:
            assert call.kwargs["retry"] is None
        lro.cancel_operation.assert_not_awaited()

    def test_hns_rename_waits_with_poll_lro_and_default_timeout(
        self, gcs_hns, gcs_hns_mocks
    ):
        """The rename waits with poll_lro, bounded by _HNS_RENAME_FOLDER_LRO_TIMEOUT,
        instead of operation.result()."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/src_dir"
        path2 = f"{TEST_HNS_BUCKET}/dst_dir"

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch(
                "gcsfs.extended_gcsfs.poll_lro", new_callable=mock.AsyncMock
            ) as mock_poll_lro,
        ):
            mocks["info"].return_value = {"type": "directory", "name": path1}
            gcsfs.mv(path1, path2)

            operation = mocks["control_client"].rename_folder.return_value
            mock_poll_lro.assert_awaited_once_with(operation, timeout=300.0)
            operation.result.assert_not_called()
            mocks["super_mv"].assert_not_called()

    def test_hns_rename_poll_timeout_raises_without_fallback(
        self, gcs_hns, gcs_hns_mocks, fake_lro, monkeypatch
    ):
        """A poll_lro timeout raises TimeoutError with a hint, invalidates the
        dircache and neither falls back nor cancels the server-side rename."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/src_timeout"
        path2 = f"{TEST_HNS_BUCKET}/dst_timeout"
        name = "projects/_/buckets/b/operations/op-timeout"
        monkeypatch.setattr("gcsfs.poller._calculate_poll_delay", lambda elapsed: 0.05)
        lro = fake_lro.pending(name=name)

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["info"].return_value = {"type": "directory", "name": path1}
            mocks["control_client"].rename_folder.return_value = lro.op
            gcsfs.dircache[TEST_HNS_BUCKET] = [{"name": path1, "type": "directory"}]
            gcsfs.dircache[path1] = [{"name": f"{path1}/f.txt", "type": "file"}]
            gcsfs.dircache[path2] = [{"name": f"{path2}/g.txt", "type": "file"}]

            with pytest.raises(TimeoutError) as exc_info:
                gcsfs.mv(path1, path2, poll_timeout=0.2)

            mocks["super_mv"].assert_not_called()
            assert path1 not in gcsfs.dircache
            assert path2 not in gcsfs.dircache
            assert TEST_HNS_BUCKET not in gcsfs.dircache

        err = exc_info.value
        if sys.version_info >= (3, 11):
            # fsspec's sync() rewrites any asyncio.TimeoutError, which is the
            # built-in TimeoutError from 3.11, to an empty FSTimeoutError.
            assert type(err) is FSTimeoutError
            assert str(err) == ""
            err = err.__cause__
        assert type(err) is TimeoutError
        assert str(err) == (
            f"HNS folder rename from '{path1}' to '{path2}' (op: {name}) did not "
            "finish within 0.2s. The rename may still complete on the server; "
            "check the destination before retrying."
        )
        assert isinstance(err.__cause__, asyncio.TimeoutError)
        assert lro.get_operation.await_count >= 1
        lro.cancel_operation.assert_not_awaited()

    def test_hns_rename_timeout_outside_polling_still_falls_back(
        self, gcs_hns, gcs_hns_mocks
    ):
        """Only a poll_lro timeout skips the fallback; a timeout raised by an
        earlier step keeps the existing fallback to object-level mv."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/src_dir"
        path2 = f"{TEST_HNS_BUCKET}/dst_dir"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["info"].side_effect = asyncio.TimeoutError("info timed out")

            gcsfs.mv(path1, path2)

            mocks["control_client"].rename_folder.assert_not_called()
            mocks["super_mv"].assert_awaited_once_with(path1, path2)

    @pytest.mark.parametrize("after", [0, 1], ids=["done_at_t0", "done_on_poll"])
    @pytest.mark.parametrize(
        "code, expected_exc, match",
        [
            (code_pb2.ALREADY_EXISTS, FileExistsError, "HNS rename failed due to"),
            (code_pb2.NOT_FOUND, FileNotFoundError, "Source .* not found"),
            (code_pb2.FAILED_PRECONDITION, OSError, "HNS rename failed: 400"),
            (code_pb2.ABORTED, FileExistsError, "HNS rename failed due to"),
        ],
        ids=["already_exists", "not_found", "failed_precondition", "aborted"],
    )
    def test_hns_rename_typed_operation_error_is_mapped_without_fallback(
        self,
        gcs_hns,
        gcs_hns_mocks,
        fake_lro,
        monkeypatch,
        after,
        code,
        expected_exc,
        match,
    ):
        """poll_lro raises operation errors as typed exceptions, so the
        existing NotFound, Conflict and FailedPrecondition mappings apply, and
        the cached listings for both paths are dropped."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/src_dir"
        path2 = f"{TEST_HNS_BUCKET}/dst_dir"
        monkeypatch.setattr("gcsfs.poller._calculate_poll_delay", lambda elapsed: 0.0)
        lro = fake_lro.failed(code, after=after)

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["info"].return_value = {"type": "directory", "name": path1}
            mocks["control_client"].rename_folder.return_value = lro.op
            gcsfs.dircache[TEST_HNS_BUCKET] = [{"name": path1, "type": "directory"}]
            gcsfs.dircache[path1] = [{"name": f"{path1}/f.txt", "type": "file"}]
            gcsfs.dircache[path2] = [{"name": f"{path2}/g.txt", "type": "file"}]

            with pytest.raises(expected_exc, match=match):
                gcsfs.mv(path1, path2)

            mocks["super_mv"].assert_not_called()
            assert path1 not in gcsfs.dircache
            assert path2 not in gcsfs.dircache
            assert TEST_HNS_BUCKET not in gcsfs.dircache

        assert lro.get_operation.await_count == after

    @pytest.mark.parametrize("after", [0, 1], ids=["done_at_t0", "done_on_poll"])
    @pytest.mark.parametrize(
        "code",
        [code_pb2.PERMISSION_DENIED, code_pb2.INTERNAL],
        ids=["permission_denied", "internal"],
    )
    def test_hns_rename_unmapped_operation_error_falls_back(
        self,
        gcs_hns,
        gcs_hns_mocks,
        fake_lro,
        monkeypatch,
        after,
        code,
    ):
        """An operation that finished with an unmapped error renamed nothing,
        so mv drops the cached listings and falls back to object-level mv."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/src_dir"
        path2 = f"{TEST_HNS_BUCKET}/dst_dir"
        monkeypatch.setattr("gcsfs.poller._calculate_poll_delay", lambda elapsed: 0.0)
        lro = fake_lro.failed(code, after=after)

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(
                gcsfs, "_mv_file", new_callable=mock.AsyncMock
            ) as mock_mv_file,
        ):
            mocks["info"].return_value = {"type": "directory", "name": path1}
            mocks["control_client"].rename_folder.return_value = lro.op
            gcsfs.dircache[path1] = [{"name": f"{path1}/f.txt", "type": "file"}]

            gcsfs.mv(path1, path2)

            mocks["super_mv"].assert_awaited_once_with(path1, path2)
            mock_mv_file.assert_not_called()
            assert path1 not in gcsfs.dircache

        assert lro.get_operation.await_count == after
        lro.cancel_operation.assert_not_awaited()

    def test_hns_rename_status_check_error_raises_without_fallback(
        self, gcs_hns, gcs_hns_mocks, fake_lro, monkeypatch
    ):
        """A non-transient GetOperation error while the rename is pending is
        raised without falling back and without cancelling the rename."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/src_dir"
        path2 = f"{TEST_HNS_BUCKET}/dst_dir"
        monkeypatch.setattr("gcsfs.poller._calculate_poll_delay", lambda elapsed: 0.0)
        error = api_exceptions.PermissionDenied("no access to operation")
        lro = fake_lro.sequence([error])

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(
                gcsfs, "_mv_file", new_callable=mock.AsyncMock
            ) as mock_mv_file,
        ):
            mocks["info"].return_value = {"type": "directory", "name": path1}
            mocks["control_client"].rename_folder.return_value = lro.op
            gcsfs.dircache[TEST_HNS_BUCKET] = [{"name": path1, "type": "directory"}]
            gcsfs.dircache[path1] = [{"name": f"{path1}/f.txt", "type": "file"}]

            with pytest.raises(api_exceptions.PermissionDenied) as exc_info:
                gcsfs.mv(path1, path2)

            mocks["super_mv"].assert_not_called()
            mock_mv_file.assert_not_called()
            assert path1 not in gcsfs.dircache
            assert TEST_HNS_BUCKET not in gcsfs.dircache

        assert exc_info.value is error
        assert lro.get_operation.await_count == 1
        lro.cancel_operation.assert_not_awaited()

    def test_hns_rename_dircache_update_error_raises_without_fallback(
        self, gcs_hns, gcs_hns_mocks, fake_lro
    ):
        """If the dircache update fails after the rename finished, the error
        is raised and the cached listings are dropped; falling back would try
        to move a source that is gone."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/src_dir"
        path2 = f"{TEST_HNS_BUCKET}/dst_dir"
        lro = fake_lro.succeeded()

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(
                gcsfs,
                "_update_dircache_after_rename",
                side_effect=RuntimeError("cache update failed"),
            ),
        ):
            mocks["info"].return_value = {"type": "directory", "name": path1}
            mocks["control_client"].rename_folder.return_value = lro.op
            gcsfs.dircache[TEST_HNS_BUCKET] = [{"name": path1, "type": "directory"}]
            gcsfs.dircache[path1] = [{"name": f"{path1}/f.txt", "type": "file"}]
            gcsfs.dircache[path2] = [{"name": f"{path2}/g.txt", "type": "file"}]

            with pytest.raises(RuntimeError, match="cache update failed"):
                gcsfs.mv(path1, path2)

            mocks["super_mv"].assert_not_called()
            assert path1 not in gcsfs.dircache
            assert path2 not in gcsfs.dircache
            assert TEST_HNS_BUCKET not in gcsfs.dircache

    def test_hns_rename_request_error_still_falls_back(self, gcs_hns, gcs_hns_mocks):
        """An unmapped error from the rename_folder call itself means no
        rename was started, so the object-level fallback is still used."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/src_dir"
        path2 = f"{TEST_HNS_BUCKET}/dst_dir"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["info"].return_value = {"type": "directory", "name": path1}
            mocks["control_client"].rename_folder.side_effect = (
                api_exceptions.PermissionDenied("rename not allowed")
            )

            gcsfs.mv(path1, path2)

            mocks["control_client"].rename_folder.assert_called_once()
            mocks["super_mv"].assert_awaited_once_with(path1, path2)

    def test_hns_rename_transient_status_check_error_keeps_waiting(
        self, gcs_hns, gcs_hns_mocks, fake_lro, fake_clock, monkeypatch
    ):
        """A transient GetOperation error (ServiceUnavailable) moves on to the
        next check instead of ending the wait and falling back."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/src_dir"
        path2 = f"{TEST_HNS_BUCKET}/dst_dir"
        monkeypatch.setattr("gcsfs.poller._calculate_poll_delay", lambda elapsed: 0.0)
        lro = fake_lro.sequence(
            [
                api_exceptions.ServiceUnavailable("transient"),
                operation_pb(done=True),
            ]
        )

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(
                gcsfs, "_mv_file", new_callable=mock.AsyncMock
            ) as mock_mv_file,
        ):
            mocks["info"].return_value = {"type": "directory", "name": path1}
            mocks["control_client"].rename_folder.return_value = lro.op
            gcsfs.dircache[TEST_HNS_BUCKET] = [{"name": path1, "type": "directory"}]

            gcsfs.mv(path1, path2)

            assert [e["name"] for e in gcsfs.dircache[TEST_HNS_BUCKET]] == [path2]
            mocks["super_mv"].assert_not_called()
            mock_mv_file.assert_not_called()

        assert lro.get_operation.await_count == 2
        # The second check waits for the first backoff step (0.5 s +-25%).
        first, backoff = fake_clock.sleeps
        assert first == 0.0
        assert 0.375 <= backoff <= 0.625
        lro.cancel_operation.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_hns_rename_cancelled_while_polling_sends_cancel(
        self, gcs_hns, gcs_hns_mocks, fake_lro, monkeypatch
    ):
        """Cancelling mv during poll_lro sends CancelOperation once, drops the
        cached listings and propagates CancelledError without falling back."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/src_cancel"
        path2 = f"{TEST_HNS_BUCKET}/dst_cancel"
        waiting_after_first_poll = asyncio.Event()

        delay_calls = 0

        def cadence(elapsed):
            nonlocal delay_calls
            delay_calls += 1
            if delay_calls == 1:
                return 0.0
            # Cancel while _poll_until sleeps, after a status check has
            # finished. test_poller covers a cancel that races a check.
            waiting_after_first_poll.set()
            return 5.0

        monkeypatch.setattr("gcsfs.poller._calculate_poll_delay", cadence)
        lro = fake_lro.pending()

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["info"].return_value = {"type": "directory", "name": path1}
            mocks["control_client"].rename_folder.return_value = lro.op
            gcsfs.dircache[TEST_HNS_BUCKET] = [{"name": path1, "type": "directory"}]
            gcsfs.dircache[path1] = [{"name": f"{path1}/f.txt", "type": "file"}]
            gcsfs.dircache[path2] = [{"name": f"{path2}/g.txt", "type": "file"}]

            task = asyncio.create_task(gcsfs._mv(path1, path2))
            await asyncio.wait_for(waiting_after_first_poll.wait(), timeout=5.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.wait_for(
                asyncio.gather(*list(_BACKGROUND_TASKS), return_exceptions=True),
                timeout=5.0,
            )
            await asyncio.sleep(0)

            mocks["super_mv"].assert_not_called()
            assert path1 not in gcsfs.dircache
            assert path2 not in gcsfs.dircache
            assert TEST_HNS_BUCKET not in gcsfs.dircache

        lro.cancel_operation.assert_awaited_once()
        assert not _BACKGROUND_TASKS

    def test_fast_lro_polling_is_on_by_default(self, gcs_hns):
        assert gcs_hns.fast_lro_polling is True
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        assert fs.fast_lro_polling is True

    def test_fast_lro_polling_env_var_false_turns_polling_off(self, monkeypatch):
        """FSSPEC_GCS_FAST_LRO_POLLING=false reaches the constructor through
        fsspec's config, which parses the value as JSON."""
        conf = {}
        fsspec.config.set_conf_env(conf, {"FSSPEC_GCS_FAST_LRO_POLLING": "false"})
        monkeypatch.setattr(fsspec.config, "conf", conf)

        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)

        assert fs.fast_lro_polling is False

    @pytest.mark.parametrize(
        "poll_timeout, expected_timeout",
        [(600, 600), (None, None)],
        ids=["custom_limit", "none_means_no_limit"],
    )
    def test_hns_rename_passes_poll_timeout_to_poll_lro(
        self, gcs_hns, gcs_hns_mocks, poll_timeout, expected_timeout
    ):
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/src_dir"
        path2 = f"{TEST_HNS_BUCKET}/dst_dir"

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch(
                "gcsfs.extended_gcsfs.poll_lro", new_callable=mock.AsyncMock
            ) as mock_poll_lro,
        ):
            mocks["info"].return_value = {"type": "directory", "name": path1}
            gcsfs.mv(path1, path2, poll_timeout=poll_timeout)

            operation = mocks["control_client"].rename_folder.return_value
            mock_poll_lro.assert_awaited_once_with(operation, timeout=expected_timeout)

    @pytest.mark.parametrize(
        "bad_timeout",
        [0, -1, float("inf"), float("nan"), True],
        ids=["zero", "negative", "inf", "nan", "bool"],
    )
    def test_poll_timeout_rejects_non_finite_non_positive_or_bool(
        self, gcs_hns, gcs_hns_mocks, bad_timeout
    ):
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/src_dir"
        path2 = f"{TEST_HNS_BUCKET}/dst_dir"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            with pytest.raises(ValueError, match="poll_timeout"):
                gcsfs.mv(path1, path2, poll_timeout=bad_timeout)

            mocks["control_client"].rename_folder.assert_not_called()
            mocks["super_mv"].assert_not_called()

    def test_poll_timeout_is_not_passed_to_object_level_mv(
        self, gcs_hns, gcs_hns_mocks
    ):
        """On a flat bucket mv falls back to object copies, which must not
        receive the folder rename option."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/src_dir"
        path2 = f"{TEST_HNS_BUCKET}/dst_dir"

        with gcs_hns_mocks(layouts.STANDARD, gcsfs) as mocks:
            gcsfs.mv(path1, path2, poll_timeout=600)

            mocks["super_mv"].assert_called_once_with(path1, path2)

    def test_hns_rename_with_fast_lro_polling_off_uses_operation_result(
        self, gcs_hns, gcs_hns_mocks
    ):
        """With fast_lro_polling off, the rename waits with operation.result()
        and never calls poll_lro."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/src_dir"
        path2 = f"{TEST_HNS_BUCKET}/dst_dir"

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch(
                "gcsfs.extended_gcsfs.poll_lro", new_callable=mock.AsyncMock
            ) as mock_poll_lro,
            mock.patch.object(gcsfs, "fast_lro_polling", False),
        ):
            mocks["info"].return_value = {"type": "directory", "name": path1}
            gcsfs.dircache[TEST_HNS_BUCKET] = [{"name": path1, "type": "directory"}]

            gcsfs.mv(path1, path2)

            operation = mocks["control_client"].rename_folder.return_value
            operation.result.assert_awaited_once_with()
            mock_poll_lro.assert_not_awaited()
            mocks["super_mv"].assert_not_called()
            assert [e["name"] for e in gcsfs.dircache[TEST_HNS_BUCKET]] == [path2]

    @pytest.mark.parametrize(
        "code, expected_exc",
        [
            (code_pb2.ALREADY_EXISTS, FileExistsError),
            (code_pb2.NOT_FOUND, FileNotFoundError),
        ],
        ids=["already_exists", "not_found"],
    )
    def test_hns_rename_with_fast_lro_polling_off_maps_operation_errors(
        self, gcs_hns, gcs_hns_mocks, fake_lro, code, expected_exc
    ):
        """With polling off, operation errors are still typed and mapped, so
        they raise without falling back and drop the cached listings."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/src_dir"
        path2 = f"{TEST_HNS_BUCKET}/dst_dir"
        lro = fake_lro.failed(code, after=1)

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(gcsfs, "fast_lro_polling", False),
        ):
            mocks["info"].return_value = {"type": "directory", "name": path1}
            mocks["control_client"].rename_folder.return_value = lro.op
            gcsfs.dircache[path1] = [{"name": f"{path1}/f.txt", "type": "file"}]
            gcsfs.dircache[path2] = [{"name": f"{path2}/g.txt", "type": "file"}]

            with pytest.raises(expected_exc):
                gcsfs.mv(path1, path2)

            mocks["super_mv"].assert_not_called()
            assert path1 not in gcsfs.dircache
            assert path2 not in gcsfs.dircache

    def test_hns_rename_with_fast_lro_polling_off_falls_back_on_unmapped_error(
        self, gcs_hns, gcs_hns_mocks, fake_lro
    ):
        """With polling off, an operation that finished with an unmapped error
        still falls back to object-level mv, as with polling on."""
        gcsfs = gcs_hns
        path1 = f"{TEST_HNS_BUCKET}/src_dir"
        path2 = f"{TEST_HNS_BUCKET}/dst_dir"
        lro = fake_lro.failed(code_pb2.INTERNAL, after=1)

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(gcsfs, "fast_lro_polling", False),
        ):
            mocks["info"].return_value = {"type": "directory", "name": path1}
            mocks["control_client"].rename_folder.return_value = lro.op
            gcsfs.dircache[path1] = [{"name": f"{path1}/f.txt", "type": "file"}]

            gcsfs.mv(path1, path2)

            mocks["super_mv"].assert_awaited_once_with(path1, path2)
            assert path1 not in gcsfs.dircache


class TestExtendedGcsFileSystemMvFile:
    """Unit tests for the _mv_file method in ExtendedGcsFileSystem."""

    def test_mv_file_hns_cache_update(self, gcs_hns, gcs_hns_mocks):
        """Test that _mv_file updates the dircache correctly."""
        gcsfs = gcs_hns
        parent = f"{TEST_HNS_BUCKET}/parent"
        path1 = f"{parent}/file1.txt"
        path2 = f"{parent}/file2.txt"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs):
            # Pre-populate cache
            gcsfs.dircache[parent] = [
                {"name": path1, "type": "file"},
                {"name": f"{parent}/other.txt", "type": "file"},
            ]

            with mock.patch.object(
                gcsfs, "_call", new_callable=mock.AsyncMock
            ) as mock_call:
                mock_call.return_value = {
                    "kind": "storage#object",
                    "bucket": TEST_HNS_BUCKET,
                    "name": "parent/file2.txt",
                    "size": 100,
                }

                gcsfs.mv_file(path1, path2)

                # Check cache
                assert parent in gcsfs.dircache
                entries = gcsfs.dircache[parent]
                names = [e["name"] for e in entries]
                assert path1 not in names
                assert path2 in names
                assert f"{parent}/other.txt" in names

    @pytest.mark.asyncio
    async def test_mv_file_cache_update_fallback(self, gcs_hns, gcs_hns_mocks):
        """Test that _mv_file_cache_update falls back to super for non-HNS/cross-bucket."""
        gcsfs = gcs_hns

        # Case 1: Cross bucket move (HNS enabled on source)
        path1 = f"{TEST_HNS_BUCKET}/file1.txt"
        path2 = "other-bucket/file2.txt"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs):
            with mock.patch(
                "gcsfs.core.GCSFileSystem._mv_file_cache_update",
                new_callable=mock.AsyncMock,
            ) as mock_super_update:
                await gcsfs._mv_file_cache_update(path1, path2)
                mock_super_update.assert_awaited_once_with(path1, path2, None)

        # Case 2: Same bucket, but non-HNS
        path3 = f"{TEST_HNS_BUCKET}/file3.txt"
        path4 = f"{TEST_HNS_BUCKET}/file4.txt"

        with gcs_hns_mocks(layouts.STANDARD, gcsfs):
            with mock.patch(
                "gcsfs.core.GCSFileSystem._mv_file_cache_update",
                new_callable=mock.AsyncMock,
            ) as mock_super_update:
                await gcsfs._mv_file_cache_update(path3, path4)
                mock_super_update.assert_awaited_once_with(path3, path4, None)

    @pytest.mark.asyncio
    async def test_mv_file_hns_uncached_dest_parent_invalidates_dest_ancestors(self):
        """Moving a file into a destination parent that is not cached (which the
        move may have created) must invalidate the destination's ancestors,
        while the source entry is still dropped in place."""
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        src_parent = f"{TEST_HNS_BUCKET}/src"
        src = f"{src_parent}/a.txt"
        dest_grandparent = f"{TEST_HNS_BUCKET}/destgp"
        dest_parent = f"{dest_grandparent}/p"
        dst = f"{dest_parent}/a.txt"

        # Source parent cached (with the file); destination parent NOT cached,
        # but a destination ancestor IS cached.
        fs.dircache[src_parent] = [{"name": src, "type": "file"}]
        fs.dircache[dest_grandparent] = [{"name": dest_parent, "type": "directory"}]
        fs.dircache[TEST_HNS_BUCKET] = [{"name": dest_grandparent, "type": "directory"}]

        response = {"bucket": TEST_HNS_BUCKET, "name": "destgp/p/a.txt", "size": 5}
        fs._storage_layout_cache[TEST_HNS_BUCKET] = layouts.STANDARD_HIERARCHICAL
        await fs._mv_file_cache_update(src, dst, response)

        # The source entry is dropped in place (removal never affects ancestors).
        assert src_parent in fs.dircache
        assert src not in [e["name"] for e in fs.dircache[src_parent]]
        # The destination's ancestors are invalidated, since the move may have
        # created dest_parent.
        assert dest_grandparent not in fs.dircache
        assert TEST_HNS_BUCKET not in fs.dircache

    @pytest.mark.asyncio
    async def test_mv_file_hns_replaces_cached_destination_entry(self):
        """Moving a file over an already-cached destination must not leave
        duplicate or stale destination entries in the parent listing, while
        preserving a same-named directory entry."""
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        parent = f"{TEST_HNS_BUCKET}/parent"
        src = f"{parent}/src.txt"
        dst = f"{parent}/dst.txt"
        dst_dir = {"name": dst, "type": "directory"}

        fs.dircache[parent] = [
            {"name": src, "type": "file", "size": 1},
            {"name": dst, "type": "file", "size": 10},
            dst_dir,
            {"name": f"{parent}/keep.txt", "type": "file", "size": 20},
        ]

        response = {"bucket": TEST_HNS_BUCKET, "name": "parent/dst.txt", "size": 1}
        fs._storage_layout_cache[TEST_HNS_BUCKET] = layouts.STANDARD_HIERARCHICAL
        await fs._mv_file_cache_update(src, dst, response)

        entries = fs.dircache[parent]
        names = [e["name"] for e in entries]
        assert src not in names
        assert [(e["name"], e["type"]) for e in entries].count((dst, "file")) == 1
        assert any(
            e["name"] == dst and e["type"] == "file" and e["size"] == 1 for e in entries
        )
        assert dst_dir in entries
        assert f"{parent}/keep.txt" in names


class TestExtendedGcsFileSystemRmFile:
    """Unit tests for the _rm_file cache update in ExtendedGcsFileSystem."""

    @pytest.mark.asyncio
    async def test_rm_file_hns_cache_update(self):
        """For HNS buckets, _rm_file removes only the deleted entry from the
        immediate parent's listing and leaves ancestor directory caches intact."""
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        grandparent = f"{TEST_HNS_BUCKET}/grandparent"
        parent = f"{grandparent}/parent"
        path = f"{parent}/file1.txt"

        # Pre-populate the cache with the immediate parent and its ancestors.
        fs.dircache[parent] = [
            {"name": path, "type": "file"},
            {"name": f"{parent}/other.txt", "type": "file"},
        ]
        fs.dircache[grandparent] = [{"name": parent, "type": "directory"}]
        fs.dircache[TEST_HNS_BUCKET] = [{"name": grandparent, "type": "directory"}]

        fs._storage_layout_cache[TEST_HNS_BUCKET] = layouts.STANDARD_HIERARCHICAL
        with mock.patch.object(fs, "_call", new_callable=mock.AsyncMock):
            await fs._rm_file(path)

        # The immediate parent's listing is updated, not cleared.
        assert parent in fs.dircache
        names = [e["name"] for e in fs.dircache[parent]]
        assert path not in names
        assert f"{parent}/other.txt" in names

        # Ancestor directory caches are left intact: HNS directories are
        # first-class objects, so the redundant invalidation up to the root
        # is avoided.
        assert grandparent in fs.dircache
        assert TEST_HNS_BUCKET in fs.dircache

    @pytest.mark.asyncio
    async def test_rm_file_cache_update_non_hns_fallback(self):
        """For non-HNS buckets, _rm_file_cache_update falls back to the base
        behavior which invalidates the parent and all of its ancestors."""
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        grandparent = f"{TEST_HNS_BUCKET}/grandparent"
        parent = f"{grandparent}/parent"
        path = f"{parent}/file1.txt"

        fs.dircache[parent] = [{"name": path, "type": "file"}]
        fs.dircache[grandparent] = [{"name": parent, "type": "directory"}]
        fs.dircache[TEST_HNS_BUCKET] = [{"name": grandparent, "type": "directory"}]

        fs._storage_layout_cache[TEST_HNS_BUCKET] = layouts.STANDARD
        await fs._rm_file_cache_update(path)

        # The base behavior invalidates the parent and walks up to the root.
        assert parent not in fs.dircache
        assert grandparent not in fs.dircache
        assert TEST_HNS_BUCKET not in fs.dircache

    @pytest.mark.asyncio
    async def test_rm_files_hns_cache_update(self):
        """For HNS buckets, batch delete removes only the deleted entries from
        their immediate parents' listings and leaves ancestor caches intact."""
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        grandparent = f"{TEST_HNS_BUCKET}/grandparent"
        parent = f"{grandparent}/parent"
        path1 = f"{parent}/file1.txt"
        path2 = f"{parent}/file2.txt"

        fs.dircache[parent] = [
            {"name": path1, "type": "file"},
            {"name": path2, "type": "file"},
            {"name": f"{parent}/keep.txt", "type": "file"},
        ]
        fs.dircache[grandparent] = [{"name": parent, "type": "directory"}]
        fs.dircache[TEST_HNS_BUCKET] = [{"name": grandparent, "type": "directory"}]

        fs._storage_layout_cache[TEST_HNS_BUCKET] = layouts.STANDARD_HIERARCHICAL
        await fs._rm_files_cache_update([path1, path2])

        # The shared parent's listing keeps its surviving entry.
        assert parent in fs.dircache
        names = [e["name"] for e in fs.dircache[parent]]
        assert path1 not in names
        assert path2 not in names
        assert f"{parent}/keep.txt" in names

        # Ancestor directory caches are left intact.
        assert grandparent in fs.dircache
        assert TEST_HNS_BUCKET in fs.dircache

    @pytest.mark.asyncio
    async def test_rm_files_cache_update_non_hns_fallback(self):
        """For non-HNS buckets, the batch cache update falls back to the base
        behavior which invalidates the parents and all of their ancestors."""
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        grandparent = f"{TEST_HNS_BUCKET}/grandparent"
        parent = f"{grandparent}/parent"
        path = f"{parent}/file1.txt"

        fs.dircache[parent] = [{"name": path, "type": "file"}]
        fs.dircache[grandparent] = [{"name": parent, "type": "directory"}]
        fs.dircache[TEST_HNS_BUCKET] = [{"name": grandparent, "type": "directory"}]

        fs._storage_layout_cache[TEST_HNS_BUCKET] = layouts.STANDARD
        await fs._rm_files_cache_update([path])

        assert parent not in fs.dircache
        assert grandparent not in fs.dircache
        assert TEST_HNS_BUCKET not in fs.dircache

    @pytest.mark.asyncio
    async def test_rm_files_failed_delete_does_not_evict_from_cache(self):
        """A failed delete in a batch must not be removed from the parent's
        cached listing: the object still exists in GCS, so the targeted HNS
        cache update must only see the objects that were actually deleted."""
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        parent = f"{TEST_HNS_BUCKET}/parent"
        ok_path = f"{parent}/ok.txt"
        bad_path = f"{parent}/bad.txt"

        fs.dircache[parent] = [
            {"name": ok_path, "type": "file"},
            {"name": bad_path, "type": "file"},
        ]

        # Batch response: ok.txt is deleted (204), bad.txt fails permanently
        # (400, which is not retriable).
        boundary = "==========7330845974216740156=="
        mock_response_content = (
            f"\n--{boundary}\n"
            "Content-Type: application/http\n"
            "\n"
            "HTTP/1.1 204 No Content\n"
            "\n"
            f"\n--{boundary}\n"
            "Content-Type: application/http\n"
            "\n"
            "HTTP/1.1 400 Bad Request\n"
            "Content-Type: text/plain\n"
            "\n"
            "Error without braces\n"
            f"--{boundary}--\n"
        ).encode()
        mock_headers = {"Content-Type": f"multipart/mixed; boundary={boundary}"}

        fs._storage_layout_cache[TEST_HNS_BUCKET] = layouts.STANDARD_HIERARCHICAL
        with mock.patch.object(fs, "_call", new_callable=mock.AsyncMock) as mock_call:
            mock_call.return_value = (mock_headers, mock_response_content)
            out = await fs._rm_files([ok_path, bad_path])

        # The failed delete is surfaced to the caller ...
        assert ok_path in out
        assert any(isinstance(o, OSError) for o in out)

        # ... and the parent listing keeps the still-present object while
        # dropping only the one that was actually deleted.
        assert parent in fs.dircache
        names = [e["name"] for e in fs.dircache[parent]]
        assert ok_path not in names
        assert bad_path in names

    @pytest.mark.asyncio
    @pytest.mark.parametrize("op", ["mv_file", "rm_file", "rm_files"])
    async def test_cache_update_never_looks_up_layout(self, op):
        """The cache update after a move or delete never looks the layout up:
        without a cached layout it invalidates broadly, which is correct for
        every bucket. A lookup there would hold the completed move or delete
        for the whole retry budget during a Storage Control outage."""
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        parent = f"{TEST_HNS_BUCKET}/parent"
        src = f"{parent}/a.txt"
        fs.dircache[parent] = [{"name": src, "type": "file"}]
        fs.dircache[TEST_HNS_BUCKET] = [{"name": parent, "type": "directory"}]

        with (
            mock.patch.object(
                fs, "_lookup_bucket_layout", new_callable=mock.AsyncMock
            ) as lookup,
            mock.patch.object(
                fs, "_get_bucket_layout", new_callable=mock.AsyncMock
            ) as get_layout,
            mock.patch.object(fs, "_call", new_callable=mock.AsyncMock) as mock_call,
        ):
            if op == "mv_file":
                mock_call.return_value = {
                    "bucket": TEST_HNS_BUCKET,
                    "name": "parent/b.txt",
                    "size": 1,
                }
                await fs._mv_file(src, f"{parent}/b.txt")
            elif op == "rm_file":
                await fs._rm_file(src)
            else:
                boundary = "==========7330845974216740156=="
                mock_call.return_value = (
                    {"Content-Type": f"multipart/mixed; boundary={boundary}"},
                    (
                        f"\n--{boundary}\nContent-Type: application/http\n\n"
                        f"HTTP/1.1 204 No Content\n\n--{boundary}--\n"
                    ).encode(),
                )
                await fs._rm_files([src])

        lookup.assert_not_awaited()
        get_layout.assert_not_awaited()
        assert parent not in fs.dircache
        assert TEST_HNS_BUCKET not in fs.dircache

    @pytest.mark.asyncio
    async def test_cache_update_uses_cached_layout_per_bucket(self):
        """A batch delete across buckets updates the bucket cached as HNS in
        place and invalidates the bucket without a cached layout broadly."""
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        hns_parent = f"{TEST_HNS_BUCKET}/parent"
        other_parent = "other-bucket/parent"
        fs._storage_layout_cache[TEST_HNS_BUCKET] = layouts.STANDARD_HIERARCHICAL
        fs.dircache[hns_parent] = [
            {"name": f"{hns_parent}/a.txt", "type": "file"},
            {"name": f"{hns_parent}/keep.txt", "type": "file"},
        ]
        fs.dircache[other_parent] = [{"name": f"{other_parent}/b.txt", "type": "file"}]

        with mock.patch.object(
            fs, "_lookup_bucket_layout", new_callable=mock.AsyncMock
        ) as lookup:
            await fs._rm_files_cache_update(
                [f"{hns_parent}/a.txt", f"{other_parent}/b.txt"]
            )

        lookup.assert_not_awaited()
        assert [e["name"] for e in fs.dircache[hns_parent]] == [
            f"{hns_parent}/keep.txt"
        ]
        assert other_parent not in fs.dircache


class TestExtendedGcsFileSystemWriteFileCacheUpdate:
    """Unit tests for the write-path cache update (_write_file_cache_update),
    shared by put_file, pipe_file, and cp_file."""

    @pytest.mark.asyncio
    async def test_write_file_cache_update_cached_parent_pops_only_immediate_parent(
        self,
    ):
        """When the immediate parent is cached (known to exist), creating a file
        invalidates only that parent's listing; ancestor directory caches are
        left intact because adding a file cannot create a new directory in an
        ancestor's listing. This shortcut is bucket-type-agnostic."""
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        grandparent = f"{TEST_HNS_BUCKET}/gp"
        parent = f"{grandparent}/p"
        path = f"{parent}/new.txt"

        fs.dircache[parent] = [{"name": f"{parent}/existing.txt", "type": "file"}]
        fs.dircache[grandparent] = [{"name": parent, "type": "directory"}]
        fs.dircache[TEST_HNS_BUCKET] = [{"name": grandparent, "type": "directory"}]

        await fs._write_file_cache_update(path)

        # Only the immediate parent is invalidated.
        assert parent not in fs.dircache
        # Ancestors are left intact (no walk to the root).
        assert grandparent in fs.dircache
        assert TEST_HNS_BUCKET in fs.dircache

    @pytest.mark.asyncio
    async def test_cp_file_hns_invalidates_only_immediate_parent(self):
        """A standard-bucket cp on an HNS bucket invalidates only the
        destination's immediate parent, leaving the destination's ancestors and
        the source's parent untouched."""
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        grandparent = f"{TEST_HNS_BUCKET}/gp"
        dest_parent = f"{grandparent}/p"
        dst = f"{dest_parent}/new.txt"
        src_parent = f"{TEST_HNS_BUCKET}/src"
        src = f"{src_parent}/old.txt"

        fs.dircache[dest_parent] = [
            {"name": f"{dest_parent}/existing.txt", "type": "file"}
        ]
        fs.dircache[grandparent] = [{"name": dest_parent, "type": "directory"}]
        fs.dircache[TEST_HNS_BUCKET] = [{"name": grandparent, "type": "directory"}]
        fs.dircache[src_parent] = [{"name": src, "type": "file"}]

        with (
            mock.patch.object(fs, "_is_zonal_bucket", return_value=False),
            mock.patch.object(fs, "_is_bucket_hns_enabled", return_value=True),
            mock.patch.object(fs, "_call", new_callable=mock.AsyncMock) as mock_call,
        ):
            mock_call.return_value = {"done": True}
            await fs._cp_file(src, dst)

        # Only the destination's immediate parent is invalidated.
        assert dest_parent not in fs.dircache
        # Ancestors of the destination and the source's parent are untouched.
        assert grandparent in fs.dircache
        assert TEST_HNS_BUCKET in fs.dircache
        assert src_parent in fs.dircache

    @pytest.mark.asyncio
    async def test_write_file_cache_update_uncached_parent_falls_back_to_broad(
        self,
    ):
        """When the immediate parent is not cached, the write may have created
        it (flat buckets simulate directories from object prefixes; HNS
        auto-creates missing parent folders on object write), so a cached
        ancestor must be invalidated rather than left to hide the new directory.
        The single-level shortcut only applies to an already-cached (known to
        exist) parent."""
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        grandparent = f"{TEST_HNS_BUCKET}/gp"
        parent = f"{grandparent}/p"
        path = f"{parent}/new.txt"

        # The immediate parent is NOT cached; an ancestor IS cached.
        fs.dircache[grandparent] = [{"name": parent, "type": "directory"}]
        fs.dircache[TEST_HNS_BUCKET] = [{"name": grandparent, "type": "directory"}]

        await fs._write_file_cache_update(path)

        # Broad invalidation: cached ancestors are popped so a re-list picks up
        # any directory the write implicitly created.
        assert grandparent not in fs.dircache
        assert TEST_HNS_BUCKET not in fs.dircache


class TestExtendedGcsFileSystemCacheHelpers:
    """Unit tests for the shared low-level dircache primitives."""

    def test_cache_drop_entries_removes_named_entries(self):
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        parent = f"{TEST_HNS_BUCKET}/p"
        fs.dircache[parent] = [
            {"name": f"{parent}/a", "type": "file"},
            {"name": f"{parent}/a", "type": "directory"},
            {"name": f"{parent}/b", "type": "file"},
            {"name": f"{parent}/c", "type": "file"},
        ]

        fs._cache_drop_entries(
            parent, {f"{parent}/a", f"{parent}/c"}, entry_type="file"
        )

        assert fs.dircache[parent] == [
            {"name": f"{parent}/a", "type": "directory"},
            {"name": f"{parent}/b", "type": "file"},
        ]

    def test_cache_drop_entries_noop_when_parent_uncached(self):
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        parent = f"{TEST_HNS_BUCKET}/p"

        # Must not raise and must not materialize the missing key.
        fs._cache_drop_entries(parent, {f"{parent}/a"})

        assert parent not in fs.dircache

    def test_cache_add_entry_appends_to_parent(self):
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        parent = f"{TEST_HNS_BUCKET}/p"
        existing = {"name": f"{parent}/a", "type": "directory", "metageneration": 7}
        same_name_file = {"name": f"{parent}/a", "type": "file"}
        new_entry = {"name": f"{parent}/b", "type": "file"}
        fs.dircache[parent] = [existing]

        # Same name and type: preserves existing entry (and its metadata).
        fs._cache_add_entry(parent, {"name": f"{parent}/a", "type": "directory"})
        # Same name but different type (file vs directory): appended.
        fs._cache_add_entry(parent, same_name_file)
        # New entry: appended.
        fs._cache_add_entry(parent, new_entry)

        assert fs.dircache[parent] == [existing, same_name_file, new_entry]

    def test_cache_add_entry_noop_when_parent_uncached(self):
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        parent = f"{TEST_HNS_BUCKET}/p"

        fs._cache_add_entry(parent, {"name": f"{parent}/b", "type": "file"})

        assert parent not in fs.dircache

    def test_update_dircache_after_rename_clears_destination_descendants(self):
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        src = f"{TEST_HNS_BUCKET}/src"
        dst = f"{TEST_HNS_BUCKET}/dst"
        dst_child = f"{dst}/child"

        fs.dircache[TEST_HNS_BUCKET] = [
            {"name": src, "type": "directory"},
            {"name": dst, "type": "directory"},
        ]
        fs.dircache[src] = [{"name": f"{src}/new.txt", "type": "file"}]
        fs.dircache[f"{src}/nested"] = [
            {"name": f"{src}/nested/new.txt", "type": "file"}
        ]
        fs.dircache[dst] = [{"name": f"{dst}/old.txt", "type": "file"}]
        fs.dircache[dst_child] = [{"name": f"{dst_child}/old.txt", "type": "file"}]

        fs._update_dircache_after_rename(src, dst)

        assert src not in fs.dircache
        assert f"{src}/nested" not in fs.dircache
        assert dst not in fs.dircache
        assert dst_child not in fs.dircache
        assert [e["name"] for e in fs.dircache[TEST_HNS_BUCKET]] == [dst]

    @pytest.mark.parametrize("trailing_slash", ["", "/"])
    def test_update_dircache_after_rename_strips_protocol(self, trailing_slash):
        """Protocol-qualified paths (``gs://...``) and trailing slashes must
        mutate the same cache keys/entries as stripped paths, since the
        dircache stores names without protocol or trailing slash."""
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        src = f"{TEST_HNS_BUCKET}/src"
        dst = f"{TEST_HNS_BUCKET}/dst"

        fs.dircache[TEST_HNS_BUCKET] = [{"name": src, "type": "directory"}]
        fs.dircache[src] = [{"name": f"{src}/new.txt", "type": "file"}]
        fs.dircache[f"{src}/nested"] = [
            {"name": f"{src}/nested/new.txt", "type": "file"}
        ]

        # Callers such as _mv pass the raw (protocol-qualified) paths through.
        fs._update_dircache_after_rename(
            f"gs://{src}{trailing_slash}", f"gs://{dst}{trailing_slash}"
        )

        # Source and its descendants are dropped from the cache.
        assert src not in fs.dircache
        assert f"{src}/nested" not in fs.dircache
        # The source entry is removed from, and the stripped destination entry
        # added to, the parent listing.
        names = [e["name"] for e in fs.dircache[TEST_HNS_BUCKET]]
        assert names == [dst]


class TestExtendedGcsFileSystemMkdir:
    """Tests for the mkdir method in ExtendedGcsFileSystem."""

    def _get_create_folder_request(self, dir_path, recursive=False):
        """Constructs a CreateFolderRequest for testing."""
        bucket, folder_path = dir_path.split("/", 1)
        return storage_control_v2.CreateFolderRequest(
            parent=f"projects/_/buckets/{bucket}",
            folder_id=folder_path.rstrip("/") + "/",
            recursive=recursive,
            request_id=FIXED_REQUEST_ID,
        )

    @pytest.mark.parametrize("trailing_slash", ["", "/"])
    def test_hns_mkdir_success(self, gcs_hns, gcs_hns_mocks, trailing_slash):
        """Test successful HNS folder creation and parent dircache update."""
        gcsfs = gcs_hns
        dir_path = f"{TEST_HNS_BUCKET}/new_mkdir_dir"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["info"].side_effect = FileNotFoundError
            gcsfs.dircache[TEST_HNS_BUCKET] = []

            gcsfs.mkdir(f"{dir_path}{trailing_slash}")

            mocks["async_lookup_bucket_layout"].assert_called_once_with(TEST_HNS_BUCKET)
            expected_request = self._get_create_folder_request(dir_path)
            mocks["control_client"].create_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )
            mocks["super_mkdir"].assert_not_called()
            assert [e["name"] for e in gcsfs.dircache[TEST_HNS_BUCKET]] == [dir_path]

    def test_hns_mkdir_nested_success_with_create_parents(self, gcs_hns, gcs_hns_mocks):
        """Test successful HNS folder creation for a nested path with create_parents=True."""
        gcsfs = gcs_hns
        parent_dir = f"{TEST_HNS_BUCKET}/nested_parent"
        dir_path = f"{parent_dir}/new_nested_dir"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:

            def mock_info(path, *args, **kwargs):
                if path == parent_dir:
                    return {"type": "directory", "name": parent_dir}
                raise FileNotFoundError

            mocks["info"].side_effect = mock_info
            gcsfs.dircache[TEST_HNS_BUCKET] = [
                {"name": parent_dir, "type": "directory"}
            ]
            gcsfs.dircache[parent_dir] = []

            gcsfs.mkdir(dir_path, create_parents=True)

            mocks["async_lookup_bucket_layout"].assert_called_once_with(TEST_HNS_BUCKET)
            expected_request = self._get_create_folder_request(dir_path, recursive=True)
            mocks["control_client"].create_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )
            mocks["super_mkdir"].assert_not_called()
            assert [e["name"] for e in gcsfs.dircache[parent_dir]] == [dir_path]
            assert [e["name"] for e in gcsfs.dircache[TEST_HNS_BUCKET]] == [parent_dir]

    def test_hns_mkdir_nested_fails_if_create_parents_false(
        self, gcs_hns, gcs_hns_mocks
    ):
        """Test HNS mkdir fails for nested path if create_parents=False and parent doesn't exist."""
        gcsfs = gcs_hns
        dir_path = f"{TEST_HNS_BUCKET}/non_existent_parent/new_dir"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["info"].side_effect = FileNotFoundError
            mocks["control_client"].create_folder.side_effect = (
                api_exceptions.FailedPrecondition("failed due to a precondition error")
            )

            with pytest.raises(
                FileNotFoundError, match="failed due to a precondition error"
            ):
                gcsfs.mkdir(dir_path, create_parents=False)

            mocks["async_lookup_bucket_layout"].assert_called_once_with(TEST_HNS_BUCKET)
            expected_request = self._get_create_folder_request(dir_path)
            mocks["control_client"].create_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )
            mocks["super_mkdir"].assert_not_called()

    @pytest.mark.skipif(
        is_real_gcs(),
        reason="This test is only to check that create_folder is not called for non-HNS buckets.",
    )
    def test_mkdir_non_hns_bucket_falls_back(self, gcs_hns, gcs_hns_mocks):
        """Test that mkdir falls back to parent for non-HNS buckets."""
        gcsfs = gcs_hns
        dir_path = f"{TEST_HNS_BUCKET}/some_dir"

        with gcs_hns_mocks(layouts.STANDARD, gcsfs) as mocks:
            gcsfs.mkdir(dir_path)
            mocks["async_lookup_bucket_layout"].assert_called_once_with(TEST_HNS_BUCKET)
            mocks["control_client"].create_folder.assert_not_called()
            mocks["super_mkdir"].assert_called_once_with(dir_path, create_parents=False)

    def test_mkdir_in_non_existent_bucket_fails(self, gcs_hns, gcs_hns_mocks):
        """Test that mkdir fails when the target bucket does not exist."""
        gcsfs = gcs_hns
        bucket_name = f"gcsfs-non-existent-bucket-{uuid.uuid4()}"
        dir_path = f"{bucket_name}/some_dir"

        with gcs_hns_mocks(BucketLayout.UNKNOWN, gcsfs) as mocks:
            # Simulate the parent mkdir raising an error because the bucket doesn't exist
            mocks["super_mkdir"].side_effect = FileNotFoundError(
                f"Bucket {bucket_name} does not exist."
            )

            with pytest.raises(FileNotFoundError, match=f"{bucket_name}"):
                gcsfs.mkdir(dir_path, create_parents=False)

            mocks["async_lookup_bucket_layout"].assert_called_once_with(bucket_name)
            mocks["super_mkdir"].assert_called_once_with(dir_path, create_parents=False)
            mocks["control_client"].create_folder.assert_not_called()

    def test_mkdir_in_non_existent_bucket_with_create_parents_succeeds(
        self, gcs_hns, gcs_hns_mocks
    ):
        """Test that mkdir with create_parents=True creates the bucket."""
        gcsfs = gcs_hns
        bucket_name = f"gcsfs-bucket-mkdir-{uuid.uuid4()}"
        dir_path = f"{bucket_name}/some_dir"

        with gcs_hns_mocks(BucketLayout.UNKNOWN, gcsfs) as mocks:
            # Simulate the bucket not existing initially.
            mocks["info"].side_effect = FileNotFoundError

            gcsfs.mkdir(dir_path, create_parents=True)

            mocks["async_lookup_bucket_layout"].assert_called_once_with(bucket_name)
            # The call should fall back to the parent's mkdir to create the bucket.
            mocks["super_mkdir"].assert_called_once_with(dir_path, create_parents=True)
            mocks["control_client"].create_folder.assert_not_called()

    def test_mkdir_hns_bucket_with_create_parents_succeeds(
        self, gcs_hns, gcs_hns_mocks
    ):
        """Test mkdir with create_parents and enable_hierarchical_namespace creates an HNS bucket."""
        gcsfs = gcs_hns
        bucket_name = f"gcsfs-hns-bucket-mkdir-{uuid.uuid4()}"
        dir_path = f"{bucket_name}/some_dir"

        with gcs_hns_mocks(BucketLayout.UNKNOWN, gcsfs) as mocks:
            # All paths do not exist initially
            mocks["info"].side_effect = FileNotFoundError

            # This should create the HNS bucket `bucket_name` and then create `some_dir`
            gcsfs.mkdir(
                dir_path, create_parents=True, enable_hierarchical_namespace=True
            )

            # The call should fall back to the parent's mkdir to create the bucket.
            mocks["super_mkdir"].assert_called_once_with(
                bucket_name,
                create_parents=True,
                hierarchicalNamespace={"enabled": True},
                iamConfiguration={"uniformBucketLevelAccess": {"enabled": True}},
                acl=None,
                default_acl=None,
            )
            # After the bucket is created, the HNS path is taken to create the folder.
            expected_request = self._get_create_folder_request(dir_path, recursive=True)
            mocks["control_client"].create_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )
            mocks["async_lookup_bucket_layout"].assert_not_called()

    def test_mkdir_create_non_hns_bucket(self, gcs_hns, gcs_hns_mocks):
        """Test creating a new non-HNS bucket by default."""
        gcsfs = gcs_hns
        bucket_path = f"new-non-hns-bucket-{uuid.uuid4()}"

        with gcs_hns_mocks(layouts.STANDARD, gcsfs) as mocks:
            mocks["info"].side_effect = [
                FileNotFoundError,  # For the `exists` check before mkdir
                {"type": "directory", "name": bucket_path},  # For `exists` after
            ]

            assert not gcsfs.exists(bucket_path)
            gcsfs.mkdir(bucket_path)
            assert gcsfs.exists(bucket_path)

            mocks["control_client"].create_folder.assert_not_called()
            mocks["super_mkdir"].assert_called_once_with(
                bucket_path, create_parents=False
            )
            mocks["async_lookup_bucket_layout"].assert_not_called()

    def test_mkdir_create_bucket_with_parent_params(self, gcs_hns, gcs_hns_mocks):
        """Test creating a bucket passes parent-level parameters like enable_versioning."""
        gcsfs = gcs_hns
        bucket_path = f"new-versioned-bucket-{uuid.uuid4()}"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["info"].side_effect = [
                FileNotFoundError,  # For the `exists` check before mkdir
                {"type": "directory", "name": bucket_path},  # For `exists` after
            ]

            assert not gcsfs.exists(bucket_path)
            gcsfs.mkdir(
                bucket_path, enable_versioning=True, enable_object_retention=True
            )
            assert gcsfs.exists(bucket_path)

            mocks["super_mkdir"].assert_called_once_with(
                bucket_path,
                create_parents=False,
                enable_versioning=True,
                enable_object_retention=True,
            )
            mocks["async_lookup_bucket_layout"].assert_not_called()
            mocks["control_client"].create_folder.assert_not_called()

    def test_mkdir_enable_hierarchical_namespace(self, gcs_hns, gcs_hns_mocks):
        """Test creating a new HNS-enabled bucket."""
        gcsfs = gcs_hns
        bucket_path = f"new-hns-bucket-{uuid.uuid4()}"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["info"].side_effect = [
                FileNotFoundError,  # For the `exists` check before mkdir
                {"type": "directory", "name": bucket_path},  # For `exists` after
            ]

            assert not gcsfs.exists(bucket_path)
            gcsfs.mkdir(bucket_path, enable_hierarchical_namespace=True)
            assert gcsfs.exists(bucket_path)

            mocks["control_client"].create_folder.assert_not_called()
            mocks["super_mkdir"].assert_called_once_with(
                bucket_path,
                create_parents=False,
                hierarchicalNamespace={"enabled": True},
                iamConfiguration={"uniformBucketLevelAccess": {"enabled": True}},
                acl=None,
                default_acl=None,
            )
            mocks["async_lookup_bucket_layout"].assert_not_called()

    def test_mkdir_existing_hns_folder_is_noop(self, gcs_hns, gcs_hns_mocks):
        """Test that calling mkdir on an existing HNS folder is a no-op."""
        gcsfs = gcs_hns
        dir_path = f"{TEST_HNS_BUCKET}/existing_dir"
        gcsfs.touch(f"{dir_path}/file.txt")

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["info"].return_value = {"type": "directory", "name": dir_path}

            assert gcsfs.exists(dir_path)
            gcsfs.mkdir(dir_path)
            assert gcsfs.exists(dir_path)

            mocks["control_client"].create_folder.assert_not_called()
            mocks["super_mkdir"].assert_not_called()
            mocks["async_lookup_bucket_layout"].assert_called_once_with(TEST_HNS_BUCKET)

    def test_mkdir_existing_file_raises_error(self, gcs_hns, gcs_hns_mocks):
        """Test that calling mkdir on a path occupied by an existing file raises FileExistsError."""
        gcsfs = gcs_hns
        file_path = f"{TEST_HNS_BUCKET}/existing_file"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["info"].return_value = {"type": "file", "name": file_path}

            with pytest.raises(FileExistsError, match="A file already exists"):
                gcsfs.mkdir(file_path)

            mocks["control_client"].create_folder.assert_not_called()
            mocks["super_mkdir"].assert_not_called()

    def test_mkdir_with_placement_string(self, gcs_hns, gcs_hns_mocks):
        """Test mkdir with placement as a string (Zonal bucket)."""
        gcsfs = gcs_hns
        bucket_path = "new-zonal-bucket"
        placement = "us-central1-a"

        with gcs_hns_mocks(BucketLayout.UNKNOWN, gcsfs) as mocks:
            mocks["info"].side_effect = FileNotFoundError

            gcsfs.mkdir(bucket_path, placement=placement)

            mocks["super_mkdir"].assert_called_once()
            call_args = mocks["super_mkdir"].call_args
            assert call_args[0][0] == bucket_path
            assert call_args[1]["customPlacementConfig"] == {
                "dataLocations": [placement]
            }
            assert call_args[1]["hierarchicalNamespace"] == {"enabled": True}
            assert call_args[1]["storageClass"] == "RAPID"

    def test_mkdir_with_placement_creates_bucket_and_folders(
        self, gcs_hns, gcs_hns_mocks
    ):
        """Test mkdir with placement creates bucket and folders."""
        gcsfs = gcs_hns
        bucket_name = f"new-zonal-bucket-{uuid.uuid4()}"
        dir_path = f"{bucket_name}/some/dir"
        placement = "us-central1-a"
        location = "us-central1"

        with gcs_hns_mocks(BucketLayout.UNKNOWN, gcsfs) as mocks:
            # Simulate bucket not existing initially.
            mocks["info"].side_effect = FileNotFoundError

            gcsfs.mkdir(
                dir_path, create_parents=True, placement=placement, location=location
            )

            # Verify bucket creation via super()._mkdir
            mocks["super_mkdir"].assert_called_once()
            call_args = mocks["super_mkdir"].call_args
            assert call_args[0][0] == bucket_name
            assert call_args[1]["create_parents"] is True
            assert call_args[1]["customPlacementConfig"] == {
                "dataLocations": [placement]
            }
            assert call_args[1]["hierarchicalNamespace"] == {"enabled": True}
            assert call_args[1]["location"] == location
            assert call_args[1]["storageClass"] == "RAPID"

            # Verify folder creation via control_client.create_folder
            expected_request = self._get_create_folder_request(dir_path, recursive=True)
            mocks["control_client"].create_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )


class TestExtendedGcsFileSystemMakedirs:
    """Tests for the makedirs method in ExtendedGcsFileSystem."""

    def _get_create_folder_request(self, dir_path, recursive=True):
        """Constructs a CreateFolderRequest for testing."""
        bucket, folder_path = dir_path.split("/", 1)
        return storage_control_v2.CreateFolderRequest(
            parent=f"projects/_/buckets/{bucket}",
            folder_id=folder_path.rstrip("/") + "/",
            recursive=recursive,
            request_id=FIXED_REQUEST_ID,
        )

    def test_hns_makedirs_success(self, gcs_hns, gcs_hns_mocks):
        """Test successful HNS folder creation via makedirs."""
        gcsfs = gcs_hns
        parent_dir = f"{TEST_HNS_BUCKET}/new_dir"
        dir_path = f"{parent_dir}/nested_dir"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            folder_exists = False

            def mock_info(path, *args, **kwargs):
                if path == TEST_HNS_BUCKET:
                    return {"type": "directory", "name": TEST_HNS_BUCKET}
                if path == dir_path:
                    if folder_exists:
                        return {"type": "directory", "name": dir_path}
                    raise FileNotFoundError
                raise FileNotFoundError

            mocks["info"].side_effect = mock_info
            gcsfs.dircache[TEST_HNS_BUCKET] = []

            assert not gcsfs.exists(dir_path)
            gcsfs.makedirs(dir_path)
            folder_exists = True
            assert gcsfs.exists(dir_path)

            mocks["async_lookup_bucket_layout"].assert_called_once_with(TEST_HNS_BUCKET)
            expected_request = self._get_create_folder_request(dir_path, recursive=True)
            mocks["control_client"].create_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )
            mocks["super_makedirs"].assert_not_called()
            assert [e["name"] for e in gcsfs.dircache[TEST_HNS_BUCKET]] == [parent_dir]
            assert parent_dir not in gcsfs.dircache

    def test_hns_makedirs_existing_dir_exist_ok_true(self, gcs_hns, gcs_hns_mocks):
        """Test makedirs when folder already exists and exist_ok=True (no-op)."""
        gcsfs = gcs_hns
        dir_path = f"{TEST_HNS_BUCKET}/existing_dir"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:

            def mock_info(path, *args, **kwargs):
                if path == TEST_HNS_BUCKET:
                    return {"type": "directory", "name": TEST_HNS_BUCKET}
                if path == dir_path:
                    return {"type": "directory", "name": dir_path}
                raise FileNotFoundError

            mocks["info"].side_effect = mock_info

            gcsfs.makedirs(dir_path, exist_ok=True)

            mocks["async_lookup_bucket_layout"].assert_called_once_with(TEST_HNS_BUCKET)
            mocks["control_client"].create_folder.assert_not_called()
            mocks["super_makedirs"].assert_not_called()

    def test_hns_makedirs_existing_dir_exist_ok_false(self, gcs_hns, gcs_hns_mocks):
        """Test makedirs raises FileExistsError if folder exists and exist_ok=False."""
        gcsfs = gcs_hns
        dir_path = f"{TEST_HNS_BUCKET}/existing_dir"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:

            def mock_info(path, *args, **kwargs):
                if path == TEST_HNS_BUCKET:
                    return {"type": "directory", "name": TEST_HNS_BUCKET}
                if path == dir_path:
                    return {"type": "directory", "name": dir_path}
                raise FileNotFoundError

            mocks["info"].side_effect = mock_info

            with pytest.raises(FileExistsError, match="Directory already exists"):
                gcsfs.makedirs(dir_path, exist_ok=False)

            mocks["async_lookup_bucket_layout"].assert_called_once_with(TEST_HNS_BUCKET)
            mocks["control_client"].create_folder.assert_not_called()
            mocks["super_makedirs"].assert_not_called()

    def test_hns_makedirs_existing_file_error(self, gcs_hns, gcs_hns_mocks):
        """Test makedirs raises FileExistsError if a file exists at the path (regardless of exist_ok)."""
        gcsfs = gcs_hns
        file_path = f"{TEST_HNS_BUCKET}/existing_file"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:

            def mock_info(path, *args, **kwargs):
                if path == TEST_HNS_BUCKET:
                    return {"type": "directory", "name": TEST_HNS_BUCKET}
                if path == file_path:
                    return {"type": "file", "name": file_path}
                raise FileNotFoundError

            mocks["info"].side_effect = mock_info

            with pytest.raises(FileExistsError, match="A file already exists"):
                gcsfs.makedirs(file_path, exist_ok=True)

            with pytest.raises(FileExistsError, match="A file already exists"):
                gcsfs.makedirs(file_path, exist_ok=False)

            mocks["control_client"].create_folder.assert_not_called()
            mocks["super_makedirs"].assert_not_called()

    def test_makedirs_non_hns_bucket_is_noop(self, gcs_hns, gcs_hns_mocks):
        """Test that makedirs is a no-op for non-HNS buckets and does not fall back to super_makedirs."""
        gcsfs = gcs_hns
        dir_path = f"{TEST_HNS_BUCKET}/some_dir/nested"

        with gcs_hns_mocks(layouts.STANDARD, gcsfs) as mocks:

            def mock_info(path, *args, **kwargs):
                if path == TEST_HNS_BUCKET:
                    return {"type": "directory", "name": TEST_HNS_BUCKET}
                raise FileNotFoundError

            mocks["info"].side_effect = mock_info

            gcsfs.makedirs(dir_path)
            mocks["async_lookup_bucket_layout"].assert_called_once_with(TEST_HNS_BUCKET)
            mocks["control_client"].create_folder.assert_not_called()
            mocks["super_makedirs"].assert_not_called()

    def test_makedirs_non_existent_bucket_raises_error(self, gcs_hns, gcs_hns_mocks):
        """Test that makedirs on a folder path in a non-existent bucket raises FileNotFoundError."""
        gcsfs = gcs_hns
        bucket_name = f"gcsfs-non-existent-bucket-{uuid.uuid4()}"
        dir_path = f"{bucket_name}/some_dir/nested"

        with gcs_hns_mocks(BucketLayout.UNKNOWN, gcsfs) as mocks:
            mocks["info"].side_effect = FileNotFoundError

            with pytest.raises(FileNotFoundError, match="Bucket does not exist"):
                gcsfs.makedirs(dir_path)

            mocks["control_client"].create_folder.assert_not_called()
            mocks["super_makedirs"].assert_not_called()

    @pytest.mark.parametrize("exist_ok", [True, False])
    def test_makedirs_bucket_only_checks_existence(
        self, gcs_hns, gcs_hns_mocks, exist_ok
    ):
        """Test makedirs on bucket path raises FileNotFoundError if bucket
        doesn't exist, and FileExistsError if exists and not exist_ok."""
        gcsfs = gcs_hns
        bucket_path = f"new-bucket-{uuid.uuid4()}"

        # Case 1: Bucket does not exist
        with gcs_hns_mocks(BucketLayout.UNKNOWN, gcsfs) as mocks:
            mocks["info"].side_effect = FileNotFoundError
            with pytest.raises(FileNotFoundError, match="Bucket does not exist"):
                gcsfs.makedirs(bucket_path, exist_ok=exist_ok)

        # Case 2: Bucket exists
        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["info"].return_value = {"type": "directory", "name": bucket_path}
            if not exist_ok:
                with pytest.raises(FileExistsError, match="Bucket already exists"):
                    gcsfs.makedirs(bucket_path, exist_ok=False)
            else:
                gcsfs.makedirs(bucket_path, exist_ok=True)


class TestExtendedGcsFileSystemFind:
    """Tests for the find method in ExtendedGcsFileSystem."""

    def test_hns_find_withdirs(
        self,
        gcs_hns,
        gcs_hns_mocks,
    ):
        """Test find with withdirs=True returns files and directories."""
        base_path = f"{TEST_HNS_BUCKET}/find_test"
        file1_path = f"{base_path}/file1.txt"
        nested_file_path = f"{base_path}/sub/file2.txt"
        empty_dir_path = f"{base_path}/empty"
        # Mock results from GCSFileSystem._find (files only)
        mock_files = {
            file1_path: {"name": file1_path, "type": "file", "size": 10},
            nested_file_path: {"name": nested_file_path, "type": "file", "size": 20},
        }
        # Mock results from storage_control.list_folders
        mock_folders = [
            get_mock_folder("find_test/sub"),
            get_mock_folder("find_test/empty"),
            get_mock_folder("find_test"),
        ]
        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcs_hns) as mocks:
            mocks["super_find"].return_value = mock_files
            mocks["control_client"].list_folders.return_value = AsyncIter(mock_folders)

            result = gcs_hns.find(base_path, withdirs=True)

            assert len(result) == 5
            assert base_path in result
            assert file1_path in result
            assert f"{base_path}/sub" in result
            assert empty_dir_path in result
            assert nested_file_path in result

            # Verify that the parent find was called correctly to fetch files
            mocks["super_find"].assert_called_once()
            call_args, call_kwargs = mocks["super_find"].call_args
            assert call_args[0] == base_path
            assert call_kwargs.get("withdirs") is False
            assert call_kwargs.get("detail") is True

            # Assert that list_folders was called with the correct request
            expected_folder_id = "find_test/"
            expected_parent = f"projects/_/buckets/{TEST_HNS_BUCKET}"
            expected_request = storage_control_v2.ListFoldersRequest(
                parent=expected_parent,
                prefix=expected_folder_id,
                request_id=FIXED_REQUEST_ID,
            )
            mocks["control_client"].list_folders.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )

    def test_hns_find_withdirs_detail(self, gcs_hns, gcs_hns_mocks):
        """Test find with withdirs=True and detail=True returns a dict."""
        base_path = f"{TEST_HNS_BUCKET}/find_test"
        file1_path = f"{base_path}/file1.txt"
        nested_file_path = f"{base_path}/sub/file2.txt"
        empty_dir_path = f"{base_path}/empty"
        # Mock results from GCSFileSystem._find (files only)
        mock_files = {
            file1_path: {"name": file1_path, "type": "file", "size": 10},
            nested_file_path: {"name": nested_file_path, "type": "file", "size": 20},
        }
        # Mock results from storage_control.list_folders
        mock_folders = [
            get_mock_folder("find_test/sub"),
            get_mock_folder("find_test/empty"),
            get_mock_folder("find_test"),
        ]
        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcs_hns) as mocks:
            mocks["super_find"].return_value = mock_files
            mocks["control_client"].list_folders.return_value = AsyncIter(mock_folders)
            result = gcs_hns.find(base_path, withdirs=True, detail=True)

            assert isinstance(result, dict)
            assert len(result) == 5
            assert file1_path in result
            assert result[file1_path]["type"] == "file"
            assert empty_dir_path in result
            assert result[empty_dir_path]["type"] == "directory"

            # Verify that the parent find was called correctly to fetch files
            mocks["super_find"].assert_called_once()
            call_args, call_kwargs = mocks["super_find"].call_args
            assert call_args[0] == base_path
            assert call_kwargs.get("withdirs") is False
            assert call_kwargs.get("detail") is True

            # Assert that list_folders was called with the correct request
            expected_folder_id = "find_test/"
            expected_parent = f"projects/_/buckets/{TEST_HNS_BUCKET}"
            expected_request = storage_control_v2.ListFoldersRequest(
                parent=expected_parent,
                prefix=expected_folder_id,
                request_id=FIXED_REQUEST_ID,
            )
            mocks["control_client"].list_folders.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )

    def test_hns_find_withdirs_maxdepth(self, gcs_hns, gcs_hns_mocks):
        """Test find with withdirs=True respects maxdepth."""
        base_path = f"{TEST_HNS_BUCKET}/find_test"
        file1_path = f"{base_path}/file1.txt"
        nested_file_path = f"{base_path}/sub/file2.txt"
        empty_dir_path = f"{base_path}/empty"
        # Mock results from GCSFileSystem._find (files only)
        mock_files = {
            file1_path: {"name": file1_path, "type": "file", "size": 10},
            nested_file_path: {"name": nested_file_path, "type": "file", "size": 20},
        }
        # Mock results from storage_control.list_folders
        mock_folders = [
            get_mock_folder("find_test/sub"),
            get_mock_folder("find_test/empty"),
            get_mock_folder("find_test"),
        ]
        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcs_hns) as mocks:
            mocks["super_find"].return_value = mock_files
            mocks["control_client"].list_folders.return_value = AsyncIter(mock_folders)
            result = gcs_hns.find(base_path, withdirs=True, maxdepth=1)

            assert len(result) == 4
            assert base_path in result
            assert file1_path in result
            assert f"{base_path}/sub" in result
            assert empty_dir_path in result
            assert nested_file_path not in result

            # Verify that the parent find was called correctly to fetch files
            mocks["super_find"].assert_called_once()
            _, call_kwargs = mocks["super_find"].call_args
            assert call_kwargs.get("withdirs") is False
            assert call_kwargs.get("detail") is True
            assert call_kwargs.get("maxdepth") is None

            # Assert that list_folders was called with the correct request
            expected_folder_id = "find_test/"
            expected_parent = f"projects/_/buckets/{TEST_HNS_BUCKET}"
            expected_request = storage_control_v2.ListFoldersRequest(
                parent=expected_parent,
                prefix=expected_folder_id,
                request_id=FIXED_REQUEST_ID,
            )
            mocks["control_client"].list_folders.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )

    def test_hns_find_withdirs_versions(self, gcs_hns, gcs_hns_mocks):
        """Test find with withdirs=True and versions=True."""
        base_path = f"{TEST_HNS_BUCKET}/find_test"
        file1_path = f"{base_path}/file1.txt"
        nested_file_path = f"{base_path}/sub/file2.txt"
        # Mock results from GCSFileSystem._find (files only)
        mock_files = {
            file1_path: {"name": file1_path, "type": "file", "size": 10},
            nested_file_path: {"name": nested_file_path, "type": "file", "size": 20},
            f"{file1_path}#v2": {
                "name": file1_path,
                "type": "file",
                "generation": "v2",
            },
            f"{file1_path}#v1": {
                "name": file1_path,
                "type": "file",
                "generation": "v1",
            },
        }
        # Mock results from storage_control.list_folders
        mock_folders = [
            get_mock_folder("find_test/sub"),
            get_mock_folder("find_test/empty"),
            get_mock_folder("find_test"),
        ]

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcs_hns) as mocks:
            mocks["super_find"].return_value = mock_files
            mocks["control_client"].list_folders.return_value = AsyncIter(mock_folders)
            result = gcs_hns.find(base_path, withdirs=True, versions=True)

            assert len(result) == 7
            assert base_path in result
            assert file1_path in result  # The unversioned path
            assert f"{file1_path}#v1" in result
            assert f"{file1_path}#v2" in result
            assert nested_file_path in result

            # Verify super_find call
            mocks["super_find"].assert_called_once()
            _, call_kwargs = mocks["super_find"].call_args
            assert call_kwargs.get("versions") is True

            # Assert that list_folders was called with the correct request
            expected_folder_id = "find_test/"
            expected_parent = f"projects/_/buckets/{TEST_HNS_BUCKET}"
            expected_request = storage_control_v2.ListFoldersRequest(
                parent=expected_parent,
                prefix=expected_folder_id,
                request_id=FIXED_REQUEST_ID,
            )
            mocks["control_client"].list_folders.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )

    def test_hns_find_partial_prefix(self, gcs_hns, gcs_hns_mocks):
        """Test find with a partial folder prefix (Issue #830)."""
        base_path = f"{TEST_HNS_BUCKET}/find_test"
        prefix = "empty_folder_"
        # Mock results from storage_control.list_folders
        # We return folders that match the partial prefix and some that don't
        mock_folders = [
            get_mock_folder("find_test/empty_folder_1"),
            get_mock_folder("find_test/empty_folder_2"),
            get_mock_folder("find_test/other_folder"),
        ]

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcs_hns) as mocks:
            mocks["super_find"].return_value = {}  # No files
            mocks["control_client"].list_folders.return_value = AsyncIter(mock_folders)

            result = gcs_hns.find(base_path, withdirs=True, prefix=prefix)

            # Should only contain folders matching the prefix
            assert len(result) == 2
            assert f"{base_path}/empty_folder_1" in result
            assert f"{base_path}/empty_folder_2" in result
            assert f"{base_path}/other_folder" not in result

            # Assert that list_folders was called with the correct request
            # It should go up to the nearest slash (find_test/)
            expected_folder_id = "find_test/"
            expected_parent = f"projects/_/buckets/{TEST_HNS_BUCKET}"
            expected_request = storage_control_v2.ListFoldersRequest(
                parent=expected_parent,
                prefix=expected_folder_id,
                request_id=FIXED_REQUEST_ID,
            )
            mocks["control_client"].list_folders.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )

    def test_find_non_hns_falls_back(self, gcs_hns, gcs_hns_mocks):
        """Test that find falls back to parent implementation for non-HNS"""
        base_path = f"{TEST_HNS_BUCKET}/find_test"
        with gcs_hns_mocks(layouts.STANDARD, gcs_hns) as mocks:
            gcs_hns.find(base_path, withdirs=True)
            mocks["super_find"].assert_called_with(
                base_path,
                withdirs=True,
                detail=False,
                prefix="",
                versions=False,
                maxdepth=None,
            )
            mocks["control_client"].list_folders.assert_not_called()

    def test_find_on_non_existent_path_returns_empty(self, gcs_hns, gcs_hns_mocks):
        """Unit test for find on a non-existent path returning an empty list."""
        gcs = gcs_hns
        bucket = "test-bucket"
        path = f"{bucket}/does/not/exist"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcs) as mocks:
            # Mock the underlying find/list calls to return empty results
            mocks["super_find"].return_value = {}
            mocks["control_client"].list_folders.return_value = AsyncIter([])

            result = gcs.find(path, withdirs=True)

            assert result == []
            mocks["super_find"].assert_called_once()
            mocks["control_client"].list_folders.assert_called_once()

    def test_find_on_non_existent_bucket_raises_error(self, gcs_hns, gcs_hns_mocks):
        """Unit test for find on a non-existent bucket raising FileNotFoundError."""
        gcs = gcs_hns
        bucket = "non-existent-bucket"
        path = f"{bucket}/some/path"

        with gcs_hns_mocks(BucketLayout.UNKNOWN, gcs) as mocks:
            # Mock the super `_find` to simulate the GCS API error.
            mocks["super_find"].side_effect = FileNotFoundError(bucket)

            with pytest.raises(FileNotFoundError):
                gcs.find(path)

            mocks["super_find"].assert_called_once()
            mocks["control_client"].list_folders.assert_not_called()

    def test_find_list_folders_api_fails(self, gcs_hns, gcs_hns_mocks):
        """Test that find propagates exceptions from the list_folders API call."""
        gcs = gcs_hns
        path = f"{TEST_HNS_BUCKET}/some/path"
        error_message = "API Internal Error"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcs) as mocks:
            # Simulate the list_folders call failing
            mocks["control_client"].list_folders.side_effect = (
                api_exceptions.InternalServerError(error_message)
            )
            # super_find should still complete successfully
            mocks["super_find"].return_value = {}

            with pytest.raises(api_exceptions.InternalServerError, match=error_message):
                gcs.find(path, withdirs=True)


# This test class validates that info API retrieves folder data for HNS buckets.
class TestExtendedGcsFileSystemInternal:
    """Unit tests for internal methods and overrides in ExtendedGcsFileSystem."""

    @pytest.mark.asyncio
    async def test_is_bucket_hns_enabled_true_hierarchical(self):
        """Verifies HNS is enabled when bucket layout is STANDARD_HIERARCHICAL."""
        fs = ExtendedGcsFileSystem(token="anon")
        with mock.patch.object(
            fs, "_lookup_bucket_layout", return_value=layouts.STANDARD_HIERARCHICAL
        ):
            assert await fs._is_bucket_hns_enabled("my-bucket") is True

    @pytest.mark.asyncio
    async def test_is_bucket_hns_enabled_true_zonal_hierarchical(self):
        """Verifies HNS is enabled when bucket layout is ZONAL_HIERARCHICAL."""
        fs = ExtendedGcsFileSystem(token="anon")
        with mock.patch.object(
            fs, "_lookup_bucket_layout", return_value=layouts.ZONAL_HIERARCHICAL
        ):
            assert await fs._is_bucket_hns_enabled("my-bucket") is True

    @pytest.mark.asyncio
    async def test_is_bucket_hns_enabled_true_hns_rcu(self):
        """Verifies HNS is enabled when bucket layout is HIERARCHICAL_RCU."""
        fs = ExtendedGcsFileSystem(token="anon")
        with mock.patch.object(
            fs, "_lookup_bucket_layout", return_value=layouts.HIERARCHICAL_RCU
        ):
            assert await fs._is_bucket_hns_enabled("my-bucket") is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "bucket_layout",
        [
            layouts.STANDARD,
            layouts.STANDARD_RCU,
            BucketLayout.UNKNOWN,
        ],
    )
    async def test_is_bucket_hns_enabled_false(self, bucket_layout):
        """Verifies HNS is disabled for non-hierarchical bucket layouts."""
        fs = ExtendedGcsFileSystem(token="anon")
        with mock.patch.object(fs, "_lookup_bucket_layout", return_value=bucket_layout):
            assert await fs._is_bucket_hns_enabled("my-bucket") is False

    @pytest.mark.asyncio
    async def test_is_bucket_hns_enabled_exception_handling(self):
        """
        Verifies that if _lookup_bucket_layout fails, the error propagates
        instead of silently treating the bucket as non-HNS.
        """
        fs = ExtendedGcsFileSystem(token="anon")

        with mock.patch.object(
            fs, "_lookup_bucket_layout", side_effect=Exception("API Error")
        ):
            with pytest.raises(Exception, match="API Error"):
                await fs._is_bucket_hns_enabled("error-bucket")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "bucket_layout, expected_zonal, expected_rcu, expected_grpc, expected_hns",
        [
            (layouts.ZONAL_HIERARCHICAL, True, False, True, True),
            (layouts.STANDARD_HIERARCHICAL, False, False, False, True),
            (layouts.STANDARD, False, False, False, False),
            (layouts.STANDARD_RCU, False, True, True, False),
            (layouts.HIERARCHICAL_RCU, False, True, True, True),
            (layouts.STANDARD_RAPID_CACHE, False, False, False, False),
            (layouts.HIERARCHICAL_RAPID_CACHE, False, False, False, True),
            (BucketLayout.UNKNOWN, False, False, False, False),
        ],
    )
    async def test_routing_helpers(
        self, bucket_layout, expected_zonal, expected_rcu, expected_grpc, expected_hns
    ):
        """Verifies the routing helpers and the BucketLayout properties across all layouts."""
        fs = ExtendedGcsFileSystem(token="anon")
        with mock.patch.object(fs, "_lookup_bucket_layout", return_value=bucket_layout):
            assert await fs._is_zonal_bucket("my-bucket") is expected_zonal
            assert await fs._is_rcu_bucket("my-bucket") is expected_rcu
            assert await fs._uses_grpc_data_path("my-bucket") is expected_grpc
            assert await fs._is_bucket_hns_enabled("my-bucket") is expected_hns
        assert bucket_layout.is_zonal is expected_zonal
        assert bucket_layout.is_rcu is expected_rcu
        assert bucket_layout.uses_grpc_data_path is expected_grpc
        assert bucket_layout.is_hierarchical is expected_hns

    @pytest.mark.asyncio
    async def test_uses_grpc_data_path_looks_up_layout_once(self):
        """The data-path check resolves the layout with a single lookup."""
        fs = ExtendedGcsFileSystem(token="anon")
        with (
            mock.patch.object(
                fs,
                "_get_bucket_layout",
                new_callable=mock.AsyncMock,
                return_value=BucketLayout.UNKNOWN,
            ) as mock_get_layout,
            mock.patch.object(
                fs, "_lookup_bucket_layout", wraps=fs._lookup_bucket_layout
            ) as lookup,
        ):
            assert await fs._uses_grpc_data_path("unknown-layout-bucket") is False

        lookup.assert_awaited_once_with("unknown-layout-bucket")
        mock_get_layout.assert_awaited_once_with("unknown-layout-bucket")

    @pytest.mark.asyncio
    async def test_get_directory_info_hns_success(self):
        """
        Verifies _get_directory_info uses storage_control_client.get_folder when HNS is enabled.
        """
        fs = ExtendedGcsFileSystem(token="anon")
        fs._storage_control_client = mock.AsyncMock()

        path = "bucket/folder"
        bucket = "bucket"
        key = "folder"

        # Mock the Storage Control API response
        mock_response = mock.Mock()
        mock_response.create_time = "2024-01-01T12:00:00Z"
        mock_response.update_time = "2024-01-02T12:00:00Z"
        mock_response.metageneration = "10"

        fs._storage_control_client.get_folder.return_value = mock_response

        # Force HNS enabled path
        with (
            mock.patch.object(fs, "_is_bucket_hns_enabled", return_value=True),
            mock.patch(
                "gcsfs.core.GCSFileSystem._get_directory_info"
            ) as mock_super_method,
        ):
            info = await fs._get_directory_info(path, bucket, key, generation=None)

            # Verify the returned structure matches expected directory metadata
            assert info["bucket"] == bucket
            assert info["name"] == path
            assert info["type"] == "directory"
            assert info["storageClass"] == "DIRECTORY"
            assert info["ctime"] == mock_response.create_time

            # Verify correct API call
            fs._storage_control_client.get_folder.assert_called_once()
            call_kwargs = fs._storage_control_client.get_folder.call_args[1]
            # Verify resource name format in the request
            assert (
                "projects/_/buckets/bucket/folders/folder"
                == call_kwargs["request"].name
            )
            assert call_kwargs["request"].request_id
            mock_super_method.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_directory_info_hns_not_found(self):
        """
        Verifies _get_directory_info raises FileNotFoundError if the folder is missing in HNS bucket.
        """
        fs = ExtendedGcsFileSystem(token="anon")
        fs._storage_control_client = mock.AsyncMock()

        # Mock NotFound exception fromExtendedGCSFileSystem the API
        fs._storage_control_client.get_folder.side_effect = api_exceptions.NotFound(
            "Folder not found"
        )

        with mock.patch.object(fs, "_is_bucket_hns_enabled", return_value=True):
            with pytest.raises(FileNotFoundError):
                await fs._get_directory_info(
                    "bucket/missing", "bucket", "missing", None
                )

    @pytest.mark.asyncio
    async def test_get_directory_info_hns_generic_error(self):
        """
        Verifies that unexpected exceptions during HNS lookup are logged and re-raised.
        """
        fs = ExtendedGcsFileSystem(token="anon")
        fs._storage_control_client = mock.AsyncMock()

        test_exception = Exception("Unexpected API Failure")
        fs._storage_control_client.get_folder.side_effect = test_exception

        with (
            mock.patch.object(fs, "_is_bucket_hns_enabled", return_value=True),
            mock.patch("gcsfs.extended_gcsfs.logger") as mock_logger,
        ):
            with pytest.raises(Exception) as exc_info:
                await fs._get_directory_info("bucket/err", "bucket", "err", None)

            assert exc_info.value is test_exception
            mock_logger.error.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_directory_info_fallback_non_hns(self):
        """
        Verifies that we fall back to the superclass (standard GCS) implementation
        if the bucket is NOT HNS-enabled.
        """
        fs = ExtendedGcsFileSystem(token="anon")
        fs._storage_control_client = mock.AsyncMock()

        # We patch the superclass method on the class itself to verify delegation
        with (
            mock.patch.object(fs, "_is_bucket_hns_enabled", return_value=False),
            mock.patch(
                "gcsfs.core.GCSFileSystem._get_directory_info"
            ) as mock_super_method,
        ):
            expected_result = {"type": "directory", "mocked": True}
            mock_super_method.return_value = expected_result

            result = await fs._get_directory_info("bucket/std", "bucket", "std", None)

            assert result == expected_result
            mock_super_method.assert_called_once()
            fs._storage_control_client.get_folder.assert_not_called()


# This test class validates that list API retrieves all folders for HNS buckets.
class TestExtendedGcsFileSystemLs:
    """Unit tests for _do_list_objects in ExtendedGcsFileSystem."""

    @pytest.mark.asyncio
    async def test_ls_hns_enabled_delimiter(self):
        # Arrange: Mock the HNS check to return True
        with (
            mock.patch.object(
                ExtendedGcsFileSystem, "_is_bucket_hns_enabled", return_value=True
            ),
            mock.patch(
                "gcsfs.core.GCSFileSystem._do_list_objects", new_callable=mock.AsyncMock
            ) as mock_super_ls,
        ):
            fs = ExtendedGcsFileSystem(token="anon")

            # Act: Call _do_list_objects with delimiter="/"
            await fs._do_list_objects("gs://my-bucket/path", delimiter="/")

            # Assert: Verify includeFoldersAsPrefixes="true" is passed to the super method
            mock_super_ls.assert_called_once()
            _, kwargs = mock_super_ls.call_args
            assert kwargs.get("includeFoldersAsPrefixes") == "true"
            assert kwargs.get("delimiter") == "/"

    @pytest.mark.asyncio
    async def test_ls_hns_disabled(self):
        # Arrange: Mock the HNS check to return False
        with (
            mock.patch.object(
                ExtendedGcsFileSystem, "_is_bucket_hns_enabled", return_value=False
            ),
            mock.patch(
                "gcsfs.core.GCSFileSystem._do_list_objects", new_callable=mock.AsyncMock
            ) as mock_super_ls,
        ):
            fs = ExtendedGcsFileSystem(token="anon")

            # Act: Call _do_list_objects
            await fs._do_list_objects("gs://my-bucket/path", delimiter="/")

            # Assert: Verify includeFoldersAsPrefixes is NOT present
            mock_super_ls.assert_called_once()
            _, kwargs = mock_super_ls.call_args
            assert "includeFoldersAsPrefixes" not in kwargs

    @pytest.mark.asyncio
    async def test_ls_hns_enabled_non_slash_delimiter(self):
        # Arrange: HNS is enabled, but we use a different delimiter
        with (
            mock.patch.object(
                ExtendedGcsFileSystem, "_is_bucket_hns_enabled", return_value=True
            ),
            mock.patch(
                "gcsfs.core.GCSFileSystem._do_list_objects", new_callable=mock.AsyncMock
            ) as mock_super_ls,
        ):
            fs = ExtendedGcsFileSystem(token="anon")

            # Act: Call with an empty delimiter (or any non-slash)
            await fs._do_list_objects("gs://my-bucket/path", delimiter="")

            # Assert: Verify includeFoldersAsPrefixes is NOT present
            mock_super_ls.assert_called_once()
            _, kwargs = mock_super_ls.call_args
            assert "includeFoldersAsPrefixes" not in kwargs


class TestExtendedGcsFileSystemRmdir:
    """Unit tests for the rmdir method in ExtendedGcsFileSystem."""

    def _get_delete_folder_request(self, dir_path):
        """Constructs a DeleteFolderRequest for testing."""
        bucket, folder_path = dir_path.split("/", 1)
        expected_folder_name = f"projects/_/buckets/{bucket}/folders/{folder_path}"
        return storage_control_v2.DeleteFolderRequest(
            name=expected_folder_name, request_id=FIXED_REQUEST_ID
        )

    def test_hns_rmdir_success(self, gcs_hns, gcs_hns_mocks):
        """Test successful HNS empty directory deletion."""
        gcsfs = gcs_hns
        dir_name = "empty_dir"
        dir_path = f"{TEST_HNS_BUCKET}/{dir_name}"

        gcsfs.mkdir(f"{dir_path}/placeholder", create_parents=True)

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            # Configure mocks
            # 1. exists(dir_path) before rmdir should succeed.
            # 2. exists(dir_path) after rmdir should fail.
            mocks["info"].side_effect = [
                {"type": "directory", "name": dir_path},
                FileNotFoundError(dir_path),
            ]
            assert gcsfs.exists(dir_path)

            gcsfs.rmdir(dir_path)

            assert not gcsfs.exists(dir_path)
            mocks["async_lookup_bucket_layout"].assert_called_once_with(TEST_HNS_BUCKET)
            expected_request = self._get_delete_folder_request(dir_path)
            mocks["control_client"].delete_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )
            mocks["super_rmdir"].assert_not_called()

    @pytest.mark.skipif(
        is_real_gcs(),
        reason="This test is only to check that delete_folder is not called in case of non-HNS buckets."
        "In real GCS on non-HNS bucket there would be no empty directories to delete.",
    )
    def test_rmdir_non_hns_bucket_falls_back(self, gcs_hns, gcs_hns_mocks):
        """Test that rmdir falls back to parent for non-HNS buckets."""
        gcsfs = gcs_hns
        dir_path = f"{TEST_HNS_BUCKET}/some_dir"

        with gcs_hns_mocks(layouts.STANDARD, gcsfs) as mocks:
            gcsfs.rmdir(dir_path)

            mocks["async_lookup_bucket_layout"].assert_called_once_with(TEST_HNS_BUCKET)
            mocks["control_client"].delete_folder.assert_not_called()
            mocks["super_rmdir"].assert_called_once_with(dir_path)

    def test_hns_rmdir_non_empty_raises_os_error(self, gcs_hns, gcs_hns_mocks):
        """Test that HNS rmdir on a non-empty directory raises OSError."""
        gcsfs = gcs_hns
        dir_path = f"{TEST_HNS_BUCKET}/non_empty_dir"
        gcsfs.touch(f"{dir_path}/file.txt")

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["control_client"].delete_folder.side_effect = (
                api_exceptions.FailedPrecondition("")
            )

            with pytest.raises(OSError, match="Pre condition failed for rmdir"):
                gcsfs.rmdir(dir_path)

            mocks["async_lookup_bucket_layout"].assert_called_once_with(TEST_HNS_BUCKET)
            expected_request = self._get_delete_folder_request(dir_path)
            mocks["control_client"].delete_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )
            mocks["super_rmdir"].assert_not_called()

    def test_hns_rmdir_dne_raises_not_found(self, gcs_hns, gcs_hns_mocks):
        """Test that HNS rmdir on a non-existent directory raises FileNotFoundError."""
        gcsfs = gcs_hns
        dir_name = "dne_dir"
        dir_path = f"{TEST_HNS_BUCKET}/{dir_name}"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["control_client"].delete_folder.side_effect = api_exceptions.NotFound(
                ""
            )

            with pytest.raises(FileNotFoundError, match="rmdir failed for path"):
                gcsfs.rmdir(dir_path)

            mocks["async_lookup_bucket_layout"].assert_called_once_with(TEST_HNS_BUCKET)
            expected_request = self._get_delete_folder_request(dir_path)
            mocks["control_client"].delete_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )
            mocks["super_rmdir"].assert_not_called()

    def test_rmdir_on_file_raises_file_not_found(self, gcs_hns, gcs_hns_mocks):
        """
        Test that HNS rmdir on a file path raises FileNotFoundError.
        The API returns NotFound in this case.
        """
        gcsfs = gcs_hns
        file_name = "a_file.txt"
        file_path = f"{TEST_HNS_BUCKET}/{file_name}"
        gcsfs.touch(file_path)

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["control_client"].delete_folder.side_effect = api_exceptions.NotFound(
                ""
            )

            with pytest.raises(FileNotFoundError, match="rmdir failed for path"):
                gcsfs.rmdir(file_path)

            mocks["async_lookup_bucket_layout"].assert_called_once_with(TEST_HNS_BUCKET)
            expected_request = self._get_delete_folder_request(file_path)
            mocks["control_client"].delete_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )
            mocks["super_rmdir"].assert_not_called()

    def test_hns_rmdir_with_empty_subfolder_raises_os_error(
        self, gcs_hns, gcs_hns_mocks
    ):
        """Test that HNS rmdir on a directory with an empty subfolder raises OSError."""
        gcsfs = gcs_hns
        parent_dir = f"{TEST_HNS_BUCKET}/parent_dir"
        sub_dir = f"{parent_dir}/sub_dir"

        # Create an empty sub-directory
        gcsfs.touch(f"{sub_dir}/placeholder")
        gcsfs.rm(f"{sub_dir}/placeholder")

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["control_client"].delete_folder.side_effect = (
                api_exceptions.FailedPrecondition("Directory not empty")
            )

            with pytest.raises(OSError, match="Pre condition failed for rmdir"):
                gcsfs.rmdir(parent_dir)

            mocks["async_lookup_bucket_layout"].assert_called_once_with(TEST_HNS_BUCKET)
            expected_request = self._get_delete_folder_request(parent_dir)
            mocks["control_client"].delete_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )
            mocks["super_rmdir"].assert_not_called()

    def test_hns_rmdir_nested_directories_from_leaf(self, gcs_hns, gcs_hns_mocks):
        """Test deleting nested directories starting from the leaf."""
        gcsfs = gcs_hns
        parent_dir = f"{TEST_HNS_BUCKET}/parent"
        child_dir = f"{parent_dir}/child"
        grandchild_dir = f"{child_dir}/grandchild"

        # Create nested empty directories
        gcsfs.touch(f"{grandchild_dir}/placeholder")
        gcsfs.rm(f"{grandchild_dir}/placeholder")

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["info"].side_effect = [
                FileNotFoundError(grandchild_dir),
                FileNotFoundError(child_dir),
                FileNotFoundError(parent_dir),
            ]
            # Delete leaf first
            gcsfs.rmdir(grandchild_dir)
            assert not gcsfs.exists(grandchild_dir)

            # Delete child
            gcsfs.rmdir(child_dir)
            assert not gcsfs.exists(child_dir)

            # Delete parent
            gcsfs.rmdir(parent_dir)
            assert not gcsfs.exists(parent_dir)

            assert mocks["control_client"].delete_folder.call_count == 3
            mocks["super_rmdir"].assert_not_called()

    def test_rmdir_on_non_empty_hns_bucket_raises_http_error(
        self, gcs_hns, gcs_hns_mocks
    ):
        """Test that rmdir on a non-empty HNS bucket raises HttpError."""
        gcsfs = gcs_hns
        bucket_path = f"{TEST_HNS_BUCKET}"
        gcsfs.touch(f"{bucket_path}/file.txt")

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["super_rmdir"].side_effect = HttpError(
                {"code": 409, "message": "The bucket you tried to delete is not empty"}
            )

            with pytest.raises(
                HttpError, match="The bucket you tried to delete is not empty"
            ):
                gcsfs.rmdir(bucket_path)

            mocks["async_lookup_bucket_layout"].assert_not_called()
            mocks["control_client"].delete_folder.assert_not_called()
            mocks["super_rmdir"].assert_called_once_with(bucket_path)

    @pytest.mark.parametrize("trailing_slash", ["", "/"])
    def test_hns_rmdir_cache_invalidation(self, gcs_hns, gcs_hns_mocks, trailing_slash):
        """Test that HNS rmdir correctly invalidates and updates the cache."""
        gcsfs = gcs_hns
        base_dir = f"{TEST_HNS_BUCKET}/rmdir_cache_test"
        dir_to_delete = f"{base_dir}/dir_to_delete"
        sibling_dir = f"{base_dir}/sibling_dir"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            # --- Setup ---
            gcsfs.touch(f"{dir_to_delete}/file.txt")
            gcsfs.touch(f"{sibling_dir}/sibling_file.txt")
            # Configure mocks for the find() call to populate the cache.
            # 1. Mock the return value for the parent's _find() method, which is called
            #    to get all files. It should return a dictionary of file details.
            mocks["super_find"].return_value = {
                f"{dir_to_delete}/file.txt": {
                    "name": f"{dir_to_delete}/file.txt",
                    "type": "file",
                },
                f"{sibling_dir}/sibling_file.txt": {
                    "name": f"{sibling_dir}/sibling_file.txt",
                    "type": "file",
                },
            }

            # 2. Mock the return value for list_folders, which is called to get all
            #    explicit directory objects.
            mock_folders = [
                get_mock_folder("rmdir_cache_test/dir_to_delete"),
                get_mock_folder("rmdir_cache_test/sibling_dir"),
            ]
            mocks["control_client"].list_folders.return_value = AsyncIter(mock_folders)
            # --- Populate Cache ---
            # Use find() to deeply populate the cache for the entire base directory
            gcsfs.find(base_dir, withdirs=True)

            # --- Pre-Delete Assertions ---
            assert base_dir in gcsfs.dircache
            assert dir_to_delete in gcsfs.dircache
            assert sibling_dir in gcsfs.dircache

            # --- Empty the directory and perform rmdir ---
            # We must empty the directory on the backend for rmdir to succeed.
            # To avoid the broad cache invalidation from gcsfs.rm(), we use a
            # direct API call to delete the file. This keeps the parent caches
            # intact for the test assertions.
            file_to_delete = f"{dir_to_delete}/file.txt"
            bucket, key, _ = gcsfs.split_path(file_to_delete)
            gcsfs.call("DELETE", "b/{}/o/{}", bucket, key)

            gcsfs.rmdir(f"{dir_to_delete}{trailing_slash}")

            # --- Post-Delete Cache Assertions ---
            # 1. The deleted directory should be removed from the cache.
            assert dir_to_delete not in gcsfs.dircache

            # 2. The parent directory should still be in the cache.
            assert base_dir in gcsfs.dircache
            parent_listing = gcsfs.dircache[base_dir]

            # 3. The parent's listing should be updated, not cleared.
            # It should no longer contain the deleted directory.
            assert not any(e["name"] == dir_to_delete for e in parent_listing)

            # 4. The sibling directory should remain in the parent's listing.
            assert any(e["name"] == sibling_dir for e in parent_listing)

    def test_rmdir_on_non_empty_non_hns_bucket_raises_http_error(
        self, gcs_hns, gcs_hns_mocks
    ):
        """Test that rmdir on a non-empty non-HNS bucket raises HttpError."""
        gcsfs = gcs_hns
        bucket_path = f"{TEST_HNS_BUCKET}"
        gcsfs.touch(f"{bucket_path}/file.txt")

        with gcs_hns_mocks(layouts.STANDARD, gcsfs) as mocks:
            mocks["super_rmdir"].side_effect = HttpError(
                {"code": 409, "message": "The bucket you tried to delete is not empty"}
            )

            with pytest.raises(
                HttpError, match="The bucket you tried to delete is not empty"
            ):
                gcsfs.rmdir(bucket_path)

            mocks["async_lookup_bucket_layout"].assert_not_called()
            mocks["control_client"].delete_folder.assert_not_called()
            mocks["super_rmdir"].assert_called_once_with(bucket_path)

    def test_rmdir_on_hns_bucket_falls_back(self, gcs_hns, gcs_hns_mocks):
        """Test that rmdir on a bucket falls back to parent method."""
        gcsfs = gcs_hns
        bucket_path = f"{TEST_HNS_BUCKET}"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            # exists(dir_path) after rmdir should fail.
            mocks["info"].side_effect = [
                FileNotFoundError(bucket_path),
            ]

            gcsfs.rmdir(bucket_path)

            assert not gcsfs.exists(bucket_path)
            mocks["async_lookup_bucket_layout"].assert_not_called()
            mocks["control_client"].delete_folder.assert_not_called()
            mocks["super_rmdir"].assert_called_once_with(bucket_path)

    def test_rmdir_on_non_hns_bucket_falls_back(self, gcs_hns, gcs_hns_mocks):
        """Test that rmdir on a bucket falls back to parent method."""
        gcsfs = gcs_hns
        bucket_path = f"{TEST_HNS_BUCKET}"

        with gcs_hns_mocks(layouts.STANDARD, gcsfs) as mocks:
            # exists(dir_path) after rmdir should fail.
            mocks["info"].side_effect = [
                FileNotFoundError(bucket_path),
            ]

            gcsfs.rmdir(bucket_path)

            assert not gcsfs.exists(bucket_path)
            mocks["async_lookup_bucket_layout"].assert_not_called()
            mocks["control_client"].delete_folder.assert_not_called()
            mocks["super_rmdir"].assert_called_once_with(bucket_path)

    def test_rmdir_on_folder_with_placeholder_object(self, gcs_hns, gcs_hns_mocks):
        """
        Tests that rmdir successfully deletes a folder that contains its own
        zero-byte placeholder object, a scenario common in HNS buckets when
        folders are created via tools that simulate directories with placeholder files.
        """
        gcsfs = gcs_hns
        folder_path = f"{TEST_HNS_BUCKET}/test-folder-with-placeholder"
        placeholder_path = f"{folder_path}/"
        gcsfs.touch(placeholder_path)

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(gcsfs, "_rm_file", wraps=gcsfs._rm_file) as mock_rm_file,
        ):
            mocks["info"].side_effect = [
                {"type": "directory", "name": folder_path},  # from isdir
                FileNotFoundError(folder_path),  # from exists after rm
            ]
            assert gcsfs.isdir(folder_path)

            gcsfs.rmdir(folder_path)

            assert not gcsfs.exists(folder_path)
            mock_rm_file.assert_awaited_once_with(placeholder_path)
            # The bucket type is looked up both for the rmdir itself and for the
            # targeted cache update when the placeholder object is deleted via
            # _rm_file. The lookup is cached, so this is not an extra API call.
            mocks["async_lookup_bucket_layout"].assert_any_call(TEST_HNS_BUCKET)
            expected_request = self._get_delete_folder_request(folder_path)
            mocks["control_client"].delete_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )
            mocks["super_rmdir"].assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("delete_placeholder", [True, False])
    async def test_hns_rmdir_delete_placeholder_flag(
        self, gcs_hns, gcs_hns_mocks, delete_placeholder
    ):
        """Tests that _hns_rmdir only awaits _rm_file for the placeholder when delete_placeholder=True."""
        gcsfs = gcs_hns
        folder_path = f"{TEST_HNS_BUCKET}/empty_dir"
        mock_rm_file = mock.AsyncMock(side_effect=FileNotFoundError)

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(gcsfs, "_rm_file", new=mock_rm_file),
        ):
            await gcsfs._hns_rmdir(folder_path, delete_placeholder=delete_placeholder)

            if delete_placeholder:
                mock_rm_file.assert_awaited_once_with(f"{folder_path}/")
            else:
                mock_rm_file.assert_not_awaited()
            mocks["control_client"].delete_folder.assert_called_once_with(
                request=self._get_delete_folder_request(folder_path),
                retry=mock.ANY,
                timeout=mock.ANY,
            )


class TestExtendedGcsFileSystemRm:
    """Unit tests for the rm method in ExtendedGcsFileSystem."""

    BATCH_SIZE = 100
    # Default for HNS buckets; flat buckets are delegated with concurrency=None.
    CONCURRENCY = 15

    def _get_delete_folder_request(self, gcsfs, dir_path):
        """Constructs a DeleteFolderRequest for testing."""
        bucket, key, _ = gcsfs.split_path(dir_path)
        expected_folder_name = f"projects/_/buckets/{bucket}/folders/{key.rstrip('/')}"
        return storage_control_v2.DeleteFolderRequest(
            name=expected_folder_name, request_id=FIXED_REQUEST_ID
        )

    def test_rm_file_hns(self, gcs_hns, gcs_hns_mocks):
        """Test sync rm on a single file in an HNS bucket."""
        gcsfs = gcs_hns
        file_path = f"{TEST_HNS_BUCKET}/file_to_rm.txt"

        mock_expand = mock.AsyncMock()
        mock_delete_files = mock.AsyncMock()

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(gcsfs, "_expand_path_with_details", new=mock_expand),
            mock.patch.object(gcsfs, "_delete_files", new=mock_delete_files),
        ):
            mock_expand.return_value = [{"name": file_path, "type": "file"}]
            mock_delete_files.return_value = []

            gcsfs.rm(file_path)

            mock_expand.assert_called_once_with(
                [file_path], recursive=False, maxdepth=None, detail=True
            )
            # _info should not be called as details are fetched via _expand_path
            mocks["info"].assert_not_called()
            mock_delete_files.assert_awaited_once_with(
                [file_path], self.BATCH_SIZE, concurrency=self.CONCURRENCY
            )

    def test_rm_hns_concurrency_override(self, gcs_hns, gcs_hns_mocks):
        """Test that an explicit concurrency passed to rm() reaches _delete_files."""
        gcsfs = gcs_hns
        file_path = f"{TEST_HNS_BUCKET}/file_to_rm.txt"

        mock_expand = mock.AsyncMock(return_value=[{"name": file_path, "type": "file"}])
        mock_delete_files = mock.AsyncMock(return_value=[])

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs),
            mock.patch.object(gcsfs, "_expand_path_with_details", new=mock_expand),
            mock.patch.object(gcsfs, "_delete_files", new=mock_delete_files),
        ):
            gcsfs.rm(file_path, batchsize=10, concurrency=2)

            mock_delete_files.assert_awaited_once_with([file_path], 10, concurrency=2)

    def test_rm_flat_concurrency_override(self, gcs_hns, gcs_hns_mocks):
        """Test that an explicit concurrency passed to rm() reaches the flat path."""
        gcsfs = gcs_hns
        flat_file = "flat-bucket/file.txt"

        with gcs_hns_mocks(layouts.STANDARD, gcsfs) as mocks:
            gcsfs.rm(flat_file, batchsize=10, concurrency=2)

            mocks["super_rm"].assert_awaited_once_with(
                [flat_file],
                recursive=False,
                maxdepth=None,
                batchsize=10,
                concurrency=2,
            )

    def test_rm_default_concurrency_constants(self):
        """Pin the default concurrencies used by rm() for each bucket type."""
        assert gcsfs_core.DEFAULT_RM_CONCURRENCY == 4
        assert DEFAULT_HNS_RM_CONCURRENCY == 15
        assert self.CONCURRENCY == DEFAULT_HNS_RM_CONCURRENCY

    def test_rm_flat_default_concurrency_reaches_delete_files(
        self, gcs_hns, gcs_hns_mocks
    ):
        """Test that rm() on a flat bucket uses the standard default of 4."""
        gcsfs = gcs_hns
        flat_file = "flat-bucket/file.txt"
        real_core_rm = gcsfs_core.GCSFileSystem._rm
        mock_delete_files = mock.AsyncMock(return_value=[flat_file])

        async def call_real_core_rm(*args, **kwargs):
            return await real_core_rm(gcsfs, *args, **kwargs)

        with (
            gcs_hns_mocks(layouts.STANDARD, gcsfs) as mocks,
            mock.patch.object(
                gcsfs, "_expand_path", new=mock.AsyncMock(return_value=[flat_file])
            ),
            mock.patch.object(gcsfs, "_delete_files", new=mock_delete_files),
        ):
            # Run the real flat-bucket implementation instead of the mock.
            mocks["super_rm"].side_effect = call_real_core_rm

            gcsfs.rm(flat_file)

            mock_delete_files.assert_awaited_once_with(
                [flat_file], self.BATCH_SIZE, concurrency=4
            )

    def test_rm_zonal_default_concurrency(self, gcs_hns, gcs_hns_mocks):
        """Test that zonal buckets, which are hierarchical, use the HNS default."""
        gcsfs = gcs_hns
        file_path = f"{TEST_HNS_BUCKET}/file_to_rm.txt"
        mock_expand = mock.AsyncMock(return_value=[{"name": file_path, "type": "file"}])
        mock_delete_files = mock.AsyncMock(return_value=[])

        with (
            gcs_hns_mocks(layouts.ZONAL_HIERARCHICAL, gcsfs),
            mock.patch.object(gcsfs, "_expand_path_with_details", new=mock_expand),
            mock.patch.object(gcsfs, "_delete_files", new=mock_delete_files),
        ):
            gcsfs.rm(file_path)

            mock_delete_files.assert_awaited_once_with(
                [file_path], self.BATCH_SIZE, concurrency=DEFAULT_HNS_RM_CONCURRENCY
            )

    def test_rm_recursive_hns(self, gcs_hns, gcs_hns_mocks):
        """Test sync recursive rm on a directory in an HNS bucket."""
        gcsfs = gcs_hns
        base_dir = f"{TEST_HNS_BUCKET}/dir_to_rm"
        file_path = f"{base_dir}/file.txt"
        nested_dir1 = f"{base_dir}/nested1"
        nested_file1 = f"{nested_dir1}/file1.txt"
        nested_dir2 = f"{nested_dir1}/nested2"
        nested_file2 = f"{nested_dir2}/file2.txt"

        mock_expand = mock.AsyncMock()
        mock_delete_files = mock.AsyncMock()

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(gcsfs, "_expand_path_with_details", new=mock_expand),
            mock.patch.object(gcsfs, "_delete_files", new=mock_delete_files),
        ):
            # Simulate the directory structure found by _expand_path and _info
            expanded_paths = [
                {"name": base_dir, "type": "directory"},
                {"name": file_path, "type": "file"},
                {"name": nested_dir1, "type": "directory"},
                {"name": nested_file1, "type": "file"},
                {"name": nested_dir2, "type": "directory"},
                {"name": nested_file2, "type": "file"},
            ]
            mock_expand.return_value = expanded_paths
            mock_delete_files.return_value = []

            gcsfs.rm(base_dir, recursive=True)

            # Verify correct calls
            mock_expand.assert_called_once_with(
                [base_dir], recursive=True, maxdepth=None, detail=True
            )
            mocks["info"].assert_not_called()
            # Only the target directory name is also deleted as an object;
            # nested directories are not, since the recursive listing would
            # have returned any coexisting object (see
            # test_rm_recursive_deletes_object_sharing_name_with_folder).
            files_to_delete = sorted(
                [file_path, nested_file1, nested_file2] + [base_dir]
            )
            mock_delete_files.assert_awaited_once_with(
                mock.ANY, self.BATCH_SIZE, concurrency=self.CONCURRENCY
            )
            assert sorted(mock_delete_files.await_args[0][0]) == files_to_delete
            expected_delete_folder_requests = [
                mock.call(
                    request=self._get_delete_folder_request(gcsfs, nested_dir2),
                    retry=mock.ANY,
                    timeout=mock.ANY,
                ),
                mock.call(
                    request=self._get_delete_folder_request(gcsfs, nested_dir1),
                    retry=mock.ANY,
                    timeout=mock.ANY,
                ),
                mock.call(
                    request=self._get_delete_folder_request(gcsfs, base_dir),
                    retry=mock.ANY,
                    timeout=mock.ANY,
                ),
            ]
            mocks["control_client"].delete_folder.assert_has_calls(
                expected_delete_folder_requests
            )

    @staticmethod
    def _fake_object_listing(objects):
        """
        Emulates the object listing of core `GCSFileSystem._find` over the
        object names in `objects`: it lists the prefix "path/" and only falls
        back to the object "path" itself when that prefix has no objects.
        """

        async def fake_find(path, **kwargs):
            path = path.rstrip("/")
            names = [o for o in objects if o.startswith(f"{path}/")]
            if not names:
                names = [o for o in objects if o == path]
            return {n: {"name": n, "type": "file", "size": 4} for n in names}

        return fake_find

    @pytest.mark.parametrize(
        "objects, suffix, expected_files, expected_dirs",
        [
            # Folder 'a/' only contains the subfolder 'b/'.
            pytest.param(
                ["a"],
                "",
                ["a", ""],
                ["a/b", "a", ""],
                id="subfolder_only-parent_dir",
            ),
            pytest.param(["a"], "/*", ["a"], ["a/b", "a"], id="subfolder_only-glob"),
            pytest.param(
                ["a"], "/a", ["a"], ["a/b", "a"], id="subfolder_only-shared_name"
            ),
            # Folder 'a/' also contains the object 'a/x.txt', so the listing of
            # the prefix 'a/' does not include the object 'a'.
            pytest.param(
                ["a", "a/x.txt"],
                "",
                ["a", "a/x.txt", ""],
                ["a/b", "a", ""],
                id="subfolder_and_object-parent_dir",
            ),
            pytest.param(
                ["a", "a/x.txt"],
                "/*",
                ["a", "a/x.txt"],
                ["a/b", "a"],
                id="subfolder_and_object-glob",
            ),
            pytest.param(
                ["a", "a/x.txt"],
                "/a",
                ["a", "a/x.txt"],
                ["a/b", "a"],
                id="subfolder_and_object-shared_name",
            ),
            # The object 'a/b' shares its name with the nested folder 'a/b/',
            # whose parent 'a' is also removed, so only the recursive listing
            # of 'a' (not a top-level blind delete) can find the object.
            pytest.param(
                ["a/b"],
                "",
                ["a/b", ""],
                ["a/b", "a", ""],
                id="nested_shared_name-parent_dir",
            ),
            pytest.param(
                ["a/b"], "/*", ["a/b", "a"], ["a/b", "a"], id="nested_shared_name-glob"
            ),
            pytest.param(
                ["a/b"],
                "/a",
                ["a/b", "a"],
                ["a/b", "a"],
                id="nested_shared_name-shared_name",
            ),
        ],
    )
    def test_rm_recursive_deletes_object_sharing_name_with_folder(
        self, gcs_hns, gcs_hns_mocks, objects, suffix, expected_files, expected_dirs
    ):
        """
        Test that recursive rm deletes an object that shares its name with a
        folder (object 'a' and folder 'a/'), which can coexist in HNS buckets,
        without deleting nested directory names as objects.

        `_expand_path_with_details` is not mocked so that the real listings
        in `_find`/`_glob` are exercised against an emulated bucket.
        """
        gcsfs = gcs_hns
        base_dir = f"{TEST_HNS_BUCKET}/dir_to_rm"

        def to_paths(names):
            return [f"{base_dir}/{n}" if n else base_dir for n in names]

        mock_delete_files = mock.AsyncMock(return_value=[])

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(gcsfs, "_delete_files", new=mock_delete_files),
        ):
            mocks["super_find"].side_effect = self._fake_object_listing(
                to_paths(objects)
            )
            mocks["control_client"].list_folders.side_effect = (
                lambda *args, **kwargs: AsyncIter(
                    [
                        get_mock_folder("dir_to_rm"),
                        get_mock_folder("dir_to_rm/a"),
                        get_mock_folder("dir_to_rm/a/b"),
                    ]
                )
            )

            gcsfs.rm(f"{base_dir}{suffix}", recursive=True)

            mock_delete_files.assert_awaited_once_with(
                mock.ANY, self.BATCH_SIZE, concurrency=self.CONCURRENCY
            )
            # The coexisting object 'a' is deleted, but the nested folder name
            # 'a/b' is never deleted as an object.
            assert sorted(mock_delete_files.await_args[0][0]) == sorted(
                to_paths(expected_files)
            )
            expected_dir_paths = to_paths(expected_dirs)
            expected_delete_folder_requests = [
                mock.call(
                    request=self._get_delete_folder_request(gcsfs, d),
                    retry=mock.ANY,
                    timeout=mock.ANY,
                )
                for d in expected_dir_paths
            ]
            mocks["control_client"].delete_folder.assert_has_calls(
                expected_delete_folder_requests
            )
            assert mocks["control_client"].delete_folder.call_count == len(
                expected_dir_paths
            )

    def test_rm_object_sharing_name_with_folder_keeps_dir_cache_on_failure(
        self, gcs_hns, gcs_hns_mocks
    ):
        """
        Test that when the object sharing a directory's name is deleted and
        the folder delete then fails, only the "file" entry is evicted from
        the cached parent listing and the "directory" entry stays.
        """
        gcsfs = gcs_hns
        base_dir = f"{TEST_HNS_BUCKET}/dir_to_rm"
        dir_path = f"{base_dir}/sub"
        dir_entry = {"name": dir_path, "type": "directory", "size": 0}
        file_entry = {"name": dir_path, "type": "file", "size": 4}
        # A listing of `base_dir` caches both entries for the shared name.
        gcsfs.dircache[base_dir] = [dir_entry, file_entry]

        async def fake_delete_files(files, batchsize, concurrency=None):
            # Emulates a successful batch delete of the objects.
            await gcsfs._rm_files_cache_update(files)
            return list(files)

        try:
            with (
                gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
                mock.patch.object(
                    gcsfs, "_expand_path_with_details", new_callable=mock.AsyncMock
                ) as mock_expand,
                mock.patch.object(
                    gcsfs, "_delete_files", side_effect=fake_delete_files
                ) as mock_delete_files,
            ):
                mock_expand.return_value = [dir_entry]
                mocks["control_client"].delete_folder.side_effect = (
                    api_exceptions.FailedPrecondition("folder not empty")
                )

                with pytest.raises(OSError, match="Pre condition failed"):
                    gcsfs.rm(dir_path, recursive=True)

                mock_delete_files.assert_awaited_once_with(
                    [dir_path], self.BATCH_SIZE, concurrency=self.CONCURRENCY
                )
                assert gcsfs.dircache[base_dir] == [dir_entry]
        finally:
            gcsfs.invalidate_cache()

    @pytest.mark.parametrize(
        "maxdepth, expected_files",
        [
            # Unbounded: 'dir' is listed below the bucket root, so it is not
            # also deleted as an object.
            pytest.param(None, [], id="unbounded"),
            # Bounded: every directory name except the bucket root is also
            # deleted as an object.
            pytest.param(1, [f"{TEST_HNS_BUCKET}/dir"], id="maxdepth"),
        ],
    )
    def test_rm_recursive_bucket_root_not_deleted_as_object(
        self, gcs_hns, gcs_hns_mocks, maxdepth, expected_files
    ):
        """Test that recursive rm never deletes the bucket name as an object."""
        gcsfs = gcs_hns
        dir_path = f"{TEST_HNS_BUCKET}/dir"

        mock_expand = mock.AsyncMock()
        mock_delete_files = mock.AsyncMock()

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(gcsfs, "_expand_path_with_details", new=mock_expand),
            mock.patch.object(gcsfs, "_delete_files", new=mock_delete_files),
            # With maxdepth set, _hns_rmdir also deletes the placeholder.
            mock.patch.object(
                gcsfs, "_rm_file", new_callable=mock.AsyncMock
            ) as mock_rm_file,
        ):
            mock_expand.return_value = [
                {"name": TEST_HNS_BUCKET, "type": "directory"},
                {"name": dir_path, "type": "directory"},
            ]
            mock_delete_files.return_value = []
            mock_rm_file.side_effect = FileNotFoundError

            gcsfs.rm(TEST_HNS_BUCKET, recursive=True, maxdepth=maxdepth)

            mock_delete_files.assert_awaited_once_with(
                expected_files, self.BATCH_SIZE, concurrency=self.CONCURRENCY
            )
            mocks["super_rmdir"].assert_awaited_once_with(TEST_HNS_BUCKET)

    def test_rm_non_hns_fallback(self, gcs_hns, gcs_hns_mocks):
        """Test that sync rm falls back to the parent implementation for non-HNS buckets."""
        gcsfs = gcs_hns
        path = f"{TEST_HNS_BUCKET}/some_path"

        with gcs_hns_mocks(layouts.STANDARD, gcsfs) as mocks:
            gcsfs.rm(path, recursive=True)

            # Verify it called the parent's _rm and not the HNS-specific logic
            mocks["super_rm"].assert_awaited_once_with(
                [path],
                recursive=True,
                maxdepth=None,
                batchsize=self.BATCH_SIZE,
                concurrency=None,
            )

    def test_rm_non_existent_path_hns(self, gcs_hns, gcs_hns_mocks):
        """Test sync rm on a non-existent path in an HNS bucket raises FileNotFoundError."""
        gcsfs = gcs_hns
        path = f"{TEST_HNS_BUCKET}/dne"

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(
                gcsfs, "_expand_path_with_details", new_callable=mock.AsyncMock
            ) as mock_expand,
        ):
            mock_expand.return_value = []  # Nothing found

            with pytest.raises(FileNotFoundError):
                gcsfs.rm(path)

            mock_expand.assert_awaited_once_with(
                [path], recursive=False, maxdepth=None, detail=True
            )
            mocks["control_client"].delete_folder.assert_not_called()

    def test_rm_empty_dir_hns(self, gcs_hns, gcs_hns_mocks):
        """Test sync rm on an empty directory in an HNS bucket."""
        gcsfs = gcs_hns
        dir_path = f"{TEST_HNS_BUCKET}/empty_dir"

        mock_expand = mock.AsyncMock()
        mock_delete_files = mock.AsyncMock()

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(gcsfs, "_expand_path_with_details", new=mock_expand),
            mock.patch.object(gcsfs, "_delete_files", new=mock_delete_files),
        ):
            mock_expand.return_value = [{"name": dir_path, "type": "directory"}]
            mock_delete_files.return_value = []

            gcsfs.rm(dir_path, recursive=True)

            mock_expand.assert_awaited_once_with(
                [dir_path], recursive=True, maxdepth=None, detail=True
            )
            # The directory name is also deleted as an object (see
            # test_rm_recursive_deletes_object_sharing_name_with_folder).
            mock_delete_files.assert_awaited_once_with(
                [dir_path], self.BATCH_SIZE, concurrency=self.CONCURRENCY
            )
            expected_request = self._get_delete_folder_request(gcsfs, dir_path)
            mocks["control_client"].delete_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )

    def test_rm_non_recursive_on_non_empty_dir_fails(self, gcs_hns, gcs_hns_mocks):
        """Test that rm without recursive=True on a non-empty directory fails."""
        gcsfs = gcs_hns
        dir_path = f"{TEST_HNS_BUCKET}/non_empty_dir"

        mock_expand = mock.AsyncMock()
        mock_delete_files = mock.AsyncMock(return_value=[])

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(gcsfs, "_expand_path_with_details", new=mock_expand),
            mock.patch.object(gcsfs, "_delete_files", new=mock_delete_files),
        ):
            # Mock expand_path to return the directory itself
            mock_expand.return_value = [{"name": dir_path, "type": "directory"}]

            # Mock delete_folder to raise FailedPrecondition (directory not empty)
            mocks["control_client"].delete_folder.side_effect = (
                api_exceptions.FailedPrecondition("Directory not empty")
            )

            with pytest.raises(OSError, match="Pre condition failed"):
                gcsfs.rm(dir_path, recursive=False)

            mock_expand.assert_called_once_with(
                [dir_path], recursive=False, maxdepth=None, detail=True
            )
            # The directory name is also deleted as an object (see
            # test_rm_recursive_deletes_object_sharing_name_with_folder).
            mock_delete_files.assert_awaited_once_with(
                [dir_path], self.BATCH_SIZE, concurrency=self.CONCURRENCY
            )
            expected_request = self._get_delete_folder_request(gcsfs, dir_path)
            mocks["control_client"].delete_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )

    def test_rm_multiple_paths(self, gcs_hns, gcs_hns_mocks):
        """Test rm with a list of paths containing both files and directories."""
        gcsfs = gcs_hns
        file_path1 = f"{TEST_HNS_BUCKET}/file.txt"
        file_path2 = f"{TEST_HNS_BUCKET}/another_file.txt"
        dir_path = f"{TEST_HNS_BUCKET}/dir"

        mock_expand = mock.AsyncMock()
        mock_delete_files = mock.AsyncMock()

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(gcsfs, "_expand_path_with_details", new=mock_expand),
            mock.patch.object(gcsfs, "_delete_files", new=mock_delete_files),
        ):
            mock_expand.return_value = [
                {"name": file_path1, "type": "file"},
                {"name": file_path2, "type": "file"},
                {"name": dir_path, "type": "directory"},
            ]

            mock_delete_files.return_value = []

            gcsfs.rm([file_path1, file_path2, dir_path], recursive=True)

            mock_expand.assert_called_once_with(
                [file_path1, file_path2, dir_path],
                recursive=True,
                maxdepth=None,
                detail=True,
            )
            mock_delete_files.assert_awaited_once()
            args, _ = mock_delete_files.await_args
            # Directory names are also deleted as objects (see
            # test_rm_recursive_deletes_object_sharing_name_with_folder).
            assert sorted(args[0]) == sorted([file_path1, file_path2, dir_path])

            expected_request = self._get_delete_folder_request(gcsfs, dir_path)
            mocks["control_client"].delete_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )

    @pytest.mark.parametrize("order", ["flat_first", "hns_first"])
    def test_rm_mixed_buckets_routes_per_bucket(self, gcs_hns, gcs_hns_mocks, order):
        """rm routes each bucket independently regardless of input order."""
        gcsfs = gcs_hns
        flat_file = "flat-bucket/file.txt"
        hns_empty_dir = "hns-bucket/empty_dir"
        paths = (
            [flat_file, hns_empty_dir]
            if order == "flat_first"
            else [hns_empty_dir, flat_file]
        )

        mock_expand = mock.AsyncMock(
            return_value=[{"name": hns_empty_dir, "type": "directory"}]
        )
        mock_delete_files = mock.AsyncMock(return_value=[])

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(gcsfs, "_expand_path_with_details", new=mock_expand),
            mock.patch.object(gcsfs, "_delete_files", new=mock_delete_files),
        ):
            mocks["async_lookup_bucket_layout"].side_effect = _mixed_bucket_layout

            gcsfs.rm(paths, recursive=True)

            # Flat bucket routes to the parent _rm with ONLY the flat path.
            mocks["super_rm"].assert_awaited_once_with(
                [flat_file],
                recursive=True,
                maxdepth=None,
                batchsize=self.BATCH_SIZE,
                concurrency=None,
            )
            # HNS bucket routes to HNS-specific deletion with ONLY the HNS path.
            mock_expand.assert_awaited_once_with(
                [hns_empty_dir], recursive=True, maxdepth=None, detail=True
            )
            expected_request = self._get_delete_folder_request(gcsfs, hns_empty_dir)
            mocks["control_client"].delete_folder.assert_called_once_with(
                request=expected_request, retry=mock.ANY, timeout=mock.ANY
            )

    def test_rm_empty_list_returns_empty_no_lookup(self, gcs_hns, gcs_hns_mocks):
        """Test that rm([]) returns [] and doesn't do bucket lookup."""
        gcsfs = gcs_hns

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            assert gcsfs.rm([]) == []

            mocks["async_lookup_bucket_layout"].assert_not_called()

    def test_rm_same_bucket_hns_efficiency(self, gcs_hns, gcs_hns_mocks):
        """Test that rm on multiple HNS paths in the same bucket remains efficient."""
        gcsfs = gcs_hns
        hns_file1 = "hns-bucket/file1.txt"
        hns_file2 = "hns-bucket/file2.txt"

        mock_expand = mock.AsyncMock()
        mock_delete_files = mock.AsyncMock()

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(gcsfs, "_expand_path_with_details", new=mock_expand),
            mock.patch.object(gcsfs, "_delete_files", new=mock_delete_files),
        ):
            mock_expand.return_value = [
                {"name": hns_file1, "type": "file"},
                {"name": hns_file2, "type": "file"},
            ]
            mock_delete_files.return_value = []

            gcsfs.rm([hns_file1, hns_file2])

            # Calls _expand_path_with_details exactly once for the whole group
            mock_expand.assert_awaited_once_with(
                [hns_file1, hns_file2], recursive=False, maxdepth=None, detail=True
            )
            mock_delete_files.assert_awaited_once_with(
                mock.ANY, self.BATCH_SIZE, concurrency=self.CONCURRENCY
            )
            assert sorted(mock_delete_files.await_args[0][0]) == sorted(
                [hns_file1, hns_file2]
            )
            mocks["super_rm"].assert_not_called()

    def test_rm_same_bucket_flat_efficiency(self, gcs_hns, gcs_hns_mocks):
        """Test that rm on multiple flat paths in the same bucket remains efficient."""
        gcsfs = gcs_hns
        flat_file1 = "flat-bucket/file1.txt"
        flat_file2 = "flat-bucket/file2.txt"

        with gcs_hns_mocks(layouts.STANDARD, gcsfs) as mocks:
            gcsfs.rm([flat_file1, flat_file2])

            # Calls super()._rm exactly once for the whole group
            mocks["super_rm"].assert_awaited_once_with(
                [flat_file1, flat_file2],
                recursive=False,
                maxdepth=None,
                batchsize=self.BATCH_SIZE,
                concurrency=None,
            )

    def test_rm_mixed_buckets_all_dne_raises_error(self, gcs_hns, gcs_hns_mocks):
        """Test mixed bucket rm raises FileNotFoundError if all bucket groups fail."""
        gcsfs = gcs_hns
        flat_file = "flat-bucket/file.txt"
        hns_file = "hns-bucket/file.txt"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["async_lookup_bucket_layout"].side_effect = _mixed_bucket_layout
            mocks["super_rm"].side_effect = FileNotFoundError()
            mocks["info"].side_effect = FileNotFoundError()  # For HNS file check

            with pytest.raises(FileNotFoundError):
                gcsfs.rm([flat_file, hns_file])

    def test_rm_mixed_buckets_one_dne_one_exists_succeeds(self, gcs_hns, gcs_hns_mocks):
        """Test mixed bucket rm succeeds if at least one bucket group succeeds."""
        gcsfs = gcs_hns
        flat_file = "flat-bucket/file.txt"
        hns_file = "hns-bucket/file.txt"

        mock_expand = mock.AsyncMock(return_value=[{"name": hns_file, "type": "file"}])
        mock_delete_files = mock.AsyncMock(return_value=[])

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(gcsfs, "_expand_path_with_details", new=mock_expand),
            mock.patch.object(gcsfs, "_delete_files", new=mock_delete_files),
        ):
            mocks["async_lookup_bucket_layout"].side_effect = _mixed_bucket_layout
            # Flat fails, but HNS succeeds
            mocks["super_rm"].side_effect = FileNotFoundError()

            # This should succeed since the HNS group succeeded, suppressing flat's FileNotFoundError
            gcsfs.rm([flat_file, hns_file])

            mocks["super_rm"].assert_awaited_once()
            mock_expand.assert_awaited_once()

    def test_rm_mixed_buckets_non_fnf_error_propagates(self, gcs_hns, gcs_hns_mocks):
        """A non-FNF error from one bucket propagates even when another group would succeed."""
        gcsfs = gcs_hns
        flat_file = "flat-bucket/file.txt"
        hns_file = "hns-bucket/file.txt"

        mock_expand = mock.AsyncMock(return_value=[{"name": hns_file, "type": "file"}])
        mock_delete_files = mock.AsyncMock(return_value=[])

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(gcsfs, "_expand_path_with_details", new=mock_expand),
            mock.patch.object(gcsfs, "_delete_files", new=mock_delete_files),
        ):
            mocks["async_lookup_bucket_layout"].side_effect = _mixed_bucket_layout
            # Flat group raises a non-FileNotFoundError; HNS group would succeed.
            mocks["super_rm"].side_effect = OSError("boom")

            with pytest.raises(OSError, match="boom"):
                gcsfs.rm([flat_file, hns_file])

    # Directory names that are not listed below another removed directory
    # (all of them unless recursive=True and maxdepth=None) are also
    # batch-deleted as objects (see
    # test_rm_recursive_deletes_object_sharing_name_with_folder).
    @pytest.mark.parametrize(
        "recursive, maxdepth, expected_batch_files, expected_rm_files, expected_folder_deletes",
        [
            (True, None, ["dir/sub/", "dir"], [], 2),
            (True, 1, ["dir", "dir/sub"], ["dir/sub/", "dir/"], 2),
            (False, None, ["dir"], ["dir/"], 1),
        ],
    )
    def test_rm_placeholder_delete_behavior(
        self,
        gcs_hns,
        gcs_hns_mocks,
        recursive,
        maxdepth,
        expected_batch_files,
        expected_rm_files,
        expected_folder_deletes,
    ):
        """Test that placeholder deletion in _hns_rmdir is skipped only when recursive=True and maxdepth=None."""
        gcsfs = gcs_hns
        dir_path = f"{TEST_HNS_BUCKET}/dir"
        sub_placeholder = f"{TEST_HNS_BUCKET}/dir/sub/"

        mock_delete_files = mock.AsyncMock(return_value=[])
        mock_rm_file = mock.AsyncMock(side_effect=FileNotFoundError)

        with (
            gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks,
            mock.patch.object(gcsfs, "_delete_files", new=mock_delete_files),
            mock.patch.object(gcsfs, "_rm_file", new=mock_rm_file),
        ):
            mocks["super_find"].return_value = {
                sub_placeholder: {
                    "name": sub_placeholder,
                    "type": "file",
                    "size": 0,
                }
            }
            mocks["control_client"].list_folders.return_value = AsyncIter(
                [get_mock_folder("dir"), get_mock_folder("dir/sub")]
            )
            mocks["info"].return_value = {"name": dir_path, "type": "directory"}

            gcsfs.rm(dir_path, recursive=recursive, maxdepth=maxdepth)

            assert sorted(mock_delete_files.await_args[0][0]) == sorted(
                f"{TEST_HNS_BUCKET}/{k}" for k in expected_batch_files
            )
            assert sorted(c.args[0] for c in mock_rm_file.await_args_list) == sorted(
                f"{TEST_HNS_BUCKET}/{k}" for k in expected_rm_files
            )
            assert (
                mocks["control_client"].delete_folder.call_count
                == expected_folder_deletes
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requester_pays, expected_quota_project",
    [
        ("my-user-project", "my-user-project"),
        (True, "my-project"),
    ],
)
async def test_get_control_plane_client_quota_project_id(
    requester_pays, expected_quota_project
):

    with mock.patch.dict(os.environ, {"STORAGE_EMULATOR_HOST": ""}):
        ExtendedGcsFileSystem.clear_instance_cache()
        fs = ExtendedGcsFileSystem(project="my-project", requester_pays=requester_pays)

        mock_transport_cls = mock.Mock()
        mock_channel = mock.Mock()
        mock_transport_cls.create_channel.return_value = mock_channel

        with mock.patch.object(
            storage_control_v2.StorageControlAsyncClient,
            "get_transport_class",
            return_value=mock_transport_cls,
        ) as mock_get_transport:

            await fs._get_control_plane_client()

            mock_get_transport.assert_called_once_with("grpc_asyncio")
            mock_transport_cls.create_channel.assert_called_once()
            kwargs = mock_transport_cls.create_channel.call_args.kwargs
            assert kwargs["quota_project_id"] == expected_quota_project


@pytest.mark.asyncio
async def test_get_control_plane_client_sends_keepalive_pings():
    import grpc

    from gcsfs import __version__
    from gcsfs.extended_gcsfs import USER_AGENT

    fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
    try:
        with mock.patch(
            "google.api_core.grpc_helpers_async.aio.secure_channel",
            wraps=grpc.aio.secure_channel,
        ) as secure_channel:
            await fs._get_control_plane_client()
        assert secure_channel.call_args.kwargs["options"] == [
            ("grpc.primary_user_agent", f"{USER_AGENT}/{__version__}"),
            ("grpc.keepalive_time_ms", 30000),
            ("grpc.keepalive_timeout_ms", 20000),
            ("grpc.http2.ping_timeout_ms", 20000),
        ]
    finally:
        await fs._close_resources()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint_url, env_updates, expected_host",
    [
        ("https://my-endpoint.com", {}, "my-endpoint.com"),
        ("https://my-endpoint.com/storage/v1/", {}, "my-endpoint.com"),
        (
            None,
            {
                "GOOGLE_CLOUD_UNIVERSE_DOMAIN": "apis-tpczero.goog",
                "STORAGE_EMULATOR_HOST": "",
            },
            "storage.apis-tpczero.goog",
        ),
        (
            None,
            {
                "GOOGLE_CLOUD_UNIVERSE_DOMAIN": "apis-tpczero.goog",
                "STORAGE_EMULATOR_HOST": "http://my-emulator.com",
            },
            "my-emulator.com",
        ),
        (
            None,
            {
                "GOOGLE_CLOUD_UNIVERSE_DOMAIN": "apis-tpczero.goog",
                "STORAGE_EMULATOR_HOST": "http://my-emulator.com/storage/v1/",
            },
            "my-emulator.com",
        ),
        (
            None,
            {"STORAGE_EMULATOR_HOST": "http://my-emulator.com"},
            "my-emulator.com",
        ),
        (
            None,
            {"STORAGE_EMULATOR_HOST": "https://my-emulator.com"},
            "my-emulator.com",
        ),
        (None, {"STORAGE_EMULATOR_HOST": ""}, "storage.googleapis.com"),
    ],
)
async def test_get_control_plane_client_endpoint(
    endpoint_url, env_updates, expected_host
):
    fs_kwargs = {"token": "anon"}
    if endpoint_url:
        fs_kwargs["endpoint_url"] = endpoint_url

    mock_transport_cls = mock.Mock()
    mock_channel = mock.Mock()
    mock_transport_cls.create_channel.return_value = mock_channel

    import os

    with (
        mock.patch.object(
            storage_control_v2.StorageControlAsyncClient,
            "get_transport_class",
            return_value=mock_transport_cls,
        ),
        mock.patch.dict(os.environ, env_updates),
    ):
        ExtendedGcsFileSystem.clear_instance_cache()
        fs = ExtendedGcsFileSystem(**fs_kwargs)

        await fs._get_control_plane_client()

        mock_transport_cls.create_channel.assert_called_once()
        kwargs = mock_transport_cls.create_channel.call_args.kwargs
        assert kwargs.get("host") == expected_host


@pytest.mark.asyncio
async def test_grpc_clients_stay_off_mtls_endpoint(monkeypatch):
    """The HTTP path may switch to mTLS; gRPC clients don't present a cert yet."""
    monkeypatch.delenv("STORAGE_EMULATOR_HOST", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_UNIVERSE_DOMAIN", raising=False)
    mock_transport_cls = mock.Mock()
    with (
        mock.patch("gcsfs.core._use_client_cert", return_value=True),
        mock.patch.object(
            storage_control_v2.StorageControlAsyncClient,
            "get_transport_class",
            return_value=mock_transport_cls,
        ),
    ):
        ExtendedGcsFileSystem.clear_instance_cache()
        fs = ExtendedGcsFileSystem(token="anon")
        assert fs.base == "https://storage.mtls.googleapis.com/storage/v1/"

        await fs._get_control_plane_client()
        kwargs = mock_transport_cls.create_channel.call_args.kwargs
        assert kwargs.get("host") == "storage.googleapis.com"
    ExtendedGcsFileSystem.clear_instance_cache()


def test_extended_gcsfs_retry_init():
    fs = ExtendedGcsFileSystem(token="anon", retry_timeout=20.0, retry_initial=4.0)
    assert fs.retry_config["timeout"] == 20.0
    assert fs.retry_config["initial"] == 4.0
    assert "maximum" not in fs.retry_config


def test_extended_gcsfs_retry_init_invalid_key():
    fs = ExtendedGcsFileSystem(
        token="anon", retry_timeout=20.0, retry_invalid_key="value"
    )
    assert fs.retry_config["timeout"] == 20.0
    assert "invalid_key" not in fs.retry_config


def test_extended_gcsfs_get_retry_config():
    fs = ExtendedGcsFileSystem(token="anon", retry_timeout=20.0)

    # Test resolution from fs config
    retry = fs._get_retry_config()
    assert retry._timeout == 20.0
    assert retry._initial == DEFAULT_RETRY_CONFIG.get("initial")

    # Test resolution with call-site override
    retry_override = fs._get_retry_config(timeout=5.0, initial=2.0)
    assert retry_override._timeout == 5.0
    assert retry_override._initial == 2.0


class TestStorageControlRetryExecution:
    """Tests covering storage control retries, timeouts, and idempotency parameters."""

    @pytest.mark.asyncio
    async def test_retry_config_passed(self, gcs_hns, gcs_hns_mocks):
        """Verify that retry config is passed correctly to client calls."""
        from google.api_core.retry import AsyncRetry

        gcsfs = gcs_hns
        path = f"{TEST_HNS_BUCKET}/test_retry_config"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["info"].side_effect = FileNotFoundError
            mock_create = mocks["control_client"].create_folder
            mock_create.return_value = mock.AsyncMock()

            await gcsfs._create_hns_folder(
                path, TEST_HNS_BUCKET, "test_retry_config", create_parents=False
            )

            mock_create.assert_called_once()
            kwargs = mock_create.call_args.kwargs

            # Verify retry argument is an AsyncRetry object
            assert isinstance(kwargs["retry"], AsyncRetry)

            # Verify request_id is set and consistent (idempotency key)
            req = kwargs["request"]
            assert req.request_id is not None
            assert len(req.request_id) > 0

    @pytest.mark.asyncio
    async def test_per_attempt_timeout_respected(self, gcs_hns, gcs_hns_mocks):
        """Verify that per-attempt timeout is passed correctly."""
        gcsfs = gcs_hns
        path = f"{TEST_HNS_BUCKET}/test_per_attempt_timeout"

        with gcs_hns_mocks(layouts.STANDARD_HIERARCHICAL, gcsfs) as mocks:
            mocks["info"].side_effect = FileNotFoundError
            mock_create = mocks["control_client"].create_folder
            mock_create.return_value = mock.AsyncMock()

            await gcsfs._create_hns_folder(
                path, TEST_HNS_BUCKET, "test_per_attempt_timeout", create_parents=False
            )

            mock_create.assert_called_once()
            kwargs = mock_create.call_args.kwargs
            assert kwargs["timeout"] == 30.0  # STORAGE_CONTROL_RPC_TIMEOUT


class TestExtendedGcsFileSystemBucketLayout:
    """Unit tests for ExtendedGcsFileSystem _get_bucket_layout and grpc_client."""

    @pytest.fixture(autouse=True)
    def _no_client_cert(self):
        """Ignore any client certificate configured on the test machine."""
        with mock.patch("gcsfs.core._use_client_cert", return_value=False):
            yield

    @pytest.fixture
    def extended_gcsfs(self):
        ExtendedGcsFileSystem.clear_instance_cache()
        # The default GCS endpoint, where the lookup is retried and its
        # transient failures raise; emulator endpoints skip or try once.
        return ExtendedGcsFileSystem(
            token="anon",
            endpoint_url="https://storage.googleapis.com",
            skip_instance_cache=True,
        )

    @staticmethod
    @contextlib.contextmanager
    def _layout_rpc(fs, **get_storage_layout):
        """Mock the control client; yields (client getter, get_storage_layout)."""
        with mock.patch.object(
            fs, "_get_control_plane_client", new_callable=mock.AsyncMock
        ) as getter:
            rpc = mock.AsyncMock(**get_storage_layout)
            getter.return_value.get_storage_layout = rpc
            yield getter, rpc

    @pytest.mark.parametrize("token", [None, "anon"])
    def test_anonymous_access_uses_anonymous_credentials(self, token):
        # With token=None, gcsfs falls back to anonymous access when no other
        # method works (#1109). The gRPC clients must not then look for
        # default credentials themselves.
        with contextlib.ExitStack() as stack:
            for method in (
                "_connect_google_default",
                "_connect_cache",
                "_connect_cloud",
            ):
                stack.enter_context(
                    mock.patch.object(
                        GoogleCredentials, method, side_effect=ValueError("unavailable")
                    )
                )
            fs = ExtendedGcsFileSystem(
                token=token,
                endpoint_url="https://storage.googleapis.com",
                skip_instance_cache=True,
            )
        assert fs.credentials.credentials is None
        assert isinstance(fs.credential, AnonymousCredentials)

    def test_supplied_credentials_are_passed_to_grpc(self):
        creds = Credentials(token="token")
        fs = ExtendedGcsFileSystem(token=creds, skip_instance_cache=True)
        assert fs.credential is creds

    # An empty GOOGLE_CLOUD_UNIVERSE_DOMAIN means unset, as in google-cloud-storage.
    # The gapic clients reject an empty universe unless it is passed explicitly.

    def test_empty_universe_domain_keeps_default_endpoint(self, monkeypatch):
        monkeypatch.delenv("STORAGE_EMULATOR_HOST", raising=False)
        monkeypatch.setenv("GOOGLE_CLOUD_UNIVERSE_DOMAIN", "")
        fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        assert fs._grpc_location == "https://storage.googleapis.com"
        assert fs._serves_control_api() is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "endpoint_url", [None, "https://storage.us-central1.rep.googleapis.com"]
    )
    async def test_control_plane_client_with_empty_universe_domain(
        self, monkeypatch, endpoint_url
    ):
        monkeypatch.delenv("STORAGE_EMULATOR_HOST", raising=False)
        monkeypatch.setenv("GOOGLE_CLOUD_UNIVERSE_DOMAIN", "")
        fs = ExtendedGcsFileSystem(
            token="anon", endpoint_url=endpoint_url, skip_instance_cache=True
        )
        try:
            client = await fs._get_control_plane_client()
            assert client.universe_domain == "googleapis.com"
        finally:
            await fs._close_resources()

    @pytest.mark.asyncio
    async def test_grpc_client_with_empty_universe_domain(self, monkeypatch):
        monkeypatch.delenv("STORAGE_EMULATOR_HOST", raising=False)
        monkeypatch.setenv("GOOGLE_CLOUD_UNIVERSE_DOMAIN", "")
        fs = ExtendedGcsFileSystem(
            token=Credentials(token="token"), skip_instance_cache=True
        )
        try:
            client = await fs._get_grpc_client()
            assert client.grpc_client.universe_domain == "googleapis.com"
        finally:
            await fs._close_resources()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "layout_fields, expected_bucket_layout",
        [
            (
                {"location_type": "zone", "hierarchical_namespace": {"enabled": True}},
                layouts.ZONAL_HIERARCHICAL,
            ),
            # A zonal response without the HNS field is still hierarchical.
            ({"location_type": "zone"}, layouts.ZONAL_HIERARCHICAL),
            (
                {
                    "location_type": "multi-region",
                    "hierarchical_namespace": {"enabled": True},
                },
                layouts.STANDARD_HIERARCHICAL,
            ),
            (
                {
                    "location_type": "region",
                    "hierarchical_namespace": {"enabled": False},
                },
                layouts.STANDARD,
            ),
            ({"location_type": "region"}, layouts.STANDARD),
            (
                {"location_type": "region", "rapid_cache_info": {"cache_type": ""}},
                layouts.STANDARD,
            ),
            (
                {
                    "location_type": "region",
                    "rapid_cache_info": {"cache_type": "unknown-cache-type"},
                },
                layouts.STANDARD,
            ),
            (
                {
                    "location_type": "region",
                    "rapid_cache_info": {"cache_type": "rapid-cache-ultra"},
                },
                layouts.STANDARD_RCU,
            ),
            (
                {
                    "location_type": "region",
                    "hierarchical_namespace": {"enabled": True},
                    "rapid_cache_info": {"cache_type": "rapid-cache-ultra"},
                },
                layouts.HIERARCHICAL_RCU,
            ),
            (
                {
                    "location_type": "region",
                    "rapid_cache_info": {"cache_type": "rapid-cache"},
                },
                layouts.STANDARD_RAPID_CACHE,
            ),
            (
                {
                    "location_type": "region",
                    "hierarchical_namespace": {"enabled": True},
                    "rapid_cache_info": {"cache_type": "rapid-cache"},
                },
                layouts.HIERARCHICAL_RAPID_CACHE,
            ),
        ],
    )
    async def test_get_bucket_layout_detection(
        self, extended_gcsfs, layout_fields, expected_bucket_layout
    ):
        fs = extended_gcsfs
        response = storage_control_v2.StorageLayout(**layout_fields)

        with mock.patch.object(
            fs, "_get_control_plane_client", new_callable=mock.AsyncMock
        ) as mock_client_getter:
            mock_client = mock_client_getter.return_value
            mock_client.get_storage_layout = mock.AsyncMock(return_value=response)

            bucket_layout = await fs._get_bucket_layout("test-bucket")
            assert bucket_layout == expected_bucket_layout

            mock_client.get_storage_layout.assert_awaited_once_with(
                name="projects/_/buckets/test-bucket/storageLayout",
                retry=mock.ANY,
                timeout=mock.ANY,
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "emulator_host, endpoint_url",
        [
            (None, "http://localhost:4443"),
            (None, "HTTP://localhost:4443"),
            ("localhost:4443", None),
            ("HTTP://localhost:4443", None),
        ],
    )
    async def test_layout_lookup_skips_plain_http_endpoint(
        self, monkeypatch, emulator_host, endpoint_url
    ):
        # The control channel always uses TLS, so it can never reach an
        # http:// endpoint such as fake-gcs-server: no RPC, nothing to retry.
        if emulator_host:
            monkeypatch.setenv("STORAGE_EMULATOR_HOST", emulator_host)
            fs = ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
        else:
            fs = ExtendedGcsFileSystem(
                token="anon",
                endpoint_url=endpoint_url,
                skip_instance_cache=True,
            )
        assert fs._serves_control_api() is False
        with self._layout_rpc(fs) as (getter, _):
            assert await fs._lookup_bucket_layout("b") == BucketLayout.UNKNOWN
            assert await fs._lookup_bucket_layout("b") == BucketLayout.UNKNOWN
        getter.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            api_exceptions.PermissionDenied("denied"),
            # What an anonymous caller gets for a private bucket.
            api_exceptions.Unauthenticated(
                "Anonymous caller does not have storage.objects.list access"
            ),
            api_exceptions.InvalidArgument("bad request"),
            api_exceptions.MethodNotImplemented("not implemented"),
        ],
    )
    async def test_layout_lookup_caches_definitive_errors(
        self, extended_gcsfs, error, caplog
    ):
        fs = extended_gcsfs
        with (
            caplog.at_level(logging.WARNING, logger="gcsfs"),
            self._layout_rpc(fs, side_effect=error) as (_, rpc),
        ):
            for _ in range(3):
                assert await fs._lookup_bucket_layout("b") == BucketLayout.UNKNOWN
        rpc.assert_awaited_once()
        # One warning, carrying the server's own message (which names a
        # missing permission when that is the cause).
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert str(error) in warnings[0].getMessage()

    @pytest.mark.asyncio
    async def test_layout_lookup_ignores_empty_bucket(self, extended_gcsfs):
        # Root and bucket-level glob paths split to bucket "": there is no
        # bucket to look up.
        fs = extended_gcsfs
        with self._layout_rpc(fs) as (getter, _):
            assert await fs._lookup_bucket_layout("") == BucketLayout.UNKNOWN
        getter.assert_not_awaited()
        assert "" not in fs._storage_layout_cache

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "endpoint_url",
        [
            "https://storage.googleapis.com",
            # Only the Storage Control API answers NotFound, so a missing
            # bucket is not cached on other endpoints either.
            "https://storage.us-central1.rep.googleapis.com",
        ],
    )
    async def test_layout_lookup_rechecks_missing_bucket(self, endpoint_url, caplog):
        # A missing bucket is not remembered, so a bucket created later is
        # detected on the next operation.
        fs = ExtendedGcsFileSystem(
            token="anon", endpoint_url=endpoint_url, skip_instance_cache=True
        )
        with (
            caplog.at_level(logging.WARNING, logger="gcsfs"),
            self._layout_rpc(fs, side_effect=api_exceptions.NotFound("nf")) as (
                _,
                rpc,
            ),
        ):
            assert await fs._lookup_bucket_layout("b") == BucketLayout.UNKNOWN
            assert await fs._lookup_bucket_layout("b") == BucketLayout.UNKNOWN
        assert rpc.await_count == 2
        assert "b" not in fs._storage_layout_cache
        # The caller's own request reports the missing bucket.
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "endpoint_url",
        [
            "https://storage.googleapis.com",
            "https://storage.googleapis.com/",
            "https://storage.googleapis.com:443",
            "https://storage.googleapis.com:443/",
        ],
    )
    @pytest.mark.parametrize(
        "error",
        [
            api_exceptions.RetryError("budget exhausted", cause=None),
            api_exceptions.ServiceUnavailable("unavailable"),
            api_exceptions.DeadlineExceeded("deadline"),
            api_exceptions.Unauthenticated("Invalid Credentials"),
            asyncio.TimeoutError(),
        ],
    )
    async def test_layout_lookup_default_endpoint_retries_and_raises_transient(
        self, endpoint_url, error, caplog
    ):
        fs = ExtendedGcsFileSystem(
            token=Credentials(token="token"),
            endpoint_url=endpoint_url,
            skip_instance_cache=True,
        )
        with (
            caplog.at_level(logging.WARNING, logger="gcsfs"),
            self._layout_rpc(fs, side_effect=error) as (_, rpc),
        ):
            with pytest.raises(type(error)):
                await fs._lookup_bucket_layout("b")
        assert rpc.await_args.kwargs["retry"] is not None
        assert "b" not in fs._storage_layout_cache
        # The raised gapic error does not say why a plain read or write failed:
        # the warning names the bucket, the lookup and the opt-out.
        (warning,) = [r for r in caplog.records if r.levelno == logging.WARNING]
        message = warning.getMessage()
        assert "bucket b" in message
        assert "Storage Control" in message
        assert "GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false" in message

    @pytest.mark.asyncio
    async def test_layout_lookup_raises_rejected_credentials(self, caplog):
        # gRPC rejects bad or expired credentials with this 401 message, which
        # is_transient_exception does not match. Caching UNKNOWN would keep
        # flat semantics after the credentials work again.
        fs = ExtendedGcsFileSystem(
            token=Credentials(token="token"),
            endpoint_url="https://storage.googleapis.com",
            skip_instance_cache=True,
        )
        error = api_exceptions.Unauthenticated(
            "Request had invalid authentication credentials. Expected OAuth 2 "
            "access token, login cookie or other valid authentication credential."
        )
        with (
            caplog.at_level(logging.WARNING, logger="gcsfs"),
            self._layout_rpc(fs, side_effect=error) as (_, rpc),
        ):
            for _ in range(2):
                with pytest.raises(api_exceptions.Unauthenticated):
                    await fs._lookup_bucket_layout("b")
        assert rpc.await_count == 2
        assert "b" not in fs._storage_layout_cache
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 2
        assert all("Storage Control" in r.getMessage() for r in warnings)

    @staticmethod
    def _client_cert_fs(monkeypatch):
        """A filesystem on the default endpoint whose HTTP path uses mTLS."""
        monkeypatch.delenv("STORAGE_EMULATOR_HOST", raising=False)
        monkeypatch.delenv("GOOGLE_CLOUD_UNIVERSE_DOMAIN", raising=False)
        with mock.patch("gcsfs.core._use_client_cert", return_value=True):
            return ExtendedGcsFileSystem(
                token=Credentials(token="cert-bound"), skip_instance_cache=True
            )

    @pytest.mark.asyncio
    async def test_layout_lookup_client_cert_unverified_401_falls_back(
        self, monkeypatch
    ):
        # The gRPC clients present no client certificate, so GCS rejects a
        # certificate-bound token there, while mTLS HTTP accepts it.
        fs = self._client_cert_fs(monkeypatch)
        error = api_exceptions.Unauthenticated(
            "Request had invalid authentication credentials."
        )
        with self._layout_rpc(fs, side_effect=error):
            assert await fs._lookup_bucket_layout("b") == BucketLayout.UNKNOWN
        assert "b" in fs._storage_layout_fallbacks
        assert "b" not in fs._storage_layout_cache

    @pytest.mark.asyncio
    async def test_layout_lookup_client_cert_learned_endpoint_raises(self, monkeypatch):
        # Once a lookup succeeds, the token works over gRPC: a later 401 is a
        # real credential failure and must not switch to flat semantics.
        fs = self._client_cert_fs(monkeypatch)
        hns = storage_control_v2.StorageLayout(
            location_type="region", hierarchical_namespace={"enabled": True}
        )
        error = api_exceptions.Unauthenticated(
            "Request had invalid authentication credentials."
        )
        with self._layout_rpc(fs, side_effect=[hns, error]):
            assert await fs._lookup_bucket_layout("a") == layouts.STANDARD_HIERARCHICAL
            with pytest.raises(api_exceptions.Unauthenticated):
                await fs._lookup_bucket_layout("c")
        assert "c" not in fs._storage_layout_fallbacks

    @pytest.mark.asyncio
    async def test_cat_ranges_returns_layout_errors_per_range(self, extended_gcsfs):
        # A bucket whose layout lookup fails gets the error for each of its
        # ranges (on_error="return" is the default); other buckets are read.
        fs = extended_gcsfs
        fs._storage_layout_cache["good"] = layouts.STANDARD
        outage = api_exceptions.ServiceUnavailable("down")
        with (
            self._layout_rpc(fs, side_effect=outage) as (_, rpc),
            mock.patch.object(
                fs, "_cat_file", new_callable=mock.AsyncMock, return_value=b"G"
            ),
        ):
            res = await fs._cat_ranges(
                ["good/a", "bad/x", "bad/y"], [0, 0, 0], [1, 1, 1]
            )
        assert res == [b"G", outage, outage]
        # One lookup for the failing bucket, not one per file.
        assert rpc.await_count == 1

    @pytest.mark.asyncio
    async def test_cat_ranges_layout_error_with_zonal_bucket(self, extended_gcsfs):
        fs = extended_gcsfs
        fs._storage_layout_cache["good"] = layouts.ZONAL_HIERARCHICAL
        outage = api_exceptions.ServiceUnavailable("down")

        def zonal_streams(p, idxs, starts, ends, num_streams, results, limiter, **kw):
            async def stream():
                for i in idxs:
                    results[i] = b"Z"

            return [stream()]

        with (
            self._layout_rpc(fs, side_effect=outage),
            mock.patch.object(
                fs, "_zonal_file_stream_coros", side_effect=zonal_streams
            ),
        ):
            res = await fs._cat_ranges(["good/a", "bad/x"], [0, 0], [1, 1])
        assert res == [b"Z", outage]

    @pytest.mark.asyncio
    async def test_cat_ranges_every_layout_lookup_fails(self, extended_gcsfs):
        fs = extended_gcsfs
        outage = api_exceptions.ServiceUnavailable("down")
        with self._layout_rpc(fs, side_effect=outage):
            assert await fs._cat_ranges(["bad/x", "bad/y"], [0, 0], [1, 1]) == [
                outage,
                outage,
            ]

    @pytest.mark.asyncio
    async def test_cat_ranges_layout_error_on_error_raise_first_in_order(
        self, extended_gcsfs
    ):
        fs = extended_gcsfs
        fs._storage_layout_cache["good"] = layouts.STANDARD
        with (
            self._layout_rpc(fs, side_effect=api_exceptions.ServiceUnavailable("down")),
            mock.patch.object(
                fs,
                "_cat_file",
                new_callable=mock.AsyncMock,
                side_effect=FileNotFoundError("good/a"),
            ),
        ):
            with pytest.raises(FileNotFoundError):
                await fs._cat_ranges(
                    ["good/a", "bad/x"], [0, 0], [1, 1], on_error="raise"
                )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            api_exceptions.Cancelled("cancelled"),
            api_exceptions.Aborted("aborted"),
            api_exceptions.DataLoss("data loss"),
        ],
    )
    async def test_layout_lookup_default_endpoint_raises_unexpected_status(self, error):
        fs = ExtendedGcsFileSystem(
            token=Credentials(token="t"),
            endpoint_url="https://storage.googleapis.com",
            skip_instance_cache=True,
        )
        with self._layout_rpc(fs, side_effect=error):
            with pytest.raises(type(error)):
                await fs._lookup_bucket_layout("b")
        assert "b" not in fs._storage_layout_cache

    @pytest.mark.asyncio
    async def test_layout_lookup_learns_endpoint_serves_control_api(self):
        fs = ExtendedGcsFileSystem(
            token=Credentials(token="t"),
            endpoint_url="https://storage-myendpoint.p.googleapis.com",
            skip_instance_cache=True,
        )
        response = storage_control_v2.StorageLayout(location_type="region")
        with self._layout_rpc(
            fs, side_effect=[response, api_exceptions.ServiceUnavailable("blip")]
        ) as (_, rpc):
            assert await fs._lookup_bucket_layout("a") == layouts.STANDARD
            assert rpc.await_args.kwargs["retry"] is None
            with pytest.raises(api_exceptions.ServiceUnavailable):
                await fs._lookup_bucket_layout("c")
            assert rpc.await_args.kwargs["retry"] is not None
        assert "c" not in fs._storage_layout_cache

    @pytest.mark.asyncio
    async def test_layout_lookup_unlearned_endpoint_falls_back(self):
        fs = ExtendedGcsFileSystem(
            token=Credentials(token="t"),
            endpoint_url="https://storage-myendpoint.p.googleapis.com",
            skip_instance_cache=True,
        )
        with self._layout_rpc(
            fs, side_effect=api_exceptions.ServiceUnavailable("blip")
        ) as (_, rpc):
            assert await fs._lookup_bucket_layout("b") == BucketLayout.UNKNOWN
        assert rpc.await_args.kwargs["retry"] is None

    @pytest.mark.asyncio
    async def test_endpoint_learning_is_per_instance(self):
        psc = "https://storage-myendpoint.p.googleapis.com"
        fs1 = ExtendedGcsFileSystem(
            token=Credentials(token="t"), endpoint_url=psc, skip_instance_cache=True
        )
        with self._layout_rpc(
            fs1, return_value=storage_control_v2.StorageLayout(location_type="region")
        ):
            await fs1._lookup_bucket_layout("a")
        assert fs1._serves_control_api() is True
        fs2 = ExtendedGcsFileSystem(
            token=Credentials(token="t"), endpoint_url=psc, skip_instance_cache=True
        )
        assert fs2._serves_control_api() is None

    @pytest.mark.asyncio
    async def test_layout_lookup_custom_endpoint_single_attempt(self):
        # A regional endpoint does not serve Storage Control and answers 500.
        fs = ExtendedGcsFileSystem(
            token="anon",
            endpoint_url="https://storage.us-central1.rep.googleapis.com",
            skip_instance_cache=True,
        )
        error = api_exceptions.InternalServerError("http2 header status: 400")
        with self._layout_rpc(fs, side_effect=error) as (_, rpc):
            assert await fs._lookup_bucket_layout("b") == BucketLayout.UNKNOWN
            assert await fs._lookup_bucket_layout("b") == BucketLayout.UNKNOWN
        rpc.assert_awaited_once()
        assert rpc.await_args.kwargs["retry"] is None

    @pytest.mark.asyncio
    async def test_get_bucket_layout_propagates_non_api_errors(self, extended_gcsfs):
        fs = extended_gcsfs
        with self._layout_rpc(fs, side_effect=ValueError("bug")):
            with pytest.raises(ValueError):
                await fs._lookup_bucket_layout("b")

    @pytest.mark.asyncio
    async def test_lookup_bucket_layout_caches_known_layout(self, extended_gcsfs):
        fs = extended_gcsfs
        response = storage_control_v2.StorageLayout(
            location_type="region", hierarchical_namespace={"enabled": True}
        )
        with self._layout_rpc(fs, return_value=response) as (_, rpc):
            assert await fs._lookup_bucket_layout("b") == layouts.STANDARD_HIERARCHICAL
            assert await fs._lookup_bucket_layout("b") == layouts.STANDARD_HIERARCHICAL
        rpc.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_hns_ops_raise_on_transient_layout_lookup(self, extended_gcsfs):
        # During a Storage Control outage, HNS operations must fail rather
        # than run with flat-bucket semantics (mv moving nothing, makedirs
        # creating no folder, rm leaving folders behind).
        fs = extended_gcsfs
        outage = api_exceptions.RetryError("budget exhausted", cause=None)
        with (
            self._layout_rpc(fs, side_effect=outage),
            mock.patch.object(
                fs, "_exists", new_callable=mock.AsyncMock, return_value=True
            ),
            mock.patch.object(
                gcsfs_core.GCSFileSystem, "_mv", new_callable=mock.AsyncMock
            ) as flat_mv,
            mock.patch.object(
                gcsfs_core.GCSFileSystem, "_rm", new_callable=mock.AsyncMock
            ) as flat_rm,
        ):
            with pytest.raises(api_exceptions.RetryError):
                await fs._mv("b/d1", "b/d2")
            with pytest.raises(api_exceptions.RetryError):
                await fs._makedirs("b/x/y")
            with pytest.raises(api_exceptions.RetryError):
                await fs._rm("b/d1", recursive=True)
        flat_mv.assert_not_awaited()
        flat_rm.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_layout_fallback_is_not_an_answer(self, extended_gcsfs):
        fs = extended_gcsfs
        with self._layout_rpc(
            fs, side_effect=api_exceptions.PermissionDenied("denied")
        ):
            assert await fs._lookup_bucket_layout("b") == BucketLayout.UNKNOWN
        assert "b" not in fs._storage_layout_cache
        assert "b" in fs._storage_layout_fallbacks

    @pytest.mark.asyncio
    async def test_layout_fallback_expires(self, extended_gcsfs):
        fs = extended_gcsfs
        now = 1000.0
        with (
            mock.patch("gcsfs.extended_gcsfs.time.monotonic", side_effect=lambda: now),
            self._layout_rpc(
                fs, side_effect=api_exceptions.PermissionDenied("denied")
            ) as (_, rpc),
        ):
            assert await fs._lookup_bucket_layout("b") == BucketLayout.UNKNOWN
            assert rpc.await_count == 1

            now = 1299.0
            assert await fs._lookup_bucket_layout("b") == BucketLayout.UNKNOWN
            assert rpc.await_count == 1

            now = 1300.1
            assert await fs._lookup_bucket_layout("b") == BucketLayout.UNKNOWN
            assert rpc.await_count == 2

    @pytest.mark.asyncio
    async def test_layout_fallback_renewed_not_stacked(self, extended_gcsfs):
        fs = extended_gcsfs
        now = 1000.0
        with (
            mock.patch("gcsfs.extended_gcsfs.time.monotonic", side_effect=lambda: now),
            self._layout_rpc(fs, side_effect=api_exceptions.PermissionDenied("denied")),
        ):
            await fs._lookup_bucket_layout("b")
            now = 1300.1
            await fs._lookup_bucket_layout("b")
        assert fs._storage_layout_fallbacks == {"b": 1600.1}

    @pytest.mark.asyncio
    async def test_expired_fallback_replaced_by_answer(self, extended_gcsfs):
        fs = extended_gcsfs
        now = 1000.0
        hns_response = storage_control_v2.StorageLayout(
            location_type="region", hierarchical_namespace={"enabled": True}
        )
        with (
            mock.patch("gcsfs.extended_gcsfs.time.monotonic", side_effect=lambda: now),
            self._layout_rpc(
                fs,
                side_effect=[api_exceptions.PermissionDenied("denied"), hns_response],
            ),
        ):
            assert await fs._lookup_bucket_layout("b") == BucketLayout.UNKNOWN
            now = 1300.1
            assert await fs._lookup_bucket_layout("b") == layouts.STANDARD_HIERARCHICAL
        assert fs._storage_layout_cache["b"] == layouts.STANDARD_HIERARCHICAL
        assert "b" not in fs._storage_layout_fallbacks

    @pytest.mark.asyncio
    async def test_answer_wins_over_stale_fallback(self, extended_gcsfs):
        fs = extended_gcsfs
        with (
            mock.patch("gcsfs.extended_gcsfs.time.monotonic", return_value=1000.0),
            self._layout_rpc(fs) as (_, rpc),
        ):
            fs._storage_layout_cache["b"] = layouts.STANDARD
            fs._remember_fallback("b")
            assert await fs._lookup_bucket_layout("b") == layouts.STANDARD
        rpc.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("target", [None, "b", "gs://b/key"])
    async def test_invalidate_drops_fallback(self, extended_gcsfs, target):
        fs = extended_gcsfs
        with self._layout_rpc(
            fs, side_effect=api_exceptions.PermissionDenied("denied")
        ):
            await fs._lookup_bucket_layout("b")
        assert "b" in fs._storage_layout_fallbacks
        fs.invalidate_storage_layout_cache(target)
        assert "b" not in fs._storage_layout_fallbacks

    @pytest.mark.asyncio
    async def test_layout_fallback_uses_monotonic_clock(self, extended_gcsfs):
        fs = extended_gcsfs
        wall = 1_700_000_000.0
        with (
            mock.patch("gcsfs.extended_gcsfs.time.monotonic", return_value=1000.0),
            mock.patch("gcsfs.extended_gcsfs.time.time", side_effect=lambda: wall),
            self._layout_rpc(
                fs, side_effect=api_exceptions.PermissionDenied("denied")
            ) as (_, rpc),
        ):
            await fs._lookup_bucket_layout("b")
            wall += 10**6
            await fs._lookup_bucket_layout("b")
        rpc.assert_awaited_once()

    def test_invalidate_storage_layout_cache_single_bucket(self, extended_gcsfs):
        fs = extended_gcsfs
        fs._storage_layout_cache = {
            "bucket-a": layouts.STANDARD_RCU,
            "bucket-b": layouts.STANDARD_HIERARCHICAL,
        }

        fs.invalidate_storage_layout_cache("bucket-a")
        assert fs._storage_layout_cache == {"bucket-b": layouts.STANDARD_HIERARCHICAL}

        # A path inside the bucket drops that bucket's entry.
        fs.invalidate_storage_layout_cache("gs://bucket-b/some/key")
        assert fs._storage_layout_cache == {}

        # Invalidating a bucket that is not cached is a no-op.
        fs.invalidate_storage_layout_cache("missing-bucket")
        assert fs._storage_layout_cache == {}

    def test_invalidate_storage_layout_cache_all(self, extended_gcsfs):
        fs = extended_gcsfs
        fs._storage_layout_cache = {
            "bucket-a": layouts.STANDARD_RCU,
            "bucket-b": layouts.STANDARD_HIERARCHICAL,
        }

        fs.invalidate_storage_layout_cache()

        assert fs._storage_layout_cache == {}

    @pytest.mark.asyncio
    async def test_lookup_after_invalidate_requeries(self, extended_gcsfs):
        fs = extended_gcsfs

        with mock.patch.object(
            fs,
            "_get_bucket_layout",
            new_callable=mock.AsyncMock,
            side_effect=[layouts.STANDARD_RCU, layouts.STANDARD],
        ) as mock_get_layout:
            assert await fs._lookup_bucket_layout("bucket") == layouts.STANDARD_RCU

            fs.invalidate_storage_layout_cache("bucket")

            assert await fs._lookup_bucket_layout("bucket") == layouts.STANDARD
            assert mock_get_layout.await_count == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "op",
        [
            "rmdir_bucket",
            "mkdir_bucket",
            "mkdir_folder_creating_hns_bucket",
            "mkdir_folder_creating_bucket",
        ],
    )
    async def test_bucket_create_and_delete_drop_cached_layout(
        self, extended_gcsfs, op
    ):
        # A bucket created again under the same name may have another layout;
        # keeping the old one would pick the wrong data path (here RCU on a
        # bucket created without it) or the wrong HNS semantics.
        fs = extended_gcsfs
        fs._storage_layout_cache["b"] = layouts.STANDARD_RCU
        with (
            mock.patch.object(fs, "_call", new_callable=mock.AsyncMock) as call,
            mock.patch.object(
                fs, "_exists", new_callable=mock.AsyncMock, return_value=False
            ),
            mock.patch.object(fs, "_create_hns_folder", new_callable=mock.AsyncMock),
        ):
            if op == "rmdir_bucket":
                await fs._rmdir("b")
            elif op == "mkdir_bucket":
                await fs._mkdir("b")
            elif op == "mkdir_folder_creating_hns_bucket":
                await fs._mkdir(
                    "b/dir", create_parents=True, enable_hierarchical_namespace=True
                )
            else:
                await fs._mkdir("b/dir", create_parents=True)
        call.assert_awaited_once()
        assert "b" not in fs._storage_layout_cache

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "path, kwargs", [("b/", {}), ("b/dir", {"create_parents": True})]
    )
    async def test_mkdir_in_existing_bucket_keeps_cached_layout(
        self, extended_gcsfs, path, kwargs
    ):
        # No bucket is created, so the cached layout is still right.
        fs = extended_gcsfs
        fs._storage_layout_cache["b"] = layouts.STANDARD
        with (
            mock.patch.object(fs, "_call", new_callable=mock.AsyncMock) as call,
            mock.patch.object(
                fs, "_exists", new_callable=mock.AsyncMock, return_value=True
            ),
        ):
            await fs._mkdir(path, **kwargs)
        call.assert_not_awaited()
        assert fs._storage_layout_cache["b"] == layouts.STANDARD

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "op, error",
        [
            ("mkdir", FileExistsError("b")),
            ("rmdir", HttpError({"code": 409, "message": "bucket is not empty"})),
        ],
    )
    async def test_failed_bucket_create_or_delete_keeps_cached_layout(
        self, extended_gcsfs, op, error
    ):
        fs = extended_gcsfs
        fs._storage_layout_cache["b"] = layouts.STANDARD
        with mock.patch.object(
            fs, "_call", new_callable=mock.AsyncMock, side_effect=error
        ):
            with pytest.raises(type(error)):
                if op == "mkdir":
                    await fs._mkdir("b")
                else:
                    await fs._rmdir("b")
        assert fs._storage_layout_cache["b"] == layouts.STANDARD

    def test_bucket_layout_presets(self):
        assert BucketLayout.UNKNOWN == BucketLayout(
            StorageClass.UNKNOWN, CachingTier.NONE, NamespaceLayout.UNKNOWN
        )


@pytest.mark.parametrize(
    "error, serves_control_api, anonymous, expected",
    [
        (api_exceptions.NotFound("nf"), True, False, "MISSING"),
        (api_exceptions.NotFound("nf"), False, False, "MISSING"),
        (api_exceptions.PermissionDenied("x"), True, False, "FALLBACK"),
        (api_exceptions.InvalidArgument("x"), True, False, "FALLBACK"),
        (api_exceptions.FailedPrecondition("x"), True, False, "FALLBACK"),
        (api_exceptions.MethodNotImplemented("x"), True, False, "FALLBACK"),
        (
            api_exceptions.Unauthenticated(
                "Anonymous caller does not have storage.objects.list"
            ),
            True,
            True,
            "FALLBACK",
        ),
        (
            api_exceptions.Unauthenticated(
                "Request had invalid authentication credentials"
            ),
            True,
            False,
            "RAISE",
        ),
        (api_exceptions.Cancelled("x"), True, False, "RAISE"),
        (api_exceptions.Aborted("x"), True, False, "RAISE"),
        (api_exceptions.DataLoss("x"), True, False, "RAISE"),
        (api_exceptions.ServiceUnavailable("x"), True, False, "RAISE"),
        (api_exceptions.RetryError("budget", cause=None), True, False, "RAISE"),
        (asyncio.TimeoutError(), True, False, "RAISE"),
        (
            api_exceptions.InternalServerError("http2 header status: 400"),
            False,
            False,
            "FALLBACK",
        ),
        (api_exceptions.ServiceUnavailable("x"), False, False, "FALLBACK"),
        (asyncio.TimeoutError(), False, False, "FALLBACK"),
        (
            api_exceptions.Unauthenticated(
                "Request had invalid authentication credentials"
            ),
            False,
            False,
            "FALLBACK",
        ),
    ],
)
def test_classify_layout_error(error, serves_control_api, anonymous, expected):
    assert (
        _classify_layout_error(
            error, serves_control_api=serves_control_api, anonymous=anonymous
        )
        is _LayoutLookupOutcome[expected]
    )


@pytest.mark.parametrize(
    "error, expected",
    [
        (
            api_exceptions.Unauthenticated(
                "Request had invalid authentication credentials"
            ),
            "FALLBACK",
        ),
        (api_exceptions.ServiceUnavailable("x"), "RAISE"),
        (api_exceptions.NotFound("nf"), "MISSING"),
    ],
)
def test_classify_layout_error_unverified_client_cert(error, expected):
    # Only a 401 is explained by a certificate-bound token; other errors keep
    # the default endpoint's rules.
    assert (
        _classify_layout_error(
            error,
            serves_control_api=True,
            anonymous=False,
            unverified_client_cert=True,
        )
        is _LayoutLookupOutcome[expected]
    )
