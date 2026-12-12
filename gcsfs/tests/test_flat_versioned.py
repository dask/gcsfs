"""Integration tests for object versioning on Standard (Flat) buckets."""

import logging
import os
import posixpath

import pytest
from google.cloud import storage

from gcsfs import GCSFileSystem
from gcsfs.tests.conftest import requires_real_gcs
from gcsfs.tests.settings import TEST_VERSIONED_BUCKET
from gcsfs.tests.utils import is_real_gcs

a = TEST_VERSIONED_BUCKET + "/tmp/test/a"
b = TEST_VERSIONED_BUCKET + "/tmp/test/b"

# Flag to track if the bucket was created by this test run.
_VERSIONED_BUCKET_CREATED_BY_TESTS = False


def is_versioning_enabled():
    """
    Helper function to check if the test bucket has versioning enabled.
    Returns a tuple of (bool, reason_string).
    """
    # Don't skip when using an emulator, as we create the versioned bucket ourselves.
    global _VERSIONED_BUCKET_CREATED_BY_TESTS
    if not is_real_gcs():
        return True, ""
    try:
        gcs = GCSFileSystem(project=os.getenv("GCSFS_TEST_PROJECT", "project"))
        if not gcs.exists(TEST_VERSIONED_BUCKET):
            logging.info(
                f"Creating versioned bucket for tests: {TEST_VERSIONED_BUCKET}"
            )
            gcs.mkdir(TEST_VERSIONED_BUCKET, enable_versioning=True)
            _VERSIONED_BUCKET_CREATED_BY_TESTS = True

        client = storage.Client(
            credentials=gcs.credentials.credentials, project=gcs.project
        )
        bucket = client.get_bucket(TEST_VERSIONED_BUCKET)
        if bucket.versioning_enabled:
            return True, ""
        return (
            False,
            f"Bucket '{TEST_VERSIONED_BUCKET}' does not have versioning enabled.",
        )
    except Exception as e:
        return (
            False,
            f"Could not verify versioning status for bucket '{TEST_VERSIONED_BUCKET}': {e}",
        )


pytestmark = pytest.mark.skipif(
    not is_versioning_enabled()[0], reason=is_versioning_enabled()[1]
)


def test_info_versioned(gcs_versioned):
    with gcs_versioned.open(a, "wb") as wo:
        wo.write(b"v1")
    v1 = gcs_versioned.info(a)["generation"]
    assert v1 is not None
    with gcs_versioned.open(a, "wb") as wo:
        wo.write(b"v2")
    v2 = gcs_versioned.info(a)["generation"]
    assert v2 is not None and v1 != v2
    assert gcs_versioned.info(f"{a}#{v1}")["generation"] == v1
    assert gcs_versioned.info(f"{a}?generation={v2}")["generation"] == v2


def test_cat_versioned(gcs_versioned):
    with gcs_versioned.open(b, "wb") as wo:
        wo.write(b"v1")
    v1 = gcs_versioned.info(b)["generation"]
    assert v1 is not None
    with gcs_versioned.open(b, "wb") as wo:
        wo.write(b"v2")
    assert gcs_versioned.cat(f"{b}#{v1}") == b"v1"


def test_open_pins_generation(gcs_versioned):
    with gcs_versioned.open(b, "wb") as wo:
        wo.write(b"v1")
    v1 = gcs_versioned.info(b)["generation"]

    with gcs_versioned.open(b, "rb") as ro:
        assert ro.generation == v1
        with gcs_versioned.open(b, "wb") as wo:
            wo.write(b"v2")
        assert ro.read() == b"v1"
    assert gcs_versioned.cat(b) == b"v2"


def test_open_older_generation(gcs_versioned):
    old = b"older-version-is-longer"
    gcs_versioned.pipe_file(b, old)
    v1 = gcs_versioned.info(b)["generation"]
    gcs_versioned.pipe_file(b, b"new")

    assert gcs_versioned.info(b, generation=v1)["size"] == len(old)
    with gcs_versioned.open(b, "rb", generation=v1, cache_type="none") as f:
        assert f.size == len(old)
        assert f.read() == old


def test_open_older_generation_warm_listing(gcs_versioned):
    old = b"older-version-is-longer"
    gcs_versioned.pipe_file(b, old)
    v1 = gcs_versioned.info(b)["generation"]
    gcs_versioned.pipe_file(b, b"new")
    # The cached listing only holds the current version.
    gcs_versioned.ls(posixpath.dirname(b), refresh=True)

    details = gcs_versioned.info(b, generation=v1)
    assert details["generation"] == v1
    assert details["size"] == len(old)
    with gcs_versioned.open(b, "rb", generation=v1, cache_type="none") as f:
        assert f.read() == old


def test_missing_generation_not_found(gcs_versioned):
    gcs_versioned.pipe_file(b, b"data")
    missing = str(int(gcs_versioned.info(b)["generation"]) - 1)
    for refresh in (False, True):
        if refresh:
            gcs_versioned.ls(posixpath.dirname(b), refresh=True)
        with pytest.raises(FileNotFoundError):
            gcs_versioned.info(b, generation=missing)
        with pytest.raises(FileNotFoundError):
            gcs_versioned.info(f"{b}#{missing}")
        with pytest.raises(FileNotFoundError):
            gcs_versioned.open(b, "rb", generation=missing)


def test_open_ignores_stale_listing(gcs_versioned):
    parent = posixpath.dirname(b)
    gcs_versioned.pipe_file(b, b"v1")
    gcs_versioned.ls(parent, refresh=True)
    stale = gcs_versioned.dircache[parent]
    # another writer overwrites the object; this instance's listing is stale
    gcs_versioned.pipe_file(b, b"v2")
    gcs_versioned.dircache[parent] = stale
    with gcs_versioned.open(b, "rb") as f:
        assert f.read() == b"v2"


def test_cp_versioned(gcs_versioned):
    with gcs_versioned.open(a, "wb") as wo:
        wo.write(b"v1")
    v1 = gcs_versioned.info(a)["generation"]
    assert v1 is not None
    with gcs_versioned.open(a, "wb") as wo:
        wo.write(b"v2")
    gcs_versioned.cp_file(f"{a}#{v1}", b)
    assert gcs_versioned.cat(b) == b"v1"


def test_ls_versioned(gcs_versioned):
    with gcs_versioned.open(b, "wb") as wo:
        wo.write(b"v1")
    v1 = gcs_versioned.info(b)["generation"]
    with gcs_versioned.open(b, "wb") as wo:
        wo.write(b"v2")
    v2 = gcs_versioned.info(b)["generation"]
    dpath = posixpath.dirname(b)
    versions = {f"{b}#{v1}", f"{b}#{v2}"}
    assert versions == set(gcs_versioned.ls(dpath, versions=True))
    assert versions == {
        entry["name"] for entry in gcs_versioned.ls(dpath, detail=True, versions=True)
    }
    assert gcs_versioned.ls(TEST_VERSIONED_BUCKET, versions=True) == [
        f"{TEST_VERSIONED_BUCKET}/tmp"
    ]


def test_find_versioned(gcs_versioned):
    with gcs_versioned.open(a, "wb") as wo:
        wo.write(b"v1")
    v1 = gcs_versioned.info(a)["generation"]
    with gcs_versioned.open(a, "wb") as wo:
        wo.write(b"v2")
    v2 = gcs_versioned.info(a)["generation"]
    versions = {f"{a}#{v1}", f"{a}#{v2}"}
    assert versions == set(gcs_versioned.find(a, versions=True))
    assert versions == set(gcs_versioned.find(a, detail=True, versions=True))


def test_find_versions_reads_literal_generation_query(gcs_versioned, gcs_factory):
    path = f"{TEST_VERSIONED_BUCKET}/http://example.com/api?generation=5"
    writer = gcs_factory(version_aware=False)
    expected = {}
    for payload in (b"first version", b"second version"):
        with writer.open(path, "wb") as f:
            f.write(payload)
        expected[f"{path}#{f.generation}"] = payload

    try:
        listed = gcs_versioned.find(TEST_VERSIONED_BUCKET, versions=True)
        assert {name: gcs_versioned.cat_file(name) for name in listed} == expected
    finally:
        writer.rm_file(path)


def test_write_captures_generation(gcs_versioned):
    with gcs_versioned.open(a, "wb") as wo:
        wo.write(b"test content")
    assert wo.generation is not None
    assert wo.generation == gcs_versioned.info(a)["generation"]


def test_write_captures_generation_multipart(gcs_versioned):
    with gcs_versioned.open(b, "wb") as wo:
        wo.write(b"first chunk")
        wo.flush()
        wo.write(b"second chunk")
    assert wo.generation is not None
    assert wo.generation == gcs_versioned.info(b)["generation"]


# fake-gcs-server ignores sourceObjects[].generation during compose and uses the live object.
@requires_real_gcs
def test_merge_versioned(gcs_versioned):
    with gcs_versioned.open(a, "wb") as wo:
        wo.write(b"a_v1")
    a_v1 = gcs_versioned.info(a)["generation"]

    with gcs_versioned.open(a, "wb") as wo:
        wo.write(b"a_v2")

    with gcs_versioned.open(b, "wb") as wo:
        wo.write(b"b_v1")
    b_v1 = gcs_versioned.info(b)["generation"]

    with gcs_versioned.open(b, "wb") as wo:
        wo.write(b"b_v2")

    merged = TEST_VERSIONED_BUCKET + "/tmp/test/merged"
    gcs_versioned.merge(merged, [f"{a}#{a_v1}", f"{b}#{b_v1}"])

    assert gcs_versioned.cat(merged) == b"a_v1b_v1"


@pytest.mark.parametrize(
    "key", ["dir/file#variant.txt", "http://example.com/a#variant.txt", "notes/item#+1"]
)
def test_read_old_generation_with_literal_hash_in_key(gcs_versioned, key):
    path = f"{TEST_VERSIONED_BUCKET}/{key}"
    gcs_versioned.pipe_file(path, b"first version")
    generation = gcs_versioned.info(path)["generation"]
    gcs_versioned.pipe_file(path, b"second version")

    versioned_path = f"{path}?generation={generation}"
    assert gcs_versioned.cat_file(versioned_path) == b"first version"
    assert gcs_versioned.info(versioned_path)["generation"] == generation
    assert gcs_versioned.cat_file(path) == b"second version"


@pytest.mark.parametrize("writer", ["pipe", "wb", "xb", "ab"])
@pytest.mark.parametrize(
    "suffix", ["#123", "?generation=123", "#variant?generation=123"]
)
def test_write_rejects_specific_generation_without_overwriting(
    gcs_versioned, writer, suffix
):
    key = f"{TEST_VERSIONED_BUCKET}/guarded"
    gcs_versioned.pipe_file(key, b"original")
    gcs_versioned.pipe_file(f"{key}#variant", b"original variant")
    path = f"{key}{suffix}"
    with pytest.raises(ValueError, match="Cannot write to specific object generation"):
        if writer == "pipe":
            gcs_versioned.pipe_file(path, b"replacement")
        else:
            with gcs_versioned.open(path, writer) as f:
                f.write(b"replacement")
    assert gcs_versioned.cat_file(key) == b"original"
    assert gcs_versioned.cat_file(f"{key}#variant") == b"original variant"


@pytest.mark.parametrize("mode", ["wb", "xb", "ab"])
def test_open_rejects_explicit_generation_for_write(gcs_versioned, mode):
    with pytest.raises(ValueError, match="Cannot write to specific object generation"):
        gcs_versioned.open(f"{TEST_VERSIONED_BUCKET}/explicit", mode, generation="123")


@pytest.mark.parametrize("writer", ["pipe", "wb"])
@pytest.mark.parametrize("suffix", ["#123", "?generation=123"])
def test_write_literal_generation_suffix_without_version_awareness(
    gcs_versioned, writer, suffix
):
    path = f"{TEST_VERSIONED_BUCKET}/literal{suffix}"
    gcs_versioned.version_aware = False
    try:
        if writer == "pipe":
            gcs_versioned.pipe_file(path, b"literal content")
        else:
            with gcs_versioned.open(path, writer) as f:
                f.write(b"literal content")
        assert gcs_versioned.cat_file(path) == b"literal content"
    finally:
        try:
            if gcs_versioned.exists(path):
                gcs_versioned.rm(path)
        finally:
            gcs_versioned.version_aware = True
