"""Offline tests for caller ``headers`` on cat_file (fake values only)."""

import logging
from unittest import mock

import pytest

from gcsfs import GCSFileSystem

SECRETS = {
    "Authorization": "Bearer FAKE-AUTH",
    "Proxy-Authorization": "Basic FAKE-PROXY",
    "x-goog-encryption-key": "FAKE-CSEK",
    "X-Fake-Header": "fake-plain",
}


def _fs():
    # An http:// endpoint skips the unmocked gRPC layout lookup. The public
    # default class is used, so Extended is covered when importable.
    return GCSFileSystem(
        token="anon", endpoint_url="http://localhost:4443", skip_instance_cache=True
    )


def _patch(fs, name, **kw):
    return mock.patch.object(fs, name, new_callable=mock.AsyncMock, **kw)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "start,end,expected",
    [
        (None, None, {"If-Match": "fake-etag", "range": "bytes=1-2"}),
        (0, 10, {"If-Match": "fake-etag", "Range": "bytes=0-9"}),
    ],
)
async def test_cat_file_forwards_headers(start, end, expected):
    fs = _fs()
    headers = {"If-Match": "fake-etag", "range": "bytes=1-2"}
    with _patch(fs, "_call", return_value=({}, b"data")) as call:
        out = await fs._cat_file("bucket/f", start=start, end=end, headers=headers)
    assert out == b"data"
    assert call.await_args.kwargs["headers"] == expected
    assert headers == {"If-Match": "fake-etag", "range": "bytes=1-2"}


@pytest.mark.asyncio
async def test_cat_file_headers_stay_sequential_plain_stays_concurrent():
    fs = _fs()
    with (
        _patch(fs, "_call", return_value=({}, b"data")) as call,
        _patch(fs, "_cat_file_concurrent", return_value=b"conc") as conc,
    ):
        rng = {"Range": "bytes=5-6"}
        assert await fs._cat_file("bucket/f", concurrency=4, headers=rng) == b"data"
        conc.assert_not_awaited()
        assert call.await_args.kwargs["headers"] == rng
        # Control: no headers (get_file passes headers=None) stays concurrent.
        assert await fs._cat_file("bucket/f", concurrency=4, headers=None) == b"conc"
        conc.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_file_with_headers_keeps_request_fallback(tmp_path):
    fs = _fs()
    headers = {"If-Match": "fake-etag"}
    lpath = str(tmp_path / "out")
    with (
        _patch(fs, "_get_file_concurrent") as conc,
        _patch(fs, "_get_file_request") as req,
    ):
        await fs._get_file("bucket/f", lpath, concurrency=4, headers=headers)
        conc.assert_not_awaited()
        assert req.await_args.kwargs["headers"] is headers
        # Control: without headers the concurrent path is still routed.
        await fs._get_file("bucket/f", lpath, concurrency=4)
        conc.assert_awaited_once()


async def _logged_call(fs, caplog, headers):
    reply = (200, {}, None, b"x")
    with _patch(fs, "_request", return_value=reply) as request:
        with caplog.at_level(logging.DEBUG, logger="gcsfs"):
            await fs._call("GET", "b/{}/o/{}", "bucket", "key", headers=headers)
    assert "GET: b/{}/o/{}" in caplog.text  # positive control: record captured
    return request.await_args.kwargs["headers"]


@pytest.mark.asyncio
async def test_call_debug_log_omits_caller_headers(caplog):
    await _logged_call(_fs(), caplog, dict(SECRETS))
    for value in SECRETS.values():
        assert value not in caplog.text


@pytest.mark.asyncio
async def test_call_passes_single_use_iterator_to_request_intact(caplog):
    it = iter([("X-Fake-Header", "fake-plain"), ("If-Match", "fake-etag")])
    fs = _fs()
    assert await _logged_call(fs, caplog, it) is it
    sent = fs._get_headers(it)  # what the real request layer does
    assert sent["X-Fake-Header"] == "fake-plain" and sent["If-Match"] == "fake-etag"
    assert "fake-plain" not in caplog.text


@pytest.mark.asyncio
async def test_cat_ranges_forwards_headers_per_range_http():
    fs = _fs()
    headers = {"If-Match": "fake-etag"}
    with _patch(fs, "_call", return_value=({}, b"abc")) as call:
        res = await fs._cat_ranges(["bucket/f"] * 2, [0, 5], [3, 8], headers=headers)
    assert res == [b"abc", b"abc"]
    sent = [c.kwargs["headers"] for c in call.await_args_list]
    assert sorted(h["Range"] for h in sent) == ["bytes=0-2", "bytes=5-7"]
    assert all(h["If-Match"] == "fake-etag" for h in sent)
    assert headers == {"If-Match": "fake-etag"}


DATA = b"abcdefghijklmnop"
SAFE = {
    "User-Agent": "fake-agent/1.0",
    "if-match": "fake-etag",
    "X-Goog-Encryption-Algorithm": "AES256",
    "x-goog-encryption-key": "FAKE-CSEK",
    "x-goog-encryption-key-sha256": "FAKE-SHA",
}


def _chunk_fs(size=None, meta_error=None, data_error=None):
    """Offline fs whose ``_call`` serves dummy JSON metadata and ranged data GETs."""
    fs = _fs()
    fs.MIN_CHUNK_SIZE_FOR_CONCURRENCY = 4  # the 16-byte object splits in four
    meta, sent = [], []

    async def call(method, path, *args, json_out=False, **kw):
        if json_out:
            meta.append(args)
            if meta_error:
                raise meta_error
            return {"size": str(len(DATA) if size is None else size)}
        sent.append(dict(kw["headers"]))
        if data_error:
            raise data_error
        if "Range" not in kw["headers"]:
            return {}, DATA
        lo, hi = map(int, kw["headers"]["Range"][6:].split("-"))
        return {}, DATA[lo : hi + 1]

    fs._call = call
    return fs, meta, sent


@pytest.mark.asyncio
async def test_cat_file_safe_headers_read_in_parallel_on_cold_cache():
    fs, meta, sent = _chunk_fs()
    headers = dict(SAFE)
    out = await fs._cat_file("bucket/f", concurrency=4, headers=headers)
    assert out == DATA
    assert len(meta) == 1
    ranges = [h.pop("Range") for h in sent]
    spans = [tuple(map(int, r.removeprefix("bytes=").split("-"))) for r in ranges]
    # Numeric order: exact ranges and count (no duplicates), not completion order.
    assert sorted(spans) == [(0, 3), (4, 7), (8, 11), (12, 15)]
    assert all(h == SAFE for h in sent)  # ordinary headers on every chunk
    assert headers == SAFE  # caller mapping untouched


@pytest.mark.asyncio
async def test_cat_file_safe_headers_ignore_stale_cached_size():
    fs, meta, sent = _chunk_fs()
    fs.dircache["bucket"] = [dict(name="bucket/f", size=8, type="file")]
    headers = {"If-Match": "fake-etag"}
    assert await fs._cat_file("bucket/f", concurrency=4, headers=headers) == DATA


@pytest.mark.asyncio
@pytest.mark.parametrize("size,requests", [(None, 4), (5, 1)])
async def test_cat_file_safe_headers_snapshot_before_size_lookup(size, requests):
    fs, meta, sent = _chunk_fs(size=size)
    headers = {"If-Match": "first"}
    inner = fs._call

    async def call(method, path, *args, json_out=False, **kw):
        if json_out:
            headers["If-Match"] = "second"  # caller mutates during the await
        return await inner(method, path, *args, json_out=json_out, **kw)

    fs._call = call
    out = await fs._cat_file("bucket/f", concurrency=4, headers=headers)
    assert out == DATA
    assert len(meta) == 1 and len(sent) == requests
    assert all(h["If-Match"] == "first" for h in sent)
    assert headers == {"If-Match": "second"}  # the mutation really happened


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [0, 5])
async def test_cat_file_empty_or_short_object_still_sends_conditional_get(size):
    error = ValueError("mock precondition failed")
    fs, meta, sent = _chunk_fs(size=size, data_error=error)
    headers = {"If-Match": "fake-etag"}
    with pytest.raises(ValueError, match="mock precondition"):
        await fs._cat_file("bucket/f", concurrency=4, headers=headers)
    assert sent == [headers]


@pytest.mark.asyncio
async def test_cat_file_failed_metadata_falls_back_to_one_data_request():
    fs, meta, sent = _chunk_fs(meta_error=PermissionError("fake forbidden"))
    out = await fs._cat_file("bucket/f", concurrency=4, headers=dict(SAFE))
    assert out == DATA
    assert sent == [SAFE]


@pytest.mark.asyncio
async def test_cat_file_failed_metadata_does_not_swallow_data_errors():
    fs, meta, sent = _chunk_fs(
        meta_error=PermissionError("fake meta"),
        data_error=PermissionError("fake data"),
    )
    with pytest.raises(PermissionError, match="fake data"):
        await fs._cat_file("bucket/f", concurrency=4, headers=dict(SAFE))


@pytest.mark.asyncio
@pytest.mark.parametrize("start,end", [(0, 16), (None, 16), (4, 12)])
async def test_cat_file_bounded_reads_need_no_metadata(start, end):
    fs, meta, sent = _chunk_fs(meta_error=PermissionError("fake forbidden"))
    out = await fs._cat_file(
        "bucket/f", start=start, end=end, concurrency=4, headers=dict(SAFE)
    )
    assert out == DATA[start:end]
    assert not meta and len(sent) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers",
    [
        {"Range": "bytes=0-1"},
        {"If-Range": "fake-etag"},
        {"If-None-Match": "fake-etag"},
        {"If-Modified-Since": "Mon, 01 Jan 2024 00:00:00 GMT"},
        {"Accept-Encoding": "identity"},
        {"Authorization": "Bearer FAKE-AUTH"},
        {"X-Goog-User-Project": "fake-project"},
        {"If-Match": "fake-etag", "X-Fake-Header": "fake-plain"},
        {"If-Match": "fake-a", "if-match": "fake-b"},
        {b"If-Match": "fake-etag"},
    ],
)
async def test_cat_file_other_headers_keep_single_request(headers):
    fs, meta, sent = _chunk_fs()
    await fs._cat_file("bucket/f", concurrency=4, headers=headers)
    assert not meta and sent == [headers]


@pytest.mark.asyncio
async def test_cat_file_single_use_iterator_headers_stay_unread():
    fs, meta, sent = _chunk_fs()
    headers = iter([("If-Match", "fake-etag")])
    await fs._cat_file("bucket/f", concurrency=4, headers=headers)
    assert not meta and sent == [{"If-Match": "fake-etag"}]
