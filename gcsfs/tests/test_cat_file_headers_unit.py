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
