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
async def test_extended_cat_file_rejects_headers_on_direct_grpc_read():
    ext = pytest.importorskip("gcsfs.extended_gcsfs")
    fs = ext.ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)
    with (
        _patch(fs, "_uses_grpc_data_path", return_value=True),
        _patch(fs._mrd_pool_cache, "get") as get_pool,
    ):
        with pytest.raises(NotImplementedError):
            await fs._cat_file("bucket/f", start=0, end=10, headers={"If-Match": "e"})
    get_pool.assert_not_awaited()


ZONAL = "zonal-bkt"
STD = "std-bkt"
HDRS = {"If-Match": '"fake-etag"'}


def _ext_fs():
    ext = pytest.importorskip("gcsfs.extended_gcsfs")
    return ext.ExtendedGcsFileSystem(token="anon", skip_instance_cache=True)


def _layout(fs):
    return _patch(fs, "_uses_grpc_data_path", side_effect=lambda b: b == ZONAL)


@pytest.mark.asyncio
async def test_extended_cat_ranges_rejects_headers_per_range_on_grpc():
    fs = _ext_fs()
    unexpected = AssertionError("unexpected gRPC pool access")
    with (
        _layout(fs),
        _patch(fs._mrd_pool_cache, "get", side_effect=unexpected) as get_pool,
    ):
        res = await fs._cat_ranges(
            [f"{ZONAL}/f"] * 2, [0, 5], [3, 8], headers=HDRS, on_error="return"
        )
    assert [type(r) for r in res] == [NotImplementedError] * 2
    get_pool.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("on_error", ["return", "raise"])
async def test_extended_cat_ranges_mixed_headers_keep_order(on_error):
    fs = _ext_fs()
    paths = [f"{STD}/a", f"{ZONAL}/f", f"{STD}/b", f"{ZONAL}/g"]

    async def cat_file(path, start=None, end=None, **kwargs):
        if path.endswith("/b"):
            raise FileExistsError("412")
        return b"std"

    with (
        _layout(fs),
        _patch(fs, "_cat_file", side_effect=cat_file) as cat,
        _patch(
            fs._mrd_pool_cache,
            "get",
            side_effect=AssertionError("unexpected pool access"),
        ) as get_pool,
    ):
        call = fs._cat_ranges(paths, 0, 4, headers=HDRS, on_error=on_error)
        if on_error == "raise":
            # First error in input order is the Zonal range at index 1.
            with pytest.raises(NotImplementedError):
                await call
        else:
            res = await call
            assert res[0] == b"std"
            assert isinstance(res[1], NotImplementedError)
            assert isinstance(res[2], FileExistsError)
            assert isinstance(res[3], NotImplementedError)
    get_pool.assert_not_awaited()
    assert len(cat.await_args_list) == 2
    assert all(c.kwargs["headers"] == HDRS for c in cat.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [None, {}])
async def test_extended_cat_ranges_without_headers_still_uses_grpc_pool(headers):
    fs = _ext_fs()
    boom = RuntimeError("pool reached")
    with _layout(fs), _patch(fs._mrd_pool_cache, "get", side_effect=boom) as get_pool:
        res = await fs._cat_ranges([f"{ZONAL}/f"], 0, 3, headers=headers)
    get_pool.assert_awaited_once()
    assert res == [boom]


@pytest.mark.asyncio
async def test_extended_cat_ranges_standard_only_forwards_headers_to_fsspec():
    fs = _ext_fs()
    target = "fsspec.asyn.AsyncFileSystem._cat_ranges"
    with _layout(fs), mock.patch(target, new_callable=mock.AsyncMock) as sup:
        sup.return_value = [b"x"]
        res = await fs._cat_ranges([f"{STD}/a"], 0, 1, headers=HDRS)
    assert res == [b"x"]
    assert sup.await_args.kwargs["headers"] == HDRS
