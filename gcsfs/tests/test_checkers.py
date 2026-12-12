import base64
from hashlib import md5

import google_crc32c
import pytest

from gcsfs.checkers import (
    ConsistencyChecker,
    Crc32cChecker,
    MD5Checker,
    SizeChecker,
    get_consistency_checker,
)
from gcsfs.retry import ChecksumError


def _compute_crc32c_b64(data: bytes) -> str:
    digest = google_crc32c.Checksum(data).digest()
    return base64.b64encode(digest).decode()


def google_response_from_data(expected_data: bytes, actual_data=None):
    actual_data = actual_data or expected_data
    checksum = md5(actual_data)
    checksum_b64 = base64.b64encode(checksum.digest()).decode("UTF-8")
    crc = _compute_crc32c_b64(actual_data)

    class response:
        content_length = len(actual_data)
        headers = {"X-Goog-Hash": f"md5={checksum_b64}, crc32c={crc}"}

    return response


def google_response_from_data_with_reverse_header_order(
    expected_data: bytes, actual_data=None
):
    actual_data = actual_data or expected_data
    checksum = md5(actual_data)
    checksum_b64 = base64.b64encode(checksum.digest()).decode("UTF-8")
    crc = _compute_crc32c_b64(actual_data)

    class response:
        content_length = len(actual_data)
        headers = {"X-Goog-Hash": f"crc32c={crc}, md5={checksum_b64}"}

    return response


def google_json_response_from_data(expected_data: bytes, actual_data=None):
    actual_data = actual_data or expected_data
    checksum = md5(actual_data)
    checksum_b64 = base64.b64encode(checksum.digest()).decode("UTF-8")

    response = {"md5Hash": checksum_b64, "size": len(actual_data)}

    # some manual checksums verified using gsutil ls -L
    # also can add using https://crccalc.com/
    # be careful about newlines
    crc32c_points = {
        b"hello world\n": "8P9ykg==",
        b"different checksum": "DoesntMatter==",
    }

    try:
        response["crc32c"] = crc32c_points[actual_data]
    except KeyError:
        pass

    return response


params = [
    (MD5Checker(), b"hello world", b"different checksum", (ChecksumError,)),
    (MD5Checker(), b"hello world", b"hello world", ()),
    (Crc32cChecker(), b"hello world", b"different checksum", (ChecksumError,)),
    (Crc32cChecker(), b"hello world", b"hello world", ()),
]


@pytest.mark.parametrize("checker, data, actual_data, raises", params)
def test_validate_headers(checker, data, actual_data, raises):
    response = google_response_from_data(actual_data)
    checker.update(data)

    if raises:
        with pytest.raises(raises):
            checker.validate_headers(response.headers)
    else:
        checker.validate_headers(response.headers)


params = [
    (MD5Checker(), b"hello world", b"different checksum", (ChecksumError,)),
    (MD5Checker(), b"hello world", b"hello world", ()),
    (Crc32cChecker(), b"hello world", b"different checksum", (ChecksumError,)),
    (Crc32cChecker(), b"hello world", b"hello world", ()),
]


@pytest.mark.parametrize("checker, data, actual_data, raises", params)
def test_validate_headers_with_reverse_order(checker, data, actual_data, raises):
    response = google_response_from_data_with_reverse_header_order(actual_data)
    checker.update(data)

    if raises:
        with pytest.raises(raises):
            checker.validate_headers(response.headers)
    else:
        checker.validate_headers(response.headers)


params = [
    (MD5Checker(), b"hello world", b"different checksum", (ChecksumError,)),
    (MD5Checker(), b"hello world", b"hello world", ()),
    (SizeChecker(), b"hello world", b"hello world", ()),
    (SizeChecker(), b"hello world", b"different size", (ChecksumError,)),
    (Crc32cChecker(), b"hello world", b"hello world", ()),
    (Crc32cChecker(), b"hello world", b"different size", (ChecksumError,)),
]


@pytest.mark.parametrize("checker, data, actual_data, raises", params)
def test_checker_validate_http_response(checker, data, actual_data, raises):
    response = google_response_from_data(data, actual_data=actual_data)
    checker.update(data)
    if raises:
        with pytest.raises(raises):
            checker.validate_http_response(response)
    else:
        checker.validate_http_response(response)


params = [
    (MD5Checker(), b"hello world", b"different checksum", (ChecksumError,)),
    (MD5Checker(), b"hello world", b"hello world", ()),
    (SizeChecker(), b"hello world", b"hello world", ()),
    (SizeChecker(), b"hello world", b"different size", (ChecksumError,)),
    (Crc32cChecker(), b"hello world", b"different checksum", (ChecksumError,)),
    (Crc32cChecker(), b"hello world\n", b"hello world\n", ()),
]


@pytest.mark.parametrize("checker, data, actual_data, raises", params)
def test_checker_validate_json_response(checker, data, actual_data, raises):
    response = google_json_response_from_data(data, actual_data=actual_data)
    checker.update(data)
    if raises:
        with pytest.raises(raises):
            checker.validate_json_response(response)
    else:
        checker.validate_json_response(response)


def test_get_consistency_checker():
    assert isinstance(get_consistency_checker("size"), SizeChecker)
    assert isinstance(get_consistency_checker("md5"), MD5Checker)
    assert isinstance(get_consistency_checker(None), ConsistencyChecker)
    assert isinstance(get_consistency_checker("unknown"), ConsistencyChecker)
    assert isinstance(get_consistency_checker("crc32c"), Crc32cChecker)


def test_consistency_checker_base():
    base = ConsistencyChecker()
    base.update(b"abc")
    base.validate_json_response({})
    base.validate_headers({})
    base.validate_http_response(None)


@pytest.mark.parametrize(
    "checker_cls, headers, match",
    [
        pytest.param(
            MD5Checker,
            {"X-Goog-Hash": "crc32c=12345"},
            "No md5 checksum",
            id="md5-header-omits-md5",
        ),
        pytest.param(
            MD5Checker,
            {"X-Goog-Hash": "md5="},
            "No md5 checksum",
            id="md5-header-empty-value",
        ),
        pytest.param(
            MD5Checker,
            {"X-Goog-Hash": "md5=   "},
            "No md5 checksum",
            id="md5-header-whitespace-value",
        ),
        pytest.param(
            MD5Checker,
            {"X-Goog-Hash": None},
            "No md5 checksum",
            id="md5-header-none-value",
        ),
        pytest.param(
            Crc32cChecker,
            {"X-Goog-Hash": "md5=12345"},
            "No crc32c checksum",
            id="crc32c-header-omits-crc32c",
        ),
        pytest.param(
            Crc32cChecker,
            {"X-Goog-Hash": "crc32c="},
            "No crc32c checksum",
            id="crc32c-header-empty-value",
        ),
        pytest.param(
            Crc32cChecker,
            {"X-Goog-Hash": "crc32c=   "},
            "No crc32c checksum",
            id="crc32c-header-whitespace-value",
        ),
        pytest.param(
            Crc32cChecker,
            {"X-Goog-Hash": None},
            "No crc32c checksum",
            id="crc32c-header-none-value",
        ),
        pytest.param(
            Crc32cChecker,
            {"X-Goog-Hash": "crc32c"},
            "No crc32c checksum",
            id="crc32c-header-bare-token",
        ),
        pytest.param(
            Crc32cChecker,
            {"X-Goog-Hash": "md5=abcrc32cdef=="},
            "No crc32c checksum",
            id="crc32c-header-md5-substring",
        ),
        pytest.param(
            Crc32cChecker,
            {},
            "No crc32c checksum",
            id="crc32c-header-missing",
        ),
    ],
)
def test_checker_missing_or_invalid_header_hash_raises_not_implemented_error(
    checker_cls, headers, match
):
    checker = checker_cls()
    checker.update(b"test")
    with pytest.raises(NotImplementedError, match=match):
        checker.validate_headers(headers)


def test_crc32c_validate_headers_strips_whitespace_and_anchors_prefix():
    checker = Crc32cChecker()
    checker.update(b"hello world\n")
    checker.validate_headers({"X-Goog-Hash": "md5=abcrc32cdef== , crc32c= 8P9ykg== "})


def test_md5_validate_headers_strips_whitespace():
    payload = b"hello world\n"
    md5_b64 = base64.b64encode(md5(payload).digest()).decode()
    checker = MD5Checker()
    checker.update(payload)
    checker.validate_headers({"X-Goog-Hash": f"crc32c=12345 , md5= {md5_b64} "})
    checker.validate_headers({"X-Goog-Hash": f"md5= {md5_b64.rstrip('=')} "})


@pytest.mark.parametrize(
    "checker_cls, response, match",
    [
        pytest.param(
            MD5Checker,
            {"size": 4},
            "No md5 checksum",
            id="md5-missing-key",
        ),
        pytest.param(
            MD5Checker,
            {"md5Hash": ""},
            "No md5 checksum",
            id="md5-empty-value",
        ),
        pytest.param(
            Crc32cChecker,
            {"size": 4},
            "No crc32c checksum",
            id="crc32c-missing-key",
        ),
        pytest.param(
            Crc32cChecker,
            {"crc32c": ""},
            "No crc32c checksum",
            id="crc32c-empty-value",
        ),
    ],
)
def test_checker_missing_json_hash_raises_not_implemented_error(
    checker_cls, response, match
):
    checker = checker_cls()
    checker.update(b"test")
    with pytest.raises(NotImplementedError, match=match):
        checker.validate_json_response(response)


def test_crc32c_checker_accepts_buffer_types():
    checker = get_consistency_checker("crc32c")
    assert isinstance(checker, Crc32cChecker)
    checker.update(b"hello ")
    checker.update(memoryview(b"wo"))
    ba = bytearray(b"r")
    checker.update(ba)
    ba.append(ord("x"))
    checker.update(memoryview(b"ld\n"))
    checker.validate_json_response({"crc32c": "8P9ykg=="})


def test_crc32c_checker_passes_memoryview_without_copy_when_supported():
    seen = []

    class BufferChecksum:
        def update(self, data):
            seen.append(data)

    checker = Crc32cChecker()
    checker.crc32c = BufferChecksum()
    mv = memoryview(b"hello")
    checker.update(mv)
    assert len(seen) == 1 and seen[0] is mv


def test_crc32c_checker_chunks_large_contiguous_fallback(monkeypatch):
    monkeypatch.setattr(Crc32cChecker, "_COPY_CHUNK_SIZE", 4)
    seen = []

    class BytesOnlyChecksum:
        def update(self, data):
            if not isinstance(data, bytes):
                raise TypeError("bytes required")
            seen.append(data)

    checker = Crc32cChecker()
    checker.crc32c = BytesOnlyChecksum()
    payload = bytearray(b"hello world\n")
    checker.update(payload)
    payload.append(ord("!"))
    assert seen == [b"hell", b"o wo", b"rld\n"]

    real_checker = Crc32cChecker()
    real_payload = bytearray(b"hello world\n")
    real_checker.update(real_payload)
    real_payload.append(ord("!"))
    real_checker.validate_json_response({"crc32c": "8P9ykg=="})


def test_crc32c_checker_copies_small_or_noncontiguous_buffer_on_type_error(
    monkeypatch,
):
    monkeypatch.setattr(Crc32cChecker, "_COPY_CHUNK_SIZE", 4)
    seen = []

    class BytesOnlyChecksum:
        def update(self, data):
            if not isinstance(data, bytes):
                raise TypeError("bytes required")
            seen.append(data)

    checker = Crc32cChecker()
    checker.crc32c = BytesOnlyChecksum()
    small = bytearray(b"hi")
    checker.update(small)
    small.append(ord("!"))
    checker.update(memoryview(b"a1b2c3d4e5")[::2])
    assert seen == [b"hi", b"abcde"]
