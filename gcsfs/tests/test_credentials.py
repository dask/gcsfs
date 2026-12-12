import datetime
import os
import stat
from unittest.mock import MagicMock, Mock, patch

import pytest
import requests

from gcsfs import GCSFileSystem
from gcsfs.credentials import GoogleCredentials
from gcsfs.retry import HttpError, NonRetryableError
from gcsfs.tests.conftest import _close_gcs, requires_real_gcs
from gcsfs.tests.settings import TEST_BUCKET

MOCK_TOKEN_STR = "ya29.valid_raw_token_string"
MOCK_EXP_TIMESTAMP = 1764620492  # 2025-12-01 20:21:32 UTC


def test_googlecredentials_none():
    credentials = GoogleCredentials(project="myproject", token=None, access="read_only")
    headers = {}
    credentials.apply(headers)


def test_no_gce_check_skips_cloud():
    """When NO_GCE_CHECK=true, the 'cloud' method should not be attempted."""
    with patch.dict(os.environ, {"NO_GCE_CHECK": "true"}):
        with patch.object(GoogleCredentials, "_connect_cloud") as mock_cloud:
            # google_default and cloud will fail; anon will succeed
            with patch.object(
                GoogleCredentials,
                "_connect_google_default",
                side_effect=ValueError("no default"),
            ):
                GoogleCredentials(project="myproject", token=None, access="read_only")
            mock_cloud.assert_not_called()


def test_connect_google_default_uses_request():
    with patch("gcsfs.credentials.gauth.default") as mock_default:
        mock_default.return_value = (Mock(), "my-project")
        _ = GoogleCredentials(project=None, token="google_default", access="read_only")

        # Check if gauth.default was called with a 'request' argument
        _, kwargs = mock_default.call_args
        assert "request" in kwargs
        from google.auth.transport.requests import Request

        assert isinstance(kwargs["request"], Request)


def test_connect_cloud_success():
    with patch("google.auth.compute_engine.Credentials") as mock_creds_class:
        mock_creds = Mock()
        mock_creds_class.return_value = mock_creds

        cred = GoogleCredentials(
            project="my-project", access="read_only", token="cloud", on_google=True
        )

        assert cred.credentials == mock_creds
        assert mock_creds.refresh.called
        assert cred.method == "cloud"


def test_connect_cloud_failure():
    import google.auth.exceptions

    with patch("google.auth.compute_engine.Credentials") as mock_creds_class:
        mock_creds = Mock()
        mock_creds_class.return_value = mock_creds
        mock_creds.refresh.side_effect = google.auth.exceptions.RefreshError(
            "mock error"
        )

        with pytest.raises(ValueError, match="Invalid gcloud credentials"):
            GoogleCredentials(
                project="my-project", access="read_only", token="cloud", on_google=True
            )


def test_connect_cloud_not_on_google():
    with pytest.raises(ValueError):
        GoogleCredentials(
            project="my-project", access="read_only", token="cloud", on_google=False
        )


@pytest.mark.parametrize("token", ["", "incorrect.token", "x" * 100])
def test_credentials_from_raw_token(token, monkeypatch):
    # An invalid token yields a 401 "Invalid Credentials", which gcsfs treats as
    # retriable (to ride out transient token-expiry races). This token is
    # permanently invalid, so all 6 retries fire with exponential backoff (~33s).
    # The backoff is not what this test verifies, so no-op the retry sleep to keep
    # it fast while still asserting the eventual error.
    async def _no_backoff(*_args, **_kwargs):
        return None

    monkeypatch.setattr("gcsfs.retry.asyncio.sleep", _no_backoff)
    with patch.dict(os.environ, {"FETCH_RAW_TOKEN_EXPIRY": "false"}):
        fs = GCSFileSystem(project="myproject", token=token)
        if not fs.on_google:
            pytest.skip("Emulator does not validate tokens")
        with pytest.raises(HttpError, match="Invalid Credentials"):
            fs.ls("/")


@pytest.fixture
def mock_token_info_api_response():
    """Returns a mock response object that mimics a valid Google Token Info response"""
    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.status_code = 200
    resp.json.return_value = {"exp": str(MOCK_EXP_TIMESTAMP)}
    return resp


def test_raw_token_credentials_init_with_raw_token_fetches_expiry(
    mock_token_info_api_response,
):
    """
    Test that initializing GoogleCredentials with a raw string token
    triggers the API lookup and sets the expiry.
    """
    future_time = int(
        (
            datetime.datetime.now(datetime.timezone.utc)
            + datetime.timedelta(seconds=600)
        ).timestamp()
    )
    mock_token_info_api_response.json.return_value = {"exp": str(future_time)}

    with patch(
        "gcsfs.credentials.requests.Session.post",
        return_value=mock_token_info_api_response,
    ) as mock_post:
        creds = GoogleCredentials(
            project="my-project", token=MOCK_TOKEN_STR, access="read_only"
        )
        mock_post.assert_called_once_with(
            "https://oauth2.googleapis.com/tokeninfo",
            data={"access_token": MOCK_TOKEN_STR},
            timeout=10,
        )

        assert creds.credentials.token == MOCK_TOKEN_STR
        assert creds.credentials.expiry is not None
        assert creds.credentials.expiry == datetime.datetime.utcfromtimestamp(
            future_time
        )


def test_raw_token_credentials_init_env_var_disables_fetch(
    mock_token_info_api_response,
):
    """Test that the FETCH_RAW_TOKEN_EXPIRY environment variable stops the network call."""
    with patch.dict(os.environ, {"FETCH_RAW_TOKEN_EXPIRY": "false"}):
        with patch(
            "gcsfs.credentials.requests.Session.post",
            return_value=mock_token_info_api_response,
        ) as mock_post:
            creds = GoogleCredentials(
                project="my-project", token=MOCK_TOKEN_STR, access="read_only"
            )
            mock_post.assert_not_called()
            assert creds.credentials.token == MOCK_TOKEN_STR
            assert creds.credentials.expiry is None


def test_raw_token_credentials_init_raises_on_invalid_token(
    mock_token_info_api_response,
):
    """Test that if the API returns 400 (Bad Request), the class initialization fails."""
    mock_token_info_api_response.status_code = 400
    mock_token_info_api_response.json.return_value = {"error": "invalid_token"}

    with patch(
        "gcsfs.credentials.requests.Session.post",
        return_value=mock_token_info_api_response,
    ):
        with pytest.raises(ValueError, match="Provided token is either not valid"):
            GoogleCredentials(
                project="my-project", token="bad_token_string", access="read_only"
            )
    mock_token_info_api_response.__exit__.assert_called_once()


def test_raw_token_credentials_refresh_throws_error_after_expiry(
    mock_token_info_api_response,
):
    """Tests that raw token cred refresh throws error after expiry."""
    future_time = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(
        seconds=600
    )
    mock_token_info_api_response.json.return_value = {
        "exp": str(int(future_time.timestamp()))
    }

    with patch(
        "gcsfs.credentials.requests.Session.post",
        return_value=mock_token_info_api_response,
    ) as _:
        creds = GoogleCredentials(
            project="my-project", token="my_token", access="read_only"
        )
    mock_token_info_api_response.__exit__.assert_called_once()

    # Refresh before expiry
    with patch("gcsfs.credentials.requests.Session") as mock_session:
        creds.maybe_refresh()
        mock_session.assert_not_called()

    creds.credentials.expiry = datetime.datetime.utcnow() - datetime.timedelta(
        minutes=10
    )

    # Refresh after expiry
    with pytest.raises(
        NonRetryableError, match="Got error while refreshing credentials"
    ):
        creds.maybe_refresh()


def test_raw_token_credentials_init_raises_on_short_lived_token(
    mock_token_info_api_response,
):
    """
    Test that if the token expires too soon (less than the safety buffer),
    we raise a ValueError immediately to warn the user.
    """
    future_time = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(
        minutes=2
    )
    mock_token_info_api_response.json.return_value = {
        "exp": str(int(future_time.timestamp()))
    }

    with patch(
        "gcsfs.credentials.requests.Session.post",
        return_value=mock_token_info_api_response,
    ):
        with pytest.raises(ValueError, match="less than the safety buffer"):
            GoogleCredentials(
                project="my-project", token="short_lived_token", access="read_only"
            )
    mock_token_info_api_response.__exit__.assert_called_once()


def test_raw_token_credentials_http_error_masks_token_and_url():
    """Test that HTTPError raises OSError without leaking raw token or URL."""
    mock_response = MagicMock()
    mock_response.__enter__.return_value = mock_response
    mock_response.status_code = 500
    sensitive_token = "secret-token-xyz-123"
    mock_response.url = (
        f"https://oauth2.googleapis.com/tokeninfo?secret={sensitive_token}"
    )
    error = requests.exceptions.HTTPError(
        f"500 Server Error for url: {mock_response.url}", response=mock_response
    )
    mock_response.raise_for_status.side_effect = error

    with patch("gcsfs.credentials.requests.Session.post", return_value=mock_response):
        with pytest.raises(OSError) as exc_info:
            GoogleCredentials(
                project="my-project", token=sensitive_token, access="read_only"
            )
        error_msg = str(exc_info.value)
        assert "500" in error_msg
        assert sensitive_token not in error_msg
        assert "oauth2.googleapis.com" not in error_msg
        assert exc_info.value.__cause__ is None
        assert exc_info.value.__suppress_context__ is True
    mock_response.__exit__.assert_called_once()


def test_raw_token_credentials_network_error_masks_token():
    """Test that network exceptions raise OSError without leaking raw token."""
    sensitive_token = "secret-token-abc-999"
    with patch(
        "gcsfs.credentials.requests.Session.post",
        side_effect=requests.exceptions.ConnectionError(
            f"Connection failed while sending access_token={sensitive_token}"
        ),
    ):
        with pytest.raises(OSError) as exc_info:
            GoogleCredentials(
                project="my-project", token=sensitive_token, access="read_only"
            )
        error_msg = str(exc_info.value)
        assert "Network error" in error_msg
        assert sensitive_token not in error_msg
        assert exc_info.value.__cause__ is None
        assert exc_info.value.__suppress_context__ is True


@pytest.mark.parametrize(
    "json_side_effect, json_return_value",
    [
        (
            ValueError("Expecting value: line 1 column 1 (char 0)"),
            None,
        ),
        (
            None,
            {"error": "unrecognized_response"},
        ),
        (
            None,
            {"exp": "not-a-number"},
        ),
    ],
    ids=["malformed-json", "missing-exp", "non-numeric-exp"],
)
def test_raw_token_credentials_invalid_response_format_masks_token(
    json_side_effect, json_return_value
):
    """Test that invalid tokeninfo payloads raise clean ValueError with suppressed context."""
    mock_response = MagicMock()
    mock_response.__enter__.return_value = mock_response
    mock_response.status_code = 200
    sensitive_token = "secret-token-format-error"
    if json_side_effect is not None:
        mock_response.json.side_effect = json_side_effect
    else:
        mock_response.json.return_value = json_return_value

    with patch("gcsfs.credentials.requests.Session.post", return_value=mock_response):
        with pytest.raises(ValueError) as exc_info:
            GoogleCredentials(
                project="my-project", token=sensitive_token, access="read_only"
            )
        error_msg = str(exc_info.value)
        assert error_msg == "Invalid tokeninfo response format."
        assert sensitive_token not in error_msg
        assert exc_info.value.__cause__ is None
        assert exc_info.value.__suppress_context__ is True
    mock_response.__exit__.assert_called_once()


@requires_real_gcs
def test_raw_token_live_tokeninfo_and_bucket_access(gcs):
    """Verify raw token expiry validation against live tokeninfo endpoint and GCS bucket."""
    gcs.credentials.maybe_refresh()
    raw_token = gcs.credentials.credentials.token
    assert raw_token is not None

    fs_valid = GCSFileSystem(
        project=gcs.project,
        token=raw_token,
        skip_instance_cache=True,
    )
    try:
        assert fs_valid.credentials.credentials.expiry is not None
        assert fs_valid.exists(TEST_BUCKET)
    finally:
        _close_gcs(fs_valid)

    bad_token = "invalid-raw-token-value-12345"
    with pytest.raises(
        ValueError, match="Provided token is either not valid, or expired."
    ) as exc_info:
        GCSFileSystem(
            project=gcs.project,
            token=bad_token,
            skip_instance_cache=True,
        )
    assert bad_token not in str(exc_info.value)


@pytest.mark.parametrize(
    "cache_key", [("other-project", "read_only"), ("my-project", "read_write")]
)
def test_cache_credentials_require_matching_project_and_access(monkeypatch, cache_key):
    from google.oauth2.credentials import Credentials

    cached = Credentials("cached-fixture-token")
    monkeypatch.setattr(GoogleCredentials, "tokens", {cache_key: cached})
    with pytest.raises(
        ValueError, match="^No cached tokens for this project and access level$"
    ):
        GoogleCredentials(
            project="my-project", access="read_only", token="cache", on_google=False
        )


@pytest.mark.parametrize(
    "cache_key", [("other-project", "read_only"), ("my-project", "read_write")]
)
def test_unmatched_cache_continues_to_anonymous(monkeypatch, tmp_path, cache_key):
    from google.oauth2.credentials import Credentials

    cached = Credentials("cached-fixture-token")
    monkeypatch.setattr(GoogleCredentials, "tokens", {cache_key: cached})
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "missing.json"))
    credentials = GoogleCredentials(
        project="my-project", access="read_only", token=None, on_google=False
    )
    assert credentials.method == "anon"
    assert credentials.credentials is None
    assert GoogleCredentials.tokens == {cache_key: cached}


def test_cache_credentials_preserve_matching_entry(monkeypatch):
    from google.oauth2.credentials import Credentials

    cached = Credentials("cached-fixture-token")
    monkeypatch.setattr(
        GoogleCredentials, "tokens", {("my-project", "read_only"): cached}
    )
    credentials = GoogleCredentials(
        project="my-project", access="read_only", token="cache", on_google=False
    )
    headers = {}
    credentials.apply(headers)
    assert credentials.method == "cache"
    assert credentials.credentials is cached
    assert headers["authorization"] == "Bearer cached-fixture-token"


@pytest.mark.parametrize(
    "cache_key", [("other-project", "read_only"), ("my-project", "read_write")]
)
def test_unmatched_cache_filesystem_reads_anonymously(
    monkeypatch, tmp_path, gcs, cache_key
):
    from google.oauth2.credentials import Credentials

    if gcs.on_google:
        pytest.skip("Anonymous fallback read uses the local emulator")
    path = TEST_BUCKET + "/cache_fallback"
    gcs.pipe(path, b"public emulator content")
    monkeypatch.setattr(
        GoogleCredentials, "tokens", {cache_key: Credentials("cached-fixture-token")}
    )
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "missing.json"))
    fs = GCSFileSystem(
        project="my-project",
        access="read_only",
        token=None,
        endpoint_url=gcs._endpoint,
        skip_instance_cache=True,
    )
    assert fs.credentials.method == "anon"
    assert fs.cat_file(path) == b"public emulator content"


def test_connect_auto_cache_miss_falls_through_to_cloud(monkeypatch):
    monkeypatch.delenv("NO_GCE_CHECK", raising=False)
    monkeypatch.setattr(
        GoogleCredentials, "tokens", {("other-project", "read_only"): Mock()}
    )
    cloud_cred = Mock()

    def _fake_cloud(self):
        self.credentials = cloud_cred

    with (
        patch.object(
            GoogleCredentials,
            "_connect_google_default",
            side_effect=ValueError("no default"),
        ),
        patch.object(
            GoogleCredentials,
            "_connect_cloud",
            autospec=True,
            side_effect=_fake_cloud,
        ) as mock_cloud,
    ):
        creds = GoogleCredentials(project="p1", access="read_only", token=None)

    mock_cloud.assert_called_once()
    assert creds.method == "cloud"
    assert creds.credentials is cloud_cred


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_save_tokens_restricts_file_mode(monkeypatch, tmp_path):
    """The token cache holds live refresh tokens, so it must be 0600 (#1264)."""
    path = tmp_path / "gcs_tokens"
    monkeypatch.setattr("gcsfs.credentials.tfile", str(path))
    monkeypatch.setattr(
        GoogleCredentials, "tokens", {("p", "full_control"): "cached-creds"}
    )
    GoogleCredentials._save_tokens()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_save_tokens_tightens_existing_loose_file(monkeypatch, tmp_path):
    """A cache file left 0644 by an older gcsfs is tightened on the next save."""
    path = tmp_path / "gcs_tokens"
    path.write_text("old")
    os.chmod(path, 0o644)
    monkeypatch.setattr("gcsfs.credentials.tfile", str(path))
    monkeypatch.setattr(
        GoogleCredentials, "tokens", {("p", "full_control"): "cached-creds"}
    )
    GoogleCredentials._save_tokens()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
