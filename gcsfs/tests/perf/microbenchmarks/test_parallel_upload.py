import json
import pathlib
import unittest.mock as mock
from types import SimpleNamespace

import fsspec.config
import pytest

from gcsfs.tests.perf.microbenchmarks import conftest as bench_conftest
from gcsfs.tests.settings import TEST_BUCKET

REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
SCHEMA_PATH = REPO_ROOT / "cloudbuild" / "benchmarks" / "benchmarks_schema.json"


def _upload_params(bucket_type="regional", parallel_upload=None):
    return SimpleNamespace(
        name="case",
        bucket_name=TEST_BUCKET,
        bucket_type=bucket_type,
        threads=1,
        processes=1,
        files=1,
        file_size_bytes=0,
        rounds=1,
        parallel_upload=parallel_upload,
    )


def _recording_factory(default_parallel_upload=False):
    """A filesystem factory that records the kwargs of each filesystem.

    Like the real filesystem, each one reports ``parallel_upload`` as the value
    it was created with, else the default.
    """
    created = []

    def factory(**kwargs):
        created.append(kwargs)
        return mock.MagicMock(
            parallel_upload=kwargs.get("parallel_upload", default_parallel_upload),
            finalize_on_close=kwargs.get("finalize_on_close"),
            parallel_upload_threshold=0,
        )

    return factory, created


def _start_fixture(group, factory, params):
    if group == "pipe":
        gen = bench_conftest._benchmark_io_fixture_helper(
            factory, params, "benchmark-pipe"
        )
    else:
        gen = bench_conftest._benchmark_put_fixture_helper(
            factory, params, "benchmark-put"
        )
    next(gen)
    gen.close()


@pytest.mark.parametrize(
    "params, expected",
    [
        (SimpleNamespace(bucket_type="zonal"), {}),
        (_upload_params("regional", None), {}),
        (_upload_params("zonal", None), {}),
        (_upload_params("regional", False), {"parallel_upload": False}),
        (_upload_params("regional", True), {"parallel_upload": True}),
        (_upload_params("standard_rcu_z", True), {"parallel_upload": True}),
        (_upload_params("zonal", False), {"parallel_upload": False}),
        (
            _upload_params("zonal", True),
            {"parallel_upload": True, "finalize_on_close": True},
        ),
    ],
)
def test_parallel_upload_kwargs(params, expected):
    """A case that sets the option passes it on. The on case finalizes on Zonal."""
    assert bench_conftest.parallel_upload_kwargs(params) == expected


@pytest.mark.parametrize("group", ["pipe", "put"])
@pytest.mark.parametrize(
    "bucket_type, parallel_upload, expected_kwargs",
    [
        ("regional", None, {}),
        ("regional", False, {"parallel_upload": False}),
        ("regional", True, {"parallel_upload": True}),
        ("zonal", False, {"parallel_upload": False}),
        ("zonal", True, {"parallel_upload": True, "finalize_on_close": True}),
        ("standard_rcu_z", True, {"rcu_rapid_write": True, "parallel_upload": True}),
    ],
)
def test_upload_fixtures_create_the_filesystem_for_the_case(
    group, bucket_type, parallel_upload, expected_kwargs
):
    factory, created = _recording_factory()

    _start_fixture(group, factory, _upload_params(bucket_type, parallel_upload))

    assert created == [expected_kwargs]


@pytest.mark.parametrize("group", ["pipe", "put"])
@pytest.mark.parametrize(
    "bucket_type, parallel_upload, default_parallel_upload, expected_used",
    [
        ("regional", None, False, False),
        # A case that does not set the option follows the gcsfs default.
        ("regional", None, True, True),
        ("regional", True, False, True),
        # A case that turns the option off stays off when the default is on.
        ("regional", False, True, False),
        # On Zonal, parallel upload requires finalize_on_close=True.
        ("zonal", True, False, True),
        ("zonal", None, True, False),
    ],
)
def test_upload_fixtures_record_the_value_the_filesystem_used(
    group, bucket_type, parallel_upload, default_parallel_upload, expected_used
):
    factory, _ = _recording_factory(default_parallel_upload)
    params = _upload_params(bucket_type, parallel_upload)

    _start_fixture(group, factory, params)

    assert params.parallel_upload_used is expected_used


def test_other_groups_do_not_record_parallel_upload():
    """A group that never uploads has no value to report."""
    factory, created = _recording_factory(default_parallel_upload=True)
    params = _upload_params()
    del params.parallel_upload

    _start_fixture("pipe", factory, params)

    assert created == [{}]
    assert not hasattr(params, "parallel_upload_used")


@pytest.mark.parametrize("used", [True, False])
def test_publish_benchmark_extra_info_reports_parallel_upload(used):
    benchmark = mock.Mock(extra_info={})
    params = _upload_params()
    params.parallel_upload_used = used

    bench_conftest.publish_benchmark_extra_info(benchmark, params, "pipe")

    assert benchmark.extra_info["parallel_upload"] is used


def test_publish_benchmark_extra_info_reports_na_without_a_recorded_value():
    benchmark = mock.Mock(extra_info={})

    bench_conftest.publish_benchmark_extra_info(benchmark, _upload_params(), "read")

    assert benchmark.extra_info["parallel_upload"] == "N/A"


def test_bigquery_schema_declares_every_published_column():
    """BigQuery matches result columns by name and rejects an undeclared one."""
    benchmark = mock.Mock(extra_info={})
    bench_conftest.publish_benchmark_extra_info(benchmark, _upload_params(), "pipe")
    bench_conftest.publish_resource_metrics(
        benchmark, mock.Mock(max_cpu=1.0, max_mem=1.0, throughput_s=1.0, vcpus=2)
    )

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    declared = {field["name"] for field in schema["schema"]["fields"]}

    assert set(benchmark.extra_info) <= declared


@pytest.mark.parametrize(
    "bucket_type, parallel_upload, conf, expected_option, expected_used",
    [
        ("regional", True, {}, True, True),
        ("zonal", True, {}, True, True),
        ("standard_rcu_z", True, {}, True, True),
        # An off case stays off on a filesystem that is on by configuration.
        ("regional", False, {"parallel_upload": True}, False, False),
        ("zonal", False, {"parallel_upload": True}, False, False),
        # A case that does not set the option follows the configuration, but
        # unfinalized Zonal writes do not route to parallel upload.
        ("regional", None, {"parallel_upload": True}, True, True),
        ("zonal", None, {"parallel_upload": True}, True, False),
        # Writes below the threshold and unfinalized RCU writes stay sequential.
        ("regional", True, {"parallel_upload_threshold": 1}, True, False),
        ("standard_rcu_z", True, {"finalize_on_close": False}, True, False),
    ],
)
def test_put_fixture_sets_the_option_on_a_real_filesystem(
    extended_gcs_factory,
    bucket_type,
    parallel_upload,
    conf,
    expected_option,
    expected_used,
):
    """The real filesystem takes a case's kwargs and reports whether parallel upload runs."""
    params = _upload_params(bucket_type, parallel_upload)
    # The 0-byte source reaches a 0 threshold unless a case sets its own.
    gcs_conf = {"parallel_upload": False, "parallel_upload_threshold": 0, **conf}

    with mock.patch.dict(fsspec.config.conf, {"gcs": gcs_conf}):
        gen = bench_conftest._benchmark_put_fixture_helper(
            extended_gcs_factory, params, "benchmark-put"
        )
        gcs, _, _, _ = next(gen)
        gen.close()

    assert gcs.parallel_upload is expected_option
    assert params.parallel_upload_used is expected_used
