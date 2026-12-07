import glob
import json
import os
import re
import subprocess
import sys
import time
import types
from unittest import mock

import pytest

from gcsfs.tests.perf.subsystembenchmarks import run

_REQUIRED = [
    "--bucket-prefix=p",
    "--project=pr",
    "--location=us-central1",
]


def test_parse_args_accepts_a_discovered_group():
    args = run.parse_args(["--group=dataloading/huggingface_datasets"] + _REQUIRED)
    assert args.group == "dataloading/huggingface_datasets"


def test_setup_environment_sets_storage_emulator_host(monkeypatch):
    monkeypatch.delenv("STORAGE_EMULATOR_HOST", raising=False)
    args = run.parse_args(["--group=dataloading/huggingface_datasets"] + _REQUIRED)
    run._setup_environment(args)
    assert os.environ.get("STORAGE_EMULATOR_HOST") == "https://storage.googleapis.com"


def test_setup_environment_exports_sweep_axes(monkeypatch):
    monkeypatch.delenv("GCSFS_SUBSYSTEM_SWEEP_AXES", raising=False)
    args = run.parse_args(
        [
            "--group=dataloading/huggingface_datasets",
            "--sweep-axes=workers prefetch",
        ]
        + _REQUIRED
    )
    run._setup_environment(args)
    assert os.environ["GCSFS_SUBSYSTEM_SWEEP_AXES"] == "workers prefetch"


def test_setup_environment_clears_stale_model_id_when_flag_empty(monkeypatch):
    monkeypatch.setenv("GCSFS_SUBSYSTEM_MODEL_ID", "gs://stale/model")
    explicit = run.parse_args(
        ["--group=dataloading/huggingface_datasets", "--model-id=gs://custom/model"]
        + _REQUIRED
    )
    run._setup_environment(explicit)
    assert os.environ["GCSFS_SUBSYSTEM_MODEL_ID"] == "gs://custom/model"

    empty = run.parse_args(
        ["--group=dataloading/huggingface_datasets", "--model-id="] + _REQUIRED
    )
    run._setup_environment(empty)
    assert "GCSFS_SUBSYSTEM_MODEL_ID" not in os.environ


def test_setup_environment_preserves_inherited_nodes(monkeypatch):
    from gcsfs.tests.perf.subsystembenchmarks._common import placement

    monkeypatch.setenv(placement.NODES_ENV, "2")
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "8")
    args = run.parse_args(["--group=dataloading/huggingface_datasets"] + _REQUIRED)

    run._setup_environment(args)

    assert os.environ[placement.NODES_ENV] == "2"
    assert os.environ[placement.DEVICES_PER_NODE_ENV] == "8"

    override = run.parse_args(
        [
            "--group=dataloading/huggingface_datasets",
            "--nodes=4",
            "--devices-per-node=4",
        ]
        + _REQUIRED
    )
    run._setup_environment(override)
    assert os.environ[placement.NODES_ENV] == "4"
    assert os.environ[placement.DEVICES_PER_NODE_ENV] == "4"


def test_run_logs_inherited_nodes_when_no_tests_collected(
    monkeypatch, tmp_path, caplog
):
    from gcsfs.tests.perf.subsystembenchmarks._common import placement

    monkeypatch.setenv(placement.NODES_ENV, "3")
    monkeypatch.setattr(run.cli, "run_suite", lambda *a, **kw: (5, None))
    with caplog.at_level("ERROR"):
        with pytest.raises(SystemExit) as exc:
            run.main(
                [
                    "--group=dataloading/huggingface_datasets",
                    f"--results-dir={tmp_path}",
                ]
                + _REQUIRED
            )
    assert exc.value.code == 2
    assert "no cases need 3 node(s)" in caplog.text


def test_run_without_nodes_keeps_main_exit_code_when_nothing_collected(
    monkeypatch, tmp_path
):
    from gcsfs.tests.perf.subsystembenchmarks._common import placement

    monkeypatch.delenv(placement.NODES_ENV, raising=False)
    monkeypatch.setattr(run.cli, "run_suite", lambda *a, **kw: (5, None))
    with pytest.raises(SystemExit) as exc:
        run.main(
            ["--group=dataloading/huggingface_datasets", f"--results-dir={tmp_path}"]
            + _REQUIRED
        )
    assert exc.value.code == 5


@pytest.mark.parametrize("nodes_env, kept", [(None, 2), ("1", 1)])
def test_conftest_drops_empty_parameter_sets_only_with_nodes(
    monkeypatch, nodes_env, kept
):
    from gcsfs.tests.perf.subsystembenchmarks import conftest as ssb_conftest
    from gcsfs.tests.perf.subsystembenchmarks._common import placement

    if nodes_env is None:
        monkeypatch.delenv(placement.NODES_ENV, raising=False)
    else:
        monkeypatch.setenv(placement.NODES_ENV, nodes_env)
    monkeypatch.delenv(placement.CASES_ENV, raising=False)

    def item(reason):
        mark = types.SimpleNamespace(kwargs={"reason": reason})
        return types.SimpleNamespace(
            get_closest_marker=lambda name: mark if reason else None
        )

    items = [item("got empty parameter set ['params']"), item("")]
    config = types.SimpleNamespace(getoption=lambda *a, **kw: True)
    ssb_conftest.pytest_collection_modifyitems(config, items)
    assert len(items) == kept


def test_parse_args_rejects_negative_amplification_wait(capsys):
    with pytest.raises(SystemExit):
        run.parse_args(
            [
                "--group=dataloading/huggingface_datasets",
                "--amplification-wait=-1",
            ]
            + _REQUIRED
        )
    assert "--amplification-wait must be >= 0" in capsys.readouterr().err


def test_required_amplification_rejects_a_scrape_that_enriched_nothing():
    from gcsfs.tests.perf.subsystembenchmarks.dataloading.amplification import (
        EnrichmentResult,
    )

    result = EnrichmentResult(
        eligible=2, enriched=0, missing_buckets=("bucket-a", "bucket-b")
    )
    with pytest.raises(RuntimeError, match="bucket-a, bucket-b"):
        run.require_any_amplification(result)


@pytest.mark.parametrize(
    "eligible,enriched,missing",
    [(2, 1, ("bucket-b",)), (2, 2, ()), (0, 0, ())],
    ids=["one-dropped", "all-enriched", "nothing-eligible"],
)
def test_required_amplification_allows_partial_or_no_eligible_rows(
    eligible, enriched, missing
):
    from gcsfs.tests.perf.subsystembenchmarks.dataloading.amplification import (
        EnrichmentResult,
    )

    run.require_any_amplification(EnrichmentResult(eligible, enriched, missing))


def test_required_amplification_rejects_scrape_errors_even_with_enriched_rows():
    from gcsfs.tests.perf.subsystembenchmarks.dataloading.amplification import (
        EnrichmentResult,
    )

    result = EnrichmentResult(
        eligible=3,
        enriched=2,
        missing_buckets=("bucket-err",),
        failed_buckets=("bucket-err",),
    )
    with pytest.raises(RuntimeError, match="errored for buckets: bucket-err"):
        run.require_any_amplification(result)


def test_amplification_wait_default_matches_the_scrape_module():
    from gcsfs.tests.perf.subsystembenchmarks.dataloading import amplification

    args = run.parse_args(["--group=dataloading/huggingface_datasets"] + _REQUIRED)
    assert args.amplification_wait == amplification.DEFAULT_SCRAPE_WAIT_SECONDS


def test_amplification_retry_waits_once_for_missing_buckets(monkeypatch):
    from gcsfs.tests.perf.subsystembenchmarks.dataloading import amplification

    results = iter(
        [
            amplification.EnrichmentResult(1, 0, ("bucket-a",)),
            amplification.EnrichmentResult(1, 1, ()),
        ]
    )
    monkeypatch.setattr(amplification, "enrich_csv", lambda *a, **k: next(results))
    sleeps = []

    result = run.enrich_amplification_with_retry(
        "results.csv", "project", object(), retry_wait=30, sleep=sleeps.append
    )

    assert result.missing_buckets == ()
    assert sleeps == [30]


def test_scrape_amplification_skips_write_only_csv(tmp_path, monkeypatch):
    json_path = tmp_path / "results.json"
    with open(json_path, "w") as f:
        json.dump(
            {
                "benchmarks": [
                    {
                        "name": "checkpoint_write-x",
                        "group": "checkpoint_write",
                        "stats": {
                            "min": 1.0,
                            "max": 1.0,
                            "mean": 1.0,
                            "median": 1.0,
                            "stddev": 0.0,
                            "data": [1.0],
                        },
                        "extra_info": {
                            "gcs_bucket_name": "bucket-a",
                            "measurement_window_start_unix_seconds": 1000,
                            "measurement_window_end_unix_seconds": 1060,
                            "checkpoint_physical_size_bytes": 500,
                            "workload_scenario": "checkpoint_write",
                            "checkpoint_write_throughput_mean_bytes_per_second": 250.0,
                        },
                    }
                ]
            },
            f,
        )
    csv_path = run.report.generate_csv(str(json_path), str(tmp_path))
    args = run.parse_args(
        [
            "--group=checkpointing/pytorch_save",
            "--amplification-wait=600",
            "--require-amplification",
        ]
        + _REQUIRED
    )
    monkeypatch.setattr(
        time,
        "sleep",
        lambda s: pytest.fail(f"unexpected sleep({s})"),
    )

    assert run._scrape_amplification(csv_path, args) is None


def test_build_pytest_args_includes_run_benchmarks():
    from gcsfs.tests.perf.subsystembenchmarks._common.cli import build_pytest_args

    args = build_pytest_args("/path/to/suite", "/path/to/results.json")
    assert "--run-benchmarks" in args


def test_build_pytest_args_overrides_case_timeout():
    from gcsfs.tests.perf.subsystembenchmarks._common.cli import (
        CASE_TIMEOUT_SECONDS,
        build_pytest_args,
    )

    args = build_pytest_args("/path/to/suite", "/path/to/results.json")
    assert CASE_TIMEOUT_SECONDS == 7200
    assert f"--timeout={CASE_TIMEOUT_SECONDS}" in args


def test_webdataset_group_is_discoverable():
    """Verifies dataloading/webdataset is discovered from its requirements.txt."""
    assert "dataloading/webdataset" in run.discover_groups()


def test_ray_data_group_is_discoverable():
    """Verifies dataloading/ray_data is discovered from its requirements.txt."""
    assert "dataloading/ray_data" in run.discover_groups()


def test_ray_checkpointing_group_is_discoverable():
    """Verifies checkpointing/ray_pytorch is discovered from its requirements.txt."""
    assert "checkpointing/ray_pytorch" in run.discover_groups()


def test_pytorch_checkpointing_groups_are_discoverable():
    """Verifies pytorch_{save,load,reshard} are discovered and pytorch is not."""
    groups = run.discover_groups()
    assert "checkpointing/pytorch_save" in groups
    assert "checkpointing/pytorch_load" in groups
    assert "checkpointing/pytorch_reshard" in groups
    assert "checkpointing/pytorch" not in groups


@pytest.mark.parametrize("bucket_type", ["rapid_cache_cold", "rapid_cache_warm"])
def test_parse_args_requires_zone_for_rapid_cache_bucket_types(capsys, bucket_type):
    with pytest.raises(SystemExit):
        run.parse_args(
            [
                "--group=dataloading/webdataset",
                f"--bucket-type={bucket_type}",
            ]
            + _REQUIRED
        )
    assert "--zone is required" in capsys.readouterr().err


@pytest.mark.parametrize("bucket_type", ["rapid_cache_cold", "rapid_cache_warm"])
def test_parse_args_accepts_rapid_cache_with_zone(monkeypatch, bucket_type):
    for key in ("GCSFS_SUBSYSTEM_BUCKET_TYPE", "GCSFS_SUBSYSTEM_ZONE"):
        monkeypatch.delenv(key, raising=False)
    args = run.parse_args(
        [
            "--group=dataloading/webdataset",
            f"--bucket-type={bucket_type}",
            "--zone=us-central1-a",
        ]
        + _REQUIRED
    )
    run._setup_environment(args)
    assert os.environ["GCSFS_SUBSYSTEM_BUCKET_TYPE"] == bucket_type
    assert os.environ["GCSFS_SUBSYSTEM_ZONE"] == "us-central1-a"


_RCU_BUCKET_TYPES = [
    "standard_rcu_z",
    "standard_rcu_warm",
    "standard_rcu_cold",
    "hns_rcu_z",
    "hns_rcu_warm",
    "hns_rcu_cold",
]


@pytest.mark.parametrize("bucket_type", _RCU_BUCKET_TYPES)
def test_parse_args_requires_zone_for_rcu_bucket_types(capsys, bucket_type):
    argv = ["--group=dataloading/webdataset", f"--bucket-type={bucket_type}"]
    with pytest.raises(SystemExit):
        run.parse_args(argv + _REQUIRED)
    assert "--zone is required" in capsys.readouterr().err
    args = run.parse_args(argv + _REQUIRED + ["--zone=us-central1-c"])
    assert args.zone == "us-central1-c"


@pytest.mark.parametrize(
    "bucket_type, rcu_rapid_write",
    [
        ("standard_rcu_z", "true"),
        ("hns_rcu_z", "true"),
        ("standard_rcu_warm", None),
        ("hns_rcu_cold", None),
        ("zonal", None),
        ("regional", None),
    ],
)
def test_setup_environment_turns_on_rcu_rapid_write_for_rcu_z(
    bucket_type, rcu_rapid_write
):
    """*_rcu_z stages and saves RAPID objects, which gcsfs writes to RCU buckets
    only with rcu_rapid_write, so every process of the run gets the env var."""
    args = run.parse_args(
        [
            "--group=dataloading/webdataset",
            f"--bucket-type={bucket_type}",
            "--zone=us-central1-a",
        ]
        + _REQUIRED
    )
    with mock.patch.dict(os.environ):
        os.environ.pop("FSSPEC_GCS_RCU_RAPID_WRITE", None)
        run._setup_environment(args)
        assert os.environ.get("FSSPEC_GCS_RCU_RAPID_WRITE") == rcu_rapid_write

        os.environ["FSSPEC_GCS_RCU_RAPID_WRITE"] = "true"
        run._setup_environment(args)
        assert os.environ.get("FSSPEC_GCS_RCU_RAPID_WRITE") == rcu_rapid_write


@pytest.mark.parametrize(
    "bucket_type, expected",
    [
        ("standard_rcu_z", True),
        ("standard_rcu_cold", False),
    ],
)
def test_setup_environment_propagates_rcu_rapid_write_to_spawned_child_process(
    bucket_type, expected
):
    """Spawned child processes initialize GCSFileSystem().rcu_rapid_write from _setup_environment."""
    args = run.parse_args(
        [
            "--group=dataloading/webdataset",
            f"--bucket-type={bucket_type}",
            "--zone=us-central1-a",
        ]
        + _REQUIRED
    )
    with mock.patch.dict(os.environ):
        os.environ["FSSPEC_GCS_RCU_RAPID_WRITE"] = "true"
        run._setup_environment(args)
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import gcsfs; "
                    "fs = gcsfs.GCSFileSystem(token='anon', skip_instance_cache=True); "
                    "print(fs.rcu_rapid_write)"
                ),
            ],
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            check=True,
        )

    assert proc.stdout.strip() == str(expected)


@pytest.mark.parametrize(
    "group", ["checkpointing/ray_pytorch", "dataloading/huggingface_datasets"]
)
def test_parse_args_parallel_upload_true_needs_a_group_with_parallel_upload_saves(
    capsys, group
):
    with pytest.raises(SystemExit):
        run.parse_args([f"--group={group}", "--parallel-upload=true"] + _REQUIRED)
    err = capsys.readouterr().err
    assert "--parallel-upload=true" in err
    assert "checkpointing/pytorch_lightning" in err


def test_parse_args_accepts_parallel_upload_true_for_lightning_saves():
    args = run.parse_args(
        ["--group=checkpointing/pytorch_lightning", "--parallel-upload=true"]
        + _REQUIRED
    )
    assert args.parallel_upload == "true"


@pytest.mark.parametrize(
    "group",
    [
        "checkpointing/pytorch_lightning",
        "checkpointing/ray_pytorch",
        "dataloading/huggingface_datasets",
    ],
)
def test_parse_args_parallel_upload_false_is_accepted_for_any_group(group):
    args = run.parse_args([f"--group={group}", "--parallel-upload=false"] + _REQUIRED)
    assert args.parallel_upload == "false"


@pytest.mark.parametrize("bucket_type", ["standard_rcu_z", "hns_rcu_z"])
def test_parse_args_accepts_parallel_upload_true_on_rcu_z(bucket_type):
    args = run.parse_args(
        [
            "--group=checkpointing/pytorch_lightning",
            f"--bucket-type={bucket_type}",
            "--zone=us-central1-a",
            "--parallel-upload=true",
        ]
        + _REQUIRED
    )
    assert args.parallel_upload == "true"


@pytest.mark.parametrize(
    "bucket_type",
    ["standard_rcu_warm", "standard_rcu_cold", "hns_rcu_warm", "hns_rcu_cold"],
)
def test_parse_args_parallel_upload_true_rejects_rcu_warm_and_cold(capsys, bucket_type):
    """*_rcu_warm/cold runs have no saves."""
    with pytest.raises(SystemExit):
        run.parse_args(
            [
                "--group=checkpointing/pytorch_lightning",
                f"--bucket-type={bucket_type}",
                "--zone=us-central1-a",
                "--parallel-upload=true",
            ]
            + _REQUIRED
        )
    err = capsys.readouterr().err
    assert "--parallel-upload=true" in err
    assert f"--bucket-type={bucket_type}" in err


def test_parse_args_rejects_unknown_parallel_upload_value(capsys):
    with pytest.raises(SystemExit):
        run.parse_args(
            ["--group=checkpointing/pytorch_lightning", "--parallel-upload=yes"]
            + _REQUIRED
        )
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flag, bucket_type, parallel_upload, finalize_on_close",
    [
        ("true", "regional", "true", None),
        ("true", "zonal", "true", "true"),
        ("false", "zonal", "false", None),
        (None, "zonal", None, None),
    ],
)
def test_setup_environment_exports_parallel_upload(
    flag, bucket_type, parallel_upload, finalize_on_close
):
    """A value left in the caller's shell never reaches a run without the flag,
    and a Zonal run with parallel upload finalizes its writes."""
    argv = [
        "--group=checkpointing/pytorch_lightning",
        f"--bucket-type={bucket_type}",
        "--zone=us-central1-a",
    ] + _REQUIRED
    if flag is not None:
        argv.append(f"--parallel-upload={flag}")
    args = run.parse_args(argv)
    with mock.patch.dict(os.environ):
        os.environ["GCSFS_SUBSYSTEM_PARALLEL_UPLOAD"] = "stale"
        os.environ["FSSPEC_GCS_PARALLEL_UPLOAD"] = "stale"
        os.environ.pop("FSSPEC_GCS_FINALIZE_ON_CLOSE", None)
        run._setup_environment(args)
        assert os.environ.get("GCSFS_SUBSYSTEM_PARALLEL_UPLOAD") == parallel_upload
        assert os.environ.get("FSSPEC_GCS_PARALLEL_UPLOAD") == parallel_upload
        assert os.environ.get("FSSPEC_GCS_FINALIZE_ON_CLOSE") == finalize_on_close


def test_setup_environment_exports_parallel_upload_for_list_cases():
    """The case list depends on the switch, so --list-cases exports it too."""
    args = run.parse_args(
        [
            "--group=checkpointing/pytorch_lightning",
            "--list-cases",
            "--parallel-upload=true",
        ]
    )
    with mock.patch.dict(os.environ):
        os.environ.pop("GCSFS_SUBSYSTEM_PARALLEL_UPLOAD", None)
        os.environ.pop("FSSPEC_GCS_PARALLEL_UPLOAD", None)
        run._setup_environment(args)
        assert os.environ.get("GCSFS_SUBSYSTEM_PARALLEL_UPLOAD") == "true"
        assert os.environ.get("FSSPEC_GCS_PARALLEL_UPLOAD") == "true"


def test_setup_environment_propagates_parallel_upload_to_spawned_child_process():
    """Lightning creates its own filesystem in every process, so the switch is
    passed through the env."""
    args = run.parse_args(
        [
            "--group=checkpointing/pytorch_lightning",
            "--bucket-type=zonal",
            "--zone=us-central1-a",
            "--parallel-upload=true",
        ]
        + _REQUIRED
    )
    with mock.patch.dict(os.environ):
        run._setup_environment(args)
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import gcsfs; "
                    "fs = gcsfs.GCSFileSystem(token='anon', skip_instance_cache=True); "
                    "print(fs.parallel_upload, fs.finalize_on_close in (True, 'true'))"
                ),
            ],
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            check=True,
        )

    assert proc.stdout.strip() == "True True"


def test_cloudbuild_disables_leaked_rapid_caches_before_deleting_buckets():
    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..")
    )
    cb_path = os.path.join(
        repo_root,
        "cloudbuild",
        "subsystembenchmarks",
        "subsystembenchmarks-cloudbuild.yaml",
    )
    with open(cb_path) as f:
        cb_yaml = f.read()

    assert cb_yaml.count("/anywhereCaches/") >= 2
    assert cb_yaml.index("TOKEN=$$(gcloud auth print-access-token") < cb_yaml.index(
        "gcloud storage buckets list"
    )
    assert 'gcloud storage rm --recursive "gs://$$CLEAN_NAME" < /dev/null' in cb_yaml
    assert (
        'gcloud storage buckets delete "gs://$$CLEAN_NAME" --quiet < /dev/null'
        in cb_yaml
    )
    # The steps run on the cloud-sdk image, which ships no system python3:
    # caches must be listed with gcloud, not parsed with `python3 -c`.
    assert cb_yaml.count("gcloud storage buckets anywhere-caches list") >= 2
    assert "python3 -c" not in cb_yaml
    assert (
        "^${_INFRA_PREFIX}-(ci|regional|zonal|hns|rapid_cache_cold|rapid_cache_warm"
        "|standard_rcu_z|standard_rcu_warm|standard_rcu_cold|hns_rcu_z|hns_rcu_warm"
        "|hns_rcu_cold)-[0-9a-f]{8}-" in cb_yaml
    )


_RUN_ENV_KEYS = (
    "GCSFS_SUBSYSTEM_BUCKET_PREFIX",
    "GCSFS_SUBSYSTEM_BUCKET_TYPE",
    "GCSFS_SUBSYSTEM_PROJECT",
    "GCSFS_SUBSYSTEM_LOCATION",
    "GCSFS_SUBSYSTEM_ZONE",
    "GCSFS_SUBSYSTEM_SWEEP_AXES",
    "GCSFS_SUBSYSTEM_MODEL_ID",
    "GCSFS_SUBSYSTEM_DEVICE",
    "GCSFS_SUBSYSTEM_GROUP",
    "GCSFS_SUBSYSTEM_PARALLEL_UPLOAD",
    "GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT",
    "STORAGE_EMULATOR_HOST",
)


def test_parse_args_device_sets_env(monkeypatch, capsys):
    for key in (*_RUN_ENV_KEYS, "FSSPEC_GCS_RCU_RAPID_WRITE"):
        monkeypatch.delenv(key, raising=False)

    default_args = run.parse_args(["--group=checkpointing/pytorch_load"] + _REQUIRED)
    assert default_args.device == "cpu"
    run._setup_environment(default_args)
    assert os.environ["GCSFS_SUBSYSTEM_DEVICE"] == "cpu"

    with pytest.raises(SystemExit):
        run.parse_args(
            ["--group=checkpointing/pytorch_load", "--device=auto"] + _REQUIRED
        )
    capsys.readouterr()

    for dev in ("cpu", "cuda", "tpu"):
        dev_args = run.parse_args(
            ["--group=checkpointing/pytorch_load", f"--device={dev}"] + _REQUIRED
        )
        assert dev_args.device == dev
        run._setup_environment(dev_args)
        assert os.environ["GCSFS_SUBSYSTEM_DEVICE"] == dev

    with pytest.raises(SystemExit):
        run.parse_args(
            ["--group=checkpointing/pytorch_load", "--device=xpu"] + _REQUIRED
        )
    assert "--device" in capsys.readouterr().err


def _run_main_capturing_results_dir(monkeypatch, extra_args):
    # delenv registers each key for restoration, so main()'s os.environ writes
    # do not leak into other tests.
    for key in _RUN_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    seen = {}

    def fake_run_suite(suite_dir, results_dir, filter_expr=None):
        seen["results_dir"] = results_dir
        return 0, None

    monkeypatch.setattr(run.cli, "run_suite", fake_run_suite)
    with pytest.raises(SystemExit):
        run.main(["--group=dataloading/huggingface_datasets"] + _REQUIRED + extra_args)
    return seen["results_dir"]


def test_main_uses_and_creates_results_dir(monkeypatch, tmp_path):
    target = tmp_path / "nested" / "case"
    results_dir = _run_main_capturing_results_dir(
        monkeypatch, [f"--results-dir={target}"]
    )
    assert results_dir == str(target)
    assert target.is_dir()


def test_main_defaults_to_timestamped_run_dir(monkeypatch):
    results_dir = _run_main_capturing_results_dir(monkeypatch, [])
    try:
        assert os.path.dirname(results_dir) == os.path.join(
            os.path.dirname(run.__file__), "__run__"
        )
    finally:
        os.rmdir(results_dir)


def test_ci_workflow_subsystembenchmark_requirements_exist():
    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..")
    )
    ci_path = os.path.join(repo_root, ".github", "workflows", "ci.yml")
    with open(ci_path) as f:
        ci_yaml = f.read()

    req_paths = re.findall(
        r"gcsfs/tests/perf/subsystembenchmarks/\S*requirements\S*\.txt", ci_yaml
    )
    assert req_paths
    missing = [
        rel_path
        for rel_path in req_paths
        if not any(
            os.path.isfile(match)
            for match in glob.glob(os.path.join(repo_root, rel_path))
        )
    ]
    assert missing == []


@pytest.mark.parametrize(
    "bucket_type",
    ["standard_rcu_warm", "standard_rcu_cold", "hns_rcu_warm", "hns_rcu_cold"],
)
def test_parse_args_rejects_write_only_group_on_rcu_warm_and_cold(capsys, bucket_type):
    with pytest.raises(SystemExit):
        run.parse_args(
            [
                "--group=checkpointing/pytorch_save",
                f"--bucket-type={bucket_type}",
                "--zone=us-central1-a",
            ]
            + _REQUIRED
        )
    err = capsys.readouterr().err
    assert "only write scenarios" in err
    assert "*_rcu_z" in err


@pytest.mark.parametrize("bucket_type", ["standard_rcu_z", "hns_rcu_z"])
def test_parse_args_allows_write_only_group_on_rcu_z(bucket_type):
    args = run.parse_args(
        [
            "--group=checkpointing/pytorch_save",
            f"--bucket-type={bucket_type}",
            "--zone=us-central1-a",
        ]
        + _REQUIRED
    )
    assert args.bucket_type == bucket_type


@pytest.mark.parametrize(
    "group",
    [
        "checkpointing/pytorch_lightning",
        "checkpointing/ray_pytorch",
        "checkpointing/pytorch_load",
        "checkpointing/pytorch_reshard",
        "dataloading/webdataset",
    ],
)
@pytest.mark.parametrize("bucket_type", ["standard_rcu_warm", "hns_rcu_cold"])
def test_parse_args_allows_read_and_mixed_groups_on_rcu_warm_and_cold(
    group, bucket_type
):
    args = run.parse_args(
        [
            f"--group={group}",
            f"--bucket-type={bucket_type}",
            "--zone=us-central1-a",
        ]
        + _REQUIRED
    )
    assert args.group == group


def test_run_exits_nonzero_when_nodes_selects_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(run.cli, "run_suite", lambda *a, **kw: (5, None))
    with mock.patch.dict(os.environ, {}, clear=False):
        with pytest.raises(SystemExit) as exc:
            run.main(
                [
                    "--group=dataloading/huggingface_datasets",
                    "--nodes=2",
                    "--devices-per-node=8",
                    f"--results-dir={tmp_path}",
                ]
                + _REQUIRED
            )
    assert exc.value.code == 2


@pytest.mark.parametrize("suite_rc, expected", [(0, 1), (3, 3)])
def test_main_without_rows_exits_nonzero_like_main(
    monkeypatch, tmp_path, suite_rc, expected
):
    monkeypatch.setattr(run.cli, "run_suite", lambda *a, **kw: (suite_rc, None))
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("GCSFS_SUBSYSTEM_NODES", None)
        with pytest.raises(SystemExit) as exc:
            run.main(
                [
                    "--group=checkpointing/pytorch_lightning",
                    f"--results-dir={tmp_path}",
                ]
                + _REQUIRED
            )
    assert exc.value.code == expected


def test_main_follower_skips_amplification_and_table(monkeypatch, tmp_path):
    from gcsfs.tests.perf.subsystembenchmarks._common import nodes

    monkeypatch.setattr(run.cli, "run_suite", lambda *a, **kw: (0, None))
    monkeypatch.setattr(
        run,
        "_scrape_amplification",
        lambda *a, **kw: pytest.fail("follower scraped amp"),
    )
    monkeypatch.setattr(
        run.report,
        "print_csv_to_shell",
        lambda *a, **kw: pytest.fail("follower printed csv"),
    )
    with mock.patch.dict(
        os.environ,
        {nodes.NODE_RANK_ENV: "1", nodes.LEADER_ADDR_ENV: "pod-0.svc"},
        clear=False,
    ):
        with pytest.raises(SystemExit) as exc:
            run.main(
                [
                    "--group=checkpointing/pytorch_save",
                    "--nodes=2",
                    "--devices-per-node=8",
                    f"--results-dir={tmp_path}",
                ]
                + _REQUIRED
            )
    assert exc.value.code == 0


def test_run_exits_nonzero_when_nodes_selects_nothing_end_to_end(tmp_path, caplog):
    """Real pytest collection with zero matching cases must exit 2."""
    from gcsfs.tests.perf.subsystembenchmarks._common import nodes, placement

    with caplog.at_level("ERROR"):
        with mock.patch.dict(
            os.environ,
            {nodes.NODE_RANK_ENV: "0", nodes.LEADER_ADDR_ENV: "127.0.0.1"},
            clear=False,
        ):
            os.environ.pop(placement.COLLECTED_CASES_FILE_ENV, None)
            with pytest.raises(SystemExit) as exc:
                run.main(
                    [
                        "--group=dataloading/huggingface_datasets",
                        "--nodes=99",
                        "--devices-per-node=8",
                        f"--results-dir={tmp_path}",
                    ]
                    + _REQUIRED
                )
    assert exc.value.code == 2
    assert "no cases need 99 node(s)" in caplog.text
    assert not (tmp_path / "results.csv").exists()


def test_list_cases_respects_bucket_type_and_rcu_write_check(capsys):
    with mock.patch.dict(os.environ, {}, clear=False):
        with pytest.raises(SystemExit) as exc:
            run.main(
                [
                    "--group=dataloading/webdataset",
                    "--list-cases",
                    "--devices-per-node=8",
                    "--bucket-type=zonal",
                    "--filter=zon",
                ]
            )
    assert exc.value.code == 0
    entries = json.loads(capsys.readouterr().out)
    assert entries and {e["nodes"] for e in entries} == {1}

    with pytest.raises(SystemExit) as exc:
        run.main(
            [
                "--group=checkpointing/pytorch_save",
                "--list-cases",
                "--devices-per-node=8",
                "--bucket-type=standard_rcu_warm",
            ]
        )
    assert exc.value.code != 0
    assert "only write scenarios" in capsys.readouterr().err


def test_list_node_counts_flag_removed(capsys):
    with pytest.raises(SystemExit) as exc:
        run.parse_args(["--group=checkpointing/pytorch_save", "--list-node-counts"])
    assert exc.value.code == 2
    assert "--list-node-counts" in capsys.readouterr().err
    assert not hasattr(run.cli, "collect_node_counts")


def test_list_cases_reports_id_and_nodes(capsys):
    pytest.importorskip("torch")
    with mock.patch.dict(os.environ, {}, clear=False):
        with pytest.raises(SystemExit) as exc:
            run.main(
                [
                    "--group=checkpointing/pytorch_save",
                    "--list-cases",
                    "--devices-per-node=8",
                ]
            )
    assert exc.value.code == 0
    entries = json.loads(capsys.readouterr().out)
    assert entries
    assert all(isinstance(e["id"], str) and e["nodes"] in (1, 2) for e in entries)
    ws16 = [e for e in entries if e["nodes"] == 2]
    assert len(ws16) == 1
    assert "ws16" in ws16[0]["id"]


def test_cases_selects_exact_ids_only(tmp_path, monkeypatch):
    seen = {}

    def fake_run_suite(suite_dir, results_dir, filter_expr=None):
        seen["cases"] = os.environ.get("GCSFS_SUBSYSTEM_CASES")
        return 0, None

    monkeypatch.setattr(run.cli, "run_suite", fake_run_suite)
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("GCSFS_SUBSYSTEM_NODES", None)
        with pytest.raises(SystemExit) as exc:
            run.main(
                [
                    "--group=dataloading/webdataset",
                    "--cases",
                    "idA idB",
                    f"--results-dir={tmp_path}",
                ]
                + _REQUIRED
            )
    assert exc.value.code == 1  # no rows, as on main
    assert seen["cases"] == "idA idB"


def test_cases_unknown_id_is_usage_error():
    suite_dir = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "dataloading", "webdataset"
    )
    collect_cmd = [sys.executable, "-m", "pytest"] + run.cli.build_collect_args(
        suite_dir
    )
    env = os.environ.copy()
    env["GCSFS_SUBSYSTEM_CASES"] = "no-such-case"
    env["GCSFS_SUBSYSTEM_BUCKET_PREFIX"] = "listing"
    proc = subprocess.run(
        collect_cmd,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 4
    assert "unknown case id(s): no-such-case" in (proc.stdout + proc.stderr)

    # Positive check: selecting one exact case id keeps only that case.
    all_cases = run.cli.collect_cases(suite_dir)
    assert len(all_cases) > 1
    first_id = all_cases[0]["id"]
    env["GCSFS_SUBSYSTEM_CASES"] = first_id
    proc_ok = subprocess.run(
        collect_cmd,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_ok.returncode == 0, proc_ok.stdout + proc_ok.stderr
    collected = [line for line in proc_ok.stdout.splitlines() if "::test_" in line]
    assert len(collected) == 1 and f"[{first_id}]" in collected[0], collected


def test_collect_cases_raises_on_unmatched_filter():
    suite_dir = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "dataloading", "webdataset"
    )
    with pytest.raises(RuntimeError, match="rc=5"):
        run.cli.collect_cases(suite_dir, filter_expr="no_such_case_xyz")


class _FakePytest:
    """Stand-in for the pytest ``subprocess.Popen`` in ``cli.run_suite``."""

    def __init__(self, cmd, rc=0, write_json=False, waits=()):
        self.cmd = cmd
        self.rc = rc
        self.waits = list(waits)  # exceptions raised by successive wait() calls
        self.wait_timeouts = []
        self.killed = False
        if write_json:
            json_arg = next(a for a in cmd if a.startswith("--benchmark-json="))
            with open(json_arg.split("=", 1)[1], "w") as f:
                json.dump({"benchmarks": [{"name": "c", "stats": {}}]}, f)

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        if self.waits:
            raise self.waits.pop(0)
        return self.rc

    def kill(self):
        self.killed = True


def _fake_pytest_run(monkeypatch, *, rc=0, write_json=False, waits=()):
    """Stub the pytest subprocess in cli.run_suite; return the started fakes."""
    started = []

    def fake_popen(cmd, env=None, text=None):
        started.append(_FakePytest(cmd, rc, write_json, waits))
        return started[-1]

    monkeypatch.setattr(run.cli.subprocess, "Popen", fake_popen)
    return started


def test_run_suite_lets_pytest_tear_down_after_ctrl_c(monkeypatch, tmp_path):
    """Ctrl-C reaches pytest too; killing it at once (subprocess.run) would orphan
    launched worker sessions (own process groups) and leak the case bucket."""
    from gcsfs.tests.perf.subsystembenchmarks._common import placement

    monkeypatch.delenv(placement.NODES_ENV, raising=False)
    started = _fake_pytest_run(monkeypatch, waits=[KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        run.cli.run_suite("suite", str(tmp_path))
    assert started[0].wait_timeouts == [None, run.cli.INTERRUPT_GRACE_SECONDS]
    assert not started[0].killed


@pytest.mark.parametrize(
    "second", [subprocess.TimeoutExpired("pytest", 1), KeyboardInterrupt()]
)
def test_run_suite_kills_pytest_after_grace_or_second_ctrl_c(
    monkeypatch, tmp_path, second
):
    from gcsfs.tests.perf.subsystembenchmarks._common import placement

    monkeypatch.delenv(placement.NODES_ENV, raising=False)
    started = _fake_pytest_run(monkeypatch, waits=[KeyboardInterrupt(), second])
    with pytest.raises(KeyboardInterrupt):
        run.cli.run_suite("suite", str(tmp_path))
    assert started[0].killed


@pytest.mark.parametrize("rc", [0, 1, 5])
def test_run_suite_returns_pytest_rc_without_rows(monkeypatch, tmp_path, rc):
    from gcsfs.tests.perf.subsystembenchmarks._common import placement

    monkeypatch.delenv(placement.NODES_ENV, raising=False)
    _fake_pytest_run(monkeypatch, rc=rc)
    assert run.cli.run_suite("suite", str(tmp_path)) == (rc, None)


def test_run_suite_keeps_rc_when_rows_written(monkeypatch, tmp_path):
    from gcsfs.tests.perf.subsystembenchmarks._common import placement

    monkeypatch.delenv(placement.NODES_ENV, raising=False)
    _fake_pytest_run(monkeypatch, write_json=True)
    rc, csv_path = run.cli.run_suite("suite", str(tmp_path))
    assert rc == 0 and csv_path == str(tmp_path / "results.csv")


def test_build_pytest_args_exitfirst():
    from gcsfs.tests.perf.subsystembenchmarks._common.cli import build_pytest_args

    default_args = build_pytest_args("/path/to/suite", "/path/to/results.json")
    assert "-x" not in default_args

    exitfirst_args = build_pytest_args(
        "/path/to/suite", "/path/to/results.json", exitfirst=True
    )
    assert "-x" in exitfirst_args


@pytest.mark.parametrize(
    "env_vars, expect_exitfirst, expect_benchmark_disable",
    [
        ({}, False, False),
        (
            {
                "GCSFS_SUBSYSTEM_NODES": "2",
                "GCSFS_SUBSYSTEM_NODE_RANK": "0",
                "GCSFS_SUBSYSTEM_LEADER_ADDR": "pod-0.svc",
            },
            True,
            False,
        ),
        (
            {
                "GCSFS_SUBSYSTEM_NODES": "2",
                "GCSFS_SUBSYSTEM_NODE_RANK": "1",
                "GCSFS_SUBSYSTEM_LEADER_ADDR": "pod-0.svc",
            },
            True,
            True,
        ),
    ],
)
def test_run_suite_passes_exitfirst_only_on_multi_node(
    monkeypatch, tmp_path, env_vars, expect_exitfirst, expect_benchmark_disable
):
    from gcsfs.tests.perf.subsystembenchmarks._common import nodes, placement

    for key in (
        placement.NODES_ENV,
        nodes.NODE_RANK_ENV,
        nodes.LEADER_ADDR_ENV,
    ):
        monkeypatch.delenv(key, raising=False)
    for key, val in env_vars.items():
        monkeypatch.setenv(key, val)

    started = _fake_pytest_run(monkeypatch, write_json=not expect_benchmark_disable)
    rc, _ = run.cli.run_suite("suite", str(tmp_path))
    assert rc == 0
    assert len(started) == 1
    assert ("-x" in started[0].cmd) is expect_exitfirst
    assert ("--benchmark-disable" in started[0].cmd) is expect_benchmark_disable


def test_run_suite_follower_without_rows_is_not_a_failure(monkeypatch, tmp_path):
    from gcsfs.tests.perf.subsystembenchmarks._common import nodes, placement

    monkeypatch.setenv(placement.NODES_ENV, "2")
    monkeypatch.setenv(nodes.NODE_RANK_ENV, "1")
    monkeypatch.setenv(nodes.LEADER_ADDR_ENV, "pod-0.svc")
    _fake_pytest_run(monkeypatch)
    assert run.cli.run_suite("suite", str(tmp_path)) == (0, None)


def test_main_fails_when_every_case_is_skipped_for_capacity(tmp_path, caplog):
    """Real pytest run: a host too small for every case must not exit 0."""
    pytest.importorskip("datasets")
    with caplog.at_level("ERROR"), mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("GCSFS_SUBSYSTEM_NODES", None)
        with pytest.raises(SystemExit) as exc:
            run.main(
                [
                    "--group=dataloading/huggingface_datasets",
                    "--device=cuda",
                    "--devices-per-node=1",
                    "--sweep-axes=baseline",
                    f"--results-dir={tmp_path}",
                ]
                + _REQUIRED
            )
    assert exc.value.code == 1
    assert "no benchmark results produced by group" in caplog.text
