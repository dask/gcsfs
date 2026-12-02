"""Tests for the macrobenchmark parallel upload switch (``_PARALLEL_UPLOAD``).

``""`` follows the gcsfs default, ``true`` and ``false`` turn parallel upload on
or off for the measured run of hf-datasets-pytorch-lightning, whose single-file
checkpoint saves are the only writes that use it.
"""

import csv
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from metrics import calculate
from metrics.tests.test_rcu_scripts import (  # noqa: F401 (fixtures)
    REPO,
    SEED,
    STEPS,
    _add_build_vars,
    _calls,
    _run_step,
    env,
    init_env,
)

CLOUDBUILD = yaml.safe_load(
    (REPO / "cloudbuild/macrobenchmarks/macrobenchmarks-cloudbuild.yaml").read_text()
)

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def test_cloudbuild_declares_and_wires_parallel_upload():
    assert CLOUDBUILD["substitutions"]["_PARALLEL_UPLOAD"] == ""
    entry = "_PARALLEL_UPLOAD=${_PARALLEL_UPLOAD}"
    for step in ("init-variables", "run-workload", "scrape-metrics"):
        assert entry in STEPS[step]["env"], step
    # Both arms restore the same seed checkpoint.
    assert entry not in STEPS["seed-checkpoint"]["env"]


@pytest.mark.parametrize(
    "value, bucket_type, strategy, workload",
    [
        ("", "zonal", "fsdp_sharded", "hf-datasets-pytorch-lightning"),
        (
            "false",
            "regional",
            "model_parallel_sharded",
            "hf-datasets-pytorch-lightning",
        ),
        *[
            ("true", bucket_type, strategy, "hf-datasets-pytorch-lightning")
            for bucket_type in ("regional", "zonal", "hns", "standard_rcu_z")
            for strategy in ("ddp", "fsdp_full", "model_parallel_full")
        ],
        ("true", "hns_rcu_z", "ddp", "hf-datasets-pytorch-lightning"),
        # lib.sh normalizes the legacy workload name.
        ("true", "regional", "ddp", "hf-pytorch-lightning-cpu"),
    ],
)
def test_init_accepts_parallel_upload(init_env, value, bucket_type, strategy, workload):
    proc, _ = _run_step(
        "init-variables",
        init_env,
        _PARALLEL_UPLOAD=value,
        _BUCKET_TYPE=bucket_type,
        _TRAINING_STRATEGY=strategy,
        _WORKLOAD=workload,
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr


_ADK_AGENT = {
    "_WORKLOAD": "adk-agent",
    "_SCENARIO": "iterative-workspace",
    "_SEED_CHECKPOINT": "false",
    "_NODES": "1",
}


@pytest.mark.parametrize(
    "overrides",
    [
        {"_PARALLEL_UPLOAD": "bogus"},
        {"_PARALLEL_UPLOAD": "true", "_WORKLOAD": "ray-data-ray-train-pytorch"},
        {"_PARALLEL_UPLOAD": "false", "_WORKLOAD": "ray-data-ray-train-pytorch"},
        {"_PARALLEL_UPLOAD": "true", **_ADK_AGENT},
        {"_PARALLEL_UPLOAD": "false", **_ADK_AGENT},
        {"_PARALLEL_UPLOAD": "true", "_TRAINING_STRATEGY": "fsdp_sharded"},
        {"_PARALLEL_UPLOAD": "true", "_TRAINING_STRATEGY": "model_parallel_sharded"},
    ],
)
def test_init_rejects_parallel_upload_before_any_gcloud_call(init_env, overrides):
    proc, calls = _run_step("init-variables", init_env, **overrides)

    assert proc.returncode != 0
    assert "_PARALLEL_UPLOAD" in proc.stdout
    assert _calls(calls, "gcloud") == []


@pytest.mark.parametrize(
    "value, bucket_type, expected",
    [
        ("", "zonal", []),
        ("false", "zonal", ["--set-string gcsfs.parallelUpload=false"]),
        ("true", "regional", ["--set-string gcsfs.parallelUpload=true"]),
        (
            "true",
            "zonal",
            [
                "--set-string gcsfs.parallelUpload=true",
                "--set gcsfs.finalizeOnClose=true",
            ],
        ),
    ],
)
def test_run_workload_passes_parallel_upload(env, value, bucket_type, expected):
    _add_build_vars(env, RUN_DATASET_PATH="gs://dataset-bucket/", SEEDED_CKPT_PATH=SEED)

    proc, calls = _run_step(
        "run-workload",
        env,
        _PARALLEL_UPLOAD=value,
        _BUCKET_TYPE=bucket_type,
        STUB_LS=SEED,
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr
    (install,) = _calls(calls, "helm install")
    flags = re.findall(
        r"--set(?:-string)? gcsfs\.(?:parallelUpload|finalizeOnClose)=\S*", install
    )
    assert flags == expected


def test_seed_release_never_gets_parallel_upload(env):
    _add_build_vars(env, RUN_DATASET_PATH="gs://dataset-bucket/", SEEDED_CKPT_PATH=SEED)

    proc, calls = _run_step(
        "seed-checkpoint",
        env,
        _PARALLEL_UPLOAD="true",
        _BUCKET_TYPE="zonal",
        STUB_LS=SEED,
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr
    (install,) = _calls(calls, "helm install")
    assert "parallelUpload" not in install
    assert "finalizeOnClose" not in install


def _hf_pl_workload_env(*helm_args):
    """The workload container env of the hf-datasets-pytorch-lightning chart."""
    helm = shutil.which("helm")
    if not helm:
        pytest.skip("helm binary not available")
    chart_dir = (
        REPO
        / "gcsfs/tests/perf/macrobenchmarks/workloads/hf-datasets-pytorch-lightning"
        / "helm_chart"
    )
    rendered = subprocess.run(
        [
            helm,
            "template",
            "t",
            str(chart_dir),
            "-f",
            str(chart_dir / "values_base.yaml"),
            *helm_args,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    jobset = next(
        d for d in yaml.safe_load_all(rendered) if d and d["kind"] == "JobSet"
    )
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]
    (container,) = pod["containers"]
    return {e["name"]: e.get("value") for e in container["env"]}


def test_chart_turns_parallel_upload_on_and_finalizes():
    env = _hf_pl_workload_env(
        "--set-string",
        "gcsfs.parallelUpload=true",
        "--set",
        "gcsfs.finalizeOnClose=true",
    )

    assert env["FSSPEC_GCS_PARALLEL_UPLOAD"] == "true"
    assert env["FSSPEC_GCS_FINALIZE_ON_CLOSE"] == "true"


def test_chart_turns_parallel_upload_off():
    env = _hf_pl_workload_env("--set-string", "gcsfs.parallelUpload=false")

    assert env["FSSPEC_GCS_PARALLEL_UPLOAD"] == "false"
    assert "FSSPEC_GCS_FINALIZE_ON_CLOSE" not in env


def test_chart_keeps_a_boolean_false():
    env = _hf_pl_workload_env("--set", "gcsfs.parallelUpload=false")

    assert env["FSSPEC_GCS_PARALLEL_UPLOAD"] == "false"


def test_chart_leaves_parallel_upload_to_gcsfs_by_default():
    env = _hf_pl_workload_env()

    assert "FSSPEC_GCS_PARALLEL_UPLOAD" not in env
    assert "FSSPEC_GCS_FINALIZE_ON_CLOSE" not in env


@pytest.mark.parametrize(
    "value, recorded", [("true", "True"), ("false", "False"), ("", "N/A")]
)
def test_summary_records_parallel_upload(tmp_path, value, recorded):
    in_dir = tmp_path / "raw"
    (in_dir / "training_time").mkdir(parents=True)
    with open(in_dir / "training_time" / "step_time.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "step_duration", "step_end_time"])
        w.writerow([0, 1.0, 1.0])
        w.writerow([1, 1.0, 2.0])
    out_file = tmp_path / "summary.csv"

    calculate.main(
        [
            "--run-id",
            "r",
            "--workload-name",
            "hf-pytorch-lightning-cpu",
            "--requirements",
            "gcsfs==1.0",
            "--in-dir",
            str(in_dir),
            "--out-file",
            str(out_file),
            "--parallel-upload",
            value,
        ]
    )

    with open(out_file) as f:
        (row,) = csv.DictReader(f)
    assert row["parallel_upload"] == recorded


def test_schema_declares_parallel_upload_as_boolean():
    schema = json.loads(
        (REPO / "cloudbuild/macrobenchmarks/macrobenchmarks_schema.json").read_text()
    )
    fields = {f["name"]: f for f in schema["schema"]["fields"]}

    assert fields["parallel_upload"]["type"] == "BOOLEAN"
    assert "mode" not in fields["parallel_upload"]


def test_scrape_metrics_passes_parallel_upload_to_calculate(env, tmp_path):
    bin_dir = Path(env["PATH"].split(":", 1)[0])
    (bin_dir / "python3").write_text(
        '#!/usr/bin/env bash\necho "python3 $*" >> "$STUB_LOG"\n'
    )
    (tmp_path / "start_time.txt").write_text("2026-11-23T00:00:00Z")
    (tmp_path / "end_time.txt").write_text("2026-11-23T01:00:00Z")

    proc, calls = _run_step(
        "scrape-metrics",
        env,
        _PARALLEL_UPLOAD="true",
        _STEPS="100",
        _CHECKPOINT_INTERVAL="25",
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr
    calculate_calls = [
        c for c in _calls(calls, "python3") if "-m metrics.calculate" in c
    ]
    assert calculate_calls
    assert all("--parallel-upload true " in c for c in calculate_calls)
