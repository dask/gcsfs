"""Tests for isolating manual macrobenchmark runs from BigQuery ingestion.

Manual runs (default ``_RUN_SOURCE=manual``) must upload under a ``manual/``
prefix that neither ``macrobenchmarks_schema.json`` nor ``ingest.sql`` ingests,
even when executed on ``BRANCH_NAME=main``. Only ``_RUN_SOURCE=scheduled``
uploads to the ingested ``branch=<branch>/...`` prefix.
"""

import json
import re
import shutil
from pathlib import Path

import pytest
import yaml
from metrics.tests.test_rcu_scripts import (  # noqa: F401 (fixtures)
    REPO,
    STEPS,
    _add_build_vars,
    _build_var,
    _run_step,
    env,
    init_env,
)

MACRO_DIR = REPO / "cloudbuild/macrobenchmarks"
CLOUDBUILD = yaml.safe_load((MACRO_DIR / "macrobenchmarks-cloudbuild.yaml").read_text())

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def test_cloudbuild_declares_and_wires_run_source_default_manual():
    assert CLOUDBUILD["substitutions"]["_RUN_SOURCE"] == "manual"
    assert "_RUN_SOURCE=${_RUN_SOURCE}" in STEPS["init-variables"]["env"]


@pytest.mark.parametrize(
    "override, expected",
    [
        ({}, "manual"),
        ({"_RUN_SOURCE": ""}, "manual"),
        ({"_RUN_SOURCE": "manual"}, "manual"),
        ({"_RUN_SOURCE": "scheduled"}, "scheduled"),
    ],
)
def test_init_variables_exports_run_source(init_env, override, expected):  # noqa: F811
    proc, _ = _run_step("init-variables", init_env, **override)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _build_var(init_env, "RUN_SOURCE") == expected


def test_init_variables_rejects_unknown_run_source(init_env):  # noqa: F811
    proc, _ = _run_step("init-variables", init_env, _RUN_SOURCE="bogus")
    assert proc.returncode != 0
    assert "_RUN_SOURCE" in proc.stdout + proc.stderr


@pytest.mark.parametrize(
    "run_source, expected_prefix",
    [
        ("scheduled", ""),
        ("manual", "manual/"),
        (None, "manual/"),
    ],
)
def test_scrape_metrics_routes_manual_runs_under_manual_prefix(
    env, tmp_path, run_source, expected_prefix  # noqa: F811
):
    bin_dir = Path(env["PATH"].split(":", 1)[0])
    (bin_dir / "python3").write_text("#!/usr/bin/env bash\nexit 0\n")
    (tmp_path / "start_time.txt").write_text("2026-11-24T00:00:00Z")
    (tmp_path / "end_time.txt").write_text("2026-11-24T01:00:00Z")
    extra = {"BRANCH_NAME": "main"}
    if run_source:
        extra["RUN_SOURCE"] = run_source
    _add_build_vars(env, **extra)

    proc, _ = _run_step("scrape-metrics", env, _STEPS="100", _CHECKPOINT_INTERVAL="25")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary_uri = _build_var(env, "SUMMARY_URI")
    assert re.fullmatch(
        rf"gs://results-bucket/{expected_prefix}branch=main/\d{{8}}/buildid-test/\d{{8}}-\d{{6}}\.csv",
        summary_uri,
    )


def test_macro_schema_and_ingest_sql_exclude_manual_prefix():
    schema = json.loads((MACRO_DIR / "macrobenchmarks_schema.json").read_text())
    (uri_template,) = schema["sourceUris"]
    assert uri_template == "gs://@INFRA_PREFIX@-macrobench-results/branch=*.csv"
    assert uri_template.count("*") == 1

    # BigQuery single-* wildcard matches across path separators.
    glob_re = re.compile(
        "^"
        + re.escape(uri_template.replace("@INFRA_PREFIX@", "pfx")).replace(r"\*", ".*")
        + "$"
    )
    scheduled_uri = "gs://pfx-macrobench-results/branch=main/20261124/buildid-12345678/20261124-010203.csv"
    manual_uri = "gs://pfx-macrobench-results/manual/branch=main/20261124/buildid-12345678/20261124-010203.csv"
    branch_named_manual_uri = "gs://pfx-macrobench-results/branch=manual/20261124/buildid-12345678/20261124-010203.csv"
    assert glob_re.match(scheduled_uri)
    assert not glob_re.match(manual_uri)
    assert glob_re.match(branch_named_manual_uri)

    ingest_sql = (MACRO_DIR / "ingest.sql").read_text()
    pattern_match = re.search(
        r"NOT REGEXP_CONTAINS\(s\._FILE_NAME,\s*r'([^']+)'\)", ingest_sql
    )
    assert pattern_match, "ingest.sql must exclude manual/ files as defense-in-depth"
    sql_re = re.compile(pattern_match.group(1))
    assert sql_re.search(manual_uri)
    assert not sql_re.search(scheduled_uri)
    assert not sql_re.search(branch_named_manual_uri)
