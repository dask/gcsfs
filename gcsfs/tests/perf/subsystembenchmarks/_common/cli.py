import json
import os
import subprocess
import sys
import tempfile

from gcsfs.tests.perf.subsystembenchmarks._common import nodes, placement

# Per-case timeout (in seconds) overriding pyproject.toml's 1800s default.
CASE_TIMEOUT_SECONDS = 7200
# How long run.py lets an interrupted pytest clean up (workers, case bucket).
INTERRUPT_GRACE_SECONDS = 120


def tests_globs(suite_dir):
    """Return anchored glob patterns for nested unit test directories to exclude from benchmark execution."""
    root = suite_dir.rstrip("/")
    return [f"{root}/tests/*", f"{root}/*/tests/*"]


def build_pytest_args(
    suite_dir,
    json_path,
    filter_expr=None,
    *,
    disable_benchmark=False,
    exitfirst: bool = False,
):
    """Construct the pytest-benchmark measurement invocation."""
    args = [
        suite_dir,
        "--run-benchmarks",
        "-vv",
        "-s",
        f"--timeout={CASE_TIMEOUT_SECONDS}",
    ]
    if exitfirst:
        args.append("-x")
    if disable_benchmark:
        args.append("--benchmark-disable")
    else:
        args.append(f"--benchmark-json={json_path}")
    if filter_expr:
        args += ["-k", filter_expr]
    args += [f"--ignore-glob={g}" for g in tests_globs(suite_dir)]
    return args


def build_collect_args(suite_dir: str, filter_expr: str | None = None) -> list[str]:
    """Construct the pytest --collect-only invocation for ``suite_dir``."""
    args = [
        suite_dir,
        "--run-benchmarks",
        "--collect-only",
        "-q",
        "-p",
        "no:cacheprovider",
    ]
    if filter_expr:
        args += ["-k", filter_expr]
    args += [f"--ignore-glob={g}" for g in tests_globs(suite_dir)]
    return args


def collect_cases(suite_dir: str, filter_expr: str | None = None) -> list[dict]:
    """Collect enabled, non-skipped cases ``[{"id": str, "nodes": int}]`` in ``suite_dir``."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_path = os.path.join(tmp_dir, "cases.json")
        cmd = [sys.executable, "-m", "pytest"] + build_collect_args(
            suite_dir, filter_expr=filter_expr
        )

        env = os.environ.copy()
        env[placement.COLLECTED_CASES_FILE_ENV] = out_path
        env.pop(placement.NODES_ENV, None)
        if not env.get("GCSFS_SUBSYSTEM_BUCKET_PREFIX"):
            env["GCSFS_SUBSYSTEM_BUCKET_PREFIX"] = "listing"

        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(
                f"case collection failed (rc={proc.returncode}):\n"
                f"{proc.stdout}\n{proc.stderr}"
            )
        if not os.path.exists(out_path):
            return []
        with open(out_path) as f:
            return json.load(f)


def run_suite(suite_dir, results_dir, filter_expr=None):
    """Run the suite; return ``(rc, csv_path)`` (no CSV on follower nodes)."""
    from gcsfs.tests.perf.subsystembenchmarks._common.report import generate_csv

    node_group = nodes.NodeGroup.from_env()
    is_follower = node_group is not None and not node_group.is_leader
    json_path = os.path.join(results_dir, "results.json")
    cmd = [sys.executable, "-m", "pytest"] + build_pytest_args(
        suite_dir,
        json_path,
        filter_expr,
        disable_benchmark=is_follower,
        exitfirst=(node_group is not None),
    )
    rc = _run_pytest(cmd, os.environ.copy())
    csv_path = (
        generate_csv(json_path, results_dir)
        if not is_follower and os.path.exists(json_path)
        else None
    )
    return rc, csv_path


def _run_pytest(cmd, env) -> int:
    """Run the pytest child and return its exit code.

    Ctrl-C reaches pytest too (same process group). Unlike ``subprocess.run``, which
    kills the child 0.25 s after ``KeyboardInterrupt``, this waits up to
    ``INTERRUPT_GRACE_SECONDS`` so pytest can tear down launched worker sessions
    (their own process groups) and delete the case bucket; a second Ctrl-C or the
    timeout kills it.
    """
    proc = subprocess.Popen(cmd, env=env, text=True)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        try:
            proc.wait(timeout=INTERRUPT_GRACE_SECONDS)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            proc.kill()
            proc.wait()
        raise
