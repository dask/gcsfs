"""Verify per-test process env isolation under gcsfs/tests/perf."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="module", autouse=True)
def _preexisting_env_probes():
    probes = {
        "SSB_ENV_ISO_MODIFY_PROBE": "original",
        "SSB_ENV_ISO_DELETE_PROBE": "keep",
    }
    saved = {k: os.environ.get(k) for k in probes}
    os.environ.update(probes)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_a_leaks_env():
    os.environ["SSB_LEAK_PROBE"] = "1"


def test_b_sees_no_leak():
    assert "SSB_LEAK_PROBE" not in os.environ


def test_c_mutates_and_deletes_preexisting_env():
    os.environ["SSB_ENV_ISO_MODIFY_PROBE"] = "mutated"
    del os.environ["SSB_ENV_ISO_DELETE_PROBE"]


def test_d_sees_restored_preexisting_env():
    assert os.environ.get("SSB_ENV_ISO_MODIFY_PROBE") == "original"
    assert os.environ.get("SSB_ENV_ISO_DELETE_PROBE") == "keep"


def test_perf_conftest_does_not_import_torch_or_accelerator():
    repo_root = Path(__file__).resolve().parents[5]
    expected_conftest = (
        repo_root / "gcsfs" / "tests" / "perf" / "conftest.py"
    ).resolve()
    env = dict(os.environ)
    existing_pypath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pypath}"
        if existing_pypath
        else str(repo_root)
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import pathlib, sys, gcsfs.tests.perf.conftest as perf_conftest; "
            "got = pathlib.Path(perf_conftest.__file__).resolve(); "
            "want = pathlib.Path(sys.argv[1]).resolve(); "
            "assert got == want, f'imported wrong conftest: {got} != {want}'; "
            "assert 'torch' not in sys.modules, 'perf conftest imported torch'; "
            "assert 'torch_tpu' not in sys.modules, 'perf conftest imported torch_tpu'; "
            "assert 'gcsfs.tests.perf.subsystembenchmarks._common.accelerator' "
            "not in sys.modules, 'perf conftest eagerly imported accelerator'",
            str(expected_conftest),
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _run_probe_suite(tmp_path, *extra_args):
    (tmp_path / "conftest.py").write_text(
        "def pytest_addoption(parser):\n"
        "    parser.addoption('--run-benchmarks', action='store_true', default=False)\n"
    )
    (tmp_path / "test_probe.py").write_text(
        "import os\n"
        "def test_a_sets_env():\n"
        "    os.environ['SSB_BENCH_ENV_PROBE'] = '1'\n"
        "def test_b_sees_env():\n"
        "    assert os.environ.get('SSB_BENCH_ENV_PROBE') == '1'\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "SSB_BENCH_ENV_PROBE"}
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "gcsfs.tests.perf.conftest",
            "-p",
            "no:cacheprovider",
            "-q",
            str(tmp_path),
            *extra_args,
        ],
        cwd=Path(__file__).resolve().parents[5],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_env_isolation_skips_real_benchmark_runs(tmp_path):
    """Benchmark sessions (--run-benchmarks) keep main's process env across cases."""
    isolated = _run_probe_suite(tmp_path)
    assert isolated.returncode == 1, isolated.stdout + isolated.stderr

    benchmark = _run_probe_suite(tmp_path, "--run-benchmarks")
    assert benchmark.returncode == 0, benchmark.stdout + benchmark.stderr
