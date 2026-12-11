"""Guardrails for the per-PR CI suite (cloudbuild/subsystembenchmarks/scripts/run-ci.sh).

The CI suite exists to catch framework-lifecycle bugs (#1009, #1025, #1031, #1104), so its
shrunken configs must keep the lifecycle features those bugs needed.
"""

import glob
import importlib
import itertools
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import textwrap
import time

import pytest
import yaml

from gcsfs.tests.perf.subsystembenchmarks import run

# group -> (configurator class, uses PyTorch DataLoader workers)
_CI_DATALOADING_GROUPS = {
    "huggingface_datasets": ("HuggingFaceReadConfigurator", True),
    "ray_data": ("RayDataReadConfigurator", False),
    "webdataset": ("WebDatasetReadConfigurator", True),
}


@pytest.mark.parametrize("group", sorted(_CI_DATALOADING_GROUPS))
def test_ci_config_yields_one_lifecycle_case(group, monkeypatch):
    monkeypatch.setenv("GCSFS_SUBSYSTEM_CONFIG", "configs.ci.yaml")
    monkeypatch.setenv("GCSFS_SUBSYSTEM_SWEEP_AXES", "baseline")  # run-ci.sh passes it
    monkeypatch.delenv("GCSFS_BENCHMARK_FILTER", raising=False)
    configs = importlib.import_module(
        f"gcsfs.tests.perf.subsystembenchmarks.dataloading.{group}.configs"
    )
    class_name, uses_dataloader_workers = _CI_DATALOADING_GROUPS[group]

    cases = getattr(configs, class_name)(configs.__file__).generate_cases()

    assert len(cases) == 1
    (case,) = cases
    assert case.rounds >= 2  # crosses an epoch boundary (#1104)
    assert case.world_size >= 2  # multi-rank
    if uses_dataloader_workers:
        # num_workers > 0 makes the drivers set persistent_workers=True (#1009/#1025/#1031)
        assert case.num_workers >= 1


_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..")
)
_RUN_CI = os.path.join(
    _REPO_ROOT, "cloudbuild", "subsystembenchmarks", "scripts", "run-ci.sh"
)


def _ci_cases():
    """Parse the `CASES=( "name|group|bucket_type|filter" ... )` table in run-ci.sh."""
    with open(_RUN_CI) as f:
        text = f.read()
    block = text.split("CASES=(", 1)[1].split("\n)", 1)[0]
    return [
        tuple(line.strip().strip('"').split("|"))
        for line in block.splitlines()
        if line.strip().startswith('"')
    ]


def test_run_ci_case_table_matches_the_design():
    cases = _ci_cases()
    names = [case[0] for case in cases]
    assert len(cases) == 11
    assert len(set(names)) == len(names)
    groups = set(run.discover_groups())
    for name, group, bucket_type, filter_expr in cases:
        assert group in groups, name
        assert bucket_type in ("regional", "zonal", "hns"), name
        if group.startswith("checkpointing/"):
            # Without a filter a checkpoint group runs both its read and write tests.
            # Case ids start with load-/save- (checkpointing/configurator.py).
            assert filter_expr in ("save", "load"), name
        else:
            assert filter_expr == "", name


# Case names encode what each row runs: ckpt-<read|write>-<pl|ray>-<bucket> and
# dl-<hf|ray|wds>-<bucket>. Tying every column to the name catches a row that silently
# runs the wrong test (e.g. a "read" case filtered to save) or the wrong bucket.
_NAME_TO_CKPT_GROUP = {
    "pl": "checkpointing/pytorch_lightning",
    "ray": "checkpointing/ray_pytorch",
}
_NAME_TO_CKPT_FILTER = {"read": "load", "write": "save"}
_NAME_TO_DL_GROUP = {
    "hf": "dataloading/huggingface_datasets",
    "ray": "dataloading/ray_data",
    "wds": "dataloading/webdataset",
}


def test_run_ci_case_names_match_their_group_bucket_and_filter():
    for name, group, bucket_type, filter_expr in _ci_cases():
        kind, *middle, bucket_token = name.split("-")
        assert bucket_token == bucket_type, name
        if kind == "ckpt":
            op, framework = middle
            expected = (_NAME_TO_CKPT_GROUP[framework], _NAME_TO_CKPT_FILTER[op])
        else:
            assert kind == "dl", name
            (framework,) = middle
            expected = (_NAME_TO_DL_GROUP[framework], "")
        assert (group, filter_expr) == expected, name


def test_run_ci_covers_every_checkpoint_combination():
    # Save and load, for both frameworks, on Rapid (zonal) and Standard (regional).
    got = sorted(
        tuple(name.split("-")[1:])
        for name, *_ in _ci_cases()
        if name.startswith("ckpt-")
    )
    want = sorted(
        itertools.product(("read", "write"), ("pl", "ray"), ("zonal", "regional"))
    )
    assert got == want


def test_run_ci_groups_have_ci_configs():
    ssb_root = os.path.dirname(run.__file__)
    for name, group, _, _ in _ci_cases():
        assert os.path.exists(os.path.join(ssb_root, group, "configs.ci.yaml")), name


def test_run_ci_uses_ci_config_for_every_group():
    with open(_RUN_CI) as f:
        text = f.read()
    assert 'GCSFS_SUBSYSTEM_CONFIG="configs.ci.yaml"' in text
    assert 'config="configs.yaml"' not in text


# group -> configurator class
_CI_CHECKPOINT_GROUPS = {
    "pytorch_lightning": "PyTorchLightningCheckpointConfigurator",
    "ray_pytorch": "RayCheckpointConfigurator",
}


@pytest.mark.parametrize("group", sorted(_CI_CHECKPOINT_GROUPS))
def test_ci_checkpoint_config_yields_multi_rank_save_and_load(group, monkeypatch):
    monkeypatch.setenv("GCSFS_SUBSYSTEM_CONFIG", "configs.ci.yaml")
    monkeypatch.setenv("GCSFS_SUBSYSTEM_SWEEP_AXES", "baseline")  # run-ci.sh passes it
    for key in (
        "GCSFS_BENCHMARK_FILTER",
        "GCSFS_SUBSYSTEM_MODEL_ID",
    ):
        monkeypatch.delenv(key, raising=False)
    configs = importlib.import_module(
        f"gcsfs.tests.perf.subsystembenchmarks.checkpointing.{group}.configs"
    )

    cases = getattr(configs, _CI_CHECKPOINT_GROUPS[group])(
        configs.__file__
    ).generate_cases()

    assert sorted(c.scenario for c in cases) == ["checkpoint_read", "checkpoint_write"]
    for case in cases:
        # ddp spawns real ranks without the Llama-only FSDP/TP wrapping (gpt2 has no
        # .model.layers), so the multi-process save/load path runs on the small model.
        assert case.strategy == "ddp"
        assert case.world_size >= 2
        assert case.rounds >= 2  # a second save/load on the same filesystem


def _run_ci_text():
    with open(_RUN_CI) as f:
        return f.read()


def test_run_ci_installs_the_code_under_test_after_framework_requirements():
    # datasets caps fsspec below what gcsfs needs; installing the code under test last
    # makes gcsfs's own floors win (otherwise fsspec is downgraded and gcsfs breaks).
    text = _run_ci_text()
    requirements = text.index('-r "$SSB/$group/requirements.txt"')
    upstream = text.index('install --quiet "$UPSTREAM/fsspec"')
    gcsfs = text.index('"$venv/bin/pip" install --quiet -e .')
    assert requirements < upstream < gcsfs


def test_run_ci_tests_against_upstream_fsspec_and_storage_main():
    text = _run_ci_text()
    assert "https://github.com/fsspec/filesystem_spec.git" in text
    assert "https://github.com/googleapis/google-cloud-python.git" in text
    assert "packages/google-cloud-storage" in text
    # Exported, the pretend version would also stamp the fsspec checkout as 0.0.0.
    assert "export SETUPTOOLS_SCM_PRETEND_VERSION" not in text
    assert 'env "${GCSFS_BUILD_ENV[@]}"' in text


def test_run_ci_skips_the_monitoring_waits():
    # The default scrape waits (420s + 60s retry) would nearly fill
    # CASE_TIMEOUT_SECONDS, so CI cases must keep both waits at 0.
    text = _run_ci_text()
    assert '"--amplification-wait=0"' in text
    assert '"--amplification-retry-wait=0"' in text


def test_run_ci_gives_each_case_its_own_port_block():
    from gcsfs.tests.perf.subsystembenchmarks.checkpointing import _dist

    text = _run_ci_text()
    assert f"PORT_BLOCK_SIZE={_dist.PORT_BLOCK_SIZE}" in text
    assert (
        'GCSFS_SUBSYSTEM_PORT_BASE="$((PORT_BLOCK_START + i * PORT_BLOCK_SIZE))"'
        in text
    )
    start = int(text.split("PORT_BLOCK_START=", 1)[1].split("\n", 1)[0])
    last = start + len(_ci_cases()) * _dist.PORT_BLOCK_SIZE
    # Above Ray's default worker ports, below the Linux ephemeral range.
    assert 19999 < start and last <= 32768


def test_run_ci_is_valid_bash():
    subprocess.run(["bash", "-n", _RUN_CI], check=True, timeout=30)


def test_setup_sh_is_valid_bash():
    setup_path = os.path.join(
        _REPO_ROOT, "cloudbuild", "subsystembenchmarks", "scripts", "setup.sh"
    )
    subprocess.run(["bash", "-n", setup_path], check=True, timeout=30)


_CLOUDBUILD = os.path.join(
    _REPO_ROOT,
    "cloudbuild",
    "subsystembenchmarks",
    "subsystembenchmarks-cloudbuild.yaml",
)


def _cloudbuild_yaml():
    with open(_CLOUDBUILD) as f:
        return f.read()


def test_cloudbuild_mode_defaults_to_nightly_and_rejects_unknown_modes():
    cb = _cloudbuild_yaml()
    assert '_MODE: "nightly"' in cb
    assert "nightly|ci) ;;" in cb
    assert "printf 'export MODE=%q\\n' \"$${_MODE}\"" in cb


def test_cloudbuild_ci_mode_runs_run_ci_and_nightly_keeps_setup():
    cb = _cloudbuild_yaml()
    branch = cb.split('if [ "$$MODE" = "ci" ]; then', 1)[1].split("\n        fi\n", 1)[
        0
    ]
    ci_branch, nightly_branch = branch.split("\n        else\n", 1)
    assert "scripts/run-ci.sh" in ci_branch
    assert "scripts/setup.sh" not in ci_branch
    assert "scripts/setup.sh" in nightly_branch
    assert "scripts/run-benchmarks.sh" in nightly_branch


def test_cloudbuild_passes_the_ci_model_id_to_run_ci():
    # Each CI project points the suite at a model copy its VM service account can read.
    cb = _cloudbuild_yaml()
    assert '_CI_MODEL_ID: ""' in cb
    assert '"_CI_MODEL_ID=${_CI_MODEL_ID}"' in cb
    assert "printf 'export CI_MODEL_ID=%q\\n' \"$${_CI_MODEL_ID}\"" in cb
    text = _run_ci_text()
    assert 'CI_MODEL_ID="${CI_MODEL_ID:-gs://huggingface-model-weights/gpt2}"' in text


def test_run_ci_stages_the_model_under_its_own_basename(monkeypatch):
    # CPU checkpoint cases load a gs:// model id from /tmp/<basename>.
    from gcsfs.tests.perf.subsystembenchmarks._common import accelerator
    from gcsfs.tests.perf.subsystembenchmarks.checkpointing import model_staging

    text = _run_ci_text()
    assert 'MODEL_DIR=$(basename "${CI_MODEL_ID%/}")' in text
    assert 'mv "$HOME/$MODEL_DIR" "/tmp/$MODEL_DIR"' in text
    assert '"$HOME/gpt2"' not in text
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cpu")
    assert model_staging.model_dir("gs://bucket/models/gpt2/") == "/tmp/gpt2"


def test_upload_results_works_without_nightly_venv():
    path = os.path.join(
        _REPO_ROOT, "cloudbuild", "subsystembenchmarks", "scripts", "upload-results.sh"
    )
    with open(path) as f:
        text = f.read()
    assert "if [[ -f env/bin/activate ]]; then" in text


# --- run_case_with_timeout (run-ci.sh) ----------------------------------------------

# run.py -> pytest (subprocess) -> spawn Manager + 2 ranks, all stuck, like a hung case.
# Each process appends its pid to argv[1] so the test can check none survives.
_HUNG_CASE = textwrap.dedent("""
    import multiprocessing as mp
    import os
    import subprocess
    import sys
    import threading
    import time


    def record(pid_file, pid):
        with open(pid_file, "a") as f:
            f.write(f"{pid}\\n")


    def rank(pid_file):
        record(pid_file, os.getpid())
        threading.Thread(target=time.sleep, args=(600,), daemon=True).start()
        time.sleep(600)


    if __name__ == "__main__":
        pid_file = sys.argv[1]
        record(pid_file, os.getpid())
        if sys.argv[2:] == ["pytest"]:
            ctx = mp.get_context("spawn")
            manager = ctx.Manager()
            record(pid_file, manager._process.pid)
            ranks = [ctx.Process(target=rank, args=(pid_file,)) for _ in range(2)]
            for r in ranks:
                r.start()
            for r in ranks:
                r.join()
        else:
            cmd = [sys.executable, __file__, pid_file, "pytest"]
            sys.exit(subprocess.run(cmd).returncode)
    """)


def _run_case_with_timeout(tmp_path, timeout_s, *cmd):
    """Runs run-ci.sh's run_case_with_timeout under the script's own shell options."""
    text = _run_ci_text()
    body = text.split("\nrun_case_with_timeout() {\n", 1)[1].split("\n}\n", 1)[0]
    script = (
        "set -euo pipefail\n"
        f"run_case_with_timeout() {{\n{body}\n}}\n"
        'rc=0; run_case_with_timeout "$@" || rc=$?; echo "rc=$rc"\n'
    )
    marker = tmp_path / "timed_out"
    log = tmp_path / "run.log"
    env = dict(os.environ, PYTHONFAULTHANDLER="1")
    # Redirect to a regular file (like run-ci.sh's `>"$out/run.log" 2>&1`) so any leaked
    # orphan process cannot hold a capture pipe open until the subprocess timeout.
    with open(log, "w") as out_f:
        subprocess.run(
            ["bash", "-c", script, "bash", str(timeout_s), str(marker), *cmd],
            env=env,
            stdout=out_f,
            stderr=subprocess.STDOUT,
            timeout=120,
        )
    out = log.read_text()
    rc = int(re.findall(r"^rc=(\d+)$", out, re.M)[-1])
    return rc, out, marker


def test_run_case_with_timeout_returns_the_command_status(tmp_path):
    rc, _, marker = _run_case_with_timeout(tmp_path, 60, "bash", "-c", "exit 3")
    assert rc == 3
    assert not marker.exists()
    rc, _, _ = _run_case_with_timeout(tmp_path, 60, "true")
    assert rc == 0


def test_run_case_with_timeout_dumps_each_process_alone_then_kills_all(tmp_path):
    case = tmp_path / "hung_case.py"
    case.write_text(_HUNG_CASE)
    pid_file = tmp_path / "pids"

    rc, out, marker = _run_case_with_timeout(
        tmp_path, 3, sys.executable, str(case), str(pid_file)
    )

    assert rc == 124
    assert marker.exists()
    sections = re.findall(r"^===== pid \d+: ", out, re.M)
    dumps = re.findall(r"^Fatal Python error: Aborted$", out, re.M)
    # run.py, pytest, the Manager, 2 ranks (+ the resource tracker), one dump each.
    assert len(sections) >= 5
    assert len(dumps) == len(sections)
    # `timeout --signal=ABRT` aborts them all at once and the dumps interleave mid-line.
    mashed = re.compile(r"Fatal Python error.*Fatal Python error|Thread 0x.*Thread 0x")
    assert not [line for line in out.splitlines() if mashed.search(line)]
    pids = [int(p) for p in pid_file.read_text().split()]
    assert len(pids) == 5
    assert _wait_until_gone(pids) == []


# Mirrors launcher._owned_process_group spawning torchrun (start_new_session=True) with
# rank workers in the detached session, plus a nested detached child, a same-session
# sibling, and a reparented member of root's process group.
_HUNG_NEW_SESSION_CASE = textwrap.dedent("""
    import os
    import subprocess
    import sys
    import time


    def record(pid_file, role):
        with open(pid_file, "a") as f:
            f.write(f"{role} {os.getpid()} {os.getpgrp()}\\n")
            f.flush()


    if __name__ == "__main__":
        pid_file = sys.argv[1]
        role = sys.argv[2] if len(sys.argv) > 2 else "root"
        if role == "reparent_parent":
            subprocess.Popen([sys.executable, __file__, pid_file, "reparented"])
            sys.exit(0)
        record(pid_file, role)
        if role == "root":
            subprocess.run(
                [sys.executable, __file__, pid_file, "reparent_parent"], check=True
            )
            detached = subprocess.Popen(
                [sys.executable, __file__, pid_file, "detached"],
                start_new_session=True,
            )
            sibling = subprocess.Popen(
                [sys.executable, __file__, pid_file, "sibling"],
            )
            detached.wait()
            sibling.wait()
        elif role == "detached":
            grandchild = subprocess.Popen(
                [sys.executable, __file__, pid_file, "grandchild"],
            )
            nested = subprocess.Popen(
                [sys.executable, __file__, pid_file, "nested_detached"],
                start_new_session=True,
            )
            grandchild.wait()
            nested.wait()
        else:
            time.sleep(600)
    """)


def test_run_case_with_timeout_dumps_and_kills_new_session_children(tmp_path):
    case = tmp_path / "hung_new_session.py"
    case.write_text(_HUNG_NEW_SESSION_CASE)
    pid_file = tmp_path / "pids"

    try:
        rc, out, marker = _run_case_with_timeout(
            tmp_path, 3, sys.executable, str(case), str(pid_file)
        )
        pids_by_role = {}
        pgids_by_role = {}
        for line in pid_file.read_text().splitlines():
            role, pid_s, pgid_s = line.split()
            pids_by_role[role] = int(pid_s)
            pgids_by_role[role] = int(pgid_s)

        assert set(pids_by_role) == {
            "root",
            "sibling",
            "reparented",
            "detached",
            "grandchild",
            "nested_detached",
        }
        assert pgids_by_role["sibling"] == pgids_by_role["root"]
        assert pgids_by_role["reparented"] == pgids_by_role["root"]
        assert pgids_by_role["detached"] != pgids_by_role["root"]
        assert pgids_by_role["grandchild"] == pgids_by_role["detached"]
        assert pgids_by_role["nested_detached"] not in {
            pgids_by_role["root"],
            pgids_by_role["detached"],
        }

        assert rc == 124
        assert marker.exists()

        dumped_pids = [int(p) for p in re.findall(r"^===== pid (\d+): ", out, re.M)]
        dumps = re.findall(r"^Fatal Python error: Aborted$", out, re.M)
        all_pids = list(pids_by_role.values())
        assert set(all_pids) <= set(dumped_pids), (
            f"Missing stack dumps for detached-session processes: "
            f"expected {pids_by_role}, dumped {dumped_pids}"
        )
        assert len(dumps) == len(dumped_pids)
        assert dumped_pids.index(pids_by_role["grandchild"]) < dumped_pids.index(
            pids_by_role["detached"]
        )
        assert dumped_pids.index(pids_by_role["nested_detached"]) < dumped_pids.index(
            pids_by_role["detached"]
        )
        assert dumped_pids.index(pids_by_role["detached"]) < dumped_pids.index(
            pids_by_role["root"]
        )
        mashed = re.compile(
            r"Fatal Python error.*Fatal Python error|Thread 0x.*Thread 0x"
        )
        assert not [line for line in out.splitlines() if mashed.search(line)]
        assert _wait_until_gone(all_pids) == []
    finally:
        # Clean up any leaked detached-session processes if an assertion failed.
        if pid_file.exists():
            recorded = [
                (int(parts[1]), int(parts[2]))
                for line in pid_file.read_text().splitlines()
                if len(parts := line.split()) >= 3
            ]
            alive = set(_wait_until_gone([p for p, _ in recorded], timeout_s=0))
            if alive:
                my_pgid = os.getpgrp()
                for pid, pgid in recorded:
                    if pid not in alive:
                        continue
                    if pgid > 1 and pgid != my_pgid:
                        try:
                            os.killpg(pgid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                _wait_until_gone(list(alive), timeout_s=5)


# Like a Ray worker whose parent died: it moved into its own process group and was
# reparented out of the case's tree, but it is still in the case's session.
_HUNG_ORPHAN_CASE = textwrap.dedent("""
    import os
    import subprocess
    import sys
    import time


    if __name__ == "__main__":
        pid_file = sys.argv[1]
        role = sys.argv[2] if len(sys.argv) > 2 else "root"
        if role == "orphan_parent":
            subprocess.Popen([sys.executable, __file__, pid_file, "orphan"], process_group=0)
            sys.exit(0)
        with open(pid_file, "a") as f:
            f.write(f"{role} {os.getpid()} {os.getpgrp()} {os.getsid(0)}\\n")
        if role == "root":
            subprocess.run([sys.executable, __file__, pid_file, "orphan_parent"], check=True)
        time.sleep(600)
    """)


def test_run_case_with_timeout_dumps_and_kills_orphans_in_the_case_session(tmp_path):
    case = tmp_path / "hung_orphan.py"
    case.write_text(_HUNG_ORPHAN_CASE)
    pid_file = tmp_path / "pids"
    recorded = {}
    try:
        rc, out, marker = _run_case_with_timeout(
            tmp_path, 3, sys.executable, str(case), str(pid_file)
        )
        for line in pid_file.read_text().splitlines():
            role, pid_s, pgid_s, sid_s = line.split()
            recorded[role] = (int(pid_s), int(pgid_s), int(sid_s))
        assert set(recorded) == {"root", "orphan"}
        root_pid, root_pgid, root_sid = recorded["root"]
        orphan_pid, orphan_pgid, orphan_sid = recorded["orphan"]
        assert orphan_pgid not in (root_pgid, 1) and orphan_sid == root_sid

        assert rc == 124
        assert marker.exists()
        dumped = [int(p) for p in re.findall(r"^===== pid (\d+): ", out, re.M)]
        assert {root_pid, orphan_pid} <= set(dumped), out
        dumps = re.findall(r"^Fatal Python error: Aborted$", out, re.M)
        assert len(dumps) == len(dumped)
        assert _wait_until_gone([root_pid, orphan_pid]) == []
    finally:
        for pid, _, _ in recorded.values():
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def _wait_until_gone(pids, timeout_s=10):
    """Returns the pids still running (zombies count as gone) after up to timeout_s."""

    def running(pid):
        try:
            with open(f"/proc/{pid}/stat") as f:
                return f.read().rsplit(")", 1)[1].split()[0] != "Z"
        except FileNotFoundError:
            return False

    deadline = time.monotonic() + timeout_s
    while (alive := [p for p in pids if running(p)]) and time.monotonic() < deadline:
        time.sleep(0.1)
    return alive


# --- Cloud Build configuration -------------------------------------------------------


def _cloudbuild_step_script(step_id):
    with open(_CLOUDBUILD) as f:
        steps = yaml.safe_load(f)["steps"]
    (step,) = [s for s in steps if s["id"] == step_id]
    return step["args"][-1]


def _init_variables(tmp_path, **subs):
    """Runs the init-variables step and returns the build_vars.env it writes."""
    env_file = tmp_path / "build_vars.env"
    script = (
        _cloudbuild_step_script("init-variables")
        .replace("$$", "$")
        .replace("/workspace/build_vars.env", str(env_file))
    )
    env = {
        "PATH": os.environ["PATH"],
        "BUILD_ID": "62b31d50-92de-4aa3-9095-82ada77a76b6",
        "BRANCH_NAME": "feat/x",
        "_INFRA_PREFIX": "gcsfs-ci-ssb",
        "_ZONE": "us-central1-b",
        "_MACHINE_TYPE": "c4-highmem-96",
        "_BUCKET_TYPE": "regional",
        "_MODE": "nightly",
        **subs,
    }
    proc = subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True
    )
    if proc.returncode:
        return None, proc.stdout + proc.stderr
    exports = dict(re.findall(r"^export (\w+)=(.*)$", env_file.read_text(), re.M))
    return exports, ""


@pytest.mark.parametrize("bucket_type", ["regional", "zonal", "", "bogus"])
def test_cloudbuild_ci_mode_ignores_bucket_type(tmp_path, bucket_type):
    # run-ci.sh picks each case's bucket type, so ci bucket names must not claim one.
    exports, err = _init_variables(tmp_path, _MODE="ci", _BUCKET_TYPE=bucket_type)
    assert exports is not None, err
    assert exports["BUCKET_PREFIX"] == "gcsfs-ci-ssb-ci-62b31d50"


def test_cloudbuild_nightly_mode_names_and_checks_the_bucket_type(tmp_path):
    exports, _ = _init_variables(tmp_path, _BUCKET_TYPE="zonal")
    assert exports["BUCKET_PREFIX"] == "gcsfs-ci-ssb-zonal-62b31d50"
    exports, err = _init_variables(tmp_path, _BUCKET_TYPE="")
    assert exports is None
    assert "unknown _BUCKET_TYPE" in err


def test_cloudbuild_declares_parallel_upload_substitution():
    cb = yaml.safe_load(_cloudbuild_yaml())
    assert cb["substitutions"]["_PARALLEL_UPLOAD"] == ""
    (step,) = [s for s in cb["steps"] if s["id"] == "init-variables"]
    assert "_PARALLEL_UPLOAD=${_PARALLEL_UPLOAD}" in step["env"]


@pytest.mark.parametrize(
    "value, exported", [("", "''"), ("true", "true"), ("false", "false")]
)
def test_cloudbuild_nightly_exports_parallel_upload(tmp_path, value, exported):
    exports, err = _init_variables(
        tmp_path, _GROUP="checkpointing/pytorch_lightning", _PARALLEL_UPLOAD=value
    )
    assert exports is not None, err
    assert exports["PARALLEL_UPLOAD"] == exported


@pytest.mark.parametrize(
    "subs",
    [
        {"_GROUP": "dataloading/huggingface_datasets"},
        {"_GROUP": "checkpointing/pytorch_lightning", "_BUCKET_TYPE": "hns_rcu_warm"},
        {
            "_GROUP": "checkpointing/pytorch_lightning",
            "_BUCKET_TYPE": "standard_rcu_cold",
        },
    ],
)
def test_cloudbuild_nightly_rejects_parallel_upload_runs_without_saves(tmp_path, subs):
    """Fails before the VM is created, like run.py would on the VM."""
    exports, err = _init_variables(tmp_path, _PARALLEL_UPLOAD="true", **subs)
    assert exports is None
    assert "_PARALLEL_UPLOAD=true" in err


def test_cloudbuild_nightly_rejects_unknown_parallel_upload(tmp_path):
    exports, err = _init_variables(tmp_path, _PARALLEL_UPLOAD="bogus")
    assert exports is None
    assert "_PARALLEL_UPLOAD" in err


def test_cloudbuild_ci_mode_ignores_parallel_upload(tmp_path):
    exports, err = _init_variables(tmp_path, _MODE="ci", _PARALLEL_UPLOAD="bogus")
    assert exports is not None, err
    assert exports["PARALLEL_UPLOAD"] == "''"


@pytest.mark.parametrize("value", ["", "true"])
def test_run_benchmarks_passes_parallel_upload_only_when_set(tmp_path, value):
    home = tmp_path / "home"
    activate = home / "gcsfs" / "env" / "bin" / "activate"
    activate.parent.mkdir(parents=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    argv_log = tmp_path / "python_argv"
    (bin_dir / "python").write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > {argv_log}\n')
    (bin_dir / "python").chmod(0o755)
    activate.write_text(f'export PATH="{bin_dir}:$PATH"\n')
    build_vars = {
        "GROUP": "checkpointing/pytorch_lightning",
        "SWEEP_AXES": "",
        "FILTER": "",
        "BUCKET_PREFIX": "p",
        "BUCKET_TYPE": "regional",
        "PROJECT_ID": "proj",
        "REGION": "us-central1",
        "ZONE": "us-central1-a",
        "MODEL_ID": "",
        "PARALLEL_UPLOAD": value,
    }
    (home / "ssb_cloudbuild.env").write_text(
        "".join(f"export {k}={shlex.quote(v)}\n" for k, v in build_vars.items())
    )
    script = os.path.join(
        _REPO_ROOT, "cloudbuild", "subsystembenchmarks", "scripts", "run-benchmarks.sh"
    )

    subprocess.run(
        ["bash", script],
        env={"HOME": str(home), "PATH": os.environ["PATH"]},
        check=True,
        capture_output=True,
    )

    flags = [a for a in argv_log.read_text().splitlines() if "--parallel-upload" in a]
    assert flags == ([f"--parallel-upload={value}"] if value else [])


def test_cloudbuild_reaps_leaked_ci_and_nightly_case_buckets_only():
    script = _cloudbuild_step_script("cleanup-leaked-resources")
    pattern = re.search(r"=~ (\^\$\{_INFRA_PREFIX\}\S+) \]\]", script).group(1)
    reaped = re.compile(pattern.replace("${_INFRA_PREFIX}", "gcsfs-ci-ssb")).match
    assert reaped("gcsfs-ci-ssb-ci-62b31d50-load-gpt2-ddp-ws2-zon-5782f6cc")
    assert reaped("gcsfs-ci-ssb-zonal-62b31d50-read-hf-txpq-a2bbe381")
    assert reaped("gcsfs-ci-ssb-standard_rcu_z-62b31d50-read-hf-txpq-a2bbe381")
    assert reaped("gcsfs-ci-ssb-hns_rcu_warm-62b31d50-load-gpt2-dcp-5782f6cc")
    assert not reaped("gcsfs-ci-ssb-run-results")
    assert not reaped("gcsfs-ci-ssb-models")


def _run_step_with_fake_gcloud(tmp_path, step_id, build_vars, gcloud_body=""):
    """Runs a cloud-sdk step against a fake gcloud (and a no-op sleep).

    The step must succeed. Returns the gcloud calls in order.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "build_vars.env").write_text(
        "".join(f"export {k}={v}\n" for k, v in build_vars.items())
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "gcloud_calls"
    calls.touch()
    (bin_dir / "gcloud").write_text(
        f'#!/bin/bash\nGCLOUD_CALLS={calls}\necho "$*" >> "$GCLOUD_CALLS"\n'
        f"{gcloud_body}\n"
    )
    (bin_dir / "gcloud").chmod(0o755)
    (bin_dir / "sleep").write_text("#!/bin/sh\n")
    (bin_dir / "sleep").chmod(0o755)
    script = (
        _cloudbuild_step_script(step_id)
        .replace("$$", "$")
        .replace("/workspace/", f"{workspace}/")
    )
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        # Cloud Build substitutions, which bash sees as plain variables here.
        "PROJECT_ID": "proj",
        "_INFRA_PREFIX": "gcsfs-ci-ssb",
    }
    proc = subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not (workspace / "FAILED").exists(), proc.stdout + proc.stderr
    return calls.read_text().splitlines()


_LEAKED_RCU_BUCKET = "gcsfs-ci-ssb-hns_rcu_cold-62b31d50-read-hf-x-a2bbe381"
# A bucket listing line (as `gcloud storage ls` and `buckets list` print it) and a
# running cache on it.
_FAKE_RCU_GCLOUD = f"""
case "$*" in
  "storage ls"*) echo "gs://{_LEAKED_RCU_BUCKET}/";;
  "storage buckets list"*) echo "gs://{_LEAKED_RCU_BUCKET}/ 2026-01-01T00:00:00+00:00";;
  "alpha storage buckets rapid-caches list"*)
    printf '{_LEAKED_RCU_BUCKET}/us-central1-b\\trunning\\n';;
esac
"""


@pytest.mark.parametrize("step_id", ["delete-buckets", "cleanup-leaked-resources"])
def test_cloudbuild_disables_rcu_caches_before_removing_their_bucket(tmp_path, step_id):
    calls = _run_step_with_fake_gcloud(
        tmp_path,
        step_id,
        {
            "BUCKET_PREFIX": "gcsfs-ci-ssb-hns_rcu_cold-62b31d50",
            "RESULTS_BUCKET": "gcsfs-ci-ssb-run-results",
        },
        _FAKE_RCU_GCLOUD,
    )
    disables = [
        i
        for i, c in enumerate(calls)
        if c.startswith(
            f"alpha storage buckets rapid-caches disable {_LEAKED_RCU_BUCKET}/us-central1-b"
        )
    ]
    removals = [
        i
        for i, c in enumerate(calls)
        if c.startswith(f"storage rm --recursive gs://{_LEAKED_RCU_BUCKET}")
        or c.startswith(f"storage buckets delete gs://{_LEAKED_RCU_BUCKET}")
    ]
    assert len(disables) == 1, calls
    assert removals and disables[0] < min(removals), calls


def test_cloudbuild_run_source_defaults_to_manual_and_rejects_unknown_values(tmp_path):
    cb = yaml.safe_load(_cloudbuild_yaml())
    assert cb["substitutions"]["_RUN_SOURCE"] == "manual"
    (init_step,) = [s for s in cb["steps"] if s["id"] == "init-variables"]
    assert "_RUN_SOURCE=${_RUN_SOURCE}" in init_step["env"]

    exports, err = _init_variables(tmp_path)
    assert exports is not None, err
    assert exports["RUN_SOURCE"] == "manual"

    exports, err = _init_variables(tmp_path, _RUN_SOURCE="scheduled")
    assert exports is not None, err
    assert exports["RUN_SOURCE"] == "scheduled"

    exports, err = _init_variables(tmp_path, _RUN_SOURCE="bogus")
    assert exports is None
    assert "unknown _RUN_SOURCE" in err


@pytest.mark.parametrize(
    "mode, run_source, root",
    [
        ("ci", "manual", "subsystembenchmarks-ci"),
        ("ci", "scheduled", "subsystembenchmarks-ci"),
        ("nightly", "manual", "subsystembenchmarks-manual"),
        ("nightly", None, "subsystembenchmarks-manual"),
        ("nightly", "scheduled", "subsystembenchmarks"),
    ],
)
def test_upload_results_keeps_ci_and_manual_artifacts_out_of_bigquery_ingestion(
    tmp_path, mode, run_source, root
):
    # The ingestion external table reads gs://<prefix>-run-results/subsystembenchmarks/*.csv.
    home = tmp_path / "home"
    (home / "gcsfs/gcsfs/tests/perf/subsystembenchmarks/__run__/ci").mkdir(parents=True)
    run_source_line = f"export RUN_SOURCE={run_source}\n" if run_source else ""
    (home / "ssb_cloudbuild.env").write_text(
        f"export MODE={mode}\n{run_source_line}export RESULTS_BUCKET=b-run-results\n"
        "export BRANCH_NAME=main\nexport RUN_ID=build-1\n"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "gcloud_calls"
    (bin_dir / "gcloud").write_text(f'#!/bin/sh\necho "$@" >> {calls}\n')
    (bin_dir / "gcloud").chmod(0o755)
    script = os.path.join(
        _REPO_ROOT, "cloudbuild", "subsystembenchmarks", "scripts", "upload-results.sh"
    )
    env = {"HOME": str(home), "PATH": f"{bin_dir}:{os.environ['PATH']}"}

    subprocess.run(["bash", script], env=env, check=True, capture_output=True)

    dest = calls.read_text().split()[-1]
    assert re.fullmatch(
        rf"gs://b-run-results/{root}/branch=main/\d{{8}}/build-1/", dest
    )
    schema_path = os.path.join(
        _REPO_ROOT,
        "cloudbuild",
        "subsystembenchmarks",
        "subsystembenchmarks_schema.json",
    )
    with open(schema_path) as f:
        schema_uri = json.load(f)["sourceUris"][0].replace("@INFRA_PREFIX@", "b")
    glob_re = re.compile("^" + re.escape(schema_uri).replace(r"\*", ".*") + "$")
    sample_csv = f"{dest}20261124-000000/results.csv"
    assert bool(glob_re.match(sample_csv)) is (
        mode == "nightly" and run_source == "scheduled"
    )


def test_cloudbuild_default_model_id_is_empty():
    subs = yaml.safe_load(_cloudbuild_yaml())["substitutions"]
    assert subs["_MODEL_ID"] == ""


def test_setup_stages_model_for_legacy_checkpoint_groups_only(tmp_path):
    setup_path = os.path.join(
        _REPO_ROOT, "cloudbuild", "subsystembenchmarks", "scripts", "setup.sh"
    )
    subprocess.run(["bash", "-n", setup_path], check=True)
    with open(setup_path) as f:
        setup_text = f.read()

    stage_block = setup_text.split(
        '-r "gcsfs/tests/perf/subsystembenchmarks/$GROUP/requirements.txt" >/dev/null\n',
        1,
    )[1].split('\nread -r -a REQUIREMENT_SPECS <<< "$REQUIREMENTS_OVERRIDE"', 1)[0]

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "gcloud_calls"
    (bin_dir / "curl").write_text(
        "#!/bin/sh\ntouch google-cloud-cli-linux-x86_64.tar.gz\n"
    )
    (bin_dir / "curl").chmod(0o755)
    (bin_dir / "tar").write_text(
        "#!/bin/sh\n"
        "mkdir -p google-cloud-sdk/bin\n"
        f'printf "#!/bin/sh\\necho \\"\\$@\\" >> {calls}\\n" > google-cloud-sdk/bin/gcloud\n'
        "chmod 0755 google-cloud-sdk/bin/gcloud\n"
    )
    (bin_dir / "tar").chmod(0o755)

    py_bin = os.path.dirname(sys.executable)
    env_path = f"{bin_dir}:{py_bin}:{os.environ['PATH']}"

    def run_stage(group: str, model_id: str) -> tuple[list[str], str]:
        calls.write_text("")
        fake_tmp = tmp_path / f"tmp-{len(list(tmp_path.iterdir()))}"
        fake_tmp.mkdir()
        script = (
            "set -euo pipefail\n"
            + stage_block.replace("/tmp", str(fake_tmp))
            + '\nprintf "FINAL_MODEL_ID=%s\\n" "${MODEL_ID:-}"\n'
        )
        proc = subprocess.run(
            ["bash", "-c", script],
            cwd=_REPO_ROOT,
            env={"PATH": env_path, "GROUP": group, "MODEL_ID": model_id},
            capture_output=True,
            text=True,
            check=True,
        )
        final_mid = re.findall(r"^FINAL_MODEL_ID=(.*)$", proc.stdout, re.M)[-1]
        return calls.read_text().splitlines(), final_mid

    # 1. Legacy checkpointing group with empty MODEL_ID stages common.model_id without mutating MODEL_ID.
    pl_calls, pl_mid = run_stage("checkpointing/pytorch_lightning", "")
    assert len(pl_calls) == 1
    assert pl_calls[0].startswith(
        "storage cp -r gs://huggingface-model-weights/Llama-3.1-8B "
    )
    assert pl_mid == ""

    # 2. Legacy checkpointing group with explicit MODEL_ID override stages the override.
    ray_calls, ray_mid = run_stage("checkpointing/ray_pytorch", "gs://custom/model/")
    assert len(ray_calls) == 1
    assert ray_calls[0].startswith("storage cp -r gs://custom/model ")
    assert ray_mid == "gs://custom/model/"

    # 3. DCP checkpointing groups stage via gcsfs in Python and never install standalone gcloud.
    for dcp_group in ("checkpointing/pytorch", "checkpointing/pytorch_load"):
        dcp_calls, _ = run_stage(dcp_group, "gs://custom/model")
        assert dcp_calls == []


def test_group_requirements_exclude_torch_pin_and_cpu_requirements_pins_torch():
    ssb = os.path.join(_REPO_ROOT, "gcsfs", "tests", "perf", "subsystembenchmarks")
    cpu_req = os.path.join(ssb, "requirements-cpu.txt")
    assert os.path.isfile(cpu_req)
    assert "torch==2.15.0" in open(cpu_req).read().splitlines()

    req_files = glob.glob(os.path.join(ssb, "*", "*", "requirements*.txt"))
    assert req_files
    for path in req_files:
        lines = [
            line.strip().lower()
            for line in open(path).read().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        assert not any(re.match(r"^torch\b", line) for line in lines), path


def test_setup_and_run_ci_keep_main_install_order():
    # setup.sh (main): editable gcsfs first, then torch pin + group requirements.
    setup_text = open(
        os.path.join(
            _REPO_ROOT, "cloudbuild", "subsystembenchmarks", "scripts", "setup.sh"
        )
    ).read()
    editable = setup_text.index("pip install -e .")
    assert editable < setup_text.index("requirements-cpu.txt")
    assert editable < setup_text.index("$GROUP/requirements.txt")

    ci_text = open(
        os.path.join(
            _REPO_ROOT, "cloudbuild", "subsystembenchmarks", "scripts", "run-ci.sh"
        )
    ).read()
    # run-ci.sh (main): framework requirements (with the torch pin) first, then
    # upstream libraries and editable gcsfs last.
    assert ci_text.index('-r "$SSB/requirements-cpu.txt"') < ci_text.index(
        "install --quiet -e ."
    )


_PYTORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"


def test_run_ci_preinstalls_cpu_torch_without_affecting_nightly_setup():
    ci_text = open(_RUN_CI).read()
    cpu_preinstall = f'install --quiet --index-url {_PYTORCH_CPU_INDEX} -r "$SSB/requirements-cpu.txt"'
    combined_install = 'install --quiet -r "$SSB/requirements-cpu.txt" -r "$SSB/$group/requirements.txt"'
    assert cpu_preinstall in ci_text
    assert ci_text.index(cpu_preinstall) < ci_text.index(combined_install)

    # Nightly setup.sh can run on GPU VMs and must not force the CPU wheel index.
    setup_text = open(
        os.path.join(
            _REPO_ROOT, "cloudbuild", "subsystembenchmarks", "scripts", "setup.sh"
        )
    ).read()
    assert _PYTORCH_CPU_INDEX not in setup_text


# --- GitHub Actions CI workflow (.github/workflows/ci.yml) ---------------------------

_GITHUB_CI = os.path.join(_REPO_ROOT, ".github", "workflows", "ci.yml")


def _github_ci_job(job_name):
    with open(_GITHUB_CI) as f:
        workflow = yaml.safe_load(f)
    return workflow["jobs"][job_name]


def _expected_ci_requirements():
    ssb_rel = "gcsfs/tests/perf/subsystembenchmarks"
    expected = {f"{ssb_rel}/requirements-cpu.txt"}
    common_req = f"{ssb_rel}/checkpointing/pytorch/requirements-common.txt"
    if os.path.isfile(os.path.join(_REPO_ROOT, common_req)):
        expected.add(common_req)
    for group in run.discover_groups():
        expected.add(f"{ssb_rel}/{group}/requirements.txt")
    return expected


def _run_ci_install_with_fake_pip(install_script, tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    calls_file = tmp_path / "pip_calls.jsonl"
    calls_file.write_text("")

    fake_python = bin_dir / "python"
    fake_python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        'with open(os.environ["PIP_CALLS"], "a") as f:\n'
        '    f.write(json.dumps(sys.argv[1:]) + "\\n")\n'
    )
    fake_python.chmod(0o755)
    fake_pip = bin_dir / "pip"
    fake_pip.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        'with open(os.environ["PIP_CALLS"], "a") as f:\n'
        '    f.write(json.dumps(["-m", "pip", *sys.argv[1:]]) + "\\n")\n'
    )
    fake_pip.chmod(0o755)

    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "PIP_CALLS": str(calls_file),
    }
    subprocess.run(
        ["bash", "-eo", "pipefail", "-c", install_script],
        cwd=_REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return [json.loads(line) for line in calls_file.read_text().splitlines()]


def test_ci_installs_every_group_requirements(tmp_path):
    job = _github_ci_job("subsystembenchmark-unit-tests")
    steps = job["steps"]
    expected = _expected_ci_requirements()
    group_glob = "gcsfs/tests/perf/subsystembenchmarks/*/*/requirements.txt"

    # 1. cache-dependency-path covers every expected requirements file via the group glob.
    (setup_py_step,) = [
        s for s in steps if str(s.get("uses", "")).startswith("actions/setup-python@")
    ]
    cache_patterns = [
        line.strip()
        for line in setup_py_step["with"]["cache-dependency-path"].splitlines()
        if line.strip()
    ]
    assert group_glob in cache_patterns
    cached_paths = {
        os.path.relpath(match, _REPO_ROOT).replace(os.sep, "/")
        for pattern in cache_patterns
        for match in glob.glob(os.path.join(_REPO_ROOT, pattern))
        if os.path.isfile(match)
    }
    assert expected <= cached_paths, sorted(expected - cached_paths)

    # 2. Install step uses the group glob, is valid bash, installs every requirements file,
    # and runs `pip install -e .` after all requirements.
    (install_step,) = [s for s in steps if "pip install" in str(s.get("run", ""))]
    install_script = install_step["run"]
    assert group_glob in install_script
    subprocess.run(["bash", "-n"], input=install_script, text=True, check=True)

    pip_calls = _run_ci_install_with_fake_pip(install_script, tmp_path)

    install_items = []
    for argv in pip_calls:
        if argv[:3] != ["-m", "pip", "install"]:
            continue
        i = 3
        while i < len(argv):
            tok = argv[i]
            if tok in ("-r", "--requirement", "-e", "--editable") and i + 1 < len(argv):
                flag = "-r" if tok in ("-r", "--requirement") else "-e"
                install_items.append((flag, argv[i + 1]))
                i += 2
            else:
                i += 1

    req_indices = {
        os.path.normpath(val).replace(os.sep, "/"): idx
        for idx, (flag, val) in enumerate(install_items)
        if flag == "-r"
    }
    missing = sorted(expected - set(req_indices))
    assert not missing, f"CI install step missing requirements: {missing}"

    editable_indices = [
        idx
        for idx, (flag, val) in enumerate(install_items)
        if flag == "-e" and val == "."
    ]
    assert (
        editable_indices
    ), f"CI install step never ran `pip install -e .`: {install_items}"
    first_editable = min(editable_indices)
    last_req = max(req_indices[path] for path in expected)
    assert first_editable > last_req, (
        "`pip install -e .` must run after all requirements files "
        f"(editable idx={first_editable}, last req idx={last_req})"
    )


def test_ci_preinstalls_cpu_torch_and_guards_against_cuda(tmp_path):
    job = _github_ci_job("subsystembenchmark-unit-tests")
    steps = job["steps"]

    (setup_py_step,) = [
        s for s in steps if str(s.get("uses", "")).startswith("actions/setup-python@")
    ]
    cache_patterns = [
        line.strip()
        for line in setup_py_step["with"]["cache-dependency-path"].splitlines()
        if line.strip()
    ]
    assert ".github/workflows/ci.yml" in cache_patterns

    install_idx, install_step = next(
        (i, s) for i, s in enumerate(steps) if "pip install" in str(s.get("run", ""))
    )
    pip_calls = [
        argv
        for argv in _run_ci_install_with_fake_pip(install_step["run"], tmp_path)
        if argv[:3] == ["-m", "pip", "install"]
    ]
    assert len(pip_calls) >= 3, pip_calls

    # First pip install pulls only requirements-cpu.txt from PyTorch's CPU index.
    cpu_call = pip_calls[0]
    assert "--index-url" in cpu_call
    assert cpu_call[cpu_call.index("--index-url") + 1] == _PYTORCH_CPU_INDEX
    assert "gcsfs/tests/perf/subsystembenchmarks/requirements-cpu.txt" in cpu_call

    # Subsequent PyPI installs must not override the index so non-torch wheels stay on PyPI.
    for later_call in pip_calls[1:]:
        assert "--index-url" not in later_call
        assert "--extra-index-url" not in later_call

    # A post-install step fails fast if a CUDA wheel ever slips in.
    guard_steps = [
        s
        for s in steps[install_idx + 1 :]
        if "torch.version.cuda is None" in str(s.get("run", ""))
    ]
    assert guard_steps, "missing post-install CPU-only torch verification step"


def _parse_pytest_shard_argv(argv):
    targets = set()
    ignores = set()
    k_expr = None
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--ignore":
            ignores.add(argv[i + 1].rstrip("/"))
            i += 2
        elif tok.startswith("--ignore="):
            ignores.add(tok.split("=", 1)[1].rstrip("/"))
            i += 1
        elif tok == "-k":
            assert k_expr is None, f"multiple -k flags in {argv}"
            k_expr = argv[i + 1]
            i += 2
        elif tok.startswith("-k="):
            assert k_expr is None, f"multiple -k flags in {argv}"
            k_expr = tok.split("=", 1)[1]
            i += 1
        elif tok.startswith("-"):
            i += 1
        else:
            targets.add(tok.rstrip("/"))
            i += 1
    return targets, ignores, k_expr


def test_ci_runs_common_and_subsystem_tests(tmp_path):
    job = _github_ci_job("subsystembenchmark-unit-tests")
    shards = job["strategy"]["matrix"]["shard"]
    assert shards and len(shards) == len(set(shards)), f"invalid shards: {shards}"

    (pytest_step,) = [s for s in job["steps"] if "pytest" in str(s.get("run", ""))]
    assert pytest_step.get("env", {}).get("SHARD") == "${{ matrix.shard }}"
    run_script = pytest_step["run"]
    subprocess.run(["bash", "-n"], input=run_script, text=True, check=True)

    # Static 1:1 check between matrix.shard entries and bash case labels.
    case_labels = re.findall(r"^\s*([A-Za-z0-9_.-]+)\)\s*$", run_script, re.M)
    assert len(case_labels) == len(set(case_labels)), case_labels
    assert set(case_labels) == set(
        shards
    ), f"case labels {sorted(case_labels)} != matrix shards {sorted(shards)}"

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls_file = tmp_path / "pytest_calls.jsonl"
    fake_pytest = bin_dir / "pytest"
    fake_pytest.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        'with open(os.environ["PYTEST_CALLS"], "a") as f:\n'
        '    f.write(json.dumps(sys.argv[1:]) + "\\n")\n'
    )
    fake_pytest.chmod(0o755)
    base_env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "PYTEST_CALLS": str(calls_file),
    }

    # Unknown shard must fail rather than exit 0 without running tests.
    bad_proc = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", run_script],
        cwd=_REPO_ROOT,
        env={**base_env, "SHARD": "__unknown_shard__"},
        capture_output=True,
        text=True,
    )
    assert bad_proc.returncode != 0

    parsed = []
    for shard in shards:
        calls_file.write_text("")
        subprocess.run(
            ["bash", "-eo", "pipefail", "-c", run_script],
            cwd=_REPO_ROOT,
            env={**base_env, "SHARD": shard},
            check=True,
            capture_output=True,
            text=True,
        )
        shard_calls = [
            json.loads(line) for line in calls_file.read_text().splitlines() if line
        ]
        assert shard_calls, f"shard {shard!r} did not invoke pytest"
        for argv in shard_calls:
            assert (
                "--run-benchmarks-infra" in argv
            ), f"shard {shard!r} missing --run-benchmarks-infra: {argv}"
            targets, ignores, k_expr = _parse_pytest_shard_argv(argv)
            assert targets, f"shard {shard!r} has no test targets: {argv}"
            for path in targets | ignores:
                assert os.path.exists(
                    os.path.join(_REPO_ROOT, path)
                ), f"shard {shard!r} references missing path: {path}"
            assert not any(
                t == ig or t.startswith(f"{ig}/") for t in targets for ig in ignores
            ), f"shard {shard!r} ignores its own target: {targets} vs {ignores}"
            parsed.append((shard, targets, ignores, k_expr))

    all_targets = {t for _, targets, _, _ in parsed for t in targets}
    all_ignores = {ig for _, _, ignores, _ in parsed for ig in ignores}
    assert "gcsfs/tests/perf/_common" in all_targets
    assert "gcsfs/tests/perf/subsystembenchmarks" in all_targets
    assert (
        all_ignores <= all_targets
    ), f"ignored paths not covered by any shard: {sorted(all_ignores - all_targets)}"

    # Every -k filtered (targets, ignores) group must have an exact `not <expr>` sibling.
    by_scope = {}
    for _, targets, ignores, k_expr in parsed:
        key = (tuple(sorted(targets)), tuple(sorted(ignores)))
        by_scope.setdefault(key, []).append(k_expr)
    for scope, k_exprs in by_scope.items():
        if None in k_exprs:
            continue
        positives = {k for k in k_exprs if not k.startswith("not ")}
        negatives = {k[4:] for k in k_exprs if k.startswith("not ")}
        assert (
            positives and positives == negatives
        ), f"incomplete -k complement for {scope}: {k_exprs}"
        for expr in positives:
            assert not re.search(
                r"\b(and|or)\b", expr
            ), f"compound -k expression needs explicit parentheses: {expr!r}"
