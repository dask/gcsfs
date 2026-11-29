import os
import re
import subprocess
import time
from datetime import datetime, timedelta, timezone

import pytest

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..")
)
_SCRIPTS_DIR = os.path.join(_REPO_ROOT, "cloudbuild", "subsystembenchmarks", "scripts")
_CLOUDBUILD_YAML = os.path.join(
    _REPO_ROOT,
    "cloudbuild",
    "subsystembenchmarks",
    "subsystembenchmarks-cloudbuild.yaml",
)
_GOLDEN_YAML = os.path.join(
    os.path.dirname(__file__), "fixtures", "cloudbuild_cpu_golden.yaml"
)
_CLOUD_SDK = "gcr.io/google.com/cloudsdktool/cloud-sdk"
_CPU_GUARD = (
    'if [ "${_ACCELERATOR}" != "cpu" ]; then '
    'echo "Skipping: _ACCELERATOR=${_ACCELERATOR}"; exit 0; fi'
)
_GKE_GUARD = (
    'if [ "${_ACCELERATOR}" = "cpu" ]; then echo "Skipping: CPU run"; exit 0; fi'
)
_GKE_STEPS = ("cleanup-leaked-gke", "run-subsystembenchmarks-gke", "cleanup-gke")

# A helm stub that satisfies the shared install_helm (already the pinned v4.3.2)
# and logs every other call.
_HELM_STUB = """#!/usr/bin/env bash
if [[ "$1" == "version" ]]; then echo v4.3.2; exit 0; fi
echo "$@" >> "{log}"
exit "${{STUB_HELM_RC:-0}}"
"""


def _load_yaml(path):
    import yaml

    with open(path) as f:
        return yaml.safe_load(f)


def _write_exe(path, text):
    path.write_text(text)
    path.chmod(0o755)
    return path


def _bin_dir(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    return bin_dir


def _base_gke_vars(**overrides):
    values = {
        "ACCELERATOR": "tpu",
        "BUILD_START_EPOCH": str(int(time.time()) - 600),
        "GKE_CLUSTER": "my-tpu-cls",
        "GKE_CLUSTER_PROJECT": "my-tpu-proj",
        "GKE_CLUSTER_LOCATION": "us-central1",
        "GKE_NAMESPACE": "custom-ns",
        "GKE_QUEUE": "",
        "GKE_SERVICE_ACCOUNT": "ssb-ksa",
        "TPU_PRIORITY": "low",
        "TPU_DURATION": "180",
        "TPU_PLACEMENT_POLICY": "",
        "MAX_CASES_PER_RELEASE": "",
        "GCSFS_REPO": "https://github.com/fsspec/gcsfs.git",
        "INFRA_PREFIX": "my-pref",
    }
    values.update(overrides)
    return "".join(f"export {k}='{v}'\n" for k, v in values.items())


def _base_build_vars(**overrides):
    values = {
        "BRANCH_NAME": "main",
        "RUN_ID": "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0",
        "COMMIT_SHA": "deadbeef1234",
        "GROUP": "checkpointing/pytorch_save",
        "BUCKET_TYPE": "regional",
        "PROJECT_ID": "my-bucket-proj",
        "REGION": "us-central1",
        "ZONE": "us-central1-c",
        "BUCKET_PREFIX": "my-pref-regional-0f1e2d3c",
        "RESULTS_BUCKET": "my-pref-run-results",
        "REQUIREMENTS_OVERRIDE": "",
        "SWEEP_AXES": "",
        "FILTER": "",
        "MODEL_ID": "",
    }
    values.update(overrides)
    return "".join(f"export {k}='{v}'\n" for k, v in values.items())


# --------------------------------------------------------------------------
# init-gke-variables.sh
# --------------------------------------------------------------------------


def test_init_gke_variables_writes_quoted_env(tmp_path):
    out_file = tmp_path / "gke_vars.env"
    env = dict(
        os.environ,
        _ACCELERATOR="tpu",
        _MODE="nightly",
        _HF_TOKEN="",
        _ZONE="us-central1-c",
        _BUCKET_TYPE="regional",
        _GROUP="checkpointing/pytorch_save",
        COMMIT_SHA="abcdef1234567890",
        _INFRA_PREFIX="my prefix",
        _GKE_CLUSTER="my-tpu-cluster",
        _GKE_CLUSTER_PROJECT="my-cluster-project",
        _GKE_CLUSTER_LOCATION="us-central1",
        _GKE_NAMESPACE="",
        _GKE_QUEUE="",
        _GKE_SERVICE_ACCOUNT="ssb-ksa",
        _TPU_PRIORITY="low",
        _TPU_DURATION="120",
        _TPU_PLACEMENT_POLICY="",
        _MAX_CASES_PER_RELEASE="",
        _GCSFS_REPO="https://github.com/fsspec/gcsfs.git",
    )
    before = int(time.time())
    proc = subprocess.run(
        ["bash", os.path.join(_SCRIPTS_DIR, "init-gke-variables.sh"), str(out_file)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    check = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{out_file}" && printf "%s|" "$ACCELERATOR" "$GKE_NAMESPACE" '
            '"$GKE_CLUSTER" "$GKE_SERVICE_ACCOUNT" "$TPU_DURATION" "$INFRA_PREFIX" '
            '"$BUILD_START_EPOCH"',
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    *values, start = check.stdout.rstrip("|").split("|")
    assert values == ["tpu", "default", "my-tpu-cluster", "ssb-ksa", "120", "my prefix"]
    assert before <= int(start) <= time.time()
    text = out_file.read_text()
    for removed in ("GKE_ENDPOINT", "GKE_DEADLINE_SECONDS", "MAX_CONCURRENT"):
        assert removed not in text


def _init_step_runner(tmp_path):
    cfg = _load_yaml(_CLOUDBUILD_YAML)
    step = {s["id"]: s for s in cfg["steps"]}["init-gke-variables"]
    bin_dir = _bin_dir(tmp_path)
    gcloud_log = tmp_path / "gcloud.log"
    _write_exe(
        bin_dir / "gcloud",
        f'#!/usr/bin/env bash\necho "$@" >> "{gcloud_log}"\n'
        'echo "${STUB_LOCATIONS:-us-central1-a;us-central1-c}"\n',
    )

    def run_step(overrides):
        subs = dict(cfg["substitutions"])
        subs.update(
            {
                "COMMIT_SHA": "abcdef1234567890",
                "_INFRA_PREFIX": "my-prefix",
                "_ZONE": "us-central1-c",
                "_GKE_CLUSTER": "my-cluster",
                "_GKE_CLUSTER_PROJECT": "my-cluster-proj",
                "_GKE_CLUSTER_LOCATION": "us-central1",
                "_GKE_SERVICE_ACCOUNT": "ssb-ksa",
            }
        )
        stub_locations = overrides.pop("STUB_LOCATIONS", None)
        subs.update(overrides)

        def render(text):
            for k, v in subs.items():
                text = text.replace(f"${{{k}}}", str(v))
            return text.replace("$$", "$")

        env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}")
        if stub_locations is not None:
            env["STUB_LOCATIONS"] = stub_locations
        for item in step.get("env", []):
            k, v = item.split("=", 1)
            env[k] = render(v)
        out_path = tmp_path / "gke_vars.env"
        script = render(step["args"][-1]).replace(
            "/workspace/gke_vars.env", str(out_path)
        )
        return subprocess.run(
            ["bash", "-c", script],
            cwd=_REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
        )

    return run_step, gcloud_log


def test_init_gke_variables_step_accepts_valid_configurations(tmp_path):
    run_step, gcloud_log = _init_step_runner(tmp_path)
    cpu = run_step(
        {
            "_ACCELERATOR": "cpu",
            "_GKE_CLUSTER": "",
            "_GKE_CLUSTER_PROJECT": "",
            "_GKE_CLUSTER_LOCATION": "",
            "_GKE_SERVICE_ACCOUNT": "",
            "COMMIT_SHA": "",
            "_BUCKET_TYPE": "zonal",
        }
    )
    assert cpu.returncode == 0, cpu.stdout + cpu.stderr
    gpu = run_step({"_ACCELERATOR": "gpu", "_GKE_SERVICE_ACCOUNT": ""})
    assert gpu.returncode == 0, gpu.stdout + gpu.stderr
    assert not gcloud_log.exists()  # regional buckets need no zone lookup

    zonal = run_step({"_ACCELERATOR": "tpu", "_BUCKET_TYPE": "zonal"})
    assert zonal.returncode == 0, zonal.stdout + zonal.stderr
    assert gcloud_log.read_text().split() == [
        "container",
        "clusters",
        "describe",
        "my-cluster",
        "--project",
        "my-cluster-proj",
        "--location",
        "us-central1",
        "--format=value(locations)",
    ]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"_ACCELERATOR": ""}, "unknown _ACCELERATOR"),
        ({"_ACCELERATOR": "xpu"}, "unknown _ACCELERATOR"),
        ({"_ACCELERATOR": "gpu", "_GKE_CLUSTER": ""}, "_GKE_CLUSTER is required"),
        ({"_ACCELERATOR": "gpu", "_GKE_CLUSTER_PROJECT": ""}, "_GKE_CLUSTER_PROJECT"),
        ({"_ACCELERATOR": "gpu", "_GKE_CLUSTER_LOCATION": ""}, "_GKE_CLUSTER_LOCATI"),
        ({"_ACCELERATOR": "gpu", "_MODE": "ci"}, "only supports _MODE=nightly"),
        ({"_ACCELERATOR": "gpu", "_HF_TOKEN": "hf_secret"}, "_HF_TOKEN must be empty"),
        ({"_ACCELERATOR": "gpu", "COMMIT_SHA": ""}, "COMMIT_SHA must be non-empty"),
        ({"_ACCELERATOR": "tpu", "_GKE_SERVICE_ACCOUNT": ""}, "_GKE_SERVICE_ACCOUNT"),
        ({"_ACCELERATOR": "tpu", "_TPU_PRIORITY": "high"}, "_TPU_PRIORITY"),
        ({"_ACCELERATOR": "tpu", "_TPU_DURATION": "0"}, "_TPU_DURATION"),
        (
            {"_ACCELERATOR": "tpu", "_GROUP": "checkpointing/pytorch_lightning"},
            "not supported on TPU",
        ),
        ({"_ACCELERATOR": "gpu", "_MAX_CASES_PER_RELEASE": "x"}, "_MAX_CASES"),
        (
            {"_ACCELERATOR": "gpu", "_ZONE": "us-east1-b"},
            "does not match _GKE_CLUSTER_LOCATION",
        ),
        (
            {
                "_ACCELERATOR": "tpu",
                "_BUCKET_TYPE": "standard_rcu_warm",
                "STUB_LOCATIONS": "us-central1-a;us-central1-b",
            },
            "is not a node location of my-cluster",
        ),
        ({"_ACCELERATOR": "gpu", "_BUCKET_TYPE": "zonal", "_ZONE": ""}, "_ZONE is"),
    ],
)
def test_init_gke_variables_step_rejects_misconfiguration(tmp_path, overrides, message):
    run_step, _ = _init_step_runner(tmp_path)
    res = run_step(dict(overrides))
    assert res.returncode != 0, f"expected failure for {overrides}"
    assert message in res.stderr


# --------------------------------------------------------------------------
# gke-credentials.sh
# --------------------------------------------------------------------------


def test_gke_credentials_always_uses_dns_endpoint(tmp_path):
    script = os.path.join(_SCRIPTS_DIR, "gke-credentials.sh")
    bin_dir = _bin_dir(tmp_path)
    gcloud_log = tmp_path / "gcloud.log"
    _write_exe(
        bin_dir / "gcloud", f'#!/usr/bin/env bash\necho "$@" >> "{gcloud_log}"\n'
    )
    kubeconfig = tmp_path / "kubeconfig"
    kubeconfig.write_text("apiVersion: v1\n")
    env = dict(
        os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", KUBECONFIG=str(kubeconfig)
    )
    proc = subprocess.run(
        ["bash", script, "my-cls", "my-proj", "us-central1"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout == "gke_my-proj_us-central1_my-cls\n"
    assert gcloud_log.read_text() == (
        "container clusters get-credentials my-cls --project my-proj "
        "--location us-central1 --dns-endpoint\n"
    )
    bad = subprocess.run(
        ["bash", script, "my-cls", "my-proj", "us-central1", "dns"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 2


# --------------------------------------------------------------------------
# gke-cleanup.sh
# --------------------------------------------------------------------------


def _cleanup_env(tmp_path, rows):
    bin_dir = _bin_dir(tmp_path)
    kubectl_log = tmp_path / "kubectl.log"
    helm_log = tmp_path / "helm.log"
    _write_exe(
        bin_dir / "kubectl",
        f'#!/usr/bin/env bash\necho "$@" >> "{kubectl_log}"\n'
        f'[[ -z "${{STUB_KUBECTL_FAIL:-}}" ]] || {{ echo "error: denied" >&2; exit 1; }}\n'
        f"printf '{rows}'\n",
    )
    _write_exe(bin_dir / "helm", _HELM_STUB.format(log=helm_log))
    env = {k: v for k, v in os.environ.items() if k != "HELM_DRIVER"}
    env["PATH"] = f"{bin_dir}:{os.environ['PATH']}"
    return env, kubectl_log, helm_log


def _cleanup(env, *args):
    return subprocess.run(
        ["bash", os.path.join(_SCRIPTS_DIR, "gke-cleanup.sh"), *args],
        env=env,
        capture_output=True,
        text=True,
    )


def _ts(hours_ago):
    return (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def test_gke_cleanup_uninstalls_build_releases_in_the_foreground(tmp_path):
    env, kubectl_log, helm_log = _cleanup_env(
        tmp_path, f"ssb-wds-1n-aaaa\\t{_ts(1)}\\nssb-wds-2n-bbbb\\t{_ts(1)}\\n"
    )
    proc = _cleanup(
        env, "--kube-context", "ctx-1", "--namespace", "ns-1", "--build-id", "b-123"
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "-l gcsfs-ssb/build-id=b-123" in kubectl_log.read_text()
    assert helm_log.read_text().splitlines() == [
        f"uninstall {rel} --kube-context ctx-1 --namespace ns-1 "
        "--cascade foreground --wait --timeout 15m"
        for rel in ("ssb-wds-1n-aaaa", "ssb-wds-2n-bbbb")
    ]


def test_gke_cleanup_by_infra_prefix_skips_young_releases(tmp_path):
    env, _, helm_log = _cleanup_env(
        tmp_path, f"ssb-save-1n-old1\\t{_ts(12)}\\nssb-save-1n-new1\\t{_ts(1)}\\n"
    )
    proc = _cleanup(
        env,
        "--kube-context",
        "ctx-1",
        "--infra-prefix",
        "my-pref",
        "--older-than-hours",
        "10",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    calls = helm_log.read_text()
    assert "uninstall ssb-save-1n-old1 " in calls
    assert "ssb-save-1n-new1" not in calls


@pytest.mark.parametrize("hours", ["0", "abc", "-1", None])
def test_gke_cleanup_rejects_unsafe_age_threshold(tmp_path, hours):
    env, kubectl_log, helm_log = _cleanup_env(tmp_path, f"ssb-x-1n-aaaa\\t{_ts(1)}\\n")
    args = ["--kube-context", "ctx-1", "--infra-prefix", "my-pref"]
    if hours is not None:
        args += ["--older-than-hours", hours]
    proc = _cleanup(env, *args)
    assert proc.returncode == 2
    assert "--older-than-hours >= 1" in proc.stderr
    assert not kubectl_log.exists()
    assert not helm_log.exists()


def test_gke_cleanup_reports_failures(tmp_path):
    env, _, _ = _cleanup_env(tmp_path, f"ssb-wds-1n-aaaa\\t{_ts(1)}\\n")
    failed_uninstall = _cleanup(
        dict(env, STUB_HELM_RC="1"), "--kube-context", "c", "--build-id", "b"
    )
    assert failed_uninstall.returncode == 1
    assert "WARNING: helm uninstall ssb-wds-1n-aaaa failed" in failed_uninstall.stderr

    failed_list = _cleanup(
        dict(env, STUB_KUBECTL_FAIL="1"), "--kube-context", "c", "--build-id", "b"
    )
    assert failed_list.returncode != 0
    assert "error: denied" in failed_list.stderr


def test_gke_cleanup_defaults_helm_driver_to_configmap_and_allows_override(tmp_path):
    env, _, _ = _cleanup_env(tmp_path, f"ssb-wds-1n-aaaa\\t{_ts(1)}\\n")
    driver_log = tmp_path / "driver.log"
    _write_exe(
        tmp_path / "bin" / "helm",
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == "version" ]]; then echo v4.3.2; exit 0; fi\n'
        f'echo "$1:${{HELM_DRIVER:-<unset>}}" >> "{driver_log}"\n',
    )
    args = ("--kube-context", "ctx-1", "--build-id", "b-123")
    assert _cleanup(env, *args).returncode == 0
    assert driver_log.read_text().splitlines() == ["uninstall:configmap"]
    driver_log.unlink()
    assert _cleanup(dict(env, HELM_DRIVER="secret"), *args).returncode == 0
    assert driver_log.read_text().splitlines() == ["uninstall:secret"]


@pytest.mark.parametrize(
    ("args", "message"),
    [(["--unknown-flag"], "unknown option"), (["--build-id"], "requires a value")],
)
def test_gke_cleanup_rejects_bad_arguments(args, message):
    proc = subprocess.run(
        ["bash", os.path.join(_SCRIPTS_DIR, "gke-cleanup.sh"), *args],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert message in proc.stderr


# --------------------------------------------------------------------------
# gke-run.sh
# --------------------------------------------------------------------------


def _gke_run(tmp_path, gke_vars=None, build_vars=None, skip_venv=True, **extra):
    build_file = tmp_path / "build_vars.env"
    gke_file = tmp_path / "gke_vars.env"
    build_file.write_text(build_vars or _base_build_vars())
    gke_file.write_text(gke_vars or _base_gke_vars())
    bin_dir = _bin_dir(tmp_path)
    if not (bin_dir / "gcloud").exists():
        _write_exe(bin_dir / "gcloud", "#!/usr/bin/env bash\nexit 0\n")
    if not (bin_dir / "helm").exists():
        _write_exe(bin_dir / "helm", _HELM_STUB.format(log=tmp_path / "helm.log"))
    recorded = tmp_path / "run_gke_argv.txt"
    fake_run_gke = _write_exe(
        tmp_path / "fake_run_gke.sh",
        f'#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "{recorded}"\nexit 7\n',
    )
    env = {k: v for k, v in os.environ.items() if k != "SSB_SKIP_VENV_SETUP"}
    env.update(
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        SSB_BUILD_VARS=str(build_file),
        SSB_GKE_VARS=str(gke_file),
        SSB_RUN_GKE_SCRIPT=str(fake_run_gke),
    )
    if skip_venv:
        env["SSB_SKIP_VENV_SETUP"] = "1"
    env.update(extra)
    proc = subprocess.run(
        ["bash", os.path.join(_SCRIPTS_DIR, "gke-run.sh")],
        env=env,
        capture_output=True,
        text=True,
    )
    argv = recorded.read_text().splitlines() if recorded.exists() else None
    return proc, argv


def test_gke_run_maps_build_vars_to_run_gke(tmp_path):
    proc, argv = _gke_run(
        tmp_path,
        gke_vars=_base_gke_vars(
            TPU_PLACEMENT_POLICY="my-pp", MAX_CASES_PER_RELEASE="4", GKE_QUEUE="q"
        ),
        build_vars=_base_build_vars(
            REQUIREMENTS_OVERRIDE="gcsfs==2026.9.0", FILTER="fsdp"
        ),
    )
    assert proc.returncode == 7, proc.stdout + proc.stderr
    deadline_idx = argv.index("--deadline-seconds") + 1
    deadline = int(argv[deadline_idx])
    assert 16190 <= deadline <= 16200  # 18000 - 1200 reserve - 600 s elapsed
    argv[deadline_idx] = "<deadline>"
    assert argv == [
        "--accelerator",
        "tpu",
        "--kube-context",
        "gke_my-tpu-proj_us-central1_my-tpu-cls",
        "--namespace",
        "custom-ns",
        "--project",
        "my-bucket-proj",
        "--location",
        "us-central1",
        "--zone",
        "us-central1-c",
        "--group",
        "checkpointing/pytorch_save",
        "--bucket-type",
        "regional",
        "--bucket-prefix",
        "my-pref-regional-0f1e2d3c",
        "--results-uri",
        "gs://my-pref-run-results/subsystembenchmarks",
        "--branch",
        "main",
        "--run-id",
        "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0",
        "--repo",
        "https://github.com/fsspec/gcsfs.git",
        "--commit",
        "deadbeef1234",
        "--build-id",
        "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0",
        "--infra-prefix",
        "my-pref",
        "--require-amplification",
        "--priority",
        "low",
        "--duration",
        "180",
        "--deadline-seconds",
        "<deadline>",
        "--filter",
        "fsdp",
        "--requirements",
        "gcsfs==2026.9.0",
        "--queue-name",
        "q",
        "--service-account",
        "ssb-ksa",
        "--tpu-placement-policy",
        "my-pp",
        "--max-cases-per-release",
        "4",
    ]


def test_gke_run_omits_empty_optional_flags(tmp_path):
    proc, argv = _gke_run(
        tmp_path, gke_vars=_base_gke_vars(ACCELERATOR="gpu", GKE_SERVICE_ACCOUNT="")
    )
    assert proc.returncode == 7, proc.stdout + proc.stderr
    for omitted in (
        "--sweep-axes",
        "--model-id",
        "--queue-name",
        "--service-account",
        "--tpu-placement-policy",
        "--max-cases-per-release",
        "--max-concurrent",
    ):
        assert omitted not in argv


def test_gke_run_fails_when_the_build_has_no_time_left(tmp_path):
    proc, argv = _gke_run(
        tmp_path,
        gke_vars=_base_gke_vars(BUILD_START_EPOCH=str(int(time.time()) - 16900)),
    )
    assert proc.returncode == 1
    assert "no time left" in proc.stderr
    assert argv is None


def test_gke_run_uses_the_shared_checksum_verified_helm(tmp_path):
    bin_dir = _bin_dir(tmp_path)
    _write_exe(bin_dir / "helm", "#!/usr/bin/env bash\necho v3.0.0\n")
    _write_exe(
        bin_dir / "curl",
        "#!/usr/bin/env bash\n"
        'while [[ $# -gt 0 ]]; do [[ "$1" == "-o" ]] && out="$2"; shift; done\n'
        'echo corrupt > "$out"\n',
    )
    proc, argv = _gke_run(tmp_path)
    assert proc.returncode != 0
    assert "does not match the pinned SHA-256 checksum" in proc.stderr
    assert argv is None
    text = open(os.path.join(_SCRIPTS_DIR, "gke-run.sh")).read()
    assert "cloudbuild/macrobenchmarks/scripts/lib.sh" in text
    assert not os.path.exists(os.path.join(_SCRIPTS_DIR, "gke-tools.sh"))


def test_gke_run_timeout_matches_cloudbuild_timeout():
    text = open(os.path.join(_SCRIPTS_DIR, "gke-run.sh")).read()
    timeout = re.search(r"^BUILD_TIMEOUT_SECONDS=(\d+)$", text, re.M).group(1)
    assert _load_yaml(_CLOUDBUILD_YAML)["timeout"] == f"{timeout}s"


def test_gke_run_reinstalls_local_gcsfs_after_group_requirements(tmp_path):
    bin_dir = _bin_dir(tmp_path)
    pip_log = tmp_path / "pip.log"
    _write_exe(bin_dir / "pip", f'#!/usr/bin/env bash\necho "$@" >> "{pip_log}"\n')
    _write_exe(
        bin_dir / "python3",
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == "-m" && "$2" == "venv" ]]; then\n'
        '  mkdir -p "$3/bin"\n'
        f'  echo \'export PATH="{bin_dir}:$PATH"\' > "$3/bin/activate"\n'
        "fi\n",
    )
    proc, _ = _gke_run(
        tmp_path,
        build_vars=_base_build_vars(GROUP="dataloading/webdataset"),
        skip_venv=False,
        SSB_VENV_DIR=str(tmp_path / "venv"),
    )
    assert proc.returncode == 7, proc.stdout + proc.stderr
    calls = pip_log.read_text().splitlines()
    req_calls = [i for i, c in enumerate(calls) if c.startswith("install -r ")]
    editable = [i for i, c in enumerate(calls) if c == "install -e ."]
    assert len(req_calls) == 1 and len(editable) == 1, calls
    assert "requirements-cpu.txt" in calls[req_calls[0]]
    assert "dataloading/webdataset/requirements.txt" in calls[req_calls[0]]
    assert editable[0] > req_calls[0]


# --------------------------------------------------------------------------
# subsystembenchmarks-cloudbuild.yaml
# --------------------------------------------------------------------------

# Dependencies on the GKE steps are the only change allowed in CPU steps.
_ALLOWED_WAIT_FOR_ADDITIONS = {"init-gke-variables", "cleanup-gke"}
_CPU_ONLY_STEPS = {
    "generate-ssh-key",
    "create-vm",
    "run-subsystembenchmarks",
    "cleanup-ssh-key",
    "cleanup-vm",
}


def test_cpu_steps_match_golden():
    golden = _load_yaml(_GOLDEN_YAML)
    current = _load_yaml(_CLOUDBUILD_YAML)

    assert set(golden) == set(current)
    for key in golden:
        if key not in ("steps", "substitutions"):
            assert current[key] == golden[key], key
    for key, val in golden["substitutions"].items():
        assert current["substitutions"][key] == val, f"substitution {key} changed"

    golden_steps = {s["id"]: s for s in golden["steps"]}
    current_steps = {s["id"]: s for s in current["steps"]}
    current_order = [s["id"] for s in current["steps"] if s["id"] in golden_steps]
    assert current_order == [s["id"] for s in golden["steps"]]

    for step_id, g_step in golden_steps.items():
        c_step = current_steps[step_id]
        assert set(c_step) == set(g_step), step_id
        for field in ("name", "entrypoint", "env", "allowFailure"):
            assert c_step.get(field) == g_step.get(field), (step_id, field)
        c_wait = c_step.get("waitFor", [])
        assert [
            w for w in c_wait if w not in _ALLOWED_WAIT_FOR_ADDITIONS
        ] == g_step.get("waitFor", []), step_id
        assert c_step["args"][:-1] == g_step["args"][:-1], step_id
        body = g_step["args"][-1]
        if step_id in _CPU_ONLY_STEPS:
            body = f"{_CPU_GUARD}\n{body}"
        assert c_step["args"][-1] == body, f"step {step_id} body drifted"


def test_gke_substitutions():
    subs = _load_yaml(_CLOUDBUILD_YAML)["substitutions"]
    expected = {
        "_ACCELERATOR": "cpu",
        "_GKE_CLUSTER": "",
        "_GKE_CLUSTER_PROJECT": "",
        "_GKE_CLUSTER_LOCATION": "",
        "_GKE_NAMESPACE": "default",
        "_GKE_QUEUE": "",
        "_GKE_SERVICE_ACCOUNT": "",
        "_TPU_PRIORITY": "low",
        "_TPU_DURATION": "180",
        "_TPU_PLACEMENT_POLICY": "",
        "_MAX_CASES_PER_RELEASE": "",
        "_GCSFS_REPO": "https://github.com/fsspec/gcsfs.git",
    }
    golden = _load_yaml(_GOLDEN_YAML)["substitutions"]
    assert {k: v for k, v in subs.items() if k not in golden} == expected


def test_gke_steps_guarded_and_wired():
    steps = {s["id"]: s for s in _load_yaml(_CLOUDBUILD_YAML)["steps"]}

    init = steps["init-gke-variables"]
    assert init["waitFor"] == ["-"]
    assert not init.get("allowFailure")
    assert init["name"] == _CLOUD_SDK

    for gid in _GKE_STEPS:
        step = steps[gid]
        assert step["name"] == _CLOUD_SDK, gid
        body = step["args"][-1]
        assert body.startswith(_GKE_GUARD + "\n"), f"{gid} missing GKE guard"
        assert "export KUBECONFIG=/workspace/.kube/config" in body
        assert "gke-tools.sh" not in body
        assert "ssb-tools" not in body
    assert all(s["name"] != "python:3.12-slim" for s in steps.values())

    run_body = steps["run-subsystembenchmarks-gke"]["args"][-1]
    assert "apt-get install -y -qq --no-install-recommends python3-venv" in run_body
    assert run_body.index("python3-venv") < run_body.index("gke-run.sh")

    assert set(steps["cleanup-leaked-gke"]["waitFor"]) == {
        "init-variables",
        "init-gke-variables",
    }
    assert steps["cleanup-leaked-gke"].get("allowFailure") is True
    assert set(steps["run-subsystembenchmarks-gke"]["waitFor"]) == {
        "create-buckets",
        "cleanup-leaked-gke",
    }
    assert steps["run-subsystembenchmarks-gke"].get("allowFailure") is True
    assert steps["cleanup-gke"]["waitFor"] == ["run-subsystembenchmarks-gke"]
    assert "cleanup-gke" in steps["check-failure"]["waitFor"]
    assert "cleanup-gke" in steps["delete-buckets"]["waitFor"]
    for gated in ("cleanup-leaked-resources", "create-buckets", "create-vm"):
        assert "init-gke-variables" in steps[gated]["waitFor"], gated


def test_init_step_passes_every_validated_substitution():
    steps = {s["id"]: s for s in _load_yaml(_CLOUDBUILD_YAML)["steps"]}
    env_names = {e.split("=", 1)[0] for e in steps["init-gke-variables"]["env"]}
    script = open(os.path.join(_SCRIPTS_DIR, "init-gke-variables.sh")).read()
    used = set(re.findall(r"\$\{(_[A-Z_]+)", script)) | {"COMMIT_SHA"}
    used |= set(re.findall(r"\b(_GKE_[A-Z_]+)\b", script))
    assert used <= env_names, used - env_names


def test_no_internal_identifiers_in_yaml_and_readme():
    subs = _load_yaml(_CLOUDBUILD_YAML)["substitutions"]
    for key in (
        "_GKE_CLUSTER",
        "_GKE_CLUSTER_PROJECT",
        "_GKE_CLUSTER_LOCATION",
        "_GKE_QUEUE",
        "_GKE_SERVICE_ACCOUNT",
        "_TPU_PLACEMENT_POLICY",
    ):
        assert subs[key] == "", f"{key} must default to empty string"
    readme = open(
        os.path.join(_REPO_ROOT, "cloudbuild", "subsystembenchmarks", "README.md")
    ).read()
    for name in ("_ACCELERATOR", "_GKE_CLUSTER", "_GKE_SERVICE_ACCOUNT", "_GKE_QUEUE"):
        assert f"`{name}`" in readme, name
    for removed in ("_GKE_ENDPOINT", "_GKE_DEADLINE_SECONDS", "_MAX_CONCURRENT"):
        assert removed not in readme, removed
