import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

import pytest

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..")
)
_SCRIPTS_DIR = os.path.join(_REPO_ROOT, "cloudbuild", "subsystembenchmarks", "scripts")
_GKE_YAML = os.path.join(
    _REPO_ROOT,
    "cloudbuild",
    "subsystembenchmarks",
    "subsystembenchmarks-gke-cloudbuild.yaml",
)
_HELM_LIB = os.path.join(
    _REPO_ROOT, "cloudbuild", "macrobenchmarks", "scripts", "lib.sh"
)
with open(_HELM_LIB) as _f:
    _PINNED_HELM_VERSION = re.search(r'^HELM_VERSION="([^"]+)"', _f.read(), re.M).group(
        1
    )
_CLOUD_SDK = "gcr.io/google.com/cloudsdktool/cloud-sdk"
_GKE_STEPS = (
    "init-gke-variables",
    "cleanup-leaked-gke",
    "create-buckets",
    "run-subsystembenchmarks-gke",
    "cleanup-gke",
    "delete-buckets",
    "check-failure",
)

# A helm stub that satisfies the shared install_helm (reports the pinned version)
# and logs every other call.
_HELM_STUB = (
    "#!/usr/bin/env bash\n"
    f'if [[ "$1" == "version" ]]; then echo "{_PINNED_HELM_VERSION}"; exit 0; fi\n'
    'echo "$@" >> "{log}"\n'
    'exit "${{STUB_HELM_RC:-0}}"\n'
)


def _load_yaml(path):
    import yaml

    with open(path) as f:
        return yaml.safe_load(f)


def _run_step(tmp_path, step_id, path_stubs=None, gke_vars=None, build_vars=None):
    """Render and execute a Cloud Build step body with stubbed external CLIs.

    ``python3`` fails (matching the bare cloud-sdk image) until ``apt-get``
    installs ``python3`` or ``python3-venv``.
    """
    cfg = _load_yaml(_GKE_YAML)
    step = {s["id"]: s for s in cfg["steps"]}[step_id]
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    if not (ws / "build_vars.env").exists() or build_vars is not None:
        (ws / "build_vars.env").write_text(build_vars or _base_build_vars())
    if not (ws / "gke_vars.env").exists() or gke_vars is not None:
        (ws / "gke_vars.env").write_text(gke_vars or _base_gke_vars())
    bin_dir = _bin_dir(tmp_path)
    apt_log = tmp_path / "apt.log"
    py_marker = tmp_path / "python3_installed"
    defaults = {
        "apt-get": (
            "#!/usr/bin/env bash\n"
            f'echo "$*" >> "{apt_log}"\n'
            'if [[ " $* " == *" install "* ]] && '
            '[[ " $* " == *" python3 "* || " $* " == *" python3-venv "* ]]; then\n'
            f'  touch "{py_marker}"\n'
            "fi\n"
        ),
        "python3": (
            "#!/usr/bin/env bash\n"
            f'if [[ ! -f "{py_marker}" ]]; then\n'
            '  echo "python3 is not in the gcloud image" >&2\n'
            "  exit 127\n"
            "fi\n"
            f'exec "{sys.executable}" "$@"\n'
        ),
        "gcloud": "#!/usr/bin/env bash\nexit 0\n",
        "helm": _HELM_STUB.format(log=tmp_path / "helm.log"),
    }
    defaults.update(path_stubs or {})
    for name, body in defaults.items():
        _write_exe(bin_dir / name, body)
    script = (
        step["args"][-1]
        .replace("${PROJECT_ID}", "my-bucket-proj")
        .replace("$$", "$")
        .replace("/workspace", str(ws))
    )
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}")
    proc = subprocess.run(
        ["bash", "-c", script],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return proc, ws, apt_log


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
        "GKE_DNS_ENDPOINT": "false",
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
    build_file = tmp_path / "build_vars.env"
    gke_file = tmp_path / "gke_vars.env"
    env = dict(
        os.environ,
        BUILD_ID="0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0",
        BRANCH_NAME="feat/x y",
        COMMIT_SHA="abcdef1234567890",
        PROJECT_ID="my-bucket-proj",
        _ACCELERATOR="tpu",
        _ZONE="us-central1-c",
        _BUCKET_TYPE="regional",
        _GROUP="checkpointing/pytorch_save",
        _INFRA_PREFIX="my-pref",
        _REQUIREMENTS="gcsfs==2026.9.0",
        _SWEEP_AXES="",
        _FILTER="fsdp and not ws16",
        _MODEL_ID="",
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
        [
            "bash",
            os.path.join(_SCRIPTS_DIR, "init-gke-variables.sh"),
            str(build_file),
            str(gke_file),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    check = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{build_file}" && source "{gke_file}" && printf "%s|" '
            '"$ACCELERATOR" "$GKE_NAMESPACE" "$GKE_CLUSTER" "$GKE_DNS_ENDPOINT" '
            '"$GKE_SERVICE_ACCOUNT" "$TPU_DURATION" "$INFRA_PREFIX" "$BRANCH_NAME" '
            '"$RUN_ID" "$COMMIT_SHA" "$GROUP" "$BUCKET_TYPE" "$PROJECT_ID" "$REGION" '
            '"$ZONE" "$BUCKET_PREFIX" "$RESULTS_BUCKET" "$REQUIREMENTS_OVERRIDE" '
            '"$FILTER" "$BUILD_START_EPOCH"',
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    *values, start = check.stdout.rstrip("|").split("|")
    assert values == [
        "tpu",
        "default",
        "my-tpu-cluster",
        "false",
        "ssb-ksa",
        "120",
        "my-pref",
        "feat-x-y",
        "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0",
        "abcdef1234567890",
        "checkpointing/pytorch_save",
        "regional",
        "my-bucket-proj",
        "us-central1",
        "us-central1-c",
        "my-pref-regional-0f1e2d3c",
        "my-pref-run-results",
        "gcsfs==2026.9.0",
        "fsdp and not ws16",
    ]
    assert before <= int(start) <= time.time()
    assert "HF_TOKEN" not in build_file.read_text() + gke_file.read_text()


def _init_step_runner(tmp_path):
    cfg = _load_yaml(_GKE_YAML)
    step = {s["id"]: s for s in cfg["steps"]}["init-gke-variables"]
    bin_dir = _bin_dir(tmp_path)
    gcloud_log = tmp_path / "gcloud.log"
    _write_exe(
        bin_dir / "gcloud",
        f'#!/usr/bin/env bash\necho "$@" >> "{gcloud_log}"\n'
        'if [[ "${STUB_GCLOUD_FAIL:-0}" == "1" ]]; then\n'
        '  echo "ERROR: gcloud failed" >&2\n'
        "  exit 1\n"
        "fi\n"
        'if [[ "$1 $2 $3" == "container node-pools list" ]]; then\n'
        '  if [[ -n "${STUB_POOL_ZONES+x}" ]]; then\n'
        '    printf "%s\\n" "$STUB_POOL_ZONES"\n'
        "  else\n"
        '    printf "us-central1-a;us-central1-c\\n"\n'
        "  fi\n"
        'elif [[ "$1 $2 $3" == "container clusters describe" ]]; then\n'
        '  if [[ -n "${STUB_NAP+x}" ]]; then\n'
        '    printf "%b\\n" "$STUB_NAP"\n'
        "  fi\n"
        "fi\n",
    )

    def run_step(overrides):
        subs = dict(cfg["substitutions"])
        subs.update(
            {
                "BUILD_ID": "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0",
                "BRANCH_NAME": "main",
                "PROJECT_ID": "my-bucket-proj",
                "COMMIT_SHA": "abcdef1234567890",
                "_INFRA_PREFIX": "my-prefix",
                "_ZONE": "us-central1-c",
                "_GKE_CLUSTER": "my-cluster",
                "_GKE_CLUSTER_PROJECT": "my-cluster-proj",
                "_GKE_CLUSTER_LOCATION": "us-central1",
                "_GKE_SERVICE_ACCOUNT": "ssb-ksa",
            }
        )
        stub_env = {}
        for key in ("STUB_POOL_ZONES", "STUB_NAP", "STUB_GCLOUD_FAIL"):
            if key in overrides:
                stub_env[key] = overrides.pop(key)
        subs.update(overrides)

        def render(text):
            for k, v in subs.items():
                text = text.replace(f"${{{k}}}", str(v))
            return text.replace("$$", "$")

        env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", **stub_env)
        for item in step.get("env", []):
            k, v = item.split("=", 1)
            env[k] = render(v)
        script = (
            render(step["args"][-1])
            .replace("/workspace/gke_vars.env", str(tmp_path / "gke_vars.env"))
            .replace("/workspace/build_vars.env", str(tmp_path / "build_vars.env"))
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
    gpu = run_step(
        {"_ACCELERATOR": "gpu", "_GKE_SERVICE_ACCOUNT": "", "_GKE_QUEUE": "q"}
    )
    assert gpu.returncode == 0, gpu.stdout + gpu.stderr
    tpu = run_step(
        {"_ACCELERATOR": "tpu", "_TPU_DURATION": "180", "_GKE_DNS_ENDPOINT": "true"}
    )
    assert tpu.returncode == 0, tpu.stdout + tpu.stderr
    assert not gcloud_log.exists()  # regional buckets need no zone lookup

    zonal = run_step({"_ACCELERATOR": "tpu", "_BUCKET_TYPE": "zonal"})
    assert zonal.returncode == 0, zonal.stdout + zonal.stderr
    tpu_calls = gcloud_log.read_text().splitlines()
    assert tpu_calls == [
        "container node-pools list --cluster my-cluster --project my-cluster-proj "
        "--location us-central1 --filter config.machineType:tpu* "
        '--format=value(locations.list(separator=";"))',
        "container clusters describe my-cluster --project my-cluster-proj "
        "--location us-central1 "
        "--format=value(autoscaling.enableNodeAutoprovisioning,"
        'autoscaling.autoprovisioningLocations.list(separator=";"))',
    ]

    gcloud_log.write_text("")
    gpu_zonal = run_step(
        {
            "_ACCELERATOR": "gpu",
            "_GKE_SERVICE_ACCOUNT": "",
            "_GKE_QUEUE": "q",
            "_BUCKET_TYPE": "zonal",
        }
    )
    assert gpu_zonal.returncode == 0, gpu_zonal.stdout + gpu_zonal.stderr
    assert gcloud_log.read_text().splitlines()[0] == (
        "container node-pools list --cluster my-cluster --project my-cluster-proj "
        "--location us-central1 --filter config.accelerators:* "
        '--format=value(locations.list(separator=";"))'
    )

    nap_only = run_step(
        {
            "_ACCELERATOR": "tpu",
            "_BUCKET_TYPE": "zonal",
            "STUB_POOL_ZONES": "",
            "STUB_NAP": "True\tus-central1-c",
        }
    )
    assert nap_only.returncode == 0, nap_only.stdout + nap_only.stderr


def test_init_gke_variables_fails_when_zone_lookup_errors(tmp_path):
    run_step, _ = _init_step_runner(tmp_path)
    res = run_step(
        {"_ACCELERATOR": "tpu", "_BUCKET_TYPE": "zonal", "STUB_GCLOUD_FAIL": "1"}
    )
    assert res.returncode != 0
    assert "gcloud failed" in res.stderr
    assert not (tmp_path / "build_vars.env").exists()
    assert not (tmp_path / "gke_vars.env").exists()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"_ACCELERATOR": ""}, "_ACCELERATOR must be gpu or tpu"),
        ({"_ACCELERATOR": "cpu"}, "_ACCELERATOR must be gpu or tpu"),
        ({"_ACCELERATOR": "xpu"}, "_ACCELERATOR must be gpu or tpu"),
        ({"_ACCELERATOR": "tpu", "BRANCH_NAME": ""}, "BRANCH_NAME"),
        ({"_ACCELERATOR": "tpu", "BUILD_ID": ""}, "BUILD_ID is required"),
        ({"_ACCELERATOR": "tpu", "_GROUP": ""}, "_GROUP is required"),
        ({"_ACCELERATOR": "tpu", "_INFRA_PREFIX": ""}, "_INFRA_PREFIX"),
        ({"_ACCELERATOR": "tpu", "_BUCKET_TYPE": "nearline"}, "unknown _BUCKET_TYPE"),
        ({"_ACCELERATOR": "gpu", "_GKE_CLUSTER": ""}, "_GKE_CLUSTER is required"),
        ({"_ACCELERATOR": "gpu", "_GKE_CLUSTER_PROJECT": ""}, "_GKE_CLUSTER_PROJECT"),
        ({"_ACCELERATOR": "gpu", "_GKE_CLUSTER_LOCATION": ""}, "_GKE_CLUSTER_LOCATI"),
        ({"_ACCELERATOR": "gpu", "_GKE_QUEUE": ""}, "_GKE_QUEUE is required"),
        ({"_ACCELERATOR": "tpu", "COMMIT_SHA": ""}, "COMMIT_SHA must be non-empty"),
        ({"_ACCELERATOR": "tpu", "_GKE_SERVICE_ACCOUNT": ""}, "_GKE_SERVICE_ACCOUNT"),
        ({"_ACCELERATOR": "tpu", "_TPU_PRIORITY": "high"}, "_TPU_PRIORITY"),
        ({"_ACCELERATOR": "tpu", "_TPU_DURATION": "0"}, "_TPU_DURATION"),
        ({"_ACCELERATOR": "tpu", "_TPU_DURATION": "181"}, "_TPU_DURATION"),
        (
            {"_ACCELERATOR": "tpu", "_GROUP": "checkpointing/pytorch_lightning"},
            "not supported on TPU",
        ),
        ({"_ACCELERATOR": "tpu", "_MAX_CASES_PER_RELEASE": "x"}, "_MAX_CASES"),
        (
            {"_ACCELERATOR": "tpu", "_ZONE": "us-east1-b"},
            "does not match _GKE_CLUSTER_LOCATION",
        ),
        (
            {
                "_ACCELERATOR": "tpu",
                "_BUCKET_TYPE": "standard_rcu_warm",
                "STUB_POOL_ZONES": "us-central1-a;us-central1-b",
                "STUB_NAP": "",
            },
            "is not a zone with tpu nodes in my-cluster",
        ),
        (
            {
                "_ACCELERATOR": "tpu",
                "_BUCKET_TYPE": "zonal",
                "STUB_POOL_ZONES": "us-central1-a",
                "STUB_NAP": "False\tus-central1-c",
            },
            "is not a zone with tpu nodes in my-cluster",
        ),
        ({"_ACCELERATOR": "tpu", "_ZONE": ""}, "_ZONE is required"),
        (
            {"_ACCELERATOR": "tpu", "_GKE_DNS_ENDPOINT": "yes"},
            "_GKE_DNS_ENDPOINT must be true or false",
        ),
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


def test_gke_credentials_dns_endpoint_is_opt_in(tmp_path):
    script = os.path.join(_SCRIPTS_DIR, "gke-credentials.sh")
    bin_dir = _bin_dir(tmp_path)
    gcloud_log = tmp_path / "gcloud.log"
    _write_exe(
        bin_dir / "gcloud",
        f'#!/usr/bin/env bash\necho "$@" >> "{gcloud_log}"\necho "noise"\n',
    )
    env = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        KUBECONFIG=str(tmp_path / "kubeconfig"),
    )
    base_cmd = (
        "container clusters get-credentials my-cls --project my-proj "
        "--location us-central1"
    )
    for extra, want_flag in (([], ""), (["false"], ""), (["true"], " --dns-endpoint")):
        gcloud_log.write_text("")
        proc = subprocess.run(
            ["bash", script, "my-cls", "my-proj", "us-central1", *extra],
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert proc.stdout == "gke_my-proj_us-central1_my-cls\n"
        assert "noise" in proc.stderr
        assert gcloud_log.read_text() == f"{base_cmd}{want_flag}\n"
    for bad_args in (
        ["my-cls", "my-proj", "us-central1", "dns"],
        ["my-cls", "my-proj", "us-central1", "true", "extra"],
    ):
        bad = subprocess.run(
            ["bash", script, *bad_args],
            env=env,
            capture_output=True,
            text=True,
        )
        assert bad.returncode == 2


# --------------------------------------------------------------------------
# gke-cleanup.sh
# --------------------------------------------------------------------------


def _cleanup_env(tmp_path, releases):
    """Stub helm: `list` prints ``releases``; `get values` prints each one's values.

    ``releases`` maps release name -> (hours since last update, buildId,
    infraPrefix[, UTC offset hours of the printed timestamp]).
    """
    import json

    bin_dir = _bin_dir(tmp_path)
    helm_log = tmp_path / "helm.log"

    def updated(hours, offset):
        # Helm prints Go time in the local zone of the machine running it.
        zone = timezone(timedelta(hours=offset))
        when = (datetime.now(timezone.utc) - timedelta(hours=hours)).astimezone(zone)
        return when.strftime("%Y-%m-%d %H:%M:%S.123456789 %z ") + "LOCAL"

    listing = [
        {"name": name, "updated": updated(spec[0], spec[3] if len(spec) > 3 else 0)}
        for name, spec in releases.items()
    ]
    values_dir = tmp_path / "values"
    values_dir.mkdir(exist_ok=True)
    for name, (_, build, prefix, *_rest) in releases.items():
        (values_dir / name).write_text(
            json.dumps({"buildId": build, "infraPrefix": prefix})
        )
    (tmp_path / "list.json").write_text(json.dumps(listing))
    _write_exe(
        bin_dir / "helm",
        "#!/usr/bin/env bash\n"
        f'if [[ "$1" == "version" ]]; then echo "{_PINNED_HELM_VERSION}"; exit 0; fi\n'
        f'echo "$@" >> "{helm_log}"\n'
        'case "$1" in\n'
        '  list) [[ -z "${STUB_LIST_FAIL:-}" ]] || { echo "Error: denied" >&2; exit 1; }\n'
        f'        cat "{tmp_path / "list.json"}" ;;\n'
        f'  get) if [[ -e "{tmp_path / "gone"}/$3" ]]; then\n'
        '         echo "Error: release: not found" >&2; exit 1\n'
        "       fi\n"
        f'       cat "{values_dir}/$3" ;;\n'
        '  uninstall) exit "${STUB_HELM_RC:-0}" ;;\n'
        "esac\n",
    )
    env = {k: v for k, v in os.environ.items() if k != "HELM_DRIVER"}
    env["PATH"] = f"{bin_dir}:{os.environ['PATH']}"
    return env, helm_log


def _cleanup(env, *args):
    return subprocess.run(
        ["bash", os.path.join(_SCRIPTS_DIR, "gke-cleanup.sh"), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _uninstalled(helm_log):
    return sorted(
        line.split()[1]
        for line in helm_log.read_text().splitlines()
        if line.startswith("uninstall ")
    )


def test_gke_cleanup_finds_releases_through_helm_not_jobsets(tmp_path):
    """Releases whose JobSet is already gone (auto-deleted, failed install) still leak."""
    env, helm_log = _cleanup_env(
        tmp_path,
        {
            "ssb-wds-1n-aaaa": (1, "b-123", "pref"),
            "ssb-wds-2n-bbbb": (1, "b-123", "pref"),
            "ssb-wds-1n-cccc": (1, "b-999", "pref"),
        },
    )
    proc = _cleanup(
        env, "--kube-context", "ctx-1", "--namespace", "ns-1", "--build-id", "b-123"
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    calls = helm_log.read_text().splitlines()
    # --max 0: shared namespaces hold more than Helm's default 256 releases.
    # Helm 4 lists every release status by default and removed --all.
    assert calls[0] == (
        "list --kube-context ctx-1 --namespace ns-1 --filter ^ssb- --max 0 -o json"
    )
    assert _uninstalled(helm_log) == ["ssb-wds-1n-aaaa", "ssb-wds-2n-bbbb"]
    for call in calls:
        if call.startswith("uninstall "):
            assert call.endswith(
                "--kube-context ctx-1 --namespace ns-1 "
                "--ignore-not-found --cascade foreground --wait --timeout 10m"
            ), call


def test_gke_cleanup_by_infra_prefix_skips_young_and_foreign_releases(tmp_path):
    env, helm_log = _cleanup_env(
        tmp_path,
        {
            "ssb-save-1n-old1": (30, "b-1", "my-pref"),
            "ssb-save-1n-new1": (1, "b-2", "my-pref"),
            "ssb-save-1n-othr": (30, "b-3", "other-pref"),
            "unrelated-chart": (30, "", ""),
        },
    )
    proc = _cleanup(
        env,
        "--kube-context",
        "ctx-1",
        "--infra-prefix",
        "my-pref",
        "--older-than-hours",
        "26",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _uninstalled(helm_log) == ["ssb-save-1n-old1"]


def test_gke_cleanup_ages_releases_with_the_printed_utc_offset(tmp_path):
    """A release updated 1 h ago, printed in UTC-8, must not look 9 h old."""
    env, helm_log = _cleanup_env(
        tmp_path,
        {
            "ssb-save-1n-west": (1, "b-1", "my-pref", -8),
            "ssb-save-1n-east": (1, "b-2", "my-pref", 9),
            "ssb-save-1n-stal": (30, "b-3", "my-pref", -8),
        },
    )
    proc = _cleanup(
        env,
        "--kube-context",
        "ctx-1",
        "--infra-prefix",
        "my-pref",
        "--older-than-hours",
        "5",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _uninstalled(helm_log) == ["ssb-save-1n-stal"]


@pytest.mark.parametrize("hours", ["0", "abc", "-1", None])
def test_gke_cleanup_rejects_unsafe_age_threshold(tmp_path, hours):
    env, helm_log = _cleanup_env(tmp_path, {"ssb-x-1n-aaaa": (30, "b", "my-pref")})
    args = ["--kube-context", "ctx-1", "--infra-prefix", "my-pref"]
    if hours is not None:
        args += ["--older-than-hours", hours]
    proc = _cleanup(env, *args)
    assert proc.returncode == 2
    assert "--older-than-hours >= 1" in proc.stderr
    assert not helm_log.exists()


def test_gke_cleanup_reports_failures(tmp_path):
    env, _ = _cleanup_env(tmp_path, {"ssb-wds-1n-aaaa": (1, "b", "p")})
    failed_uninstall = _cleanup(
        dict(env, STUB_HELM_RC="1"), "--kube-context", "c", "--build-id", "b"
    )
    assert failed_uninstall.returncode == 1
    assert "WARNING: helm uninstall ssb-wds-1n-aaaa failed" in failed_uninstall.stderr

    failed_list = _cleanup(
        dict(env, STUB_LIST_FAIL="1"), "--kube-context", "c", "--build-id", "b"
    )
    assert failed_list.returncode != 0
    assert "Error: denied" in failed_list.stderr


def test_gke_cleanup_fails_when_a_release_lookup_fails(tmp_path):
    env, helm_log = _cleanup_env(
        tmp_path,
        {
            "ssb-wds-1n-bad": (1, "b", "p"),
            "ssb-wds-1n-good": (1, "b", "p"),
        },
    )
    (tmp_path / "values" / "ssb-wds-1n-bad").unlink()
    proc = _cleanup(env, "--kube-context", "c", "--build-id", "b")
    assert proc.returncode == 1
    assert "WARNING: could not read values of ssb-wds-1n-bad" in proc.stderr
    assert _uninstalled(helm_log) == ["ssb-wds-1n-good"]


def test_gke_cleanup_skips_a_release_uninstalled_after_listing(tmp_path):
    """Another build sharing the namespace may uninstall its release mid-cleanup."""
    env, helm_log = _cleanup_env(
        tmp_path,
        {
            "ssb-wds-1n-gone": (1, "b-other", "p"),
            "ssb-wds-1n-mine": (1, "b", "p"),
        },
    )
    (tmp_path / "gone").mkdir()
    (tmp_path / "gone" / "ssb-wds-1n-gone").touch()
    proc = _cleanup(env, "--kube-context", "c", "--build-id", "b")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "ssb-wds-1n-gone (ns=default) is already gone" in proc.stdout
    assert "WARNING" not in proc.stderr
    assert _uninstalled(helm_log) == ["ssb-wds-1n-mine"]


def test_gke_cleanup_defaults_helm_driver_to_configmap_and_allows_override(tmp_path):
    env, _ = _cleanup_env(tmp_path, {})
    driver_log = tmp_path / "driver.log"
    _write_exe(
        tmp_path / "bin" / "helm",
        "#!/usr/bin/env bash\n"
        f'if [[ "$1" == "version" ]]; then echo "{_PINNED_HELM_VERSION}"; exit 0; fi\n'
        f'echo "$1:${{HELM_DRIVER:-<unset>}}" >> "{driver_log}"\n'
        'echo "[]"\n',
    )
    args = ("--kube-context", "ctx-1", "--build-id", "b-123")
    assert _cleanup(env, *args).returncode == 0
    assert driver_log.read_text().splitlines() == ["list:configmap"]
    driver_log.unlink()
    assert _cleanup(dict(env, HELM_DRIVER="secret"), *args).returncode == 0
    assert driver_log.read_text().splitlines() == ["list:secret"]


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
    gcloud_log = tmp_path / "gcloud.log"
    _write_exe(
        _bin_dir(tmp_path) / "gcloud",
        f'#!/usr/bin/env bash\necho "$@" >> "{gcloud_log}"\n',
    )
    proc, argv = _gke_run(
        tmp_path,
        gke_vars=_base_gke_vars(
            GKE_DNS_ENDPOINT="true",
            TPU_PLACEMENT_POLICY="my-pp",
            MAX_CASES_PER_RELEASE="4",
            GKE_QUEUE="q",
        ),
        build_vars=_base_build_vars(
            REQUIREMENTS_OVERRIDE="gcsfs==2026.9.0",
            FILTER="fsdp",
            RUN_SOURCE="scheduled",
        ),
    )
    assert proc.returncode == 7, proc.stdout + proc.stderr
    assert "--dns-endpoint" in gcloud_log.read_text()
    deadline_idx = argv.index("--deadline-seconds") + 1
    deadline = int(argv[deadline_idx])
    assert 83990 <= deadline <= 84000  # 86400 - 1800 reserve - 600 s elapsed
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


@pytest.mark.parametrize(
    "run_source, root",
    [
        (None, "subsystembenchmarks-manual"),
        ("manual", "subsystembenchmarks-manual"),
        ("scheduled", "subsystembenchmarks"),
    ],
)
def test_gke_run_keeps_manual_results_out_of_bigquery_ingestion(
    tmp_path, run_source, root
):
    extra = {"RUN_SOURCE": run_source} if run_source else {}
    proc, argv = _gke_run(tmp_path, build_vars=_base_build_vars(**extra))
    assert proc.returncode == 7, proc.stdout + proc.stderr
    uri = argv[argv.index("--results-uri") + 1]
    assert uri == f"gs://my-pref-run-results/{root}"
    schema_path = os.path.join(
        _REPO_ROOT,
        "cloudbuild",
        "subsystembenchmarks",
        "subsystembenchmarks_schema.json",
    )
    with open(schema_path) as f:
        glob = json.load(f)["sourceUris"][0].replace("@INFRA_PREFIX@", "my-pref")
    glob_re = re.compile("^" + re.escape(glob).replace(r"\*", ".*") + "$")
    sample = f"{uri}/branch=main/20261130/run/20261130-000000/results.csv"
    assert bool(glob_re.match(sample)) is (run_source == "scheduled")


def test_init_gke_variables_step_validates_run_source(tmp_path):
    run_step, _ = _init_step_runner(tmp_path)

    def run_source_of(overrides):
        proc = run_step({"_ACCELERATOR": "tpu", **overrides})
        assert proc.returncode == 0, proc.stdout + proc.stderr
        out = subprocess.run(
            [
                "bash",
                "-c",
                f'source "{tmp_path / "build_vars.env"}"; echo "$RUN_SOURCE"',
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()

    assert run_source_of({}) == "manual"
    assert run_source_of({"_RUN_SOURCE": "scheduled"}) == "scheduled"
    bad = run_step({"_ACCELERATOR": "tpu", "_RUN_SOURCE": "bogus"})
    assert bad.returncode != 0
    assert "_RUN_SOURCE" in bad.stdout + bad.stderr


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
        gke_vars=_base_gke_vars(BUILD_START_EPOCH=str(int(time.time()) - 84700)),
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
    assert _load_yaml(_GKE_YAML)["timeout"] == f"{timeout}s"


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
# Cloud Build pipelines
# --------------------------------------------------------------------------


def test_gke_substitutions():
    subs = _load_yaml(_GKE_YAML)["substitutions"]
    assert subs == {
        "_ZONE": "",
        "_INFRA_PREFIX": "",
        "_GROUP": "dataloading/huggingface_datasets",
        "_BUCKET_TYPE": "regional",
        "_REQUIREMENTS": "",
        "_SWEEP_AXES": "",
        "_FILTER": "",
        "_MODEL_ID": "",
        "_ACCELERATOR": "",
        "_GKE_CLUSTER": "",
        "_GKE_CLUSTER_PROJECT": "",
        "_GKE_CLUSTER_LOCATION": "",
        "_GKE_DNS_ENDPOINT": "false",
        "_GKE_NAMESPACE": "default",
        "_GKE_QUEUE": "",
        "_GKE_SERVICE_ACCOUNT": "",
        "_TPU_PRIORITY": "low",
        "_TPU_DURATION": "180",
        "_TPU_PLACEMENT_POLICY": "",
        "_MAX_CASES_PER_RELEASE": "",
        "_GCSFS_REPO": "https://github.com/fsspec/gcsfs.git",
        "_RUN_SOURCE": "manual",
    }


def test_gke_pipeline_steps_are_wired_for_long_queue_waits():
    cfg = _load_yaml(_GKE_YAML)
    # Queueing for many hours is expected: the build waits as long as Cloud Build
    # allows, and the leaked-release reaper never touches a live build's releases.
    assert cfg["timeout"] == "86400s"
    steps = {s["id"]: s for s in cfg["steps"]}
    assert [s["id"] for s in cfg["steps"]] == list(_GKE_STEPS)
    assert all(s["name"] == _CLOUD_SDK for s in cfg["steps"])

    init = steps["init-gke-variables"]
    assert init["waitFor"] == ["-"]
    assert not init.get("allowFailure")
    for sid in ("cleanup-leaked-gke", "create-buckets"):
        assert steps[sid]["waitFor"] == ["init-gke-variables"], sid
        assert steps[sid].get("allowFailure") is True, sid
    leaked = steps["cleanup-leaked-gke"]["args"][-1]
    hours = int(re.search(r"--older-than-hours (\d+)", leaked).group(1))
    assert hours * 3600 > 86400
    run = steps["run-subsystembenchmarks-gke"]
    assert set(run["waitFor"]) == {"create-buckets", "cleanup-leaked-gke"}
    assert run.get("allowFailure") is True
    run_body = run["args"][-1]
    assert run_body.index("python3-venv") < run_body.index("gke-run.sh")
    assert steps["cleanup-gke"]["waitFor"] == ["run-subsystembenchmarks-gke"]
    assert steps["delete-buckets"]["waitFor"] == ["cleanup-gke"]
    assert set(steps["check-failure"]["waitFor"]) == {"delete-buckets", "cleanup-gke"}
    for sid in ("cleanup-leaked-gke", "run-subsystembenchmarks-gke", "cleanup-gke"):
        assert "export KUBECONFIG=/workspace/.kube/config" in steps[sid]["args"][-1]

    text = open(_GKE_YAML).read()
    assert "_HF_TOKEN" not in text and "HF_TOKEN" not in text


@pytest.mark.parametrize("step_id", ["cleanup-leaked-gke", "cleanup-gke"])
def test_gke_cleanup_steps_install_python3_first(tmp_path, step_id):
    steps = {s["id"]: s for s in _load_yaml(_GKE_YAML)["steps"]}
    code = "\n".join(
        line
        for line in steps[step_id]["args"][-1].splitlines()
        if not line.lstrip().startswith("#")
    )
    assert "apt-get install" in code and "python3" in code
    assert code.index("apt-get install") < code.index("gke-cleanup.sh")
    gcloud_log = tmp_path / "gcloud.log"
    proc, ws, apt_log = _run_step(
        tmp_path,
        step_id,
        path_stubs={"gcloud": f'#!/usr/bin/env bash\necho "$@" >> "{gcloud_log}"\n'},
        gke_vars=_base_gke_vars(GKE_DNS_ENDPOINT="true"),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "--dns-endpoint" in gcloud_log.read_text()
    assert any(
        "install" in line and "python3" in line
        for line in apt_log.read_text().splitlines()
    )
    assert not (ws / "FAILED").exists()
    assert not (ws / "FAILED_CLEANUP").exists()


def test_cleanup_gke_records_failure(tmp_path):
    proc, ws, _ = _run_step(
        tmp_path,
        "cleanup-gke",
        path_stubs={"gcloud": "#!/usr/bin/env bash\nexit 1\n"},
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "cleanup-gke" in (ws / "FAILED").read_text().splitlines()


def test_cleanup_leaked_gke_failure_does_not_skip_the_run(tmp_path):
    proc, ws, _ = _run_step(
        tmp_path,
        "cleanup-leaked-gke",
        path_stubs={"gcloud": "#!/usr/bin/env bash\nexit 1\n"},
    )
    assert proc.returncode != 0
    assert "cleanup-leaked-gke" in (ws / "FAILED_CLEANUP").read_text().splitlines()
    assert not (ws / "FAILED").exists()


def test_check_failure_reports_cleanup_failures(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "FAILED_CLEANUP").write_text("cleanup-leaked-gke\n")
    proc, _, _ = _run_step(tmp_path, "check-failure")
    assert proc.returncode == 1
    assert "cleanup-leaked-gke" in proc.stdout


def test_delete_buckets_removes_objects_with_single_slash(tmp_path):
    gcloud_log = tmp_path / "gcloud.log"
    gcloud_stub = (
        "#!/usr/bin/env bash\n"
        f'echo "$@" >> "{gcloud_log}"\n'
        'if [[ "$1 $2" == "storage ls" ]]; then\n'
        '  echo "gs://my-pref-regional-0f1e2d3c-case-abcd/"\n'
        "fi\n"
    )
    proc, _, _ = _run_step(
        tmp_path,
        "delete-buckets",
        path_stubs={
            "gcloud": gcloud_stub,
            "curl": "#!/usr/bin/env bash\nexit 0\n",
        },
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    log = gcloud_log.read_text()
    assert "storage rm --recursive gs://my-pref-regional-0f1e2d3c-case-abcd/**" in log
    assert "//**" not in log


def test_init_step_passes_every_validated_substitution():
    steps = {s["id"]: s for s in _load_yaml(_GKE_YAML)["steps"]}
    env_names = {e.split("=", 1)[0] for e in steps["init-gke-variables"]["env"]}
    script = open(os.path.join(_SCRIPTS_DIR, "init-gke-variables.sh")).read()
    used = set(re.findall(r"\$\{(_[A-Z_]+)", script))
    used |= {"COMMIT_SHA", "BUILD_ID", "BRANCH_NAME", "PROJECT_ID"}
    used |= set(re.findall(r"\b(_GKE_[A-Z_]+)\b", script))
    assert used <= env_names, used - env_names


def test_gke_defaults_are_empty_and_documented():
    subs = _load_yaml(_GKE_YAML)["substitutions"]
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
    assert "subsystembenchmarks-gke-cloudbuild.yaml" in readme
    for name in (
        "_ACCELERATOR",
        "_GKE_CLUSTER",
        "_GKE_DNS_ENDPOINT",
        "_GKE_SERVICE_ACCOUNT",
        "_GKE_QUEUE",
    ):
        assert f"`{name}`" in readme, name
    for removed in ("_GKE_ENDPOINT", "_GKE_DEADLINE_SECONDS", "_MAX_CONCURRENT"):
        assert removed not in readme, removed
