import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

import pytest
import yaml

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..")
)
_CHART_DIR = os.path.join(_REPO_ROOT, "cloudbuild", "subsystembenchmarks", "helm_chart")
_LAUNCHER = os.path.join(_CHART_DIR, "launcher.sh")
_RUN_GKE = os.path.join(
    _REPO_ROOT, "cloudbuild", "subsystembenchmarks", "scripts", "run-gke.sh"
)

_HAS_HELM = shutil.which("helm") is not None
needs_helm = pytest.mark.skipif(not _HAS_HELM, reason="helm CLI not installed")

_GPU_IMAGE = (
    "nvcr.io/nvidia/pytorch:26.08-py3@sha256:"
    "3becd068f49bd2ad38f90db5f9a4803019a76933a24e63d821376c44e7a9200a"
)
_TPU_IMAGE_DIGEST = (
    "@sha256:e38ffa89c52abe12757301a755a2e881bba74793f84a7cd670a0d96e25607ecc"
)
_GIB_IMAGE = (
    "us-docker.pkg.dev/gce-ai-infra/gpudirect-gib/nccl-plugin-gib:v1.1.1@sha256:"
    "cbfa66be797501a877e7e5a0222a8a778b5a297ef85ebda3ab3be15f1fbc06df"
)


# --------------------------------------------------------------------------
# Helm chart
# --------------------------------------------------------------------------


def _render(release, *args):
    cmd = ["helm", "template", release, _CHART_DIR, *args]
    return subprocess.run(cmd, capture_output=True, text=True)


def _render_ok(release, *args):
    return _parse_render(_render(release, *args))


def _parse_render(proc):
    assert proc.returncode == 0, proc.stdout + proc.stderr
    docs = {}
    for doc in yaml.safe_load_all(proc.stdout):
        if doc:
            docs.setdefault(doc["kind"], []).append(doc)
    return docs


def _job(docs):
    return docs["JobSet"][0]["spec"]["replicatedJobs"][0]["template"]["spec"]


def _pod(docs):
    return _job(docs)["template"]


def _container(docs):
    return _pod(docs)["spec"]["containers"][0]


def _env(docs):
    return {e["name"]: e.get("value") for e in _container(docs)["env"]}


def _tpu(*args):
    return ("--set", "accelerator=tpu", "--set", "serviceAccount=ssb-ksa", *args)


@needs_helm
def test_helm_lint_passes():
    proc = subprocess.run(["helm", "lint", _CHART_DIR], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "0 chart(s) failed" in proc.stdout


@needs_helm
@pytest.mark.parametrize("nodes", (1, 2))
def test_gpu_pod_uses_workload_identity_and_dra_rdma(nodes):
    """Pod networking keeps Workload Identity; RDMA NICs come from a DRA claim.

    The node's NCCL and the image's gIB plugin are used as-is (live NCCL_DEBUG
    on A3 Ultra), so the pod needs neither privilege nor a gIB installer.
    """
    docs = _render_ok(f"ssb-save-{nodes}n-abcd", "--set", f"nodes={nodes}")
    assert set(docs) == {"JobSet", "ConfigMap"}  # JobSet creates its own Service
    job = _job(docs)
    assert job["parallelism"] == job["completions"] == nodes
    assert job["completionMode"] == "Indexed"
    assert job["activeDeadlineSeconds"] == 14400

    pod = _pod(docs)
    assert pod["metadata"]["annotations"] == {
        "kubectl.kubernetes.io/default-container": "workload"
    }
    spec = pod["spec"]
    for absent in (
        "hostNetwork",
        "dnsPolicy",
        "initContainers",
        "serviceAccountName",
        "subdomain",
        "affinity",
        "nodeSelector",
        "priorityClassName",
    ):
        assert absent not in spec, absent
    assert spec["resourceClaims"] == [
        {"name": "rdma", "resourceClaimTemplateName": "default-rdma"}
    ]
    assert spec["tolerations"] == [
        {"key": "nvidia.com/gpu", "operator": "Exists"},
        {"key": "cloud.google.com/impending-node-termination", "operator": "Exists"},
    ]
    volumes = {v["name"]: v for v in spec["volumes"]}
    assert "gib" not in volumes
    assert volumes["shared-memory"]["emptyDir"] == {
        "medium": "Memory",
        "sizeLimit": "250Gi",
    }

    container = _container(docs)
    assert container["image"] == _GPU_IMAGE
    assert "securityContext" not in container
    assert container["resources"] == {
        "requests": {"nvidia.com/gpu": 8},
        "limits": {"nvidia.com/gpu": 8},
        "claims": [{"name": "rdma"}],
    }
    assert all(m["name"] != "gib" for m in container["volumeMounts"])
    env = _env(docs)
    expected = {
        "GCSFS_SUBSYSTEM_ACCELERATOR": "gpu",
        "GCSFS_SUBSYSTEM_ACCELERATOR_MODEL": "NVIDIA H200",
        "GCSFS_SUBSYSTEM_DEVICES_PER_NODE": "8",
        "GCSFS_SUBSYSTEM_NODES": str(nodes),
        "MACHINE_TYPE": "a3-ultragpu-8g",
        "GLOO_SOCKET_IFNAME": "eth0",
        "NCCL_DEBUG": "WARN",
        "SSB_IMAGE": _GPU_IMAGE,
    }
    assert {k: env.get(k) for k in expected} == expected
    for absent in (
        "NCCL_PLUGIN_PATH",
        "NCCL_INIT_SCRIPT",
        "NCCL_SOCKET_IFNAME",
        "NCCL_TUNER_CONFIG_PATH",
        "NCCL_SOCKET_FAMILY",
        "GCSFS_SUBSYSTEM_RDZV_PORT",
        "SSB_TPU_TOPOLOGY",
    ):
        assert absent not in env, absent
    assert env["GCSFS_SUBSYSTEM_LEADER_ADDR"] == (
        f"ssb-save-{nodes}n-abcd-workload-0-0.ssb-save-{nodes}n-abcd."
        "default.svc.cluster.local"
    )


@needs_helm
def test_gpu_service_account_and_rdma_claim_template_are_configurable():
    docs = _render_ok(
        "ssb-save-1n-abcd",
        "--set",
        "serviceAccount=bench-ksa",
        "--set",
        "gpu.rdmaClaimTemplate=team-rdma",
    )
    spec = _pod(docs)["spec"]
    assert spec["serviceAccountName"] == "bench-ksa"
    assert spec["resourceClaims"] == [
        {"name": "rdma", "resourceClaimTemplateName": "team-rdma"}
    ]


@needs_helm
def test_gpu_queue_adds_label_and_tas_annotation_without_cpu_requests():
    docs = _render_ok("ssb-save-2n-abcd", "--set", "nodes=2", "--set", "kueueQueue=q1")
    assert docs["JobSet"][0]["metadata"]["labels"]["kueue.x-k8s.io/queue-name"] == "q1"
    annotations = _pod(docs)["metadata"]["annotations"]
    assert (
        annotations["kueue.x-k8s.io/podset-preferred-topology"]
        == "kubernetes.io/hostname"
    )
    assert set(_container(docs)["resources"]["requests"]) == {"nvidia.com/gpu"}


@needs_helm
def test_tpu_one_node_pod_spec():
    docs = _render_ok("ssb-save-1n-abcd", *_tpu())
    labels = docs["JobSet"][0]["metadata"]["labels"]
    assert labels["kueue.x-k8s.io/priority-class"] == "low"
    assert "kueue.x-k8s.io/queue-name" not in labels
    pod = _pod(docs)
    assert pod["metadata"]["labels"]["declared-duration-minutes"] == "180"
    assert "kueue.x-k8s.io/podset-preferred-topology" not in pod["metadata"].get(
        "annotations", {}
    )
    spec = pod["spec"]
    assert spec["serviceAccountName"] == "ssb-ksa"
    # Pod priority matches the declared Kueue priority (otherwise the cluster's
    # global default, medium, applies to the pods).
    assert spec["priorityClassName"] == "low"
    for absent in (
        "hostNetwork",
        "dnsPolicy",
        "initContainers",
        "affinity",
        "resourceClaims",
    ):
        assert absent not in spec, absent
    assert spec["nodeSelector"] == {
        "cloud.google.com/gke-tpu-accelerator": "tpu7x",
        "cloud.google.com/gke-tpu-topology": "2x2x1",
    }
    assert spec["tolerations"] == [
        {"key": "google.com/tpu", "operator": "Exists", "effect": "NoSchedule"}
    ]
    container = _container(docs)
    assert container["image"].endswith(_TPU_IMAGE_DIGEST)
    assert "securityContext" not in container
    assert container["resources"]["limits"] == {"google.com/tpu": 4}
    env = _env(docs)
    assert env["GCSFS_SUBSYSTEM_ACCELERATOR_MODEL"] == "tpu7x"
    assert env["GCSFS_SUBSYSTEM_DEVICES_PER_NODE"] == "8"
    assert env["SSB_TPU_TOPOLOGY"] == "2x2x1"
    assert env["MACHINE_TYPE"] == "tpu7x-standard-4t"
    assert env["SSB_IMAGE"] == container["image"]
    assert not any(k.startswith("NCCL_") or k == "GLOO_SOCKET_IFNAME" for k in env)


@needs_helm
def test_tpu_two_nodes_placement_policy_is_optional():
    docs = _render_ok("ssb-save-2n-abcd", *_tpu("--set", "nodes=2"))
    spec = _pod(docs)["spec"]
    assert spec["nodeSelector"] == {
        "cloud.google.com/gke-tpu-accelerator": "tpu7x",
        "cloud.google.com/gke-tpu-topology": "2x2x2",
    }
    assert spec["affinity"]["podAntiAffinity"]
    assert _env(docs)["GLOO_SOCKET_IFNAME"] == "eth0"

    with_policy = _render_ok(
        "ssb-save-2n-abcd",
        *_tpu("--set", "nodes=2", "--set", "tpu.multiNodePlacementPolicy=pp"),
    )
    selector = _pod(with_policy)["spec"]["nodeSelector"]
    assert selector["cloud.google.com/placement-policy-name"] == "pp"


@needs_helm
@pytest.mark.parametrize(
    ("release", "args", "message"),
    [
        (
            "ssb-save-1n-abcd",
            ("--set", "accelerator=tpu"),
            "serviceAccount must be set",
        ),
        ("a" * 21, _tpu(), "<= 20 characters"),
        ("ssb-save-1n-abcd", _tpu("--set", "tpu.priority=high"), "tpu.priority"),
        ("ssb-save-1n-abcd", _tpu("--set", "tpu.durationMinutes=0"), "[1, 180]"),
        ("ssb-save-1n-abcd", _tpu("--set", "tpu.durationMinutes=181"), "[1, 180]"),
        ("ssb-save-3n-abcd", _tpu("--set", "nodes=3"), "nodes=3"),
        ("ssb-save-1n-abcd", ("--set", "accelerator=cpu"), "accelerator"),
        ("ssb-save-1n-abcd", ("--set", "activeDeadlineSeconds=0"), "activeDeadline"),
    ],
)
def test_chart_rejects_invalid_values(release, args, message):
    proc = _render(release, *args)
    assert proc.returncode != 0
    assert message in proc.stdout + proc.stderr


@needs_helm
@pytest.mark.parametrize("acc_args", [(), _tpu()])
def test_pod_hands_sigterm_to_launcher_with_time_to_clean_up(acc_args):
    """PID 1 must be the launcher (not a wrapper shell) so SIGTERM reaches it."""
    docs = _render_ok("ssb-save-1n-abcd", *acc_args)
    assert _pod(docs)["spec"]["terminationGracePeriodSeconds"] == 120
    script = _container(docs)["command"][-1]
    assert script.strip().splitlines()[-1] == "exec bash /etc/ssb-launcher/launcher.sh"


@needs_helm
@pytest.mark.parametrize(
    ("bucket_type", "pinned"),
    [
        ("regional", False),
        ("hns", False),
        ("zonal", True),
        ("rapid_cache_warm", True),
        ("standard_rcu_cold", True),
    ],
)
def test_zone_pin_follows_bucket_type(bucket_type, pinned):
    docs = _render_ok(
        "ssb-wds-1n-abcd",
        "--set",
        f"bucketType={bucket_type}",
        "--set",
        "zone=us-central1-c",
    )
    selector = _pod(docs)["spec"].get("nodeSelector", {})
    assert (selector.get("topology.kubernetes.io/zone") == "us-central1-c") is pinned


@needs_helm
def test_chart_plumbs_labels_namespace_and_run_values():
    docs = _render_ok(
        "ssb-wds-1n-abcd",
        "--namespace",
        "team-ns",
        "--set-string",
        "runId=run-uuid-42",
        "--set-string",
        "infraPrefix=my-prefix",
        "--set-string",
        "cases=case-a case-b",
        "--set-string",
        "requirements=gcsfs==2026.9.0",
        "--set-string",
        "resultsBranch=main",
        "--set",
        "requireAmplification=true",
        "--set",
        "activeDeadlineSeconds=600",
    )
    for kind in ("JobSet", "ConfigMap"):
        assert docs[kind][0]["metadata"]["namespace"] == "team-ns"
    expected_labels = {
        "gcsfs-ssb/build-id": "run-uuid-42",
        "gcsfs-ssb/infra-prefix": "my-prefix",
    }
    assert docs["JobSet"][0]["metadata"]["labels"] == expected_labels
    assert _pod(docs)["metadata"]["labels"] == expected_labels
    assert _job(docs)["activeDeadlineSeconds"] == 600
    env = _env(docs)
    assert env["GCSFS_SUBSYSTEM_LEADER_ADDR"].endswith(".team-ns.svc.cluster.local")
    assert env["SSB_CASES"] == "case-a case-b"
    assert env["SSB_REQUIREMENTS"] == "gcsfs==2026.9.0"
    assert env["SSB_RESULTS_BRANCH"] == "main"
    assert env["SSB_RUN_ID"] == "run-uuid-42"
    assert env["SSB_REQUIRE_AMPLIFICATION"] == "1"


@needs_helm
@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ((), ""),
        (("--set-string", "parallelUpload=true"), "true"),
        # A YAML boolean false is falsy in templates; it must still reach the pod.
        (("--set", "parallelUpload=false"), "false"),
    ],
)
def test_chart_passes_parallel_upload_switch_to_pods(args, expected):
    docs = _render_ok("ssb-pl-1n-abcd", *args)
    assert _env(docs)["SSB_PARALLEL_UPLOAD"] == expected


def test_chart_defaults_to_upstream_gcsfs_repo():
    values = yaml.safe_load(open(os.path.join(_CHART_DIR, "values.yaml")))
    assert values["gcsfsRepo"] == "https://github.com/fsspec/gcsfs.git"
    for knob in ("rdzvPort", "network", "pinZone"):
        assert knob not in values, knob
    assert "coresPerChip" not in values["tpu"]
    assert "serviceAccount" not in values["tpu"]
    assert "gibImage" not in values["gpu"]
    assert not os.path.exists(os.path.join(_CHART_DIR, "templates", "service.yaml"))


# --------------------------------------------------------------------------
# Pod launcher
# --------------------------------------------------------------------------


def _fake_bin(tmp_path, name, body):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    path = bin_dir / name
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(0o755)
    return bin_dir


def test_launcher_tpu_slice_env_uses_four_dim_topology(tmp_path):
    seen = tmp_path / "seen.txt"
    bin_dir = _fake_bin(
        tmp_path,
        "python3",
        f"""if [[ "$1" == "-m" && "$2" == "torch.tpu.distributed" ]]; then
  dph=${{TORCH_TPU_DEVICES_PER_HOST-unset}}
  echo "autoload=${{TORCH_DEVICE_BACKEND_AUTOLOAD-unset}} topo=$TORCH_TPU_TOPOLOGY rank=$NODE_RANK dph=$dph" > "{seen}"
  echo "Registered Python module for 'tpu'."
  echo "TORCH_TPU_TOPOLOGY=\\"$TORCH_TPU_TOPOLOGY\\""
  echo "TORCH_TPU_SLICEBUILDER_ADDRESSES=\\"h0:8070,h1:8070\\""
  echo "NODE_RANK=\\"$NODE_RANK\\""
  exit 0
fi
exec "{sys.executable}" "$@"
""",
    )
    env = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        GCSFS_SUBSYSTEM_NODE_RANK="1",
        GCSFS_SUBSYSTEM_DEVICES_PER_NODE="8",
        SSB_TPU_TOPOLOGY="2x2x2",
        TORCH_TPU_TOPOLOGY="stale",
    )
    proc = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{_LAUNCHER}" && collect_tpu_slice_env && '
            'printf "TOPO=%s\\nADDRS=%s\\nRAW=%s\\n" '
            '"$GCSFS_SUBSYSTEM_TPU_SLICE_TOPOLOGY" '
            '"$GCSFS_SUBSYSTEM_TPU_SLICE_ADDRESSES" "${TORCH_TPU_TOPOLOGY:-}"',
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    # Slice addresses use the configured TensorCores per host, matching the
    # TORCH_TPU_DEVICES_PER_HOST child_env gives the ranks.
    assert seen.read_text().strip() == "autoload=unset topo=2,2,2,2 rank=1 dph=8"
    assert "TOPO=2,2,2,2\nADDRS=h0:8070,h1:8070\nRAW=\n" in proc.stdout
    assert "tpu_node_rank=1" in proc.stdout


def test_launcher_gpu_leaves_nccl_env_to_node_and_image(tmp_path):
    """NCCL comes from the node (/usr/local/nvidia) and the image's gcp plugins."""
    seen = tmp_path / "seen.txt"
    bin_dir = _fake_bin(
        tmp_path,
        "python3",
        f'echo "LD=${{LD_LIBRARY_PATH-unset}} CONF=${{NCCL_CONF_FILE-unset}}" > "{seen}"\nexit 3\n',
    )
    env = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        GCSFS_SUBSYSTEM_ACCELERATOR="gpu",
        LD_LIBRARY_PATH="/opt/image/lib",
    )
    env.pop("NCCL_CONF_FILE", None)
    proc = subprocess.run(["bash", _LAUNCHER], env=env, capture_output=True, text=True)
    assert proc.returncode == 3, proc.stdout + proc.stderr
    assert seen.read_text().strip() == "LD=/opt/image/lib CONF=unset"
    text = open(_LAUNCHER).read()
    for gone in ("NCCL_INIT_SCRIPT", "NCCL_PLUGIN_PATH", "/usr/local/gib"):
        assert gone not in text, gone


def test_launcher_run_forwarding_signals_returns_child_rc():
    proc = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{_LAUNCHER}" && rc=0 && '
            "run_forwarding_signals python3 -c 'import sys; sys.exit(3)' || rc=$? ; "
            'echo "RC=$rc"',
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip() == "RC=3"
    assert proc.stderr == ""


def test_launcher_forwards_sigterm_as_sigint_to_benchmark_group(tmp_path):
    """Pod deletion must reach run.py *and* its pytest child (bucket teardown)."""
    ready, child_mark, grand_mark = (tmp_path / n for n in ("ready", "child", "grand"))
    grandchild = (
        "import signal, time, pathlib\n"
        "try:\n"
        f"    pathlib.Path({str(ready)!r}).write_text('ready')\n"
        "    time.sleep(60)\n"
        "except KeyboardInterrupt:\n"
        f"    pathlib.Path({str(grand_mark)!r}).write_text('SIGINT')\n"
    )
    child = tmp_path / "child.py"
    child.write_text(
        "import pathlib, subprocess, sys\n"
        f"g = subprocess.Popen([sys.executable, '-c', {grandchild!r}])\n"
        "try:\n"
        "    g.wait()\n"
        "except KeyboardInterrupt:\n"
        "    g.wait()\n"
        f"    pathlib.Path({str(child_mark)!r}).write_text('SIGINT')\n"
        "    sys.exit(130)\n"
    )
    proc = subprocess.Popen(
        [
            "bash",
            "-c",
            f'source "{_LAUNCHER}" && run_forwarding_signals python3 "{child}"; '
            "echo AFTER",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.time() + 30
    while not ready.exists():
        assert time.time() < deadline, "child never started"
        time.sleep(0.05)
    proc.send_signal(signal.SIGTERM)  # kubelet signals PID 1 only
    out, _ = proc.communicate(timeout=30)
    assert proc.returncode == 143
    assert child_mark.read_text() == "SIGINT"
    assert grand_mark.read_text() == "SIGINT"
    assert "AFTER" not in out


def test_launcher_sigterm_during_setup_exits_before_benchmark(tmp_path):
    """Pod deletion during checkout/pip must not go on to create a case bucket."""
    calls = tmp_path / "python_calls.txt"
    bin_dir = _fake_bin(
        tmp_path,
        "python3",
        f'echo "$*" >> "{calls}"\nsleep 2\n',
    )
    env = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        GCSFS_SUBSYSTEM_ACCELERATOR="tpu",
    )
    proc = subprocess.Popen(
        ["bash", _LAUNCHER],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.time() + 30
    while not (calls.exists() and calls.read_text()):
        assert time.time() < deadline, "launcher never reached setup"
        time.sleep(0.05)
    proc.send_signal(signal.SIGTERM)
    proc.communicate(timeout=30)
    assert proc.returncode == 143
    assert "subsystembenchmarks.run" not in calls.read_text()


def test_launcher_run_forwarding_signals_restores_caller_trap():
    proc = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{_LAUNCHER}" && trap "exit 143" TERM && '
            "run_forwarding_signals true && trap -p TERM",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip() == "trap -- 'exit 143' SIGTERM"


def test_launcher_rejects_unknown_accelerator(tmp_path):
    bin_dir = _fake_bin(tmp_path, "python3", "exit 0\n")
    env = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        GCSFS_SUBSYSTEM_ACCELERATOR="auto",
    )
    proc = subprocess.run(["bash", _LAUNCHER], env=env, capture_output=True, text=True)
    assert proc.returncode == 1
    assert "must be gpu or tpu" in proc.stderr


def _launcher_run_args(**pod_env):
    """Returns the run.py arguments the launcher builds from the pod env.

    The rest of the launcher needs a pod (venv, checkout, pip), so this runs
    only the part that assembles RUN_ARGS.
    """
    text = open(_LAUNCHER).read()
    block = text[text.index("RUN_ARGS=(\n") : text.index("RUN_RC=0\n")]
    proc = subprocess.run(
        ["bash", "-c", f'set -euo pipefail\n{block}printf "%s\\n" "${{RUN_ARGS[@]}}"'],
        env=dict(
            PATH=os.environ["PATH"],
            DEVICE_FLAG="cuda",
            SSB_GROUP="checkpointing/pytorch_lightning",
            SSB_BUCKET_PREFIX="ssb-gpu-abcd1234",
            SSB_PROJECT="my-project",
            SSB_LOCATION="us-central1",
            **pod_env,
        ),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout.splitlines()


@pytest.mark.parametrize(
    ("switch", "passed"),
    [
        # The chart always sets the env var; empty must not reach run.py.
        ("", []),
        ("true", ["true"]),
    ],
)
def test_launcher_passes_parallel_upload_switch_to_run_py(switch, passed):
    args = _launcher_run_args(SSB_PARALLEL_UPLOAD=switch)
    assert [
        args[i + 1] for i, arg in enumerate(args) if arg == "--parallel-upload"
    ] == passed


def test_launcher_has_no_probe_or_fallback_paths():
    text = open(_LAUNCHER).read()
    assert "metadata.google.internal" not in text
    assert "--without-pip" in text
    assert 'git -C "$dest" fetch origin' not in text
    assert '[[ "$RUN_RC" -eq 0 ]]' not in text
    assert "[[ -f /results/results.csv ]]" in text
    assert (
        "run_forwarding_signals python3 -m gcsfs.tests.perf.subsystembenchmarks.run"
        in text
    )
    assert "export COMMIT_SHA\n" in text
    assert "export GCSFS_SUBSYSTEM_REQUIREMENTS_RESOLVED\n" in text


def test_results_dest_uri_matches_ingest_sql_regexes():
    run_uuid = "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0"
    proc = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{_LAUNCHER}" && '
            f'results_dest_uri "gs://p-run-results/subsystembenchmarks" '
            f'"feat-x" "{run_uuid}" "ssb-save-1n-abcd" "20261126" "20261126-101500"',
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    dest_csv = proc.stdout.strip() + "/results.csv"
    assert dest_csv == (
        f"gs://p-run-results/subsystembenchmarks/branch=feat-x/20261126/"
        f"{run_uuid}/ssb-save-1n-abcd/20261126-101500/results.csv"
    )
    ingest_sql = open(
        os.path.join(_REPO_ROOT, "cloudbuild", "subsystembenchmarks", "ingest.sql")
    ).read()
    raw_patterns = re.findall(r"REGEXP_EXTRACT\(_FILE_NAME,\s*r'([^']+)'\)", ingest_sql)
    assert len(raw_patterns) == 4, raw_patterns
    extracted = [
        re.search(raw.replace("\\\\", "\\"), dest_csv).group(1) for raw in raw_patterns
    ]
    assert extracted == ["20261126", run_uuid, "20261126-101500", "feat-x"]


def test_launcher_requirements_override_exports_normalized_override(tmp_path):
    pip_log = tmp_path / "pip.log"
    constraint_file = tmp_path / "constraints.txt"
    constraint_file.write_text("torch==2.15.0\n")
    bin_dir = _fake_bin(
        tmp_path, "pip", f'echo "${{PIP_CONSTRAINT:-}}|$*" >> "{pip_log}"\n'
    )
    proc = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{_LAUNCHER}" && '
            f'install_requirements_override "  a==1   b==2  " "{constraint_file}" && '
            'echo "OVR=$GCSFS_SUBSYSTEM_REQUIREMENTS_OVERRIDE"',
        ],
        env=dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}"),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OVR=a==1 b==2" in proc.stdout
    assert pip_log.read_text().splitlines() == [
        f"{constraint_file}|install -- a==1 b==2",
        f"{constraint_file}|install --no-deps --force-reinstall -- a==1 b==2",
    ]


def test_launcher_write_accelerator_constraints_does_not_import_torch(tmp_path):
    fake_site = tmp_path / "site"
    for pkg, ver in (
        ("torch", "2.15.0+cu128"),
        ("torch_tpu", "0.3.0"),
        ("libtpu", "0.0.50"),
    ):
        dist_info = fake_site / f"{pkg}-{ver}.dist-info"
        dist_info.mkdir(parents=True)
        (dist_info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {pkg}\nVersion: {ver}\n"
        )
    (fake_site / "torch.py").write_text("raise AssertionError('must not import')\n")
    out_file = tmp_path / "constraints.txt"
    proc = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{_LAUNCHER}" && write_accelerator_constraints "{out_file}"',
        ],
        env=dict(os.environ, PYTHONPATH=str(fake_site)),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert out_file.read_text().splitlines() == [
        "torch==2.15.0+cu128",
        "torch_tpu==0.3.0",
        "libtpu==0.0.50",
    ]


def test_launcher_checks_out_exact_commit(tmp_path):
    git_env = dict(
        os.environ,
        GIT_AUTHOR_NAME="Test",
        GIT_AUTHOR_EMAIL="test@example.com",
        GIT_COMMITTER_NAME="Test",
        GIT_COMMITTER_EMAIL="test@example.com",
    )
    bare, work = tmp_path / "remote.git", tmp_path / "work"

    def git(*args):
        return subprocess.run(
            ["git", *args], check=True, env=git_env, capture_output=True, text=True
        ).stdout.strip()

    git("init", "--bare", "-b", "main", str(bare))
    git("init", "-b", "main", str(work))
    shas = []
    for content in ("v1", "v2"):
        (work / "file.txt").write_text(content)
        git("-C", str(work), "add", "file.txt")
        git("-C", str(work), "commit", "-m", content)
        shas.append(git("-C", str(work), "rev-parse", "HEAD"))
    git("-C", str(work), "push", str(bare), "HEAD:refs/heads/main")

    dest = tmp_path / "checkout"
    proc = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{_LAUNCHER}" && checkout_gcsfs_repo "{bare}" "{shas[0]}" "{dest}"',
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert git("-C", str(dest), "rev-parse", "HEAD") == shas[0]


# --------------------------------------------------------------------------
# run-gke.sh (real script with stubbed python/helm/kubectl)
# --------------------------------------------------------------------------

_GPU_ARGS = [
    "--accelerator",
    "gpu",
    "--kube-context",
    "ctx-gpu",
    "--project",
    "my-project",
    "--location",
    "us-central1",
    "--zone",
    "us-central1-c",
    "--results-uri",
    "gs://test-results/ssb",
    "--commit",
    "deadbeef",
    "--build-id",
    "build-1",
]
_TPU_ARGS = [a if a != "gpu" else "tpu" for a in _GPU_ARGS] + [
    "--service-account",
    "ssb-ksa",
]

# helm stub: logs calls; `install` records the release; `get values` reports the
# owner build in STUB_OWNER; STUB_INSTALL_RC / STUB_UNINSTALL_RC force failures.
_HELM_STUB = r"""
echo "helm $*" >> "$STUB_STATE/calls.log"
case "$1" in
  version) echo v4.3.2 ;;
  install)
    sleep "${STUB_INSTALL_SLEEP:-0}"
    echo "$2" >> "$STUB_STATE/installed"
    if [[ "${STUB_INSTALL_RC:-0}" != 0 ]]; then
      echo "Error: INSTALLATION FAILED: cannot re-use a name" >&2
      exit "$STUB_INSTALL_RC"
    fi
    ;;
  get)
    if [[ "${STUB_GET_RC:-0}" != 0 ]]; then
      echo "Error: release: not found" >&2
      exit "$STUB_GET_RC"
    fi
    printf '{"buildId": "%s"}\n' "${STUB_OWNER:-}"
    ;;
  uninstall)
    echo "uninstall-start $2" >> "$STUB_STATE/uninstalls.log"
    sleep "${STUB_UNINSTALL_SLEEP:-0}"
    echo "uninstall-done $2" >> "$STUB_STATE/uninstalls.log"
    exit "${STUB_UNINSTALL_RC:-0}"
    ;;
esac
"""

# kubectl stub. STUB_STATES lists, per installed release (in order, separated by
# ";"), the per-poll JobSet states (comma separated, the last repeats):
# C=Completed F=Failed S=Suspended R=running G=gone E=API error.
_KUBECTL_STUB = r"""
echo "kubectl $*" >> "$STUB_STATE/calls.log"
args="$*"
if [[ "$args" == *" get nodes "* ]]; then
  printf '%b' "${STUB_NODES:-True\nTrue\n}"
elif [[ "$args" == *" get jobset "* ]]; then
  rel=$(sed -n 's/.* get jobset \([^ ]*\) .*/\1/p' <<< "$args")
  idx=$(grep -nx "$rel" "$STUB_STATE/installed" | cut -d: -f1)
  IFS=';' read -r -a per_release <<< "${STUB_STATES:-C}"
  IFS=',' read -r -a seq <<< "${per_release[$((idx - 1))]:-C}"
  polls=$(( $(cat "$STUB_STATE/polls.$rel" 2>/dev/null || echo 0) + 1 ))
  echo "$polls" > "$STUB_STATE/polls.$rel"
  i=$(( polls <= ${#seq[@]} ? polls - 1 : ${#seq[@]} - 1 ))
  case "${seq[$i]}" in
    C) printf 'uid-%s\tCompleted=True ' "$rel" ;;
    F) printf 'uid-%s\tFailed=True ' "$rel" ;;
    S) printf 'uid-%s\tSuspended=True ' "$rel" ;;
    R) printf 'uid-%s\t' "$rel" ;;
    G) ;;
    E) echo "error: Unauthorized" >&2; exit 1 ;;
  esac
elif [[ "$args" == *" get workloads -l "* ]]; then
  printf '%s' "${STUB_WORKLOAD:-}"
elif [[ "$args" == *" logs "* ]]; then
  sleep "${STUB_LOGS_SLEEP:-0}"
  echo "pod log line"
fi
exit 0
"""


def _cases_json(*nodes):
    return json.dumps([{"id": f"c{i}", "nodes": n} for i, n in enumerate(nodes)])


def _stub_env(tmp_path, cases=None, **extra):
    state = tmp_path / "state"
    state.mkdir(exist_ok=True)
    (state / "installed").touch()
    _fake_bin(tmp_path, "helm", _HELM_STUB)
    bin_dir = _fake_bin(tmp_path, "kubectl", _KUBECTL_STUB)
    list_log = state / "list_args.txt"
    stub_py = state / "stub_python.sh"
    stub_py.write_text(
        f'#!/usr/bin/env bash\necho "$@" > "{list_log}"\n'
        f"printf '%s\\n' {shlex.quote(cases or _cases_json(1))}\n"
    )
    stub_py.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k != "HELM_DRIVER"}
    env.update(
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        SSB_PYTHON=str(stub_py),
        SSB_POLL_SECONDS="0",
        SSB_TEST_MODE="1",
        STUB_STATE=str(state),
    )
    env.update(extra)
    return env


def _run_gke(tmp_path, args, cases=None, **extra):
    env = _stub_env(tmp_path, cases, **extra)
    # A wait-loop regression must fail, not hang the suite.
    proc = subprocess.run(
        ["bash", _RUN_GKE, *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return proc, _calls(tmp_path)


def _calls(tmp_path):
    log = tmp_path / "state" / "calls.log"
    return log.read_text().splitlines() if log.exists() else []


def _helm(calls, verb):
    return [c.split()[2] for c in calls if c.startswith(f"helm {verb} ")]


def _dry_run_releases(stdout):
    releases = []
    for line in stdout.splitlines():
        tokens = shlex.split(line)
        assert tokens[:2] == ["helm", "install"], line
        values = {}
        for i, tok in enumerate(tokens):
            if tok in ("--set", "--set-string"):
                key, val = tokens[i + 1].split("=", 1)
                values[key] = val
        releases.append((tokens[2], values))
    return releases


def test_run_gke_is_valid_bash():
    subprocess.run(["bash", "-n", _RUN_GKE], check=True)


def test_run_gke_gpu_plans_one_release_per_node_count(tmp_path):
    proc, _ = _run_gke(
        tmp_path,
        [*_GPU_ARGS, "--group", "checkpointing/pytorch_save", "--dry-run"],
        cases=_cases_json(1, 1, 2),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    releases = _dry_run_releases(proc.stdout)
    assert [(v["nodes"], v["cases"]) for _, v in releases] == [("1", ""), ("2", "")]
    for (name, values), n in zip(releases, (1, 2)):
        assert re.fullmatch(rf"ssb-save-{n}n-[0-9a-f]{{8}}", name), name
        assert re.fullmatch(r"ssb-gpu-[0-9a-f]{8}", values["bucketPrefix"])
        assert values["accelerator"] == "gpu"
        assert values["buildId"] == "build-1"
        assert values["activeDeadlineSeconds"] == "84600"
        assert "serviceAccount" not in values
    list_args = (tmp_path / "state" / "list_args.txt").read_text().split()
    assert "--list-cases" in list_args
    assert "--list-node-counts" not in list_args
    assert list_args[list_args.index("--device") + 1] == "cuda"
    assert list_args[list_args.index("--devices-per-node") + 1] == "8"


@pytest.mark.parametrize(
    ("group", "extra", "expected_batches"),
    [
        # (declared duration - 30 min setup reserve) / per-case budget.
        ("checkpointing/pytorch_save", [], [10, 2, 1]),  # 150 / 15
        ("checkpointing/pytorch_save", ["--duration", "60"], [2] * 6 + [1]),
        ("checkpointing/pytorch_load", [], [6, 6, 1]),  # 150 / 25
        ("checkpointing/pytorch_reshard", [], [5, 5, 2, 1]),  # 150 / 30
        ("checkpointing/pytorch_save", ["--max-cases-per-release", "5"], [5, 5, 2, 1]),
    ],
)
def test_run_gke_tpu_batches_cases_under_queue_limit(
    tmp_path, group, extra, expected_batches
):
    proc, _ = _run_gke(
        tmp_path,
        [*_TPU_ARGS, "--group", group, "--dry-run", *extra],
        cases=_cases_json(*([1] * 12), 2),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    releases = _dry_run_releases(proc.stdout)
    assert [len(v["cases"].split()) for _, v in releases] == expected_batches
    assert [v["nodes"] for _, v in releases][-1] == "2"
    for name, values in releases:
        assert len(name) == 20, name
        assert values["serviceAccount"] == "ssb-ksa"
        assert "tpu.multiNodePlacementPolicy" not in values


def test_run_gke_forwards_service_account_for_gpu(tmp_path):
    proc, _ = _run_gke(
        tmp_path,
        [
            *_GPU_ARGS,
            "--group",
            "dataloading/webdataset",
            "--service-account",
            "bench-ksa",
            "--dry-run",
        ],
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    ((_, values),) = _dry_run_releases(proc.stdout)
    assert values["serviceAccount"] == "bench-ksa"


@pytest.mark.parametrize(
    ("extra", "value", "listed"),
    [
        ([], "", []),
        (["--parallel-upload", "true"], "true", ["true"]),
    ],
)
def test_run_gke_passes_parallel_upload_switch_to_listing_and_pods(
    tmp_path, extra, value, listed
):
    """The switch changes the case list, so the plan is listed with it too."""
    proc, _ = _run_gke(
        tmp_path,
        [*_GPU_ARGS, "--group", "checkpointing/pytorch_lightning", "--dry-run", *extra],
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    ((_, values),) = _dry_run_releases(proc.stdout)
    assert values["parallelUpload"] == value
    list_args = (tmp_path / "state" / "list_args.txt").read_text().split()
    assert [
        list_args[i + 1]
        for i, arg in enumerate(list_args)
        if arg == "--parallel-upload"
    ] == listed


def _git_out(*args):
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def test_run_gke_expands_short_sha_and_accepts_fetchable_commit(tmp_path):
    """Pods fetch by exact ref and GitHub rejects abbreviated SHAs."""
    head = _git_out("-C", _REPO_ROOT, "rev-parse", "HEAD")
    env = _stub_env(tmp_path)
    env.pop("SSB_TEST_MODE")
    args = [a for a in _GPU_ARGS]
    args[args.index("--commit") + 1] = head[:8]
    proc = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *args,
            "--group",
            "dataloading/webdataset",
            "--repo",
            _REPO_ROOT,
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    ((_, values),) = _dry_run_releases(proc.stdout)
    assert values["gcsfsCommit"] == head


def test_run_gke_rejects_commit_not_fetchable_from_repo(tmp_path):
    """An unpushed commit must fail before Kueue queueing, not inside the pod."""
    head = _git_out("-C", _REPO_ROOT, "rev-parse", "HEAD")
    empty = tmp_path / "empty.git"
    _git_out("init", "-q", "--bare", str(empty))
    env = _stub_env(tmp_path)
    env.pop("SSB_TEST_MODE")
    args = [a for a in _GPU_ARGS]
    args[args.index("--commit") + 1] = head
    proc = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *args,
            "--group",
            "dataloading/webdataset",
            "--repo",
            str(empty),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert f"cannot fetch --commit {head}" in proc.stderr
    assert not (tmp_path / "state" / "list_args.txt").exists()
    assert not _calls(tmp_path)


def test_run_gke_tpu_placement_policy_only_on_multi_node(tmp_path):
    proc, _ = _run_gke(
        tmp_path,
        [
            *_TPU_ARGS,
            "--group",
            "checkpointing/pytorch_save",
            "--tpu-placement-policy",
            "pp",
            "--dry-run",
        ],
        cases=_cases_json(1, 2),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    releases = _dry_run_releases(proc.stdout)
    assert [v.get("tpu.multiNodePlacementPolicy") for _, v in releases] == [None, "pp"]


def test_run_gke_bounds_future_group_release_names(tmp_path):
    proc, _ = _run_gke(
        tmp_path,
        [*_TPU_ARGS, "--group", "checkpointing/megatron_very_long", "--dry-run"],
        cases=_cases_json(16),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    ((name, _),) = _dry_run_releases(proc.stdout)
    assert re.fullmatch(r"ssb-megatro-16n-[0-9a-f]{4}", name), name


@pytest.mark.parametrize(
    "stdout",
    [
        "[]",  # nothing runnable
        "WARNING: noise\n" + _cases_json(1),  # stray stdout before the JSON
        '[{"id": "c0", "node_count": 1}]',  # schema change
    ],
)
def test_run_gke_fails_on_empty_or_unparseable_plan(tmp_path, stdout):
    proc, calls = _run_gke(
        tmp_path, [*_GPU_ARGS, "--group", "dataloading/webdataset"], cases=stdout
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "ERROR" in proc.stderr
    assert not _helm(calls, "install")


def test_run_gke_fails_when_listing_fails(tmp_path):
    env = _stub_env(tmp_path)
    failing_py = tmp_path / "failing_python.sh"
    failing_py.write_text("#!/usr/bin/env bash\necho 'Traceback' >&2\nexit 2\n")
    failing_py.chmod(0o755)
    env["SSB_PYTHON"] = str(failing_py)
    proc = subprocess.run(
        ["bash", _RUN_GKE, *_GPU_ARGS, "--group", "dataloading/webdataset"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "listing cases" in proc.stderr
    assert not _helm(_calls(tmp_path), "install")


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (
            [*_TPU_ARGS, "--group", "checkpointing/pytorch_lightning"],
            "not supported on TPU",
        ),
        (
            [*_TPU_ARGS[:-2], "--group", "checkpointing/pytorch_save"],
            "--service-account is required",
        ),
        (
            [a for a in _GPU_ARGS if a != "ctx-gpu" and a != "--kube-context"]
            + ["--group", "dataloading/webdataset"],
            "--kube-context is required",
        ),
        ([*_GPU_ARGS, "--group", "dataloading/webdataset", "--filter"], "requires"),
        (
            [*_TPU_ARGS, "--group", "checkpointing/pytorch_save", "--duration", "x"],
            "--duration must be a positive integer",
        ),
    ],
)
def test_run_gke_rejects_bad_invocations_before_listing(tmp_path, args, message):
    proc, calls = _run_gke(tmp_path, args)
    assert proc.returncode == 2
    assert message in proc.stderr
    assert not (tmp_path / "state" / "list_args.txt").exists()
    assert not calls


@needs_helm
def test_run_gke_helm_values_cannot_be_injected(tmp_path):
    injected = "a,gcsfsRepo=https://evil.example/repo.git"
    proc, _ = _run_gke(
        tmp_path,
        [
            *_GPU_ARGS,
            "--group",
            "dataloading/webdataset",
            "--repo",
            "https://github.com/fsspec/gcsfs.git",
            "--filter",
            injected,
            "--dry-run",
        ],
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    tokens = shlex.split(proc.stdout.splitlines()[0])
    assert tokens[:2] == ["helm", "install"]
    rest = tokens[2:]
    ctx = rest.index("--kube-context")
    del rest[ctx : ctx + 2]
    docs = _parse_render(
        subprocess.run(["helm", "template", *rest], capture_output=True, text=True)
    )
    env = _env(docs)
    assert env["SSB_FILTER"] == injected
    assert env["GCSFS_REPO"] == "https://github.com/fsspec/gcsfs.git"


def test_run_gke_queues_every_release_before_waiting(tmp_path):
    """All releases go to Kueue at once; each is reaped as soon as it ends."""
    proc, calls = _run_gke(
        tmp_path,
        [*_GPU_ARGS, "--group", "checkpointing/pytorch_save"],
        cases=_cases_json(1, 2),
        STUB_STATES="R,C;F",
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    helm_calls = [
        c.split()[1:3] for c in calls if c.split()[1] in ("install", "uninstall")
    ]
    first, second = _helm(calls, "install")
    assert helm_calls == [
        ["install", first],
        ["install", second],
        ["uninstall", second],
        ["uninstall", first],
    ]
    for call in calls:
        if call.startswith("helm uninstall"):
            assert call.endswith(
                "--namespace default --cascade foreground --wait --timeout 10m"
            ), call
    logs = [c for c in calls if " logs " in c]
    assert [c.rsplit("job-completion-index=", 1)[1].split()[0] for c in logs] == [
        "0",  # failed 2-node release: every rank
        "1",
        "0",  # completed: rank 0 only
    ]
    assert "JobSet " + second + " failed." in proc.stderr


def test_run_gke_helm_driver_defaults_to_configmap(tmp_path):
    env = _stub_env(tmp_path)
    driver_log = tmp_path / "driver.log"
    _fake_bin(
        tmp_path,
        "helm",
        f'echo "$1:$HELM_DRIVER" >> "{driver_log}"\n' + _HELM_STUB,
    )
    cmd = ["bash", _RUN_GKE, *_GPU_ARGS, "--group", "dataloading/webdataset"]
    subprocess.run(cmd, env=env, check=True, capture_output=True)
    assert driver_log.read_text().splitlines() == [
        "install:configmap",
        "uninstall:configmap",
    ]
    driver_log.unlink()
    subprocess.run(
        cmd, env=dict(env, HELM_DRIVER="secret"), check=True, capture_output=True
    )
    assert driver_log.read_text().splitlines() == ["install:secret", "uninstall:secret"]


@pytest.mark.parametrize(
    ("states", "workload", "message"),
    [
        ("S,S,R,G", "", "deleted before it finished"),
        ("S", "active=false Evicted=True ", "Kueue deactivated"),
        ("S", "active=false ", "Kueue deactivated"),
    ],
)
def test_run_gke_detects_kueue_stop_and_deleted_jobset(
    tmp_path, states, workload, message
):
    proc, calls = _run_gke(
        tmp_path,
        [
            *_TPU_ARGS,
            "--group",
            "checkpointing/pytorch_save",
            "--max-cases-per-release",
            "1",
        ],
        cases=_cases_json(1, 1),
        STUB_STATES=f"{states};C",
        STUB_WORKLOAD=workload,
        STUB_OWNER="build-1",
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert message in proc.stderr
    assert len(_helm(calls, "install")) == 2  # the other release still runs
    assert sorted(_helm(calls, "uninstall")) == sorted(_helm(calls, "install"))


def test_run_gke_keeps_waiting_through_kueue_requeue(tmp_path):
    """Preemption or a pods-ready timeout requeues the workload; it is not a failure."""
    proc, calls = _run_gke(
        tmp_path,
        [*_TPU_ARGS, "--group", "checkpointing/pytorch_save"],
        STUB_STATES="R,S,S,C",
        STUB_WORKLOAD="active=true Evicted=True QuotaReserved=False \n",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "requeued" in proc.stdout
    assert len(_helm(calls, "install")) == 1  # never resubmitted


def test_run_gke_queued_suspended_release_is_not_a_failure(tmp_path):
    proc, calls = _run_gke(
        tmp_path,
        [*_TPU_ARGS, "--group", "checkpointing/pytorch_save"],
        STUB_STATES="S,S,S,C",
        STUB_WORKLOAD="active=true QuotaReserved=False \n",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert any("get workloads -l kueue.x-k8s.io/job-uid=uid-" in c for c in calls)


def test_run_gke_logs_poll_errors_and_keeps_polling(tmp_path):
    proc, _ = _run_gke(
        tmp_path,
        [*_GPU_ARGS, "--group", "dataloading/webdataset"],
        STUB_STATES="E,E,C",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stderr.count("error: Unauthorized") == 2
    assert proc.stderr.count("could not read JobSet") == 2
    assert "completed" in proc.stdout


def test_run_gke_deadline_dumps_logs_uninstalls_and_stops(tmp_path):
    proc, calls = _run_gke(
        tmp_path,
        [
            *_GPU_ARGS,
            "--group",
            "checkpointing/pytorch_save",
            "--deadline-seconds",
            # Long enough to install both releases on a loaded machine.
            "5",
        ],
        cases=_cases_json(2, 3),
        STUB_STATES="R;R",
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "Deadline (5s) exceeded" in proc.stderr
    installed = _helm(calls, "install")
    assert len(installed) == 2
    assert sorted(_helm(calls, "uninstall")) == sorted(installed)
    assert any(c.endswith(" get workloads") for c in calls)
    assert any(c.endswith(" get pods,events") for c in calls)
    assert len([c for c in calls if " logs " in c]) == 5  # every rank of both


def test_run_gke_sigterm_exits_143_after_cleanup(tmp_path):
    env = _stub_env(
        tmp_path, _cases_json(1, 2), STUB_STATES="R;R", SSB_POLL_SECONDS="0.2"
    )
    proc = subprocess.Popen(
        ["bash", _RUN_GKE, *_GPU_ARGS, "--group", "checkpointing/pytorch_save"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.time() + 20
    while not any(" get jobset " in c for c in _calls(tmp_path)):
        assert time.time() < deadline, "run-gke.sh never polled"
        time.sleep(0.05)
    proc.send_signal(signal.SIGTERM)
    proc.communicate(timeout=30)
    assert proc.returncode == 143
    calls = _calls(tmp_path)
    installed = _helm(calls, "install")
    assert len(installed) == 2
    assert sorted(_helm(calls, "uninstall")) == sorted(installed)


@pytest.mark.parametrize(
    ("owner", "uninstalled"), [("build-1", True), ("other", False)]
)
def test_run_gke_failed_install_only_uninstalls_own_release(
    tmp_path, owner, uninstalled
):
    proc, calls = _run_gke(
        tmp_path,
        [*_GPU_ARGS, "--group", "dataloading/webdataset"],
        STUB_INSTALL_RC="1",
        STUB_OWNER=owner,
    )
    assert proc.returncode == 1
    assert bool(_helm(calls, "uninstall")) is uninstalled


def test_run_gke_failed_install_without_release_is_not_a_traceback(tmp_path):
    """A rejected install leaves no release; that is not a Python crash."""
    proc, calls = _run_gke(
        tmp_path,
        [*_GPU_ARGS, "--group", "dataloading/webdataset"],
        STUB_INSTALL_RC="1",
        STUB_GET_RC="1",
    )
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert not _helm(calls, "uninstall")


def test_run_gke_logs_uninstall_failures(tmp_path):
    proc, _ = _run_gke(
        tmp_path,
        [*_GPU_ARGS, "--group", "dataloading/webdataset"],
        STUB_UNINSTALL_RC="1",
    )
    assert "WARNING: helm uninstall ssb-wds-1n-" in proc.stderr


def test_run_gke_never_requires_ready_capacity_up_front(tmp_path):
    """GPU pools may sit at 0 nodes; releases wait in Kueue for capacity."""
    for args in (_GPU_ARGS, _TPU_ARGS):
        proc, calls = _run_gke(
            tmp_path,
            [*args, "--group", "checkpointing/pytorch_save"],
            cases=_cases_json(1, 2),
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert len(_helm(calls, "install")) == 2
        assert not any(" get nodes " in c for c in calls)
        (tmp_path / "state" / "calls.log").unlink()
        (tmp_path / "state" / "installed").write_text("")


def test_run_gke_passes_remaining_deadline_to_job(tmp_path):
    proc, calls = _run_gke(
        tmp_path,
        [*_GPU_ARGS, "--group", "dataloading/webdataset", "--deadline-seconds", "900"],
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    (install,) = [c for c in calls if c.startswith("helm install")]
    deadline = int(re.search(r"activeDeadlineSeconds=(\d+)", install).group(1))
    assert 890 <= deadline <= 900


def test_run_gke_stops_installing_once_the_deadline_has_passed(tmp_path):
    """activeDeadlineSeconds must stay positive: no install after the deadline."""
    proc, calls = _run_gke(
        tmp_path,
        [
            *_GPU_ARGS,
            "--group",
            "checkpointing/pytorch_save",
            "--deadline-seconds",
            "1",
        ],
        cases=_cases_json(1, 2),
        STUB_STATES="R;R",
        STUB_INSTALL_SLEEP="1.5",
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "exceeded before launching remaining releases" in proc.stderr
    installed = _helm(calls, "install")
    assert len(installed) == 1
    assert _helm(calls, "uninstall") == installed


def test_run_gke_clamps_poll_interval_outside_tests(tmp_path):
    """A zero poll interval would hammer shared API servers."""
    env = _stub_env(tmp_path, STUB_STATES="R,R,C")
    env.pop("SSB_TEST_MODE")
    # Outside test mode the commit must be fetchable: use this checkout's HEAD.
    args = [a for a in _GPU_ARGS]
    args[args.index("--commit") + 1] = _git_out("-C", _REPO_ROOT, "rev-parse", "HEAD")
    started = time.time()
    proc = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *args,
            "--repo",
            _REPO_ROOT,
            "--group",
            "dataloading/webdataset",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert time.time() - started >= 2  # two 1 s sleeps between three polls


def _start_in_own_session(tmp_path, args, **extra):
    """Start run-gke.sh like a terminal job: own process group, SIGINT not ignored."""
    env = _stub_env(tmp_path, **extra)
    return subprocess.Popen(
        ["bash", _RUN_GKE, *args],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
    )


def _wait_for(tmp_path, predicate, what):
    # Event-based wait; the generous bound only matters on a loaded machine.
    deadline = time.time() + 60
    while not predicate(_calls(tmp_path)):
        assert time.time() < deadline, f"run-gke.sh never {what}"
        time.sleep(0.05)


def _uninstalls_done(tmp_path):
    log = tmp_path / "state" / "uninstalls.log"
    lines = log.read_text().splitlines() if log.exists() else []
    return sorted(
        line.split()[1] for line in lines if line.startswith("uninstall-done")
    )


@pytest.mark.parametrize(
    ("sig", "to_group", "rc"),
    [(signal.SIGTERM, False, 143), (signal.SIGINT, True, 130)],
)
def test_run_gke_second_signal_during_cleanup_still_uninstalls_everything(
    tmp_path, sig, to_group, rc
):
    """A second Ctrl-C / SIGTERM while logs dump must not skip the uninstalls."""
    proc = _start_in_own_session(
        tmp_path,
        [*_GPU_ARGS, "--group", "checkpointing/pytorch_save"],
        cases=_cases_json(1, 2),
        STUB_STATES="R;R",
        SSB_POLL_SECONDS="0.2",
        STUB_LOGS_SLEEP="2",
    )
    send = (
        (lambda: os.killpg(proc.pid, sig))
        if to_group
        else (lambda: proc.send_signal(sig))
    )
    _wait_for(tmp_path, lambda c: any(" get jobset " in x for x in c), "polled")
    send()
    _wait_for(tmp_path, lambda c: any(" logs " in x for x in c), "dumped logs")
    send()
    proc.communicate(timeout=60)
    assert proc.returncode == rc
    assert _uninstalls_done(tmp_path) == sorted(_helm(_calls(tmp_path), "install"))


def test_run_gke_retries_release_whose_uninstall_was_interrupted(tmp_path):
    """Ctrl-C reaches the in-flight helm uninstall too; cleanup must retry it."""
    proc = _start_in_own_session(
        tmp_path,
        [*_GPU_ARGS, "--group", "checkpointing/pytorch_save"],
        cases=_cases_json(1, 2),
        STUB_STATES="C;R",
        SSB_POLL_SECONDS="0.2",
        STUB_UNINSTALL_SLEEP="2",
    )
    log = tmp_path / "state" / "uninstalls.log"
    _wait_for(
        tmp_path,
        lambda c: log.exists() and "uninstall-start" in log.read_text(),
        "uninstalled",
    )
    os.killpg(proc.pid, signal.SIGINT)
    proc.communicate(timeout=60)
    assert proc.returncode == 130
    assert _uninstalls_done(tmp_path) == sorted(_helm(_calls(tmp_path), "install"))
