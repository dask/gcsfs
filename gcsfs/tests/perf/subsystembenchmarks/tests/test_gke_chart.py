import os
import re
import shutil
import subprocess
import sys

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
    return ("--set", "accelerator=tpu", "--set", "tpu.serviceAccount=ssb-ksa", *args)


@needs_helm
def test_helm_lint_passes():
    proc = subprocess.run(["helm", "lint", _CHART_DIR], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "0 chart(s) failed" in proc.stdout


@needs_helm
@pytest.mark.parametrize("nodes", (1, 2))
def test_gpu_pod_matches_a3_ultra_gib_prototype(nodes):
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
    assert spec["hostNetwork"] is True
    assert spec["dnsPolicy"] == "ClusterFirstWithHostNet"
    for absent in ("serviceAccountName", "subdomain", "affinity", "nodeSelector"):
        assert absent not in spec, absent
    assert spec["tolerations"] == [
        {"key": "nvidia.com/gpu", "operator": "Exists"},
        {"key": "cloud.google.com/impending-node-termination", "operator": "Exists"},
    ]
    (init,) = spec["initContainers"]
    assert init["image"] == _GIB_IMAGE
    assert "/scripts/container_entry.sh install --install-nccl" in init["args"][0]
    assert init["volumeMounts"] == [
        {"name": "gib", "mountPath": "/target/usr/local/gib"}
    ]
    volumes = {v["name"]: v for v in spec["volumes"]}
    assert volumes["gib"] == {"name": "gib", "emptyDir": {}}
    assert volumes["shared-memory"]["emptyDir"] == {
        "medium": "Memory",
        "sizeLimit": "250Gi",
    }

    container = _container(docs)
    assert container["image"] == _GPU_IMAGE
    assert container["securityContext"] == {"privileged": True}
    assert container["resources"] == {
        "requests": {"nvidia.com/gpu": 8},
        "limits": {"nvidia.com/gpu": 8},
    }
    assert {"name": "gib", "mountPath": "/usr/local/gib"} in container["volumeMounts"]
    env = _env(docs)
    expected = {
        "GCSFS_SUBSYSTEM_ACCELERATOR": "gpu",
        "GCSFS_SUBSYSTEM_ACCELERATOR_MODEL": "NVIDIA H200",
        "GCSFS_SUBSYSTEM_DEVICES_PER_NODE": "8",
        "GCSFS_SUBSYSTEM_NODES": str(nodes),
        "MACHINE_TYPE": "a3-ultragpu-8g",
        "GLOO_SOCKET_IFNAME": "eth0",
        "NCCL_PLUGIN_PATH": "/usr/local/gib/lib64:/usr/local/nvidia/lib64",
        "NCCL_INIT_SCRIPT": "/usr/local/gib/scripts/set_nccl_env.sh",
        "NCCL_SOCKET_IFNAME": "eth0,eth1",
        "NCCL_TUNER_CONFIG_PATH": "/usr/local/gib/configs/tuner_config_a3u.txtpb",
        "NCCL_DEBUG": "WARN",
        "SSB_IMAGE": _GPU_IMAGE,
    }
    assert {k: env.get(k) for k in expected} == expected
    for absent in (
        "NCCL_SOCKET_FAMILY",
        "GCSFS_SUBSYSTEM_RDZV_PORT",
        "SSB_TPU_TOPOLOGY",
        "SSB_MACHINE_TYPE_DEFAULT",
    ):
        assert absent not in env, absent
    assert env["GCSFS_SUBSYSTEM_LEADER_ADDR"] == (
        f"ssb-save-{nodes}n-abcd-workload-0-0.ssb-save-{nodes}n-abcd."
        "default.svc.cluster.local"
    )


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
    for absent in ("hostNetwork", "dnsPolicy", "initContainers", "affinity"):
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
        ("ssb-save-1n-abcd", ("--set", "accelerator=tpu"), "tpu.serviceAccount"),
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


def test_chart_defaults_to_upstream_gcsfs_repo():
    values = yaml.safe_load(open(os.path.join(_CHART_DIR, "values.yaml")))
    assert values["gcsfsRepo"] == "https://github.com/fsspec/gcsfs.git"
    for knob in ("rdzvPort", "network", "pinZone"):
        assert knob not in values, knob
    assert "coresPerChip" not in values["tpu"]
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
  echo "autoload=${{TORCH_DEVICE_BACKEND_AUTOLOAD-unset}} topo=$TORCH_TPU_TOPOLOGY rank=$NODE_RANK" > "{seen}"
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
    assert seen.read_text().strip() == "autoload=unset topo=2,2,2,2 rank=1"
    assert "TOPO=2,2,2,2\nADDRS=h0:8070,h1:8070\nRAW=\n" in proc.stdout
    assert "tpu_node_rank=1" in proc.stdout


def test_launcher_gpu_sources_gib_env_before_python(tmp_path):
    seen = tmp_path / "seen.txt"
    init_script = tmp_path / "set_nccl_env.sh"
    init_script.write_text('export NCCL_CONF_FILE="/usr/local/gib/scripts/nccl.conf"\n')
    bin_dir = _fake_bin(
        tmp_path,
        "python3",
        f'echo "LD=$LD_LIBRARY_PATH CONF=$NCCL_CONF_FILE" > "{seen}"\nexit 3\n',
    )
    env = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        GCSFS_SUBSYSTEM_ACCELERATOR="gpu",
        NCCL_INIT_SCRIPT=str(init_script),
        NCCL_PLUGIN_PATH="/usr/local/gib/lib64:/usr/local/nvidia/lib64",
        LD_LIBRARY_PATH="/opt/image/lib",
    )
    proc = subprocess.run(["bash", _LAUNCHER], env=env, capture_output=True, text=True)
    assert proc.returncode == 3, proc.stdout + proc.stderr
    assert seen.read_text().strip() == (
        "LD=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/gib/lib64:"
        "/usr/local/nvidia/lib64:/opt/image/lib "
        "CONF=/usr/local/gib/scripts/nccl.conf"
    )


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


def test_launcher_has_no_probe_or_fallback_paths():
    text = open(_LAUNCHER).read()
    assert "metadata.google.internal" not in text
    assert "--without-pip" in text
    assert 'git -C "$dest" fetch origin' not in text
    assert '[[ "$RUN_RC" -eq 0 ]]' not in text
    assert "[[ -f /results/results.csv ]]" in text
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


# Interim: run-gke.sh tests from before the lifecycle rewrite.


def _render_chart(release_name: str, *extra_args: str) -> subprocess.CompletedProcess:
    cmd = ["helm", "template", release_name, _CHART_DIR, *extra_args]
    return subprocess.run(cmd, capture_output=True, text=True)


def _docs_by_kind(rendered_yaml: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for doc in yaml.safe_load_all(rendered_yaml):
        if not doc:
            continue
        out.setdefault(doc["kind"], []).append(doc)
    return out


_BASE_GPU_ARGS = [
    "--accelerator",
    "gpu",
    "--kube-context",
    "gke_my-project_europe-west1_my-gpu-cluster",
    "--project",
    "my-project",
    "--location",
    "europe-west1",
    "--zone",
    "europe-west1-b",
]


_BASE_TPU_ARGS = [
    "--accelerator",
    "tpu",
    "--kube-context",
    "gke_my-tpu-project_us-central1_my-tpu-cluster",
    "--project",
    "my-bucket-project",
    "--location",
    "us-central1",
    "--zone",
    "us-central1-c",
]


def test_run_gke_dry_run_one_release_per_node_count(tmp_path):
    assert os.path.isfile(_RUN_GKE), f"missing {_RUN_GKE}"
    subprocess.run(["bash", "-n", _RUN_GKE], check=True)

    # Stub python binary that returns [1, 2] for --list-node-counts.
    stub_py = tmp_path / "stub_python.sh"
    stub_py.write_text("#!/usr/bin/env bash\necho '[1, 2]'\n")
    stub_py.chmod(0o755)

    env = dict(os.environ, SSB_PYTHON=str(stub_py))
    proc = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *_BASE_TPU_ARGS,
            "--tpu-placement-policy",
            "my-placement-policy",
            "--group",
            "checkpointing/pytorch_save",
            "--results-uri",
            "gs://test-results/ssb",
            "--commit",
            "deadbeef",
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    install_lines = [
        line.strip() for line in proc.stdout.splitlines() if "helm install" in line
    ]
    assert len(install_lines) == 2, proc.stdout
    for line, expected_nodes in zip(install_lines, ("1", "2")):
        match = re.search(r"helm install\s+(\S+)", line)
        assert match is not None, line
        release = match.group(1)
        assert len(release) <= 20, f"release name too long: {release!r}"
        assert f"-{expected_nodes}n-" in release, release
        assert f"nodes={expected_nodes}" in line
        assert "accelerator=tpu" in line


def test_run_gke_dry_run_accepts_kube_context_and_queue_name(tmp_path):
    stub_py = tmp_path / "stub_python.sh"
    stub_py.write_text("#!/usr/bin/env bash\necho '[1]'\n")
    stub_py.chmod(0o755)

    env = dict(os.environ, SSB_PYTHON=str(stub_py))
    proc = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *_BASE_GPU_ARGS,
            "--queue-name",
            "default",
            "--group",
            "dataloading/webdataset",
            "--results-uri",
            "gs://test-results/ssb",
            "--commit",
            "deadbeef",
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--kube-context gke_my-project_europe-west1_my-gpu-cluster" in proc.stdout
    assert "kueueQueue=default" in proc.stdout


def test_run_gke_resolves_repo_root_from_other_cwd(tmp_path):
    # Create a fake cwd containing a broken gcsfs/ package that would shadow REPO_ROOT
    # if run-gke.sh ran python -m from the caller's cwd instead of REPO_ROOT.
    other_cwd = tmp_path / "other"
    (other_cwd / "gcsfs").mkdir(parents=True)
    (other_cwd / "gcsfs" / "__init__.py").write_text(
        "raise RuntimeError('imported shadowed gcsfs from caller cwd')\n"
    )
    proc = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *_BASE_GPU_ARGS,
            "--group",
            "dataloading/webdataset",
            "--results-uri",
            "gs://test-results/ssb",
            "--commit",
            "deadbeef",
            "--dry-run",
        ],
        cwd=str(other_cwd),
        env=dict(os.environ, SSB_PYTHON=sys.executable),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "helm install" in proc.stdout


def test_run_gke_fetches_logs_by_jobset_label_selector(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    kubectl_log = tmp_path / "kubectl.log"
    rel_file = tmp_path / "release.txt"
    (bin_dir / "helm").write_text(
        f"#!/usr/bin/env bash\n"
        f'if [[ "$1" == "install" ]]; then echo "$2" > "{rel_file}"; fi\n'
        f"exit 0\n"
    )
    (bin_dir / "helm").chmod(0o755)
    (bin_dir / "kubectl").write_text(
        f"#!/usr/bin/env bash\n"
        f'echo "$@" >> "{kubectl_log}"\n'
        f'if [[ "$*" == *"get jobset"* ]]; then\n'
        f'  printf "%s\\tCompleted=True \\n" "$(cat "{rel_file}")"\n'
        f"fi\n"
        f"exit 0\n"
    )
    (bin_dir / "kubectl").chmod(0o755)
    stub_py = tmp_path / "stub_python.sh"
    stub_py.write_text("#!/usr/bin/env bash\necho '[1]'\n")
    stub_py.chmod(0o755)

    env = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        SSB_PYTHON=str(stub_py),
        SSB_POLL_SECONDS="0",
    )
    subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *_BASE_GPU_ARGS,
            "--group",
            "dataloading/webdataset",
            "--results-uri",
            "gs://test-results/ssb",
            "--commit",
            "deadbeef",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    log_calls = [
        line for line in kubectl_log.read_text().splitlines() if " logs " in line
    ]
    assert len(log_calls) == 1, log_calls
    assert "jobset.sigs.k8s.io/jobset-name=" in log_calls[0], log_calls[0]
    assert "batch.kubernetes.io/job-completion-index=0" in log_calls[0], log_calls[0]


@pytest.mark.skipif(not _HAS_HELM, reason="helm CLI not installed")
def test_run_gke_escapes_helm_set_string_and_checks_missing_arg(tmp_path):
    import shlex

    stub_py = tmp_path / "stub_python.sh"
    stub_py.write_text("#!/usr/bin/env bash\necho '[1]'\n")
    stub_py.chmod(0o755)
    env = dict(os.environ, SSB_PYTHON=str(stub_py))

    # Missing option value must exit non-zero cleanly rather than unbound $2.
    bad = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *_BASE_GPU_ARGS,
            "--group",
            "dataloading/webdataset",
            "--results-uri",
            "gs://b/r",
            "--filter",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 2
    assert "requires a value" in bad.stderr

    # Comma in --filter must not split into an injected Helm value override.
    injected_filter = "a,gcsfsRepo=https://evil.example/repo.git"
    proc = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *_BASE_GPU_ARGS,
            "--group",
            "dataloading/webdataset",
            "--results-uri",
            "gs://test-results/ssb",
            "--repo",
            "https://github.com/fsspec/gcsfs.git",
            "--commit",
            "deadbeef",
            "--filter",
            injected_filter,
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    cmd_line = next(l for l in proc.stdout.splitlines() if "helm install" in l)
    tokens = shlex.split(cmd_line)
    # Turn `helm install <release> <chart> ...` into `helm template <release> <chart> ...`
    assert tokens[:2] == ["helm", "install"]
    rest = list(tokens[2:])
    ctx_idx = rest.index("--kube-context")
    del rest[ctx_idx : ctx_idx + 2]
    template_cmd = ["helm", "template", *rest]
    rendered = subprocess.run(template_cmd, capture_output=True, text=True)
    assert rendered.returncode == 0, rendered.stdout + rendered.stderr
    docs = _docs_by_kind(rendered.stdout)
    pod_spec = docs["JobSet"][0]["spec"]["replicatedJobs"][0]["template"]["spec"][
        "template"
    ]["spec"]
    c_env = {
        e["name"]: e["value"] for e in pod_spec["containers"][0]["env"] if "value" in e
    }
    assert c_env["SSB_FILTER"] == injected_filter
    assert c_env["GCSFS_REPO"] == "https://github.com/fsspec/gcsfs.git"


def test_run_gke_list_node_counts_passes_bucket_type(tmp_path):
    args_log = tmp_path / "list_args.txt"
    stub_py = tmp_path / "stub_python.sh"
    stub_py.write_text(f'#!/usr/bin/env bash\necho "$@" > "{args_log}"\necho "[1]"\n')
    stub_py.chmod(0o755)
    env = dict(os.environ, SSB_PYTHON=str(stub_py))
    subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *_BASE_GPU_ARGS,
            "--group",
            "dataloading/webdataset",
            "--bucket-type",
            "zonal",
            "--results-uri",
            "gs://test-results/ssb",
            "--commit",
            "deadbeef",
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    logged = args_log.read_text()
    assert "--bucket-type zonal" in logged, logged


def test_run_gke_requires_cluster_params():
    proc = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            "--accelerator",
            "gpu",
            "--project",
            "my-project",
            "--location",
            "europe-west1",
            "--zone",
            "europe-west1-b",
            "--group",
            "dataloading/webdataset",
            "--results-uri",
            "gs://test-results/ssb",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "--kube-context is required" in proc.stderr


def test_run_gke_dry_run_batches_by_exact_case_ids(tmp_path):
    import json
    import shlex

    cases = [
        {"id": "c1", "nodes": 1},
        {"id": "c2", "nodes": 1},
        {"id": "c3", "nodes": 1},
        {"id": "c4", "nodes": 1},
        {"id": "c5", "nodes": 1},
        {"id": "c6", "nodes": 2},
    ]
    stub_py = tmp_path / "stub_python.sh"
    stub_py.write_text(f"#!/usr/bin/env bash\necho '{json.dumps(cases)}'\n")
    stub_py.chmod(0o755)
    proc = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *_BASE_TPU_ARGS,
            "--tpu-placement-policy",
            "my-placement-policy",
            "--group",
            "checkpointing/pytorch_save",
            "--results-uri",
            "gs://test-results/ssb",
            "--commit",
            "deadbeef",
            "--max-cases-per-release",
            "2",
            "--dry-run",
        ],
        env=dict(os.environ, SSB_PYTHON=str(stub_py)),
        capture_output=True,
        text=True,
        check=True,
    )
    install_lines = [l for l in proc.stdout.splitlines() if "helm install" in l]
    assert len(install_lines) == 4, install_lines
    seen_chunks = []
    for line in install_lines:
        tokens = shlex.split(line)
        kv = {}
        for i, tok in enumerate(tokens):
            if tok in ("--set", "--set-string") and i + 1 < len(tokens):
                k, v = tokens[i + 1].split("=", 1)
                kv[k] = v
        seen_chunks.append((kv["nodes"], kv["cases"].split()))
    assert seen_chunks == [
        ("1", ["c1", "c2"]),
        ("1", ["c3", "c4"]),
        ("1", ["c5"]),
        ("2", ["c6"]),
    ]


def test_run_gke_dry_run_sets_labels_layout_and_pin(tmp_path):
    stub_py = tmp_path / "stub_python.sh"
    stub_py.write_text("#!/usr/bin/env bash\necho '[1]'\n")
    stub_py.chmod(0o755)
    proc = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *_BASE_GPU_ARGS,
            "--namespace",
            "custom-ns",
            "--group",
            "dataloading/webdataset",
            "--bucket-type",
            "zonal",
            "--results-uri",
            "gs://test-results/ssb",
            "--branch",
            "feat-x",
            "--run-id",
            "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0",
            "--build-id",
            "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0",
            "--infra-prefix",
            "my-prefix",
            "--requirements",
            "gcsfs==2026.9.0",
            "--require-amplification",
            "--commit",
            "deadbeef",
            "--dry-run",
        ],
        env=dict(os.environ, SSB_PYTHON=str(stub_py)),
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout
    assert "--namespace custom-ns" in out
    assert "namespace=custom-ns" not in out
    assert "bucketType=zonal" in out
    assert "buildId=0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0" in out
    assert "infraPrefix=my-prefix" in out
    assert "resultsBranch=feat-x" in out
    assert "runId=0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0" in out
    assert "requireAmplification=true" in out
    assert "requirements=gcsfs==2026.9.0" in out


def test_run_gke_tpu_two_node_without_placement_policy_fails_early(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    helm_log = tmp_path / "helm.log"
    (bin_dir / "helm").write_text(f'#!/usr/bin/env bash\necho "$@" >> "{helm_log}"\n')
    (bin_dir / "helm").chmod(0o755)
    stub_py = tmp_path / "stub_python.sh"
    stub_py.write_text("#!/usr/bin/env bash\necho '[1, 2]'\n")
    stub_py.chmod(0o755)
    proc = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *_BASE_TPU_ARGS,
            "--group",
            "checkpointing/pytorch_save",
            "--results-uri",
            "gs://test-results/ssb",
            "--commit",
            "deadbeef",
        ],
        env=dict(
            os.environ,
            PATH=f"{bin_dir}:{os.environ['PATH']}",
            SSB_PYTHON=str(stub_py),
        ),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "--tpu-placement-policy" in proc.stderr
    assert not helm_log.exists()


def test_run_gke_deadline_uninstalls_all_active_releases(tmp_path):
    import json

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    helm_log = tmp_path / "helm.log"
    (bin_dir / "helm").write_text(
        f'#!/usr/bin/env bash\necho "$@" >> "{helm_log}"\nexit 0\n'
    )
    (bin_dir / "helm").chmod(0o755)
    (bin_dir / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
    (bin_dir / "kubectl").chmod(0o755)

    cases = [{"id": "c1", "nodes": 1}, {"id": "c2", "nodes": 1}]
    stub_py = tmp_path / "stub_python.sh"
    stub_py.write_text(f"#!/usr/bin/env bash\necho '{json.dumps(cases)}'\n")
    stub_py.chmod(0o755)

    proc = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *_BASE_GPU_ARGS,
            "--group",
            "dataloading/webdataset",
            "--results-uri",
            "gs://test-results/ssb",
            "--commit",
            "deadbeef",
            "--max-cases-per-release",
            "1",
            "--max-concurrent",
            "2",
            "--deadline-seconds",
            "1",
        ],
        env=dict(
            os.environ,
            PATH=f"{bin_dir}:{os.environ['PATH']}",
            SSB_PYTHON=str(stub_py),
            SSB_POLL_SECONDS="0",
        ),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    lines = helm_log.read_text().splitlines()
    installed = [l.split()[1] for l in lines if l.startswith("install ")]
    uninstalled = [l.split()[1] for l in lines if l.startswith("uninstall ")]
    assert len(installed) == 2, lines
    assert set(installed) == set(uninstalled), (installed, uninstalled)


def test_run_gke_partial_batch_failure_exits_nonzero_after_all_finish(tmp_path):
    import json

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    helm_log = tmp_path / "helm.log"
    releases_file = tmp_path / "releases.txt"
    (bin_dir / "helm").write_text(
        f"#!/usr/bin/env bash\n"
        f'echo "$@" >> "{helm_log}"\n'
        f'if [[ "$1" == "install" ]]; then echo "$2" >> "{releases_file}"; fi\n'
        f"exit 0\n"
    )
    (bin_dir / "helm").chmod(0o755)
    (bin_dir / "kubectl").write_text(
        f"#!/usr/bin/env bash\n"
        f'if [[ "$*" == *"get jobset"* ]]; then\n'
        f"  i=0\n"
        f"  while IFS= read -r rel; do\n"
        f'    [[ -n "$rel" ]] || continue\n'
        f"    if (( i == 0 )); then\n"
        f'      printf "%s\\tFailed=True \\n" "$rel"\n'
        f"    else\n"
        f'      printf "%s\\tCompleted=True \\n" "$rel"\n'
        f"    fi\n"
        f"    i=$((i + 1))\n"
        f'  done < "{releases_file}"\n'
        f"fi\n"
        f"exit 0\n"
    )
    (bin_dir / "kubectl").chmod(0o755)

    cases = [{"id": "c1", "nodes": 1}, {"id": "c2", "nodes": 1}]
    stub_py = tmp_path / "stub_python.sh"
    stub_py.write_text(f"#!/usr/bin/env bash\necho '{json.dumps(cases)}'\n")
    stub_py.chmod(0o755)

    proc = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *_BASE_GPU_ARGS,
            "--group",
            "dataloading/webdataset",
            "--results-uri",
            "gs://test-results/ssb",
            "--commit",
            "deadbeef",
            "--max-cases-per-release",
            "1",
            "--max-concurrent",
            "2",
        ],
        env=dict(
            os.environ,
            PATH=f"{bin_dir}:{os.environ['PATH']}",
            SSB_PYTHON=str(stub_py),
            SSB_POLL_SECONDS="0",
        ),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    lines = helm_log.read_text().splitlines()
    installed = [l.split()[1] for l in lines if l.startswith("install ")]
    uninstalled = [l.split()[1] for l in lines if l.startswith("uninstall ")]
    assert len(installed) == 2, lines
    assert set(installed) == set(uninstalled), (installed, uninstalled)


def test_run_gke_defaults_helm_driver_to_configmap_and_allows_override(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    driver_log = tmp_path / "driver.log"
    rel_file = tmp_path / "release.txt"
    (bin_dir / "helm").write_text(
        f"#!/usr/bin/env bash\n"
        f'echo "$1:${{HELM_DRIVER:-<unset>}}" >> "{driver_log}"\n'
        f'if [[ "$1" == "install" ]]; then echo "$2" > "{rel_file}"; fi\n'
        f"exit 0\n"
    )
    (bin_dir / "helm").chmod(0o755)
    (bin_dir / "kubectl").write_text(
        f"#!/usr/bin/env bash\n"
        f'if [[ "$*" == *"get jobset"* ]]; then\n'
        f'  printf "%s\\tCompleted=True \\n" "$(cat "{rel_file}")"\n'
        f"fi\n"
        f"exit 0\n"
    )
    (bin_dir / "kubectl").chmod(0o755)
    stub_py = tmp_path / "stub_python.sh"
    stub_py.write_text("#!/usr/bin/env bash\necho '[1]'\n")
    stub_py.chmod(0o755)

    base_cmd = [
        "bash",
        _RUN_GKE,
        *_BASE_GPU_ARGS,
        "--group",
        "dataloading/webdataset",
        "--results-uri",
        "gs://test-results/ssb",
        "--commit",
        "deadbeef",
    ]
    base_env = {k: v for k, v in os.environ.items() if k != "HELM_DRIVER"}
    base_env.update(
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        SSB_PYTHON=str(stub_py),
        SSB_POLL_SECONDS="0",
    )

    subprocess.run(base_cmd, env=base_env, capture_output=True, text=True, check=True)
    assert driver_log.read_text().splitlines() == [
        "install:configmap",
        "uninstall:configmap",
    ]

    driver_log.unlink()
    override_env = dict(base_env, HELM_DRIVER="secret")
    subprocess.run(
        base_cmd, env=override_env, capture_output=True, text=True, check=True
    )
    assert driver_log.read_text().splitlines() == [
        "install:secret",
        "uninstall:secret",
    ]


def test_run_gke_stale_filter_exits_nonzero_while_all_skipped_exits_zero(tmp_path):
    bad = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *_BASE_GPU_ARGS,
            "--group",
            "dataloading/webdataset",
            "--results-uri",
            "gs://test-results/ssb",
            "--commit",
            "deadbeef",
            "--filter",
            "no_such_case_xyz",
            "--dry-run",
        ],
        env=dict(os.environ, SSB_PYTHON=sys.executable),
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0, bad.stdout + bad.stderr

    stub_py = tmp_path / "stub_python.sh"
    stub_py.write_text("#!/usr/bin/env bash\necho '[]'\n")
    stub_py.chmod(0o755)
    ok = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *_BASE_TPU_ARGS,
            "--group",
            "checkpointing/pytorch_lightning",
            "--results-uri",
            "gs://test-results/ssb",
            "--commit",
            "deadbeef",
            "--dry-run",
        ],
        env=dict(os.environ, SSB_PYTHON=str(stub_py)),
        capture_output=True,
        text=True,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "No runnable cases" in ok.stdout


def test_run_gke_deadline_prevents_subsequent_batch_launch(tmp_path):
    import json

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    helm_log = tmp_path / "helm.log"
    rel_file = tmp_path / "release.txt"
    (bin_dir / "helm").write_text(
        f"#!/usr/bin/env bash\n"
        f'echo "$@" >> "{helm_log}"\n'
        f'if [[ "$1" == "install" ]]; then echo "$2" > "{rel_file}"; fi\n'
        f"exit 0\n"
    )
    (bin_dir / "helm").chmod(0o755)
    (bin_dir / "kubectl").write_text(
        f"#!/usr/bin/env bash\n"
        f'if [[ "$*" == *"get jobset"* ]]; then\n'
        f"  sleep 1.2\n"
        f'  printf "%s\\tCompleted=True \\n" "$(cat "{rel_file}")"\n'
        f"fi\n"
        f"exit 0\n"
    )
    (bin_dir / "kubectl").chmod(0o755)

    cases = [{"id": "c1", "nodes": 1}, {"id": "c2", "nodes": 1}]
    stub_py = tmp_path / "stub_python.sh"
    stub_py.write_text(f"#!/usr/bin/env bash\necho '{json.dumps(cases)}'\n")
    stub_py.chmod(0o755)

    proc = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *_BASE_GPU_ARGS,
            "--group",
            "dataloading/webdataset",
            "--results-uri",
            "gs://test-results/ssb",
            "--commit",
            "deadbeef",
            "--max-cases-per-release",
            "1",
            "--max-concurrent",
            "1",
            "--deadline-seconds",
            "1",
        ],
        env=dict(
            os.environ,
            PATH=f"{bin_dir}:{os.environ['PATH']}",
            SSB_PYTHON=str(stub_py),
            SSB_POLL_SECONDS="0",
        ),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    lines = helm_log.read_text().splitlines()
    installed = [l.split()[1] for l in lines if l.startswith("install ")]
    uninstalled = [l.split()[1] for l in lines if l.startswith("uninstall ")]
    assert len(installed) == 1, lines
    assert set(installed) == set(uninstalled), (installed, uninstalled)


def test_run_gke_deadline_diagnostics_queries_workloads_and_pods_events_separately(
    tmp_path,
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    kubectl_log = tmp_path / "kubectl.log"
    (bin_dir / "helm").write_text("#!/usr/bin/env bash\nexit 0\n")
    (bin_dir / "helm").chmod(0o755)
    (bin_dir / "kubectl").write_text(
        f"#!/usr/bin/env bash\n"
        f'echo "$@" >> "{kubectl_log}"\n'
        f'if [[ "$*" == *"workloads"* ]]; then\n'
        f'  echo "error: the server doesn\'t have a resource type \\"workloads\\"" >&2\n'
        f"  exit 1\n"
        f"fi\n"
        f"exit 0\n"
    )
    (bin_dir / "kubectl").chmod(0o755)

    stub_py = tmp_path / "stub_python.sh"
    stub_py.write_text("#!/usr/bin/env bash\necho '[1]'\n")
    stub_py.chmod(0o755)

    proc = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *_BASE_GPU_ARGS,
            "--group",
            "dataloading/webdataset",
            "--results-uri",
            "gs://test-results/ssb",
            "--commit",
            "deadbeef",
            "--deadline-seconds",
            "1",
        ],
        env=dict(
            os.environ,
            PATH=f"{bin_dir}:{os.environ['PATH']}",
            SSB_PYTHON=str(stub_py),
            SSB_POLL_SECONDS="0",
        ),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    k_lines = kubectl_log.read_text().splitlines()
    assert any(" get workloads" in l and "events" not in l for l in k_lines), k_lines
    assert any(" get pods,events" in l for l in k_lines), k_lines


def test_run_gke_default_bucket_prefix_uses_eight_hex_chars(tmp_path):
    stub_py = tmp_path / "stub_python.sh"
    stub_py.write_text("#!/usr/bin/env bash\necho '[1]'\n")
    stub_py.chmod(0o755)
    proc = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *_BASE_GPU_ARGS,
            "--group",
            "checkpointing/pytorch_save",
            "--results-uri",
            "gs://test-results/ssb",
            "--commit",
            "deadbeef",
            "--dry-run",
        ],
        env=dict(os.environ, SSB_PYTHON=str(stub_py)),
        capture_output=True,
        text=True,
        check=True,
    )
    rel_match = re.search(r"helm install\s+(\S+)", proc.stdout)
    assert rel_match is not None, proc.stdout
    release = rel_match.group(1)
    assert re.fullmatch(r"ssb-save-1n-[0-9a-f]{4}", release), release
    assert len(release) <= 20, release

    pref_match = re.search(r"bucketPrefix=(ssb-gpu-[0-9a-f]+)", proc.stdout)
    assert pref_match is not None, proc.stdout
    assert re.fullmatch(r"ssb-gpu-[0-9a-f]{8}", pref_match.group(1)), pref_match.group(
        1
    )


def test_run_gke_dry_run_accepts_future_group_with_bounded_release_name(tmp_path):
    stub_py = tmp_path / "stub_python.sh"
    stub_py.write_text("#!/usr/bin/env bash\necho '[16]'\n")
    stub_py.chmod(0o755)
    proc = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *_BASE_GPU_ARGS,
            "--group",
            "checkpointing/megatron_very_long_name",
            "--results-uri",
            "gs://test-results/ssb",
            "--commit",
            "deadbeef",
            "--dry-run",
        ],
        env=dict(os.environ, SSB_PYTHON=str(stub_py)),
        capture_output=True,
        text=True,
        check=True,
    )
    match = re.search(r"helm install\s+(\S+)", proc.stdout)
    assert match is not None, proc.stdout
    release = match.group(1)
    assert len(release) <= 20, release
    assert release.startswith("ssb-megatro-16n-"), release


@pytest.mark.parametrize(
    ("accelerator", "base_args"),
    [
        ("gpu", _BASE_GPU_ARGS),
        ("tpu", _BASE_TPU_ARGS),
    ],
)
def test_run_gke_default_prefix_has_8_hex(tmp_path, accelerator, base_args):
    stub_py = tmp_path / "stub_python.sh"
    stub_py.write_text("#!/usr/bin/env bash\necho '[1]'\n")
    stub_py.chmod(0o755)
    proc = subprocess.run(
        [
            "bash",
            _RUN_GKE,
            *base_args,
            "--group",
            "checkpointing/pytorch_save",
            "--results-uri",
            "gs://test-results/ssb",
            "--commit",
            "deadbeef",
            "--dry-run",
        ],
        env=dict(os.environ, SSB_PYTHON=str(stub_py)),
        capture_output=True,
        text=True,
        check=True,
    )
    pref_match = re.search(r"bucketPrefix=(\S+)", proc.stdout)
    assert pref_match is not None, proc.stdout
    prefix = pref_match.group(1)
    assert re.fullmatch(r"ssb-(gpu|tpu)-[0-9a-f]{8}", prefix), prefix
    assert prefix.startswith(f"ssb-{accelerator}-"), prefix
