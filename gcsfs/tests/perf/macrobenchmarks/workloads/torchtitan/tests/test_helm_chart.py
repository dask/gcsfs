"""Torch-free checks for the TorchTitan Helm chart, launcher, and common helpers.

Kept separate from ``test_torchtitan_workload.py`` (upstream GPU TorchTitan) and
``test_torchtitan_tpu_workload.py`` (google-pytorch TPU TorchTitan), which are
skipped when TorchTitan is absent, so these run without TorchTitan. Like all of
``gcsfs/tests/perf``, they are collected only with ``--run-benchmarks-infra``,
as in CI's ``pytest gcsfs/tests/perf/macrobenchmarks --run-benchmarks-infra``.
"""

from __future__ import annotations

import importlib.metadata
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

HELM_CHART_DIR = Path(__file__).resolve().parents[1] / "helm_chart"
LAUNCHER = HELM_CHART_DIR / "launcher.sh"
if str(HELM_CHART_DIR) not in sys.path:
    sys.path.insert(0, str(HELM_CHART_DIR))

import torchtitan_common as common  # noqa: E402

TPU_REQUIRED_SETS = (
    "accelerator=tpu",
    "serviceAccount=bench-ksa",
)


def _helm_bin() -> str:
    helm_bin = shutil.which("helm") or os.environ.get("HELM_BIN", "")
    if not helm_bin or not os.path.isfile(helm_bin):
        pytest.skip("helm binary not available")
    return helm_bin


def _render_raw(
    *sets: str,
    release: str = "tt-llama70b",
    values_files: tuple[str, ...] = (),
) -> subprocess.CompletedProcess:
    cmd = [
        _helm_bin(),
        "template",
        release,
        str(HELM_CHART_DIR),
        "-f",
        str(HELM_CHART_DIR / "values_base.yaml"),
    ]
    for filename in values_files:
        cmd += ["-f", str(HELM_CHART_DIR / filename)]
    for value in sets:
        # "string:key=value" passes the value with --set-string.
        if value.startswith("string:"):
            cmd += ["--set-string", value.removeprefix("string:")]
        else:
            cmd += ["--set", value]
    return subprocess.run(cmd, capture_output=True, text=True)


def _render(
    *sets: str,
    release: str = "tt-llama70b",
    values_files: tuple[str, ...] = (),
) -> list[dict]:
    result = _render_raw(*sets, release=release, values_files=values_files)
    assert result.returncode == 0, result.stderr
    return [doc for doc in yaml.safe_load_all(result.stdout) if doc]


def _config_map(resources: list[dict], suffix: str) -> dict:
    return next(
        r
        for r in resources
        if r.get("kind") == "ConfigMap" and r["metadata"]["name"].endswith(suffix)
    )


def _pod_spec(resources: list[dict]) -> dict:
    jobset = next(r for r in resources if r.get("kind") == "JobSet")
    return jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]


def _container(resources: list[dict]) -> dict:
    pod = _pod_spec(resources)
    return next(c for c in pod["containers"] if "command" in c)


def _container_env(resources: list[dict]) -> dict[str, str]:
    return {e["name"]: e.get("value") for e in _container(resources)["env"]}


class TestHelmChartRendering:
    def test_renders_gpu_dra_default(self):
        resources = _render(
            "workload.nodes=2",
            "workload.ranksPerNode=8",
            "gcsfs.datasetPath=gs://b/dataset16",
            "gcsfs.ckptWritePath=gs://b/checkpoints",
            "kueueQueue=gpu-queue",
        )
        kinds = {r["kind"] for r in resources}
        assert {"JobSet", "ConfigMap"} == kinds

        config = _config_map(resources, "-config")
        for filename in (
            "torchtitan_common.py",
            "torchtitan_train.py",
            "torchtitan_tpu_train.py",
        ):
            compile(config["data"][filename], filename, "exec")
        assert (
            "torchtitan @ git+https://github.com/pytorch/torchtitan.git@main"
            in config["data"]["requirements.txt"]
        )
        launcher = _config_map(resources, "-launcher")["data"]["launcher.sh"]
        assert "-m torchtitan.train" in launcher
        assert "-m torchtitan_tpu_train" in launcher
        assert "--rdzv_backend=static" in launcher

        jobset = next(r for r in resources if r.get("kind") == "JobSet")
        assert jobset["metadata"]["labels"]["kueue.x-k8s.io/queue-name"] == "gpu-queue"
        replicated = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]
        assert replicated["parallelism"] == 2
        assert (
            replicated["template"]["metadata"]["annotations"][
                "kueue.x-k8s.io/podset-preferred-topology"
            ]
            == "kubernetes.io/hostname"
        )
        pod = _pod_spec(resources)
        assert pod["affinity"]["podAntiAffinity"]
        assert not pod.get("hostNetwork")
        assert not pod.get("initContainers")
        assert pod["resourceClaims"] == [
            {"name": "rdma", "resourceClaimTemplateName": "default-rdma"}
        ]
        container = _container(resources)
        assert "securityContext" not in container
        assert container["resources"]["limits"]["nvidia.com/gpu"] == 8
        assert container["resources"]["claims"] == [{"name": "rdma"}]
        assert container["image"].startswith("nvcr.io/nvidia/pytorch:26.08-py3@sha256:")

        env = _container_env(resources)
        assert env["ACCELERATOR"] == "gpu"
        assert env["TORCHTITAN_MODEL"] == "llama3_70b"
        # A null model (e.g. --set workload.model=null) falls back to the default.
        null_model_env = _container_env(_render("workload.model=null"))
        assert null_model_env["TORCHTITAN_MODEL"] == "llama3_70b"
        assert env["EXPERT_PARALLEL_SIZE"] == "1"
        assert env["RANKS_PER_NODE"] == "8"
        assert "GPUS_PER_NODE" not in env
        # Empty values leave the defaults to the recipe.
        assert "ATTN_BACKEND" not in env
        assert "TRAINING_STRATEGY" not in env
        assert "PRECISION_DTYPE" not in env
        assert "OPTIM_MOMENT_DTYPE" not in env
        assert env["TORCH_NIGHTLY_INDEX"] == (
            "https://download.pytorch.org/whl/nightly/cu132"
        )
        assert env["GLOO_SOCKET_IFNAME"] == "eth0"
        assert env["DATASET_PATH"] == "gs://b/dataset16"
        assert env["CKPT_WRITE_PATH"] == "gs://b/checkpoints"
        for removed in (
            "TORCH_DISTRIBUTED_TARGET",
            "DATALOADER_NUM_WORKERS",
            "SHUFFLE_MAX_BUFFER_INPUT_SHARDS",
        ):
            assert removed not in env

    def test_renders_gpu_legacy_gib_fallback(self):
        gib_image = (
            "us-docker.pkg.dev/gce-ai-infra/gpudirect-gib/nccl-plugin-gib:v1.1.2"
        )
        resources = _render(
            "gpu.rdmaClaimTemplate=",
            f"network.gibVersion={gib_image}",
            "network.hostNetwork=true",
            "network.createHeadlessService=true",
        )
        assert "Service" in {r["kind"] for r in resources}
        pod = _pod_spec(resources)
        assert pod["hostNetwork"] is True
        assert "resourceClaims" not in pod
        assert any(c["name"] == "nccl-plugin-installer" for c in pod["initContainers"])
        container = _container(resources)
        assert container["securityContext"]["privileged"] is True
        assert "claims" not in container["resources"]
        assert _container_env(resources)["NCCL_PLUGIN_PATH"] == "/usr/local/gib/lib64"

    def test_renders_tpu_multinode(self):
        resources = _render(
            *TPU_REQUIRED_SETS,
            "workload.nodes=4",
            "workload.ranksPerNode=8",
            "zone=us-central1-c",
            "tpu.priority=medium",
            "tpu.durationMinutes=120",
            "tpu.multiNodePlacementPolicy=my-policy",
            "gcsfs.datasetPath=gs://b/dataset32",
            "gcsfs.ckptWritePath=gs://b/checkpoints",
        )
        jobset = next(r for r in resources if r.get("kind") == "JobSet")
        assert jobset["metadata"]["labels"]["kueue.x-k8s.io/priority-class"] == "medium"
        replicated = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]
        assert replicated["parallelism"] == 4
        assert (
            replicated["template"]["metadata"]["labels"]["declared-duration-minutes"]
            == "120"
        )

        pod = _pod_spec(resources)
        assert pod["serviceAccountName"] == "bench-ksa"
        assert pod["priorityClassName"] == "medium"
        assert not pod.get("hostNetwork")
        assert not pod.get("initContainers")
        assert "resourceClaims" not in pod
        assert pod["nodeSelector"] == {
            "cloud.google.com/gke-tpu-accelerator": "tpu7x",
            "cloud.google.com/gke-tpu-topology": "2x2x4",
            "cloud.google.com/placement-policy-name": "my-policy",
            "topology.kubernetes.io/zone": "us-central1-c",
        }
        assert pod["tolerations"] == [
            {"key": "google.com/tpu", "operator": "Exists", "effect": "NoSchedule"}
        ]

        container = _container(resources)
        assert "securityContext" not in container
        assert container["resources"]["limits"] == {"google.com/tpu": 4}
        assert "torch-tpu:0.3.0-rc1@sha256:" in container["image"]

        env = _container_env(resources)
        assert env["ACCELERATOR"] == "tpu"
        assert env["WORLD_SIZE"] == "32"
        assert env["RANKS_PER_NODE"] == "8"
        assert env["TPU_TOPOLOGY_HINT"] == "2,2,4,2"
        assert "TPU_LIBTPU_INIT_FLAGS" not in env
        assert env["GLOO_SOCKET_IFNAME"] == "eth0"
        assert "NCCL_DEBUG" not in env
        assert "TORCH_NIGHTLY_INDEX" not in env

    @pytest.mark.parametrize("priority", ["tpu.priority=", "tpu.priority=null"])
    def test_tpu_empty_priority_omits_priority_class(self, priority):
        resources = _render(*TPU_REQUIRED_SETS, "workload.nodes=1", priority)
        jobset = next(r for r in resources if r.get("kind") == "JobSet")
        labels = jobset["metadata"].get("labels") or {}
        assert "kueue.x-k8s.io/priority-class" not in labels
        assert "priorityClassName" not in _pod_spec(resources)

    def test_tpu_single_node_omits_gloo_ifname_and_anti_affinity(self):
        resources = _render(*TPU_REQUIRED_SETS, "workload.nodes=1")
        pod = _pod_spec(resources)
        assert "affinity" not in pod
        assert "GLOO_SOCKET_IFNAME" not in _container_env(resources)

    @pytest.mark.parametrize(
        ("sets", "hint"),
        [
            (("workload.nodes=2",), "2,2,2,2"),
            (("workload.nodes=4",), "2,2,4,2"),
            (("workload.nodes=16",), "4,4,4,2"),
            (("workload.nodes=32",), "4,4,8,2"),
            (("workload.nodes=64",), "4,8,8,2"),
            (("workload.nodes=1", "workload.ranksPerNode=4"), "2,2,1"),
        ],
    )
    def test_tpu_topology_hint(self, sets, hint):
        env = _container_env(_render(*TPU_REQUIRED_SETS, *sets))
        assert env["TPU_TOPOLOGY_HINT"] == hint

    def test_overrides_reach_container(self):
        resources = _render(
            "workload.image=example.com/custom:tag",
            "workload.attnBackend=varlen",
            "workload.trainingStrategy=fsdp_sharded",
            "workload.precisionDtype=bfloat16",
            "workload.optimMomentDtype=bfloat16",
            "workload.expertParallelSize=8",
        )
        assert _container(resources)["image"] == "example.com/custom:tag"
        env = _container_env(resources)
        assert env["ATTN_BACKEND"] == "varlen"
        assert env["TRAINING_STRATEGY"] == "fsdp_sharded"
        assert env["PRECISION_DTYPE"] == "bfloat16"
        assert env["OPTIM_MOMENT_DTYPE"] == "bfloat16"
        assert env["EXPERT_PARALLEL_SIZE"] == "8"

    @pytest.mark.parametrize(
        ("preset_file", "extra_sets", "expected_env", "expected_tpu_topo"),
        [
            (
                "values_qwen3_5_397b_gpu.yaml",
                (),
                {
                    "ACCELERATOR": "gpu",
                    "TORCHTITAN_MODEL": "qwen3_5_397b",
                    "TORCHTITAN_FLAVOR": "397B-A17B_mm",
                    "WORLD_SIZE": "96",
                    "TENSOR_PARALLEL_SIZE": "2",
                    "DATA_PARALLEL_SIZE": "24",
                    "PIPELINE_PARALLEL_SIZE": "2",
                    "EXPERT_PARALLEL_SIZE": "16",
                    "MODEL_ID": "gs://huggingface-model-weights/Qwen3.5-397B-A17B",
                },
                None,
            ),
            (
                "values_qwen3_5_397b_tpu.yaml",
                ("serviceAccount=bench-ksa",),
                {
                    "ACCELERATOR": "tpu",
                    "TORCHTITAN_MODEL": "qwen3_5_397b",
                    "TORCHTITAN_FLAVOR": "397B-A17B",
                    "WORLD_SIZE": "128",
                    "SEQ_LEN": "4096",
                    "PER_DEVICE_TRAIN_BATCH_SIZE": "3",
                    "TENSOR_PARALLEL_SIZE": "1",
                    "DATA_PARALLEL_SIZE": "128",
                    "PIPELINE_PARALLEL_SIZE": "1",
                    "EXPERT_PARALLEL_SIZE": "8",
                    "TPU_TOPOLOGY_HINT": "4,4,4,2",
                    "MODEL_ID": "gs://huggingface-model-weights/Qwen3.5-397B-A17B",
                },
                "4x4x4",
            ),
            (
                "values_deepseek_v3_671b_gpu.yaml",
                (),
                {
                    "ACCELERATOR": "gpu",
                    "TORCHTITAN_MODEL": "deepseek_v3_671b",
                    "TORCHTITAN_FLAVOR": "671B",
                    "WORLD_SIZE": "128",
                    "TENSOR_PARALLEL_SIZE": "1",
                    "DATA_PARALLEL_SIZE": "32",
                    "PIPELINE_PARALLEL_SIZE": "4",
                    "EXPERT_PARALLEL_SIZE": "8",
                    "PRECISION_DTYPE": "bfloat16",
                    "MODEL_ID": "gs://huggingface-model-weights/DeepSeek-V3.1-Base",
                },
                None,
            ),
        ],
    )
    def test_model_presets_render_valid_parallelism(
        self, preset_file, extra_sets, expected_env, expected_tpu_topo
    ):
        resources = _render(
            *extra_sets,
            release="tt-preset",
            values_files=(preset_file,),
        )
        env = _container_env(resources)
        for key, value in expected_env.items():
            assert env[key] == value, key
        assert env["DATASET_PATH"] == ""
        assert env["CKPT_WRITE_PATH"] == ""
        # Presets that keep the recipes' FP32 default leave PRECISION_DTYPE unset.
        # DeepSeek-V3 sets bfloat16 because FP32 runs out of memory on 16 nodes.
        assert env.get("PRECISION_DTYPE") == expected_env.get("PRECISION_DTYPE")
        # Every shipped preset must pass shared 6D parallelism validation.
        degrees = common.compute_parallelism_degrees(
            world_size=int(env["WORLD_SIZE"]),
            training_strategy=env["TRAINING_STRATEGY"],
            tp_size=int(env["TENSOR_PARALLEL_SIZE"]),
            dp_size=int(env["DATA_PARALLEL_SIZE"]),
            dp_replicate_size=int(env["DP_REPLICATE_SIZE"]),
            cp_size=int(env["CONTEXT_PARALLEL_SIZE"]),
            pp_size=int(env["PIPELINE_PARALLEL_SIZE"]),
            ep_size=int(env["EXPERT_PARALLEL_SIZE"]),
        )
        assert degrees.ep == int(env["EXPERT_PARALLEL_SIZE"])
        if expected_tpu_topo is not None:
            selector = _pod_spec(resources)["nodeSelector"]
            assert selector["cloud.google.com/gke-tpu-topology"] == expected_tpu_topo

    @pytest.mark.parametrize(
        "sets",
        [
            # A blank DRA template falls back to legacy gIB, even when null.
            (
                "gpu.rdmaClaimTemplate=null",
                "network.gibVersion=gcr.io/x/gib:v1",
                "network.hostNetwork=true",
            ),
            # A null gIB image means no installer, only the DRA claim.
            ("network.gibVersion=null",),
        ],
    )
    def test_null_values_match_validation(self, sets):
        resources = _render(*sets)
        pod = _pod_spec(resources)
        uses_gib = "initContainers" in pod
        assert uses_gib is ("resourceClaims" not in pod)
        assert ("securityContext" in _container(resources)) is uses_gib

    def test_zone_with_null_node_selector(self):
        pod = _pod_spec(_render("zone=europe-west1-b", "nodeSelector=null"))
        assert pod["nodeSelector"] == {"topology.kubernetes.io/zone": "europe-west1-b"}

    def test_zone_merges_with_node_selector(self):
        pod = _pod_spec(_render("zone=europe-west1-b", "nodeSelector.pool=a3-ultra"))
        assert pod["nodeSelector"] == {
            "pool": "a3-ultra",
            "topology.kubernetes.io/zone": "europe-west1-b",
        }

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("14400", 14400),
            ("0", None),
            ("string:activeDeadlineSeconds=0", None),
            ("string:activeDeadlineSeconds=", None),
        ],
    )
    def test_active_deadline_is_optional(self, value, expected):
        setting = (
            value if value.startswith("string:") else f"activeDeadlineSeconds={value}"
        )
        jobset = next(r for r in _render(setting) if r.get("kind") == "JobSet")
        job_spec = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]
        assert job_spec.get("activeDeadlineSeconds") == expected

    @pytest.mark.parametrize(
        ("release", "sets", "message"),
        [
            ("tt-llama70b", ("accelerator=cpu",), "accelerator must be 'gpu' or 'tpu'"),
            (
                "tt-llama70b",
                ("network.gibVersion=gcr.io/x/gib:v1",),
                "cannot both be set",
            ),
            (
                "tt-llama70b",
                ("network.hostNetwork=true",),
                "cannot claim the DRA RDMA devices",
            ),
            (
                "tt-llama70b",
                (
                    "zone=europe-west1-b",
                    "nodeSelector.topology\\.kubernetes\\.io/zone=europe-west1-c",
                ),
                "conflicts with nodeSelector",
            ),
            (
                "tt-llama70b",
                (
                    "kueueQueue=gpu-queue",
                    "workload.nodes=2",
                    "workload.ranksPerNode=2",
                ),
                "needs full nodes",
            ),
            (
                "this-release-name-is-too-long",
                TPU_REQUIRED_SETS,
                "<= 20 characters",
            ),
            (
                "tt-tpu",
                ("accelerator=tpu",),
                "serviceAccount must be set",
            ),
            (
                "tt-tpu",
                (*TPU_REQUIRED_SETS, "tpu.priority=high"),
                "tpu.priority must be empty or one of",
            ),
            (
                "tt-tpu",
                (*TPU_REQUIRED_SETS, "tpu.durationMinutes=181"),
                "tpu.durationMinutes must be in [1, 180]",
            ),
            (
                "tt-tpu",
                (*TPU_REQUIRED_SETS, "workload.nodes=3"),
                "no tpu.topology entry configured for workload.nodes=3",
            ),
            (
                "tt-tpu",
                (*TPU_REQUIRED_SETS, "workload.ranksPerNode=6"),
                "must equal tpu.chipsPerNode or 2x it",
            ),
            (
                "tt-tpu",
                (*TPU_REQUIRED_SETS, "tpu.chipsPerNode=0"),
                "must equal tpu.chipsPerNode or 2x it",
            ),
            (
                "tt-tpu",
                (*TPU_REQUIRED_SETS, "network.gibVersion=gcr.io/x/gib:v1"),
                "only supported when accelerator=gpu",
            ),
            (
                "tt-tpu",
                (*TPU_REQUIRED_SETS, "network.hostNetwork=true"),
                "only supported with legacy gIB on accelerator=gpu",
            ),
            (
                "tt-tpu",
                (
                    *TPU_REQUIRED_SETS,
                    "nodeSelector.cloud\\.google\\.com/gke-tpu-topology=2x2x8",
                ),
                "conflicts with the chart's",
            ),
            (
                "tt-llama70b",
                ("workload.model=unknown_model",),
                "workload.model must be one of",
            ),
            (
                "tt-llama70b",
                ("workload.precisionDtype=float16",),
                "workload.precisionDtype must be empty",
            ),
            (
                "tt-llama70b",
                ("workload.optimMomentDtype=float16",),
                "workload.optimMomentDtype must be empty",
            ),
            (
                "tt-llama70b",
                ("workload.model=qwen3_5_397b",),
                'workload.modelFlavor="70B" is not a qwen3_5_397b flavor',
            ),
            (
                "tt-llama70b",
                ("workload.modelFlavor=397B-A17B_mm",),
                "is not a llama3_70b flavor",
            ),
            (
                "tt-tpu",
                (
                    *TPU_REQUIRED_SETS,
                    "workload.model=qwen3_5_397b",
                    "workload.modelFlavor=397B-A17B_mm",
                ),
                "is not a qwen3_5_397b flavor on accelerator=tpu",
            ),
            (
                "tt-tpu",
                (*TPU_REQUIRED_SETS, "workload.model=deepseek_v3_671b"),
                "workload.model=deepseek_v3_671b is only supported when accelerator=gpu",
            ),
            (
                "tt-llama70b",
                ("workload.model=deepseek_v3_671b",),
                'workload.modelFlavor="70B" is not a deepseek_v3_671b flavor',
            ),
            (
                "tt-tpu",
                (*TPU_REQUIRED_SETS, "workload.optimMomentDtype=bfloat16"),
                "workload.optimMomentDtype is only supported when accelerator=gpu",
            ),
        ],
    )
    def test_validation_rejects_invalid_values(self, release, sets, message):
        result = _render_raw(*sets, release=release)
        assert result.returncode != 0
        assert message in result.stderr

    def test_empty_model_flavor_uses_recipe_default(self):
        env = _container_env(
            _render("workload.model=qwen3_5_397b", "workload.modelFlavor=")
        )
        assert env["TORCHTITAN_FLAVOR"] == ""

    def test_run_id_is_unique_per_install(self):
        env = _container_env(_render())
        assert re.fullmatch(r"tt-llama70b-\d{8}-\d{6}", env["RUN_ID"])

    def test_defaults_do_not_point_at_personal_buckets(self):
        env = _container_env(_render())
        assert env["DATASET_PATH"] == ""
        assert env["CKPT_WRITE_PATH"] == ""
        assert env["MODEL_ID"] == "gs://huggingface-model-weights/Llama-3.1-8B"

    def test_default_checkpoint_schedule_exercises_purge(self):
        values = yaml.safe_load((HELM_CHART_DIR / "values_base.yaml").read_text())
        workload = values["workload"]
        steps = int(workload["steps"])
        interval = int(workload["ckptWriterInterval"])
        keep = int(workload["ckptToKeep"])
        assert keep == 0 or keep >= 2
        saves = len(set(range(interval, steps + 1, interval)) | {steps})
        assert saves >= keep + 1


class TestLauncherFailFast:
    BASE = {
        "ACCELERATOR": "gpu",
        "DATASET_PATH": "gs://b/dataset16",
        "CKPT_WRITE_PATH": "gs://b/checkpoints",
        "CKPT_LOAD_PATH": "",
        "MODEL_ID": "gs://b/models/Llama-3.1-8B",
    }

    def _run(self, **overrides: str) -> subprocess.CompletedProcess:
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        env.update(self.BASE)
        env.update(overrides)
        return subprocess.run(
            ["bash", str(LAUNCHER)],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_syntax(self):
        subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"ACCELERATOR": "cpu"}, "ACCELERATOR must be 'gpu' or 'tpu'"),
            ({"DATASET_PATH": ""}, "gcsfs.datasetPath"),
            ({"CKPT_WRITE_PATH": ""}, "gcsfs.ckptWritePath"),
            ({"MODEL_ID": "meta-llama/Llama-3.1-8B"}, "must be a gs:// path"),
            ({"MODEL_ID": ""}, "must be a gs:// path"),
            (
                {"ACCELERATOR": "tpu", "NNODES": "2", "TPU_TOPOLOGY_HINT": ""},
                "TPU_TOPOLOGY_HINT is required",
            ),
            (
                {"TORCHTITAN_MODEL": "unknown_model"},
                "TORCHTITAN_MODEL must be one of",
            ),
            (
                {"ACCELERATOR": "tpu", "TORCHTITAN_MODEL": "deepseek_v3_671b"},
                "TORCHTITAN_MODEL=deepseek_v3_671b is only supported when ACCELERATOR=gpu",
            ),
        ],
    )
    def test_rejects_missing_inputs(self, overrides, message):
        result = self._run(**overrides)
        assert result.returncode == 1
        assert message in result.stderr

    def _bash(self, script: str, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", "-c", f'source "{LAUNCHER}"\n{script}'],
            env={
                # The test interpreter is the launcher's python3.
                "PATH": f"{Path(sys.executable).parent}:{os.environ.get('PATH', '')}",
                **env,
            },
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_parse_tpu_slice_env_keeps_empty_fields(self):
        raw = "export TORCH_TPU_SLICEBUILDER_ADDRESSES='a:1,b:2'\nexport NODE_RANK=1\n"
        result = self._bash(
            'mapfile -t f < <(parse_tpu_slice_env "$RAW")\n' 'printf "[%s]" "${f[@]}"',
            RAW=raw,
        )
        assert result.returncode == 0, result.stderr
        # A missing topology stays empty instead of shifting the addresses.
        assert result.stdout == "[][a:1,b:2][1]"

    @pytest.mark.parametrize("assigned_rank", ["0", "1"])
    def test_collect_tpu_slice_env_checks_node_rank(self, tmp_path, assigned_rank):
        fake = tmp_path / "torch" / "tpu"
        fake.mkdir(parents=True)
        (tmp_path / "torch" / "__init__.py").write_text("")
        (fake / "__init__.py").write_text("")
        (fake / "distributed.py").write_text(
            "import os\n"
            "print('export TORCH_TPU_TOPOLOGY=2,2,4,2')\n"
            "print(\"export TORCH_TPU_SLICEBUILDER_ADDRESSES='a:1,b:2'\")\n"
            "print('export NODE_RANK=' + os.environ['FAKE_NODE_RANK'])\n"
        )
        result = self._bash(
            "collect_tpu_slice_env\n"
            'echo "topo=$TORCH_TPU_TOPOLOGY addrs=$TORCH_TPU_SLICEBUILDER_ADDRESSES"',
            PYTHONPATH=str(tmp_path),
            FAKE_NODE_RANK=assigned_rank,
            NODE_RANK="0",
            TPU_TOPOLOGY_HINT="2,2,4,2",
            RANKS_PER_NODE="8",
        )
        if assigned_rank == "0":
            assert result.returncode == 0, result.stderr
            assert "topo=2,2,4,2 addrs=a:1,b:2" in result.stdout
        else:
            assert result.returncode == 1
            assert "assigned node rank 1, but this pod is NODE_RANK=0" in result.stderr

    def test_run_forwarding_signals_forwards_term(self, tmp_path):
        child = tmp_path / "child.sh"
        child.write_text(
            "trap 'kill \"$sleeper\"; exit 7' TERM\n"
            "sleep 30 >/dev/null &\n"
            "sleeper=$!\n"
            "wait\n"
        )
        proc = subprocess.Popen(
            [
                "bash",
                "-c",
                f'source "{LAUNCHER}"\n'
                f'run_forwarding_signals bash "{child}" || echo "rc=$?"',
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        time.sleep(1)
        start = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        out, _ = proc.communicate(timeout=10)
        assert "rc=7" in out
        assert time.monotonic() - start < 5

    @pytest.mark.parametrize(
        ("accelerator", "model", "expected_recipe"),
        [
            ("gpu", "llama3_70b", "llama3_70b_gcsfs"),
            ("gpu", "qwen3_5_397b", "qwen3_5_397b_gcsfs"),
            ("gpu", "deepseek_v3_671b", "deepseek_v3_671b_gcsfs"),
            ("tpu", "llama3_70b", "llama3_70b_tpu_gcsfs"),
            ("tpu", "qwen3_5_397b", "qwen3_5_397b_tpu_gcsfs"),
        ],
    )
    def test_default_torchtitan_config_routing(
        self, accelerator, model, expected_recipe
    ):
        result = self._bash(f'default_torchtitan_config "{accelerator}" "{model}"')
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == expected_recipe

    @pytest.mark.parametrize(
        ("cuda_major", "expected_requirement"),
        [
            ("12", "flash-attn-4[cu13]>=4.0.0b38"),
            ("10", "flash-attn-4[cu13]>=4.0.0b38"),
            ("9", "flash-attn-3"),
            ("8", ""),
        ],
    )
    def test_flash_attn_requirement_matches_gpu_arch(
        self, cuda_major, expected_requirement
    ):
        result = self._bash(f'flash_attn_requirement "{cuda_major}"')
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == expected_requirement

    def test_write_pip_inputs_pins_installed_and_strips_them(self, tmp_path):
        src = tmp_path / "reqs.txt"
        src.write_text(
            "# comment\n-r other.txt\npytest>=8\ntorch_tpu==0.3.0\n"
            "gcsfs\ntokamax==0.0.17\n\n"
        )
        constraints = tmp_path / "constraints.txt"
        dst = tmp_path / "filtered.txt"
        subprocess.run(
            [
                "bash",
                "-c",
                f'source "{LAUNCHER}" && write_pip_inputs "$1" "$2" "$3"',
                "_",
                str(constraints),
                str(src),
                str(dst),
            ],
            check=True,
            env={
                # The test interpreter (with pytest installed) is the launcher's python3.
                "PATH": f"{Path(sys.executable).parent}:{os.environ.get('PATH', '')}",
                # torch-tpu is not installed here, so it is neither pinned nor stripped.
                "PIN_PACKAGES": "pytest torch-tpu",
            },
        )
        assert constraints.read_text() == (
            f"pytest=={importlib.metadata.version('pytest')}\n"
        )
        assert dst.read_text() == (
            "# comment\n-r other.txt\ntorch_tpu==0.3.0\ntokamax==0.0.17\n\n"
        )


class TestCommonHelpers:
    def test_metric_emitters_write_each_line_once(self, monkeypatch):
        writes: list[str] = []

        class _Recorder:
            def write(self, text: str) -> int:
                writes.append(text)
                return len(text)

            def flush(self) -> None:
                pass

        monkeypatch.delenv("RANK", raising=False)
        monkeypatch.setattr(sys, "stdout", _Recorder())
        common.print_dataset_build(1.5, "gs://b/dataset16")
        common.print_data_wait(3, "setup_train_dataloader", 0.1, 0.2)
        common.print_step_metrics(2, 1.25, 1.0, 8)
        common.print_checkpoint_restore(1.0, 2.0, "gs://b/ckpts/run/step-1")
        common.print_checkpoint_save(2, 1.0, 3.0, "gs://b/ckpts/run/step-2")
        common.CheckpointDeleteLogBridge().filter(
            logging.LogRecord(
                common.CHECKPOINTER_LOGGER,
                logging.INFO,
                __file__,
                0,
                common.DELETED_MSG,
                ("gs://b/ckpts/run/step-1", 0.5),
                None,
            )
        )
        # One write per line: restore and save emit two lines each. print()
        # would write the text and the newline separately.
        assert len(writes) == 8
        assert all(w.endswith("\n") and w.count("\n") == 1 for w in writes)

    def test_concurrent_ranks_keep_metric_lines_whole(self):
        # torchrun runs every rank with `python -u` on one shared stdout pipe.
        child = (
            "import sys\n"
            f"sys.path.insert(0, {str(HELM_CHART_DIR)!r})\n"
            "import torchtitan_common as common\n"
            "for i in range(500):\n"
            "    common.print_data_wait(i, 'setup_train_dataloader', 0.1, 0.2,"
            " rank=int(sys.argv[1]))\n"
        )
        ranks = " & ".join(f'"$PY" -u -c "$CHILD" {rank}' for rank in range(8))
        result = subprocess.run(
            ["bash", "-c", f"{ranks}; wait"],
            env={"PY": sys.executable, "CHILD": child},
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        lines = result.stdout.splitlines()
        assert len(lines) == 8 * 500
        assert all(
            line.startswith("Data Wait : Rank : ") and line.count("Data Wait") == 1
            for line in lines
        )

    def test_compute_parallelism_degrees_5d(self):
        degrees = common.compute_parallelism_degrees(
            world_size=32,
            training_strategy="model_parallel_sharded",
            tp_size=2,
            dp_replicate_size=2,
            cp_size=2,
            pp_size=2,
        )
        assert (
            degrees.pp,
            degrees.dp_replicate,
            degrees.dp_shard,
            degrees.cp,
            degrees.tp,
        ) == (2, 2, 2, 2, 2)
        assert degrees.dp_degree == 4

    def test_compute_parallelism_degrees_fsdp_ignores_mp(self):
        degrees = common.compute_parallelism_degrees(
            world_size=16,
            training_strategy="fsdp_sharded",
            tp_size=4,
            cp_size=2,
            pp_size=2,
        )
        assert degrees.dp_shard == 16
        assert (
            degrees.tp,
            degrees.cp,
            degrees.pp,
            degrees.dp_replicate,
            degrees.ep,
        ) == (
            1,
            1,
            1,
            1,
            1,
        )

    def test_compute_parallelism_degrees_6d_ep(self):
        degrees = common.compute_parallelism_degrees(
            world_size=96,
            training_strategy="model_parallel_sharded",
            tp_size=2,
            dp_size=24,
            pp_size=2,
            ep_size=16,
        )
        assert (degrees.pp, degrees.dp_shard, degrees.tp, degrees.ep) == (2, 24, 2, 16)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            (
                {
                    "world_size": 16,
                    "training_strategy": "model_parallel_sharded",
                    "ep_size": 0,
                },
                "EXPERT_PARALLEL_SIZE must be >= 1",
            ),
            (
                {
                    "world_size": 16,
                    "training_strategy": "fsdp_sharded",
                    "ep_size": 4,
                },
                "EXPERT_PARALLEL_SIZE > 1 requires TRAINING_STRATEGY=",
            ),
            (
                {
                    "world_size": 16,
                    "training_strategy": "model_parallel_sharded",
                    "pp_size": 2,
                    "ep_size": 16,
                },
                "must be divisible by EXPERT_PARALLEL_SIZE",
            ),
        ],
    )
    def test_compute_parallelism_degrees_ep_validation(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            common.compute_parallelism_degrees(**kwargs)

    def test_load_run_params_and_empty_defaults(self, monkeypatch):
        env_values = {
            "DATASET_PATH": "gs://bench-data/shards/",
            "RUN_ID": "run-alpha-42",
            "TORCHTITAN_FLAVOR": "",
            "SEQ_LEN": "4096",
            "MAX_STEPS": "12",
            "PER_DEVICE_TRAIN_BATCH_SIZE": "3",
            "GRADIENT_ACCUMULATION_STEPS": "5",
            "WORLD_SIZE": "96",
            "TRAINING_STRATEGY": "",
            "TENSOR_PARALLEL_SIZE": "2",
            "DATA_PARALLEL_SIZE": "24",
            "DP_REPLICATE_SIZE": "3",
            "CONTEXT_PARALLEL_SIZE": "5",
            "PIPELINE_PARALLEL_SIZE": "7",
            "EXPERT_PARALLEL_SIZE": "11",
            "ATTN_BACKEND": "",
            "SHUFFLE_BUFFER_SIZE": "250",
            "TORCH_DISTRIBUTED_TIMEOUT_SECONDS": "1800",
            "CKPT_WRITE_PATH": "gs://bench-ckpt/out/",
            "CKPT_LOAD_PATH": "gs://bench-ckpt/seed/step-1",
            "CHECKPOINT_WRITE_INTERVAL": "25",
            "CKPT_TO_KEEP": "4",
            "LOCAL_TOKENIZER_PATH": "/dev/shm/tok-llama",
            "TORCHTITAN_DUMP_FOLDER": "",
            "PRECISION_DTYPE": "",
            "OPTIM_MOMENT_DTYPE": "bfloat16",
        }
        for key, value in env_values.items():
            monkeypatch.setenv(key, value)

        params = common.load_run_params(
            supported_flavors=("70B", "debugmodel"),
            default_training_strategy="model_parallel_sharded",
            default_attn_backend="flex",
        )
        assert params.dataset_path == "gs://bench-data/shards"
        assert params.run_id == "run-alpha-42"
        assert params.flavor == "70B"
        assert params.training_strategy == "model_parallel_sharded"
        assert params.attn_backend == "flex"
        assert params.precision_dtype == "float32"
        assert params.optim_moment_dtype == "bfloat16"
        assert params.ckpt_write_path == "gs://bench-ckpt/out"
        assert params.ckpt_interval == 12  # clamped to MAX_STEPS
        assert params.ckpt_to_keep == 4
        assert params.parallelism_kwargs() == {
            "world_size": 96,
            "training_strategy": "model_parallel_sharded",
            "tp_size": 2,
            "dp_size": 24,
            "dp_replicate_size": 3,
            "cp_size": 5,
            "pp_size": 7,
            "ep_size": 11,
        }
        assert params.dump_folder == "/tmp/torchtitan_outputs"
        assert params.step_token_counts(
            max_context_length=4096, num_pp_microbatches=2, dp_degree=24
        ) == (12288, 5 * 12288 * 2 * 24)
        assert params.warmup_steps(200, clamp_to_base=True) == 12
        assert params.warmup_steps(200, clamp_to_base=False) == 2

    @pytest.mark.parametrize(
        ("bad_env", "exc_type", "message"),
        [
            ({"DATASET_PATH": ""}, SystemExit, "DATASET_PATH"),
            ({"RUN_ID": ""}, SystemExit, "RUN_ID"),
            (
                {"TORCHTITAN_FLAVOR": "bogus"},
                ValueError,
                "Unsupported TORCHTITAN_FLAVOR",
            ),
            ({"SEQ_LEN": "0"}, ValueError, "SEQ_LEN must be >= 1"),
            ({"MAX_STEPS": "0"}, ValueError, "MAX_STEPS must be >= 1"),
            ({"WORLD_SIZE": "0"}, ValueError, "WORLD_SIZE must be >= 1"),
            ({"PRECISION_DTYPE": "fp8"}, ValueError, "PRECISION_DTYPE must be one of"),
            (
                {"OPTIM_MOMENT_DTYPE": "fp8"},
                ValueError,
                "OPTIM_MOMENT_DTYPE must be one of",
            ),
        ],
    )
    def test_load_run_params_validation(self, monkeypatch, bad_env, exc_type, message):
        monkeypatch.setenv("DATASET_PATH", "gs://bench-data/shards")
        monkeypatch.setenv("RUN_ID", "run-beta-7")
        for key in (
            "TORCHTITAN_FLAVOR",
            "SEQ_LEN",
            "MAX_STEPS",
            "WORLD_SIZE",
            "PRECISION_DTYPE",
            "OPTIM_MOMENT_DTYPE",
        ):
            monkeypatch.delenv(key, raising=False)
        for key, value in bad_env.items():
            monkeypatch.setenv(key, value)
        with pytest.raises(exc_type, match=message):
            common.load_run_params(
                supported_flavors=("70B", "debugmodel"),
                default_training_strategy="model_parallel_sharded",
                default_attn_backend="flex",
            )

    def test_checkpointer_kwargs_and_config_init_kwargs(self):
        load_only = common.checkpointer_kwargs(
            ckpt_write_path="",
            run_id="run-gamma-9",
            interval=0,
            keep_latest_k=3,
            ckpt_load_path="gs://bench-ckpt/seed/step-5",
        )
        assert load_only == {
            "folder": "checkpoint",
            "interval": 1,
            "keep_latest_k": 3,
            "last_save_model_only": False,
            "initial_load_path": "gs://bench-ckpt/seed/step-5",
            "initial_load_model_only": False,
            "load_only": True,
        }
        degrees = common.ParallelismDegrees(
            dp_replicate=1, dp_shard=8, tp=2, cp=1, pp=4, ep=2
        )
        merged = common.config_init_kwargs(degrees, {"ep": 16})
        assert merged["ep"] == 16
        assert merged["pp"] == 4
        assert merged["dp_shard"] == 8

    def test_maybe_exclude_incompatible_dataloader(self, capsys):
        excluded: list[str] = []
        assert (
            common.maybe_exclude_incompatible_dataloader(
                checkpoint_id="gs://b/step-1",
                current_dp_degree=4,
                exclude_from_loading=excluded,
                dp_ranks_fn=lambda _: {0, 1, 2, 3},
            )
            is False
        )
        assert excluded == []

        assert (
            common.maybe_exclude_incompatible_dataloader(
                checkpoint_id="gs://b/step-1",
                current_dp_degree=8,
                exclude_from_loading=excluded,
                dp_ranks_fn=lambda _: {0, 1, 2, 3},
            )
            is True
        )
        assert excluded == ["dataloader"]
        assert "Skipping dataloader state restore" in capsys.readouterr().out

    def test_delete_bridge_and_timed_batches(self, capsys):
        common.install_delete_bridge()
        common.install_delete_bridge()
        logger = logging.getLogger(common.CHECKPOINTER_LOGGER)
        old_level = logger.level
        logger.setLevel(logging.INFO)
        try:
            logger.info(common.DELETED_MSG, "gs://b/ckpts/run/step-15", 2.25)
        finally:
            logger.setLevel(old_level)

        items = list(common.iter_timed_batches(["mb0", "mb1"]))
        assert items == ["mb0", "mb1"]
        out = capsys.readouterr().out
        assert out.count("Finished deleting checkpoint") == 1
        assert "step-15 in 2.2500 seconds for global_step 15 from rank 0" in out
        assert "Fetch : 0 : Action : setup_train_dataloader" in out
        assert "Fetch : 2 : Action : [_TrainingEpochLoop].train_dataloader_next" in out

    def test_step_metrics_print_nan_for_pp_loss_sentinel(self, capsys):
        # Upstream reports -num_microbatches on ranks off the last PP stage.
        common.print_step_metrics(3, -2.0, 0.5, 8, rank=0)
        common.print_step_metrics(4, 12.8192, 0.25, 8, rank=0)
        out = capsys.readouterr().out
        assert "Global Rank: 0 | Step: 3 | Loss: nan | Step Time: 0.5000s" in out
        assert "Global Rank: 0 | Step: 4 | Loss: 12.8192 | Step Time: 0.2500s" in out

    def test_benchmark_metrics_mixin(self, monkeypatch, capsys):
        monkeypatch.delenv("RANK", raising=False)
        calls: list = []

        class _UpstreamTrainer:
            gradient_accumulation_steps = 2
            num_pp_microbatches = 1

            def train_step(self, data_iterator):
                calls.append("train_step")

            def train(self):
                calls.append("train")

        class _Metrics:
            def log_async(
                self, step, loss, max_loss, grad_norm, extra=None, *, num_flops
            ):
                calls.append(("log", step, loss, num_flops))

        class _Trainer(common.BenchmarkMetricsMixin, _UpstreamTrainer):
            def _benchmark_step(self):
                return 7

        metrics = _Metrics()
        trainer = _Trainer()
        trainer._init_benchmark_metrics(
            tokens_per_microbatch=4096,
            max_context_length=2048,
            dp_degree=4,
            metrics_processor=metrics,
            log_method="log_async",
        )
        assert trainer._samples_per_step == 2 * 2 * 1 * 4

        metrics.log_async(7, 1.25, 1.5, 0.1, num_flops=3.0)
        assert list(trainer._timed_batches(["mb0"])) == ["mb0"]
        trainer.train_step(iter(()))
        trainer.train()

        assert calls == [("log", 7, 1.25, 3.0), "train_step", "train"]
        out = capsys.readouterr().out
        assert "Global Rank: 0 | Step: 7 | Loss: 1.2500 |" in out
        assert "Throughput: " in out
        assert "|  [_TrainingEpochLoop].train_dataloader_next     |" in out
        assert trainer._fetch_count == 1
