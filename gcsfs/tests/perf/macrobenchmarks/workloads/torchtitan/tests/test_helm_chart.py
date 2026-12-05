"""Torch-free checks for the TorchTitan Helm chart, launcher, and common helpers.

Kept separate from ``test_torchtitan_workload.py`` (which needs TorchTitan
``main`` + Grain and is skipped in CI) so these always run under
``pytest gcsfs/``.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

HELM_CHART_DIR = Path(__file__).resolve().parents[1] / "helm_chart"
LAUNCHER = HELM_CHART_DIR / "launcher.sh"
if str(HELM_CHART_DIR) not in sys.path:
    sys.path.insert(0, str(HELM_CHART_DIR))

import torchtitan_common as common  # noqa: E402


def _render(*sets: str) -> list[dict]:
    helm_bin = shutil.which("helm") or os.environ.get("HELM_BIN", "")
    if not helm_bin or not os.path.isfile(helm_bin):
        pytest.skip("helm binary not available")
    cmd = [
        helm_bin,
        "template",
        "tt-llama70b",
        str(HELM_CHART_DIR),
        "-f",
        str(HELM_CHART_DIR / "values_base.yaml"),
    ]
    for value in sets:
        cmd += ["--set", value]
    rendered = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return [doc for doc in yaml.safe_load_all(rendered) if doc]


def _config_map(resources: list[dict], suffix: str) -> dict:
    return next(
        r
        for r in resources
        if r.get("kind") == "ConfigMap" and r["metadata"]["name"].endswith(suffix)
    )


def _container_env(resources: list[dict]) -> dict[str, str]:
    jobset = next(r for r in resources if r.get("kind") == "JobSet")
    pod = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]
    container = next(c for c in pod["containers"] if "command" in c)
    return {e["name"]: e.get("value") for e in container["env"]}


class TestHelmChartRendering:
    def test_renders_and_mounts_recipe(self):
        resources = _render(
            "workload.nodes=2",
            "workload.ranksPerNode=8",
            "gcsfs.datasetPath=gs://b/dataset16",
            "gcsfs.ckptWritePath=gs://b/checkpoints",
        )
        kinds = {r["kind"] for r in resources}
        assert {"JobSet", "ConfigMap", "Service"} <= kinds

        config = _config_map(resources, "-config")
        for filename in ("torchtitan_common.py", "torchtitan_train.py"):
            compile(config["data"][filename], filename, "exec")
        assert (
            "torchtitan @ git+https://github.com/pytorch/torchtitan.git@main"
            in config["data"]["requirements.txt"]
        )
        launcher = _config_map(resources, "-launcher")["data"]["launcher.sh"]
        assert "-m torchtitan.train" in launcher

        jobset = next(r for r in resources if r["kind"] == "JobSet")
        replicated = jobset["spec"]["replicatedJobs"][0]["template"]["spec"]
        assert replicated["parallelism"] == 2
        pod = replicated["template"]["spec"]
        container = next(c for c in pod["containers"] if "command" in c)
        assert container["resources"]["limits"]["nvidia.com/gpu"] == 8
        assert any(c["name"] == "nccl-plugin-installer" for c in pod["initContainers"])

        env = _container_env(resources)
        assert env["ATTN_BACKEND"] == "flex"
        assert env["TORCH_NIGHTLY_INDEX"] == (
            "https://download.pytorch.org/whl/nightly/cu132"
        )
        assert env["DATASET_PATH"] == "gs://b/dataset16"
        assert env["CKPT_WRITE_PATH"] == "gs://b/checkpoints"
        for removed in (
            "TORCH_DISTRIBUTED_TARGET",
            "DATALOADER_NUM_WORKERS",
            "SHUFFLE_MAX_BUFFER_INPUT_SHARDS",
        ):
            assert removed not in env

    def test_run_id_is_unique_per_install(self):
        # Upstream resumes from the latest step-N under <ckptWritePath>/<RUN_ID>,
        # so RUN_ID must not be the bare release name.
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
        # Upstream keeps keep-1 old checkpoints before each save.
        assert saves >= keep + 1


class TestLauncherFailFast:
    BASE = {
        "DATASET_PATH": "gs://b/dataset16",
        "CKPT_WRITE_PATH": "gs://b/checkpoints",
        "CKPT_LOAD_PATH": "",
        "MODEL_ID": "gs://b/models/Llama-3.1-8B",
    }

    def _run(self, **overrides: str) -> subprocess.CompletedProcess:
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        env.update(self.BASE)
        env.update(overrides)
        # Every case below must exit at validation, before pip/NCCL setup.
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
            ({"DATASET_PATH": ""}, "gcsfs.datasetPath"),
            ({"CKPT_WRITE_PATH": ""}, "gcsfs.ckptWritePath"),
            ({"MODEL_ID": "meta-llama/Llama-3.1-8B"}, "must be a gs:// path"),
            ({"MODEL_ID": ""}, "must be a gs:// path"),
        ],
    )
    def test_rejects_missing_inputs(self, overrides, message):
        result = self._run(**overrides)
        assert result.returncode == 1
        assert message in result.stderr
        assert "pip install" not in result.stderr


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
        assert (degrees.tp, degrees.cp, degrees.pp, degrees.dp_replicate) == (
            1,
            1,
            1,
            1,
        )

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
