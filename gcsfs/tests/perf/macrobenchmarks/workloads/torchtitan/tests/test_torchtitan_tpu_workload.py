"""Tests for the TorchTitan TPU (``google-pytorch/torchtitan``) gcsfs recipe.

Skipped unless ``torchtitan.experiments.tpu`` and ``grain`` are installed.
Torch-free chart, launcher, and shared helper checks live in ``test_helm_chart.py``.
"""

from __future__ import annotations

import inspect
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torchtitan.experiments.tpu")
pytest.importorskip("grain")

import torch  # noqa: E402

WORKLOAD_DIR = Path(__file__).resolve().parents[1]
HELM_CHART_DIR = WORKLOAD_DIR / "helm_chart"
REPO_ROOT = Path(__file__).resolve().parents[7]
CLOUDBUILD_DIR = REPO_ROOT / "cloudbuild" / "macrobenchmarks"

for _path in (HELM_CHART_DIR, CLOUDBUILD_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import torchtitan_tpu_train as tt_tpu  # noqa: E402
from metrics import calculate, raw_store  # noqa: E402
from metrics.parsers import hf as hf_parser  # noqa: E402
from torchtitan.components.checkpointer import base as ckpt_base  # noqa: E402
from torchtitan.components.checkpointer import dcp as ckpt_dcp  # noqa: E402
from torchtitan.components.metrics import MetricsProcessor  # noqa: E402
from torchtitan.experiments.tpu import train as tpu_train  # noqa: E402

BASE_ENV = {
    "DATASET_PATH": "gs://bucket/dataset32/",
    "RUN_ID": "tt-tpu-run",
    "CKPT_WRITE_PATH": "gs://bucket/checkpoints",
    "CKPT_LOAD_PATH": "",
    "WORLD_SIZE": "32",
    "TORCHTITAN_FLAVOR": "70B",
    "SEQ_LEN": "2048",
    "MAX_STEPS": "50",
    "CHECKPOINT_WRITE_INTERVAL": "15",
    "CKPT_TO_KEEP": "2",
    "PER_DEVICE_TRAIN_BATCH_SIZE": "1",
    "GRADIENT_ACCUMULATION_STEPS": "1",
    "TRAINING_STRATEGY": "fsdp_sharded",
    "TENSOR_PARALLEL_SIZE": "1",
    "DATA_PARALLEL_SIZE": "32",
    "DP_REPLICATE_SIZE": "1",
    "CONTEXT_PARALLEL_SIZE": "1",
    "PIPELINE_PARALLEL_SIZE": "1",
    "ATTN_BACKEND": "sdpa",
    "LOCAL_TOKENIZER_PATH": "/dev/shm/torchtitan_tokenizer/llama",
}


@pytest.fixture
def tpu_recipe_env(monkeypatch):
    for key, value in BASE_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("RANK", raising=False)
    return monkeypatch


class TestTpuRecipe:
    def test_builds_70b_tpu_config(self, tpu_recipe_env):
        cfg = tt_tpu.llama3_70b_tpu_gcsfs()
        assert cfg.parallelism.use_simple_fsdp is True
        assert cfg.parallelism.enable_tpu_topo_mesh is tt_tpu._supports_tpu_topo_mesh()
        assert cfg.parallelism.data_parallel_shard_degree == 32
        assert cfg.parallelism.tensor_parallel_degree == 1
        assert cfg.training.steps == 50
        assert cfg.training.max_context_length == 2048
        assert cfg.training.num_tokens_per_microbatch_per_dp_rank == 2048
        assert cfg.training.num_tokens_per_train_step == 2048 * 32
        assert cfg.training.dtype == "float32"
        assert cfg.checkpoint.enable is True
        assert cfg.checkpoint.folder == "gs://bucket/checkpoints/tt-tpu-run"
        assert cfg.checkpoint.interval == 15
        assert cfg.checkpoint.keep_latest_k == 2
        assert cfg.checkpoint.last_save_model_only is False
        assert cfg.checkpoint.initial_load_model_only is False
        assert cfg.metrics.log_freq == 1
        assert cfg.validator.enable is False
        assert cfg.profiler.enable_profiling is False
        assert dict(cfg.libtpu_init_flags) == dict(
            tt_tpu.tpu_llama3_70b().libtpu_init_flags,
            xla_tpu_scoped_vmem_limit_kib="131072",
        )
        assert cfg.splash_attention_kernel.sa_block_q == 2048

    @pytest.mark.parametrize("supported", [True, False])
    def test_gates_tpu_topo_mesh_on_devicemesh_support(self, tpu_recipe_env, supported):
        tpu_recipe_env.setattr(tt_tpu, "_supports_tpu_topo_mesh", lambda: supported)
        cfg = tt_tpu.llama3_70b_tpu_gcsfs()
        assert cfg.parallelism.enable_tpu_topo_mesh is supported

    def test_clamps_splash_blocks_for_short_seq_len(self, tpu_recipe_env):
        tpu_recipe_env.setenv("SEQ_LEN", "512")
        cfg = tt_tpu.llama3_70b_tpu_gcsfs()
        assert cfg.splash_attention_kernel.sa_block_q == 512
        assert cfg.splash_attention_kernel.sa_block_kv == 512

    def test_70b_keeps_fused_pallas_loss_by_default(self, tpu_recipe_env):
        cfg = tt_tpu.llama3_70b_tpu_gcsfs()
        assert isinstance(cfg.loss, tt_tpu.PallasCrossEntropyLoss.Config)
        targets = [tt_tpu._override_target(e) for e in cfg.override.imports]
        assert tt_tpu._FUSED_LOSS_OVERRIDE in targets

    @pytest.mark.parametrize(
        "env",
        [
            # 512 tokens per rank is not a multiple of the 1024-token loss block.
            {"SEQ_LEN": "512"},
            # The fused loss has no tensor-parallel reduction.
            {
                "TRAINING_STRATEGY": "model_parallel_sharded",
                "TENSOR_PARALLEL_SIZE": "2",
                "DATA_PARALLEL_SIZE": "16",
            },
        ],
    )
    def test_70b_falls_back_to_cross_entropy(self, tpu_recipe_env, env):
        for key, value in env.items():
            tpu_recipe_env.setenv(key, value)
        cfg = tt_tpu.llama3_70b_tpu_gcsfs()
        assert isinstance(cfg.loss, tt_tpu.CrossEntropyLoss.Config)
        targets = [tt_tpu._override_target(e) for e in cfg.override.imports]
        assert tt_tpu._FUSED_LOSS_OVERRIDE not in targets

    @pytest.mark.parametrize(
        ("recipe", "flavor"),
        [("llama3_70b_tpu_gcsfs", "70B"), ("qwen3_5_397b_tpu_gcsfs", "debugmodel_moe")],
    )
    def test_rejects_context_parallel(self, tpu_recipe_env, recipe, flavor):
        tpu_recipe_env.setenv("TORCHTITAN_FLAVOR", flavor)
        tpu_recipe_env.setenv("TRAINING_STRATEGY", "model_parallel_sharded")
        tpu_recipe_env.setenv("CONTEXT_PARALLEL_SIZE", "2")
        tpu_recipe_env.setenv("DATA_PARALLEL_SIZE", "16")
        with pytest.raises(ValueError, match="CONTEXT_PARALLEL_SIZE > 1"):
            getattr(tt_tpu, recipe)()

    def test_debugmodel_flavor(self, tpu_recipe_env):
        tpu_recipe_env.setenv("TORCHTITAN_FLAVOR", "debugmodel")
        tpu_recipe_env.setenv("WORLD_SIZE", "8")
        cfg = tt_tpu.llama3_70b_tpu_gcsfs()
        assert cfg.parallelism.data_parallel_shard_degree == 8
        assert cfg.splash_attention_kernel.use_splash_attention_kernel is False

    def test_disables_checkpoint_when_paths_empty(self, tpu_recipe_env):
        tpu_recipe_env.setenv("CKPT_WRITE_PATH", "")
        cfg = tt_tpu.llama3_70b_tpu_gcsfs()
        assert cfg.checkpoint.enable is False

    def test_upstream_hook_shape(self):
        for trainer_cls in (tpu_train.TPUTrainer, tpu_train.TpuGraphTrainer):
            for name in ("batch_generator", "train_step", "train"):
                assert hasattr(trainer_cls, name), f"{trainer_cls.__name__}.{name}"
        assert tt_tpu.GcsfsTpuGraphTrainer.Config is tpu_train.TpuGraphTrainer.Config
        for name in ("_find_load_step", "_create_checkpoint_id", "load", "save"):
            assert hasattr(ckpt_dcp.CheckpointManager, name), name
        params = list(inspect.signature(MetricsProcessor.log).parameters)
        assert params[:5] == [
            "self",
            "step",
            "global_avg_loss",
            "global_max_loss",
            "grad_norm",
        ]
        assert tt_tpu._DELETED_MSG in inspect.getsource(ckpt_base.purge_thread)

    def test_qwen3_5_debugmodel_applies_upstream_ep_switch(self, tpu_recipe_env):
        from torchtitan.experiments.tpu.components import expert_parallel
        from torchtitan.experiments.tpu.qwen3_5 import (
            config_registry as qwen3_5_registry,
        )

        base = qwen3_5_registry.graph_trainer_qwen35_moe_debugmodel_tpu_moe_kernels()
        override_ep = 4 if base.parallelism.expert_parallel_degree != 4 else 2
        expected = (
            qwen3_5_registry.graph_trainer_qwen35_moe_debugmodel_tpu_moe_kernels()
        )
        expert_parallel.enable_expert_parallel(expected, ep_degree=override_ep)
        expert_parallel.tune_expert_parallel(expected)
        for key, value in {
            "WORLD_SIZE": "8",
            "TORCHTITAN_FLAVOR": "debugmodel_moe",
            "TRAINING_STRATEGY": "model_parallel_sharded",
            "TENSOR_PARALLEL_SIZE": "1",
            "DATA_PARALLEL_SIZE": "8",
            "EXPERT_PARALLEL_SIZE": str(override_ep),
            "MAX_STEPS": "5",
            "SEQ_LEN": "256",
        }.items():
            tpu_recipe_env.setenv(key, value)
        tpu_recipe_env.delenv("PRECISION_DTYPE", raising=False)
        tpu_recipe_env.delenv("OPTIM_MOMENT_DTYPE", raising=False)

        cfg = tt_tpu.qwen3_5_397b_tpu_gcsfs()
        assert isinstance(cfg, tpu_train.TpuGraphTrainer.Config)
        assert isinstance(cfg, tt_tpu.GcsfsTpuGraphTrainer.Config)
        # Keeps upstream's TPU model spec (no model_registry rebuild). Config
        # __post_init__ updates the model for EP, so compare identity fields.
        for field in ("name", "flavor", "parallelize_fn"):
            assert getattr(cfg.model_spec, field) == getattr(base.model_spec, field)
        assert type(cfg.model_spec.model) is type(base.model_spec.model)
        # Upstream EP flags merged, Llama's scoped-VMEM override not merged.
        assert dict(cfg.libtpu_init_flags) == dict(expected.libtpu_init_flags)
        assert cfg.compile.compile_grad_norm is False
        assert cfg.training.dtype == "float32"
        assert cfg.training.mixed_precision_param == "bfloat16"
        assert cfg.training.mixed_precision_reduce == "float32"
        assert cfg.lr_scheduler.warmup_steps == min(base.lr_scheduler.warmup_steps, 5)
        assert cfg.parallelism.expert_parallel_degree == override_ep
        assert cfg.tpu_config.ep_token_chunks == (
            expert_parallel.default_num_token_chunks(override_ep)
        )

        tpu_recipe_env.setenv("PRECISION_DTYPE", "bfloat16")
        bf16_cfg = tt_tpu.qwen3_5_397b_tpu_gcsfs()
        assert bf16_cfg.training.dtype == "bfloat16"
        assert bf16_cfg.training.mixed_precision_reduce == "bfloat16"

    @pytest.mark.parametrize(
        ("env", "message"),
        [
            ({"SEQ_LEN": "512"}, "exceeds the debugmodel_moe RoPE cache"),
            ({"ATTN_BACKEND": "flex"}, "only supports ATTN_BACKEND=sdpa"),
            (
                {"TENSOR_PARALLEL_SIZE": "2", "DATA_PARALLEL_SIZE": "4"},
                "must be 1 for this TPU model",
            ),
            (
                {"PIPELINE_PARALLEL_SIZE": "2", "DATA_PARALLEL_SIZE": "4"},
                "must be 1 for this TPU model",
            ),
        ],
    )
    def test_qwen3_5_rejects_unsupported_settings(self, tpu_recipe_env, env, message):
        for key, value in {
            "WORLD_SIZE": "8",
            "TORCHTITAN_FLAVOR": "debugmodel_moe",
            "TRAINING_STRATEGY": "model_parallel_sharded",
            "DATA_PARALLEL_SIZE": "8",
            "SEQ_LEN": "256",
            **env,
        }.items():
            tpu_recipe_env.setenv(key, value)
        with pytest.raises(ValueError, match=message):
            tt_tpu.qwen3_5_397b_tpu_gcsfs()

    def test_qwen3_5_397b_ep_down_keeps_base_ep_settings(self, tpu_recipe_env):
        from torchtitan.experiments.tpu.qwen3_5 import (
            config_registry as qwen3_5_registry,
        )

        base = qwen3_5_registry.qwen35_moe_397b_split_tokamax_ep_benchmark()
        for key, value in {
            "WORLD_SIZE": "16",
            "TORCHTITAN_FLAVOR": "397B-A17B",
            "TRAINING_STRATEGY": "model_parallel_sharded",
            "TENSOR_PARALLEL_SIZE": "1",
            "DATA_PARALLEL_SIZE": "16",
            "EXPERT_PARALLEL_SIZE": "1",
            "SEQ_LEN": "8192",
            "PER_DEVICE_TRAIN_BATCH_SIZE": "3",
        }.items():
            tpu_recipe_env.setenv(key, value)

        cfg = tt_tpu.qwen3_5_397b_tpu_gcsfs()
        # Upstream: expert_parallel_degree=1 runs the same split without EP.
        assert cfg.parallelism.expert_parallel_degree == 1
        assert cfg.tpu_config.ep_token_chunks == base.tpu_config.ep_token_chunks
        assert dict(cfg.libtpu_init_flags) == dict(base.libtpu_init_flags)
        assert cfg.training.num_tokens_per_microbatch_per_dp_rank == 3 * 8192
        assert isinstance(cfg.loss, tt_tpu.PallasCrossEntropyLoss.Config)
        targets = [tt_tpu._override_target(e) for e in cfg.override.imports]
        assert tt_tpu._FUSED_LOSS_OVERRIDE in targets

    def test_tpu_rejects_optim_moment_dtype(self, tpu_recipe_env):
        tpu_recipe_env.setenv("OPTIM_MOMENT_DTYPE", "bfloat16")
        with pytest.raises(
            ValueError, match="OPTIM_MOMENT_DTYPE is only supported on GPU"
        ):
            tt_tpu.llama3_70b_tpu_gcsfs()


def _tpu_trainer(folder: Path, *, initial_load_path: str | None = None):
    ckpt = object.__new__(ckpt_dcp.CheckpointManager)
    ckpt.enable = True
    ckpt.folder = str(folder)
    ckpt._storage = ckpt_dcp._FilesystemCheckpointStorage()
    ckpt.exclude_from_loading = []
    ckpt.initial_load_path = initial_load_path
    ckpt.load = lambda step=-1: True
    ckpt.save = lambda curr_step, last_step=False: True
    ckpt.maybe_wait_for_saving = lambda: None

    trainer = object.__new__(tt_tpu.GcsfsTpuTrainer)
    trainer.device = torch.device("cpu")
    trainer.step = 1
    trainer._last_loss = 10.5
    trainer._fetch_count = 0
    trainer._fetch_wait_s = 0.0
    trainer._data_wait_total_s = 0.0
    trainer._step_wall_s = 0.0
    trainer._samples_per_step = 8
    trainer.checkpointer = ckpt
    trainer.config = SimpleNamespace(
        parallelism=SimpleNamespace(
            data_parallel_replicate_degree=1,
            data_parallel_shard_degree=8,
        )
    )
    trainer._install_checkpointer_hooks()
    return trainer


class TestTpuMetricsAndHooks:
    def test_disabled_checkpointing_delegates_to_upstream(self, tmp_path, capsys):
        ckpt = _tpu_trainer(tmp_path / "ckpts").checkpointer
        ckpt.enable = False
        # The stubbed upstream load/save return True, so a True result means
        # the hooks delegated instead of short-circuiting.
        assert ckpt.load() is True
        assert ckpt.save(1) is True
        assert "Checkpoint" not in capsys.readouterr().out

    def test_emitted_lines_parse_into_summary_row(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(tpu_train.TPUTrainer, "train_step", lambda self, it: None)
        monkeypatch.setattr(
            tt_tpu.GrainDataLoader, "__init__", lambda self, cfg, **kw: None
        )

        tt_tpu.GcsfsTpuGrainDataLoader(SimpleNamespace(dataset_path="gs://b/dataset32"))
        folder = tmp_path / "ckpts" / "run"
        (folder / "step-2").mkdir(parents=True)
        (folder / "step-2" / "shard").write_bytes(b"y" * 24)

        trainer = _tpu_trainer(folder, initial_load_path=str(tmp_path / "seed/step-1"))
        monkeypatch.setattr(
            trainer, "_skip_incompatible_dataloader_state", lambda _: None
        )
        assert trainer.checkpointer.load() is True
        list(trainer._timed_batches(range(2)))
        trainer.train_step(iter(()))
        assert trainer.checkpointer.save(2, last_step=True) is True
        trainer._print_summary()

        tt_tpu._install_delete_bridge()
        # The fork's purge thread logs through ckpt_base.logger (the root logger).
        assert any(
            isinstance(f, tt_tpu.common.CheckpointDeleteLogBridge)
            for f in ckpt_base.logger.filters
        )
        logger = ckpt_base.logger
        old_level = logger.level
        logger.setLevel(logging.INFO)
        try:
            logger.info(tt_tpu._DELETED_MSG, str(folder / "step-1"), 1.5)
        finally:
            logger.setLevel(old_level)

        lines = capsys.readouterr().out.splitlines()
        entries = [
            hf_parser.LogEntry(message=line, timestamp=1700000000.0 + i)
            for i, line in enumerate(lines)
        ]
        parsed = hf_parser.parse_entries(
            entries, run_id="tt-tpu-test", checkpoint_location=str(tmp_path)
        )
        raw_store.write_raw_metrics(parsed, str(tmp_path / "raw"))
        tables = raw_store.read_raw_metrics(str(tmp_path / "raw"))
        row = calculate.build_summary_row(
            run_id="tt-tpu-test",
            workload_name="torchtitan",
            requirements="gcsfs",
            step_rows=tables.step_rows,
            write_rows=tables.write_rows,
            restore_rows=tables.restore_rows,
            delete_rows=tables.delete_rows,
            dl_rows=tables.dl_rows,
            size_rows=tables.size_rows,
            system_rows=tables.system_rows,
            data_wait_rows=tables.data_wait_rows,
            dataset_build_rows=tables.dataset_build_rows,
            ray_data_iteration_rows=tables.ray_data_iteration_rows,
            dimensions={"nodes": 4, "ranks_per_node": 8},
        )
        for column in (
            "dataset_build_time",
            "checkpoint_write_time_avg",
            "checkpoint_restore_time_avg",
        ):
            assert row[column] not in (None, ""), column
        assert float(row["checkpoint_delete_time_avg"]) == pytest.approx(1.5)
        assert int(row["checkpoint_size_bytes"]) == 24
        assert len(tables.step_rows) == 1
        assert len(tables.data_wait_rows) == 3

    def test_start_gcsfs_tpu_trainer_restores_global(self, monkeypatch):
        seen = []
        orig_trainer = tpu_train.TPUTrainer
        orig_graph_trainer = tpu_train.TpuGraphTrainer

        def _fake_start(cfg):
            seen.append((tpu_train.TPUTrainer, tpu_train.TpuGraphTrainer))

        monkeypatch.setattr(tpu_train, "start_trainer", _fake_start)
        tt_tpu.start_gcsfs_tpu_trainer(SimpleNamespace())
        assert seen == [(tt_tpu.GcsfsTpuTrainer, tt_tpu.GcsfsTpuGraphTrainer)]
        assert tpu_train.TPUTrainer is orig_trainer
        assert tpu_train.TpuGraphTrainer is orig_graph_trainer

    def test_tpu_trainer_mixin_mro_resolves_hooks(self):
        hooks = [
            name
            for name, value in vars(tt_tpu._TpuTrainerHooksMixin).items()
            if callable(value) and not name.startswith("__")
        ]
        assert "batch_generator" in hooks
        for trainer_cls, upstream_cls in (
            (tt_tpu.GcsfsTpuTrainer, tpu_train.TPUTrainer),
            (tt_tpu.GcsfsTpuGraphTrainer, tpu_train.TpuGraphTrainer),
        ):
            mro = trainer_cls.__mro__
            assert mro.index(tt_tpu._TpuTrainerHooksMixin) < mro.index(upstream_cls)
            for name in [*hooks, "__init__"]:
                assert (
                    getattr(trainer_cls, name)
                    is vars(tt_tpu._TpuTrainerHooksMixin)[name]
                ), f"{trainer_cls.__name__}.{name}"
