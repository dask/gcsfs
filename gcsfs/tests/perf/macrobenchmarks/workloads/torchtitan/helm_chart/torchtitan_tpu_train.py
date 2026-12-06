"""TorchTitan (``google-pytorch/torchtitan`` ``main``) Llama 3.1 70B TPU recipe.

Runs Google's ``torchtitan.experiments.tpu`` ``TPUTrainer`` over TorchTPU
(launched with ``python -m torchtitan_tpu_train --module torchtitan_tpu_train
--config llama3_70b_tpu_gcsfs``) and delegates shared validation, checkpoint
metadata inspection, and ``hf.py`` metric formatting to ``torchtitan_common``.
"""

from __future__ import annotations

import dataclasses
import inspect
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Annotated, Any

import fsspec  # noqa: F401 - re-exported for unit-test monkeypatching
import torchtitan_common as common
import tyro
from torchtitan.components.checkpointer import DATALOADER, CheckpointManager
from torchtitan.components.data.dataset import SingleDatasetConfig
from torchtitan.components.data.loader import GrainDataLoader
from torchtitan.components.data.packing import ConcatThenSplitPackingConfig
from torchtitan.components.data.sources import HuggingFaceStreamingSource
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.metrics import MetricsProcessor
from torchtitan.components.validate import Validator
from torchtitan.config.configs import ParallelismConfig
from torchtitan.experiments.tpu import gmain, tpu_flags
from torchtitan.experiments.tpu import train as tpu_train
from torchtitan.experiments.tpu.components.loss import PallasCrossEntropyLoss
from torchtitan.experiments.tpu.llama3.config_registry import (
    llama3_70b as tpu_llama3_70b,
)
from torchtitan.experiments.tpu.llama3.config_registry import (
    llama3_debugmodel as tpu_llama3_debugmodel,
)
from torchtitan.experiments.tpu.llama3.infra.parallelize import (
    parallelize_llama as tpu_parallelize_llama,
)
from torchtitan.experiments.tpu.tpu_job_config import TPUTrainerConfig
from torchtitan.hf_datasets.text_datasets import TextProcessor
from torchtitan.models.llama3.config_registry import model_registry
from torchtitan.tools.profiler import Profiler

VALID_TRAINING_STRATEGIES = common.VALID_TRAINING_STRATEGIES
SUPPORTED_FLAVORS = common.SUPPORTED_FLAVORS
_CHECKPOINTER_LOGGER = common.CHECKPOINTER_LOGGER
_DELETED_MSG = common.DELETED_MSG
_install_delete_bridge = common.install_delete_bridge
saved_dataloader_dp_ranks = common.saved_dataloader_dp_ranks

_SPLASH_BLOCK_FIELDS = (
    "sa_block_q",
    "sa_block_kv",
    "sa_block_dkv",
    "sa_block_kv_compute",
    "sa_block_q_dkv",
    "sa_block_kv_dkv",
    "sa_block_kv_dkv_compute",
    "sa_block_q_dq",
    "sa_block_kv_dq",
)
# llama3_70b() leaves the 32 MiB default, which is too small for the SplashAttention
# backward kernel at 2048-wide blocks (CompileTimeScopedVmemOom). 131072 matches
# the upstream llama3_70b_scan recipe.
_SCOPED_VMEM_FLAGS = {"xla_tpu_scoped_vmem_limit_kib": 131072}
# Pre-construction LM-head override that upstream llama3_70b() pairs with
# PallasCrossEntropyLoss.
_FUSED_LOSS_OVERRIDE = (
    "torchtitan.experiments.tpu.overrides.fused_loss.fused_loss_lm_head"
)


def _supports_tpu_topo_mesh() -> bool:
    """Return True when ``DeviceMesh`` supports ``preserve_rank_order`` (torch>=2.15)."""
    from torch.distributed.device_mesh import DeviceMesh

    return "preserve_rank_order" in inspect.signature(DeviceMesh.__init__).parameters


def resolve_parallelism(
    *,
    world_size: int,
    training_strategy: str,
    tp_size: int = 1,
    dp_size: int | None = None,
    dp_replicate_size: int = 1,
    cp_size: int = 1,
    pp_size: int = 1,
    base: ParallelismConfig | None = None,
) -> ParallelismConfig:
    """Map benchmark strategy/degree env vars onto TPU ``ParallelismConfig``."""
    degrees = common.compute_parallelism_degrees(
        world_size=world_size,
        training_strategy=training_strategy,
        tp_size=tp_size,
        dp_size=dp_size,
        dp_replicate_size=dp_replicate_size,
        cp_size=cp_size,
        pp_size=pp_size,
    )
    template = base if base is not None else ParallelismConfig()
    updates: dict[str, Any] = {
        "data_parallel_replicate_degree": degrees.dp_replicate,
        "data_parallel_shard_degree": degrees.dp_shard,
        "tensor_parallel_degree": degrees.tp,
        "context_parallel_degree": degrees.cp,
        "pipeline_parallel_degree": degrees.pp,
        "num_pp_microbatches": degrees.pp,
    }
    if (
        getattr(template, "enable_tpu_topo_mesh", False)
        and not _supports_tpu_topo_mesh()
    ):
        updates["enable_tpu_topo_mesh"] = False
        if common.global_rank() == 0:
            common.emit_line(
                "WARNING: Disabling enable_tpu_topo_mesh: this torch's DeviceMesh "
                "lacks preserve_rank_order (needs torch>=2.15)."
            )
    return dataclasses.replace(template, **updates)


def build_parquet_dataset(dataset_path: str) -> ConcatThenSplitPackingConfig:
    """Grain dataset graph: streaming Parquet over gcsfs -> tokenize -> pack."""
    return ConcatThenSplitPackingConfig(
        dataset=SingleDatasetConfig(
            source=HuggingFaceStreamingSource.Config(
                path="parquet",
                split="train",
                load_dataset_kwargs={
                    "data_files": f"{dataset_path.rstrip('/')}/*.parquet",
                    "columns": ["text"],
                },
            ),
            processor=TextProcessor.Config(),
            post_filters=(common.keep_sample,),
        )
    )


def build_checkpointer_config(
    *,
    ckpt_write_path: str,
    run_id: str,
    interval: int,
    keep_latest_k: int,
    ckpt_load_path: str,
) -> CheckpointManager.Config:
    """Full-state DCP checkpoints under ``<ckpt_write_path>/<run_id>``."""
    enabled = bool(ckpt_write_path or ckpt_load_path)
    return CheckpointManager.Config(
        enable=enabled,
        folder=(
            f"{ckpt_write_path.rstrip('/')}/{run_id}"
            if ckpt_write_path
            else "checkpoint"
        ),
        interval=max(1, interval),
        keep_latest_k=keep_latest_k,
        last_save_model_only=False,
        initial_load_path=ckpt_load_path or None,
        initial_load_model_only=False,
        load_only=enabled and not ckpt_write_path,
    )


def _clamp_splash_blocks(splash_config: Any, seq_len: int) -> Any:
    """Clamp SplashAttention block sizes so they never exceed ``seq_len``."""
    if not getattr(splash_config, "use_splash_attention_kernel", False):
        return splash_config
    updates = {
        field: min(getattr(splash_config, field), seq_len)
        for field in _SPLASH_BLOCK_FIELDS
        if hasattr(splash_config, field) and getattr(splash_config, field) > seq_len
    }
    return dataclasses.replace(splash_config, **updates) if updates else splash_config


def _override_target(entry: Any) -> str:
    """``OverrideConfig.imports`` entries are a target or a ``(target, kwargs)`` pair."""
    return entry if isinstance(entry, str) else entry[0]


def _select_loss(
    base: TPUTrainerConfig, *, tp_degree: int, tokens_per_microbatch: int
) -> tuple[Any, Any]:
    """Keep upstream's fused Pallas loss only where it computes the right loss.

    The fused loss and its LM-head override compute cross entropy over the local
    vocab shard with no tensor-parallel reduction, and the Mosaic kernel needs
    the per-rank token count to be a multiple of ``b_block_size``. Otherwise
    fall back to ``CrossEntropyLoss`` and drop the override.
    """
    loss = base.loss
    if not isinstance(loss, PallasCrossEntropyLoss.Config):
        return loss, base.override
    if tp_degree > 1:
        reason = f"TENSOR_PARALLEL_SIZE={tp_degree} (no tensor-parallel reduction)"
    elif loss.implementation == "mosaic_tpu" and (
        tokens_per_microbatch % loss.b_block_size
    ):
        reason = (
            f"{tokens_per_microbatch} tokens per microbatch is not a multiple of "
            f"b_block_size={loss.b_block_size}"
        )
    else:
        return loss, base.override
    if common.global_rank() == 0:
        common.emit_line(
            f"WARNING: Using CrossEntropyLoss instead of the fused Pallas loss: {reason}."
        )
    override = dataclasses.replace(
        base.override,
        imports=[
            entry
            for entry in base.override.imports
            if _override_target(entry) != _FUSED_LOSS_OVERRIDE
        ],
    )
    return CrossEntropyLoss.Config(), override


def llama3_70b_tpu_gcsfs() -> TPUTrainerConfig:
    """Google TPU ``llama3_70b()`` (or ``debugmodel``) wired to gcsfs paths."""
    dataset_path = common.env_str("DATASET_PATH").rstrip("/")
    if not dataset_path:
        raise SystemExit("DATASET_PATH env var is required.")
    run_id = common.env_str("RUN_ID")
    if not run_id:
        raise SystemExit("RUN_ID env var is required.")

    flavor = common.env_str("TORCHTITAN_FLAVOR", "70B")
    if flavor not in SUPPORTED_FLAVORS:
        raise ValueError(
            f"Unsupported TORCHTITAN_FLAVOR={flavor!r}. Supported flavors: {SUPPORTED_FLAVORS}"
        )
    seq_len = common.env_int("SEQ_LEN", 2048)
    max_steps = common.env_int("MAX_STEPS", 50)
    if max_steps < 1:
        raise ValueError(f"MAX_STEPS must be >= 1 (got {max_steps})")
    per_device_batch = max(1, common.env_int("PER_DEVICE_TRAIN_BATCH_SIZE", 1))
    grad_accum = max(1, common.env_int("GRADIENT_ACCUMULATION_STEPS", 1))
    world_size = common.env_int("WORLD_SIZE", 1)
    dp_size_env = common.env_str("DATA_PARALLEL_SIZE")

    base = tpu_llama3_70b() if flavor == "70B" else tpu_llama3_debugmodel()
    parallelism = resolve_parallelism(
        world_size=world_size,
        training_strategy=common.env_str("TRAINING_STRATEGY", "fsdp_sharded"),
        tp_size=common.env_int("TENSOR_PARALLEL_SIZE", 1),
        dp_size=int(dp_size_env) if dp_size_env else None,
        dp_replicate_size=common.env_int("DP_REPLICATE_SIZE", 1),
        cp_size=common.env_int("CONTEXT_PARALLEL_SIZE", 1),
        pp_size=common.env_int("PIPELINE_PARALLEL_SIZE", 1),
        base=base.parallelism,
    )
    if parallelism.context_parallel_degree > 1:
        raise ValueError(
            "CONTEXT_PARALLEL_SIZE > 1 is not supported by the TPU recipe: "
            "google-pytorch/torchtitan context-parallel attention is not wired up here."
        )

    attn_backend = common.env_str("ATTN_BACKEND", "sdpa")
    model_spec = model_registry(flavor, seq_len=seq_len, attn_backend=attn_backend)
    model_spec.parallelize_fn = tpu_parallelize_llama

    tokens_per_microbatch = per_device_batch * model_spec.max_context_length
    loss, override = _select_loss(
        base,
        tp_degree=parallelism.tensor_parallel_degree,
        tokens_per_microbatch=tokens_per_microbatch,
    )
    dp_degree = (
        parallelism.data_parallel_replicate_degree
        * parallelism.data_parallel_shard_degree
    )
    training = dataclasses.replace(
        base.training,
        steps=max_steps,
        max_context_length=model_spec.max_context_length,
        num_tokens_per_microbatch_per_dp_rank=tokens_per_microbatch,
        num_tokens_per_train_step=(
            grad_accum
            * tokens_per_microbatch
            * parallelism.num_pp_microbatches
            * dp_degree
        ),
    )
    lr_scheduler = dataclasses.replace(
        base.lr_scheduler,
        warmup_steps=max(1, max_steps // 5),
    )
    dataloader = GcsfsTpuGrainDataLoader.Config(
        dataset=build_parquet_dataset(dataset_path),
        streaming_shuffle_buffer_size=max(
            1, common.env_int("SHUFFLE_BUFFER_SIZE", 1000)
        ),
        dataset_path=dataset_path,
    )
    timeout_seconds = common.env_int("TORCH_DISTRIBUTED_TIMEOUT_SECONDS", 3600)
    comm = dataclasses.replace(
        base.comm,
        init_timeout_seconds=timeout_seconds,
        train_timeout_seconds=timeout_seconds,
    )
    splash_config = _clamp_splash_blocks(
        base.splash_attention_kernel, model_spec.max_context_length
    )
    checkpoint = build_checkpointer_config(
        ckpt_write_path=common.env_str("CKPT_WRITE_PATH").rstrip("/"),
        run_id=run_id,
        interval=min(common.env_int("CHECKPOINT_WRITE_INTERVAL", 15), max_steps),
        keep_latest_k=common.env_int("CKPT_TO_KEEP", 2),
        ckpt_load_path=common.env_str("CKPT_LOAD_PATH"),
    )
    kwargs = {f.name: getattr(base, f.name) for f in dataclasses.fields(base) if f.init}
    kwargs.update(
        {
            "model_spec": model_spec,
            "loss": loss,
            "override": override,
            "parallelism": parallelism,
            "training": training,
            "lr_scheduler": lr_scheduler,
            "dataloader": dataloader,
            "comm": comm,
            "checkpoint": checkpoint,
            "splash_attention_kernel": splash_config,
            "libtpu_init_flags": tpu_flags.merge_flags(
                base.libtpu_init_flags, _SCOPED_VMEM_FLAGS
            ),
            "hf_assets_path": (
                common.env_str("LOCAL_TOKENIZER_PATH") or base.hf_assets_path
            ),
            "metrics": MetricsProcessor.Config(log_freq=1, enable_tensorboard=False),
            "profiler": Profiler.Config(enable_profiling=False),
            "validator": Validator.Config(enable=False),
            "dump_folder": common.env_str(
                "TORCHTITAN_DUMP_FOLDER", "/tmp/torchtitan_outputs"
            ),
        }
    )
    return TPUTrainerConfig(**kwargs)


class GcsfsTpuGrainDataLoader(GrainDataLoader):
    """``GrainDataLoader`` that reports how long building the dataset graph took."""

    @dataclass(kw_only=True, slots=True)
    class Config(GrainDataLoader.Config):
        dataset_path: Annotated[str, tyro.conf.Suppress] = ""
        """Dataset path echoed in the ``Dataset Build`` metric line."""

    def __init__(self, config: Config, **kwargs: Any) -> None:
        start = time.perf_counter()
        super().__init__(config, **kwargs)
        common.print_dataset_build(time.perf_counter() - start, config.dataset_path)


def _resolve_load_target(checkpointer: Any, step: int = -1) -> tuple[str | None, int]:
    """Return ``(checkpoint_id, step)`` matching ``BaseCheckpointManager.load``."""
    resolved_step = checkpointer._find_load_step() if step == -1 else step
    if resolved_step != -1:
        return checkpointer._create_checkpoint_id(resolved_step), resolved_step
    return checkpointer.initial_load_path, -1


class GcsfsTpuTrainer(common.BenchmarkMetricsMixin, tpu_train.TPUTrainer):
    """``TPUTrainer`` subclass emitting the ``hf.py`` benchmark metric lines."""

    def __init__(self, job_config: TPUTrainerConfig) -> None:
        common.install_delete_bridge()
        super().__init__(job_config)
        self._init_benchmark_metrics(
            tokens_per_microbatch=job_config.training.num_tokens_per_microbatch_per_dp_rank,
            max_context_length=job_config.training.max_context_length,
            dp_degree=self._current_dp_degree(),
            metrics_processor=self.metrics_processor,
            log_method="log",
        )
        self._install_checkpointer_hooks()

    def _benchmark_step(self) -> int:
        return self.step

    def _current_dp_degree(self) -> int:
        parallelism = self.config.parallelism
        dp_replicate = max(1, parallelism.data_parallel_replicate_degree)
        dp_shard = max(1, parallelism.data_parallel_shard_degree)
        return dp_replicate * dp_shard

    def _skip_incompatible_dataloader_state(self, checkpoint_id: str) -> None:
        common.maybe_exclude_incompatible_dataloader(
            checkpoint_id=checkpoint_id,
            current_dp_degree=self._current_dp_degree(),
            exclude_from_loading=self.checkpointer.exclude_from_loading,
            dataloader_key=DATALOADER,
            dp_ranks_fn=saved_dataloader_dp_ranks,
        )

    def _install_checkpointer_hooks(self) -> None:
        ckpt = self.checkpointer
        orig_load = ckpt.load
        orig_save = ckpt.save

        def _timed_load(step: int = -1) -> bool:
            if not getattr(ckpt, "enable", False):
                return orig_load(step=step)
            load_path, resolved_step = _resolve_load_target(ckpt, step=step)
            if load_path and resolved_step != 0:
                self._skip_incompatible_dataloader_state(load_path)

            start_wall = time.time()
            start = time.perf_counter()
            loaded = orig_load(step=step)
            if loaded:
                common.synchronize_device(getattr(self, "device", None))
                common.barrier()
                common.print_checkpoint_restore(
                    start_wall, time.perf_counter() - start, load_path
                )
            return loaded

        def _timed_save(curr_step: int, last_step: bool = False) -> bool:
            if not getattr(ckpt, "enable", False):
                return orig_save(curr_step, last_step=last_step)
            start_wall = time.time()
            start = time.perf_counter()
            saved = orig_save(curr_step, last_step=last_step)
            if not saved:
                return False
            ckpt.maybe_wait_for_saving()
            common.synchronize_device(getattr(self, "device", None))
            common.barrier()
            duration = time.perf_counter() - start
            ckpt_dir = ckpt._create_checkpoint_id(curr_step)
            rank = common.global_rank()
            common.print_checkpoint_save(
                curr_step, start_wall, duration, ckpt_dir, rank=rank
            )
            if rank == 0:
                common.print_checkpoint_size(curr_step, ckpt_dir)
            common.barrier()
            return True

        ckpt.load = _timed_load
        ckpt.save = _timed_save

    def batch_generator(self, data_iterable: Iterable[Any]) -> Iterator[Any]:
        return super().batch_generator(self._timed_batches(data_iterable))


def start_gcsfs_tpu_trainer(train_config: TPUTrainerConfig) -> None:
    """Delegate to upstream ``start_trainer`` with ``GcsfsTpuTrainer`` active."""
    orig_trainer_cls = tpu_train.TPUTrainer
    tpu_train.TPUTrainer = GcsfsTpuTrainer
    try:
        tpu_train.start_trainer(train_config)
    finally:
        tpu_train.TPUTrainer = orig_trainer_cls


if __name__ == "__main__":
    gmain.handle_main(start_gcsfs_tpu_trainer)
