"""TorchTitan (upstream ``main``) Llama 3.1 70B GPU macrobenchmark recipe.

Runs upstream ``pytorch/torchtitan``'s ``Trainer`` (launched with
``python -m torchtitan.train --module torchtitan_train --config llama3_70b_gcsfs``)
and delegates shared validation, checkpoint-metadata inspection, and ``hf.py``
metric formatting to ``torchtitan_common``.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import fsspec  # noqa: F401 - re-exported for unit-test monkeypatching
import torchtitan_common as common
from torchtitan.components.checkpointer import DATALOADER, CheckpointManager
from torchtitan.components.data import (
    ConcatThenSplitPackingConfig,
    GrainDataLoader,
    HuggingFaceStreamingSource,
    SingleDatasetConfig,
    TrainingMicrobatch,
)
from torchtitan.components.data.text_datasets import TextProcessor
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import (
    ContextParallelTransform,
    transform_model_config_,
)
from torchtitan.models.common.attention import FlexInnerAttention, VarlenInnerAttention
from torchtitan.models.common.attention.cp_attention import (
    AllGatherKVFlexInnerAttention,
    UlyssesVarlenInnerAttention,
)
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.llama3 import build_model_config
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.observability.profiler import Profiler
from torchtitan.trainer import Trainer
from torchtitan.training_engine import TrainingEngine
from torchtitan_recipes.data import c4_document_capacity
from torchtitan_recipes.models.llama3 import llama3_70b

VALID_TRAINING_STRATEGIES = common.VALID_TRAINING_STRATEGIES
SUPPORTED_FLAVORS = common.SUPPORTED_FLAVORS
_CHECKPOINTER_LOGGER = common.CHECKPOINTER_LOGGER
_DELETED_MSG = common.DELETED_MSG
_install_delete_bridge = common.install_delete_bridge
saved_dataloader_dp_ranks = common.saved_dataloader_dp_ranks

# CP > 1 needs a CPInnerAttention in every attention layer (upstream
# `validate_context_parallel`); same mapping as torchtitan_recipes' muse_glimmer.
_CP_INNER_ATTENTION_MAP = {
    FlexInnerAttention: AllGatherKVFlexInnerAttention,
    VarlenInnerAttention: UlyssesVarlenInnerAttention,
}


def resolve_parallelism(
    *,
    world_size: int,
    training_strategy: str,
    tp_size: int = 1,
    dp_size: int | None = None,
    dp_replicate_size: int = 1,
    cp_size: int = 1,
    pp_size: int = 1,
) -> ParallelismConfig:
    """Map the benchmark's strategy/degree env vars onto ``ParallelismConfig``."""
    degrees = common.compute_parallelism_degrees(
        world_size=world_size,
        training_strategy=training_strategy,
        tp_size=tp_size,
        dp_size=dp_size,
        dp_replicate_size=dp_replicate_size,
        cp_size=cp_size,
        pp_size=pp_size,
    )
    return ParallelismConfig(
        data_parallel_replicate_degree=degrees.dp_replicate,
        data_parallel_shard_degree=degrees.dp_shard,
        tensor_parallel_degree=degrees.tp,
        context_parallel_degree=degrees.cp,
        pipeline_parallel_degree=degrees.pp,
        num_pp_microbatches=degrees.pp,
    )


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
) -> CheckpointManager.Config | None:
    """Full-state DCP checkpoints under ``<ckpt_write_path>/<run_id>``."""
    if not ckpt_write_path and not ckpt_load_path:
        return None
    return CheckpointManager.Config(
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
        load_only=not ckpt_write_path,
    )


def llama3_70b_gcsfs() -> Trainer.Config:
    """Upstream ``llama3_70b()`` with gcsfs data/checkpoint paths from env vars."""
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

    parallelism = resolve_parallelism(
        world_size=world_size,
        training_strategy=common.env_str("TRAINING_STRATEGY", "model_parallel_sharded"),
        tp_size=common.env_int("TENSOR_PARALLEL_SIZE", 4),
        dp_size=int(dp_size_env) if dp_size_env else None,
        dp_replicate_size=common.env_int("DP_REPLICATE_SIZE", 1),
        cp_size=common.env_int("CONTEXT_PARALLEL_SIZE", 1),
        pp_size=common.env_int("PIPELINE_PARALLEL_SIZE", 1),
    )
    model_config = build_model_config(
        flavor,
        seq_len=seq_len,
        parallelism=parallelism,
        attn_backend=common.env_str("ATTN_BACKEND", "flex"),
    )
    if parallelism.context_parallel_degree > 1:
        # Must happen before Trainer.Config is built: its __post_init__ validates CP.
        model_config = transform_model_config_(
            model_config,
            [ContextParallelTransform(inner_attention_map=_CP_INNER_ATTENTION_MAP)],
        )

    base = llama3_70b(seq_len=seq_len)
    tokens_per_microbatch = per_device_batch * model_config.max_context_length
    dp_degree = (
        parallelism.data_parallel_replicate_degree
        * parallelism.data_parallel_shard_degree
    )
    training = dataclasses.replace(
        base.training,
        steps=max_steps,
        num_tokens_per_microbatch_per_dp_rank=tokens_per_microbatch,
        num_tokens_per_train_step=(
            grad_accum
            * tokens_per_microbatch
            * parallelism.num_pp_microbatches
            * dp_degree
        ),
    )
    optim = base.optim
    optim.lr_scheduler.warmup_steps = max(1, max_steps // 5)
    loss = ChunkedLossWrapper.Config(
        loss_fn=CrossEntropyLoss.Config(
            global_vocab_size=decoder_vocab_size(model_config),
        ),
    )

    dataloader = GcsfsGrainDataLoader.Config(
        dataset=build_parquet_dataset(dataset_path),
        max_num_documents=c4_document_capacity(tokens_per_microbatch),
        streaming_shuffle_buffer_size=max(
            1, common.env_int("SHUFFLE_BUFFER_SIZE", 1000)
        ),
        dataset_path=dataset_path,
    )
    comm = dataclasses.replace(
        base.comm,
        init_timeout_seconds=common.env_int("TORCH_DISTRIBUTED_TIMEOUT_SECONDS", 3600),
        train_timeout_seconds=common.env_int("TORCH_DISTRIBUTED_TIMEOUT_SECONDS", 3600),
    )

    overrides: dict[str, Any] = {
        "model": model_config,
        "parallelism": parallelism,
        "training": training,
        "optim": optim,
        "loss": loss,
        "dataloader": dataloader,
        "comm": comm,
        "checkpointer": build_checkpointer_config(
            ckpt_write_path=common.env_str("CKPT_WRITE_PATH").rstrip("/"),
            run_id=run_id,
            interval=min(common.env_int("CHECKPOINT_WRITE_INTERVAL", 15), max_steps),
            keep_latest_k=common.env_int("CKPT_TO_KEEP", 2),
            ckpt_load_path=common.env_str("CKPT_LOAD_PATH"),
        ),
        "hf_assets_path": common.env_str("LOCAL_TOKENIZER_PATH") or base.hf_assets_path,
        "metrics": MetricsProcessor.Config(log_freq=1, loggers=[]),
        "profiler": Profiler.Config(),
        "validator": None,
        "dump_folder": common.env_str(
            "TORCHTITAN_DUMP_FOLDER", "/tmp/torchtitan_outputs"
        ),
    }
    kwargs = {f.name: getattr(base, f.name) for f in dataclasses.fields(base) if f.init}
    kwargs.update(overrides)
    return GcsfsBenchmarkTrainer.Config(**kwargs)


class GcsfsGrainDataLoader(GrainDataLoader):
    """``GrainDataLoader`` that reports how long building the dataset graph took."""

    @dataclass(kw_only=True, slots=True)
    class Config(GrainDataLoader.Config):
        dataset_path: str = ""
        """Dataset path echoed in the ``Dataset Build`` metric line."""

    def __init__(self, config: Config, **kwargs: Any) -> None:
        start = time.perf_counter()
        super().__init__(config, **kwargs)
        common.print_dataset_build(time.perf_counter() - start, config.dataset_path)


class GcsfsTrainingEngine(TrainingEngine):
    """``TrainingEngine`` that prints checkpoint save/restore metric lines."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        common.install_delete_bridge()
        super().__init__(*args, **kwargs)

    def _current_dp_degree(self) -> int:
        ctx = self.parallelism_context
        return ctx.get_mesh("dp").size() if ctx.dp_enabled else 1

    def _skip_incompatible_dataloader_state(self, checkpoint_id: str) -> None:
        common.maybe_exclude_incompatible_dataloader(
            checkpoint_id=checkpoint_id,
            current_dp_degree=self._current_dp_degree(),
            exclude_from_loading=self.checkpointer.exclude_from_loading,
            dataloader_key=DATALOADER,
            dp_ranks_fn=saved_dataloader_dp_ranks,
        )

    def _resolve_load_target(self) -> tuple[str | None, int]:
        step = self.checkpointer._find_load_step()
        if step != -1:
            return self.checkpointer._create_checkpoint_id(step), step
        return self.config.checkpointer.initial_load_path, -1

    def load_checkpoint(self) -> bool:
        if self.config.checkpointer is None:
            return False
        load_path, step = self._resolve_load_target()
        if load_path and step != 0:
            self._skip_incompatible_dataloader_state(load_path)

        start_wall = time.time()
        start = time.perf_counter()
        loaded = super().load_checkpoint()
        if loaded:
            common.barrier()
            common.print_checkpoint_restore(
                start_wall, time.perf_counter() - start, load_path
            )
        return loaded

    def save_checkpoint(self, *, last_step: bool = False) -> bool:
        start_wall = time.time()
        start = time.perf_counter()
        saved = super().save_checkpoint(last_step=last_step)
        if not saved:
            return False
        self.checkpointer.maybe_wait_for_saving()
        common.barrier()
        duration = time.perf_counter() - start
        step = self.num_completed_steps
        ckpt_dir = self.checkpointer._create_checkpoint_id(step)
        rank = common.global_rank()
        common.print_checkpoint_save(step, start_wall, duration, ckpt_dir, rank=rank)
        if rank == 0:
            common.print_checkpoint_size(step, ckpt_dir)
        common.barrier()
        return True


class GcsfsBenchmarkTrainer(common.BenchmarkMetricsMixin, Trainer):
    """Upstream ``Trainer`` plus the benchmark's step / data-wait metric lines."""

    engine_cls = GcsfsTrainingEngine

    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        pass

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        ctx = self.engine.parallelism_context
        self._init_benchmark_metrics(
            tokens_per_microbatch=config.training.num_tokens_per_microbatch_per_dp_rank,
            max_context_length=config.model.max_context_length,
            dp_degree=ctx.get_mesh("dp").size() if ctx.dp_enabled else 1,
            metrics_processor=self.metrics_processor,
            log_method="log_async",
        )

    def _benchmark_step(self) -> int:
        return self.engine.num_completed_steps

    def microbatch_generator(
        self, data_iterable: Iterable[TrainingMicrobatch]
    ) -> Iterator[TrainingMicrobatch]:
        return super().microbatch_generator(self._timed_batches(data_iterable))
