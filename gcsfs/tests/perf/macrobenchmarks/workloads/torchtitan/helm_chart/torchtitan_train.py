"""TorchTitan (upstream ``main``) GPU macrobenchmark recipes for gcsfs.

Runs upstream ``pytorch/torchtitan``'s ``Trainer`` (launched with
``python -m torchtitan.train --module torchtitan_train --config <recipe>``)
for Llama 3.1 70B, Qwen3.5-397B-A17B (multimodal WebDataset), and DeepSeek-V3
671B, delegating shared validation, checkpoint-metadata inspection, and
``hf.py`` metric formatting to ``torchtitan_common``.
"""

from __future__ import annotations

import dataclasses
import importlib
import time
from collections.abc import Callable, Iterable, Iterator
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
    ep_size: int = 1,
    base: ParallelismConfig | None = None,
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
        ep_size=ep_size,
    )
    template = base if base is not None else ParallelismConfig()
    return dataclasses.replace(
        template,
        data_parallel_replicate_degree=degrees.dp_replicate,
        data_parallel_shard_degree=degrees.dp_shard,
        tensor_parallel_degree=degrees.tp,
        context_parallel_degree=degrees.cp,
        pipeline_parallel_degree=degrees.pp,
        num_pp_microbatches=degrees.pp,
        expert_parallel_degree=degrees.ep,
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


def build_webdataset_mm_dataset(dataset_path: str) -> SingleDatasetConfig:
    """Grain dataset graph: streaming WebDataset ``.tar`` pairs over gcsfs."""
    from torchtitan.components.data.multimodal.mm_datasets import MM_DATASETS

    return dataclasses.replace(
        MM_DATASETS["cc12m"],
        source=HuggingFaceStreamingSource.Config(
            path="webdataset",
            split="train",
            load_dataset_kwargs={
                "data_files": f"{dataset_path.rstrip('/')}/*.tar",
            },
        ),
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
        **common.checkpointer_kwargs(
            ckpt_write_path=ckpt_write_path,
            run_id=run_id,
            interval=interval,
            keep_latest_k=keep_latest_k,
            ckpt_load_path=ckpt_load_path,
        )
    )


def _build_model_config(
    model_package: str,
    flavor: str,
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
    attn_backend: str,
) -> Any:
    """Call ``torchtitan.models.<model_package>.build_model_config`` lazily."""
    module = importlib.import_module(f"torchtitan.models.{model_package}")
    return module.build_model_config(
        flavor, seq_len=seq_len, parallelism=parallelism, attn_backend=attn_backend
    )


def _apply_optim_moment_dtype(optim: Any, moment_dtype: str) -> Any:
    if not moment_dtype:
        return optim
    updated_optimizers = [
        dataclasses.replace(opt, moment_dtype=moment_dtype)
        for opt in optim.optimizer.optimizers
    ]
    return dataclasses.replace(
        optim,
        optimizer=dataclasses.replace(optim.optimizer, optimizers=updated_optimizers),
    )


def _qwen3_5_build_base(flavor: str, seq_len: int) -> Trainer.Config:
    from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
    from torchtitan.components.optim import (
        AdamW,
        LRSchedulersContainer,
        Optim,
        OptimizersContainer,
    )
    from torchtitan.components.tokenizer import MultiModalTokenizer
    from torchtitan.config import TrainingConfig
    from torchtitan.distributed.activation_remat import DefaultActivationRematConfig
    from torchtitan.models.qwen3_5 import (
        QWEN3_5_SPECIAL_TOKENS,
        QWEN3_5_VISION_PROCESSOR_KWARGS,
    )

    parallelism = ParallelismConfig()
    placeholder_model = _build_model_config(
        "qwen3_5",
        flavor,
        seq_len=seq_len,
        parallelism=parallelism,
        attn_backend="flex",
    )
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(placeholder_model),
            ),
        ),
        hf_assets_path="./assets/hf/Qwen3.5-397B-A17B",
        tokenizer=MultiModalTokenizer.Config(**QWEN3_5_SPECIAL_TOKENS),
        vision_processor=VisionProcessor.Config(**QWEN3_5_VISION_PROCESSOR_KWARGS),
        model=placeholder_model,
        parallelism=parallelism,
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=3e-4)]
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=200,
                decay_ratio=0.8,
                decay_type="cosine",
                min_lr_factor=0.1,
            ),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=placeholder_model.max_context_length,
            disable_accelerator_graphs=True,
        ),
        checkpointer=None,
        activation_remat=DefaultActivationRematConfig(),
    )


def _qwen3_5_cp_map(_attn_backend: str) -> dict[type[Any], type[Any]]:
    from torchtitan.models.common.attention.cp_gdn import ContextParallelInnerGDN
    from torchtitan.models.common.attention.gdn import InnerGDN

    return {**_CP_INNER_ATTENTION_MAP, InnerGDN: ContextParallelInnerGDN}


def _deepseek_v3_build_base(_flavor: str, seq_len: int) -> Trainer.Config:
    from torchtitan_recipes.models.deepseek_v3 import deepseek_v3_671b

    return deepseek_v3_671b(seq_len=seq_len)


def _deepseek_v3_cp_map(attn_backend: str) -> dict[type[Any], type[Any]]:
    from torchtitan.models.common.attention import MLAAttention
    from torchtitan.models.common.attention.cp_mla import (
        AllGatherKVMLAFlexAttention,
        UlyssesMLAAttention,
    )

    # Flex-family backends (flex, flex_flash) build FlexInnerAttention configs.
    target = (
        AllGatherKVMLAFlexAttention
        if attn_backend.startswith("flex")
        else UlyssesMLAAttention
    )
    return {MLAAttention: target}


def _check_tp_divides_kv_heads(model_config: Any, tp: int) -> None:
    """Fail fast where upstream validation lets a crashing TP degree through."""
    attention = getattr(model_config, "first_full_attention", None)
    # Upstream checks n_kv_heads only for fused QKV (qkv_linear). With separate
    # K/V projections, TP above n_kv_heads splits a head across ranks and the
    # first forward fails to reshape it (local_head_split).
    if tp <= 1 or attention is None or hasattr(attention, "qkv_linear"):
        return
    n_kv_heads = getattr(attention, "n_kv_heads", None)
    if n_kv_heads and n_kv_heads % tp:
        raise ValueError(
            f"TENSOR_PARALLEL_SIZE ({tp}) must divide the model's n_kv_heads "
            f"({n_kv_heads})."
        )


@dataclass(frozen=True, slots=True)
class _GpuModelSpec:
    model_package: str
    """``torchtitan.models`` package providing ``build_model_config``."""
    supported_flavors: tuple[str, ...]
    """The first flavor is the default."""
    default_tp_size: int
    build_base: Callable[[str, int], Trainer.Config]
    cp_attention_map: Callable[[str], dict[type[Any], type[Any]]]
    multimodal: bool = False
    clamp_warmup_to_base: bool = False


_GPU_MODEL_SPECS: dict[str, _GpuModelSpec] = {
    "llama3_70b": _GpuModelSpec(
        model_package="llama3",
        supported_flavors=SUPPORTED_FLAVORS,
        default_tp_size=4,
        build_base=lambda _flavor, seq_len: llama3_70b(seq_len=seq_len),
        cp_attention_map=lambda _attn_backend: _CP_INNER_ATTENTION_MAP,
    ),
    "qwen3_5_397b": _GpuModelSpec(
        model_package="qwen3_5",
        supported_flavors=("397B-A17B_mm", "debugmodel_moe_mm"),
        default_tp_size=1,
        build_base=_qwen3_5_build_base,
        cp_attention_map=_qwen3_5_cp_map,
        multimodal=True,
        clamp_warmup_to_base=True,
    ),
    "deepseek_v3_671b": _GpuModelSpec(
        model_package="deepseek_v3",
        supported_flavors=("671B", "debugmodel"),
        default_tp_size=1,
        build_base=_deepseek_v3_build_base,
        cp_attention_map=_deepseek_v3_cp_map,
    ),
}


def _build_gpu_trainer_config(spec: _GpuModelSpec) -> Trainer.Config:
    params = common.load_run_params(
        supported_flavors=spec.supported_flavors,
        default_training_strategy="model_parallel_sharded",
        default_attn_backend="flex",
        default_tp_size=spec.default_tp_size,
    )
    if spec.multimodal and params.per_device_batch > 1:
        # MultiModalCollator reads one sample per microbatch and pads the rest,
        # so a larger batch only adds padding and overstates samples/s.
        raise ValueError(
            "PER_DEVICE_TRAIN_BATCH_SIZE must be 1 for multimodal recipes "
            f"(got {params.per_device_batch})"
        )
    base = spec.build_base(params.flavor, params.seq_len)
    parallelism = resolve_parallelism(
        **params.parallelism_kwargs(), base=base.parallelism
    )
    model_config = _build_model_config(
        spec.model_package,
        params.flavor,
        seq_len=params.seq_len,
        parallelism=parallelism,
        attn_backend=params.attn_backend,
    )
    _check_tp_divides_kv_heads(model_config, parallelism.tensor_parallel_degree)
    if parallelism.context_parallel_degree > 1:
        # Must happen before Trainer.Config is built: its __post_init__ validates CP.
        model_config = transform_model_config_(
            model_config,
            [
                ContextParallelTransform(
                    inner_attention_map=spec.cp_attention_map(params.attn_backend)
                )
            ],
        )

    dp_degree = (
        parallelism.data_parallel_replicate_degree
        * parallelism.data_parallel_shard_degree
    )
    tokens_per_microbatch, tokens_per_train_step = params.step_token_counts(
        max_context_length=model_config.max_context_length,
        num_pp_microbatches=parallelism.num_pp_microbatches,
        dp_degree=dp_degree,
    )
    # MoE bases already set disable_accelerator_graphs=True (EP dispatch and
    # multimodal inputs are not graph-capturable), so keep base.training's value.
    training = dataclasses.replace(
        base.training,
        steps=params.max_steps,
        num_tokens_per_microbatch_per_dp_rank=tokens_per_microbatch,
        num_tokens_per_train_step=tokens_per_train_step,
    )
    optim = _apply_optim_moment_dtype(base.optim, params.optim_moment_dtype)
    optim.lr_scheduler.warmup_steps = params.warmup_steps(
        optim.lr_scheduler.warmup_steps, clamp_to_base=spec.clamp_warmup_to_base
    )
    loss = ChunkedLossWrapper.Config(
        loss_fn=CrossEntropyLoss.Config(
            global_vocab_size=decoder_vocab_size(model_config),
        ),
    )

    if spec.multimodal:
        from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator

        dataset_kwargs: dict[str, Any] = {
            "dataset": build_webdataset_mm_dataset(params.dataset_path),
            "collator": MultiModalCollator.Config(),
        }
    else:
        dataset_kwargs = {
            "dataset": build_parquet_dataset(params.dataset_path),
            "max_num_documents": c4_document_capacity(tokens_per_microbatch),
        }
    dataloader = GcsfsGrainDataLoader.Config(
        **dataset_kwargs,
        streaming_shuffle_buffer_size=params.shuffle_buffer_size,
        dataset_path=params.dataset_path,
    )

    comm = dataclasses.replace(
        base.comm,
        init_timeout_seconds=params.timeout_seconds,
        train_timeout_seconds=params.timeout_seconds,
    )
    overrides: dict[str, Any] = {
        "model": model_config,
        "parallelism": parallelism,
        "precision": dataclasses.replace(
            base.precision,
            dtype=params.precision_dtype,
            param_dtype="bfloat16",
            reduce_dtype=params.precision_dtype,
        ),
        "training": training,
        "optim": optim,
        "loss": loss,
        "dataloader": dataloader,
        "comm": comm,
        "checkpointer": build_checkpointer_config(
            ckpt_write_path=params.ckpt_write_path,
            run_id=params.run_id,
            interval=params.ckpt_interval,
            keep_latest_k=params.ckpt_to_keep,
            ckpt_load_path=params.ckpt_load_path,
        ),
        "hf_assets_path": params.local_tokenizer_path or base.hf_assets_path,
        "metrics": MetricsProcessor.Config(log_freq=1, loggers=[]),
        "profiler": Profiler.Config(),
        "validator": None,
        "dump_folder": params.dump_folder,
    }
    return GcsfsBenchmarkTrainer.Config(**common.config_init_kwargs(base, overrides))


def llama3_70b_gcsfs() -> Trainer.Config:
    """Upstream ``llama3_70b()`` with gcsfs data/checkpoint paths from env vars."""
    return _build_gpu_trainer_config(_GPU_MODEL_SPECS["llama3_70b"])


def qwen3_5_397b_gcsfs() -> Trainer.Config:
    """Multimodal ``qwen3_5`` (``397B-A17B_mm``) streaming WebDataset over gcsfs."""
    return _build_gpu_trainer_config(_GPU_MODEL_SPECS["qwen3_5_397b"])


def deepseek_v3_671b_gcsfs() -> Trainer.Config:
    """Upstream ``deepseek_v3_671b()`` with gcsfs data/checkpoint paths from env vars."""
    return _build_gpu_trainer_config(_GPU_MODEL_SPECS["deepseek_v3_671b"])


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
