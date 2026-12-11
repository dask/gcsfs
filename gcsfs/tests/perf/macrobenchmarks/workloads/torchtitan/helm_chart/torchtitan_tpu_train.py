"""TorchTitan (``google-pytorch/torchtitan`` ``main``) TPU macrobenchmark recipes.

Runs Google's ``torchtitan.experiments.tpu`` ``TPUTrainer`` and
``TpuGraphTrainer`` over TorchTPU (launched with
``python -m torchtitan_tpu_train --module torchtitan_tpu_train --config <recipe>``)
for Llama 3.1 70B and text-only Qwen3.5-397B-A17B, delegating shared validation,
checkpoint metadata inspection, and ``hf.py`` metric formatting to
``torchtitan_common``.
"""

from __future__ import annotations

import dataclasses
import inspect
import time
from collections.abc import Callable, Iterable, Iterator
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
QWEN3_5_SUPPORTED_FLAVORS = ("397B-A17B", "debugmodel_moe")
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
    ep_size: int = 1,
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
        ep_size=ep_size,
    )
    template = base if base is not None else ParallelismConfig()
    updates: dict[str, Any] = {
        "data_parallel_replicate_degree": degrees.dp_replicate,
        "data_parallel_shard_degree": degrees.dp_shard,
        "tensor_parallel_degree": degrees.tp,
        "context_parallel_degree": degrees.cp,
        "pipeline_parallel_degree": degrees.pp,
        "num_pp_microbatches": degrees.pp,
        "expert_parallel_degree": degrees.ep,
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
        **common.checkpointer_kwargs(
            ckpt_write_path=ckpt_write_path,
            run_id=run_id,
            interval=interval,
            keep_latest_k=keep_latest_k,
            ckpt_load_path=ckpt_load_path,
        ),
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


def _llama3_build_base(flavor: str, _ep_degree: int) -> TPUTrainerConfig:
    return tpu_llama3_70b() if flavor == "70B" else tpu_llama3_debugmodel()


def _llama3_prepare_model_spec(
    base: TPUTrainerConfig, params: common.RunParams
) -> tuple[Any, int]:
    model_spec = model_registry(
        params.flavor, seq_len=params.seq_len, attn_backend=params.attn_backend
    )
    model_spec.parallelize_fn = tpu_parallelize_llama
    return model_spec, model_spec.max_context_length


def _qwen3_5_build_base(flavor: str, ep_degree: int) -> Any:
    from torchtitan.experiments.tpu.components import expert_parallel
    from torchtitan.experiments.tpu.qwen3_5 import config_registry as qwen3_5_registry

    if flavor == "397B-A17B":
        base = qwen3_5_registry.qwen35_moe_397b_split_tokamax_ep_benchmark()
    else:
        # Same Pallas MoE kernels as the 397B recipe (EP needs them).
        base = qwen3_5_registry.graph_trainer_qwen35_moe_debugmodel_tpu_moe_kernels()
    if ep_degree > 1 and ep_degree != base.parallelism.expert_parallel_degree:
        # Upstream's EP recipe pair: turn off the compiled grad norm, then set the
        # EP transport, token chunks, graph split, and SparseCore libtpu flags.
        expert_parallel.enable_expert_parallel(base, ep_degree=ep_degree)
        expert_parallel.tune_expert_parallel(base)
    return base


def _qwen3_5_prepare_model_spec(base: Any, params: common.RunParams) -> tuple[Any, int]:
    from torchtitan.models.common.rope import RoPE

    if params.attn_backend != "sdpa":
        raise ValueError(
            "TPU Qwen3.5 only supports ATTN_BACKEND=sdpa "
            f"(got {params.attn_backend!r})."
        )
    # Preserve base.model_spec instead of rebuilding via model_registry so Pallas
    # paired grouped matmuls, K-tiled VMEM settings, and _TPU_MOE_CONVERTERS stay
    # intact. tpu/train.py runs _fit_rope_to_context for training.max_context_length,
    # but it only shrinks RoPE caches, and XLA clamps positions past the cache.
    rope_max = min(
        (
            rope.max_context_length
            for _, rope, _, _ in base.model_spec.model.traverse(RoPE.Config)
        ),
        default=params.seq_len,
    )
    if params.seq_len > rope_max:
        raise ValueError(
            f"SEQ_LEN={params.seq_len} exceeds the {params.flavor} RoPE cache "
            f"({rope_max} positions)."
        )
    return base.model_spec, params.seq_len


@dataclass(frozen=True, slots=True)
class _TpuModelSpec:
    supported_flavors: tuple[str, ...]
    """The first flavor is the default."""
    default_training_strategy: str
    build_base: Callable[[str, int], Any]
    """``(flavor, ep_degree)`` to upstream base config."""
    prepare_model_spec: Callable[[Any, common.RunParams], tuple[Any, int]]
    """``(base, params)`` to ``(model_spec, max_context_length)``."""
    extra_libtpu_flags: dict[str, Any] | None = None
    clamp_warmup_to_base: bool = False
    supports_tp_pp: bool = True
    """False for ``TpuGraphTrainer`` recipes, which support neither TP nor PP."""


_TPU_MODEL_SPECS: dict[str, _TpuModelSpec] = {
    "llama3_70b": _TpuModelSpec(
        supported_flavors=SUPPORTED_FLAVORS,
        default_training_strategy="fsdp_sharded",
        build_base=_llama3_build_base,
        prepare_model_spec=_llama3_prepare_model_spec,
        extra_libtpu_flags=_SCOPED_VMEM_FLAGS,
    ),
    "qwen3_5_397b": _TpuModelSpec(
        supported_flavors=QWEN3_5_SUPPORTED_FLAVORS,
        default_training_strategy="model_parallel_sharded",
        build_base=_qwen3_5_build_base,
        prepare_model_spec=_qwen3_5_prepare_model_spec,
        clamp_warmup_to_base=True,
        supports_tp_pp=False,
    ),
}


def _build_tpu_trainer_config(spec: _TpuModelSpec) -> Any:
    params = common.load_run_params(
        supported_flavors=spec.supported_flavors,
        default_training_strategy=spec.default_training_strategy,
        default_attn_backend="sdpa",
    )
    if params.optim_moment_dtype:
        raise ValueError(
            "OPTIM_MOMENT_DTYPE is only supported on GPU "
            f"(got {params.optim_moment_dtype!r})."
        )

    base = spec.build_base(params.flavor, params.ep_size)
    parallelism = resolve_parallelism(
        **params.parallelism_kwargs(), base=base.parallelism
    )
    if parallelism.context_parallel_degree > 1:
        raise ValueError(
            "CONTEXT_PARALLEL_SIZE > 1 is not supported by the TPU recipe: "
            "google-pytorch/torchtitan context-parallel attention is not wired up here."
        )
    if not spec.supports_tp_pp and (
        parallelism.tensor_parallel_degree > 1
        or parallelism.pipeline_parallel_degree > 1
    ):
        raise ValueError(
            "TENSOR_PARALLEL_SIZE and PIPELINE_PARALLEL_SIZE must be 1 for this "
            "TPU model: upstream TpuGraphTrainer supports neither TP nor PP."
        )
    model_spec, max_context_length = spec.prepare_model_spec(base, params)

    dp_degree = (
        parallelism.data_parallel_replicate_degree
        * parallelism.data_parallel_shard_degree
    )
    tokens_per_microbatch, tokens_per_train_step = params.step_token_counts(
        max_context_length=max_context_length,
        num_pp_microbatches=parallelism.num_pp_microbatches,
        dp_degree=dp_degree,
    )
    loss, override = _select_loss(
        base,
        tp_degree=parallelism.tensor_parallel_degree,
        tokens_per_microbatch=tokens_per_microbatch,
    )
    training = dataclasses.replace(
        base.training,
        steps=params.max_steps,
        max_context_length=max_context_length,
        num_tokens_per_microbatch_per_dp_rank=tokens_per_microbatch,
        num_tokens_per_train_step=tokens_per_train_step,
        dtype=params.precision_dtype,
        mixed_precision_param="bfloat16",
        mixed_precision_reduce=params.precision_dtype,
    )
    warmup_steps = params.warmup_steps(
        base.lr_scheduler.warmup_steps, clamp_to_base=spec.clamp_warmup_to_base
    )
    lr_scheduler = dataclasses.replace(base.lr_scheduler, warmup_steps=warmup_steps)
    dataloader = GcsfsTpuGrainDataLoader.Config(
        dataset=build_parquet_dataset(params.dataset_path),
        streaming_shuffle_buffer_size=params.shuffle_buffer_size,
        dataset_path=params.dataset_path,
    )
    comm = dataclasses.replace(
        base.comm,
        init_timeout_seconds=params.timeout_seconds,
        train_timeout_seconds=params.timeout_seconds,
    )
    splash_config = _clamp_splash_blocks(
        base.splash_attention_kernel, max_context_length
    )
    checkpoint = build_checkpointer_config(
        ckpt_write_path=params.ckpt_write_path,
        run_id=params.run_id,
        interval=params.ckpt_interval,
        keep_latest_k=params.ckpt_to_keep,
        ckpt_load_path=params.ckpt_load_path,
    )
    libtpu_init_flags = (
        tpu_flags.merge_flags(base.libtpu_init_flags, spec.extra_libtpu_flags)
        if spec.extra_libtpu_flags
        else base.libtpu_init_flags
    )
    overrides: dict[str, Any] = {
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
        "libtpu_init_flags": libtpu_init_flags,
        "hf_assets_path": params.local_tokenizer_path or base.hf_assets_path,
        "metrics": MetricsProcessor.Config(log_freq=1, enable_tensorboard=False),
        "profiler": Profiler.Config(enable_profiling=False),
        "validator": Validator.Config(enable=False),
        "dump_folder": params.dump_folder,
    }
    return type(base)(**common.config_init_kwargs(base, overrides))


def llama3_70b_tpu_gcsfs() -> TPUTrainerConfig:
    """Google TPU ``llama3_70b()`` (or ``debugmodel``) wired to gcsfs paths."""
    return _build_tpu_trainer_config(_TPU_MODEL_SPECS["llama3_70b"])


def qwen3_5_397b_tpu_gcsfs() -> Any:
    """Text-only TPU ``Qwen3.5-397B-A17B`` ``TpuGraphTrainer`` recipe over gcsfs."""
    return _build_tpu_trainer_config(_TPU_MODEL_SPECS["qwen3_5_397b"])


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


class _TpuTrainerHooksMixin(common.BenchmarkMetricsMixin):
    """Shared checkpointer and dataloader metric hooks for TPU trainers."""

    def __init__(self, job_config: Any) -> None:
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


class GcsfsTpuTrainer(_TpuTrainerHooksMixin, tpu_train.TPUTrainer):
    """``TPUTrainer`` subclass emitting the ``hf.py`` benchmark metric lines."""


class GcsfsTpuGraphTrainer(_TpuTrainerHooksMixin, tpu_train.TpuGraphTrainer):
    """``TpuGraphTrainer`` subclass emitting ``hf.py`` metric lines.

    Do not declare a nested ``Config`` class here: ``tpu_train.start_trainer``
    checks ``isinstance(train_config, TpuGraphTrainer.Config)`` after patching.
    """


def start_gcsfs_tpu_trainer(train_config: Any) -> None:
    """Delegate to upstream ``start_trainer`` with instrumented TPU trainers."""
    orig_trainer_cls = tpu_train.TPUTrainer
    orig_graph_trainer_cls = tpu_train.TpuGraphTrainer
    tpu_train.TPUTrainer = GcsfsTpuTrainer
    tpu_train.TpuGraphTrainer = GcsfsTpuGraphTrainer
    try:
        tpu_train.start_trainer(train_config)
    finally:
        tpu_train.TPUTrainer = orig_trainer_cls
        tpu_train.TpuGraphTrainer = orig_graph_trainer_cls


if __name__ == "__main__":
    gmain.handle_main(start_gcsfs_tpu_trainer)
