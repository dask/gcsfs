"""Shared helpers and metric emitters for TorchTitan GPU and TPU recipes.

Kept free of top-level ``torch`` and ``torchtitan`` imports so pure validation,
log-bridge, and metric-formatting checks run in default torch-free CI.
"""

from __future__ import annotations

import dataclasses
import importlib
import logging
import os
import re
import sys
import time
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

VALID_TRAINING_STRATEGIES = ("fsdp_sharded", "model_parallel_sharded")
VALID_PRECISION_DTYPES = ("float32", "bfloat16")
VALID_OPTIM_MOMENT_DTYPES = ("parameter", "bfloat16")
# "debugmodel" (vocab 2048) is for smoke/unit tests and needs a matching small
# tokenizer via LOCAL_TOKENIZER_PATH, e.g. TorchTitan's tests/assets/tokenizer.
SUPPORTED_FLAVORS = ("70B", "debugmodel")

# Upstream's purge thread logs "Checkpointer deleted %s in %.2f seconds."
CHECKPOINTER_LOGGER = "torchtitan.components.checkpointer.base"
DELETED_MSG = "Checkpointer deleted %s in %.2f seconds."
DATALOADER_KEY = "dataloader"
_STEP_DIR_RE = re.compile(r"step-(\d+)/?$")


def env_str(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def global_rank() -> int:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
    except ImportError:
        pass
    return int(os.environ.get("RANK", "0"))


def barrier() -> None:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.barrier()
    except ImportError:
        pass


def synchronize_device(device: Any = None) -> None:
    """Wait for queued accelerator work; no-op on CPU or without torch."""
    try:
        import torch
    except ImportError:
        return
    if device is not None and getattr(device, "type", None) == "cpu":
        return
    accel = getattr(torch, "accelerator", None)
    if accel is not None and device is not None:
        accel.synchronize(device)
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif accel is not None and accel.is_available():
        accel.synchronize()


def keep_sample(sample: Any) -> bool:
    return sample is not None


def emit_line(text: str) -> None:
    """Write ``text`` plus its newline to stdout in one write, then flush.

    torchrun starts workers with ``python -u``, where ``print`` writes the text
    and the newline separately, so lines from concurrent ranks can merge and
    break ``hf.py`` parsing. One write per line keeps each line whole, as the
    Lightning workload's logging ``StreamHandler`` does.
    """
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


@dataclass(frozen=True, slots=True)
class ParallelismDegrees:
    dp_replicate: int
    dp_shard: int
    tp: int
    cp: int
    pp: int
    ep: int = 1

    @property
    def dp_degree(self) -> int:
        return self.dp_replicate * self.dp_shard


def compute_parallelism_degrees(
    *,
    world_size: int,
    training_strategy: str,
    tp_size: int = 1,
    dp_size: int | None = None,
    dp_replicate_size: int = 1,
    cp_size: int = 1,
    pp_size: int = 1,
    ep_size: int = 1,
) -> ParallelismDegrees:
    """Validate and compute 6D parallelism degrees from benchmark env values."""
    if training_strategy not in VALID_TRAINING_STRATEGIES:
        raise ValueError(
            f"TRAINING_STRATEGY must be one of {VALID_TRAINING_STRATEGIES} "
            f"(got {training_strategy!r})"
        )
    for name, degree in (
        ("TENSOR_PARALLEL_SIZE", tp_size),
        ("DP_REPLICATE_SIZE", dp_replicate_size),
        ("CONTEXT_PARALLEL_SIZE", cp_size),
        ("PIPELINE_PARALLEL_SIZE", pp_size),
        ("EXPERT_PARALLEL_SIZE", ep_size),
    ):
        if degree < 1:
            raise ValueError(f"{name} must be >= 1 (got {degree})")
    if dp_size is not None and dp_size < 1:
        raise ValueError(f"DATA_PARALLEL_SIZE must be >= 1 (got {dp_size})")
    if ep_size > 1 and training_strategy == "fsdp_sharded":
        raise ValueError(
            "EXPERT_PARALLEL_SIZE > 1 requires TRAINING_STRATEGY="
            f"'model_parallel_sharded' (got ep_size={ep_size} with 'fsdp_sharded')."
        )

    use_mp = training_strategy == "model_parallel_sharded" and world_size > 1
    tp = tp_size if use_mp else 1
    cp = cp_size if use_mp else 1
    pp = pp_size if use_mp else 1
    dp_replicate = dp_replicate_size if use_mp else 1

    non_dp_shard = pp * dp_replicate * cp * tp
    if world_size % non_dp_shard != 0:
        raise ValueError(
            f"WORLD_SIZE ({world_size}) must be divisible by "
            f"PIPELINE_PARALLEL_SIZE ({pp}) * DP_REPLICATE_SIZE ({dp_replicate}) * "
            f"CONTEXT_PARALLEL_SIZE ({cp}) * TENSOR_PARALLEL_SIZE ({tp}) = {non_dp_shard}."
        )
    dp_shard = world_size // non_dp_shard
    if use_mp and dp_size is not None and dp_size != dp_shard:
        raise ValueError(
            f"PIPELINE_PARALLEL_SIZE ({pp}) * DP_REPLICATE_SIZE ({dp_replicate}) * "
            f"DATA_PARALLEL_SIZE ({dp_size}) * CONTEXT_PARALLEL_SIZE ({cp}) * "
            f"TENSOR_PARALLEL_SIZE ({tp}) must equal WORLD_SIZE ({world_size})."
        )
    dense_group = dp_shard * cp * tp
    if dense_group % ep_size != 0:
        raise ValueError(
            f"dp_shard ({dp_shard}) * cp ({cp}) * tp ({tp}) = {dense_group} "
            f"must be divisible by EXPERT_PARALLEL_SIZE ({ep_size})."
        )
    return ParallelismDegrees(
        dp_replicate=dp_replicate,
        dp_shard=dp_shard,
        tp=tp,
        cp=cp,
        pp=pp,
        ep=ep_size,
    )


@dataclass(frozen=True, slots=True)
class RunParams:
    """Validated benchmark parameters loaded from environment variables."""

    dataset_path: str
    run_id: str
    flavor: str
    seq_len: int
    max_steps: int
    per_device_batch: int
    grad_accum: int
    world_size: int
    training_strategy: str
    tp_size: int
    dp_size: int | None
    dp_replicate_size: int
    cp_size: int
    pp_size: int
    ep_size: int
    attn_backend: str
    shuffle_buffer_size: int
    timeout_seconds: int
    ckpt_write_path: str
    ckpt_load_path: str
    ckpt_interval: int
    ckpt_to_keep: int
    local_tokenizer_path: str
    dump_folder: str
    precision_dtype: str
    optim_moment_dtype: str

    def parallelism_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for ``compute_parallelism_degrees``."""
        return {
            "world_size": self.world_size,
            "training_strategy": self.training_strategy,
            "tp_size": self.tp_size,
            "dp_size": self.dp_size,
            "dp_replicate_size": self.dp_replicate_size,
            "cp_size": self.cp_size,
            "pp_size": self.pp_size,
            "ep_size": self.ep_size,
        }

    def step_token_counts(
        self, *, max_context_length: int, num_pp_microbatches: int, dp_degree: int
    ) -> tuple[int, int]:
        tokens_per_microbatch = self.per_device_batch * max_context_length
        tokens_per_train_step = (
            self.grad_accum * tokens_per_microbatch * num_pp_microbatches * dp_degree
        )
        return tokens_per_microbatch, tokens_per_train_step

    def warmup_steps(self, base_warmup_steps: int, *, clamp_to_base: bool) -> int:
        """Clamp the base recipe's warmup to the run, or use 20% of the steps."""
        if clamp_to_base:
            return min(base_warmup_steps, self.max_steps)
        return max(1, self.max_steps // 5)


def load_run_params(
    *,
    supported_flavors: tuple[str, ...],
    default_training_strategy: str,
    default_attn_backend: str,
    default_tp_size: int = 1,
) -> RunParams:
    """Parse and validate common GPU/TPU benchmark settings from the environment.

    The first supported flavor is the default. Precision defaults to FP32 weights
    and optimizer state on every model and accelerator.
    """
    dataset_path = env_str("DATASET_PATH").rstrip("/")
    if not dataset_path:
        raise SystemExit("DATASET_PATH env var is required.")
    run_id = env_str("RUN_ID")
    if not run_id:
        raise SystemExit("RUN_ID env var is required.")

    flavor = env_str("TORCHTITAN_FLAVOR") or supported_flavors[0]
    if flavor not in supported_flavors:
        raise ValueError(
            f"Unsupported TORCHTITAN_FLAVOR={flavor!r}. "
            f"Supported flavors: {supported_flavors}"
        )
    seq_len = env_int("SEQ_LEN", 2048)
    if seq_len < 1:
        raise ValueError(f"SEQ_LEN must be >= 1 (got {seq_len})")
    max_steps = env_int("MAX_STEPS", 50)
    if max_steps < 1:
        raise ValueError(f"MAX_STEPS must be >= 1 (got {max_steps})")
    world_size = env_int("WORLD_SIZE", 1)
    if world_size < 1:
        raise ValueError(f"WORLD_SIZE must be >= 1 (got {world_size})")
    precision_dtype = env_str("PRECISION_DTYPE") or "float32"
    if precision_dtype not in VALID_PRECISION_DTYPES:
        raise ValueError(
            f"PRECISION_DTYPE must be one of {VALID_PRECISION_DTYPES} "
            f"(got {precision_dtype!r})"
        )
    optim_moment_dtype = env_str("OPTIM_MOMENT_DTYPE")
    if optim_moment_dtype and optim_moment_dtype not in VALID_OPTIM_MOMENT_DTYPES:
        raise ValueError(
            f"OPTIM_MOMENT_DTYPE must be one of {VALID_OPTIM_MOMENT_DTYPES} "
            f"(got {optim_moment_dtype!r})"
        )
    dp_size_env = env_str("DATA_PARALLEL_SIZE")
    return RunParams(
        dataset_path=dataset_path,
        run_id=run_id,
        flavor=flavor,
        seq_len=seq_len,
        max_steps=max_steps,
        per_device_batch=max(1, env_int("PER_DEVICE_TRAIN_BATCH_SIZE", 1)),
        grad_accum=max(1, env_int("GRADIENT_ACCUMULATION_STEPS", 1)),
        world_size=world_size,
        training_strategy=env_str("TRAINING_STRATEGY") or default_training_strategy,
        tp_size=env_int("TENSOR_PARALLEL_SIZE", default_tp_size),
        dp_size=int(dp_size_env) if dp_size_env else None,
        dp_replicate_size=env_int("DP_REPLICATE_SIZE", 1),
        cp_size=env_int("CONTEXT_PARALLEL_SIZE", 1),
        pp_size=env_int("PIPELINE_PARALLEL_SIZE", 1),
        ep_size=env_int("EXPERT_PARALLEL_SIZE", 1),
        attn_backend=env_str("ATTN_BACKEND") or default_attn_backend,
        shuffle_buffer_size=max(1, env_int("SHUFFLE_BUFFER_SIZE", 1000)),
        timeout_seconds=env_int("TORCH_DISTRIBUTED_TIMEOUT_SECONDS", 3600),
        ckpt_write_path=env_str("CKPT_WRITE_PATH").rstrip("/"),
        ckpt_load_path=env_str("CKPT_LOAD_PATH"),
        ckpt_interval=min(env_int("CHECKPOINT_WRITE_INTERVAL", 15), max_steps),
        ckpt_to_keep=env_int("CKPT_TO_KEEP", 2),
        local_tokenizer_path=env_str("LOCAL_TOKENIZER_PATH"),
        dump_folder=env_str("TORCHTITAN_DUMP_FOLDER") or "/tmp/torchtitan_outputs",
        precision_dtype=precision_dtype,
        optim_moment_dtype=optim_moment_dtype,
    )


def checkpointer_kwargs(
    *,
    ckpt_write_path: str,
    run_id: str,
    interval: int,
    keep_latest_k: int,
    ckpt_load_path: str,
) -> dict[str, Any]:
    """Shared ``CheckpointManager.Config`` fields for GPU and TPU recipes."""
    return {
        "folder": (
            f"{ckpt_write_path.rstrip('/')}/{run_id}"
            if ckpt_write_path
            else "checkpoint"
        ),
        "interval": max(1, interval),
        "keep_latest_k": keep_latest_k,
        "last_save_model_only": False,
        "initial_load_path": ckpt_load_path or None,
        "initial_load_model_only": False,
        "load_only": bool(ckpt_load_path) and not ckpt_write_path,
    }


def config_init_kwargs(base: Any, overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Copy dataclass init fields from ``base`` and apply ``overrides``."""
    kwargs = {f.name: getattr(base, f.name) for f in dataclasses.fields(base) if f.init}
    kwargs.update(overrides)
    return kwargs


def import_fsspec_reader():
    """Return ``FsspecReader`` across PyTorch 2.14+ module paths."""
    try:
        from torch.distributed.checkpoint.fsspec_filesystem import FsspecReader
    except ImportError:
        from torch.distributed.checkpoint._fsspec_filesystem import FsspecReader
    return FsspecReader


def saved_dataloader_dp_ranks(
    checkpoint_id: str, *, dataloader_key: str = DATALOADER_KEY
) -> set[int]:
    """DP ranks whose dataloader state is present in a DCP checkpoint's metadata."""
    reader_cls = import_fsspec_reader()
    metadata = reader_cls(checkpoint_id).read_metadata()
    pattern = re.compile(rf"^{re.escape(dataloader_key)}\.dp_rank_(\d+)(?:\.|$)")
    ranks = set()
    for key in metadata.state_dict_metadata:
        match = pattern.match(key)
        if match:
            ranks.add(int(match.group(1)))
    return ranks


def maybe_exclude_incompatible_dataloader(
    *,
    checkpoint_id: str,
    current_dp_degree: int,
    exclude_from_loading: list[str],
    dataloader_key: str = DATALOADER_KEY,
    dp_ranks_fn=saved_dataloader_dp_ranks,
) -> bool:
    """Exclude ``dataloader`` state when saved DP count differs from current DP.

    Returns True when dataloader state was excluded.
    """
    saved_ranks = dp_ranks_fn(checkpoint_id)
    if saved_ranks and len(saved_ranks) == current_dp_degree:
        return False
    if dataloader_key not in exclude_from_loading:
        exclude_from_loading.append(dataloader_key)
    if global_rank() == 0:
        emit_line(
            f"WARNING: Skipping dataloader state restore: checkpoint has state for "
            f"{len(saved_ranks)} DP ranks, current DP degree is {current_dp_degree}.",
        )
    return True


class CheckpointDeleteLogBridge(logging.Filter):
    """Re-emit upstream purge-thread timings as the benchmark's delete metric."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.msg == DELETED_MSG and isinstance(record.args, tuple):
            path, seconds = record.args[0], float(record.args[1])
            match = _STEP_DIR_RE.search(str(path))
            step = int(match.group(1)) if match else -1
            emit_line(
                f"Finished deleting checkpoint {path} in {seconds:.4f} seconds "
                f"for global_step {step} from rank {global_rank()}",
            )
        return True


def install_delete_bridge() -> None:
    """Attach the bridge to the logger upstream's purge thread logs through.

    pytorch/torchtitan uses ``getLogger(__name__)``, but the google-pytorch
    fork uses ``torchtitan.tools.logging.logger`` (the root logger), so take the
    module's own ``logger`` object instead of looking it up by name.
    """
    try:
        target = importlib.import_module(CHECKPOINTER_LOGGER).logger
    except (ImportError, AttributeError):
        target = logging.getLogger(CHECKPOINTER_LOGGER)
    if not any(isinstance(f, CheckpointDeleteLogBridge) for f in target.filters):
        target.addFilter(CheckpointDeleteLogBridge())


def print_dataset_build(
    duration_s: float, dataset_path: str, *, rank: int | None = None
) -> None:
    resolved_rank = global_rank() if rank is None else rank
    emit_line(
        f"Dataset Build : Rank : {resolved_rank} : "
        f"Duration : {duration_s:.4f} seconds : "
        f"Path: {dataset_path}",
    )


def print_data_wait(
    fetch_index: int,
    action: str,
    duration_s: float,
    total_s: float,
    *,
    rank: int | None = None,
) -> None:
    resolved_rank = global_rank() if rank is None else rank
    emit_line(
        f"Data Wait : Rank : {resolved_rank} : Fetch : {fetch_index} : "
        f"Action : {action} : "
        f"Duration : {duration_s:.6f} seconds : Total : {total_s:.6f} seconds",
    )


def iter_timed_batches(
    data_iterable: Iterable[Any],
    *,
    on_setup=None,
    on_fetch=None,
) -> Iterator[Any]:
    """Yield batches while emitting ``hf.py`` ``Data Wait`` lines."""
    rank = global_rank()
    total_s = 0.0
    fetch_count = 0

    start = time.perf_counter()
    iterator = iter(data_iterable)
    setup_s = time.perf_counter() - start
    total_s += setup_s
    if on_setup is not None:
        total_s = on_setup(setup_s)
    print_data_wait(0, "setup_train_dataloader", setup_s, total_s, rank=rank)

    while True:
        start = time.perf_counter()
        try:
            microbatch = next(iterator)
        except StopIteration:
            return
        wait_s = time.perf_counter() - start
        fetch_count += 1
        total_s += wait_s
        if on_fetch is not None:
            fetch_count, total_s = on_fetch(wait_s)
        print_data_wait(
            fetch_count,
            "[_TrainingEpochLoop].train_dataloader_next",
            wait_s,
            total_s,
            rank=rank,
        )
        yield microbatch


def print_step_metrics(
    step: int,
    loss: Any,
    duration_s: float,
    samples_per_step: int,
    *,
    rank: int | None = None,
) -> None:
    resolved_rank = global_rank() if rank is None else rank
    if resolved_rank != 0:
        return
    # Loss may be a device tensor; read it only on the rank that prints.
    loss_value = float(loss.item() if hasattr(loss, "item") else loss)
    # With PP > 1, rank 0 is not on the last stage and upstream reports a
    # negative sentinel instead of the loss. hf.py only parses the step time.
    loss_text = f"{loss_value:.4f}" if loss_value >= 0 else "nan"
    throughput = samples_per_step / duration_s if duration_s > 0 else 0.0
    emit_line(
        f"Global Rank: 0 | Step: {step} | "
        f"Loss: {loss_text} | Step Time: {duration_s:.4f}s | "
        f"Throughput: {throughput:.2f} samples/s",
    )


def print_checkpoint_restore(
    start_wall: float,
    duration_s: float,
    load_path: str | None,
    *,
    rank: int | None = None,
    end_wall: float | None = None,
) -> None:
    resolved_rank = global_rank() if rank is None else rank
    resolved_end = time.time() if end_wall is None else end_wall
    emit_line(
        f"Checkpoint Restore Start : Rank : {resolved_rank} : "
        f"Start time: {start_wall:.4f} seconds : Path: {load_path}",
    )
    emit_line(
        f"Finished restoring checkpoint : Rank : {resolved_rank} : "
        f"Duration: {duration_s:.4f} seconds : "
        f"End Time: {resolved_end:.4f} seconds : Path: {load_path}",
    )


def print_checkpoint_save(
    step: int,
    start_wall: float,
    duration_s: float,
    ckpt_dir: str,
    *,
    rank: int | None = None,
) -> None:
    resolved_rank = global_rank() if rank is None else rank
    emit_line(
        f"Checkpoint Save : Rank: {resolved_rank} : Step: {step} : "
        f"Start time: {start_wall:.4f} seconds: Path: {ckpt_dir}",
    )
    emit_line(
        f"Finished saving checkpoint to {ckpt_dir} in {duration_s:.4f} seconds "
        f"for global_step {step} from rank {resolved_rank}",
    )


def print_checkpoint_size(step: int, ckpt_dir: str) -> None:
    """Emit rank-0 ``Checkpoint Size`` line; errors warn without failing the run."""
    import fsspec

    try:
        fs, fs_path = fsspec.core.url_to_fs(ckpt_dir)
        total_bytes = int(fs.du(fs_path))
    except Exception as exc:
        logging.warning("Could not measure checkpoint size: %s", exc)
    else:
        emit_line(
            f"Checkpoint Size : Rank : 0 : Step : {step} : "
            f"Bytes : {total_bytes} : Path: {ckpt_dir}",
        )


def print_dataloader_summary(
    fetch_wait_s: float, fetch_count: int, step_wall_s: float
) -> None:
    mean_wait = fetch_wait_s / fetch_count if fetch_count else 0.0
    blocked_pct = min(100.0, fetch_wait_s / max(1e-6, step_wall_s) * 100.0)
    sep = "-" * 80
    header = (
        "|  Action                                         "
        "|  Mean duration (s) |  Num calls         "
        "|  Total time (s)    |  Percentage %      |"
    )
    row = (
        "|  [_TrainingEpochLoop].train_dataloader_next     "
        f"|  {mean_wait:<17.6f} |  {fetch_count:<17d} "
        f"|  {fetch_wait_s:<17.6f} |  {blocked_pct:<17.2f} |"
    )
    emit_line(f"{sep}\n{header}\n{sep}\n{row}\n{sep}")


def print_cuda_memory_summary(*, rank: int | None = None) -> None:
    try:
        import torch
    except ImportError:
        return
    resolved_rank = global_rank() if rank is None else rank
    if torch.cuda.is_available() and resolved_rank == 0:
        emit_line(
            f"GPU Memory : Rank : 0 : "
            f"Max Allocated : {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB : "
            f"Max Reserved : {torch.cuda.max_memory_reserved() / 1024**3:.2f} GiB",
        )


class BenchmarkMetricsMixin:
    """Trainer mixin emitting the ``hf.py`` Data Wait, step, and summary lines.

    List it before the upstream trainer class so ``train_step`` and ``train``
    wrap the upstream methods. Subclasses call ``_init_benchmark_metrics`` after
    the upstream ``__init__``, route their batch generator through
    ``_timed_batches``, and implement ``_benchmark_step``.
    """

    def _init_benchmark_metrics(
        self,
        *,
        tokens_per_microbatch: int,
        max_context_length: int,
        dp_degree: int,
        metrics_processor: Any,
        log_method: str,
    ) -> None:
        self._last_loss: Any = 0.0
        self._fetch_count = 0
        self._fetch_wait_s = 0.0
        self._data_wait_total_s = 0.0
        self._step_wall_s = 0.0
        rows_per_microbatch = max(1, tokens_per_microbatch // max_context_length)
        self._samples_per_step = (
            rows_per_microbatch
            * self.gradient_accumulation_steps
            * self.num_pp_microbatches
            * dp_degree
        )

        upstream_log = getattr(metrics_processor, log_method)

        def _capture_loss(step, global_avg_loss, *args, **kwargs):
            self._last_loss = global_avg_loss
            return upstream_log(step, global_avg_loss, *args, **kwargs)

        setattr(metrics_processor, log_method, _capture_loss)

    def _benchmark_step(self) -> int:
        """Number of the training step that just completed."""
        raise NotImplementedError

    def _record_setup(self, setup_s: float) -> float:
        self._data_wait_total_s += setup_s
        return self._data_wait_total_s

    def _record_fetch(self, wait_s: float) -> tuple[int, float]:
        self._fetch_count += 1
        self._fetch_wait_s += wait_s
        self._data_wait_total_s += wait_s
        return self._fetch_count, self._data_wait_total_s

    def _timed_batches(self, data_iterable: Iterable[Any]) -> Iterator[Any]:
        return iter_timed_batches(
            data_iterable,
            on_setup=self._record_setup,
            on_fetch=self._record_fetch,
        )

    def train_step(self, data_iterator: Iterator[Any]) -> None:
        start = time.perf_counter()
        super().train_step(data_iterator)
        synchronize_device(getattr(self, "device", None))
        duration = time.perf_counter() - start
        self._step_wall_s += duration
        print_step_metrics(
            self._benchmark_step(), self._last_loss, duration, self._samples_per_step
        )

    def train(self) -> None:
        super().train()
        self._print_summary()

    def _print_summary(self) -> None:
        print_dataloader_summary(
            self._fetch_wait_s, self._fetch_count, self._step_wall_s
        )
        print_cuda_memory_summary()
