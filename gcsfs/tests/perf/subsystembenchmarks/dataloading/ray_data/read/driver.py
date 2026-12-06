"""Ray Data streaming read driver for subsystem benchmarks."""

from __future__ import annotations

import functools
import logging
import os
import time

import fsspec
import pyarrow.fs
import ray

import gcsfs
from gcsfs.tests.perf.subsystembenchmarks._common import (
    accelerator,
    child_env,
    launcher,
)
from gcsfs.tests.perf.subsystembenchmarks.dataloading import device as device_lib
from gcsfs.tests.perf.subsystembenchmarks.dataloading import driver as dl_driver
from gcsfs.tests.perf.subsystembenchmarks.dataloading.driver import (
    ReadResult,
    assert_fsspec_gcsfs,
    assert_gcsfs_backed,
    reduce_split,
    timestamp,
)

_WORKER_MODULE = (
    "gcsfs.tests.perf.subsystembenchmarks.dataloading.ray_data.read._worker"
)

logger = logging.getLogger(__name__)


class _GCSFileSystemWithCacheType(gcsfs.GCSFileSystem):
    """gcsfs whose reads default to ``cache_type``.

    pyarrow's FSSpecHandler opens files with no cache_type, and gcsfs has no
    filesystem-level default for it. Taking it as a constructor argument keeps it when
    Ray pickles the filesystem to its workers.
    """

    def __init__(self, *args, cache_type=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.read_cache_type = cache_type

    def _open(self, path, mode="rb", **kwargs):
        if "r" in mode and self.read_cache_type is not None:
            kwargs.setdefault("cache_type", self.read_cache_type)
        return super()._open(path, mode, **kwargs)


def _uses_actors(params) -> bool:
    """Return True when accelerator consumers run in rank-pinned persistent actors.

    Each actor binds its device in an untimed ``ready()`` and keeps its split for
    the whole case, so no round pays worker start-up or device initialization.
    Feature-column batches stay on the host and use plain tasks.
    """
    return accelerator.device_kind() != "cpu" and not params.has_features


def _kill_actors(actors) -> None:
    """Explicitly terminate Ray actors before cluster shutdown."""
    for actor in actors:
        try:
            ray.kill(actor, no_restart=True)
        except Exception as exc:
            # Best effort: the actor may already be gone; shutdown reaps the rest.
            logger.debug("ray.kill(%r) failed: %s", actor, exc)


# The isolated accelerator child bounds each blocking ray.get on consumer work
# (one round, or an actor's device init) so a wedged consumer fails the case
# instead of hanging it.
RAY_GET_TIMEOUT_SECONDS = dl_driver.ROUND_BARRIER_TIMEOUT_SECONDS


def _ray_get(refs, *, timeout=None, cancel_tasks=False):
    """``ray.get`` that raises ``TimeoutError`` after ``timeout`` seconds.

    ``timeout=None`` waits unbounded, as main does in-process on CPU.
    ``cancel_tasks`` force-cancels task refs on timeout so their workers stop;
    callers holding actors kill them in ``finally`` instead.
    """
    if timeout is None:
        return ray.get(refs)
    try:
        return ray.get(refs, timeout=timeout)
    except ray.exceptions.GetTimeoutError as exc:
        if cancel_tasks:
            for ref in refs if isinstance(refs, list) else [refs]:
                try:
                    ray.cancel(ref, force=True)
                except Exception as cancel_exc:
                    logger.debug("ray.cancel(%r) failed: %s", ref, cancel_exc)
        raise TimeoutError(f"Ray consumers did not finish within {timeout}s") from exc


def _actor_resources(world_size: int) -> dict:
    """Return one consumer actor's Ray resources once Ray can place every rank.

    An actor Ray cannot place stays pending, and its ``ready()`` would wait out
    ``RAY_GET_TIMEOUT_SECONDS``; fail fast instead.
    """
    resources = accelerator.ray_resources(world_size)
    accelerator.check_ray_capacity(ray.cluster_resources(), world_size)
    return resources


def _actor_rank_env(kind: str, world_size: int, rank: int) -> dict[str, str]:
    """Build the explicit environment dict applied inside a Ray consumer actor.

    Carries post-``ray.init`` launch keys (``MASTER_*``, ``TORCH_TPU_*``,
    ``CHILD_MARKER_ENV``) from the driver's ``os.environ`` because Ray actors
    otherwise inherit the Raylet's pre-``ray.init`` environment, plus each
    rank's explicit identity from ``child_env.rank_env``.
    """
    spec = child_env.LaunchSpec(
        kind=kind,
        world_size=world_size,
        local_nprocs=world_size,
        active_nodes=1,
    )
    env: dict[str, str] = {}
    if child_env.CHILD_MARKER_ENV in os.environ:
        env[child_env.CHILD_MARKER_ENV] = os.environ[child_env.CHILD_MARKER_ENV]
    if kind == "tpu" and world_size > 1:
        for key, value in os.environ.items():
            if key in ("MASTER_ADDR", "MASTER_PORT") or key.startswith("TORCH_TPU_"):
                env[key] = value
    env.update(child_env.rank_env(spec, rank, rank))
    return env


def ensure_ray_initialized(*, isolated=False):
    """Initializes local Ray cluster if not already running.

    ``isolated`` is the accelerator child (``_worker``), which must never attach
    to an inherited ``RAY_ADDRESS`` cluster; the in-process CPU path keeps main's
    arguments.
    """
    if not ray.is_initialized():
        extra = {"address": "local"} if isolated else {}
        ray.init(
            **extra,
            include_dashboard=False,
            ignore_reinit_error=True,
            logging_level=logging.WARNING,
        )
    ctx = ray.data.DataContext.get_current()
    ctx.enable_progress_bars = False
    # Set 64 MiB target block size to keep blocks streaming and avoid disk spilling.
    ctx.target_max_block_size = 64 * 1024 * 1024


def shutdown_ray():
    """Tears down the local Ray cluster so workers and object store memory are released."""
    if ray.is_initialized():
        ray.shutdown()


def resolve_parquet_source(prefix, cache_type=None, block_size=None):
    """Resolves Parquet file paths and wraps filesystem in PyArrow PyFileSystem.

    ``cache_type`` and ``block_size`` set gcsfs's defaults for every file Ray opens;
    None keeps gcsfs's own.
    """
    fs, base_path = fsspec.core.url_to_fs(prefix)
    if str(prefix).startswith("gs://"):
        assert_fsspec_gcsfs(prefix)
    paths = sorted(fs.glob(f"{base_path.rstrip('/')}/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no Parquet files found under {prefix}")
    if cache_type is not None or block_size is not None:
        if not isinstance(fs, gcsfs.GCSFileSystem):
            raise ValueError(
                f"cache_type/block_size need gcsfs, got {type(fs).__name__}"
            )
        options = dict(fs.storage_options, cache_type=cache_type, block_size=block_size)
        fs = _GCSFileSystemWithCacheType(**options)
    arrow_fs = pyarrow.fs.PyFileSystem(pyarrow.fs.FSSpecHandler(fs))
    if str(prefix).startswith("gs://"):
        assert_gcsfs_backed(arrow_fs)
    return arrow_fs, paths


def build_dataset(arrow_fs, paths, params):
    """Constructs a Ray Data Dataset backed by PyArrow and gcsfs."""
    file_shuffle = None
    if params.access == "shuffled" and params.file_shuffle:
        file_shuffle = ray.data.FileShuffleConfig(seed=42, reseed_after_execution=True)

    concurrency = (
        min(params.num_workers, len(paths)) if params.num_workers > 0 else None
    )

    ds = ray.data.read_parquet(
        paths,
        filesystem=arrow_fs,
        shuffle=file_shuffle,
        concurrency=concurrency,
    )
    # Ray pushes select_columns down into the Parquet scan (read_parquet's own
    # columns= is deprecated), so only the selected column chunks are fetched.
    columns = params.read_columns()
    if columns:
        ds = ds.select_columns(columns)
    return ds


class _TextParquetCollateFn(ray.data.collate_fn.NumpyBatchCollateFn):
    """Collator for text_parquet that preserves string text as a list without tensor error."""

    def __call__(self, batch):
        import torch

        return {
            "text": list(batch["text"]),
            "label": torch.as_tensor(batch["label"]),
        }


def _rows_in_batch(batch):
    if hasattr(batch, "num_rows"):  # pyarrow batches (feature columns)
        return int(batch.num_rows)
    v = batch.get("label")
    if v is None:
        v = next(iter(batch.values()))
    if hasattr(v, "shape"):
        return int(v.shape[0])
    return len(v)


def _torch_batch_kwargs(params, shuffle_seed, collate_fn, device):
    """iter_torch_batches arguments; on GPU, Ray copies (and pins) natively."""
    import torch

    shuffled = params.access == "shuffled" and params.shuffle_buffer_size > 0
    return dict(
        batch_size=params.batch_size,
        prefetch_batches=params.prefetch_factor,
        local_shuffle_buffer_size=params.shuffle_buffer_size if shuffled else None,
        local_shuffle_seed=shuffle_seed,
        collate_fn=collate_fn,
        device=device if device is not None else torch.device("cpu"),
        # Ray pins only pure-tensor batches, i.e. without a custom collate.
        pin_memory=device_lib.pin_memory(device) and collate_fn is None,
        drop_last=False,
    )


def _iter_batches(source, params, shuffle_seed, collate_fn, device):
    """Batches from a Dataset or streaming split, delivered to ``device``.

    ``feed`` adds the per-round sync and moves tensors Ray leaves on the host
    (text_parquet's custom collate); already-moved tensors are untouched.

    With feature columns, batches stay pyarrow tables on the host: the case
    measures the projected read, and binary columns have no tensor form.
    """
    if params.has_features:
        shuffled = params.access == "shuffled" and params.shuffle_buffer_size > 0
        return source.iter_batches(
            batch_size=params.batch_size,
            batch_format="pyarrow",
            prefetch_batches=params.prefetch_factor,
            local_shuffle_buffer_size=params.shuffle_buffer_size if shuffled else None,
            local_shuffle_seed=shuffle_seed,
            drop_last=False,
        )
    batches = source.iter_torch_batches(
        **_torch_batch_kwargs(params, shuffle_seed, collate_fn, device)
    )
    return device_lib.feed(batches, device)


def _epoch_shuffle_seed(params, epoch: int) -> int | None:
    if params.access == "shuffled" and params.shuffle_buffer_size > 0:
        return 42 + epoch
    return None


def _consume_batches(source, params, shuffle_seed, collate_fn, device):
    """Consume all batches from ``source`` and return ``(first_batch, end, rows)``."""
    first_batch = None
    rows = 0
    for batch in _iter_batches(source, params, shuffle_seed, collate_fn, device):
        if first_batch is None:
            first_batch = timestamp()
        rows += _rows_in_batch(batch)
    return first_batch, timestamp(), rows


@ray.remote(num_cpus=1)
class _ShardConsumer:
    """Persistent rank-pinned accelerator consumer that keeps its dataset or split.

    Holding ``source`` for the whole case keeps Ray's execution count across
    rounds, so ``FileShuffleConfig(reseed_after_execution=True)`` reshuffles files
    every round instead of repeating round 1's order.
    """

    def __init__(
        self,
        rank: int,
        params,
        source,
        rank_env: dict[str, str],
    ):
        os.environ.update(rank_env)
        self._params = params
        self._source = source
        # Ray pins a GPU actor to one device via CUDA_VISIBLE_DEVICES (index 0);
        # TPU actors (RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS) bind by rank.
        index = rank if accelerator.device_kind() == "tpu" else 0
        self._device = device_lib.rank_device(index)

    def ready(self) -> bool:
        return True

    def consume(self, shuffle_seed, collate_fn):
        return _consume_batches(
            self._source, self._params, shuffle_seed, collate_fn, self._device
        )


def run_single_rank(dataset, params, *, get_timeout=None):
    """Iterates dataset on single consumer rank across rounds.

    ``get_timeout`` bounds each blocking ``ray.get`` (see ``_ray_get``).
    """
    collate_fn = _TextParquetCollateFn() if params.fmt == "text_parquet" else None
    per_epoch = []
    ttfb = None
    if _uses_actors(params):
        resources = _actor_resources(1)
        actor_env = _actor_rank_env(accelerator.device_kind(), 1, 0)
        actor = None
        try:
            actor = _ShardConsumer.options(**resources).remote(
                0, params, dataset, actor_env
            )
            _ray_get(actor.ready.remote(), timeout=get_timeout)
            for epoch in range(params.rounds):
                shuffle_seed = _epoch_shuffle_seed(params, epoch)
                begin = timestamp()
                first_batch, end, rows = _ray_get(
                    actor.consume.remote(shuffle_seed, collate_fn),
                    timeout=get_timeout,
                )
                if epoch == 0 and first_batch is not None:
                    ttfb = first_batch - begin
                per_epoch.append((begin, end, rows))
        finally:
            if actor is not None:
                _kill_actors([actor])
    else:
        device = None if params.has_features else device_lib.rank_device(0)
        for epoch in range(params.rounds):
            shuffle_seed = _epoch_shuffle_seed(params, epoch)
            begin = timestamp()
            first_batch, end, rows = _consume_batches(
                dataset, params, shuffle_seed, collate_fn, device
            )
            if epoch == 0 and first_batch is not None:
                ttfb = first_batch - begin
            per_epoch.append((begin, end, rows))

    durations = [end - begin for begin, end, _ in per_epoch]
    rows_list = [r for _, _, r in per_epoch]
    return durations, rows_list, (ttfb if ttfb is not None else float("inf"))


@ray.remote(num_cpus=1)
def _consume_shard(shard, params, shuffle_seed, collate_fn):
    """Consumes one streaming split, returning (first_batch, end, rows) timestamps."""
    # Tasks serve CPU runs and host-only feature-column cases (accelerator
    # consumers are _ShardConsumer actors); rank_device is None on CPU.
    device = None if params.has_features else device_lib.rank_device(0)
    return _consume_batches(shard, params, shuffle_seed, collate_fn, device)


def run_multi_rank(dataset, params, *, get_timeout=None):
    """Iterates dataset split equally across world_size consumer ranks concurrently.

    ``get_timeout`` bounds each blocking ``ray.get`` (see ``_ray_get``).
    """
    world_size = params.world_size
    epoch_records = []
    collate_fn = _TextParquetCollateFn() if params.fmt == "text_parquet" else None
    # Feature-column batches stay on the host, so those tasks take no accelerator.
    if params.has_features:
        resources = {}
    elif _uses_actors(params):
        resources = _actor_resources(world_size)
    else:
        resources = accelerator.ray_resources(world_size)
    actors = []
    try:
        # Split once per case, on every device, including CPU. This is a disclosed
        # fix of main, which split every round: FileShuffleConfig(
        # reseed_after_execution=True) reseeds the file order from the split
        # coordinator's execution count, and a fresh split resets that count, so
        # main read every round's files in round 1's order.
        splits = dataset.streaming_split(n=world_size, equal=False)
        if _uses_actors(params):
            kind = accelerator.device_kind()
            for rank in range(world_size):
                actor_env = _actor_rank_env(kind, world_size, rank)
                actors.append(
                    _ShardConsumer.options(**resources).remote(
                        rank, params, splits[rank], actor_env
                    )
                )
            _ray_get([actor.ready.remote() for actor in actors], timeout=get_timeout)
        for epoch in range(params.rounds):
            shuffle_seed = _epoch_shuffle_seed(params, epoch)
            # Start the clock before dispatch so the time Ray spends scheduling the
            # consumer tasks is charged to the epoch instead of being invisible.
            begin = timestamp()
            if actors:
                futures = [
                    actor.consume.remote(shuffle_seed, collate_fn) for actor in actors
                ]
            else:
                futures = [
                    _consume_shard.options(**resources).remote(
                        split, params, shuffle_seed, collate_fn
                    )
                    for split in splits
                ]
            epoch_records.append(
                [
                    (
                        begin,
                        end,
                        rows,
                        (
                            (first_batch - begin)
                            if first_batch is not None
                            else float("inf")
                        ),
                    )
                    for first_batch, end, rows in _ray_get(
                        futures, timeout=get_timeout, cancel_tasks=not actors
                    )
                ]
            )
    finally:
        _kill_actors(actors)

    results = []
    for r in range(world_size):
        per_epoch = [
            (epoch_records[e][r][0], epoch_records[e][r][1], epoch_records[e][r][2])
            for e in range(params.rounds)
        ]
        rank_ttfb = epoch_records[0][r][3]
        results.append((per_epoch, rank_ttfb))

    return reduce_split(results, params.rounds)


def _run_read_in_process(prefix, params, *, get_timeout=None) -> ReadResult:
    """Build dataset and execute read rounds in the current Ray driver process."""
    build_start = time.perf_counter()
    arrow_fs, paths = resolve_parquet_source(
        prefix, params.cache_type, params.block_size
    )
    dataset = build_dataset(arrow_fs, paths, params)
    build_seconds = time.perf_counter() - build_start

    if params.split_by_node and params.world_size > 1:
        durations, rows_list, ttfb = run_multi_rank(
            dataset, params, get_timeout=get_timeout
        )
    else:
        durations, rows_list, ttfb = run_single_rank(
            dataset, params, get_timeout=get_timeout
        )

    return ReadResult(durations, rows_list, ttfb, build_seconds)


def _run_read_isolated(prefix, params) -> ReadResult:
    """Run non-CPU Ray Data read in an isolated subprocess so parent never touches Ray/devices."""
    return ReadResult(
        *dl_driver.run_worker(
            functools.partial(launcher.run_subprocess, cpu_only=params.host_only()),
            _WORKER_MODULE,
            prefix,
            params,
        )
    )


class RayDataReadDriver:
    """Driver for single and multi-rank Ray Data streaming read benchmarks."""

    formats = ("pretok_parquet", "text_parquet")

    def run_read(self, prefix, params, manifest):
        del manifest
        if accelerator.device_kind() != "cpu":
            return _run_read_isolated(prefix, params)
        # CPU keeps main's process model: Ray runs in this process.
        ensure_ray_initialized()
        return _run_read_in_process(prefix, params)
