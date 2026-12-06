"""Shared utilities, models, and execution harness for Ray checkpointing benchmarks."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import os
import shutil
import tempfile
from collections.abc import Iterator, Mapping

import fsspec
import pyarrow.fs
import ray
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict

from gcsfs.tests.perf.subsystembenchmarks._common import (
    accelerator,
    child_env,
    launcher,
)
from gcsfs.tests.perf.subsystembenchmarks._common.ports import find_free_port
from gcsfs.tests.perf.subsystembenchmarks.checkpointing._dist import cpu_main_path
from gcsfs.tests.perf.subsystembenchmarks.checkpointing._llama_tp import apply_llama_tp
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.model_staging import (
    MODEL_CACHE_DIR_ENV,
    cache_root,
    model_dir,
)
from gcsfs.tests.perf.subsystembenchmarks.dataloading.driver import assert_fsspec_gcsfs

_RAY_NOSET_TPU_ENV = "RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS"
# Bounds every blocking ray.get on the accelerator path: a rank that fails TPU init
# (e.g. a SliceBuilder port race) otherwise leaves its peers waiting forever.
RAY_GET_TIMEOUT_S = 1800
# Bounds the graceful actor exit in kill_actors before falling back to ray.kill.
ACTOR_EXIT_TIMEOUT_S = 30
_WORKER_MODULE = (
    "gcsfs.tests.perf.subsystembenchmarks.checkpointing.ray_pytorch._worker"
)


def _apply_env(target_env: Mapping[str, str]) -> None:
    """Sync ``os.environ`` to ``target_env``, removing keys scrubbed by ``child_env``."""
    for key in set(os.environ) - set(target_env):
        os.environ.pop(key, None)
    os.environ.update(target_env)


def _configure_post_ray_tpu_env(world_size: int, master_port: int) -> None:
    """Apply ``child_env`` with ``master_port`` and TorchTPU launch env after Ray starts."""
    spec = child_env.LaunchSpec(
        kind="tpu",
        world_size=world_size,
        local_nprocs=world_size,
        active_nodes=1,
        master_port=master_port,
    )
    _apply_env(child_env.child_env(spec))
    os.environ[_RAY_NOSET_TPU_ENV] = "1"

    from torch.tpu import distributed as tpu_distributed

    tpu_distributed.set_tpu_launch_env(nnodes=1, nproc_per_node=world_size)


def _actor_rank_env(
    kind: str,
    world_size: int,
    rank: int,
    master_port: int,
) -> dict[str, str]:
    """Build the per-rank env dict passed via Ray actor ``runtime_env["env_vars"]``.

    Carries post-``ray.init`` launch keys (``MASTER_*``, ``TORCH_TPU_*``,
    ``CHILD_MARKER_ENV``) because Ray actors otherwise inherit the raylet's
    pre-``ray.init`` environment, plus each rank's explicit identity from
    ``child_env.rank_env``. Passing them in ``runtime_env`` ensures they are
    present before ``import torch`` inside the actor process.
    """
    spec = child_env.LaunchSpec(
        kind=kind,
        world_size=world_size,
        local_nprocs=world_size,
        active_nodes=1,
        master_port=master_port,
    )
    env: dict[str, str] = {}
    if child_env.CHILD_MARKER_ENV in os.environ:
        env[child_env.CHILD_MARKER_ENV] = os.environ[child_env.CHILD_MARKER_ENV]
    if kind == "tpu" and world_size > 1:
        for key, value in os.environ.items():
            if key.startswith("TORCH_TPU_"):
                env[key] = value
    if world_size > 1:
        env["MASTER_ADDR"] = "localhost"
        env["MASTER_PORT"] = str(master_port)
    env.update(child_env.rank_env(spec, rank, rank))
    return env


@contextlib.contextmanager
def _per_run_tmpdir(tmp_root: str | None) -> Iterator[str]:
    """Allocate a private (``0o700``) per-run ``TMPDIR``, export it, and remove it on exit."""
    parent_dir = tmp_root or os.environ.get("TMPDIR") or None
    run_tmpdir = tempfile.mkdtemp(prefix="ssb-ray-tmp-", dir=parent_dir)
    prev_tmpdir = os.environ.get("TMPDIR")
    prev_cached_tempdir = tempfile.tempdir
    os.environ["TMPDIR"] = run_tmpdir
    tempfile.tempdir = None
    try:
        yield run_tmpdir
    finally:
        if prev_tmpdir is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = prev_tmpdir
        tempfile.tempdir = prev_cached_tempdir
        shutil.rmtree(run_tmpdir, ignore_errors=True)


def ensure_ray_initialized():
    """Initializes local Ray cluster on CPU if not already running."""
    if not ray.is_initialized():
        ray.init(
            include_dashboard=False,
            ignore_reinit_error=True,
            logging_level=logging.WARNING,
        )


def _init_isolated_ray(world_size: int) -> None:
    """Initialize a local Ray cluster after scrubbing inherited rank/TPU env.

    On TPU with ``world_size > 1``, ``RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS=1``
    is set before ``ray.init()`` so the raylet does not mask sibling chips from
    TorchTPU multi-process workers. ``set_tpu_launch_env`` runs after ``ray.init()``
    so SliceBuilder ports never collide with Ray daemon ephemeral ports.
    """
    if ray.is_initialized():
        return
    kind = accelerator.device_kind()
    if kind == "tpu":
        accelerator.check_tpu_local_world_size(world_size)
    spec = child_env.LaunchSpec(
        kind=kind,
        world_size=world_size,
        local_nprocs=world_size,
        active_nodes=1,
    )
    _apply_env(child_env.child_env(spec))
    if kind == "tpu" and world_size > 1:
        os.environ[_RAY_NOSET_TPU_ENV] = "1"
    else:
        os.environ.pop(_RAY_NOSET_TPU_ENV, None)
    ray.init(
        address="local",
        include_dashboard=False,
        ignore_reinit_error=True,
        logging_level=logging.WARNING,
    )


def kill_actors(workers) -> None:
    """Terminate Ray actors before cluster shutdown.

    Actors first exit gracefully (``__ray_terminate__``) so their multiprocessing
    resource trackers unlink the named semaphores they created (``/dev/shm/sem.mp-*``,
    e.g. tqdm locks under Python 3.14's forkserver default); ``ray.kill`` (SIGKILL)
    then stops any actor still running, such as one hung in TorchTPU init.
    """
    if not workers or not ray.is_initialized():
        return
    refs = []
    for worker in workers:
        try:
            refs.append(worker.__ray_terminate__.remote())
        except Exception:
            pass
    if refs:
        try:
            ray.wait(refs, num_returns=len(refs), timeout=ACTOR_EXIT_TIMEOUT_S)
        except Exception:
            pass
    for worker in workers:
        try:
            ray.kill(worker, no_restart=True)
        except Exception:
            pass


def shutdown_ray() -> None:
    """Shut down Ray if initialized."""
    if ray.is_initialized():
        ray.shutdown()


def run_ray_workers(
    worker_cls,
    world_size: int,
    prefix: str,
    params,
    *,
    run_method: str,
    setup_method: str | None = None,
    tmp_root: str | None = None,
):
    """Spawn ``world_size`` Ray actors, optionally run setup, then ``run_method``.

    On ``cpu_main_path()`` this is main's in-process flow: plain ``ray.init`` in the
    case process and default actor options. Otherwise (inside the isolated
    subprocess) actors get accelerator resources, explicit rank env and a private
    RAM ``TMPDIR``; every ``ray.get`` is bounded by ``RAY_GET_TIMEOUT_S`` and the
    actors are killed on the way out.
    """
    if cpu_main_path():
        ensure_ray_initialized()
        port = find_free_port()
        workers = [
            worker_cls.remote(rank, world_size, port, prefix, params)
            for rank in range(world_size)
        ]
        if setup_method is not None:
            ray.get([getattr(w, setup_method).remote() for w in workers])
        return ray.get([getattr(w, run_method).remote() for w in workers])

    model_cache = cache_root()
    actor_options = dict(accelerator.ray_resources(world_size))
    _init_isolated_ray(world_size)
    # An actor Ray cannot place stays pending until setup's get times out.
    accelerator.check_ray_capacity(ray.cluster_resources(), world_size)
    kind = accelerator.device_kind()
    port = find_free_port()
    if kind == "tpu" and world_size > 1:
        _configure_post_ray_tpu_env(world_size, port)
    with _per_run_tmpdir(tmp_root or _ram_staging_root()) as run_tmpdir:
        # Checkpoint.as_directory() downloads into tempfile.gettempdir(); keep it
        # off the boot disk in a private per-run directory removed on exit. Every
        # actor on the host shares run_tmpdir, so Ray's download lock still dedupes
        # across ranks. Pin the model cache so actors still find the staged model,
        # and pass per-rank env via runtime_env so it is set before import torch.
        workers = []
        try:
            workers = [
                worker_cls.options(
                    **actor_options,
                    runtime_env={
                        "env_vars": {
                            "TMPDIR": run_tmpdir,
                            MODEL_CACHE_DIR_ENV: model_cache,
                            **_actor_rank_env(kind, world_size, rank, port),
                        }
                    },
                ).remote(
                    rank,
                    world_size,
                    port,
                    prefix,
                    params,
                )
                for rank in range(world_size)
            ]
            if setup_method is not None:
                ray.get(
                    [getattr(w, setup_method).remote() for w in workers],
                    timeout=RAY_GET_TIMEOUT_S,
                )
            return ray.get(
                [getattr(w, run_method).remote() for w in workers],
                timeout=RAY_GET_TIMEOUT_S,
            )
        finally:
            kill_actors(workers)


def run_subprocess_worker(
    op: str,
    prefix: str,
    params,
    *,
    expect_result: bool = False,
) -> dict | None:
    """Launch ``ray_pytorch._worker`` in an isolated subprocess.

    The parent owns the per-run Ray temporary root so a crashed or ``SIGKILL``ed
    subprocess never leaks RAM-disk staging directories.
    """
    with tempfile.TemporaryDirectory(
        prefix="ssb-ray-tmp-",
        dir=_ram_staging_root(),
        ignore_cleanup_errors=True,
    ) as tmp_root:
        return launcher.run_json_worker(
            functools.partial(
                launcher.run_subprocess,
                env={MODEL_CACHE_DIR_ENV: cache_root()},
            ),
            _WORKER_MODULE,
            ["--op", op],
            {
                "prefix": prefix,
                "params": dataclasses.asdict(params),
                "tmp_root": tmp_root,
            },
            expect_result=expect_result,
        )


def is_distributed_strategy(strategy: str) -> bool:
    """Returns True if the strategy requires multi-process coordination."""
    return strategy != "single"


def is_sharded_strategy(strategy: str) -> bool:
    """Returns True if each rank owns a shard of the checkpoint."""
    return strategy in ("fsdp_sharded", "model_parallel_sharded")


class BenchmarkModel(torch.nn.Module):
    """Model combining a frozen large payload and a trainable probe."""

    def __init__(self, payload, probe):
        super().__init__()
        self.payload = payload
        self.probe = probe

    def forward(self, x):
        return self.probe(x)


def load_benchmark_model(params):
    """Loads the benchmark model, freezing the large payload."""
    import transformers

    # The driver's setup() staged a gs:// model; model_dir() is its local copy.
    payload = transformers.AutoModelForCausalLM.from_pretrained(
        model_dir(params.model_id),
        dtype=torch.bfloat16,
        use_cache=False,
        local_files_only=params.model_id.startswith("gs://"),
    )

    for p in payload.parameters():
        p.requires_grad = False

    probe = torch.nn.Linear(8, 8, dtype=torch.bfloat16)
    probe.weight.requires_grad = True

    return BenchmarkModel(payload=payload, probe=probe)


def materialize_adamw_states(optimizer):
    """Eagerly allocate AdamW moments so checkpoint size is realistic."""
    for group in optimizer.param_groups:
        for p in group["params"]:
            state = optimizer.state[p]
            if state:
                continue
            state["step"] = torch.zeros((), dtype=torch.float32)
            state["exp_avg"] = torch.empty_like(p, memory_format=torch.preserve_format)
            state["exp_avg_sq"] = torch.empty_like(
                p, memory_format=torch.preserve_format
            )


def parallelize_model(model, params, device_type: str = "cpu"):
    """Parallelizes the model according to the benchmark strategy."""
    strategy = params.strategy
    if strategy == "single":
        return model

    if strategy == "ddp":
        return torch.nn.parallel.DistributedDataParallel(
            model, find_unused_parameters=False
        )

    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
    )

    if strategy in ("fsdp_sharded", "fsdp_full"):
        mesh = init_device_mesh(device_type, (params.world_size,))
        for layer in model.payload.model.layers:
            fully_shard(layer, mesh=mesh, mp_policy=mp_policy)
        fully_shard(model.payload, mesh=mesh, mp_policy=mp_policy)
        fully_shard(model.probe, mesh=mesh, mp_policy=mp_policy)
        return model

    if strategy in ("model_parallel_sharded", "model_parallel_full"):
        mesh = init_device_mesh(
            device_type,
            (params.data_parallel_size, params.tensor_parallel_size),
            mesh_dim_names=("dp", "tp"),
        )
        dp_mesh = mesh["dp"]
        tp_mesh = mesh["tp"]

        if params.tensor_parallel_size > 1:
            apply_llama_tp(model.payload, tp_mesh)
        for layer in model.payload.model.layers:
            fully_shard(layer, mesh=dp_mesh, mp_policy=mp_policy)
        fully_shard(model.payload, mesh=dp_mesh, mp_policy=mp_policy)
        fully_shard(model.probe, mesh=dp_mesh, mp_policy=mp_policy)
        return model

    raise ValueError(f"Unknown strategy: {strategy}")


def setup_model_and_optimizer(params, device: torch.device | None = None):
    """Loads, places, and parallelizes the benchmark model, then materializes AdamW states.

    FSDP/TP strategies parallelize the CPU-loaded model first: ``fully_shard`` and
    ``distribute_tensor`` move each module's parameters to the mesh device and keep
    only this rank's shard, so a device never holds the whole model. ``single`` and
    ``ddp`` keep a full replica per rank and are moved explicitly.
    """
    model = load_benchmark_model(params)
    device_type = device.type if device is not None else "cpu"
    if device is not None and params.strategy in ("single", "ddp"):
        model = model.to(device)
    model = parallelize_model(model, params, device_type)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    materialize_adamw_states(optimizer)
    return model, optimizer


def resolve_storage(prefix: str):
    """Resolves fsspec and PyArrow filesystems for checkpoint storage."""
    fs, base_path = fsspec.core.url_to_fs(prefix)
    if str(prefix).startswith("gs://"):
        assert_fsspec_gcsfs(prefix)
    arrow_fs = pyarrow.fs.PyFileSystem(pyarrow.fs.FSSpecHandler(fs))
    return fs, arrow_fs, base_path


def _pyarrow_fs_copy_files(
    source,
    destination,
    source_filesystem=None,
    destination_filesystem=None,
    chunk_size=64 * 1024 * 1024,
):
    """Copies files using PyArrow with 64 MiB chunk size for high-throughput transfers."""
    return pyarrow.fs.copy_files(
        source,
        destination,
        source_filesystem=source_filesystem,
        destination_filesystem=destination_filesystem,
        chunk_size=chunk_size,
    )


def _ram_staging_root(min_free_gb: float = 50.0) -> str | None:
    """Return a writable RAM-backed directory with ``min_free_gb`` free, else None."""
    for candidate in ("/mnt/ramdisk", "/dev/shm"):
        if os.path.isdir(candidate) and os.access(candidate, os.W_OK):
            try:
                stat = os.statvfs(candidate)
                avail_gb = (stat.f_bavail * stat.f_frsize) / (1024**3)
                if avail_gb >= min_free_gb:
                    return candidate
            except Exception as e:
                logging.warning(
                    "Could not use staging directory candidate %s: %s",
                    candidate,
                    e,
                )
    return None


def _get_staging_dir(prefix: str, min_free_gb: float = 50.0) -> str:
    """Creates a temporary staging directory.

    On ``cpu_main_path()`` this keeps main's direct RAM-root lookup. Off CPU,
    actors receive a parent-owned per-run ``TMPDIR``, so staging through
    ``TMPDIR`` keeps staged checkpoints inside the run directory.
    """
    if cpu_main_path():
        return tempfile.mkdtemp(prefix=prefix, dir=_ram_staging_root(min_free_gb))
    return tempfile.mkdtemp(prefix=prefix, dir=os.environ.get("TMPDIR") or None)


def stage_checkpoint_locally(
    model,
    optimizer,
    params,
    rank: int,
    staging_prefix: str = "ray-ckpt",
):
    """Gathers the state dict and writes it to a local staging directory."""
    is_sharded = is_sharded_strategy(params.strategy)
    options = StateDictOptions(
        full_state_dict=not is_sharded,
        cpu_offload=not is_sharded,
    )

    local_dir = None
    model_state, opt_state = get_state_dict(model, optimizer, options=options)
    app_state = {"model": model_state, "optimizer": opt_state}
    try:
        if is_sharded:
            local_dir = _get_staging_dir(f"{staging_prefix}-rank{rank}-")
            dcp.save(
                {"app": app_state},
                storage_writer=dcp.FileSystemWriter(local_dir),
            )
        elif rank == 0:
            local_dir = _get_staging_dir(f"{staging_prefix}-rank0-")
            ckpt_file = os.path.join(local_dir, "checkpoint.pt")
            torch.save(app_state, ckpt_file)
    finally:
        del app_state, model_state, opt_state
    return local_dir


def upload_checkpoint(
    local_dir,
    params,
    rank: int,
    arrow_fs,
    fs,
    destination_ckpt: str,
):
    """Copies the staged checkpoint to storage."""
    if local_dir is not None:
        _pyarrow_fs_copy_files(
            local_dir,
            destination_ckpt,
            destination_filesystem=arrow_fs,
        )
    dist.barrier()
    if is_sharded_strategy(params.strategy) and rank == 0:
        fs.touch(f"{destination_ckpt.rstrip('/')}/_SUCCESS")
