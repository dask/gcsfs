import os
import time

from gcsfs.tests.perf.subsystembenchmarks._common.ports import (  # noqa: F401
    PORT_BLOCK_SIZE,
    _port_is_free,
    find_free_port,
)

# Cap on spawned ranks to prevent OOM on test-c4-highmem.
MAX_RANKS = 16
MIN_OPEN_FILES = 65536


def _ensure_open_file_limit(min_nofile: int = MIN_OPEN_FILES) -> None:
    """Raises soft RLIMIT_NOFILE toward hard limit for multi-rank shared-tensor spawns."""
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = min_nofile if hard == resource.RLIM_INFINITY else min(hard, min_nofile)
    if soft < target:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        except (OSError, ValueError):
            pass


def run_split(prefix, params, target_fn, world_size_override=None) -> list[float]:
    """Spawns processes to run the distributed benchmark and gathers timing."""
    ranks = spawn_split(prefix, params, target_fn, world_size_override)
    ranks.join()
    return ranks.durations


def _terminate(context, grace_s: float = 10.0) -> None:
    """Terminates worker processes on ``context``, escalating to SIGKILL."""
    procs = []
    for proc in getattr(context, "processes", None) or ():
        try:
            proc.terminate()
        except (OSError, ValueError):
            continue
        procs.append(proc)
    deadline = time.monotonic() + grace_s
    for proc in procs:
        proc.join(max(0.0, deadline - time.monotonic()))

    survivors = []
    for proc in procs:
        if proc.is_alive():
            try:
                proc.kill()
            except (OSError, ValueError):
                continue
            survivors.append(proc)
    if survivors:
        kill_deadline = time.monotonic() + grace_s
        for proc in survivors:
            proc.join(max(0.0, kill_deadline - time.monotonic()))


class SpawnedRanks:
    """Ranks spawned by spawn_split.

    ``durations`` is reduced as soon as every rank has reported, so a caller
    can stop timing or monitoring while the ranks do post-run work (such as
    verifying loaded bytes). ``join`` waits for the ranks to exit and re-raises
    a rank failure; ``close`` terminates any remaining workers and shuts down
    the SyncManager idempotently.
    """

    def __init__(self, durations, context, manager):
        self.durations = durations
        self._context = context
        self._manager = manager
        self._closed = False

    def join(self) -> None:
        if self._closed:
            return
        try:
            while not self._context.join():
                pass
        except BaseException:
            _terminate(self._context)
            raise
        finally:
            self._closed = True
            self._manager.shutdown()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            _terminate(self._context)
        finally:
            self._manager.shutdown()


def spawn_split(prefix, params, target_fn, world_size_override=None) -> SpawnedRanks:
    """Spawns the ranks and returns once every rank has put its result."""
    import queue

    import torch.multiprocessing as mp

    _ensure_open_file_limit()
    ctx = mp.get_context("spawn")
    world_size = params.world_size
    if world_size_override is not None:
        world_size = world_size_override
    world_size = min(world_size, MAX_RANKS)
    port = find_free_port()

    manager = ctx.Manager()
    context = None
    try:
        q = manager.Queue()
        context = mp.spawn(
            target_fn,
            args=(world_size, port, prefix, params, q),
            nprocs=world_size,
            join=False,
        )
        results = []
        while len(results) < world_size:
            try:
                results.append(q.get(timeout=1))
            except queue.Empty:
                # Raises if a rank died before reporting.
                if context.join(timeout=0):
                    raise RuntimeError("ranks exited without reporting results")
    except BaseException:
        try:
            _terminate(context)
        finally:
            manager.shutdown()
        raise

    return SpawnedRanks(_reduce(results, world_size, params.rounds), context, manager)


def _reduce(results, world_size, rounds) -> list[float]:
    if all(r is None for r in results):
        return []

    # We reduce across ranks for each round.
    durations = []
    for r in range(rounds):
        begins = [results[rank][r][0] for rank in range(world_size)]
        ends = [results[rank][r][1] for rank in range(world_size)]
        durations.append(max(ends) - min(begins))
    return durations


def setup_distributed_env(
    rank: int, world_size: int, port: int, device: str = "cpu"
) -> None:
    """Initializes the distributed environment for a multiprocess worker."""
    import torch
    import torch.distributed as dist

    from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch.device import (
        backend_for,
    )

    backend = backend_for(device)
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)

    if device == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group(backend, rank=rank, world_size=world_size)
