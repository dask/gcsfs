"""torchrun worker entrypoint for native PyTorch DCP checkpoint benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import time

import fsspec
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from gcsfs.tests.perf._common.resource_monitor import ResourceMonitor
from gcsfs.tests.perf.subsystembenchmarks._common import nodes
from gcsfs.tests.perf.subsystembenchmarks.checkpointing._dist import (
    _normalize_local_results,
    reduce_durations,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch.common import (
    build_state,
    import_fsspec_filesystem,
    rank_session,
    reader_for,
    step_prefix,
    timed,
    warm_up,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch.model import (
    RUN_SEED,
    SETUP_SEED,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch.parameters import (
    PyTorchCheckpointParameters,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch.planners import (
    RecordingLoadPlanner,
    RecordingSavePlanner,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch.reference import (
    load_weights,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch.state import (
    assert_loaded_state,
    expected_bytes_requested,
)


def _node_rank() -> int:
    raw = (
        os.environ.get(nodes.NODE_RANK_ENV, "").strip()
        or os.environ.get("GROUP_RANK", "").strip()
    )
    return int(raw) if raw else 0


class _NodeWindow:
    """Rank 0's timed window, with a ResourceMonitor on every node's local rank 0.

    The monitor is rooted at the torchrun agent (the ranks' parent), so it covers
    every rank on its node.
    """

    def __init__(self) -> None:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.monitor = ResourceMonitor(pid=os.getppid()) if local_rank == 0 else None
        self.start = 0.0
        self.end = 0.0

    def __enter__(self) -> _NodeWindow:
        if self.monitor is not None:
            self.monitor.__enter__()
        self.start = time.time()
        return self

    def __exit__(self, *exc) -> None:
        self.end = time.time()
        if self.monitor is not None:
            self.monitor.__exit__(*exc)

    def snapshot(self) -> dict | None:
        m = self.monitor
        if m is None:
            return None
        return {
            "max_cpu": m.max_cpu,
            "max_mem": m.max_mem,
            "net_recv": m.net_recv,
            "net_sent": m.net_sent,
            "duration": m.duration,
            "vcpus": m.vcpus,
        }


def _merge_snapshots(snapshots: list[dict]) -> dict:
    """Peak CPU and memory of the busiest node; network bytes summed over nodes.

    ``snapshots[0]`` is node 0's (global rank 0 is its local rank 0) and supplies
    the window duration and per-node vCPU count.
    """
    leader = snapshots[0]
    return {
        "max_cpu": max(s["max_cpu"] for s in snapshots),
        "max_mem": max(s["max_mem"] for s in snapshots),
        "net_recv": sum(s["net_recv"] for s in snapshots),
        "net_sent": sum(s["net_sent"] for s in snapshots),
        "duration": leader["duration"],
        "vcpus": leader["vcpus"],
    }


def _reduce_gathered(
    gathered: list[tuple[int, list[tuple[float, float]], dict, dict | None]],
    world_size: int,
    rounds: int,
) -> tuple[list[float], list[dict], dict]:
    by_node: dict[int, list[list[tuple[float, float]]]] = {}
    stats: list[dict] = []
    snapshots: list[dict] = []
    for n_rank, rank_durations, rank_stats, snapshot in gathered:
        by_node.setdefault(n_rank, []).append(rank_durations)
        stats.append(rank_stats)
        if snapshot is not None:
            snapshots.append(snapshot)

    all_normalized = []
    for n_rank in sorted(by_node):
        all_normalized.extend(_normalize_local_results(by_node[n_rank], rounds))
    durations = reduce_durations(all_normalized, world_size, rounds)
    return durations, stats, _merge_snapshots(snapshots)


def _gather_and_write(
    result_file: str | None,
    window: _NodeWindow,
    durations: list[tuple[float, float]],
    stats: dict,
    rounds: int,
) -> None:
    """Gather every rank's timings, stats and node snapshot; rank 0 writes them."""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    payload = (_node_rank(), durations, stats, window.snapshot())
    gathered = [None] * world_size if rank == 0 else None
    dist.gather_object(payload, gathered, dst=0)
    if rank != 0:
        return
    if result_file is None:
        # launcher.run_torchrun uses static rendezvous, so global rank 0 runs on
        # node 0 -- the only node that passes --result-file.
        raise RuntimeError(
            "global rank 0 has no --result-file: it must run on node 0 "
            f"(this is node {_node_rank()}); check the torchrun rendezvous backend"
        )
    reduced, all_stats, resource_metrics = _reduce_gathered(
        gathered, world_size, rounds  # type: ignore[arg-type]
    )
    with open(result_file, "w") as f:
        json.dump(
            {
                "durations": reduced,
                "window": [window.start, window.end],
                "resource_metrics": resource_metrics,
                "stats": all_stats,
            },
            f,
        )


def _run_save(
    prefix: str,
    params: PyTorchCheckpointParameters,
    *,
    weights,
    device,
    result_file: str | None,
) -> None:
    rank = dist.get_rank()
    _, FsspecWriter = import_fsspec_filesystem()

    layout = params.target_layout()
    state = build_state(params, layout, SETUP_SEED, weights, device)
    warm_up(prefix, device)
    dist.barrier()

    durations: list[tuple[float, float]] = []
    planner: RecordingSavePlanner | None = None
    with _NodeWindow() as window:
        for r in range(params.rounds):
            planner = RecordingSavePlanner()
            writer = FsspecWriter(step_prefix(prefix, r))
            durations.append(
                timed(device, dcp.save, state, storage_writer=writer, planner=planner)
            )

    # Keep only the last step (verified and sized by the runner). Deleting after the
    # monitored window keeps the DELETE traffic out of the resource metrics.
    if rank == 0:
        for r in range(params.rounds - 1):
            fs, root = fsspec.core.url_to_fs(step_prefix(prefix, r))
            fs.rm(root, recursive=True)

    assert planner is not None
    _gather_and_write(
        result_file,
        window,
        durations,
        {"bytes_written": planner.bytes_written},
        params.rounds,
    )
    dist.barrier()


def _run_verify_saved(
    prefix: str, params: PyTorchCheckpointParameters, *, weights, device
) -> None:
    rank = dist.get_rank()
    layout = params.target_layout()
    state = build_state(params, layout, RUN_SEED, weights, device)
    planner = RecordingLoadPlanner()
    dcp.load(state, storage_reader=reader_for(prefix), planner=planner)
    assert_loaded_state(
        rank,
        state,
        planner.bytes_requested,
        expected_bytes_requested(state),
        SETUP_SEED,
        weights,
        device,
    )
    dist.barrier()


def _run_save_source(
    prefix: str, params: PyTorchCheckpointParameters, *, weights, device
) -> None:
    _, FsspecWriter = import_fsspec_filesystem()
    layout = params.source_layout()
    state = build_state(params, layout, SETUP_SEED, weights, device)
    dcp.save(state, storage_writer=FsspecWriter(prefix))
    dist.barrier()


def _run_load(
    prefix: str,
    params: PyTorchCheckpointParameters,
    *,
    weights,
    device,
    result_file: str | None,
) -> None:
    rank = dist.get_rank()
    FsspecReader, _ = import_fsspec_filesystem()

    layout = params.target_layout()
    state = build_state(params, layout, RUN_SEED, weights, device)
    bytes_expected = expected_bytes_requested(state)
    warm_up(prefix, device)
    dist.barrier()

    durations: list[tuple[float, float]] = []
    planner: RecordingLoadPlanner | None = None
    with _NodeWindow() as window:
        for _ in range(params.rounds):
            planner = RecordingLoadPlanner()
            reader = FsspecReader(prefix)
            durations.append(
                timed(device, dcp.load, state, storage_reader=reader, planner=planner)
            )

    assert planner is not None
    _gather_and_write(
        result_file,
        window,
        durations,
        {"read_items": planner.read_items, "bytes_fetched": planner.bytes_fetched},
        params.rounds,
    )

    assert_loaded_state(
        rank,
        state,
        planner.bytes_requested,
        bytes_expected,
        SETUP_SEED,
        weights,
        device,
    )
    dist.barrier()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--op",
        required=True,
        choices=("save", "verify_saved", "save_source", "load"),
    )
    parser.add_argument("--spec-file", required=True)
    parser.add_argument("--result-file", default=None)
    args = parser.parse_args(argv)

    with open(args.spec_file) as f:
        spec = json.load(f)
    prefix = spec["prefix"]
    params = PyTorchCheckpointParameters(**spec["params"])

    with rank_session() as device:
        with load_weights(params.model_id) as weights:
            if args.op == "save":
                _run_save(
                    prefix,
                    params,
                    weights=weights,
                    device=device,
                    result_file=args.result_file,
                )
            elif args.op == "verify_saved":
                _run_verify_saved(prefix, params, weights=weights, device=device)
            elif args.op == "save_source":
                _run_save_source(prefix, params, weights=weights, device=device)
            elif args.op == "load":
                _run_load(
                    prefix,
                    params,
                    weights=weights,
                    device=device,
                    result_file=args.result_file,
                )


if __name__ == "__main__":
    main()
