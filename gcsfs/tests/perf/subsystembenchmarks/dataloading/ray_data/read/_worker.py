"""Isolated subprocess worker for non-CPU Ray Data read benchmarks.

``launcher.run_subprocess`` starts this module with a clean ``child_env``
(pinned to CPU for host-only feature-column cases). For multi-rank TPU cases,
Ray starts first with ``RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS=1``; after
Ray daemons bind their ports, this worker allocates ``MASTER_PORT`` from
``ports.find_free_port()`` and calls ``set_tpu_launch_env(nnodes=1, ...)`` so
SliceBuilder ports never collide with Ray's local daemons. Each rank-pinned
actor then receives the launch keys and ``child_env.rank_env`` explicitly.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Mapping, Sequence

from gcsfs.tests.perf.subsystembenchmarks._common import accelerator, child_env, ports
from gcsfs.tests.perf.subsystembenchmarks.dataloading import driver as dl_driver
from gcsfs.tests.perf.subsystembenchmarks.dataloading.ray_data.read import driver

# Ray otherwise masks each TPU actor to whole chips via TPU_VISIBLE_CHIPS, while
# TorchTPU binds one process per TensorCore and must see the host's full slice.
# TODO: Drop once Ray supports per-TensorCore TPU visibility natively without
# this experimental env override (see ray._private.accelerators.tpu).
_RAY_NOSET_TPU_ENV = "RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Isolated Ray Data read benchmark worker."
    )
    parser.add_argument("--spec-file", required=True, help="Path to JSON spec file.")
    parser.add_argument(
        "--result-file", required=True, help="Path to JSON result output file."
    )
    return parser.parse_args(argv)


def _apply_env(target_env: Mapping[str, str]) -> None:
    """Sync ``os.environ`` to ``target_env``, removing keys scrubbed by ``child_env``."""
    for key in set(os.environ) - set(target_env):
        os.environ.pop(key, None)
    os.environ.update(target_env)


def _prepare_worker_env(kind: str, world_size: int, *, uses_actors: bool) -> None:
    """Validate device capacity and scrub inherited rank/TPU env before Ray starts."""
    uses_tpu_actors = kind == "tpu" and uses_actors
    if uses_tpu_actors:
        accelerator.check_tpu_local_world_size(world_size)
    if uses_actors:
        # Fails fast, before Ray starts, when world_size exceeds local devices.
        accelerator.ray_resources(world_size)
    spec = child_env.LaunchSpec(
        kind=kind,
        world_size=world_size,
        local_nprocs=world_size,
        active_nodes=1,
    )
    _apply_env(child_env.child_env(spec))
    if uses_tpu_actors and world_size > 1:
        os.environ[_RAY_NOSET_TPU_ENV] = "1"
    elif kind == "tpu":
        os.environ.pop(_RAY_NOSET_TPU_ENV, None)


def _configure_post_ray_tpu_env(world_size: int) -> None:
    """Allocate ``MASTER_PORT`` and TorchTPU launch env after Ray daemons bind."""
    master_port = ports.find_free_port()
    spec = child_env.LaunchSpec(
        kind="tpu",
        world_size=world_size,
        local_nprocs=world_size,
        active_nodes=1,
        master_port=master_port,
    )
    # child_env keeps _RAY_NOSET_TPU_ENV, set before Ray started.
    _apply_env(child_env.child_env(spec))

    from torch.tpu import distributed as tpu_distributed

    tpu_distributed.set_tpu_launch_env(nnodes=1, nproc_per_node=world_size)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    prefix, params, _ = dl_driver.read_worker_spec(args.spec_file)

    kind = accelerator.device_kind()
    uses_actors = driver._uses_actors(params)
    uses_tpu_actors = kind == "tpu" and uses_actors
    multi_rank = params.split_by_node and params.world_size > 1
    world_size = params.world_size if multi_rank else 1

    _prepare_worker_env(kind, world_size, uses_actors=uses_actors)

    try:
        # This process is the isolated accelerator child even when cpu_only pins
        # its device to CPU (host-only cases), so it always runs a private local
        # cluster and bounds every consumer get.
        driver.ensure_ray_initialized(isolated=True)
        if uses_tpu_actors and world_size > 1:
            _configure_post_ray_tpu_env(world_size)
        result = driver._run_read_in_process(
            prefix, params, get_timeout=driver.RAY_GET_TIMEOUT_SECONDS
        )
    finally:
        driver.shutdown_ray()

    dl_driver.write_worker_result(
        args.result_file,
        result.durations,
        result.rows_per_epoch,
        result.ttfb_seconds,
        result.build_seconds,
    )


if __name__ == "__main__":
    main()
