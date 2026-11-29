"""Per-case placement, node-count sizing, and skip selection."""

from __future__ import annotations

import dataclasses
import math
import os

from gcsfs.tests.perf.subsystembenchmarks._common import accelerator, limitations
from gcsfs.tests.perf.subsystembenchmarks._common.nodes import (
    NODES_ENV,
    NodeGroup,
    int_env,
)

DEVICES_PER_NODE_ENV = "GCSFS_SUBSYSTEM_DEVICES_PER_NODE"
COLLECTED_CASES_FILE_ENV = "GCSFS_SUBSYSTEM_COLLECTED_CASES_FILE"
OUTCOME_FILE_ENV = "GCSFS_SUBSYSTEM_OUTCOME_FILE"
GROUP_ENV = "GCSFS_SUBSYSTEM_GROUP"
CASES_ENV = "GCSFS_SUBSYSTEM_CASES"

_VALID_ACCELS = ("cpu", "gpu", "tpu")


@dataclasses.dataclass(frozen=True)
class Placement:
    active_nodes: int
    local_nprocs: int  # ranks on this node; 0 if this node sits out
    devices_needed: int  # per node; 0 for host-only cases


@dataclasses.dataclass(frozen=True)
class Skip:
    reason: str
    limitation: bool = False


def _normalize_accel(accel: str) -> str:
    """Normalize accelerator labels ('cuda' -> 'gpu') and reject unknown kinds."""
    normalized = "gpu" if accel == "cuda" else accel
    if normalized not in _VALID_ACCELS:
        raise ValueError(
            f"Unsupported accelerator {accel!r}; expected 'cpu', 'gpu', 'cuda', or 'tpu'"
        )
    return normalized


def is_host_only(params) -> bool:
    """Return True when ``params`` runs strictly on host CPU and needs 0 accelerators."""
    fn = getattr(params, "host_only", None)
    return bool(fn()) if callable(fn) else bool(fn)


def devices_per_node() -> int:
    """Return configured devices per node, or probe local capacity if unset."""
    env_val = int_env(DEVICES_PER_NODE_ENV)
    if env_val is not None:
        return env_val
    return accelerator.local_device_count()


def job_nodes() -> int | None:
    """Return configured node count for a multi-node job, or None if unset."""
    return int_env(NODES_ENV)


def nodes_needed(world_size: int, per_node: int) -> int:
    """Return the number of ``per_node``-device nodes required for ``world_size`` ranks."""
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if per_node <= 0:
        raise ValueError(f"per_node must be positive, got {per_node}")
    return math.ceil(world_size / per_node)


def target_accelerator(*, probe_devices: bool | None = None) -> str:
    """Return accelerator type for placement/limitation lookup.

    When ``probe_devices`` is ``False`` (or when listing collected cases and
    ``probe_devices`` is ``None``), an explicit ``GCSFS_SUBSYSTEM_DEVICE``
    value is normalized without probing local hardware.
    """
    if probe_devices is None:
        probe_devices = not bool(os.environ.get(COLLECTED_CASES_FILE_ENV))
    if not probe_devices:
        requested = os.environ.get(accelerator.DEVICE_ENV, "auto").strip() or "auto"
        if requested in ("cpu", "cuda", "gpu", "tpu"):
            return _normalize_accel(requested)
    return accelerator.accelerator_type()


def devices_needed(params, accel: str) -> int:
    """Return how many accelerator devices one node must provide for ``params``.

    Ranks own one device each, except where ``params`` declares
    ``GPU_RANKS_SHARE_DEVICES`` (dataloading binds ranks to ``rank % gpu_count``
    and gives Ray tasks fractional GPUs), which needs only one GPU per node.
    """
    norm_accel = _normalize_accel(accel)
    if norm_accel == "gpu" and getattr(params, "GPU_RANKS_SHARE_DEVICES", False):
        return 1
    return params.max_world_size()


def _check_tpu_device_count(
    accel: str,
    per_node: int,
    nodes: int | None,
    *,
    probe_devices: bool,
) -> None:
    if accel == "tpu" and probe_devices and nodes is not None and nodes > 1:
        probed = accelerator.local_device_count()
        if probed != per_node:
            raise accelerator.AcceleratorSetupError(
                f"--devices-per-node={per_node} but this TPU host exposes "
                f"{probed} devices (TensorCores); pass {probed}"
            )


def _size_placement(
    *,
    world_size: int,
    need: int,
    accel: str,
    per_node: int,
    nodes: int | None,
    node_rank: int,
    multi_node_ok: bool,
    host_only: bool,
    probe_devices: bool,
) -> Placement | Skip:
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if per_node <= 0:
        raise ValueError(f"devices_per_node must be positive, got {per_node}")
    if node_rank < 0:
        raise ValueError(f"node_rank must be >= 0, got {node_rank}")
    if nodes is not None:
        if nodes <= 0:
            raise ValueError(f"nodes must be positive, got {nodes}")
        if node_rank >= nodes:
            raise ValueError(f"node_rank={node_rank} must be < nodes={nodes}")

    if host_only:
        local_nprocs = world_size if node_rank == 0 else 0
        return Placement(active_nodes=1, local_nprocs=local_nprocs, devices_needed=0)

    _check_tpu_device_count(accel, per_node, nodes, probe_devices=probe_devices)

    if need <= per_node:
        local_nprocs = world_size if node_rank == 0 else 0
        return Placement(
            active_nodes=1,
            local_nprocs=local_nprocs,
            devices_needed=need,
        )

    if not multi_node_ok:
        return Skip(f"needs {need} devices; host has {per_node}")

    if accel == "tpu" and nodes is not None and nodes > 1 and need < nodes * per_node:
        return Skip("partial multi-host TPU slices are unsupported by TorchTPU")

    if need % per_node != 0:
        return Skip(
            f"needs {need} devices, not evenly divisible by {per_node} devices per node"
        )

    active_nodes = need // per_node
    local_nprocs = per_node if node_rank < active_nodes else 0
    return Placement(
        active_nodes=active_nodes,
        local_nprocs=local_nprocs,
        devices_needed=per_node,
    )


def plan(
    params,
    accel: str,
    devices_per_node: int,
    nodes: int | None,
    node_rank: int = 0,
    *,
    group: str | None = None,
    probe_devices: bool = True,
) -> Placement | Skip:
    """Plan node and rank placement for ``params``, or return a ``Skip`` decision."""
    norm_accel = _normalize_accel(accel)
    max_ws = params.max_world_size()
    host_only = is_host_only(params)
    need = 0 if host_only else devices_needed(params, norm_accel)

    result = _size_placement(
        world_size=max_ws,
        need=need,
        accel=norm_accel,
        per_node=devices_per_node,
        nodes=nodes,
        node_rank=node_rank,
        multi_node_ok=bool(getattr(params, "MULTI_NODE", False)),
        host_only=host_only,
        probe_devices=probe_devices,
    )
    if isinstance(result, Skip):
        return result

    if nodes is not None and result.active_nodes != nodes:
        unit = "node" if result.active_nodes == 1 else "nodes"
        return Skip(f"needs {result.active_nodes} {unit}; job has {nodes}")

    if group is not None:
        lim = limitations.limitation_reason(group, params, norm_accel)
        if lim is not None:
            return Skip(lim, limitation=True)

    return result


def plan_world_size(
    world_size: int,
    accel: str,
    devices_per_node: int,
    node_group: NodeGroup | None,
    *,
    multi_node_ok: bool = True,
    probe_devices: bool = True,
) -> Placement:
    """Plan launch placement for an explicit ``world_size``; raises on invalid placement."""
    norm_accel = _normalize_accel(accel)
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if devices_per_node <= 0:
        raise ValueError(f"devices_per_node must be positive, got {devices_per_node}")

    if node_group is None:
        if norm_accel == "tpu":
            capacity = (
                accelerator.local_device_count() if probe_devices else devices_per_node
            )
            limit = min(devices_per_node, capacity)
            if world_size > limit:
                raise accelerator.AcceleratorSetupError(
                    f"local_nprocs={world_size} exceeds local tpu device count {limit}"
                )
            return Placement(
                active_nodes=1,
                local_nprocs=world_size,
                devices_needed=world_size,
            )
        return Placement(
            active_nodes=1,
            local_nprocs=world_size,
            devices_needed=min(world_size, devices_per_node),
        )

    result = _size_placement(
        world_size=world_size,
        need=world_size,
        accel=norm_accel,
        per_node=devices_per_node,
        nodes=node_group.num_nodes,
        node_rank=node_group.node_rank,
        multi_node_ok=multi_node_ok,
        host_only=False,
        probe_devices=probe_devices,
    )
    if isinstance(result, Skip):
        raise ValueError(result.reason)
    if result.active_nodes > node_group.num_nodes:
        raise ValueError(
            f"world_size={world_size} requires {result.active_nodes} nodes at "
            f"{devices_per_node} devices/node, but job has {node_group.num_nodes}"
        )
    if norm_accel == "tpu" and probe_devices and node_group.num_nodes == 1:
        capacity = accelerator.local_device_count()
        if result.local_nprocs > capacity:
            raise accelerator.AcceleratorSetupError(
                f"local_nprocs={result.local_nprocs} exceeds local tpu device count "
                f"{capacity}"
            )
    return result


def select(cases, group: str) -> list:
    """Filter cases by ``job_nodes()`` and wrap each as a pytest.param with skip marks.

    Cases skipped by a known limitation also carry ``pytest.mark.limitation`` so the
    run can tell them apart from capacity skips. Devices per node are resolved only
    when a case needs them.
    """
    import pytest

    listing = bool(os.environ.get(COLLECTED_CASES_FILE_ENV))
    nodes = job_nodes()
    accel = target_accelerator()
    resolved: list[int] = []

    def per_node() -> int:
        if not resolved:
            resolved.append(devices_per_node())
        return resolved[0]

    selected = []
    for case in cases:
        if nodes is None:
            lim = limitations.limitation_reason(group, case, accel)
            if lim is not None:
                marks = (pytest.mark.skip(reason=lim), pytest.mark.limitation)
                selected.append(pytest.param(case, id=case.name, marks=marks))
                continue

        dpn = 1 if is_host_only(case) else per_node()
        result = plan(
            case,
            accel,
            dpn,
            nodes,
            group=group,
            probe_devices=not listing,
        )
        if nodes is not None:
            if isinstance(result, Skip):
                if not result.limitation:
                    continue
                marks = (
                    pytest.mark.skip(reason=result.reason),
                    pytest.mark.limitation,
                )
            else:
                marks = ()
            selected.append(pytest.param(case, id=case.name, marks=marks))
            continue

        if isinstance(result, Skip):
            marks = (
                (pytest.mark.skip(reason=result.reason), pytest.mark.limitation)
                if result.limitation
                else (pytest.mark.skip(reason=result.reason),)
            )
        elif not listing and result.active_nodes > 1:
            reason = (
                f"needs {devices_needed(case, accel)} devices; host has {per_node()}"
            )
            marks = (pytest.mark.skip(reason=reason),)
        else:
            marks = ()
        selected.append(pytest.param(case, id=case.name, marks=marks))
    return selected
