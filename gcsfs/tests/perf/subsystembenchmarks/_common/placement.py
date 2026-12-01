"""Per-case placement, node-count sizing, and skip selection."""

from __future__ import annotations

import dataclasses
import math
import os

from gcsfs.tests.perf.subsystembenchmarks._common import accelerator
from gcsfs.tests.perf.subsystembenchmarks._common.nodes import (
    NODES_ENV,
    NodeGroup,
    int_env,
)

DEVICES_PER_NODE_ENV = accelerator.DEVICES_PER_NODE_ENV
COLLECTED_CASES_FILE_ENV = "GCSFS_SUBSYSTEM_COLLECTED_CASES_FILE"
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
    """Return devices per node (``GCSFS_SUBSYSTEM_DEVICES_PER_NODE`` or the device default)."""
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


def _tpu_ranks_skip(ranks_per_host: int) -> Skip:
    """Skip TPU rank counts TorchTPU cannot build a slice for (one TensorCore each)."""
    allowed = ", ".join(map(str, accelerator.TPU_LOCAL_WORLD_SIZES))
    return Skip(f"TPU runs need {allowed} ranks per host, case needs {ranks_per_host}")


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

    if need <= per_node:
        if accel == "tpu" and need not in accelerator.TPU_LOCAL_WORLD_SIZES:
            return _tpu_ranks_skip(need)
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

    if accel == "tpu" and per_node not in accelerator.TPU_LOCAL_WORLD_SIZES:
        return _tpu_ranks_skip(per_node)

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
) -> Placement | Skip:
    """Plan node and rank placement for ``params``, or return a ``Skip`` decision."""
    norm_accel = _normalize_accel(accel)
    unsupported = {
        "gpu" if d == "cuda" else d for d in getattr(params, "UNSUPPORTED_DEVICES", ())
    }
    if norm_accel in unsupported:
        return Skip(
            f"{type(params).__name__} does not support {norm_accel} "
            "(see limitations.md)"
        )
    max_ws = params.max_world_size()
    host_only = is_host_only(params)
    need = 0 if host_only else max_ws
    multi_node_ok = bool(getattr(params, "MULTI_NODE", False))

    result = _size_placement(
        world_size=max_ws,
        need=need,
        accel=norm_accel,
        per_node=devices_per_node,
        nodes=nodes,
        node_rank=node_rank,
        multi_node_ok=multi_node_ok,
        host_only=host_only,
    )
    if isinstance(result, Skip):
        return result

    # Smaller phases (e.g. a reshard's source checkpoint) launch on the same job, so
    # each must be placeable there too (TorchTPU cannot use a partial slice).
    phase_sizes = getattr(params, "phase_world_sizes", None)
    for ws in phase_sizes() if callable(phase_sizes) and not host_only else ():
        if ws == max_ws:
            continue
        phase = _size_placement(
            world_size=ws,
            need=ws,
            accel=norm_accel,
            per_node=devices_per_node,
            nodes=nodes if nodes is not None else result.active_nodes,
            node_rank=0,
            multi_node_ok=multi_node_ok,
            host_only=False,
        )
        if isinstance(phase, Skip):
            return Skip(f"{ws}-rank phase: {phase.reason}")

    if nodes is not None and result.active_nodes != nodes:
        unit = "node" if result.active_nodes == 1 else "nodes"
        return Skip(f"needs {result.active_nodes} {unit}; job has {nodes}")
    return result


def plan_world_size(
    world_size: int,
    accel: str,
    devices_per_node: int,
    node_group: NodeGroup | None,
    *,
    multi_node_ok: bool = True,
) -> Placement:
    """Plan launch placement for an explicit ``world_size``; raises on invalid placement."""
    norm_accel = _normalize_accel(accel)
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if devices_per_node <= 0:
        raise ValueError(f"devices_per_node must be positive, got {devices_per_node}")

    if node_group is None:
        if norm_accel == "tpu" and world_size > devices_per_node:
            raise accelerator.AcceleratorSetupError(
                f"local_nprocs={world_size} exceeds local tpu device count "
                f"{devices_per_node}"
            )
        return Placement(
            active_nodes=1,
            local_nprocs=world_size,
            devices_needed=min(world_size, devices_per_node),
        )

    if norm_accel == "tpu":
        # Launch-time callers get the TorchTPU error type, not a placement skip.
        accelerator.check_tpu_local_world_size(min(world_size, devices_per_node))
    result = _size_placement(
        world_size=world_size,
        need=world_size,
        accel=norm_accel,
        per_node=devices_per_node,
        nodes=node_group.num_nodes,
        node_rank=node_group.node_rank,
        multi_node_ok=multi_node_ok,
        host_only=False,
    )
    if isinstance(result, Skip):
        raise ValueError(result.reason)
    if result.active_nodes > node_group.num_nodes:
        raise ValueError(
            f"world_size={world_size} requires {result.active_nodes} nodes at "
            f"{devices_per_node} devices/node, but job has {node_group.num_nodes}"
        )
    return result


def _cpu_skip_reason(params) -> str | None:
    """Return main's CPU width skip, or None.

    Only DCP cases (``MULTI_NODE``) skip above ``CPU_MAX_RANKS``; Lightning clamps
    its own ranks and Ray/dataloading ranks are not capped on CPU.
    """
    n = params.max_world_size()
    if getattr(params, "MULTI_NODE", False) and n > accelerator.CPU_MAX_RANKS:
        return f"needs {n} ranks, run has 1x{accelerator.CPU_MAX_RANKS}"
    return None


def case_decision(
    case, accel: str, nodes: int | None, per_node, *, listing: bool = False
) -> tuple[bool, str | None]:
    """Return ``(include, skip_reason)`` for ``case`` as ``select`` decides it.

    ``include`` is False when a multi-node job filters the case out; otherwise
    ``skip_reason`` is the reason the collected case is skipped, or None when it
    runs. ``per_node`` is a zero-argument callable, resolved only when needed.
    A CPU run without ``--nodes`` keeps main's per-group skips.
    """
    if accel == "cpu" and nodes is None and not listing:
        return True, _cpu_skip_reason(case)
    dpn = 1 if is_host_only(case) else per_node()
    result = plan(case, accel, dpn, nodes)
    if nodes is not None:
        return not isinstance(result, Skip), None
    if isinstance(result, Skip):
        return True, result.reason
    if not listing and result.active_nodes > 1:
        return True, f"needs {case.max_world_size()} devices; host has {per_node()}"
    return True, None


def select(cases) -> list:
    """Filter cases by ``job_nodes()`` and wrap each as a pytest.param with skip marks.

    A CPU run without ``--nodes`` keeps main's per-group skips. Devices per node
    are resolved only when a case needs them.
    """
    import pytest

    listing = bool(os.environ.get(COLLECTED_CASES_FILE_ENV))
    nodes = job_nodes()
    accel = accelerator.accelerator_type()
    resolved: list[int] = []

    def per_node() -> int:
        if not resolved:
            resolved.append(devices_per_node())
        return resolved[0]

    selected = []
    for case in cases:
        include, reason = case_decision(case, accel, nodes, per_node, listing=listing)
        if not include:
            continue
        marks = (pytest.mark.skip(reason=reason),) if reason else ()
        selected.append(pytest.param(case, id=case.name, marks=marks))
    return selected
