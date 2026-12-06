"""Execution device selection and worker device helpers for subsystem benchmarks.

The device is explicit: ``run.py --device`` (default ``cpu``) exports
``GCSFS_SUBSYSTEM_DEVICE``. Accelerator launchers (the GKE chart) also set
``GCSFS_SUBSYSTEM_DEVICES_PER_NODE`` and ``GCSFS_SUBSYSTEM_ACCELERATOR_MODEL``.
Nothing here initializes CUDA or claims libtpu in the benchmark parent.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING

from gcsfs.tests.perf.subsystembenchmarks._common.nodes import int_env

if TYPE_CHECKING:
    import torch

DEVICE_ENV = "GCSFS_SUBSYSTEM_DEVICE"
DEVICES = ("cpu", "cuda", "tpu")
DEVICES_PER_NODE_ENV = "GCSFS_SUBSYSTEM_DEVICES_PER_NODE"
ACCELERATOR_MODEL_ENV = "GCSFS_SUBSYSTEM_ACCELERATOR_MODEL"
CHILD_MARKER_ENV = "_GCSFS_SUBSYSTEM_CHILD"
_TORCH_AUTOLOAD_ENV = "TORCH_DEVICE_BACKEND_AUTOLOAD"
CPU_MAX_RANKS = 16
# Per-host TorchTPU process counts (one TensorCore each) that torch_tpu can build
# a slice for; other counts fail with "No TPU topology found".
TPU_LOCAL_WORLD_SIZES = (1, 2, 4, 8)


class AcceleratorSetupError(RuntimeError):
    """Raised when explicit accelerator selection cannot be satisfied."""


def device_kind() -> str:
    """Return the execution device kind from ``GCSFS_SUBSYSTEM_DEVICE`` (default cpu)."""
    kind = os.environ.get(DEVICE_ENV, "").strip() or "cpu"
    if kind not in DEVICES:
        raise ValueError(f"Unsupported device {kind!r}; expected one of {DEVICES}")
    return kind


def accelerator_type() -> str:
    """Return reporting accelerator label ('cpu', 'gpu', or 'tpu')."""
    kind = device_kind()
    return "gpu" if kind == "cuda" else kind


def local_device_count() -> int:
    """Return rank capacity per node.

    ``GCSFS_SUBSYSTEM_DEVICES_PER_NODE`` wins; otherwise CPU uses
    ``CPU_MAX_RANKS`` and CUDA uses ``torch.cuda.device_count()`` (NVML-based,
    no CUDA context). TPU requires the explicit setting.
    """
    configured = int_env(DEVICES_PER_NODE_ENV)
    if configured is not None:
        return configured
    kind = device_kind()
    if kind == "cpu":
        return CPU_MAX_RANKS
    if kind == "cuda":
        import torch

        count = torch.cuda.device_count()
        if count <= 0:
            raise AcceleratorSetupError("cuda accelerator reported 0 devices")
        return count
    raise AcceleratorSetupError(
        f"--device=tpu needs --devices-per-node (or {DEVICES_PER_NODE_ENV})"
    )


def model_name() -> str:
    """Return the accelerator model label: 'none' on CPU, else the configured model."""
    kind = device_kind()
    if kind == "cpu":
        return "none"
    return os.environ.get(ACCELERATOR_MODEL_ENV, "").strip() or kind


def backend_name(world_size: int | None = None) -> str:
    """Return the distributed backend label ('gloo', 'nccl', or 'tpu_dist')."""
    kind = device_kind()
    if kind == "cuda":
        return "nccl"
    if kind == "tpu" and world_size != 1:
        return "tpu_dist"
    return "gloo"


def process_group_backend(world_size: int | None = None) -> str:
    """Return the ``init_process_group`` backend string for the active device.

    Accelerator backends keep gloo for CPU-tensor and object collectives.
    """
    name = backend_name(world_size)
    return {"nccl": "cpu:gloo,cuda:nccl", "tpu_dist": "cpu:gloo,tpu:tpu_dist"}.get(
        name, name
    )


def check_tpu_local_world_size(nproc_per_node: int) -> None:
    """Reject per-host TPU rank counts that TorchTPU cannot build a slice for."""
    if nproc_per_node not in TPU_LOCAL_WORLD_SIZES:
        raise AcceleratorSetupError(
            f"TPU runs need {', '.join(map(str, TPU_LOCAL_WORLD_SIZES))} ranks per "
            f"host (one TensorCore each), got {nproc_per_node}"
        )


def bind_rank(local_rank: int) -> "torch.device":
    """Bind the current worker rank to its device and warm up runtime state.

    Refuses non-CPU binding outside a launched child process so the benchmark
    parent never initializes CUDA or claims libtpu. Never mutates ``os.environ``.

    CUDA ranks map to ``local_rank % device_count``; placement keeps a host's
    world size within its GPU count, so each rank owns one GPU. TorchTPU reads
    rank/world-size env set by ``torchrun`` or ``child_env.rank_env`` and owns
    one TensorCore per process.
    """
    kind = device_kind()
    if kind != "cpu" and os.environ.get(CHILD_MARKER_ENV) != "1":
        raise AcceleratorSetupError(
            "bind_rank called in the benchmark parent; route this phase through launcher"
        )

    import torch

    if kind == "cpu":
        return torch.device("cpu")
    if kind == "cuda":
        count = torch.cuda.device_count()
        if count <= 0:
            raise AcceleratorSetupError("cuda accelerator reported 0 devices")
        idx = local_rank % count
        torch.cuda.set_device(idx)
        dev = torch.device("cuda", idx)
        torch.zeros(1, device=dev)
        return dev

    dev = torch.device("tpu")
    torch.zeros(1, device=dev)
    return dev


def synchronize(device: "torch.device | None") -> None:
    """Wait for queued work on ``device``; no-op on CPU or None."""
    if device is None or device.type == "cpu":
        return
    import torch

    torch.accelerator.synchronize(device)


@contextlib.contextmanager
def loader_worker_env() -> Iterator[None]:
    """Temporarily disable Torch device backend autoload for DataLoader workers on TPU."""
    if device_kind() != "tpu":
        yield
        return
    prev = os.environ.get(_TORCH_AUTOLOAD_ENV)
    os.environ[_TORCH_AUTOLOAD_ENV] = "0"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(_TORCH_AUTOLOAD_ENV, None)
        else:
            os.environ[_TORCH_AUTOLOAD_ENV] = prev


def ray_resources(world_size: int) -> dict:
    """Return Ray resource kwargs for one of ``world_size`` tasks/actors on this host.

    Each accelerator task owns one device. Ray registers one ``TPU`` per TPU
    device node it finds (``/dev/accel*`` or ``/dev/vfio/*``), which is one per
    TensorCore on tpu7x; ``check_ray_capacity`` catches hosts where it is not.
    """
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")
    kind = device_kind()
    if kind == "cpu":
        return {}
    count = local_device_count()
    if world_size > count:
        raise ValueError(f"world_size {world_size} exceeds {count} {kind} devices")
    if kind == "tpu":
        return {"resources": {"TPU": 1}}
    return {"num_gpus": 1}


def check_ray_capacity(cluster_resources: Mapping[str, float], world_size: int) -> None:
    """Fail fast when Ray registered fewer devices than ``world_size`` actors need.

    ``cluster_resources`` is ``ray.cluster_resources()`` of the private local
    cluster. Without this check, an actor whose ``ray_resources`` request Ray
    cannot place stays pending, and the caller's first ``ray.get`` waits out
    its full timeout. Ray's device count can fall short of
    ``local_device_count()`` when one TPU device node backs several
    TensorCores, or when Ray's GPU/TPU detection fails.
    """
    kind = device_kind()
    if kind == "cpu":
        return
    name = "TPU" if kind == "tpu" else "GPU"
    registered = cluster_resources.get(name, 0)
    if registered < world_size:
        raise AcceleratorSetupError(
            f"Ray registered {registered:g} {name} resources on this host, but "
            f"{world_size} ranks each need one; check Ray's device detection "
            f"against --devices-per-node ({local_device_count()})"
        )
