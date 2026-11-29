"""Single owner of child accelerator, rank, and network environment variables."""

from __future__ import annotations

import dataclasses
import os
import socket
from collections.abc import Mapping, MutableMapping
from typing import Literal

from gcsfs.tests.perf.subsystembenchmarks._common import accelerator
from gcsfs.tests.perf.subsystembenchmarks._common.nodes import NodeGroup

CHILD_MARKER_ENV = accelerator.CHILD_MARKER_ENV
TPU_SLICE_TOPOLOGY_ENV = "GCSFS_SUBSYSTEM_TPU_SLICE_TOPOLOGY"
TPU_SLICE_ADDRESSES_ENV = "GCSFS_SUBSYSTEM_TPU_SLICE_ADDRESSES"

_VALID_KINDS = ("cpu", "cuda", "tpu")
_TORCH_AUTOLOAD_ENV = "TORCH_DEVICE_BACKEND_AUTOLOAD"
_TPU_ENV_PREFIX = "TORCH_TPU_"
_TPU_TOPOLOGY_ENV = "TORCH_TPU_TOPOLOGY"
_TPU_SLICEBUILDER_ADDRESSES_ENV = "TORCH_TPU_SLICEBUILDER_ADDRESSES"
_TPU_DEVICES_PER_HOST_ENV = "TORCH_TPU_DEVICES_PER_HOST"
_GLOO_IFNAME_ENV = "GLOO_SOCKET_IFNAME"

_RANK_AND_RENDEZVOUS_KEYS = (
    "RANK",
    "LOCAL_RANK",
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
    "GROUP_RANK",
    "NODE_RANK",
    "NNODES",
)

# Verified in Spike S1 on 2-host GKE tpu7x: removing these five GKE multi-host
# TPU vars lets single-host TorchTPU launches stay local without touching
# TPU_TOPOLOGY, TPU_HOST_BOUNDS, TPU_CHIPS_PER_HOST_BOUNDS, or
# TPU_ACCELERATOR_TYPE.
_GKE_MULTIHOST_TPU_KEYS = (
    "TPU_WORKER_HOSTNAMES",
    "TPU_WORKER_ID",
    "TPU_PROCESS_ADDRESSES",
    "TPU_PROCESS_PORT",
    "JOB_COMPLETION_INDEX",
)

_DUAL_STACK_NETWORK_ERROR = (
    "multi-node gloo on a dual-stack host needs "
    "GLOO_SOCKET_IFNAME/NCCL_SOCKET_IFNAME=<IPv4 iface> and "
    "NCCL_SOCKET_FAMILY=AF_INET (set by the GKE chart; see README)"
)


class NetworkSetupError(RuntimeError):
    """Raised when multi-node network configuration is unsafe or incomplete."""


@dataclasses.dataclass(frozen=True)
class LaunchSpec:
    """Parameters describing a child benchmark launch."""

    kind: Literal["cpu", "cuda", "tpu"]
    world_size: int
    local_nprocs: int
    active_nodes: int
    node_group: NodeGroup | None = None
    master_port: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in _VALID_KINDS:
            raise ValueError(
                f"Unsupported device kind {self.kind!r}; expected one of {_VALID_KINDS}"
            )
        if self.world_size <= 0:
            raise ValueError(f"world_size must be positive, got {self.world_size}")
        if self.local_nprocs <= 0:
            raise ValueError(f"local_nprocs must be positive, got {self.local_nprocs}")
        if self.active_nodes <= 0:
            raise ValueError(f"active_nodes must be positive, got {self.active_nodes}")
        if self.local_nprocs > self.world_size:
            raise ValueError(
                f"local_nprocs={self.local_nprocs} cannot exceed "
                f"world_size={self.world_size}"
            )
        if self.active_nodes == 1 and self.local_nprocs != self.world_size:
            raise ValueError(
                f"single-node launch requires local_nprocs ({self.local_nprocs}) == "
                f"world_size ({self.world_size})"
            )
        if self.master_port is not None and not 1 <= self.master_port <= 65535:
            raise ValueError(
                f"master_port must be in [1, 65535], got {self.master_port}"
            )


def tpu_single_host_scrub(env: MutableMapping[str, str]) -> None:
    """Remove GKE multi-host TPU env vars so single-host TorchTPU launches stay local."""
    for key in _GKE_MULTIHOST_TPU_KEYS:
        env.pop(key, None)


def _is_dual_stack_ipv6_first() -> bool:
    """Return True if the hostname resolves to both IPv6 and IPv4 with IPv6 first."""
    try:
        entries = socket.getaddrinfo(socket.gethostname(), None)
    except OSError:
        return False
    if not entries:
        return False
    families = [entry[0] for entry in entries]
    return families[0] == socket.AF_INET6 and socket.AF_INET in families


def _resolve_tpu_slice_env(
    env: Mapping[str, str],
    inherited_topology: str,
    inherited_addresses: str,
) -> tuple[str, str]:
    """Return ``(topology, addresses)`` for a multi-host TPU launch."""
    slice_topology = env.get(TPU_SLICE_TOPOLOGY_ENV, "").strip()
    slice_addresses = env.get(TPU_SLICE_ADDRESSES_ENV, "").strip()
    if slice_topology and slice_addresses:
        return slice_topology, slice_addresses
    if slice_topology or slice_addresses:
        raise accelerator.AcceleratorSetupError(
            f"Multi-node TPU launch requires both {TPU_SLICE_TOPOLOGY_ENV} "
            f"and {TPU_SLICE_ADDRESSES_ENV} when either is set"
        )
    if inherited_topology and inherited_addresses:
        return inherited_topology, inherited_addresses
    raise accelerator.AcceleratorSetupError(
        f"Multi-node TPU launch requires {TPU_SLICE_TOPOLOGY_ENV} "
        f"(or {_TPU_TOPOLOGY_ENV}) and {TPU_SLICE_ADDRESSES_ENV} "
        f"(or {_TPU_SLICEBUILDER_ADDRESSES_ENV})"
    )


def child_env(
    spec: LaunchSpec,
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build the authoritative environment dictionary for a child process."""
    env = dict(os.environ if base is None else base)

    # Capture inherited TorchTPU slice coords before scrubbing TORCH_TPU_*.
    inherited_topology = env.get(_TPU_TOPOLOGY_ENV, "").strip()
    inherited_addresses = env.get(_TPU_SLICEBUILDER_ADDRESSES_ENV, "").strip()

    for key in _RANK_AND_RENDEZVOUS_KEYS:
        env.pop(key, None)
    for key in [k for k in env if k.startswith(_TPU_ENV_PREFIX)]:
        del env[key]
    env.pop(_TORCH_AUTOLOAD_ENV, None)
    env.pop(CHILD_MARKER_ENV, None)

    if spec.active_nodes == 1:
        tpu_single_host_scrub(env)

    env[accelerator.DEVICE_ENV] = spec.kind

    if spec.kind == "cpu":
        env.pop(accelerator._PROBED_ACCELERATOR_ENV, None)
        env[_TORCH_AUTOLOAD_ENV] = "0"
    else:
        if not env.get(accelerator._PROBED_ACCELERATOR_ENV, "").strip():
            env.update(accelerator.child_probe_env(spec.kind))
        env[CHILD_MARKER_ENV] = "1"

    if spec.kind == "tpu" and spec.active_nodes > 1:
        topology, addresses = _resolve_tpu_slice_env(
            env, inherited_topology, inherited_addresses
        )
        env[_TPU_TOPOLOGY_ENV] = topology
        env[_TPU_SLICEBUILDER_ADDRESSES_ENV] = addresses
        env[_TPU_DEVICES_PER_HOST_ENV] = str(spec.local_nprocs)

    if (
        spec.active_nodes == 1
        and spec.local_nprocs > 1
        and spec.master_port is not None
    ):
        env["MASTER_ADDR"] = "localhost"
        env["MASTER_PORT"] = str(spec.master_port)

    if spec.active_nodes == 1:
        if not env.get(_GLOO_IFNAME_ENV, "").strip():
            env[_GLOO_IFNAME_ENV] = "lo"
    else:
        if not env.get(_GLOO_IFNAME_ENV, "").strip() and _is_dual_stack_ipv6_first():
            raise NetworkSetupError(_DUAL_STACK_NETWORK_ERROR)

    return env


def rank_env(spec: LaunchSpec, rank: int, local_rank: int) -> dict[str, str]:
    """Return explicit rank identity env vars for a non-torchrun worker (e.g. Ray)."""
    if not 0 <= rank < spec.world_size:
        raise ValueError(f"rank={rank} must be in [0, {spec.world_size})")
    if not 0 <= local_rank < spec.local_nprocs:
        raise ValueError(f"local_rank={local_rank} must be in [0, {spec.local_nprocs})")
    if spec.kind == "tpu" and spec.world_size == 1 and spec.active_nodes == 1:
        return {}
    return {
        "RANK": str(rank),
        "LOCAL_RANK": str(local_rank),
        "WORLD_SIZE": str(spec.world_size),
    }
