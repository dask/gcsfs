"""Subprocess and torchrun launcher helpers for subsystem benchmarks."""

from __future__ import annotations

import contextlib
import ipaddress
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence

import psutil

from gcsfs.tests.perf.subsystembenchmarks._common import (
    accelerator,
    child_env,
    nodes,
    placement,
)
from gcsfs.tests.perf.subsystembenchmarks._common.child_env import (  # noqa: F401
    TPU_SLICE_ADDRESSES_ENV,
    TPU_SLICE_TOPOLOGY_ENV,
)
from gcsfs.tests.perf.subsystembenchmarks._common.nodes import NodeGroup

# Static rendezvous timeout: how long a node waits for the others to join. It must
# cover leader-only setup before the leader's torchrun (up to 3600 s Rapid Cache
# wait plus save_source) yet stay well below the 120-minute shared TPU queue limit,
# so a wedged peer fails the case instead of the whole release. GKE backoffLimit: 0
# bounds the wait on a dead peer.
RDZV_TIMEOUT_S = 4500

_TPU_TORCHRUN_MODULE = "gcsfs.tests.perf.subsystembenchmarks._common._tpu_torchrun"
_SHUTDOWN_GRACE_S = 10

_rdzv_step = 0


def next_rdzv_port(node_group: NodeGroup) -> int:
    """Allocate the next sequential rendezvous port for multi-node launches.

    Every node keeps its own counter, so all nodes must make the same sequence of
    multi-node ``run_torchrun`` calls (nodes outside a phase still advance it).
    Distinct ports per phase keep a late follower from joining the previous
    phase's store; multi-node runs use ``pytest -x``, so a node that fails stops
    instead of drifting out of step.
    """
    global _rdzv_step
    port = node_group.rdzv_port + _rdzv_step
    if port > 65535:
        raise ValueError(
            f"Rendezvous port overflow: base {node_group.rdzv_port} + "
            f"step {_rdzv_step} = {port} exceeds 65535"
        )
    if port < 1:
        raise ValueError(f"Rendezvous port must be in [1, 65535], got {port}")
    _rdzv_step += 1
    return port


def reset_rdzv_step() -> None:
    """Reset the sequential multi-node rendezvous port offset (for tests)."""
    global _rdzv_step
    _rdzv_step = 0


def _format_rdzv_endpoint(host: str, port: int) -> str:
    """Format ``host:port``, bracketing IPv6 address literals for torchrun."""
    candidate = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    try:
        addr = ipaddress.ip_address(candidate)
    except ValueError:
        return f"{host}:{port}"
    if isinstance(addr, ipaddress.IPv6Address):
        return f"[{candidate}]:{port}"
    return f"{host}:{port}"


def _resolve_devices_per_node(devices_per_node: int | None, *, cpu_only: bool) -> int:
    if devices_per_node is not None:
        return devices_per_node
    if cpu_only:
        return (
            nodes.int_env(placement.DEVICES_PER_NODE_ENV) or accelerator.CPU_MAX_RANKS
        )
    return placement.devices_per_node()


def _launch_env(
    spec: child_env.LaunchSpec, env: Mapping[str, str] | None
) -> dict[str, str]:
    if not env:
        return child_env.child_env(spec)
    resolved = child_env.child_env(spec, base={**os.environ, **env})
    resolved.update(env)
    return resolved


def _killpg_quiet(pgid: int, sig: signal.Signals) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def _signal_session(sid: int, sig: signal.Signals) -> None:
    """Send ``sig`` to every live process in session ``sid`` (excluding self)."""
    self_pid = os.getpid()
    for proc in psutil.process_iter():
        if proc.pid == self_pid:
            continue
        try:
            if os.getsid(proc.pid) != sid:
                continue
            proc.send_signal(sig)
        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied,
            ProcessLookupError,
            PermissionError,
        ):
            continue


def _terminate_process_group(proc: subprocess.Popen[bytes], pgid: int) -> None:
    # Child processes start with start_new_session=True, so pgid == sid.
    # Sweep the whole session after killpg so grandchildren that moved into
    # their own process group (e.g. Ray workers) are also torn down.
    _killpg_quiet(pgid, signal.SIGTERM)
    _signal_session(pgid, signal.SIGTERM)
    try:
        proc.wait(timeout=_SHUTDOWN_GRACE_S)
    except subprocess.TimeoutExpired:
        pass
    finally:
        _killpg_quiet(pgid, signal.SIGKILL)
        _signal_session(pgid, signal.SIGKILL)
        proc.wait()


@contextlib.contextmanager
def _owned_process_group(
    cmd: Sequence[str], env: Mapping[str, str]
) -> Iterator[subprocess.Popen[bytes]]:
    """Spawn ``cmd`` in a new session and tear down its process group on exit.

    On the main thread, temporarily translates ``SIGTERM`` into
    ``KeyboardInterrupt`` so parent termination cleans up the child session
    instead of orphaning it; off the main thread, skips signal installation
    (forbidden by Python) while still guaranteeing process-group teardown.
    """
    is_main = threading.current_thread() is threading.main_thread()
    prev_sigterm = None
    proc: subprocess.Popen[bytes] | None = None
    pgid: int | None = None
    try:
        if is_main:

            def _handle_sigterm(signum: int, frame: object) -> None:
                raise KeyboardInterrupt

            prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

        proc = subprocess.Popen(cmd, env=dict(env), start_new_session=True)
        pgid = proc.pid
        yield proc
    finally:
        old_mask = signal.pthread_sigmask(
            signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM}
        )
        try:
            try:
                if proc is not None:
                    _terminate_process_group(
                        proc, pgid if pgid is not None else proc.pid
                    )
            finally:
                if is_main and prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, prev_sigterm)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)


def _run_managed(cmd: Sequence[str], env: Mapping[str, str]) -> None:
    with _owned_process_group(cmd, env) as proc:
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Subprocess exited with status {rc}: {' '.join(cmd)}")


def use_torchrun(node_group: NodeGroup | None, *, cpu_only: bool = False) -> bool:
    """Return True when ranks must launch through ``run_torchrun``.

    CPU single-node runs keep main's process model (``mp.spawn`` ranks and
    in-process Ray): ranks stay in the case's process group, which the
    ``run-ci.sh`` timeout watchdog kills, and keep default thread pools
    (torchrun sets ``OMP_NUM_THREADS=1``). Accelerators and multi-node jobs
    use torchrun.
    """
    if node_group is not None:
        return True
    return not cpu_only and accelerator.device_kind() != "cpu"


def run_torchrun(
    module: str,
    args: Sequence[str],
    *,
    world_size: int,
    rdzv_id: str,
    node_group: NodeGroup | None = None,
    devices_per_node: int | None = None,
    env: Mapping[str, str] | None = None,
    cpu_only: bool = False,
) -> bool:
    """Launch ``module`` via torchrun; return False if this node has no ranks.

    Only for runs where ``use_torchrun`` is True; CPU single-node callers keep
    main's helpers.

    ``cpu_only`` runs the ranks on CPU regardless of the detected accelerator,
    for ranks that never touch a device. Multi-node launches allocate rendezvous
    ports with ``next_rdzv_port`` (see its lockstep contract).
    """
    kind = "cpu" if cpu_only else accelerator.device_kind()
    per_node = _resolve_devices_per_node(devices_per_node, cpu_only=cpu_only)
    plan = placement.plan_world_size(world_size, kind, per_node, node_group)
    if kind == "tpu":
        accelerator.check_tpu_local_world_size(plan.local_nprocs or per_node)

    if plan.active_nodes == 1:
        if plan.local_nprocs == 0:
            return False
        spec = child_env.LaunchSpec(
            kind=kind,
            world_size=world_size,
            local_nprocs=plan.local_nprocs,
            active_nodes=1,
            node_group=node_group,
        )
        launch_env = _launch_env(spec, env)
        torchrun_args = ["--standalone", f"--nproc_per_node={plan.local_nprocs}"]
    else:
        assert node_group is not None
        # Validate child env before stepping the rendezvous port on both active
        # and inactive nodes so validation errors never drift ports out of step.
        spec = child_env.LaunchSpec(
            kind=kind,
            world_size=world_size,
            local_nprocs=plan.local_nprocs or plan.devices_needed,
            active_nodes=plan.active_nodes,
            node_group=node_group,
        )
        launch_env = _launch_env(spec, env)
        port = next_rdzv_port(node_group)
        if plan.local_nprocs == 0:
            return False
        endpoint = _format_rdzv_endpoint(node_group.leader_addr, port)
        # Static rendezvous: torchrun honours --node_rank (c10d ignores it and
        # orders agents by hostname), so global rank 0 -- which writes results and
        # leads the TPU slice -- always runs on node 0, which also hosts the store.
        torchrun_args = [
            f"--nnodes={plan.active_nodes}",
            f"--nproc_per_node={plan.local_nprocs}",
            f"--node_rank={node_group.node_rank}",
            "--rdzv_backend=static",
            f"--rdzv_endpoint={endpoint}",
            f"--rdzv_id={rdzv_id}",
            f"--rdzv_conf=timeout={RDZV_TIMEOUT_S}",
        ]
    torchrun_args += ["-m", module, *args]

    if kind == "tpu" and plan.active_nodes == 1 and plan.local_nprocs > 1:
        cmd = [
            sys.executable,
            "-m",
            _TPU_TORCHRUN_MODULE,
            "--nnodes",
            "1",
            "--nproc-per-node",
            str(plan.local_nprocs),
            "--",
            *torchrun_args,
        ]
    else:
        cmd = [sys.executable, "-m", "torch.distributed.run", *torchrun_args]

    _run_managed(cmd, launch_env)
    return True


def run_subprocess(
    module: str,
    args: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cpu_only: bool = False,
) -> None:
    """Launch ``module`` in an isolated single-host Python subprocess.

    ``cpu_only`` pins the child to CPU (disabling Torch device backend autoload)
    without probing host accelerators.
    """
    kind = "cpu" if cpu_only else accelerator.device_kind()
    spec = child_env.LaunchSpec(
        kind=kind,
        world_size=1,
        local_nprocs=1,
        active_nodes=1,
    )
    _run_managed([sys.executable, "-m", module, *args], _launch_env(spec, env))


def run_json_worker(
    launch: Callable[[str, list[str]], bool | None],
    module: str,
    args: Sequence[str],
    spec: Mapping[str, object],
    *,
    expect_result: bool = False,
) -> dict | None:
    """Run a worker ``module`` that takes its inputs and outputs as JSON files.

    ``spec`` is written to a private temporary ``--spec-file``; ``launch(module,
    argv)`` (e.g. ``run_subprocess`` or a ``functools.partial`` of ``run_torchrun``)
    runs the worker with ``argv = [*args, "--spec-file", ...]`` plus
    ``--result-file`` when ``expect_result``. Returns the parsed result file, or None
    when no result is expected or ``launch`` returned False (no ranks on this node).
    """
    with tempfile.TemporaryDirectory(prefix="ssb-worker-") as tmp_dir:
        spec_file = os.path.join(tmp_dir, "spec.json")
        result_file = os.path.join(tmp_dir, "result.json")
        with open(spec_file, "w", encoding="utf-8") as f:
            json.dump(spec, f)
        argv = [*args, "--spec-file", spec_file]
        if expect_result:
            argv += ["--result-file", result_file]
        if launch(module, argv) is False or not expect_result:
            return None
        with open(result_file, encoding="utf-8") as f:
            return json.load(f)
