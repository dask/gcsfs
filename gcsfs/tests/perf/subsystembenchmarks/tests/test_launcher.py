import json
import multiprocessing
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time
import types
from collections.abc import Sequence

import psutil
import pytest

from gcsfs.tests.perf.subsystembenchmarks._common import (
    _tpu_torchrun,
    accelerator,
    child_env,
    launcher,
    nodes,
    placement,
)
from gcsfs.tests.perf.subsystembenchmarks.tests._device import fake_device


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    launcher.reset_rdzv_step()
    monkeypatch.setattr(child_env, "_is_dual_stack_ipv6_first", lambda: False)
    for key in (
        accelerator.DEVICE_ENV,
        accelerator.ACCELERATOR_MODEL_ENV,
        "TORCH_DEVICE_BACKEND_AUTOLOAD",
        "TORCH_TPU_TOPOLOGY",
        "TORCH_TPU_SLICEBUILDER_ADDRESSES",
        "TORCH_TPU_DEVICES_PER_HOST",
        "GLOO_SOCKET_IFNAME",
        launcher.TPU_SLICE_TOPOLOGY_ENV,
        launcher.TPU_SLICE_ADDRESSES_ENV,
        placement.DEVICES_PER_NODE_ENV,
        nodes.NODES_ENV,
        nodes.NODE_RANK_ENV,
        nodes.LEADER_ADDR_ENV,
        nodes.RDZV_PORT_ENV,
    ):
        monkeypatch.delenv(key, raising=False)
    yield
    launcher.reset_rdzv_step()


@pytest.fixture
def on_cpu(monkeypatch):
    fake_device(monkeypatch, "cpu", 0)


@pytest.fixture
def on_cuda_8(monkeypatch):
    fake_device(monkeypatch, "cuda", 8)


@pytest.fixture
def on_tpu_4(monkeypatch):
    fake_device(monkeypatch, "tpu", 4)


@pytest.fixture
def capture_popen(monkeypatch):
    calls: list[dict] = []

    class FakePopen:
        def __init__(self, cmd, *, env=None, start_new_session=False):
            self.pid = 42424
            self.cmd = list(cmd)
            self.env = dict(env) if env is not None else {}
            self.start_new_session = start_new_session
            calls.append(
                {
                    "cmd": self.cmd,
                    "env": self.env,
                    "start_new_session": start_new_session,
                }
            )

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setattr(os, "killpg", lambda pid, sig: None)
    monkeypatch.setattr(launcher, "_signal_session", lambda sid, sig: None)
    return calls


def test_run_torchrun_single_node_standalone_command(on_cpu, capture_popen):
    ran = launcher.run_torchrun(
        "pkg.worker",
        ["--foo", "bar"],
        world_size=4,
        rdzv_id="case-1",
    )
    assert ran is True
    assert len(capture_popen) == 1
    call = capture_popen[0]
    assert call["start_new_session"] is True
    assert call["cmd"] == [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=4",
        "-m",
        "pkg.worker",
        "--foo",
        "bar",
    ]
    assert call["env"][accelerator.DEVICE_ENV] == "cpu"


def test_run_torchrun_multinode_static_rdzv_increments_port_and_sets_timeout(
    on_cuda_8, capture_popen
):
    group = nodes.NodeGroup(
        node_rank=0, num_nodes=2, leader_addr="leader", rdzv_port=29400
    )

    assert (
        launcher.run_torchrun(
            "pkg.worker",
            ["--step", "1"],
            world_size=16,
            rdzv_id="case-1",
            node_group=group,
            devices_per_node=8,
        )
        is True
    )
    assert (
        launcher.run_torchrun(
            "pkg.worker",
            ["--step", "2"],
            world_size=16,
            rdzv_id="case-2",
            node_group=group,
            devices_per_node=8,
        )
        is True
    )

    assert len(capture_popen) == 2
    cmd0, cmd1 = capture_popen[0]["cmd"], capture_popen[1]["cmd"]
    assert cmd0 == [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=2",
        "--nproc_per_node=8",
        "--node_rank=0",
        "--rdzv_backend=static",
        "--rdzv_endpoint=leader:29400",
        "--rdzv_id=case-1",
        "--rdzv_conf=timeout=4500",
        "-m",
        "pkg.worker",
        "--step",
        "1",
    ]
    assert "--rdzv_endpoint=leader:29401" in cmd1
    assert "--rdzv_id=case-2" in cmd1


def test_asymmetric_single_node_phase_does_not_advance_multinode_rdzv_port(
    on_cuda_8, capture_popen
):
    # Simulate Pod 0
    pod0 = nodes.NodeGroup(
        node_rank=0, num_nodes=2, leader_addr="leader", rdzv_port=29400
    )
    launcher.reset_rdzv_step()
    assert (
        launcher.run_torchrun(
            "pkg.worker",
            ["--phase", "single"],
            world_size=8,
            rdzv_id="single",
            node_group=pod0,
            devices_per_node=8,
        )
        is True
    )
    assert "--standalone" in capture_popen[-1]["cmd"]

    assert (
        launcher.run_torchrun(
            "pkg.worker",
            ["--phase", "multi"],
            world_size=16,
            rdzv_id="multi",
            node_group=pod0,
            devices_per_node=8,
        )
        is True
    )
    pod0_multi_cmd = capture_popen[-1]["cmd"]

    # Simulate Pod 1
    pod1 = nodes.NodeGroup(
        node_rank=1, num_nodes=2, leader_addr="leader", rdzv_port=29400
    )
    launcher.reset_rdzv_step()
    before_pod1 = len(capture_popen)
    assert (
        launcher.run_torchrun(
            "pkg.worker",
            ["--phase", "single"],
            world_size=8,
            rdzv_id="single",
            node_group=pod1,
            devices_per_node=8,
        )
        is False
    )
    assert len(capture_popen) == before_pod1

    assert (
        launcher.run_torchrun(
            "pkg.worker",
            ["--phase", "multi"],
            world_size=16,
            rdzv_id="multi",
            node_group=pod1,
            devices_per_node=8,
        )
        is True
    )
    pod1_multi_cmd = capture_popen[-1]["cmd"]

    assert "--rdzv_endpoint=leader:29400" in pod0_multi_cmd
    assert "--rdzv_endpoint=leader:29400" in pod1_multi_cmd


def test_partial_subset_multinode_phase_keeps_rdzv_port_in_lockstep(
    on_cuda_8, capture_popen
):
    endpoints_for_4node: dict[int, str] = {}
    for rank in range(4):
        group = nodes.NodeGroup(
            node_rank=rank, num_nodes=4, leader_addr="leader", rdzv_port=29400
        )
        launcher.reset_rdzv_step()

        # Phase 1: 2-node subset (world_size=16 on 4x8 cluster)
        ran_subset = launcher.run_torchrun(
            "pkg.worker",
            ["--phase", "subset"],
            world_size=16,
            rdzv_id="subset-16",
            node_group=group,
            devices_per_node=8,
        )
        assert ran_subset is (rank < 2)
        if ran_subset:
            assert "--rdzv_endpoint=leader:29400" in capture_popen[-1]["cmd"]

        # Phase 2: full 4-node launch (world_size=32)
        ran_full = launcher.run_torchrun(
            "pkg.worker",
            ["--phase", "full"],
            world_size=32,
            rdzv_id="full-32",
            node_group=group,
            devices_per_node=8,
        )
        assert ran_full is True
        endpoint_arg = next(
            arg
            for arg in capture_popen[-1]["cmd"]
            if arg.startswith("--rdzv_endpoint=")
        )
        endpoints_for_4node[rank] = endpoint_arg

    assert endpoints_for_4node == {
        0: "--rdzv_endpoint=leader:29401",
        1: "--rdzv_endpoint=leader:29401",
        2: "--rdzv_endpoint=leader:29401",
        3: "--rdzv_endpoint=leader:29401",
    }


def test_run_torchrun_1node_tpu_uses_tpu_torchrun_wrapper_when_world_size_gt_1(
    on_tpu_4, capture_popen, monkeypatch
):
    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "stale-topo")
    monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", "stale-addr")
    monkeypatch.setenv("TORCH_TPU_DEVICES_PER_HOST", "8")

    launcher.run_torchrun("pkg.worker", ["--a"], world_size=4, rdzv_id="tpu-4")
    call_4 = capture_popen[-1]
    assert call_4["cmd"][:8] == [
        sys.executable,
        "-m",
        "gcsfs.tests.perf.subsystembenchmarks._common._tpu_torchrun",
        "--nnodes",
        "1",
        "--nproc-per-node",
        "4",
        "--",
    ]
    assert "--standalone" in call_4["cmd"][8:]
    assert not [k for k in call_4["env"] if k.startswith("TORCH_TPU_")]

    launcher.run_torchrun("pkg.worker", ["--b"], world_size=1, rdzv_id="tpu-1")
    call_1 = capture_popen[-1]
    assert call_1["cmd"][:3] == [sys.executable, "-m", "torch.distributed.run"]
    assert not [k for k in call_1["env"] if k.startswith("TORCH_TPU_")]


def test_run_torchrun_cpu_override_on_tpu_host_skips_tpu_setup(
    on_tpu_4, capture_popen, monkeypatch
):
    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "stale-topo")

    launcher.run_torchrun(
        "pkg.worker", ["--c"], world_size=8, rdzv_id="cpu-ranks", cpu_only=True
    )
    call = capture_popen[-1]
    assert call["cmd"][:3] == [sys.executable, "-m", "torch.distributed.run"]
    assert "--nproc_per_node=8" in call["cmd"]
    assert call["env"][accelerator.DEVICE_ENV] == "cpu"
    assert call["env"]["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert not [k for k in call["env"] if k.startswith("TORCH_TPU_")]


def test_run_torchrun_lets_cuda_ranks_share_gpus(capture_popen, monkeypatch):
    fake_device(monkeypatch, "cuda", 1)

    assert launcher.run_torchrun("pkg.worker", [], world_size=8, rdzv_id="share")
    assert "--nproc_per_node=8" in capture_popen[-1]["cmd"]


def test_run_torchrun_multinode_tpu_forwards_slice_env_and_fails_if_missing(
    on_tpu_4, capture_popen, monkeypatch
):
    group = nodes.NodeGroup(
        node_rank=0, num_nodes=2, leader_addr="leader", rdzv_port=29400
    )

    with pytest.raises(accelerator.AcceleratorSetupError):
        launcher.run_torchrun(
            "pkg.worker",
            [],
            world_size=8,
            rdzv_id="tpu-multi-missing",
            node_group=group,
            devices_per_node=4,
        )

    monkeypatch.setenv(launcher.TPU_SLICE_TOPOLOGY_ENV, "2x4")
    monkeypatch.setenv(launcher.TPU_SLICE_ADDRESSES_ENV, "10.0.0.1:8476,10.0.0.2:8476")
    launcher.reset_rdzv_step()
    launcher.run_torchrun(
        "pkg.worker",
        [],
        world_size=8,
        rdzv_id="tpu-multi-ok",
        node_group=group,
        devices_per_node=4,
    )
    call = capture_popen[-1]
    assert call["cmd"][:3] == [sys.executable, "-m", "torch.distributed.run"]
    assert call["env"]["TORCH_TPU_TOPOLOGY"] == "2x4"
    assert call["env"]["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == (
        "10.0.0.1:8476,10.0.0.2:8476"
    )


def test_launcher_strips_inherited_torch_device_backend_autoload(
    on_tpu_4, capture_popen, monkeypatch
):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

    launcher.run_torchrun("pkg.worker", [], world_size=2, rdzv_id="strip-1")
    assert "TORCH_DEVICE_BACKEND_AUTOLOAD" not in capture_popen[-1]["env"]

    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "stale-topo")
    launcher.run_subprocess("pkg.setup", ["--flag"])
    assert "TORCH_DEVICE_BACKEND_AUTOLOAD" not in capture_popen[-1]["env"]
    assert "TORCH_TPU_TOPOLOGY" not in capture_popen[-1]["env"]
    assert capture_popen[-1]["cmd"] == [sys.executable, "-m", "pkg.setup", "--flag"]
    assert capture_popen[-1]["env"][accelerator.DEVICE_ENV] == "tpu"


def test_launcher_terminates_process_group_on_keyboard_interrupt(on_cpu, monkeypatch):
    signals_sent: list[tuple[int, int]] = []
    wait_calls: list[float | None] = []

    class HangingPopen:
        def __init__(self, cmd, *, env=None, start_new_session=False):
            assert start_new_session is True
            self.pid = 55555

        def wait(self, timeout=None):
            wait_calls.append(timeout)
            if len(wait_calls) == 1:
                raise KeyboardInterrupt
            if len(wait_calls) == 2:
                raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout)
            return -9

    monkeypatch.setattr(subprocess, "Popen", HangingPopen)
    monkeypatch.setattr(os, "killpg", lambda pid, sig: signals_sent.append((pid, sig)))
    monkeypatch.setattr(launcher, "_signal_session", lambda sid, sig: None)

    with pytest.raises(KeyboardInterrupt):
        launcher.run_subprocess("pkg.worker", [])

    assert signals_sent == [(55555, signal.SIGTERM), (55555, signal.SIGKILL)]
    assert wait_calls == [None, 10, None]


def test_tpu_torchrun_sets_launch_env_and_execs(monkeypatch):
    recorded: dict = {}

    def fake_set_tpu_launch_env(*, nnodes, nproc_per_node):
        recorded["nnodes"] = nnodes
        recorded["nproc_per_node"] = nproc_per_node

    fake_dist = types.SimpleNamespace(set_tpu_launch_env=fake_set_tpu_launch_env)
    fake_tpu = types.SimpleNamespace(distributed=fake_dist)
    fake_torch = types.SimpleNamespace(tpu=fake_tpu)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.tpu", fake_tpu)
    monkeypatch.setitem(sys.modules, "torch.tpu.distributed", fake_dist)

    def fake_execv(executable, argv):
        recorded["execv"] = (executable, list(argv))

    monkeypatch.setattr(os, "execv", fake_execv)

    _tpu_torchrun.main(
        ["--nproc-per-node", "4", "--", "--standalone", "--nproc_per_node=4", "-m", "m"]
    )

    assert recorded["nnodes"] == 1
    assert recorded["nproc_per_node"] == 4
    assert recorded["execv"] == (
        sys.executable,
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=4",
            "-m",
            "m",
        ],
    )


@pytest.mark.parametrize("kind", ["cuda", "tpu"])
def test_worker_child_inherits_explicit_device_env(monkeypatch, capture_popen, kind):
    monkeypatch.setenv(accelerator.DEVICE_ENV, kind)
    monkeypatch.setenv(accelerator.DEVICES_PER_NODE_ENV, "8")
    monkeypatch.setenv(accelerator.ACCELERATOR_MODEL_ENV, "model-x")

    launcher.run_subprocess("pkg.worker", [])
    env = capture_popen[-1]["env"]

    assert env[accelerator.DEVICE_ENV] == kind
    assert env[accelerator.DEVICES_PER_NODE_ENV] == "8"
    assert env[accelerator.ACCELERATOR_MODEL_ENV] == "model-x"
    assert env[accelerator.CHILD_MARKER_ENV] == "1"


def test_run_managed_raises_runtime_error_with_exit_code(monkeypatch):
    signals_sent: list[tuple[int, int]] = []

    class FailingPopen:
        def __init__(self, cmd, *, env=None, start_new_session=False):
            self.pid = 77777

        def wait(self, timeout=None):
            return 2

    monkeypatch.setattr(subprocess, "Popen", FailingPopen)
    monkeypatch.setattr(os, "killpg", lambda pid, sig: signals_sent.append((pid, sig)))
    monkeypatch.setattr(launcher, "_signal_session", lambda sid, sig: None)

    with pytest.raises(RuntimeError, match="status 2"):
        launcher._run_managed([sys.executable, "-m", "pkg.worker"], {})

    assert signals_sent == [(77777, signal.SIGTERM), (77777, signal.SIGKILL)]


@pytest.mark.parametrize("world_size", [3, 6])
def test_run_torchrun_rejects_tpu_rank_counts_without_a_slice(
    capture_popen, monkeypatch, world_size
):
    fake_device(monkeypatch, "tpu", 8)
    with pytest.raises(accelerator.AcceleratorSetupError, match="ranks per host"):
        launcher.run_torchrun("pkg.worker", [], world_size=world_size, rdzv_id="bad")
    assert capture_popen == []


def test_run_torchrun_rejects_tpu_hosts_with_odd_devices_per_node(
    capture_popen, monkeypatch
):
    fake_device(monkeypatch, "tpu", 6)
    group = nodes.NodeGroup(
        node_rank=1, num_nodes=2, leader_addr="leader", rdzv_port=29400
    )
    with pytest.raises(accelerator.AcceleratorSetupError, match="got 6"):
        launcher.run_torchrun(
            "pkg.worker", [], world_size=12, rdzv_id="bad", node_group=group
        )
    assert capture_popen == []


def test_run_torchrun_raises_when_local_nprocs_exceeds_device_count(
    on_tpu_4, capture_popen
):
    with pytest.raises(accelerator.AcceleratorSetupError, match="local_nprocs=8"):
        launcher.run_torchrun("pkg.worker", [], world_size=8, rdzv_id="too-many")
    assert capture_popen == []


def test_use_torchrun_only_off_cpu_or_multi_node(monkeypatch):
    group = nodes.NodeGroup(
        node_rank=0, num_nodes=2, leader_addr="leader", rdzv_port=29400
    )
    # CPU single-node keeps main's mp.spawn / in-process process model.
    assert launcher.use_torchrun(None) is False
    assert launcher.use_torchrun(group) is True
    assert launcher.use_torchrun(group, cpu_only=True) is True
    for kind in ("cuda", "tpu"):
        monkeypatch.setenv(accelerator.DEVICE_ENV, kind)
        assert launcher.use_torchrun(None) is True
        assert launcher.use_torchrun(None, cpu_only=True) is False


@pytest.mark.timeout(180)
@pytest.mark.torchrun
def test_run_torchrun_launches_real_cpu_ranks(tmp_path, monkeypatch):
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cpu")
    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "stale-topo")

    ran = launcher.run_torchrun(
        "gcsfs.tests.perf.subsystembenchmarks.tests._torchrun_echo_worker",
        [str(tmp_path)],
        world_size=2,
        rdzv_id="echo",
    )

    assert ran is True
    reports = [json.loads(p.read_text()) for p in sorted(tmp_path.glob("rank-*.json"))]
    assert reports == [
        {"rank": 0, "world_size": 2, "device": "cpu", "tpu_env": []},
        {"rank": 1, "world_size": 2, "device": "cpu", "tpu_env": []},
    ]


def test_multinode_tpu_keeps_inherited_torchtpu_settings(
    on_tpu_4, capture_popen, monkeypatch
):
    group = nodes.NodeGroup(
        node_rank=0, num_nodes=2, leader_addr="leader", rdzv_port=29400
    )
    monkeypatch.setenv(launcher.TPU_SLICE_TOPOLOGY_ENV, "2x4")
    monkeypatch.setenv(launcher.TPU_SLICE_ADDRESSES_ENV, "10.0.0.1,10.0.0.2")
    monkeypatch.setenv("TORCH_TPU_DEVICES_PER_HOST", "4")
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

    launcher.run_torchrun(
        "pkg.worker",
        [],
        world_size=8,
        rdzv_id="tpu-multi",
        node_group=group,
        devices_per_node=4,
    )
    env = capture_popen[-1]["env"]
    assert env["TORCH_TPU_DEVICES_PER_HOST"] == "4"
    assert env["TORCH_TPU_TOPOLOGY"] == "2x4"
    assert "TORCH_DEVICE_BACKEND_AUTOLOAD" not in env


def test_rdzv_timeout_covers_leader_setup_but_not_the_tpu_time_limit(
    on_cuda_8, capture_popen
):
    # Leader-only setup before its torchrun: <= 3600 s Rapid Cache wait plus
    # save_source; must stay well below the 120-minute shared TPU queue limit.
    assert 3600 < launcher.RDZV_TIMEOUT_S < 7200
    group = nodes.NodeGroup(
        node_rank=0, num_nodes=2, leader_addr="leader", rdzv_port=29400
    )

    assert (
        launcher.run_torchrun(
            "pkg.worker",
            [],
            world_size=16,
            rdzv_id="timeouts",
            node_group=group,
            devices_per_node=8,
        )
        is True
    )
    assert "--rdzv_conf=timeout=4500" in capture_popen[-1]["cmd"]


def test_next_rdzv_port_rejects_overflow():
    group = nodes.NodeGroup(
        node_rank=0, num_nodes=2, leader_addr="leader", rdzv_port=65535
    )

    assert launcher.next_rdzv_port(group) == 65535
    with pytest.raises(ValueError, match="65535"):
        launcher.next_rdzv_port(group)


def test_ipv6_leader_is_bracketed(on_cuda_8, capture_popen):
    bare = nodes.NodeGroup(node_rank=0, num_nodes=2, leader_addr="::1", rdzv_port=29400)
    launcher.run_torchrun(
        "pkg.worker",
        [],
        world_size=16,
        rdzv_id="ipv6-bare",
        node_group=bare,
        devices_per_node=8,
    )
    assert "--rdzv_endpoint=[::1]:29400" in capture_popen[-1]["cmd"]

    already_bracketed = nodes.NodeGroup(
        node_rank=0, num_nodes=2, leader_addr="[::1]", rdzv_port=29400
    )
    launcher.run_torchrun(
        "pkg.worker",
        [],
        world_size=16,
        rdzv_id="ipv6-bracketed",
        node_group=already_bracketed,
        devices_per_node=8,
    )
    assert "--rdzv_endpoint=[::1]:29401" in capture_popen[-1]["cmd"]

    ipv4 = nodes.NodeGroup(
        node_rank=0, num_nodes=2, leader_addr="10.0.0.1", rdzv_port=29400
    )
    launcher.run_torchrun(
        "pkg.worker",
        [],
        world_size=16,
        rdzv_id="ipv4",
        node_group=ipv4,
        devices_per_node=8,
    )
    assert "--rdzv_endpoint=10.0.0.1:29402" in capture_popen[-1]["cmd"]


def test_port_steps_once_per_launch_active_or_inactive(
    on_cuda_8, capture_popen, monkeypatch
):
    # Post-planning validation failure (dual-stack without GLOO_SOCKET_IFNAME):
    # neither active nor inactive node advances the rendezvous port counter.
    monkeypatch.delenv("GLOO_SOCKET_IFNAME", raising=False)
    monkeypatch.setattr(child_env, "_is_dual_stack_ipv6_first", lambda: True)
    for rank in (0, 2):
        group = nodes.NodeGroup(
            node_rank=rank, num_nodes=4, leader_addr="leader", rdzv_port=29400
        )
        launcher.reset_rdzv_step()
        with pytest.raises(child_env.NetworkSetupError):
            launcher.run_torchrun(
                "pkg.worker",
                [],
                world_size=16,
                rdzv_id="fail-after-plan",
                node_group=group,
                devices_per_node=8,
            )
        assert launcher.next_rdzv_port(group) == 29400

    # Planning validation failure (non-divisible world_size): neither advances.
    monkeypatch.setattr(child_env, "_is_dual_stack_ipv6_first", lambda: False)
    for rank in (0, 2):
        group = nodes.NodeGroup(
            node_rank=rank, num_nodes=4, leader_addr="leader", rdzv_port=29400
        )
        launcher.reset_rdzv_step()
        with pytest.raises(ValueError):
            launcher.run_torchrun(
                "pkg.worker",
                [],
                world_size=12,
                rdzv_id="fail-plan",
                node_group=group,
                devices_per_node=8,
            )
        assert launcher.next_rdzv_port(group) == 29400

    # Valid multi-node subset: both active and inactive nodes step exactly once.
    for rank in (0, 2):
        group = nodes.NodeGroup(
            node_rank=rank, num_nodes=4, leader_addr="leader", rdzv_port=29400
        )
        launcher.reset_rdzv_step()
        ran = launcher.run_torchrun(
            "pkg.worker",
            [],
            world_size=16,
            rdzv_id="ok-subset",
            node_group=group,
            devices_per_node=8,
        )
        assert ran is (rank == 0)
        assert launcher.next_rdzv_port(group) == 29401


def test_tpu_torchrun_child_passes_nnodes_1(on_tpu_4, capture_popen, monkeypatch):
    launcher.run_torchrun("pkg.worker", ["--x"], world_size=4, rdzv_id="tpu-nnodes")
    cmd = capture_popen[-1]["cmd"]
    sep = cmd.index("--")
    assert cmd[:sep] == [
        sys.executable,
        "-m",
        "gcsfs.tests.perf.subsystembenchmarks._common._tpu_torchrun",
        "--nnodes",
        "1",
        "--nproc-per-node",
        "4",
    ]

    gke_vars = {
        "TPU_WORKER_HOSTNAMES": "pod-0,pod-1",
        "TPU_WORKER_ID": "0",
        "TPU_PROCESS_ADDRESSES": "10.0.0.1:8476,10.0.0.2:8476",
        "TPU_PROCESS_PORT": "8476",
        "JOB_COMPLETION_INDEX": "0",
    }
    for key, val in gke_vars.items():
        monkeypatch.setenv(key, val)
    monkeypatch.setenv("TPU_TOPOLOGY", "2x2x2")

    recorded: dict = {}

    def fake_set_tpu_launch_env(*, nnodes, nproc_per_node):
        recorded["nnodes"] = nnodes
        recorded["nproc_per_node"] = nproc_per_node
        recorded["gke_vars_present"] = [k for k in gke_vars if k in os.environ]
        recorded["tpu_topology"] = os.environ.get("TPU_TOPOLOGY")

    fake_dist = types.SimpleNamespace(set_tpu_launch_env=fake_set_tpu_launch_env)
    fake_tpu = types.SimpleNamespace(distributed=fake_dist)
    fake_torch = types.SimpleNamespace(tpu=fake_tpu)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.tpu", fake_tpu)
    monkeypatch.setitem(sys.modules, "torch.tpu.distributed", fake_dist)
    monkeypatch.setattr(
        os, "execv", lambda exe, argv: recorded.setdefault("execv", argv)
    )

    _tpu_torchrun.main(
        [
            "--nnodes",
            "1",
            "--nproc-per-node",
            "4",
            "--",
            "--standalone",
            "--nproc_per_node=4",
            "-m",
            "pkg.worker",
        ]
    )

    assert recorded["nnodes"] == 1
    assert recorded["nproc_per_node"] == 4
    assert recorded["gke_vars_present"] == []
    assert recorded["tpu_topology"] == "2x2x2"

    # Multi-node (--nnodes > 1) keeps GKE multi-host vars untouched.
    for key, val in gke_vars.items():
        monkeypatch.setenv(key, val)
    recorded.clear()
    _tpu_torchrun.main(
        [
            "--nnodes",
            "2",
            "--nproc-per-node",
            "4",
            "--",
            "--nnodes=2",
            "--nproc_per_node=4",
            "-m",
            "pkg.worker",
        ]
    )
    assert recorded["nnodes"] == 2
    assert set(recorded["gke_vars_present"]) == set(gke_vars)

    with pytest.raises(SystemExit):
        _tpu_torchrun.main(["--nnodes", "0", "--nproc-per-node", "4", "--", "-m", "m"])


def test_run_subprocess_cpu_only_sets_autoload_0(capture_popen, monkeypatch):
    monkeypatch.setenv(accelerator.DEVICE_ENV, "tpu")
    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "stale-topo")
    monkeypatch.setenv("TPU_WORKER_HOSTNAMES", "pod-0,pod-1")

    launcher.run_subprocess("pkg.setup", ["--flag"], cpu_only=True)
    call = capture_popen[-1]
    assert call["cmd"] == [sys.executable, "-m", "pkg.setup", "--flag"]
    assert call["env"][accelerator.DEVICE_ENV] == "cpu"
    assert call["env"]["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert "TORCH_TPU_TOPOLOGY" not in call["env"]
    assert "TPU_WORKER_HOSTNAMES" not in call["env"]

    # Caller env= overrides last.
    launcher.run_subprocess(
        "pkg.setup",
        [],
        env={"TORCH_DEVICE_BACKEND_AUTOLOAD": "1", "CUSTOM": "yes"},
        cpu_only=True,
    )
    override_env = capture_popen[-1]["env"]
    assert override_env["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "1"
    assert override_env["CUSTOM"] == "yes"


def test_run_torchrun_cpu_only_never_reads_device_count(capture_popen, monkeypatch):
    monkeypatch.setenv(accelerator.DEVICE_ENV, "tpu")
    monkeypatch.setattr(
        accelerator,
        "local_device_count",
        lambda: pytest.fail("cpu_only run_torchrun must not size by device count"),
    )
    # Without DEVICES_PER_NODE_ENV, cpu_only falls back to CPU_MAX_RANKS without probing.
    monkeypatch.delenv(placement.DEVICES_PER_NODE_ENV, raising=False)
    group = nodes.NodeGroup(
        node_rank=0, num_nodes=2, leader_addr="leader", rdzv_port=29400
    )
    assert (
        launcher.run_torchrun(
            "pkg.worker",
            [],
            world_size=4,
            rdzv_id="cpu-single-no-env",
            node_group=group,
            cpu_only=True,
        )
        is True
    )
    assert "--standalone" in capture_popen[-1]["cmd"]
    assert "--nproc_per_node=4" in capture_popen[-1]["cmd"]

    # With DEVICES_PER_NODE_ENV set, cpu_only respects it for multi-node sizing.
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "4")
    ran = launcher.run_torchrun(
        "pkg.worker",
        [],
        world_size=8,
        rdzv_id="cpu-multi",
        node_group=group,
        cpu_only=True,
    )
    assert ran is True
    assert "--nnodes=2" in capture_popen[-1]["cmd"]
    assert "--nproc_per_node=4" in capture_popen[-1]["cmd"]
    assert capture_popen[-1]["env"]["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"


def test_deleted_legacy_helpers_are_removed():
    assert not hasattr(launcher, "local_nprocs_for_world_size")
    assert not hasattr(accelerator, "single_host_env")


_PG_HELPER_SCRIPT = """\
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

pid_file = pathlib.Path(sys.argv[1])
mode = sys.argv[2]
gc_ready = pid_file.with_suffix(".gc_ready")

gc_ignore_term = mode in ("gc_ignores_term", "both_ignore_term")
leader_ignore_term = mode == "both_ignore_term"

if leader_ignore_term:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)

gc_code = (
    "import pathlib, signal, sys, time\\n"
    + ("signal.signal(signal.SIGTERM, signal.SIG_IGN)\\n" if gc_ignore_term else "")
    + "pathlib.Path(sys.argv[1]).write_text('ready')\\n"
    + "time.sleep(60)\\n"
)
gc = subprocess.Popen(
    [sys.executable, "-c", gc_code, str(gc_ready)],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    process_group=0 if mode == "gc_own_pgid" else None,
)

deadline = time.monotonic() + 10.0
while not gc_ready.exists():
    if time.monotonic() > deadline:
        raise RuntimeError("grandchild did not become ready")
    time.sleep(0.02)

payload = {"leader": os.getpid(), "grandchild": gc.pid}
print(f"{payload['leader']} {payload['grandchild']}", flush=True)
tmp = pid_file.with_suffix(".tmp")
tmp.write_text(json.dumps(payload))
tmp.replace(pid_file)

if mode == "exit_nonzero":
    sys.exit(1)
if mode == "exit_zero":
    sys.exit(0)
time.sleep(60)
"""


def _mp_run_managed(cmd: list[str], env: dict[str, str], result_file: str) -> None:
    # The tests send SIGINT as a Ctrl-C stand-in. A pytest started as a background
    # job of a non-interactive shell (`pytest &`) has SIGINT ignored, and this spawn
    # child would inherit SIG_IGN and never see it, so restore Python's default.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    outcome = "ok"
    try:
        launcher._run_managed(cmd, env)
    except BaseException as exc:
        outcome = type(exc).__name__
    restored = signal.getsignal(signal.SIGTERM) == prev_sigterm
    pathlib.Path(result_file).write_text(
        json.dumps({"outcome": outcome, "sigterm_restored": restored})
    )


def _write_pg_helper(tmp_path: pathlib.Path) -> pathlib.Path:
    helper = tmp_path / "pg_helper.py"
    helper.write_text(_PG_HELPER_SCRIPT)
    return helper


def _wait_pid_file(pid_file: pathlib.Path, timeout: float = 10.0) -> tuple[int, int]:
    deadline = time.monotonic() + timeout
    while not pid_file.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for {pid_file}")
        time.sleep(0.02)
    data = json.loads(pid_file.read_text())
    return int(data["leader"]), int(data["grandchild"])


def _wait_pids_gone(pids: Sequence[int], timeout: float) -> list[int]:
    deadline = time.monotonic() + timeout
    while True:
        alive = [pid for pid in pids if psutil.pid_exists(pid)]
        if not alive or time.monotonic() >= deadline:
            return alive
        time.sleep(0.05)


def _force_kill_pids(pids: Sequence[int]) -> None:
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


# The managed parent may wait the full SIGTERM grace before SIGKILL, then tear
# down a spawn interpreter; leave generous headroom for loaded CI hosts.
_PARENT_EXIT_BUDGET_S = launcher._SHUTDOWN_GRACE_S + 30


def _spawn_managed_parent(
    tmp_path: pathlib.Path, mode: str
) -> tuple[multiprocessing.Process, pathlib.Path, pathlib.Path]:
    helper = _write_pg_helper(tmp_path)
    pid_file = tmp_path / "pids.json"
    result_file = tmp_path / "result.json"
    cmd = [sys.executable, str(helper), str(pid_file), mode]
    ctx = multiprocessing.get_context("spawn")
    parent = ctx.Process(
        target=_mp_run_managed,
        args=(cmd, dict(os.environ), str(result_file)),
    )
    parent.start()
    return parent, pid_file, result_file


@pytest.mark.timeout(120)
def test_sigterm_to_parent_kills_process_group(tmp_path):
    parent, pid_file, result_file = _spawn_managed_parent(tmp_path, "normal")
    tracked: list[int] = []
    try:
        leader_pid, gc_pid = _wait_pid_file(pid_file)
        tracked.extend([leader_pid, gc_pid])
        assert psutil.pid_exists(leader_pid)
        assert psutil.pid_exists(gc_pid)

        assert parent.pid is not None
        os.kill(parent.pid, signal.SIGTERM)
        deadline = time.monotonic() + _PARENT_EXIT_BUDGET_S
        parent.join(timeout=max(0.0, deadline - time.monotonic()))
        assert not parent.is_alive()

        survivors = _wait_pids_gone(
            [leader_pid, gc_pid], timeout=max(0.0, deadline - time.monotonic())
        )
        assert survivors == []
        assert result_file.exists()
        result = json.loads(result_file.read_text())
        assert result["outcome"] == "KeyboardInterrupt"
        assert result["sigterm_restored"] is True
    finally:
        if parent.is_alive():
            parent.kill()
        parent.join(timeout=5)
        _force_kill_pids(tracked)


@pytest.mark.timeout(120)
def test_grandchild_in_own_process_group_is_killed(tmp_path):
    parent, pid_file, result_file = _spawn_managed_parent(tmp_path, "gc_own_pgid")
    tracked: list[int] = []
    try:
        leader_pid, gc_pid = _wait_pid_file(pid_file)
        tracked.extend([leader_pid, gc_pid])
        assert psutil.pid_exists(leader_pid)
        assert psutil.pid_exists(gc_pid)
        assert os.getpgid(gc_pid) == gc_pid
        assert os.getpgid(gc_pid) != leader_pid
        assert os.getsid(gc_pid) == leader_pid

        assert parent.pid is not None
        os.kill(parent.pid, signal.SIGTERM)
        deadline = time.monotonic() + _PARENT_EXIT_BUDGET_S
        parent.join(timeout=max(0.0, deadline - time.monotonic()))
        assert not parent.is_alive()

        survivors = _wait_pids_gone(
            [leader_pid, gc_pid], timeout=max(0.0, deadline - time.monotonic())
        )
        assert survivors == []
        assert result_file.exists()
        result = json.loads(result_file.read_text())
        assert result["outcome"] == "KeyboardInterrupt"
        assert result["sigterm_restored"] is True
    finally:
        if parent.is_alive():
            parent.kill()
        parent.join(timeout=5)
        _force_kill_pids(tracked)


def test_signal_session_skips_inaccessible_processes(monkeypatch):
    target_sid = 9000
    self_pid = os.getpid()
    signaled: list[tuple[int, signal.Signals]] = []

    class FakeProc:
        def __init__(self, pid: int, *, send_error: BaseException | None = None):
            self.pid = pid
            self._send_error = send_error

        def send_signal(self, sig: signal.Signals) -> None:
            if self._send_error is not None:
                raise self._send_error
            signaled.append((self.pid, sig))

    fake_procs = [
        FakeProc(self_pid),
        FakeProc(1001),  # os.getsid raises PermissionError
        FakeProc(1002, send_error=psutil.NoSuchProcess(1002)),
        FakeProc(1003, send_error=psutil.AccessDenied(1003)),
        FakeProc(1004),  # different session
        FakeProc(1005),  # matching live process
    ]

    def fake_getsid(pid: int) -> int:
        if pid == 1001:
            raise PermissionError("not permitted")
        if pid == 1004:
            return target_sid + 1
        return target_sid

    monkeypatch.setattr(
        psutil, "process_iter", lambda *args, **kwargs: iter(fake_procs)
    )
    monkeypatch.setattr(os, "getsid", fake_getsid)

    launcher._signal_session(target_sid, signal.SIGTERM)

    assert signaled == [(1005, signal.SIGTERM)]


@pytest.mark.timeout(120)
def test_grandchild_ignoring_sigterm_is_killed(tmp_path):
    parent, pid_file, result_file = _spawn_managed_parent(tmp_path, "gc_ignores_term")
    tracked: list[int] = []
    try:
        leader_pid, gc_pid = _wait_pid_file(pid_file)
        tracked.extend([leader_pid, gc_pid])
        assert psutil.pid_exists(leader_pid)
        assert psutil.pid_exists(gc_pid)

        assert parent.pid is not None
        os.kill(parent.pid, signal.SIGINT)
        parent.join(timeout=_PARENT_EXIT_BUDGET_S)
        assert not parent.is_alive()

        survivors = _wait_pids_gone([leader_pid, gc_pid], timeout=2.0)
        assert survivors == []
        result = json.loads(result_file.read_text())
        assert result["outcome"] == "KeyboardInterrupt"
        assert result["sigterm_restored"] is True
    finally:
        if parent.is_alive():
            parent.kill()
        parent.join(timeout=5)
        _force_kill_pids(tracked)


@pytest.mark.timeout(120)
def test_second_interrupt_during_grace_still_kills(tmp_path):
    parent, pid_file, result_file = _spawn_managed_parent(tmp_path, "both_ignore_term")
    tracked: list[int] = []
    try:
        leader_pid, gc_pid = _wait_pid_file(pid_file)
        tracked.extend([leader_pid, gc_pid])
        assert psutil.pid_exists(leader_pid)
        assert psutil.pid_exists(gc_pid)

        assert parent.pid is not None
        os.kill(parent.pid, signal.SIGINT)
        time.sleep(1.0)
        os.kill(parent.pid, signal.SIGINT)

        parent.join(timeout=_PARENT_EXIT_BUDGET_S)
        assert not parent.is_alive()

        survivors = _wait_pids_gone([leader_pid, gc_pid], timeout=2.0)
        assert survivors == []
        result = json.loads(result_file.read_text())
        assert result["outcome"] == "KeyboardInterrupt"
        assert result["sigterm_restored"] is True
    finally:
        if parent.is_alive():
            parent.kill()
        parent.join(timeout=5)
        _force_kill_pids(tracked)


@pytest.mark.timeout(60)
def test_nonzero_exit_kills_leftover_group(tmp_path):
    helper = _write_pg_helper(tmp_path)
    pid_file = tmp_path / "pids.json"
    cmd = [sys.executable, str(helper), str(pid_file), "exit_nonzero"]
    tracked: list[int] = []
    try:
        with pytest.raises(RuntimeError, match="status 1"):
            launcher._run_managed(cmd, dict(os.environ))
        leader_pid, gc_pid = _wait_pid_file(pid_file, timeout=2.0)
        tracked.extend([leader_pid, gc_pid])
        survivors = _wait_pids_gone([leader_pid, gc_pid], timeout=2.0)
        assert survivors == []
    finally:
        if not tracked and pid_file.exists():
            data = json.loads(pid_file.read_text())
            tracked.extend([int(data["leader"]), int(data["grandchild"])])
        _force_kill_pids(tracked)


@pytest.mark.timeout(60)
def test_run_managed_works_from_non_main_thread(tmp_path):
    helper = _write_pg_helper(tmp_path)
    pid_file = tmp_path / "pids.json"
    cmd = [sys.executable, str(helper), str(pid_file), "exit_zero"]
    errors: list[BaseException] = []
    tracked: list[int] = []

    def _worker() -> None:
        try:
            launcher._run_managed(cmd, dict(os.environ))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=_worker)
    try:
        thread.start()
        thread.join(timeout=15)
        assert not thread.is_alive()
        assert errors == []
        assert pid_file.exists()
        leader_pid, gc_pid = _wait_pid_file(pid_file, timeout=2.0)
        tracked.extend([leader_pid, gc_pid])
        survivors = _wait_pids_gone([leader_pid, gc_pid], timeout=2.0)
        assert survivors == []
    finally:
        if not tracked and pid_file.exists():
            data = json.loads(pid_file.read_text())
            tracked.extend([int(data["leader"]), int(data["grandchild"])])
        _force_kill_pids(tracked)


def test_run_json_worker_round_trips_spec_and_result():
    calls = []

    def _launch(module, argv):
        calls.append((module, list(argv)))
        spec_file = argv[argv.index("--spec-file") + 1]
        result_file = argv[argv.index("--result-file") + 1]
        assert oct(os.stat(os.path.dirname(spec_file)).st_mode & 0o777) == "0o700"
        with open(spec_file) as f:
            spec = json.load(f)
        with open(result_file, "w") as f:
            json.dump({"echo": spec, "argv0": argv[0]}, f)

    result = launcher.run_json_worker(
        _launch, "pkg.worker", ["--op", "save"], {"a": 1}, expect_result=True
    )

    assert result == {"echo": {"a": 1}, "argv0": "--op"}
    ((module, argv),) = calls
    assert module == "pkg.worker"
    assert argv[:3] == ["--op", "save", "--spec-file"]
    assert argv[4] == "--result-file"
    assert not os.path.exists(argv[3])  # temporary files are removed


def test_run_json_worker_without_result_or_ranks_returns_none():
    seen = []
    assert (
        launcher.run_json_worker(
            lambda module, argv: seen.append(argv), "m", ["--op", "x"], {}
        )
        is None
    )
    assert "--result-file" not in seen[0]
    # A node with no ranks (run_torchrun returned False) wrote no result.
    assert (
        launcher.run_json_worker(
            lambda module, argv: False, "m", [], {}, expect_result=True
        )
        is None
    )


def test_run_json_worker_propagates_launch_failure():
    def _fail(module, argv):
        raise RuntimeError("Subprocess exited with status 1")

    with pytest.raises(RuntimeError, match="status 1"):
        launcher.run_json_worker(_fail, "m", [], {}, expect_result=True)


def _run_echo_node(node_rank, port, out_dir, delay_s):
    time.sleep(delay_s)
    os.environ[accelerator.DEVICE_ENV] = "cpu"
    group = nodes.NodeGroup(
        node_rank=node_rank, num_nodes=2, leader_addr="127.0.0.1", rdzv_port=port
    )
    launcher.run_torchrun(
        "gcsfs.tests.perf.subsystembenchmarks.tests._torchrun_echo_worker",
        [out_dir],
        world_size=4,
        rdzv_id="echo-2n",
        node_group=group,
        devices_per_node=2,
    )


@pytest.mark.timeout(240)
@pytest.mark.torchrun
def test_multinode_global_rank0_runs_on_node0_even_if_node1_starts_first(tmp_path):
    """Global rank 0 (which writes results) must be on node 0, not the first joiner."""
    from gcsfs.tests.perf.subsystembenchmarks._common import ports

    port = ports.find_free_port()
    ctx = multiprocessing.get_context("spawn")
    dirs = {rank: tmp_path / f"node{rank}" for rank in (0, 1)}
    for d in dirs.values():
        d.mkdir()
    procs = [
        ctx.Process(target=_run_echo_node, args=(1, port, str(dirs[1]), 0.0)),
        ctx.Process(target=_run_echo_node, args=(0, port, str(dirs[0]), 3.0)),
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=200)
    assert [proc.exitcode for proc in procs] == [0, 0]

    def ranks(node):
        return sorted(int(p.stem.split("-")[1]) for p in dirs[node].glob("rank-*.json"))

    assert ranks(0) == [0, 1]
    assert ranks(1) == [2, 3]
