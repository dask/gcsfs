import json
import socket
import subprocess

import pytest

from gcsfs.tests.perf.subsystembenchmarks._common import accelerator
from gcsfs.tests.perf.subsystembenchmarks._common import child_env as child_env_mod
from gcsfs.tests.perf.subsystembenchmarks._common import launcher
from gcsfs.tests.perf.subsystembenchmarks._common.child_env import (
    CHILD_MARKER_ENV,
    TPU_SLICE_ADDRESSES_ENV,
    TPU_SLICE_TOPOLOGY_ENV,
    LaunchSpec,
    NetworkSetupError,
    child_env,
    rank_env,
    tpu_single_host_scrub,
)

_GKE_MULTIHOST_VARS = {
    "TPU_WORKER_HOSTNAMES": "pod-0,pod-1",
    "TPU_WORKER_ID": "0",
    "TPU_PROCESS_ADDRESSES": "10.0.0.1:8476,10.0.0.2:8476",
    "TPU_PROCESS_PORT": "8476",
    "JOB_COMPLETION_INDEX": "0",
}

_GKE_KEPT_TPU_VARS = {
    "TPU_TOPOLOGY": "2x2x2",
    "TPU_HOST_BOUNDS": "1,1,1",
    "TPU_CHIPS_PER_HOST_BOUNDS": "2,2,1",
    "TPU_ACCELERATOR_TYPE": "tpu7x-8",
}

_RANK_IDENTITY_VARS = {
    "RANK": "0",
    "LOCAL_RANK": "0",
    "WORLD_SIZE": "1",
    "LOCAL_WORLD_SIZE": "1",
    "MASTER_ADDR": "10.9.9.9",
    "MASTER_PORT": "29500",
    "GROUP_RANK": "0",
    "NODE_RANK": "0",
    "NNODES": "2",
}

_IPV4_ADDRINFO = [
    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", 0)),
]
_IPV6_ADDRINFO = [
    (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fd00::1", 0, 0, 0)),
]
_DUAL_STACK_IPV6_FIRST = _IPV6_ADDRINFO + _IPV4_ADDRINFO
_DUAL_STACK_IPV4_FIRST = _IPV4_ADDRINFO + _IPV6_ADDRINFO


@pytest.fixture(autouse=True)
def _forbid_real_probe_and_pin_ipv4(monkeypatch):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: pytest.fail("child_env unit test must not spawn subprocess"),
    )
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: _IPV4_ADDRINFO)


def _mock_probe(monkeypatch, kind: str, count: int, name: str) -> str:
    accelerator.reset_cache()
    monkeypatch.setattr(accelerator, "_probe_accelerator", lambda: (kind, count, name))
    return json.dumps({"kind": kind, "count": count, "name": name})


@pytest.mark.parametrize(
    "spec, probe, extra_base",
    [
        (
            LaunchSpec(kind="cpu", world_size=4, local_nprocs=4, active_nodes=1),
            None,
            {},
        ),
        (
            LaunchSpec(kind="cuda", world_size=4, local_nprocs=4, active_nodes=1),
            ("cuda", 4, "NVIDIA H200"),
            {},
        ),
        (
            LaunchSpec(kind="tpu", world_size=1, local_nprocs=1, active_nodes=1),
            ("tpu", 8, "tpu7x"),
            {},
        ),
        (
            LaunchSpec(kind="tpu", world_size=8, local_nprocs=8, active_nodes=1),
            ("tpu", 8, "tpu7x"),
            {},
        ),
        (
            LaunchSpec(kind="tpu", world_size=16, local_nprocs=8, active_nodes=2),
            ("tpu", 8, "tpu7x"),
            {
                TPU_SLICE_TOPOLOGY_ENV: "2,2,2,2",
                TPU_SLICE_ADDRESSES_ENV: "10.0.0.1:8476,10.0.0.2:8476",
            },
        ),
    ],
)
def test_child_env_drops_inherited_rank_identity(monkeypatch, spec, probe, extra_base):
    if probe is not None:
        _mock_probe(monkeypatch, *probe)
    base = {**_RANK_IDENTITY_VARS, "UNRELATED_VAR": "keep-me", **extra_base}

    env = child_env(spec, base=base)

    for key in _RANK_IDENTITY_VARS:
        assert key not in env
    assert env["UNRELATED_VAR"] == "keep-me"


def test_tpu_single_process_has_no_world_size(monkeypatch):
    expected_probe = _mock_probe(monkeypatch, "tpu", 8, "tpu7x")
    base = {
        "WORLD_SIZE": "1",
        "RANK": "0",
        "LOCAL_RANK": "0",
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        "TORCH_TPU_TOPOLOGY": "stale",
        "TORCH_TPU_DEVICES_PER_HOST": "8",
        **_GKE_MULTIHOST_VARS,
    }
    spec = LaunchSpec(
        kind="tpu", world_size=1, local_nprocs=1, active_nodes=1, master_port=23456
    )

    env = child_env(spec, base=base)

    assert env[accelerator.DEVICE_ENV] == "tpu"
    assert env[accelerator._PROBED_ACCELERATOR_ENV] == expected_probe
    assert env[CHILD_MARKER_ENV] == "1"
    assert "WORLD_SIZE" not in env
    assert "RANK" not in env
    assert "LOCAL_RANK" not in env
    assert "MASTER_ADDR" not in env
    assert "MASTER_PORT" not in env
    assert "TORCH_DEVICE_BACKEND_AUTOLOAD" not in env
    assert not [k for k in env if k.startswith("TORCH_TPU_")]
    for key in _GKE_MULTIHOST_VARS:
        assert key not in env


def test_tpu_single_host_multi_process_scrubs_gke_multihost_vars(monkeypatch):
    expected_probe = _mock_probe(monkeypatch, "tpu", 8, "tpu7x")
    base = {
        **_GKE_MULTIHOST_VARS,
        **_GKE_KEPT_TPU_VARS,
        "TORCH_TPU_TOPOLOGY": "stale-topo",
        "TORCH_TPU_SLICEBUILDER_ADDRESSES": "stale-addr",
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
    }
    spec = LaunchSpec(kind="tpu", world_size=8, local_nprocs=8, active_nodes=1)

    env = child_env(spec, base=base)

    assert env[accelerator.DEVICE_ENV] == "tpu"
    assert env[accelerator._PROBED_ACCELERATOR_ENV] == expected_probe
    assert env[CHILD_MARKER_ENV] == "1"
    assert "TORCH_DEVICE_BACKEND_AUTOLOAD" not in env
    assert not [k for k in env if k.startswith("TORCH_TPU_")]
    for key in _GKE_MULTIHOST_VARS:
        assert key not in env
    for key, val in _GKE_KEPT_TPU_VARS.items():
        assert env[key] == val

    # Direct helper check on a mutable mapping.
    direct = {**_GKE_MULTIHOST_VARS, **_GKE_KEPT_TPU_VARS}
    tpu_single_host_scrub(direct)
    assert direct == _GKE_KEPT_TPU_VARS


def test_tpu_single_host_multi_process_sets_master_for_ray(monkeypatch):
    _mock_probe(monkeypatch, "tpu", 8, "tpu7x")
    spec_ray = LaunchSpec(
        kind="tpu", world_size=4, local_nprocs=4, active_nodes=1, master_port=23456
    )

    env_ray = child_env(spec_ray, base={"MASTER_ADDR": "10.9.9.9", "MASTER_PORT": "1"})

    assert env_ray["MASTER_ADDR"] == "localhost"
    assert env_ray["MASTER_PORT"] == "23456"

    spec_torchrun = LaunchSpec(kind="tpu", world_size=4, local_nprocs=4, active_nodes=1)
    env_torchrun = child_env(
        spec_torchrun, base={"MASTER_ADDR": "10.9.9.9", "MASTER_PORT": "1"}
    )
    assert "MASTER_ADDR" not in env_torchrun
    assert "MASTER_PORT" not in env_torchrun


def test_tpu_multi_host_uses_slice_env_and_devices_per_host(monkeypatch):
    expected_probe = _mock_probe(monkeypatch, "tpu", 8, "tpu7x")
    base = {
        TPU_SLICE_TOPOLOGY_ENV: "2,2,2,2",
        TPU_SLICE_ADDRESSES_ENV: "a,b",
        "TORCH_TPU_TOPOLOGY": "stale-topo",
        "TORCH_TPU_SLICEBUILDER_ADDRESSES": "stale-addr",
        "TORCH_TPU_DEVICES_PER_HOST": "4",
        "TORCH_TPU_STALE_FLAG": "1",
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        **_GKE_MULTIHOST_VARS,
        **_GKE_KEPT_TPU_VARS,
    }
    spec = LaunchSpec(kind="tpu", world_size=16, local_nprocs=8, active_nodes=2)

    env = child_env(spec, base=base)

    assert env[accelerator.DEVICE_ENV] == "tpu"
    assert env[accelerator._PROBED_ACCELERATOR_ENV] == expected_probe
    assert env[CHILD_MARKER_ENV] == "1"
    assert env["TORCH_TPU_TOPOLOGY"] == "2,2,2,2"
    assert env["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == "a,b"
    assert env["TORCH_TPU_DEVICES_PER_HOST"] == "8"
    assert "TORCH_TPU_STALE_FLAG" not in env
    assert "TORCH_DEVICE_BACKEND_AUTOLOAD" not in env
    for key, val in _GKE_MULTIHOST_VARS.items():
        assert env[key] == val
    for key, val in _GKE_KEPT_TPU_VARS.items():
        assert env[key] == val


def test_tpu_multi_host_falls_back_to_captured_torch_tpu(monkeypatch):
    _mock_probe(monkeypatch, "tpu", 8, "tpu7x")
    spec = LaunchSpec(kind="tpu", world_size=16, local_nprocs=8, active_nodes=2)

    # Fallback to pre-scrub TORCH_TPU_TOPOLOGY / TORCH_TPU_SLICEBUILDER_ADDRESSES.
    env = child_env(
        spec,
        base={
            "TORCH_TPU_TOPOLOGY": "2,2,2,2",
            "TORCH_TPU_SLICEBUILDER_ADDRESSES": "10.0.0.1:8476,10.0.0.2:8476",
            "TORCH_TPU_STALE": "drop-me",
        },
    )
    assert env["TORCH_TPU_TOPOLOGY"] == "2,2,2,2"
    assert env["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == "10.0.0.1:8476,10.0.0.2:8476"
    assert env["TORCH_TPU_DEVICES_PER_HOST"] == "8"
    assert "TORCH_TPU_STALE" not in env

    # Empty-string slice overrides are treated as unset and fall back cleanly.
    env_empty_override = child_env(
        spec,
        base={
            TPU_SLICE_TOPOLOGY_ENV: "   ",
            TPU_SLICE_ADDRESSES_ENV: "",
            "TORCH_TPU_TOPOLOGY": " 2,2,2,2 ",
            "TORCH_TPU_SLICEBUILDER_ADDRESSES": " 10.0.0.1:8476,10.0.0.2:8476 ",
        },
    )
    assert env_empty_override["TORCH_TPU_TOPOLOGY"] == "2,2,2,2"
    assert (
        env_empty_override["TORCH_TPU_SLICEBUILDER_ADDRESSES"]
        == "10.0.0.1:8476,10.0.0.2:8476"
    )

    # Neither source set -> AcceleratorSetupError.
    with pytest.raises(accelerator.AcceleratorSetupError):
        child_env(spec, base={})

    # Partial inherited pair -> AcceleratorSetupError.
    with pytest.raises(accelerator.AcceleratorSetupError):
        child_env(spec, base={"TORCH_TPU_TOPOLOGY": "2,2,2,2"})

    # Partial GCSFS_SUBSYSTEM_TPU_SLICE_* override must not silently mix with inherited vars.
    with pytest.raises(accelerator.AcceleratorSetupError):
        child_env(
            spec,
            base={
                TPU_SLICE_TOPOLOGY_ENV: "2,2,2,2",
                "TORCH_TPU_TOPOLOGY": "old",
                "TORCH_TPU_SLICEBUILDER_ADDRESSES": "old-a,old-b",
            },
        )


def test_cpu_child_disables_autoload_and_drops_probe():
    base = {
        accelerator._PROBED_ACCELERATOR_ENV: '{"kind": "tpu", "count": 8, "name": "tpu7x"}',
        CHILD_MARKER_ENV: "1",
        "TORCH_TPU_TOPOLOGY": "stale",
        **_GKE_MULTIHOST_VARS,
    }
    spec = LaunchSpec(kind="cpu", world_size=4, local_nprocs=4, active_nodes=1)

    env = child_env(spec, base=base)

    assert env[accelerator.DEVICE_ENV] == "cpu"
    assert env["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert accelerator._PROBED_ACCELERATOR_ENV not in env
    assert CHILD_MARKER_ENV not in env
    assert not [k for k in env if k.startswith("TORCH_TPU_")]
    for key in _GKE_MULTIHOST_VARS:
        assert key not in env


def test_child_env_keeps_caller_gloo_ifname_single_node(monkeypatch):
    _mock_probe(monkeypatch, "cuda", 8, "NVIDIA H200")
    cpu_spec = LaunchSpec(kind="cpu", world_size=2, local_nprocs=2, active_nodes=1)

    assert (
        child_env(cpu_spec, base={"GLOO_SOCKET_IFNAME": "ens4"})["GLOO_SOCKET_IFNAME"]
        == "ens4"
    )
    assert child_env(cpu_spec, base={})["GLOO_SOCKET_IFNAME"] == "lo"
    assert (
        child_env(cpu_spec, base={"GLOO_SOCKET_IFNAME": "   "})["GLOO_SOCKET_IFNAME"]
        == "lo"
    )

    cuda_spec = LaunchSpec(kind="cuda", world_size=2, local_nprocs=2, active_nodes=1)
    assert (
        child_env(cuda_spec, base={"GLOO_SOCKET_IFNAME": "ens4"})["GLOO_SOCKET_IFNAME"]
        == "ens4"
    )
    assert child_env(cuda_spec, base={})["GLOO_SOCKET_IFNAME"] == "lo"


def test_multi_node_dual_stack_without_ifname_raises(monkeypatch):
    _mock_probe(monkeypatch, "cuda", 8, "NVIDIA H200")
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: _DUAL_STACK_IPV6_FIRST)
    spec = LaunchSpec(kind="cuda", world_size=16, local_nprocs=8, active_nodes=2)

    with pytest.raises(NetworkSetupError, match="GLOO_SOCKET_IFNAME"):
        child_env(spec, base={})

    # Empty/whitespace value is treated as unset.
    with pytest.raises(NetworkSetupError, match="GLOO_SOCKET_IFNAME"):
        child_env(spec, base={"GLOO_SOCKET_IFNAME": "  "})

    # With GLOO_SOCKET_IFNAME set, network vars pass through untouched.
    env = child_env(
        spec,
        base={
            "GLOO_SOCKET_IFNAME": "eth0",
            "NCCL_SOCKET_IFNAME": "eth0",
            "NCCL_SOCKET_FAMILY": "AF_INET",
        },
    )
    assert env["GLOO_SOCKET_IFNAME"] == "eth0"
    assert env["NCCL_SOCKET_IFNAME"] == "eth0"
    assert env["NCCL_SOCKET_FAMILY"] == "AF_INET"

    # IPv4-first dual-stack does not raise and does not invent an interface name.
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: _DUAL_STACK_IPV4_FIRST)
    env_v4_first = child_env(spec, base={})
    assert "GLOO_SOCKET_IFNAME" not in env_v4_first

    # getaddrinfo failure does not raise and does not invent an interface name.
    def _raise_gaierror(*args, **kwargs):
        raise socket.gaierror("resolution failed")

    monkeypatch.setattr(socket, "getaddrinfo", _raise_gaierror)
    env_gaierror = child_env(spec, base={})
    assert "GLOO_SOCKET_IFNAME" not in env_gaierror

    # Empty getaddrinfo result does not raise and does not invent an interface name.
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [])
    env_empty_addr = child_env(spec, base={})
    assert "GLOO_SOCKET_IFNAME" not in env_empty_addr

    # Multi-node dual-stack check applies to CPU and TPU as well.
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: _DUAL_STACK_IPV6_FIRST)
    cpu_multi = LaunchSpec(kind="cpu", world_size=4, local_nprocs=2, active_nodes=2)
    with pytest.raises(NetworkSetupError, match="GLOO_SOCKET_IFNAME"):
        child_env(cpu_multi, base={})

    _mock_probe(monkeypatch, "tpu", 8, "tpu7x")
    tpu_multi = LaunchSpec(kind="tpu", world_size=16, local_nprocs=8, active_nodes=2)
    with pytest.raises(NetworkSetupError, match="GLOO_SOCKET_IFNAME"):
        child_env(
            tpu_multi,
            base={
                TPU_SLICE_TOPOLOGY_ENV: "2,2,2,2",
                TPU_SLICE_ADDRESSES_ENV: "a,b",
            },
        )


def test_dual_stack_check_ignores_ipv6_only_host(monkeypatch):
    _mock_probe(monkeypatch, "cuda", 8, "NVIDIA H200")
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: _IPV6_ADDRINFO)
    spec = LaunchSpec(kind="cuda", world_size=16, local_nprocs=8, active_nodes=2)

    env = child_env(spec, base={})

    assert "GLOO_SOCKET_IFNAME" not in env


def test_rank_env_assigns_explicitly():
    tpu_multi = LaunchSpec(kind="tpu", world_size=4, local_nprocs=4, active_nodes=1)
    assert rank_env(tpu_multi, 2, 2) == {
        "RANK": "2",
        "LOCAL_RANK": "2",
        "WORLD_SIZE": "4",
    }

    tpu_single = LaunchSpec(kind="tpu", world_size=1, local_nprocs=1, active_nodes=1)
    assert rank_env(tpu_single, 0, 0) == {}

    # Non-TPU single-process still receives explicit rank identity.
    cuda_single = LaunchSpec(kind="cuda", world_size=1, local_nprocs=1, active_nodes=1)
    assert rank_env(cuda_single, 0, 0) == {
        "RANK": "0",
        "LOCAL_RANK": "0",
        "WORLD_SIZE": "1",
    }

    # Multi-node global rank differs from local_rank.
    tpu_2node = LaunchSpec(kind="tpu", world_size=16, local_nprocs=8, active_nodes=2)
    assert rank_env(tpu_2node, 10, 2) == {
        "RANK": "10",
        "LOCAL_RANK": "2",
        "WORLD_SIZE": "16",
    }

    # Out-of-range rank / local_rank fail fast (including on TPU single-process).
    for bad_spec, bad_rank, bad_local in (
        (tpu_multi, -1, 0),
        (tpu_multi, 4, 0),
        (tpu_multi, 0, -1),
        (tpu_multi, 0, 4),
        (tpu_single, 1, 0),
        (tpu_single, 0, 1),
    ):
        with pytest.raises(ValueError):
            rank_env(bad_spec, bad_rank, bad_local)


def test_cuda_child_forwards_probe_and_preserves_prepopulated_probe(monkeypatch):
    spec = LaunchSpec(kind="cuda", world_size=4, local_nprocs=4, active_nodes=1)

    # Without probe in base -> calls accelerator.child_probe_env("cuda").
    expected_probe = _mock_probe(monkeypatch, "cuda", 4, "NVIDIA A100")
    env = child_env(spec, base={"TORCH_DEVICE_BACKEND_AUTOLOAD": "0"})
    assert env[accelerator.DEVICE_ENV] == "cuda"
    assert env[accelerator._PROBED_ACCELERATOR_ENV] == expected_probe
    assert env[CHILD_MARKER_ENV] == "1"
    assert "TORCH_DEVICE_BACKEND_AUTOLOAD" not in env

    # With probe already in base -> preserves it without calling child_probe_env.
    monkeypatch.setattr(
        accelerator,
        "child_probe_env",
        lambda *a, **kw: pytest.fail("should reuse probe already present in base"),
    )
    pre_probe = json.dumps({"kind": "cuda", "count": 2, "name": "NVIDIA L4"})
    env_pre = child_env(spec, base={accelerator._PROBED_ACCELERATOR_ENV: pre_probe})
    assert env_pre[accelerator._PROBED_ACCELERATOR_ENV] == pre_probe
    assert env_pre[CHILD_MARKER_ENV] == "1"


def test_child_env_does_not_mutate_base_and_empty_base_ignores_os_environ(monkeypatch):
    monkeypatch.setenv("ONLY_IN_REAL_ENVIRON", "should-not-leak")
    base = {"RANK": "0", "KEEP": "1"}
    base_before = dict(base)
    spec = LaunchSpec(kind="cpu", world_size=1, local_nprocs=1, active_nodes=1)

    env_empty = child_env(spec, base={})
    assert "ONLY_IN_REAL_ENVIRON" not in env_empty

    env_default = child_env(spec)
    assert env_default["ONLY_IN_REAL_ENVIRON"] == "should-not-leak"

    child_env(spec, base=base)
    assert base == base_before


def test_launcher_reexports_tpu_slice_constants():
    assert launcher.TPU_SLICE_TOPOLOGY_ENV is child_env_mod.TPU_SLICE_TOPOLOGY_ENV
    assert launcher.TPU_SLICE_ADDRESSES_ENV is child_env_mod.TPU_SLICE_ADDRESSES_ENV


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "gpu", "world_size": 1, "local_nprocs": 1, "active_nodes": 1},
        {"kind": "cpu", "world_size": 0, "local_nprocs": 1, "active_nodes": 1},
        {"kind": "cpu", "world_size": 1, "local_nprocs": 0, "active_nodes": 1},
        {"kind": "cpu", "world_size": 1, "local_nprocs": 1, "active_nodes": 0},
        {"kind": "cpu", "world_size": 2, "local_nprocs": 4, "active_nodes": 1},
        {"kind": "cpu", "world_size": 4, "local_nprocs": 2, "active_nodes": 1},
        {
            "kind": "tpu",
            "world_size": 4,
            "local_nprocs": 4,
            "active_nodes": 1,
            "master_port": 0,
        },
        {
            "kind": "tpu",
            "world_size": 4,
            "local_nprocs": 4,
            "active_nodes": 1,
            "master_port": 70000,
        },
    ],
)
def test_launch_spec_validates_fields(kwargs):
    with pytest.raises(ValueError):
        LaunchSpec(**kwargs)
