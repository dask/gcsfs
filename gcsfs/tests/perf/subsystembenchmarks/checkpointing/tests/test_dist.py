"""Tests for shared distributed environment and duration helpers in checkpointing/_dist.py."""

from __future__ import annotations

import os

import pytest
import torch
import torch.distributed as dist

from gcsfs.tests.perf.subsystembenchmarks._common import accelerator, ports
from gcsfs.tests.perf.subsystembenchmarks.checkpointing import _dist
from gcsfs.tests.perf.subsystembenchmarks.checkpointing._dist import (
    _normalize_local_results,
    reduce_durations,
    setup_distributed_env,
)


def _clear_dist_env(monkeypatch) -> None:
    for key in (
        "MASTER_ADDR",
        "MASTER_PORT",
        "GLOO_SOCKET_IFNAME",
        "WORLD_SIZE",
        "RANK",
        "LOCAL_RANK",
    ):
        monkeypatch.delenv(key, raising=False)


def _stub_dist(monkeypatch) -> list[tuple]:
    events: list[tuple] = []

    def fake_bind_rank(local_rank: int):
        events.append(("bind", local_rank))
        return torch.device("cpu")

    monkeypatch.setattr(accelerator, "bind_rank", fake_bind_rank)
    monkeypatch.setattr(
        accelerator,
        "process_group_backend",
        lambda world_size=None: "gloo",
    )
    monkeypatch.setattr(
        dist,
        "init_process_group",
        lambda backend, rank, world_size: events.append(
            ("init_pg", backend, rank, world_size)
        ),
    )
    return events


def test_dist_reexports_find_free_port():
    assert _dist.PORT_BLOCK_SIZE == ports.PORT_BLOCK_SIZE
    assert _dist.find_free_port is ports.find_free_port
    assert _dist._port_is_free is ports._port_is_free


def test_explicit_mode_forces_localhost_master(monkeypatch):
    events = _stub_dist(monkeypatch)
    _clear_dist_env(monkeypatch)
    monkeypatch.setenv("MASTER_ADDR", "10.9.9.9")
    monkeypatch.setenv("MASTER_PORT", "12345")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")

    dev = setup_distributed_env(rank=1, world_size=4, port=29500)

    assert dev == torch.device("cpu")
    assert events == [("bind", 1), ("init_pg", "gloo", 1, 4)]
    assert os.environ["RANK"] == "1"
    assert os.environ["LOCAL_RANK"] == "1"
    assert os.environ["WORLD_SIZE"] == "4"
    assert os.environ["MASTER_ADDR"] == "localhost"
    assert os.environ["MASTER_PORT"] == "29500"
    assert os.environ["GLOO_SOCKET_IFNAME"] == "lo"

    # Caller-supplied GLOO_SOCKET_IFNAME is preserved in explicit mode.
    events.clear()
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "ens4")
    setup_distributed_env(rank=2, world_size=4, port=29501)
    assert os.environ["GLOO_SOCKET_IFNAME"] == "ens4"
    assert os.environ["MASTER_ADDR"] == "localhost"
    assert os.environ["MASTER_PORT"] == "29501"


def test_explicit_mode_tpu_single_rank_leaves_world_size_unset(monkeypatch):
    events = _stub_dist(monkeypatch)
    monkeypatch.setattr(accelerator, "device_kind", lambda: "tpu")
    _clear_dist_env(monkeypatch)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("MASTER_ADDR", "10.9.9.9")

    dev = setup_distributed_env(rank=0, world_size=1, port=29500)

    assert dev == torch.device("cpu")
    assert events == [("bind", 0), ("init_pg", "gloo", 0, 1)]
    assert "RANK" not in os.environ
    assert "LOCAL_RANK" not in os.environ
    assert "WORLD_SIZE" not in os.environ
    assert os.environ["MASTER_ADDR"] == "localhost"
    assert os.environ["MASTER_PORT"] == "29500"
    assert os.environ["GLOO_SOCKET_IFNAME"] == "lo"


def test_explicit_mode_requires_world_size_and_port(monkeypatch):
    _stub_dist(monkeypatch)
    _clear_dist_env(monkeypatch)
    with pytest.raises(ValueError, match="world_size"):
        setup_distributed_env(rank=0, world_size=None, port=29500)
    with pytest.raises(ValueError, match="port"):
        setup_distributed_env(rank=0, world_size=2, port=None)


def test_torchrun_mode_does_not_write_rank_env(monkeypatch):
    events = _stub_dist(monkeypatch)
    _clear_dist_env(monkeypatch)
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("MASTER_PORT", "29400")

    managed = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
    before = {k: os.environ.get(k) for k in managed}

    dev = setup_distributed_env()

    assert dev == torch.device("cpu")
    assert events == [("bind", 3), ("init_pg", "gloo", 3, 4)]
    assert {k: os.environ.get(k) for k in managed} == before
    assert "LOCAL_RANK" not in os.environ
    assert "MASTER_ADDR" not in os.environ
    assert os.environ["GLOO_SOCKET_IFNAME"] == "lo"

    # Explicit LOCAL_RANK and remote MASTER_ADDR also stay untouched.
    _clear_dist_env(monkeypatch)
    events.clear()
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("MASTER_ADDR", "leader.headless.svc")
    monkeypatch.setenv("MASTER_PORT", "29400")
    before = {k: os.environ.get(k) for k in managed}

    setup_distributed_env()

    assert events == [("bind", 1), ("init_pg", "gloo", 3, 4)]
    assert {k: os.environ.get(k) for k in managed} == before


def test_torchrun_mode_passes_through_caller_ifname(monkeypatch):
    events = _stub_dist(monkeypatch)

    # Non-local master with caller-supplied ifname -> passed through untouched.
    _clear_dist_env(monkeypatch)
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("MASTER_ADDR", "leader.headless.svc")
    monkeypatch.setenv("MASTER_PORT", "29400")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "eth0")

    setup_distributed_env()
    assert events == [("bind", 1), ("init_pg", "gloo", 3, 4)]
    assert os.environ["GLOO_SOCKET_IFNAME"] == "eth0"

    # Non-local master without caller ifname -> never invents a remote interface.
    _clear_dist_env(monkeypatch)
    events.clear()
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("MASTER_ADDR", "leader.headless.svc")
    monkeypatch.setenv("MASTER_PORT", "29400")

    setup_distributed_env()
    assert "GLOO_SOCKET_IFNAME" not in os.environ

    # Loopback masters keep caller-supplied ifname, and default to lo when unset/blank.
    for loopback in ("localhost", "127.0.0.1", "::1"):
        _clear_dist_env(monkeypatch)
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "2")
        monkeypatch.setenv("MASTER_ADDR", loopback)
        monkeypatch.setenv("MASTER_PORT", "29401")
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "ens4")

        setup_distributed_env()
        assert os.environ["GLOO_SOCKET_IFNAME"] == "ens4"

        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "   ")
        setup_distributed_env()
        assert os.environ["GLOO_SOCKET_IFNAME"] == "lo"


def test_normalize_local_results_rebases_monotonic_clocks():
    node0 = [
        [(1000.2, 1005.5), (1010.0, 1012.0)],
        [(1000.0, 1005.8), (1010.5, 1012.5)],
    ]
    node1 = [
        [(50000.1, 50006.2), (50020.0, 50023.0)],
        [(50000.0, 50005.9), (50020.2, 50022.8)],
    ]

    norm0 = _normalize_local_results(node0, rounds=2)
    norm1 = _normalize_local_results(node1, rounds=2)

    assert norm0[0][0] == pytest.approx((0.2, 5.5))
    assert norm0[1][0] == pytest.approx((0.0, 5.8))
    assert norm1[0][0] == pytest.approx((0.1, 6.2))
    assert norm1[1][0] == pytest.approx((0.0, 5.9))

    durations = reduce_durations(norm0 + norm1, world_size=4, rounds=2)
    assert durations == pytest.approx([6.2, 3.0])

    # Empty / None results handled cleanly
    assert _normalize_local_results([], rounds=2) == []
    assert _normalize_local_results([None, None], rounds=2) == [None, None]
    assert reduce_durations([None, None], world_size=2, rounds=2) == []
