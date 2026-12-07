"""Tests for shared distributed environment and duration helpers in checkpointing/_dist.py."""

from __future__ import annotations

import os
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist

from gcsfs.tests.perf.subsystembenchmarks._common import accelerator, nodes, ports
from gcsfs.tests.perf.subsystembenchmarks.checkpointing import _dist
from gcsfs.tests.perf.subsystembenchmarks.checkpointing._dist import (
    MAX_RANKS,
    _normalize_local_results,
    reduce_durations,
    run_split,
    setup_distributed_env,
    spawn_split,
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

    # Explicit mode (main's mp.spawn path) rendezvous on localhost, so it forces
    # the loopback interface even over an inherited value, as on main.
    events.clear()
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "ens4")
    setup_distributed_env(rank=2, world_size=4, port=29501)
    assert os.environ["GLOO_SOCKET_IFNAME"] == "lo"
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


@pytest.mark.parametrize(
    "device,world_size,backend",
    [
        ("cpu", 4, "gloo"),
        ("cuda", 4, "cpu:gloo,cuda:nccl"),
        ("tpu", 4, "cpu:gloo,tpu:tpu_dist"),
        # A single TorchTPU rank has no tpu_dist slice: gloo only.
        ("tpu", 1, "gloo"),
    ],
)
def test_setup_distributed_env_uses_the_device_backend_for_world_size(
    monkeypatch, device, world_size, backend
):
    events = _stub_dist(monkeypatch)
    _clear_dist_env(monkeypatch)
    monkeypatch.setenv(accelerator.DEVICE_ENV, device)

    setup_distributed_env(rank=0, world_size=world_size, port=29500)

    assert events[-1] == ("init_pg", backend, 0, world_size)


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


@pytest.mark.parametrize(
    "device,nodes_env,expected",
    [
        ("cpu", None, True),
        # --nodes=1 is a single-node job: CPU keeps main's path (launcher.use_torchrun).
        ("cpu", "1", True),
        ("cpu", "2", False),
        ("cuda", None, False),
        ("cuda", "1", False),
        ("tpu", None, False),
    ],
)
def test_cpu_main_path_only_for_single_node_cpu(
    monkeypatch, device, nodes_env, expected
):
    monkeypatch.setenv(accelerator.DEVICE_ENV, device)
    monkeypatch.delenv(nodes.NODES_ENV, raising=False)
    if nodes_env is not None:
        monkeypatch.setenv(nodes.NODES_ENV, nodes_env)
        monkeypatch.setenv(nodes.NODE_RANK_ENV, "0")
        monkeypatch.setenv(nodes.LEADER_ADDR_ENV, "leader")
    assert _dist.cpu_main_path() is expected


# Main's mp.spawn helpers (the CPU path).


class _FakeContext:
    def __init__(self):
        self.join_calls = 0

    def join(self, timeout=None):
        self.join_calls += 1
        return True


@pytest.fixture
def fake_spawn(monkeypatch):
    calls = []

    def spawn(target_fn, args=(), nprocs=1, join=True):
        q = args[4]
        for rank in range(nprocs):
            q.put([(10.0 + rank, 20.0 + rank), (30.0 - rank, 40.0 + 2 * rank)])
        ctx = _FakeContext()
        calls.append((nprocs, join, ctx))
        return ctx

    monkeypatch.setattr("torch.multiprocessing.spawn", spawn)
    return calls


def _params(world_size):
    params = MagicMock()
    params.world_size = world_size
    params.rounds = 2
    return params


def test_run_split_reduces_max_end_minus_min_begin(fake_spawn):
    durations = run_split("gs://b/ckpt/", _params(4), lambda *a: None)
    assert [c[0] for c in fake_spawn] == [4]
    assert durations == [23.0 - 10.0, 46.0 - 27.0]


def test_run_split_caps_at_max_ranks(fake_spawn):
    run_split("gs://b/ckpt/", _params(MAX_RANKS + 4), lambda *a: None)
    assert [c[0] for c in fake_spawn] == [MAX_RANKS]


def test_run_split_world_size_override(fake_spawn):
    durations = run_split(
        "gs://b/ckpt/", _params(8), lambda *a: None, world_size_override=2
    )
    assert [c[0] for c in fake_spawn] == [2]
    assert durations == [21.0 - 10.0, 42.0 - 29.0]


def test_spawn_split_reports_before_join(fake_spawn):
    ranks = spawn_split("gs://b/ckpt/", _params(4), lambda *a: None)
    ((nprocs, join, ctx),) = fake_spawn
    assert (nprocs, join) == (4, False)
    assert ranks.durations == [23.0 - 10.0, 46.0 - 27.0]
    assert ctx.join_calls == 0
    ranks.join()
    assert ctx.join_calls == 1


def _sleeping_rank(rank, world_size, port, prefix, params, q):
    import os
    import pathlib
    import time

    (pathlib.Path(prefix) / f"ready-{rank}").write_text(str(os.getpid()))
    time.sleep(600)


def test_spawn_split_terminates_ranks_on_parent_error(tmp_path, monkeypatch):
    import pathlib
    import time

    import psutil
    import torch.multiprocessing as mp

    orig_spawn = mp.spawn
    procs = []
    pids = []

    def tracking_spawn(target_fn, args=(), nprocs=1, join=True):
        ctx = orig_spawn(target_fn, args=args, nprocs=nprocs, join=join)
        procs.extend(ctx.processes)
        q = args[4]

        def interrupt_once_started(timeout=None):
            deadline = time.monotonic() + 30.0
            ready_files = [pathlib.Path(args[2]) / f"ready-{r}" for r in range(nprocs)]
            while not all(p.exists() and p.read_text().strip() for p in ready_files):
                if time.monotonic() > deadline:
                    raise TimeoutError("spawned ranks did not start in time")
                time.sleep(0.02)
            pids.extend(int(p.read_text().strip()) for p in ready_files)
            assert all(psutil.pid_exists(pid) for pid in pids)
            raise KeyboardInterrupt("parent interrupted")

        q.get = interrupt_once_started
        return ctx

    monkeypatch.setattr(mp, "spawn", tracking_spawn)

    try:
        import types

        real_params = types.SimpleNamespace(world_size=2, rounds=1)
        with pytest.raises(KeyboardInterrupt, match="parent interrupted"):
            spawn_split(str(tmp_path), real_params, _sleeping_rank)
        assert len(pids) == 2
        alive = [pid for pid in pids if psutil.pid_exists(pid)]
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)

    assert alive == []


def test_spawned_ranks_join_terminates_on_error():
    from gcsfs.tests.perf.subsystembenchmarks.checkpointing._dist import SpawnedRanks

    proc = MagicMock()
    proc.is_alive.return_value = False
    ctx = MagicMock()
    ctx.processes = [proc]
    ctx.join.side_effect = RuntimeError("rank 1 failed")
    manager = MagicMock()

    ranks = SpawnedRanks([], ctx, manager)
    with pytest.raises(RuntimeError, match="rank 1 failed"):
        ranks.join()

    proc.terminate.assert_called_once_with()
    proc.join.assert_called_once()
    manager.shutdown.assert_called_once_with()

    # _FakeContext (no .processes attribute) still cleans up cleanly on join error.
    failing_fake = _FakeContext()
    failing_fake.join = MagicMock(side_effect=RuntimeError("boom"))
    fake_mgr = MagicMock()
    with pytest.raises(RuntimeError, match="boom"):
        SpawnedRanks([], failing_fake, fake_mgr).join()
    fake_mgr.shutdown.assert_called_once_with()


def test_terminate_escalates_to_kill_and_tolerates_missing_processes():
    from gcsfs.tests.perf.subsystembenchmarks.checkpointing._dist import _terminate

    _terminate(None)
    _terminate(_FakeContext())
    null_procs = MagicMock()
    null_procs.processes = None
    _terminate(null_procs)

    stubborn = MagicMock()
    stubborn.is_alive.return_value = True
    clean = MagicMock()
    clean.is_alive.return_value = False
    ctx = MagicMock()
    ctx.processes = [stubborn, clean]

    _terminate(ctx, grace_s=0.25)

    stubborn.terminate.assert_called_once_with()
    stubborn.kill.assert_called_once_with()
    assert len(stubborn.join.call_args_list) == 2
    for call in stubborn.join.call_args_list:
        assert 0.0 <= call.args[0] <= 0.25

    clean.terminate.assert_called_once_with()
    clean.join.assert_called_once()
    assert 0.0 <= clean.join.call_args.args[0] <= 0.25
    clean.kill.assert_not_called()


def test_terminate_shares_grace_budget_across_cohort(monkeypatch):
    from gcsfs.tests.perf.subsystembenchmarks.checkpointing import _dist

    now = [100.0]
    monkeypatch.setattr(_dist.time, "monotonic", lambda: now[0])

    def _make_stubborn():
        p = MagicMock()
        p.is_alive.return_value = True
        p.join.side_effect = lambda timeout=None: now.__setitem__(
            0, now[0] + (timeout or 0.0)
        )
        return p

    ctx = MagicMock()
    ctx.processes = [_make_stubborn() for _ in range(4)]

    _dist._terminate(ctx, grace_s=10.0)

    # 10s shared across SIGTERM joins + 10s shared across SIGKILL joins (not 4 * 20s = 80s).
    assert now[0] - 100.0 == pytest.approx(20.0)
    for proc in ctx.processes:
        proc.terminate.assert_called_once_with()
        proc.kill.assert_called_once_with()


def test_spawned_ranks_close_is_idempotent_and_safe_after_join():
    from gcsfs.tests.perf.subsystembenchmarks.checkpointing._dist import SpawnedRanks

    proc = MagicMock()
    proc.is_alive.return_value = False
    ctx = MagicMock()
    ctx.processes = [proc]
    manager = MagicMock()

    ranks = SpawnedRanks([1.0], ctx, manager)
    ranks.close()
    ranks.close()
    ranks.join()

    proc.terminate.assert_called_once_with()
    manager.shutdown.assert_called_once_with()
    ctx.join.assert_not_called()

    ctx2 = MagicMock()
    ctx2.join.return_value = True
    ctx2.processes = [MagicMock()]
    manager2 = MagicMock()
    joined = SpawnedRanks([1.0], ctx2, manager2)
    joined.join()
    joined.close()

    ctx2.processes[0].terminate.assert_not_called()
    manager2.shutdown.assert_called_once_with()

    ctx3 = MagicMock()
    ctx3.join.side_effect = RuntimeError("worker crash")
    proc3 = MagicMock()
    proc3.is_alive.return_value = False
    ctx3.processes = [proc3]
    manager3 = MagicMock()
    failed = SpawnedRanks([1.0], ctx3, manager3)
    with pytest.raises(RuntimeError, match="worker crash"):
        failed.join()
    failed.close()

    proc3.terminate.assert_called_once_with()
    manager3.shutdown.assert_called_once_with()


def _shared_tensor_rank(rank, world_size, port, prefix, params, q, *, tensors):
    assert len(tensors) == 600
    q.put([(0.0, 1.0)])


def test_spawn_split_raises_soft_nofile_limit_for_shared_tensors(tmp_path):
    import functools
    import resource
    import types

    torch = pytest.importorskip("torch")
    old_soft, old_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if old_hard != resource.RLIM_INFINITY and old_hard < 4096:
        pytest.skip("hard RLIMIT_NOFILE too low for shared-tensor test")

    resource.setrlimit(resource.RLIMIT_NOFILE, (1024, old_hard))
    try:
        tensors = [torch.zeros(4).share_memory_() for _ in range(600)]
        real_params = types.SimpleNamespace(world_size=2, rounds=1)
        durations = run_split(
            str(tmp_path),
            real_params,
            functools.partial(_shared_tensor_rank, tensors=tensors),
        )
        assert len(durations) == 1
        new_soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        assert new_soft > 1024
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (old_soft, old_hard))
