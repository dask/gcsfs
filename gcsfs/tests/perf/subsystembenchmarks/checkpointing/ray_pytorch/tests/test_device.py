"""Tests for GPU/TPU device placement, subprocess worker, and Ray actor options in ray_pytorch."""

from __future__ import annotations

import contextlib
import json
import os
import stat
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ray")

from gcsfs.tests.perf.subsystembenchmarks._common import (  # noqa: E402
    accelerator,
    child_env,
    launcher,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.model_staging import (  # noqa: E402
    MODEL_CACHE_DIR_ENV,
    cache_root,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.ray_pytorch import (  # noqa: E402
    common,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.ray_pytorch.parameters import (  # noqa: E402
    RayCheckpointParameters,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.ray_pytorch.read import (  # noqa: E402
    driver as read_driver,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.ray_pytorch.write import (  # noqa: E402
    driver as write_driver,
)


def _make_params(
    strategy="fsdp_sharded",
    world_size=4,
    tp=1,
    dp=4,
    rounds=1,
    model_id="gs://bucket/Llama-3.1-8B",
    setup_world_size=None,
):
    return RayCheckpointParameters(
        name="ray-test",
        bucket_name="",
        bucket_type="regional",
        rounds=rounds,
        scenario="checkpoint_read",
        framework="ray_pytorch",
        model_id=model_id,
        strategy=strategy,
        world_size=world_size,
        tensor_parallel_size=tp,
        data_parallel_size=dp,
        setup_world_size=setup_world_size,
    )


def _dummy_model():
    payload = SimpleNamespace(
        model=SimpleNamespace(layers=[torch.nn.Linear(4, 4, bias=False)])
    )
    probe = torch.nn.Linear(4, 4, bias=False)
    return SimpleNamespace(payload=payload, probe=probe)


def test_parallelize_model_uses_device_type(monkeypatch):
    import torch.distributed.device_mesh as device_mesh_mod
    import torch.distributed.fsdp as fsdp_mod

    mesh_calls = []

    class _FakeMesh:
        def __getitem__(self, key):
            return f"submesh:{key}"

    def fake_init_device_mesh(device_type, mesh_shape, *, mesh_dim_names=None):
        mesh_calls.append((device_type, mesh_shape, mesh_dim_names))
        return _FakeMesh()

    monkeypatch.setattr(device_mesh_mod, "init_device_mesh", fake_init_device_mesh)
    monkeypatch.setattr(fsdp_mod, "fully_shard", lambda *a, **k: None)
    monkeypatch.setattr(common, "apply_llama_tp", lambda *a, **k: None)

    fsdp_params = _make_params(strategy="fsdp_sharded", world_size=4, dp=4, tp=1)
    common.parallelize_model(_dummy_model(), fsdp_params, "cuda")
    common.parallelize_model(_dummy_model(), fsdp_params)

    mp_params = _make_params(
        strategy="model_parallel_sharded", world_size=8, dp=2, tp=4
    )
    common.parallelize_model(_dummy_model(), mp_params, "tpu")

    assert mesh_calls == [
        ("cuda", (4,), None),
        ("cpu", (4,), None),
        ("tpu", (2, 4), ("dp", "tp")),
    ]


def test_drivers_run_inside_launcher_subprocess(monkeypatch):
    staged = []
    calls = []
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cuda")
    monkeypatch.setattr(write_driver, "stage_gcs_model", lambda m: staged.append(m))
    monkeypatch.setattr(read_driver, "stage_gcs_model", lambda m: staged.append(m))

    def fake_run_subprocess(module, args, *, env=None):
        calls.append((module, list(args)))
        if "--result-file" in args:
            rf = args[args.index("--result-file") + 1]
            with open(rf, "w", encoding="utf-8") as f:
                json.dump({"durations": [3.0, 4.0]}, f)

    monkeypatch.setattr(launcher, "run_subprocess", fake_run_subprocess)

    params = _make_params(world_size=2, rounds=2)
    write_driver.RayCheckpointWriteDriver().setup("gs://b/ckpt", params)
    write_res = write_driver.RayCheckpointWriteDriver().run("gs://b/ckpt", params)
    assert write_res.durations == [3.0, 4.0]
    assert write_res.window is None
    assert write_res.resource_metrics is None

    read_driver.RayCheckpointReadDriver().setup("gs://b/ckpt", params)
    read_res = read_driver.RayCheckpointReadDriver().run("gs://b/ckpt", params)
    assert read_res.durations == [3.0, 4.0]
    assert read_res.window is None
    assert read_res.resource_metrics is None

    # Staging happens in setup(), outside the monitored run().
    assert staged == ["gs://bucket/Llama-3.1-8B"] * 2
    expected_mod = (
        "gcsfs.tests.perf.subsystembenchmarks.checkpointing.ray_pytorch._worker"
    )
    assert [m for m, _ in calls] == [expected_mod] * 3
    ops = [args[args.index("--op") + 1] for _, args in calls]
    assert ops == ["save", "setup_load", "load"]


def test_cpu_drivers_keep_main_in_process_ray(monkeypatch):
    """CPU without --nodes: main's in-process ray.init + default actors, no TMPDIR."""
    for name in ("run_subprocess", "run_torchrun"):
        monkeypatch.setattr(
            launcher,
            name,
            lambda *a, _n=name, **k: pytest.fail(f"CPU main path called {_n}"),
        )
    for mod in (write_driver, read_driver):
        monkeypatch.setattr(
            mod,
            "stage_gcs_model",
            lambda m: pytest.fail("CPU uses the pre-staged model"),
        )
    events = []
    ray_started = False
    monkeypatch.setattr(common.ray, "is_initialized", lambda: ray_started)

    def fake_init(**kwargs):
        nonlocal ray_started
        ray_started = True
        events.append(("init", kwargs))

    def fake_shutdown():
        nonlocal ray_started
        ray_started = False
        events.append("shutdown")

    monkeypatch.setattr(common.ray, "init", fake_init)
    monkeypatch.setattr(common.ray, "shutdown", fake_shutdown)
    monkeypatch.setattr(common.ray, "get", lambda refs: refs)
    monkeypatch.setattr(common, "find_free_port", lambda: 29600)
    monkeypatch.setattr(
        common, "kill_actors", lambda w: pytest.fail("main does not kill actors")
    )

    class _Handle:
        def __getattr__(self, name):
            return SimpleNamespace(
                remote=lambda: [(1.0, 2.0)] if "rounds" in name else None
            )

    class _FakeWorkerCls:
        def __init__(self, label):
            self.label = label

        def options(self, **kwargs):
            pytest.fail("main creates actors without .options()")

        def remote(self, *args):
            events.append((self.label, args[:3]))
            return _Handle()

    monkeypatch.setattr(write_driver, "RayCheckpointSaveWorker", _FakeWorkerCls("save"))
    monkeypatch.setattr(
        read_driver, "RayCheckpointSetupWorker", _FakeWorkerCls("setup")
    )
    monkeypatch.setattr(read_driver, "RayCheckpointLoadWorker", _FakeWorkerCls("load"))
    tmpdir = os.environ.get("TMPDIR")

    params = _make_params(world_size=2, rounds=1, setup_world_size=1)
    write_driver.RayCheckpointWriteDriver().setup("gs://b/ckpt", params)
    assert write_driver.RayCheckpointWriteDriver().run(
        "gs://b/ckpt", params
    ).durations == [1.0]
    read_driver.RayCheckpointReadDriver().setup("gs://b/ckpt", params)
    assert read_driver.RayCheckpointReadDriver().run(
        "gs://b/ckpt", params
    ).durations == [1.0]

    main_init = {
        "include_dashboard": False,
        "ignore_reinit_error": True,
        "logging_level": common.logging.WARNING,
    }
    assert events == [
        ("init", main_init),
        ("save", (0, 2, 29600)),
        ("save", (1, 2, 29600)),
        "shutdown",
        ("init", main_init),
        ("setup", (0, 1, 29600)),
        "shutdown",
        ("init", main_init),
        ("load", (0, 2, 29600)),
        ("load", (1, 2, 29600)),
        "shutdown",
    ]
    assert os.environ.get("TMPDIR") == tmpdir


@pytest.mark.parametrize("tmp_root_mode", ["explicit", "ram_root", "fallback"])
def test_ray_tmpdir_is_per_run_and_removed(monkeypatch, tmp_path, tmp_root_mode):
    ram_root = str(tmp_path / "ramdisk") if tmp_root_mode != "fallback" else None
    if ram_root is not None:
        os.mkdir(ram_root)
    explicit_root = (
        str(tmp_path / "parent_run") if tmp_root_mode == "explicit" else None
    )
    if explicit_root is not None:
        os.mkdir(explicit_root)
    fallback_tmp = str(tmp_path / "prev_tmp")
    os.mkdir(fallback_tmp)
    monkeypatch.setenv("TMPDIR", fallback_tmp)

    monkeypatch.setattr(common, "_ram_staging_root", lambda: ram_root)
    monkeypatch.setattr(common, "_init_isolated_ray", lambda ws: None)
    monkeypatch.setattr(common, "find_free_port", lambda: 29500)
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cuda")
    monkeypatch.setattr(accelerator, "ray_resources", lambda ws: {"num_gpus": 1})
    monkeypatch.setattr(common.ray, "cluster_resources", lambda: {"GPU": 8.0})
    monkeypatch.setenv(child_env.CHILD_MARKER_ENV, "1")

    seen_tmpdirs: list[str] = []
    tmpdir_alive_at_kill: list[bool] = []
    killed: list[object] = []

    def fake_kill(workers):
        killed.extend(workers)
        if seen_tmpdirs:
            tmpdir_alive_at_kill.append(os.path.isdir(seen_tmpdirs[-1]))

    monkeypatch.setattr(common, "kill_actors", fake_kill)
    timeouts = []
    monkeypatch.setattr(
        common.ray, "get", lambda refs, *, timeout: timeouts.append(timeout) or refs
    )

    recorded_options: list[dict] = []
    recorded_args: list[tuple] = []
    created: list[object] = []

    class _Handle:
        def __getattr__(self, name):
            return SimpleNamespace(remote=lambda: name)

    class _FakeWorkerCls:
        def options(self, **kwargs):
            recorded_options.append(kwargs)

            def _remote(*args):
                recorded_args.append(args)
                cur_tmpdir = os.environ.get("TMPDIR")
                assert cur_tmpdir is not None
                assert os.path.isdir(cur_tmpdir)
                assert stat.S_IMODE(os.stat(cur_tmpdir).st_mode) == 0o700
                if not seen_tmpdirs or seen_tmpdirs[-1] != cur_tmpdir:
                    seen_tmpdirs.append(cur_tmpdir)
                h = _Handle()
                created.append(h)
                return h

            return SimpleNamespace(remote=_remote)

    expected_cache = cache_root()
    results = common.run_ray_workers(
        _FakeWorkerCls(),
        2,
        "gs://b/ckpt",
        object(),
        setup_method="setup",
        run_method="go",
        tmp_root=explicit_root,
    )
    assert results == ["go", "go"]
    # Both the setup phase (TorchTPU init) and the run phase are bounded.
    assert timeouts == [common.RAY_GET_TIMEOUT_S, common.RAY_GET_TIMEOUT_S]
    assert killed == created
    assert tmpdir_alive_at_kill == [True]
    assert len(seen_tmpdirs) == 1
    first_tmpdir = seen_tmpdirs[0]
    expected_parent = {
        "explicit": explicit_root,
        "ram_root": ram_root,
        "fallback": fallback_tmp,
    }[tmp_root_mode]
    assert os.path.dirname(first_tmpdir) == expected_parent
    assert os.path.basename(first_tmpdir).startswith("ssb-ray-tmp-")
    assert first_tmpdir != expected_parent
    assert not os.path.exists(first_tmpdir)
    assert os.environ["TMPDIR"] == fallback_tmp

    expected_common = {"TMPDIR": first_tmpdir, MODEL_CACHE_DIR_ENV: expected_cache}
    assert recorded_options == [
        {
            "num_gpus": 1,
            "runtime_env": {
                "env_vars": {
                    **expected_common,
                    child_env.CHILD_MARKER_ENV: "1",
                    "MASTER_ADDR": "localhost",
                    "MASTER_PORT": "29500",
                    "RANK": str(rank),
                    "LOCAL_RANK": str(rank),
                    "WORLD_SIZE": "2",
                }
            },
        }
        for rank in range(2)
    ]
    assert [a[:3] for a in recorded_args] == [(0, 2, 29500), (1, 2, 29500)]
    assert all(len(a) == 5 for a in recorded_args)

    # A second run gets a fresh per-run TMPDIR, and cleanup still runs when ray.get fails.
    killed.clear()
    created.clear()
    tmpdir_alive_at_kill.clear()
    monkeypatch.delenv("TMPDIR", raising=False)
    import ray.exceptions

    monkeypatch.setattr(
        common.ray,
        "get",
        lambda refs, *, timeout: (_ for _ in ()).throw(
            ray.exceptions.GetTimeoutError("actor hung")
        ),
    )
    # A setup-phase hang (e.g. a TorchTPU SliceBuilder race) still kills actors
    # and removes the per-run TMPDIR.
    with pytest.raises(ray.exceptions.GetTimeoutError, match="actor hung"):
        common.run_ray_workers(
            _FakeWorkerCls(),
            2,
            "gs://b/ckpt",
            object(),
            setup_method="setup",
            run_method="go",
            tmp_root=explicit_root,
        )
    assert killed == created
    assert tmpdir_alive_at_kill == [True]
    assert len(seen_tmpdirs) == 2
    second_tmpdir = seen_tmpdirs[1]
    assert second_tmpdir != first_tmpdir
    assert not os.path.exists(second_tmpdir)
    assert "TMPDIR" not in os.environ


def test_tpu_bootstrap_calls_ray_init_before_set_tpu_launch_env_and_forwards_rank_env(
    monkeypatch, tmp_path
):
    assert not hasattr(common, "prepare_tpu_env")
    events: list[tuple] = []

    # Poison ambient env with inherited rank, stale TPU, and GKE multi-host vars.
    monkeypatch.delenv("RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS", raising=False)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("MASTER_ADDR", "10.9.9.9")
    monkeypatch.setenv("MASTER_PORT", "12345")
    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "stale")
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    monkeypatch.setenv("TPU_WORKER_HOSTNAMES", "pod-0,pod-1")
    monkeypatch.setenv("JOB_COMPLETION_INDEX", "0")
    monkeypatch.setattr(accelerator, "device_kind", lambda: "tpu")
    monkeypatch.setattr(accelerator, "local_device_count", lambda: 8)
    monkeypatch.setattr(common, "_ram_staging_root", lambda: str(tmp_path))

    ray_started = False
    monkeypatch.setattr(common.ray, "is_initialized", lambda: ray_started)

    def fake_ray_init(**kwargs):
        nonlocal ray_started
        ray_started = True
        events.append(
            (
                "ray.init",
                kwargs.get("address"),
                os.environ.get("RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS"),
                os.environ.get(child_env.CHILD_MARKER_ENV),
                os.environ.get("RANK"),
                os.environ.get("WORLD_SIZE"),
                os.environ.get("MASTER_ADDR"),
                os.environ.get("TORCH_TPU_TOPOLOGY"),
                os.environ.get("TPU_WORKER_HOSTNAMES"),
                os.environ.get("JOB_COMPLETION_INDEX"),
                os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD"),
            )
        )

    monkeypatch.setattr(common.ray, "init", fake_ray_init)
    monkeypatch.setattr(common.ray, "cluster_resources", lambda: {"TPU": 8.0})

    def fake_find_free_port():
        events.append(("find_free_port",))
        return 29555

    monkeypatch.setattr(common, "find_free_port", fake_find_free_port)

    fake_tpu_dist = types.ModuleType("torch.tpu.distributed")

    def fake_set_tpu_launch_env(*, nnodes, nproc_per_node):
        events.append(
            (
                "set_tpu_launch_env",
                nnodes,
                nproc_per_node,
                os.environ.get("RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS"),
                os.environ.get("MASTER_ADDR"),
                os.environ.get("MASTER_PORT"),
                os.environ.get("TPU_WORKER_HOSTNAMES"),
            )
        )
        os.environ["TORCH_TPU_TOPOLOGY"] = f"1,2,1,{nproc_per_node // 2}"
        os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] = ",".join(
            f"localhost:{35000 + i}" for i in range(nproc_per_node)
        )

    fake_tpu_dist.set_tpu_launch_env = fake_set_tpu_launch_env
    fake_tpu = types.ModuleType("torch.tpu")
    fake_tpu.distributed = fake_tpu_dist
    monkeypatch.setitem(sys.modules, "torch.tpu", fake_tpu)
    monkeypatch.setitem(sys.modules, "torch.tpu.distributed", fake_tpu_dist)

    actor_envs: list[dict[str, str]] = []
    monkeypatch.setattr(common, "kill_actors", lambda workers: None)
    monkeypatch.setattr(common.ray, "get", lambda refs, *, timeout: refs)

    class _Handle:
        def __getattr__(self, name):
            return SimpleNamespace(remote=lambda: name)

    class _FakeWorkerCls:
        def options(self, **kwargs):
            def _remote(rank, world_size, port, prefix, params):
                actor_envs.append(dict(kwargs["runtime_env"]["env_vars"]))
                return _Handle()

            return SimpleNamespace(remote=_remote)

    common.run_ray_workers(
        _FakeWorkerCls(), 4, "gs://b/ckpt", object(), run_method="go"
    )

    # Spike S2 ordering: ray.init FIRST (scrubbed env + NOSET_TPU=1), THEN port & set_tpu_launch_env.
    assert events == [
        ("ray.init", "local", "1", "1", None, None, None, None, None, None, None),
        ("find_free_port",),
        ("set_tpu_launch_env", 1, 4, "1", "localhost", "29555", None),
    ]
    assert len(actor_envs) == 4
    for rank, env in enumerate(actor_envs):
        assert env["RANK"] == str(rank)
        assert env["LOCAL_RANK"] == str(rank)
        assert env["WORLD_SIZE"] == "4"
        assert env["MASTER_ADDR"] == "localhost"
        assert env["MASTER_PORT"] == "29555"
        assert env[child_env.CHILD_MARKER_ENV] == "1"
        assert env["TORCH_TPU_TOPOLOGY"] == "1,2,1,2"
        assert (
            env["TORCH_TPU_SLICEBUILDER_ADDRESSES"]
            == "localhost:35000,localhost:35001,localhost:35002,localhost:35003"
        )


def test_tpu_single_rank_skips_set_tpu_launch_env_and_leaves_world_size_unset(
    monkeypatch, tmp_path
):
    events = []
    monkeypatch.setenv("RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS", "1")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "stale")
    monkeypatch.setenv("TPU_WORKER_HOSTNAMES", "pod-0,pod-1")
    monkeypatch.setattr(accelerator, "device_kind", lambda: "tpu")
    monkeypatch.setattr(accelerator, "local_device_count", lambda: 8)
    monkeypatch.setattr(common, "_ram_staging_root", lambda: str(tmp_path))
    monkeypatch.setattr(common, "find_free_port", lambda: 29556)
    monkeypatch.setattr(common, "kill_actors", lambda workers: None)
    monkeypatch.setattr(common.ray, "get", lambda refs, *, timeout: refs)

    ray_started = False
    monkeypatch.setattr(common.ray, "is_initialized", lambda: ray_started)

    def fake_ray_init(**kwargs):
        nonlocal ray_started
        ray_started = True
        events.append(
            (
                "ray.init",
                kwargs.get("address"),
                os.environ.get("RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS"),
                os.environ.get("WORLD_SIZE"),
                os.environ.get("TORCH_TPU_TOPOLOGY"),
                os.environ.get("TPU_WORKER_HOSTNAMES"),
            )
        )

    monkeypatch.setattr(common.ray, "init", fake_ray_init)
    monkeypatch.setattr(common.ray, "cluster_resources", lambda: {"TPU": 8.0})

    actor_envs: list[dict[str, str]] = []

    class _Handle:
        def __getattr__(self, name):
            return SimpleNamespace(remote=lambda: name)

    class _FakeWorkerCls:
        def options(self, **kwargs):
            def _remote(rank, world_size, port, prefix, params):
                actor_envs.append(dict(kwargs["runtime_env"]["env_vars"]))
                return _Handle()

            return SimpleNamespace(remote=_remote)

    common.run_ray_workers(
        _FakeWorkerCls(), 1, "gs://b/ckpt", object(), run_method="go"
    )

    assert events == [("ray.init", "local", None, None, None, None)]
    assert "RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS" not in os.environ
    assert "WORLD_SIZE" not in os.environ
    assert len(actor_envs) == 1
    env0 = actor_envs[0]
    assert env0[child_env.CHILD_MARKER_ENV] == "1"
    assert env0[MODEL_CACHE_DIR_ENV] == cache_root()
    assert env0["TMPDIR"].startswith(str(tmp_path))
    for unexpected in (
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
    ):
        assert unexpected not in env0
    assert not any(k.startswith("TORCH_TPU_") for k in env0)


@pytest.mark.parametrize("kind", ["cuda", "tpu"])
def test_run_ray_workers_rejects_world_size_before_ray_init(monkeypatch, kind):
    monkeypatch.setattr(common.ray, "is_initialized", lambda: False)
    monkeypatch.setattr(accelerator, "device_kind", lambda: kind)
    monkeypatch.setattr(accelerator, "local_device_count", lambda: 4)
    monkeypatch.setattr(
        common.ray,
        "init",
        lambda **kw: pytest.fail("ray.init must not run when world_size exceeds count"),
    )
    with pytest.raises(ValueError, match="exceeds 4"):
        common.run_ray_workers(object(), 8, "gs://b/ckpt", object(), run_method="go")


@pytest.mark.parametrize("kind", ["cuda", "tpu"])
def test_run_ray_workers_fails_fast_when_ray_registers_too_few_devices(
    monkeypatch, kind
):
    """A rank Ray cannot place must raise, not wait out setup's 1800 s get."""
    name = "TPU" if kind == "tpu" else "GPU"
    monkeypatch.setattr(accelerator, "device_kind", lambda: kind)
    monkeypatch.setattr(accelerator, "local_device_count", lambda: 8)
    monkeypatch.setenv(child_env.CHILD_MARKER_ENV, "1")
    monkeypatch.setattr(common, "_init_isolated_ray", lambda ws: None)
    monkeypatch.setattr(
        common.ray, "cluster_resources", lambda: {"CPU": 224.0, name: 4.0}
    )

    class _NoActors:
        def options(self, **kwargs):
            pytest.fail("no actor may start when Ray cannot place every rank")

    with pytest.raises(accelerator.AcceleratorSetupError, match=f"registered 4 {name}"):
        common.run_ray_workers(_NoActors(), 8, "gs://b/ckpt", object(), run_method="go")


def test_isolated_ray_rejects_invalid_tpu_local_world_size(monkeypatch):
    monkeypatch.setattr(common.ray, "is_initialized", lambda: False)
    monkeypatch.setattr(accelerator, "device_kind", lambda: "tpu")
    monkeypatch.setattr(accelerator, "local_device_count", lambda: 8)
    monkeypatch.setattr(
        common.ray,
        "init",
        lambda **kw: pytest.fail("ray.init must not run for invalid TPU world_size"),
    )
    # TorchTPU builds no slice for 3, 5, 6 or 7 ranks per host: fail before ray.init.
    with pytest.raises(accelerator.AcceleratorSetupError, match="got 3"):
        common._init_isolated_ray(3)


@pytest.mark.parametrize(
    ("strategy", "moved"),
    [
        ("single", True),
        ("ddp", True),
        ("fsdp_sharded", False),
        ("fsdp_full", False),
        ("model_parallel_sharded", False),
    ],
)
def test_setup_model_moves_only_replicated_models_before_parallelizing(
    monkeypatch, strategy, moved
):
    events = []
    device = torch.device("cuda", 0)

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.probe = torch.nn.Linear(2, 2)

        def to(self, *args, **kwargs):
            events.append(("to", args))
            return self

    monkeypatch.setattr(common, "load_benchmark_model", lambda params: _Model())
    monkeypatch.setattr(
        common,
        "parallelize_model",
        lambda model, params, device_type: events.append(("parallelize", device_type))
        or model,
    )

    common.setup_model_and_optimizer(_make_params(strategy=strategy), device)
    expected = [("parallelize", "cuda")]
    if moved:
        expected.insert(0, ("to", (device,)))
    assert events == expected


def test_kill_actors_terminates_gracefully_then_force_kills(monkeypatch):
    """Graceful exit lets each actor's resource_tracker unlink its named
    semaphores (/dev/shm/sem.mp-*); ray.kill (SIGKILL) remains the fallback."""
    events = []

    class _Actor:
        def __init__(self, name):
            self.name = name
            self.__ray_terminate__ = SimpleNamespace(
                remote=lambda: events.append(("terminate", name)) or f"ref-{name}"
            )

    monkeypatch.setattr(common.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        common.ray,
        "wait",
        lambda refs, *, num_returns, timeout: events.append(
            ("wait", list(refs), num_returns, timeout)
        )
        or (list(refs), []),
    )
    monkeypatch.setattr(
        common.ray, "kill", lambda w, **kw: events.append(("kill", w.name, kw))
    )
    common.kill_actors([_Actor("a0"), _Actor("a1")])
    assert events == [
        ("terminate", "a0"),
        ("terminate", "a1"),
        ("wait", ["ref-a0", "ref-a1"], 2, common.ACTOR_EXIT_TIMEOUT_S),
        ("kill", "a0", {"no_restart": True}),
        ("kill", "a1", {"no_restart": True}),
    ]


def test_kill_actors_force_kills_when_graceful_exit_fails(monkeypatch):
    killed = []

    class _Hung:
        def __getattr__(self, name):
            raise RuntimeError("actor handle unusable")

    monkeypatch.setattr(common.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        common.ray,
        "wait",
        lambda *a, **kw: pytest.fail("nothing to wait for"),
    )
    monkeypatch.setattr(common.ray, "kill", lambda w, **kw: killed.append(kw))
    common.kill_actors([_Hung(), _Hung()])
    assert killed == [{"no_restart": True}] * 2


def test_worker_main_runs_op_and_shuts_down_ray(monkeypatch, tmp_path):
    from gcsfs.tests.perf.subsystembenchmarks.checkpointing.ray_pytorch import (
        _worker,
    )

    events = []
    monkeypatch.setattr(
        _worker,
        "run_ray_save",
        lambda prefix, params, *, tmp_root=None: events.append(
            ("save", prefix, tmp_root)
        )
        or [1.25],
    )
    monkeypatch.setattr(_worker, "shutdown_ray", lambda: events.append(("shutdown",)))

    spec_file = tmp_path / "spec.json"
    result_file = tmp_path / "result.json"
    run_root = str(tmp_path / "run_root")
    params = _make_params(world_size=2, rounds=1)
    spec_file.write_text(
        json.dumps(
            {
                "prefix": "gs://b/ckpt",
                "params": params.__dict__,
                "tmp_root": run_root,
            }
        ),
        encoding="utf-8",
    )

    _worker.main(
        [
            "--op",
            "save",
            "--spec-file",
            str(spec_file),
            "--result-file",
            str(result_file),
        ]
    )

    assert events == [("save", "gs://b/ckpt", run_root), ("shutdown",)]
    assert json.loads(result_file.read_text(encoding="utf-8")) == {"durations": [1.25]}


def test_worker_main_requires_result_file(monkeypatch, tmp_path):
    from gcsfs.tests.perf.subsystembenchmarks.checkpointing.ray_pytorch import (
        _worker,
    )

    monkeypatch.setattr(_worker, "run_ray_save", lambda *a, **k: [1.25])
    monkeypatch.setattr(_worker, "run_ray_load", lambda *a, **k: [1.25])
    monkeypatch.setattr(_worker, "shutdown_ray", lambda: None)

    spec_file = tmp_path / "spec.json"
    params = _make_params(world_size=2, rounds=1)
    spec_file.write_text(
        json.dumps({"prefix": "gs://b/ckpt", "params": params.__dict__}),
        encoding="utf-8",
    )

    for op in ("save", "load"):
        with pytest.raises(
            ValueError, match=r"--result-file is required for --op load/save"
        ):
            _worker.main(["--op", op, "--spec-file", str(spec_file)])


def test_staging_dir_lands_under_tmpdir_off_cpu(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    ram_dir = tmp_path / "ram"
    run_dir.mkdir()
    ram_dir.mkdir()
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cuda")
    monkeypatch.setenv("TMPDIR", str(run_dir))
    monkeypatch.setattr(
        common, "_ram_staging_root", lambda min_free_gb=50.0: str(ram_dir)
    )

    staged = common._get_staging_dir("x-")
    assert staged.startswith(str(run_dir) + os.sep)
    assert os.path.basename(staged).startswith("x-")


def test_staging_dir_keeps_ram_root_on_cpu_main_path(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    ram_dir = tmp_path / "ram"
    run_dir.mkdir()
    ram_dir.mkdir()
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cpu")
    monkeypatch.setenv("TMPDIR", str(run_dir))
    monkeypatch.setattr(
        common, "_ram_staging_root", lambda min_free_gb=50.0: str(ram_dir)
    )

    staged = common._get_staging_dir("x-")
    assert staged.startswith(str(ram_dir) + os.sep)
    assert os.path.basename(staged).startswith("x-")


def test_subprocess_worker_owns_and_removes_run_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "_ram_staging_root", lambda: str(tmp_path))
    recorded: dict[str, object] = {}

    def fake_run_subprocess(module, args, *, env=None):
        spec_file = args[args.index("--spec-file") + 1]
        with open(spec_file, encoding="utf-8") as f:
            spec = json.load(f)
        tmp_root = spec["tmp_root"]
        recorded["tmp_root"] = tmp_root
        recorded["env"] = env
        with open(os.path.join(tmp_root, "leaked.bin"), "wb") as f:
            f.write(b"stale")
        raise RuntimeError("Subprocess exited with status -6")

    monkeypatch.setattr(launcher, "run_subprocess", fake_run_subprocess)

    params = _make_params(world_size=2, rounds=1)
    with pytest.raises(RuntimeError, match="Subprocess exited with status -6"):
        common.run_subprocess_worker("save", "gs://b/ckpt", params, expect_result=True)

    tmp_root = recorded["tmp_root"]
    assert isinstance(tmp_root, str)
    assert os.path.dirname(tmp_root) == str(tmp_path)
    assert os.path.basename(tmp_root).startswith("ssb-ray-tmp-")
    assert os.path.exists(tmp_root) is False
    assert recorded["env"][MODEL_CACHE_DIR_ENV] == cache_root()


@pytest.mark.parametrize(
    "device_type,world_size,expected_broadcast",
    [("meta", 1, False), ("meta", 4, True), ("cpu", 1, True), ("cpu", 4, True)],
)
def test_load_full_state_dict_uses_weights_only_and_broadcast_matches_world_size(
    monkeypatch, device_type, world_size, expected_broadcast
):
    # Main's CPU path broadcasts from rank 0 even for one rank; accelerators skip it.
    seen_options = []
    fake_device = torch.device(device_type)

    monkeypatch.setattr(
        read_driver, "setup_distributed_env", lambda rank, ws, port: fake_device
    )
    monkeypatch.setattr(
        read_driver,
        "setup_model_and_optimizer",
        lambda params, dev=None: (object(), object()),
    )
    monkeypatch.setattr(
        read_driver,
        "resolve_storage",
        lambda prefix: (MagicMock(), MagicMock(), "b/ckpt"),
    )
    monkeypatch.setattr(
        read_driver.dist, "broadcast_object_list", lambda lst, src: None
    )
    monkeypatch.setattr(read_driver.dist, "barrier", lambda: None)
    monkeypatch.setattr(read_driver.dist, "destroy_process_group", lambda: None)
    load_kwargs = []
    monkeypatch.setattr(
        read_driver.torch,
        "load",
        lambda *a, **k: load_kwargs.append(k) or {"model": {}, "optimizer": {}},
    )
    monkeypatch.setattr(
        read_driver,
        "set_model_state_dict",
        lambda m, sd, *, options: seen_options.append(
            ("model", options.broadcast_from_rank0)
        ),
    )
    monkeypatch.setattr(
        read_driver,
        "set_optimizer_state_dict",
        lambda m, o, sd, *, options: seen_options.append(
            ("opt", options.broadcast_from_rank0)
        ),
    )
    monkeypatch.setattr(accelerator, "synchronize", lambda dev: None)

    class _FakeCkpt:
        def __init__(self, **kwargs):
            pass

        def as_directory(self):
            return contextlib.nullcontext("/tmp/fake")

    monkeypatch.setattr(read_driver.ray.train, "Checkpoint", _FakeCkpt)

    params = _make_params(
        strategy="single" if world_size == 1 else "ddp",
        world_size=world_size,
        rounds=1,
    )
    worker_cls = read_driver.RayCheckpointLoadWorker.__ray_metadata__.modified_class
    worker = worker_cls(0, world_size, 29502, "gs://b/ckpt", params)
    worker.setup()
    worker.load_rounds()

    assert seen_options == [
        ("model", expected_broadcast),
        ("opt", expected_broadcast),
    ]
    assert [k["weights_only"] for k in load_kwargs] == [True]


def test_load_and_save_rounds_synchronize_before_end(monkeypatch):
    events = []
    fake_device = torch.device("cuda", 0)

    monkeypatch.setattr(
        read_driver,
        "setup_distributed_env",
        lambda rank, ws, port: events.append(("setup_env", rank, ws, port))
        or fake_device,
    )
    monkeypatch.setattr(
        read_driver,
        "setup_model_and_optimizer",
        lambda params, dev=None: events.append(("setup_model", dev))
        or (object(), object()),
    )
    monkeypatch.setattr(
        read_driver,
        "resolve_storage",
        lambda prefix: (MagicMock(), MagicMock(), "b/ckpt"),
    )
    monkeypatch.setattr(
        read_driver.dist, "broadcast_object_list", lambda lst, src: None
    )
    monkeypatch.setattr(read_driver.dist, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(read_driver.dist, "destroy_process_group", lambda: None)
    monkeypatch.setattr(read_driver, "get_state_dict", lambda *a, **k: ({}, {}))
    monkeypatch.setattr(
        read_driver.dcp, "load", lambda *a, **k: events.append("dcp.load")
    )
    monkeypatch.setattr(
        read_driver, "set_state_dict", lambda *a, **k: events.append("set_state_dict")
    )
    monkeypatch.setattr(
        accelerator,
        "synchronize",
        lambda dev: events.append(("synchronize", dev)),
    )

    ticks = iter([10.0, 25.0])
    monkeypatch.setattr(
        read_driver.time,
        "perf_counter",
        lambda: events.append("perf_counter") or next(ticks),
    )

    class _FakeCkpt:
        def __init__(self, **kwargs):
            pass

        def as_directory(self):
            return contextlib.nullcontext("/tmp/fake")

    monkeypatch.setattr(read_driver.ray.train, "Checkpoint", _FakeCkpt)

    params = _make_params(strategy="fsdp_sharded", world_size=2, dp=2, rounds=1)
    worker_cls = read_driver.RayCheckpointLoadWorker.__ray_metadata__.modified_class
    worker = worker_cls(0, 2, 29500, "gs://b/ckpt", params)
    worker.setup()
    assert worker.device == fake_device

    durations = worker.load_rounds()
    assert durations == [(10.0, 25.0)]
    assert events == [
        ("setup_env", 0, 2, 29500),
        ("setup_model", fake_device),
        "barrier",
        "perf_counter",
        "dcp.load",
        "set_state_dict",
        ("synchronize", fake_device),
        "barrier",
        "perf_counter",
    ]

    # Save worker
    events.clear()
    monkeypatch.setattr(
        write_driver,
        "setup_distributed_env",
        lambda rank, ws, port: events.append(("setup_env", rank, ws, port))
        or fake_device,
    )
    monkeypatch.setattr(
        write_driver,
        "setup_model_and_optimizer",
        lambda params, dev=None: events.append(("setup_model", dev))
        or (object(), object()),
    )
    monkeypatch.setattr(
        write_driver,
        "resolve_storage",
        lambda prefix: (MagicMock(), MagicMock(), "b/ckpt"),
    )
    monkeypatch.setattr(
        write_driver,
        "stage_checkpoint_locally",
        lambda *a, **k: events.append("stage") and None,
    )
    monkeypatch.setattr(write_driver.dist, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(
        write_driver,
        "upload_checkpoint",
        lambda *a, **k: events.append("upload"),
    )
    monkeypatch.setattr(write_driver.dist, "destroy_process_group", lambda: None)

    ticks = iter([10.0, 25.0])
    monkeypatch.setattr(
        write_driver.time,
        "perf_counter",
        lambda: events.append("perf_counter") or next(ticks),
    )

    save_cls = write_driver.RayCheckpointSaveWorker.__ray_metadata__.modified_class
    save_worker = save_cls(0, 2, 29501, "gs://b/ckpt", params)
    save_worker.setup()
    assert save_worker.device == fake_device
    assert save_worker.save_rounds() == [(10.0, 25.0)]
    assert events == [
        ("setup_env", 0, 2, 29501),
        ("setup_model", fake_device),
        "stage",
        "barrier",
        "perf_counter",
        "upload",
        "perf_counter",
    ]


def test_setup_worker_teardown_does_not_mask_error(monkeypatch):
    class OriginalError(RuntimeError):
        pass

    destroyed: list[str] = []

    def fail_uninitialized_destroy():
        raise ValueError("Default process group has not been initialized")

    monkeypatch.setattr(read_driver.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(
        read_driver.dist, "destroy_process_group", fail_uninitialized_destroy
    )
    monkeypatch.setattr(
        read_driver,
        "setup_distributed_env",
        lambda rank, ws, port: (_ for _ in ()).throw(OriginalError("init failed")),
    )

    params = _make_params(strategy="fsdp_sharded", world_size=2, dp=2, rounds=1)
    setup_cls = read_driver.RayCheckpointSetupWorker.__ray_metadata__.modified_class
    setup_worker = setup_cls(0, 2, 29500, "gs://b/ckpt", params)
    with pytest.raises(OriginalError, match="init failed"):
        setup_worker.setup_and_save()

    # Load and save workers also guard teardown when process group is not initialized.
    load_cls = read_driver.RayCheckpointLoadWorker.__ray_metadata__.modified_class
    load_worker = load_cls(0, 2, 29500, "gs://b/ckpt", params)
    load_worker.destination_ckpt = "b/ckpt/model.ckpt"
    load_worker.arrow_fs = MagicMock()
    monkeypatch.setattr(
        read_driver.dist,
        "broadcast_object_list",
        lambda *a, **k: (_ for _ in ()).throw(OriginalError("load failed")),
    )
    with pytest.raises(OriginalError, match="load failed"):
        load_worker.load_rounds()

    monkeypatch.setattr(write_driver.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(
        write_driver.dist, "destroy_process_group", fail_uninitialized_destroy
    )
    monkeypatch.setattr(
        write_driver,
        "stage_checkpoint_locally",
        lambda *a, **k: (_ for _ in ()).throw(OriginalError("save failed")),
    )
    save_cls = write_driver.RayCheckpointSaveWorker.__ray_metadata__.modified_class
    save_worker = save_cls(0, 2, 29501, "gs://b/ckpt", params)
    save_worker.model = object()
    save_worker.optimizer = object()
    with pytest.raises(OriginalError, match="save failed"):
        save_worker.save_rounds()

    # When initialized, teardown still calls destroy_process_group().
    monkeypatch.setattr(read_driver.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        read_driver.dist,
        "destroy_process_group",
        lambda: destroyed.append("destroyed"),
    )
    with pytest.raises(OriginalError, match="init failed"):
        setup_worker.setup_and_save()
    assert destroyed == ["destroyed"]


@pytest.mark.parametrize(
    "actor_attr, mod",
    [
        ("RayCheckpointSetupWorker", read_driver),
        ("RayCheckpointLoadWorker", read_driver),
        ("RayCheckpointSaveWorker", write_driver),
    ],
)
def test_actors_accept_five_arg_signature_without_rank_env(actor_attr, mod):
    params = _make_params(strategy="fsdp_sharded", world_size=4, dp=4, rounds=1)
    worker_cls = getattr(mod, actor_attr).__ray_metadata__.modified_class
    worker = worker_cls(3, 4, 29555, "gs://b/ckpt", params)
    assert worker.rank == 3
    with pytest.raises(TypeError):
        worker_cls(3, 4, 29555, "gs://b/ckpt", params, {"RANK": "3"})
