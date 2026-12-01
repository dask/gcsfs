import importlib
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from gcsfs.tests.perf.subsystembenchmarks._common import accelerator, child_env


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in (
        accelerator.DEVICE_ENV,
        accelerator.DEVICES_PER_NODE_ENV,
        accelerator.ACCELERATOR_MODEL_ENV,
        accelerator.CHILD_MARKER_ENV,
        "TPU_ACCELERATOR_TYPE",
        "TORCH_DEVICE_BACKEND_AUTOLOAD",
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "TORCH_TPU_DEVICES_PER_HOST",
    ):
        monkeypatch.delenv(key, raising=False)


def _fake_torch_with_cuda_count(monkeypatch, count):
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(device_count=lambda: count)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)


@pytest.mark.parametrize("raw", [None, "", "   ", "cpu"])
def test_device_defaults_to_cpu_without_probing(monkeypatch, raw):
    if raw is not None:
        monkeypatch.setenv(accelerator.DEVICE_ENV, raw)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: pytest.fail("device selection must not spawn a probe"),
    )
    # torch must not even be imported to answer CPU questions.
    monkeypatch.setitem(sys.modules, "torch", None)

    assert accelerator.device_kind() == "cpu"
    assert accelerator.accelerator_type() == "cpu"
    assert accelerator.local_device_count() == accelerator.CPU_MAX_RANKS == 16
    assert accelerator.model_name() == "none"
    assert accelerator.backend_name() == "gloo"
    assert accelerator.process_group_backend() == "gloo"
    assert accelerator.ray_resources(64) == {}


@pytest.mark.parametrize("raw", ["auto", "gpu", "xpu"])
def test_device_rejects_unknown_kinds(monkeypatch, raw):
    monkeypatch.setenv(accelerator.DEVICE_ENV, raw)
    with pytest.raises(ValueError, match=raw):
        accelerator.device_kind()


def test_probe_machinery_is_gone():
    assert accelerator.DEVICES == ("cpu", "cuda", "tpu")
    for name in (
        "_probe_accelerator",
        "_cached_probe",
        "_resolve_device_kind",
        "reset_cache",
        "child_probe_env",
        "_PROBED_ACCELERATOR_ENV",
        "RAY_RESOURCE_SCALE",
    ):
        assert not hasattr(accelerator, name), name


@pytest.mark.parametrize("kind", ["cpu", "cuda", "tpu"])
def test_devices_per_node_env_wins_for_every_kind(monkeypatch, kind):
    monkeypatch.setenv(accelerator.DEVICE_ENV, kind)
    monkeypatch.setenv(accelerator.DEVICES_PER_NODE_ENV, "8")
    monkeypatch.setitem(sys.modules, "torch", None)

    assert accelerator.local_device_count() == 8


def test_devices_per_node_env_must_be_positive_int(monkeypatch):
    monkeypatch.setenv(accelerator.DEVICES_PER_NODE_ENV, "0")
    with pytest.raises(ValueError, match=accelerator.DEVICES_PER_NODE_ENV):
        accelerator.local_device_count()


def test_cuda_count_falls_back_to_torch_cuda_device_count(monkeypatch):
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cuda")
    _fake_torch_with_cuda_count(monkeypatch, 4)
    assert accelerator.local_device_count() == 4

    _fake_torch_with_cuda_count(monkeypatch, 0)
    with pytest.raises(accelerator.AcceleratorSetupError, match="0 devices"):
        accelerator.local_device_count()


def test_tpu_count_requires_explicit_devices_per_node(monkeypatch):
    monkeypatch.setenv(accelerator.DEVICE_ENV, "tpu")
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(accelerator.AcceleratorSetupError, match="--devices-per-node"):
        accelerator.local_device_count()


@pytest.mark.parametrize(
    "kind, model_env, expected",
    [
        ("cpu", None, "none"),
        ("cpu", "NVIDIA H200", "none"),
        ("cuda", None, "cuda"),
        ("cuda", "NVIDIA H200", "NVIDIA H200"),
        ("tpu", None, "tpu"),
        ("tpu", " tpu7x ", "tpu7x"),
    ],
)
def test_model_name_comes_from_env_or_kind(monkeypatch, kind, model_env, expected):
    monkeypatch.setenv(accelerator.DEVICE_ENV, kind)
    # GKE's TPU_ACCELERATOR_TYPE is not consulted.
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "tpu7x-16")
    if model_env is not None:
        monkeypatch.setenv(accelerator.ACCELERATOR_MODEL_ENV, model_env)

    assert accelerator.model_name() == expected


@pytest.mark.parametrize(
    "kind, label, b1, b8",
    [
        ("cpu", "cpu", "gloo", "gloo"),
        ("cuda", "gpu", "nccl", "nccl"),
        ("tpu", "tpu", "gloo", "tpu_dist"),
    ],
)
def test_labels_and_backend_names(monkeypatch, kind, label, b1, b8):
    monkeypatch.setenv(accelerator.DEVICE_ENV, kind)

    assert accelerator.accelerator_type() == label
    assert accelerator.backend_name(world_size=1) == b1
    assert accelerator.backend_name(world_size=8) == b8
    assert accelerator.backend_name() == b8


@pytest.mark.parametrize(
    "kind, world_size, expected",
    [
        ("cpu", 8, "gloo"),
        ("cuda", 1, "cpu:gloo,cuda:nccl"),
        ("cuda", 8, "cpu:gloo,cuda:nccl"),
        ("tpu", 1, "gloo"),
        ("tpu", 8, "cpu:gloo,tpu:tpu_dist"),
    ],
)
def test_process_group_backend_keeps_gloo_for_cpu_collectives(
    monkeypatch, kind, world_size, expected
):
    monkeypatch.setenv(accelerator.DEVICE_ENV, kind)
    assert accelerator.process_group_backend(world_size) == expected


@pytest.mark.parametrize("nproc", [1, 2, 4, 8])
def test_check_tpu_local_world_size_accepts_slice_shapes(nproc):
    accelerator.check_tpu_local_world_size(nproc)


@pytest.mark.parametrize("nproc", [0, 3, 5, 6, 7, 16])
def test_check_tpu_local_world_size_rejects_other_counts(nproc):
    with pytest.raises(accelerator.AcceleratorSetupError, match="1, 2, 4, 8"):
        accelerator.check_tpu_local_world_size(nproc)


def test_ray_resources_gives_each_accelerator_task_one_device(monkeypatch):
    monkeypatch.setenv(accelerator.DEVICES_PER_NODE_ENV, "8")

    monkeypatch.setenv(accelerator.DEVICE_ENV, "cuda")
    assert accelerator.ray_resources(1) == {"num_gpus": 1}
    assert accelerator.ray_resources(8) == {"num_gpus": 1}
    with pytest.raises(ValueError, match="exceeds 8 cuda devices"):
        accelerator.ray_resources(9)

    monkeypatch.setenv(accelerator.DEVICE_ENV, "tpu")
    assert accelerator.ray_resources(8) == {"resources": {"TPU": 1}}
    with pytest.raises(ValueError, match="exceeds 8 tpu devices"):
        accelerator.ray_resources(9)

    with pytest.raises(ValueError, match="positive"):
        accelerator.ray_resources(0)


@pytest.mark.parametrize("kind, name", [("cuda", "GPU"), ("tpu", "TPU")])
def test_check_ray_capacity_fails_fast_when_ray_registers_too_few(
    monkeypatch, kind, name
):
    monkeypatch.setenv(accelerator.DEVICES_PER_NODE_ENV, "8")
    monkeypatch.setenv(accelerator.DEVICE_ENV, kind)

    accelerator.check_ray_capacity({name: 8.0, "CPU": 224.0}, 8)
    accelerator.check_ray_capacity({name: 4.0}, 4)
    # One TPU device node per chip (or failed detection) registers fewer
    # devices than TensorCore ranks: raise instead of leaving actors pending.
    with pytest.raises(
        accelerator.AcceleratorSetupError, match=rf"registered 4 {name} .* 8 ranks"
    ):
        accelerator.check_ray_capacity({name: 4.0}, 8)
    with pytest.raises(
        accelerator.AcceleratorSetupError, match=rf"registered 0 {name}"
    ):
        accelerator.check_ray_capacity({"CPU": 224.0}, 1)


def test_check_ray_capacity_is_a_no_op_on_cpu(monkeypatch):
    monkeypatch.delenv(accelerator.DEVICE_ENV, raising=False)
    accelerator.check_ray_capacity({}, 16)


def test_bind_rank_never_writes_env(monkeypatch):
    monkeypatch.setenv(accelerator.DEVICE_ENV, "tpu")
    monkeypatch.setenv(accelerator.CHILD_MARKER_ENV, "1")

    warmups: list[object] = []
    fake_torch = types.SimpleNamespace(
        device=lambda kind, idx=None: types.SimpleNamespace(type=kind, index=idx),
        zeros=lambda *a, **kw: warmups.append(kw.get("device")),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    # Case 1: rank env vars unset -> bind_rank stays strictly read-only.
    before = dict(os.environ)
    dev = accelerator.bind_rank(2)
    assert dev.type == "tpu"
    assert dict(os.environ) == before
    assert warmups == [dev]

    # Case 2: torchrun already set RANK/LOCAL_RANK/WORLD_SIZE -> untouched.
    monkeypatch.setenv("RANK", "7")
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "8")
    before = dict(os.environ)
    dev = accelerator.bind_rank(1)
    assert dev.type == "tpu"
    assert dict(os.environ) == before
    assert warmups[-1] == dev

    # Legacy rank/world_size kwargs are no longer accepted.
    with pytest.raises(TypeError):
        accelerator.bind_rank(1, global_rank=1)
    with pytest.raises(TypeError):
        accelerator.bind_rank(1, world_size=4)


@pytest.mark.parametrize("kind", ["cuda", "tpu"])
def test_bind_rank_refuses_non_cpu_in_parent(monkeypatch, kind):
    monkeypatch.setenv(accelerator.DEVICE_ENV, kind)

    # Guard must fire before `import torch` when marker is absent or not "1".
    monkeypatch.setitem(sys.modules, "torch", None)
    for marker in (None, "", "0"):
        if marker is None:
            monkeypatch.delenv(accelerator.CHILD_MARKER_ENV, raising=False)
        else:
            monkeypatch.setenv(accelerator.CHILD_MARKER_ENV, marker)
        with pytest.raises(
            accelerator.AcceleratorSetupError,
            match="bind_rank called in the benchmark parent; route this phase through launcher",
        ):
            accelerator.bind_rank(0)

    # With marker == "1", child binding succeeds.
    set_devices: list[int] = []
    warmups: list[object] = []
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            device_count=lambda: 4,
            set_device=lambda idx: set_devices.append(idx),
        ),
        device=lambda dev_kind, idx=None: types.SimpleNamespace(
            type=dev_kind, index=idx
        ),
        zeros=lambda *a, **kw: warmups.append(kw.get("device")),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setenv(accelerator.CHILD_MARKER_ENV, "1")

    dev = accelerator.bind_rank(1)
    assert dev.type == kind
    assert warmups == [dev]
    if kind == "cuda":
        assert dev.index == 1
        assert set_devices == [1]


def test_bind_rank_cpu_allowed_in_parent(monkeypatch):
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cpu")
    monkeypatch.delenv(accelerator.CHILD_MARKER_ENV, raising=False)
    fake_torch = types.SimpleNamespace(
        device=lambda kind, idx=None: types.SimpleNamespace(type=kind, index=idx),
        zeros=lambda *a, **kw: pytest.fail("CPU bind_rank must not allocate tensors"),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    before = dict(os.environ)
    dev = accelerator.bind_rank(0)
    assert dev.type == "cpu"
    assert dict(os.environ) == before


def test_run_import_disables_torch_autoload(monkeypatch):
    from gcsfs.tests.perf.subsystembenchmarks import run

    monkeypatch.delenv("TORCH_DEVICE_BACKEND_AUTOLOAD", raising=False)
    importlib.reload(run)
    assert os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"

    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "1")
    importlib.reload(run)
    assert os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"


@pytest.mark.parametrize("initial", [None, "1"])
def test_conftest_import_disables_torch_autoload_without_importing_torch(initial):
    repo_root = Path(__file__).resolve().parents[5]
    expected_conftest = (
        repo_root / "gcsfs" / "tests" / "perf" / "subsystembenchmarks" / "conftest.py"
    ).resolve()
    env = dict(os.environ)
    if initial is None:
        env.pop("TORCH_DEVICE_BACKEND_AUTOLOAD", None)
    else:
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = initial
    existing_pypath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pypath}"
        if existing_pypath
        else str(repo_root)
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, pathlib, sys; "
            "import gcsfs.tests.perf.subsystembenchmarks.conftest as ssb_conftest; "
            "got = pathlib.Path(ssb_conftest.__file__).resolve(); "
            "want = pathlib.Path(sys.argv[1]).resolve(); "
            "assert got == want, f'imported wrong conftest: {got} != {want}'; "
            "assert os.environ.get('TORCH_DEVICE_BACKEND_AUTOLOAD') == '0', "
            "os.environ.get('TORCH_DEVICE_BACKEND_AUTOLOAD'); "
            "assert 'torch' not in sys.modules, 'conftest imported torch'; "
            "assert 'torch_tpu' not in sys.modules, 'conftest imported torch_tpu'",
            str(expected_conftest),
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_child_marker_env_is_single_source_of_truth():
    assert accelerator.CHILD_MARKER_ENV == "_GCSFS_SUBSYSTEM_CHILD"
    assert child_env.CHILD_MARKER_ENV is accelerator.CHILD_MARKER_ENV


def test_loader_worker_env_toggles_autoload_on_tpu_only(monkeypatch):
    # On TPU with var unset -> sets "0", then unsets on exit.
    monkeypatch.setenv(accelerator.DEVICE_ENV, "tpu")
    with accelerator.loader_worker_env():
        assert os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert "TORCH_DEVICE_BACKEND_AUTOLOAD" not in os.environ

    # On TPU with previous value -> sets "0", then restores previous value.
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "1")
    with accelerator.loader_worker_env():
        assert os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "1"

    # On CPU and CUDA -> no-op.
    for kind in ("cpu", "cuda"):
        monkeypatch.setenv(accelerator.DEVICE_ENV, kind)
        monkeypatch.delenv("TORCH_DEVICE_BACKEND_AUTOLOAD", raising=False)
        with accelerator.loader_worker_env():
            assert "TORCH_DEVICE_BACKEND_AUTOLOAD" not in os.environ


def test_bind_rank_cuda_uses_torch_cuda_device_count_directly(monkeypatch):
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cuda")
    monkeypatch.setenv(accelerator.CHILD_MARKER_ENV, "1")
    monkeypatch.setattr(
        accelerator,
        "local_device_count",
        lambda: pytest.fail("bind_rank on CUDA must use torch.cuda.device_count()"),
    )

    set_devices: list[int] = []
    fake_cuda = types.SimpleNamespace(
        device_count=lambda: 4,
        set_device=lambda idx: set_devices.append(idx),
    )
    fake_torch = types.SimpleNamespace(
        cuda=fake_cuda,
        device=lambda kind, idx=None: types.SimpleNamespace(type=kind, index=idx),
        zeros=lambda *a, **kw: None,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    dev = accelerator.bind_rank(5)
    assert dev.type == "cuda"
    assert dev.index == 1
    assert set_devices == [1]
