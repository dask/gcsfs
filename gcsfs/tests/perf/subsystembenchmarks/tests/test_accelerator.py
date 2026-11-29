import importlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from gcsfs.tests.perf.subsystembenchmarks._common import accelerator, child_env


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    accelerator.reset_cache()
    for key in (
        accelerator.DEVICE_ENV,
        accelerator._PROBED_ACCELERATOR_ENV,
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
    yield
    accelerator.reset_cache()


def test_cpu_device_skips_subprocess_probe(monkeypatch):
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cpu")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: pytest.fail("CPU mode must not spawn probe subprocess"),
    )

    assert accelerator.device_kind() == "cpu"
    assert accelerator.accelerator_type() == "cpu"
    assert accelerator.local_device_count() == 16
    assert accelerator.model_name() == "none"
    assert accelerator.process_group_backend() == "gloo"
    assert accelerator.backend_name() == "gloo"


def test_auto_trusts_torch_accelerator_strictly(monkeypatch):
    cases = [
        ("cpu", 0, "none", "cpu", 16, "none", "gloo", "gloo", "gloo"),
        ("cuda", 8, "NVIDIA H200", "gpu", 8, "NVIDIA H200", "nccl", "nccl", None),
        ("tpu", 8, "", "tpu", 8, "tpu", "gloo", "tpu_dist", "tpu_dist"),
    ]
    for kind, count, model, accel_type, exp_count, exp_model, b1, b8, pg8 in cases:
        accelerator.reset_cache()
        monkeypatch.setattr(
            accelerator,
            "_probe_accelerator",
            lambda k=kind, c=count, m=model: (k, c, m),
        )
        assert accelerator.device_kind() == kind
        assert accelerator.accelerator_type() == accel_type
        assert accelerator.local_device_count() == exp_count
        assert accelerator.model_name() == exp_model
        assert accelerator.backend_name(world_size=1) == b1
        assert accelerator.backend_name(world_size=8) == b8
        assert accelerator.process_group_backend(world_size=8) == (
            pg8 or "cpu:gloo,cuda:nccl"
        )


@pytest.mark.parametrize(
    "requested, probe_result",
    [
        ("cuda", ("cpu", 0, "none")),
        ("cuda", ("cuda", 0, "none")),
        ("cuda", ("tpu", 8, "tpu7x")),
        ("tpu", ("cpu", 0, "none")),
        ("tpu", ("tpu", 0, "tpu")),
        ("tpu", ("cuda", 8, "NVIDIA H200")),
    ],
)
def test_explicit_cuda_or_tpu_fails_fast_when_unavailable_or_zero(
    monkeypatch, requested, probe_result
):
    monkeypatch.setenv(accelerator.DEVICE_ENV, requested)
    monkeypatch.setattr(accelerator, "_probe_accelerator", lambda: probe_result)

    with pytest.raises(accelerator.AcceleratorSetupError):
        accelerator.device_kind()


def test_probe_subprocess_strips_torch_device_backend_autoload(monkeypatch):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "stale-topo")
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env")
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="libtpu log line\n"
            + json.dumps({"kind": "tpu", "count": 8, "name": ""})
            + "\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = accelerator._probe_accelerator()
    assert result == ("tpu", 8, "")
    assert "TORCH_DEVICE_BACKEND_AUTOLOAD" not in captured["env"]
    assert "TORCH_TPU_TOPOLOGY" not in captured["env"]
    assert os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"


@pytest.mark.parametrize(
    "error",
    [
        subprocess.CalledProcessError(
            1, ["python"], stderr="AttributeError: module 'torch' has no attribute"
        ),
        subprocess.TimeoutExpired(["python"], 60, stderr=b"libtpu: TPU in use"),
    ],
)
def test_probe_failure_raises_setup_error_with_stderr_tail(monkeypatch, error):
    def fake_run(cmd, **kwargs):
        raise error

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(accelerator.AcceleratorSetupError) as excinfo:
        accelerator._probe_accelerator()
    stderr = error.stderr
    if isinstance(stderr, bytes):
        stderr = stderr.decode()
    assert stderr in str(excinfo.value)


def test_forwarded_probe_is_used_without_subprocess(monkeypatch):
    monkeypatch.setenv(
        accelerator._PROBED_ACCELERATOR_ENV,
        json.dumps({"kind": "cuda", "count": 2, "name": "NVIDIA L4"}),
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: pytest.fail("forwarded probe must not spawn subprocess"),
    )

    assert accelerator._probe_accelerator() == ("cuda", 2, "NVIDIA L4")

    for bad in (json.dumps({"kind": "xla", "count": 2, "name": ""}), "not json"):
        monkeypatch.setenv(accelerator._PROBED_ACCELERATOR_ENV, bad)
        with pytest.raises(accelerator.AcceleratorSetupError, match="invalid"):
            accelerator._probe_accelerator()


@pytest.mark.timeout(120)
def test_real_probe_reports_a_supported_kind():
    pytest.importorskip("torch")

    kind, count, name = accelerator._probe_accelerator()

    assert kind in ("cpu", "cuda", "tpu")
    assert (count == 0) == (kind == "cpu")
    assert isinstance(name, str)


def test_tpu_model_name_reads_env_vars_in_order(monkeypatch):
    monkeypatch.setattr(accelerator, "_probe_accelerator", lambda: ("tpu", 8, ""))

    assert accelerator.model_name() == "tpu"

    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "v6e-8")
    assert accelerator.model_name() == "v6e-8"

    monkeypatch.setenv(accelerator.ACCELERATOR_MODEL_ENV, "tpu7x")
    assert accelerator.model_name() == "tpu7x"


def test_ray_resources_floors_gpu_fraction_with_integer_scale(monkeypatch):
    monkeypatch.setattr(accelerator, "_probe_accelerator", lambda: ("cuda", 2, "H200"))
    res = accelerator.ray_resources(3)
    assert res == {"num_gpus": 0.6666}
    assert 3 * res["num_gpus"] <= 2

    accelerator.reset_cache()
    monkeypatch.setattr(accelerator, "_probe_accelerator", lambda: ("cuda", 4, "H200"))
    assert accelerator.ray_resources(2) == {"num_gpus": 1.0}

    accelerator.reset_cache()
    monkeypatch.setattr(accelerator, "_probe_accelerator", lambda: ("tpu", 4, "v6e"))
    assert accelerator.ray_resources(4) == {"resources": {"TPU": 1.0}}
    with pytest.raises(ValueError, match="exceeds"):
        accelerator.ray_resources(5)


def test_bind_rank_never_writes_env(monkeypatch):
    monkeypatch.setattr(accelerator, "_probe_accelerator", lambda: ("tpu", 4, "v6e"))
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
    probe = ("cuda", 4, "H200") if kind == "cuda" else ("tpu", 4, "v6e")
    monkeypatch.setattr(accelerator, "_probe_accelerator", lambda: probe)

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
    monkeypatch.setattr(accelerator, "_probe_accelerator", lambda: ("tpu", 4, "v6e"))
    with accelerator.loader_worker_env():
        assert os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert "TORCH_DEVICE_BACKEND_AUTOLOAD" not in os.environ

    # On TPU with previous value -> sets "0", then restores previous value.
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "1")
    with accelerator.loader_worker_env():
        assert os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "1"

    # On CPU and CUDA -> no-op.
    for probe_res in (("cpu", 0, "none"), ("cuda", 4, "H200")):
        accelerator.reset_cache()
        monkeypatch.setattr(accelerator, "_probe_accelerator", lambda r=probe_res: r)
        monkeypatch.delenv("TORCH_DEVICE_BACKEND_AUTOLOAD", raising=False)
        with accelerator.loader_worker_env():
            assert "TORCH_DEVICE_BACKEND_AUTOLOAD" not in os.environ


@pytest.mark.parametrize("raw_val", ["", "   "])
def test_empty_device_env_treated_as_auto(monkeypatch, raw_val):
    monkeypatch.setenv(accelerator.DEVICE_ENV, raw_val)
    monkeypatch.setattr(accelerator, "_probe_accelerator", lambda: ("cuda", 4, "H200"))

    assert accelerator.device_kind() == "cuda"


def test_bind_rank_cuda_uses_torch_cuda_device_count_directly(monkeypatch):
    monkeypatch.setattr(accelerator, "_probe_accelerator", lambda: ("cuda", 4, "H200"))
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
