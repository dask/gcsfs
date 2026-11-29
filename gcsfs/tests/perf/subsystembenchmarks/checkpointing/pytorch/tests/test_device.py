import pytest
import torch

from gcsfs.tests.perf.subsystembenchmarks._common import accelerator
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch.device import (
    DEVICE_ENV,
    backend_for,
    rank_device,
    run_device,
)


@pytest.mark.parametrize(
    "device,probe",
    [
        ("cpu", ("cpu", 0, "")),
        ("cuda", ("cuda", 4, "NVIDIA H200")),
        ("tpu", ("tpu", 4, "")),
    ],
)
def test_run_device_accepts_known_devices(monkeypatch, device, probe):
    monkeypatch.setenv(DEVICE_ENV, device)
    monkeypatch.setattr(accelerator, "_probe_accelerator", lambda: probe)
    accelerator.reset_cache()
    assert run_device() == device


@pytest.mark.parametrize("kind", ["cpu", "cuda", "tpu"])
def test_run_device_auto_resolves_via_accelerator(monkeypatch, kind):
    monkeypatch.setenv(DEVICE_ENV, "auto")
    monkeypatch.setattr(accelerator, "device_kind", lambda: kind)
    assert run_device() == kind


def test_run_device_rejects_unknown(monkeypatch):
    monkeypatch.setenv(DEVICE_ENV, "xpu")
    with pytest.raises(ValueError, match="xpu"):
        run_device()


@pytest.mark.parametrize("raw_env", [None, "", "   ", "auto"])
@pytest.mark.parametrize(
    "probe,expected",
    [
        (("cpu", 0, ""), "cpu"),
        (("cuda", 4, "NVIDIA H200"), "cuda"),
        (("tpu", 4, ""), "tpu"),
    ],
)
def test_run_device_matches_device_kind(monkeypatch, raw_env, probe, expected):
    if raw_env is None:
        monkeypatch.delenv(DEVICE_ENV, raising=False)
    else:
        monkeypatch.setenv(DEVICE_ENV, raw_env)
    monkeypatch.setattr(accelerator, "_probe_accelerator", lambda: probe)
    accelerator.reset_cache()

    assert run_device() == accelerator.device_kind() == expected


def test_run_device_rejects_unavailable_explicit_device(monkeypatch):
    monkeypatch.setenv(DEVICE_ENV, "cuda")
    monkeypatch.setattr(accelerator, "_probe_accelerator", lambda: ("cpu", 0, ""))
    accelerator.reset_cache()

    with pytest.raises(accelerator.AcceleratorSetupError):
        run_device()


def test_backend_for():
    assert backend_for("cpu") == "gloo"
    assert backend_for("cuda") == "cpu:gloo,cuda:nccl"
    assert backend_for("tpu") == "tpu_dist"
    with pytest.raises(ValueError, match="xpu"):
        backend_for("xpu")


def test_rank_device(monkeypatch):
    seen = []
    monkeypatch.setattr(torch.cuda, "set_device", seen.append)

    assert rank_device("cpu", 3) == torch.device("cpu")
    assert seen == []

    assert rank_device("cuda", 3) == torch.device("cuda", 3)
    assert seen == [3]

    with pytest.raises(ValueError, match="xpu"):
        rank_device("xpu", 0)
