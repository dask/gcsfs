from __future__ import annotations

from typing import TYPE_CHECKING

from gcsfs.tests.perf.subsystembenchmarks._common import accelerator

if TYPE_CHECKING:
    import torch

DEVICE_ENV = accelerator.DEVICE_ENV
_DEVICES = ("cpu", "cuda", "tpu")


def _validate_device(device: str) -> str:
    if device not in _DEVICES:
        raise ValueError(f"Unsupported device {device!r}; expected one of {_DEVICES}")
    return device


def run_device() -> str:
    """Return the active execution device kind."""
    return accelerator.device_kind()


def backend_for(device: str) -> str:
    _validate_device(device)
    if device == "cpu":
        return "gloo"
    if device == "tpu":
        return "tpu_dist"
    return "cpu:gloo,cuda:nccl"


def rank_device(device: str, local_rank: int) -> torch.device:
    import torch

    _validate_device(device)
    if device == "cpu":
        return torch.device("cpu")
    if device == "tpu":
        return torch.device("tpu")
    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank)
