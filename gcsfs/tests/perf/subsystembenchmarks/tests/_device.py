"""Shared device-selection helper for subsystem benchmark unit tests."""


def fake_device(monkeypatch, kind: str, count: int) -> None:
    """Select ``kind`` with ``count`` devices per node, as the GKE launcher would."""
    from gcsfs.tests.perf.subsystembenchmarks._common import accelerator

    monkeypatch.setenv(accelerator.DEVICE_ENV, kind)
    if kind == "cuda":
        import torch

        monkeypatch.setattr(torch.cuda, "device_count", lambda: count)
    elif kind == "tpu":
        monkeypatch.setenv(accelerator.DEVICES_PER_NODE_ENV, str(count))
