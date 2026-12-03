"""Shared fixtures for checkpointing benchmark infrastructure tests."""

import pytest

from gcsfs.tests.perf.subsystembenchmarks._common import accelerator, nodes
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.model_staging import (
    MODEL_CACHE_DIR_ENV,
)


@pytest.fixture(scope="session", autouse=True)
def _isolated_model_cache(request, tmp_path_factory):
    """Redirect model staging cache out of ``$HOME`` during infra unit tests."""
    if request.config.getoption("--run-benchmarks", default=False):
        yield
        return
    cache_dir = str(tmp_path_factory.mktemp("ssb_model_cache"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(MODEL_CACHE_DIR_ENV, cache_dir)
        yield


@pytest.fixture(autouse=True)
def _pin_cpu_device(request, monkeypatch):
    """Keep CPU unit tests isolated on dev machines with GPUs, TPUs, or multi-node env."""
    if request.config.getoption("--run-benchmarks", default=False):
        return
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cpu")
    monkeypatch.delenv(nodes.NODES_ENV, raising=False)
