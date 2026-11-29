"""Shared fixtures for benchmark infrastructure and performance tests."""

import os
import sys

import pytest

_ACCELERATOR_MODULE = "gcsfs.tests.perf.subsystembenchmarks._common.accelerator"


def _reset_accelerator_cache() -> None:
    """Clear accelerator probe caches if the module has been imported."""
    accelerator = sys.modules.get(_ACCELERATOR_MODULE)
    if accelerator is not None:
        accelerator.reset_cache()


@pytest.fixture(autouse=True)
def _isolate_process_env():
    """Snapshot and restore ``os.environ`` and accelerator caches around each test."""
    snapshot = dict(os.environ)
    _reset_accelerator_cache()
    try:
        yield
    finally:
        for key in list(os.environ):
            if key not in snapshot:
                del os.environ[key]
        for key, value in snapshot.items():
            if os.environ.get(key) != value:
                os.environ[key] = value
        _reset_accelerator_cache()
