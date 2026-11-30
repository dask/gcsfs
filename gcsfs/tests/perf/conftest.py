"""Shared fixtures for benchmark infrastructure and performance tests."""

import os

import pytest


@pytest.fixture(autouse=True)
def _isolate_process_env(request):
    """Snapshot and restore ``os.environ`` around each infrastructure unit test.

    Real benchmark sessions (``--run-benchmarks``) keep main's process env across
    cases: state such as a module-scoped Ray cluster's env must persist.
    """
    if request.config.getoption("--run-benchmarks", default=False):
        yield
        return
    snapshot = dict(os.environ)
    try:
        yield
    finally:
        for key in list(os.environ):
            if key not in snapshot:
                del os.environ[key]
        for key, value in snapshot.items():
            if os.environ.get(key) != value:
                os.environ[key] = value
