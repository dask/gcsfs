"""Shared hooks for benchmark infrastructure and performance tests."""

import os

import pytest

_ENV_GUARD_ATTR = "_perf_env_guard_installed"


def _restore_env(snapshot: dict[str, str]) -> None:
    for key in list(os.environ):
        if key not in snapshot:
            del os.environ[key]
    for key, value in snapshot.items():
        if os.environ.get(key) != value:
            os.environ[key] = value


def _install_env_guard(item: pytest.Item) -> None:
    if getattr(item, _ENV_GUARD_ATTR, False):
        return
    setattr(item, _ENV_GUARD_ATTR, True)
    snapshot = dict(os.environ)
    item.addfinalizer(lambda: _restore_env(snapshot))


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_fixture_setup(fixturedef, request):
    """Snapshot ``os.environ`` before the first function-scoped fixture sets up.

    Registering the restore finalizer before any function-scoped fixture means
    pytest's LIFO teardown runs it *after* every function-scoped fixture
    finalizer (including ``monkeypatch``) and *before* class/module/session
    finalizers. Skipped under ``--run-benchmarks``.
    """
    if (
        not request.config.getoption("--run-benchmarks", default=False)
        and fixturedef.scope == "function"
    ):
        _install_env_guard(request.node)
    yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_setup(item):
    """Fallback env guard for tests that use no function-scoped fixtures.

    Only after a successful setup: a test skipped (or failed) in setup is no
    longer on the setup stack, so it cannot take a finalizer, and never ran.
    """
    outcome = yield
    if outcome.excinfo is None and not item.config.getoption(
        "--run-benchmarks", default=False
    ):
        _install_env_guard(item)
