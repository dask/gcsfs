import socket

import pytest

from gcsfs.tests.perf.subsystembenchmarks._common import ports
from gcsfs.tests.perf.subsystembenchmarks._common.ports import (
    PORT_BLOCK_SIZE,
    _port_is_free,
    find_free_port,
)


@pytest.fixture
def port_block(monkeypatch):
    monkeypatch.setenv("GCSFS_SUBSYSTEM_PORT_BASE", "21000")
    busy = set()
    monkeypatch.setattr(ports, "_port_is_free", lambda port: port not in busy)
    return busy


def test_find_free_port_returns_the_first_port_of_the_block(port_block):
    assert find_free_port() == 21000


def test_find_free_port_skips_a_port_in_use(port_block):
    port_block.update({21000, 21001})
    assert find_free_port() == 21002


def test_find_free_port_reuses_a_port_once_it_is_released(port_block):
    # setup (a spawned process) and run (the parent) of one case may share a port.
    port_block.add(21000)
    assert find_free_port() == 21001
    port_block.discard(21000)
    assert find_free_port() == 21000


def test_find_free_port_stays_inside_the_block(port_block):
    last = 21000 + PORT_BLOCK_SIZE - 1
    port_block.update(range(21000, last))
    assert find_free_port() == last


def test_find_free_port_fails_when_the_block_is_exhausted(port_block, monkeypatch):
    monkeypatch.setattr(ports, "_port_is_free", lambda port: False)
    with pytest.raises(RuntimeError, match="21000"):
        find_free_port()


def test_port_is_free_detects_a_bound_socket():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("", 0))
        busy.listen()
        assert not _port_is_free(busy.getsockname()[1])


@pytest.mark.skipif(not socket.has_ipv6, reason="needs IPv6")
def test_port_is_free_detects_a_dual_stack_listener():
    # torch's TCPStore listens on [::]:port with IPV6_V6ONLY off.
    try:
        busy = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    except OSError:
        pytest.skip("IPv6 sockets unavailable")
    with busy:
        busy.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        busy.bind(("::", 0))
        busy.listen()
        assert not _port_is_free(busy.getsockname()[1])


def test_find_free_port_without_a_block_asks_the_os(monkeypatch):
    monkeypatch.delenv("GCSFS_SUBSYSTEM_PORT_BASE", raising=False)
    assert 0 < find_free_port() < 65536


def test_dist_reexports_port_helpers():
    from gcsfs.tests.perf.subsystembenchmarks.checkpointing import _dist

    assert _dist.find_free_port is ports.find_free_port
    assert _dist._port_is_free is ports._port_is_free
    assert _dist.PORT_BLOCK_SIZE == ports.PORT_BLOCK_SIZE
