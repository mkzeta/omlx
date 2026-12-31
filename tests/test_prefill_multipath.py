# SPDX-License-Identifier: Apache-2.0
"""Multipath transport of the prefill data channel: link choice, frame
reordering, join handshake and failure handling, plus the Thunderbolt pair
discovery they build on. Runs without MLX: only the framing and the pure
selection logic, over loopback sockets."""

from __future__ import annotations

import dataclasses
import ipaddress
import socket
import sys
import threading
import time
import types

import numpy as np
import pytest

# wire.py imports mlx.core for its array helpers; the framing itself does not
# need it, and this suite runs where MLX does not exist.
if "mlx" not in sys.modules:
    mlx = types.ModuleType("mlx")
    mlx.core = types.ModuleType("mlx.core")
    sys.modules["mlx"] = mlx
    sys.modules["mlx.core"] = mlx.core

from omlx.cluster.transport import (  # noqa: E402
    HostInterfaces,
    InterfaceAddress,
    thunderbolt_link_pairs,
)
from omlx.prefill_helper import multipath, wire  # noqa: E402

TOKEN = b"multipath-test-token"


# ---------------------------------------------------------------------------
# Link choice.
# ---------------------------------------------------------------------------


def test_freest_picks_the_fewest_bytes_waiting():
    assert multipath.freest([50, 10, 30]) == 1
    # Ties go to the lowest index.
    assert multipath.freest([7, 7, 2]) == 2
    assert multipath.freest([]) is None


def test_pool_picks_the_link_with_the_fewest_pending():
    pool = multipath.PathPool(TOKEN)
    links = [
        multipath.Link(0, None, "", "a", 1, pending=100),
        multipath.Link(1, None, "", "b", 1, pending=10),
        multipath.Link(2, None, "", "c", 1, pending=100),
    ]
    pool._links = links
    assert pool._pick() is links[1]
    links[1].alive = False
    assert pool._pick() is links[0]
    for link in links:
        link.alive = False
    assert pool._pick() is None


# ---------------------------------------------------------------------------
# Frame reordering.
# ---------------------------------------------------------------------------


def _chunk(index: int, tag: str) -> tuple[dict, dict]:
    return (
        {"op": "chunk", "job_id": "job-1", "index": index, "size": 4},
        {"b:x": (np.full((4,), int(tag), np.int32), "int32")},
    )


def test_job_order_delivers_in_order_and_buffers_ahead():
    order = multipath.JobOrder()
    got: list[int] = []

    def deliver(meta, arrays):
        got.append(meta["index"])
    # Chunk 1 arrives before chunk 0: it waits, chunk 0 releases it.
    order.offer(*_chunk(1, 2), deliver)
    assert got == []
    order.offer(*_chunk(0, 1), deliver)
    assert got == [0, 1]
    # A duplicate of a delivered chunk changes nothing.
    order.offer(*_chunk(0, 9), deliver)
    assert got == [0, 1]


def test_job_order_holds_the_terminal_until_its_chunks_arrived():
    order = multipath.JobOrder()
    got: list[str] = []

    def deliver(meta, arrays):
        got.append(meta["op"])
    terminal = ({"op": "done", "job_id": "job-1", "before": 2}, None)
    order.offer(*terminal, deliver)
    assert got == []
    order.offer(*_chunk(1, 2), deliver)
    assert got == []
    order.offer(*_chunk(0, 1), deliver)
    # Chunk 0 released chunk 1, and with both chunks the done frame follows.
    assert got == ["chunk", "chunk", "done"]
    assert order.finished
    # A second terminal frame is dropped.
    order.offer(*terminal, deliver)
    assert got == ["chunk", "chunk", "done"]


def test_job_order_fails_a_job_whose_chunks_never_finish():
    order = multipath.JobOrder()
    got: list[str] = []

    def deliver(meta, arrays):
        got.append(meta["op"])
    # The helper queued one chunk and then failed: before == 1.
    order.offer(
        {"op": "error", "job_id": "job-1", "error": "boom", "before": 1}, None, deliver
    )
    assert got == []
    order.offer(*_chunk(0, 1), deliver)
    assert got == ["chunk", "error"]


# ---------------------------------------------------------------------------
# The pool over loopback sockets.
# ---------------------------------------------------------------------------


class _MiniHelper:
    """Accepts connections, authenticates, answers joins, records frames."""

    def __init__(self):
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(8)
        self.port = self.listener.getsockname()[1]
        self.frames: list[list[dict]] = [[] for _ in range(8)]
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        index = 0
        while not self._stop.is_set():
            try:
                self.listener.settimeout(0.2)
                sock, _ = self.listener.accept()
            except (TimeoutError, socket.timeout):
                continue
            except OSError:
                return
            threading.Thread(
                target=self._serve, args=(sock, index), daemon=True
            ).start()
            index += 1

    def _serve(self, sock: socket.socket, index: int) -> None:
        try:
            wire.tune(sock)
            wire.authenticate(sock, TOKEN, server=True)
            # A join connection sends its first frame at once; a connection
            # the pool adopted sends nothing until the pool sends a frame, so
            # a short wait tells the two apart and the helper greets the
            # latter with hello, as the real worker does on its path 0.
            sock.settimeout(0.5)
            try:
                meta, _ = wire.recv(sock)
                sock.settimeout(None)
                if meta.get("op") == "join":
                    wire.send(sock, {"op": "joined", "index": index})
                else:
                    wire.send(sock, {"op": "hello", "protocol": wire.PROTOCOL})
                    self.frames[index].append(meta)
            except (TimeoutError, socket.timeout):
                sock.settimeout(None)
                wire.send(sock, {"op": "hello", "protocol": wire.PROTOCOL})
            while True:
                meta, arrays = wire.recv(sock)
                self.frames[index].append(meta)
        except (OSError, ValueError, wire.ProtocolError):
            pass
        finally:
            sock.close()

    def close(self) -> None:
        self._stop.set()
        self.listener.close()


def _client_socket(port: int) -> socket.socket:
    sock = socket.create_connection(("127.0.0.1", port), timeout=5)
    sock.settimeout(None)
    return sock


@pytest.fixture()
def mini():
    helper = _MiniHelper()
    helper.start()
    yield helper
    helper.close()


def test_connect_joins_a_running_session(mini):
    pool = multipath.PathPool(TOKEN)
    link = pool.connect("127.0.0.1", "127.0.0.1", mini.port)
    assert link is not None and link.alive
    # The join went out and the session answered; the link now receives.
    pool.send({"op": "job", "job_id": "job-1"}, None)
    deadline = time.monotonic() + 5
    while not mini.frames[0] and time.monotonic() < deadline:
        time.sleep(0.02)
    assert mini.frames[0][0]["op"] == "job"
    pool.close()


def test_a_reconnected_link_is_logged(mini, monkeypatch, caplog):
    monkeypatch.setattr(multipath, "_RECONNECT_DELAYS_S", (0.05,))
    pool = multipath.PathPool(TOKEN)
    doomed = _client_socket(mini.port)
    wire.tune(doomed)
    wire.authenticate(doomed, TOKEN, server=False)
    keeper = _client_socket(mini.port)
    wire.tune(keeper)
    wire.authenticate(keeper, TOKEN, server=False)
    pool.adopt("", "127.0.0.1", mini.port, doomed)
    pool.adopt("", "127.0.0.1", mini.port, keeper)
    # shutdown wakes the pool's receive thread on every platform; a plain
    # close can leave it blocked.
    with caplog.at_level("INFO", logger=multipath.logger.name):
        doomed.shutdown(socket.SHUT_RDWR)
        deadline = time.monotonic() + 5
        while "reconnected" not in caplog.text and time.monotonic() < deadline:
            time.sleep(0.02)
    assert "reconnected" in caplog.text
    assert pool.link_count() == 2
    pool.close()


def test_a_refused_join_leaves_the_pool_running():
    # A helper that answers anything but "joined" costs one link, not the
    # channel: connect returns None and the pool keeps what it holds.
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]

    def refuse():
        sock, _ = listener.accept()
        wire.tune(sock)
        wire.authenticate(sock, TOKEN, server=True)
        sock.close()

    threading.Thread(target=refuse, daemon=True).start()
    pool = multipath.PathPool(TOKEN)
    assert pool.connect("127.0.0.1", "127.0.0.1", port) is None
    listener.close()


def test_send_resends_a_frame_on_a_live_link(mini, monkeypatch):
    pool = multipath.PathPool(TOKEN)
    lost: list[str] = []
    dead: list[str] = []
    pool.on_lost = lambda index, reason: lost.append(reason)
    pool.on_dead = lambda reason: dead.append(reason)
    # The congested link is picked first; its send fails as if the cable went,
    # and the resend on the other link must carry the frame.
    congested = _client_socket(mini.port)
    wire.tune(congested)
    wire.authenticate(congested, TOKEN, server=False)
    healthy = _client_socket(mini.port)
    wire.tune(healthy)
    wire.authenticate(healthy, TOKEN, server=False)
    pool.adopt("", "127.0.0.1", mini.port, congested)
    pool.adopt("", "127.0.0.1", mini.port, healthy)
    # The pool picks the fewest bytes waiting: the congested healthy link sits
    # behind the one whose send fails, so the resend is what carries the frame.
    pool._links[1].pending = 1 << 20
    real_send = wire.send

    def flaky(sock, meta, arrays=None):
        if sock is congested:
            raise OSError("simulated cable pull")
        real_send(sock, meta, arrays)

    monkeypatch.setattr(wire, "send", flaky)
    pool.send({"op": "ack", "job_id": "job-1", "index": 3}, None)
    deadline = time.monotonic() + 5
    # The congested connection never got the frame; the healthy one, the
    # helper's second connection, did.
    while not mini.frames[1] and time.monotonic() < deadline:
        time.sleep(0.02)
    assert mini.frames[1][0] == {"op": "ack", "job_id": "job-1", "index": 3}
    assert lost and not dead
    pool.close()


def test_send_raises_when_the_last_link_is_gone(mini):
    pool = multipath.PathPool(TOKEN)
    dead: list[str] = []
    pool.on_dead = lambda reason: dead.append(reason)
    pool.adopt("", "127.0.0.1", mini.port, socket.socket())
    with pytest.raises(multipath.PoolError):
        pool.send({"op": "bye"}, None)
    assert dead
    pool.close()


# ---------------------------------------------------------------------------
# Thunderbolt pair discovery.
# ---------------------------------------------------------------------------


def _host(name: str, addresses: list[tuple[str, str]], tb: set[str]) -> HostInterfaces:
    return HostInterfaces(
        host=name,
        addresses=tuple(
            InterfaceAddress(interface, address, 24) for interface, address in addresses
        ),
        thunderbolt_interfaces=frozenset(tb),
    )


def _four_cable_hosts() -> tuple[HostInterfaces, HostInterfaces]:
    cables = [(f"bridge{i}", f"10.0.{i}.1", f"10.0.{i}.2") for i in (1, 2, 3, 4)]
    source = _host(
        "mac-a",
        [(interface, local) for interface, local, _ in cables]
        + [("en0", "192.168.1.5")],
        {interface for interface, _, _ in cables},
    )
    peer = _host(
        "mac-b",
        [(interface, remote) for interface, _, remote in cables]
        + [("en0", "192.168.1.9")],
        {interface for interface, _, _ in cables},
    )
    return source, peer


def test_thunderbolt_link_pairs_finds_every_cable():
    source, peer = _four_cable_hosts()
    pairs = thunderbolt_link_pairs(source, peer)
    assert pairs == (
        ("10.0.1.1", "10.0.1.2"),
        ("10.0.2.1", "10.0.2.2"),
        ("10.0.3.1", "10.0.3.2"),
        ("10.0.4.1", "10.0.4.2"),
    )


def test_thunderbolt_link_pairs_honours_verify_and_limit():
    source, peer = _four_cable_hosts()
    pairs = thunderbolt_link_pairs(
        source,
        peer,
        verify=lambda link: (link.source.address != "10.0.2.1", "down"),
    )
    assert ("10.0.2.1", "10.0.2.2") not in pairs
    assert len(pairs) == 3
    assert len(thunderbolt_link_pairs(source, peer, limit=2)) == 2


def test_thunderbolt_link_pairs_skips_what_is_not_a_cable():
    source = _host("mac-a", [("en0", "192.168.1.5")], set())
    peer = _host("mac-b", [("en0", "192.168.1.9")], set())
    assert thunderbolt_link_pairs(source, peer) == ()
    # One end without a Thunderbolt interface: two different cables sharing a
    # subnet are no cable.
    source, peer = _four_cable_hosts()
    peer = dataclasses.replace(peer, thunderbolt_interfaces=frozenset())
    assert thunderbolt_link_pairs(source, peer) == ()


def test_thunderbolt_link_pairs_ignores_self_assigned_and_other_subnets():
    source, peer = _four_cable_hosts()
    stray = InterfaceAddress("bridge9", "169.254.4.4", 16)
    other = InterfaceAddress("en5", "172.16.0.1", 24)
    source = HostInterfaces(
        host=source.host,
        addresses=source.addresses + (stray, other),
        thunderbolt_interfaces=source.thunderbolt_interfaces | {"bridge9", "en5"},
    )
    pairs = thunderbolt_link_pairs(source, peer)
    assert all(pair[0] != "169.254.4.4" and pair[0] != "172.16.0.1" for pair in pairs)
    assert len(pairs) == 4
    assert ipaddress.ip_address(pairs[0][0]).version == 4