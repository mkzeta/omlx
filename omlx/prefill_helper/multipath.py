# SPDX-License-Identifier: Apache-2.0
"""Several connections between this Mac and one prefill helper.

The data channel usually runs on one TCP connection. When the two Macs are
joined by several Thunderbolt cables, every cable's address pair gets its own
authenticated connection and frames are spread over them: each send picks the
connection with the fewest bytes waiting, so a faster cable carries more and a
cable that drops takes only its own frames down with it.

Frames of one job may arrive out of order across connections. Chunk frames
carry their index and the helper's terminal frame says how many chunks precede
it, so :class:`JobOrder` hands the scheduler a job's frames in the order the
helper produced them. A frame a connection died with is sent again on a live
one; every frame the worker side sends is idempotent per job, so a resend
never duplicates work.
"""

from __future__ import annotations

import contextlib
import logging
import socket
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from . import wire

logger = logging.getLogger(__name__)

# The project covers up to four Thunderbolt cables between two Macs.
MAX_LINKS = 4
# A join the running session does not confirm within this is a dead link.
JOIN_TIMEOUT_S = 10.0
# Delays between reconnect attempts of a dropped link; then it stays down.
_RECONNECT_DELAYS_S = (2.0, 5.0, 10.0, 30.0)


class PoolError(RuntimeError):
    """No connection to the helper is left."""


def freest(pending: Sequence[int]) -> int | None:
    """The index of the fewest bytes waiting, ties to the lowest index; None
    when there is no entry."""
    best, best_at = 0, None
    for index, size in enumerate(pending):
        if best_at is None or size < best:
            best, best_at = size, index
    return best_at


@dataclass
class Link:
    """One connection in the pool, however it came up."""

    index: int
    sock: socket.socket
    local_ip: str
    remote_ip: str
    port: int
    send_lock: threading.Lock = field(default_factory=threading.Lock)
    # Bytes queued for this link, under the pool's lock.
    pending: int = 0
    alive: bool = True
    sent_frames: int = 0
    lost_reason: str = ""


class JobOrder:
    """Frames of one job, delivered in the order the helper produced them.

    ``offer`` takes a frame and calls ``deliver`` when it is the job's next
    in line. Chunk frames wait for their index; the terminal frame (``done``
    or ``error``) waits for the ``before`` chunks the helper queued ahead of
    it. A frame that arrives twice, after a link resend, is dropped.
    """

    def __init__(self) -> None:
        self.next_index = 0
        self.buffered: dict[int, tuple[dict, Any]] = {}
        self.terminal: tuple[dict, Any] | None = None
        self.finished = False

    def offer(
        self,
        meta: dict,
        arrays: Any,
        deliver: Callable[[dict, Any], None],
    ) -> None:
        if self.finished:
            return
        if meta.get("op") == "chunk":
            index = int(meta.get("index", -1))
            if index < self.next_index:
                return
            if index > self.next_index:
                self.buffered[index] = (meta, arrays)
                return
            deliver(meta, arrays)
            self.next_index += 1
            while self.next_index in self.buffered:
                deliver(*self.buffered.pop(self.next_index))
                self.next_index += 1
        else:
            if self.terminal is not None:
                return
            self.terminal = (meta, arrays)
        before = self.terminal[0].get("before") if self.terminal else None
        if before is None or self.next_index >= before:
            self._finish(deliver)

    def _finish(self, deliver: Callable[[dict, Any], None]) -> None:
        if self.terminal is None:
            return
        deliver(*self.terminal)
        self.terminal = None
        self.finished = True


class PathPool:
    """Frames spread over several authenticated connections to one helper.

    Link 0 is a connection the caller already holds; the others come up with
    :meth:`connect`, which proves a link with a ``join`` the session answers
    with ``joined``. Every send carries a frame to the connection with the
    fewest bytes waiting and resends it on another connection when one dies
    mid-frame. Each connection has a receive thread; frames go to ``on_frame``
    and a lost one to ``on_lost``. When the last connection is lost the pool
    calls ``on_dead`` and every later send raises :class:`PoolError`.
    """

    def __init__(self, token: bytes, *, timeout: float = 10.0):
        self._token = token
        self._timeout = timeout
        self._links: list[Link] = []
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._next_index = 0
        self.on_frame: Callable[[int, dict, Any, float], None] | None = None
        self.on_lost: Callable[[int, str], None] | None = None
        self.on_dead: Callable[[str], None] | None = None

    # -- setup ------------------------------------------------------------

    def adopt(self, local_ip: str, remote_ip: str, port: int, sock: socket.socket) -> Link:
        """Take a connection the caller already authenticated."""
        if self._closed.is_set():
            # A reconnect that landed after the pool went away.
            with contextlib.suppress(OSError):
                sock.close()
        with self._lock:
            link = Link(self._next_index, sock, local_ip, remote_ip, port)
            self._next_index += 1
            self._links.append(link)
        if not self._closed.is_set():
            threading.Thread(target=self._receive, args=(link,), daemon=True).start()
        return link

    def connect(self, local_ip: str, remote_ip: str, port: int) -> Link | None:
        """A new connection: bind this Mac's end, authenticate, and join.

        None when the link does not come up; the pool then runs on what it
        already holds.
        """
        try:
            sock = self._dial(local_ip, remote_ip, port)
        except OSError as error:
            logger.warning(
                "prefill multipath: %s did not come up: %s", remote_ip, error
            )
            return None
        try:
            wire.tune(sock)
            wire.authenticate(sock, self._token, server=False)
            wire.send(sock, {"op": "join", "index": self._next_index})
            sock.settimeout(JOIN_TIMEOUT_S)
            meta, _ = wire.recv(sock)
            sock.settimeout(None)
            if meta.get("op") != "joined":
                raise wire.ProtocolError("the helper did not take the link")
        except (OSError, ValueError, wire.ProtocolError) as error:
            with contextlib.suppress(OSError):
                sock.close()
            logger.warning(
                "prefill multipath: %s refused the link: %s", remote_ip, error
            )
            return None
        return self.adopt(local_ip, remote_ip, port, sock)

    def _dial(self, local_ip: str, remote_ip: str, port: int) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(self._timeout)
        try:
            # Binding this Mac's end of the cable sends the connection over
            # that cable instead of whatever route the OS picks.
            if local_ip:
                sock.bind((local_ip, 0))
            sock.connect((remote_ip, port))
        except OSError:
            sock.close()
            raise
        return sock

    # -- sending ------------------------------------------------------------

    def send(self, meta: dict, arrays: dict | None = None) -> None:
        """One frame, on the connection with the fewest bytes waiting.

        A connection that dies mid-frame leaves the pool and the frame goes
        out on the next one; the worker side treats every frame as
        idempotent per job, so the resend cannot duplicate work.
        """
        size = sum(data.nbytes for data, _ in (arrays or {}).values())
        while True:
            link = self._pick()
            if link is None:
                raise PoolError("no connection to the helper is left")
            link.pending += size
            try:
                with link.send_lock:
                    wire.send(link.sock, meta, arrays)
                link.sent_frames += 1
                return
            except OSError as error:
                self._lose(link, error)
            finally:
                link.pending -= size

    def _pick(self) -> Link | None:
        with self._lock:
            alive = [link for link in self._links if link.alive]
            at = freest([link.pending for link in alive])
            return alive[at] if at is not None else None

    # -- receiving ------------------------------------------------------------

    def _receive(self, link: Link) -> None:
        try:
            while not self._closed.is_set():
                began = time.perf_counter()
                meta, arrays = wire.recv(link.sock)
                if self.on_frame is not None:
                    self.on_frame(link.index, meta, arrays, time.perf_counter() - began)
        except (OSError, ValueError, wire.ProtocolError) as error:
            self._lose(link, error)

    def _lose(self, link: Link, error: BaseException) -> None:
        with self._lock:
            if not link.alive or self._closed.is_set():
                return
            link.alive = False
            link.lost_reason = str(error)
            left = sum(1 for other in self._links if other.alive)
        logger.warning(
            "prefill multipath: link %d to %s dropped: %s",
            link.index,
            link.remote_ip,
            error,
        )
        if self.on_lost is not None:
            self.on_lost(link.index, str(error))
        if left == 0:
            if self.on_dead is not None:
                self.on_dead(str(error))
        elif not self._closed.is_set():
            threading.Thread(
                target=self._reconnect, args=(link,), daemon=True, name="omlx-prefill-link"
            ).start()

    def _reconnect(self, link: Link) -> None:
        for delay in _RECONNECT_DELAYS_S:
            if self._closed.wait(delay):
                return
            with self._lock:
                full = sum(1 for other in self._links if other.alive) >= MAX_LINKS
            if full:
                return
            fresh = self.connect(link.local_ip, link.remote_ip, link.port)
            if fresh is not None:
                logger.info(
                    "prefill multipath: link to %s reconnected", link.remote_ip
                )
                return
        logger.warning(
            "prefill multipath: link %d to %s stayed down", link.index, link.remote_ip
        )

    # -- teardown --------------------------------------------------------------

    def link_count(self) -> int:
        with self._lock:
            return sum(1 for link in self._links if link.alive)

    def close(self) -> None:
        self._closed.set()
        with self._lock:
            links = list(self._links)
        for link in links:
            try:
                link.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            link.sock.close()