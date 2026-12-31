# SPDX-License-Identifier: Apache-2.0
"""The helper process: runs layers ``[0, k)`` of prompt chunks for one host.

Started over SSH by the host (``python -m omlx.prefill_helper.worker``). It
loads its layers, warms the kernels at the chunk size, prints a ready line and
then serves one host at a time over one or several connections. Jobs run in
arrival order. Each job streams one frame per chunk and stays at most
``WINDOW`` frames ahead of the host's acknowledgements, so a slow host never
piles chunks in memory. A job that takes host inputs (``feed``) also waits for
each chunk's inputs. A job may ask for groups of chunks that run together,
layer by layer; the next group then starts once the host has taken all chunks
before the last group.

The host may hold several connections at once, one per Thunderbolt cable
between the two Macs: it opens them with a ``join`` while the session runs.
Frames go out on the connection with the fewest bytes waiting, so a faster
cable carries more; a connection that drops hands its frames back for the
others, and the session ends with its last one.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import queue
import signal
import socket
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import psutil

from .. import __version__
from ..exceptions import is_metal_out_of_memory
from ..utils.model_loading import cast_bf16_params_to_fp16
from . import multipath, wire
from .adapter import Capture
from .adapters import adapter_for
from .lending import active_lending, active_marker_path
from .streaming import HAND_BACK_ABOVE, LayerStream, read_rate

WINDOW = wire.WINDOW
_KEEP_WARM_SECONDS = 0.5
READY_PREFIX = "OMLX_PREFILL_HELPER_READY "


class _OutOfMemoryError(RuntimeError):
    """A job's caches outgrew the helper's share of GPU memory."""


@dataclass
class _Job:
    job_id: str
    tokens: np.ndarray
    chunks: list[int]
    layers: int
    prefix: dict[str, mx.array] | None = None
    feed: bool = False
    # Block drafter layers to return: {"layers": [...], "from": job row}.
    capture: dict | None = None
    group: int = 1
    inputs: dict[int, dict] = field(default_factory=dict)
    acked: int = -1
    cancelled: bool = False
    # Chunk frames this job put on the connections; the terminal frame that
    # follows says ``before`` so the host knows when the job is complete.
    sent: int = 0


@dataclass
class _Path:
    """One connection of a session: its socket and the frames waiting on it."""

    index: int
    sock: socket.socket
    outbox: queue.Queue = field(default_factory=queue.Queue)
    # Bytes waiting in this outbox, under the session's send lock.
    pending: int = 0
    sent_frames: int = 0
    alive: bool = True
    sender: threading.Thread | None = None


@dataclass
class _Session:
    """One host: the connections it holds, jobs queued by the readers, and
    the frames a dropped connection could not send."""

    paths: list[_Path] = field(default_factory=list)
    jobs: deque = field(default_factory=deque)
    by_id: dict = field(default_factory=dict)
    # Frames that reached a connection before the job they belong to. The
    # connections deliver out of order, so a job's inputs can arrive ahead of
    # its job frame; they wait here until the job does.
    early: dict[str, dict] = field(default_factory=dict)
    requeue: queue.Queue = field(default_factory=queue.Queue)
    changed: threading.Condition = field(default_factory=threading.Condition)
    send_lock: threading.Lock = field(default_factory=threading.Lock)
    closed: bool = False

    def add_path(self, index: int, sock: socket.socket) -> _Path:
        path = _Path(index, sock)
        self.paths.append(path)
        return path


def _emit(session: _Session, meta: dict, arrays: dict | None) -> None:
    """Queue one frame for the sender threads, on the connection with the fewest
    bytes waiting. With no connection up the frame waits in ``requeue``."""
    size = sum(data.nbytes for data, _ in (arrays or {}).values())
    with session.send_lock:
        alive = [path for path in session.paths if path.alive]
        at = multipath.freest([path.pending for path in alive])
        if at is None:
            session.requeue.put((meta, arrays))
            return
        path = alive[at]
        path.pending += size
        path.outbox.put((meta, arrays))


def _route(session: _Session) -> None:
    """Re-home the frames a dropped connection could not send."""
    while True:
        try:
            item = session.requeue.get(timeout=0.25)
        except queue.Empty:
            continue
        if item is None:
            return
        if not session.closed:
            _emit(session, *item)


class HelperServer:
    """Serves prompt chunks for layers ``[0, k)`` of one loaded model."""

    def __init__(
        self,
        lm: Any,
        adapter: Any,
        k: int,
        token: bytes,
        info: dict,
        memory_limit: int = 0,
        stream: LayerStream | None = None,
    ):
        self.lm, self.adapter, self.k, self.token = lm, adapter, k, token
        # A job whose caches outgrow this hands the prompt back to the host.
        self.memory_limit = memory_limit
        self.stream = stream
        self.info = info
        self.state = "idle"
        self._session: _Session | None = None

    def notify_stopped(self, replaced: bool = False, timeout: float = 2.0) -> None:
        """Tell the host this helper was stopped here or replaced by another
        model's, so it stays off."""
        session = self._session
        if session is None or session.closed:
            return
        path = next((p for p in session.paths if p.alive), None)
        if path is None:
            return
        sent = threading.Event()
        with contextlib.suppress(queue.Empty):
            while True:
                item = path.outbox.get_nowait()
                if item is not None and item[0] == "flush":
                    item[1].set()
        path.outbox.put(({"op": "stopped", "replaced": replaced}, None))
        path.outbox.put(("flush", sent))
        sent.wait(timeout)

    def serve(self, listener: socket.socket, *, once: bool = False) -> None:
        # A short timeout lets the accept loops notice a closed listener and,
        # in the session's join loop, that its session ended.
        listener.settimeout(1.0)
        while True:
            try:
                sock, _ = listener.accept()
            except (TimeoutError, socket.timeout):
                continue
            except OSError:
                return
            try:
                wire.tune(sock)
                wire.authenticate(sock, self.token, server=True)
            except (OSError, wire.ProtocolError):
                sock.close()
                continue
            self._serve_session(sock, listener)
            if once:
                return

    def _serve_session(self, first: socket.socket, listener: socket.socket) -> None:
        session = _Session()
        self._session = session
        path = session.add_path(0, first)
        stop_warm = _keep_gpu_warm()
        joining = threading.Thread(
            target=self._accept_joins, args=(session, listener), daemon=True
        )
        routing = threading.Thread(target=_route, args=(session,), daemon=True)
        joining.start()
        routing.start()
        self._start_path(session, path)
        path.outbox.put(({"op": "hello", **self.info}, None))
        try:
            while True:
                job = self._next_job(session)
                if job is None:
                    break
                self._run_job(session, job)
        finally:
            stop_warm()
            session.closed = True
            for other in session.paths:
                other.outbox.put(None)
            session.requeue.put(None)
            joining.join(timeout=2)
            for other in session.paths:
                with contextlib.suppress(OSError):
                    other.sock.shutdown(socket.SHUT_RDWR)
                other.sock.close()
            if path.sender is not None:
                path.sender.join(timeout=10)
            self.state = "idle"

    def _accept_joins(self, session: _Session, listener: socket.socket) -> None:
        """Take the host's further connections while this session runs."""
        while not session.closed:
            try:
                sock, _ = listener.accept()
            except (TimeoutError, socket.timeout):
                continue
            except OSError:
                return
            if session.closed:
                sock.close()
                return
            try:
                wire.authenticate(sock, self.token, server=True)
                sock.settimeout(multipath.JOIN_TIMEOUT_S)
                meta, _ = wire.recv(sock)
                sock.settimeout(None)
                if (
                    meta.get("op") != "join"
                    or len(session.paths) >= multipath.MAX_LINKS
                ):
                    sock.close()
                    continue
                path = session.add_path(len(session.paths), sock)
                self._start_path(session, path)
                wire.send(sock, {"op": "joined", "index": path.index})
            except (OSError, ValueError, wire.ProtocolError):
                with contextlib.suppress(OSError):
                    sock.close()

    def _start_path(self, session: _Session, path: _Path) -> None:
        threading.Thread(
            target=self._read, args=(session, path), daemon=True
        ).start()
        path.sender = threading.Thread(
            target=self._send, args=(session, path), daemon=True
        )
        path.sender.start()

    def _read(self, session: _Session, path: _Path) -> None:
        try:
            while True:
                meta, arrays = wire.recv(path.sock)
                op = meta.get("op")
                with session.changed:
                    if op == "job":
                        job_id = meta["job_id"]
                        # A frame a dropped connection resends must not run
                        # the job twice.
                        if job_id not in session.by_id:
                            prefix = {
                                name[2:]: wire.from_host(*value)
                                for name, value in arrays.items()
                                if name.startswith("p:")
                            }
                            job = _Job(
                                job_id,
                                arrays["tokens"][0].reshape(-1),
                                [int(n) for n in meta["chunks"]],
                                min(int(meta.get("layers", self.k)), self.k),
                                prefix or None,
                                bool(meta.get("feed")),
                                meta.get("capture"),
                                int(meta.get("group", 1)),
                            )
                            early = session.early.pop(job_id, None)
                            if early is not None:
                                job.inputs.update(early.get("inputs", {}))
                                job.acked = early.get("acked", -1)
                                job.cancelled = early.get("cancelled", False)
                            session.jobs.append(job)
                            session.by_id[job_id] = job
                    elif op == "inputs":
                        job = session.by_id.get(meta["job_id"])
                        if job is not None:
                            job.inputs[int(meta["index"])] = arrays
                        else:
                            session.early.setdefault(meta["job_id"], {}).setdefault(
                                "inputs", {}
                            )[int(meta["index"])] = arrays
                    elif op == "ack":
                        job = session.by_id.get(meta["job_id"])
                        if job is not None:
                            job.acked = max(job.acked, int(meta["index"]))
                        else:
                            early = session.early.setdefault(meta["job_id"], {})
                            early["acked"] = max(
                                early.get("acked", -1), int(meta["index"])
                            )
                    elif op == "cancel":
                        job = session.by_id.get(meta["job_id"])
                        if job is not None:
                            job.cancelled = True
                        else:
                            session.early.setdefault(meta["job_id"], {})[
                                "cancelled"
                            ] = True
                    elif op == "bye":
                        break
                    session.changed.notify_all()
        except (OSError, ValueError, wire.ProtocolError):
            pass
        finally:
            path.alive = False
            with session.changed:
                if not any(other.alive for other in session.paths):
                    session.closed = True
                session.changed.notify_all()

    def _send(self, session: _Session, path: _Path) -> None:
        while True:
            item = path.outbox.get()
            if item is None:
                return
            if item[0] == "flush":
                item[1].set()
                continue
            meta, arrays = item
            try:
                wire.send(path.sock, meta, arrays)
            except OSError:
                self._drop_path(session, path, item)
                return
            path.sent_frames += 1
            size = sum(data.nbytes for data, _ in (arrays or {}).values())
            with session.send_lock:
                path.pending -= size

    def _drop_path(self, session: _Session, path: _Path, failed: tuple) -> None:
        """A connection died mid-frame: what it still holds goes back for the
        connections that are up, and the session ends with its last one."""
        path.alive = False
        with session.send_lock:
            while True:
                try:
                    item = path.outbox.get_nowait()
                except queue.Empty:
                    break
                if item is not None and item[0] != "flush":
                    session.requeue.put(item)
            session.requeue.put(failed)
            ended = not any(other.alive for other in session.paths)
        with session.changed:
            if ended:
                session.closed = True
            session.changed.notify_all()

    def _next_job(self, session: _Session) -> _Job | None:
        with session.changed:
            while not session.jobs and not session.closed:
                session.changed.wait()
            if not session.jobs:
                return None
            return session.jobs.popleft()

    def _run_job(self, session: _Session, job: _Job) -> None:
        self.state = "working"
        cache = None
        try:
            if self.stream is not None:
                self.stream.begin(job.layers)
            with self.adapter.use_first(self.lm, job.layers):
                cache = self.lm.make_cache()
                self._run_chunks(session, job, cache)
        except Exception as error:  # reported to the host, which prefills locally
            meta = {
                "op": "error",
                "job_id": job.job_id,
                "error": repr(error),
                "before": job.sent,
            }
            if isinstance(error, _OutOfMemoryError) or is_metal_out_of_memory(error):
                meta["out_of_memory"] = True
            _emit(session, meta, None)
        finally:
            session.by_id.pop(job.job_id, None)
            del cache
            mx.clear_cache()
            self.state = "idle"

    def _run_chunks(self, session: _Session, job: _Job, cache: list) -> None:
        if job.prefix:
            self.adapter.load_prefix(cache, job.prefix)
        for first in range(0, len(job.chunks), job.group):
            group = range(first, min(first + job.group, len(job.chunks)))
            with session.changed:
                while (
                    first - job.acked >= WINDOW + job.group
                    or (job.feed and any(i not in job.inputs for i in group))
                ) and not (job.cancelled or session.closed):
                    session.changed.wait()
                if job.cancelled or session.closed:
                    return
            self._compute(session, job, cache, group)
        _emit(
            session, {"op": "done", "job_id": job.job_id, "before": job.sent}, None
        )

    def _compute(self, session: _Session, job: _Job, cache: list, group: range) -> None:
        sizes = [job.chunks[i] for i in group]
        starts = [sum(job.chunks[:i]) for i in group]
        chunks = []
        for index, start, size in zip(group, starts, sizes):
            tokens = mx.array(job.tokens[start : start + size])[None]
            following = job.chunks[index + 1] if index + 1 < len(job.chunks) else 0
            inputs = job.inputs.pop(index, {})
            capture = None
            if job.capture and start + size > job.capture["from"]:
                capture = Capture(
                    job.capture["layers"], max(0, job.capture["from"] - start)
                )
            chunks.append((tokens, following, inputs, capture))

        def stopped() -> bool:
            return job.cancelled or session.closed

        began = time.perf_counter()
        results = self.adapter.run_group(self.lm, cache, chunks, stopped)
        elapsed = time.perf_counter() - began
        if stopped():
            return
        if self.stream is not None:
            elapsed -= self.stream.waited
            self.stream.waited = 0.0
        if self.memory_limit and mx.get_active_memory() > self.memory_limit:
            raise _OutOfMemoryError(
                "the helper Mac has no GPU memory left for this prompt"
            )
        for index, start, size, (*_, capture), (boundary, state) in zip(
            group, starts, sizes, chunks, results
        ):
            if capture is not None:
                boundary.update({f"cap.{i}": v for i, v in capture.out.items()})
            arrays = {f"b:{n}": wire.to_host(v) for n, v in boundary.items()}
            arrays.update({f"s:{n}": wire.to_host(v) for n, v in state.items()})
            _emit(
                session,
                {
                    "op": "chunk",
                    "job_id": job.job_id,
                    "index": index,
                    "start": start,
                    "size": size,
                    "seconds": elapsed * size / sum(sizes),
                },
                arrays,
            )
            job.sent += 1


def _keep_gpu_warm():
    """Tick a tiny kernel on a separate stream so the GPU never parks between
    chunks (an idle GPU stalls the next command buffer for seconds)."""
    stop = threading.Event()

    def tick() -> None:
        stream = mx.new_stream(mx.gpu)
        while not stop.wait(_KEEP_WARM_SECONDS):
            with mx.stream(stream):
                mx.eval(mx.zeros((1,), dtype=mx.float32) + 1)

    threading.Thread(target=tick, name="omlx-prefill-helper-warm", daemon=True).start()
    return stop.set


def _write_marker(info: dict) -> Path:
    path = active_marker_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({**info, "pid": os.getpid(), "since": time.time()}))
    tmp.replace(path)
    return path


def _clear_marker(path: Path) -> None:
    try:
        data = json.loads(path.read_text())
        if data.get("pid") == os.getpid():
            path.unlink()
    except (OSError, ValueError):
        pass


def _replace_running_helper(timeout: float = 30.0) -> None:
    """One helper per Mac: stop the one running here and wait until its
    memory is free."""
    previous = active_lending()
    if previous is None:
        return
    pid = int(previous["pid"])
    os.kill(pid, signal.SIGUSR1)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="omlx.prefill_helper.worker")
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-type", required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--bind", required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--warm-tokens", type=int, default=8192)
    parser.add_argument("--host-name", default="")
    parser.add_argument("--a8-min-tokens", type=int)
    parser.add_argument("--activation-fp16", action="store_true")
    parser.add_argument("--resident", type=int)
    parser.add_argument(
        "--multipath",
        action="store_true",
        help="accept the host's further connections on every interface",
    )
    args = parser.parse_args(argv)
    # The session token arrives on stdin so it never shows up in ps.
    token = sys.stdin.readline().strip().encode()
    if not token:
        print("prefill helper: no session token on stdin", file=sys.stderr)
        return 2

    adapter = adapter_for(args.model_type)
    if adapter is None:
        print(
            f"prefill helper: unsupported model type {args.model_type}", file=sys.stderr
        )
        return 2
    _replace_running_helper()
    info = mx.device_info()
    mx.set_cache_limit(int(info["memory_size"]))
    mx.set_wired_limit(int(info["max_recommended_working_set_size"]))
    stream, options = None, {}
    if args.resident is not None:
        stream = options["stream"] = LayerStream(adapter, args.model, args.resident)
    lm = adapter.load_first(args.model, args.layers, args.a8_min_tokens, **options)
    if args.activation_fp16:
        cast_bf16_params_to_fp16(lm)

    as_is = args.a8_min_tokens is None and not args.activation_fp16
    read_bps = read_rate(args.model) if adapter.streams_layers and as_is else None
    if stream is not None:
        stream.begin(args.layers)
    began = time.perf_counter()
    warm = np.arange(args.warm_tokens, dtype=np.int32) % 1000 + 3
    adapter.run_first(lm, lm.make_cache(), mx.array(warm)[None], 0)
    warm_seconds = time.perf_counter() - began
    if stream is not None:
        warm_seconds -= stream.waited
    mx.clear_cache()

    # getaddrinfo keeps the interface scope of a link-local address. With
    # multipath the host reaches one address per Thunderbolt cable, so the
    # listener takes them all.
    if args.multipath:
        family, address = socket.AF_INET, ("0.0.0.0", args.port)
    else:
        family, _, _, _, address = socket.getaddrinfo(
            args.bind, args.port, type=socket.SOCK_STREAM
        )[0]
    listener = socket.socket(family)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(address)
    listener.listen(multipath.MAX_LINKS * 2)
    port = listener.getsockname()[1]
    hello = {
        "protocol": wire.PROTOCOL,
        "version": __version__,
        "model_type": args.model_type,
        "layers": args.layers,
        "warm_tokens": args.warm_tokens,
        "warm_seconds": warm_seconds,
        "read_bps": read_bps,
        "active_gib": mx.get_active_memory() / 2**30,
        "device": info.get("device_name", ""),
        "start_seconds": time.time() - psutil.Process().create_time(),
        "multipath": bool(args.multipath),
    }
    marker = _write_marker(
        {
            "host": args.host_name,
            "model": args.model,
            "layers": args.layers,
            "port": port,
            "active_gib": hello["active_gib"],
        }
    )

    server = HelperServer(
        lm,
        adapter,
        args.layers,
        token,
        hello,
        memory_limit=int(info["max_recommended_working_set_size"] * HAND_BACK_ABOVE),
        stream=stream,
    )

    def stop(*_: Any) -> None:
        _clear_marker(marker)
        os._exit(0)

    def stopped_here(*_: Any) -> None:
        # SIGTERM comes from this Mac's oMLX (the user pressed Stop).
        server.notify_stopped()
        stop()

    def replaced(*_: Any) -> None:
        # SIGUSR1 comes from a helper starting here for another model.
        server.notify_stopped(replaced=True)
        stop()

    signal.signal(signal.SIGTERM, stopped_here)
    signal.signal(signal.SIGUSR1, replaced)
    signal.signal(signal.SIGHUP, stop)

    def watch_stdin() -> None:
        # The host's SSH session holds stdin open; when it ends, so does this.
        for _ in sys.stdin:
            pass
        stop()

    threading.Thread(target=watch_stdin, daemon=True).start()
    print(READY_PREFIX + json.dumps({**hello, "port": port}), flush=True)
    try:
        server.serve(listener)
    finally:
        _clear_marker(marker)
    return 0


if __name__ == "__main__":
    sys.exit(main())
