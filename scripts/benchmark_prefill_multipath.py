# SPDX-License-Identifier: Apache-2.0
"""Benchmark the Prefill Accelerator over one to four Thunderbolt links.

Run this on the host Mac (the one that decodes), with the model loaded, the
helper Mac paired and the built-in benchmark available. For every link count
it writes the ``prefill_transport`` section of ``~/.omlx/settings.json``,
restarts the helper so the new transport takes effect, waits until the
helper is ready on that many connections, and runs the built-in prefill
benchmark. The result is the table that matters: the prefill time and tokens
per second of the real prompt, not the raw link bandwidth.

    python scripts/benchmark_prefill_multipath.py --model <model_id> \
        --links 1 2 3 4 --prompt 65536 --runs 2

Options:

    --base-url      oMLX admin URL (default http://127.0.0.1:8080)
    --api-key       admin API key (Bearer), when the server requires one
    --interfaces    manual JSON list of {"local_ip", "remote_ip"} pairs,
                    used instead of the automatic Thunderbolt discovery
    --settings      path of settings.json (default ~/.omlx/settings.json)
    --out           write the collected results as JSON here
    --keep          leave the last configuration in settings.json

The script needs the oMLX source tree only for nothing at all: it talks to
the admin API. Give one configuration per --links value; --links 1 turns
multipath off, which is the comparison against the single-connection
transport.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

VALID_PROMPT_LENGTHS = [1024, 4096, 8192, 16384, 32768, 65536, 131072, 200000]
# The helper reports ready, then the first prompt still pays for its split
# estimate; two runs give the second one a settled transport.
_READY_TIMEOUT_S = 900.0
_BENCH_TIMEOUT_S = 3600.0
_POLL_S = 2.0


class Admin:
    def __init__(self, base_url: str, api_key: str | None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def call(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        *,
        timeout: float = 30.0,
        allow_missing: bool = False,
    ) -> Any:
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as error:
            if allow_missing and error.code == 404:
                return None
            detail = error.read().decode(errors="replace")[:300]
            raise SystemExit(f"{method} {path} failed ({error.code}): {detail}")


def write_transport(
    settings_path: Path, links: int, interfaces: list[dict] | None
) -> dict[str, Any]:
    """The ``prefill_transport`` section for a link count, and the file's old
    section so the run can restore it."""
    data = {}
    if settings_path.exists():
        data = json.loads(settings_path.read_text())
    old = data.get("prefill_transport")
    if links <= 1:
        section = {"multipath": False}
    elif interfaces:
        section = {
            "multipath": True,
            "max_links": links,
            "interfaces": interfaces[:links],
        }
    else:
        section = {"multipath": True, "max_links": links}
    data["prefill_transport"] = section
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps(data, indent=2))
    return old or {}


def restart_helper(admin: Admin, model_id: str) -> None:
    try:
        admin.call(
            "POST",
            f"/admin/api/prefill-helper/models/{model_id}/stop",
            allow_missing=True,
        )
    except SystemExit:
        pass  # nothing to stop yet; the retry below brings it up
    time.sleep(1.0)
    admin.call(
        "POST",
        f"/admin/api/prefill-helper/models/{model_id}/retry",
        allow_missing=True,
    )


def wait_ready(admin: Admin, model_id: str, links: int) -> dict:
    """The helper's ready status; ``links`` is what the run asked for, and the
    status says how many connections the transport really holds. While the
    model loads there is no helper entry yet; that is not an error."""
    deadline = time.monotonic() + _READY_TIMEOUT_S
    while time.monotonic() < deadline:
        status = admin.call(
            "GET",
            f"/admin/api/prefill-helper/models/{model_id}",
            allow_missing=True,
        )
        if status is None:
            time.sleep(_POLL_S)
            continue
        state = status.get("state")
        if state == "ready":
            held = int(status.get("links") or 1)
            if links > 1 and held < links:
                print(
                    f"  warning: helper ready with {held} of {links} requested "
                    "connections",
                    file=sys.stderr,
                )
            return status
        if state == "error":
            raise SystemExit(
                f"helper state error: {status.get('reason') or 'no reason given'}"
            )
        time.sleep(_POLL_S)
    raise SystemExit("the helper did not become ready in time")


def run_benchmark(admin: Admin, model_id: str, prompt: int) -> dict:
    started = admin.call(
        "POST",
        "/admin/api/bench/start",
        {
            "model_id": model_id,
            "prompt_lengths": [prompt],
            "generation_length": 1,
            "warmup_mode": "quick",
        },
    )
    bench_id = started.get("bench_id")
    if not bench_id:
        raise SystemExit(
            "the benchmark queued behind another run; start again once it is done"
        )
    deadline = time.monotonic() + _BENCH_TIMEOUT_S
    while time.monotonic() < deadline:
        results = admin.call("GET", f"/admin/api/bench/{bench_id}/results")
        status = results.get("status")
        if status in ("completed", "error", "cancelled"):
            if status != "completed":
                raise SystemExit(f"the benchmark ended as {status}: {results.get('error')}")
            return results
        time.sleep(_POLL_S)
    raise SystemExit("the benchmark did not finish in time")


def prefill_metrics(results: dict, prompt: int) -> dict[str, Any]:
    """The prefill numbers of one benchmark run: its single-request row at the
    benchmark's prompt length. Prefill duration is prompt tokens over the
    measured tokens per second; the run also samples CPU and memory."""
    rows = [
        row
        for row in results.get("results") or []
        if row.get("test_type") == "single"
        and int(row.get("prompt_tokens") or 0) >= prompt
    ]
    if not rows:
        rows = list(results.get("results") or [])
    best = max(rows, key=lambda row: row.get("processing_tps") or 0.0, default={})
    tps = best.get("processing_tps")
    tokens = best.get("prompt_tokens") or prompt
    return {
        "prompt_tokens": tokens,
        "prefill_tokens_per_second": tps,
        "prefill_duration_s": round(tokens / tps, 3) if tps else None,
        "time_to_first_token_ms": best.get("ttft_ms"),
        "peak_memory_bytes": best.get("peak_memory_bytes"),
        "system_metrics": best.get("system_metrics"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="the loaded model's id")
    parser.add_argument(
        "--links",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4],
        help="link counts to measure; 1 turns multipath off",
    )
    parser.add_argument(
        "--prompt",
        type=int,
        default=65536,
        choices=VALID_PROMPT_LENGTHS,
        help="benchmark prompt length",
    )
    parser.add_argument("--runs", type=int, default=1, help="runs per configuration")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--api-key", default=os.environ.get("OMLX_API_KEY"))
    parser.add_argument(
        "--interfaces",
        help='JSON list of {"local_ip", "remote_ip"} pairs instead of discovery',
    )
    parser.add_argument(
        "--settings",
        default=str(Path.home() / ".omlx" / "settings.json"),
        help="settings.json to edit between runs",
    )
    parser.add_argument("--out", help="write the collected results as JSON here")
    parser.add_argument(
        "--keep", action="store_true", help="leave the last configuration in place"
    )
    args = parser.parse_args(argv)

    admin = Admin(args.base_url, args.api_key)
    settings_path = Path(args.settings).expanduser()
    interfaces = json.loads(args.interfaces) if args.interfaces else None
    collected: list[dict[str, Any]] = []
    old_section: dict[str, Any] | None = None

    try:
        for links in args.links:
            section = write_transport(settings_path, links, interfaces)
            if old_section is None:
                old_section = section
            print(f"== {links} link(s): loading the model and restarting the helper ==")
            # The benchmark unloads the model when it ends; loading is a
            # no-op while it stays loaded. A fresh load starts the helper
            # with the new transport, and stop/retry cycles it when it does.
            admin.call("POST", f"/admin/api/models/{args.model}/load", timeout=3600.0)
            restart_helper(admin, args.model)
            status = wait_ready(admin, args.model, links)
            held = int(status.get("links") or 1)
            for run in range(args.runs):
                print(f"== {links} link(s), run {run + 1}/{args.runs} ==")
                results = run_benchmark(admin, args.model, args.prompt)
                metrics = prefill_metrics(results, args.prompt)
                collected.append(
                    {
                        "links_requested": links,
                        "links_held": held,
                        "run": run + 1,
                        "transport": section,
                        **metrics,
                    }
                )
                print(
                    "  prefill {prompt_tokens} tokens in {prefill_duration_s} s "
                    "({prefill_tokens_per_second} tok/s)".format(**metrics)
                )
    finally:
        if not args.keep and old_section is not None:
            data = json.loads(settings_path.read_text())
            data["prefill_transport"] = old_section
            settings_path.write_text(json.dumps(data, indent=2))

    print()
    print(f"{'links':>6} {'held':>5} {'run':>4} {'prefill tok/s':>14} {'prefill s':>10}")
    for row in collected:
        tps = row["prefill_tokens_per_second"]
        seconds = row["prefill_duration_s"]
        print(
            f"{row['links_requested']:>6} {row['links_held']:>5} {row['run']:>4} "
            f"{tps if tps else '-':>14} {seconds if seconds else '-':>10}"
        )
    if args.out:
        Path(args.out).write_text(json.dumps(collected, indent=2))
        print(f"\nresults written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())