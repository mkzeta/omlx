# Prefill Accelerator over Several Thunderbolt Links

Status: experimental

A Mac pair joined by several Thunderbolt cables can run the Prefill
Accelerator's data channel over all of them at once. Each cable's address
pair gets its own authenticated connection to the helper, frames are spread
over them, and a chunk's boundary and state tensors arrive over whichever
connection carried them fastest. One cable carries what it always did; four
cables carry up to what four cables measured together.

This is a transport change only: the split, the chunk grid, the model and the
output do not change. A prompt prefills to the same result over one link or
four.

## How it works

- The host opens one connection per Thunderbolt link to the helper's data
  port. The first is the session's own connection and carries the greeting;
  the others join it with a `join` the session answers with `joined`. Every
  connection proves the session token before anything else crosses it.
- Frames go out on the connection with the fewest bytes waiting. A faster
  cable drains its frames sooner and carries more of the next ones; no frame
  waits behind a slow one on a shared queue.
- The connections deliver out of order. A job's chunk frames carry their
  index and the helper's terminal frame says how many chunks precede it, so
  the scheduler still sees each job's chunks in order, complete or not at
  all. A connection that dies mid-frame hands its frames back for the
  connections that are up, and a frame a host send died with goes out on
  another connection; every frame is idempotent per job, so a resend cannot
  duplicate work.
- A connection that drops leaves the pool and comes back on its own while
  the session runs. The session ends with its last connection; the request
  then prefills on the host Mac as it always has.

What one link still limits: a single chunk's tensors travel on one
connection, so a chunk larger than a link can carry it in one piece does not
get faster by adding cables. The chunk grid and the split decide how much
crosses at once; the transport decides how many cables carry it.

## Setting up the cables

Each Thunderbolt cable between the two Macs is its own Thunderbolt Bridge
interface with its own subnet. Give every interface a static IPv4 address on
both Macs, one /24 per cable, for example:

| Cable | Mac A (host) | Mac B (helper) |
|---|---|---|
| 1 | 10.0.1.1/24 | 10.0.1.2/24 |
| 2 | 10.0.2.1/24 | 10.0.2.2/24 |
| 3 | 10.0.3.1/24 | 10.0.3.2/24 |
| 4 | 10.0.4.1/24 | 10.0.4.2/24 |

System Settings > Network on both Macs: each bridge interface gets its static
address, no router. The cluster's own ring already uses these addresses; the
Prefill Accelerator reads the same discovery. A cable left on DHCP has no
routable IPv4 and carries no data connection; the single-connection channel
still reaches the helper over its link-local address.

## Configuration

The `prefill_transport` section of `settings.json` (`~/.omlx/settings.json`,
or the app's data root):

```json
{
  "prefill_transport": {
    "multipath": true,
    "max_links": 4,
    "interfaces": []
  }
}
```

- `multipath` — off runs the data channel on its one connection, exactly as
  before. This is the switch back to the single-path transport.
- `max_links` — most connections the channel opens, 1 to 4.
- `interfaces` — manual `(local_ip, remote_ip)` pairs of the links to use;
  empty discovers the Thunderbolt links between the two Macs and verifies
  each one before using it. Discovery is best effort: a probe that fails
  yields no pair and the channel stays on its one connection.

With the defaults, a pair joined by four verified cables runs four
connections; a pair on one cable or on Wi-Fi runs one. The setting is read
when the helper starts, so changing it restarts the helper (the benchmark
script below does this for you).

A helper daemon (`omlx-cuda-helper`, a Linux machine) serves its data
channel on one connection; multipath is for a Mac helper started by oMLX
over SSH.

## Failure and diagnostics

The server log notes what the transport settled on when the helper
starts: the multipath settings in effect, the links it resolved, and how
many connections came up; a cable that comes back after a drop is noted
too.

- One cable drops: its frames go back for the cables that are up, the job
  runs on, and oMLX reconnects the cable on its own (four attempts, growing
  delays). The server log notes the drop and the links left.
- The last cable drops: the request prefills on this Mac, as when the helper
  is stopped, and the manager retries the helper with its usual backoff.
- The helper's status (`GET /admin/api/prefill-helper/models/{id}`, the row
  in the model's settings) carries `links`, the connections the transport
  holds. Fewer than the cables you plugged in means a cable did not verify or
  did not come up — check its static addresses on both Macs.

## Benchmarking

`scripts/benchmark_prefill_multipath.py` runs the built-in prefill benchmark
on the host Mac for one to four links, restarting the helper between
configurations and collecting the prefill time and tokens per second:

```
python scripts/benchmark_prefill_multipath.py --model <model_id> \
    --links 1 2 3 4 --prompt 65536 --runs 2 --out results.json
```

`--links 1` turns multipath off and is the comparison against the
single-connection transport. The numbers that matter are the prefill time and
tokens per second of the real prompt; `iperf3` over the cables measures only
the raw capacity the transport could use, and a higher `iperf3` number is no
proof of a faster prefill.

Expect the aggregate to fall short of the sum of the cables: one chunk's
tensors travel on one connection, the split's own pacing and the helper's
GPU set the outer limit, and four cables' worth of frames still cross one
pair of Thunderbolt controllers' worth of PCIe and memory paths. Measure, do
not assume linear scaling.