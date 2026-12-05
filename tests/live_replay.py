"""Replays a recorded trace against the REAL tvcache-rust server — not a
simulation. For each (eviction policy, memory budget) combination, this:

  1. launches the actual server binary with that policy/budget as CLI flags
  2. replays every call in the trace against it over the real wire protocol
  3. records real hit/miss outcomes and cumulative time saved
  4. reads back the server's own size accounting via dump_all
  5. shuts the server down and repeats for the next combination

Works for any policy name the server accepts on --eviction-policy — this file
never hardcodes which one. If a policy isn't compiled into the server yet,
main.rs's parse_eviction_policy_config() falls back to ttl_and_watermark; that
fallback is the server's behavior, not something this harness papers over.

Two real constraints of the live server worth knowing before reading results:
  - --high-watermark-mb/--low-watermark-mb are whole megabytes, so a
    budget_bytes under 1MB still becomes a 1MB server budget. The current
    real SQL trace's entire cached payload is ~3.2KB, far below that floor,
    so it cannot exercise eviction on the live server at any budget -- this
    is not a harness bug, confirmed by replaying a synthetic ~4MB payload
    through the same code path and watching eviction actually cap usage.
  - cache_policy_enforcer's eviction loop only ticks every 5s in the
    background; use --pace-every/--pace-seconds so it has a chance to run
    during the replay, not just once at the very end via --settle-seconds.

Usage:
    python tests/live_replay.py --trace-dir /path/to/events \
        --policies ttl_and_watermark --budgets-mb 1 8 64 --out runs/live-sweep.csv
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import statistics
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cache_client import AsyncPersistentCacheClient

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BINARY = REPO_ROOT / "target" / "release" / "tvcache"
HOST = "127.0.0.1"
PORT = 7878


# ---------------------------------------------------------------------------
# Trace loading — a single normalized ReplayCall shape that every adapter
# (SQL, calls.jsonl, terminal-bench) funnels into, so _replay() never needs
# to know which trace source produced a call.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ReplayCall:
    task_id: str
    # Full sequence of keys from root to this call, same contract as the
    # real server's Insert/Find path: Vec<String>. The SQL loaders below
    # produce single-element paths (every call is a stateless read, so depth
    # never exceeds 1); the terminal-bench loader produces real multi-element
    # paths, since its calls are state-mutating and build on each other.
    path: tuple[str, ...]
    cost_ms: float
    result: Any
    # Cost to snapshot/restore a sandbox at this call, if one existed. 0.0
    # means "don't attempt snapshotting for this call" -- the SQL trace has
    # no such data (every call is a stateless read with nothing to
    # snapshot), so this stays 0.0 there unless --fork-cost-multiplier
    # synthesizes it. The terminal-bench loader below attaches real measured
    # snapshot_create_ms where a snapshot_probe event exists for that call.
    fork_cost_ms: float = 0.0
    # Measured archive bytes. None means there is no measured snapshot size.
    snapshot_archive_bytes: int | None = None
    cacheable: bool = True
    result_format: str = "wrapped"
    trajectory_id: str | None = None

    def cache_value(self) -> str | None:
        if self.cacheable:
            if self.result_format == "shell":
                value = self.result["stdout"] + self.result["stderr"]
                return None if value.startswith("Failed to execute") else value
            return json.dumps({"path": self.path, "task_id": self.task_id, "result": self.result})
        return None


def _key(parameters: dict) -> str:
    return hashlib.sha256(
        json.dumps(parameters, sort_keys=True, ensure_ascii=True).encode()
    ).hexdigest()


def load_trace(trace_dir: Path, fork_cost_multiplier: float = 0.0) -> list[ReplayCall]:
    """Loads the raw veRL rollout trace (events-*.jsonl, event=='tool').

    fork_cost_multiplier synthesizes fork_cost_ms = cost_ms * multiplier for
    every call, since this trace has no real fork-cost data (every SQL call
    is a stateless read -- nothing is ever snapshotted in reality). 0.0
    (default) disables snapshot attempts entirely, which is the honest
    setting for this trace; pass a multiplier only to exercise the
    snapshot/fork code path synthetically, same caveat as the CPU
    simulator's generate_synthetic fork_cost_multiplier."""
    records = []
    for f in sorted(trace_dir.glob("events-*.jsonl")):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("event") != "tool":
                continue
            records.append(r)
    if any(r.get("cache", {}).get("status", "off") != "off" for r in records):
        raise ValueError("Use cache-off SQL calls for execution cost replay")
    records.sort(key=lambda r: r["timestamp_ns"])
    return [
        ReplayCall(
            task_id=f"spider-sql:{r.get('db_id', 'unknown')}",
            path=(_key(r["arguments"]),),
            cost_ms=r.get("execution_ms", 0.0),
            result=r.get("result"),
            fork_cost_ms=r.get("execution_ms", 0.0) * fork_cost_multiplier,
            cacheable=r.get("result", {}).get("ok") is True,
            trajectory_id=r.get("trajectory_id"),
        )
        for r in records
    ]


def load_calls_jsonl(
    calls_jsonl: Path, mode: str = "direct", fork_cost_multiplier: float = 0.0
) -> list[ReplayCall]:
    """Loads scripts/replay_cache.py's calls.jsonl output — the only real
    multi-call trace currently available (runs/cache-replay/.../calls.jsonl,
    1440 rows, 20 reps x 24 calls x 3 modes). Only one mode's rows are used
    per call (default 'direct', the uncached ground-truth cost), since this
    harness drives its own fresh server and decides admission/eviction itself
    rather than replaying someone else's cache decisions.

    fork_cost_multiplier: see load_trace's docstring -- same synthetic caveat,
    same default of 0.0 (no snapshot attempts) since this trace has no real
    fork-cost data either."""
    records = [json.loads(line) for line in calls_jsonl.read_text().splitlines() if line.strip()]
    records = [r for r in records if r.get("mode") == mode]
    if mode != "direct":
        raise ValueError("Use direct measurements for uncached execution costs")
    # Repetitions measure the same workload. Select one complete pass.
    repetition = min((r["repetition"] for r in records), default=None)
    records = [r for r in records if r["repetition"] == repetition]
    records.sort(key=lambda r: r["call_index"])
    return [
        ReplayCall(
            task_id="spider-sql:replay",
            path=(_key(r["arguments"]),),
            cost_ms=r["elapsed_ms"],
            result=r.get("result"),
            fork_cost_ms=r["elapsed_ms"] * fork_cost_multiplier,
            cacheable=r.get("result", {}).get("ok") is True,
            trajectory_id=r.get("trajectory_id"),
        )
        for r in records
    ]


def load_terminal_bench_trace(trace_dir: Path) -> list[ReplayCall]:
    """Loads a terminal-bench style trace: trace_dir/events.jsonl with
    trajectory_start/tool_call/snapshot_probe/verification/trajectory_end
    events (schema_version 1, as produced for the 2026-12-03 terminal-bench
    pilot/reference runs).

    Unlike the SQL traces, these calls are real and state-mutating, and the
    trace already tells us exactly how to build the path: each tool_call's
    prefix_id is a rolling hash of the state-mutating chain so far
    (parent_prefix_id -> prefix_id), and state_mutating indicates whether a
    call extends that chain or is just looked up against it (per TVCache's
    own path contract: "stateless calls are looked up against this prefix
    but never extend it"). task_id is the real task name, not scoped to one
    trajectory -- trajectories of the same task share a root_id in this
    trace, which is exactly why two rollouts of the same task can share
    cached prefix nodes.

    fork_cost_ms/snapshot_archive_bytes come from a matching snapshot_probe
    (same trajectory_id and prefix_id) if one exists for that call -- real
    measured snapshot create cost and archive size, not synthesized. Caveat
    carried over from this trace's own analysis: snapshot probes in the
    reference run were measured after each trajectory's edit diverges from
    its sibling, not at the actually-shared prefix nodes, so the attached
    fork cost is representative of this app's snapshot cost, not proof that
    the shared prefix itself was ever snapshotted in reality."""
    events = [json.loads(line) for line in (trace_dir / "events.jsonl").read_text().splitlines() if line.strip()]

    # task_id (not trajectory_id or root_id) is what scopes the cache tree on
    # the real server, and trajectories of the same task share root_id in
    # this trace -- that's what makes the shared prefix below a real hit,
    # not something this loader has to arrange itself.
    snapshot_probes = {
        (e["trajectory_id"], e["prefix_id"]): e for e in events if e["event"] == "snapshot_probe"
    }

    tool_calls = [e for e in events if e["event"] == "tool_call"]
    tool_calls.sort(key=lambda e: e.get("start_ns", e["timestamp_ns"]))

    running_path: dict[str, list[str]] = {}
    calls = []
    for e in tool_calls:
        trajectory_id = e["trajectory_id"]
        path_so_far = running_path.setdefault(trajectory_id, [])
        key = json.dumps(e["arguments"], sort_keys=True) if "arguments" in e else e["prefix_id"]
        node_path = tuple(path_so_far) + (key,)
        if e.get("state_mutating"):
            path_so_far.append(key)

        probe = snapshot_probes.get((trajectory_id, e["prefix_id"]))
        fork_cost_ms = probe["snapshot_create_ms"] if probe else 0.0
        snapshot_archive_bytes = probe["snapshot_archive_bytes"] if probe else None

        calls.append(ReplayCall(
            task_id=e["task_id"],
            path=node_path,
            cost_ms=e["execution_ms"],
            result=e.get("result"),
            fork_cost_ms=fork_cost_ms,
            snapshot_archive_bytes=snapshot_archive_bytes,
            cacheable=(e.get("result", {}).get("exit_code", 0) == 0 and not e.get("timed_out", False)),
            result_format="shell" if "stdout" in e.get("result", {}) else "wrapped",
            trajectory_id=trajectory_id,
        ))
    return calls


# ---------------------------------------------------------------------------
# Server process management
# ---------------------------------------------------------------------------

class LiveServer:
    def __init__(self, binary: Path, policy: str, high_watermark_mb: int, low_watermark_mb: int):
        self.binary = binary
        self.policy = policy
        self.high_watermark_mb = high_watermark_mb
        self.low_watermark_mb = low_watermark_mb
        self.process: subprocess.Popen | None = None

    def __enter__(self) -> "LiveServer":
        self.process = subprocess.Popen(
            [
                str(self.binary),
                f"--eviction-policy={self.policy}",
                f"--high-watermark-mb={self.high_watermark_mb}",
                f"--low-watermark-mb={self.low_watermark_mb}",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._wait_until_ready()
        return self

    def __exit__(self, *exc) -> None:
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def _wait_until_ready(self, timeout: float = 10.0) -> None:
        import socket

        deadline = time.monotonic() + timeout
        last_error = None
        while time.monotonic() < deadline:
            try:
                with socket.create_connection((HOST, PORT), timeout=0.5):
                    return
            except OSError as error:
                last_error = error
                time.sleep(0.1)
        raise RuntimeError(f"server did not become ready within {timeout}s: {last_error}")


# ---------------------------------------------------------------------------
# Replay + metrics
# ---------------------------------------------------------------------------

def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * fraction) - 1]


@dataclass
class LiveRunResult:
    policy_name: str
    budget_bytes: int
    hits: int = 0
    misses: int = 0
    time_saved_ms: float = 0.0
    final_used_bytes: int = 0
    final_snapshot_bytes: int = 0
    # Real wall-clock round-trip time of each find/insert call against the
    # live server — distinct from time_saved_ms, which comes from the
    # trace's recorded tool cost, not from measuring this network call.
    call_latencies_ms: list[float] = field(default_factory=list)
    # Real sandbox/snapshot lifecycle against the live server: a snapshot
    # was created (insert with sandbox_id), a find returned one via
    # longest-prefix match (snapshot_id is not None), and sandboxes the
    # server reports as zero-ref and reclaimable after replay.
    #
    # Caveat: this harness replays every call as an independent find+insert,
    # not "fork once, then execute the rest of the rollout live in that
    # sandbox." So once a snapshot exists at some node, every later call in
    # the same trajectory that walks past it also counts as a snapshot_hit
    # here, even though a real client would only fork once and wouldn't
    # re-query the cache for steps it's already executing locally. Don't
    # read snapshot_hits as "number of times forking actually happened."
    snapshot_insertions: int = 0
    snapshot_hits: int = 0
    reclaimable_sandboxes: int = 0
    # Cumulative admitted archive bytes, including snapshots later evicted.
    real_snapshot_archive_bytes_total: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def dollar_saved(self, dollars_per_ms: float) -> float:
        return self.time_saved_ms * dollars_per_ms

    @property
    def median_call_latency_ms(self) -> float:
        return statistics.median(self.call_latencies_ms) if self.call_latencies_ms else 0.0

    @property
    def p95_call_latency_ms(self) -> float:
        return _percentile(self.call_latencies_ms, 0.95) if self.call_latencies_ms else 0.0


async def _replay(
    calls: list[ReplayCall],
    policy_name: str,
    budget_bytes: int,
    settle_seconds: float = 0.0,
    pace_every: int | None = None,
    pace_seconds: float = 5.5,
    snapshot_multiplier: float = 2.0,
    initial_fork_cost_ms: float = 1000.0,
    replay_recorded_snapshots: bool = False,
) -> LiveRunResult:
    """cache_policy_enforcer's eviction loop ticks every 5s in the background
    (src/cache_policy_enforcer.rs), not synchronously on insert. A replay that
    finishes in milliseconds never gives it a chance to run even once, so the
    budget would silently have no effect on which calls are hits vs misses.
    pace_every/pace_seconds pause every N calls for just over one tick, so
    eviction actually interleaves with the replay instead of only being
    checked once at the very end.

    When replay_recorded_snapshots is set, each miss with a measured archive
    offers a sized snapshot. Otherwise use the fork-time threshold below.

    Snapshot decision mirrors tvclient/snapshot_policy.py's SnapshotPolicy
    exactly: a snapshot pays off once its replay cost exceeds
    snapshot_multiplier x the task's fork-cost estimate. The one difference
    from a value cache is that the fork-cost estimate is the server's own
    EMA (ReportForkCost/GetForkCost, src/tcg/tool_call_graph.rs's
    record_fork_cost), fetched lazily and refreshed after every report --
    same "ask the server, don't keep your own copy" design the real client
    uses, since the EMA is meant to be shared across workers.

    unsnapshotted_runtime_ms accumulates per (task_id, trajectory_id) --
    same as SnapshotPolicy.unsnapshotted_runtime, a single running total per
    rollout that resets on any snapshot, not a per-node counter. A per-node
    counter would never cross its threshold on a flat trace, since a
    repeated exact call becomes a hit (not a miss) the moment it's cached."""
    result = LiveRunResult(policy_name=policy_name, budget_bytes=budget_bytes)
    unsnapshotted_runtime_ms: dict[tuple[str, str | None], float] = {}
    fork_cost_estimate_ms: dict[str, float] = {}

    async def fork_cost_estimate(task_id: str) -> float:
        if task_id not in fork_cost_estimate_ms:
            response = await client.get_fork_cost(task_id)
            fork_cost_estimate_ms[task_id] = float(response["fork_cost_ms"])
        return fork_cost_estimate_ms[task_id] or initial_fork_cost_ms

    async with AsyncPersistentCacheClient(host=HOST, port=PORT, retries=5) as client:
        for i, call in enumerate(calls, start=1):
            start = time.perf_counter()
            found = await client.find(call.task_id, list(call.path))
            if found["type"] == "error":
                raise RuntimeError(found["message"])

            if found["sandbox_id"] is not None:
                result.snapshot_hits += 1
                # find() increments the ref count server-side on any sandbox
                # match (hit or longest-prefix-match miss); release it once
                # done, same as a rollout finishing with its forked sandbox.
                await client.unref_sandbox(call.task_id, found["sandbox_id"])

            if call.cacheable and found["value"] is not None:
                result.hits += 1
                result.time_saved_ms += call.cost_ms
                result.call_latencies_ms.append((time.perf_counter() - start) * 1000)
                continue

            result.misses += 1
            rollout_key = (call.task_id, call.trajectory_id)
            unsnapshotted_runtime_ms[rollout_key] = (
                unsnapshotted_runtime_ms.get(rollout_key, 0.0) + call.cost_ms
            )
            value = call.cache_value()
            if value is None:
                result.call_latencies_ms.append((time.perf_counter() - start) * 1000)
                if pace_every and i % pace_every == 0:
                    await asyncio.sleep(pace_seconds)
                continue
            sandbox_id = None
            # Accumulate on every miss, not just ones with a measured fork
            # cost -- the accumulator represents "cost since the last
            # snapshot," which every executed call contributes to. Whether
            # a snapshot is actually *taken* still requires a real
            # fork_cost_ms at this specific call (no synthesizing one for
            # calls the trace never probed).
            if replay_recorded_snapshots:
                if call.snapshot_archive_bytes is not None:
                    sandbox_id = f"{i:032x}"
            elif call.fork_cost_ms > 0:
                threshold = snapshot_multiplier * await fork_cost_estimate(call.task_id)
                if unsnapshotted_runtime_ms[rollout_key] > threshold:
                    sandbox_id = uuid.uuid4().hex
                    report = await client.report_fork_cost(call.task_id, math.ceil(call.fork_cost_ms))
                    fork_cost_estimate_ms[call.task_id] = float(report["fork_cost_ms"])
            inserted = await client.insert(
                call.task_id, list(call.path), value, sandbox_id, runtime=math.ceil(call.cost_ms),
                snapshot_bytes=call.snapshot_archive_bytes if sandbox_id is not None else None,
            )
            if inserted["type"] == "error":
                raise RuntimeError(inserted["message"])
            if inserted["sandbox_inserted"]:
                unsnapshotted_runtime_ms[rollout_key] = 0.0
                result.snapshot_insertions += 1
                result.real_snapshot_archive_bytes_total += call.snapshot_archive_bytes or 0
            result.call_latencies_ms.append((time.perf_counter() - start) * 1000)
            if pace_every and i % pace_every == 0:
                await asyncio.sleep(pace_seconds)

        if settle_seconds > 0:
            await asyncio.sleep(settle_seconds)

        dump = await client.dump_all_response()
        if dump["type"] == "json":
            cache_dump = json.loads(dump["json"])
            result.final_used_bytes = sum(tcg["size_in_bytes"] for tcg in cache_dump.values())
            result.final_snapshot_bytes = sum(tcg.get("snapshot_bytes", 0) for tcg in cache_dump.values())

        drained = await client.drain_reclaimable_sandboxes()
        if drained["type"] == "reclaimable_sandboxes":
            result.reclaimable_sandboxes = len(drained["sandboxes"])
    return result


def run_live_sweep(
    calls: list[ReplayCall],
    binary: Path,
    policies: list[str],
    budgets_bytes: list[int],
    low_watermark_ratio: float = 0.75,
    pace_every: int | None = None,
    pace_seconds: float = 5.5,
    settle_seconds: float = 5.5,
    snapshot_multiplier: float = 2.0,
    initial_fork_cost_ms: float = 1000.0,
) -> list[LiveRunResult]:
    """Regardless of which policy name is passed, this drives the real server
    the same way — budget and policy are just CLI flags to the same binary.
    Add a new policy to this sweep by adding its name to --policies; nothing
    else in this file needs to change."""
    results = []
    for policy in policies:
        for budget_bytes in budgets_bytes:
            high_mb = max(1, math.ceil(budget_bytes / (1024 * 1024)))
            low_mb = max(0, math.floor(high_mb * low_watermark_ratio))
            with LiveServer(binary, policy, high_mb, low_mb):
                result = asyncio.run(_replay(
                    calls, policy, budget_bytes,
                    settle_seconds=settle_seconds,
                    pace_every=pace_every, pace_seconds=pace_seconds,
                    snapshot_multiplier=snapshot_multiplier,
                    initial_fork_cost_ms=initial_fork_cost_ms,
                ))
            results.append(result)
    return results


def export_csv(results: list[LiveRunResult], path: Path, dollars_per_ms: float = 0.0) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "policy", "budget_bytes", "hits", "misses", "hit_rate",
            "time_saved_ms", "dollar_saved", "final_used_bytes", "final_snapshot_bytes",
            "median_call_latency_ms", "p95_call_latency_ms",
            "snapshot_insertions", "snapshot_hits", "reclaimable_sandboxes",
            "real_snapshot_archive_bytes_total",
        ])
        for r in results:
            writer.writerow([
                r.policy_name, r.budget_bytes, r.hits, r.misses,
                f"{r.hit_rate:.4f}", f"{r.time_saved_ms:.2f}",
                f"{r.dollar_saved(dollars_per_ms):.4f}", r.final_used_bytes, r.final_snapshot_bytes,
                f"{r.median_call_latency_ms:.4f}", f"{r.p95_call_latency_ms:.4f}",
                r.snapshot_insertions, r.snapshot_hits, r.reclaimable_sandboxes,
                r.real_snapshot_archive_bytes_total,
            ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, help="Directory of raw events-*.jsonl rollout traces")
    parser.add_argument("--calls-jsonl", type=Path, help="A replay_cache.py calls.jsonl file (direct-mode rows used)")
    parser.add_argument("--terminal-bench-dir", type=Path,
                        help="Directory containing a terminal-bench events.jsonl (trajectory_start/tool_call/"
                             "snapshot_probe schema)")
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--policies", nargs="+", default=["ttl_and_watermark"])
    parser.add_argument("--budgets-bytes", type=int, nargs="+",
                        default=[1_000_000, 10_000_000, 100_000_000])
    parser.add_argument("--dollars-per-ms", type=float, default=0.0001)
    parser.add_argument("--pace-every", type=int, default=None,
                        help="Pause every N calls so the 5s eviction loop can run; omit to disable pacing")
    parser.add_argument("--pace-seconds", type=float, default=5.5)
    parser.add_argument("--settle-seconds", type=float, default=5.5,
                        help="Wait after the last call before reading final size, so eviction gets one last tick")
    parser.add_argument("--fork-cost-multiplier", type=float, default=0.0,
                        help="Synthesize fork_cost_ms = cost_ms * multiplier for every call, since the current "
                             "real traces have no real fork-cost data. 0.0 (default) disables snapshot attempts.")
    parser.add_argument("--snapshot-multiplier", type=float, default=2.0,
                        help="Snapshot once un-checkpointed replay cost exceeds this x the fork-cost estimate, "
                             "matching tvclient/snapshot_policy.py's SNAPSHOT_COST_MULTIPLIER default.")
    parser.add_argument("--out", type=Path, default=Path("runs/live-sweep.csv"))
    args = parser.parse_args()

    if not args.binary.exists():
        raise SystemExit(f"Server binary not found at {args.binary}; run `cargo build --release` first")
    sources = [args.trace_dir, args.calls_jsonl, args.terminal_bench_dir]
    if sum(bool(s) for s in sources) != 1:
        raise SystemExit("Pass exactly one of --trace-dir, --calls-jsonl, or --terminal-bench-dir")

    if args.trace_dir:
        calls = load_trace(args.trace_dir, fork_cost_multiplier=args.fork_cost_multiplier)
    elif args.calls_jsonl:
        calls = load_calls_jsonl(args.calls_jsonl, fork_cost_multiplier=args.fork_cost_multiplier)
    else:
        calls = load_terminal_bench_trace(args.terminal_bench_dir)
    if not calls:
        raise SystemExit("No tool-call events found in the given trace")

    results = run_live_sweep(
        calls, args.binary, args.policies, args.budgets_bytes,
        pace_every=args.pace_every, pace_seconds=args.pace_seconds,
        settle_seconds=args.settle_seconds, snapshot_multiplier=args.snapshot_multiplier,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    export_csv(results, args.out, dollars_per_ms=args.dollars_per_ms)
    for r in results:
        print(r.policy_name, r.budget_bytes, f"hit_rate={r.hit_rate:.2f}",
              f"time_saved_ms={r.time_saved_ms:.0f}", f"final_used_bytes={r.final_used_bytes}",
              f"final_snapshot_bytes={r.final_snapshot_bytes}",
              f"median_latency_ms={r.median_call_latency_ms:.3f}",
              f"p95_latency_ms={r.p95_call_latency_ms:.3f}",
              f"snapshot_insertions={r.snapshot_insertions}",
              f"snapshot_hits={r.snapshot_hits}",
              f"reclaimable_sandboxes={r.reclaimable_sandboxes}",
              f"real_snapshot_archive_bytes_total={r.real_snapshot_archive_bytes_total}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
