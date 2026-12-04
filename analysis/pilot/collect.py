"""Collect CPU replay metrics for a saved terminal trace."""

import argparse
import asyncio
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
import time

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent
OUTPUT = ROOT / "pilot-policy-figures"
PILOT = ROOT / "pilot"
BINARY = REPO / "target/release/tvcache"
sys.path.insert(0, str(REPO / "tests"))
from live_replay import AsyncPersistentCacheClient, HOST, PORT, _replay, load_terminal_bench_trace

TTL_POLICY = "ttl_and_watermark"
POLICIES = (TTL_POLICY, "lru", "lfu", "cost_aware")
BUDGETS_KIB = (8, 16, 32, 64)
TCP_BUDGET_KIB = 16
TCP_TRIALS = 3


def load_pilot(directory):
    trace = (directory / "events.jsonl").read_bytes()
    events = sorted((json.loads(line) for line in trace.splitlines() if line.strip()),
                    key=lambda row: row["timestamp_ns"])
    manifest = json.loads((directory / "manifest.json").read_text())
    validation = json.loads((directory / "validation.json").read_text())
    starts = {row["trajectory_id"]: row for row in events if row["event"] == "trajectory_start"}
    ends = {row["trajectory_id"]: row for row in events if row["event"] == "trajectory_end"}
    assert validation["valid"] and manifest["cache_mode"] == "off" and manifest["training_steps"] == 0
    assert starts.keys() == ends.keys() and len(starts) == validation["trajectories"]
    records = [row for row in events if row["event"] == "tool_call"]
    calls = load_terminal_bench_trace(directory)
    assert calls and len(calls) == len(records) == validation["tool_calls"]
    assert all(row["run_id"] == manifest["run_id"] and row["training_step"] is None for row in events)

    paths = defaultdict(tuple)
    groups = defaultdict(list)
    images = defaultdict(set)
    tasks = defaultdict(list)
    for row, call in zip(records, calls):
        trajectory = row["trajectory_id"]
        ancestors = paths[trajectory]
        if ancestors:
            assert ancestors[-1] == row["parent_prefix_id"]
        expected_path = ancestors + (row["prefix_id"],)
        assert (call.task_id, call.path, call.result, call.cost_ms) == (
            row["task_id"], expected_path, row["result"], row["execution_ms"]
        )
        if row["state_mutating"]:
            paths[trajectory] = expected_path
        groups[(call.task_id, call.path)].append(row)

    for order, (trajectory, start) in enumerate(starts.items()):
        task = start["task_id"]
        images[task].add(start["image_id"])
        tasks[task].append({"wave": start.get("wave", order), "passed": ends[trajectory]["verifier_passed"]})

    overlap = 0
    nodes = []
    for (task, path), rows in groups.items():
        assert all(row["result"] == rows[0]["result"] for row in rows)
        previous_end = float("inf")
        for order, row in enumerate(sorted(rows, key=lambda row: row["start_ns"])):
            if order and row["start_ns"] < previous_end:
                overlap += 1
            previous_end = min(previous_end, row["end_ns"])
        nodes.append({"task": task, "path": path, "requests": len(rows)})

    model_source = manifest.get("model_source", {})
    return calls, {
        "trace_sha256": hashlib.sha256(trace).hexdigest(),
        "run_id": manifest["run_id"],
        "slurm_job_id": manifest["slurm_job_id"],
        "model": model_source.get("model_id"),
        "model_revision": model_source.get("model_revision"),
        "trajectories": len(starts),
        "tool_calls": len(calls),
        "unique_keys": len(groups),
        "overlapping_repeats": overlap,
        "recorded_tool_ms": sum(call.cost_ms for call in calls),
        "snapshot_probes": validation["snapshot_probes"],
        "initial_images": len(set().union(*images.values())),
        "tasks": dict(tasks),
        "nodes": nodes,
        "server_head": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
    }


def in_process(calls, budgets):
    with TemporaryDirectory(prefix="tvcache-pilot-graphs-") as temp:
        trace = Path(temp) / "calls.jsonl"
        trace.write_text("".join(json.dumps({
            "task_id": call.task_id,
            "path": call.path,
            "value": json.dumps({"path": call.path, "task_id": call.task_id, "result": call.result}),
            "runtime_ms": call.cost_ms,
        }) + "\n" for call in calls))
        results = []
        for budget in budgets:
            # The uncached pilot executed every call without going through a cache.
            results.append({
                "policy": "no_cache", "budget_bytes": budget * 1024,
                "hits": 0, "misses": len(calls), "hit_rate": 0.0,
                "tool_time_saved_ms": 0, "peak_cache_bytes": 0, "rejected_inserts": 0,
            })
            for policy in POLICIES:
                row = json.loads(subprocess.check_output([
                    str(BINARY), f"--simulate={trace}", f"--eviction-policy={policy}",
                    f"--high-watermark-bytes={budget * 1024}",
                ]))
                assert row["hits"] + row["misses"] == len(calls)
                assert row["peak_cache_bytes"] <= budget * 1024
                results.append(row)
        return results


@contextmanager
def start_server(policy, budget_bytes):
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((HOST, PORT))
    with TemporaryFile(mode="w+t") as stderr:
        process = subprocess.Popen([
            str(BINARY), f"--eviction-policy={policy}", f"--high-watermark-bytes={budget_bytes}",
        ], stdout=subprocess.DEVNULL, stderr=stderr)
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    stderr.seek(0)
                    raise RuntimeError(stderr.read())
                try:
                    with socket.create_connection((HOST, PORT), timeout=0.2):
                        break
                except OSError:
                    time.sleep(0.05)
            else:
                raise RuntimeError("TVCache startup timed out")
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


async def tcp_replay(calls, policy, budget_bytes):
    result = await _replay(calls, policy, budget_bytes)
    async with AsyncPersistentCacheClient(HOST, PORT) as client:
        dump = await client.dump_all_response()
    graph = json.loads(dump["json"])
    resident = []

    def walk(task, node, path):
        if node["value"] is not None:
            resident.append({"task": task, "path": path})
        assert node["sandbox_id"] is None
        for key, child in node["children"].items():
            walk(task, child, path + (key,))

    for task, tcg in sorted(graph.items()):
        walk(task, tcg["root"], ())
    return result, sorted(resident, key=lambda row: (row["task"], row["path"]))


def measure_tcp(calls, cpu, budget_kib, trials):
    size = budget_kib * 1024
    baseline = {row["policy"]: row for row in cpu if row["budget_bytes"] == size}
    measurements = []
    final_values = {}
    for trial in range(trials):
        # Rotate the order to avoid measuring one policy first every time.
        offset = trial % len(POLICIES)
        for policy in POLICIES[offset:] + POLICIES[:offset]:
            with start_server(policy, size):
                result, resident = asyncio.run(tcp_replay(calls, policy, size))
            assert result.hits + result.misses == len(calls)
            assert result.snapshot_insertions == result.snapshot_hits == 0
            if policy != TTL_POLICY:
                # These policies enforce the budget on each insert, matching replay.
                assert result.hits == baseline[policy]["hits"] and result.misses == baseline[policy]["misses"]
                assert result.final_used_bytes <= size
                assert final_values.setdefault(policy, resident) == resident
            measurements.append({
                "policy": policy, "budget_bytes": size, "trial": trial + 1,
                "hits": result.hits, "misses": result.misses,
                "p50_ms": result.median_call_latency_ms, "p95_ms": result.p95_call_latency_ms,
                "total_request_ms": sum(result.call_latencies_ms),
                "final_bytes": result.final_used_bytes, "snapshot_insertions": result.snapshot_insertions,
            })
            print(f"TCP {policy} trial {trial + 1}: {result.hits} hits, p50 {result.median_call_latency_ms:.1f} ms", flush=True)
    return measurements, final_values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, default=PILOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--budgets-kib", type=int, nargs="+", default=BUDGETS_KIB)
    parser.add_argument("--tcp-budget-kib", type=int, default=TCP_BUDGET_KIB)
    parser.add_argument("--tcp-trials", type=int, default=TCP_TRIALS, help="Use zero to skip TCP latency measurements")
    parser.add_argument("--plot", action="store_true", help="Also write the figures and comparison CSV")
    args = parser.parse_args()
    budgets = sorted(set(args.budgets_kib))
    if any(size <= 0 for size in budgets) or args.tcp_trials < 0:
        parser.error("Cache budgets must be positive and the trial count cannot be negative")
    if args.tcp_trials and args.tcp_budget_kib not in budgets:
        parser.error("Select the TCP budget from --budgets-kib")
    if not BINARY.is_file():
        parser.error(f"Build the release version of TVCache at {BINARY}")

    calls, trace = load_pilot(args.trace_dir)
    # Match the value-only simulator and TVClient's whole-millisecond runtime.
    # Recorded snapshot probes are counted separately from the replay.
    calls = [replace(call, cost_ms=int(call.cost_ms), fork_cost_ms=0.0) for call in calls]
    cpu = in_process(calls, budgets)
    tcp, final_values = measure_tcp(calls, cpu, args.tcp_budget_kib, args.tcp_trials)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "replay-data.json").write_text(json.dumps({
        "trace": trace, "cpu": cpu, "tcp": tcp, "final_values": final_values,
    }, indent=2) + "\n")
    if args.plot:
        from plot import render
        render(args.output_dir)


if __name__ == "__main__":
    main()
