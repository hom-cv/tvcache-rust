"""Collect CPU replay metrics for saved tool traces."""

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
from live_replay import (
    AsyncPersistentCacheClient, HOST, PORT, ReplayCall, _key, _replay, load_terminal_bench_trace,
)

TTL_POLICY = "ttl_and_watermark"
POLICIES = (TTL_POLICY, "lru", "lfu", "cost_aware")
BUDGETS_KIB = (8, 16, 32, 64)
TCP_BUDGET_KIB = 16
TCP_TRIALS = 3


def load_terminal(directory):
    trace = (directory / "events.jsonl").read_bytes()
    events = sorted((json.loads(line) for line in trace.splitlines() if line.strip()),
                    key=lambda row: row["timestamp_ns"])
    manifest = json.loads((directory / "manifest.json").read_text())
    validation = json.loads((directory / "validation.json").read_text())
    starts = {row["trajectory_id"]: row for row in events if row["event"] == "trajectory_start"}
    ends = {row["trajectory_id"]: row for row in events if row["event"] == "trajectory_end"}
    assert validation["valid"] and manifest["cache_mode"] == "off"
    assert starts.keys() == ends.keys() and len(starts) == validation["trajectories"]
    assert sum(row["verifier_passed"] for row in ends.values()) == validation["successful_trajectories"]
    records = sorted((row for row in events if row["event"] == "tool_call"), key=lambda row: row["start_ns"])
    calls = load_terminal_bench_trace(directory)
    assert calls and len(calls) == len(records) == validation["tool_calls"]
    assert all(row["run_id"] == manifest["run_id"] for row in events)
    collection = {}
    if manifest.get("kind") == "terminal_bench_1_full_weight_rl":
        # The producer emits training step v+1 using policy version v.
        batches = manifest.get("training_batches")
        if batches is None:
            batches = {manifest["run_id"]: manifest}
        identities = {}
        for run_id, batch in batches.items():
            version = batch["policy_version"]
            if batch["phase"] != "training" or type(version) is not int or version < 0:
                raise ValueError("Expected a training batch with a nonnegative policy version")
            identities[run_id] = dict(phase="training", training_step=version+1,
                                      epoch=batch["epoch"], policy_version=version)
        for row in events:
            identity = identities[row.get("batch_run_id", manifest["run_id"])]
            if any(row[k] != v for k, v in identity.items()):
                raise ValueError("Events disagree with the declared training batch or policy version")
        if "training_batches" in manifest:
            collection = dict(phase="training", training_batches=batches)
        else:
            collection = identities[manifest["run_id"]]
    else:
        assert manifest["training_steps"] == 0
        assert all(row["training_step"] is None for row in events)
    assert Counter(row["trajectory_id"] for row in records) == Counter({
        key: row["calls"] for key, row in ends.items() if row["calls"]
    })
    assert all(row["cache_status"] == "off" for row in records)

    paths = defaultdict(tuple)
    command_paths = defaultdict(tuple)
    keys = defaultdict(list)
    images = defaultdict(set)
    tasks = defaultdict(list)
    for row, call in zip(records, calls):
        trajectory = row["trajectory_id"]
        ancestors = paths[trajectory]
        parent = ancestors[-1] if ancestors else starts[trajectory]["root_id"]
        assert parent == row["parent_prefix_id"] and row["start_ns"] <= row["end_ns"]
        expected_path = ancestors + (row["prefix_id"],)
        command_path = command_paths[trajectory] + (json.dumps(row["arguments"], sort_keys=True),)
        assert (call.task_id, call.path, call.result, call.cost_ms) == (
            row["task_id"], command_path, row["result"], row["execution_ms"]
        )
        if row["state_mutating"]:
            paths[trajectory] = expected_path
            command_paths[trajectory] = command_path
        keys[(call.task_id, call.path)].append(row)

    for order, (trajectory, start) in enumerate(starts.items()):
        task = start["task_id"]
        images[task].add(start["image_id"])
        tasks[task].append({"wave": start.get("wave", order), "passed": ends[trajectory]["verifier_passed"]})

    conflicts = {key for key, rows in keys.items()
                 if any(row["result"] != rows[0]["result"] for row in rows)}
    # A divergent ancestor is evidence that its downstream state may also differ.
    ineligible = {(task, path) for task, path in keys
                  if any((task, path[:depth]) in conflicts for depth in range(1, len(path) + 1))}
    overlap = consistent_ready = 0
    nodes = []
    for (task, path), rows in keys.items():
        previous_end = float("inf")
        for order, row in enumerate(sorted(rows, key=lambda row: row["start_ns"])):
            if order and row["start_ns"] < previous_end:
                overlap += 1
            elif order and (task, path) not in ineligible and row["result"].get("exit_code", 0) == 0 and not row.get("timed_out", False):
                consistent_ready += 1
            previous_end = min(previous_end, row["end_ns"])
        nodes.append({"task": task, "path": path, "requests": len(rows)})

    ordered = sorted(zip(records, calls), key=lambda pair: pair[0]["start_ns"])
    groups = ["passed" if ends[row["trajectory_id"]]["verifier_passed"] else "failed"
              for row, _ in ordered]
    calls = [call if call.cacheable and (call.task_id, call.path) not in ineligible else
             replace(call, cacheable=False, snapshot_archive_bytes=None) for _, call in ordered]
    assert len(keys) == validation["unique_stateful_keys"]
    probes = [row for row in events if row["event"] == "snapshot_probe"]
    assert len(probes) == validation["snapshot_probes"]

    model_source = manifest.get("model_source") or {}
    jobs = manifest.get("source_slurm_job_ids") or ([manifest["slurm_job_id"]] if manifest.get("slurm_job_id") else [])
    for path in sorted(directory.glob("worker-manifests/*.json")):
        worker = json.loads(path.read_text())
        assert worker["training_steps"] == 0 and worker["cache_mode"] == "off"
        assert worker["model_source"]["model_revision"] == model_source["model_revision"]
        assert worker["slurm_job_id"] in jobs
    return calls, groups, {
        "title": f"Terminal-Bench · {manifest['run_id']}",
        "trace_sha256": hashlib.sha256(trace).hexdigest(),
        "run_id": manifest["run_id"],
        "slurm_job_ids": jobs,
        "kind": manifest.get("kind"),
        "cache_mode": manifest["cache_mode"],
        "training_steps": manifest["training_steps"],
        **collection,
        "model": model_source.get("model_id") or model_source.get("repo_id"),
        "model_revision": model_source.get("model_revision") or model_source.get("revision"),
        "trajectories": len(starts),
        "successful_trajectories": validation["successful_trajectories"],
        "trajectories_without_calls": sum(row["calls"] == 0 for row in ends.values()),
        "unique_keys": len(keys),
        "conflicting_keys": len(conflicts),
        "ineligible_keys": len(ineligible),
        "overlapping_repeats": overlap,
        "ready_repeats": len(calls) - len(keys) - overlap,
        "consistent_ready_repeats": consistent_ready,
        "snapshot_probes": len(probes),
        "cache_eligibility": "successful shell results, with retrospective conflict and descendant exclusion",
        "value_encoding": "serialized commands and Podman stdout plus stderr",
        "budget_enforcement": "insert",
        "recorded_snapshot_bytes": sum(row["snapshot_archive_bytes"] for row in probes),
        "snapshot_offers": sum(call.snapshot_archive_bytes is not None for call in calls),
        "initial_images": len(set().union(*images.values())),
        "tasks": dict(tasks),
        "nodes": nodes,
    }


def load_bird(directory):
    trace = (directory / "queries.jsonl").read_bytes()
    manifest = json.loads((directory / "manifest.json").read_text())
    records = [json.loads(line) for line in trace.splitlines() if line.strip()]
    counts = manifest["counts"]
    groups = [row["status"] for row in records]
    assert records and len(records) == counts["queries"]
    assert Counter(groups) == {key: value for key, value in counts.items() if key in {"ok", "timeout", "error"}}
    assert manifest["connection_scope"] == "query" and manifest["sqlite_immutable"]
    calls = []
    for index, row in enumerate(records):
        assert row["query_id"] == index and row["elapsed_ns"] >= 0
        database = manifest["databases"][row["db_id"]]
        calls.append(ReplayCall(
            task_id=f"bird:{row['db_id']}:{database['sha256']}",
            path=(_key({"sql": row["sql"]}),),
            cost_ms=row["elapsed_ns"] / 1_000_000,
            result={"rows": row.get("rows")},
            cacheable=row["status"] == "ok",
        ))
    outcomes = defaultdict(set)
    for call, group in zip(calls, groups):
        outcomes[(call.task_id, call.path)].add((group, call.result["rows"]))
    conflicts = {key for key, values in outcomes.items() if len(values) > 1}
    calls = [replace(call, cacheable=False) if (call.task_id, call.path) in conflicts else call for call in calls]
    return calls, groups, {
        "title": f"BIRD SQL · {directory.name}",
        "run_id": directory.name,
        "kind": "ordered SQLite query replay, no model",
        "trace_sha256": hashlib.sha256(trace).hexdigest(),
        "dataset_sha256": manifest["dataset_sha256"],
        "passes": manifest["passes"],
        "databases": len(manifest["databases"]),
        "sqlite_version": manifest["sqlite"],
        "file_reads": counts["reads"],
        "unique_keys": len(outcomes),
        "conflicting_keys": len(conflicts),
        "snapshot_probes": 0,
        "recorded_snapshot_bytes": 0,
        "value_note": "Query row counts stand in for result payloads. Sizes are for the proxy values.",
    }


def run_simulator(trace, policy, budget):
    return json.loads(subprocess.check_output([
        str(BINARY), f"--simulate={trace}", f"--eviction-policy={policy}",
        f"--high-watermark-bytes={budget}",
    ]))


def in_process(calls, groups, budgets):
    with TemporaryDirectory(prefix="tvcache-replay-") as temp:
        trace = Path(temp) / "calls.jsonl"
        with trace.open("w") as output:
            for call, group in zip(calls, groups, strict=True):
                json.dump({
                    "task_id": call.task_id, "path": call.path, "value": call.cache_value(),
                    "runtime_ms": int(call.cost_ms), "observed_runtime_us": round(call.cost_ms * 1000),
                    "snapshot_bytes": call.snapshot_archive_bytes, "group": group,
                }, output)
                output.write("\n")

        # Every policy uses the same graph insertion rules.
        full = run_simulator(trace, "none", 0)
        if budgets is None:
            footprint = max(full["peak_cache_bytes"], 1)
            budgets = sorted({max(1, round(footprint * factor)) for factor in (0.25, 0.5, 0.75, 1, 1.25)}
                             | {1024 ** 3, 2 * 1024 ** 3})
        results = []
        for budget in budgets:
            results.append({
                "policy": "no_cache", "budget_bytes": budget,
                "hits": 0, "misses": len(calls), "hit_rate": 0.0,
                "tool_time_saved_ms": 0, "observed_tool_time_saved_us": 0,
                "peak_cache_bytes": 0, "snapshot_bytes_at_peak_cache": 0, "rejected_inserts": 0,
                "peak_snapshot_bytes": 0, "snapshot_insertions": 0,
                "groups": {group: {"hits": 0, "misses": count, "observed_tool_time_saved_us": 0}
                           for group, count in Counter(groups).items()},
            })
            for policy in POLICIES:
                row = run_simulator(trace, policy, budget)
                assert row["hits"] + row["misses"] == len(calls)
                assert 0 <= row["snapshot_bytes_at_peak_cache"] <= row["peak_snapshot_bytes"] <= row["peak_cache_bytes"] <= budget
                results.append(row)
        return results, full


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
            yield process
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


async def tcp_replay(calls, policy, budget_bytes):
    result = await _replay(calls, policy, budget_bytes, replay_recorded_snapshots=True)
    async with AsyncPersistentCacheClient(HOST, PORT) as client:
        dump = await client.dump_all_response()
    graph = json.loads(dump["json"])
    resident = []

    def walk(task, node, path):
        if node["value"] is not None:
            resident.append({"task": task, "path": path})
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
            if policy != TTL_POLICY:
                # These policies enforce the budget on each insert, matching replay.
                assert result.hits == baseline[policy]["hits"] and result.misses == baseline[policy]["misses"]
                assert result.snapshot_insertions == baseline[policy]["snapshot_insertions"]
                assert result.final_used_bytes <= size
                assert final_values.setdefault(policy, resident) == resident
            measurements.append({
                "policy": policy, "budget_bytes": size, "trial": trial + 1,
                "hits": result.hits, "misses": result.misses,
                "p50_ms": result.median_call_latency_ms, "p95_ms": result.p95_call_latency_ms,
                "total_request_ms": sum(result.call_latencies_ms),
                "final_bytes": result.final_used_bytes, "final_snapshot_bytes": result.final_snapshot_bytes,
                "snapshot_insertions": result.snapshot_insertions,
            })
            print(f"TCP {policy} trial {trial + 1}: {result.hits} hits, p50 {result.median_call_latency_ms:.1f} ms", flush=True)
    return measurements, final_values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--trace-dir", type=Path)
    source.add_argument("--bird-dir", type=Path)
    parser.add_argument("--source-revision", help="Git revision of the source trace, if applicable")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    budget_options = parser.add_mutually_exclusive_group()
    budget_options.add_argument("--budgets-kib", type=int, nargs="+")
    budget_options.add_argument("--budgets-bytes", type=int, nargs="+")
    parser.add_argument("--tcp-budget-kib", type=int, default=TCP_BUDGET_KIB)
    parser.add_argument("--tcp-trials", type=int, help="Use zero to skip TCP latency measurements")
    parser.add_argument("--plot", action="store_true", help="Also write the figures and comparison CSV")
    args = parser.parse_args()
    pilot = args.bird_dir is None and (args.trace_dir is None or args.trace_dir.resolve() == PILOT)
    budgets = args.budgets_bytes
    if args.budgets_kib or (pilot and budgets is None):
        budgets = [size * 1024 for size in (args.budgets_kib or BUDGETS_KIB)]
    if budgets:
        budgets = sorted(set(budgets))
    trials = args.tcp_trials if args.tcp_trials is not None else TCP_TRIALS if pilot else 0
    if (budgets and any(size <= 0 for size in budgets)) or trials < 0:
        parser.error("Cache budgets must be positive and the trial count cannot be negative")
    if not BINARY.is_file():
        parser.error(f"Build the release version of TVCache at {BINARY}")

    if args.bird_dir:
        calls, groups, trace = load_bird(args.bird_dir)
    else:
        calls, groups, trace = load_terminal(args.trace_dir or PILOT)
    recorded_us = Counter()
    for call, group in zip(calls, groups, strict=True):
        recorded_us[group] += round(call.cost_ms * 1000)
    trace.update({
        "budget_enforcement": "insert",
        "replay_kind": "serial",
        "source_revision": args.source_revision,
        "server_head": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
        "server_binary_sha256": hashlib.sha256(BINARY.read_bytes()).hexdigest(),
        "tool_calls": len(calls),
        "recorded_tool_ms": sum(recorded_us.values()) / 1000,
        "recorded_tool_ms_by_group": {group: runtime / 1000 for group, runtime in sorted(recorded_us.items())},
    })
    cpu, full = in_process(calls, groups, budgets)
    if trials and args.tcp_budget_kib * 1024 not in {row["budget_bytes"] for row in cpu}:
        parser.error("Select a TCP budget included in the sweep")
    # Keep TVClient's whole-millisecond policy inputs for TCP as well.
    tcp_calls = [replace(call, cost_ms=int(call.cost_ms)) for call in calls]
    tcp, final_values = measure_tcp(tcp_calls, cpu, args.tcp_budget_kib, trials)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "replay-data.json").write_text(json.dumps({
        "trace": trace, "cpu": cpu, "unbounded": full, "tcp": tcp, "final_values": final_values,
    }, indent=2) + "\n")
    if args.plot:
        from plot import render
        render(args.output_dir)


if __name__ == "__main__":
    main()
