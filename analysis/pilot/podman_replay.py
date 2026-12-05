"""Run a matched CPU comparison on selected, locally staged Terminal-Bench tasks."""

import argparse
import asyncio
from collections import defaultdict
from itertools import chain
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from collect import REPO, start_server, load_terminal

sys.path.insert(0, str(REPO.parent / "tvclient"))
from tvclient import SandboxManager, TestToolCall, TVCacheClient
from tvclient.podman_sandbox import PodmanSandbox, ShellToolCall
from tvclient.protocol import SandboxEvictionRecord

MODES = ("off", "values", "snapshots")
VERIFIER = "__verifier__"


def load_attempts(directory, tasks):
    _, _, source = load_terminal(directory)
    attempts = {}
    observed = defaultdict(set)
    paths = defaultdict(tuple)
    for line in (directory / "events.jsonl").open():
        row = json.loads(line)
        if row["task_id"] not in tasks or row["event"] not in {"tool_call", "verification"}:
            continue
        rollout = row["trajectory_id"]
        verify = row["event"] == "verification"
        path = paths[rollout] + ((VERIFIER if verify else row["prefix_id"]),)
        if not verify:
            if not row["state_mutating"]:
                raise ValueError("This replay expects Terminal-Bench shell calls with stateful paths")
            paths[rollout] = path
            observed[(row["task_id"], path)].add(json.dumps(row["result"], sort_keys=True))
        attempts.setdefault(rollout, []).append({
            "event": row["event_id"], "trajectory": rollout, "task_id": row["task_id"],
            "path": path, "command": None if verify else row["arguments"]["command"],
            "start_ns": row["start_ns"], "end_ns": row["end_ns"],
            "expected": {"exit_code": row["exit_code"]} if verify else row["result"],
        })
    requests = list(chain.from_iterable(attempts.values()))
    if not requests:
        raise ValueError("No calls for the selected tasks")
    points = defaultdict(int)
    for request in requests:
        points[request["start_ns"]] += 1
        points[request["end_ns"]] -= 1
        key = request["task_id"], request["path"]
        request["cacheable"] = request["command"] is not None and len(observed[key]) == 1 and request["expected"]["exit_code"] == 0

    # Shorten idle gaps between waves, preserving simultaneous work and all
    # intervals during which a selected tool call or verifier was running.
    offset = previous = min(points)
    active = 0
    clock = {}
    for point in sorted(points):
        if not active:
            offset += max(0, point - previous - 3_000_000_000)
        clock[point] = (point - offset) // 1000
        active += points[point]
        previous = point
    for request in requests:
        request["arrival_us"] = clock[request["start_ns"]]
        request["completion_us"] = clock[request["end_ns"]]
    return attempts, source


def execute_call(row):
    if row["command"] is None:
        return TestToolCall()
    return ShellToolCall(row["command"])


async def execute(environment, row):
    start = perf_counter()
    status, stdout, stderr = await asyncio.wait_for(environment.execute_result(execute_call(row)), timeout=180)
    return {"exit_code": status, "stdout": stdout, "stderr": stderr}, round((perf_counter() - start) * 1_000_000)


def verify_equal(actual, expected, row):
    if actual["exit_code"] != expected["exit_code"]:
        raise RuntimeError(f"Exit status changed at event {row['event']} ({row['trajectory']})"
                           f" from {expected['exit_code']} to {actual['exit_code']}\n{actual['stderr'][:500]}")


async def validate_snapshots(sandbox, attempts, donors):
    profiles = {}
    for history in attempts.values():
        for depth, row in enumerate(history):
            if row["event"] not in donors:
                continue
            if depth + 1 >= len(history) or row["command"] is None:
                raise ValueError("Each snapshot needs a downstream command or verifier")
            producer = sandbox(row["task_id"])
            await producer.start()
            try:
                for step in history[:depth + 1]:
                    actual, _ = await execute(producer, step)
                    verify_equal(actual, step["expected"], step)
                started = perf_counter()
                handle = await producer.fork()
                creation_us = round((perf_counter() - started) * 1_000_000)
                size = handle.get_snapshot_size_bytes()
                restored = sandbox(row["task_id"], handle.get_id())
                try:
                    started = perf_counter()
                    await restored.start()
                    restore_us = round((perf_counter() - started) * 1_000_000)
                    for step in history[depth + 1:]:
                        direct, _ = await execute(producer, step)
                        restored_result, _ = await execute(restored, step)
                        verify_equal(direct, step["expected"], step)
                        if direct["exit_code"] != restored_result["exit_code"] or (
                            step["command"] is not None and direct != restored_result
                        ):
                            raise RuntimeError(f"Snapshot continuation changed event {step['event']}")
                finally:
                    await restored.stop()
                    await handle.stop()
            finally:
                await producer.stop()
            profiles[row["event"]] = {
                "snapshot_bytes": size, "snapshot_create_us": creation_us,
                "snapshot_restore_us": restore_us, "continuation_verified": True,
            }
    if profiles.keys() != donors:
        raise ValueError("A chosen snapshot event is missing from the selected tasks")
    return profiles


async def run_mode(sandbox, attempts, mode, donors, policy, budget):
    start = perf_counter()
    timeline = []
    handles = {}
    true_restore_attempts = set()
    lock = asyncio.Lock()
    peak = {"total_bytes": 0, "snapshot_bytes": 0}
    manager = SandboxManager(sandbox) if mode != "off" else None

    async def wait_until(offset_us):
        await asyncio.sleep(max(0, start + offset_us / 1_000_000 - perf_counter()))

    async def rollout(history):
        client = TVCacheClient() if manager else None
        env = None
        depth = 0
        prior = []
        try:
            for row in history:
                await wait_until(row["arrival_us"])
                began = perf_counter()
                task = row["task_id"]
                path = list(row["path"])
                metrics = {
                    "event": row["event"], "begin_us": round((began - start) * 1_000_000),
                    "tool_us": 0, "prefix_replay_us": 0, "prefix_commands_replayed": 0,
                    "commands_skipped_by_snapshot": 0, "create_us": 0, "restore_us": 0,
                    "startup_us": 0, "lookup_us": 0, "insert_us": 0, "hit": False,
                    "snapshot_inserted": False, "offered_snapshot_bytes": 0,
                }
                value = None
                if client:
                    lookup_start = perf_counter()
                    async with await client.find(task, path) as found:
                        metrics["lookup_us"] = round((perf_counter() - lookup_start) * 1_000_000)
                        if row["cacheable"] and found.value is not None:
                            value = json.loads(found.value)
                            metrics["hit"] = True
                        elif mode == "snapshots" and found.sandbox_path:
                            checkpoint_depth = len(found.sandbox_path)
                            if depth < checkpoint_depth < len(path):
                                restored = sandbox(task, found.sandbox_id)
                                restore_start = perf_counter()
                                await restored.start()
                                metrics["restore_us"] = round((perf_counter() - restore_start) * 1_000_000)
                                if env is not None:
                                    await env.stop()
                                env = restored
                                metrics["commands_skipped_by_snapshot"] = checkpoint_depth - depth
                                depth = checkpoint_depth
                                true_restore_attempts.add(row["trajectory"])
                if value is None:
                    if env is None:
                        env = sandbox(task)
                        boot = perf_counter()
                        await env.start()
                        metrics["startup_us"] = round((perf_counter() - boot) * 1_000_000)
                    for replayed in prior[depth:]:
                        actual, duration = await execute(env, replayed)
                        verify_equal(actual, replayed["expected"], replayed)
                        metrics["prefix_replay_us"] += duration
                        metrics["prefix_commands_replayed"] += 1
                    value, metrics["tool_us"] = await execute(env, row)
                    verify_equal(value, row["expected"], row)
                    depth = len(path)
                    snapshot = None
                    if mode == "snapshots" and row["event"] in donors:
                        create_start = perf_counter()
                        snapshot = await env.fork()
                        metrics["create_us"] = round((perf_counter() - create_start) * 1_000_000)
                        metrics["offered_snapshot_bytes"] = snapshot.get_snapshot_size_bytes()
                    # Keep a path node for stateful calls whose output is not
                    # reusable. A later value or snapshot can extend that path.
                    if client and row["command"] is not None:
                        await wait_until(row["completion_us"])
                        async with lock:
                            insert_start = perf_counter()
                            inserted = await client.insert(
                                task, path, json.dumps(value, sort_keys=True) if row["cacheable"] else None,
                                snapshot.get_id() if snapshot is not None else None,
                                metrics["tool_us"] // 1000,
                                snapshot_bytes=metrics["offered_snapshot_bytes"] if snapshot is not None else None,
                            )
                            metrics["insert_us"] = round((perf_counter() - insert_start) * 1_000_000)
                            metrics["snapshot_inserted"] = inserted.sandbox_inserted
                            if snapshot is not None:
                                if inserted.sandbox_inserted:
                                    handles[snapshot.get_id()] = SandboxEvictionRecord(task, path, snapshot.get_id())
                                else:
                                    await snapshot.stop()
                            if mode == "snapshots":
                                await manager.drain_once()
                            graphs = (await client.dump_all()).values()
                            peak["total_bytes"] = max(peak["total_bytes"], sum(graph["size_in_bytes"] for graph in graphs))
                            peak["snapshot_bytes"] = max(peak["snapshot_bytes"], sum(graph["snapshot_bytes"] for graph in graphs))
                verify_equal(value, row["expected"], row)
                metrics["exit_code"] = value["exit_code"]
                metrics["observation_equal"] = value == row["expected"] if row["command"] is not None else None
                metrics["result"] = value
                metrics["end_us"] = round((perf_counter() - start) * 1_000_000)
                timeline.append(metrics)
                prior.append(row)
        finally:
            if env is not None:
                await env.stop()
            if client is not None:
                await client.close()

    running = [asyncio.create_task(rollout(history)) for history in attempts.values()]
    try:
        await asyncio.gather(*running)
    finally:
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        if manager is not None:
            if handles:
                async with TVCacheClient() as client:
                    await client.mark_sandboxes_evicted(list(handles.values()))
                await manager.drain_once()
            await manager.close()
    return {
        "mode": mode, "policy": policy, "budget_bytes": budget, "peak": peak,
        "restored_trajectories": sorted(true_restore_attempts),
        "timeline": sorted(timeline, key=lambda row: (row["begin_us"], row["event"])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True, help="JSON mapping task IDs to local image, workdir, and verifier")
    parser.add_argument("--snapshot-event", type=int, nargs="+", required=True)
    parser.add_argument("--podman", default="podman")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--policy", default="lru")
    parser.add_argument("--budget-bytes", type=int, default=1024 ** 3)
    args = parser.parse_args()

    task_config = json.loads(args.tasks.read_text())
    attempts, source = load_attempts(args.trace_dir, task_config)
    donors = set(args.snapshot_event)
    with TemporaryDirectory(prefix="tvcache-terminal-snapshots-") as directory:
        class TraceSandbox(PodmanSandbox):
            task_images = {task: (config["image"], config["workdir"]) for task, config in task_config.items()}
            task_verifiers = {task: config["verifier"] for task, config in task_config.items()}
            snapshot_directory = Path(directory)
            podman_command = (args.podman,)

        for config in task_config.values():
            config["local_image_id"] = subprocess.check_output(
                [args.podman, "image", "inspect", "--format", "{{.Id}}", config["image"]], text=True
            ).strip()
        profiles = asyncio.run(validate_snapshots(TraceSandbox, attempts, donors))
        print(f"Verified {len(profiles)} snapshot continuations", flush=True)
        requests = {row["event"]: row for row in chain.from_iterable(attempts.values())}
        saved = {
            "trace": {key: source[key] for key in ("trace_sha256", "run_id", "model_revision", "slurm_job_ids", "cache_mode", "training_steps")},
            "tasks": task_config, "attempts": attempts, "profiles": profiles, "runs": [],
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for mode in MODES:
            if mode == "off":
                run = asyncio.run(run_mode(TraceSandbox, attempts, mode, donors, args.policy, args.budget_bytes))
            else:
                with start_server(args.policy, args.budget_bytes):
                    run = asyncio.run(run_mode(TraceSandbox, attempts, mode, donors, args.policy, args.budget_bytes))
            saved["runs"].append(run)
            (args.output_dir / "podman-replay.json").write_text(json.dumps(saved, indent=2) + "\n")
            verifier = [row for row in run["timeline"] if requests[row["event"]]["command"] is None]
            print(f"{mode}: {sum(row['hit'] for row in run['timeline'])} hits, "
                  f"{sum(row['exit_code'] == 0 for row in verifier)}/{len(verifier)} verifiers passed, "
                  f"{len(run['restored_trajectories'])} restored rollouts", flush=True)


if __name__ == "__main__":
    main()
