"""Execute a recorded workload through the real TVCache client on CPU.

Snapshot placements, sizes and timings are outputs of this program. No
snapshot measurements or selected donor events are needed as input.
"""

import argparse
import asyncio
from collections import defaultdict
from contextlib import nullcontext
from contextvars import ContextVar
from contextlib import suppress
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import time

from collect import BINARY, POLICIES, REPO, load_terminal, start_server

sys.path.insert(0, str(REPO.parent / "tvclient"))
from tvclient import SandboxManager, TestToolCall, TvcacheToolExecutor, TVCacheClient
from tvclient.podman_sandbox import PodmanSandbox, ShellToolCall
from tvclient.layered_podman_sandbox import LayeredPodmanSandbox
from tvclient.protocol import FindResponse, InsertResult

ACTIVE = ContextVar("replay_request", default=None)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class RecordedShellCall(ShellToolCall):
    def __init__(self, row):
        super().__init__(row["arguments"]["command"])
        self.source = row

    def will_mutate_state(self):
        return self.source["state_mutating"]


class IndependentVerifier(TestToolCall):
    def __init__(self, row):
        super().__init__(cache_result=False)
        self.source = row


def load_workload(directory, tasks, attempts_per_task=None):
    # Validate the saved run and provenance, but do not use its retrospective
    # conflicting-output filter to give the real client future knowledge.
    _, _, provenance = load_terminal(directory)
    attempts = defaultdict(list)
    for line in (directory / "events.jsonl").open():
        row = json.loads(line)
        if row["task_id"] in tasks and row["event"] in {"tool_call", "verification"}:
            attempts[row["trajectory_id"]].append(row)
    selected = {}
    counts = defaultdict(int)
    for name, rows in sorted(attempts.items(), key=lambda item: min(r["start_ns"] for r in item[1])):
        rows.sort(key=lambda row: row["start_ns"])
        task = rows[0]["task_id"]
        if attempts_per_task is not None and counts[task] >= attempts_per_task:
            continue
        if rows[-1]["event"] != "verification":
            raise ValueError(f"No final verifier: {name}")
        selected[name] = rows
        counts[task] += 1
    if set(counts) != set(tasks):
        raise ValueError("One or more selected tasks have no complete attempts")
    return selected, provenance


def compare(reference, candidate):
    expected = {row["event_id"]: row for row in reference["requests"]}
    differences = []
    for row in candidate["requests"]:
        prior = expected[row["event_id"]]
        # pytest includes elapsed time in its output; compare verifier status.
        equal = (row["exit_code"] == prior["exit_code"] if row["verifier"]
                 else row["value"] == prior["value"])
        if not equal:
            differences.append({"event_id": row["event_id"], "verifier": row["verifier"],
                                "reference": prior["value"], "candidate": row["value"]})
    if len(candidate["requests"]) != len(expected):
        raise ValueError("Incomplete candidate replay")
    return differences


async def run_trial(config, attempts, mode, policy, budget, directory, idle_cap=None,
                    fixed_threshold=None, server_pid=None, snapshot_strategy="reuse", snapshot_backend="layered"):
    directory.mkdir(parents=True, exist_ok=False)
    snapshots = directory / "snapshots"
    snapshots.mkdir()
    operations, requests, samples, cleanup_errors, snapshot_decisions = [], [], [], [], []
    live_handles, cold_handles = set(), set()
    start = time.perf_counter()

    def stamp(kind, began, **fields):
        row = ACTIVE.get()
        event = {"kind": kind, "begin_seconds": began - start,
                 "seconds": time.perf_counter() - began,
                 "request_event": None if row is None else row["event_id"], **fields}
        operations.append(event)
        return event

    class MeasuredClient(TVCacheClient):
        async def _send_request(self, request):
            began = time.perf_counter()
            try:
                result = await super()._send_request(request)
                extra = {}
                if isinstance(result, FindResponse):
                    extra = {"value_found": result.value is not None, "snapshot_id": result.sandbox_id,
                             "snapshot_depth": len(result.sandbox_path or [])}
                elif isinstance(result, InsertResult):
                    extra = {"value_inserted": result.value_inserted, "snapshot_inserted": result.sandbox_inserted}
                stamp("rpc", began, opcode=request[0], **extra)
                return result
            except BaseException as error:
                stamp("rpc", began, opcode=request[0], error=repr(error))
                raise

    backend_class = LayeredPodmanSandbox if snapshot_backend == "layered" else PodmanSandbox

    class MeasuredSandbox(backend_class):
        task_images = {task: (settings["image"], settings["workdir"])
                       for task, settings in config["tasks"].items()}
        task_verifiers = {task: settings["verifier"] for task, settings in config["tasks"].items()}
        snapshot_directory = snapshots
        podman_command = tuple(config["podman_command"])
        network = config["network"]
        initial_root_mtime = config["initial_root_mtime"]
        tool_timeout_seconds = 45
        verifier_timeout_seconds = {task: settings["verifier_timeout_seconds"]
                                    for task, settings in config["tasks"].items()}

        async def start(self):
            restoring = self.env_id is not None
            parent = self.env_id
            began = time.perf_counter()
            await super().start()
            live_handles.add((self.task_name, self.env_id))
            stamp("restore" if restoring else "startup", began, sandbox_id=self.env_id, parent=parent)

        async def fork(self):
            began = time.perf_counter()
            handle = await super().fork()
            cold_handles.add((self.task_name, handle.env_id))
            stamp("create", began, sandbox_id=handle.env_id, snapshot_bytes=handle.get_snapshot_size_bytes())
            return handle

        async def execute_result(self, call):
            began = time.perf_counter()
            verifier = isinstance(call, TestToolCall)
            if verifier:
                # The task's hidden tests are unavailable to the agent. Stage
                # them only for the independent final verification.
                await self._podman("cp", config["tasks"][self.task_name]["tests"], f"{self.env_id}:/tests")
            result = await super().execute_result(call)
            row = ACTIVE.get()
            stamp("verify" if verifier else "execute", began,
                  source_event=call.source["event_id"], exit_code=result[0],
                  stdout=result[1], stderr=result[2],
                  prefix_replay=call.source["event_id"] != row["event_id"])
            return result

        async def stop(self):
            key = self.task_name, self.env_id
            began = time.perf_counter()
            try:
                await super().stop()
            except BaseException as error:
                cleanup_errors.append({"sandbox": key, "error": repr(error)})
                raise
            live_handles.discard(key)
            cold_handles.discard(key)
            stamp("delete", began, sandbox_id=key[1])

    manager = SandboxManager(MeasuredSandbox) if mode != "off" else None
    if manager:
        manager.client = MeasuredClient()
    monitor = MeasuredClient() if manager else None
    stop_monitor = asyncio.Event()

    async def maintenance():
        # One owner drains evicted archives throughout execution. Monitoring
        # costs occur inside the measured interval and use a separate connection.
        while not stop_monitor.is_set():
            if manager:
                await manager.drain_once()
                graph = await monitor.dump_all()
                rss = None
                if server_pid:
                    for line in Path(f"/proc/{server_pid}/status").read_text().splitlines():
                        if line.startswith("VmRSS:"):
                            rss = int(line.split()[1]) * 1024
                archive_bytes = 0
                for path in snapshots.iterdir():
                    with suppress(FileNotFoundError):
                        archive_bytes += path.stat().st_size
                layered_bytes = 0
                if snapshot_backend == "layered":
                    for path in snapshots.glob("tvcache-snapshot-*.json"):
                        with suppress(FileNotFoundError):
                            item = json.loads(path.read_text())
                            layered_bytes += item.get("layer_bytes", 0) + path.stat().st_size
                samples.append({"seconds": time.perf_counter() - start,
                                "cache_bytes": sum(g["size_in_bytes"] for g in graph.values()),
                                "snapshot_bytes": sum(g["snapshot_bytes"] for g in graph.values()),
                                "server_rss_bytes": rss,
                                "snapshot_storage_bytes": archive_bytes if snapshot_backend == "archive" else None,
                                "snapshot_storage_accounted_bytes": layered_bytes if snapshot_backend == "layered" else archive_bytes})
            try:
                await asyncio.wait_for(stop_monitor.wait(), timeout=.25)
            except asyncio.TimeoutError:
                pass

    earliest = min(rows[0]["start_ns"] for rows in attempts.values())

    def gap(seconds):
        return max(0., seconds) if idle_cap is None else min(idle_cap, max(0., seconds))

    async def rollout(rows):
        await asyncio.sleep(gap((rows[0]["start_ns"] - earliest) / 1e9))
        history = []
        async with TvcacheToolExecutor(
            MeasuredSandbox, RecordedShellCall, rows[0]["task_id"],
            cache_enabled=mode != "off", snapshots_enabled=mode == "snapshots",
            client=MeasuredClient(), adaptive=fixed_threshold is None,
            fixed_threshold_seconds=fixed_threshold or 0.,
            snapshot_strategy=snapshot_strategy,
        ) as executor:
            previous = None
            for row in rows:
                if previous is not None:
                    await asyncio.sleep(gap((row["start_ns"] - previous["end_ns"]) / 1e9))
                token = ACTIVE.set(row)
                try:
                    call = IndependentVerifier(row) if row["event"] == "verification" else RecordedShellCall(row)
                    before = executor.total_executions
                    began = time.perf_counter()
                    decision_start = len(executor.snapshot_decisions)
                    value = await executor.lookup_or_execute(history + [call])
                    snapshot_decisions.extend({"request_event":row["event_id"], **d}
                        for d in executor.snapshot_decisions[decision_start:])
                    executions = [e for e in operations if e["request_event"] == row["event_id"]
                                  and e["kind"] in {"execute", "verify"} and not e["prefix_replay"]]
                    status = executions[-1]["exit_code"] if executions else None
                    requests.append({"event_id": row["event_id"], "trajectory": row["trajectory_id"],
                                     "begin_seconds": began - start, "seconds": time.perf_counter() - began,
                                     "value": value, "exit_code": status,
                                     "verifier": isinstance(call, TestToolCall),
                                     "hit": executor.total_executions == before,
                                     "source_output_changed": (status != row["exit_code"] if isinstance(call, TestToolCall)
                                         else value != format_source_value(row["result"]))})
                    if not isinstance(call, TestToolCall):
                        history.append(call)
                    previous = row
                finally:
                    ACTIVE.reset(token)

    task = asyncio.create_task(maintenance())
    workers = [asyncio.create_task(rollout(rows)) for rows in attempts.values()]
    error = None
    try:
        await asyncio.gather(*workers)
    except BaseException as failure:
        error = failure
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
    finally:
        workload_seconds = time.perf_counter() - start
        stop_monitor.set()
        try:
            await task
        except BaseException as failure:
            error = error or failure
        if manager:
            try:
                while await manager.evict(limit=65535):
                    await manager.drain_once()
                for _ in range(3):
                    await manager.drain_once()
                    if not manager.pending_deletions:
                        break
                if manager.pending_deletions:
                    raise RuntimeError("Snapshot deletion retries exhausted")
            except BaseException as failure:
                error = error or failure
            finally:
                await manager.close()
                await monitor.close()
        # Retry any backend deletion missed by executor's background cleanup.
        for name, handle in list(live_handles | cold_handles):
            try:
                await MeasuredSandbox(name, handle).stop()
            except BaseException as failure:
                error = error or failure
        if live_handles or cold_handles or list(snapshots.iterdir()):
            error = error or RuntimeError("Sandbox resources remain after cleanup")
        total_seconds = time.perf_counter() - start

    summary = {
        "mode": mode, "policy": policy if manager else "off", "budget_bytes": budget if manager else 0,
        "completed": error is None, "error": None if error is None else repr(error),
        "wall_seconds_including_cleanup": total_seconds,
        "workload_wall_seconds": workload_seconds, "final_cleanup_seconds": total_seconds - workload_seconds,
        "hits": sum(r["hit"] for r in requests), "requests": len(requests),
        "snapshots_created": sum(e["kind"] == "create" for e in operations),
        "snapshots_restored": sum(e["kind"] == "restore" for e in operations),
        "prefix_commands_replayed": sum(e.get("prefix_replay", False) for e in operations),
        "tool_execution_seconds": sum(e["seconds"] for e in operations if e["kind"] == "execute"),
        "verifier_seconds": sum(e["seconds"] for e in operations if e["kind"] == "verify"),
        "snapshot_create_seconds": sum(e["seconds"] for e in operations if e["kind"] == "create"),
        "snapshot_restore_seconds": sum(e["seconds"] for e in operations if e["kind"] == "restore"),
        "rpc_seconds": sum(e["seconds"] for e in operations if e["kind"] == "rpc"),
        "sampled_peak_cache_bytes": max((s["cache_bytes"] for s in samples), default=0),
        "sampled_peak_retained_snapshot_bytes": max((s["snapshot_bytes"] for s in samples), default=0),
        "sampled_peak_snapshot_storage_bytes": (max((s["snapshot_storage_bytes"] for s in samples), default=0)
            if snapshot_backend == "archive" else None),
        "sampled_peak_snapshot_storage_accounted_bytes": max((s["snapshot_storage_accounted_bytes"] for s in samples), default=0),
        "snapshot_backend": snapshot_backend, "snapshot_strategy": snapshot_strategy,
        "sampled_peak_server_rss_bytes": max((s["server_rss_bytes"] or 0 for s in samples), default=0),
        "cleanup_errors": cleanup_errors,
    }
    result = {"summary": summary, "requests": requests, "operations": operations, "samples": samples, "snapshot_decisions": snapshot_decisions}
    (directory / "measurements.json").write_text(json.dumps(result, indent=2) + "\n")
    if error:
        raise RuntimeError(f"Replay incomplete; saved evidence: {directory / 'measurements.json'}") from error
    return result


def format_source_value(result):
    text = result["stdout"] + result["stderr"]
    return f"Failed to execute (exit {result['exit_code']})\n{text}" if result["exit_code"] else text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-strategy", choices=("reuse", "adaptive"), default="reuse")
    parser.add_argument("--snapshot-backend", choices=("layered", "archive"), default="layered")
    parser.add_argument("--trace-dir", type=Path, default=Path("tb1-v3-dataset500"))
    parser.add_argument("--environments", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--attempts-per-task", type=int)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--budgets", nargs="+", type=int, default=[2**30, 2**31])
    parser.add_argument("--budget-reference-bytes", type=int,
                        help="Add 25/50/75/100/125%% of a measured full-cache footprint")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--idle-cap-seconds", type=float, help="Diagnostic only: cap recorded gaps/first offsets")
    parser.add_argument("--fixed-threshold-seconds", type=float, help="Diagnostic only: override normal adaptive snapshots")
    parser.add_argument("--include-values-baseline", action="store_true")
    args = parser.parse_args()
    if args.trials < 1 or any(b < 1 for b in args.budgets):
        parser.error("Trials and budgets must be positive")
    if args.budget_reference_bytes is not None:
        if args.budget_reference_bytes < 1:
            parser.error("Budget reference must be positive")
        args.budgets = sorted(set(args.budgets + [max(1, round(args.budget_reference_bytes * factor))
                                               for factor in (.25, .5, .75, 1., 1.25)]))
    if args.idle_cap_seconds is not None and args.idle_cap_seconds < 0:
        parser.error("Idle cap must be nonnegative")
    if args.fixed_threshold_seconds is not None and args.snapshot_strategy == "reuse":
        parser.error("Fixed thresholds require --snapshot-strategy adaptive")
    if args.fixed_threshold_seconds is not None and args.fixed_threshold_seconds <= 0:
        parser.error("Fixed snapshot threshold must be positive")
    if args.attempts_per_task is not None and args.attempts_per_task < 1:
        parser.error("Attempts per task must be positive")
    config = json.loads(args.environments.read_text())
    if config["trace_sha256"] != sha256(args.trace_dir / "events.jsonl"):
        parser.error("Environment source trace hash does not match")
    manifest = json.loads((args.trace_dir / "manifest.json").read_text())
    selected = args.tasks or manifest["tasks"]["selected_tasks"]
    if set(selected) - config["tasks"].keys():
        parser.error("Prepare all selected task environments first")
    if config["manifest_sha256"] != sha256(args.trace_dir / "manifest.json"):
        parser.error("Prepared environment manifest hash does not match")
    for task in selected:
        source_root = Path(config["tasks"][task]["tests"]).parent
        for relative, expected in config["tasks"][task]["source_sha256"].items():
            if sha256(source_root / relative) != expected:
                parser.error(f"Prepared task source changed: {task}/{relative}")
    attempts, provenance = load_workload(args.trace_dir, selected, args.attempts_per_task)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    data = {"settings": vars(args) | {"trace_dir": str(args.trace_dir),
            "environments": str(args.environments), "output_dir": str(args.output_dir)},
            "trace": provenance, "environment_sha256": sha256(args.environments),
            "server_sha256": sha256(BINARY),
            "command": sys.argv,
            "source_sha256": {str(path.relative_to(REPO.parent)): sha256(path)
                for path in [Path(__file__).resolve(), Path(__file__).with_name("prepare_terminal.py").resolve(),
                             *(REPO.parent / "tvclient/tvclient").glob("*.py")]},
            "notes": ["CPU command replay; fixed commands do not model changed model responses.",
                      "Wall time includes connection, boot, execution, snapshot, RPC, monitoring and cleanup.",
                      "Environment builds are a separate one-time preparation cost.",
                      "Component work sums overlap under concurrency; they do not add up to wall time.",
                      "Sampled memory peaks are lower bounds; retained archives and server RSS are separate.",
                      "Independent verifiers; native client keys; failures not cached; no future-output filter."],
            "environments": config, "completed": False,
            "diagnostic": (args.idle_cap_seconds is not None or args.fixed_threshold_seconds is not None
                           or args.attempts_per_task is not None), "runs": []}

    def save():
        (args.output_dir / "comparison.json").write_text(json.dumps(data, indent=2) + "\n")
        if data["runs"]:
            fields = [key for key, value in data["runs"][0].items() if not isinstance(value, (list, dict))]
            # Later trial validation adds fields; keep them in the saved table.
            fields = list(dict.fromkeys(fields + ["baseline_outputs_stable", "source_verifier_outcomes_match",
                                                  "valid_for_speed_comparison"]))
            with (args.output_dir / "comparison.csv").open("w", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(data["runs"])

    save()
    for trial in range(args.trials):
        modes = ["snapshots"] + (["values"] if args.include_values_baseline else [])
        cases = [(m, p, b) for m in modes for p in args.policies for b in args.budgets]
        random.Random(5470 + trial).shuffle(cases)
        # Bracket candidates with two cold-cache baselines. Nondeterministic
        # output changes invalidate a speed claim rather than being hidden.
        reference = None
        for index, (mode, policy, budget) in enumerate([("off", "off", 0), *cases, ("off", "off", 0)]):
            label = f"trial-{trial + 1}-{index:02d}-{mode}-{policy}-{budget}"
            data["current_run"] = label
            save()
            print(label, flush=True)
            whole_run_started = time.perf_counter()
            with start_server(policy, budget) if mode != "off" else nullcontext(None) as server:
                service_started = time.perf_counter()
                result = asyncio.run(run_trial(config, attempts, mode, policy, budget, args.output_dir / label,
                    args.idle_cap_seconds, args.fixed_threshold_seconds, None if server is None else server.pid,
                    args.snapshot_strategy, args.snapshot_backend))
                service_stopping = time.perf_counter()
            whole_run_seconds = time.perf_counter() - whole_run_started
            result["summary"]["wall_seconds_including_service"] = whole_run_seconds
            result["summary"]["server_startup_and_shutdown_seconds"] = (
                service_started - whole_run_started + time.perf_counter() - service_stopping) if server else 0.
            if reference is None:
                reference = result
            differences = compare(reference, result)
            entry = result["summary"] | {"trial": trial + 1, "measurements": f"{label}/measurements.json",
                    "matches_cache_off": not differences, "differences": differences,
                    "source_output_drift_count": sum(r["source_output_changed"] for r in result["requests"]),
                    "wall_seconds_saved_vs_first_off": reference["summary"]["wall_seconds_including_service"]
                        - whole_run_seconds}
            data["runs"].append(entry)
            save()
            print(f"completed={entry['completed']} hits={entry['hits']} "
                  f"snapshots={entry['snapshots_created']}/{entry['snapshots_restored']} "
                  f"wall={entry['wall_seconds_including_cleanup']:.3f}s mismatches={len(differences)}", flush=True)
        baselines_stable = data["runs"][-1]["matches_cache_off"]
        source_verifiers_match = all(not row["source_output_changed"] for row in reference["requests"]
                                     if row["verifier"])
        for entry in data["runs"]:
            if entry["trial"] == trial + 1:
                entry["baseline_outputs_stable"] = baselines_stable
                entry["source_verifier_outcomes_match"] = source_verifiers_match
                entry["valid_for_speed_comparison"] = (entry["matches_cache_off"] and baselines_stable
                                                        and source_verifiers_match)
        save()
    data["completed"] = True
    data["current_run"] = None
    data["valid_for_speed_comparison"] = all(row["valid_for_speed_comparison"] for row in data["runs"])
    save()
    if not data["valid_for_speed_comparison"]:
        raise SystemExit("Correctness checks failed; saved timings must not be reported as a speed improvement.")


if __name__ == "__main__":
    main()
