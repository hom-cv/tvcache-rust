"""Compare timed replay with the real executor on a concurrent CPU filesystem fixture."""

import asyncio
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO.parent / "tvclient"), str(REPO / "analysis/pilot")]
from collect import POLICIES, start_server
from terminal_replay import simulate
from tvclient import Sandbox, ToolCall, TvcacheToolExecutor


class FixtureCall(ToolCall):
    def __init__(self, trajectory, command):
        self.trajectory = trajectory
        self.command = command

    def to_dict(self):
        if self.command == "verify":
            return {"TV_CACHE_TOOL_TYPE": "TESTING TOOL"}
        return {"command": self.command}

    def will_mutate_state(self):
        return self.command not in ("read", "verify")

    def is_cacheable(self):
        return self.command != "verify"


class FilesystemSandbox(Sandbox):
    executions = []

    async def start(self):
        self.directory = TemporaryDirectory(prefix="tvcache-parity-")
        self.env_id = self.directory.name

    async def fork(self):
        raise AssertionError("This fixture explicitly disables snapshots")

    async def execute(self, call):
        began = time.perf_counter_ns()
        root = Path(self.env_id)
        await asyncio.sleep(.04 if call.command == "write" else .001)
        if call.command == "write":
            (root / "file").write_text("created")
            result = "created"
        elif call.command == "fail":
            assert (root / "file").read_text() == "created"
            (root / "partial").write_text("changed before failure")
            result = "Failed to execute (exit 1)\npartial change"
        else:
            assert (root / "file").read_text() == "created"
            assert (root / "partial").read_text() == "changed before failure"
            result = "verified" if call.command == "verify" else "ready"
        duration = (time.perf_counter_ns() - began) // 1000
        self.executions.append((call.trajectory, call.command, duration))
        return result

    async def stop(self):
        self.directory.cleanup()


async def live_fixture():
    FilesystemSandbox.executions = []
    requests = []
    origin = time.perf_counter_ns()

    async def rollout(name, arrivals):
        history = []
        executor = TvcacheToolExecutor(FilesystemSandbox, FixtureCall, "fixture", snapshots_enabled=False)
        async with executor:
            for command, arrival in zip(("write", "fail", "read", "verify"), arrivals):
                await asyncio.sleep(max(0, arrival - (time.perf_counter_ns() - origin) / 1e9))
                call = FixtureCall(name, command)
                began = (time.perf_counter_ns() - origin) // 1000
                executions = executor.total_executions
                value = await executor.lookup_or_execute(history + [call])
                requests.append({
                    "trajectory": name, "task_id": "fixture",
                    "path": [c.serialize() for c in history] + [call.serialize()],
                    "arrival_us": began,
                    "completion_us": (time.perf_counter_ns() - origin) // 1000,
                    "tool_us": 0, "startup_us": 0,
                    "value": value if call.is_cacheable() and command != "fail" else None,
                    "verifier": command == "verify", "snapshot": None,
                    "state_mutating": call.will_mutate_state(),
                    "live_hit": executor.total_executions == executions,
                    "command": command,
                })
                if call.will_mutate_state():
                    history.append(call)

    # Only the first writes overlap. Later requests have ample gaps because RPC
    # latency is measured by the live test and excluded from simulated work.
    await asyncio.gather(
        rollout("a", (0, .15, .30, .45)),
        rollout("b", (.005, .22, .37, .52)),
        rollout("c", (.65, .80, .95, 1.10)),
    )
    durations = {}
    for trajectory, command, duration in FilesystemSandbox.executions:
        durations.setdefault((trajectory, command), duration)
    requests.sort(key=lambda r: r["arrival_us"])
    for row in requests:
        row["tool_us"] = durations.get((row["trajectory"], row["command"]), 1000)
    return requests, Counter((t, c) for t, c, _ in FilesystemSandbox.executions)


class SimulatorParityTests(unittest.TestCase):
    def test_overlapping_calls_failures_prefix_replay_and_independent_verifiers(self):
        for policy, budget in ((p, b) for p in POLICIES for b in (120, 2**30)):
            with self.subTest(policy=policy, budget=budget), start_server(policy, budget):
                requests, executed = asyncio.run(live_fixture())
                with TemporaryDirectory(prefix="tvcache-parity-input-") as temporary:
                    path = Path(temporary) / "input.json"
                    path.write_text(json.dumps({"mode": "values", "calls": requests, "record_events": True}))
                    result = simulate(path, policy, budget)
                actual_hits = [r["live_hit"] for r in requests]
                modeled_hits = [e["hit"] for e in result["events"] if e["kind"] == "lookup"]
                self.assertEqual(actual_hits, modeled_hits)
                modeled_executions = Counter(
                    (requests[e["source"]]["trajectory"], requests[e["source"]]["command"])
                    for e in result["events"] if e["kind"] == "execute"
                )
                self.assertEqual(executed, modeled_executions)
                self.assertFalse(actual_hits[0])
                self.assertFalse(actual_hits[1])  # The overlapping write is still in flight.
                self.assertGreater(result["prefix_commands_replayed"], 0)
                if budget == 2**30:
                    self.assertEqual(result["rejected_inserts"], 0)
                else:
                    self.assertGreater(result["rejected_inserts"], 0)


if __name__ == "__main__":
    unittest.main()
