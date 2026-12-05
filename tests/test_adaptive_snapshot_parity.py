"""Compare adaptive simulation with the real client on CPU filesystem snapshots."""

import asyncio
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO.parent / "tvclient"), str(REPO / "analysis/pilot")]
from collect import POLICIES, start_server
from terminal_replay import simulate
from test_simulator_parity import FilesystemSandbox, FixtureCall
from tvclient import SandboxManager, TvcacheToolExecutor


class CheckpointSandbox(FilesystemSandbox):
    snapshots = {}
    executions = []
    creations = []
    restores = []

    async def start(self):
        parent = self.env_id
        began = time.perf_counter_ns()
        await super().start()
        if parent is not None:
            await asyncio.sleep(.002)
            shutil.copytree(parent, self.env_id, dirs_exist_ok=True)
            self.restores.append((time.perf_counter_ns() - began) // 1000)

    async def execute(self, call):
        value = await super().execute(call)
        self.last_call = call
        return value

    async def fork(self):
        began = time.perf_counter_ns()
        snapshot = TemporaryDirectory(prefix="tvcache-adaptive-checkpoint-")
        await asyncio.sleep(.004)
        shutil.copytree(self.env_id, snapshot.name, dirs_exist_ok=True)
        self.snapshots[snapshot.name] = snapshot
        self.creations.append((self.last_call.trajectory, (time.perf_counter_ns() - began) // 1000))
        return type(self)(self.task_name, snapshot.name)

    def get_snapshot_size_bytes(self):
        # The fixture reports a fixed accounted payload, independent of host
        # directory allocation. Both live admission and simulation use it.
        return 4096 if self.env_id in self.snapshots else None

    async def stop(self):
        if self.env_id in self.snapshots:
            self.snapshots.pop(self.env_id).cleanup()
        else:
            await super().stop()


async def live_case():
    CheckpointSandbox.executions, CheckpointSandbox.creations, CheckpointSandbox.restores = [], [], []
    requests = []
    origin = time.perf_counter_ns()
    for name in ("producer", "consumer"):
        history = []
        async with TvcacheToolExecutor(CheckpointSandbox, FixtureCall, "adaptive-fixture",
                                       initial_fork_cost_seconds=.003) as executor:
            for command in ("write", "fail", "read", "verify"):
                await asyncio.sleep(.025)
                call = FixtureCall(name, command)
                began = (time.perf_counter_ns() - origin) // 1000
                count = executor.total_executions
                value = await executor.lookup_or_execute(history + [call])
                requests.append({
                    "trajectory": name, "task_id": "adaptive-fixture", "command": command,
                    "path": [c.serialize() for c in history] + [call.serialize()],
                    "arrival_us": began, "completion_us": (time.perf_counter_ns() - origin) // 1000,
                    "startup_us": 0, "value": value if command not in {"fail", "verify"} else None,
                    "verifier": command == "verify", "state_mutating": call.will_mutate_state(),
                    "hit": executor.total_executions == count,
                })
                if call.will_mutate_state():
                    history.append(call)
    durations = {(t, c): duration for t, c, duration in CheckpointSandbox.executions}
    create_cost = dict(CheckpointSandbox.creations)
    for row in requests:
        row["tool_us"] = durations.get((row["trajectory"], row["command"]), 1000)
        row["snapshot"] = ({"snapshot_bytes": 4096,
                            "snapshot_create_us": create_cost.get(row["trajectory"], next(iter(create_cost.values()))),
                            "snapshot_restore_us": CheckpointSandbox.restores[0] if CheckpointSandbox.restores else 2000}
                           if row["command"] == "write" else None)
    manager = SandboxManager(CheckpointSandbox)
    try:
        while await manager.evict(65535):
            await manager.drain_once()
        await manager.drain_once()
        assert not manager.pending_deletions
    finally:
        await manager.close()
    assert not CheckpointSandbox.snapshots
    return requests


class AdaptiveParityTests(unittest.TestCase):
    def test_live_adaptive_creation_restore_and_rejection_under_all_policies(self):
        for policy in POLICIES:
            for budget in (500, 16384):
                with self.subTest(policy=policy, budget=budget), start_server(policy, budget):
                    requests = asyncio.run(live_case())
                with TemporaryDirectory() as directory:
                    path = Path(directory) / "input.json"
                    path.write_text(json.dumps({"mode": "snapshots", "calls": requests,
                        "snapshot_policy": {"cost_multiplier": 2., "initial_fork_cost_us": 3000},
                        "record_events": True}))
                    result = simulate(path, policy, budget)
                self.assertEqual([r["hit"] for r in requests],
                                 [e["hit"] for e in result["events"] if e["kind"] == "lookup"])
                actual = Counter((t, c) for t, c, _ in CheckpointSandbox.executions)
                modeled = Counter((requests[e["source"]]["trajectory"], requests[e["source"]]["command"])
                                  for e in result["events"] if e["kind"] == "execute")
                self.assertEqual(actual, modeled)
                self.assertEqual(result["snapshot_offers"], len(CheckpointSandbox.creations))
                self.assertEqual(result["snapshot_restores"], len(CheckpointSandbox.restores))
                if budget == 16384:
                    self.assertEqual(result["snapshot_restores"], 1)
                    self.assertEqual(result["prefix_commands_replayed"], 0)
                else:
                    self.assertGreater(result["rejected_snapshot_copies"], 0)
                    self.assertGreater(result["prefix_commands_replayed"], 0)


if __name__ == "__main__":
    unittest.main()
