"""Regression checks for cache-off execution, source flags and deletion retry."""

import asyncio
from pathlib import Path
import sys
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO.parent / "tvclient"), str(REPO / "analysis/pilot")]
from executor_replay import IndependentVerifier, RecordedShellCall, compare
from prepare_terminal import context_files
from test_tvclient import CommandToolCall, MockToolCallEnv
from tvclient import SandboxManager, TvcacheToolExecutor, TVCacheClient
from tvclient.protocol import ReclaimableSandbox


class NoRequestsClient(TVCacheClient):
    async def connect(self):
        raise AssertionError("Cache-off must not connect")

    async def _send_request(self, request):
        raise AssertionError("Cache-off must not send requests")


class ReplayTests(unittest.IsolatedAsyncioTestCase):
    def test_build_context_keeps_task_inputs_inside_tests_directory(self):
        files = ['Dockerfile', 'tests/src/app.py', 'tests/generate_data.py',
                 'tests/test_outputs.py', 'solution.sh', 'task.yaml']
        dockerfile = 'FROM python:3.8\nCOPY tests/src/ /app/src/\nCOPY tests/generate_data.py /app/\n'
        self.assertEqual(context_files(files, dockerfile), files[:3])
        self.assertEqual(context_files(files, 'FROM python:3.8\nCOPY . /app/\n'), ['Dockerfile'])

    async def test_cache_off_executes_repeated_calls_and_independent_verifier(self):
        write = CommandToolCall("write")
        async with TvcacheToolExecutor(MockToolCallEnv, CommandToolCall, "off",
                                       cache_enabled=False, client=NoRequestsClient()) as executor:
            await executor.lookup_or_execute([write])
            await executor.lookup_or_execute([write, write])
            await executor.test([write, write], cache_result=False)
            self.assertEqual(executor.total_executions, 3)
            self.assertFalse(executor.snapshots_enabled)

    async def test_failed_deletion_is_retried_after_destructive_drain(self):
        victim = ReclaimableSandbox("task", "snapshot")

        class Client:
            batch = [victim]

            async def drain_reclaimable_sandboxes(self):
                batch, self.batch = self.batch, []
                return batch

        class Backend:
            attempts = 0

            def __init__(self, **kwargs):
                pass

            async def stop(self):
                Backend.attempts += 1
                if Backend.attempts == 1:
                    raise OSError("temporary deletion failure")

        manager = SandboxManager(Backend)
        manager.client = Client()
        self.assertEqual(await manager.drain_once(), [victim])
        self.assertEqual(len(manager.pending_deletions), 1)
        self.assertEqual(await manager.drain_once(), [])
        self.assertFalse(manager.pending_deletions)
        self.assertEqual(Backend.attempts, 2)

    def test_trace_state_flags_and_native_keys(self):
        row = {"arguments": {"command": "cat file"}, "state_mutating": False, "event_id": 1}
        call = RecordedShellCall(row)
        self.assertFalse(call.will_mutate_state())
        self.assertEqual(call.serialize(), '{"command": "cat file"}')
        row["state_mutating"] = True
        self.assertTrue(call.will_mutate_state())
        self.assertFalse(IndependentVerifier(row).is_cacheable())

    def test_output_mismatch_is_not_hidden_by_matching_exit_status(self):
        reference = {"requests": [{"event_id": 1, "verifier": False, "exit_code": 0, "value": "old"}]}
        changed = {"requests": [{"event_id": 1, "verifier": False, "exit_code": 0, "value": "new"}]}
        self.assertEqual(len(compare(reference, changed)), 1)


if __name__ == "__main__":
    unittest.main()
