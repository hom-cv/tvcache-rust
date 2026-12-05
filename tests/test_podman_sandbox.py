"""CPU smoke test for a real Podman archive with a dedicated TVCache server."""

import argparse
import asyncio
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tvclient"))

from tvclient import SandboxManager, TvcacheToolExecutor, TVCacheClient
from tvclient.podman_sandbox import PodmanSandbox, ShellToolCall
from tvclient.protocol import SandboxEvictionRecord


class ReadFileCall(ShellToolCall):
    def will_mutate_state(self) -> bool:
        return False


async def run(image: str, podman: str, adaptive: bool = False) -> None:
    task = f"podman-smoke-{uuid4().hex}"
    write = ShellToolCall(("sleep 2.1; " if adaptive else "") +
                          "printf 'saved state' > tvcache-smoke.txt; "
                          "touch -m --date=@1234567890 /; printf 'written'")
    read = ReadFileCall("cat tvcache-smoke.txt")
    timings = {}
    with TemporaryDirectory(prefix="tvcache-podman-snapshots-") as directory:
        class TestSandbox(PodmanSandbox):
            task_images = {task: (image, "/tmp")}
            task_verifiers = {task: "test -s tvcache-smoke.txt && printf verified"}
            snapshot_directory = Path(directory)
            podman_command = (podman,)
            # The canary image may supply Bash at /bin/sh.
            shell_command = ("/bin/sh", "-c")
            initial_root_mtime = "1970-01-01 00:00:00 +0000"

            async def start(self) -> None:
                restoring = self.get_snapshot_size_bytes() is not None
                start = time.perf_counter()
                await super().start()
                if restoring:
                    timings["snapshot_restore_ms"] = (time.perf_counter() - start) * 1000

            async def fork(self) -> PodmanSandbox:
                start = time.perf_counter()
                snapshot = await super().fork()
                timings["snapshot_create_ms"] = (time.perf_counter() - start) * 1000
                return snapshot

        async with TVCacheClient() as client:
            if await client.dump_all():
                raise RuntimeError("Use a dedicated, empty TVCache server for the smoke test")
            path = [write.serialize()]
            started = time.perf_counter()
            async with TvcacheToolExecutor(
                TestSandbox, ShellToolCall, task, adaptive=adaptive, fixed_threshold_seconds=0.000001,
            ) as producer:
                assert await producer.lookup_or_execute([write]) == "written"
            producer_seconds = time.perf_counter() - started
            async with await client.find(task, path) as found:
                snapshot_id = found.sandbox_id
                assert snapshot_id is not None
            archive = Path(directory) / f"{snapshot_id}.tar"
            archive_size = archive.stat().st_size
            size = TestSandbox(task, snapshot_id).get_snapshot_size_bytes()
            graph = (await client.dump_all())[task]
            assert graph["snapshot_bytes"] == size and graph["size_in_bytes"] > size

            started = time.perf_counter()
            async with TvcacheToolExecutor(TestSandbox, ShellToolCall, task) as consumer:
                assert await consumer.lookup_or_execute([write]) == "written"
                assert consumer.rollout_sandbox is None
                assert await consumer.lookup_or_execute([write, read]) == "saved state"
                assert await consumer.rollout_sandbox.execute(ShellToolCall("stat --format=%Y /")) == "1234567890\n"
                assert consumer.total_executions == 1
                assert consumer.rollout_sandbox.get_id().startswith("tvcache-restored-")
                assert await consumer.test([write], cache_result=False) == "verified"
                assert consumer.total_executions == 2
            consumer_seconds = time.perf_counter() - started

            await client.mark_sandboxes_evicted([SandboxEvictionRecord(task, path, snapshot_id)])
            manager = SandboxManager(TestSandbox)
            try:
                reclaimed = await manager.drain_once()
            finally:
                await manager.close()
            assert [entry.sandbox_id for entry in reclaimed] == [snapshot_id]
            assert not archive.exists()
            assert not archive.with_suffix(".json").exists()
            assert (await client.dump_all())[task]["snapshot_bytes"] == 0
            print(json.dumps({
                "snapshot_bytes": size,
                "archive_bytes": archive_size,
                "metadata_bytes": size - archive_size,
                "total_accounted_bytes": graph["size_in_bytes"],
                **timings,
                "producer_seconds": producer_seconds,
                "consumer_seconds": consumer_seconds,
                "consumer_tools_executed": consumer.total_executions,
                "continuation_matched": True,
                "verifier_passed": True,
                "snapshot_reclaimed": True,
                "root_mtime_preserved": True,
                "adaptive_snapshot_policy": adaptive,
            }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Local image with Bash, sleep, and a writable /tmp")
    parser.add_argument("--podman", default="podman")
    parser.add_argument("--adaptive", action="store_true", help="Use the normal snapshot policy and a 2.1 second CPU wait")
    args = parser.parse_args()
    asyncio.run(run(args.image, args.podman, args.adaptive))
