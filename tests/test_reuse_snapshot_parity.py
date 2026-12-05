"""Online snapshot planning parity using real CPU file copies and partial failures."""
import asyncio
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/"analysis/pilot"),str(Path(__file__).resolve().parents[2]/"tvclient")]
from collect import POLICIES,start_server
from terminal_replay import simulate
from test_adaptive_snapshot_parity import CheckpointSandbox
from test_simulator_parity import FixtureCall
from tvclient import SandboxManager,TvcacheToolExecutor,TVCacheClient

class Env(CheckpointSandbox):
    async def estimate_snapshot_size_bytes(self): return 4096

async def live():
    Env.executions,Env.creations,Env.restores=[],[],[]
    requests=[];origin=time.perf_counter_ns()
    for name in ("first","second","third"):
        history=[]
        async with TvcacheToolExecutor(Env,FixtureCall,"reuse-fixture",snapshot_strategy="reuse",
                initial_snapshot_create_seconds=.004,initial_snapshot_restore_seconds=.002,
                initial_sandbox_startup_seconds=0.) as executor:
            for command in ("write","fail","read","verify"):
                await asyncio.sleep(.015)
                call=FixtureCall(name,command);count=executor.total_executions
                began=(time.perf_counter_ns()-origin)//1000
                value=await executor.lookup_or_execute(history+[call])
                requests.append(dict(trajectory=name,task_id="reuse-fixture",command=command,
                    path=[c.serialize() for c in history]+[call.serialize()],arrival_us=began,
                    completion_us=(time.perf_counter_ns()-origin)//1000,startup_us=0,
                    value=value if command not in {"fail","verify"} else None,
                    verifier=command=="verify",state_mutating=call.will_mutate_state(),hit=executor.total_executions==count))
                if call.will_mutate_state():history.append(call)
    durations={(t,c):us for t,c,us in Env.executions};creation=dict(Env.creations)
    for row in requests:
        row["tool_us"]=durations.get((row["trajectory"],row["command"]),1000)
        row["snapshot"]=(dict(snapshot_bytes=4096,snapshot_create_us=creation.get(row["trajectory"],4000),
            snapshot_restore_us=Env.restores[0] if Env.restores else 2000) if row["command"]=="write" else None)
    manager=SandboxManager(Env)
    try:
        while await manager.evict(65535):await manager.drain_once()
        await manager.drain_once()
        assert not manager.pending_deletions
    finally:await manager.close()
    assert not Env.snapshots
    return requests

class ReuseParityTests(unittest.TestCase):
    def test_no_size_probe_without_reuse_and_backend_failure_releases_reservation(self):
        class BrokenEnv(Env):
            probes=0
            async def estimate_snapshot_size_bytes(self):
                BrokenEnv.probes+=1
                return 4096
            async def fork(self):
                raise OSError("deliberate snapshot failure")
        async def check():
            for name in ("first","second"):
                write=FixtureCall(name,"write");failed=FixtureCall(name,"fail")
                async with TvcacheToolExecutor(BrokenEnv,FixtureCall,"snapshot-error",snapshot_strategy="reuse",
                        initial_snapshot_create_seconds=.001,initial_snapshot_restore_seconds=.002,
                        initial_sandbox_startup_seconds=0.) as executor:
                    self.assertEqual(await executor.lookup_or_execute([write]),"created")
                    if name=="first":self.assertEqual(BrokenEnv.probes,0)
                    self.assertTrue((await executor.lookup_or_execute([write,failed])).startswith("Failed to execute"))
                    if name=="second":
                        self.assertTrue(any(d["op"]=="snapshot_error" for d in executor.snapshot_decisions))
                        reply=await executor.reuse_snapshots.reserve("third",[write.serialize()],4096)
                        self.assertIn("token",reply)
                        await executor.client.snapshot_control("cancel",token=reply["token"])
                        self.assertEqual(await executor.lookup_or_execute([write,failed,FixtureCall(name,"verify")]),"verified")
        with start_server("lru",16384):asyncio.run(check())

    def test_lost_commit_reply_keeps_the_snapshot_owned_by_the_server(self):
        class LostReplyClient(TVCacheClient):
            lost=False
            async def snapshot_control(self,op,**fields):
                result=await super().snapshot_control(op,**fields)
                if op=="commit" and not self.lost:
                    self.lost=True
                    raise TimeoutError("deliberate lost commit reply")
                return result
        async def check():
            Env.executions,Env.creations,Env.restores=[],[],[]
            clients=[]
            for name in ("first","second","third"):
                client=LostReplyClient();clients.append(client)
                async with TvcacheToolExecutor(Env,FixtureCall,"lost-reply",snapshot_strategy="reuse",client=client,
                        initial_snapshot_create_seconds=.004,initial_snapshot_restore_seconds=.002,
                        initial_sandbox_startup_seconds=0.) as executor:
                    write=FixtureCall(name,"write");failed=FixtureCall(name,"fail")
                    self.assertEqual(await executor.lookup_or_execute([write]),"created")
                    await executor.lookup_or_execute([write,failed])
                    self.assertEqual(await executor.lookup_or_execute([write,failed,FixtureCall(name,"verify")]),"verified")
            self.assertTrue(clients[1].lost)
            self.assertEqual(len(Env.restores),1)
            manager=SandboxManager(Env)
            try:
                while await manager.evict(65535):await manager.drain_once()
                await manager.drain_once()
            finally:await manager.close()
            self.assertFalse(Env.snapshots)
        with start_server("lru",16384):asyncio.run(check())

    def test_online_reuse_reservations_restore_and_failed_partial_state(self):
        for policy in POLICIES:
            for budget in (500,16384):
                with self.subTest(policy=policy,budget=budget),start_server(policy,budget):requests=asyncio.run(live())
                with TemporaryDirectory() as temp:
                    path=Path(temp)/"input.json"
                    path.write_text(json.dumps(dict(mode="snapshots",calls=requests,record_events=True,
                        snapshot_policy=dict(strategy="reuse",cost_multiplier=2.,initial_fork_cost_us=4000,
                            initial_restore_cost_us=2000,initial_startup_cost_us=0))))
                    result=simulate(path,policy,budget)
                self.assertEqual([r["hit"] for r in requests],[e["hit"] for e in result["events"] if e["kind"]=="lookup"])
                self.assertEqual(Counter((t,c) for t,c,_ in Env.executions),
                    Counter((requests[e["source"]]["trajectory"],requests[e["source"]]["command"])
                    for e in result["events"] if e["kind"]=="execute"))
                self.assertEqual(result["snapshot_offers"],len(Env.creations))
                self.assertEqual(result["snapshot_restores"],len(Env.restores))
                self.assertEqual(result["rejected_snapshot_copies"],0)
                if budget==16384:
                    self.assertEqual(len(Env.creations),1)
                    self.assertEqual(len(Env.restores),1)
                else:self.assertEqual(len(Env.creations),0)

if __name__=="__main__":unittest.main()
