"""CPU snapshot backend comparison on one pinned task image; no policy speed claim."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tvclient"))
from tvclient.podman_sandbox import PodmanSandbox, ShellToolCall
from tvclient.layered_podman_sandbox import LayeredPodmanSandbox

async def run(image, trials, podman_command=("podman",)):
    rows=[]
    engine_command=podman_command
    for trial in range(trials):
        for backend in (("archive",PodmanSandbox),("layered",LayeredPodmanSandbox))[::1 if trial%2==0 else -1]:
            name,base=backend
            with TemporaryDirectory(prefix="snapshot-backend-") as temp:
                class Env(base):
                    task_images={"canary":(image,"/tmp")}
                    podman_command=tuple(engine_command)
                    snapshot_directory=Path(temp)
                    initial_root_mtime="2009-02-13 23:31:30.000000000 +0000"
                live=Env("canary"); snapshot=restored=second=None
                row={"trial":trial,"backend":name,"base_image":image}
                try:
                    begin=perf_counter();await live.start();row["startup_seconds"]=perf_counter()-begin
                    # Exercise additions, deletions, mode changes, symlinks and failed partial writes.
                    setup="printf keep > /tmp/checkpoint-keep; printf gone > /tmp/checkpoint-delete; chmod 640 /tmp/checkpoint-keep; ln -s checkpoint-keep /tmp/checkpoint-link"
                    assert await live.execute(ShellToolCall(setup))==""
                    failed=await live.execute(ShellToolCall("printf partial > /tmp/checkpoint-partial; exit 7"))
                    assert failed.startswith("Failed to execute")
                    assert await live.execute(ShellToolCall("rm /tmp/checkpoint-delete; touch -m --date='@1234567890' /"))==""
                    check=ShellToolCall("cat /tmp/checkpoint-keep /tmp/checkpoint-partial; stat --format='%a' /tmp/checkpoint-keep; readlink /tmp/checkpoint-link; test ! -e /tmp/checkpoint-delete; stat --format='%Y' /")
                    expected=await live.execute(check)
                    begin=perf_counter();row["estimated_bytes"]=await live.estimate_snapshot_size_bytes();row["estimate_seconds"]=perf_counter()-begin
                    begin=perf_counter();snapshot=await live.fork();row["create_seconds"]=perf_counter()-begin
                    row["accounted_snapshot_bytes"]=snapshot.get_snapshot_size_bytes()
                    # Producer changes must not alter the immutable snapshot.
                    await live.execute(ShellToolCall("printf later > /tmp/checkpoint-keep"))
                    restored=Env("canary",snapshot.get_id())
                    begin=perf_counter();await restored.start();row["restore_seconds"]=perf_counter()-begin
                    assert await restored.execute(check)==expected
                    second=Env("canary",snapshot.get_id());await second.start()
                    await restored.execute(ShellToolCall("printf isolated > /tmp/checkpoint-keep"))
                    assert await second.execute(check)==expected
                    await snapshot.stop();snapshot=None
                    assert await second.execute(check)==expected # Retire while restores are live.
                    row["continuation_equal"]=True
                    row["isolated_restores"]=True
                    row["eviction_during_live_restore_safe"]=True
                finally:
                    for env in (second,restored,snapshot,live):
                        if env is not None:await env.stop()
                assert not list(Path(temp).iterdir()),list(Path(temp).iterdir())
                row["reclaimed"]=True
                rows.append(row)
                print(json.dumps(row),flush=True)
    return {"rows":rows,"gpu_hours":0,"scope":"backend CPU canary, not full-trace speedup",
        "accounting":"archive bytes + sidecar; layered logical bytes beyond base + saved image metadata; excludes shared task base and active container writes"}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image",required=True);parser.add_argument("--trials",type=int,default=3)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--podman-command",type=json.loads,default=["podman"],help="JSON command array");args=parser.parse_args()
    result=asyncio.run(run(args.image,args.trials,args.podman_command))
    result["command"]=sys.argv
    result["source_sha256"]={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        (Path(__file__),Path("tvclient/tvclient/layered_podman_sandbox.py"),Path("tvclient/tvclient/podman_sandbox.py"))}
    args.output.write_text(json.dumps(result,indent=2)+"\n")
