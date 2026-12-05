"""CPU nested-checkpoint restore and deferred ancestor-image reclamation."""
import argparse
import asyncio
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tvclient"))
from tvclient.layered_podman_sandbox import LayeredPodmanSandbox
from tvclient.podman_sandbox import ShellToolCall

async def run(image,command):
    with TemporaryDirectory(prefix="layered-chain-") as directory:
        class Env(LayeredPodmanSandbox):
            task_images={"chain":(image,"/tmp")}
            snapshot_directory=Path(directory)
            podman_command=tuple(command)
        root=Env("chain");parent=child=live=restored=None
        try:
            await root.start()
            await root.execute(ShellToolCall("printf parent > /tmp/chain-value"))
            parent=await root.fork()
            live=Env("chain",parent.get_id());await live.start()
            await live.execute(ShellToolCall("printf child > /tmp/chain-value"))
            child=await live.fork()
            await parent.stop();parent=None
            await live.stop();live=None
            restored=Env("chain",child.get_id());await restored.start()
            assert await restored.execute(ShellToolCall("cat /tmp/chain-value"))=="child"
            await child.stop();child=None
            assert await restored.execute(ShellToolCall("cat /tmp/chain-value"))=="child"
        finally:
            for item in (restored,live,child,parent,root):
                if item is not None:await item.stop()
        assert not list(Path(directory).iterdir())
    return {"nested_restore_equal":True,"deferred_ancestor_reclaimed":True,"gpu_hours":0}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--image",required=True)
    p.add_argument("--podman-command",type=json.loads,default=["podman"])
    a=p.parse_args();print(json.dumps(asyncio.run(run(a.image,a.podman_command)),indent=2))
