"""Redraw CPU backend canary timings and accounted bytes from saved JSON."""
import argparse
import json
from pathlib import Path
from statistics import median
import numpy as np
from plot import panel,save
from policy_figures import frame


def render(shared, local, output):
    cases=[("Existing GPFS image store",json.loads(shared.read_text())),
           ("Experimental local tmpfs image store",json.loads(local.read_text()))]
    times=output/"snapshots";space=output/"memory"
    times.mkdir(parents=True,exist_ok=True);space.mkdir(parents=True,exist_ok=True)
    figure,axes=frame("Snapshot backend times", "Same pinned hello-world image; 3 CPU canary trials per backend and store",
        "Medians; whiskers show min/max. Local tmpfs uses host RAM. This is not a full-workload speed comparison.",columns=2)
    metrics=[("estimate_seconds","Size estimate"),("create_seconds","Create"),("restore_seconds","Restore")]
    for axis,(title,data) in zip(axes,cases):
        panel(axis,title,"Creation remains costly on this host","Seconds")
        for offset,backend,label,color in ((-.19,"archive","Full archive","#B84D25"),(.19,"layered","Shared image layers","#3562A6")):
            rows=[r for r in data["rows"] if r["backend"]==backend]
            y=[median(r[k] for r in rows) for k,_ in metrics]
            low=[v-min(r[k] for r in rows) for v,(k,_) in zip(y,metrics)]
            high=[max(r[k] for r in rows)-v for v,(k,_) in zip(y,metrics)]
            axis.bar(np.arange(3)+offset,y,.36,label=label,color=color,yerr=[low,high],capsize=3)
            for x,v in zip(np.arange(3)+offset,y):axis.text(x,v+.7,f"{v:.2f}",ha="center",fontsize=9)
        axis.set_xticks(range(3),[name for _,name in metrics]);axis.set_ylim(0,30)
        axis.legend(frameon=False,fontsize=8)
    save(figure,times,"backend-times")
    figure,axes=frame("Accounted snapshot space", "Filesystem checkpoints; shared base image is task setup",
        "Layered bytes = logical layers beyond base + saved metadata; shared parents may be charged repeatedly. Not RAM or physical disk usage.",columns=2)
    for axis,(title,data) in zip(axes,cases):
        panel(axis,title,"Logarithmic byte axis","Accounted bytes (log scale)")
        y=[median(r["accounted_snapshot_bytes"] for r in data["rows"] if r["backend"]==kind) for kind in ("archive","layered")]
        axis.bar(range(2),y,color=["#B84D25","#3562A6"])
        axis.set_yscale("log");axis.set_ylim(1000,1e10)
        axis.set_xticks(range(2),["Full archive","Shared image layers"])
        for x,v in enumerate(y):axis.text(x,v*1.5,f"{v:,.0f} B",ha="center",fontsize=9)
    save(figure,space,"backend-accounted-space")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared",type=Path,required=True);parser.add_argument("--local",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True);args=parser.parse_args()
    render(args.shared,args.local,args.output_dir)
