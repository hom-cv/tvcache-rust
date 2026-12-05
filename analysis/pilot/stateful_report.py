"""Sweep measured Terminal-Bench snapshot costs and draw saved comparisons."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

from collect import BINARY, POLICIES

PHASES = {
    "tool_us": "Tool and verifier work",
    "prefix_replay_us": "Prefix commands rerun",
    "startup_us": "Sandbox startup",
    "snapshot_create_us": "Snapshot creation",
    "snapshot_restore_us": "Snapshot restore",
}
MODES = {"off": "Cache off", "values": "Results only", "snapshots": "Results and snapshots"}


def model_input(data, mode):
    baseline = next(run for run in data["runs"] if run["mode"] == "off")
    measured = {row["event"]: row for row in baseline["timeline"]}
    starts = defaultdict(list)
    values = defaultdict(set)
    for requests in data["attempts"].values():
        for row in requests:
            actual = measured[row["event"]]
            if actual["startup_us"]:
                starts[row["task_id"]].append(actual["startup_us"])
            if row["cacheable"]:
                values[row["task_id"], tuple(row["path"])].add(json.dumps(actual["result"], sort_keys=True))
    calls = []
    for requests in data["attempts"].values():
        for row in requests:
            key = row["task_id"], tuple(row["path"])
            products = values.get(key, ())
            profile = data["profiles"].get(str(row["event"]))
            if profile and not profile.get("continuation_verified"):
                raise ValueError("A snapshot measurement needs a verified continuation")
            reusable = row["cacheable"] and len(products) == 1
            calls.append({
                "trajectory": row["trajectory"], "task_id": row["task_id"], "path": row["path"],
                "arrival_us": row["arrival_us"], "completion_us": row["completion_us"],
                "tool_us": measured[row["event"]]["tool_us"],
                "startup_us": round(median(starts[row["task_id"]])),
                "value": next(iter(products)) if reusable else None,
                "verifier": row["command"] is None,
                "snapshot": profile if reusable else None,
            })
    return {"mode": mode, "calls": calls}


def replay(path, policy, budget):
    return json.loads(subprocess.check_output([
        str(BINARY), f"--simulate-stateful={path}", f"--eviction-policy={policy}",
        f"--high-watermark-bytes={budget}",
    ]))


def sweep(data, directory):
    with TemporaryDirectory(prefix="stateful-sweep-") as temp:
        inputs = {}
        for mode in MODES:
            path = Path(temp) / f"{mode}.json"
            path.write_text(json.dumps(model_input(data, mode)) + "\n")
            inputs[mode] = path
        full = {mode: replay(path, "none", 0) for mode, path in inputs.items()}
        footprint = full["snapshots"]["peak_cache_bytes"]
        value_footprint = full["values"]["peak_cache_bytes"]
        budgets = sorted({max(1, round(footprint * factor)) for factor in (0.25, 0.5, 0.75, 1, 1.25)}
                         | {max(1, value_footprint // 2), value_footprint, 1024 ** 3, 2 * 1024 ** 3})
        results = [full["off"]]
        for budget in budgets:
            for mode in ("values", "snapshots"):
                for policy in POLICIES:
                    row = replay(inputs[mode], policy, budget)
                    assert 0 <= row["peak_snapshot_bytes"] <= row["peak_cache_bytes"] <= budget
                    results.append(row)
    report = {
        "trace": data["trace"], "profiles": data["profiles"], "budgets_bytes": budgets,
        "unbounded": full, "results": results,
        "snapshot_policy": "fixed measured placements, including creation and restore costs",
        "server_binary_sha256": hashlib.sha256(BINARY.read_bytes()).hexdigest(),
        "arrival_schedule": "recorded arrivals, delayed by previous work in the same rollout",
        "limitations": "RPC, cleanup and model scheduling are excluded from the work estimate",
    }
    (directory / "stateful-sweep.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def summarize_live(data):
    verifiers = {row["event"] for rows in data["attempts"].values() for row in rows if row["command"] is None}
    results = []
    for run in data["runs"]:
        timeline = run["timeline"]
        work = {
            phase: sum(row[field] for row in timeline) for phase, field in (
                ("tool_us", "tool_us"), ("prefix_replay_us", "prefix_replay_us"),
                ("startup_us", "startup_us"), ("snapshot_create_us", "create_us"),
                ("snapshot_restore_us", "restore_us"),
            )
        }
        results.append({
            "mode": run["mode"], "policy": run["policy"], "budget_bytes": run["budget_bytes"],
            "requests": len(timeline), "value_hits": sum(row["hit"] for row in timeline),
            "snapshot_restores": sum(row["restore_us"] > 0 for row in timeline),
            "commands_skipped_by_snapshot": sum(row["commands_skipped_by_snapshot"] for row in timeline),
            "prefix_commands_replayed": sum(row["prefix_commands_replayed"] for row in timeline),
            "verifiers_passed": sum(row["exit_code"] == 0 for row in timeline if row["event"] in verifiers),
            "verifiers_observed": len(verifiers), "peak_cache_bytes": run["peak"]["total_bytes"],
            "peak_snapshot_bytes": run["peak"]["snapshot_bytes"], "work": work,
            "lookup_insert_us": sum(row["lookup_us"] + row["insert_us"] for row in timeline),
            "observed_elapsed_us": max(row["end_us"] for row in timeline),
            "tools_with_observation_drift": sum(row["observation_equal"] is False for row in timeline),
        })
    return results


def export(directory, filename, rows):
    flat = [{**{key: value for key, value in row.items() if key != "work"}, **row["work"]} for row in rows]
    with (directory / filename).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


def draw(directory, live, report):
    from plot import MUTED, POLICIES as STYLES, format_bytes, panel, plt, save

    figure, (wall, model) = plt.subplots(2, 1, figsize=(12.5, 9.1))
    figure.subplots_adjust(left=0.11, right=0.97, bottom=0.10, top=0.80, hspace=0.68)
    figure.text(0.11, 0.93, "Terminal-Bench snapshots", fontsize=24, fontweight="bold")
    figure.text(0.11, 0.89, "CPU replay of the same attempts across three cache modes", color=MUTED)
    panel(wall, "Measured work", "Sum across rollouts. Concurrent work can overlap.", "Seconds")
    positions = range(len(live))
    colors = ("#3562A6", "#79519A", "#8592A3", "#B84D25", "#087D73")
    bottom = [0.0] * len(live)
    for (phase, label), color in zip(PHASES.items(), colors):
        values = [row["work"][phase] / 1_000_000 for row in live]
        wall.bar(positions, values, bottom=bottom, label=label, color=color, width=0.52)
        bottom = [a + b for a, b in zip(bottom, values)]
    wall.set_xticks(list(positions), [MODES[row["mode"]] for row in live])
    wall.legend(loc="upper center", ncol=len(PHASES), fontsize=8, frameon=False)
    for index, row in enumerate(live):
        wall.annotate(f"{row['commands_skipped_by_snapshot']} skipped after restore", (index, bottom[index]),
                      xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8)
    wall.set_ylim(0, max(bottom) * 1.28)

    panel(model, "Modeled prefix commands skipped", "Retained snapshots must be ready when a later request starts.", "Commands")
    budgets = report["budgets_bytes"]
    series = defaultdict(list)
    for policy in POLICIES:
        rows = [row for row in report["results"] if row["mode"] == "snapshots" and row["policy"] == policy]
        series[tuple(row["commands_skipped_by_snapshot"] for row in rows)].append(policy)
    for counts, policies in series.items():
        labels = [STYLES[policy][0] for policy in policies]
        model.plot(range(len(counts)), counts, "o-", label=", ".join(labels),
                   color=STYLES[policies[0]][1], alpha=0.85)
    model.set_xticks(range(len(budgets)), [format_bytes(size) for size in budgets], rotation=20, ha="right")
    model.legend(loc="upper left", frameon=False)
    save(figure, directory, "stateful-comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--redraw", action="store_true", help="Read an existing sweep and redraw the figure")
    args = parser.parse_args()
    directory = args.output_dir
    data = json.loads((directory / "podman-replay.json").read_text())
    if set(run["mode"] for run in data["runs"]) != MODES.keys():
        parser.error("All three Podman modes must finish before exporting results")
    report = json.loads((directory / "stateful-sweep.json").read_text()) if args.redraw else sweep(data, directory)
    live = summarize_live(data)
    export(directory, "podman-comparison.csv", live)
    export(directory, "stateful-sweep.csv", report["results"])
    draw(directory, live, report)


if __name__ == "__main__":
    main()
