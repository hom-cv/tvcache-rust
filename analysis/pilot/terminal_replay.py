"""Replay saved terminal calls with live-client keys, completion times and prefix execution."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
from statistics import median
import sys

from collect import BINARY, POLICIES, ROOT, in_process, load_terminal

sys.path.insert(0, str(ROOT / "tvclient"))
from tvclient.snapshot_policy import INITIAL_FORK_COST_SECONDS, SNAPSHOT_COST_MULTIPLIER


def load_input(directory, tasks=None):
    calls, groups, source = load_terminal(directory)
    with (directory / "events.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    starts = {r["trajectory_id"]: r for r in rows if r["event"] == "trajectory_start"}
    tools = sorted((r for r in rows if r["event"] == "tool_call"), key=lambda r: r["start_ns"])
    if tasks:
        selected = [(r, c, g) for r, c, g in zip(tools, calls, groups, strict=True) if r["task_id"] in tasks]
        if not selected:
            raise ValueError("The selected tasks have no recorded commands")
        tools, calls, groups = map(list, zip(*selected))
        starts = {key: value for key, value in starts.items() if value["task_id"] in tasks}
        source["tasks"] = {key: value for key, value in source["tasks"].items() if key in tasks}
        source["nodes"] = [node for node in source["nodes"] if node["task"] in tasks]
        source["unique_keys"] = len({(c.task_id, c.path) for c in calls})
        source["initial_images"] = len({s["image_id"] for s in starts.values()})
        source["successful_trajectories"] = sum(
            r["verifier_passed"] for r in rows if r["event"] == "trajectory_end" and r["trajectory_id"] in starts)
        repeats = defaultdict(list)
        for row, call in zip(tools, calls, strict=True):
            repeats[(call.task_id, call.path)].append(row)
        conflicts = {key for key, events in repeats.items() if any(e["result"] != events[0]["result"] for e in events)}
        excluded = {key for key in repeats if any((key[0], key[1][:depth]) in conflicts
                                                 for depth in range(1, len(key[1]) + 1))}
        overlap = 0
        for events in repeats.values():
            earlier_end = events[0]["end_ns"]
            for row in events[1:]:
                overlap += row["start_ns"] < earlier_end
                earlier_end = min(earlier_end, row["end_ns"])
        source.update({"conflicting_keys": len(conflicts), "ineligible_keys": len(excluded),
                       "overlapping_repeats": overlap, "ready_repeats": len(calls) - len(repeats) - overlap})
    verifiers = [r for r in rows if r["event"] == "verification" and r["trajectory_id"] in starts]
    origin = min(r["start_ns"] for r in tools + verifiers)
    paths = defaultdict(tuple)
    requests = []
    for row, call, group in zip(tools, calls, groups, strict=True):
        start = starts[row["trajectory_id"]]
        setup = start.get("sandbox_setup", {})
        requests.append({
            "trajectory": row["trajectory_id"],
            "source_event_id": row["event_id"], "prefix_id": row["prefix_id"],
            "task_id": f"{call.task_id}:{start['root_id']}",
            "path": call.path,
            "arrival_us": (row["start_ns"] - origin) // 1000,
            "completion_us": (row["end_ns"] - origin) // 1000,
            "tool_us": round(call.cost_ms * 1000),
            "startup_us": round(setup.get("wall_ms", 0) * 1000),
            "value": call.cache_value(), "verifier": False,
            "state_mutating": row["state_mutating"],
            "snapshot": None, "group": group,
        })
        if row["state_mutating"]:
            paths[row["trajectory_id"]] = call.path
    for row in verifiers:
        duration_ms = row["verification_ms"] if "verification_ms" in row else row["execution_ms"]
        start = starts[row["trajectory_id"]]
        setup = start.get("sandbox_setup", {})
        requests.append({
            "trajectory": row["trajectory_id"],
            "task_id": f"{row['task_id']}:{start['root_id']}",
            "path": paths[row["trajectory_id"]] + (json.dumps({"TV_CACHE_TOOL_TYPE": "TESTING TOOL"}),),
            "arrival_us": (row["start_ns"] - origin) // 1000,
            "completion_us": (row["end_ns"] - origin) // 1000,
            "tool_us": round(duration_ms * 1000),
            "startup_us": round(setup.get("wall_ms", 0) * 1000),
            "value": None, "verifier": True, "snapshot": None, "group": "verifier",
            "state_mutating": False,
        })
    requests.sort(key=lambda r: r["arrival_us"])
    source.update({
        "replay_kind": "timed", "budget_enforcement": "insert",
        "tool_calls": len(calls),
        "requests": len(requests), "verifier_requests": len(verifiers),
        "arrival_schedule": "recorded arrivals, delayed when the same rollout is still executing",
        "verifier_policy": "independent execution, matching executor.test(cache_result=False)",
        "snapshot_policy": "disabled, snapshot reuse requires a separate validated measurement bundle",
        "startup_measurements": sum("sandbox_setup" in s for s in starts.values()),
        "selected_tasks": sorted(tasks) if tasks else None,
        "state_flags_source": "copied from trace state_mutating; the source collector labels all shell calls conservatively",
        "trajectories": len(starts),
        "limitations": [
            "Conflict exclusions use the complete recording.",
            "Equal observations leave hidden state equivalence unproven.",
            "RPC, cleanup, GPU scheduling and model generation are outside modeled work.",
            "Recorded command durations include the original host's contention.",
        ],
    })
    return {"mode": "values", "calls": requests}, calls, groups, source


def attach_snapshots(data, source, measurement_path):
    """Join checked CPU measurements by original event and prefix identity."""
    raw = measurement_path.read_bytes()
    bundle = json.loads(raw)
    if bundle["trace"]["trace_sha256"] != source["trace_sha256"]:
        raise ValueError("Snapshot measurements belong to a different source trace")
    measured = {str(row["event"]): row for history in bundle["attempts"].values() for row in history}
    requests = {str(row["source_event_id"]): row for row in data["calls"] if not row["verifier"]}
    offers = 0
    skipped = 0
    for event, profile in bundle["profiles"].items():
        row = requests.get(str(event))
        if row is None:
            continue
        donor = measured[str(event)]
        if (donor["trajectory"] != row["trajectory"] or donor["task_id"] != row["task_id"].rsplit(":", 1)[0]
                or donor["path"][-1] != row["prefix_id"]
                or row["path"][-1] != json.dumps({"command": donor["command"]}, sort_keys=True)):
            raise ValueError(f"Snapshot identity mismatch at source event {event}")
        if not profile.get("continuation_verified") or row["value"] is None or not row["state_mutating"]:
            skipped += 1
            continue
        for key in ("snapshot_bytes", "snapshot_create_us", "snapshot_restore_us"):
            if type(profile.get(key)) is not int or profile[key] < 0:
                raise ValueError(f"Invalid snapshot cost {key} at source event {event}")
        if profile["snapshot_bytes"] == 0:
            raise ValueError("A filesystem snapshot must have a measured retained size")
        row["snapshot"] = profile
        offers += 1
    if not offers:
        raise ValueError("No verified, eligible snapshots match the selected workload")
    data["mode"] = "snapshots"
    source.update({
        "snapshot_policy": "fixed measured placements with checked continuations",
        "snapshot_offers": offers, "snapshot_profiles_skipped": skipped,
        "snapshot_measurements_sha256": hashlib.sha256(raw).hexdigest(),
        "snapshot_measurement_path": str(measurement_path.resolve()),
        "snapshot_backend_tasks": bundle["tasks"],
        "title": "Terminal-Bench snapshot model" + (f" · {len(source['selected_tasks'])} tasks" if source.get("selected_tasks") else ""),
    })
    source.setdefault("limitations", []).append("Snapshot costs use the rebuilt CPU images identified in snapshot_backend_tasks.")
    source["limitations"].append("Snapshot placements are fixed to eligible measured donor events. Adaptive placement remains a separate check.")


def attach_adaptive_snapshots(data, source, directory, calibration_path, size_scale=1., cost_scale=1., fixed_threshold=None):
    """Supply per-task cost estimates; the engine decides placements at runtime."""
    if size_scale <= 0 or cost_scale <= 0:
        raise ValueError("Snapshot size and cost scales must be positive")
    raw = calibration_path.read_bytes()
    bundle = json.loads(raw)
    if bundle["trace"]["trace_sha256"] != source["trace_sha256"]:
        raise ValueError("Snapshot calibration belongs to a different source trace")
    manifest = json.loads((directory / "manifest.json").read_text())
    images = manifest["image_metadata"]
    samples = {}
    for event, profile in bundle["profiles"].items():
        donor = next((r for rows in bundle["attempts"].values() for r in rows if str(r["event"]) == str(event)), None)
        if donor is None or not profile.get("continuation_verified"):
            raise ValueError("Snapshot calibration needs a checked continuation and identified task")
        if any(type(profile.get(k)) is not int or profile[k] <= 0 for k in
               ("snapshot_bytes", "snapshot_create_us", "snapshot_restore_us")):
            raise ValueError("Snapshot calibration needs positive measured sizes and timings")
        samples[donor["task_id"]] = profile
    if not samples:
        raise ValueError("No checked snapshot calibration samples")
    size_ratio = median(p["snapshot_bytes"] / images[t]["Size"] for t, p in samples.items())
    create_per_byte = median(p["snapshot_create_us"] / p["snapshot_bytes"] for p in samples.values())
    restore_per_byte = median(p["snapshot_restore_us"] / p["snapshot_bytes"] for p in samples.values())
    profiles = {}
    # Same JSON sidecar schema used by the Podman backend for root metadata.
    metadata_bytes = len((json.dumps({"root_mtime": "1970-01-01 00:00:00.000000000 +0000"}) + "\n").encode())
    for row in data["calls"]:
        task = row["task_id"].rsplit(":", 1)[0]
        if task not in profiles:
            if task in samples:
                sample = samples[task]
                size = sample["snapshot_bytes"]
                create, restore = sample["snapshot_create_us"], sample["snapshot_restore_us"]
                basis = "measured task sample, reused as an estimate for other states"
            else:
                size = round(images[task]["Size"] * size_ratio)
                create, restore = round(size * create_per_byte), round(size * restore_per_byte)
                basis = "image size and median measured size/throughput ratios"
            profiles[task] = {
                "snapshot_archive_bytes": max(1, round(size * size_scale)),
                "snapshot_metadata_bytes": metadata_bytes,
                "snapshot_bytes": max(1, round(size * size_scale)) + metadata_bytes,
                "snapshot_create_us": max(1, round(create * cost_scale)),
                "snapshot_restore_us": max(1, round(restore * cost_scale)),
                "basis": basis, "original_image_bytes": images[task]["Size"],
            }
        if row["value"] is not None and row["state_mutating"] and not row["verifier"]:
            row["snapshot"] = profiles[task]
    data.update({"mode": "snapshots", "snapshot_policy": {
        "cost_multiplier": SNAPSHOT_COST_MULTIPLIER,
        "initial_fork_cost_us": round(INITIAL_FORK_COST_SECONDS * 1e6),
    }, "record_events": True})
    if fixed_threshold is not None:
        if fixed_threshold <= 0:
            raise ValueError("Fixed snapshot threshold must be positive")
        data["snapshot_policy"]["fixed_threshold_us"] = max(1, round(fixed_threshold * 1e6))
    source.update({
        "title": "Full-trace adaptive snapshot estimate",
        "snapshot_policy": "adaptive runtime placement with estimated sizes and costs",
        "snapshot_model_kind": "adaptive_estimate",
        "snapshot_rule": "fixed_threshold" if fixed_threshold is not None else "adaptive",
        "snapshot_estimation": {
            "calibration_path": str(calibration_path.resolve()),
            "calibration_sha256": hashlib.sha256(raw).hexdigest(),
            "calibration_tasks": sorted(samples),
            "size_scale": size_scale, "cost_scale": cost_scale,
            "size_to_image_ratio": size_ratio, "create_us_per_byte": create_per_byte,
            "restore_us_per_byte": restore_per_byte, "task_profiles": profiles,
            "metadata_bytes_per_snapshot": metadata_bytes,
            "client_policy": data["snapshot_policy"],
        },
    })
    if fixed_threshold is not None:
        source["title"] = "Full-trace fixed-threshold snapshot estimate"
        source["snapshot_policy"] = f"runtime fixed threshold {fixed_threshold:g}s with estimated sizes and costs"
    source["limitations"] += [
        "Snapshot placements are chosen at execution using the selected client rule, not donor event positions.",
        "Snapshot size is assumed constant within each task; state-dependent filesystem growth is unmeasured.",
        "Unmeasured tasks use image-size and measured-throughput estimates; these are not measured per-state costs.",
        "Archive reclamation is instantaneous once leases allow it; deletion time and partial export bytes are not modeled.",
        "Snapshot bytes represent filesystem storage, not active sandbox RAM.",
    ]


def simulate(path, policy, budget):
    return json.loads(subprocess.check_output([
        str(BINARY), f"--simulate-stateful={path}", f"--eviction-policy={policy}",
        f"--high-watermark-bytes={budget}",
    ]))


def collect(directory, output, budgets=None, snapshot_measurements=None, results_only=False, tasks=None,
            snapshot_calibration=None, snapshot_size_scale=1., snapshot_cost_scale=1., snapshot_fixed_threshold=None, snapshot_strategy="adaptive"):
    if snapshot_measurements is None and snapshot_calibration is None and not results_only:
        raise ValueError("Supply checked snapshot measurements, or explicitly select the results-only baseline")
    data, calls, groups, source = load_input(directory, tasks)
    if snapshot_measurements is not None:
        attach_snapshots(data, source, snapshot_measurements)
    if snapshot_calibration is not None:
        attach_adaptive_snapshots(data, source, directory, snapshot_calibration, snapshot_size_scale, snapshot_cost_scale,
                                  snapshot_fixed_threshold)
        data["snapshot_policy"]["strategy"] = snapshot_strategy
        if snapshot_strategy == "reuse":
            if snapshot_fixed_threshold is not None:
                raise ValueError("Reuse strategy cannot use a fixed threshold")
            source["snapshot_rule"] = "reuse"
            source["snapshot_policy"] = "online continuation reuse, separate creation/restore costs, budget reservations"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "replay-data.json").exists():
        raise ValueError("Choose a new output directory to preserve earlier measurements")
    input_path = output / "timed-input.json"
    input_path.write_text(json.dumps(data) + "\n")
    full = simulate(input_path, "none", 0)
    off_data = {**data, "mode": "off", "snapshot_policy": None}
    off_path = output / "cache-off-input.json"
    off_path.write_text(json.dumps(off_data) + "\n")
    off = simulate(off_path, "none", 0)
    footprint = max(full["peak_cache_bytes"], 1)
    if budgets is None:
        budgets = sorted({max(1, round(footprint * f)) for f in (.25, .5, .75, 1, 1.25)} | {2**30, 2**31})
    cpu = []
    timed = []
    for budget in budgets:
        for policy in ("no_cache", *POLICIES):
            row = off if policy == "no_cache" else simulate(input_path, policy, budget)
            timed.append({**row, "policy": policy, "budget_bytes": budget})
            hits = row["value_hits"]
            assert row["requests"] == source["requests"]
            assert row["value_hits"] + row["misses"] == row["requests"]
            assert policy == "no_cache" or row["peak_cache_bytes"] <= budget
            cpu.append({
                "policy": policy, "budget_bytes": budget, "hits": hits,
                "misses": len(calls) - hits, "hit_rate": hits / len(calls),
                "tool_time_saved_ms": row["observed_tool_time_saved_us"] // 1000,
                "observed_tool_time_saved_us": row["observed_tool_time_saved_us"],
                "net_tool_time_saved_us": off["work"]["tool_us"] - row["work"]["tool_us"] - row["work"]["prefix_replay_us"],
                "modeled_work_us": row["modeled_work_us"],
                "modeled_elapsed_us": row["modeled_elapsed_us"],
                "net_work_saved_us": off["modeled_work_us"] - row["modeled_work_us"],
                "prefix_commands_replayed": row["prefix_commands_replayed"],
                "prefix_replay_us": row["work"]["prefix_replay_us"],
                "peak_cache_bytes": row["peak_cache_bytes"],
                "snapshot_bytes_at_peak_cache": row["snapshot_bytes_at_peak_cache"],
                "peak_snapshot_bytes": row["peak_snapshot_bytes"],
                "snapshot_insertions": row["snapshots_admitted"], "rejected_inserts": row["rejected_inserts"],
                "snapshot_restores": row["snapshot_restores"],
                "snapshot_offers": row["snapshot_offers"],
                "snapshots_reclaimed": row["snapshots_reclaimed"],
                "rejected_snapshot_copies": row["rejected_snapshot_copies"],
                "peak_snapshot_storage_bytes": row["peak_snapshot_storage_bytes"],
                "snapshot_create_us": row["work"]["snapshot_create_us"],
                "snapshot_restore_us": row["work"]["snapshot_restore_us"],
                "commands_skipped_by_snapshot": row["commands_skipped_by_snapshot"],
                "groups": {k: v for k, v in row["groups"].items() if k != "verifier"},
            })
    serial, serial_full = in_process(calls, groups, budgets)
    source["server_binary_sha256"] = hashlib.sha256(BINARY.read_bytes()).hexdigest()
    source["recorded_tool_ms"] = sum(c.cost_ms for c in calls)
    source["recorded_tool_ms_by_group"] = {
        group: sum(c.cost_ms for c, g in zip(calls, groups) if g == group) for group in set(groups)
    }
    report = {
        "trace": source, "cpu": cpu, "timed": timed, "unbounded": full,
        "cache_off": off, "serial": serial, "serial_unbounded": serial_full, "tcp": [],
    }
    (output / "replay-data.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, default=ROOT / "tb1-v3-dataset500")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--budgets-bytes", type=int, nargs="+")
    parser.add_argument("--plot", action="store_true")
    snapshot_mode = parser.add_mutually_exclusive_group(required=True)
    snapshot_mode.add_argument("--snapshot-measurements", type=Path)
    snapshot_mode.add_argument("--results-only", action="store_true")
    snapshot_mode.add_argument("--adaptive-snapshots", action="store_true")
    parser.add_argument("--snapshot-strategy", choices=("adaptive", "reuse"), default="adaptive")
    parser.add_argument("--snapshot-calibration", type=Path)
    parser.add_argument("--snapshot-size-scale", type=float, default=1.)
    parser.add_argument("--snapshot-cost-scale", type=float, default=1.)
    parser.add_argument("--snapshot-fixed-threshold-seconds", type=float,
                        help="Diagnostic override of the live adaptive snapshot threshold")
    parser.add_argument("--tasks", nargs="+", help="Limit replay to named tasks")
    args = parser.parse_args()
    if args.budgets_bytes and min(args.budgets_bytes) <= 0:
        parser.error("Budgets must be positive")
    if args.adaptive_snapshots != (args.snapshot_calibration is not None):
        parser.error("Use --adaptive-snapshots together with --snapshot-calibration")
    if not args.adaptive_snapshots and (args.snapshot_fixed_threshold_seconds is not None
                                      or args.snapshot_size_scale != 1. or args.snapshot_cost_scale != 1.):
        parser.error("Snapshot scales and threshold overrides require --adaptive-snapshots")
    collect(args.trace_dir, args.output_dir, args.budgets_bytes,
            args.snapshot_measurements, args.results_only, args.tasks,
            args.snapshot_calibration, args.snapshot_size_scale, args.snapshot_cost_scale,
            args.snapshot_fixed_threshold_seconds, args.snapshot_strategy)
    if args.plot:
        from plot import render
        render(args.output_dir)
