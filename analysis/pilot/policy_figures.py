"""Separate cache-count, cache-space and snapshot-cost figures from saved data."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from plot import BACKGROUND, INK, MUTED, panel, plt, policy_styles, save


def frame(title, detail, note, *, columns=1):
    figure, axes = plt.subplots(1, columns, figsize=(11.6 if columns == 1 else 13, 6.3), squeeze=False)
    figure.subplots_adjust(left=.10, right=.96, top=.72, bottom=.22, wspace=.25)
    figure.text(.08, .94, title, fontsize=22, fontweight="bold")
    figure.text(.08, .88, detail, fontsize=11, color=MUTED)
    figure.text(.08, .07, note, fontsize=9.5, color=MUTED)
    return figure, axes.flat


def curve(axis, x, y, index, label, color):
    # Nested unfilled markers remain visible when policies share a result.
    markers = ("x", "o", "s", "^", "D")
    lines = ("--", "-", "--", "-.", ":")
    sizes = (6, 11, 9, 7, 5)
    axis.plot(x, y, label=label, color=color, marker=markers[index % 5],
              linestyle=lines[index % 5], markersize=sizes[index % 5],
              markerfacecolor=BACKGROUND, linewidth=1.8, markeredgewidth=1.3)


def count_and_space_figures(results, output, label):
    data = json.loads((results / "replay-data.json").read_text())
    trace = data["trace"]
    rows = {(r["budget_bytes"], r["policy"]): r for r in data["cpu"]}
    budgets = sorted({b for b, _ in rows})
    small = [b for b in budgets if b not in {2**30, 2**31}] or budgets
    large = [b for b in budgets if b in {2**30, 2**31}]
    styles = policy_styles({p for _, p in rows})
    styles = {p: ("No cache" if p == "no_cache" else name, color) for p, (name, color) in styles.items()}
    cached = {p: style for p, style in styles.items() if p != "no_cache"}
    scale, unit = ((2**30, "GiB") if max(small) >= 2**30 else
                   (2**20, "MiB") if max(small) >= 2**20 else (2**10, "KiB"))
    snapshot_model = not trace["snapshot_policy"].startswith("disabled")
    rule = "fixed-threshold" if trace.get("snapshot_rule") == "fixed_threshold" else "adaptive"
    scope = (f"Full trace: {rule} snapshots, estimated sizes/costs" if trace.get("snapshot_model_kind") == "adaptive_estimate"
             else "Snapshot subset: fixed measured placements" if snapshot_model
             else "Full trace: result-cache baseline, snapshots off")
    detail = f"{scope} · {trace['tool_calls']:,} calls · {trace['trajectories']:,} rollouts"
    count_note = "All rollout outcomes included; final verifiers excluded from counts. Overlapping lines mean equal counts."
    space_note = "Accounted cache bytes, not process RAM. Snapshot bytes count when retained. Overlapping lines mean similar use."
    if trace.get("snapshot_model_kind") == "adaptive_estimate":
        space_note = "Estimated cache space, not RAM. Panels use different y scales; similar bars mean similar byte use."
    hit_dir, memory_dir = output / "cache", output / "memory"
    hit_dir.mkdir(parents=True, exist_ok=True)
    memory_dir.mkdir(parents=True, exist_ok=True)

    for field, title, ylabel in (("hits", "Cache hits under tight budgets", "Tool-cache hits"),
                                 ("misses", "Cache misses under tight budgets", "Tool-cache misses")):
        if trace.get("snapshot_model_kind") == "adaptive_estimate":
            title = "Cache hits versus footprint budgets" if field == "hits" else "Cache misses versus footprint budgets"
        figure, (axis,) = frame(title, detail, count_note)
        budget_note = ("25–125% of the estimated full footprint; 1–2 GiB shown in the overview"
                       if trace.get("snapshot_model_kind") == "adaptive_estimate"
                       else "Small-budget range; 1–2 GiB results are in the overview graph")
        panel(axis, "", budget_note, ylabel)
        all_y = []
        for index, (policy, (name, color)) in enumerate(styles.items()):
            y = [rows[b, policy][field] for b in small]
            curve(axis, [b / scale for b in small], y, index, name, color)
            all_y.extend(y)
        if field == "hits":
            axis.set_ylim(0, max(1, max(all_y)) * 1.12)
        else:
            padding = max(1, (max(all_y) - min(all_y)) * .13)
            axis.set_ylim(min(all_y) - padding, max(all_y) + padding)
            figure.text(.10, .14, "Miss axis is zoomed; it does not start at zero.", fontsize=10, color=MUTED)
        axis.set_xlabel(f"Configured cache budget ({unit})")
        axis.set_xticks([b / scale for b in small], [f"{b / scale:.1f}" for b in small])
        axis.legend(loc="upper center", bbox_to_anchor=(.5, 1.25), ncol=len(styles), frameon=False, fontsize=9)
        save(figure, hit_dir, f"{label}-{field}-vs-budget")

    outcomes = sorted({group for r in data["cpu"] for group in r.get("groups", {})})
    if len(outcomes) > 1:
        chosen = list(dict.fromkeys([small[0], large[0] if large else budgets[-1]]))
        figure, axes = frame("Cache hits by rollout outcome", detail,
                             "A failed rollout can still contain reusable successful commands.", columns=len(chosen))
        for axis, budget in zip(axes, chosen):
            description = f"{budget / scale:.1f} {unit}" if budget < 2**30 else f"{budget / 2**30:g} GiB"
            panel(axis, description, "Cache budget", "Tool-cache hits")
            bottom = np.zeros(len(cached))
            for outcome, color in zip(outcomes, ("#3562A6", "#B84D25", "#087D73")):
                counts = [rows[budget, policy].get("groups", {}).get(outcome, {}).get("hits", 0) for policy in cached]
                axis.bar(range(len(cached)), counts, bottom=bottom, color=color, label=outcome.capitalize() + " rollout")
                for x, count in enumerate(counts):
                    if count > 1:
                        axis.text(x, bottom[x] + count / 2, str(count), ha="center", va="center", color="white", fontsize=10)
                bottom += counts
            for x, total in enumerate(bottom):
                axis.text(x, total + .4, f"{total:g} total", ha="center", fontsize=9)
            axis.set_ylim(0, max(1, max(r["hits"] for r in data["cpu"])) * 1.5)
            axis.set_xticks(range(len(cached)), [name for name, _ in cached.values()], rotation=18, ha="right")
            axis.legend(frameon=False, fontsize=9, loc="upper left")
        save(figure, hit_dir, f"{label}-hits-by-rollout-outcome")

    figure, axes = frame("Peak accounted cache space", detail, space_note, columns=2 if large else 1)
    axis = next(axes)
    panel(axis, "Footprint budgets", "Dashed gray line = configured budget", f"Peak cache space ({unit})")
    for index, (policy, (name, color)) in enumerate(styles.items()):
        curve(axis, [b / scale for b in small], [rows[b, policy]["peak_cache_bytes"] / scale for b in small], index, name, color)
    axis.plot([b / scale for b in small], [b / scale for b in small], "--", color=MUTED, alpha=.5)
    axis.set_xlabel(f"Configured cache budget ({unit})")
    axis.set_ylim(bottom=0)
    axis.legend(frameon=False, fontsize=9, loc="upper left")
    if large:
        axis = next(axes)
        project_note = ("Own vertical scale for the 1–2 GiB budgets"
                        if trace.get("snapshot_model_kind") == "adaptive_estimate"
                        else "Same space scale as the left panel")
        panel(axis, "Project budgets", project_note, f"Peak cache space ({unit})")
        width = .8 / max(1, len(cached))
        for index, (policy, (name, color)) in enumerate(cached.items()):
            x = np.arange(len(large)) + (index - (len(cached) - 1) / 2) * width
            axis.bar(x, [rows[b, policy]["peak_cache_bytes"] / scale for b in large], width*.9, color=color, label=name)
        axis.set_xticks(range(len(large)), [f"{b / 2**30:g} GiB" for b in large])
        axis.set_xlabel("Configured cache budget")
        axis.set_ylim(bottom=0)
        axis.legend(frameon=False, fontsize=9, loc="upper left")
    maximum = max(max(small) / scale, max(r["peak_cache_bytes"] for r in data["cpu"]) / scale)
    for axis in figure.axes:
        axis.set_ylim(0, max(1, maximum) * 1.15)
    if large and trace.get("snapshot_model_kind") == "adaptive_estimate":
        project_peak = max(rows[b, p]["peak_cache_bytes"] / scale for b in large for p in cached)
        figure.axes[1].set_ylim(0, max(.1, project_peak) * 1.2)
    save(figure, memory_dir, f"{label}-cache-space")

    figure, (axis,) = frame("Cache hits versus space used", detail,
                            "Space is peak accounted bytes, not RAM. More hits at similar space means better cache-space efficiency.")
    panel(axis, "", "One point per tight-budget configuration; repeated points overlap", "Tool-cache hits")
    for index, (policy, (name, color)) in enumerate(styles.items()):
        points = list(dict.fromkeys((rows[b, policy]["peak_cache_bytes"] / scale, rows[b, policy]["hits"]) for b in small))
        curve(axis, [x for x, _ in points], [y for _, y in points], index, name, color)
    axis.set_xlabel(f"Peak accounted cache space used ({unit})")
    axis.set_xlim(left=0)
    axis.set_ylim(0, max(1, max(r["hits"] for r in data["cpu"])) * 1.12)
    axis.legend(loc="upper center", bbox_to_anchor=(.5, 1.25), ncol=len(styles), frameon=False, fontsize=9)
    save(figure, memory_dir, f"{label}-hits-vs-space")
    if trace.get("snapshot_model_kind") == "adaptive_estimate":
        lifecycle_figures(data, output, label)


def lifecycle_figures(data, output, label):
    rows = {(r["budget_bytes"], r["policy"]): r for r in data["cpu"]}
    budgets = sorted({b for b, _ in rows})
    styles = policy_styles({p for _, p in rows} - {"no_cache"})
    snapshot_dir, memory_dir = output / "snapshots", output / "memory"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(budgets))
    labels = [f"{b / 2**30:.2g}" for b in budgets]
    rule = data["trace"].get("snapshot_rule", "adaptive")
    detail = f"Full-trace snapshot estimate · {rule.replace('_', ' ')} client rule · 887 calls, all rollout outcomes"
    figure, axes = frame("Snapshot creation, admission and restoration", detail,
                         "Creation is charged even if admission is rejected. Zero restores means no matching checkpoint was used.", columns=3)
    for axis, field, title in zip(axes, ("snapshot_offers", "snapshot_insertions", "snapshot_restores"),
                                   ("Copies created", "Copies admitted", "Restores used")):
        panel(axis, title, "Runtime decisions", "Count")
        values = []
        for index, (policy, (name, color)) in enumerate(styles.items()):
            y = [rows[b, policy][field] for b in budgets]
            curve(axis, x, y, index + 1, name, color)
            values.extend(y)
        axis.set_xticks(x, labels, rotation=25)
        axis.set_xlabel("Cache budget (GiB)")
        axis.set_ylim(0, max(1, max(values)) * 1.2)
        if not any(values):
            axis.set_yticks([0, 1])
            axis.text(.5, .5, "Enabled; zero used\nin this run", transform=axis.transAxes, ha="center", color=MUTED)
    figure.legend(*figure.axes[0].get_legend_handles_labels(), loc="upper center",
                  bbox_to_anchor=(.5, .84), ncol=4, frameon=False, fontsize=9)
    save(figure, snapshot_dir, f"{label}-snapshot-activity")

    figure, (axis,) = frame("Additional modeled work after caching", detail,
                            "Aggregate work includes creation, restore, startup and prefix replay; it is not measured wall time.")
    panel(axis, "", "Above zero = extra work relative to cache off", "Additional modeled work (seconds)")
    for index, (policy, (name, color)) in enumerate(styles.items()):
        curve(axis, x, [-rows[b, policy]["net_work_saved_us"] / 1e6 for b in budgets], index + 1, name, color)
    axis.axhline(0, color=MUTED, linewidth=1)
    axis.set_xticks(x, labels)
    axis.set_xlabel("Cache budget (GiB)")
    axis.legend(loc="upper center", bbox_to_anchor=(.5, 1.25), ncol=4, frameon=False, fontsize=9)
    save(figure, snapshot_dir, f"{label}-modeled-work")

    selected = [b for b in budgets if b in {2**30, 2**31}]
    if selected:
        figure, axes = frame("What occupies the cache budget", detail,
                             "Composition at peak total accounted cache space. Snapshots are filesystem storage, not RAM.", columns=len(selected))
        for axis, budget in zip(axes, selected):
            panel(axis, f"{budget / 2**30:g} GiB", "Configured budget", "Accounted cache space (GiB)")
            snapshots = [rows[budget, p]["snapshot_bytes_at_peak_cache"] / 2**30 for p in styles]
            graph = [(rows[budget, p]["peak_cache_bytes"] - rows[budget, p]["snapshot_bytes_at_peak_cache"]) / 2**30 for p in styles]
            axis.bar(range(len(styles)), snapshots, color="#3562A6", label="Snapshots")
            axis.bar(range(len(styles)), graph, bottom=snapshots, color="#B84D25", label="Results and graph")
            axis.set_xticks(range(len(styles)), [name for name, _ in styles.values()], rotation=18, ha="right")
            axis.set_ylim(0, max(selected) / 2**30 * 1.4)
            axis.legend(frameon=False, fontsize=9, loc="upper left")
        save(figure, memory_dir, f"{label}-cache-composition")
        sandbox_benefit_figures(data, output, label)


def sandbox_benefit_figures(data, output, label):
    """Separate avoided startup/tool work from snapshot costs, using saved totals."""
    timed = {(r["budget_bytes"], r["policy"]): r for r in data["timed"] if r["policy"] != "no_cache"}
    styles = policy_styles({policy for _, policy in timed})
    selected = [b for b in (2**30, 2**31) if any(budget == b for budget, _ in timed)]
    if not selected:
        return
    baseline = data["cache_off"]["work"]
    measurements = {}
    for (budget, policy), row in timed.items():
        work = row["work"]
        tool = baseline["tool_us"] - work["tool_us"] - work["prefix_replay_us"]
        startup = baseline["startup_us"] - work["startup_us"]
        net = tool + startup - work["snapshot_create_us"] - work["snapshot_restore_us"]
        assert net == data["cache_off"]["modeled_work_us"] - row["modeled_work_us"]
        measurements[budget, policy] = {
            "budget_bytes": budget, "policy": policy, "tool_work_avoided_us": tool,
            "startup_avoided_us": startup, "snapshot_create_us": work["snapshot_create_us"],
            "snapshot_restore_us": work["snapshot_restore_us"], "net_work_avoided_us": net,
            "snapshot_restores": row["snapshot_restores"],
            "commands_skipped_by_snapshot": row["commands_skipped_by_snapshot"],
        }
    folder = output / "snapshots"
    with (folder / f"{label}-sandbox-work.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(next(iter(measurements.values()))))
        writer.writeheader()
        writer.writerows(measurements.values())
    rule = data["trace"].get("snapshot_rule", "adaptive").replace("_", " ")
    detail = f"Full-trace snapshot estimate · {rule} rule · all 500 rollouts"
    note = "Modeled work seconds, not elapsed time. Startup avoided does not subtract restore cost; costs are shown separately."
    figure, axes = frame("Tool and fresh-sandbox work avoided", detail, note, columns=len(selected))
    peak = max(max(0, measurements[b, p]["tool_work_avoided_us"]) +
               max(0, measurements[b, p]["startup_avoided_us"]) for b in selected for p in styles) / 1e6
    for axis, budget in zip(axes, selected):
        panel(axis, f"{budget / 2**30:g} GiB", "Positive = work avoided relative to cache off", "Work avoided (seconds)")
        positive, negative = np.zeros(len(styles)), np.zeros(len(styles))
        for field, name, color in (("tool_work_avoided_us", "Tool work avoided after replay", "#087D73"),
                                   ("startup_avoided_us", "Fresh sandbox startup avoided", "#3562A6")):
            values = np.array([measurements[budget, p][field] / 1e6 for p in styles])
            axis.bar(range(len(styles)), values, bottom=np.where(values >= 0, positive, negative), color=color, label=name)
            positive += np.maximum(values, 0)
            negative += np.minimum(values, 0)
        for x, value in enumerate(positive + negative):
            axis.text(x, value + max(peak, 1)*.025, f"{value:.2f}", ha="center", fontsize=9)
        axis.axhline(0, color=MUTED, linewidth=1)
        axis.set_ylim(min(0, min(negative)*1.2), max(1, peak*1.45))
        axis.set_xticks(range(len(styles)), [name for name, _ in styles.values()], rotation=18, ha="right")
        axis.legend(frameon=False, fontsize=8.5, loc="upper left")
        if peak == 0:
            axis.set_yticks([0, 1])
            axis.text(.5, .45, "No startup or tool work\navoided in this run", transform=axis.transAxes, ha="center", color=MUTED)
    save(figure, folder, f"{label}-sandbox-work-saved")

    figure, axes = frame("Sandbox reuse benefit versus snapshot costs", detail,
                         "Above zero = avoided work; below zero = cost. Black diamonds show net avoided work. These are modeled totals.", columns=len(selected))
    for axis, budget in zip(axes, selected):
        panel(axis, f"{budget / 2**30:g} GiB", "Benefit and cost are both charged", "Work saved / spent (seconds)")
        positive, negative = np.zeros(len(styles)), np.zeros(len(styles))
        for field, sign, name, color in (
            ("tool_work_avoided_us", 1, "Tool work avoided", "#087D73"),
            ("startup_avoided_us", 1, "Startup avoided", "#3562A6"),
            ("snapshot_create_us", -1, "Snapshot creation", "#B84D25"),
            ("snapshot_restore_us", -1, "Snapshot restore", "#79519A"),
        ):
            values = np.array([sign * measurements[budget, p][field] / 1e6 for p in styles])
            axis.bar(range(len(styles)), values, bottom=np.where(values >= 0, positive, negative), color=color, label=name)
            positive += np.maximum(values, 0)
            negative += np.minimum(values, 0)
        axis.plot(range(len(styles)), [measurements[budget, p]["net_work_avoided_us"] / 1e6 for p in styles],
                  "D", color=INK, markersize=5, label="Net avoided work")
        axis.axhline(0, color=MUTED, linewidth=1)
        axis.set_ylim(min(negative)*1.15, max(1, max(positive)*1.4, -min(negative)*.12))
        axis.set_xticks(range(len(styles)), [name for name, _ in styles.values()], rotation=18, ha="right")
    figure.legend(*figure.axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .84),
                  ncol=5, frameon=False, fontsize=8.5)
    save(figure, folder, f"{label}-sandbox-cost-balance")


def snapshot_figures(source, output):
    document = json.loads(source.read_text())
    profiles = document["profiles"]
    memory_dir, timing_dir = output / "memory", output / "timing"
    memory_dir.mkdir(parents=True, exist_ok=True)
    timing_dir.mkdir(parents=True, exist_ok=True)
    figure, (axis,) = frame("Measured snapshot sizes", "Workload profiles and separate validation fixtures",
                            "Stored archive plus metadata where present, not RAM. Only the hello-world profile is used in the snapshot model.")
    panel(axis, "", "Blue: workload profiles. Gray: validation fixtures.", "Retained snapshot size (MiB)")
    x = np.arange(len(profiles))
    sizes = [row["snapshot_bytes"] / 2**20 for row in profiles]
    colors = ["#3562A6" if r["kind"] == "workload" else "#8398AC" for r in profiles]
    axis.bar(x, sizes, color=colors)
    for position, value in zip(x, sizes):
        axis.text(position, value + max(sizes)*.02, f"{value:.2f}", ha="center", fontsize=10)
    axis.set_xticks(x, [r["label"] for r in profiles], rotation=12, ha="right")
    axis.set_ylim(0, max(sizes) * 1.15)
    save(figure, memory_dir, "snapshot-sizes")

    figure, (axis,) = frame("Snapshot creation and restore times", "CPU measurements from the same saved profiles",
                            "Setups differ between workload profiles and canaries. Restore includes importing and starting a container.")
    panel(axis, "", "Creation is the backend's fork/export operation", "Seconds")
    for offset, field, name, color in ((-.19, "create_seconds", "Create / fork", "#3562A6"),
                                      (.19, "restore_seconds", "Restore", "#B84D25")):
        values = [row[field] for row in profiles]
        axis.bar(x + offset, values, .36, label=name, color=color)
        for position, value in zip(x + offset, values):
            axis.text(position, value + .15, f"{value:.2f}", ha="center", fontsize=9)
    axis.set_xticks(x, [r["label"] for r in profiles], rotation=12, ha="right")
    axis.set_ylim(0, max(row["restore_seconds"] for row in profiles)*1.18)
    axis.legend(frameon=False, loc="upper left")
    save(figure, timing_dir, "snapshot-create-restore")
    fields = ["label", "kind", "snapshot_bytes", "fresh_start_seconds", "create_seconds", "restore_seconds", "used_in_snapshot_model", "source"]
    with (output / "snapshot-measurements.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(profiles)


def sensitivity_figures(main_results, sensitivity_root, output):
    main = json.loads((main_results / "replay-data.json").read_text())
    cases = {"main": main}
    for name in ("half-size", "double-size", "half-time", "slow-time"):
        cases[name] = json.loads((sensitivity_root / name / "replay-data.json").read_text())
    rows = {name: {(r["budget_bytes"], r["policy"]): r for r in data["cpu"]} for name, data in cases.items()}
    styles = policy_styles({p for _, p in rows["main"]} - {"no_cache"})
    groups = [(["half-size", "main", "double-size"], [.5, 1., 2.], "Snapshot size scale", False),
              (["half-time", "main", "slow-time"], [.5, 1., 10.], "Snapshot time scale (log axis)", True)]
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    figure.subplots_adjust(left=.10, right=.96, top=.78, bottom=.14, hspace=.65, wspace=.25)
    figure.text(.08, .95, "Do snapshot estimates change policy hit counts?", fontsize=22, fontweight="bold")
    figure.text(.08, .905, "Same full trace and adaptive rule; vary one assumption at a time", color=MUTED, fontsize=11)
    for row_index, (names, x, xlabel, log) in enumerate(groups):
        for column, budget in enumerate((2**30, 2**31)):
            axis = axes[row_index, column]
            panel(axis, f"{budget / 2**30:g} GiB", "Other scale held at 1×", "Tool-cache hits")
            for index, (policy, (name, color)) in enumerate(styles.items()):
                curve(axis, x, [rows[key][budget, policy]["hits"] for key in names], index + 1, name, color)
            if log:
                axis.set_xscale("log")
            axis.set_xticks(x, [f"{value:g}×" for value in x])
            axis.set_xlabel(xlabel)
            axis.set_ylim(0, 26)
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .88),
                  ncol=4, frameon=False, fontsize=9)
    figure.text(.08, .035, "All rollout outcomes included. Snapshot costs and sizes outside measured task samples are estimates.", color=MUTED, fontsize=9.5)
    save(figure, output / "cache", "snapshot-estimate-sensitivity")

    figure, axes = frame("How estimates change the full cache footprint", "Adaptive snapshots; budget removed to measure retained space",
                         "Footprints are estimated storage plus graph/value bytes, not RAM. Size and time scales are varied separately.", columns=2)
    peak = max(data["unbounded"]["peak_cache_bytes"] / 2**30 for data in cases.values())
    for axis, (names, x, xlabel, log) in zip(axes, groups):
        panel(axis, "", "Dashed/dotted lines show project budgets", "Estimated full footprint (GiB)")
        axis.plot(x, [cases[name]["unbounded"]["peak_cache_bytes"] / 2**30 for name in names], "o-", color="#3562A6", label="Full cache")
        axis.axhline(1., color=MUTED, linestyle="--", linewidth=1, label="1 GiB budget")
        axis.axhline(2., color=MUTED, linestyle=":", linewidth=1, label="2 GiB budget")
        if log:
            axis.set_xscale("log")
        axis.set_xticks(x, [f"{value:g}×" for value in x])
        axis.set_xlabel(xlabel)
        axis.set_ylim(0, peak * 1.15)
        axis.legend(frameon=False, loc="upper left", fontsize=9)
    save(figure, output / "memory", "snapshot-estimate-sensitivity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--snapshot-profiles", type=Path)
    parser.add_argument("--sensitivity-root", type=Path)
    args = parser.parse_args()
    count_and_space_figures(args.results_dir, args.output_dir, args.label)
    if args.snapshot_profiles:
        snapshot_figures(args.snapshot_profiles, args.output_dir)
    if args.sensitivity_root:
        sensitivity_figures(args.results_dir, args.sensitivity_root, args.output_dir)
    print(f"Separate cache, memory and timing figures saved in {args.output_dir}")
