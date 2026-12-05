"""Draw policy and tool-call graph figures from saved replay measurements."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.colors import to_hex, to_rgb
from matplotlib.ticker import FuncFormatter
import numpy as np

OUTPUT = Path(__file__).resolve().parents[3] / "pilot-policy-figures"
POLICIES = {
    "no_cache": ("Bare calls", "#627083"),
    "ttl_and_watermark": ("TTL/watermark", "#79519A"),
    "lru": ("LRU", "#3562A6"),
    "lfu": ("LFU", "#087D73"),
    "cost_aware": ("Cost-aware", "#B84D25"),
}
BACKGROUND = "#F5F7FA"
INK = "#16283D"
MUTED = "#4F657C"
GRID = "#DEE6EE"
REPEAT = "#135E9A"
BYTE_UNITS = ((1024 ** 3, "GiB"), (1024 ** 2, "MiB"), (1024, "KiB"), (1, "B"))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "figure.facecolor": BACKGROUND, "axes.facecolor": BACKGROUND,
    "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "pdf.fonttype": 42,
})


def tint(color, strength):
    return tuple(1 - (1 - channel) * strength for channel in to_rgb(color))


def byte_unit(size):
    return next((scale, unit) for scale, unit in BYTE_UNITS if size >= scale or scale == 1)


def format_bytes(size):
    scale, unit = byte_unit(size)
    return f"{size / scale:.3g} {unit}"


def save(figure, directory, name):
    figure.savefig(directory / f"{name}.png", dpi=190, facecolor=BACKGROUND)
    figure.savefig(directory / f"{name}.pdf", facecolor=BACKGROUND)
    plt.close(figure)


def panel(axis, title, detail, ylabel):
    axis.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=22)
    axis.text(0, 1.027, detail, transform=axis.transAxes, color=MUTED, fontsize=9.5)
    axis.set_ylabel(ylabel, fontsize=10, labelpad=9)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.tick_params(length=0, pad=7)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def draw_hits(axis, rows, budgets, policies):
    panel(axis, "Cache hits and misses", "Each cell shows hits / misses. Darker cells show more hits.", "")
    axis.grid(False)
    peak_hits = max(1, max(row["hits"] for row in rows.values()))
    for i, (policy, (_, color)) in enumerate(policies.items()):
        for j, budget in enumerate(budgets):
            row = rows.get((budget, policy))
            if row is None:
                continue
            strength = 0.08 + 0.25 * row["hits"] / peak_hits
            axis.add_patch(Rectangle((j - 0.46, i - 0.39), 0.92, 0.78,
                                     facecolor=tint(color, strength), edgecolor="none"))
            axis.text(j, i, f"{row['hits']} / {row['misses']}", ha="center", va="center",
                      color=INK, fontsize=10, fontweight="bold")
    axis.set_xticks(range(len(budgets)), [format_bytes(budget) for budget in budgets])
    axis.set_yticks(range(len(policies)), [label for label, _ in policies.values()])
    axis.set_xlim(-0.5, len(budgets) - 0.5)
    axis.set_ylim(len(policies) - 0.5, -0.5)


def draw_hit_miss_comparison(directory, data):
    """Show tool-call counts without mixing them with verifier or time metrics."""
    trace = data["trace"]
    rows = {(row["budget_bytes"], row["policy"]): row for row in data["cpu"]}
    budgets = sorted({budget for budget, _ in rows})
    styles = policy_styles({policy for _, policy in rows})
    styles = {policy: ({"no_cache": "No cache", "ttl_and_watermark": "TTL"}.get(policy, label), color)
              for policy, (label, color) in styles.items()}
    snapshots = not trace.get("snapshot_policy", "disabled").startswith("disabled")
    estimated = trace.get("snapshot_model_kind") == "adaptive_estimate"
    rule = "Fixed-threshold" if trace.get("snapshot_rule") == "fixed_threshold" else "Adaptive"
    title = rule + " snapshot estimate" if estimated else ("Snapshot subset model" if snapshots else "Result-cache baseline")
    detail = f"{trace['tool_calls']:,} tool calls across {trace.get('trajectories', 0):,} rollouts"
    small = [budget for budget in budgets if budget < 2**30]
    selected = list(dict.fromkeys(small[:2] + ([2**30] if 2**30 in budgets else [budgets[-1]])))
    if estimated:
        selected = list(dict.fromkeys([b for b in (2**30, 2**31) if b in budgets] + [budgets[-2]]))
    figure, axes = plt.subplots(1, len(selected), figsize=(5.3 * len(selected), 5.8), squeeze=False)
    figure.subplots_adjust(left=.065, right=.975, top=.75, bottom=.25, wspace=.23)
    figure.text(.065, .94, f"{title}: cache hits and misses", fontsize=23, fontweight="bold")
    figure.text(.065, .885, detail + " · All rollout outcomes included", color=MUTED, fontsize=11.5)
    figure.text(.065, .84, "Bar height = hits. Labels = hits / misses. Counts exclude independent final verifiers.",
                color=MUTED, fontsize=10)
    peak = max(1, max(rows[(budget, policy)]["hits"] for budget in selected for policy in styles))
    for axis, budget in zip(axes.flat, selected):
        budget_title = format_bytes(budget)
        other = 2**31
        if budget == 2**30 and other in budgets and all(
            (rows[(budget, policy)]["hits"], rows[(budget, policy)]["misses"]) ==
            (rows[(other, policy)]["hits"], rows[(other, policy)]["misses"]) for policy in styles
        ):
            budget_title = "1 and 2 GiB (same counts)"
        panel(axis, budget_title, "Cache budget", "Cache hits")
        positions = np.arange(len(styles))
        values = [rows[(budget, policy)]["hits"] for policy in styles]
        axis.bar(positions, values, color=[color for _, color in styles.values()], width=.67)
        for position, policy in zip(positions, styles):
            row = rows[(budget, policy)]
            axis.text(position, row["hits"] + peak * .035, f"{row['hits']} / {row['misses']}",
                      ha="center", va="bottom", fontsize=9, fontweight="bold")
        labels = [label for label, _ in styles.values()]
        axis.set_xticks(positions, labels, rotation=22, ha="right")
        axis.set_ylim(0, peak * 1.23)
    note = (rule + " runtime placement; snapshot sizes and timings are calibrated estimates, including metadata."
            if estimated else "Snapshots use checked, fixed placements on two tasks; this is not an adaptive full-trace result."
            if snapshots else "Snapshots disabled for this baseline. Full accounted result cache: "
            + format_bytes(data["unbounded"]["peak_cache_bytes"]) + ".")
    figure.text(.065, .10, note, color=MUTED, fontsize=10)
    figure.text(.065, .055, "Failed command results are not cached. Known conflicting keys are excluded using the recording.",
                color=MUTED, fontsize=9.5)
    save(figure, directory, "cache-hits-misses")

    figure, axis = plt.subplots(figsize=(max(12, 1.5 * len(budgets) + 2), 5.7))
    figure.subplots_adjust(left=.16, right=.97, top=.70, bottom=.25)
    figure.text(.07, .94, f"{title}: complete budget sweep", fontsize=23, fontweight="bold")
    figure.text(.07, .88, detail + " · Tool hits / misses in every cell", color=MUTED, fontsize=11.5)
    draw_hits(axis, rows, budgets, styles)
    axis.set_xlabel("Cache budget", labelpad=12)
    figure.text(.07, .10, note, color=MUTED, fontsize=9.5)
    figure.text(.07, .055, "All rollout outcomes included. Failed command results and known conflicting keys are not cached.",
                color=MUTED, fontsize=9.5)
    save(figure, directory, "cache-hit-miss-sweep")


def saved_ms(row):
    if "net_work_saved_us" in row:
        return row["net_work_saved_us"] / 1000
    if "net_tool_time_saved_us" in row:
        return row["net_tool_time_saved_us"] / 1000
    if "observed_tool_time_saved_us" in row:
        return row["observed_tool_time_saved_us"] / 1000
    return row["tool_time_saved_ms"]


def policy_styles(names):
    styles = {policy: style for policy, style in POLICIES.items() if policy in names}
    for index, policy in enumerate(sorted(names - styles.keys())):
        styles[policy] = (policy.replace("_", " ").capitalize(), to_hex(plt.get_cmap("tab20")(index % 20)))
    return styles


def draw_latency(axis, tcp, styles):
    samples = defaultdict(list)
    for row in tcp:
        samples[(row["budget_bytes"], row["policy"])].append(row)
    panel(axis, "Cache request latency", "Dark bars show P50. Pale bars show P95.", "Milliseconds")
    labels = []
    budgets = {budget for budget, _ in samples}
    for index, ((budget, policy), runs) in enumerate(sorted(samples.items())):
        label, color = styles[policy]
        labels.append(label if len(budgets) == 1 else f"{label}\n{format_bytes(budget)}")
        values = [[row[key] for row in runs] for key in ("p50_ms", "p95_ms")]
        centers = [median(series) for series in values]
        errors = [[center - min(series) for center, series in zip(centers, values)],
                  [max(series) - center for center, series in zip(centers, values)]]
        axis.bar([index - 0.17, index + 0.17], centers, 0.30, color=[color, tint(color, 0.32)], yerr=errors,
                 error_kw={"ecolor": MUTED, "elinewidth": 0.9, "capsize": 3})
    axis.set_xticks(range(len(labels)), labels, rotation=25 if len(labels) > 5 else 0)
    if len(budgets) == 1:
        axis.set_xlabel(format_bytes(next(iter(budgets))) + " budget")


def draw_comparison(directory, data):
    trace = data["trace"]
    rows = {(row["budget_bytes"], row["policy"]): row for row in data["cpu"]}
    budgets = sorted({budget for budget, _ in rows})
    tcp = data.get("tcp", [])
    active = policy_styles({policy for _, policy in rows} | {row["policy"] for row in tcp})
    cached = {policy: style for policy, style in active.items() if policy != "no_cache"}
    x = np.arange(len(budgets))
    figure, axes = plt.subplots(2, 2, figsize=(max(14.8, len(budgets) * 1.8), 9.6))
    figure.subplots_adjust(left=0.123, right=0.955, bottom=0.16, top=0.79, wspace=0.25, hspace=0.57)
    title = trace.get("title", "Cache policy comparison")
    if trace.get("replay_kind") == "timed" and trace.get("snapshot_policy", "").startswith("disabled"):
        title = "Results-only baseline · " + trace.get("run_id", "Terminal-Bench")
    figure.text(0.074, 0.938, title, fontsize=28, fontweight="bold")
    description = [f"{trace['tool_calls']:,} calls", "timed replay" if trace.get("replay_kind") == "timed" else "serial replay"]
    if "trajectories" in trace:
        description.insert(1, f"{trace['trajectories']:,} trajectories")
    if trace.get("value_note"):
        description.append("row-count proxy values")
    figure.text(0.076, 0.894, "  •  ".join(description), color=MUTED, fontsize=12)
    figure.legend([Patch(color=color) for _, color in active.values()],
                  [label for label, _ in active.values()], loc="upper left", ncol=min(7, len(active)),
                  bbox_to_anchor=(0.069, 0.876), frameon=False, handlelength=1.0, columnspacing=1.7)

    counts, costs, memory, latency = axes.flat
    draw_hits(counts, rows, budgets, active)
    if trace.get("replay_kind") == "timed":
        panel(costs, "Net work avoided", "Charges prefix execution, startup, snapshot creation and restore.", "")
    else:
        panel(costs, "Duration of cache hits", "Sum of recorded durations before replay and restore costs.", "")
    snapshots = any(row.get("peak_snapshot_bytes", 0) for row in rows.values())
    memory_detail = "Dashed line shows each budget."
    if snapshots:
        memory_detail += " Hollow markers show peak snapshot bytes."
    panel(memory, "Peak accounted cache space", memory_detail, "")
    time_peak = max(abs(saved_ms(row)) for row in rows.values())
    time_scale = 1000 if time_peak >= 1000 else 1
    costs.set_ylabel("Seconds" if time_scale == 1000 else "Milliseconds")
    for policy, (_, color) in cached.items():
        positions = [i for i, budget in enumerate(budgets) if (budget, policy) in rows]
        values = [rows[(budgets[i], policy)] for i in positions]
        if not values:
            continue
        costs.plot(positions, [saved_ms(row) / time_scale for row in values], "o-", color=color)
        memory.plot(positions, [row["peak_cache_bytes"] for row in values], "o-", color=color)
        if snapshots:
            memory.plot(positions, [row.get("peak_snapshot_bytes", 0) for row in values],
                        "o", color=color, markerfacecolor="none", markersize=8)
    if trace.get("replay_kind") == "timed" and all(saved_ms(row) == 0 for row in rows.values()):
        costs.set_ylim(-1, 1)
        costs.set_yticks([0])
        costs.text(.5, .75, "Net avoided work is zero at every budget in this configuration.",
                   transform=costs.transAxes, ha="center", color=MUTED, fontsize=10)
    if min(saved_ms(row) for row in rows.values()) >= 0:
        costs.set_ylim(bottom=0)
    else:
        costs.axhline(0, color=MUTED, linewidth=1)
    memory.plot(x, budgets, "--", color=MUTED, linewidth=1.3)
    all_sizes = budgets + [row["peak_cache_bytes"] for row in rows.values() if row["peak_cache_bytes"]]
    if max(all_sizes) / min(all_sizes) > 64:
        memory.set_yscale("symlog", base=16, linthresh=min(all_sizes) / 2)
        memory.set_ylabel("Log scale")
    memory.set_ylim(bottom=0)
    memory.yaxis.set_major_formatter(FuncFormatter(
        lambda value, _: "" if 0 < value < min(all_sizes) / 4 else format_bytes(value)))
    for axis in (costs, memory):
        axis.set_xticks(x, [format_bytes(budget) for budget in budgets])
        axis.set_xlim(-0.5, len(budgets) - 0.5)

    if tcp:
        draw_latency(latency, tcp, active)
    elif "recorded_tool_ms_by_group" in trace and len(trace["recorded_tool_ms_by_group"]) > 1:
        cohort = trace["recorded_tool_ms_by_group"]
        budget = budgets[-1]
        panel(latency, "Hits by attempt outcome", f"Successful commands at {format_bytes(budget)}", "Hits")
        group_x = np.arange(len(cohort))
        cohort_rows = [row for (size, policy), row in rows.items() if size == budget and policy in cached]
        width = 0.8 / max(1, len(cohort_rows))
        for index, row in enumerate(cohort_rows):
            position = group_x + (index - (len(cohort_rows) - 1) / 2) * width
            color = cached[row["policy"]][1]
            latency.bar(position, [row.get("groups", {}).get(key, {}).get("hits", 0) for key in cohort],
                        width * 0.9, color=color)
        latency.set_xticks(group_x, [key.capitalize() + " attempts" for key in cohort])
    elif snapshots and "snapshot_bytes_at_peak_cache" in data.get("unbounded", {}):
        full = data["unbounded"]
        snapshot_bytes = full["snapshot_bytes_at_peak_cache"]
        graph_bytes = full["peak_cache_bytes"] - snapshot_bytes
        panel(latency, "Space at the combined peak", "Replay with the budget removed.", "")
        latency.set_axis_off()
        for index, (label, size) in enumerate((("Snapshots", snapshot_bytes), ("Graph data", graph_bytes))):
            y = 0.82 - 0.22 * index
            latency.text(0, y, label, transform=latency.transAxes, fontsize=12)
            latency.text(0.90, y, format_bytes(size), transform=latency.transAxes, ha="right",
                         fontsize=14, fontweight="bold")
    else:
        latency.set_axis_off()

    notes = []
    if trace.get("snapshot_model_kind") == "adaptive_estimate":
        notes.append("Runtime placements; snapshot sizes and timings are estimates calibrated from two CPU task samples.")
    if trace.get("snapshot_measurements_sha256"):
        notes.append(f"{trace['snapshot_offers']} eligible measured snapshot placement(s), using rebuilt CPU images and fixed placements.")
    if "overlapping_repeats" in trace:
        notes.append(f"{trace['overlapping_repeats']} repeats began before any matching call finished in the trace.")
    if trace.get("value_note"):
        notes.append(trace["value_note"])
    if tcp:
        notes.append("TCP latency includes lookup, any snapshot lease release, and insert on a miss.")
    if "ttl_and_watermark" in cached:
        notes.append("Capacity is enforced on insertion by the shared server policies." if trace.get("budget_enforcement") == "insert"
                     else "Historical TTL/watermark replay used different enforcement timing from the server.")
    for index, note in enumerate(notes):
        figure.text(0.076, 0.085 - 0.025 * index, note, color=MUTED, fontsize=9.5)
    save(figure, directory, "policy-comparison")


def tree_positions(paths):
    children = defaultdict(list)
    prefixes = {path[:depth] for path in paths for depth in range(1, len(path) + 1)}
    for path in sorted(prefixes):
        children[path[:-1]].append(path)
    positions = {}
    next_leaf = 0

    def place(path):
        nonlocal next_leaf
        if children[path]:
            locations = [place(child) for child in children[path]]
            height = (locations[0] + locations[-1]) / 2
        else:
            height = next_leaf
            next_leaf += 1
        positions[path] = len(path), height
        return height

    place(())
    return positions, next_leaf


def draw_graph(directory, data):
    trace = data["trace"]
    tasks = sorted(trace["tasks"], key=lambda key: min(row["wave"] for row in trace["tasks"][key]))
    nodes = defaultdict(dict)
    for row in trace["nodes"]:
        nodes[row["task"]][tuple(row["path"])] = row["requests"]
    if len(tasks) > 6 or any(len(paths) > 100 for paths in nodes.values()):
        draw_graph_overview(directory, trace, nodes, tasks)
        return
    layouts = {task: tree_positions(nodes[task]) for task in tasks}
    depth = max(len(row["path"]) for row in trace["nodes"])
    retained = {(row["task"], tuple(row["path"])) for row in data.get("final_values", {}).get("cost_aware", [])}
    overlay = "cost_aware" in data.get("final_values", {})
    orange = POLICIES["cost_aware"][1]

    figure = plt.figure(figsize=(14.8, max(8.7, 3.6 + len(tasks))))
    figure.text(0.074, 0.937, "Tool Call Graph and sandboxes", fontsize=28, fontweight="bold")
    description = (f"{len(tasks)} tasks  •  {trace['unique_keys']} distinct tool-call nodes  •  "
                   f"depth up to {depth}")
    if overlay:
        size = format_bytes(data["tcp"][0]["budget_bytes"])
        description += f"  •  {len(retained)} result values retained by cost-aware at {size}"
    figure.text(0.076, 0.894, description, color=MUTED, fontsize=11.5)
    handles = [Line2D([], [], marker="D", markerfacecolor=INK, markeredgecolor=INK, linestyle="none", label="Task root")]
    if overlay:
        handles += [Line2D([], [], marker="o", markerfacecolor=orange, markeredgecolor=orange,
                           linestyle="none", label="Result cached at end"),
                    Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor="#8398AC",
                           linestyle="none", label="Result absent at end")]
    handles.append(Line2D([], [], marker="o", markersize=9, markerfacecolor="none", markeredgecolor=REPEAT,
                          linestyle="none", label="Repeated key"))
    figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.069, 0.876), frameon=False, ncol=4)

    grid = figure.add_gridspec(len(tasks), 2, width_ratios=(3.9, 1.45),
                              height_ratios=[max(2, layouts[task][1]) for task in tasks],
                              left=0.078, right=0.951, bottom=0.14, top=0.80, hspace=0.72, wspace=0.16)
    for index, task in enumerate(tasks):
        axis = figure.add_subplot(grid[index, 0])
        positions, leaf_count = layouts[task]
        requests = nodes[task]
        repeated = sum(count > 1 for count in requests.values())
        axis.set_title(task, loc="left", fontweight="bold", fontsize=11, pad=6)
        axis.set_title(f"{len(requests)} nodes  ·  {repeated} repeated", loc="right", color=MUTED, fontsize=9.3, pad=6)
        for path, (x, y) in positions.items():
            if path:
                parent_x, parent_y = positions[path[:-1]]
                axis.plot([parent_x, x], [parent_y, y], color="#B1C0CD", linewidth=1.1, zorder=1)
        for path, (x, y) in positions.items():
            if not path:
                axis.scatter(x, y, marker="D", s=33, color=INK, zorder=3)
            else:
                cached = (task, path) in retained
                fill = (orange if cached else "white") if overlay else REPEAT
                edge = orange if cached else ("#8398AC" if overlay else REPEAT)
                axis.scatter(x, y, s=39, facecolor=fill, edgecolor=edge, linewidth=0.9, zorder=3)
                if requests.get(path, 0) > 1:
                    axis.scatter(x, y, s=113, facecolor="none", edgecolor=REPEAT, linewidth=1.4, zorder=4)
        axis.set_xlim(-0.43, depth + 0.42)
        axis.set_ylim(-0.42, max(0, leaf_count - 1) + 0.42)
        axis.set_xticks(range(depth + 1))
        axis.set_yticks([])
        axis.tick_params(axis="x", length=0, labelbottom=index == len(tasks) - 1, labelsize=8)
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.grid(axis="x", color=GRID, linewidth=0.7, linestyle=":")
        axis.set_axisbelow(True)
        if index == len(tasks) - 1:
            axis.set_xlabel("Path depth in tool calls", fontsize=9.5, labelpad=8)

    side = figure.add_subplot(grid[:, 1])
    side.set_axis_off()
    side.add_patch(FancyBboxPatch((0.03, 0.01), 0.94, 0.97, boxstyle="round,pad=0.02,rounding_size=0.04",
                                  transform=side.transAxes, edgecolor=GRID, facecolor="white", clip_on=False))
    side.text(0.10, 0.907, "Sandbox activity", transform=side.transAxes, fontsize=15, fontweight="bold")
    side.text(0.10, 0.846, f"{trace['initial_images']} starting images", transform=side.transAxes, fontsize=10.5, color=MUTED)
    side.text(0.10, 0.807, f"{trace['trajectories']} recorded rollouts", transform=side.transAxes, fontsize=10.5, color=MUTED)
    for index, task in enumerate(tasks):
        y = 0.73 - index * 0.35 / max(1, len(tasks) - 1)
        count = len(trace["tasks"][task])
        destinations = np.linspace(0.39, 0.82, count) if count > 1 else [0.62]
        side.plot([0.18, destinations[-1]], [y, y], transform=side.transAxes, color=GRID, linewidth=1.5)
        side.scatter(0.18, y, transform=side.transAxes, marker="D", s=39, color=INK, zorder=3)
        side.scatter(destinations, [y] * count, transform=side.transAxes, s=39, facecolor="white",
                     edgecolor=REPEAT, linewidth=1.15, zorder=3)
    side.plot([0.10, 0.90], [0.30, 0.30], transform=side.transAxes, color=GRID)
    side.text(0.10, 0.211, str(trace["snapshot_probes"]), transform=side.transAxes, fontsize=27, fontweight="bold")
    side.text(0.26, 0.224, "recorded snapshot probes", transform=side.transAxes, fontsize=10.1)
    if trace.get("recorded_snapshot_bytes"):
        total = format_bytes(trace["recorded_snapshot_bytes"])
        side.text(0.10, 0.131, f"{total} across the recorded probes", transform=side.transAxes,
                  fontsize=9.1, color=MUTED)
    figure.text(0.077, 0.055, "Branches show recorded prefixes. The sandbox panel counts starting images and rollouts from the trace.",
                fontsize=9.4, color=MUTED)
    save(figure, directory, "tcg-and-sandboxes")


def draw_graph_overview(directory, trace, nodes, tasks):
    busiest = sorted(tasks, key=lambda task: (-sum(nodes[task].values()), task))[:12][::-1]
    figure, axis = plt.subplots(figsize=(13, max(5, 2.5 + len(busiest) * 0.42)))
    figure.subplots_adjust(left=0.28, right=0.95, top=0.80, bottom=0.15)
    title = "Tool calls by task"
    if len(tasks) > len(busiest):
        title = f"Tool calls in the {len(busiest)} busiest tasks"
    panel(axis, title, f"{len(tasks)} tasks across {trace['trajectories']} trajectories", "")
    unique = [len(nodes[task]) for task in busiest]
    repeats = [sum(nodes[task].values()) - size for task, size in zip(busiest, unique)]
    axis.barh(busiest, unique, color="#8398AC", label="Distinct calls")
    axis.barh(busiest, repeats, left=unique, color=REPEAT, label="Repeated calls")
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("Calls")
    axis.legend(frameon=False, loc="lower right")
    figure.text(0.28, 0.04, f"{trace['initial_images']} starting images  •  "
                f"{trace['snapshot_probes']} snapshot probes", color=MUTED)
    save(figure, directory, "tcg-and-sandboxes")


def export_csv(directory, data):
    tcp_columns = {
        "median_tcp_p50_ms": "p50_ms", "median_tcp_p95_ms": "p95_ms",
        "median_tcp_total_request_ms": "total_request_ms", "median_tcp_hits": "hits",
        "median_tcp_final_bytes": "final_bytes",
        "median_tcp_final_snapshot_bytes": "final_snapshot_bytes",
    }
    fields = ("policy", "budget_bytes", "hits", "misses", "hit_rate", "tool_time_saved_ms",
              "net_tool_time_saved_us", "net_work_saved_us", "modeled_work_us", "prefix_commands_replayed", "prefix_replay_us",
              "snapshot_restores", "commands_skipped_by_snapshot",
              "snapshot_offers", "snapshots_reclaimed", "rejected_snapshot_copies",
              "peak_snapshot_storage_bytes", "snapshot_create_us", "snapshot_restore_us", "modeled_elapsed_us",
              "observed_tool_time_saved_us", "estimated_tool_time_ms", "peak_cache_bytes",
              "snapshot_bytes_at_peak_cache", "peak_snapshot_bytes", "snapshot_insertions",
              "rejected_inserts", *tcp_columns, "tcp_trials")
    with (directory / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in data["cpu"]:
            # Keep tool execution separate from snapshot/startup costs, which
            # are already included in modeled_work_us and net_work_saved_us.
            tool_saved_ms = row["net_tool_time_saved_us"] / 1000 if "net_tool_time_saved_us" in row else saved_ms(row)
            estimate = round(data["trace"]["recorded_tool_ms"] - tool_saved_ms, 3)
            output = {**row, "estimated_tool_time_ms": estimate}
            matching = [sample for sample in data["tcp"] if
                        (sample["policy"], sample["budget_bytes"]) == (row["policy"], row["budget_bytes"])]
            if matching:
                output.update({column: median(sample[key] for sample in matching)
                               for column, key in tcp_columns.items() if key in matching[0]})
                output["tcp_trials"] = len(matching)
            writer.writerow(output)


def render(directory):
    data = json.loads((directory / "replay-data.json").read_text())
    draw_comparison(directory, data)
    if data["trace"].get("replay_kind") == "timed":
        draw_hit_miss_comparison(directory, data)
    if data["trace"].get("nodes") and data["trace"].get("tasks"):
        draw_graph(directory, data)
    export_csv(directory, data)
    print(f"Figures and comparison CSV saved in {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    render(parser.parse_args().output_dir)
