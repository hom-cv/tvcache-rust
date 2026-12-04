"""Draw pilot policy and tool-call graph figures from saved replay measurements."""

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
from matplotlib.colors import to_rgb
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

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "figure.facecolor": BACKGROUND, "axes.facecolor": BACKGROUND,
    "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "pdf.fonttype": 42,
})


def tint(color, strength):
    return tuple(1 - (1 - channel) * strength for channel in to_rgb(color))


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
            row = rows[(budget, policy)]
            strength = 0.08 + 0.25 * row["hits"] / peak_hits
            axis.add_patch(Rectangle((j - 0.46, i - 0.39), 0.92, 0.78,
                                     facecolor=tint(color, strength), edgecolor="none"))
            axis.text(j, i, f"{row['hits']} / {row['misses']}", ha="center", va="center",
                      color=INK, fontsize=10, fontweight="bold")
    axis.set_xticks(range(len(budgets)), [f"{budget / 1024:g} KiB" for budget in budgets])
    axis.set_yticks(range(len(policies)), [label for label, _ in policies.values()])
    axis.set_xlim(-0.5, len(budgets) - 0.5)
    axis.set_ylim(len(policies) - 0.5, -0.5)


def draw_comparison(directory, data):
    trace = data["trace"]
    rows = {(row["budget_bytes"], row["policy"]): row for row in data["cpu"]}
    budgets = sorted({key[0] for key in rows})
    active = {policy: style for policy, style in POLICIES.items() if (budgets[0], policy) in rows}
    cached = {policy: style for policy, style in active.items() if policy != "no_cache"}
    group_x = np.arange(len(budgets))
    width = min(0.24, 0.82 / len(cached))
    figure, axes = plt.subplots(2, 2, figsize=(14.8, 9.6))
    figure.subplots_adjust(left=0.123, right=0.955, bottom=0.16, top=0.79, wspace=0.25, hspace=0.57)
    figure.text(0.074, 0.938, "Terminal trace cache policy comparison", fontsize=28, fontweight="bold")
    figure.text(0.076, 0.894,
                f"Job {trace['slurm_job_id']}  •  {trace['tool_calls']} tool calls  •  "
                f"{trace['trajectories']} trajectories  •  serial replay",
                color=MUTED, fontsize=12)
    figure.legend([Patch(color=color) for _, color in active.values()],
                  [label for label, _ in active.values()], loc="upper left", ncol=len(active),
                  bbox_to_anchor=(0.069, 0.876), frameon=False, handlelength=1.0, columnspacing=1.7)

    counts, costs, memory, latency = axes.flat
    draw_hits(counts, rows, budgets, active)
    panel(costs, "Tool time remaining", "Estimated from the recorded durations of replay misses.", "Seconds")
    tcp = data["tcp"]
    ttl_runs = [row for row in tcp if row["policy"] == "ttl_and_watermark"]
    memory_detail = "Dashed line shows each cache budget."
    if ttl_runs:
        memory_detail = "Dashed line is the budget. Diamond shows TTL at the end of TCP replay."
    panel(memory, "Peak accounted cache size", memory_detail, "KiB")
    bare_seconds = trace["recorded_tool_ms"] / 1000
    bare_color = POLICIES["no_cache"][1]

    for index, (policy, (_, color)) in enumerate(cached.items()):
        x = group_x + (index - (len(cached) - 1) / 2) * width
        values = [rows[(budget, policy)] for budget in budgets]
        remaining = [bare_seconds - row["tool_time_saved_ms"] / 1000 for row in values]
        costs.bar(x, remaining, width * 0.9, color=color)
        memory.bar(x, [row["peak_cache_bytes"] / 1024 for row in values], width * 0.9, color=color)
    costs.axhline(bare_seconds, color=bare_color, linestyle="--", linewidth=1.4, zorder=4)
    costs.annotate(f"Bare calls  {bare_seconds:.2f} s", (0.02, bare_seconds),
                   xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points",
                   fontsize=9.2, color=bare_color)
    costs.set_ylim(0, max(1, bare_seconds * 1.16))
    memory.plot(group_x, np.asarray(budgets) / 1024, "o--", color=MUTED, linewidth=1.4, markersize=4, zorder=4)
    if "no_cache" in active:
        memory.scatter(group_x, np.zeros(len(budgets)), s=22, color=bare_color, zorder=5, clip_on=False)
    memory_upper = budgets[-1] / 1024
    if ttl_runs:
        live_ttl_bytes = median(row["final_bytes"] for row in ttl_runs)
        ttl_x = budgets.index(ttl_runs[0]["budget_bytes"]) - (len(cached) - 1) * width / 2
        ttl_y = live_ttl_bytes / 1024
        ttl_color = POLICIES["ttl_and_watermark"][1]
        memory.scatter(ttl_x, ttl_y, marker="D", s=44, color=ttl_color, edgecolor="white", zorder=5)
        memory.annotate(f"{ttl_y:.1f}", (ttl_x, ttl_y), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=9, color=ttl_color)
        memory_upper = max(memory_upper, ttl_y)
    memory.set_ylim(0, memory_upper * 1.15)
    for axis in (costs, memory):
        axis.set_xticks(group_x, [f"{budget / 1024:g} KiB" for budget in budgets])
        axis.set_xlim(-0.5, len(budgets) - 0.5)

    if tcp:
        measured = {policy: style for policy, style in cached.items() if any(row["policy"] == policy for row in tcp)}
        trials = len(tcp) // len(measured)
        size = tcp[0]["budget_bytes"] // 1024
        panel(latency, "Cache request latency",
              f"{size} KiB  •  dark median P50, pale median P95  •  range across {trials} runs", "Milliseconds")
        upper = 0
        for index, (policy, (_, color)) in enumerate(measured.items()):
            policy_runs = [row for row in tcp if row["policy"] == policy]
            samples = [[row[key] for row in policy_runs] for key in ("p50_ms", "p95_ms")]
            medians = [median(values) for values in samples]
            ranges = [[center - min(values) for center, values in zip(medians, samples)],
                      [max(values) - center for center, values in zip(medians, samples)]]
            positions = [index - 0.17, index + 0.17]
            latency.bar(positions, medians, 0.30, color=[color, tint(color, 0.32)], yerr=ranges,
                        error_kw={"ecolor": MUTED, "elinewidth": 0.9, "capsize": 3})
            for position, value in zip(positions, medians):
                latency.annotate(f"{value:.0f}", (position, value), xytext=(5, 4), textcoords="offset points",
                                 ha="left", fontsize=9, color=color)
            upper = max(upper, max(samples[1]))
        latency.set_xticks(range(len(measured)), [label for label, _ in measured.values()], fontsize=10)
        latency.set_xlim(-0.55, len(measured) - 0.45)
        latency.set_ylim(0, max(1, upper * 1.20))
    else:
        latency.set_axis_off()
        latency.text(0.02, 0.75, "Cache request latency", fontsize=15, fontweight="bold")
        latency.text(0.02, 0.60, "This run collected in-process replay metrics.", color=MUTED)

    figure.text(0.076, 0.085, "TCP latency measures a lookup plus an insert on a miss. Bare calls bypass the cache.",
                color=MUTED, fontsize=9.5)
    if "ttl_and_watermark" in cached:
        figure.text(0.076, 0.061, "TTL/watermark checks after each insert in the simulator and every five seconds over TCP.",
                    color=MUTED, fontsize=9.5)
    figure.text(0.076, 0.037,
                f"In the original trace, {trace['overlapping_repeats']} of "
                f"{trace['tool_calls'] - trace['unique_keys']} repeats started before a matching call finished.",
                color=MUTED, fontsize=9.5)
    save(figure, directory, "policy-comparison")


def tree_positions(paths):
    children = defaultdict(list)
    for path in sorted(paths):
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
    layouts = {task: tree_positions(nodes[task]) for task in tasks}
    depth = max(len(row["path"]) for row in trace["nodes"])
    retained = {(row["task"], tuple(row["path"])) for row in data["final_values"].get("cost_aware", [])}
    overlay = "cost_aware" in data["final_values"]
    orange = POLICIES["cost_aware"][1]

    figure = plt.figure(figsize=(14.8, max(8.7, 3.6 + len(tasks))))
    figure.text(0.074, 0.937, "Tool Call Graph and sandboxes", fontsize=28, fontweight="bold")
    description = (f"Job {trace['slurm_job_id']}  •  {len(tasks)} tasks  •  "
                   f"{trace['unique_keys']} distinct tool-call nodes  •  depth up to {depth}")
    if overlay:
        size = data["tcp"][0]["budget_bytes"] // 1024
        description += f"  •  {len(retained)} result values retained by cost-aware at {size} KiB"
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
                if requests[path] > 1:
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
    side.text(0.10, 0.131, "Replay compares cached tool results.", transform=side.transAxes,
              fontsize=9.1, color=MUTED)
    figure.text(0.077, 0.055, "Branches show recorded prefixes. The sandbox panel counts starting images and rollouts from the trace.",
                fontsize=9.4, color=MUTED)
    save(figure, directory, "tcg-and-sandboxes")


def export_csv(directory, data):
    tcp_columns = {
        "median_tcp_p50_ms": "p50_ms", "median_tcp_p95_ms": "p95_ms",
        "median_tcp_total_request_ms": "total_request_ms", "median_tcp_hits": "hits",
        "median_tcp_final_bytes": "final_bytes",
    }
    fields = ("policy", "budget_bytes", "hits", "misses", "hit_rate", "tool_time_saved_ms",
              "estimated_tool_time_ms", "peak_cache_bytes", "rejected_inserts", *tcp_columns, "tcp_trials")
    with (directory / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in data["cpu"]:
            estimate = round(data["trace"]["recorded_tool_ms"] - row["tool_time_saved_ms"], 3)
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
    draw_graph(directory, data)
    export_csv(directory, data)
    print(f"Figures and comparison CSV saved in {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    render(parser.parse_args().output_dir)
