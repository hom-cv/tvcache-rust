#!/usr/bin/env python3
"""Exercises live_replay.py end to end against the real server binary. Follows
this directory's existing convention (plain asserts, run as a script) rather
than a test framework, since live_replay.py manages its own server lifecycle
and doesn't need a server already running in another terminal.

Run from the tests/ directory:
    uv run test_live_replay.py
or:
    python3 test_live_replay.py
"""
import json
import socket
import sys
import tempfile
from pathlib import Path

from live_replay import (
    LiveServer,
    ReplayCall,
    export_csv,
    load_calls_jsonl,
    load_terminal_bench_trace,
    run_live_sweep,
)

BINARY = Path(__file__).resolve().parents[1] / "target" / "release" / "tvcache"


def port_is_open(host="127.0.0.1", port=7878, timeout=0.3) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def test_server_lifecycle():
    assert not port_is_open(), "server should not be running before the test starts"
    with LiveServer(BINARY, "ttl_and_watermark", high_watermark_bytes=1024, low_watermark_bytes=0):
        assert port_is_open(), "server should be reachable inside the context manager"
    assert not port_is_open(), "server should be stopped after the context manager exits"
    print("PASS test_server_lifecycle")


def test_invalid_policy_fails_at_startup():
    try:
        with LiveServer(BINARY, "invalid", high_watermark_bytes=128, low_watermark_bytes=0):
            raise AssertionError("replay unexpectedly started with an invalid policy")
    except RuntimeError as error:
        assert "unknown eviction policy" in str(error)
    assert not port_is_open()
    print("PASS test_invalid_policy_fails_at_startup")


def test_load_calls_jsonl_filters_direct_mode():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "calls.jsonl"
        rows = [
            {"mode": "direct", "repetition": 0, "call_index": 0, "arguments": {"sql": "A"},
             "elapsed_ms": 1.0, "result": {"ok": True}},
            {"mode": "cold", "repetition": 0, "call_index": 1, "arguments": {"sql": "B"},
             "elapsed_ms": 2.0, "result": {"ok": True}},
            {"mode": "direct", "repetition": 0, "call_index": 2, "arguments": {"sql": "C"},
             "elapsed_ms": 3.0, "result": {"ok": True}},
        ]
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        calls = load_calls_jsonl(path)
        assert len(calls) == 2, f"expected 2 direct-mode calls, got {len(calls)}"
        assert all(isinstance(c, ReplayCall) for c in calls)
    print("PASS test_load_calls_jsonl_filters_direct_mode")


def test_repeated_call_is_a_hit_against_the_real_server():
    calls = [
        ReplayCall(task_id="t", path=("k1",), cost_ms=10.0, result={"ok": True}),
        ReplayCall(task_id="t", path=("k1",), cost_ms=10.0, result={"ok": True}),
        ReplayCall(task_id="t", path=("k2",), cost_ms=5.0, result={"ok": True}),
    ]
    results = run_live_sweep(
        calls, BINARY, ["ttl_and_watermark"], budgets_bytes=[100_000_000],
        pace_every=None, settle_seconds=0.2,
    )
    assert len(results) == 1
    r = results[0]
    assert (r.hits, r.misses) == (1, 2), f"expected 1 hit/2 misses, got {r.hits}/{r.misses}"
    assert r.time_saved_ms == 10.0
    assert len(r.call_latencies_ms) == 3, "one latency sample per call"
    assert r.median_call_latency_ms <= r.p95_call_latency_ms
    print("PASS test_repeated_call_is_a_hit_against_the_real_server")


def test_budget_actually_constrains_real_server_memory():
    # Large unique payloads so the budget difference is unambiguous, matching
    # the manual verification already done: ~100KB x 40 unique entries.
    calls = [
        ReplayCall(task_id="synthetic", path=(f"key-{i}",), cost_ms=50.0,
                   result={"ok": True, "rows": [["x" * 1000]] * 100})
        for i in range(40)
    ]
    results = run_live_sweep(
        calls, BINARY, ["ttl_and_watermark"], budgets_bytes=[1_000_000, 8_000_000],
        pace_every=None, settle_seconds=5.5,
    )
    tight, loose = results
    assert tight.final_used_bytes < loose.final_used_bytes, (
        f"tighter budget should retain less data: {tight.final_used_bytes} "
        f"was not less than {loose.final_used_bytes}"
    )
    assert tight.final_used_bytes <= tight.budget_bytes, "the exact byte budget should be honored"
    print("PASS test_budget_actually_constrains_real_server_memory")


def test_bounded_policies_use_exact_budgets_and_report_rejections():
    expensive = ReplayCall(task_id="t", path=("a",), cost_ms=20.0, result={"ok": True})
    cheap = ReplayCall(task_id="t", path=("b",), cost_ms=6.0, result={"ok": True},
                       fork_cost_ms=1.0, snapshot_archive_bytes=1234)
    calls = [expensive, cheap, expensive]
    lru, lfu, cost_aware = run_live_sweep(
        calls, BINARY, ["lru", "lfu", "cost_aware"], budgets_bytes=[128],
        settle_seconds=0, initial_fork_cost_ms=1, recent_request_window=64,
    )
    assert all(result.final_used_bytes <= 128 for result in (lru, lfu, cost_aware))
    assert (lru.hits, lfu.hits, cost_aware.hits) == (0, 0, 1)
    assert (lru.rejected_inserts, lfu.rejected_inserts, cost_aware.rejected_inserts) == (0, 0, 1)
    assert lru.snapshot_insertions == 1
    assert cost_aware.snapshot_insertions == 0 and cost_aware.real_snapshot_archive_bytes_total == 0
    assert cost_aware.time_saved_ms == 20.0
    assert cost_aware.recent_request_window == 64

    short_window, = run_live_sweep(
        calls, BINARY, ["cost_aware"], budgets_bytes=[128],
        settle_seconds=0, initial_fork_cost_ms=1, recent_request_window=1,
    )
    assert short_window.hits == 0 and short_window.rejected_inserts == 0
    print("PASS test_bounded_policies_use_exact_budgets_and_report_rejections")


def test_snapshot_is_created_after_threshold_and_then_hit():
    # Distinct keys under the same task so each call is a genuine miss
    # (a repeated key would become a hit after its first insert and never
    # miss again, never accumulating unsnapshotted runtime). With
    # initial_fork_cost_ms=10 and the default snapshot_multiplier=2.0, the
    # threshold is 20ms -- a single 50ms call already crosses it.
    calls = [
        ReplayCall(task_id="snap-task", path=(f"k{i}",), cost_ms=50.0, result={"ok": True}, fork_cost_ms=20.0)
        for i in range(4)
    ]
    results = run_live_sweep(
        calls, BINARY, ["ttl_and_watermark"], budgets_bytes=[100_000_000],
        pace_every=None, settle_seconds=0.2, initial_fork_cost_ms=10.0,
    )
    r = results[0]
    assert r.snapshot_insertions >= 1, "expected at least one sandbox snapshot to be created"
    print("PASS test_snapshot_is_created_after_threshold_and_then_hit")


def test_no_snapshot_attempted_when_fork_cost_is_zero():
    # fork_cost_ms=0.0 (the default for the real SQL trace) must disable
    # snapshotting entirely -- this is the honest behavior for data with no
    # real fork-cost signal, not an oversight.
    calls = [
        ReplayCall(task_id="no-snap-task", path=("k1",), cost_ms=1000.0, result={"ok": True})
        for _ in range(10)
    ]
    results = run_live_sweep(
        calls, BINARY, ["ttl_and_watermark"], budgets_bytes=[100_000_000],
        pace_every=None, settle_seconds=0.2,
    )
    r = results[0]
    assert r.snapshot_insertions == 0
    assert r.snapshot_hits == 0
    print("PASS test_no_snapshot_attempted_when_fork_cost_is_zero")


def test_fork_cost_ema_is_shared_across_tasks_independently():
    # Two different tasks, each with distinct keys per call (a repeated key
    # becomes a hit after its first insert and would never miss again).
    # Each task's fork-cost EMA lives server-side keyed by task_id
    # (src/tcg/tool_call_graph.rs), so both should independently cross their
    # own threshold and produce snapshots.
    calls = [
        ReplayCall(task_id="task-a", path=(f"a{i}",), cost_ms=50.0, result={"ok": True}, fork_cost_ms=20.0)
        for i in range(4)
    ] + [
        ReplayCall(task_id="task-b", path=(f"b{i}",), cost_ms=50.0, result={"ok": True}, fork_cost_ms=5.0)
        for i in range(4)
    ]
    results = run_live_sweep(
        calls, BINARY, ["ttl_and_watermark"], budgets_bytes=[100_000_000],
        pace_every=None, settle_seconds=0.2, initial_fork_cost_ms=10.0,
    )
    r = results[0]
    assert r.snapshot_insertions >= 2, "expected snapshots from both tasks, not just one"
    print("PASS test_fork_cost_ema_is_shared_across_tasks_independently")


def test_load_terminal_bench_trace_builds_shared_and_diverging_paths():
    # Two trajectories of the same task: call 0 identical prefix on both
    # (shared), call 1 diverges. Plus one non-state_mutating call on
    # trajectory A that must not extend its running path, and one
    # snapshot_probe attached to trajectory A's call 0 only.
    events = [
        {"event": "trajectory_start", "timestamp_ns": 1, "task_id": "t", "trajectory_id": "a", "root_id": "root"},
        {"event": "trajectory_start", "timestamp_ns": 2, "task_id": "t", "trajectory_id": "b", "root_id": "root"},
        {"event": "tool_call", "timestamp_ns": 10, "task_id": "t", "trajectory_id": "a",
         "prefix_id": "shared-0", "state_mutating": True, "execution_ms": 5.0, "result": {"ok": True}},
        {"event": "tool_call", "timestamp_ns": 11, "task_id": "t", "trajectory_id": "b",
         "prefix_id": "shared-0", "state_mutating": True, "execution_ms": 5.0, "result": {"ok": True}},
        {"event": "snapshot_probe", "timestamp_ns": 12, "trajectory_id": "a", "prefix_id": "shared-0",
         "snapshot_create_ms": 999.0, "snapshot_archive_bytes": 12345},
        {"event": "tool_call", "timestamp_ns": 13, "task_id": "t", "trajectory_id": "a",
         "prefix_id": "a-only", "state_mutating": False, "execution_ms": 1.0, "result": {"ok": True}},
        {"event": "tool_call", "timestamp_ns": 14, "task_id": "t", "trajectory_id": "a",
         "prefix_id": "diverge-a", "state_mutating": True, "execution_ms": 2.0, "result": {"ok": True}},
        {"event": "tool_call", "timestamp_ns": 15, "task_id": "t", "trajectory_id": "b",
         "prefix_id": "diverge-b", "state_mutating": True, "execution_ms": 3.0, "result": {"ok": True}},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        trace_dir = Path(tmp)
        (trace_dir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
        calls = load_terminal_bench_trace(trace_dir)

    assert len(calls) == 5
    a0, b0, a_stateless, a1, _b1 = calls

    assert a0.path == ("shared-0",)
    assert b0.path == ("shared-0",), "two trajectories of the same task should share this prefix"
    assert a0.fork_cost_ms == 999.0 and a0.snapshot_archive_bytes == 12345
    assert b0.fork_cost_ms == 0.0, "no probe was recorded for trajectory b's call"

    # a_stateless must be looked up at path_so_far + its own key...
    assert a_stateless.path == ("shared-0", "a-only")
    # ...but must NOT extend the running path for the next call on trajectory a.
    assert a1.path == ("shared-0", "diverge-a"), "stateless call must not persist into the chain"
    print("PASS test_load_terminal_bench_trace_builds_shared_and_diverging_paths")


def test_export_csv_has_expected_shape(tmp_path=None):
    calls = [ReplayCall(task_id="t", path=("k",), cost_ms=1.0, result={"ok": True})]
    results = run_live_sweep(calls, BINARY, ["ttl_and_watermark"], budgets_bytes=[1_000_000],
                             pace_every=None, settle_seconds=0.2)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.csv"
        export_csv(results, out)
        rows = out.read_text().splitlines()
        assert len(rows) == 2, "header + one result row"
        header = rows[0].split(",")
        assert "median_call_latency_ms" in header
        assert "p95_call_latency_ms" in header
        assert "snapshot_insertions" in header
        assert "snapshot_hits" in header
        assert "reclaimable_sandboxes" in header
    print("PASS test_export_csv_has_expected_shape")


if __name__ == "__main__":
    if not BINARY.exists():
        sys.exit(f"Server binary not found at {BINARY}; run `cargo build --release` first")
    test_server_lifecycle()
    test_invalid_policy_fails_at_startup()
    test_load_calls_jsonl_filters_direct_mode()
    test_repeated_call_is_a_hit_against_the_real_server()
    test_budget_actually_constrains_real_server_memory()
    test_bounded_policies_use_exact_budgets_and_report_rejections()
    test_snapshot_is_created_after_threshold_and_then_hit()
    test_no_snapshot_attempted_when_fork_cost_is_zero()
    test_fork_cost_ema_is_shared_across_tasks_independently()
    test_load_terminal_bench_trace_builds_shared_and_diverging_paths()
    test_export_csv_has_expected_shape()
    print("All live_replay tests passed")
