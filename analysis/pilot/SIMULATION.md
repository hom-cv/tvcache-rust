# Run the CPU simulation

Use matching `cache-policy-baselines` branches of both repositories. Place them beside each other:

```text
project/
  tvcache-rust/
  tvclient/
  workload/        # supplied separately
  calibration.json
```

From the parent directory:

```bash
git clone --branch cache-policy-baselines https://github.com/hom-cv/tvcache-rust.git
git clone --branch cache-policy-baselines https://github.com/hom-cv/tvclient.git
python -m pip install -e ./tvclient numpy matplotlib
cargo build --manifest-path tvcache-rust/Cargo.toml --release --locked
```

Requires Python 3.10+ and a Rust toolchain. The fast simulator does not need Podman or a GPU. Real command execution requires rootless Podman and prepared task images.

## Fast replay

Supply a Terminal-Bench trace directory containing `events.jsonl`, `manifest.json`, `validation.json` and its saved worker manifests. The current loader verifies the completed, fixed-weight, cache-off workload and its provenance. Both passed and failed rollouts remain included. Supply a checked CPU snapshot calibration bundle from the same source trace; it must contain verified continuations. Raw traces, local measurements, images and generated figures are not included in these code branches.

```bash
python tvcache-rust/analysis/pilot/terminal_replay.py \
  --trace-dir /path/to/workload --adaptive-snapshots --snapshot-strategy reuse \
  --snapshot-calibration /path/to/calibration.json \
  --output-dir /path/to/new-results --plot
```

This saves the exact inputs, policy/budget sweep, cache-off baseline, per-event decisions, work totals and graph data. The default sweep includes 1/2 GiB and budgets around the measured or estimated full cache footprint. Choose a new output directory to preserve earlier results.

Snapshot calibration must describe the backend being modeled. Archive costs do not become layered costs just because a different backend exists. Unmeasured task/state costs are explicitly estimated. Fast replay excludes RPC, live size-query overhead, nonzero cleanup time and active sandbox RAM. Summed work is separate from elapsed time. The full-trace loader also applies a retrospective conflicting-output filter; this is an offline assumption, not live eligibility.

Use `--snapshot-strategy adaptive` for the older runtime threshold. `--snapshot-fixed-threshold-seconds N` is an adaptive diagnostic override. `--results-only` selects the result-cache baseline explicitly.

## Real CPU execution reference

Prepare task images and execute commands with the actual Python client and Rust server:

```bash
python tvcache-rust/analysis/pilot/prepare_terminal.py \
  --trace-dir /path/to/workload --output-dir /path/to/environments \
  --tasks hello-world fix-permissions
python tvcache-rust/analysis/pilot/executor_replay.py \
  --trace-dir /path/to/workload \
  --environments /path/to/environments/environments.json \
  --output-dir /path/to/new-execution-results \
  --tasks hello-world fix-permissions \
  --snapshot-strategy reuse --snapshot-backend layered
```

The real executor defaults to `reuse` plus `layered`. Use `--snapshot-backend archive` for full-filesystem export/import. The Python library keeps its `adaptive` default for compatibility, so other applications must select `snapshot_strategy="reuse"` explicitly.

The reference brackets policy runs with cache-off runs and runs verifiers independently. Different cached outputs, unstable cache-off outputs or changed source verifier outcomes invalidate a speed comparison. Builds are separate setup work. Measured wall time includes command execution, server lifecycle, RPC, boot, snapshot work and cleanup. Layered cache bytes are logical bytes beyond the shared task base plus metadata; they are not physical storage or RAM. Moving Podman storage to tmpfs is a separate experiment and is not automatic.

## Exact online snapshot rules

- Observe only requests already made. Keep the latest 4,096 requests by default (`--recent-request-window`). A candidate needs a strictly deeper request already observed in another rollout of the same task. Count distinct prior rollouts, capped at four, as a simple expected-use heuristic. This may miss the first reuse; it does not inspect future requests.
- After a successful, cacheable, state-changing execution, publish its value immediately. Price the cheapest known cold rebuild: fresh startup plus prefix commands, or an existing earlier checkpoint plus the remaining commands. Failed command costs and partial state count. Read-only commands do not enter state replay.
- Create only when `expected uses × max(0, rebuild time − restore time) > creation time`. Skip unknown rebuild costs and existing/pending copies.
- Check usefulness before requesting an engine size estimate. Reserve estimated cache bytes before creation. If capacity is sufficient, admit without priority comparisons. Under pressure, use the selected TTL/watermark, LRU, LFU or cost-aware admission/eviction implementation. Cost-aware prices the incoming snapshot; victim scoring still primarily measures value reuse.
- Commit actual size atomically. Size underestimation or graph changes can still cause rejection. Release failed/cancelled reservations; abandoned reservations expire after 300 seconds. The fast simulator uses its event clock for the same expiry. Pending snapshots are never returned by lookup. Lost commit replies trigger an ownership check before deleting any copy.
- Restore only when it advances state and is strictly cheaper than reaching that checkpoint from the current usable sandbox, or fresh startup/replay. Unknown costs cause replay.
- Track creation, restore and startup costs separately per task: first sample seeds the estimate, then 70% old + 30% new in integer microseconds. Client seeds are 1 s creation, 5 s restore and 1 s startup, configurable in the executor constructor. Accepted creation samples include the size-query preparation cost. Execution-cost history is bounded to 16,384 distinct task/path entries.

`src/snapshot_policy.rs` owns the shared decision code. `src/request_handler.rs` owns admission and reservations. `src/stateful_replay.rs` uses the same handler as the live server. The matching client branch contains the protocol adapter, executor, archive backend and layered backend.

Layered checkpoints use immutable Podman images sharing the pinned base layers. They preserve filesystem state rather than process memory. CPU measurements found faster restores and much smaller accounted snapshots, but creation remains expensive on this host. Validate the backend on the intended filesystem before claiming speedups.

## Checks and redraw

These checks use small CPU fixtures; they do not need the full trace. Run server-based tests sequentially because they share port 7878.

```bash
cargo test --manifest-path tvcache-rust/Cargo.toml --locked
python tvcache-rust/tests/test_reuse_snapshot_parity.py
python tvcache-rust/tests/test_adaptive_snapshot_parity.py
python tvcache-rust/tests/test_simulator_parity.py
python tvcache-rust/tests/test_terminal_snapshot_inputs.py
python tvcache-rust/tests/test_executor_replay.py
python tvcache-rust/tests/test_live_replay.py

python tvcache-rust/analysis/pilot/policy_figures.py \
  --results-dir /path/to/new-results --output-dir /path/to/figures --label reuse
```

Count graphs and memory/space graphs are separate. Saved results allow redraw without repeating simulation. `tests/benchmark_snapshot_backends.py` compares archive/layered backends on a pinned local image; `tests/test_layered_snapshot_chain.py` checks nested restore and deferred cleanup.
