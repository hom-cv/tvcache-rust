# Poster policy comparison

`poster_policy_eval.py` compares the existing cache policies on the accepted terminal trace and four saved SQL query workloads. It uses footprint-based cache budgets, preserves large-budget controls, and audits eviction/hits against the live server. SQL inputs come from the pinned `verl-spider` Git revision; model/query traces and measurement outputs remain outside this repository. Snapshots are explicitly off for this policy comparison. `poster_policy_figures.py` redraws poster PNG/PDF/SVG figures from saved data. SQL values are row-count payload proxies, and terminal state reconstruction still counts against net savings.

```bash
python tvcache-rust/analysis/pilot/poster_policy_eval.py --trace-dir /path/to/terminal-trace --output-dir /path/to/new-results
python tvcache-rust/analysis/pilot/poster_policy_figures.py --evaluation /path/to/new-results/evaluation.json --output-dir /path/to/figures
```

For the December 5 training canaries, pass each job’s exported `*-replay/step-001-training-policy-000/` directory separately. The jobs share an internal run ID. Both used the initial policy before the first optimizer update.

For a multi-batch training run, pass its single job export directory containing `export-summary.json` to `poster_policy_eval.py --trace-dir`. It validates and joins the training batches in `training-input/`, preserves event clocks, and starts one cold cache per policy for the whole training workload. Evaluation batches are listed separately in the combined manifest and excluded. The recorded policy version identifies the producing batch. Verify completed updates from the raw trainer log and per-rank weight-change records.

Draw the actual TVCache graph from a saved poster evaluation with the following command. Use `--case sql-mixed-pressure` for the companion SQL figure. Each capture needs the evaluation's server binary and runs the four policies sequentially on the local server port. Each output includes the GIF, keyframe PNGs, a numbered tool index and the cache history. Use `--history /path/to/history.json` in place of `--evaluation` for offline redraw.

```bash
python tvcache-rust/analysis/pilot/cache_graph_movie.py --evaluation /path/to/new-results/evaluation.json --case terminal --output-dir /path/to/new-results/cache-graph
```

The shared policy implementations and their default settings are unchanged. The separate reuse-window sensitivity is exploratory. The following snapshot workflows remain available independently.

# Current snapshot workflow

The real-execution reference defaults to `--snapshot-strategy reuse --snapshot-backend layered`. For the fast model, add `--snapshot-strategy reuse` to the existing `--adaptive-snapshots --snapshot-calibration ...` command. Fast replay still uses the explicitly supplied backend calibration; archive measurements do not become layered measurements. The old adaptive and fixed-threshold modes remain comparison baselines.

[Setup, commands and exact snapshot rules](SIMULATION.md). Local workload traces and saved measurement folders are separate inputs and are not included in this repository.

# Tool trace replay and figures

For fast CPU policy evaluation with snapshots enabled, use the adaptive
mode. It chooses checkpoints at runtime, charges creation before publishing,
counts archive/metadata bytes in the budget, and restores or replays missing
state. Evicted copies are reclaimed only after restore leases are released.

```bash
python tvcache-rust/analysis/pilot/terminal_replay.py \
  --trace-dir tb1-v3-dataset500 --adaptive-snapshots \
  --snapshot-calibration final-trace-replay/latest/stateful-measured/podman-replay.json \
  --output-dir /tmp/new-snapshot-evaluation --plot
```

The trace supplies tool and startup times. Snapshot costs and sizes are
calibrated from checked CPU measurements and image sizes; unmeasured states
are estimates, not measurements. Archive size is assumed constant within
each task. The default rule matches the Python client: twice the task's
fork-cost estimate, starting at one second. The same server updates its
fork-cost moving average in both implementations. CPU parity tests compare
hits, executed commands, creation and restore under all four policies.

Use `--snapshot-size-scale` and `--snapshot-cost-scale` to check assumptions.
`--snapshot-fixed-threshold-seconds` is a separately labeled diagnostic
override, matching the client's fixed-threshold option. Rejected copies
still pay creation cost. Saved results include retained and total stored-copy
bytes; neither is measured RAM. Fast replay excludes RPC and deletion time.

For the real-execution reference, use `prepare_terminal.py` and
`executor_replay.py`. They rebuild task environments from hash-checked sources
and execute the recorded commands through the normal `TvcacheToolExecutor`,
using the live Rust policy implementations. Snapshots are created when the
client decides to create them. No snapshot probes or donor IDs are required.

From the project root:

```bash
python tvcache-rust/analysis/pilot/prepare_terminal.py \
  --trace-dir tb1-v3-dataset500 --output-dir /path/to/environments
python tvcache-rust/analysis/pilot/executor_replay.py \
  --trace-dir tb1-v3-dataset500 --environments /path/to/environments/environments.json \
  --output-dir /path/to/new-results
```

Preparation is a separate one-time cost. It pins base images, saves resulting
image IDs, installs recorded verifier dependencies, and keeps hidden tests
outside the agent container until verification. `--sources-only` checks all
inputs without building. Use `--tasks hello-world fix-permissions` explicitly
for a subset; replay otherwise requires all 50 task environments.

Real replay defaults to all four policies, 1/2 GiB, three trials and the online
`reuse` strategy with the layered backend. Each configuration starts with an empty server. Recorded first
arrivals and gaps between responses and subsequent requests are preserved.
Later requests wait for the actual preceding response. Each trial brackets
shuffled policy runs with cache-off runs. Verifiers execute independently.
Errors stay in the workload and failures are not cached. No filter based on
future trace outputs is applied.

`comparison.json` and `comparison.csv` contain measured wall time, including
server startup/shutdown, connection, boot, RPC, snapshot creation/restore,
monitoring and cleanup. Per-run `measurements.json` preserves individual
requests, operations, archive sizes and memory samples. Component durations
overlap under concurrency and must not be added to get wall time. Builds are
reported separately. Memory peaks are sampled lower bounds; retained archive
bytes, pending archive bytes and server RSS remain separate.

Changed cached outputs, unstable cache-off outputs or changed original
verifier outcomes invalidate a speed comparison. Differences from original
tool observations are also saved. This is fixed-command CPU replay; it does
not model how new observations might change the model's next response.
Filesystem export/import does not restore background processes or sockets.
Use successful downstream checks before making state-reuse claims.

Use `--budget-reference-bytes N` after measuring the full-cache footprint to
add budgets around it, alongside 1/2 GiB. `--budgets` selects exact capacities.
`--include-values-baseline` adds the result-only comparison. For diagnostics,
`--attempts-per-task`, `--idle-cap-seconds` and `--fixed-threshold-seconds`
shorten work or override the snapshot rule; label those runs as diagnostics.

The following fast models and historical experiments remain useful for
supplementary analysis. `terminal_replay.py` models concurrent arrivals,
sandbox startup, failed calls, prefix execution and independent verifiers.
It saves `timed-input.json` and `replay-data.json`; `collect.py` also keeps the
serial result-only comparison. Fixed snapshot placements do not test the
live client's adaptive snapshot decisions.

```bash
python3 analysis/pilot/terminal_replay.py --trace-dir /path/to/terminal-trace --results-only --output-dir /path/to/new-results --plot
```

The fast snapshot model requires `--snapshot-measurements /path/to/checked-podman-replay.json`. The importer checks its source trace hash and donor identities. `--tasks` selects the measured tasks. `--results-only` explicitly selects the baseline without snapshots. Trace state flags are passed into the Rust engine, including read-only calls.

Build the release server from this repository. Plotting uses Python with
Matplotlib and NumPy.

```bash
cargo build --release --locked
python3 analysis/pilot/collect.py --trace-dir /path/to/terminal-trace --output-dir /path/to/results --plot
python3 analysis/pilot/collect.py --bird-dir /path/to/bird-workload --output-dir /path/to/sql-results --plot
```

The Terminal-Bench directory must contain `events.jsonl`, `manifest.json`,
and `validation.json`. The BIRD directory must contain `queries.jsonl` and
`manifest.json`. BIRD query logs only contain row counts, so the replay
uses them as proxy payloads and skips admission for timeouts and errors.

Collection saves `replay-data.json`. Plotting saves `comparison.csv` and
figures in PNG and PDF. You can redraw the figures without running the
cache again.

Timed terminal replay also saves `cache-hits-misses` (focused policy bars)
and `cache-hit-miss-sweep` (counts at every budget), in PNG/PDF. Counts include
all tool requests from passed and failed rollouts; independent verifiers
are excluded from the tool-call denominator. See
`final-trace-replay/latest/policy-benchmark` from the project root for the
latest saved evaluation.

For separate graph sets with labeled zoomed axes, use `policy_figures.py`
with `--results-dir`, `--output-dir` and `--label`. It saves cache-count
figures under `cache/` and accounted cache-space/efficiency figures under
`memory/`. An optional `--snapshot-profiles` JSON file adds snapshot sizes
and creation/restore costs under `memory/` and `timing/`. The current exact
commands and available measurements are indexed in
`final-trace-replay/latest/policy-benchmark/figures/README.md`.

```bash
python3 analysis/pilot/plot.py --output-dir /path/to/results
```

For new traces, the sweep measures the footprint of an unbounded cache,
tests several capacities around that footprint, and includes 1 and 2 GiB.
Use `--budgets-bytes` or `--budgets-kib` to choose exact capacities. The
original pilot keeps its 8, 16, 32, and 64 KiB defaults. Set `--tcp-trials`
and `--tcp-budget-kib` to measure the local server at a selected sweep budget.
TCP is opt-in for new traces and uses port 7878.

- The bare-call baseline counts every call as a miss. The server policy
  `none` leaves eviction off and can still serve values.
- Terminal calls replay in tool start order. Keys with different recorded
  results and their descendants stay out of the cache. The saved results
  include hits by verifier outcome and readiness counts from the original
  timestamps. Readiness only indicates that a prior result had arrived.
- The reported tool time saved sums recorded durations of replay hits.
  Cost-aware still receives the live client's whole-millisecond runtimes.
- Embedded snapshot probes supply measured archive sizes on misses. The
  combined budget includes retained archives and graph data. The report gives
  snapshot bytes at the combined peak and a separate snapshot peak. Replay
  does not create or restore sandboxes.
- TTL/watermark checks after each insert in the simulator and every five
  seconds on the live server. Trace value inserts carry no per-entry TTL.
- TCP latency covers lookup, any snapshot lease release, and insert on a
  miss. The graph overlays final cost-aware values when a TCP run is saved.
  For larger traces it shows call counts for the busiest tasks.

## Historical fixed-placement CPU experiment

Use `podman_replay.py` to measure the same fixed attempts with caching off,
results only, and results plus snapshots. Provide a JSON object keyed by task
ID. Each task needs a local Podman image, a working directory, and a verifier
command under the keys `image`, `workdir`, and `verifier`. Only stage tasks
whose recorded commands and verifier are understood. The replay runs the
commands inside Podman with networking disabled.

Select snapshot donor event IDs that have downstream work. Before collecting
the three modes, the script independently runs each chosen continuation in
an original container and a restored copy and checks the results. Each mode
starts cold. A cached result or snapshot becomes available after its
producer completes. Long idle gaps between waves are shortened equally in
all modes. Verifiers always execute.

```bash
python3 analysis/pilot/podman_replay.py \
  --trace-dir /path/to/tb1-v3-dataset500 --tasks /path/to/tasks.json \
  --snapshot-event 28 79 --output-dir /path/to/stateful-results
python3 analysis/pilot/stateful_report.py --output-dir /path/to/stateful-results
```

The second script uses measured tool, startup, snapshot creation, and
restore times to run a timed sweep through the same Rust policies. The
modeled totals exclude cache RPC time, which the Podman comparison records
separately. Modeling charges a snapshot creation even if the cache declines
it, since the archive already exists when admission is decided. Verifier
outcomes are measured in Podman. The model uses the measured verifier
runtime. Use `--redraw` to recreate the chart from saved data.

The first run used `hello-world` and `fix-permissions`. It rebuilt images
from source at the benchmark commit in the trace manifest and checked the
downloaded Dockerfiles, task files, and tests against the recorded hashes.
It used the public base images pinned by digest and ran the checked-in
verifier functions directly. The result JSON gives the actual image IDs and
base digests. The original trace runner's image and Python test overlay were
unavailable on this account.
