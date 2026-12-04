# Terminal trace figures

Build the release server and run the replay and plotting workflow from the
repository root. Plotting uses Python with Matplotlib and NumPy. The TCP
latency runs use a local server on port 7878.

```bash
cargo build --release --locked
python3 analysis/pilot/collect.py --trace-dir ../pilot --plot
```

The workflow writes figures as PNG and PDF to `../pilot-policy-figures` by
default. It also saves `comparison.csv` and `replay-data.json`. To separate the
steps, omit `--plot` during collection and draw from the saved measurements.

```bash
python3 analysis/pilot/plot.py --output-dir ../pilot-policy-figures
```

Choose other exact cache budgets with `--budgets-kib`. The default sweep uses
8, 16, 32, and 64 KiB. Set `--tcp-budget-kib` to select the budget for latency
and final graph measurements. Use `--tcp-trials 0` to collect only in-process
metrics and the recorded graph. Use `--output-dir` to keep runs separate.

- The bare-call baseline uses all recorded tool durations from the cache-off
  trace. Every call reaches its tool, cache memory is zero, and the cache TCP
  step is bypassed. The server's `none` policy disables eviction and can still
  serve cached values.
- Hits, misses, and peak accounted bytes come from serial value replay. The
  tool time estimate subtracts the recorded durations of hits, in whole
  milliseconds, from the bare-call total. The figures also show how many
  repeats overlapped an earlier execution in the original trace.
- TTL/watermark runs its check after each insert in the simulator and every
  five seconds on the live server. The sweep exercises watermark eviction
  with the trace's value inserts. Those inserts carry no per-entry TTL. The
  live cache can temporarily exceed the watermark between checks. In the
  memory chart, the TTL diamond shows median final live usage.
- TCP latency measures a local lookup plus an insert on a miss. The bars show
  the median of each per-run percentile, with three fresh-cache runs per
  policy by default. Whiskers show the range across runs. The CSV also records
  total request handling time, live hit counts, and final live cache bytes.
- The graph combines the recorded tool prefixes with a final cost-aware cache
  dump. The sandbox panel shows starting images, rollouts, and recorded probes.
  The value replay leaves snapshot creation to separate tests.
