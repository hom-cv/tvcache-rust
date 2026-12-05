# tvcache

Capacity is now enforced on insertion for TTL/watermark, LRU, LFU and cost-aware. Every policy can recreate missing graph parents, and TTL/watermark prunes toward the configured low watermark. The TCP listener enables `TCP_NODELAY`. Use the [timed terminal workflow](analysis/pilot/README.md) for comparisons with sandbox execution.

An in-memory cache server for **agentic RL rollouts**. It stores the result of
each tool call, keyed by the sequence of state-mutating calls that produced it,
so that identical rollout prefixes execute once instead of once per rollout. It
also tracks **sandbox snapshots** so a rollout can resume from the deepest
cached state (forking it) rather than replaying from scratch.

This is the reference implementation of **TVCACHE**, from
[*TVCACHE: A Stateful Tool-Value Cache for Post-Training LLM Agents*](https://arxiv.org/abs/2602.10986)
(Abhishek Vijaya Kumar, Bhaskar Kataria, Byungsoo Oh, Emaad Manzoor, Rachee
Singh), **ICML 2026** — [arXiv:2602.10986](https://arxiv.org/abs/2602.10986).

> In RL post-training of LLM agents, calls to external tools take several
> seconds or even minutes, leaving allocated GPUs idle and inflating
> post-training time and cost. While many tool invocations repeat across
> parallel rollouts and could in principle be cached, naively caching their
> outputs for reuse is incorrect since tool outputs depend on the environment
> state induced by prior agent interactions. We present TVCACHE, a stateful
> tool-value cache for LLM agent post-training. TVCACHE maintains a tree of
> observed tool-call sequences and performs longest-prefix matching for cache
> lookups: a hit occurs only when the agent's full tool history matches a
> previously executed sequence, guaranteeing identical environment state. On
> three diverse workloads — terminal-based tasks, SQL generation, and video
> understanding — TVCACHE achieves cache hit rates of up to 70% and reduces
> median tool call execution time by up to 6.9X, with no degradation in
> post-training reward accumulation.


## Mental model

State for one task is a **Tool Call Graph (TCG)** — a prefix tree (trie):

- **Path** = the canonical serialization of the *stateful chain* (the tool calls
  so far whose `will_mutate_state()` is true). Stateless calls are looked up
  against this prefix but never extend it.
- **Node** (`src/tcg/node.rs`) = one call on that chain. It holds the cached
  `value`, an optional `sandbox_id` (a cold snapshot handle for resuming),
  `runtime`, `ttl`, hit counters (`number_of_cache_hits`, `number_of_lpm_hits`),
  and its byte size.
- **`find` is longest-prefix-match** (`src/tcg/tool_call_graph.rs`): it returns
  the exact-path `value` if present; otherwise the **deepest ancestor that owns a
  sandbox snapshot**, so the client forks from there and executes only the
  missing suffix.

Around the graph the server tracks:

- **Sandbox references** — `find` increments a snapshot's refcount (the rollout
  now holds it); the client `unref`s when done. Zero-ref victims are drainable.
- **Eviction** — the selected policy frees cache space. The background loop
  checks TTL for enabled policies. Marked sandboxes flow to the deletion loop via drain.
- **Fork-cost EMA** — a per-task moving average of client-reported fork times,
  shared across workers so each can size its snapshot threshold.

## Architecture

- Tokio TCP server on `0.0.0.0:7878` (`src/main.rs`); one spawned task per
  connection, requests handled sequentially on each connection
  (`src/request_handler.rs`).
- Shared state is `Arc<Mutex<TVCache>>`, where `TVCache` is
  `HashMap<task_id, Arc<Mutex<ToolCallGraph>>>` (`src/tvcache.rs`).
- **Lock ordering** (`src/types.rs`): take the cache-map lock before any TCG lock.
  Most requests release it before using a TCG. LRU and LFU serialize admission
  and access tracking across tasks to enforce a single byte budget. Cross-TCG
  operations lock one TCG at a time.

## Build & run

```bash
cargo run                       # listens on 0.0.0.0:7878
cargo run -- --eviction-policy=ttl_and_watermark \
             --high-watermark-mb=1024 --low-watermark-mb=768
RUST_LOG=debug cargo run        # tracing via EnvFilter
cargo test
```

Choose a policy for the live server with `--eviction-policy`.

| Policy | Behavior |
| --- | --- |
| `ttl_and_watermark` (default) | Every five seconds, prune expired subtrees and evict up to the high watermark, starting with subtrees with the fewest exact-path hits. |
| `lru` | On insert, evict subtrees rooted at the least recently used entries until the new entry fits. |
| `lfu` | On insert, evict subtrees rooted at the entries with the fewest hits. Break ties using LRU. |
| `cost_aware` | Rank subtrees by estimated tool time saved per byte. When space is tight, admit a result only if its benefit exceeds the combined benefit of the subtrees it would displace. |
| `none` | Disable eviction. |

LRU and LFU count exact value hits and snapshot prefix hits. Insertion also
updates recency. Both keep the insertion path and its ancestors, and reject the
insert if that path alone exceeds the budget. They use the server's existing
byte accounting for keys, values, metadata, and sandbox IDs. The sandbox files
themselves are outside this accounting. A leased sandbox stays available to its
holder until the client releases it. The high watermark defaults to 1 GiB. The
low watermark flag is accepted for compatibility and currently has no effect.

`cost_aware` estimates each result's benefit as recent requests times its last
uncached runtime. It counts hits and misses over the last 4,096 lookups across
tasks. Set `--recent-request-window=N` to change the window. Runtime has a 1 ms
floor for ranking. The policy sums each subtree's benefit and accounted bytes,
then plans the eviction before changing the cache. An accepted insert can
create path nodes without values when a stateful result's parents are missing.
Those nodes count toward the budget. Snapshot handles count as bytes and keep
the existing lease and cleanup rules. The policy score covers exact tool values.

To use LRU during post-training, start the server as usual with the policy flag
and point your existing TVClient connection at it.

```bash
cargo run --release -- --eviction-policy=lru --high-watermark-mb=64
```

### Live trace replay

From the repository root, build the current branch and run the live replay
harness. It starts a fresh server for each policy and budget. The harness
rounds budgets up to whole MiB, with a 1 MiB minimum.

```bash
cargo build --release
python3 tests/live_replay.py --calls-jsonl /path/to/spider-replay/calls.jsonl \
    --policies lru lfu cost_aware --budgets-bytes 1048576 4194304 \
    --settle-seconds 0 --out runs/live-sweep.csv
```

Use `--trace-dir` for raw Spider events or `--terminal-bench-dir` for
Terminal-Bench events. The report includes tool time avoided based on recorded
call durations and measured round-trip latency. The harness uses the server's
default request window for `cost_aware`.
For `ttl_and_watermark`, enable pacing with `--pace-every` and
`--pace-seconds` so the five-second timer can run during replay. Keep port
7878 free for the servers the harness starts.

### In-process CPU replay

The same executable can replay ordered JSONL calls without opening a network
socket and accepts exact byte budgets for small fixtures. Each line contains a
`task_id`, a `path` of cache keys, the exact `value`
that would be inserted on a miss, and uncached `runtime_ms`. Use `null` for a
call whose result is ineligible for admission. Use a one-element path for
read-only results with no stateful prefix.

Add `snapshot_bytes` when a call has a measured snapshot. Replay offers the
snapshot on a miss and counts its bytes in the budget while it is cached.
The simulator reports peak combined cache bytes and peak measured snapshot
bytes. A value can still be admitted if its measured snapshot is declined.

```jsonl
{"task_id":"example","path":["a"],"value":"A","runtime_ms":10}
{"task_id":"example","path":["a"],"value":"A","runtime_ms":10}
{"task_id":"example","path":["a"],"value":"A","runtime_ms":10}
{"task_id":"example","path":["b"],"value":"B","runtime_ms":5}
{"task_id":"example","path":["c"],"value":"C","runtime_ms":15}
{"task_id":"example","path":["a"],"value":"A","runtime_ms":10}
```

Save those lines as `calls.jsonl` and select a policy and budget.

```bash
cargo run --release -- --simulate=calls.jsonl --eviction-policy=lru --high-watermark-bytes=70
cargo run --release -- --simulate=calls.jsonl --eviction-policy=lfu --high-watermark-bytes=70
cargo run --release -- --simulate=calls.jsonl --eviction-policy=cost_aware --high-watermark-bytes=70
```

The report gives hit rate, tool execution time avoided, rejected inserts, and
peak accounted bytes after enforcing the policy. Replay uses the live request
handler. It models exact result lookups and excludes sandbox restore time and
network overhead. TTL/watermark enforces capacity on insertion; the live server also runs periodic expiry and watermark maintenance.

Accounted bytes cover resident graph data and measured snapshot storage.
Eviction releases the budget charge when the cache stops serving the snapshot.
In a live run, the sandbox manager deletes the stored snapshot after active
leases end. Track actual process memory and storage separately.

Policy rankings live in separate files under `src/eviction/`. Add a policy name
and its ranking there to make it available to both entry points.

For terminal traces, the [plotting workflow](analysis/pilot/README.md) saves
replay measurements and draws policy comparisons, call graphs, and sandbox
activity from them.

## Wire protocol

Binary, length-prefixed framing (`src/protocol_primitives.rs`). Each request
starts with a `u8` tag; the response starts with its own `u8` tag. `tvclient`
is the reference encoder/decoder.

| Tag | Request | Purpose |
| --- | --- | --- |
| 1 | `Insert` | Store a value and/or sandbox snapshot at a path. |
| 2 | `Find` | LPM lookup; leases the returned sandbox (refcount++). |
| 3 | `DumpAll` | JSON dump of every TCG (debug). |
| 4 | `UnrefSandbox` | Release a leased sandbox (refcount--). |
| 5 | `MarkSandboxesEvicted` | Mark victims for deletion. |
| 6 | `ListSandboxCandidates` | Least-useful sandboxes (ascending lpm score) for eviction. |
| 7 | `DrainReclaimableSandboxes` | Hand zero-ref victims to the deletion loop. |
| 8 | `ListHotSandboxes` | Most-useful sandboxes (descending lpm score) for pre-forking. |
| 9 | `ReportForkCost` | Fold a fork-time sample into the task EMA. |
| 10 | `GetForkCost` | Read the task's fork-cost EMA. |
| 11 | `SnapshotControl` | JSON online snapshot decisions, cost reports and budget reservations. |

In `Insert`, the sandbox flag is `0` for no sandbox, `1` for a handle with
an unknown size, and `2` for a handle followed by its big-endian `u64` size
in bytes. Tags `0` and `1` retain their existing wire layout.

## Roadmap

1. Concurrent writes to a TCG
2. Intelligent lookup to identify equivalent states
3. Representing parallel tool-calls during transitions.
