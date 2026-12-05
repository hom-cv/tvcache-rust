use std::{
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap, HashMap},
    io::{self, Read},
};

use serde::{Deserialize, Serialize};

use crate::{
    eviction::{subtree, EvictionPolicyConfig},
    request_handler::RequestHandler,
    types::{CacheSharedObject, Request, Response, SandboxSnapshot},
};

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Mode {
    Off,
    Values,
    Snapshots,
}

#[derive(Deserialize)]
struct Input {
    mode: Mode,
    calls: Vec<Call>,
    #[serde(default)]
    record_events: bool,
    #[serde(default)]
    snapshot_policy: Option<AdaptiveSnapshotPolicy>,
}

#[derive(Deserialize)]
struct AdaptiveSnapshotPolicy {
    #[serde(default = "legacy_strategy")]
    strategy: String,
    #[serde(default = "restore_seed")]
    initial_restore_cost_us: u64,
    #[serde(default = "startup_seed")]
    initial_startup_cost_us: u64,
    cost_multiplier: f64,
    initial_fork_cost_us: u64,
    #[serde(default)]
    fixed_threshold_us: Option<u64>,
}

fn legacy_strategy() -> String { "adaptive".into() }
fn restore_seed() -> u64 { 5_000_000 }
fn startup_seed() -> u64 { 1_000_000 }

async fn control(handler: &RequestHandler, data: serde_json::Value) -> serde_json::Value {
    let Response::Json { json } = handler.execute_request(Request::SnapshotControl { json: data.to_string() }).await
        else { panic!("valid snapshot control must return JSON") };
    serde_json::from_str(&json).unwrap()
}

#[derive(Deserialize)]
struct Call {
    trajectory: String,
    task_id: String,
    path: Vec<String>,
    arrival_us: u64,
    completion_us: u64,
    tool_us: u64,
    startup_us: u64,
    value: Option<String>,
    verifier: bool,
    snapshot: Option<Snapshot>,
    group: Option<String>,
    #[serde(default = "stateful_by_default")]
    state_mutating: bool,
}

fn stateful_by_default() -> bool { true }

impl Call {
    fn mutates_state(&self) -> bool { self.state_mutating && !self.verifier }
}

#[derive(Clone, Deserialize)]
struct Snapshot {
    snapshot_bytes: u64,
    snapshot_create_us: u64,
    snapshot_restore_us: u64,
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
enum Event {
    Publish(usize, usize),
    Executed(usize, usize),
    Release(usize),
    Complete(usize),
    Prime(usize),
    Start(usize),
}

#[derive(Default)]
struct Rollout {
    live_depth: usize,
    booted: bool,
    unsnapshotted_runtime_us: u64,
    fork_cost_ms: Option<u32>,
}

#[derive(Default, Serialize)]
struct Work {
    tool_us: u64,
    prefix_replay_us: u64,
    snapshot_create_us: u64,
    snapshot_restore_us: u64,
    startup_us: u64,
}

#[derive(Default, Serialize)]
struct Group {
    hits: usize,
    misses: usize,
    observed_tool_time_saved_us: u64,
}

#[derive(Serialize)]
pub(crate) struct Summary {
    mode: Mode,
    policy: String,
    budget_bytes: u64,
    requests: usize,
    value_hits: usize,
    misses: usize,
    rejected_inserts: usize,
    observed_tool_time_saved_us: u64,
    groups: BTreeMap<String, Group>,
    snapshot_restores: usize,
    snapshot_offers: usize,
    snapshots_admitted: usize,
    snapshots_reclaimed: usize,
    rejected_snapshot_copies: usize,
    total_snapshot_bytes_created: u64,
    peak_snapshot_storage_bytes: u64,
    final_snapshot_storage_bytes: u64,
    prefix_commands_replayed: usize,
    commands_skipped_by_snapshot: usize,
    peak_cache_bytes: u64,
    snapshot_bytes_at_peak_cache: u64,
    peak_snapshot_bytes: u64,
    modeled_elapsed_us: u64,
    modeled_work_us: u64,
    work: Work,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    events: Vec<serde_json::Value>,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

async fn release(handler: &RequestHandler, task_id: &str, sandbox_id: String) {
    handler
        .execute_request(Request::UnrefSandbox {
            task_id: task_id.to_owned(),
            sandbox_id,
        })
        .await;
}

async fn observe_fork(handler: &RequestHandler, task_id: &str, duration_us: u64) -> u32 {
    let sample = u32::try_from(duration_us / 1000).unwrap_or(u32::MAX).max(1);
    let Response::ForkCost { fork_cost_ms } = handler.execute_request(Request::ReportForkCost {
        task_id: task_id.to_owned(), fork_cost_ms: sample,
    }).await else { unreachable!("report fork cost returns the shared EMA") };
    fork_cost_ms
}

pub(crate) async fn replay(
    reader: impl Read,
    handler: &RequestHandler,
    cache: &CacheSharedObject,
    config: &EvictionPolicyConfig,
) -> io::Result<Summary> {
    let Input { mode, calls, record_events, snapshot_policy } = serde_json::from_reader(reader)?;
    if calls.is_empty() {
        return Err(invalid("stateful replay input has no calls"));
    }
    if mode == Mode::Snapshots && snapshot_policy.is_none() && !calls.iter().any(|call| call.snapshot.is_some()) {
        return Err(invalid("snapshot replay requires measured snapshot costs and sizes"));
    }
    if snapshot_policy.is_some() && calls.iter().any(|call|
        call.mutates_state() && call.value.is_some() && call.snapshot.is_none()) {
        return Err(invalid("adaptive snapshot replay needs a cost profile for every eligible stateful call"));
    }
    if let Some(policy) = &snapshot_policy {
        if mode != Mode::Snapshots || !policy.cost_multiplier.is_finite()
            || policy.cost_multiplier <= 0.0 || policy.initial_fork_cost_us == 0
            || policy.fixed_threshold_us == Some(0) {
            return Err(invalid("invalid adaptive snapshot policy"));
        }
    }
    let reuse = snapshot_policy.as_ref().is_some_and(|p|p.strategy == "reuse");
    if snapshot_policy.as_ref().is_some_and(|p| !["adaptive", "reuse"].contains(&p.strategy.as_str())
        || (p.strategy == "reuse" && p.fixed_threshold_us.is_some())) {
        return Err(invalid("unknown snapshot strategy or incompatible fixed threshold"));
    }
    let mut previous = HashMap::new();
    let mut rollout = HashMap::<&str, Rollout>::new();
    let mut next = vec![None; calls.len()];
    let mut history: Vec<Vec<usize>> = vec![Vec::new(); calls.len()];
    let mut suffix: Vec<Vec<usize>> = vec![Vec::new(); calls.len()];
    let mut events = BinaryHeap::new();
    for (index, call) in calls.iter().enumerate() {
        if call.trajectory.is_empty()
            || call.task_id.is_empty()
            || call.path.is_empty()
            || call.completion_us < call.arrival_us
            || call.verifier && call.snapshot.is_some()
            || !call.mutates_state() && call.snapshot.is_some()
            || call.snapshot.is_some() && call.value.is_none()
        {
            return Err(invalid("invalid stateful replay call"));
        }
        if let Some(earlier) = previous.insert(call.trajectory.as_str(), index) {
            let earlier_call: &Call = &calls[earlier];
            if earlier_call.verifier
                || call.task_id != earlier_call.task_id
                || call.arrival_us < earlier_call.completion_us
            {
                return Err(invalid("replay calls must follow their rollout in order"));
            }
            next[earlier] = Some(index);
            history[index] = history[earlier].clone();
            if earlier_call.mutates_state() {
                history[index].push(earlier);
            }
        } else {
            if call.path.len() != 1 {
                return Err(invalid("a rollout must start at depth one"));
            }
            events.push(Reverse((call.arrival_us, Event::Start(index))));
            rollout.insert(call.trajectory.as_str(), Rollout::default());
        }
        let parent_path = history[index].last().map_or(&[][..], |&parent| calls[parent].path.as_slice());
        if call.path.len() != parent_path.len() + 1 || !call.path.starts_with(parent_path) {
            return Err(invalid("call path must extend the recorded stateful prefix"));
        }
    }
    let mut leases = vec![None; calls.len()];
    let mut restore_costs = HashMap::new();
    let mut pending_snapshots: Vec<Option<Snapshot>> = vec![None; calls.len()];
    let mut pending_tokens = vec![None; calls.len()];
    let mut startup_samples = vec![None; calls.len()];
    let mut snapshot_storage = HashMap::<String, u64>::new();
    let mut summary = Summary {
        mode, policy: config.policy_name.to_string(), budget_bytes: config.high_watermark_bytes,
        requests: calls.len(), value_hits: 0, misses: 0, rejected_inserts: 0,
        observed_tool_time_saved_us: 0, groups: BTreeMap::new(),
        snapshot_restores: 0, snapshot_offers: 0,
        snapshots_admitted: 0, prefix_commands_replayed: 0, commands_skipped_by_snapshot: 0,
        snapshots_reclaimed: 0, rejected_snapshot_copies: 0,
        total_snapshot_bytes_created: 0, peak_snapshot_storage_bytes: 0, final_snapshot_storage_bytes: 0,
        peak_cache_bytes: 0, snapshot_bytes_at_peak_cache: 0, peak_snapshot_bytes: 0,
        modeled_elapsed_us: 0, modeled_work_us: 0,
        work: Work::default(), events: Vec::new(),
    };

    while let Some(Reverse((now, event))) = events.pop() {
        cache.lock().await.snapshots.set_simulation_time(now);
        summary.modeled_elapsed_us = now;
        match event {
            Event::Release(index) => {
                if reuse {
                    control(handler, serde_json::json!({"op":"report", "task": calls[index].task_id,
                        "kind":"restore", "duration_us": restore_costs[leases[index].as_ref().unwrap()]})).await;
                } else if snapshot_policy.is_some() {
                    let cost = observe_fork(handler, &calls[index].task_id, restore_costs[leases[index].as_ref().unwrap()]).await;
                    rollout.get_mut(calls[index].trajectory.as_str()).unwrap().fork_cost_ms = Some(cost);
                }
                if let Some(id) = leases[index].take() {
                    release(handler, &calls[index].task_id, id).await;
                }
            }
            Event::Executed(index, step) => {
                let source = suffix[index][step];
                let call = &calls[source];
                let state = rollout.get_mut(calls[index].trajectory.as_str()).unwrap();
                state.unsnapshotted_runtime_us = state.unsnapshotted_runtime_us.saturating_add(call.tool_us);
                if call.mutates_state() {
                    state.live_depth = call.path.len();
                }
                if source == index {
                    summary.work.tool_us += call.tool_us;
                } else {
                    summary.prefix_commands_replayed += 1;
                    summary.work.prefix_replay_us += call.tool_us;
                }
                if reuse && call.mutates_state() {
                    control(handler, serde_json::json!({"op":"report", "task":call.task_id,
                        "path":call.path,"kind":"execute","duration_us":call.tool_us})).await;
                }
                // The reuse strategy publishes the result before checkpoint creation,
                // exactly like the live executor. No future calls are consulted.
                if reuse && call.value.is_some() {
                    let Response::InsertResult { value_inserted, .. } = handler.execute_request(Request::Insert {
                        task_id:call.task_id.clone(),path:call.path.clone(),value:call.value.clone(),sandbox:None,
                        runtime:u32::try_from(call.tool_us/1000).unwrap_or(u32::MAX),ttl:None,ttl_present:false,
                    }).await else { unreachable!() };
                    summary.rejected_inserts += usize::from(!value_inserted);
                    if record_events { summary.events.push(serde_json::json!({"time_us":now,"kind":"insert",
                        "request":index,"source":source,"path":call.path,"value_inserted":value_inserted,
                        "sandbox_inserted":false,"snapshot_created":false,"snapshot_bytes":0})); }
                }
                let mut creation_us = 0;
                let mut should_snapshot = snapshot_policy.as_ref().is_none_or(|policy| {
                    if let Some(threshold) = policy.fixed_threshold_us {
                        return state.unsnapshotted_runtime_us > threshold;
                    }
                    let estimate_us = state.fork_cost_ms.filter(|&cost| cost > 0)
                        .map_or(policy.initial_fork_cost_us, |cost| u64::from(cost) * 1000);
                    state.unsnapshotted_runtime_us as f64 > policy.cost_multiplier * estimate_us as f64
                });
                if reuse {
                    should_snapshot = false;
                    if let Some(profile) = &call.snapshot {
                        let policy = snapshot_policy.as_ref().unwrap();
                        let decision = control(handler, serde_json::json!({"op":"reserve", "task":call.task_id,
                            "rollout":calls[index].trajectory,"path":call.path,"estimated_bytes":profile.snapshot_bytes,
                            "initial_create_us":policy.initial_fork_cost_us,"initial_restore_us":policy.initial_restore_cost_us,
                            "initial_startup_us":policy.initial_startup_cost_us})).await;
                        pending_tokens[index] = decision["token"].as_u64();
                        should_snapshot = pending_tokens[index].is_some();
                        if record_events { summary.events.push(serde_json::json!({"time_us":now,"kind":"snapshot_decision",
                            "request":index,"source":source,"decision":decision})); }
                    }
                }
                if mode == Mode::Snapshots && should_snapshot {
                    if let Some(snapshot) = &call.snapshot {
                        pending_snapshots[index] = Some(snapshot.clone());
                        creation_us = snapshot.snapshot_create_us;
                        summary.snapshot_offers += 1;
                        summary.work.snapshot_create_us += creation_us;
                    }
                }
                if record_events {
                    summary.events.push(serde_json::json!({
                        "time_us": now, "kind": "execute", "request": index, "source": source,
                        "prefix_replay": source != index, "path": call.path,
                    }));
                }
                events.push(Reverse((now.saturating_add(creation_us), Event::Publish(index, step))));
            }
            Event::Publish(index, step) => {
                let source = suffix[index][step];
                let call = &calls[source];
                let created = pending_snapshots[index].take();
                if let Some(profile) = &created {
                    if reuse {
                        control(handler,serde_json::json!({"op":"report","task":call.task_id,"kind":"create",
                            "duration_us":profile.snapshot_create_us})).await;
                    } else if snapshot_policy.is_some() {
                        let cost = observe_fork(handler, &call.task_id, profile.snapshot_create_us).await;
                        rollout.get_mut(calls[index].trajectory.as_str()).unwrap().fork_cost_ms = Some(cost);
                    }
                }
                // An unsuccessful or excluded call still changes the live sandbox.
                // Its result never enters the cache, including during prefix replay.
                if mode != Mode::Off && call.value.is_some() {
                    let sandbox = if mode == Mode::Snapshots {
                        created.as_ref().map(|snapshot| {
                            let id = format!("tvcache-snapshot-{index:016x}{step:016x}");
                            restore_costs.insert(id.clone(), snapshot.snapshot_restore_us);
                            snapshot_storage.insert(id.clone(), snapshot.snapshot_bytes);
                            summary.total_snapshot_bytes_created += snapshot.snapshot_bytes;
                            summary.peak_snapshot_storage_bytes = summary.peak_snapshot_storage_bytes
                                .max(snapshot_storage.values().sum());
                            SandboxSnapshot { id, size_bytes: Some(snapshot.snapshot_bytes) }
                        })
                    } else {
                        None
                    };
                    let (value_inserted, sandbox_inserted) = if reuse {
                        if let Some(snapshot) = sandbox {
                            let token = pending_tokens[index].take().unwrap();
                            let reply = control(handler,serde_json::json!({"op":"commit","token":token,
                                "sandbox_id":snapshot.id,"snapshot_bytes":snapshot.size_bytes.unwrap()})).await;
                            (true,reply["sandbox_inserted"] == true)
                        } else { (true,false) }
                    } else {
                    let Response::InsertResult { value_inserted, sandbox_inserted } = handler
                        .execute_request(Request::Insert {
                            task_id: call.task_id.clone(), path: call.path.clone(),
                            value: call.value.clone(), sandbox,
                            runtime: u32::try_from(call.tool_us / 1000).unwrap_or(u32::MAX),
                            ttl: None, ttl_present: false,
                        })
                        .await
                    else {
                        unreachable!("insert returns an insert result")
                    };
                    (value_inserted,sandbox_inserted)
                    };
                    summary.snapshots_admitted += usize::from(sandbox_inserted);
                    if sandbox_inserted {
                        rollout.get_mut(calls[index].trajectory.as_str()).unwrap().unsnapshotted_runtime_us = 0;
                    } else if created.is_some() {
                        summary.rejected_snapshot_copies += 1;
                        snapshot_storage.remove(&format!("tvcache-snapshot-{index:016x}{step:016x}"));
                    }
                    summary.rejected_inserts += usize::from(!value_inserted);
                    let entries = cache.lock().await.entries_snapshot();
                    let (total, snapshots) = subtree::total_usage(&entries).await;
                    if total > summary.peak_cache_bytes {
                        summary.peak_cache_bytes = total;
                        summary.snapshot_bytes_at_peak_cache = snapshots;
                    }
                    summary.peak_snapshot_bytes = summary.peak_snapshot_bytes.max(snapshots);
                    if record_events && (!reuse || created.is_some()) {
                        summary.events.push(serde_json::json!({
                            "time_us": now, "kind": "insert", "request": index, "source": source,
                            "path": call.path, "value_inserted": value_inserted,
                            "sandbox_inserted": sandbox_inserted,
                            "snapshot_created": created.is_some(),
                            "snapshot_bytes": created.as_ref().map_or(0, |s| s.snapshot_bytes),
                        }));
                    }
                }
                let following = step + 1;
                if following < suffix[index].len() {
                    let source = suffix[index][following];
                    events.push(Reverse((now.saturating_add(calls[source].tool_us), Event::Executed(index, following))));
                } else {
                    events.push(Reverse((now, Event::Complete(index))));
                }
            }
            Event::Complete(index) => {
                if let Some(next) = next[index] {
                    events.push(Reverse((now.max(calls[next].arrival_us), Event::Start(next))));
                }
            }
            Event::Prime(index) => {
                if reuse {
                    if let Some(duration) = startup_samples[index].take() {
                        control(handler,serde_json::json!({"op":"report","task":calls[index].task_id,
                            "kind":"startup","duration_us":duration})).await;
                    }
                }
                let state = rollout.get_mut(calls[index].trajectory.as_str()).unwrap();
                if !reuse && snapshot_policy.as_ref().is_some_and(|policy| policy.fixed_threshold_us.is_none())
                    && state.fork_cost_ms.is_none() {
                    let Response::ForkCost { fork_cost_ms } = handler.execute_request(Request::GetForkCost {
                        task_id: calls[index].task_id.clone(),
                    }).await else { unreachable!("get fork cost returns the shared EMA") };
                    state.fork_cost_ms = Some(fork_cost_ms);
                }
                let source = suffix[index][0];
                events.push(Reverse((now.saturating_add(calls[source].tool_us), Event::Executed(index, 0))));
            }
            Event::Start(index) => {
                let call = &calls[index];
                let state = rollout.get_mut(call.trajectory.as_str()).unwrap();
                let mut delay = 0;
                let mut hit = false;
                if reuse {
                    control(handler,serde_json::json!({"op":"observe","task":call.task_id,
                        "rollout":call.trajectory,"path":call.path})).await;
                }
                if mode != Mode::Off {
                    let Response::FindResult { value, mut sandbox_path, mut sandbox_id } = handler
                        .execute_request(Request::Find {
                            task_id: call.task_id.clone(), path: call.path.clone(),
                        })
                        .await
                    else {
                        unreachable!("find returns a find result")
                    };
                    hit = value.is_some() && call.value.is_some();
                    if hit && value != call.value {
                        return Err(invalid("cached value differs from the measured result"));
                    }
                    // The exact snapshot is already after this command. Resume before it.
                    if !hit && sandbox_path.as_ref() == Some(&call.path) && call.path.len() > 1 {
                        release(handler, &call.task_id, sandbox_id.take().unwrap()).await;
                        let Response::FindResult { sandbox_path: parent_path, sandbox_id: parent_id, .. } = handler
                            .execute_request(Request::Find {
                                task_id: call.task_id.clone(),
                                path: call.path[..call.path.len() - 1].to_vec(),
                            }).await
                        else { unreachable!("find returns a find result") };
                        sandbox_path = parent_path;
                        sandbox_id = parent_id;
                    }
                    if let Some(id) = sandbox_id {
                        let depth = sandbox_path.as_ref().map_or(0, Vec::len);
                        let restore_worthwhile = if reuse && !hit {
                            let policy = snapshot_policy.as_ref().unwrap();
                            let decision=control(handler,serde_json::json!({"op":"restore","task":call.task_id,
                                "path":call.path[..call.path.len()-1],"live_depth":state.live_depth,
                                "live_usable":state.booted,"snapshot_depth":depth,
                                "initial_restore_us":policy.initial_restore_cost_us,"initial_startup_us":policy.initial_startup_cost_us})).await;
                            if record_events { summary.events.push(serde_json::json!({"time_us":now,"kind":"restore_decision",
                                "request":index,"decision":decision})); }
                            decision["restore"] == true
                        } else { true };
                        if !hit && mode == Mode::Snapshots && state.live_depth < depth && depth < call.path.len() && restore_worthwhile {
                            delay = *restore_costs.get(&id)
                                .ok_or_else(|| invalid("missing snapshot restore measurement"))?;
                            summary.work.snapshot_restore_us += delay;
                            summary.snapshot_restores += 1;
                            summary.commands_skipped_by_snapshot += depth - state.live_depth;
                            state.live_depth = depth;
                            state.booted = true;
                            state.unsnapshotted_runtime_us = 0;
                            leases[index] = Some(id);
                            events.push(Reverse((now.saturating_add(delay), Event::Release(index))));
                        } else {
                            release(handler, &call.task_id, id).await;
                        }
                    }
                }
                let group = summary.groups.entry(call.group.clone().unwrap_or_else(|| "all".into())).or_default();
                if record_events {
                    summary.events.push(serde_json::json!({
                        "time_us": now, "kind": "lookup", "request": index,
                        "path": call.path, "hit": hit, "live_depth": state.live_depth,
                    }));
                }
                if hit {
                    summary.value_hits += 1;
                    summary.observed_tool_time_saved_us += call.tool_us;
                    group.hits += 1;
                    group.observed_tool_time_saved_us += call.tool_us;
                    events.push(Reverse((now, Event::Complete(index))));
                    continue;
                }
                summary.misses += 1;
                group.misses += 1;
                if !state.booted {
                    delay += call.startup_us;
                    summary.work.startup_us += call.startup_us;
                    if reuse { startup_samples[index] = Some(call.startup_us); }
                    state.booted = true;
                    state.unsnapshotted_runtime_us = 0;
                }
                suffix[index] = history[index][state.live_depth..].to_vec();
                suffix[index].push(index);
                events.push(Reverse((now.saturating_add(delay), Event::Prime(index))));
            }
        }
        // This follows the server's lease-aware retirement queue: eviction can
        // remove budgeted bytes before a leased archive is safe to reclaim.
        let Response::ReclaimableSandboxes { sandboxes } = handler
            .execute_request(Request::DrainReclaimableSandboxes).await
        else { unreachable!("drain returns retired snapshot handles") };
        for sandbox in sandboxes {
            if let Some(bytes) = snapshot_storage.remove(&sandbox.sandbox_id) {
                summary.snapshots_reclaimed += 1;
                if record_events {
                    summary.events.push(serde_json::json!({"time_us": now, "kind": "reclaim",
                        "snapshot_id": sandbox.sandbox_id, "snapshot_bytes": bytes}));
                }
            }
        }
    }
    summary.final_snapshot_storage_bytes = snapshot_storage.values().sum();
    let work = &summary.work;
    summary.modeled_work_us = work.tool_us + work.prefix_replay_us
        + work.snapshot_create_us + work.snapshot_restore_us + work.startup_us;
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tokio::sync::Mutex;

    use super::*;
    use crate::{eviction::EvictionPolicyName, tvcache::TVCache};

    async fn adaptive_case(input: &[u8], budget: u64) -> Summary {
        let config = EvictionPolicyConfig { policy_name: EvictionPolicyName::Lru,
            high_watermark_bytes: budget, ..Default::default() };
        let cache = Arc::new(Mutex::new(TVCache::new()));
        let handler = RequestHandler::new(cache.clone(), config.clone());
        replay(input, &handler, &cache, &config).await.unwrap()
    }

    #[tokio::test]
    async fn adaptive_snapshots_publish_after_creation_restore_and_discard_duplicate_copies() {
        let input = br#"{
          "mode":"snapshots", "snapshot_policy":{"cost_multiplier":2,"initial_fork_cost_us":1000},
          "calls":[
            {"trajectory":"a","task_id":"t","path":["p"],"arrival_us":0,"completion_us":10000,
             "tool_us":10000,"startup_us":0,"value":"p","verifier":false,
             "snapshot":{"snapshot_bytes":100,"snapshot_create_us":3000,"snapshot_restore_us":5000}},
            {"trajectory":"b","task_id":"t","path":["p"],"arrival_us":2000,"completion_us":12000,
             "tool_us":10000,"startup_us":0,"value":"p","verifier":false,
             "snapshot":{"snapshot_bytes":100,"snapshot_create_us":3000,"snapshot_restore_us":5000}},
            {"trajectory":"c","task_id":"t","path":["p"],"arrival_us":20000,"completion_us":30000,
             "tool_us":10000,"startup_us":0,"value":"p","verifier":false,
             "snapshot":{"snapshot_bytes":100,"snapshot_create_us":3000,"snapshot_restore_us":5000}},
            {"trajectory":"c","task_id":"t","path":["p","v"],"arrival_us":31000,"completion_us":32000,
             "tool_us":1000,"startup_us":0,"verifier":true}
          ]}"#;
        let result = adaptive_case(input, 1024).await;
        assert_eq!(result.value_hits, 1);
        assert_eq!(result.snapshot_offers, 2);
        assert_eq!(result.snapshot_restores, 1);
        assert_eq!(result.snapshots_reclaimed, 0);
        assert_eq!(result.rejected_snapshot_copies, 1);
        assert_eq!(result.peak_snapshot_storage_bytes, 200);
        assert_eq!(result.final_snapshot_storage_bytes, 100);
        assert_eq!(result.work.snapshot_create_us, 6000);
        assert_eq!(result.work.snapshot_restore_us, 5000);
        assert_eq!(result.modeled_elapsed_us, 37000);
    }

    #[tokio::test]
    async fn failed_work_counts_and_declined_snapshots_do_not_reset_replay_cost() {
        let input = br#"{
          "mode":"snapshots", "snapshot_policy":{"cost_multiplier":2,"initial_fork_cost_us":1000},
          "calls":[
            {"trajectory":"a","task_id":"t","path":["fail"],"arrival_us":0,"completion_us":10000,
             "tool_us":10000,"startup_us":0,"verifier":false},
            {"trajectory":"a","task_id":"t","path":["fail","p"],"arrival_us":11000,"completion_us":11001,
             "tool_us":1,"startup_us":0,"value":"p","verifier":false,
             "snapshot":{"snapshot_bytes":100,"snapshot_create_us":3000,"snapshot_restore_us":5000}},
            {"trajectory":"a","task_id":"t","path":["fail","p","q"],"arrival_us":15000,"completion_us":15001,
             "tool_us":1,"startup_us":0,"value":"q","verifier":false,
             "snapshot":{"snapshot_bytes":100,"snapshot_create_us":3000,"snapshot_restore_us":5000}}
          ]}"#;
        let result = adaptive_case(input, 50).await;
        assert_eq!(result.snapshot_offers, 2);
        assert_eq!(result.rejected_snapshot_copies, 2);
        assert_eq!(result.snapshots_admitted, 0);
        assert_eq!(result.peak_snapshot_bytes, 0);
        assert_eq!(result.final_snapshot_storage_bytes, 0);
    }

    #[tokio::test]
    async fn eviction_waits_for_an_active_restore_before_reclaiming_snapshot_storage() {
        let input = br#"{
          "mode":"snapshots", "record_events":true,
          "snapshot_policy":{"cost_multiplier":2,"initial_fork_cost_us":1000},
          "calls":[
            {"trajectory":"a","task_id":"t","path":["p"],"arrival_us":0,"completion_us":10000,
             "tool_us":10000,"startup_us":0,"value":"p","verifier":false,
             "snapshot":{"snapshot_bytes":100,"snapshot_create_us":3000,"snapshot_restore_us":5000}},
            {"trajectory":"b","task_id":"other","path":["q"],"arrival_us":15000,"completion_us":20000,
             "tool_us":5000,"startup_us":0,"value":"q","verifier":false,
             "snapshot":{"snapshot_bytes":100,"snapshot_create_us":1000,"snapshot_restore_us":5000}},
            {"trajectory":"c","task_id":"t","path":["p"],"arrival_us":18000,"completion_us":19000,
             "tool_us":1000,"startup_us":0,"value":"p","verifier":false,
             "snapshot":{"snapshot_bytes":100,"snapshot_create_us":3000,"snapshot_restore_us":5000}},
            {"trajectory":"c","task_id":"t","path":["p","v"],"arrival_us":20000,"completion_us":21000,
             "tool_us":1000,"startup_us":0,"verifier":true}
          ]}"#;
        let result = adaptive_case(input, 250).await;
        assert_eq!(result.snapshots_reclaimed, 1);
        assert_eq!(result.snapshot_restores, 1);
        assert_eq!(result.peak_snapshot_storage_bytes, 200);
        assert_eq!(result.final_snapshot_storage_bytes, 100);
        assert!(result.peak_cache_bytes <= 250);
        let retired = result.events.iter().find(|event| event["kind"] == "reclaim").unwrap();
        assert_eq!(retired["time_us"], 25000);
    }

    #[tokio::test]
    async fn fixed_threshold_override_matches_the_clients_diagnostic_mode() {
        let mut input = serde_json::json!({
            "mode":"snapshots", "snapshot_policy":{"cost_multiplier":2,"initial_fork_cost_us":1000000},
            "calls":[{"trajectory":"a","task_id":"t","path":["p"],"arrival_us":0,"completion_us":10000,
                "tool_us":10000,"startup_us":0,"value":"p","verifier":false,
                "snapshot":{"snapshot_bytes":100,"snapshot_create_us":3000,"snapshot_restore_us":5000}}]
        });
        assert_eq!(adaptive_case(&serde_json::to_vec(&input).unwrap(), 1024).await.snapshot_offers, 0);
        input["snapshot_policy"]["fixed_threshold_us"] = serde_json::json!(1);
        assert_eq!(adaptive_case(&serde_json::to_vec(&input).unwrap(), 1024).await.snapshot_offers, 1);
    }

    #[tokio::test]
    async fn all_failed_calls_are_valid_work_with_no_snapshot_offers() {
        let input = br#"{
          "mode":"snapshots", "snapshot_policy":{"cost_multiplier":2,"initial_fork_cost_us":1000},
          "calls":[
            {"trajectory":"a","task_id":"t","path":["f"],"arrival_us":0,"completion_us":10,
             "tool_us":10,"startup_us":5,"verifier":false},
            {"trajectory":"a","task_id":"t","path":["f","g"],"arrival_us":20,"completion_us":30,
             "tool_us":10,"startup_us":5,"verifier":false}
          ]}"#;
        let result = adaptive_case(input, 1024).await;
        assert_eq!(result.requests, 2);
        assert_eq!(result.misses, 2);
        assert_eq!(result.snapshot_offers, 0);
        assert_eq!(result.modeled_work_us, 25);
    }

    #[tokio::test]
    async fn read_only_calls_use_the_prefix_and_are_skipped_during_state_reconstruction() {
        let input = br#"{
          "mode":"values",
          "calls":[
            {"trajectory":"a","task_id":"t","path":["w"],"arrival_us":0,"completion_us":10,"tool_us":10,"startup_us":0,"value":"w","verifier":false,"state_mutating":true},
            {"trajectory":"a","task_id":"t","path":["w","r"],"arrival_us":11,"completion_us":12,"tool_us":1,"startup_us":0,"value":"r","verifier":false,"state_mutating":false},
            {"trajectory":"a","task_id":"t","path":["w","x"],"arrival_us":13,"completion_us":14,"tool_us":1,"startup_us":0,"value":"x","verifier":false,"state_mutating":true},
            {"trajectory":"a","task_id":"t","path":["w","x","v"],"arrival_us":15,"completion_us":16,"tool_us":1,"startup_us":0,"verifier":true,"state_mutating":false},
            {"trajectory":"b","task_id":"t","path":["w"],"arrival_us":100,"completion_us":110,"tool_us":10,"startup_us":0,"value":"w","verifier":false,"state_mutating":true},
            {"trajectory":"b","task_id":"t","path":["w","r"],"arrival_us":111,"completion_us":112,"tool_us":1,"startup_us":0,"value":"r","verifier":false,"state_mutating":false},
            {"trajectory":"b","task_id":"t","path":["w","x"],"arrival_us":113,"completion_us":114,"tool_us":1,"startup_us":0,"value":"x","verifier":false,"state_mutating":true},
            {"trajectory":"b","task_id":"t","path":["w","x","v"],"arrival_us":115,"completion_us":116,"tool_us":1,"startup_us":0,"verifier":true,"state_mutating":false}
          ]
        }"#;
        let config = EvictionPolicyConfig { policy_name: EvictionPolicyName::Lru, ..Default::default() };
        let cache = Arc::new(Mutex::new(TVCache::new()));
        let handler = RequestHandler::new(cache.clone(), config.clone());
        let summary = replay(&input[..], &handler, &cache, &config).await.unwrap();
        assert_eq!(summary.value_hits, 3);
        assert_eq!(summary.prefix_commands_replayed, 2);
        assert_eq!(summary.work.prefix_replay_us, 11);
        assert_eq!(summary.modeled_work_us, 25);
    }

    #[tokio::test]
    async fn in_flight_results_are_unavailable_and_ready_snapshots_skip_prefix_work() {
        let input = br#"{
            "mode":"snapshots",
            "calls":[
                {"trajectory":"a","task_id":"task","path":["p"],"arrival_us":0,
                 "completion_us":10,"tool_us":10,"startup_us":0,"value":"p","verifier":false,
                 "snapshot":{"snapshot_bytes":100,"snapshot_create_us":5,"snapshot_restore_us":7}},
                {"trajectory":"b","task_id":"task","path":["p"],"arrival_us":2,
                 "completion_us":12,"tool_us":10,"startup_us":0,"value":"p","verifier":false},
                {"trajectory":"c","task_id":"task","path":["p"],"arrival_us":20,
                 "completion_us":30,"tool_us":10,"startup_us":0,"value":"p","verifier":false},
                {"trajectory":"c","task_id":"task","path":["p","q"],"arrival_us":31,
                 "completion_us":41,"tool_us":10,"startup_us":0,"verifier":true}
            ]
        }"#;
        let config = EvictionPolicyConfig {
            policy_name: EvictionPolicyName::Lru,
            high_watermark_bytes: 1024,
            ..Default::default()
        };
        let cache = Arc::new(Mutex::new(TVCache::new()));
        let handler = RequestHandler::new(cache.clone(), config.clone());
        let summary = replay(&input[..], &handler, &cache, &config).await.unwrap();
        assert_eq!(summary.value_hits, 1);
        assert_eq!(summary.commands_skipped_by_snapshot, 1);
        assert_eq!(summary.snapshot_restores, 1);
        assert_eq!(summary.work.snapshot_create_us, 5);
        assert_eq!(summary.work.snapshot_restore_us, 7);
        assert_eq!(summary.work.tool_us, 30);
        assert_eq!(summary.modeled_elapsed_us, 48);
        assert_eq!(summary.peak_snapshot_bytes, 100);
    }
}
