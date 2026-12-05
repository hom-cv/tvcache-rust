//! Online snapshot usefulness. Capacity/eviction belongs to RequestHandler.
use std::{collections::{BTreeMap, HashSet, VecDeque}, time::{SystemTime, UNIX_EPOCH}};
use serde::Deserialize;
use serde_json::{json, Value};
use crate::tcg::Node;

#[derive(Deserialize)]
#[serde(tag="op", rename_all="snake_case")]
pub(crate) enum Control {
    Observe { task: String, rollout: String, path: Vec<String> },
    Report { task: String, #[serde(default)] path: Vec<String>, kind: CostKind, duration_us: u64 },
    Reserve { task: String, rollout: String, path: Vec<String>, estimated_bytes: Option<u64>,
        initial_create_us: u64, initial_restore_us: u64, initial_startup_us: u64 },
    Restore { task: String, path: Vec<String>, live_depth: usize, live_usable: bool, snapshot_depth: usize,
        initial_restore_us: u64, initial_startup_us: u64 },
    Commit { token: u64, sandbox_id: String, snapshot_bytes: u64 },
    Cancel { token: u64 },
    Owns { task: String, sandbox_id: String },
}
#[derive(Deserialize)]
#[serde(rename_all="snake_case")]
pub(crate) enum CostKind { Execute, Create, Restore, Startup }
#[derive(Debug, Default)]
struct Costs { create: Option<u64>, restore: Option<u64>, startup: Option<u64> }
#[derive(Debug)]
pub(crate) struct Reservation {
    pub task: String, pub path: Vec<String>, pub bytes: u64, pub benefit: u64, expires_us: u64,
}
impl Reservation {
    pub fn new(task: String, path: Vec<String>, bytes: u64, benefit: u64, now_us: u64) -> Self {
        Self { task, path, bytes, benefit, expires_us: now_us.saturating_add(300_000_000) }
    }
}
#[derive(Debug, Default)]
pub(crate) struct SnapshotState {
    requests: VecDeque<(String, String, Vec<String>)>,
    // Bounded execution-cost history survives cache eviction. Never reads future calls.
    runtimes: BTreeMap<(String, Vec<String>), u64>,
    runtime_order: VecDeque<(String, Vec<String>)>,
    costs: BTreeMap<String, Costs>,
    pub reservations: BTreeMap<u64, Reservation>,
    sequence: u64,
    simulation_time_us: Option<u64>,
}
fn ema(previous: Option<u64>, sample: u64) -> u64 {
    previous.map_or(sample, |old| ((u128::from(old)*7 + u128::from(sample)*3)/10) as u64)
}
pub(crate) fn checkpoints(root: &Node, path: &[String]) -> Vec<usize> {
    let mut node = root;
    let mut result = Vec::new();
    for (i, key) in path.iter().enumerate() {
        let Some(child) = node.children.get(key) else { break; };
        node = child;
        if node.sandbox_id.is_some() { result.push(i+1); }
    }
    result
}
impl SnapshotState {
    pub fn set_simulation_time(&mut self, now_us: u64) { self.simulation_time_us = Some(now_us); }
    pub fn now_us(&self) -> u64 { self.simulation_time_us.unwrap_or_else(||
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_micros().min(u128::from(u64::MAX)) as u64) }
    pub fn expire(&mut self) {
        let now = self.now_us();
        self.reservations.retain(|_, r| r.expires_us > now);
    }
    pub fn reserved_bytes(&self) -> u64 { self.reservations.values().fold(0u64, |total,r|total.saturating_add(r.bytes)) }
    pub fn pending_path(&self, task: &str, path: &[String]) -> bool {
        self.reservations.values().any(|r|r.task == task && r.path == path)
    }
    pub fn next_token(&mut self) -> u64 { self.sequence += 1; self.sequence }
    pub fn observe(&mut self, task: String, rollout: String, path: Vec<String>, window: usize) {
        self.requests.push_back((task, rollout, path));
        while self.requests.len() > window { self.requests.pop_front(); }
    }
    pub fn report(&mut self, task: String, path: Vec<String>, kind: CostKind, sample: u64) {
        if matches!(kind, CostKind::Execute) {
            let key = (task, path);
            let value = ema(self.runtimes.get(&key).copied(), sample);
            if !self.runtimes.contains_key(&key) { self.runtime_order.push_back(key.clone()); }
            self.runtimes.insert(key, value);
            while self.runtime_order.len() > 16384 {
                self.runtimes.remove(&self.runtime_order.pop_front().unwrap());
            }
        } else {
            let costs = self.costs.entry(task).or_default();
            let target = match kind { CostKind::Create => &mut costs.create, CostKind::Restore => &mut costs.restore,
                CostKind::Startup => &mut costs.startup, CostKind::Execute => unreachable!() };
            *target = Some(ema(*target, sample));
        }
    }
    fn suffix(&self, task: &str, path: &[String], depth: usize) -> Option<u64> {
        if depth > path.len() { return None; }
        (depth+1..=path.len()).try_fold(0u64, |sum, end|
            sum.checked_add(*self.runtimes.get(&(task.to_owned(),path[..end].to_vec()))?))
    }
    pub fn plan(&self, task: &str, rollout: &str, path: &[String], checkpoints: &[usize],
        initial_create: u64, initial_restore: u64, initial_startup: u64) -> Value {
        let uses = self.requests.iter().filter(|(t,r,p)| t == task && r != rollout && p.len() > path.len() && p.starts_with(path))
            .map(|(_,r,_)|r).collect::<HashSet<_>>().len().min(4) as u64;
        if uses == 0 { return json!({"create": false, "reason":"no_observed_continuation_reuse", "expected_uses":0}); }
        let costs = self.costs.get(task);
        let create = costs.and_then(|c|c.create).unwrap_or(initial_create);
        let restore = costs.and_then(|c|c.restore).unwrap_or(initial_restore);
        let startup = costs.and_then(|c|c.startup).unwrap_or(initial_startup);
        let mut rebuild = self.suffix(task,path,0).and_then(|n|n.checked_add(startup));
        for &depth in checkpoints {
            if depth < path.len() {
                if let Some(n) = self.suffix(task,path,depth).and_then(|n|n.checked_add(restore)) {
                    rebuild = Some(rebuild.map_or(n, |old|old.min(n)));
                }
            }
        }
        let Some(rebuild) = rebuild else { return json!({"create":false,"reason":"unknown_rebuild_cost"}); };
        let saving = rebuild.saturating_sub(restore);
        let gross = saving.saturating_mul(uses);
        let net = gross.saturating_sub(create);
        json!({"create":gross > create,"reason":if gross>create {"expected_savings_exceed_creation"} else {"creation_not_repaid"},
            "expected_uses":uses,"create_us":create,"restore_us":restore,"rebuild_us":rebuild,
            "expected_net_us":net})
    }
    pub fn restore(&self, task: &str, path: &[String], live_depth: usize, live_usable: bool, snapshot_depth: usize,
        initial_restore: u64, initial_startup: u64) -> Value {
        if snapshot_depth == 0 || snapshot_depth > path.len() || (live_usable && snapshot_depth <= live_depth) {
            return json!({"restore":false,"reason":"does_not_advance_state"});
        }
        let costs = self.costs.get(task);
        let restore = costs.and_then(|c|c.restore).unwrap_or(initial_restore);
        // The suffix after the checkpoint is common to both choices and cancels.
        let baseline = self.suffix(task,&path[..snapshot_depth],if live_usable {live_depth} else {0})
            .and_then(|n|n.checked_add(if live_usable {0} else {costs.and_then(|c|c.startup).unwrap_or(initial_startup)}));
        json!({"restore":baseline.is_some_and(|n|restore < n),"restore_us":restore,"rebuild_us":baseline,
            "reason":if baseline.is_none() {"unknown_rebuild_cost"} else {"compare_restore_with_rebuild"}})
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn abandoned_reservations_expire_on_the_same_clock_as_replay() {
        let mut s=SnapshotState::default();
        s.set_simulation_time(100);
        s.reservations.insert(1,Reservation::new("task".into(),vec![],500,10,s.now_us()));
        s.set_simulation_time(300_000_099);s.expire();assert_eq!(s.reserved_bytes(),500);
        s.set_simulation_time(300_000_100);s.expire();assert_eq!(s.reserved_bytes(),0);
    }
    #[test]
    fn no_future_or_same_rollout_reuse_and_separate_costs() {
        let mut s=SnapshotState::default(); let path=vec!["p".to_owned()];
        s.report("t".into(),path.clone(),CostKind::Execute,10_000);
        s.observe("t".into(),"a".into(),vec!["p".into(),"v".into()],4096);
        assert_eq!(s.plan("t","a",&path,&[],1000,3000,2000)["create"],false);
        assert_eq!(s.plan("t","b",&path,&[],1000,3000,2000)["create"],true);
        s.report("t".into(),vec![],CostKind::Restore,20_000);
        assert_eq!(s.plan("t","b",&path,&[],1000,3000,2000)["create"],false);
        assert_eq!(s.restore("t",&path,0,false,1,3000,2000)["restore"],false);
    }
}
