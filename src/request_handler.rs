use std::io;

use tokio::net::TcpStream;
use tracing::error;

use crate::{
    eviction::{cost_aware, subtree, EvictionPolicyConfig, EvictionPolicyName},
    protocol_primitives,
    tvcache::tcg_entries_to_json,
    types::{
        CacheSharedObject, ReclaimableSandbox, Request, Response, SandboxCandidate,
        SandboxEvictionRecord, SandboxSnapshot,
    },
};

pub struct RequestHandler {
    cache: CacheSharedObject,
    eviction: EvictionPolicyConfig,
}

impl RequestHandler {
    pub fn new(cache: CacheSharedObject, eviction: EvictionPolicyConfig) -> Self {
        Self { cache, eviction }
    }

    pub async fn handle_stream(&self, mut stream: TcpStream) {
        loop {
            match self.parse_request(&mut stream).await {
                Ok(request) => {
                    let response = self.execute_request(request).await;
                    if let Err(err) = self.write_response(&mut stream, response).await {
                        error!(error = %err, "error while writing response");
                    }
                }
                Err(_err) => {
                    break;
                }
            }
        }
    }

    async fn parse_request(&self, stream: &mut TcpStream) -> Result<Request, io::Error> {
        let request_type = protocol_primitives::read_u8(stream).await?;

        match request_type {
            1 => {
                let task_id = protocol_primitives::read_string_u16(stream).await?;
                let path = protocol_primitives::read_path(stream).await?;
                let mut value = None;
                let mut ttl: Option<u32> = None;

                let runtime = protocol_primitives::read_u32(stream).await?;

                let value_exists = protocol_primitives::read_u8(stream).await?;

                if value_exists == 1 {
                    value = Some(protocol_primitives::read_string_u32(stream).await?);
                } else if value_exists != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid value exists flag: {value_exists}"),
                    ));
                }

                let sandbox = match protocol_primitives::read_u8(stream).await? {
                    0 => None,
                    flag @ (1 | 2) => Some(SandboxSnapshot {
                        id: protocol_primitives::read_string_u16(stream).await?,
                        size_bytes: if flag == 2 {
                            Some(protocol_primitives::read_u64(stream).await?)
                        } else {
                            None
                        },
                    }),
                    flag => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("invalid sandbox flag: {flag}"),
                        ));
                    }
                };

                let ttl_exists = protocol_primitives::read_u8(stream).await?;

                if ttl_exists == 1 {
                    ttl = Some(protocol_primitives::read_u32(stream).await?);
                } else if ttl_exists != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid ttl exists flag: {ttl_exists}"),
                    ));
                }

                Ok(Request::Insert {
                    task_id,
                    path,
                    value,
                    sandbox,
                    runtime,
                    ttl,
                    ttl_present: ttl_exists == 1,
                })
            }

            2 => {
                let task_id = protocol_primitives::read_string_u16(stream).await?;
                let path = protocol_primitives::read_path(stream).await?;

                Ok(Request::Find { task_id, path })
            }

            3 => Ok(Request::DumpAll),

            4 => {
                let task_id = protocol_primitives::read_string_u16(stream).await?;
                let sandbox_id = protocol_primitives::read_string_u16(stream).await?;

                Ok(Request::UnrefSandbox {
                    task_id,
                    sandbox_id,
                })
            }

            5 => {
                let sandbox_eviction_records = self.read_sandbox_eviction_records(stream).await?;

                Ok(Request::MarkSandboxesEvicted {
                    sandbox_eviction_records,
                })
            }

            6 => {
                let limit = protocol_primitives::read_u16(stream).await?;

                Ok(Request::ListSandboxCandidates { limit })
            }

            7 => Ok(Request::DrainReclaimableSandboxes),

            8 => {
                let limit = protocol_primitives::read_u16(stream).await?;

                Ok(Request::ListHotSandboxes { limit })
            }

            9 => {
                let task_id = protocol_primitives::read_string_u16(stream).await?;
                let fork_cost_ms = protocol_primitives::read_u32(stream).await?;

                Ok(Request::ReportForkCost {
                    task_id,
                    fork_cost_ms,
                })
            }

            10 => {
                let task_id = protocol_primitives::read_string_u16(stream).await?;

                Ok(Request::GetForkCost { task_id })
            }

            11 => Ok(Request::SnapshotControl { json: protocol_primitives::read_string_u32(stream).await? }),

            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown request type: {request_type}"),
            )),
        }
    }

    pub(crate) async fn execute_request(&self, request: Request) -> Response {
        match request {
            Request::SnapshotControl { json } => self.snapshot_control(&json).await,
            Request::Insert {
                task_id,
                path,
                value,
                mut sandbox,
                runtime,
                ttl_present,
                ttl,
            } => loop {
                let mut cache = self.cache.lock().await;
                let tcg = cache.get_tcg(task_id.clone());
                let sized_snapshot = sandbox
                    .as_ref()
                    .is_some_and(|entry| entry.size_bytes.is_some());
                let retry_value = sized_snapshot && value.is_some();
                let rejected = Response::InsertResult {
                    value_inserted: false,
                    sandbox_inserted: false,
                };
                cache.snapshots.expire();
                if !self.admit_locked(&mut cache, &task_id, &path, value.as_deref(), sandbox.as_ref(), runtime, None).await {
                    if retry_value { sandbox = None; continue; }
                    return rejected;
                }

                let (value_inserted, sandbox_inserted) = {
                    let mut tcg = tcg.lock().await;
                    tcg.insert(
                        path,
                        value,
                        sandbox,
                        runtime,
                        ttl,
                        ttl_present,
                        true,
                    )
                };

                break Response::InsertResult {
                    value_inserted,
                    sandbox_inserted,
                };
            },

            Request::Find { task_id, path } => {
                let mut cache = self.cache.lock().await;
                let tcg = if self.eviction.policy_name == EvictionPolicyName::CostAware {
                    cache.recent_requests.record(
                        &task_id,
                        &path,
                        self.eviction.recent_request_window,
                    );
                    let Some(tcg) = cache.peek_tcg(&task_id) else {
                        return Response::FindResult {
                            value: None,
                            sandbox_path: None,
                            sandbox_id: None,
                        };
                    };
                    tcg
                } else {
                    cache.get_tcg(task_id)
                };
                let _cache_guard = self.eviction.policy_name.is_bounded().then_some(cache);

                {
                    let mut tcg = tcg.lock().await;
                    let (value, (sandbox_path, sandbox_id)) = { tcg.find(path) };

                    // The returned sandbox may now be in use by the rollout, so count
                    // the reference under the same per-TCG lock (no cross-TCG lock).
                    if let Some(id) = &sandbox_id {
                        tcg.increment_sandbox_reference(id);
                    }

                    Response::FindResult {
                        value,
                        sandbox_path,
                        sandbox_id,
                    }
                }
            }

            Request::DumpAll => {
                let entries = {
                    let cache = self.cache.lock().await;
                    cache.entries_snapshot()
                };

                let json_result = tcg_entries_to_json(entries).await;

                match json_result {
                    Ok(json) => Response::Json { json },
                    Err(error) => Response::Error {
                        message: error.to_string(),
                    },
                }
            }

            Request::UnrefSandbox {
                task_id,
                sandbox_id,
            } => {
                let tcg = {
                    let cache = self.cache.lock().await;
                    cache.peek_tcg(&task_id)
                };

                let remaining_references = match tcg {
                    Some(tcg) => {
                        let mut tcg = tcg.lock().await;
                        tcg.decrement_sandbox_reference(&sandbox_id)
                    }
                    None => 0,
                };

                Response::UnrefSandboxResult {
                    remaining_references,
                }
            }

            Request::MarkSandboxesEvicted {
                sandbox_eviction_records,
            } => {
                let sandbox_ids_recorded = sandbox_eviction_records.len() as u32;

                // Make a list of tuples, (sandbox eviction record, tcg). Using this list, the next loop will lock the tcg and mark the sandbox as evicted. I am using the idiomatic rust syntax to learn
                // if we would use traditional style, we would use the code below.

                // let mut records_with_tcgs = Vec::<(TcgSharedObject, SandboxEvictionRecord)>::new();

                // let mut cache = self.cache.lock().await;

                // for record in sandbox_eviction_records {
                //     records_with_tcgs.push((cache.get_tcg(record.task_id.clone()), record));
                // }

                let mut cache = self.cache.lock().await;
                let records_with_tcgs = sandbox_eviction_records
                    .into_iter()
                    .map(|record| (cache.get_tcg(record.task_id.clone()), record))
                    .collect::<Vec<_>>();
                let _cache_guard = self.eviction.policy_name.is_bounded().then_some(cache);

                for (tcg, record) in records_with_tcgs {
                    let mut tcg = tcg.lock().await;
                    tcg.mark_sandbox_evicted(&record.sandbox_path, &record.sandbox_id);
                }

                Response::MarkSandboxesEvictedResult {
                    sandbox_ids_recorded,
                }
            }

            Request::ListSandboxCandidates { limit } => {
                // Ascending lpm-hit score: the least useful sandboxes first, for eviction.
                let candidates = self.collect_sorted_candidates(limit, false).await;

                Response::SandboxCandidates { candidates }
            }

            Request::ListHotSandboxes { limit } => {
                // Descending lpm-hit score: the most useful sandboxes first, for
                // proactive forking before a training iteration.
                let candidates = self.collect_sorted_candidates(limit, true).await;

                Response::SandboxCandidates { candidates }
            }

            Request::DrainReclaimableSandboxes => {
                let entries = {
                    let cache = self.cache.lock().await;
                    cache.entries_snapshot()
                };

                let mut sandboxes = Vec::new();

                for (task_id, tcg) in entries {
                    let mut tcg = tcg.lock().await;
                    let drained = tcg.drain_reclaimable_sandboxes();

                    sandboxes.extend(drained.into_iter().map(|sandbox_id| ReclaimableSandbox {
                        task_id: task_id.clone(),
                        sandbox_id,
                    }));
                }

                Response::ReclaimableSandboxes { sandboxes }
            }

            Request::ReportForkCost {
                task_id,
                fork_cost_ms,
            } => {
                // get_tcg (creating) so the first samples for a task (e.g. fork
                // bank warm-up) are kept even before any insert.
                let tcg = {
                    let mut cache = self.cache.lock().await;
                    cache.get_tcg(task_id)
                };

                let updated_ema = {
                    let mut tcg = tcg.lock().await;
                    tcg.record_fork_cost(fork_cost_ms)
                };

                Response::ForkCost {
                    fork_cost_ms: updated_ema,
                }
            }

            Request::GetForkCost { task_id } => {
                let tcg = {
                    let cache = self.cache.lock().await;
                    cache.peek_tcg(&task_id)
                };

                let fork_cost_ms = match tcg {
                    Some(tcg) => {
                        let tcg = tcg.lock().await;
                        tcg.fork_cost_ema_ms
                    }
                    None => 0,
                };

                Response::ForkCost { fork_cost_ms }
            }
        }
    }

    async fn admit_locked(
        &self, cache: &mut crate::tvcache::TVCache, task_id: &str, path: &[String],
        value: Option<&str>, sandbox: Option<&SandboxSnapshot>, runtime: u32,
        snapshot_benefit: Option<u128>,
    ) -> bool {
        let policy = self.eviction.policy_name;
        if !policy.is_bounded() { return true; }
        let budget = self.eviction.high_watermark_bytes.saturating_sub(cache.snapshots.reserved_bytes());
        let tcg = cache.get_tcg(task_id.to_owned());
        let size = tcg.lock().await.insertion_size(path, value, sandbox, true);
        let Some(size) = size.filter(|s| s.entry_bytes.checked_add(s.ancestor_bytes)
            .and_then(|n| n.checked_add(s.missing_ancestor_bytes)).is_some_and(|n| n <= budget)) else { return false; };
        let entries = cache.entries_snapshot();
        let retained = subtree::total_size(&entries).await.saturating_sub(size.previous_bytes);
        let remaining = budget - size.entry_bytes - size.missing_ancestor_bytes;
        let mut bytes_to_free = retained.saturating_sub(remaining);
        if bytes_to_free > 0 && policy == EvictionPolicyName::TtlAndWatermark {
            let target = self.eviction.low_watermark_bytes.min(budget)
                .max(size.entry_bytes + size.missing_ancestor_bytes + size.ancestor_bytes);
            bytes_to_free = retained.saturating_sub(target - size.entry_bytes - size.missing_ancestor_bytes);
        }
        if bytes_to_free == 0 { return true; }
        if let Some(rank) = policy.bounded_rank() {
            subtree::prune_to_fit(&entries, bytes_to_free, rank, Some((task_id, path))).await;
            true
        } else {
            let benefit = snapshot_benefit.unwrap_or_else(|| if value.is_some() && !size.had_value {
                cache.recent_requests.benefit(task_id, path, runtime)
            } else { 0 });
            cost_aware::admit_under_pressure(&entries, &cache.recent_requests, (task_id, path), bytes_to_free, benefit).await
        }
    }

    async fn snapshot_control(&self, json: &str) -> Response {
        use crate::snapshot_policy::{Control, Reservation};
        use serde_json::json;
        let command = match serde_json::from_str::<Control>(json) {
            Ok(c) => c, Err(e) => return Response::Error { message: format!("invalid snapshot control: {e}") },
        };
        let mut cache = self.cache.lock().await;
        cache.snapshots.expire();
        let reply = match command {
            Control::Observe { task, rollout, path } => {
                cache.snapshots.observe(task, rollout, path, self.eviction.recent_request_window.get());
                json!({"ok": true})
            }
            Control::Report { task, path, kind, duration_us } => {
                cache.snapshots.report(task, path, kind, duration_us);
                json!({"ok": true})
            }
            Control::Restore { task, path, live_depth, live_usable, snapshot_depth, initial_restore_us, initial_startup_us } => {
                cache.snapshots.restore(&task, &path, live_depth, live_usable, snapshot_depth, initial_restore_us, initial_startup_us)
            }
            Control::Reserve { task, rollout, path, estimated_bytes, initial_create_us, initial_restore_us, initial_startup_us } => {
                let tcg = cache.get_tcg(task.clone());
                let checkpoints = { let g = tcg.lock().await; crate::snapshot_policy::checkpoints(&g.root, &path) };
                let mut decision = cache.snapshots.plan(&task, &rollout, &path, &checkpoints,
                    initial_create_us, initial_restore_us, initial_startup_us);
                if checkpoints.contains(&path.len()) || cache.snapshots.pending_path(&task, &path) {
                    decision["create"] = json!(false); decision["reason"] = json!("already_stored_or_pending");
                }
                if decision["create"] == true {
                    if let Some(bytes) = estimated_bytes.filter(|n| *n > 0 && *n < u64::MAX / 2) {
                        let id = cache.snapshots.next_token();
                        let sandbox = SandboxSnapshot { id: format!("reserved-{id:040}"), size_bytes: Some(bytes) };
                        let benefit = decision["expected_net_us"].as_u64().unwrap_or(0) / 1000;
                        if self.admit_locked(&mut cache, &task, &path, None, Some(&sandbox), 0, Some(u128::from(benefit))).await {
                            // Reserve incremental accounted bytes, including missing keys.
                            // Recheck graph changes and actual payload size at commit.
                            let size = tcg.lock().await.insertion_size(&path, None, Some(&sandbox), true).unwrap();
                            let charge = size.entry_bytes + size.missing_ancestor_bytes - size.previous_bytes;
                            let now_us = cache.snapshots.now_us();
                            cache.snapshots.reservations.insert(id, Reservation::new(task, path, charge, benefit, now_us));
                            decision["token"] = json!(id);
                            decision["reserved_bytes"] = json!(charge);
                        } else { decision["create"] = json!(false); decision["reason"] = json!("admission_declined"); }
                    } else { decision["create"] = json!(false); decision["reason"] = json!("size_estimate_required"); }
                }
                decision
            }
            Control::Cancel { token } => { cache.snapshots.reservations.remove(&token); json!({"ok": true}) }
            Control::Owns { task, sandbox_id } => {
                let owned = if let Some(tcg) = cache.peek_tcg(&task) {
                    let graph = tcg.lock().await;
                    graph.sandbox_references.get(&sandbox_id).copied().unwrap_or(0) > 0 ||
                        graph.root.walk_subtcg(false, &mut |found, node| found || node.sandbox_id.as_deref() == Some(sandbox_id.as_str()))
                } else { false };
                json!({"owned":owned})
            }
            Control::Commit { token, sandbox_id, snapshot_bytes } => {
                if let Some(r) = cache.snapshots.reservations.remove(&token) {
                    let sandbox = SandboxSnapshot { id: sandbox_id, size_bytes: Some(snapshot_bytes) };
                    let admitted = snapshot_bytes < u64::MAX / 2 && self.admit_locked(&mut cache, &r.task, &r.path, None,
                        Some(&sandbox), 0, Some(u128::from(r.benefit))).await;
                    let inserted = if admitted {
                        cache.get_tcg(r.task).lock().await.insert(r.path, None, Some(sandbox), 0, None, false, true).1
                    } else { false };
                    json!({"sandbox_inserted": inserted})
                } else { json!({"sandbox_inserted": false, "reason": "reservation_expired_or_cancelled"}) }
            }
        };
        Response::Json { json: reply.to_string() }
    }

    async fn write_response(
        &self,
        stream: &mut TcpStream,
        response: Response,
    ) -> Result<(), io::Error> {
        match response {
            Response::InsertResult {
                value_inserted,
                sandbox_inserted,
            } => {
                protocol_primitives::write_u8(stream, 1).await?;
                protocol_primitives::write_bool(stream, value_inserted).await?;
                protocol_primitives::write_bool(stream, sandbox_inserted).await?;
            }

            Response::FindResult {
                value,
                sandbox_path,
                sandbox_id,
            } => {
                protocol_primitives::write_u8(stream, 2).await?;

                if let Some(value) = value {
                    protocol_primitives::write_bool(stream, true).await?;
                    protocol_primitives::write_string_u32(stream, &value).await?;
                } else {
                    protocol_primitives::write_bool(stream, false).await?;
                }

                if let Some(sandbox_path) = sandbox_path {
                    protocol_primitives::write_bool(stream, true).await?;
                    protocol_primitives::write_path(stream, &sandbox_path).await?;
                } else {
                    protocol_primitives::write_bool(stream, false).await?;
                }

                if let Some(sandbox_id) = sandbox_id {
                    protocol_primitives::write_bool(stream, true).await?;
                    protocol_primitives::write_string_u16(stream, &sandbox_id).await?;
                } else {
                    protocol_primitives::write_bool(stream, false).await?;
                }
            }

            Response::UnrefSandboxResult {
                remaining_references,
            } => {
                protocol_primitives::write_u8(stream, 5).await?;
                protocol_primitives::write_u32(stream, remaining_references).await?;
            }

            Response::MarkSandboxesEvictedResult {
                sandbox_ids_recorded,
            } => {
                protocol_primitives::write_u8(stream, 6).await?;
                protocol_primitives::write_u32(stream, sandbox_ids_recorded).await?;
            }

            Response::SandboxCandidates { candidates } => {
                protocol_primitives::write_u8(stream, 7).await?;
                self.write_sandbox_candidates(stream, &candidates).await?;
            }

            Response::ReclaimableSandboxes { sandboxes } => {
                protocol_primitives::write_u8(stream, 8).await?;

                // u32 length: a large TTL sweep can produce more than u16::MAX victims.
                let sandbox_count = u32::try_from(sandboxes.len()).map_err(|error| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("too many reclaimable sandboxes for u32 length: {error}"),
                    )
                })?;

                protocol_primitives::write_u32(stream, sandbox_count).await?;

                for sandbox in &sandboxes {
                    protocol_primitives::write_string_u16(stream, &sandbox.task_id).await?;
                    protocol_primitives::write_string_u16(stream, &sandbox.sandbox_id).await?;
                }
            }

            Response::ForkCost { fork_cost_ms } => {
                protocol_primitives::write_u8(stream, 9).await?;
                protocol_primitives::write_u32(stream, fork_cost_ms).await?;
            }

            Response::Error { message } => {
                protocol_primitives::write_u8(stream, 3).await?;
                protocol_primitives::write_string_u32(stream, &message).await?;
            }

            Response::Json { json } => {
                protocol_primitives::write_u8(stream, 4).await?;
                protocol_primitives::write_string_u32(stream, &json).await?;
            }
        }

        Ok(())
    }

    async fn collect_sorted_candidates(
        &self,
        limit: u16,
        descending: bool,
    ) -> Vec<SandboxCandidate> {
        let limit = if limit == 0 { 10 } else { limit } as usize;

        let mut candidates = Vec::<SandboxCandidate>::new();
        let entries = {
            let cache = self.cache.lock().await;
            cache.entries_snapshot()
        };

        for (task_id, tcg) in entries {
            let tcg = tcg.lock().await;
            candidates.extend(tcg.collect_sandbox_candidates(&task_id));
        }

        candidates.sort_by_key(|candidate| candidate.score);
        if descending {
            candidates.reverse();
        }
        candidates.truncate(limit);

        candidates
    }

    async fn read_sandbox_eviction_records(
        &self,
        stream: &mut TcpStream,
    ) -> Result<Vec<SandboxEvictionRecord>, io::Error> {
        let record_count = protocol_primitives::read_u16(stream).await? as usize;
        let mut records = Vec::with_capacity(record_count);

        for _ in 0..record_count {
            let task_id = protocol_primitives::read_string_u16(stream).await?;
            let sandbox_path = protocol_primitives::read_path(stream).await?;
            let sandbox_id = protocol_primitives::read_string_u16(stream).await?;

            records.push(SandboxEvictionRecord {
                task_id,
                sandbox_path,
                sandbox_id,
            });
        }

        Ok(records)
    }

    async fn write_sandbox_candidates(
        &self,
        stream: &mut TcpStream,
        candidates: &[SandboxCandidate],
    ) -> Result<(), io::Error> {
        let candidate_count = u16::try_from(candidates.len()).map_err(|error| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("too many sandbox candidates for u16 length: {error}"),
            )
        })?;

        protocol_primitives::write_u16(stream, candidate_count).await?;

        for candidate in candidates {
            protocol_primitives::write_string_u16(stream, &candidate.task_id).await?;
            protocol_primitives::write_path(stream, &candidate.sandbox_path).await?;
            protocol_primitives::write_string_u16(stream, &candidate.sandbox_id).await?;
            protocol_primitives::write_u64(stream, candidate.score).await?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tokio::sync::Mutex;

    use super::*;
    use crate::{eviction::EvictionPolicyName, tvcache::TVCache};

    fn path(keys: &[&str]) -> Vec<String> {
        keys.iter().map(|key| key.to_string()).collect()
    }

    async fn snapshot_json(handler: &RequestHandler, data: serde_json::Value) -> serde_json::Value {
        let Response::Json { json } = handler.snapshot_control(&data.to_string()).await else { panic!("expected JSON") };
        serde_json::from_str(&json).unwrap()
    }

    #[tokio::test]
    async fn reservations_hide_pending_snapshots_and_protect_capacity_for_every_policy() {
        use serde_json::json;
        for policy_name in [EvictionPolicyName::TtlAndWatermark, EvictionPolicyName::Lru,
                            EvictionPolicyName::Lfu, EvictionPolicyName::CostAware] {
            let cache = Arc::new(Mutex::new(TVCache::new()));
            let handler = RequestHandler::new(cache.clone(), EvictionPolicyConfig {
                policy_name, high_watermark_bytes: 600, low_watermark_bytes:500, ..Default::default()
            });
            insert(&handler,&["p"],None).await;
            snapshot_json(&handler,json!({"op":"observe","task":"task","rollout":"a","path":["p","v"]})).await;
            snapshot_json(&handler,json!({"op":"report","task":"task","path":["p"],"kind":"execute","duration_us":10000})).await;
            let reserve=json!({"op":"reserve","task":"task","rollout":"b","path":["p"],"estimated_bytes":400,
                "initial_create_us":1000,"initial_restore_us":2000,"initial_startup_us":1000});
            let reply=snapshot_json(&handler,reserve.clone()).await;
            let token=reply["token"].as_u64().expect("useful state fits");
            assert_eq!(snapshot_json(&handler,reserve).await["reason"],"already_stored_or_pending");
            assert!(matches!(handler.execute_request(Request::Find {task_id:"task".into(),path:path(&["p"])}).await,
                Response::FindResult { sandbox_id:None, .. }));
            let occupied=cache.lock().await.snapshots.reserved_bytes();
            assert!(occupied>=400 && occupied<=600);
            let answer=handler.execute_request(Request::Insert {task_id:"task".into(),path:path(&["other"]),
                value:Some("x".repeat(500)),sandbox:None,runtime:1,ttl:None,ttl_present:false}).await;
            assert!(matches!(answer,Response::InsertResult {value_inserted:false,..}));
            let committed=snapshot_json(&handler,json!({"op":"commit","token":token,
                "sandbox_id":"tvcache-snapshot-00000000000000000000000000000000","snapshot_bytes":400})).await;
            assert_eq!(committed["sandbox_inserted"],true);
            assert_eq!(cache.lock().await.snapshots.reserved_bytes(),0);
            let entries=cache.lock().await.entries_snapshot();
            assert!(subtree::total_size(&entries).await<=600);
        }
    }

    #[tokio::test]
    async fn actual_size_overrun_declines_without_publishing_and_cancel_releases_capacity() {
        use serde_json::json;
        let cache=Arc::new(Mutex::new(TVCache::new()));
        let handler=RequestHandler::new(cache.clone(),EvictionPolicyConfig {high_watermark_bytes:600,..Default::default()});
        snapshot_json(&handler,json!({"op":"observe","task":"task","rollout":"a","path":["p","v"]})).await;
        snapshot_json(&handler,json!({"op":"report","task":"task","path":["p"],"kind":"execute","duration_us":10000})).await;
        let reserve=json!({"op":"reserve","task":"task","rollout":"b","path":["p"],"estimated_bytes":100,
            "initial_create_us":1000,"initial_restore_us":2000,"initial_startup_us":1000});
        let token=snapshot_json(&handler,reserve.clone()).await["token"].as_u64().unwrap();
        assert_eq!(snapshot_json(&handler,json!({"op":"commit","token":token,"sandbox_id":"oversize","snapshot_bytes":700})).await["sandbox_inserted"],false);
        let token=snapshot_json(&handler,reserve).await["token"].as_u64().unwrap();
        snapshot_json(&handler,json!({"op":"cancel","token":token})).await;
        assert_eq!(cache.lock().await.snapshots.reserved_bytes(),0);
    }

    #[tokio::test]
    async fn all_policies_can_cache_a_child_after_its_parent_was_skipped() {
        for policy_name in [EvictionPolicyName::None, EvictionPolicyName::TtlAndWatermark,
                            EvictionPolicyName::Lru, EvictionPolicyName::Lfu, EvictionPolicyName::CostAware] {
            let cache = Arc::new(Mutex::new(TVCache::new()));
            let handler = RequestHandler::new(cache.clone(), EvictionPolicyConfig {
                policy_name, high_watermark_bytes: 70, ..Default::default()
            });
            insert(&handler, &["x"], None).await;
            handler.execute_request(Request::Find { task_id: "task".into(), path: path(&["p", "h"]) }).await;
            assert!(matches!(insert(&handler, &["p", "h"], None).await,
                Response::InsertResult { value_inserted: true, .. }));
            assert!(matches!(handler.execute_request(Request::Find {
                task_id: "task".into(), path: path(&["p"]),
            }).await, Response::FindResult { value: None, .. }));
            let graph = cache.lock().await.peek_tcg("task").unwrap();
            let graph = graph.lock().await;
            assert_eq!(graph.root.children["p"].number_of_cache_hits, 0);
            if policy_name != EvictionPolicyName::None { assert!(graph.size_in_bytes <= 70); }
        }
    }

    #[tokio::test]
    async fn ttl_capacity_crossing_prunes_toward_the_low_watermark() {
        let cache = Arc::new(Mutex::new(TVCache::new()));
        let handler = RequestHandler::new(cache.clone(), EvictionPolicyConfig {
            high_watermark_bytes: 105, low_watermark_bytes: 35, ..Default::default()
        });
        for key in ["a", "b", "c", "d"] { insert(&handler, &[key], None).await; }
        let entries = cache.lock().await.entries_snapshot();
        assert_eq!(subtree::total_size(&entries).await, 35);
    }

    async fn insert(handler: &RequestHandler, keys: &[&str], sandbox_id: Option<&str>) -> Response {
        handler
            .execute_request(Request::Insert {
                task_id: "task".into(),
                path: path(keys),
                value: Some("v".into()),
                sandbox: sandbox_id.map(|id| SandboxSnapshot {
                    id: id.to_string(),
                    size_bytes: None,
                }),
                runtime: 1,
                ttl: None,
                ttl_present: false,
            })
            .await
    }

    #[tokio::test]
    async fn bounded_insert_keeps_its_prefix_and_defers_leased_sandbox_cleanup() {
        let cache = Arc::new(Mutex::new(TVCache::new()));
        let handler = RequestHandler::new(
            cache,
            EvictionPolicyConfig {
                policy_name: EvictionPolicyName::Lru,
                high_watermark_bytes: 71,
                ..Default::default()
            },
        );
        insert(&handler, &["a"], Some("s")).await;
        insert(&handler, &["b"], None).await;
        assert!(matches!(
            insert(&handler, &["a", "c"], None).await,
            Response::InsertResult {
                value_inserted: true,
                ..
            }
        ));
        let lookup = |keys: &[&str]| Request::Find {
            task_id: "task".into(),
            path: path(keys),
        };
        assert!(matches!(
            handler.execute_request(lookup(&["b"])).await,
            Response::FindResult { value: None, .. }
        ));
        assert!(
            matches!(handler.execute_request(lookup(&["a"])).await, Response::FindResult { sandbox_id: Some(id), .. } if id == "s")
        );

        insert(&handler, &["d"], None).await; // Removes a/c.
        insert(&handler, &["e"], None).await; // Removes a while its sandbox is leased.
        assert!(matches!(
            handler.execute_request(lookup(&["a"])).await,
            Response::FindResult { value: None, .. }
        ));
        assert!(
            matches!(handler.execute_request(Request::DrainReclaimableSandboxes).await,
                         Response::ReclaimableSandboxes { sandboxes } if sandboxes.is_empty())
        );
        handler
            .execute_request(Request::UnrefSandbox {
                task_id: "task".into(),
                sandbox_id: "s".into(),
            })
            .await;
        assert!(
            matches!(handler.execute_request(Request::DrainReclaimableSandboxes).await,
                         Response::ReclaimableSandboxes { sandboxes } if sandboxes.len() == 1 && sandboxes[0].sandbox_id == "s")
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn concurrent_inserts_share_one_budget_across_tasks() {
        let cache = Arc::new(Mutex::new(TVCache::new()));
        let handler = Arc::new(RequestHandler::new(
            cache.clone(),
            EvictionPolicyConfig {
                policy_name: EvictionPolicyName::Lfu,
                high_watermark_bytes: 70,
                ..Default::default()
            },
        ));
        let mut inserts = tokio::task::JoinSet::new();
        for index in 0..16 {
            let handler = Arc::clone(&handler);
            inserts.spawn(async move {
                handler
                    .execute_request(Request::Insert {
                        task_id: index.to_string(),
                        path: path(&["a"]),
                        value: Some("v".into()),
                        sandbox: None,
                        runtime: 1,
                        ttl: None,
                        ttl_present: false,
                    })
                    .await
            });
        }
        while let Some(response) = inserts.join_next().await {
            assert!(matches!(
                response.unwrap(),
                Response::InsertResult {
                    value_inserted: true,
                    ..
                }
            ));
        }
        let entries = cache.lock().await.entries_snapshot();
        assert_eq!(subtree::total_size(&entries).await, 70);
    }
}
