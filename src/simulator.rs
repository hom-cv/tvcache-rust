use std::io::{self, BufRead};

use serde::{Deserialize, Serialize};

use crate::{
    cache_policy_enforcer,
    eviction::{subtree, EvictionPolicyConfig, EvictionPolicyName},
    request_handler::RequestHandler,
    types::{CacheSharedObject, Request, Response},
};

#[derive(Deserialize)]
struct Call {
    task_id: String,
    path: Vec<String>,
    value: Option<String>,
    runtime_ms: u32,
}

#[derive(Default, Serialize)]
pub(crate) struct Summary {
    policy: String,
    budget_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    recent_request_window: Option<usize>,
    hits: u64,
    misses: u64,
    hit_rate: f64,
    rejected_inserts: u64,
    tool_time_saved_ms: u64,
    peak_cache_bytes: u64,
}

pub(crate) async fn replay(
    input: impl BufRead,
    handler: &RequestHandler,
    cache: &CacheSharedObject,
    config: &EvictionPolicyConfig,
) -> io::Result<Summary> {
    let mut summary = Summary {
        policy: config.policy_name.to_string(),
        budget_bytes: config.high_watermark_bytes,
        recent_request_window: (config.policy_name == EvictionPolicyName::CostAware)
            .then_some(config.recent_request_window.get()),
        ..Summary::default()
    };

    for (index, line) in input.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let invalid = |message: &str| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("line {}: {message}", index + 1),
            )
        };
        let call: Call =
            serde_json::from_str(&line).map_err(|error| invalid(&error.to_string()))?;
        if call.task_id.is_empty() || call.path.is_empty() {
            return Err(invalid("task_id and path must be nonempty"));
        }

        let Response::FindResult { value, .. } = handler
            .execute_request(Request::Find {
                task_id: call.task_id.clone(),
                path: call.path.clone(),
            })
            .await
        else {
            unreachable!("find returns a find result")
        };

        if let Some(value) = value {
            if call
                .value
                .as_ref()
                .is_some_and(|observed| observed != &value)
            {
                return Err(invalid("cached value differs from the recorded result"));
            }
            summary.hits += 1;
            summary.tool_time_saved_ms += u64::from(call.runtime_ms);
        } else {
            summary.misses += 1;
            if let Some(value) = call.value {
                let Response::InsertResult { value_inserted, .. } = handler
                    .execute_request(Request::Insert {
                        task_id: call.task_id,
                        path: call.path,
                        value: Some(value),
                        sandbox_id: None,
                        runtime: call.runtime_ms,
                        ttl: None,
                        ttl_present: false,
                    })
                    .await
                else {
                    unreachable!("insert returns an insert result")
                };
                summary.rejected_inserts += u64::from(!value_inserted);

                if config.policy_name == EvictionPolicyName::TtlAndWatermark {
                    cache_policy_enforcer::enforce_policy(config, cache).await;
                }
                let entries = cache.lock().await.entries_snapshot();
                summary.peak_cache_bytes = summary
                    .peak_cache_bytes
                    .max(subtree::total_size(&entries).await);
            }
        }
    }
    let calls = summary.hits + summary.misses;
    if calls == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "simulation input has no calls",
        ));
    }
    summary.hit_rate = summary.hits as f64 / calls as f64;
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tokio::sync::Mutex;

    use super::*;
    use crate::tvcache::TVCache;

    async fn simulate(policy_name: EvictionPolicyName, budget: u64, calls: &[&str]) -> Summary {
        let mut input = String::new();
        for key in calls {
            input.push_str(
                &serde_json::json!({
                    "task_id": "task", "path": [key], "value": key, "runtime_ms": 10,
                })
                .to_string(),
            );
            input.push('\n');
        }
        simulate_input(policy_name, budget, &input).await
    }

    async fn simulate_input(policy_name: EvictionPolicyName, budget: u64, input: &str) -> Summary {
        let config = EvictionPolicyConfig {
            policy_name,
            high_watermark_bytes: budget,
            ..Default::default()
        };
        let cache = Arc::new(Mutex::new(TVCache::new()));
        let handler = RequestHandler::new(cache.clone(), config.clone());
        replay(input.as_bytes(), &handler, &cache, &config)
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn lru_and_lfu_keep_different_entries() {
        let calls = ["a", "a", "a", "b", "c", "a"];
        let lru = simulate(EvictionPolicyName::Lru, 70, &calls).await;
        let lfu = simulate(EvictionPolicyName::Lfu, 70, &calls).await;
        assert_eq!((lru.hits, lru.misses, lru.tool_time_saved_ms), (2, 4, 20));
        assert_eq!((lfu.hits, lfu.misses, lfu.tool_time_saved_ms), (3, 3, 30));
        assert_eq!(lru.peak_cache_bytes, 70);
        assert_eq!(lfu.peak_cache_bytes, 70);
    }

    #[tokio::test]
    async fn lfu_breaks_frequency_ties_by_recency() {
        let summary = simulate(EvictionPolicyName::Lfu, 70, &["a", "b", "c", "b"]).await;
        assert_eq!(summary.hits, 1);
    }

    #[tokio::test]
    async fn oversized_value_does_not_evict_existing_entries() {
        let summary = simulate(EvictionPolicyName::Lru, 70, &["a", &"x".repeat(80), "a"]).await;
        assert_eq!(summary.hits, 1);
        assert_eq!(summary.rejected_inserts, 1);
        assert_eq!(summary.peak_cache_bytes, 35);
    }

    #[tokio::test]
    async fn cost_aware_counts_misses_after_rejecting_a_result() {
        let calls = r#"
            {"task_id":"sql","path":["a"],"value":"a","runtime_ms":10}
            {"task_id":"sql","path":["b"],"value":"b","runtime_ms":6}
            {"task_id":"sql","path":["b"],"value":"b","runtime_ms":6}
            {"task_id":"sql","path":["b"],"value":"b","runtime_ms":6}
        "#;
        let summary = simulate_input(EvictionPolicyName::CostAware, 35, calls).await;
        assert_eq!(
            (summary.hits, summary.misses, summary.rejected_inserts),
            (1, 3, 1)
        );
        assert_eq!(summary.tool_time_saved_ms, 6);
    }

    #[tokio::test]
    async fn cost_aware_keeps_a_parent_with_a_valuable_child() {
        let calls = r#"
            {"task_id":"terminal","path":["p"],"value":"p","runtime_ms":1}
            {"task_id":"terminal","path":["p","h"],"value":"h","runtime_ms":100}
            {"task_id":"terminal","path":["p","h"],"value":"h","runtime_ms":100}
            {"task_id":"terminal","path":["c"],"value":"c","runtime_ms":5}
            {"task_id":"terminal","path":["d"],"value":"d","runtime_ms":20}
            {"task_id":"terminal","path":["p","h"],"value":"h","runtime_ms":100}
        "#;
        let summary = simulate_input(EvictionPolicyName::CostAware, 105, calls).await;
        assert_eq!(
            (
                summary.hits,
                summary.rejected_inserts,
                summary.peak_cache_bytes
            ),
            (2, 0, 105)
        );
        let lfu = simulate_input(EvictionPolicyName::Lfu, 105, calls).await;
        assert_eq!(lfu.hits, 1);
    }

    #[tokio::test]
    async fn cost_aware_compares_combined_victim_benefit_before_evicting() {
        let calls = r#"
            {"task_id":"sql","path":["a"],"value":"a","runtime_ms":30}
            {"task_id":"sql","path":["b"],"value":"b","runtime_ms":30}
            {"task_id":"sql","path":["c"],"value":"cc","runtime_ms":50}
            {"task_id":"sql","path":["a"],"value":"a","runtime_ms":30}
            {"task_id":"sql","path":["b"],"value":"b","runtime_ms":30}
        "#;
        let summary = simulate_input(EvictionPolicyName::CostAware, 70, calls).await;
        assert_eq!(
            (
                summary.hits,
                summary.rejected_inserts,
                summary.peak_cache_bytes
            ),
            (2, 1, 70)
        );
    }

    #[tokio::test]
    async fn cost_aware_updates_ancestor_ranks_after_choosing_a_child() {
        let calls = r#"
            {"task_id":"terminal","path":["p"],"value":"p","runtime_ms":20}
            {"task_id":"terminal","path":["p","h"],"value":"h","runtime_ms":5}
            {"task_id":"terminal","path":["n"],"value":"123456789012345678901234567890123456","runtime_ms":26}
            {"task_id":"terminal","path":["n"],"value":"123456789012345678901234567890123456","runtime_ms":26}
        "#;
        let summary = simulate_input(EvictionPolicyName::CostAware, 70, calls).await;
        assert_eq!(
            (
                summary.hits,
                summary.rejected_inserts,
                summary.peak_cache_bytes
            ),
            (1, 0, 70)
        );
    }

    #[tokio::test]
    async fn cost_aware_can_cache_a_child_of_a_rejected_parent() {
        let calls = r#"
            {"task_id":"terminal","path":["a"],"value":"a","runtime_ms":40}
            {"task_id":"terminal","path":["p"],"value":"p","runtime_ms":5}
            {"task_id":"terminal","path":["p","h"],"value":"h","runtime_ms":100}
            {"task_id":"terminal","path":["p"],"value":null,"runtime_ms":5}
            {"task_id":"terminal","path":["p","h"],"value":"h","runtime_ms":100}
        "#;
        let summary = simulate_input(EvictionPolicyName::CostAware, 69, calls).await;
        assert_eq!(
            (
                summary.hits,
                summary.rejected_inserts,
                summary.peak_cache_bytes
            ),
            (1, 1, 69)
        );
    }
}
