use crate::{tcg::Node, types::CacheSharedObject, utils};

use super::{subtree, EvictionPolicyConfig, EvictionResult};

pub(super) fn rank(node: &Node) -> (u64, u64) {
    let hits = node.walk_subtcg(0, &mut |total, child| total + child.number_of_cache_hits);
    (hits, 0)
}

pub async fn enforce(cache: &CacheSharedObject, config: &EvictionPolicyConfig) -> EvictionResult {
    let entries = cache.lock().await.entries_snapshot();
    let mut result = subtree::expire(&entries, utils::current_utc_seconds()).await;

    if subtree::total_size(&entries).await > config.high_watermark_bytes {
        let cache = cache.lock().await;
        let entries = cache.entries_snapshot();
        let bytes_to_free = subtree::total_size(&entries)
            .await
            .saturating_sub(config.low_watermark_bytes.min(config.high_watermark_bytes));
        result.update(subtree::prune_to_fit(&entries, bytes_to_free, rank, None).await);
    }

    result
}
