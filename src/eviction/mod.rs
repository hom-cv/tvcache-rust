pub(crate) mod cost_aware;
mod lfu;
mod lru;
pub(crate) mod subtree;
pub(crate) mod ttl_and_watermark;

use crate::tcg::Node;
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvictionPolicyName {
    None,
    TtlAndWatermark,
    Lru,
    Lfu,
    CostAware,
}

impl EvictionPolicyName {
    pub fn is_bounded(self) -> bool {
        self.bounded_rank().is_some() || self == Self::CostAware
    }

    pub fn bounded_rank(self) -> Option<fn(&Node) -> (u64, u64)> {
        match self {
            Self::Lru => Some(lru::rank),
            Self::Lfu => Some(lfu::rank),
            Self::TtlAndWatermark => Some(ttl_and_watermark::rank),
            Self::None | Self::CostAware => None,
        }
    }
}

impl std::str::FromStr for EvictionPolicyName {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "none" => Ok(Self::None),
            "ttl_and_watermark" => Ok(Self::TtlAndWatermark),
            "lru" => Ok(Self::Lru),
            "lfu" => Ok(Self::Lfu),
            "cost_aware" => Ok(Self::CostAware),
            _ => Err(format!(
                "unknown eviction policy {name:?}. Choose none, ttl_and_watermark, lru, lfu, or cost_aware"
            )),
        }
    }
}

impl std::fmt::Display for EvictionPolicyName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::None => "none",
            Self::TtlAndWatermark => "ttl_and_watermark",
            Self::Lru => "lru",
            Self::Lfu => "lfu",
            Self::CostAware => "cost_aware",
        })
    }
}

#[derive(Clone, Debug)]
pub struct EvictionPolicyConfig {
    pub policy_name: EvictionPolicyName,
    pub high_watermark_bytes: u64,
    pub low_watermark_bytes: u64,
    pub recent_request_window: NonZeroUsize,
}

impl Default for EvictionPolicyConfig {
    fn default() -> Self {
        Self {
            policy_name: EvictionPolicyName::TtlAndWatermark,
            high_watermark_bytes: 1024 * 1024 * 1024,
            low_watermark_bytes: 768 * 1024 * 1024,
            recent_request_window: NonZeroUsize::new(4096).unwrap(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct EvictionResult {
    pub nodes_removed: u32,
    pub sandboxes_removed: u32,
    pub size_removed_in_bytes: u64,
    pub snapshot_bytes_removed: u64,
    pub sandbox_ids_removed: Vec<String>,
}

impl EvictionResult {
    pub fn update(&mut self, other: EvictionResult) {
        self.nodes_removed += other.nodes_removed;
        self.sandboxes_removed += other.sandboxes_removed;
        self.size_removed_in_bytes += other.size_removed_in_bytes;
        self.snapshot_bytes_removed += other.snapshot_bytes_removed;
        self.sandbox_ids_removed.extend(other.sandbox_ids_removed);
    }
}
