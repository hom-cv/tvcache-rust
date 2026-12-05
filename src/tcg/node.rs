use serde::Serialize;
use std::collections::HashMap;
use std::mem::size_of;

#[derive(Clone, Debug, Default, Serialize)]
pub struct Node {
    pub children: HashMap<String, Node>,
    pub sandbox_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapshot_bytes: Option<u64>,
    pub value: Option<String>,
    pub runtime: u32, // milliseconds
    pub ttl_present: bool,
    pub ttl: u32, // seconds
    pub inserted_at_seconds: u64,
    pub number_of_cache_hits: u64,
    pub number_of_lpm_hits: u64,
    pub size_in_bytes: u64,
    #[serde(skip)]
    pub last_access: u64,
    #[serde(skip)]
    pub eviction_hits: u64,
}

impl Node {
    pub fn walk_subtcg<T, F>(&self, initial: T, f: &mut F) -> T
    where
        F: FnMut(T, &Node) -> T,
    {
        let mut acc = f(initial, self);

        for child in self.children.values() {
            acc = child.walk_subtcg(acc, f);
        }

        return acc;
    }

    pub fn update_size_in_bytes(&mut self, path_entry_size_in_bytes: usize) {
        self.size_in_bytes = Self::accounted_size(
            path_entry_size_in_bytes,
            self.value.as_deref(),
            self.sandbox_id.as_deref(),
        ) + self.snapshot_bytes.unwrap_or_default();
    }

    pub fn accounted_size(key_bytes: usize, value: Option<&str>, sandbox_id: Option<&str>) -> u64 {
        // Keep the existing metadata charge and add the snapshot payload separately.
        let metadata_bytes = 2 * size_of::<u32>() + size_of::<bool>() + 3 * size_of::<u64>();
        (key_bytes + value.map_or(0, str::len) + sandbox_id.map_or(0, str::len) + metadata_bytes)
            as u64
    }
}
