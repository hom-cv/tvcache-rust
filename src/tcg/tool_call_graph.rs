use crate::tcg::Node;
use crate::types::{SandboxCandidate, SandboxSnapshot};
use crate::utils;
use serde::Serialize;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};

// A logical clock orders accesses across task graphs without comparing wall times.
static ACCESS_SEQUENCE: AtomicU64 = AtomicU64::new(1);

pub struct InsertionSize {
    pub ancestor_bytes: u64,
    pub missing_ancestor_bytes: u64,
    pub previous_bytes: u64,
    pub entry_bytes: u64,
    pub had_value: bool,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct ToolCallGraph {
    pub root: Node,
    pub number_of_nodes: u32,
    pub number_of_sandboxes: u32,
    pub size_in_bytes: u64,
    pub snapshot_bytes: u64,
    // sandbox_id -> reference count; only positive counts are stored, an
    // absent entry means a count of zero.
    pub sandbox_references: BTreeMap<String, u32>,
    pub reclaimable_sandboxes: BTreeSet<String>, // Sandboxes marked for eviction (by the sandbox manager or the internal eviction loop) that are waiting to be handed to the deletion loop
    pub fork_cost_ema_ms: u32, // EMA of client-reported sandbox fork times for this task, in milliseconds, u32 is ok here because, it can store up to 4 million seconds which is > 40 days.
}

impl ToolCallGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insertion_size(
        &self,
        path: &[String],
        value: Option<&str>,
        sandbox: Option<&SandboxSnapshot>,
        allow_missing_ancestors: bool,
    ) -> Option<InsertionSize> {
        let (key, parents) = path.split_last()?;
        let mut parent = Some(&self.root);
        let mut ancestor_bytes = 0;
        let mut missing_ancestor_bytes = 0;
        for component in parents {
            parent = parent.and_then(|node| node.children.get(component));
            match parent {
                Some(node) => ancestor_bytes += node.size_in_bytes,
                None if allow_missing_ancestors => {
                    missing_ancestor_bytes += Node::accounted_size(component.len(), None, None);
                }
                None => return None,
            }
        }

        let existing = parent.and_then(|node| node.children.get(key));
        let existing_value = existing.and_then(|node| node.value.as_deref());
        let (sandbox_id, snapshot_bytes) = match existing {
            Some(node) if node.sandbox_id.is_some() => {
                (node.sandbox_id.as_deref(), node.snapshot_bytes)
            }
            _ => sandbox.map_or((None, None), |sandbox| {
                (Some(sandbox.id.as_str()), sandbox.size_bytes)
            }),
        };
        Some(InsertionSize {
            ancestor_bytes,
            missing_ancestor_bytes,
            previous_bytes: existing.map_or(0, |node| node.size_in_bytes),
            entry_bytes: Node::accounted_size(key.len(), value.or(existing_value), sandbox_id)
                .checked_add(snapshot_bytes.unwrap_or_default())?,
            had_value: existing_value.is_some(),
        })
    }

    pub fn insert(
        &mut self,
        path: Vec<String>,
        value: Option<String>,
        sandbox: Option<SandboxSnapshot>,
        runtime: u32,
        ttl: Option<u32>,
        ttl_exists: bool,
        allow_missing_ancestors: bool,
    ) -> (bool, bool) {
        let Some(size) = self.insertion_size(
            &path,
            value.as_deref(),
            sandbox.as_ref(),
            allow_missing_ancestors,
        ) else {
            return (false, false);
        };
        if (self.size_in_bytes - size.previous_bytes)
            .checked_add(size.entry_bytes)
            .and_then(|bytes| bytes.checked_add(size.missing_ancestor_bytes))
            .is_none()
        {
            return (false, false);
        }

        let last_idx = path.len() - 1;
        let mut curr: &mut Node = &mut self.root;

        for (idx, p) in path.into_iter().enumerate() {
            if idx < last_idx {
                let key_bytes = p.len();
                curr = match curr.children.entry(p) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) if allow_missing_ancestors => {
                        // The insertion size check has already accounted for this path node.
                        let size_in_bytes = Node::accounted_size(key_bytes, None, None);
                        self.number_of_nodes += 1;
                        self.size_in_bytes += size_in_bytes;
                        entry.insert(Node {
                            size_in_bytes,
                            last_access: ACCESS_SEQUENCE.fetch_add(1, Ordering::Relaxed),
                            ..Node::default()
                        })
                    }
                    Entry::Vacant(_) => return (false, false),
                };
            } else {
                let path_entry_size_in_bytes = p.len();
                let mut sandbox_id_consumed = false;

                let (new_node, old_size_in_bytes, is_new_node) = match curr.children.entry(p) {
                    Entry::Occupied(entry) => {
                        let node = entry.into_mut();
                        let old_size_in_bytes = node.size_in_bytes;

                        (node, old_size_in_bytes, false)
                    }
                    Entry::Vacant(entry) => {
                        self.number_of_nodes += 1;

                        (entry.insert(Node::default()), 0, true)
                    }
                };

                // Merge semantics: absent fields leave existing node state
                // untouched, so an insert with only sandbox cannot destroy a cached
                // value or clear a TTL. New nodes start from Node::default(),
                // so the same code will fully initialize them.
                if is_new_node || value.is_some() {
                    new_node.inserted_at_seconds = utils::current_utc_seconds();
                    new_node.value = value;
                    new_node.runtime = runtime;
                }

                if ttl_exists {
                    new_node.ttl_present = true;

                    if let Some(ttl) = ttl {
                        new_node.ttl = ttl;
                    }
                }

                if let Some(sandbox) = sandbox.filter(|_| new_node.sandbox_id.is_none()) {
                    new_node.sandbox_id = Some(sandbox.id);
                    new_node.snapshot_bytes = sandbox.size_bytes;
                    self.snapshot_bytes += sandbox.size_bytes.unwrap_or_default();
                    self.number_of_sandboxes += 1;
                    sandbox_id_consumed = true;
                }

                new_node.last_access = ACCESS_SEQUENCE.fetch_add(1, Ordering::Relaxed);

                new_node.update_size_in_bytes(path_entry_size_in_bytes);
                self.size_in_bytes =
                    self.size_in_bytes - old_size_in_bytes + new_node.size_in_bytes;

                return (true, sandbox_id_consumed);
            }
        }

        (false, false)
    }

    pub fn find(
        &mut self,
        path: Vec<String>,
    ) -> (Option<String>, (Option<Vec<String>>, Option<String>)) {
        // this function tries to find the exact path in the tcg and return the value of the last node or return the longest prefix match with a sandbox id

        let mut curr = &mut self.root;
        let mut curr_path: Vec<String> = Vec::new();
        let mut sandbox_path: Option<Vec<String>> = None;
        let mut sandbox_id: Option<String> = None;
        let mut value_of_path: Option<String> = None;
        let path_len = path.len();

        // if let Some(id) = &curr.sandbox_id {
        //     sandbox_id = Some(id.clone());
        // } // No need to store root's sandbox id

        for p in path {
            if let Some(next) = curr.children.get_mut(&p) {
                curr_path.push(p);
                curr = next;

                if let Some(id) = &curr.sandbox_id {
                    sandbox_id = Some(id.clone());
                    sandbox_path = Some(curr_path.clone());
                }

                if curr_path.len() == path_len {
                    value_of_path = curr.value.clone();
                    if value_of_path.is_some() {
                        curr.number_of_cache_hits += 1;
                        curr.eviction_hits += 1;
                        curr.last_access = ACCESS_SEQUENCE.fetch_add(1, Ordering::Relaxed);
                    }
                }
            } else {
                // The path has diverged from the tcg, so return what you have seen so far, if value is found, return it
                break;
            }
        }

        if value_of_path.is_none() && sandbox_id.is_some() {
            let mut sandbox_node = &mut self.root;

            for p in sandbox_path.as_ref().expect("Sandbox path is invalid") {
                sandbox_node = sandbox_node
                    .children
                    .get_mut(p)
                    .expect("The LPM path that should be valid is empty now");
            }

            // if we start seeing errors here, lets add more logs and reproduce it.

            sandbox_node.number_of_lpm_hits += 1;
            sandbox_node.eviction_hits += 1;
            sandbox_node.last_access = ACCESS_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        }

        return (value_of_path, (sandbox_path, sandbox_id));
    }

    pub fn collect_sandbox_candidates(&self, task_id: &str) -> Vec<SandboxCandidate> {
        let mut candidates = Vec::new();
        let mut current_path = Vec::new();

        collect_sandbox_candidates_recursive(
            task_id,
            &self.root,
            &mut current_path,
            &mut candidates,
        );

        candidates
    }

    pub fn increment_sandbox_reference(&mut self, sandbox_id: &str) -> u32 {
        let reference_count = self
            .sandbox_references
            .entry(sandbox_id.to_string())
            .or_insert(0);
        *reference_count += 1;
        *reference_count
    }

    pub fn decrement_sandbox_reference(&mut self, sandbox_id: &str) -> u32 {
        let Some(reference_count) = self.sandbox_references.get_mut(sandbox_id) else {
            return 0;
        };

        *reference_count -= 1;

        if *reference_count == 0 {
            self.sandbox_references.remove(sandbox_id);
            return 0;
        }

        *reference_count
    }

    pub fn add_reclaimable_sandboxes(&mut self, sandbox_ids: &[String]) {
        for sandbox_id in sandbox_ids {
            self.reclaimable_sandboxes.insert(sandbox_id.clone());
        }
    }

    pub fn mark_sandbox_evicted(&mut self, sandbox_path: &[String], sandbox_id: &str) {
        // Always record the victim, even if the node is gone or mismatched,
        // so the id flows back to the deletion loop through drain instead of leaking.
        self.reclaimable_sandboxes.insert(sandbox_id.to_string());

        let mut curr: &mut Node = &mut self.root;

        for p in sandbox_path {
            if let Some(next) = curr.children.get_mut(p) {
                curr = next;
            } else {
                // Node already removed (this can happen by TTL eviction or TCG size based eviction that runs in the background).
                return;
            }
        }

        // as_deref turns Option<String> into Option<&str> for an allocation-free compare.
        if sandbox_path.is_empty() || curr.sandbox_id.as_deref() != Some(sandbox_id) {
            return;
        }

        curr.sandbox_id = None;
        self.snapshot_bytes -= curr.snapshot_bytes.take().unwrap_or_default();
        self.number_of_sandboxes -= 1;

        let path_entry_size_in_bytes = sandbox_path.last().map_or(0, |path_entry| path_entry.len());

        let old_size_in_bytes = curr.size_in_bytes;

        curr.update_size_in_bytes(path_entry_size_in_bytes);

        self.size_in_bytes = self.size_in_bytes - old_size_in_bytes + curr.size_in_bytes;
    }

    pub fn drain_reclaimable_sandboxes(&mut self) -> Vec<String> {
        // Victims still referenced by a rollout stay in the set for a later drain.
        let sandbox_references = &self.sandbox_references;
        let mut ready = Vec::new();

        self.reclaimable_sandboxes.retain(|sandbox_id| {
            if sandbox_references.contains_key(sandbox_id) {
                true
            } else {
                ready.push(sandbox_id.clone());
                false
            }
        });

        ready
    }

    pub fn record_fork_cost(&mut self, sample_ms: u32) -> u32 {
        // Integer EMA with alpha = 0.3; the first sample seeds it. u64
        // intermediate so 7 * ema cannot overflow u32.
        // EMA means exponential moving average.
        if self.fork_cost_ema_ms == 0 {
            self.fork_cost_ema_ms = sample_ms;
        } else {
            self.fork_cost_ema_ms =
                ((7 * self.fork_cost_ema_ms as u64 + 3 * sample_ms as u64) / 10) as u32;
        }

        self.fork_cost_ema_ms
    }
}

fn collect_sandbox_candidates_recursive(
    task_id: &str,
    node: &Node,
    current_path: &mut Vec<String>,
    candidates: &mut Vec<SandboxCandidate>,
) {
    if let Some(sandbox_id) = &node.sandbox_id {
        candidates.push(SandboxCandidate {
            task_id: task_id.to_string(),
            sandbox_path: current_path.clone(),
            sandbox_id: sandbox_id.clone(),
            score: node.number_of_lpm_hits,
        });
    }

    for (path_entry, child) in &node.children {
        current_path.push(path_entry.clone());
        collect_sandbox_candidates_recursive(task_id, child, current_path, candidates);
        current_path.pop();
    }
}
