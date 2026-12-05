use std::{
    cmp::Ordering,
    collections::{BTreeSet, HashMap, VecDeque},
    hash::{BuildHasher, Hash, Hasher, RandomState},
    num::NonZeroUsize,
};

use crate::{tcg::Node, types::CacheSnapshotObject};

use super::subtree;

#[derive(Debug, Default)]
pub(crate) struct RecentRequests {
    hasher: RandomState,
    requests: VecDeque<u64>,
    counts: HashMap<u64, usize>,
}

impl RecentRequests {
    fn fingerprint(&self, task_id: &str, path: &[impl AsRef<str>]) -> u64 {
        // Fixed-size keys keep the request history bounded even for long paths.
        // Fingerprints only influence rankings. Lookups still use the full path.
        let mut hasher = self.hasher.build_hasher();
        task_id.hash(&mut hasher);
        path.len().hash(&mut hasher);
        for key in path {
            key.as_ref().hash(&mut hasher);
        }
        hasher.finish()
    }

    pub(crate) fn record(&mut self, task_id: &str, path: &[String], window: NonZeroUsize) {
        let key = self.fingerprint(task_id, path);
        self.requests.push_back(key);
        *self.counts.entry(key).or_default() += 1;
        while self.requests.len() > window.get() {
            let oldest = self.requests.pop_front().unwrap();
            let count = self.counts.get_mut(&oldest).unwrap();
            *count -= 1;
            if *count == 0 {
                self.counts.remove(&oldest);
            }
        }
    }

    pub(crate) fn benefit(&self, task_id: &str, path: &[impl AsRef<str>], runtime: u32) -> u128 {
        let count = self.counts.get(&self.fingerprint(task_id, path));
        count.copied().unwrap_or(0) as u128 * u128::from(runtime.max(1))
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct Rank {
    benefit: u128,
    bytes: u64,
    last_access: u64,
    index: usize,
}

impl Rank {
    fn benefit_per_byte(self) -> f64 {
        self.benefit as f64 / self.bytes as f64
    }
}

impl Ord for Rank {
    fn cmp(&self, other: &Self) -> Ordering {
        self.benefit_per_byte()
            .total_cmp(&other.benefit_per_byte())
            .then_with(|| self.last_access.cmp(&other.last_access))
            .then_with(|| self.index.cmp(&other.index))
            .then_with(|| self.benefit.cmp(&other.benefit))
            .then_with(|| self.bytes.cmp(&other.bytes))
    }
}

impl PartialOrd for Rank {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct Candidate {
    rank: Rank,
    graph: usize,
    key: String,
    parent: Option<usize>,
    subtree_end: usize,
}

#[derive(Default)]
struct Planner {
    candidates: Vec<Candidate>,
    ranks: BTreeSet<Rank>,
}

impl Planner {
    fn collect<'a>(
        &mut self,
        node: &'a Node,
        graph: (usize, &str),
        history: &RecentRequests,
        path: &mut Vec<&'a str>,
        protected_path: &[String],
        parent: Option<usize>,
    ) -> (u128, u64) {
        let mut total_benefit = 0;
        let mut total_bytes = 0;
        let mut children: Vec<_> = node.children.iter().collect();
        children.sort_unstable_by_key(|(key, _)| *key);
        for (key, child) in children {
            path.push(key);
            let index = self.candidates.len();
            let mut rank = Rank {
                benefit: child
                    .value
                    .as_ref()
                    .map_or(0, |_| history.benefit(graph.1, path, child.runtime)),
                bytes: child.size_in_bytes,
                last_access: child.last_access,
                index,
            };
            // Preorder indices keep every descendant in one contiguous range.
            self.candidates.push(Candidate {
                rank,
                graph: graph.0,
                key: key.clone(),
                parent,
                subtree_end: 0,
            });
            let protected = protected_path.strip_prefix(std::slice::from_ref(key));
            let (child_benefit, child_bytes) = self.collect(
                child,
                graph,
                history,
                path,
                protected.unwrap_or_default(),
                Some(index),
            );
            rank.benefit += child_benefit;
            rank.bytes += child_bytes;
            let subtree_end = self.candidates.len();
            let candidate = &mut self.candidates[index];
            candidate.rank = rank;
            candidate.subtree_end = subtree_end;
            if protected.is_none() {
                self.ranks.insert(rank);
            }
            total_benefit += rank.benefit;
            total_bytes += rank.bytes;
            path.pop();
        }
        (total_benefit, total_bytes)
    }

    fn next_victim(&mut self) -> Option<Rank> {
        let victim = self.ranks.pop_first()?;
        let candidate = &self.candidates[victim.index];
        for child in &self.candidates[victim.index + 1..candidate.subtree_end] {
            self.ranks.remove(&child.rank);
        }
        // Each ancestor can still be chosen, with the remaining bytes and benefit.
        let mut current = candidate.parent;
        while let Some(index) = current {
            let ancestor = &mut self.candidates[index];
            if self.ranks.remove(&ancestor.rank) {
                ancestor.rank.benefit -= victim.benefit;
                ancestor.rank.bytes -= victim.bytes;
                self.ranks.insert(ancestor.rank);
            }
            current = ancestor.parent;
        }
        Some(victim)
    }

    fn path(&self, index: usize) -> Vec<String> {
        let mut path = Vec::new();
        let mut current = Some(index);
        while let Some(index) = current {
            let candidate = &self.candidates[index];
            path.push(candidate.key.clone());
            current = candidate.parent;
        }
        path.reverse();
        path
    }
}

// The caller holds the cache lock across planning, eviction, and insertion.
pub(crate) async fn admit_under_pressure(
    entries: &CacheSnapshotObject,
    history: &RecentRequests,
    incoming: (&str, &[String]),
    mut bytes_to_free: u64,
    incoming_benefit: u128,
) -> bool {
    if incoming_benefit == 0 {
        return false;
    }

    let mut planner = Planner::default();
    for (index, (task_id, graph)) in entries.iter().enumerate() {
        let graph = graph.lock().await;
        let protected_path = if task_id == incoming.0 {
            incoming.1
        } else {
            &[]
        };
        planner.collect(
            &graph.root,
            (index, task_id),
            history,
            &mut Vec::new(),
            protected_path,
            None,
        );
    }

    let mut victims = Vec::new();
    let mut benefit_lost = 0;
    while bytes_to_free > 0 {
        let Some(victim) = planner.next_victim() else {
            return false;
        };
        benefit_lost += victim.benefit;
        if benefit_lost >= incoming_benefit {
            return false;
        }
        bytes_to_free = bytes_to_free.saturating_sub(victim.bytes);
        victims.push(victim);
    }

    for victim in victims {
        let candidate = &planner.candidates[victim.index];
        let mut graph = entries[candidate.graph].1.lock().await;
        let removed = subtree::remove_at_path(&mut graph, &planner.path(victim.index));
        debug_assert_eq!(
            removed.map(|result| result.size_removed_in_bytes),
            Some(victim.bytes)
        );
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demand_ages_out_and_distinguishes_tasks() {
        let mut history = RecentRequests::default();
        let window = NonZeroUsize::new(2).unwrap();
        let path = ["query".to_owned()];
        history.record("first", &path, window);
        history.record("second", &path, window);
        assert_eq!(history.benefit("first", &["query"], 10), 10);

        history.record("second", &path, window);
        assert_eq!(history.benefit("first", &path, 10), 0);
        assert_eq!(history.benefit("second", &path, 0), 2);
        assert_eq!(history.counts.len(), 1);
    }
}
