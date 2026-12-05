use crate::{
    tcg::{Node, ToolCallGraph},
    types::CacheSnapshotObject,
};

use super::EvictionResult;

fn removed_subtree(node: &Node) -> EvictionResult {
    node.walk_subtcg(EvictionResult::default(), &mut |mut result, child| {
        result.nodes_removed += 1;
        result.size_removed_in_bytes += child.size_in_bytes;
        result.snapshot_bytes_removed += child.snapshot_bytes.unwrap_or_default();
        if let Some(id) = &child.sandbox_id {
            result.sandboxes_removed += 1;
            result.sandbox_ids_removed.push(id.clone());
        }
        result
    })
}

fn account_removal(graph: &mut ToolCallGraph, result: &EvictionResult) {
    graph.number_of_nodes -= result.nodes_removed;
    graph.number_of_sandboxes -= result.sandboxes_removed;
    graph.size_in_bytes -= result.size_removed_in_bytes;
    graph.snapshot_bytes -= result.snapshot_bytes_removed;
    // The deletion loop frees the sandbox after its last reference is released.
    graph.add_reclaimable_sandboxes(&result.sandbox_ids_removed);
}

pub(super) fn remove_at_path(graph: &mut ToolCallGraph, path: &[String]) -> Option<EvictionResult> {
    let (key, parents) = path.split_last()?;
    let parent = parents
        .iter()
        .try_fold(&mut graph.root, |node, key| node.children.get_mut(key))?;
    let removed = removed_subtree(&parent.children.remove(key)?);
    account_removal(graph, &removed);
    Some(removed)
}

fn prune_expired(node: &mut Node, now_seconds: u64, result: &mut EvictionResult) {
    node.children.retain(|_, child| {
        if child.ttl_present && child.inserted_at_seconds + u64::from(child.ttl) < now_seconds {
            result.update(removed_subtree(child));
            false
        } else {
            prune_expired(child, now_seconds, result);
            true
        }
    });
}

pub async fn expire(entries: &CacheSnapshotObject, now_seconds: u64) -> EvictionResult {
    let mut result = EvictionResult::default();
    for (_, graph) in entries {
        let mut graph = graph.lock().await;
        let mut removed = EvictionResult::default();
        prune_expired(&mut graph.root, now_seconds, &mut removed);
        account_removal(&mut graph, &removed);
        result.update(removed);
    }
    result
}

pub async fn total_size(entries: &CacheSnapshotObject) -> u64 {
    total_usage(entries).await.0
}

pub async fn total_usage(entries: &CacheSnapshotObject) -> (u64, u64) {
    let mut bytes = 0;
    let mut snapshot_bytes = 0;
    for (_, graph) in entries {
        let graph = graph.lock().await;
        bytes += graph.size_in_bytes;
        snapshot_bytes += graph.snapshot_bytes;
    }
    (bytes, snapshot_bytes)
}

fn collect_candidates(
    node: &Node,
    path: &mut Vec<String>,
    protected_path: &[String],
    rank: fn(&Node) -> (u64, u64),
    candidates: &mut Vec<((u64, u64), Vec<String>)>,
) {
    for (key, child) in &node.children {
        path.push(key.clone());
        if !protected_path.starts_with(path) {
            candidates.push((rank(child), path.clone()));
        }
        collect_candidates(child, path, protected_path, rank, candidates);
        path.pop();
    }
}

pub async fn prune_to_fit(
    entries: &CacheSnapshotObject,
    bytes_to_free: u64,
    rank: fn(&Node) -> (u64, u64),
    protected: Option<(&str, &[String])>,
) -> EvictionResult {
    let mut result = EvictionResult::default();
    if bytes_to_free == 0 {
        return result;
    }

    let mut candidates = Vec::new();
    for (index, (task_id, graph)) in entries.iter().enumerate() {
        let graph = graph.lock().await;
        let protected_path = protected
            .filter(|(protected_task, _)| *protected_task == task_id)
            .map_or(&[][..], |(_, path)| path);
        let mut paths = Vec::new();
        collect_candidates(
            &graph.root,
            &mut Vec::new(),
            protected_path,
            rank,
            &mut paths,
        );
        candidates.extend(paths.into_iter().map(|(score, path)| (score, index, path)));
    }

    candidates.sort_unstable_by(
        |(score, index, path), (other_score, other_index, other_path)| {
            (score, &entries[*index].0, path).cmp(&(
                other_score,
                &entries[*other_index].0,
                other_path,
            ))
        },
    );

    for (_, index, path) in candidates {
        let mut graph = entries[index].1.lock().await;
        if let Some(removed) = remove_at_path(&mut graph, &path) {
            result.update(removed);
            if result.size_removed_in_bytes >= bytes_to_free {
                break;
            }
        }
    }
    result
}
