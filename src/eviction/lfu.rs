use crate::tcg::Node;

pub(super) fn rank(node: &Node) -> (u64, u64) {
    (node.eviction_hits, node.last_access)
}
