use crate::tcg::Node;

pub(super) fn rank(node: &Node) -> (u64, u64) {
    (0, node.last_access)
}
