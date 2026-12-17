// This code is a Qiskit project.
//
// (C) Copyright IBM 2026.
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

//! The Bonsai algorithm: growing a ternary tree from a hardware coupling graph.

use std::collections::VecDeque;

use super::SearchError;
use crate::mappers::ternary_tree::{MAX_NODES, NodeId, PauliLabel, TernaryTree};

/// Returns the order in which a node's links are handed out to its children, once the links on the
/// all-`Z` path have been assigned.
///
/// These are the two labelings of Ref. 1: homogeneous localization (`X`, then `Y`, then `Z`) and
/// heterogeneous localization (`Z`, then `X`, then `Y`).
fn label_order(heterogeneous: bool) -> [PauliLabel; 3] {
    if heterogeneous {
        [PauliLabel::Z, PauliLabel::X, PauliLabel::Y]
    } else {
        [PauliLabel::X, PauliLabel::Y, PauliLabel::Z]
    }
}

/// Grows a ternary tree from a coupling graph, following the Bonsai algorithm of Ref. 1.
///
/// `edges` is an undirected edge list on `num_nodes` vertices. Duplicates, reversed pairs and
/// self-loops are ignored, so a *directed* edge list (such as the one a Qiskit `CouplingMap` reports,
/// which lists both directions of every connection) may be passed as-is.
///
/// `root` is the node to root the tree at. `None` picks the node of least eccentricity (the one
/// whose longest shortest-path to any other node is smallest). That minimizes the depth of a
/// breadth-first tree when no node runs out of links; with the three-children budget and virtual
/// edges it only tends to, so another root can occasionally give a lower Pauli weight.
///
/// `heterogeneous` selects which of Ref. 1's two labelings hands out the links that are not on the
/// all-`Z` path (see below): `false` for homogeneous localization (`X`, then `Y`, then `Z`), `true`
/// for heterogeneous localization (`Z`, then `X`, then `Y`). The choice changes which Pauli strings
/// the encoding produces, not the shape of the tree. Ref. 1 finds heterogeneous localization fully
/// localizes more operators on a heavy-hex graph, at the cost of strongly delocalizing a few, and
/// leaves the choice to the application.
///
/// # What it returns
///
/// The tree, and the **virtual edges** it had to use: tree edges that are *not* edges of the
/// coupling graph, in the order they were attached and each with its lower endpoint first. Each of
/// those costs SWAP gates to realize on hardware, and they are the algorithm's only cost that is
/// invisible in [`TernaryTree::max_weight`], so a caller comparing two trees needs to see them. An
/// empty list means the tree is a genuine spanning tree of the graph.
///
/// # The algorithm
///
/// Breadth-first from the root, giving each node up to three of its not-yet-used neighbors as
/// children. When the breadth-first growth stalls but unspanned nodes remain, the unspanned node
/// nearest to a node that still has a free link is attached to the nearest such node, via a virtual
/// edge, since the two need not be physically connected. Growth then resumes breadth-first from the
/// attached node, so its own real edges are used before another virtual one. All distances are
/// distances in the coupling graph.
///
/// The links are labeled once the tree is complete (Ref. 1, Algorithm 4). Every link on the path
/// from the root to the deepest node is labeled `Z`, which minimizes the average delocalization of
/// the modes' occupations. The remaining links of each node are then labeled in the order of the
/// chosen localization strategy, skipping `Z` where the path already uses it.
///
/// # Free choices
///
/// Ref. 1 leaves several decisions open, and makes the second and fourth below *at random*.
/// Randomness would make the output irreproducible, so each is pinned here instead. These are this
/// implementation's choices, not the paper's:
///
/// * the root, when eccentricity ties: the lowest index;
/// * which three neighbors to keep, when more than three are available: the lowest indices. (On
///   heavy-hex graphs no node has more than three neighbors, so this never arises there.)
/// * which unspanned node to attach next: the one nearest to a node with a free link, ties by lowest
///   index. Ref. 1 attaches every remaining node in an unspecified order and does not resume the
///   breadth-first growth from it;
/// * where to attach it: the nearest node with a free link, ties by lowest index;
/// * which node is the deepest, when several tie: the lowest index;
/// * the order in which a node's other links are labeled: its children in the order they were
///   attached.
///
/// # References
///
/// 1. A. Miller, Z. Zimborás, S. Knecht, S. Maniscalco and G. García-Pérez, *Bonsai algorithm: grow
///    your own fermion-to-qubit mappings*, PRX Quantum **4**, 030314 (2023),
///    [arXiv:2212.09731](https://arxiv.org/abs/2212.09731).
pub fn bonsai_tree(
    num_nodes: u32,
    edges: &[(u32, u32)],
    root: Option<NodeId>,
    heterogeneous: bool,
) -> Result<(TernaryTree, Vec<(u32, u32)>), SearchError> {
    if num_nodes == 0 {
        return Err(SearchError::EmptyGraph);
    }
    if num_nodes > MAX_NODES {
        return Err(SearchError::TooLarge {
            num_nodes,
            max: MAX_NODES,
        });
    }
    if let Some(root) = root
        && root >= num_nodes
    {
        return Err(SearchError::RootOutOfRange { root, num_nodes });
    }

    // Connectivity is a precondition of the algorithm, whether or not the caller named the root:
    // eccentricity is undefined across components, and no spanning tree exists. It is settled before
    // a root is chosen, since an isolated node would otherwise look like the best root.
    let from = root.unwrap_or(0);
    // A node count far beyond what the edges can reach, such as a mistyped one, is rejected before
    // anything per node is allocated: the edges touch at most `2 m` nodes besides `from`.
    if edges.len().saturating_mul(2).saturating_add(1) < num_nodes as usize {
        let node = first_untouched_node(num_nodes, edges, from)?;
        return Err(SearchError::GraphDisconnected { node, from });
    }
    let adjacency = build_adjacency(num_nodes, edges)?;
    let n = num_nodes as usize;
    if let Some(node) = distances_from(&adjacency, from)
        .iter()
        .position(|&distance| distance == UNREACHABLE)
    {
        return Err(SearchError::GraphDisconnected {
            node: node as u32,
            from,
        });
    }
    // Every distance below is one in the coupling graph, by breadth-first search over `adjacency`,
    // so memory stays linear in the size of the graph. Choosing the root takes one search per node.
    let root = root.unwrap_or_else(|| {
        (0..num_nodes)
            .map(|node| {
                let eccentricity = distances_from(&adjacency, node)
                    .into_iter()
                    .max()
                    .expect("num_nodes >= 1");
                (eccentricity, node)
            })
            .min()
            .expect("num_nodes >= 1")
            .1
    });

    // Grow the tree's shape: each node's parent, and its children in the order they were attached.
    let mut parent: Vec<Option<NodeId>> = vec![None; n];
    let mut children: Vec<Vec<NodeId>> = vec![Vec::new(); n];
    let mut spanned = vec![false; n];
    spanned[root as usize] = true;
    let mut num_spanned = 1u32;
    let mut virtual_edges = Vec::new();

    let mut queue = VecDeque::from([root]);
    loop {
        // Grow along real edges wherever possible. `adjacency` is sorted, which is also the pinned
        // "lowest indices first" rule when a node has more than three free neighbors.
        while let Some(node) = queue.pop_front() {
            for &neighbor in &adjacency[node as usize] {
                if children[node as usize].len() >= 3 {
                    break;
                }
                // A node may have been spanned by an earlier sibling in this same loop.
                if !spanned[neighbor as usize] {
                    spanned[neighbor as usize] = true;
                    parent[neighbor as usize] = Some(node);
                    children[node as usize].push(neighbor);
                    num_spanned += 1;
                    queue.push_back(neighbor);
                }
            }
        }
        if num_spanned == num_nodes {
            break;
        }

        // Some node could not be reached within the three-children budget, so attach it through a
        // virtual edge: an edge of the tree that the hardware does not provide, paid for in SWAPs.
        //
        // Both endpoints are chosen deterministically, to keep the virtual edge short: the unspanned
        // node nearest to any node that still has a free link, and among those nodes the one nearest
        // to it. Both ties go to the lowest index. The graph is connected, so every distance is
        // finite. One search from all hosts at once supplies both, in time and memory linear in the
        // size of the graph.
        let hosts = (0..num_nodes)
            .filter(|&node| spanned[node as usize] && children[node as usize].len() < 3)
            .collect::<Vec<_>>();
        debug_assert!(
            !hosts.is_empty(),
            "k spanned nodes have 3k child links and use only k - 1 of them"
        );
        let nearest = nearest_hosts(&adjacency, &hosts);
        let (_, orphan, host) = (0..num_nodes)
            .filter(|&node| !spanned[node as usize])
            .map(|node| {
                let (distance, host) = nearest[node as usize];
                (distance, node, host)
            })
            .min()
            .expect("num_spanned < num_nodes, so a node is unspanned");

        spanned[orphan as usize] = true;
        parent[orphan as usize] = Some(host);
        children[host as usize].push(orphan);
        num_spanned += 1;
        virtual_edges.push((host.min(orphan), host.max(orphan)));
        queue.push_back(orphan);
    }

    let spec = label(root, &parent, &children, heterogeneous);
    let tree = TernaryTree::try_new(&spec)
        .expect("a spanning tree within the three-children budget is valid");
    Ok((tree, virtual_edges))
}

/// Labels the links of a grown tree, following Ref. 1, Algorithm 4.
///
/// The path from `root` to the deepest node (ties by lowest index) is labeled `Z` throughout. Every
/// other link takes the first label in [`label_order`] that its parent has not yet used, in the order
/// the children were attached.
fn label(
    root: NodeId,
    parent: &[Option<NodeId>],
    children: &[Vec<NodeId>],
    heterogeneous: bool,
) -> Vec<Option<(NodeId, PauliLabel)>> {
    let n = parent.len();

    // Depths, breadth-first from the root.
    let mut depth = vec![0u32; n];
    let mut queue = VecDeque::from([root]);
    while let Some(node) = queue.pop_front() {
        for &child in &children[node as usize] {
            depth[child as usize] = depth[node as usize] + 1;
            queue.push_back(child);
        }
    }
    let deepest = (0..n as NodeId)
        .max_by(|&a, &b| depth[a as usize].cmp(&depth[b as usize]).then(b.cmp(&a)))
        .expect("the tree has at least one node");

    // The nodes on the all-`Z` path, excluding the root, which has no link from above.
    let mut on_path = vec![false; n];
    let mut node = deepest;
    while let Some(up) = parent[node as usize] {
        on_path[node as usize] = true;
        node = up;
    }

    let order = label_order(heterogeneous);
    let mut spec: Vec<Option<(NodeId, PauliLabel)>> = vec![None; n];
    for (host, host_children) in children.iter().enumerate() {
        let mut used = host_children
            .iter()
            .any(|&child| on_path[child as usize])
            .then_some(PauliLabel::Z)
            .into_iter()
            .collect::<Vec<_>>();
        for &child in host_children {
            let label = if on_path[child as usize] {
                PauliLabel::Z
            } else {
                let label = order
                    .into_iter()
                    .find(|label| !used.contains(label))
                    .expect("a node has at most three children, so a label is always left");
                used.push(label);
                label
            };
            spec[child as usize] = Some((host as NodeId, label));
        }
    }
    spec
}

/// Builds the adjacency lists of an undirected graph from an edge list, ignoring duplicates and
/// self-loops, with every list sorted by index.
fn build_adjacency(num_nodes: u32, edges: &[(u32, u32)]) -> Result<Vec<Vec<u32>>, SearchError> {
    let mut adjacency: Vec<Vec<u32>> = vec![Vec::new(); num_nodes as usize];
    for &(left, right) in edges {
        if left >= num_nodes || right >= num_nodes {
            return Err(SearchError::EdgeOutOfRange {
                left,
                right,
                num_nodes,
            });
        }
        if left != right {
            adjacency[left as usize].push(right);
            adjacency[right as usize].push(left);
        }
    }
    // A `CouplingMap` is directed and reports both directions, so deduplicate: counting a neighbor
    // twice would consume two of a node's three links for one physical connection.
    for neighbors in &mut adjacency {
        neighbors.sort_unstable();
        neighbors.dedup();
    }
    Ok(adjacency)
}

/// Returns the lowest node other than `from` that no edge touches, which is therefore unreachable
/// from `from`, using memory linear in the number of edges rather than of nodes.
///
/// The caller guarantees `2 * edges.len() + 1 < num_nodes`, so such a node exists. An edge out of
/// range is reported as in [`build_adjacency`].
fn first_untouched_node(
    num_nodes: u32,
    edges: &[(u32, u32)],
    from: u32,
) -> Result<u32, SearchError> {
    let mut touched = Vec::with_capacity(2 * edges.len() + 1);
    for &(left, right) in edges {
        if left >= num_nodes || right >= num_nodes {
            return Err(SearchError::EdgeOutOfRange {
                left,
                right,
                num_nodes,
            });
        }
        touched.extend([left, right]);
    }
    touched.push(from);
    touched.sort_unstable();
    touched.dedup();
    // The first gap in the sorted, deduplicated list, or the node just past its end.
    Ok(touched
        .iter()
        .zip(0..)
        .find(|&(&node, index)| node != index)
        .map_or(touched.len() as u32, |(_, index)| index))
}

/// The distance [`distances_from`] reports for a node in another component.
const UNREACHABLE: u32 = u32::MAX;

/// Returns the distance from `source` to every node, by breadth-first search, with
/// [`UNREACHABLE`] for the nodes it cannot reach.
fn distances_from(adjacency: &[Vec<u32>], source: u32) -> Vec<u32> {
    let mut distances = vec![UNREACHABLE; adjacency.len()];
    distances[source as usize] = 0;
    let mut queue = VecDeque::from([source]);
    while let Some(node) = queue.pop_front() {
        let next = distances[node as usize] + 1;
        for &neighbor in &adjacency[node as usize] {
            if distances[neighbor as usize] == UNREACHABLE {
                distances[neighbor as usize] = next;
                queue.push_back(neighbor);
            }
        }
    }
    distances
}

/// Returns, for every node, its distance to the nearest of `hosts` and the lowest-index host at
/// that distance, by one breadth-first search from all hosts at once.
///
/// The search runs layer by layer, so every node is first reached from the layer just before its
/// own, and the lowest host among all of those parents is the lowest host at its distance.
fn nearest_hosts(adjacency: &[Vec<u32>], hosts: &[u32]) -> Vec<(u32, u32)> {
    let mut nearest = vec![(UNREACHABLE, UNREACHABLE); adjacency.len()];
    for &host in hosts {
        nearest[host as usize] = (0, host);
    }
    let mut layer = hosts.to_vec();
    let mut distance = 0;
    while !layer.is_empty() {
        distance += 1;
        let mut next = Vec::new();
        for &node in &layer {
            let host = nearest[node as usize].1;
            for &neighbor in &adjacency[node as usize] {
                let entry = &mut nearest[neighbor as usize];
                if entry.0 == UNREACHABLE {
                    *entry = (distance, host);
                    next.push(neighbor);
                } else if entry.0 == distance && host < entry.1 {
                    entry.1 = host;
                }
            }
        }
        layer = next;
    }
    nearest
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mappers::ternary_tree::Slot;
    use crate::mappers::ternary_tree::encoding::{ModeMap, TernaryTreeEncoding};

    /// A path graph on `n` nodes: `0-1-2-...-(n-1)`.
    fn path(n: u32) -> Vec<(u32, u32)> {
        (0..n.saturating_sub(1)).map(|i| (i, i + 1)).collect()
    }

    /// A star with `leaves` leaves, centered on node 0.
    fn star(leaves: u32) -> Vec<(u32, u32)> {
        (1..=leaves).map(|i| (0, i)).collect()
    }

    /// The 19-node heavy-hex graph, exactly as `rustworkx.generators.heavy_hex_graph(3)` produces
    /// it. Transcribed as a literal so the tests need no graph library.
    const HEAVY_HEX_3: [(u32, u32); 20] = [
        (0, 9),
        (0, 13),
        (1, 13),
        (1, 14),
        (2, 14),
        (3, 9),
        (3, 15),
        (4, 15),
        (4, 16),
        (5, 12),
        (5, 16),
        (6, 17),
        (7, 17),
        (7, 18),
        (8, 12),
        (8, 18),
        (10, 14),
        (10, 16),
        (11, 15),
        (11, 17),
    ];

    /// The number of children of `node`.
    fn num_children(tree: &TernaryTree, node: NodeId) -> usize {
        PauliLabel::iter()
            .filter(|&label| matches!(tree.child_of(node, label), Slot::Edge(_)))
            .count()
    }

    /// The Pauli weight of the number operator of each mode, i.e. of `gamma_2u gamma_2u+1`.
    ///
    /// One more than the delocalization `D_u` of Ref. 1: a fully localized mode has weight 1.
    fn number_operator_weights(tree: &TernaryTree) -> Vec<usize> {
        let encoding = TernaryTreeEncoding::new(tree, &ModeMap::Identity).unwrap();
        (0..tree.num_nodes())
            .map(|mode| {
                let (labels_a, qubits_a) = encoding.majorana_image(2 * mode);
                let (labels_b, qubits_b) = encoding.majorana_image(2 * mode + 1);
                let label_on = |labels: &[PauliLabel], qubits: &[u32], qubit: u32| {
                    qubits.iter().position(|&q| q == qubit).map(|i| labels[i])
                };
                (0..tree.num_nodes())
                    .filter(|&qubit| {
                        label_on(labels_a, qubits_a, qubit) != label_on(labels_b, qubits_b, qubit)
                    })
                    .count()
            })
            .collect()
    }

    #[test]
    fn test_path_graph_gives_a_chain_rooted_at_the_center() {
        // A path has a unique spanning tree (itself), so the output is fully determined and this is
        // an exact oracle needing no external data.
        for n in [2u32, 3, 5, 6, 19] {
            let (tree, virtual_edges) = bonsai_tree(n, &path(n), None, false).unwrap();
            assert!(
                virtual_edges.is_empty(),
                "a path is its own spanning tree, so no virtual edges are needed (n={n})"
            );
            assert_eq!(tree.num_nodes(), n);
            assert_eq!(tree.num_legs(), 2 * n + 1);

            // The center of a path minimizes eccentricity; an even-length path ties, and the lowest
            // index wins.
            let expected_root = (n - 1) / 2;
            assert_eq!(tree.root(), expected_root, "root of a path on {n} nodes");

            // Every node has at most two children, since a path node has at most two neighbors.
            for node in 0..n {
                assert!(
                    num_children(&tree, node) <= 2,
                    "path node {node} should have at most 2 children"
                );
            }
        }
    }

    #[test]
    fn test_star_forces_virtual_edges() {
        // The center can take only three children, so a star with five leaves must attach two of them
        // through virtual edges. An exact count, again with no external data.
        let (tree, virtual_edges) = bonsai_tree(6, &star(5), None, false).unwrap();
        assert_eq!(tree.root(), 0, "the center minimizes eccentricity");
        assert_eq!(
            virtual_edges.len(),
            2,
            "5 leaves - 3 links = 2 virtual edges, got {virtual_edges:?}"
        );
        assert_eq!(tree.num_nodes(), 6);
        assert_eq!(tree.num_legs(), 13);

        // Every virtual edge must genuinely be absent from the graph.
        let real: std::collections::HashSet<(u32, u32)> = star(5).into_iter().collect();
        for edge in &virtual_edges {
            assert!(
                !real.contains(edge),
                "{edge:?} is a real edge, so it should not be reported as virtual"
            );
        }
    }

    #[test]
    fn test_virtual_edge_attaches_the_nearest_unspanned_node() {
        // Root 0 has four neighbors, 2..=5, and keeps 2, 3 and 4. Node 5 starts the chain 5-6-7-1,
        // whose far end has the lowest index. The node to attach is 5, two hops from the free links
        // of 2, 3 and 4, and the chain then grows from it along real edges. Attaching node 1 instead
        // would cost a five-hop virtual edge.
        let edges = [(0, 2), (0, 3), (0, 4), (0, 5), (5, 6), (6, 7), (7, 1)];
        let (tree, virtual_edges) = bonsai_tree(8, &edges, Some(0), false).unwrap();
        assert_eq!(virtual_edges, [(2, 5)]);
        assert_eq!(tree.parent_of(6).map(|(parent, _)| parent), Some(5));
        assert_eq!(tree.parent_of(1).map(|(parent, _)| parent), Some(7));
    }

    /// The tree's parents and virtual edges, grown by rescanning every unspanned node against every
    /// free host after each stall: the pinned rule spelled out directly, without the candidate heap.
    fn reference_shape(
        num_nodes: u32,
        edges: &[(u32, u32)],
        root: u32,
    ) -> (Vec<Option<u32>>, Vec<(u32, u32)>) {
        let adjacency = build_adjacency(num_nodes, edges).unwrap();
        let all_distances: Vec<Vec<u32>> = (0..num_nodes)
            .map(|node| distances_from(&adjacency, node))
            .collect();
        let n = num_nodes as usize;
        let mut parent = vec![None; n];
        let mut num_children = vec![0usize; n];
        let mut spanned = vec![false; n];
        spanned[root as usize] = true;
        let mut virtual_edges = Vec::new();
        let mut queue = VecDeque::from([root]);
        loop {
            while let Some(node) = queue.pop_front() {
                for &neighbor in &adjacency[node as usize] {
                    if num_children[node as usize] >= 3 {
                        break;
                    }
                    if !spanned[neighbor as usize] {
                        spanned[neighbor as usize] = true;
                        parent[neighbor as usize] = Some(node);
                        num_children[node as usize] += 1;
                        queue.push_back(neighbor);
                    }
                }
            }
            if spanned.iter().all(|&s| s) {
                return (parent, virtual_edges);
            }
            let mut best: Option<(u32, u32, u32)> = None;
            for orphan in (0..num_nodes).filter(|&u| !spanned[u as usize]) {
                for host in
                    (0..num_nodes).filter(|&h| spanned[h as usize] && num_children[h as usize] < 3)
                {
                    let key = (all_distances[host as usize][orphan as usize], orphan, host);
                    if best.is_none_or(|best| key < best) {
                        best = Some(key);
                    }
                }
            }
            let (_, orphan, host) = best.unwrap();
            spanned[orphan as usize] = true;
            parent[orphan as usize] = Some(host);
            num_children[host as usize] += 1;
            virtual_edges.push((host.min(orphan), host.max(orphan)));
            queue.push_back(orphan);
        }
    }

    #[test]
    fn test_candidate_heap_matches_the_direct_rule() {
        // Graphs that need many virtual edges, and in several waves: stars, stars of stars, and
        // pseudo-random dense graphs, each rooted where the algorithm itself roots it.
        let mut graphs: Vec<(u32, Vec<(u32, u32)>)> = vec![(9, star(8)), (30, star(29))];
        // Three stars whose centers form a path, so growth stalls, resumes and stalls again.
        let mut nested = vec![(0, 1), (1, 2)];
        for center in 0..3u32 {
            for leaf in 0..6u32 {
                nested.push((center, 3 + 6 * center + leaf));
            }
        }
        graphs.push((21, nested));
        let mut state: u64 = 0x5eed;
        for _ in 0..30 {
            let n = 6 + (state % 12) as u32;
            let mut edges = path(n);
            for a in 0..n {
                for b in (a + 1)..n {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    if (state >> 33).is_multiple_of(3) {
                        edges.push((a, b));
                    }
                }
            }
            graphs.push((n, edges));
        }
        for (num_nodes, edges) in graphs {
            let (tree, virtual_edges) = bonsai_tree(num_nodes, &edges, None, false).unwrap();
            let (parents, expected_virtual) = reference_shape(num_nodes, &edges, tree.root());
            assert_eq!(virtual_edges, expected_virtual, "n={num_nodes}");
            for node in 0..num_nodes {
                assert_eq!(
                    tree.parent_of(node).map(|(parent, _)| parent),
                    parents[node as usize],
                    "n={num_nodes} node={node}"
                );
            }
        }
    }

    #[test]
    fn test_disconnected_graph_is_reported_from_node_zero() {
        // Connectivity is checked before a root is chosen, so an isolated node is not mistaken for
        // the best root and the error names node 0 as the starting point.
        assert_eq!(
            bonsai_tree(4, &[(0, 1), (1, 2)], None, false),
            Err(SearchError::GraphDisconnected { node: 3, from: 0 })
        );
    }

    #[test]
    fn test_heavy_hex_graph_is_spanned_without_virtual_edges() {
        // Every node has degree at most 3, so the three-children budget is never binding and the
        // tree spans the graph exactly.
        let (tree, virtual_edges) = bonsai_tree(19, &HEAVY_HEX_3, None, false).unwrap();
        assert!(
            virtual_edges.is_empty(),
            "a degree-<=3 graph should be spanned exactly, got {virtual_edges:?}"
        );
        // Eccentricity 5 is attained at nodes 4, 15 and 16, so the lowest-index tie-break picks 4.
        assert_eq!(
            tree.root(),
            4,
            "min-eccentricity root of heavy_hex_graph(3)"
        );
        // Rooting at the min-eccentricity node bounds the depth by that eccentricity.
        assert_eq!(tree.max_weight(), 6);
    }

    #[test]
    fn test_path_to_the_deepest_node_is_all_z() {
        // Ref. 1, Algorithm 4: the links from the root to the deepest node are all `Z`, whatever
        // the localization strategy. So descending `Z` links from the root reaches the deepest
        // level, and the `Z` leg there is one of the heaviest legs.
        let graphs = [(7, path(7)), (6, star(5)), (19, HEAVY_HEX_3.to_vec())];
        for (num_nodes, edges) in graphs {
            for heterogeneous in [false, true] {
                let (tree, _) = bonsai_tree(num_nodes, &edges, None, heterogeneous).unwrap();
                let mut node = tree.root();
                let mut z_depth = 0;
                while let Slot::Edge(child) = tree.child_of(node, PauliLabel::Z) {
                    node = child;
                    z_depth += 1;
                }
                assert_eq!(
                    z_depth + 1,
                    tree.max_weight(),
                    "n={num_nodes} heterogeneous={heterogeneous}"
                );
            }
        }
    }

    #[test]
    fn test_localization_strategies_on_heavy_hex() {
        // Ref. 1, Fig. 6, on the smaller heavy-hex patch: heterogeneous localization spends more
        // links on `Z` and so fully localizes more modes (number operator of weight 1), while the
        // two strategies only redistribute the delocalization and leave its total unchanged.
        let (homogeneous, _) = bonsai_tree(19, &HEAVY_HEX_3, None, false).unwrap();
        let (heterogeneous, _) = bonsai_tree(19, &HEAVY_HEX_3, None, true).unwrap();
        let localized = |weights: &[usize]| weights.iter().filter(|&&w| w == 1).count();
        let homogeneous_weights = number_operator_weights(&homogeneous);
        let heterogeneous_weights = number_operator_weights(&heterogeneous);
        assert!(localized(&heterogeneous_weights) > localized(&homogeneous_weights));
        assert_eq!(
            homogeneous_weights.iter().sum::<usize>(),
            heterogeneous_weights.iter().sum::<usize>()
        );
    }

    #[test]
    fn test_edge_order_does_not_matter() {
        // Ref. 1 picks among neighbors at random; the pinned rules depend only on indices, so the
        // same graph given with its edges in another order and orientation grows the same tree.
        let edges = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];
        let shuffled: Vec<(u32, u32)> = edges.iter().rev().map(|&(a, b)| (b, a)).collect();
        assert_eq!(
            bonsai_tree(8, &edges, None, false).unwrap(),
            bonsai_tree(8, &shuffled, None, false).unwrap()
        );
    }

    #[test]
    fn test_large_disconnected_graph_is_rejected_cheaply() {
        // A typo easily names a huge node count. Far fewer edges than nodes cannot connect the
        // graph, so this is an error found from the edges alone, before anything per node is
        // allocated, and it names the first node no edge touches.
        assert_eq!(
            bonsai_tree(MAX_NODES, &[(0, 1), (3, 2)], None, false),
            Err(SearchError::GraphDisconnected { node: 4, from: 0 })
        );
        assert_eq!(
            bonsai_tree(MAX_NODES, &[(1, 2)], None, false),
            Err(SearchError::GraphDisconnected { node: 3, from: 0 })
        );
        // An edge out of range is still reported as such.
        assert_eq!(
            bonsai_tree(MAX_NODES, &[(0, u32::MAX)], None, false),
            Err(SearchError::EdgeOutOfRange {
                left: 0,
                right: u32::MAX,
                num_nodes: MAX_NODES
            })
        );
        // Beyond what a tree can hold at all.
        assert_eq!(
            bonsai_tree(MAX_NODES + 1, &[], None, false),
            Err(SearchError::TooLarge {
                num_nodes: MAX_NODES + 1,
                max: MAX_NODES
            })
        );
    }

    #[test]
    fn test_directed_and_duplicate_edges_are_ignored() {
        // A Qiskit `CouplingMap` reports both directions of every connection, so passing one straight
        // through must give the same tree as the deduplicated list. Counting a neighbor twice would
        // consume two of a node's three links for one physical connection.
        let undirected = path(6);
        let mut directed: Vec<(u32, u32)> = Vec::new();
        for &(a, b) in &undirected {
            directed.push((a, b));
            directed.push((b, a));
        }
        // ... and a redundant self-loop, which a caller might also supply.
        directed.push((3, 3));

        let plain = bonsai_tree(6, &undirected, None, false).unwrap();
        let doubled = bonsai_tree(6, &directed, None, false).unwrap();
        assert_eq!(plain, doubled);
    }

    #[test]
    fn test_labeling_changes_the_tree_but_not_its_shape() {
        let homogeneous = bonsai_tree(19, &HEAVY_HEX_3, None, false).unwrap().0;
        let heterogeneous = bonsai_tree(19, &HEAVY_HEX_3, None, true).unwrap().0;

        assert_ne!(homogeneous, heterogeneous, "the labels should differ");
        // Only the labels changed, so every node keeps its parent.
        for node in 0..19 {
            assert_eq!(
                homogeneous.parent_of(node).map(|(parent, _)| parent),
                heterogeneous.parent_of(node).map(|(parent, _)| parent)
            );
        }
    }

    #[test]
    fn test_explicit_root_is_honored() {
        let (tree, _) = bonsai_tree(7, &path(7), Some(0), false).unwrap();
        assert_eq!(tree.root(), 0);
        // Rooting a path at its end gives the worst possible depth, which is the point of the default.
        assert_eq!(tree.max_weight(), 7);
        let centered = bonsai_tree(7, &path(7), None, false).unwrap().0;
        assert!(centered.max_weight() < tree.max_weight());
    }

    #[test]
    fn test_rejects_bad_input() {
        assert_eq!(
            bonsai_tree(0, &[], None, false),
            Err(SearchError::EmptyGraph)
        );
        assert_eq!(
            bonsai_tree(3, &[(0, 9)], None, false),
            Err(SearchError::EdgeOutOfRange {
                left: 0,
                right: 9,
                num_nodes: 3
            })
        );
        assert!(matches!(
            bonsai_tree(4, &[(0, 1)], None, false),
            Err(SearchError::GraphDisconnected { .. })
        ));
        assert!(matches!(
            bonsai_tree(4, &[(0, 1)], Some(0), false),
            Err(SearchError::GraphDisconnected { from: 0, .. })
        ));
        assert_eq!(
            bonsai_tree(3, &path(3), Some(9), false),
            Err(SearchError::RootOutOfRange {
                root: 9,
                num_nodes: 3
            })
        );
    }

    #[test]
    fn test_single_node_graph() {
        let (tree, virtual_edges) = bonsai_tree(1, &[], None, false).unwrap();
        assert_eq!(tree.num_nodes(), 1);
        assert_eq!(tree.num_legs(), 3);
        assert!(virtual_edges.is_empty());
    }

    #[test]
    fn test_dense_graph_uses_only_three_links_per_node() {
        // On a complete graph every node has more than three neighbors, so the budget bites and
        // the pinned "lowest indices first" rule decides.
        let mut edges = Vec::new();
        for a in 0..8u32 {
            for b in (a + 1)..8u32 {
                edges.push((a, b));
            }
        }
        let (tree, virtual_edges) = bonsai_tree(8, &edges, None, false).unwrap();
        assert!(
            virtual_edges.is_empty(),
            "a complete graph needs no virtual edges"
        );
        // Rooted at 0 (all eccentricities are 1, so the lowest index wins), which keeps its three
        // lowest neighbors.
        assert_eq!(tree.root(), 0);
        for child in 1..=3 {
            assert_eq!(tree.parent_of(child).map(|(parent, _)| parent), Some(0));
        }
    }
}
