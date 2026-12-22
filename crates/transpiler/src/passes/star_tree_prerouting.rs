// This code is part of Qiskit.
//
// (C) Copyright IBM 2026
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use std::cmp::Reverse;

use hashbrown::{HashMap, HashSet};
use pyo3::prelude::*;
use rustworkx_core::petgraph::stable_graph::NodeIndex;
use rustworkx_core::petgraph::visit::EdgeRef;
use rustworkx_core::petgraph::{Direction, Incoming, Outgoing};
use rustworkx_core::shortest_path::distance_matrix;

use crate::neighbors::Neighbors;
use crate::target::Target;
use qiskit_circuit::bit::ShareableQubit;
use qiskit_circuit::dag_circuit::{DAGCircuit, DAGError, NodeType, PyDAGCircuit, Wire};
use qiskit_circuit::operations::{StandardGate, StandardInstruction};
use qiskit_circuit::packed_instruction::{PackedInstruction, PackedOperation};
use qiskit_circuit::{PhysicalQubit, Qubit};

/// How the multi-qubit instructions on a qubit use it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Unused,
    /// The control of every instruction, all of them CX.
    Control,
    /// The target of every instruction, all of them CX.
    CxTarget,
    Other,
}

/// CX gates that are consecutive on one center qubit.
struct Star {
    /// The CX gates in the order of the center wire.
    nodes: Vec<NodeIndex>,
    /// The center, then the leaf of each gate in `nodes`.
    qubits: Vec<Qubit>,
    /// Whether the center is the control of every gate, rather than the target.
    center_is_control: bool,
}

/// Find every star with more than `max_degree` leaves, none of which is used by another
/// multi-qubit instruction.
fn find_stars(dag: &DAGCircuit, max_degree: usize) -> Vec<Star> {
    // Dense tables indexed by qubit: one pass over the operations touches every used qubit.
    let mut count = vec![0usize; dag.num_qubits()];
    let mut role = vec![Role::Unused; dag.num_qubits()];
    let is_cx = |inst: &PackedInstruction| {
        inst.op.try_standard_gate() == Some(StandardGate::CX) && inst.label.is_none()
    };
    for (_, inst) in dag.op_nodes(false) {
        let qargs = dag.get_qargs(inst.qubits);
        if qargs.len() < 2 {
            continue;
        }
        for (i, qubit) in qargs.iter().enumerate() {
            let new = match (is_cx(inst), i) {
                (true, 0) => Role::Control,
                (true, _) => Role::CxTarget,
                (false, _) => Role::Other,
            };
            let old = &mut role[qubit.index()];
            *old = if *old == Role::Unused || *old == new {
                new
            } else {
                Role::Other
            };
            count[qubit.index()] += 1;
        }
    }

    let mut stars = Vec::new();
    for (center, (&num_leaves, &role)) in count.iter().zip(&role).enumerate() {
        // At least two leaves, so that no leaf is also a center.
        if num_leaves <= max_degree.max(1) || !matches!(role, Role::Control | Role::CxTarget) {
            continue;
        }
        let center = Qubit::new(center);
        let center_is_control = role == Role::Control;
        let mut star = Star {
            nodes: Vec::with_capacity(num_leaves),
            qubits: vec![center],
            center_is_control,
        };
        for node in dag.nodes_on_wire(Wire::Qubit(center)) {
            let NodeType::Operation(inst) = &dag[node] else {
                continue;
            };
            if !is_cx(inst) {
                if star.nodes.is_empty() {
                    continue;
                }
                break;
            }
            let leaf = dag.get_qargs(inst.qubits)[usize::from(center_is_control)];
            if count[leaf.index()] != 1 {
                break;
            }
            star.nodes.push(node);
            star.qubits.push(leaf);
        }
        // Any CX left over was separated from the others on the center wire.
        if star.nodes.len() == num_leaves {
            stars.push(star);
        }
    }
    stars
}

/// Whether the star can be contracted to one node without creating a cycle.
///
/// A cycle needs a path that leaves the star through the leaf of one gate and enters it again
/// through the leaf of a later gate, for example through a barrier or a clbit.  A node on the
/// center wire comes after the last gate of the star, so the search stops there.
fn can_contract(dag: &DAGCircuit, star: &Star) -> bool {
    let graph = dag.dag();
    let center = Wire::Qubit(star.qubits[0]);
    let leaf_edges = |node: NodeIndex, leaf: Qubit, direction: Direction| {
        graph
            .edges_directed(node, direction)
            .filter(move |edge| *edge.weight() == Wire::Qubit(leaf))
    };
    let gates = || star.nodes.iter().zip(&star.qubits[1..]);
    let entries: HashSet<NodeIndex> = gates()
        .skip(1)
        .flat_map(|(&node, &leaf)| leaf_edges(node, leaf, Incoming).map(|edge| edge.source()))
        .collect();
    let mut stack: Vec<NodeIndex> = gates()
        .take(star.nodes.len() - 1)
        .flat_map(|(&node, &leaf)| leaf_edges(node, leaf, Outgoing).map(|edge| edge.target()))
        .collect();
    let mut seen = HashSet::new();
    while let Some(node) = stack.pop() {
        if entries.contains(&node) {
            return false;
        }
        let on_center = || {
            graph
                .edges_directed(node, Incoming)
                .any(|edge| *edge.weight() == center)
        };
        if seen.insert(node) && !on_center() {
            stack.extend(graph.neighbors_directed(node, Outgoing));
        }
    }
    true
}

/// A breadth-first tree in the coupling graph.
///
/// `order[0]` is the root.  For `i > 0`, `parent[i] < i` is the position in `order` of the parent
/// of `order[i]`; `parent[0]` is unused.
struct Tree {
    order: Vec<PhysicalQubit>,
    parent: Vec<usize>,
}

/// The eccentricity of a qubit in the coupling graph, and the size of its component.
#[derive(Clone, Copy)]
struct Centrality {
    eccentricity: usize,
    component: usize,
}

fn centralities(neighbors: &Neighbors) -> Vec<Centrality> {
    distance_matrix(neighbors, usize::MAX, false, f64::NAN)
        .rows()
        .into_iter()
        .map(|row| {
            // Qubits in other components are at distance NaN.
            let distances = row.iter().copied().filter(|distance| !distance.is_nan());
            Centrality {
                eccentricity: distances.clone().fold(0.0, f64::max) as usize,
                component: distances.count(),
            }
        })
        .collect()
}

/// Search breadth first from `root` through the qubits that are not `used`, with neighbors in
/// sorted order, and stop at `width` qubits.  Also returns the depth of the tree.
///
/// The tree has fewer than `width` qubits if the component of `root` is too small.  `seen` is
/// scratch space, all `false` before and after the call.
fn breadth_first_tree(
    neighbors: &Neighbors,
    used: &[bool],
    seen: &mut [bool],
    root: PhysicalQubit,
    width: usize,
) -> (Tree, usize) {
    let mut tree = Tree {
        order: Vec::with_capacity(width),
        parent: Vec::with_capacity(width),
    };
    let mut depth = Vec::with_capacity(width);
    tree.order.push(root);
    tree.parent.push(0);
    depth.push(0);
    seen[root.index()] = true;
    let mut i = 0;
    while tree.order.len() < width && i < tree.order.len() {
        for &next in &neighbors[tree.order[i]] {
            if tree.order.len() == width {
                break;
            }
            if !used[next.index()] && !seen[next.index()] {
                seen[next.index()] = true;
                tree.order.push(next);
                tree.parent.push(i);
                depth.push(depth[i] + 1);
            }
        }
        i += 1;
    }
    for qubit in &tree.order {
        seen[qubit.index()] = false;
    }
    (tree, depth[depth.len() - 1])
}

/// A tree of `width` qubits that are not `used`, or `None` if no component of them has room.
///
/// With no qubit used, the root is the qubit of least eccentricity in the largest component.
/// Otherwise it is the unused qubit with the shallowest tree, which keeps later trees compact in
/// the space that the earlier ones leave.  The center of that space would need a search from
/// every unused qubit through its whole component.  Ties go to the lower eccentricity, then to
/// more unused neighbors, then to the lower index.
fn place_tree(
    neighbors: &Neighbors,
    centrality: &[Centrality],
    used: &[bool],
    width: usize,
) -> Option<Tree> {
    let mut seen = vec![false; used.len()];
    let degree = |qubit: PhysicalQubit| {
        neighbors[qubit]
            .iter()
            .filter(|next| !used[next.index()])
            .count()
    };
    let unused = (0..used.len() as u32)
        .map(PhysicalQubit::new)
        .filter(|qubit| !used[qubit.index()]);
    let root = if used.contains(&true) {
        // Each search stops at `width` qubits, so no component is searched in full.
        let (_, root) = unused
            .filter_map(|root| {
                let (tree, depth) = breadth_first_tree(neighbors, used, &mut seen, root, width);
                let key = (
                    depth,
                    centrality[root.index()].eccentricity,
                    Reverse(degree(root)),
                );
                (tree.order.len() == width).then_some((key, root))
            })
            .min()?;
        root
    } else {
        unused.min_by_key(|&qubit| {
            let Centrality {
                eccentricity,
                component,
            } = centrality[qubit.index()];
            (
                Reverse(component),
                eccentricity,
                Reverse(degree(qubit)),
                qubit,
            )
        })?
    };
    let (tree, _) = breadth_first_tree(neighbors, used, &mut seen, root, width);
    (tree.order.len() == width).then_some(tree)
}

/// Replace the star with CX gates along `parent`, which has one entry per qubit of the star.
fn replace_star(dag: &mut DAGCircuit, star: &Star, parent: &[usize]) -> Result<(), DAGError> {
    let width = star.qubits.len();
    let mut tree = DAGCircuit::with_capacity(width, 0, None, Some(2 * width), None, None);
    for _ in 0..width {
        tree.add_qubit_unchecked(ShareableQubit::new_anonymous())?;
    }
    let mut add_edge = |child: usize| {
        let [child, up] = [child, parent[child]].map(Qubit::new);
        let qargs = if star.center_is_control {
            [up, child]
        } else {
            [child, up]
        };
        let qubits = tree.add_qargs(&qargs);
        tree.push_back(PackedInstruction::from_standard_gate(
            StandardGate::CX,
            None,
            qubits,
        ))
    };
    // If the center is the target, each qubit first collects the parity of its subtree, so the
    // root collects all of them, and the second loop undoes this on every other qubit.  If the
    // center is the control, the same circuit with every CX reversed copies the root instead.
    for child in (1..width).rev() {
        add_edge(child)?;
    }
    for (child, &up) in parent.iter().enumerate().skip(1) {
        if up != 0 {
            add_edge(child)?;
        }
    }

    let positions: HashMap<Qubit, usize> = star
        .qubits
        .iter()
        .enumerate()
        .map(|(i, qubit)| (*qubit, i))
        .collect();
    // No primitive replaces a block with a DAG, so the block is first contracted to a placeholder.
    // `can_contract` has already ruled out a cycle, so `replace_block` skips its own check.
    let placeholder =
        PackedOperation::from_standard_instruction(StandardInstruction::Barrier(width as u32));
    let node = dag.replace_block(
        &star.nodes,
        placeholder,
        None,
        None,
        false,
        &positions,
        &HashMap::new(),
    )?;
    // The tree has no classical variables, so its variable map is empty.  Passing `None` instead
    // asks for the map to be inferred, which is not implemented for a DAG with variables.
    dag.substitute_node_with_dag(node, &tree, None, None, Some(&HashMap::new()), None)?;
    Ok(())
}

/// Replace each CX star that does not fit the coupling graph of `target` with a tree that does.
pub fn run_star_tree_prerouting(dag: &mut DAGCircuit, target: &Target) -> Result<(), DAGError> {
    // The pass does not look inside control-flow blocks, whose interactions can keep the layout
    // stage from placing a tree without swaps, so a circuit with control flow is left alone.
    if !dag.get_op_counts().contains_key("cx") || dag.has_control_flow() {
        return Ok(());
    }
    // An all-to-all target already fits every star.  A target with operations on more than two
    // qubits has no coupling graph of two-qubit links to draw a tree from.
    let Ok(coupling) = target.coupling_graph() else {
        return Ok(());
    };
    let neighbors = Neighbors::from_coupling(&coupling);
    let max_degree = (0..neighbors.num_qubits() as u32)
        .map(|qubit| neighbors[PhysicalQubit::new(qubit)].len())
        .max()
        .unwrap_or_default();
    let mut stars = find_stars(dag, max_degree);
    // Larger stars get the first choice of qubits.  Each later tree avoids the qubits of the
    // earlier ones, so that the layout stage can place all of them at once.
    stars.sort_by_key(|star| Reverse(star.nodes.len()));
    let mut centrality = None;
    let mut used = vec![false; neighbors.num_qubits()];
    let mut num_unused = used.len();
    for star in stars {
        let width = star.qubits.len();
        if width > num_unused || !can_contract(dag, &star) {
            continue;
        }
        let centrality = centrality.get_or_insert_with(|| centralities(&neighbors));
        let Some(tree) = place_tree(&neighbors, centrality, &used, width) else {
            continue;
        };
        for qubit in &tree.order {
            used[qubit.index()] = true;
        }
        num_unused -= width;
        replace_star(dag, &star, &tree.parent)?;
    }
    Ok(())
}

#[pyfunction]
#[pyo3(name = "star_tree_prerouting")]
pub fn py_run_star_tree_prerouting(dag: &mut PyDAGCircuit, target: &Target) -> PyResult<()> {
    run_star_tree_prerouting(dag.try_write()?, target).map_err(Into::into)
}

#[pymodule(
    submodule,
    module = "qiskit._accelerate",
    name = "star_tree_prerouting"
)]
pub mod star_tree_prerouting_mod {
    #[pymodule_export]
    use super::py_run_star_tree_prerouting;
}

#[cfg(test)]
mod tests {
    use super::{centralities, place_tree};
    use crate::neighbors::Neighbors;
    use qiskit_circuit::PhysicalQubit;
    use rustworkx_core::petgraph::graph::UnGraph;

    #[test]
    fn test_first_tree_starts_at_center() {
        // Qubit 2 is the center, so the order is 2, 1, 3, 0, 4.
        let line = Neighbors::from_coupling(&UnGraph::<(), ()>::from_edges([
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
        ]));
        let tree = place_tree(&line, &centralities(&line), &[false; 5], 5).unwrap();
        assert_eq!(tree.order, [2, 1, 3, 0, 4].map(PhysicalQubit::new));
        assert_eq!(tree.parent, [0, 0, 0, 1, 2]);
    }

    #[test]
    fn test_later_tree_is_shallowest() {
        // Qubit 6 is used.  Qubits 1 and 2 are the most central, but a four-qubit tree from either
        // has depth 2.  Qubit 3 has three unused neighbors, so its tree has depth 1.
        let graph = Neighbors::from_coupling(&UnGraph::<(), ()>::from_edges([
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (3, 5),
            (0, 6),
        ]));
        let mut used = [false; 7];
        used[6] = true;
        let tree = place_tree(&graph, &centralities(&graph), &used, 4).unwrap();
        assert_eq!(tree.order, [3, 2, 4, 5].map(PhysicalQubit::new));
        assert_eq!(tree.parent, [0, 0, 0, 0]);
    }

    #[test]
    fn test_later_tree_avoids_used_qubits() {
        // With qubit 2 used, the line splits into 0-1 and 3-4-5-6.  Only the second part has room
        // for four qubits, and qubits 4 and 5 give the shallowest tree.  Qubit 4 is more central.
        let line = Neighbors::from_coupling(&UnGraph::<(), ()>::from_edges([
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 6),
        ]));
        let mut used = [false; 7];
        used[2] = true;
        let centrality = centralities(&line);
        let tree = place_tree(&line, &centrality, &used, 4).unwrap();
        assert_eq!(tree.order, [4, 3, 5, 6].map(PhysicalQubit::new));
        assert_eq!(tree.parent, [0, 0, 0, 2]);
        assert!(place_tree(&line, &centrality, &used, 5).is_none());
    }
}
