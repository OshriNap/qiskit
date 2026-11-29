// This code is part of Qiskit.
//
// (C) Copyright IBM 2022
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use hashbrown::HashMap;
use pyo3::prelude::*;
use rustworkx_core::petgraph::prelude::*;
use thiserror::Error;

use qiskit_circuit::dag_circuit::{DAGCircuit, NodeType, Wire};
use qiskit_circuit::operations::ControlFlowView;
use num_complex::Complex64;
use qiskit_circuit::operations::{Operation, OperationRef, StandardGate};
use qiskit_circuit::packed_instruction::{PackedInstruction, PackedOperation};
use qiskit_circuit::{Qubit, VirtualQubit};

/// The type of a node in the Sabre interactions graph.
#[derive(Clone, Debug)]
pub enum InteractionKind {
    /// The node is some sort of synchronisation point, but not something that imposes routing
    /// constraints itself.  It can be pushed into the output as soon as all its predecessors are
    /// satisfied.  This might be a directive, or a single-qubit gate conditioned on clbits that
    /// depend on more than one 2q gate, or even just a single-qubit gate. In the simple 1q case,
    /// the synchronisation is trivial, and the gate will be automatically folded into a parent.
    Synchronize,
    /// A two-qubit interaction.  This is the principal component that we're concerned with.
    TwoQ([VirtualQubit; 2]),
    /// A control-flow operation on more than two qubits.  If it's only on a single qubit, it'll be
    /// handled by `Synchronize`.  If it's on 2q, it'll be handled by `TwoQ`.  We need to store both
    /// the Sabre version and the DAG representation of the block, so we can reconstruct things
    /// later.  When control-flow ops are represented with native DAGs, we won't need to store the
    /// temporary.
    ControlFlow(Box<[(SabreDAG, DAGCircuit)]>),
}
impl InteractionKind {
    fn from_control_flow(cf: ControlFlowView<DAGCircuit>) -> Result<Self, SabreDAGError> {
        let blocks: Box<[_]> = cf
            .blocks()
            .into_iter()
            .map(|dag| Ok((SabreDAG::from_dag(dag)?, dag.clone())))
            .collect::<Result<_, SabreDAGError>>()?;
        Ok(Self::ControlFlow(blocks))
    }

    fn from_op(op: &PackedOperation, qargs: &[Qubit]) -> Result<Self, SabreDAGError> {
        if op.directive() {
            return Ok(Self::Synchronize);
        }
        match qargs {
            // We're assuming that if the instruction has classical wires (like a `PyInstruction` or
            // something), then it's still going to need routing, even though we can't see inside
            // the operation to actually _know_ what it is.
            &[left, right] => Ok(Self::TwoQ([
                VirtualQubit::new(left.0),
                VirtualQubit::new(right.0),
            ])),
            // TODO: multi-q gates _should_ be an error, but for the initial patch, we're
            // maintaining the historical behaviour of Sabre which is to ignore multi-q gates.
            _ => Ok(Self::Synchronize),
        }
    }
}

/// Named access to the node elements in the [SabreDAG].
#[derive(Clone, Debug)]
pub struct SabreNode {
    /// Indices into the original [DAGCircuit] in topological order that become routable once the
    /// node as a whole is routable.
    pub indices: Vec<NodeIndex>,
    pub kind: InteractionKind,
    /// Estimated native two-qubit gate count of the two-qubit operations this node routes (the
    /// sum of [native_2q_cost] over a contracted run of gates on the same pair; zero for other
    /// kinds).
    pub cost_2q: u32,
}
impl SabreNode {
    fn new(initial: NodeIndex, kind: InteractionKind, cost_2q: u32) -> Self {
        Self {
            indices: vec![initial],
            kind,
            cost_2q,
        }
    }
}

/// Estimated native (CX/CZ-equivalent) gate count of a two-qubit operation before optimization:
/// 1 for the controlled-Pauli family, 3 for a swap, 2 for the other standard gates (controlled
/// rotations and phases, two-axis interactions), and 3 for anything without a standard
/// definition, typically a general two-qubit unitary from block consolidation, which needs 3.
fn native_2q_cost(op: &PackedOperation) -> u32 {
    match op.try_standard_gate() {
        Some(
            StandardGate::CX
            | StandardGate::CY
            | StandardGate::CZ
            | StandardGate::CH
            | StandardGate::ECR,
        ) => 1,
        Some(StandardGate::Swap) => 3,
        Some(_) => 2,
        None => 3,
    }
}

#[derive(Error, Debug)]
pub enum SabreDAGError {
    #[error("Python error: {0}")]
    Python(#[from] PyErr),
}
impl From<SabreDAGError> for PyErr {
    fn from(err: SabreDAGError) -> PyErr {
        match err {
            SabreDAGError::Python(err) => err,
        }
    }
}

/// A DAG representation of the logical circuit to be routed.
///
/// This interaction representation retains only information about routing necessities; when
/// possible, nodes in the input [DAGCircuit] are combined into a single node for routing purposes
/// (for example, 1q gates are always folded into a preceding node and runs of 2q gates on the same
/// qubits are combined).
///
/// Note that all the qubit references here are to "virtual" qubits, that is, the qubits are those
/// specified by the user.  This DAG does not need to be full-width on the hardware.
#[derive(Clone, Debug)]
pub struct SabreDAG {
    /// An ordered sequence of node indices in the original [DAGCircuit] that are automatically
    /// routable immediately at the start of the circuit, regardless of layout (for example 1q
    /// gates and directives that are preceded only by 1q gates).
    pub initial: Vec<NodeIndex>,
    pub dag: DiGraph<SabreNode, ()>,
    /// The incoming externals of the `dag`.  These will form the first "front layer" of the Sabre
    /// search (unless they're already routable with the chosen layout or control-flow ops).  These
    /// are indices into the [dag] field.
    pub first_layer: Vec<NodeIndex>,
    /// Whether this is the interaction-only reduction used by the layout search.
    pub interactions_only: bool,
    /// Per node of `dag`, in index order: the qubits and [SabreNode::cost_2q] of a
    /// [InteractionKind::TwoQ] node, `None` for the other kinds.  A compact copy of what the replay
    /// of a routed result reads for every routed node.
    pub two_q: Vec<Option<([VirtualQubit; 2], u32)>>,
    /// The same circuit with the order of commuting gates relaxed: per wire, consecutive gates that
    /// commute on it form a group whose members may be routed in any order.  `None` if that relaxes
    /// nothing.  Routing trials whose seed has bits 61 to 57 all set (a thirty-second) route this form
    /// (and rebuild from it); the layout passes' interaction-only forms do not keep it, so layout search
    /// is unchanged.
    pub commuting: Option<Box<SabreDAG>>,
}

fn two_q_table(dag: &DiGraph<SabreNode, ()>) -> Vec<Option<([VirtualQubit; 2], u32)>> {
    dag.node_weights()
        .map(|node| match node.kind {
            InteractionKind::TwoQ(qubits) => Some((qubits, node.cost_2q)),
            _ => None,
        })
        .collect()
}

/// A two-qubit matrix in the little-endian basis of a [InteractionKind::TwoQ] node's qubits.
type Mat4 = [[Complex64; 4]; 4];

/// Absolute tolerance on the entries of a commutator for a node to count as commuting with a Pauli
/// on one of its wires.  Exact products of standard gates give exact zeros; this only absorbs
/// floating-point rounding of synthesized unitaries.
const COMMUTE_TOL: f64 = 1e-12;

/// Most nodes in one commutation group on a wire.  A full group is closed like a non-commuting
/// one, so a gate overtakes at most `MAX_GROUP_MEMBERS - 1` earlier gates on each of its wires and
/// no qubit runs far ahead of the qubits it waits for (unbounded run-ahead leaves many qubits idle
/// between their blocks at once, which makes outputs much harder to verify).  Chosen by measurement
/// among 2, 3 and 6: 2 and 3 keep almost none of the commuting trials' depth gain, 6 keeps most.
const MAX_GROUP_MEMBERS: usize = 6;

/// Bit mask of the single-qubit Paulis (1: Z, 2: X, 4: Y) that `u` commutes with on the qubit of
/// basis bit `bit`.  Two operations that share wires can be reordered if, on every shared wire,
/// their masks intersect: in a basis diagonalizing one common Pauli per shared wire, both are
/// block diagonal over the shared wires.
fn pauli_mask(u: &Mat4, bit: usize) -> u8 {
    let m = 1usize << bit;
    let tol = COMMUTE_TOL * COMMUTE_TOL;
    let (mut z, mut x, mut y) = (true, true, true);
    for i in 0..4 {
        for j in 0..4 {
            let same = (i & m) == (j & m);
            let v = u[i][j];
            let w = u[i ^ m][j ^ m];
            if !same && v.norm_sqr() > tol {
                z = false;
            }
            if (v - w).norm_sqr() > tol {
                x = false;
            }
            if (if same { v - w } else { v + w }).norm_sqr() > tol {
                y = false;
            }
        }
    }
    u8::from(z) | (u8::from(x) << 1) | (u8::from(y) << 2)
}

/// As [pauli_mask] for a single-qubit matrix.
fn pauli_mask_1q(g: &[[Complex64; 2]; 2]) -> u8 {
    let tol = COMMUTE_TOL * COMMUTE_TOL;
    let diag = (g[0][0] - g[1][1]).norm_sqr() <= tol;
    u8::from(g[0][1].norm_sqr() <= tol && g[1][0].norm_sqr() <= tol)
        | (u8::from(diag && (g[0][1] - g[1][0]).norm_sqr() <= tol) << 1)
        | (u8::from(diag && (g[0][1] + g[1][0]).norm_sqr() <= tol) << 2)
}

fn matrix_1q(inst: &PackedInstruction) -> Option<[[Complex64; 2]; 2]> {
    match inst.op.view() {
        OperationRef::StandardGate(g) => g.matrix_as_static_1q(inst.params_view()),
        OperationRef::Unitary(u) => u.matrix_as_static_1q(),
        _ => None,
    }
}

fn matrix_2q(inst: &PackedInstruction) -> Option<Mat4> {
    match inst.op.view() {
        OperationRef::StandardGate(g) => g.matrix_as_static_2q(inst.params_view()),
        OperationRef::Unitary(u) => u.matrix_as_static_2q(),
        _ => None,
    }
}

/// `g` (on basis bit `bit`) times `u`.
fn left_mul_1q(g: &[[Complex64; 2]; 2], bit: usize, u: &mut Mat4) {
    let m = 1usize << bit;
    for i in 0..4 {
        if i & m != 0 {
            continue;
        }
        for j in 0..4 {
            let (lo, hi) = (u[i][j], u[i | m][j]);
            u[i][j] = g[0][0] * lo + g[0][1] * hi;
            u[i | m][j] = g[1][0] * lo + g[1][1] * hi;
        }
    }
}

/// `v` times `u`.
fn left_mul_2q(v: &Mat4, u: &Mat4) -> Mat4 {
    let mut out = [[Complex64::new(0., 0.); 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] = (0..4).fold(Complex64::new(0., 0.), |acc, k| acc + v[i][k] * u[k][j]);
        }
    }
    out
}

/// The matrix with its two basis bits exchanged (the same operation with its qubits listed in the
/// other order).
fn flip_bits(u: &Mat4) -> Mat4 {
    const P: [usize; 4] = [0, 2, 1, 3];
    let mut out = *u;
    for i in 0..4 {
        for j in 0..4 {
            out[P[i]][P[j]] = u[i][j];
        }
    }
    out
}

/// The commutation group currently open on a wire during the construction of a [SabreDAG].
///
/// The nodes on a wire are split into consecutive groups.  The members of a group pairwise
/// commute on this wire (they all commute with a Pauli in `mask`), and every member depends on
/// everything before the group on this wire through the single node `dep`.
struct WireGroup {
    dep: Option<NodeIndex>,
    members: Vec<NodeIndex>,
    mask: u8,
}

impl SabreDAG {
    pub fn from_dag(dag: &DAGCircuit) -> Result<Self, SabreDAGError> {
        // The `NodeIndex` here is into `dag`.
        let mut initial = Vec::<NodeIndex>::new();
        let mut sabre = DiGraph::new();
        // The `NodeIndex`es in here are into `sabre`.
        let mut wire_pos: HashMap<Wire, NodeIndex> = HashMap::with_capacity(dag.width());
        let mut first_layer = Vec::<NodeIndex>::new();

        enum Predecessors {
            /// All the predecessors of a node are unmapped, so the node is an incoming external.
            AllUnmapped,
            /// All the predecessors of the node are the same concrete node.
            Single(NodeIndex),
            /// The node is not immediately dominated by a single concrete node (i.e. it's got more
            /// than one in edge, or one but not all of its wires are unmapped).
            Multiple,
        }
        let predecessors =
            |dag_node: NodeIndex, sabre_pos: &HashMap<Wire, NodeIndex>| -> Predecessors {
                let mut edges = dag.dag().edges_directed(dag_node, Direction::Incoming);
                let Some(first) = edges.next() else {
                    // 0-arity node, so it's always immediately eligible for routing.
                    return Predecessors::AllUnmapped;
                };
                let single = sabre_pos.get(first.weight()).copied();
                for edge in edges {
                    if single != sabre_pos.get(edge.weight()).copied() {
                        return Predecessors::Multiple;
                    }
                }
                single.map_or(Predecessors::AllUnmapped, Predecessors::Single)
            };

        for dag_node in dag.topological_op_nodes(false) {
            let NodeType::Operation(inst) = &dag[dag_node] else {
                panic!("op nodes should always be of type `Operation`");
            };
            let kind = if let Some(cf) = dag.try_view_control_flow(inst) {
                InteractionKind::from_control_flow(cf)?
            } else {
                InteractionKind::from_op(&inst.op, dag.get_qargs(inst.qubits))?
            };
            let cost_2q = match kind {
                InteractionKind::TwoQ(_) => native_2q_cost(&inst.op),
                _ => 0,
            };
            match predecessors(dag_node, &wire_pos) {
                Predecessors::AllUnmapped => match kind {
                    InteractionKind::Synchronize => {
                        initial.push(dag_node);
                    }
                    kind => {
                        let sabre_node = sabre.add_node(SabreNode::new(dag_node, kind, cost_2q));
                        first_layer.push(sabre_node);
                        for edge in dag.dag().edges_directed(dag_node, Direction::Incoming) {
                            wire_pos.insert(*edge.weight(), sabre_node);
                        }
                    }
                },
                Predecessors::Multiple => {
                    // It's possible that `kind` is `Synchronize` here and it only has a single
                    // routing-enforced predecessor (and other wires that are automatically
                    // satisfied). In that case, _technically_ we could fold it onto the single
                    // constraining predecessor, but failing to do that doesn't cause correctness
                    // issues, makes the logic easier, and will have next-to-no performance cost.
                    let sabre_node = sabre.add_node(SabreNode::new(dag_node, kind, cost_2q));
                    for edge in dag.dag().edges_directed(dag_node, Direction::Incoming) {
                        if let Some(parent) = wire_pos.insert(*edge.weight(), sabre_node) {
                            sabre.add_edge(parent, sabre_node, ());
                        }
                    }
                }
                Predecessors::Single(prev_sabre_node) => {
                    let prev = sabre
                        .node_weight_mut(prev_sabre_node)
                        .expect("derived from 'edges_directed'");
                    match (&prev.kind, kind) {
                        // A "synchronise" that only has one predecessor isn't actually imposing any
                        // synchronisation.  If a 2q gate depends only on another 2q gate, they've
                        // got to be the same qubits, and therefore it's automatically routable.
                        (_, InteractionKind::Synchronize) => {
                            prev.indices.push(dag_node);
                        }
                        (InteractionKind::TwoQ(_), InteractionKind::TwoQ(_)) => {
                            prev.indices.push(dag_node);
                            prev.cost_2q += cost_2q;
                        }
                        // Otherwise we need the router to evaluate it.
                        (_, kind) => {
                            let sabre_node =
                                sabre.add_node(SabreNode::new(dag_node, kind, cost_2q));
                            sabre.add_edge(prev_sabre_node, sabre_node, ());
                            for edge in dag.dag().edges_directed(dag_node, Direction::Incoming) {
                                wire_pos.insert(*edge.weight(), sabre_node);
                            }
                        }
                    }
                }
            }
        }
        Ok(SabreDAG {
            initial,
            two_q: two_q_table(&sabre),
            dag: sabre,
            first_layer,
            interactions_only: false,
            commuting: Self::commuting_from_dag(dag)?.map(Box::new),
        })
    }

    /// The commutation-aware form of [SabreDAG::from_dag], or `None` if no two-qubit gate of `dag`
    /// may move past another one (then it would equal the plain form).
    fn commuting_from_dag(dag: &DAGCircuit) -> Result<Option<Self>, SabreDAGError> {
        // The `NodeIndex` here is into `dag`.
        let mut initial = Vec::<NodeIndex>::new();
        let mut sabre: DiGraph<SabreNode, ()> = DiGraph::new();
        let mut commutes = false;
        // The `NodeIndex`es in here are into `sabre`.
        let mut groups: HashMap<Wire, WireGroup> = HashMap::with_capacity(dag.width());
        // The accumulated matrix of each `TwoQ` node that is still a member of an open group, with
        // the number of open groups it is a member of.
        let mut mats: HashMap<NodeIndex, (Option<Mat4>, u8)> = HashMap::new();
        let mut wires: Vec<Wire> = Vec::with_capacity(4);
        let mut deps: Vec<NodeIndex> = Vec::with_capacity(4);

        // Close the group on `wire` before `node`, making `node` depend on all of it, and open a new
        // group with `node` as its only member.
        let close = |sabre: &mut DiGraph<SabreNode, ()>,
                     mats: &mut HashMap<NodeIndex, (Option<Mat4>, u8)>,
                     group: &mut WireGroup,
                     node: NodeIndex,
                     mask: u8,
                     deps: &mut Vec<NodeIndex>| {
            for member in &group.members {
                if let Some(entry) = mats.get_mut(member) {
                    entry.1 -= 1;
                    if entry.1 == 0 {
                        mats.remove(member);
                    }
                }
            }
            let dep = match group.members.as_slice() {
                [] => None,
                [single] => Some(*single),
                members => {
                    let hub = sabre.add_node(SabreNode {
                        indices: vec![],
                        kind: InteractionKind::Synchronize,
                        cost_2q: 0,
                    });
                    for member in members {
                        sabre.add_edge(*member, hub, ());
                    }
                    Some(hub)
                }
            };
            if let Some(dep) = dep
                && !deps.contains(&dep)
            {
                deps.push(dep);
            }
            group.dep = dep;
            group.members.clear();
            group.members.push(node);
            group.mask = mask;
        };

        for dag_node in dag.topological_op_nodes(false) {
            let NodeType::Operation(inst) = &dag[dag_node] else {
                panic!("op nodes should always be of type `Operation`");
            };
            let kind = if let Some(cf) = dag.try_view_control_flow(inst) {
                InteractionKind::from_control_flow(cf)?
            } else {
                InteractionKind::from_op(&inst.op, dag.get_qargs(inst.qubits))?
            };
            wires.clear();
            wires.extend(
                dag.dag()
                    .edges_directed(dag_node, Direction::Incoming)
                    .map(|edge| *edge.weight()),
            );
            let only_qubits = wires.iter().all(|w| matches!(w, Wire::Qubit(_)));
            match kind {
                InteractionKind::TwoQ(qubits) => {
                    let cost_2q = native_2q_cost(&inst.op);
                    let mat = if only_qubits { matrix_2q(inst) } else { None };
                    let masks = mat.as_ref().map_or([0, 0], |u| [pauli_mask(u, 0), pauli_mask(u, 1)]);
                    let wq = qubits.map(|q| Wire::Qubit(Qubit(q.index() as u32)));
                    // Contract into the last node on both wires if that is a run on the same pair
                    // and this gate may move up to it on each wire.
                    let last = |w: &Wire| groups.get(w).and_then(|g| g.members.last().copied());
                    if only_qubits
                        && let (Some(prev), Some(other)) = (last(&wq[0]), last(&wq[1]))
                        && prev == other
                        && let InteractionKind::TwoQ(prev_qubits) = sabre[prev].kind
                        && (0..2).all(|k| {
                            let g = &groups[&wq[k]];
                            g.members.len() == 1 || g.mask & masks[k] != 0
                        })
                    {
                        let node = &mut sabre[prev];
                        node.indices.push(dag_node);
                        node.cost_2q += cost_2q;
                        let flipped = prev_qubits[0] != qubits[0];
                        let entry = mats.get_mut(&prev).expect("open members have a matrix entry");
                        entry.0 = match (entry.0.as_ref(), mat.as_ref()) {
                            (Some(u), Some(v)) => {
                                Some(left_mul_2q(&if flipped { flip_bits(v) } else { *v }, u))
                            }
                            _ => None,
                        };
                        for k in 0..2 {
                            let own = if flipped { 1 - k } else { k };
                            let g = groups.get_mut(&wq[k]).expect("checked above");
                            g.mask = if g.members.len() == 1 {
                                entry.0.as_ref().map_or(0, |u| pauli_mask(u, own))
                            } else {
                                g.mask & masks[k]
                            };
                        }
                        continue;
                    }
                    let node = sabre.add_node(SabreNode::new(dag_node, kind, cost_2q));
                    deps.clear();
                    let mut open = 0u8;
                    for w in &wires {
                        let k = wq.iter().position(|q| q == w);
                        let mask = k.map_or(0, |k| masks[k]);
                        let group = groups.entry(*w).or_insert(WireGroup {
                            dep: None,
                            members: vec![],
                            mask: 0,
                        });
                        if !group.members.is_empty()
                            && group.members.len() < MAX_GROUP_MEMBERS
                            && group.mask & mask != 0
                        {
                            if let Some(dep) = group.dep
                                && !deps.contains(&dep)
                            {
                                deps.push(dep);
                            }
                            group.members.push(node);
                            group.mask &= mask;
                            commutes = true;
                        } else {
                            close(&mut sabre, &mut mats, group, node, mask, &mut deps);
                        }
                        open += 1;
                    }
                    for dep in &deps {
                        sabre.add_edge(*dep, node, ());
                    }
                    mats.insert(node, (mat, open));
                }
                InteractionKind::Synchronize
                    if !inst.op.directive() && only_qubits && wires.len() == 1 =>
                {
                    // A single-qubit gate.
                    let w = wires[0];
                    let Some(group) = groups.get_mut(&w).filter(|g| !g.members.is_empty())
                    else {
                        initial.push(dag_node);
                        continue;
                    };
                    let g = matrix_1q(inst);
                    let gmask = g.as_ref().map_or(0, pauli_mask_1q);
                    if group.members.len() == 1 || group.mask & gmask != 0 {
                        // It moves up to the last member, so it is routed with it.
                        let prev = *group.members.last().expect("checked non-empty");
                        sabre[prev].indices.push(dag_node);
                        if let InteractionKind::TwoQ(prev_qubits) = sabre[prev].kind {
                            let bit = usize::from(Wire::Qubit(Qubit(prev_qubits[0].index() as u32)) != w);
                            let entry =
                                mats.get_mut(&prev).expect("open members have a matrix entry");
                            entry.0 = match (entry.0.as_mut(), g.as_ref()) {
                                (Some(u), Some(g)) => {
                                    left_mul_1q(g, bit, u);
                                    Some(*u)
                                }
                                _ => None,
                            };
                            group.mask = if group.members.len() == 1 {
                                entry.0.as_ref().map_or(0, |u| pauli_mask(u, bit))
                            } else {
                                group.mask & gmask
                            };
                        }
                    } else {
                        let node = sabre.add_node(SabreNode::new(
                            dag_node,
                            InteractionKind::Synchronize,
                            0,
                        ));
                        for member in &group.members {
                            if let Some(entry) = mats.get_mut(member) {
                                entry.1 -= 1;
                                if entry.1 == 0 {
                                    mats.remove(member);
                                }
                            }
                            sabre.add_edge(*member, node, ());
                        }
                        group.dep = None;
                        group.members.clear();
                        group.members.push(node);
                        group.mask = 0;
                    }
                }
                kind => {
                    // Anything else commutes with nothing.  If its wires end in the same single
                    // node, it folds into that node as in a plain DAG.
                    let mut single: Option<NodeIndex> = None;
                    let mut foldable = !wires.is_empty();
                    for w in &wires {
                        match groups.get(w).map(|g| g.members.as_slice()) {
                            Some([member]) if single.is_none_or(|s| s == *member) => {
                                single = Some(*member)
                            }
                            _ => foldable = false,
                        }
                    }
                    let all_empty = wires
                        .iter()
                        .all(|w| groups.get(w).is_none_or(|g| g.members.is_empty()));
                    if let (true, Some(prev), InteractionKind::Synchronize) =
                        (foldable, single, &kind)
                    {
                        sabre[prev].indices.push(dag_node);
                        if let Some(entry) = mats.get_mut(&prev) {
                            entry.0 = None;
                        }
                        for w in &wires {
                            groups.get_mut(w).expect("checked above").mask = 0;
                        }
                        continue;
                    }
                    if all_empty && matches!(kind, InteractionKind::Synchronize) {
                        initial.push(dag_node);
                        continue;
                    }
                    let node = sabre.add_node(SabreNode::new(dag_node, kind, 0));
                    deps.clear();
                    for w in &wires {
                        let group = groups.entry(*w).or_insert(WireGroup {
                            dep: None,
                            members: vec![],
                            mask: 0,
                        });
                        close(&mut sabre, &mut mats, group, node, 0, &mut deps);
                    }
                    for dep in &deps {
                        sabre.add_edge(*dep, node, ());
                    }
                }
            }
        }
        let first_layer = sabre
            .node_indices()
            .filter(|n| {
                sabre
                    .neighbors_directed(*n, Direction::Incoming)
                    .next()
                    .is_none()
            })
            .collect();
        if !commutes {
            return Ok(None);
        }
        Ok(Some(SabreDAG {
            initial,
            two_q: two_q_table(&sabre),
            dag: sabre,
            first_layer,
            interactions_only: false,
            commuting: None,
        }))
    }

    /// Reduce the [SabreDAG] down to only consider the interaction structure.
    ///
    /// The resulting [SabreDAG] contains no actual node indices from the original [DAGCircuit], so
    /// cannot be used to reconstruct an output (you'd just get the swaps, no gates).
    ///
    /// This converts all [InteractionKind::ControlFlow] nodes in the graph into simple
    /// [InteractionKind::Synchronize] entries, because the current Sabre algorithm ensures
    /// control-flow blocks return the layout to their starting position, which makes them
    /// indistinguishable from simple synchronisation points from the top level of routing.
    pub fn only_interactions(&self) -> Self {
        let mut dag = DiGraph::with_capacity(self.dag.node_count(), self.dag.edge_count());
        for node in self.dag.node_weights() {
            let kind = match &node.kind {
                InteractionKind::Synchronize | InteractionKind::TwoQ(_) => node.kind.clone(),
                InteractionKind::ControlFlow(_) => InteractionKind::Synchronize,
            };
            // `NodeWeights` guarantees that the weights come out in index order, so the new indexes
            // must match those in `self`.
            dag.add_node(SabreNode {
                indices: vec![],
                kind,
                cost_2q: node.cost_2q,
            });
        }
        for edge in self.dag.edge_references() {
            dag.add_edge(edge.source(), edge.target(), ());
        }
        Self {
            initial: vec![],
            two_q: two_q_table(&dag),
            dag,
            first_layer: self.first_layer.clone(),
            interactions_only: true,
            commuting: None,
        }
    }

    pub fn reverse_dag(&self) -> Self {
        let mut dag = self.dag.clone();
        dag.reverse();
        SabreDAG {
            initial: self.initial.clone(),
            first_layer: dag.externals(Direction::Incoming).collect(),
            dag,
            interactions_only: self.interactions_only,
            two_q: self.two_q.clone(),
            commuting: self
                .commuting
                .as_ref()
                .map(|commuting| Box::new(commuting.reverse_dag())),
        }
    }
}
