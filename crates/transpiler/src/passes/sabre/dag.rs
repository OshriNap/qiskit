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

use std::sync::{Arc, OnceLock};

use hashbrown::HashMap;
use nalgebra::{Matrix2, Matrix4};
use num_complex::Complex64;
use pyo3::prelude::*;
use rustworkx_core::petgraph::prelude::*;
use rustworkx_core::petgraph::visit::NodeIndexable;
use thiserror::Error;

use qiskit_circuit::dag_circuit::{DAGCircuit, NodeType, Wire};
use qiskit_circuit::operations::ControlFlowView;
use qiskit_circuit::operations::{Operation, OperationRef};
use qiskit_circuit::packed_instruction::{PackedInstruction, PackedOperation};
use qiskit_circuit::{Qubit, VirtualQubit};
use qiskit_synthesis::matrix::two_qubit::change_basis_inplace;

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
    /// temporary.  This is an `Arc` so that the commutation-set DAG of the outer [SabreDAG] (see
    /// [SabreDAG::commutation_set_dag]) shares the blocks instead of copying them.
    ControlFlow(Arc<[(SabreDAG, DAGCircuit)]>),
}
impl InteractionKind {
    fn from_control_flow(cf: ControlFlowView<DAGCircuit>) -> Result<Self, SabreDAGError> {
        let blocks: Arc<[_]> = cf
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
}
impl SabreNode {
    fn new(initial: NodeIndex, kind: InteractionKind) -> Self {
        Self {
            indices: vec![initial],
            kind,
        }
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
    /// The commutation-set DAG of this DAG (see [SabreDAG::commutation_set_dag]), with the set size
    /// limit it was built with.  It is built on first use, and the `OnceLock` lets routing trials
    /// that run in parallel share `&SabreDAG`.  `None` records that there is no such DAG.  The
    /// `Box` is needed because a `SabreDAG` cannot contain itself directly.
    commutation_set_dag: OnceLock<(usize, Option<Box<SabreDAG>>)>,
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
            match predecessors(dag_node, &wire_pos) {
                Predecessors::AllUnmapped => match kind {
                    InteractionKind::Synchronize => {
                        initial.push(dag_node);
                    }
                    kind => {
                        let sabre_node = sabre.add_node(SabreNode::new(dag_node, kind));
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
                    let sabre_node = sabre.add_node(SabreNode::new(dag_node, kind));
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
                        (_, InteractionKind::Synchronize)
                        | (InteractionKind::TwoQ(_), InteractionKind::TwoQ(_)) => {
                            prev.indices.push(dag_node);
                        }
                        // Otherwise we need the router to evaluate it.
                        (_, kind) => {
                            let sabre_node = sabre.add_node(SabreNode::new(dag_node, kind));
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
            dag: sabre,
            first_layer,
            commutation_set_dag: OnceLock::new(),
        })
    }

    /// Return the commutation-set DAG of this DAG, or `None` if it would be the same as this one.
    ///
    /// In the commutation-set DAG, the nodes on each wire are split into consecutive commutation
    /// sets: runs of at most `max_set_size` nodes that all commute on that wire with one common
    /// single-qubit Pauli.  These are not the commutation sets of `CommutationAnalysis`, which are
    /// runs of gates that `CommutationChecker` finds to commute pairwise.  A node depends only on
    /// the set before its own on each of its wires, so the members of a set can be routed in any
    /// order.  Two nodes that the commutation-set DAG does not order are in the same set on every
    /// wire they share, so they commute (see [pauli_mask]).  Control-flow blocks are shared with
    /// this DAG, and are not split into sets.
    ///
    /// `dag` must be the circuit that this DAG was built from.  The commutation-set DAG is built on
    /// the first call.  Routing uses one heuristic for the lifetime of a `SabreDAG`, so every call
    /// passes the same `max_set_size`.
    pub(crate) fn commutation_set_dag(
        &self,
        dag: &DAGCircuit,
        max_set_size: usize,
    ) -> Option<&SabreDAG> {
        let (built_with, sets) = self.commutation_set_dag.get_or_init(|| {
            let sets = CommutationSetBuilder::build(dag, self, max_set_size);
            (max_set_size, sets.map(Box::new))
        });
        debug_assert_eq!(
            *built_with, max_set_size,
            "one set size limit per `SabreDAG`"
        );
        sets.as_deref()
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
            });
        }
        for edge in self.dag.edge_references() {
            dag.add_edge(edge.source(), edge.target(), ());
        }
        Self {
            initial: vec![],
            dag,
            first_layer: self.first_layer.clone(),
            commutation_set_dag: OnceLock::new(),
        }
    }

    pub fn reverse_dag(&self) -> Self {
        let mut out_dag = self.clone();
        out_dag.dag.reverse();
        out_dag.first_layer = out_dag.dag.externals(Direction::Incoming).collect();
        // The commutation-set DAG of the forward DAG is not one of the reversed DAG.
        out_dag.commutation_set_dag = OnceLock::new();
        out_dag
    }
}

/// A two-qubit matrix in the little-endian basis of the qubits of a [InteractionKind::TwoQ] node.
type Mat4 = Matrix4<Complex64>;

/// Absolute tolerance on each entry of the commutator of an operation with a Pauli.  This is the
/// floor of the tolerance `CommutationChecker` uses (`max(1e-12, 1 - approximation_degree)`).
/// Routing does not approximate, so the tolerance only has to absorb rounding in the matrices.
const COMMUTE_TOL: f64 = 1e-12;

/// Return the bit mask of the single-qubit Paulis (1: Z, 2: X, 4: Y) that `u` commutes with on the
/// qubit of basis bit `bit`.
///
/// If two operations that share wires commute on every shared wire with a common Pauli, then they
/// commute: in an eigenbasis of those Paulis, both are block diagonal over the shared wires, and
/// their blocks act on wires they do not share.  The commutation-set DAG uses this instead of
/// `CommutationChecker`, because it needs one mask per node and wire, computed once and combined
/// with a bitwise AND, rather than a check of every new node against every member of a set.  The
/// test is sufficient but not necessary: `rzz` and `rxx` on the same pair commute, but have no
/// common Pauli.
fn pauli_mask(u: &Mat4, bit: usize) -> u8 {
    let m = 1usize << bit;
    let tol = COMMUTE_TOL * COMMUTE_TOL;
    let (mut z, mut x, mut y) = (true, true, true);
    for i in 0..4 {
        for j in 0..4 {
            let same = (i & m) == (j & m);
            let v = u[(i, j)];
            let w = u[(i ^ m, j ^ m)];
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

/// Return the matrix of a single-qubit gate, as [PackedInstruction::try_matrix_as_nalgebra_1q]
/// does, except for Python-defined gates, whose matrix needs the GIL (see
/// [CommutationSetBuilder::build]).
fn matrix_1q(inst: &PackedInstruction) -> Option<Matrix2<Complex64>> {
    match inst.op.view() {
        OperationRef::PyCustom(_) => None,
        _ => inst.try_matrix_as_nalgebra_1q(),
    }
}

/// Return the matrix of a two-qubit gate, as [PackedInstruction::try_matrix_as_nalgebra_2q] does,
/// except for Python-defined gates, whose matrix needs the GIL (see
/// [CommutationSetBuilder::build]).
fn matrix_2q(inst: &PackedInstruction) -> Option<Mat4> {
    match inst.op.view() {
        OperationRef::PyCustom(_) => None,
        _ => inst.try_matrix_as_nalgebra_2q(),
    }
}

/// Return the two-qubit matrix of the single-qubit matrix `g` acting on basis bit `bit`.
fn on_bit(g: &Matrix2<Complex64>, bit: usize) -> Mat4 {
    let identity = Matrix2::identity();
    if bit == 0 {
        identity.kronecker(g)
    } else {
        g.kronecker(&identity)
    }
}

/// Return the kind of an operation that [SabreDAG::from_dag] folded into a two-qubit node: a
/// two-qubit gate on the same pair, or an operation that needs no routing.
///
/// A Python-defined operation is not asked whether it is a directive (see
/// [CommutationSetBuilder::build]).  One on two qubits is taken to be a gate.  That is always safe:
/// at worst, the router brings two qubits together that did not need to be.
fn folded_kind(inst: &PackedInstruction, dag: &DAGCircuit) -> InteractionKind {
    let directive = match inst.op.view() {
        OperationRef::PyCustom(_) => false,
        _ => inst.op.directive(),
    };
    match dag.get_qargs(inst.qubits) {
        &[a, b] if !directive => {
            InteractionKind::TwoQ([VirtualQubit::new(a.0), VirtualQubit::new(b.0)])
        }
        _ => InteractionKind::Synchronize,
    }
}

/// The open commutation set on one wire while [CommutationSetBuilder] runs.
///
/// Every member commutes on this wire with each Pauli in `paulis` (a [pauli_mask]), so the members
/// commute with each other.  Every member depends on all of the previous set on this wire through
/// the single node `predecessor`.
#[derive(Default)]
struct CommutationSet {
    predecessor: Option<NodeIndex>,
    members: Vec<NodeIndex>,
    paulis: u8,
}

/// Builder of the commutation-set DAG of a [SabreDAG] (see [SabreDAG::commutation_set_dag]).
///
/// It walks the circuit once in topological order, as [SabreDAG::from_dag] does.  Only gates with a
/// matrix can join a set with another node; any other operation starts new sets on all its wires.
struct CommutationSetBuilder {
    max_set_size: usize,
    initial: Vec<NodeIndex>,
    sabre: DiGraph<SabreNode, ()>,
    /// Whether any commutation set has more than one member, so that the commutation-set DAG
    /// differs from the [SabreDAG] it is built from.
    has_sets: bool,
    /// The open set on each wire.  The `NodeIndex`es in here (and in `products`) are into `sabre`.
    sets: HashMap<Wire, CommutationSet>,
    /// For each `TwoQ` node in an open set: the product of the operations merged into it (`None`
    /// if one has no matrix), and how many open sets it is a member of.  Operations can only be
    /// merged into the last member of an open set, so an entry is dropped when its count is zero.
    products: HashMap<NodeIndex, (Option<Mat4>, u32)>,
    /// Scratch space for the predecessors of the node being added.
    predecessors: Vec<NodeIndex>,
}

impl CommutationSetBuilder {
    /// Build the commutation-set DAG of `source`, which was built from `dag`, or return `None` if
    /// no commutation set has more than one member.
    ///
    /// This runs inside routing trials, which can run on threads that cannot take the GIL, so it
    /// must not call into Python.  That is why it takes the kind of each operation from `source`
    /// rather than from [InteractionKind::from_op], which asks Python-defined operations whether
    /// they are directives, and why it uses no matrices of Python-defined gates.
    fn build(dag: &DAGCircuit, source: &SabreDAG, max_set_size: usize) -> Option<SabreDAG> {
        // The node of `source` that each operation is in, and whether the operation is the first
        // one of that node, by `NodeIndex` in `dag`.  The operations in `source.initial` are in no
        // node.
        let mut source_nodes = vec![None; dag.dag().node_bound()];
        for node in source.dag.node_indices() {
            for (k, index) in source.dag[node].indices.iter().enumerate() {
                source_nodes[index.index()] = Some((node, k == 0));
            }
        }
        let mut builder = Self {
            max_set_size,
            initial: Vec::new(),
            sabre: DiGraph::new(),
            has_sets: false,
            sets: HashMap::with_capacity(dag.width()),
            products: HashMap::new(),
            predecessors: Vec::with_capacity(4),
        };
        let mut wires = Vec::<Wire>::with_capacity(4);
        for dag_node in dag.topological_op_nodes(false) {
            let NodeType::Operation(inst) = &dag[dag_node] else {
                panic!("op nodes should always be of type `Operation`");
            };
            let kind = match source_nodes[dag_node.index()] {
                // `from_dag` takes the kind of a node from its first operation.
                Some((node, true)) => source.dag[node].kind.clone(),
                Some((node, false))
                    if matches!(source.dag[node].kind, InteractionKind::TwoQ(_)) =>
                {
                    folded_kind(inst, dag)
                }
                // The operations that `from_dag` folds into other nodes, or that are routable at
                // the start, need no routing.
                _ => InteractionKind::Synchronize,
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
                    builder.add_two_q(dag_node, inst, qubits, &wires, only_qubits)
                }
                // A directive has no matrix, so `add_one_q` keeps it in order.
                InteractionKind::Synchronize if only_qubits && wires.len() == 1 => {
                    builder.add_one_q(dag_node, inst, wires[0])
                }
                kind => builder.add_other(dag_node, kind, &wires),
            }
        }
        builder.has_sets.then(|| SabreDAG {
            initial: builder.initial,
            first_layer: builder.sabre.externals(Direction::Incoming).collect(),
            dag: builder.sabre,
            commutation_set_dag: OnceLock::new(),
        })
    }

    /// Add a two-qubit operation.  It joins the open set on each wire where it commutes with the
    /// set's Paulis and the set is not full, and starts a new set on the others.
    fn add_two_q(
        &mut self,
        dag_node: NodeIndex,
        inst: &PackedInstruction,
        qubits: [VirtualQubit; 2],
        wires: &[Wire],
        only_qubits: bool,
    ) {
        let matrix = if only_qubits { matrix_2q(inst) } else { None };
        let paulis = matrix
            .as_ref()
            .map_or([0, 0], |u| [pauli_mask(u, 0), pauli_mask(u, 1)]);
        let qubit_wires = qubits.map(|q| Wire::Qubit(Qubit(q.index() as u32)));
        if only_qubits
            && self.merge_into_last(dag_node, qubits, qubit_wires, matrix.as_ref(), paulis)
        {
            return;
        }
        let node = self
            .sabre
            .add_node(SabreNode::new(dag_node, InteractionKind::TwoQ(qubits)));
        self.predecessors.clear();
        for wire in wires {
            let paulis = qubit_wires
                .iter()
                .position(|w| w == wire)
                .map_or(0, |k| paulis[k]);
            let set = self.sets.entry(*wire).or_default();
            if !set.members.is_empty()
                && set.members.len() < self.max_set_size
                && set.paulis & paulis != 0
            {
                if let Some(predecessor) = set.predecessor
                    && !self.predecessors.contains(&predecessor)
                {
                    self.predecessors.push(predecessor);
                }
                set.members.push(node);
                set.paulis &= paulis;
                self.has_sets = true;
            } else {
                self.start_set(*wire, node, paulis);
            }
        }
        for predecessor in &self.predecessors {
            self.sabre.add_edge(*predecessor, node, ());
        }
        self.products.insert(node, (matrix, wires.len() as u32));
    }

    /// Merge a two-qubit operation into the node that is last on both its qubits, if that node is
    /// on the same pair (as [SabreDAG::from_dag] would) and the merged node still commutes with the
    /// Paulis of every set it is in.  Return whether it merged.
    fn merge_into_last(
        &mut self,
        dag_node: NodeIndex,
        qubits: [VirtualQubit; 2],
        wires: [Wire; 2],
        matrix: Option<&Mat4>,
        paulis: [u8; 2],
    ) -> bool {
        let last = |wire: &Wire| self.sets.get(wire).and_then(|s| s.members.last().copied());
        let (Some(node), Some(other)) = (last(&wires[0]), last(&wires[1])) else {
            return false;
        };
        let InteractionKind::TwoQ(node_qubits) = self.sabre[node].kind else {
            return false;
        };
        let fits = |k: usize| {
            let set = &self.sets[&wires[k]];
            set.members.len() == 1 || set.paulis & paulis[k] != 0
        };
        if node != other || !fits(0) || !fits(1) {
            return false;
        }
        self.sabre[node].indices.push(dag_node);
        // The product is in the basis of `node_qubits`, which can list the pair in the other order.
        let flipped = node_qubits[0] != qubits[0];
        let product = &mut self
            .products
            .get_mut(&node)
            .expect("members of open sets have a product")
            .0;
        *product = match (product.as_ref(), matrix) {
            (Some(u), Some(v)) => {
                let mut v = *v;
                if flipped {
                    change_basis_inplace(v.as_view_mut());
                }
                Some(v * u)
            }
            _ => None,
        };
        for (k, wire) in wires.iter().enumerate() {
            let set = self
                .sets
                .get_mut(wire)
                .expect("`last` found a set on each wire");
            // A set whose only member is `node` takes the Paulis of the product; a larger set keeps
            // only those that are common to all members.
            set.paulis = if set.members.len() == 1 {
                let bit = if flipped { 1 - k } else { k };
                product.as_ref().map_or(0, |u| pauli_mask(u, bit))
            } else {
                set.paulis & paulis[k]
            };
        }
        true
    }

    /// Add a single-qubit operation on `wire`.
    fn add_one_q(&mut self, dag_node: NodeIndex, inst: &PackedInstruction, wire: Wire) {
        let Some(set) = self.sets.get_mut(&wire).filter(|s| !s.members.is_empty()) else {
            self.initial.push(dag_node);
            return;
        };
        let matrix = matrix_1q(inst);
        let paulis = matrix.as_ref().map_or(0, |g| pauli_mask(&on_bit(g, 0), 0));
        if set.members.len() == 1 || set.paulis & paulis != 0 {
            // It is merged into the only member, or it commutes with every member (a single-qubit
            // operation that commutes with a Pauli is a combination of that Pauli and the
            // identity), so it can follow the last one.
            let last = *set
                .members
                .last()
                .expect("only a set with members gets here");
            self.sabre[last].indices.push(dag_node);
            if let InteractionKind::TwoQ(last_qubits) = self.sabre[last].kind {
                let bit = usize::from(Wire::Qubit(Qubit(last_qubits[0].index() as u32)) != wire);
                let product = &mut self
                    .products
                    .get_mut(&last)
                    .expect("members of open sets have a product")
                    .0;
                *product = match (product.take(), matrix.as_ref()) {
                    (Some(u), Some(g)) => Some(on_bit(g, bit) * u),
                    _ => None,
                };
                set.paulis = if set.members.len() == 1 {
                    product.as_ref().map_or(0, |u| pauli_mask(u, bit))
                } else {
                    set.paulis & paulis
                };
            }
        } else {
            // It waits for every member, and later nodes on this wire wait for it.  This is
            // `start_set` with this node in the place of the extra node that joins the members.
            let node = self
                .sabre
                .add_node(SabreNode::new(dag_node, InteractionKind::Synchronize));
            leave_sets(&mut self.products, &set.members);
            for member in &set.members {
                self.sabre.add_edge(*member, node, ());
            }
            set.predecessor = None;
            set.members.clear();
            set.members.push(node);
            set.paulis = 0;
        }
    }

    /// Add an operation that commutes with nothing: a directive, a multi-qubit or classical
    /// operation, or a control-flow operation.
    fn add_other(&mut self, dag_node: NodeIndex, kind: InteractionKind, wires: &[Wire]) {
        if let InteractionKind::Synchronize = kind {
            // As in [SabreDAG::from_dag], it is routable at the start if nothing is before it, and
            // it follows the node before it if that is the same single node on all its wires.
            if wires
                .iter()
                .all(|w| self.sets.get(w).is_none_or(|s| s.members.is_empty()))
            {
                self.initial.push(dag_node);
                return;
            }
            if let Some(last) = self.only_member_on(wires) {
                self.sabre[last].indices.push(dag_node);
                if let Some(entry) = self.products.get_mut(&last) {
                    entry.0 = None;
                }
                for wire in wires {
                    self.sets
                        .get_mut(wire)
                        .expect("`only_member_on` found a set on each wire")
                        .paulis = 0;
                }
                return;
            }
        }
        let node = self.sabre.add_node(SabreNode::new(dag_node, kind));
        self.predecessors.clear();
        for wire in wires {
            self.start_set(*wire, node, 0);
        }
        for predecessor in &self.predecessors {
            self.sabre.add_edge(*predecessor, node, ());
        }
    }

    /// Return the node that is the only member of the open set on each of `wires`, if there is one.
    fn only_member_on(&self, wires: &[Wire]) -> Option<NodeIndex> {
        let mut only = None;
        for wire in wires {
            match self.sets.get(wire).map(|s| s.members.as_slice()) {
                Some(&[member]) if only.is_none_or(|n| n == member) => only = Some(member),
                _ => return None,
            }
        }
        only
    }

    /// Close the open set on `wire` and start a new one with `node` as its only member.  The
    /// node that `node` must then wait for goes into `predecessors`: the only member of the closed
    /// set, or a new empty `Synchronize` node that waits for all of them.
    fn start_set(&mut self, wire: Wire, node: NodeIndex, paulis: u8) {
        let set = self.sets.entry(wire).or_default();
        leave_sets(&mut self.products, &set.members);
        let predecessor = match set.members.as_slice() {
            [] => None,
            [single] => Some(*single),
            members => {
                let join = self.sabre.add_node(SabreNode {
                    indices: vec![],
                    kind: InteractionKind::Synchronize,
                });
                for member in members {
                    self.sabre.add_edge(*member, join, ());
                }
                Some(join)
            }
        };
        if let Some(predecessor) = predecessor
            && !self.predecessors.contains(&predecessor)
        {
            self.predecessors.push(predecessor);
        }
        set.predecessor = predecessor;
        set.members.clear();
        set.members.push(node);
        set.paulis = paulis;
    }
}

/// Record that each of `members` has left one open set, and drop the product of a node that is in
/// none.
fn leave_sets(products: &mut HashMap<NodeIndex, (Option<Mat4>, u32)>, members: &[NodeIndex]) {
    for member in members {
        if let Some(entry) = products.get_mut(member) {
            entry.1 -= 1;
            if entry.1 == 0 {
                products.remove(member);
            }
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use qiskit_circuit::operations::{Param, StandardGate};

    const Z: u8 = 1;
    const X: u8 = 2;
    const Y: u8 = 4;

    #[test]
    fn pauli_mask_of_standard_gates() {
        let matrix_2q = |gate: StandardGate, angle: Option<f64>| {
            let params: Vec<Param> = angle.into_iter().map(Param::Float).collect();
            let u = gate.matrix_as_static_2q(&params).expect("a two-qubit gate");
            Mat4::from_fn(|i, j| u[i][j])
        };
        let mask_2q = |u: Mat4| [pauli_mask(&u, 0), pauli_mask(&u, 1)];
        // Basis bit 0 is the first qubit of the gate, which is the control of `cx`.
        assert_eq!(mask_2q(matrix_2q(StandardGate::CX, None)), [Z, X]);
        assert_eq!(mask_2q(matrix_2q(StandardGate::CZ, None)), [Z, Z]);
        assert_eq!(mask_2q(matrix_2q(StandardGate::RZZ, Some(0.3))), [Z, Z]);
        assert_eq!(mask_2q(matrix_2q(StandardGate::RXX, Some(0.3))), [X, X]);
        assert_eq!(mask_2q(matrix_2q(StandardGate::RYY, Some(0.3))), [Y, Y]);
        assert_eq!(mask_2q(matrix_2q(StandardGate::Swap, None)), [0, 0]);
        assert_eq!(
            mask_2q(matrix_2q(StandardGate::RZZ, Some(0.0))),
            [Z | X | Y, Z | X | Y]
        );
        let mut flipped = matrix_2q(StandardGate::CX, None);
        change_basis_inplace(flipped.as_view_mut());
        assert_eq!(mask_2q(flipped), [X, Z]);

        let mask_1q = |gate: StandardGate, angle: Option<f64>| {
            let params: Vec<Param> = angle.into_iter().map(Param::Float).collect();
            let g = gate.matrix_as_static_1q(&params).expect("a one-qubit gate");
            let g = Matrix2::new(g[0][0], g[0][1], g[1][0], g[1][1]);
            [pauli_mask(&on_bit(&g, 0), 0), pauli_mask(&on_bit(&g, 1), 1)]
        };
        assert_eq!(mask_1q(StandardGate::RZ, Some(0.3)), [Z, Z]);
        assert_eq!(mask_1q(StandardGate::SX, None), [X, X]);
        assert_eq!(mask_1q(StandardGate::Y, None), [Y, Y]);
        assert_eq!(mask_1q(StandardGate::H, None), [0, 0]);
        assert_eq!(mask_1q(StandardGate::I, None), [Z | X | Y, Z | X | Y]);
    }
}
