// This code is part of Qiskit.
//
// (C) Copyright IBM 2024
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use std::cmp::Ordering;
use std::collections::VecDeque;
use std::convert::Infallible;
use std::num::NonZero;

use numpy::{PyArray2, ToPyArray};
use pyo3::Python;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use hashbrown::HashSet;
use ndarray::Array2;
use rand::prelude::*;
use rand::rngs::SysRng;
use rand_pcg::Pcg64Mcg;
use rayon_cond::CondIterator;
use rustworkx_core::dictmap::*;
use rustworkx_core::petgraph::prelude::*;
use rustworkx_core::petgraph::visit::{EdgeCount, EdgeRef};
use rustworkx_core::shortest_path::{dijkstra, distance_matrix};
use rustworkx_core::token_swapper::token_swapper;
use smallvec::{SmallVec, smallvec};

use super::dag::{InteractionKind, SabreDAG};
use super::heuristic::{BasicHeuristic, DecayHeuristic, Heuristic, SetScaling, WaitTimeHeuristic};
use super::layer::{Layer, Layers};
use super::vec_map::VecMap;
use crate::TranspilerError;
use crate::neighbors::Neighbors;
use crate::target::{Target, TargetCouplingError};
use qiskit_circuit::dag_circuit::{DAGCircuit, DAGCircuitBuilder, NodeType, PyDAGCircuit, Wire};
use qiskit_circuit::nlayout::NLayout;
use qiskit_circuit::operations::{ControlFlow, StandardGate};
use qiskit_circuit::packed_instruction::PackedInstruction;
use qiskit_circuit::{BlocksMode, PhysicalQubit, Qubit, VirtualQubit};
use qiskit_util::getenv_use_multiple_threads;

/// Number of trials for control flow block swap epilogues.
const SWAP_EPILOGUE_TRIALS: usize = 4;

/// The number of control-flow blocks to take off the stack.
///
/// This funky struct is just a trick to get the Rust compiler to use the niche optimisation for
/// `RoutedItemKind`.  We actually store the number of blocks as the bitwise negation of the true
/// number, and disallow there being `u32::MAX` blocks.
///
/// At the time of writing (2025-06-11), Qiskit's Python-space model doesn't allow constructing any
/// control-flow operations with zero blocks, so we could use `NonZero<u32>` directly.  Technically,
/// though, a `switch` on a zero-bit register _could_ be valid and have zero blocks, so doing this
/// little trick makes us safe against that long-range assumption changing, for zero measurable
/// runtime cost.
#[repr(transparent)]
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
struct ControlFlowBlockCount(NonZero<u32>);
impl ControlFlowBlockCount {
    pub fn get(self) -> u32 {
        !self.0.get()
    }
}
impl From<u32> for ControlFlowBlockCount {
    fn from(val: u32) -> Self {
        Self((!val).try_into().expect("cannot store u32::MAX blocks"))
    }
}

enum RoutedItemKind {
    /// A regular [`SabreDAG`] node.
    Simple,
    /// How many blocks out of [`Order::control_flow`] we need to take.  This is stored out-of-band
    /// of the item kind because control-flow is expected to be very uncommon, and we don't want to
    /// needless increase the size of the enum.
    ControlFlow(ControlFlowBlockCount),
}
/// A node in the routing order.
struct RoutedItem {
    /// The swaps (if any) to insert before the node.  It is usually `Some` for two-qubit run nodes,
    /// but can be `None` at the start of a circuit (if the `initial_layout` permits some gates to
    /// be immediately routed) or for `Synchronize` or `ControlFlow` nodes.
    initial_swaps: Option<Box<[[PhysicalQubit; 2]]>>,
    /// The corresponding node in the Sabre graph.
    node: NodeIndex,
    kind: RoutedItemKind,
}
impl RoutedItem {
    #[inline]
    pub fn initial_swaps(&self) -> &[[PhysicalQubit; 2]] {
        self.initial_swaps.as_deref().unwrap_or(&[])
    }
}

/// The final analysis of the Sabre routing algorithm.
///
/// This represents a total order of instructions to be applied, including swaps, to produce a
/// circuit that is fully routed.  This structure alone is insufficient; it contains references to a
/// [SabreDAG], which in turn contains references to a [DAGCircuit], and you need the initial
/// [NLayout] object to know where the virtual qubits in the input [DAGCircuit] should be mapped to
/// at the start of the circuit.  The [RoutingResult] object wraps up this object with the other
/// necessary components.
struct Order<'a> {
    /// The order the Sabre nodes get routed in.
    order: Vec<RoutedItem>,
    /// The swaps to apply after the last item of [`order`].  This generally happens within
    /// control-flow blocks.
    final_swaps: Vec<[PhysicalQubit; 2]>,
    /// Flattened list of control-flow node results.  A given [`RoutedItem`] might require some
    /// blocks to produce its complete node.  We store them here, rather than in the [`RoutedItem`],
    /// because control flow is rare, and this way we can keep the struct size of items smaller.
    control_flow: Vec<RoutingResult<'a>>,
}
impl<'a> Order<'a> {
    /// Initialize an empty `Order` with suitable capacity for the given problem.
    #[inline]
    pub fn for_problem(problem: RoutingProblem<'a>) -> Self {
        Self {
            order: Vec::with_capacity(problem.sabre.dag.node_count()),
            final_swaps: Vec::new(),
            control_flow: Vec::new(),
        }
    }

    /// Count the number of swaps inserted at the top level (i.e. without recursing into
    /// control-flow operations).
    #[inline]
    pub fn swap_count(&self) -> usize {
        self.order
            .iter()
            .map(|item| item.initial_swaps().len())
            .sum()
    }
}

/// A complete result from the Sabre routing algorithm, including the initial problem and layout
/// that it searched from.
///
/// The [`Order`] is the calculated result from the analysis (and the [`final_layout`] field is a
/// derived quantity that we simply get for free at the end of the algorithm, so store here), and
/// this struct wraps it up with the problem description and [`initial_layout`] necessary to fully
/// interpret it.
pub struct RoutingResult<'a> {
    problem: RoutingProblem<'a>,
    order: Order<'a>,
    /// The initial layout that the routing algorithm started from.
    pub initial_layout: NLayout,
    /// The layout after the routing algorithm had finished.  This can be rederived from [order] and
    /// [initial_layout], but we get it for free anyway.
    pub final_layout: NLayout,
}
impl RoutingResult<'_> {
    /// Count the number of swaps inserted at the top level (i.e. without recursing into
    /// control-flow operations).
    #[inline]
    pub fn swap_count(&self) -> usize {
        self.order.swap_count()
    }

    fn num_qubits(&self) -> usize {
        self.initial_layout.num_qubits()
    }

    /// Rebuild the physical circuit from the virtual DAG, using the natural width of the target of
    /// this component.
    ///
    /// This is the correct method to call if the [RoutingTarget] represented the entirety of the
    /// device.  If the device was subset (such as for disjoint handling), use [rebuild_onto] with
    /// suitable mappings back to the full-width [PhysicalQubit] instances instead.
    pub fn rebuild(&self) -> PyResult<DAGCircuit> {
        let num_swaps = self.order.swap_count();
        let dag = self.problem.dag.physical_empty_like_with_capacity(
            self.num_qubits(),
            self.problem.dag.num_ops() + num_swaps,
            self.problem.dag.dag().edge_count() + 2 * num_swaps,
            BlocksMode::Drop,
        )?;
        self.rebuild_onto(dag, |q| q)
    }

    /// Construct the routed [DAGCircuit] from the result, placing the operations onto an existing
    /// [DAGCircuit]
    ///
    /// `dag` should be a physical circuit that is the full width of the device, and already contain
    /// all the classical data that is referenced by this circuit (clbits, classical registers,
    /// vars, stretches, global phase, metadata, etc).  The target [DAGCircuit] might have more
    /// qubits than the layouts in this [RoutingResult], for example if the device was subset for
    /// disjoint handling.  Use `map_fn` to map the "physical qubits" in this component to the
    /// actual physical qubits they refer to.
    pub fn rebuild_onto(
        &self,
        dag: DAGCircuit,
        map_fn: impl Fn(PhysicalQubit) -> PhysicalQubit,
    ) -> PyResult<DAGCircuit> {
        let apply_swap = |swap: &[PhysicalQubit; 2],
                          layout: &mut NLayout,
                          dag: &mut DAGCircuitBuilder|
         -> PyResult<NodeIndex> {
            layout.swap_physical(swap[0], swap[1]);
            let swap = PackedInstruction::from_standard_gate(
                StandardGate::Swap,
                None,
                dag.insert_qargs(&[Qubit(map_fn(swap[1]).0), Qubit(map_fn(swap[0]).0)]),
            );
            dag.push_back(swap).map_err(Into::into)
        };
        // The size here is pretty arbitrary, providing it can fit at least 2q operations in.
        let mut apply_scratch = Vec::with_capacity(4);
        let mut apply_op = |inst: &PackedInstruction,
                            layout: &NLayout,
                            dag: &mut DAGCircuitBuilder|
         -> PyResult<NodeIndex> {
            apply_scratch.clear();
            for qubit in self.problem.dag.get_qargs(inst.qubits) {
                apply_scratch.push(Qubit(map_fn(VirtualQubit(qubit.0).to_phys(layout)).0));
            }
            let new_inst = PackedInstruction {
                qubits: dag.insert_qargs(&apply_scratch),
                ..inst.clone()
            };
            dag.push_back(new_inst).map_err(Into::into)
        };

        let mut dag = dag.into_builder();
        let mut layout = self.initial_layout.clone();
        let mut blocks = self.order.control_flow.iter();
        for node in &self.problem.sabre.initial {
            let NodeType::Operation(inst) = &self.problem.dag[*node] else {
                panic!("Sabre DAG should only contain op nodes");
            };
            apply_op(inst, &layout, &mut dag)?;
        }
        for item in &self.order.order {
            for swap in item.initial_swaps() {
                apply_swap(swap, &mut layout, &mut dag)?;
            }
            // In theory, `indices` will always have at least one entry if you're rebuilding the
            // DAG from a Sabre result, because there wouldn't be a Sabre node without at least one
            // DAG node backing it.  That said, we _do_ allow construction of Sabre graphs that have
            // thrown away this information ([SabreDAG::only_interactions]), and there's still a
            // well-defined behaviour to take.
            let split = self.problem.sabre.dag[item.node].indices.split_first();
            let Some((head, rest)) = split else {
                continue;
            };
            let NodeType::Operation(inst) = &self.problem.dag[*head] else {
                panic!("Sabre DAG should only contain op nodes");
            };

            match item.kind {
                RoutedItemKind::Simple => apply_op(inst, &layout, &mut dag)?,
                RoutedItemKind::ControlFlow(num_blocks) => {
                    let mut blocks = blocks
                        .by_ref()
                        .take(num_blocks.get() as usize)
                        .map(|block| block.rebuild())
                        .collect::<Result<Vec<_>, _>>()?;
                    let explicit = self
                        .problem
                        .dag
                        .get_qargs(inst.qubits)
                        .iter()
                        .map(|q| VirtualQubit(q.index() as u32))
                        .collect::<HashSet<_>>();
                    // Collect lists of the qargs that will remain, and the idle qubits that need to
                    // be removed from the DAG, then remove the idle ones.
                    // TODO: this logic of collecting the remaining `qargs` in order is making an
                    // assumption that the later call to `DAGCircuit::remove_qubits` retains
                    // relative ordering of the remaining qubits, but the method doesn't formally
                    // commit to that.
                    let mut qargs = Vec::new();
                    let mut idle = Vec::new();
                    for qubit in 0..self.num_qubits() as u32 {
                        let phys = PhysicalQubit::new(qubit);
                        let virt = phys.to_virt(&layout);
                        let qubit = Qubit(qubit);
                        if explicit.contains(&virt)
                            || blocks
                                .iter()
                                .any(|dag| !dag.is_wire_idle(Wire::Qubit(qubit)))
                        {
                            qargs.push(Qubit(map_fn(phys).0));
                        } else {
                            idle.push(qubit);
                        }
                    }
                    for dag in &mut blocks {
                        dag.remove_qubits(idle.iter().copied())?;
                    }
                    let mut new_op = inst.op.control_flow().clone();
                    if !matches!(
                        &new_op.control_flow,
                        ControlFlow::BreakLoop | ControlFlow::ContinueLoop
                    ) {
                        new_op.num_qubits = blocks[0].num_qubits() as u32;
                    }
                    let blocks = blocks.into_iter().map(|b| dag.add_block(b)).collect();
                    let new_inst = PackedInstruction::from_control_flow(
                        new_op,
                        blocks,
                        dag.insert_qargs(&qargs),
                        inst.clbits,
                        inst.label.as_deref().cloned(),
                    );
                    dag.push_back(new_inst)?
                }
            };
            for node in rest {
                let NodeType::Operation(inst) = &self.problem.dag[*node] else {
                    panic!("sabre DAG should only contain op nodes");
                };
                apply_op(inst, &layout, &mut dag)?;
            }
        }
        for swap in &self.order.final_swaps {
            apply_swap(swap, &mut layout, &mut dag)?;
        }
        debug_assert_eq!(layout, self.final_layout);
        Ok(dag.build())
    }
}

/// A description of the QPU that we're routing to.
#[derive(Clone, Debug)]
pub struct RoutingTarget {
    pub neighbors: Neighbors,
    pub distance: Array2<f64>,
}
impl RoutingTarget {
    pub fn from_neighbors(neighbors: Neighbors) -> Self {
        Self {
            distance: distance_matrix(&neighbors, usize::MAX, false, f64::NAN),
            neighbors,
        }
    }

    #[inline]
    pub fn num_qubits(&self) -> usize {
        self.neighbors.num_qubits()
    }
}

/// Python wrapper for the Rust-space Sabre target object.
///
/// Contains `None` when the target had all-to-all connectivity (in which case the two property
/// methods [coupling_list] and [distance_matrix] also return `None`).
#[pyclass]
#[pyo3(name = "RoutingTarget", module = "qiskit._accelerate.sabre")]
pub struct PyRoutingTarget(pub Option<RoutingTarget>);
#[pymethods]
impl PyRoutingTarget {
    #[new]
    fn py_new() -> Self {
        PyRoutingTarget(None)
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (neighbors, partition) = self
            .0
            .as_ref()
            .map(|tg| tg.neighbors.clone().take())
            .unzip();
        let out_dict = PyDict::new(py);
        out_dict.set_item("neighbors", neighbors)?;
        out_dict.set_item("partition", partition)?;
        Ok(out_dict)
    }

    fn __setstate__(&mut self, value: Bound<PyDict>) -> PyResult<()> {
        let neighbors = value
            .get_item("neighbors")?
            .map(|x| x.extract())
            .transpose()?;
        let partition = value
            .get_item("partition")?
            .map(|x| x.extract())
            .transpose()?;
        let (Some(neighbors), Some(partition)) = (neighbors, partition) else {
            return Ok(());
        };
        let neighbors = Neighbors::from_parts(neighbors, partition)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.0 = Some(RoutingTarget::from_neighbors(neighbors));
        Ok(())
    }

    #[staticmethod]
    pub(crate) fn from_target(target: &Target) -> PyResult<Self> {
        let coupling = match target.coupling_graph() {
            Ok(coupling) => coupling,
            Err(TargetCouplingError::AllToAll) => return Ok(Self(None)),
            Err(e @ TargetCouplingError::MultiQ(_)) => {
                return Err(TranspilerError::new_err(e.to_string()));
            }
        };
        Ok(Self(Some(RoutingTarget::from_neighbors(
            Neighbors::from_coupling(&coupling),
        ))))
    }

    fn coupling_list(&self) -> Option<Vec<[PhysicalQubit; 2]>> {
        use rustworkx_core::petgraph::visit::IntoEdgeReferences;
        self.0.as_ref().map(|target| {
            target
                .neighbors
                .edge_references()
                .map(|edge| [edge.source(), edge.target()])
                .collect()
        })
    }

    fn distance_matrix<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.0.as_ref().map(|target| target.distance.to_pyarray(py))
    }
}

/// Helper record struct for a Sabre routing problem.
///
/// This is mostly just encapsulation to make the nested call sites less verbose.
#[derive(Clone, Copy, Debug)]
pub struct RoutingProblem<'a> {
    pub target: &'a RoutingTarget,
    pub sabre: &'a SabreDAG,
    pub dag: &'a DAGCircuit,
    pub heuristic: &'a Heuristic,
}
impl<'a> RoutingProblem<'a> {
    /// The same problem, but using a different [SabreDAG] representation.
    pub fn with_sabre(mut self, sabre: &'a SabreDAG) -> Self {
        self.sabre = sabre;
        self
    }
}

/// Push a node into the output order if it is physically executable on hardware given the current
/// layout.
///
/// The given `initial_swaps`, if any, will be consumed iff the node is actually routed.  The seed
/// is required because a control-flow operation may need to be recursively routed.
/// If the wait-time heuristic is enabled, routing a two-qubit node advances its wires' ready times.
///
/// Returns `Ok` if the node was routed, and `Err` with the unroutable 2q pair if not.
fn try_route<'a>(
    node_id: NodeIndex,
    initial_swaps: &mut Option<&[[PhysicalQubit; 2]]>,
    problem: RoutingProblem<'a>,
    order: &mut Order<'a>,
    layout: &NLayout,
    ready: &mut VecMap<PhysicalQubit, u32>,
    pair_run: &mut VecMap<PhysicalQubit, PairRun>,
    merge_on: bool,
    seed: u64,
) -> Result<(), [VirtualQubit; 2]> {
    let node = &problem.sabre.dag[node_id];
    if merge_on {
        if let InteractionKind::Synchronize | InteractionKind::ControlFlow(_) = &node.kind
            && let Some(NodeType::Operation(inst)) = node.indices.first().map(|i| &problem.dag[*i])
        {
            let qargs = problem.dag.get_qargs(inst.qubits);
            if qargs.len() > 1 {
                for q in qargs {
                    pair_run[VirtualQubit::new(q.0).to_phys(layout)] = PairRun::NONE;
                }
            }
        }
    }
    let kind = match &node.kind {
        InteractionKind::Synchronize => RoutedItemKind::Simple,
        InteractionKind::TwoQ([a, b]) => {
            let (physical_a, physical_b) = (layout[*a], layout[*b]);
            if !problem
                .target
                .neighbors
                .contains_edge(physical_a, physical_b)
            {
                return Err([*a, *b]);
            }
            if problem.heuristic.wait_time.is_some() {
                let t = ready[physical_a].max(ready[physical_b]) + 1;
                ready[physical_a] = t;
                ready[physical_b] = t;
            }
            if merge_on {
                let (run_a, run_b) = (pair_run[physical_a], pair_run[physical_b]);
                let cost = if run_a.partner == physical_b && run_b.partner == physical_a {
                    (run_a.cost + node.cost_2q).min(MAX_PAIR_RUN_COST)
                } else {
                    node.cost_2q.min(MAX_PAIR_RUN_COST)
                };
                pair_run[physical_a] = PairRun {
                    partner: physical_b,
                    cost,
                };
                pair_run[physical_b] = PairRun {
                    partner: physical_a,
                    cost,
                };
            }
            RoutedItemKind::Simple
        }
        InteractionKind::ControlFlow(blocks) => {
            let dag_node_id = *node
                .indices
                .first()
                .expect("if control-flow interactions are included, so are original DAG indices");
            let NodeType::Operation(inst) = &problem.dag[dag_node_id] else {
                panic!("sabre DAG should only contain op nodes");
            };
            // The control-flow blocks aren't full width, so their "virtual" qubits aren't
            // numbered the same as the full circuit's.  We still need it to route _as if_
            // it's fully expanded with ancillas, though.
            let mut inner_layout =
                NLayout::generate_trivial_layout(problem.target.num_qubits() as u32);
            for (inner, outer) in problem.dag.get_qargs(inst.qubits).iter().enumerate() {
                // The virtual qubit _inside_ the DAG block is mapped to some meaningless
                // physical qubit in our current layout...
                let dummy = VirtualQubit::new(inner as u32).to_phys(&inner_layout);
                // ... and we want it to be mapped to the current physical qubit of the
                // corresponding outer virtual qubit.  We don't care where the dummy goes.
                let actual = VirtualQubit::new(outer.index() as u32).to_phys(layout);
                inner_layout.swap_physical(dummy, actual);
            }
            order.control_flow.extend(blocks.iter().map(|(sabre, dag)| {
                let problem = RoutingProblem {
                    sabre,
                    dag,
                    ..problem
                };
                route_control_flow_block(problem, &inner_layout, seed)
            }));
            RoutedItemKind::ControlFlow((blocks.len() as u32).into())
        }
    };
    order.order.push(RoutedItem {
        initial_swaps: initial_swaps.take().map(Box::from),
        node: node_id,
        kind,
    });
    Ok(())
}

/// Inner worker to route a control-flow block.  Since control-flow blocks are routed to
/// restore the layout at the end of themselves, and the recursive calls spawn their own
/// tracking states, this does not affect the outer state.
fn route_control_flow_block<'a>(
    problem: RoutingProblem<'a>,
    layout: &NLayout,
    seed: u64,
) -> RoutingResult<'a> {
    let mut result = swap_map_trial(problem, layout, seed);
    // For now, we always append a swap circuit that gets the inner block back to the
    // parent's layout.
    result.order.final_swaps = token_swapper(
        &problem.target.neighbors,
        // Map physical location in the final layout from the inner routing to the current
        // location in the outer routing.
        result
            .final_layout
            .iter_physical()
            .map(|(p, v)| (p, v.to_phys(layout)))
            .collect(),
        Some(SWAP_EPILOGUE_TRIALS),
        Some(seed),
        None,
    )
    .unwrap()
    .into_iter()
    .map(|(l, r)| {
        [
            PhysicalQubit::new(l.index() as u32),
            PhysicalQubit::new(r.index() as u32),
        ]
    })
    .collect();
    result.final_layout = layout.clone();
    result
}

/// Mark all the outgoing edges of the given node as "satisfied" for the topological visitor, and
/// mark the given node as "complete".
///
/// Calls the callback function with a node at the point that node becomes fully satisfied.
fn satisfy_successor_edges(
    node: NodeIndex,
    sabre: &SabreDAG,
    predecessors: &mut VecMap<NodeIndex, u32>,
    mut callback: impl FnMut(NodeIndex),
) {
    predecessors[node] = u32::MAX;
    for successor in sabre.dag.neighbors_directed(node, Direction::Outgoing) {
        predecessors[successor] -= 1;
        if predecessors[successor] == 0 {
            callback(successor);
        }
    }
}

/// Whether neither qubit of a gate is active in the layer.
#[inline]
fn is_free(layer: &Layer, qubits: [VirtualQubit; 2]) -> bool {
    layer.node_of(qubits[0]).is_none() && layer.node_of(qubits[1]).is_none()
}

/// Put an unroutable two-qubit node whose predecessors are all routed into the front layer.  The
/// commutation-aware [SabreDAG] can have several such nodes on one qubit; of a node and a front-layer
/// node it collides with on one qubit, the one whose qubits are closer takes the front place.  The
/// other waits in `deferred` under both of its qubits (and joins the first lookahead layer if it fits
/// there) until it becomes routable or the colliding nodes leave the front.
fn place_in_front(
    problem: RoutingProblem,
    layers: &mut Layers,
    layout: &NLayout,
    deferred: &mut [Vec<NodeIndex>],
    node: NodeIndex,
    qubits: [VirtualQubit; 2],
) {
    let front = layers.front();
    match (front.node_of(qubits[0]), front.node_of(qubits[1])) {
        (None, None) => {
            layers.insert(0, node, qubits, layout);
            return;
        }
        (Some(other), None) | (None, Some(other)) => {
            // A closer node takes the front place of the one it collides with on one qubit.
            let InteractionKind::TwoQ(other_qubits) = problem.sabre.dag[other].kind else {
                panic!("only two-qubit nodes are in the front layer");
            };
            let dist = |q: [VirtualQubit; 2]| {
                problem.target.distance[[layout[q[0]].index(), layout[q[1]].index()]]
            };
            if dist(qubits) < dist(other_qubits) {
                layers.remove(other, layout);
                layers.insert(0, node, qubits, layout);
                defer(layers, layout, deferred, other, other_qubits);
                return;
            }
        }
        (Some(_), Some(_)) => (),
    }
    defer(layers, layout, deferred, node, qubits);
}

/// Put a ready two-qubit node that has a front-layer node on at least one of its qubits into the
/// deferred lists of both its qubits.
fn defer(
    layers: &mut Layers,
    layout: &NLayout,
    deferred: &mut [Vec<NodeIndex>],
    node: NodeIndex,
    qubits: [VirtualQubit; 2],
) {
    for q in qubits {
        deferred[q.index()].push(node);
    }
    if layers.num_layers().get() > 1 && is_free(&layers.layers()[1], qubits) {
        layers.insert(1, node, qubits, layout);
    }
}

/// Long-term internal state of the Sabre routing algorithm.
///
/// This includes all the scratch space and tracking that we use over the course of many swap
/// insertions, but doesn't include ephemeral state that never needs to leave the main loop.  This
/// is mostly just a convenience, so we don't have to pass everything from function to function.
struct State {
    layout: NLayout,
    layers: Layers,
    /// How many predecessors still need to be satisfied for each node index before it can enter the
    /// layer at the same index.
    ///
    /// We store `u32::MAX` when a node has passed entirely through a layer; that is, it is neither
    /// "yet to see" nor "in the layer".
    predecessors: Box<[VecMap<NodeIndex, u32>]>,
    decay: VecMap<PhysicalQubit, f64>,
    /// Visit order for updates to the front- and lookahead-layer structure.
    visit: VecDeque<NodeIndex>,
    /// Temporary storage for instructions that are capable of being added to a layer (i.e. 2q
    /// gates) and were newly seen in the previous layer's visit.
    reached_previous_layer: Vec<NodeIndex>,
    /// Reusable allocated storage space for accumulating and scoring swaps.  This is owned as part
    /// of the general state to avoid reallocation costs.
    swap_scores: Vec<([PhysicalQubit; 2], f64)>,
    /// Reusable allocated storage space for tracking the current best swaps.  This is owned as
    /// part of the general state to avoid reallocation costs.
    best_swaps: Vec<[PhysicalQubit; 2]>,
    /// Estimated 2q-schedule time at which each physical qubit becomes free, given everything
    /// routed (and every swap chosen) so far in this trial.  Only maintained when the wait-time
    /// heuristic is enabled.
    ready: VecMap<PhysicalQubit, u32>,
    /// Old `ready` values of qubits touched since the last routed node, so the release valve can
    /// unwind them.  A stack (pop in reverse; qubits can repeat) beats snapshotting `ready` every
    /// node.  Lives here rather than with `current_swaps` so we reuse the allocation.
    ready_undo: Vec<(PhysicalQubit, u32)>,
    /// For each physical qubit, the partner and estimated native cost of the two-qubit run routed
    /// last on it, if nothing else has touched the qubit since.  A swap on a pair whose two qubits
    /// point at each other directly follows that run, and the optimization stage merges the two.
    /// Only maintained when the swap-merge heuristic is enabled.
    pair_run: VecMap<PhysicalQubit, PairRun>,
    /// Old `pair_run` values of qubits touched by swaps since the last routed node (as
    /// `ready_undo`).
    pair_run_undo: Vec<(PhysicalQubit, PairRun)>,
    /// Reusable storage for the candidate swaps (index in `swap_scores`) that directly follow a
    /// pair run on the same qubits, with the run's estimated native cost.
    merge_runs: Vec<(usize, u32)>,
    /// Whether this trial scores swaps with the swap-merge bonus: on in the routing trials whose
    /// seed has its top bit set, a uniformly random half (see [Heuristic::with_swap_merge]), so
    /// that the trial selection decides where the bonus helps; always off in the layout search's
    /// passes over the interaction-only DAG.
    merge_on: bool,
    /// Whether this trial scores waits with the alternative wait-time term (see
    /// [Heuristic::with_wait_alt]): on in the routing trials whose seed's two highest bits are
    /// `01`, a uniformly random half of the trials without `merge_on`; always off in the layout
    /// search.
    wait_alt: bool,
    /// For each virtual qubit, the deferred nodes on it (see [place_in_front]).
    deferred: Box<[Vec<NodeIndex>]>,
    /// Virtual qubits of front-layer nodes routed in the current update, whose deferred nodes may
    /// now enter the front layer.
    freed: Vec<VirtualQubit>,
    rng: Pcg64Mcg,
    seed: u64,
}

impl State {
    /// Initialize a new state and routing order.
    ///
    /// This routes all initially routable instructions, and fully prepares the layer structures for
    /// subsequent delta updating.
    fn begin(problem: RoutingProblem, layout: NLayout, seed: u64) -> (Self, Order) {
        let mut order = Order::for_problem(problem);
        let num_qubits: u32 = problem.target.num_qubits().try_into().unwrap();
        let mut ready = vec![0; num_qubits as usize].into();
        let mut pair_run = vec![PairRun::NONE; num_qubits as usize].into();
        let rng = Pcg64Mcg::seed_from_u64(seed);
        let merge_on = problem.heuristic.swap_merge.is_some()
            && !problem.sabre.interactions_only
            && seed >> 63 == 1;
        let wait_alt = problem.heuristic.wait_alt.is_some()
            && !problem.sabre.interactions_only
            && seed >> 62 == 1;
        let num_layers = 1 + problem
            .heuristic
            .lookahead
            .as_ref()
            .map(|lookahead| lookahead.num_layers())
            .unwrap_or(0);
        let mut layers = Layers::new(
            num_layers,
            num_qubits,
            problem.sabre.dag.node_count() as u32,
        );

        // Initialise the layer structures.  This has slightly different logic to subsequent delta
        // updates, because in this first step, we need to set the entire frontiers at every level,
        // including the frontiers advanced beyond instructions that are immediately routable.
        // After that point, layers only updated because of a `TwoQ` gate moving in the layer
        // structure, and in those cases, we know that each time we stop the visit to insert a node
        // in a layer, it must already have been in the following layer.
        let mut visit = VecDeque::new();
        let mut predecessors = vec![VecMap::from(vec![0; problem.sabre.dag.node_count()])];
        let mut deferred: Box<[Vec<NodeIndex>]> = vec![Vec::new(); num_qubits as usize].into();

        // First, this is the general structure of the graph before we start doing anything.
        for edge in problem.sabre.dag.edge_references() {
            predecessors[0][edge.target()] += 1;
        }

        // Route any available initial gates, to populate the front layer.
        visit.extend(problem.sabre.first_layer.iter().copied());
        while let Some(node) = visit.pop_front() {
            match try_route(
                node,
                &mut None,
                problem,
                &mut order,
                &layout,
                &mut ready,
                &mut pair_run,
                merge_on,
                seed,
            ) {
                Ok(()) => satisfy_successor_edges(
                    node,
                    problem.sabre,
                    &mut predecessors[0],
                    |satisfied| visit.push_back(satisfied),
                ),
                Err(qubits) => {
                    place_in_front(problem, &mut layers, &layout, &mut deferred, node, qubits)
                }
            }
        }

        // For the rest of the layers, we start from the topological state of the previous layer,
        // but consider all 2q gates in the previous layer to _also_ be satisfied.  We don't need
        // the `new_in_layer` tracker yet because everything in the previous layer is new.
        for num_layer in 1..num_layers {
            let mut these_predecessors = predecessors
                .last()
                .expect("we always have at least the front layer")
                .clone();
            let mut previous: Vec<NodeIndex> = layers.layers()[num_layer as usize - 1]
                .iter_gates()
                .map(|(node, _)| node)
                .collect();
            if num_layer == 1 {
                // Deferred nodes are in the front layer as far as the lookahead is concerned.
                let mut seen = HashSet::new();
                for &node in deferred.iter().flatten() {
                    if seen.insert(node) && !previous.contains(&node) {
                        previous.push(node);
                    }
                }
            }
            for node in previous {
                satisfy_successor_edges(
                    node,
                    problem.sabre,
                    &mut these_predecessors,
                    |satisfied| visit.push_back(satisfied),
                );
            }
            while let Some(node) = visit.pop_front() {
                match &problem.sabre.dag[node].kind {
                    InteractionKind::Synchronize | InteractionKind::ControlFlow(_) => {
                        satisfy_successor_edges(
                            node,
                            problem.sabre,
                            &mut these_predecessors,
                            |satisfied| visit.push_back(satisfied),
                        );
                    }
                    InteractionKind::TwoQ(qubits) => {
                        if is_free(&layers.layers()[num_layer as usize], *qubits) {
                            layers.insert(num_layer, node, *qubits, &layout)
                        }
                    }
                }
            }
            predecessors.push(these_predecessors);
        }

        let state = State {
            predecessors: predecessors.into(),
            decay: vec![1.; num_qubits as usize].into(),
            layers,
            layout,
            visit,
            reached_previous_layer: Vec::new(),
            swap_scores: Vec::with_capacity(problem.target.neighbors.edge_count() / 2),
            best_swaps: Vec::new(),
            ready,
            ready_undo: Vec::new(),
            pair_run,
            pair_run_undo: Vec::new(),
            merge_runs: Vec::new(),
            merge_on,
            wait_alt,
            deferred,
            freed: Vec::new(),
            rng,
            seed,
        };
        (state, order)
    }

    /// Advance the ready times of the wires of a swap applied at the current layout.  This is a
    /// no-op unless the wait-time heuristic is enabled.
    #[inline]
    fn update_ready_times_on_swap(&mut self, problem: RoutingProblem, swap: [PhysicalQubit; 2]) {
        if self.merge_on {
            for q in swap {
                self.pair_run_undo.push((q, self.pair_run[q]));
                self.pair_run[q] = PairRun::NONE;
            }
        }
        let Some(WaitTimeHeuristic { swap_cost, .. }) = problem.heuristic.wait_time else {
            return;
        };
        let [a, b] = swap;
        self.ready_undo.push((a, self.ready[a]));
        self.ready_undo.push((b, self.ready[b]));
        let t = self.ready[a].max(self.ready[b]) + swap_cost;
        self.ready[a] = t;
        self.ready[b] = t;
    }

    /// Apply a swap to the program-state structures (front layer, extended set and current
    /// layout).
    #[inline]
    fn apply_swap(&mut self, swap: [PhysicalQubit; 2]) {
        self.layers.apply_swap(swap);
        self.layout.swap_physical(swap[0], swap[1]);
    }

    /// Return the node, if any, that is on this qubit and is routable with the current layout.
    #[inline]
    fn routable_node_on_qubit(
        &self,
        problem: RoutingProblem,
        qubit: PhysicalQubit,
    ) -> Option<NodeIndex> {
        let front = self.layers.front();
        let other = front.other_qubit(qubit)?;
        problem
            .target
            .neighbors
            .contains_edge(qubit, other)
            .then_some(
                front
                    .node_of(self.layout[qubit])
                    .expect("already checked qubit is active"),
            )
    }

    /// Collect the deferred nodes on this qubit that are routable with the current layout.
    fn routable_deferred_on_qubit(
        &self,
        problem: RoutingProblem,
        qubit: PhysicalQubit,
        out: &mut Vec<NodeIndex>,
    ) {
        for &node in &self.deferred[self.layout[qubit].index()] {
            if let InteractionKind::TwoQ([a, b]) = problem.sabre.dag[node].kind
                && problem
                    .target
                    .neighbors
                    .contains_edge(self.layout[a], self.layout[b])
                && !out.contains(&node)
            {
                out.push(node);
            }
        }
    }

    /// Take a node out of the deferred lists (and the lookahead layer, if it is there).
    fn undefer(&mut self, node: NodeIndex, qubits: [VirtualQubit; 2]) {
        for q in qubits {
            self.deferred[q.index()].retain(|n| *n != node);
        }
        self.layers.remove(node, &self.layout);
    }

    /// Update the topological frontiers of each layer caused by the given front-layer nodes
    /// becoming routable.
    ///
    /// # Panics
    ///
    /// If any node in `nodes` is not both in the front layer and routable.
    fn update_route<'a>(
        &mut self,
        problem: RoutingProblem<'a>,
        order: &mut Order<'a>,
        nodes: &[NodeIndex],
        deferred_nodes: &[NodeIndex],
        mut initial_swaps: Option<&[[PhysicalQubit; 2]]>,
    ) {
        // The delta-updates to layers only works if we know that we're starting the update from a
        // set of nodes that are in the front layer, and the rest of the layer structure is already
        // fully initialised.
        for &node in nodes {
            assert_eq!(
                self.layers.remove(node, &self.layout),
                Some(0),
                "only nodes in the front layer can begin a routing update",
            );
            if let InteractionKind::TwoQ(qubits) = problem.sabre.dag[node].kind {
                self.freed.extend(qubits);
            }
            try_route(
                node,
                &mut initial_swaps,
                problem,
                order,
                &self.layout,
                &mut self.ready,
                &mut self.pair_run,
                self.merge_on,
                self.seed,
            )
            .expect("incoming nodes must be routable");
            satisfy_successor_edges(
                node,
                problem.sabre,
                &mut self.predecessors[0],
                |satisfied| self.visit.push_back(satisfied),
            )
        }
        for &node in deferred_nodes {
            let InteractionKind::TwoQ(qubits) = problem.sabre.dag[node].kind else {
                panic!("only two-qubit nodes are deferred");
            };
            self.undefer(node, qubits);
            try_route(
                node,
                &mut initial_swaps,
                problem,
                order,
                &self.layout,
                &mut self.ready,
                &mut self.pair_run,
                self.merge_on,
                self.seed,
            )
            .expect("incoming nodes must be routable");
            satisfy_successor_edges(
                node,
                problem.sabre,
                &mut self.predecessors[0],
                |satisfied| self.visit.push_back(satisfied),
            )
        }
        let sabre_dag = &problem.sabre.dag;
        loop {
            while let Some(node) = self.visit.pop_front() {
                if self.layers.num_layers().get() > 1
                    && let InteractionKind::TwoQ(_) = &sabre_dag[node].kind
                {
                    self.layers.remove(node, &self.layout);
                    self.reached_previous_layer.push(node);
                }
                match try_route(
                    node,
                    &mut initial_swaps,
                    problem,
                    order,
                    &self.layout,
                    &mut self.ready,
                    &mut self.pair_run,
                    self.merge_on,
                    self.seed,
                ) {
                    Ok(()) => satisfy_successor_edges(
                        node,
                        problem.sabre,
                        &mut self.predecessors[0],
                        |satisfied| self.visit.push_back(satisfied),
                    ),
                    Err(qubits) => place_in_front(
                        problem,
                        &mut self.layers,
                        &self.layout,
                        &mut self.deferred,
                        node,
                        qubits,
                    ),
                }
            }
            let Some(q) = self.freed.pop() else {
                // A deferred node can be left with no front node to wait for (its blocker was
                // displaced); once the front layer is empty, nothing else would release it.
                if self.layers.front().is_empty()
                    && let Some(q) = self.deferred.iter().position(|d| !d.is_empty())
                {
                    self.freed.push(VirtualQubit(q as u32));
                    continue;
                }
                break;
            };
            // The deferred nodes on a qubit that left the front layer: route them if they are
            // routable, then move the closest one that fits into the front layer.
            let mut i = 0;
            let mut closest: Option<(f64, NodeIndex, [VirtualQubit; 2])> = None;
            while i < self.deferred[q.index()].len() {
                let node = self.deferred[q.index()][i];
                let InteractionKind::TwoQ(qubits) = sabre_dag[node].kind else {
                    panic!("only two-qubit nodes are deferred");
                };
                if problem
                    .target
                    .neighbors
                    .contains_edge(self.layout[qubits[0]], self.layout[qubits[1]])
                {
                    self.undefer(node, qubits);
                    try_route(
                        node,
                        &mut initial_swaps,
                        problem,
                        order,
                        &self.layout,
                        &mut self.ready,
                        &mut self.pair_run,
                        self.merge_on,
                        self.seed,
                    )
                    .expect("checked routable");
                    satisfy_successor_edges(
                        node,
                        problem.sabre,
                        &mut self.predecessors[0],
                        |satisfied| self.visit.push_back(satisfied),
                    );
                } else {
                    if is_free(self.layers.front(), qubits) {
                        let d = problem.target.distance[[
                            self.layout[qubits[0]].index(),
                            self.layout[qubits[1]].index(),
                        ]];
                        if closest.is_none_or(|(best, _, _)| d < best) {
                            closest = Some((d, node, qubits));
                        }
                    }
                    i += 1;
                }
            }
            if let Some((_, node, qubits)) = closest {
                self.undefer(node, qubits);
                self.layers.insert(0, node, qubits, &self.layout);
            }
        }

        for num_layer in 1..self.layers.num_layers().get() {
            if self.reached_previous_layer.is_empty() {
                break;
            }
            let [prev_predecessors, predecessors] =
                &mut self.predecessors[num_layer as usize - 1..num_layer as usize + 1]
            else {
                panic!("not enough predecessor trackers in self");
            };
            for node in self.reached_previous_layer.drain(..) {
                satisfy_successor_edges(node, problem.sabre, predecessors, |satisfied| {
                    // We only want to visit the `satisfied` node at our own level if its
                    // predecessor is actually in the layer structure of the previous level.  If
                    // it passed completely through the previous level, then we're going to see the
                    // successor later in `reached_previous_layer`, so it's not eligible for
                    // visiting to add to our own layer.
                    if prev_predecessors[node] != u32::MAX {
                        self.visit.push_back(satisfied);
                    }
                })
            }
            while let Some(node) = self.visit.pop_front() {
                match &sabre_dag[node].kind {
                    InteractionKind::Synchronize | InteractionKind::ControlFlow(_) => {
                        satisfy_successor_edges(node, problem.sabre, predecessors, |satisfied| {
                            self.visit.push_back(satisfied)
                        });
                    }
                    InteractionKind::TwoQ(qubits) => {
                        if is_free(&self.layers.layers()[num_layer as usize], *qubits) {
                            self.layers.insert(num_layer, node, *qubits, &self.layout);
                        }
                        if num_layer < self.layers.num_layers().get() - 1 {
                            self.reached_previous_layer.push(node);
                        }
                    }
                }
            }
        }
        assert!(
            initial_swaps.is_none(),
            "if initial swaps are given, at least one node must be known to be routable"
        );
    }

    /// Add swaps to the current set that greedily bring the nearest node together.  This is a
    /// "release valve" mechanism; it ignores all the Sabre heuristics and forces progress, so we
    /// can't get permanently stuck.
    fn force_enable_closest_node(
        &mut self,
        problem: RoutingProblem,
        current_swaps: &mut Vec<[PhysicalQubit; 2]>,
    ) -> SmallVec<[NodeIndex; 2]> {
        let (closest_node, qubits) = {
            let dist = &problem.target.distance;
            self.layers
                .front()
                .iter_gates()
                .map(|(node, virtuals)| (node, virtuals.map(|q| self.layout[q])))
                .min_by(|(_, qubits_a), (_, qubits_b)| {
                    dist[[qubits_a[0].index(), qubits_a[1].index()]]
                        .partial_cmp(&dist[[qubits_b[0].index(), qubits_b[1].index()]])
                        .unwrap_or(Ordering::Equal)
                })
                .expect("front layer is never empty, except when routing is complete")
        };
        let shortest_path = {
            let mut shortest_paths: DictMap<PhysicalQubit, Vec<PhysicalQubit>> = DictMap::new();
            (dijkstra(
                &problem.target.neighbors,
                qubits[0],
                Some(qubits[1]),
                |_| Ok(1.),
                Some(&mut shortest_paths),
            ) as Result<Vec<_>, Infallible>)
                .expect("error is infallible");
            shortest_paths
                .swap_remove(&qubits[1])
                .expect("target is required to be connected")
        };
        // Insert greedy swaps along that shortest path, splitting them between moving the left side
        // and moving the right side to minimise the depth.  One side needs to move up to the split
        // point and the other can stop one short because the gate will be routable then.
        let split: usize = shortest_path.len() / 2;
        current_swaps.reserve(shortest_path.len() - 2);
        for i in 0..split {
            current_swaps.push([shortest_path[i], shortest_path[i + 1]]);
        }
        for i in 0..split - 1 {
            let end = shortest_path.len() - 1 - i;
            current_swaps.push([shortest_path[end], shortest_path[end - 1]]);
        }
        current_swaps.iter().for_each(|&swap| {
            self.apply_swap(swap);
            self.update_ready_times_on_swap(problem, swap);
        });

        // If we apply a single swap it could be that we route 2 nodes; that is a setup like
        //  A - B - A - B
        // and we swap the middle two qubits. This cannot happen if we apply 2 or more swaps.
        match current_swaps.as_slice() {
            [swap] => swap
                .iter()
                .filter_map(|q| self.routable_node_on_qubit(problem, *q))
                .collect(),
            _ => smallvec![closest_node],
        }
    }

    /// Return the swap of two virtual qubits that produces the best score of all possible swaps.
    fn choose_best_swap(&mut self, problem: RoutingProblem) -> [PhysicalQubit; 2] {
        // Obtain all candidate swaps from the front layer.  A coupling-map edge is a candidate
        // swap if it involves at least one active qubit (i.e. it must affect the "basic"
        // heuristic), and if it involves two active qubits, we choose the `swap[0] < swap[1]` form
        // to make a canonical choice.
        //
        // With the swap-merge bonus on, also list the candidates on a pair whose two qubits point
        // at each other in `pair_run` (the only ones the bonus changes), found from either qubit.
        self.swap_scores.clear();
        self.merge_runs.clear();
        let merge = problem.heuristic.swap_merge.is_some() && self.merge_on;
        for phys in self.layers.front().iter_active(&self.layout) {
            let start = self.swap_scores.len();
            for &neighbor in problem.target.neighbors[phys].iter() {
                if neighbor > phys || !self.layers.front().is_active(neighbor) {
                    self.swap_scores.push(([phys, neighbor], 0.0));
                }
            }
            if merge {
                let last = self.pair_run[phys];
                if last.partner != PairRun::NONE.partner
                    && self.pair_run[last.partner].partner == phys
                    && let Some(offset) = self.swap_scores[start..]
                        .iter()
                        .position(|(swap, _)| swap[1] == last.partner)
                {
                    self.merge_runs.push((start + offset, last.cost));
                }
            }
        }

        let dist = &problem.target.distance.view();
        let mut absolute_score = 0.0;

        if let Some(BasicHeuristic { weight, scale }) = problem.heuristic.basic {
            let front = self.layers.front();
            let weight = match scale {
                SetScaling::Constant => weight,
                SetScaling::Size => {
                    if front.is_empty() {
                        0.0
                    } else {
                        weight / (front.len() as f64)
                    }
                }
            };
            if problem.heuristic.decay.is_some() {
                absolute_score += weight * front.total_score(&self.layout, dist);
            }
            for (swap, score) in self.swap_scores.iter_mut() {
                *score += weight * front.score(*swap, dist);
            }
        }

        if let Some(lookahead) = &problem.heuristic.lookahead {
            for (layer, weight) in self.layers.layers()[1..].iter().zip(lookahead.weights()) {
                let weight = match lookahead.scale {
                    SetScaling::Constant => *weight,
                    SetScaling::Size => {
                        if layer.is_empty() {
                            0.0
                        } else {
                            *weight / (layer.len() as f64)
                        }
                    }
                };
                if problem.heuristic.decay.is_some() {
                    absolute_score += weight * layer.total_score(&self.layout, dist);
                }
                for (swap, score) in self.swap_scores.iter_mut() {
                    *score += weight * layer.score(*swap, dist);
                }
            }
        }

        if let Some(DecayHeuristic { .. }) = problem.heuristic.decay {
            for (swap, score) in self.swap_scores.iter_mut() {
                *score = (absolute_score + *score) * self.decay[swap[0]].max(self.decay[swap[1]]);
            }
        }

        if let Some(WaitTimeHeuristic { weight, .. }) = problem.heuristic.wait_time {
            // Each swap also pays for the time it waits before both its wires are free.
            if let Some((scale, cap)) = problem.heuristic.wait_alt
                && self.wait_alt
            {
                let ready = &self.ready;
                let weight = weight * scale;
                let floor = self
                    .swap_scores
                    .iter()
                    .map(|(swap, _)| ready[swap[0]].max(ready[swap[1]]))
                    .min()
                    .unwrap_or(0);
                let limit = weight * f64::from(floor) + cap;
                for (swap, score) in self.swap_scores.iter_mut() {
                    *score += (weight * f64::from(ready[swap[0]].max(ready[swap[1]]))).min(limit);
                }
            } else {
                for (swap, score) in self.swap_scores.iter_mut() {
                    *score += weight * f64::from(self.ready[swap[0]].max(self.ready[swap[1]]));
                }
            }
        }

        if let Some(weight) = problem.heuristic.swap_merge
            && self.merge_on
        {
            for &(index, run_cost) in self.merge_runs.iter() {
                self.swap_scores[index].1 -= weight * f64::from(merge_saving(run_cost));
            }
        }

        let mut min_score = f64::INFINITY;
        let epsilon = problem.heuristic.best_epsilon;
        for &(swap, score) in self.swap_scores.iter() {
            if score - min_score < -epsilon {
                min_score = score;
                self.best_swaps.clear();
                self.best_swaps.push(swap);
            } else if (score - min_score).abs() <= epsilon {
                self.best_swaps.push(swap);
            }
        }
        *self.best_swaps.choose(&mut self.rng).unwrap()
    }
}

/// Run Sabre swap on a circuit
///
/// Returns:
///     A two-tuple of the newly routed :class:`.DAGCircuit`, and the layout that maps virtual
///     qubits to their assigned physical qubits at the *end* of the circuit execution.
#[pyfunction(name = "sabre_routing")]
#[pyo3(signature=(dag, target, heuristic, initial_layout, num_trials, seed=None, run_in_parallel=None))]
pub fn py_sabre_routing(
    dag: &PyDAGCircuit,
    target: &PyRoutingTarget,
    heuristic: &Heuristic,
    initial_layout: &NLayout,
    num_trials: usize,
    seed: Option<u64>,
    run_in_parallel: Option<bool>,
) -> PyResult<(PyDAGCircuit, NLayout)> {
    sabre_routing(
        dag.try_read()?,
        target,
        heuristic,
        initial_layout,
        num_trials,
        seed,
        run_in_parallel,
    )
    .map(|(out_dag, layout)| {
        // Preserve metadata
        (
            PyDAGCircuit::from_dagcircuit_with_cloned_metadata(out_dag, dag),
            layout,
        )
    })
}

pub fn sabre_routing(
    dag: &DAGCircuit,
    target: &PyRoutingTarget,
    heuristic: &Heuristic,
    initial_layout: &NLayout,
    num_trials: usize,
    seed: Option<u64>,
    run_in_parallel: Option<bool>,
) -> PyResult<(DAGCircuit, NLayout)> {
    let Some(target) = target.0.as_ref() else {
        // All-to-all coupling.
        return Ok((dag.clone(), initial_layout.clone()));
    };
    let sabre = SabreDAG::from_dag(dag)?;
    let result = swap_map(
        RoutingProblem {
            target,
            sabre: &sabre,
            dag,
            heuristic,
        },
        initial_layout,
        seed,
        num_trials,
        run_in_parallel,
    );
    result.rebuild().map(|dag| (dag, result.final_layout))
}

/// Run (potentially in parallel) several trials of the Sabre routing algorithm on the given
/// problem and return the one with fewest swaps.
pub fn swap_map<'a>(
    problem: RoutingProblem<'a>,
    initial_layout: &'_ NLayout,
    seed: Option<u64>,
    num_trials: usize,
    run_in_parallel: Option<bool>,
) -> RoutingResult<'a> {
    let seeds = match seed {
        Some(seed) => Pcg64Mcg::seed_from_u64(seed),
        None => Pcg64Mcg::try_from_rng(&mut SysRng).unwrap(),
    }
    .sample_iter(&rand::distr::StandardUniform)
    .take(num_trials)
    .collect::<Vec<_>>();

    CondIterator::new(
        seeds,
        num_trials > 1
            && run_in_parallel.unwrap_or_else(|| getenv_use_multiple_threads() && num_trials > 1),
    )
    .map(|seed| swap_map_trial(problem, initial_layout, seed))
    .enumerate()
    .map(|(index, result)| ((trial_score(&result), index), result))
    .min_by(|(a, _), (b, _)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
    .map(|(_, result)| result)
    .expect("must have at least one trial")
}

/// Estimated native two-qubit gates saved when a swap merges into a preceding run of estimated
/// native cost `run_cost` on the same pair: the run and the swap separately cost `run_cost + 3`,
/// the merged block at most [MAX_PAIR_RUN_COST].
fn merge_saving(run_cost: u32) -> u32 {
    run_cost.min(MAX_PAIR_RUN_COST)
}

/// Native two-qubit cost of an inserted swap (three CX/CZ).
const SWAP_NATIVE_COST: u32 = 3;
/// Most native two-qubit gates a run of operations on one qubit pair needs once the optimization
/// stage's two-qubit peephole pass has resynthesised it: any two-qubit unitary takes at most 3.
const MAX_PAIR_RUN_COST: u32 = 3;

/// The routing-trial selection score of a result: lower is better.  With no
/// [Heuristic::trial_weights], this is the swap count.
fn trial_score(result: &RoutingResult) -> f64 {
    let swaps = result.order.swap_count() as f64;
    let Some((depth_weight, count_weight, swap_weight)) = result.problem.heuristic.trial_weights
    else {
        return swaps;
    };
    let (depth, count) = routed_native_estimate(result);
    depth_weight * (1.0 + depth as f64).ln()
        + count_weight * (1.0 + count as f64).ln()
        + swap_weight * swaps
}

/// Estimate the native two-qubit depth and count of the top level of a routed result, by
/// replaying its order on the physical qubits.  A routed two-qubit node costs the estimated native
/// count of the gates it contracts (`SabreNode::cost_2q`), a swap [SWAP_NATIVE_COST];
/// consecutive operations on the same physical pair (most often a gate and the swap after it)
/// form one pair run, which costs at most [MAX_PAIR_RUN_COST].
/// Other multi-qubit nodes synchronise their qubits and break runs.  One-qubit operations and
/// classical wires are ignored.
fn routed_native_estimate(result: &RoutingResult) -> (u32, u64) {
    let num_qubits = result.initial_layout.num_qubits();
    let mut qubits = vec![ReplayQubit::default(); num_qubits];
    let mut count = 0u64;
    let mut layout = result.initial_layout.clone();
    let mut push_pair = |qubits: &mut [ReplayQubit], a: PhysicalQubit, b: PhysicalQubit, cost: u32| {
        let (a, b) = (a.index(), b.index());
        let (qa, qb) = (qubits[a], qubits[b]);
        let (start, cost) =
            if qa.partner as usize == b && qb.partner as usize == a && qa.start == qb.start {
                let total = (qa.cost + cost).min(MAX_PAIR_RUN_COST);
                count += u64::from(total - qa.cost);
                (qa.start, total)
            } else {
                let cost = cost.min(MAX_PAIR_RUN_COST);
                count += u64::from(cost);
                (qa.ready.max(qb.ready), cost)
            };
        qubits[a] = ReplayQubit {
            ready: start + cost,
            partner: b as u32,
            start,
            cost,
        };
        qubits[b] = ReplayQubit {
            ready: start + cost,
            partner: a as u32,
            start,
            cost,
        };
    };
    let sabre = result.problem.sabre;
    for item in &result.order.order {
        for swap in item.initial_swaps() {
            push_pair(&mut qubits, swap[0], swap[1], SWAP_NATIVE_COST);
            layout.swap_physical(swap[0], swap[1]);
        }
        if let Some(([a, b], cost)) = sabre.two_q[item.node.index()] {
            push_pair(&mut qubits, a.to_phys(&layout), b.to_phys(&layout), cost);
            continue;
        }
        // A `Synchronize` or `ControlFlow` node.
        let Some(head) = sabre.dag[item.node].indices.first() else {
            continue;
        };
        let NodeType::Operation(inst) = &result.problem.dag[*head] else {
            continue;
        };
        let qargs = result.problem.dag.get_qargs(inst.qubits);
        let phys = |q: &Qubit| VirtualQubit(q.0).to_phys(&layout).index();
        let level = qargs.iter().map(|q| qubits[phys(q)].ready).max().unwrap_or(0);
        for q in qargs {
            qubits[phys(q)] = ReplayQubit {
                ready: level,
                ..ReplayQubit::default()
            };
        }
    }
    for swap in &result.order.final_swaps {
        push_pair(&mut qubits, swap[0], swap[1], SWAP_NATIVE_COST);
    }
    drop(push_pair);
    (qubits.iter().map(|q| q.ready).max().unwrap_or(0), count)
}

/// The pair run that ends on a physical qubit (see `State::pair_run`): its partner, or
/// [PairRun::NONE]'s if none does, and its estimated native cost.
#[derive(Clone, Copy)]
struct PairRun {
    partner: PhysicalQubit,
    cost: u32,
}
impl PairRun {
    /// No physical qubit has this partner index, so a pair-run test against it always fails.
    const NONE: Self = Self {
        partner: PhysicalQubit(u32::MAX),
        cost: 0,
    };
}

/// The replay state of a physical qubit in [routed_native_estimate]: the time it is ready, and the
/// pair run that ends on it (partner, start time, cost), with `partner` [ReplayQubit::NO_RUN] if
/// none does.  Kept together so a replayed pair touches one entry per qubit.
#[derive(Clone, Copy)]
struct ReplayQubit {
    ready: u32,
    partner: u32,
    start: u32,
    cost: u32,
}
impl ReplayQubit {
    /// No physical qubit has this index, so a pair-run test against it always fails.
    const NO_RUN: u32 = u32::MAX;
}
impl Default for ReplayQubit {
    fn default() -> Self {
        Self {
            ready: 0,
            partner: Self::NO_RUN,
            start: 0,
            cost: 0,
        }
    }
}

/// Run a single trial of the Sabre routing algorithm.
pub fn swap_map_trial<'a>(
    problem: RoutingProblem<'a>,
    initial_layout: &NLayout,
    seed: u64,
) -> RoutingResult<'a> {
    let sabre: &'a SabreDAG = problem.sabre;
    // A thirty-second, not a quarter: where nearly every gate commutes (Trotterized diagonal terms), a
    // commuting trial's front layer is nearly full and the trial costs several plain ones.
    let problem = match sabre.commuting.as_deref() {
        Some(commuting) if (seed >> 57) & 31 == 31 => problem.with_sabre(commuting),
        _ => problem,
    };
    let (mut state, mut order) = State::begin(problem, initial_layout.clone(), seed);

    let mut routable_nodes = Vec::<NodeIndex>::with_capacity(2);
    let mut routable_deferred = Vec::<NodeIndex>::new();
    let mut num_search_steps = 0;
    let mut current_swaps: Vec<[PhysicalQubit; 2]> = Vec::new();
    // The front layer only becomes empty when all nodes have been routed.  At each iteration of
    // this loop, we route either one or two gates.
    while !state.layers.front().is_empty() {
        current_swaps.clear();
        state.ready_undo.clear();
        state.pair_run_undo.clear();
        // Swap-mapping loop.  This is the main part of the algorithm, which we repeat until we
        // either successfully route a node, or exceed the maximum number of attempts.
        while routable_nodes.is_empty()
            && routable_deferred.is_empty()
            && current_swaps.len() <= problem.heuristic.attempt_limit
        {
            let best_swap = state.choose_best_swap(problem);
            state.apply_swap(best_swap);
            state.update_ready_times_on_swap(problem, best_swap);
            current_swaps.push(best_swap);
            // These two nodes can't be the same; if they are, then the gate is on both qubits of
            // the swap, and so it would have been routable before we applied the swap too, i.e.
            // during the last iteration of the loop.
            if let Some(node) = state.routable_node_on_qubit(problem, best_swap[1]) {
                routable_nodes.push(node);
            }
            if let Some(node) = state.routable_node_on_qubit(problem, best_swap[0]) {
                routable_nodes.push(node);
            }
            for q in best_swap {
                state.routable_deferred_on_qubit(problem, q, &mut routable_deferred);
            }
            if let Some(DecayHeuristic { increment, reset }) = problem.heuristic.decay {
                num_search_steps += 1;
                if num_search_steps >= reset {
                    state.decay.fill(1.);
                    num_search_steps = 0;
                } else {
                    state.decay[best_swap[0]] += increment;
                    state.decay[best_swap[1]] += increment;
                }
            }
        }
        if routable_nodes.is_empty() && routable_deferred.is_empty() {
            // If we exceeded the max number of heuristic-chosen swaps without making progress,
            // unwind to the last progress point and greedily swap to bring a node together.
            // Efficiency doesn't matter much; this path never gets taken unless we're unlucky.
            current_swaps
                .drain(..)
                .rev()
                .for_each(|swap| state.apply_swap(swap));
            while let Some((q, t)) = state.ready_undo.pop() {
                state.ready[q] = t;
            }
            while let Some((q, old)) = state.pair_run_undo.pop() {
                state.pair_run[q] = old;
            }
            let force_routed = state.force_enable_closest_node(problem, &mut current_swaps);
            routable_nodes.extend(force_routed);
        }
        state.update_route(
            problem,
            &mut order,
            &routable_nodes,
            &routable_deferred,
            Some(&current_swaps),
        );

        if problem.heuristic.decay.is_some() {
            state.decay.fill(1.);
        }
        routable_nodes.clear();
        routable_deferred.clear();
    }
    RoutingResult {
        problem,
        order,
        initial_layout: initial_layout.clone(),
        final_layout: state.layout,
    }
}
