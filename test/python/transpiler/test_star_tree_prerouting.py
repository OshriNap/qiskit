# This code is part of Qiskit.
#
# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for the StarTreePreRouting transpiler pass."""

from ddt import data, ddt, unpack

from qiskit.circuit import Barrier, QuantumCircuit
from qiskit.circuit.classical import expr, types
from qiskit.circuit.library import CCXGate, CXGate, CZGate, HGate
from qiskit.quantum_info import Clifford, Operator
from qiskit.transpiler import CouplingMap, Layout, PassManager, Target
from qiskit.transpiler.passes import SetLayout, StarTreePreRouting
from qiskit.transpiler.passes.layout.vf2_layout import VF2Layout, VF2LayoutStopReason
from test import QiskitTestCase


@ddt
class TestStarTreePreRouting(QiskitTestCase):
    """Tests for the StarTreePreRouting pass."""

    @data(False, True)
    def test_line(self, center_is_control):
        """Test the tree for a six-leaf star on a seven-qubit line."""
        target = Target.from_configuration(["u", "cx"], coupling_map=CouplingMap.from_line(7))
        circuit = QuantumCircuit(7, global_phase=0.3)
        for leaf in range(1, 7):
            circuit.cx(*((0, leaf) if center_is_control else (leaf, 0)))

        # The root is the middle of the line, and the center takes its place.  The first loop of
        # (child, parent) edges collects the parity, the second restores the inner qubits.
        expected = QuantumCircuit(7, global_phase=0.3)
        for child, parent in [(6, 4), (5, 3), (4, 2), (3, 1), (2, 0), (1, 0)]:
            expected.cx(*((parent, child) if center_is_control else (child, parent)))
        for child, parent in [(3, 1), (4, 2), (5, 3), (6, 4)]:
            expected.cx(*((parent, child) if center_is_control else (child, parent)))

        result = StarTreePreRouting(target)(circuit)
        self.assertEqual(result, expected)
        # Seven qubits, so the matrices are small.
        self.assertEqual(Operator(result), Operator(circuit))

    def test_heavy_hex_cx_count(self):
        """Test that a star with k leaves becomes 2k - d CX gates for a root of degree d."""
        target = Target.from_configuration(["u", "cx"], coupling_map=CouplingMap.from_heavy_hex(5))
        circuit = QuantumCircuit(31)
        circuit.h(0)
        circuit.cx(0, range(1, 31))
        result = StarTreePreRouting(target)(circuit)
        # The root of this tree, qubit 12, has degree 2.
        self.assertEqual(result.count_ops(), {"cx": 2 * 30 - 2, "h": 1})
        self.assertEqual(Clifford(result), Clifford(circuit))

    def test_vf2_layout_after_pass(self):
        """Test that VF2Layout finds a layout for the tree, where it finds none for the star."""
        target = Target.from_configuration(
            ["u", "cx", "measure"], coupling_map=CouplingMap.from_heavy_hex(3)
        )
        # Bernstein-Vazirani with an all-ones secret.
        circuit = QuantumCircuit(11, 10)
        circuit.x(10)
        circuit.h(range(11))
        circuit.barrier()
        circuit.cx(range(10), 10)
        circuit.barrier()
        circuit.h(range(10))
        circuit.measure(range(10), range(10))

        before = VF2Layout(target=target, seed=0)
        before(circuit)
        self.assertEqual(
            before.property_set["VF2Layout_stop_reason"], VF2LayoutStopReason.NO_SOLUTION_FOUND
        )
        after = VF2Layout(target=target, seed=0)
        after(StarTreePreRouting(target)(circuit))
        self.assertEqual(
            after.property_set["VF2Layout_stop_reason"], VF2LayoutStopReason.SOLUTION_FOUND
        )

    def test_two_stars(self):
        """Test that two stars get trees on separate qubits, which VF2Layout can place together."""
        target = Target.from_configuration(["u", "cx"], coupling_map=CouplingMap.from_line(15))
        circuit = QuantumCircuit(10)
        circuit.cx(0, range(1, 5))
        circuit.cx(range(6, 10), 5)
        result = StarTreePreRouting(target)(circuit)
        # Each tree has four leaves and a root of degree 2.
        self.assertEqual(result.count_ops(), {"cx": 2 * (2 * 4 - 2)})
        self.assertEqual(Clifford(result), Clifford(circuit))
        vf2 = VF2Layout(target=target, seed=0)
        vf2(result)
        self.assertEqual(
            vf2.property_set["VF2Layout_stop_reason"], VF2LayoutStopReason.SOLUTION_FOUND
        )

    def test_star_that_no_longer_fits(self):
        """Test that a star is left alone if an earlier tree leaves it too few connected qubits.

        This is a limit of the placement: the line could hold both trees if the first one were at
        one end, but the first tree takes the middle of the line.
        """
        target = Target.from_configuration(["u", "cx"], coupling_map=CouplingMap.from_line(10))
        circuit = QuantumCircuit(10)
        circuit.cx(0, range(1, 6))
        circuit.cx(range(7, 10), 6)

        # The five-leaf star goes first and takes physical qubits 1 to 6.  That leaves one qubit
        # on one side and three on the other, too few for the second star.
        expected = QuantumCircuit(10)
        for parent, child in [(3, 5), (2, 4), (1, 3), (0, 2), (0, 1), (1, 3), (2, 4), (3, 5)]:
            expected.cx(parent, child)
        expected.cx(range(7, 10), 6)
        self.assertEqual(StarTreePreRouting(target)(circuit), expected)

    def test_directed_target(self):
        """Test that one-way links are used as if they were undirected."""
        target = Target.from_configuration(
            ["u", "cx"], coupling_map=CouplingMap.from_line(5, bidirectional=False)
        )
        circuit = QuantumCircuit(5)
        circuit.cx(range(1, 5), 0)
        result = StarTreePreRouting(target)(circuit)
        self.assertEqual(result.count_ops(), {"cx": 2 * 4 - 2})
        self.assertEqual(Operator(result), Operator(circuit))

    @data(CouplingMap.from_grid(3, 3), None)
    def test_star_that_fits(self, coupling_map):
        """Test that a star that already fits the target is left alone."""
        # A qubit in the middle of the grid has four neighbors, and all-to-all fits every star.
        target = Target.from_configuration(["u", "cx"], num_qubits=9, coupling_map=coupling_map)
        circuit = QuantumCircuit(5)
        circuit.cx(0, range(1, 5))
        self.assertEqual(StarTreePreRouting(target)(circuit), circuit)

    def test_no_room_for_tree(self):
        """Test that a star is left alone if no part of the target has room for its tree."""
        target = Target.from_configuration(
            ["u", "cx"], coupling_map=CouplingMap([[0, 1], [1, 2], [3, 4], [4, 5], [5, 6]])
        )
        circuit = QuantumCircuit(7)
        circuit.cx(range(1, 7), 0)
        self.assertEqual(StarTreePreRouting(target)(circuit), circuit)

    def test_target_with_three_qubit_operation(self):
        """Test that the pass does nothing for a target with an operation on three qubits."""
        target = Target.from_configuration(["u", "cx"], coupling_map=CouplingMap.from_line(7))
        target.add_instruction(CCXGate(), {(0, 1, 2): None})
        circuit = QuantumCircuit(7)
        circuit.cx(range(1, 7), 0)
        self.assertEqual(StarTreePreRouting(target)(circuit), circuit)

    @data((CZGate(), [1, 7]), (CXGate(), [7, 1]))
    @unpack
    def test_leaf_in_other_gate(self, gate, qargs):
        """Test that a star is left alone if one of its leaves is in another two-qubit gate."""
        target = Target.from_configuration(["u", "cx"], coupling_map=CouplingMap.from_line(8))
        circuit = QuantumCircuit(8)
        circuit.cx(range(1, 7), 0)
        circuit.append(gate, qargs)
        self.assertEqual(StarTreePreRouting(target)(circuit), circuit)

    @data(CXGate(label="keep"), CXGate(ctrl_state=0))
    def test_cx_not_plain(self, gate):
        """Test that a CX gate with a label or an open control is not part of a star."""
        target = Target.from_configuration(["u", "cx"], coupling_map=CouplingMap.from_line(7))
        circuit = QuantumCircuit(7)
        circuit.cx(range(1, 6), 0)
        circuit.append(gate, [6, 0])
        self.assertEqual(StarTreePreRouting(target)(circuit), circuit)

    @data(HGate(), Barrier(1))
    def test_center_interrupted(self, operation):
        """Test that a star is left alone if its CX gates are not consecutive on the center."""
        target = Target.from_configuration(["u", "cx"], coupling_map=CouplingMap.from_line(7))
        circuit = QuantumCircuit(7)
        circuit.cx(range(1, 4), 0)
        circuit.append(operation, [0])
        circuit.cx(range(4, 7), 0)
        self.assertEqual(StarTreePreRouting(target)(circuit), circuit)

    def test_mixed_directions(self):
        """Test that a star is left alone if the center is the control of only some CX gates."""
        target = Target.from_configuration(["u", "cx"], coupling_map=CouplingMap.from_line(7))
        circuit = QuantumCircuit(7)
        circuit.cx(range(1, 4), 0)
        circuit.cx(0, range(4, 7))
        self.assertEqual(StarTreePreRouting(target)(circuit), circuit)

    def test_control_flow(self):
        """Test that a circuit with control flow is left alone."""
        target = Target.from_configuration(["u", "cx"], coupling_map=CouplingMap.from_line(7))
        circuit = QuantumCircuit(7, 1)
        circuit.cx(range(1, 7), 0)
        with circuit.if_test((circuit.clbits[0], 1)):
            circuit.x(0)
        self.assertEqual(StarTreePreRouting(target)(circuit), circuit)

    def test_leaves_linked_by_barrier(self):
        """Test that a star is left alone if a barrier orders one leaf after another."""
        target = Target.from_configuration(["u", "cx"], coupling_map=CouplingMap.from_line(7))
        circuit = QuantumCircuit(7)
        circuit.cx(1, 0)
        circuit.barrier(1, 2)
        circuit.cx(range(2, 7), 0)
        self.assertEqual(StarTreePreRouting(target)(circuit), circuit)

    def test_leaves_linked_by_clbit(self):
        """Test that a star is left alone if two measurements into one clbit order its leaves."""
        target = Target.from_configuration(["u", "cx"], coupling_map=CouplingMap.from_line(7))
        circuit = QuantumCircuit(7, 1)
        circuit.cx(1, 0)
        circuit.measure(1, 0)
        circuit.measure(2, 0)
        circuit.cx(range(2, 7), 0)
        self.assertEqual(StarTreePreRouting(target)(circuit), circuit)

    def test_classical_variables(self):
        """Test that a star is rewritten in a circuit with classical variables."""
        target = Target.from_configuration(["u", "cx"], coupling_map=CouplingMap.from_line(7))
        a = expr.Var.new("a", types.Bool())
        b = expr.Var.new("b", types.Bool())
        circuit = QuantumCircuit(7, inputs=[a])
        circuit.add_var(b, False)
        circuit.cx(range(1, 7), 0)
        circuit.store(b, a)

        # The same tree as in test_line.
        expected = QuantumCircuit(7, inputs=[a])
        expected.add_var(b, False)
        for child, parent in [(6, 4), (5, 3), (4, 2), (3, 1), (2, 0), (1, 0)]:
            expected.cx(child, parent)
        for child, parent in [(3, 1), (4, 2), (5, 3), (6, 4)]:
            expected.cx(child, parent)
        expected.store(b, a)
        self.assertEqual(StarTreePreRouting(target)(circuit), expected)

    def test_layout_set(self):
        """Test that the pass warns and does nothing after a layout is set."""
        target = Target.from_configuration(["u", "cx"], coupling_map=CouplingMap.from_line(7))
        circuit = QuantumCircuit(7)
        circuit.cx(range(1, 7), 0)
        layout = Layout.generate_trivial_layout(*circuit.qregs)
        pass_manager = PassManager([SetLayout(layout), StarTreePreRouting(target)])
        with self.assertLogs(
            "qiskit.transpiler.passes.routing.star_tree_prerouting", level="WARNING"
        ):
            result = pass_manager.run(circuit)
        self.assertEqual(result, circuit)
