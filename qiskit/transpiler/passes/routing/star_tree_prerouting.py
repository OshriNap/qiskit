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

"""Rewrite CX stars as trees that fit the target connectivity."""

import logging

from qiskit._accelerate.star_tree_prerouting import star_tree_prerouting
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.target import Target

logger = logging.getLogger(__name__)


class StarTreePreRouting(TransformationPass):
    r"""Rewrite CX stars as trees that fit the target connectivity.

    A star is a sequence of :class:`.CXGate` instructions that are consecutive on one center
    qubit, with the center as the target of every gate or as the control of every gate.  The
    other qubit of each gate is a leaf, and no other multi-qubit gate acts on a leaf.  If a star
    has more leaves than any physical qubit has neighbors, this pass replaces it with an
    equivalent CX circuit along a breadth-first spanning tree of the coupling graph, so that the
    layout stage can place it without swaps.  For :math:`k` leaves and a root of degree
    :math:`d`, the tree uses :math:`2k - d` CX gates instead of :math:`k`.

    Larger stars go first.  The first tree is rooted at the most central qubit, and each later
    tree avoids the qubits of the earlier ones and is rooted where it is shallowest, so that all
    the trees fit the coupling graph together.  A star that no longer fits is left alone, even if
    another placement would leave room for it, and a second run of the pass can rewrite it.  The
    pass can increase the gate count when routing a star is cheap, and also the depth when the
    device cannot hold every tree.

    Run this pass before layout, for example in the ``pre_init`` stage, and without an initial
    layout, which the trees do not take into account.  The pass does nothing if a layout is
    already set, if the circuit has control flow, or if the target has all-to-all connectivity
    or operations on more than two qubits.
    """

    def __init__(self, target: Target):
        """
        Args:
            target: The target whose coupling graph the trees are drawn from.
        """
        super().__init__()
        self.target = target

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        if self.property_set["layout"] is not None:
            logger.warning(
                "StarTreePreRouting is not valid after a layout has been set. This indicates "
                "an invalid pass manager construction."
            )
            return dag
        star_tree_prerouting(dag, self.target)
        return dag
