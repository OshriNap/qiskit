# This code is part of Qiskit.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Share parity computations across commuting Pauli rotations."""

import math
from collections import defaultdict
from itertools import chain, groupby, pairwise

import numpy as np
from qiskit.circuit import ParameterExpression, QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.synthesis import LieTrotter, synth_pauli_network_mcts

from qiskit.transpiler import TransformationPass

_HALF = math.pi / 2
_CLIFFORDS = {"cx", "h", "y", "x", "z", "s", "sdg", "sx", "sxdg"}
_INVERSE = {"s": "sdg", "sdg": "s", "sx": "sxdg", "sxdg": "sx", "rx+": "rx-", "rx-": "rx+"}


def _kind(item):
    # Qiskit excludes custom gates and open controls from standard instructions.
    if not item.is_standard_gate() or item.label is not None:
        return None
    kind = item.name
    if kind in _CLIFFORDS:
        return kind
    if kind not in ("rz", "p", "u1", "u2", "u3", "rx"):
        return None
    params = item.params
    if any(isinstance(v, ParameterExpression) or not math.isfinite(v) for v in params):
        return None
    if kind in ("rz", "p", "u1"):
        return "rz" if kind == "rz" else "p"
    if kind == "u2" and params == [0.0, math.pi]:
        return "h"
    if kind == "rx" or (kind == "u3" and params[1:] == [-_HALF, _HALF]):
        return {_HALF: "rx+", -_HALF: "rx-"}.get(params[0])
    return None


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _conjugate(x, z, kind, a, b=0):
    """Return the signed Pauli after conjugation by G, as G P G†."""
    xa, za = bool(x & a), bool(z & a)
    if kind == "cx":
        xb, zb = bool(x & b), bool(z & b)
        return x ^ (b if xa else 0), z ^ (a if zb else 0), xa and zb and xb == za
    if kind == "h":
        delta = a if xa != za else 0
        return x ^ delta, z ^ delta, xa and za
    if kind in ("s", "sdg"):
        return x, z ^ (a if xa else 0), xa and (za == (kind == "s"))
    if kind in ("sx", "sxdg", "rx+", "rx-"):
        return x ^ (a if za else 0), z, za and (xa != (kind in ("sx", "rx+")))
    return x, z, {"x": za, "y": xa != za, "z": xa}[kind]


def _extract(rows):
    # After each prefix its operator is C R_k ... R_1. Keep the actual C gates
    # so the residual Clifford retains its global phase, even when it equals -I.
    active, stacks, rotations, phase = {}, {}, [], []
    for i, (kind, qs, inst) in enumerate(rows):
        if kind in ("p", "rz"):
            angle = float(inst.params[0])
            if kind == "p":
                phase.append(angle / 2)
            x, z = 0, 1 << qs[0]
            for inv, a, b in reversed(active.values()):
                if (x | z) & (a | b):
                    x, z, flipped = _conjugate(x, z, inv, a, b)
                    if flipped:
                        angle = -angle
            rotations.append((x, z, angle))
            continue
        top = [stacks.setdefault(q, []) for q in qs]
        if top[0] and all(s and s[-1] == top[0][-1] for s in top):
            j = top[0][-1]
            if active[j][0] == kind and rows[j][1] == qs:
                del active[j]
                for s in top:
                    s.pop()
                continue
        if len(active) >= 512:
            return None
        active[i] = (_INVERSE.get(kind, kind), 1 << qs[0], 1 << qs[1] if len(qs) == 2 else 0)
        for s in top:
            s.append(i)
    return rotations, [rows[i] for i in active], math.fsum(phase)


def _runs(terms):
    run = []
    for term in terms:
        x, z, _ = term
        if len(run) == 32 or any(((x & v) ^ (z & u)).bit_count() % 2 for u, v, _ in run):
            yield run
            run = []
        run.append(term)
    if run:
        yield run


def _emit(qc, run):
    """Diagonalize a commuting run, then visit its parities in a shared basis."""
    basis = []

    def step(kind, *wires):
        basis.append((kind, wires))
        masks = [1 << q for q in wires]
        for j, (x, z, angle) in enumerate(run):
            x, z, neg = _conjugate(x, z, kind, *masks)
            run[j] = x, z, -angle if neg else angle

    # Fold shared Z factors into the nearest X/Y endpoints with a parity ladder
    # and a CZ. Recording these steps also uncomputes them with the rest of the basis.
    x0, z0, _ = run[0]
    common = z0 & ~x0
    if x0 and common and all(x == x0 and z & ~x0 == common for x, z, _ in run):
        anchors = list(_bits(x0))
        groups = defaultdict(list)
        for q in _bits(common):
            a = next((k for k in anchors if k > q), anchors[-1])
            groups[a, q < a].append(q)
        for (a, below), wires in groups.items():
            if not below:
                wires.reverse()
            for i, j in pairwise(wires):
                step("cx", i, j)
            step("h", a)
            step("cx", wires[-1], a)
            step("h", a)

    while any(x for x, _, _ in run):
        i = next(i for i, (x, _, _) in enumerate(run) if x)
        x, z, _ = run[i]
        endpoints = list(_bits(x))
        pivot = endpoints[0]
        for q in _bits(x & z):
            step("sdg", q)
        for j in range(len(endpoints) - 1, 0, -1):
            step("cx", endpoints[j - 1], endpoints[j])
        spectators = list(_bits(run[i][1]))
        for a, b in pairwise(spectators):
            step("cx", a, b)
        # Map the chosen Pauli to Z on the pivot. Every other Pauli in the
        # run commutes with it, so no later iteration needs X on this pivot.
        step("h", pivot)
        if spectators:
            step("cx", spectators[-1], pivot)

    for name, wires in basis:
        getattr(qc, name)(*wires)
    # A CX toggles one bit in the parity on a fixed target. Close the walk
    # before changing target, and keep each angle as a separate rotation.
    todo = [(z, angle) for _, z, angle in run]
    while todo:
        target = max(_bits(todo[0][0]), key=lambda q: sum((z >> q) & 1 for z, _ in todo))
        bit = 1 << target
        group = [(z ^ bit, angle) for z, angle in todo if z & bit]
        todo = [(z, angle) for z, angle in todo if not z & bit]
        current = 0
        while group:
            j = min(range(len(group)), key=lambda j: (current ^ group[j][0]).bit_count())
            mask, angle = group.pop(j)
            for q in _bits(current ^ mask):
                qc.cx(q, target)
            qc.rz(angle, target)
            current = mask
        for q in _bits(current):
            qc.cx(q, target)
    for name, wires in reversed(basis):
        getattr(qc, _INVERSE.get(name, name))(*wires)


def _as_network(terms):
    for x, z, angle in terms:
        wires = list(_bits(x | z))
        yield "".join("IXZY"[((x >> q) & 1) + 2 * ((z >> q) & 1)] for q in wires), wires, angle


def _rewrite(rows, width):
    """Require two rotations and a linked pair of CX gates in this block."""
    cx = [qs for kind, qs, _ in rows if kind == "cx"]
    if len(cx) < 4:
        return None
    # Track the last CX into each wire until another gate touches it.
    previous = {}
    for kind, qs, _ in rows:
        if kind == "cx":
            a, b = qs
            if previous.get(a) not in (None, b) or previous.get(b) not in (None, a):
                break
            previous[b] = a
        previous.pop(qs[0], None)
    else:
        return None

    # Gates on untouched wires commute with the entire block.
    active = set(chain.from_iterable(cx))
    core = [row for row in rows if row[1][0] in active]
    data = _extract(core)
    if data is None or len(data[0]) < 2:
        return None
    terms, tail, phase = data
    runs = list(_runs(terms))
    if len(runs) > 1 and not tail and len(terms) <= 1024 and width <= 64:
        out = synth_pauli_network_mcts(width, list(_as_network(terms)))
        out.global_phase += phase
    else:
        out = QuantumCircuit(width, global_phase=phase)
        for group in runs:
            _emit(out, group)
        for _, qs, item in tail:
            out.append(item.operation, qs, copy=False)
    if 2 * out.count_ops().get("cx", 0) > len(cx):
        return None
    for _, qs, item in rows:
        if qs[0] not in active:
            out.append(item.operation, qs, copy=False)
    return out


def _shape(op):
    """Reject sparse or mixed supports before expanding the product formula."""
    if type(op) is not SparsePauliOp or not 2 <= len(op) <= 12000:
        return None
    x, z = op.paulis.x, op.paulis.z
    sizes = np.count_nonzero(x | z, axis=1)
    high = sizes > 2
    if not high.any():
        return None
    if not x.any():
        # A separate parity ladder is already short for predominantly local terms.
        return "z" if 2 * np.count_nonzero(high) >= np.count_nonzero(sizes > 1) else None
    # Every multi-qubit term must contain only X or Y on its support.
    if np.any(np.any(z & ~x, axis=1) & (sizes > 1)):
        return None
    # Require repeated supports before doing any work on the Clifford frame.
    same = np.all(x[1:] == x[:-1], axis=1)
    paired = np.r_[False, same] | np.r_[same, False]
    return "xy" if 4 * np.count_nonzero(high & paired) >= 3 * np.count_nonzero(high) else None


def _evolution(gate, window):
    if type(gate) is not PauliEvolutionGate or type(gate.synthesis) is not LieTrotter:
        return None
    formula = gate.synthesis
    if (
        formula.reps != 1
        or not formula.preserve_order
        or formula.insert_barriers
        or formula._atomic_evolution is not None
        or formula._wrap
        or formula._cx_structure != "chain"
        or gate.is_parameterized()
        or gate.num_qubits > 512
    ):
        return None
    kind = _shape(gate.operator)
    if kind is None:
        return None
    width = gate.num_qubits
    packed = []
    phases = []
    original = 0
    for word, wires, theta in formula.expand(gate):
        if isinstance(theta, ParameterExpression) or not math.isfinite(theta):
            return None
        theta = float(theta)
        if not word:
            phases.append(-theta / 2)
            continue
        original += 2 * (len(word) - 1)
        if kind == "z":
            x = 0
            z = sum(1 << (width - q - 1) for q in wires)
        else:
            x = sum(1 << q for c, q in zip(word, wires, strict=True) if c in "XY")
            z = sum(1 << q for c, q in zip(word, wires, strict=True) if c in "ZY")
        packed.append((x, z, theta))
    out = QuantumCircuit(width, global_phase=math.fsum(phases))
    if kind == "z":
        for i in range(0, len(packed), window):
            _emit(out, packed[i : i + window])
        if 3 * out.count_ops().get("cx", 0) > original:
            return None
        return out.reverse_bits()
    for run in _runs(packed):
        for _, group in groupby(run, lambda r: r[0]):
            _emit(out, list(group))
    return out if out.count_ops().get("cx", 0) < original else None


def _blocks(dag):
    source = dag_to_circuit(dag, copy_operations=False)
    indices = {q: i for i, q in enumerate(source.qubits)}
    out = source.copy_empty_like()
    start = 0
    rows = []
    for index, item in enumerate(chain(source.data, [None])):
        if item is not None and (kind := _kind(item)):
            rows.append((kind, tuple(indices[q] for q in item.qubits), item))
            continue
        if len(rows) >= 6 and (block := _rewrite(rows, source.num_qubits)) is not None:
            for original in source.data[start : index - len(rows)]:
                out._append(original)
            out.compose(block, inplace=True, copy=False)
            start = index
        rows.clear()
    if not start:
        return dag
    for item in source.data[start:]:
        out._append(item)
    return circuit_to_dag(out, copy_operations=False)


class OptimizePauliLadders(TransformationPass):
    """Share parity computations between numeric Pauli rotations before routing.

    This optional pass searches for connected CX ladders and numeric Z rotations
    between supported Clifford operations.  It recovers the signed rotation axes,
    groups consecutive commuting rotations and restores any residual Clifford.
    A replacement must at least halve the CX count of the affected block.

    The pass can also share a change of basis for repeated X/Y supports or compute
    several diagonal parities together in a :class:`~.PauliEvolutionGate`.  It
    preserves the specified one-step, ordered Lie–Trotter product formula.  Other
    synthesis methods, parameterized evolutions and custom atomic evolutions are
    left alone.  The cost estimates are local and precede routing.  Neither the
    final gate count nor the routed depth is guaranteed to improve.

    To opt in before decomposition, append this pass to the preset pass
    manager's ``pre_init`` stage. No preset enables it by default.
    """

    def run(self, dag):
        """Return the DAG with locally beneficial parity blocks resynthesized."""
        counts = dag.count_ops(recurse=False)
        rotations = sum(counts.get(k, 0) for k in ("rz", "p", "u1"))
        # These are necessary lower bounds for the existing local rewrite.
        if rotations >= 2 and counts.get("cx", 0) >= 4:
            # Skip circuit conversion when no CX extends the parity of a previous CX.
            if any(
                pred.name == "cx"
                and len(pred.qargs) == 2
                and pred.qargs[1] in node.qargs
                and pred.qargs[0] not in node.qargs
                for node in dag.named_nodes("cx")
                for pred in dag.op_predecessors(node)
            ):
                dag = _blocks(dag)
        if counts.get("PauliEvolution"):
            for node in dag.op_nodes(PauliEvolutionGate):
                new = _evolution(node.op, 512)
                if new is not None:
                    dag.substitute_node_with_dag(node, circuit_to_dag(new))
        return dag
