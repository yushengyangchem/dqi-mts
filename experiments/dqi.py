"""Compare weighted DQI with deterministic loading on the eight H4 labels."""

import argparse

from benchmark import (
    OUT,
    TOL,
    bases,
    block,
    integrals,
    np,
    totally_symmetric,
    write_csv,
)
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap, PassManager
from qiskit.transpiler.passes import SabreLayout
from report import get, read, refs

# Directed ECR edges on a 12-site cycle of ibm_brisbane (backend 1.1.79).
# Physical order: 0,1,2,3,4,15,22,21,20,19,18,14. See the Brisbane reference.
ECR_EDGES = [
    (1, 0),
    (2, 1),
    (3, 2),
    (4, 3),
    (4, 5),
    (11, 0),
    (11, 10),
    (5, 6),
    (10, 9),
    (8, 9),
    (7, 8),
    (7, 6),
]


def fit(a, labels, mask, degree):
    """Refit the full-energy polynomial at the published mask by monomial QR."""
    d = a.diagonal()
    t = (d - d.min()) / np.ptp(d)
    signs = (-1.0) ** np.bitwise_count(mask & labels)
    q, r = np.linalg.qr(np.vander(t, degree + 1, increasing=True))
    v = signs[:, None] * q
    _, coeff = np.linalg.eigh(v.T @ a @ v)
    return t, np.linalg.solve(r, coeff[:, 0]), v @ coeff[:, 0]


def pilot(t, coeff):
    """Expand P in four formal signs before imposing the H4 parity relation."""
    u = np.arange(8)
    walsh = (-1.0) ** np.bitwise_count(u[:, None] & u)
    weights = walsh @ t / 8
    assert np.max(abs(weights[5:])) < TOL
    # Horner multiplication in z_1,...,z_4 with z_i^2 = 1. The four factors
    # correspond to Walsh indices 1, 2, 3, 4 on the three logical qubits.
    words = np.arange(16)
    amplitudes = np.zeros(16)
    for value in coeff[::-1]:
        old = amplitudes
        amplitudes = weights[0] * old
        for j, w in enumerate(weights[1:5]):
            amplitudes += w * old[words ^ (1 << j)]
        amplitudes[0] += value
    higher = np.bitwise_count(words) >= len(coeff)
    assert np.linalg.norm(amplitudes[higher]) < TOL
    return amplitudes / np.linalg.norm(amplitudes)


def decompose(qc):
    return transpile(
        qc, basis_gates=["u", "cx"], optimization_level=0, seed_transpiler=1
    )


def resources(qc, loader=None):
    """Compile all preparations on the same cycle and check each transformation."""
    padded = QuantumCircuit(12)
    padded.compose(qc, inplace=True)
    layout = SabreLayout(
        CouplingMap.from_ring(12),
        seed=1,
        max_iterations=3,
        layout_trials=8,
        swap_trials=8,
    )
    routed = PassManager(layout).run(padded)
    # Restore logical qubit order for comparison, including the final permutation.
    assert Statevector.from_circuit(routed).equiv(
        Statevector.from_instruction(padded), atol=TOL, rtol=0
    )
    native = transpile(
        routed,
        basis_gates=["rz", "sx", "x", "ecr"],
        coupling_map=CouplingMap(ECR_EDGES),
        initial_layout=list(range(12)),
        routing_method="none",
        optimization_level=1,
        seed_transpiler=1,
    )
    # The second pass takes an already routed circuit in physical wire order.
    assert Statevector.from_circuit(native).equiv(
        Statevector.from_instruction(routed), atol=TOL, rtol=0
    )
    ops = native.count_ops()
    assert set(ops) <= {"rz", "sx", "x", "ecr"}
    for inst in native:
        if inst.operation.name == "ecr":
            assert tuple(native.find_bit(q).index for q in inst.qubits) in ECR_EDGES
    load = loader.count_ops() if loader is not None else {}
    return {
        "qubits": qc.num_qubits,
        "u": qc.count_ops()["u"],
        "cx": qc.count_ops()["cx"],
        "depth": qc.depth(),
        "load_u": load.get("u", 0),
        "load_cx": load.get("cx", 0),
        "load_depth": loader.depth() if loader is not None else 0,
        "native_1q": native.size() - ops["ecr"],
        "ecr": ops["ecr"],
        "native_depth": native.depth(),
    }


def two_determinants(x, h, ground, ref):
    """Encode the two Ritz amplitudes on the pivot before flipping its partners."""
    rhf, partner = 0b00110011, 0b01010101
    idx = np.searchsorted(x, [partner, rhf])
    assert list(x[idx]) == [partner, rhf]
    _, coeff = np.linalg.eigh(h[np.ix_(idx, idx)])
    qc = QuantumCircuit(8)
    qc.x([0, 2, 4, 6])  # partner, with pivot bit 1 clear
    qc.ry(2 * np.arctan2(coeff[1, 0], coeff[0, 0]), 1)
    for target in (2, 5, 6):
        qc.cx(1, target)
    qc = decompose(qc)
    state = Statevector.from_instruction(qc).data
    assert abs(abs(np.vdot(state[x[idx]], coeff[:, 0])) ** 2 - 1) < TOL
    assert abs(np.vdot(state[x], h @ state[x]) - ref["E_two"]) < TOL
    assert abs(abs(np.vdot(state[x], ground)) ** 2 - ref["F_two"]) < TOL
    return qc


def circuit(loader, mask, plus):
    """Qubits 0..7 hold the molecular data and 8..11 hold the four terms."""
    qc = QuantumCircuit(12)
    qc.compose(loader, [8, 9, 10, 11], inplace=True)
    # Store the three H4 parities on the data bits used by the affine embedding.
    qc.cx(8, 5)
    qc.cx(10, 5)
    qc.cx(9, 4)
    qc.cx(10, 4)
    qc.cx(11, 1)
    # Erase three term bits, leaving the bit of the joint Z_1 Z_2 term.
    qc.cx(5, 8)
    qc.cx(10, 8)
    qc.cx(4, 9)
    qc.cx(10, 9)
    qc.cx(1, 11)
    if plus:
        # Measure in X at the end. The + branch sums both contributions.
        qc.h(10)
    else:
        # At degree one exactly the joint term has both parity bits set.
        qc.ccx(5, 4, 10)
    return finish(qc, mask)


def parity_sums(amplitudes):
    """Sum the two expansion coefficients with each three-bit parity."""
    y1, y2, y3, y4 = (np.arange(16) >> np.arange(4)[:, None]) & 1
    k = (y1 ^ y3) + 2 * (y2 ^ y3) + 4 * y4
    return np.bincount(k, weights=amplitudes)


def grouped_circuit(grouped, mask):
    """Load the classically grouped amplitudes directly on three data bits."""
    loader = QuantumCircuit(3)
    loader.prepare_state((grouped / np.linalg.norm(grouped)).tolist(), range(3))
    loader = decompose(loader)
    qc = QuantumCircuit(8)
    qc.compose(loader, [5, 4, 1], inplace=True)
    return finish(qc, mask), loader


def finish(qc, mask):
    """Transform the three parity bits and apply the common molecular circuit."""
    qc.h([5, 4, 1])
    # L(u) = 60 XOR 105 u_1 XOR 153 u_2 XOR 2 u_3 (least significant bit first).
    for target in (0, 3, 6):
        qc.cx(5, target)
    for target in (0, 3, 7):
        qc.cx(4, target)
    qc.x([2, 3, 4, 5])
    for bit in range(8):
        if mask & (1 << bit):
            qc.z(bit)
    qc.h(1)
    for target in (2, 5, 6):
        qc.cx(1, target)
    return decompose(qc)


def simulate(qc, x):
    assert set(qc.count_ops()) <= {"u", "cx"}
    joint = Statevector.from_instruction(qc).data.reshape(16, 256)
    # Only bit 10 can remain nonzero. Accept all-zero work after basis choice.
    assert np.linalg.norm(np.delete(joint, [0, 4], axis=0)) < TOL
    accepted = joint[0]
    assert np.linalg.norm(np.delete(accepted, x)) < TOL
    prob = np.vdot(accepted, accepted).real
    return prob, accepted[x] / np.sqrt(prob)


def scan():
    dm = None
    for step in range(9, 22):
        r = step / 10
        if step > 9:
            *_, dm = integrals("H4", r - 0.05, dm)
        h1, h2, offset, irreps, p, _, dm = integrals("H4", r, dm)
        key = ("H4", r)
        x, h = block(h1, h2, p, p)
        keep = totally_symmetric(x, irreps)
        x = x[keep]
        h = h[np.ix_(keep, keep)] + offset * np.eye(len(x))
        energies, vectors = np.linalg.eigh(h)
        assert abs(energies[0] - refs[key]["E0"]) < TOL
        _, c, labels = list(bases(x, 0b01100110, 2))[-1]
        assert list(labels) == [60, 85, 165, 204, 62, 87, 167, 206]
        a = c.T @ h @ c
        d = np.sort(a.diagonal())
        assert 1 + np.count_nonzero(np.diff(d) > TOL) == 6 and d[1] - d[0] > TOL
        baseline = two_determinants(x, h, vectors[:, 0], refs[key])
        yield dict(system="H4", R=r, method="two", degree=0, **resources(baseline))
        for degree in range(1, 5):
            row = get(key, degree=degree)
            mask = int(row["mask"])
            t, coeff, fitted = fit(a, labels, mask, degree)
            amplitudes = pilot(t, coeff)
            sums = parity_sums(amplitudes)
            loader = QuantumCircuit(4)
            loader.prepare_state(amplitudes.tolist(), range(4))
            loader = decompose(loader)
            assert Statevector.from_instruction(loader).equiv(
                amplitudes, atol=TOL, rtol=0
            )
            target = c @ fitted
            # Also try the degree-one cleanup at higher degrees as a control.
            direct = circuit(loader, mask, plus=False)
            p_zero, zero = simulate(direct, x)
            if degree == 1:
                qc, prob, state = direct, p_zero, zero
                assert abs(prob - 1) < TOL
            else:
                qc = circuit(loader, mask, plus=True)
                prob, state = simulate(qc, x)
                # Projecting one work bit onto |+> contributes 1/sqrt(2).
                predicted = (sums @ sums) / (2 * (amplitudes @ amplitudes))
                assert abs(prob - predicted) < TOL
                # Independent probability from the 16 formal sign assignments.
                terms = (-1.0) ** np.bitwise_count(np.arange(8)[:, None] & np.arange(5))
                w = terms.T @ t / 8
                signs = 1 - 2 * ((np.arange(16)[:, None] >> np.arange(4)) & 1)
                formal = np.polynomial.polynomial.polyval(w[0] + signs @ w[1:], coeff)
                assert abs(prob - (fitted @ fitted) / (formal @ formal)) < TOL
            energy = np.vdot(state, h @ state).real
            fidelity = abs(np.vdot(vectors[:, 0], state)) ** 2
            agreement = abs(np.vdot(target, state)) ** 2
            assert abs(1 - agreement) < TOL
            assert abs(energy - row["E"]) < TOL and abs(fidelity - row["F"]) < TOL
            yield dict(
                system="H4", R=r, method="HZ", degree=degree, **resources(qc, loader)
            )
            grouped, small_loader = grouped_circuit(sums, mask)
            deterministic = Statevector.from_instruction(grouped).data
            # Overlap in the entire data register, including zeros outside x.
            embedded = np.zeros(256)
            embedded[x] = target
            assert Statevector(deterministic).equiv(embedded, atol=TOL, rtol=0)
            assert abs(abs(np.vdot(state, deterministic[x])) ** 2 - 1) < TOL
            yield dict(
                system="H4",
                R=r,
                method="grouped",
                degree=degree,
                **resources(grouped, small_loader),
            )
            yield {
                "system": "H4",
                "R": r,
                "degree": degree,
                "mask": mask,
                "p_accept": prob,
                "E": energy,
                "F": fidelity,
                "p_ground": prob * fidelity,
                "F_fit": agreement,
                "p_zero": p_zero,
                "F_fit_zero": abs(np.vdot(target, zero)) ** 2,
                "qubits": qc.num_qubits,
                "cx": qc.count_ops()["cx"],
                "depth": qc.depth(),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare to the saved scan and resource counts",
    )
    args = parser.parse_args()
    filters, costs = [], []
    for row in scan():
        (costs if "method" in row else filters).append(row)
    for filename, rows in [("dqi.csv", filters), ("resources.csv", costs)]:
        if args.check:
            for row, saved in zip(rows, read(filename), strict=True):
                assert row.keys() == saved.keys()
                for key, value in row.items():
                    if isinstance(value, str):
                        assert value == saved[key]
                    else:
                        assert abs(value - saved[key]) < TOL, (key, value, saved[key])
        else:
            write_csv(OUT / filename, rows)
    print(f"Verified {len(filters)} H4 filters and {len(costs)} routed preparations.")
