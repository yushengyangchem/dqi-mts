"""Check phase and fidelity bounds, spin constraints, orbital signs and H4 circuits."""

from collections import defaultdict
from itertools import combinations

from benchmark import (
    TOL,
    bases,
    block,
    coherence_bounds,
    determinants,
    filters,
    integrals,
    np,
    pauli_fractions,
    signs,
    spin_squared,
    totally_symmetric,
)
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, SparsePauliOp
from report import SYSTEMS, get, read, refs


def conditional_mask(h, labels, f):
    """Construct a mask attaining the phase guarantee without enumerating masks."""
    groups = defaultdict(float)
    for i, x in enumerate(labels):
        for j in range(i):
            groups[int(x ^ labels[j])] += 2 * f[i] * f[j] * h[i, j]
    if not any(groups.values()):
        return 0
    lead = max(groups, key=lambda g: (abs(groups[g]), -g))
    pivot = lead & -lead
    required = -1 if groups[lead] > 0 else 1
    # Substitute the pivot. Each term first contributes to the conditional
    # mean once its highest remaining bit has been assigned.
    terms = defaultdict(list)
    for g, value in groups.items():
        if g & pivot:
            g ^= lead
            value *= required
        if g:
            terms[g.bit_length() - 1].append((g, value))
    mask = 0
    for bit in sorted(terms):
        # Resolve numerical ties in favor of bit zero.
        if sum((-1) ** (mask & g).bit_count() * b for g, b in terms[bit]) > 1e-12:
            mask |= 1 << bit
    if (-1) ** (mask & lead).bit_count() != required:
        mask |= pivot
    return mask


def check_bounds():
    # Fixing one nonzero parity leaves each other nonzero parity balanced.
    # The three characters for g=1,2,3 are nevertheless jointly dependent.
    labels = np.arange(4)
    _, chars = signs(tuple(labels), 2)
    for g in (1, 2, 3):
        for outcome in (-1, 1):
            others = [j for j in (1, 2, 3) if j != g]
            assert not chars[chars[:, g] == outcome][:, others].sum(axis=0).any()
    assert np.array_equal(chars[:, 1] * chars[:, 2], chars[:, 3])

    # In the undecided regime the same (delta, peak, total) can give either
    # equality with the best label or a strict improvement.
    f = np.full(4, 0.5)
    diagonal = np.diag([0.0, 1.0, 1.0, 2.0])
    trial = chars * f
    for coupling, optimum in ((1, 0), (-1, -2), (0, 1)):
        h = diagonal + coupling * (np.ones((4, 4)) - np.eye(4))
        peak, total = coherence_bounds(h, labels, f)
        assert (peak, total) == (abs(coupling), 3 * abs(coupling))
        values = np.sum((trial @ h) * trial, axis=1)
        assert values.min() == optimum
        assert values[conditional_mask(h, labels, f)] <= 1 - peak

    rng = np.random.default_rng(72)
    x = np.array([0, 1, 3, 4, 5, 6])
    masks, phase = signs(tuple(x), 3)
    assert len(masks) == 8
    for _ in range(50):
        h = rng.normal(size=(len(x), len(x)))
        h = h + h.T
        np.fill_diagonal(h, 0.0)
        f = rng.normal(size=len(x))
        f /= np.linalg.norm(f)
        trial = phase * f
        peak, total = coherence_bounds(h, x, f)
        values = np.sum((trial @ h) * trial, axis=1)
        assert abs(values.mean()) < TOL
        assert peak - TOL <= -values.min() <= total + TOL
        assert values[conditional_mask(h, x, f)] <= -peak + TOL


def check_parities(h1, h2, flip, pivot, molecule):
    """Reconstruct the full-register Clifford diagonal and its Walsh spectrum."""
    m = len(h1)
    d = np.empty(1 << (2 * m))
    off = np.zeros_like(d)
    for na in range(m + 1):
        for nb in range(m + 1):
            x, h = block(h1, h2, na, nb)
            d[x] = h.diagonal()
            i = np.flatnonzero(np.isin(x ^ flip, x))
            off[x[i]] = h[i, np.searchsorted(x, x[i] ^ flip)]
    left = np.flatnonzero((np.arange(len(d)) & pivot) == 0)
    avg = (d[left] + d[left ^ flip]) / 2
    d[left], d[left ^ pivot] = avg + off[left], avg - off[left]
    for j in range(2 * m):
        pairs = d.reshape(-1, 2, 1 << j)
        u, v = pairs[:, 0], pairs[:, 1]
        u[:], v[:] = u + v, u - v
    weights = abs(d[1:]) / len(d)
    weights = weights[weights > TOL]
    assert (len(weights), round(weights.max() / weights.min(), 1)) == {
        "H4": (20, 3.4),
        "H6": (46, 4.9),
        "H2O": (46, 28.2),
    }[molecule]


def check_stabilizer_example(x, g):
    """Bound all stabilizer support sizes and exhibit the optimum at H4, 2.1 A."""
    amplitudes = dict(zip(map(int, x), g))
    sizes = 1 << np.arange(9)
    magnitudes = np.sort(abs(g))[::-1]
    bounds = np.array([magnitudes[:n].sum() ** 2 / n for n in sizes])
    assert abs(bounds.max() - refs["H4", 2.1]["F_bound"]) < TOL
    assert bounds.argmax() == 3 and round(bounds[3], 4) == 0.7890

    # Any five points in an affine three-space span it. With at most four
    # nonzero coefficients the top-four sum already bounds the overlap.
    best_sum = magnitudes[:4].sum()
    for a, b, c, d in combinations(amplitudes, 4):
        span = {a, b, c, d, a ^ b ^ c, a ^ b ^ d, a ^ c ^ d, b ^ c ^ d}
        if len(span) == 8:
            best_sum = max(best_sum, sum(abs(amplitudes.get(i, 0)) for i in span))
    bounds[3] = best_sum**2 / 8
    assert round(bounds[3], 4) == 0.5713 and max(np.delete(bounds, 2)) < 0.572

    # A uniform affine plane with the linear phase (-1)^(x_0 + x_1).
    plane = (51, 85, 170, 204)
    assert plane[0] ^ plane[1] ^ plane[2] ^ plane[3] == 0
    overlap = sum((-1) ** (i & 3).bit_count() * amplitudes[i] for i in plane) / 2
    assert abs(overlap**2 - bounds.max()) < TOL
    assert round(overlap**2, 4) == 0.6489
    assert round(get(("H4", 2.1))["F"], 4) == 0.6795


def check_support_and_spin(key, h1, h2, offset, irreps, p, flip, pivot, saved):
    """Check the selected supports and repeat the singlet test with S^2 and monomials."""
    m = len(h1)
    x, h = block(h1, h2, p, p)
    keep = totally_symmetric(x, irreps)
    x = x[keep]
    h = h[np.ix_(keep, keep)]
    ss = spin_squared(m, p)[np.ix_(keep, keep)]
    g = np.linalg.eigh(h)[1][:, 0]
    if key == ("H4", 2.1):
        check_stabilizer_example(x, g)
    if key[0] == "H2O":
        # Allow excitations from the A1 core orbital for determinant counts only.
        full = determinants(m + 1, p + 1, p + 1)
        full = full[totally_symmetric(full, np.r_[0, irreps])]
        full_flip = 3 * (pivot << 1) * ((1 << (m + 1)) + 1)
        assert (len(full), len(x)) == (133, 65)
        expected = {16: 26, 24: 36, 20: 34}[get(key)["dim"]]
        assert np.isin(full ^ full_flip, full).sum() == expected
    projector = np.eye(len(x))
    for spin in range(1, min(p, m - p) + 1):
        projector -= ss @ projector / (spin * (spin + 1))
    for name, c, labels in bases(x, flip, pivot):
        if name == "occupation":
            continue
        control = saved[*key, name]
        d = (c.T @ h @ c).diagonal()
        if key[0] == "H4":
            assert len(np.unique(d.round(9))) == 6
        if name == "clifford" and key[0] == "H2O" and 1.4 <= key[1] <= 1.9:
            lowest = c[:, d <= d.min() + TOL]
            assert lowest.shape[1] == 1
            assert np.linalg.norm(ss @ lowest - 2 * lowest) < TOL
            assert get(key)["F_single_max"] < TOL
        q, _ = np.linalg.qr(np.vander((d - d.min()) / np.ptp(d), 5, increasing=True))
        masks, phase = signs(tuple(labels), 2 * m)
        w = c @ (phase[:, :, None] * q)
        pmax = np.linalg.eigvalsh(w.transpose(0, 2, 1) @ (projector @ w)).max()
        assert abs(1 - pmax - control["min_residual"] ** 2) < TOL
        _, sigma, vh = np.linalg.svd(ss @ w, full_matrices=False)
        feasible = np.flatnonzero(sigma[:, -1] < TOL)
        assert len(feasible) == control["feasible_masks"]
        if len(feasible):
            energies = []
            for i in feasible:
                sub = w[i] @ vh[i, sigma[i] < TOL].T
                ev, vec = np.linalg.eigh(sub.T @ h @ sub)
                energies.append(ev[0] + offset)
                if masks[i] == control["mask_pure"]:
                    assert abs((g @ sub @ vec[:, 0]) ** 2 - control["F_pure"]) < 1e-8
            assert control["mask_pure"] in masks[feasible]
            assert abs(min(energies) - control["E_pure"]) < 1e-8

        fit = get(key, name)
        v = w[np.flatnonzero(masks == fit["mask"])[0]]
        state = v @ np.linalg.eigh(v.T @ h @ v)[1][:, 0]
        state = projector @ state
        assert abs(state @ state - fit["singlet"]) < TOL
        state /= np.linalg.norm(state)
        assert np.linalg.norm(ss @ state) < TOL
        assert abs(state @ h @ state + offset - control["E_projected"]) < TOL
        assert abs((g @ state) ** 2 - control["F_projected"]) < TOL
        off_support = ~np.any(c, axis=1)
        assert abs(state[off_support] @ state[off_support] - control["outside"]) < TOL


def check_molecular_scans():
    """Check supports and spin, then rephase the integrals and refit in a monomial basis."""
    saved = {(v["system"], v["R"], v["basis"]): v for v in read("spin.csv")}
    for basis, expected in (("matched", "8.12e-03"), ("clifford", "1.77e-02")):
        residuals = [
            v["min_residual"]
            for (molecule, _, name), v in saved.items()
            if molecule == "H6" and name == basis
        ]
        assert len(residuals) == 13 and f"{min(residuals):.2e}" == expected
    excess = []
    for molecule in SYSTEMS:
        dm = None
        for step in range(9, 22):
            r = step / 10
            if step > 9:
                *_, dm = integrals(molecule, r - 0.05, dm)
            h1, h2, offset, irreps, p, _, dm = integrals(molecule, r, dm)
            m = len(h1)
            x = determinants(m, p, p)
            pivot = 1 << (p - 1)
            flip = 3 * pivot * ((1 << m) + 1)
            check_support_and_spin(
                (molecule, r), h1, h2, offset, irreps, p, flip, pivot, saved
            )
            if step == 15:
                check_parities(h1, h2, flip, pivot, molecule)
            rows = np.flatnonzero(totally_symmetric(x, irreps) & np.isin(x ^ flip, x))
            _, c, labels = list(bases(x[rows], flip, pivot))[-1]
            ref = refs[molecule, r]
            # All spin assignments of each spatial occupation pattern must be
            # present after completing the support under S^2.
            alpha, beta = x >> m, x & ((1 << m) - 1)
            patterns = ((alpha ^ beta) << m) | (alpha & beta)
            assert np.isin(patterns, patterns[rows]).sum() == ref["dim_closed"]
            energies = []
            for t in range(1 << m):
                eta = np.array([-1.0 if t & (1 << j) else 1.0 for j in range(m)])
                one = np.einsum("ij,i,j->ij", h1, eta, eta)
                two = np.einsum("ijkl,i,j,k,l->ijkl", h2, eta, eta, eta, eta)
                _, h = block(one, two, p, p)
                a = c.T @ h[np.ix_(rows, rows)] @ c
                d = np.diag(a)
                z = (d - d.min()) / np.ptp(d)
                q, _ = np.linalg.qr(np.vander(z, N=5, increasing=True))
                f = q @ np.linalg.eigh(q.T @ (d[:, None] * q))[1][:, 0]
                energies.append((f @ a @ f, np.linalg.eigvalsh(q.T @ a @ q)[0]))
                if t == 0:
                    # Use the paper's orbital convention for the conditional means.
                    mask = conditional_mask(a, labels, f)
                    trial = f * (-1.0) ** np.bitwise_count(mask & labels)
                    row = get((molecule, r), method="DZ")
                    energy = trial @ a @ trial + offset
                    assert (
                        energy <= row["E_single"] + row["penalty"] - row["peak"] + TOL
                    )
                    assert row["E"] - TOL <= energy < row["E_single"] - 1e-8
                    excess.append(energy - row["E"])
            for name, series in zip(("D", "H"), np.array(energies).T + offset):
                assert abs(series.min() - ref[f"E_{name}_min"]) < TOL
                assert abs(series.max() - ref[f"E_{name}_max"]) < TOL
    ties = np.count_nonzero(np.array(excess) < 1e-8)
    gap = 1000 * np.mean(excess)
    print(
        f"Conditional masks beat the best label at {len(excess)} points, "
        f"match the optimal energy at {ties}, mean excess {gap:.2f} mEh."
    )
    assert (len(excess), ties, round(gap, 2)) == (39, 15, 2.31)


def check_circuit():
    dm = None
    for i in range(18, 31):
        h1, h2, offset, irrep, p, _, dm = integrals("H4", i / 20, dm)
    m = len(irrep)
    n = 2 * m
    pivot = p - 1
    flipped = [pivot, pivot + 1, pivot + m, pivot + m + 1]
    w = sum(1 << q for q in flipped)
    circuit = QuantumCircuit(n)
    circuit.h(pivot)
    for q in flipped[1:]:
        circuit.cx(pivot, q)
    u = Operator(circuit).data.real
    h = np.eye(1 << n) * offset
    for na in range(m + 1):
        for nb in range(m + 1):
            indices, a = block(h1, h2, na, nb)
            h[np.ix_(indices, indices)] += a
    # Check the squared weights against an independent explicit Pauli decomposition.
    for mat, rho in zip((h, u.T @ h @ u), pauli_fractions(h1, h2, w)):
        terms = SparsePauliOp.from_operator(Operator(mat), atol=1e-12)
        diagonal = ~terms.paulis.x.any(axis=1)
        nonconstant = terms.paulis.z.any(axis=1) | ~diagonal
        weights = abs(terms.coeffs) ** 2
        assert (
            abs(
                weights[diagonal & nonconstant].sum() / weights[nonconstant].sum() - rho
            )
            < TOL
        )

    x, _ = block(h1, h2, p, p)
    symmetry = np.bitwise_xor.reduce(
        [np.where((x >> k) & 1, j, 0) for k, j in enumerate(np.tile(irrep, 2))], axis=0
    )
    x = x[symmetry == 0]
    _, c, labels = list(bases(x, w, 1 << pivot))[-1]
    assert np.max(abs(c - u[np.ix_(x, labels)])) < TOL
    a = c.T @ h[np.ix_(x, x)] @ c
    assert np.max(abs(a - u[:, labels].T @ h @ u[:, labels])) < TOL
    assert len(np.unique(a.diagonal().round(9))) == 6
    for degree, method, mask, f, *_ in filters(a, labels, m):
        if method != "HZ":
            continue
        # Independent fit of the polynomial in a monomial basis on the allowed labels.
        base = a.diagonal()
        v = np.vander((base - min(base)) / np.ptp(base), N=degree + 1, increasing=True)
        sign = (-1.0) ** np.bitwise_count(mask & labels)
        assert (
            np.linalg.norm(v @ np.linalg.lstsq(v, sign * f, rcond=None)[0] - sign * f)
            < 1e-8
        )
        state = u[:, labels] @ f
        assert abs(state @ h @ state - f @ a @ f) < TOL
        if degree == 4:
            assert abs(state @ h @ state - (-1.95202776455)) < 1e-6


if __name__ == "__main__":
    check_bounds()
    check_circuit()
    check_molecular_scans()
    print(
        "Verified phase and fidelity bounds, circuit, Pauli weights, spin supports and orbital signs."
    )
