"""Exact molecular tests of signed polynomials of a Clifford-basis diagonal.

Run with the Python in shell.nix. No random numbers, decoder or QPU are used.
"""

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import csv
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np
from pyscf import ao2mo, fci, gto, lib, mcscf, scf

lib.num_threads(1)
OUT = Path(__file__).resolve().parent
TOL = 1e-10
MAX_DEGREE = 8


def integrals(molecule, r, dm0):
    if molecule == "H2O":
        t = np.deg2rad(104.5 / 2)
        atoms = [("O", (0, 0, 0))] + [
            ("H", (s * r * np.sin(t), 0, r * np.cos(t))) for s in (-1, 1)
        ]
        group, core = "C2v", 1
    else:
        n = int(molecule[1:])
        atoms = [("H", (0, 0, (j - (n - 1) / 2) * r)) for j in range(n)]
        group, core = "D2h", 0
    mol = gto.M(atom=atoms, basis="sto-3g", unit="Angstrom", verbose=0, symmetry=group)
    mf = scf.RHF(mol)
    mf.init_guess = "minao"
    mf.conv_tol, mf.max_cycle = 1e-12, 200
    mf.kernel(dm0=dm0)
    assert mf.converged
    m, p = mol.nao - core, mol.nelectron // 2 - core
    assert np.all(mf.mo_occ[: p + core] == 2)
    assert np.all(mf.mo_occ[p + core :] == 0)
    # Symmetry-adapted RHF uses separate stable sorts on these two blocks.
    for energies in (mf.mo_energy[: p + core], mf.mo_energy[p + core :]):
        assert np.all(np.diff(energies.round(9)) >= 0)
    irreps = mf.mo_coeff.orbsym[core:]
    # Fix the orbital phase using the first largest-magnitude AO coefficient.
    for column in mf.mo_coeff.T:
        pivot = np.flatnonzero(abs(column) >= abs(column).max() - TOL)[0]
        column *= np.sign(column[pivot])
    cas = mcscf.CASCI(mf, m, 2 * p)
    h1, offset = cas.get_h1eff()
    h2 = ao2mo.restore(1, cas.get_h2eff(), m)
    return h1, h2, offset, irreps, p, mf.e_tot, mf.make_rdm1()


@lru_cache(None)
def determinants(m, na, nb):
    alpha, beta = [fci.cistring.make_strings(range(m), k) for k in (na, nb)]
    return ((alpha[:, None] << m) | beta[None, :]).ravel()


def block(h1, h2, na, nb):
    m = len(h1)
    labels = determinants(m, na, nb)
    idx, h = fci.direct_spin1.pspace(h1, h2, m, (na, nb), np=len(labels))
    assert np.array_equal(idx, np.arange(len(labels)))
    return labels, h


def totally_symmetric(x, irreps):
    """Select determinants in the totally symmetric spatial irrep."""
    symmetry = np.bitwise_xor.reduce(
        [
            np.where((x >> k) & 1, label, 0)
            for k, label in enumerate(np.tile(irreps, 2))
        ],
        axis=0,
    )
    return symmetry == 0


@lru_cache(None)
def spin_squared(m, p):
    n = comb(m, p)
    ss = np.stack(
        [
            fci.spin_op.contract_ss(v.reshape(n, n), m, (p, p)).ravel()
            for v in np.eye(n * n)
        ]
    )
    assert np.allclose(ss, ss.T)
    return ss


@lru_cache(None)
def singlet_projector(m, p):
    values, vecs = np.linalg.eigh(spin_squared(m, p))
    singlets = vecs[:, abs(values) < TOL]
    return singlets @ singlets.T


def support_controls(h, g, ss, singlet, rows):
    """Compare energy minimizers on the matched and spin-completed supports."""

    def solve(idx, spin_zero=False):
        a = h[np.ix_(idx, idx)]
        q = np.eye(len(idx))
        if spin_zero:
            # S^2 is positive semidefinite. Its compressed kernel gives the
            # intersection with the singlet sector, even on a noninvariant set.
            values, vecs = np.linalg.eigh(ss[np.ix_(idx, idx)])
            q = vecs[:, abs(values) < TOL]
            assert np.linalg.norm(ss[:, idx] @ q) < TOL
        energy, coeff = np.linalg.eigh(q.T @ a @ q)
        assert energy[1] - energy[0] > TOL
        v = q @ coeff[:, 0]
        fidelity = (v @ g[idx]) ** 2
        p0 = v @ singlet[np.ix_(idx, idx)] @ v
        assert fidelity <= p0 + TOL and (not spin_zero or abs(p0 - 1) < TOL)
        return energy[0], fidelity, p0, len(energy)

    # Repeatedly add every determinant connected by a nonzero S^2 element.
    keep = np.zeros(len(h), dtype=bool)
    keep[rows] = True
    leakage = np.linalg.norm(ss[np.ix_(~keep, keep)])
    while True:
        add = (~keep) & np.any(abs(ss[:, keep]) > TOL, axis=1)
        if not add.any():
            break
        keep |= add
    assert np.linalg.norm(ss[np.ix_(~keep, keep)]) < TOL
    closed = np.flatnonzero(keep)
    e, f, p0, _ = solve(rows)
    es, fs, _, ns = solve(rows, spin_zero=True)
    ec, fc, pc, _ = solve(closed)
    ecs, fcs, _, ncs = solve(closed, spin_zero=True)
    assert ec <= min(e, ecs) + TOL and max(e, ecs) <= es + TOL
    assert max(f, fs) <= g[rows] @ g[rows] + TOL
    return {
        "E_ed": e,
        "F_ed": f,
        "p0_ed": p0,
        "spin_leakage": leakage,
        "dim_pure": ns,
        "E_pure": es,
        "F_pure": fs,
        "dim_closed": len(closed),
        "E_closed": ec,
        "F_closed": fc,
        "p0_closed": pc,
        "dim_closed_pure": ncs,
        "E_closed_pure": ecs,
        "F_closed_pure": fcs,
    }


def spin_controls(h, g, singlet, c, labels, m, f, degree):
    """Separate projection after the HZ fit from a singlet fit on the same support."""
    # The projector acts on the entire symmetric determinant sector. Truncating
    # its output to the matched span would discard some of the spin partners.
    state = c @ f
    projected = singlet @ state
    p0 = projected @ projected
    assert p0 > TOL
    projected /= np.sqrt(p0)
    outside = projected - c @ (c.T @ projected)
    assert np.linalg.norm(singlet @ projected - projected) < TOL
    assert abs(p0 * (projected @ g) ** 2 - (state @ g) ** 2) < TOL

    d = (c.T @ h @ c).diagonal()
    q = next(q for ell, q in orthogonal_polynomials(d - d.min()) if ell == degree)
    masks, phase = signs(tuple(labels), 2 * m)
    w = c @ (phase[:, :, None] * q)
    # Each W is an isometry. Its image contains a singlet iff (I-Pi_0)W
    # has a nontrivial kernel. Use the rectangular matrix to avoid squaring
    # small singular values in a Gram matrix.
    _, sigma, vh = np.linalg.svd(w - singlet @ w, full_matrices=False)
    feasible = np.flatnonzero(sigma[:, -1] < TOL)
    result = {
        "E_projected": projected @ h @ projected,
        "F_projected": (projected @ g) ** 2,
        "outside": outside @ outside,
        "min_residual": sigma.min(),
        "feasible_masks": len(feasible),
        "mask_pure": None,
        "E_pure": None,
        "F_pure": None,
    }
    if len(feasible):
        energies, states = [], []
        for i in feasible:
            basis = w[i] @ vh[i, sigma[i] < TOL].T
            e, vec = np.linalg.eigh(basis.T @ h @ basis)
            assert len(e) == 1 or e[1] - e[0] > TOL
            energies.append(e[0])
            states.append(basis @ vec[:, 0])
        j = best(np.array(energies))
        v = states[j]
        assert np.linalg.norm(singlet @ v - v) < TOL
        assert np.linalg.norm(v - c @ (c.T @ v)) < TOL
        assert energies[j] >= state @ h @ state - 2 * TOL
        result.update(
            mask_pure=masks[feasible[j]], E_pure=energies[j], F_pure=(v @ g) ** 2
        )
    return result


def pauli_fractions(h1, h2, flip):
    """Squared traceless Pauli weight retained, via full Fock-space traces."""
    m = len(h1)
    d = np.empty(1 << (2 * m))
    coupling = np.zeros_like(d)
    norm_sq = 0.0
    for na in range(m + 1):
        for nb in range(m + 1):
            x, h = block(h1, h2, na, nb)
            norm_sq += np.sum(h * h)
            d[x] = h.diagonal()
            take = np.flatnonzero(np.isin(x ^ flip, x))
            coupling[x[take]] = h[take, np.searchsorted(x, x[take] ^ flip)]
    norm_sq -= len(d) * d.mean() ** 2
    d -= d.mean()
    avg = (d + d[np.arange(len(d)) ^ flip]) / 2
    # Both branches receive the average, with opposite signs on the coupling.
    weights = (d @ d / norm_sq, (avg @ avg + coupling @ coupling) / norm_sq)
    assert all(0 <= w <= 1 + TOL for w in weights)
    return weights


def bases(x, flip, pivot):
    eye = np.eye(len(x))
    left = np.flatnonzero(((x & pivot) == 0) & np.isin(x ^ flip, x))
    right = np.searchsorted(x, x[left] ^ flip)
    matched = np.sort(np.r_[left, right])
    transform = np.column_stack(
        (eye[:, left] + eye[:, right], eye[:, left] - eye[:, right])
    ) / np.sqrt(2)
    assert np.allclose(transform.T @ transform, np.eye(len(matched)))
    yield "occupation", eye, x
    yield "matched", eye[:, matched], x[matched]
    yield "clifford", transform, np.r_[x[left], x[left] ^ pivot]


@lru_cache(None)
def signs(labels, bits):
    masks = np.arange(1 << bits)
    parity = np.bitwise_count(masks[:, None] & np.array(labels)) % 2
    raw = 1 - 2 * parity.astype(np.int8)
    # Remove equivalent masks, including equivalence up to global phase.
    keep = np.unique(raw * raw[:, :1], axis=0, return_index=True)[1]
    keep.sort()
    return masks[keep], raw[keep]


def orthogonal_polynomials(d):
    z = (d - min(d)) / np.ptp(d)
    q = np.ones((len(d), 1)) / np.sqrt(len(d))
    for degree in range(MAX_DEGREE + 1):
        if degree:
            v = z * q[:, -1]
            for _ in range(2):
                v -= q @ (q.T @ v)
            if np.linalg.norm(v) < TOL:
                break
            q = np.column_stack((q, v / np.linalg.norm(v)))
        assert np.max(abs(q.T @ q - np.eye(q.shape[1]))) < TOL
        yield degree, q


def best(energies):
    return np.flatnonzero(energies <= min(energies) + TOL)[0]


def coherence_bounds(h, labels, f):
    """Group ordered off-diagonal contributions by the XOR of label pairs."""
    j, k = np.tril_indices(len(f), -1)
    groups = np.bincount(labels[j] ^ labels[k], weights=2 * f[j] * f[k] * h[j, k])
    return abs(groups).max(), abs(groups).sum()


def fit_polynomials(h, q, s):
    """Diagonal fit and full Rayleigh--Ritz fit for the given signs."""
    poly = q @ np.linalg.eigh(q.T @ (h.diagonal()[:, None] * q))[1][:, 0]
    trial = s * poly
    energies = np.sum((trial @ h) * trial, axis=1)
    v = s[:, :, None] * q
    ev, coeff = np.linalg.eigh(v.transpose(0, 2, 1) @ (h @ v))
    return trial, energies, v, ev, coeff


def orbital_sign_scan(h, labels, m, pivot):
    """Degree-four zero-mask energies for all spatial orbital sign choices."""
    # Both branches have the same singly occupied orbitals. Clear the branch
    # bit before reading occupations from a Clifford label.
    x = labels & ~pivot
    singles = (x >> m) ^ (x & ((1 << m) - 1))
    t = np.arange(1 << m)
    s = (-1.0) ** np.bitwise_count(t[:, None] & singles)
    q = next(q for ell, q in orthogonal_polynomials(h.diagonal()) if ell == 4)
    _, energies, _, ev, _ = fit_polynomials(h, q, s)
    return {"D": energies, "H": ev[:, 0]}


def filters(h, labels, m):
    """Optimize a diagonal-only polynomial, then a full Rayleigh quotient."""
    masks, s = signs(tuple(labels), 2 * m)
    d = h.diagonal()
    previous = np.inf
    for degree, q in orthogonal_polynomials(d):
        # D and D+Z use exactly the same polynomial and label probabilities.
        trial, energies, v, ev, coeff = fit_polynomials(h, q, s)
        k = best(energies)
        candidates = [("D", 0, trial[0]), ("DZ", masks[k], trial[k])]

        # Gaps are checked for reported optima.
        j = best(ev[:, 0])
        for method, index in [("H", 0), ("HZ", j)]:
            assert degree == 0 or ev[index, 1] - ev[index, 0] > TOL
            candidates.append((method, masks[index], v[index] @ coeff[index, :, 0]))
        assert ev[j, 0] <= min(previous, ev[0, 0], trial[k] @ h @ trial[k]) + 2 * TOL
        previous = ev[j, 0]
        assert np.allclose(abs(trial[k]), abs(trial[0]))
        for method, mask, f in candidates:
            peak, total = coherence_bounds(h, labels, f)
            if method.endswith("Z"):
                gain = d @ (f * f) - f @ h @ f
                assert peak - 2 * TOL <= gain <= total + 2 * TOL
            yield degree, method, mask, f, len(s), peak, total


def stabilizer_bound(g, m):
    cumulative = np.cumsum(np.sort(abs(g))[::-1])
    return max(
        cumulative[min(1 << k, len(g)) - 1] ** 2 / (1 << k) for k in range(2 * m + 1)
    )


def calculate(molecule, r, dm0=None):
    h1, h2, offset, irreps, p, rhf, dm = integrals(molecule, r, dm0)
    m = len(h1)
    full_x, full_h = block(h1, h2, p, p)
    full_h += offset * np.eye(len(full_h))
    assert abs(full_h[0, 0] - rhf) < 1e-8
    symmetric = totally_symmetric(full_x, irreps)
    select = np.flatnonzero(symmetric)
    x = full_x[select]
    h = full_h[np.ix_(select, select)]
    values, vectors = np.linalg.eigh(h)
    e0, g = values[0], vectors[:, 0]
    full_e = np.linalg.eigvalsh(full_h)
    assert abs(full_e[0] - e0) < TOL and full_e[1] - e0 > TOL
    # Independent check of the energy and coefficient ordering via CI contraction.
    size = comb(m, p)
    ci = np.zeros(len(full_x))
    ci[select] = g
    two = fci.direct_spin1.absorb_h1e(h1, h2, m, 2 * p, 0.5)
    residual = fci.direct_spin1.contract_2e(two, ci.reshape(size, size), m, 2 * p)
    assert np.linalg.norm(residual.ravel() + (offset - e0) * ci) < 1e-8
    assert fci.spin_op.spin_square0(ci.reshape(size, size), m, 2 * p)[0] < 1e-8

    ss = spin_squared(m, p)
    assert np.linalg.norm(ss[np.ix_(~symmetric, select)]) < TOL
    singlet = singlet_projector(m, p)[np.ix_(select, select)]
    assert np.linalg.norm(singlet @ g - g) < TOL
    pivot = 1 << (p - 1)
    flip = 3 * pivot * ((1 << m) + 1)
    rho_id, rho_c = pauli_fractions(h1, h2, flip)
    upper = stabilizer_bound(g, m)
    partner = np.searchsorted(x, x[0] ^ flip)
    idx = [0, partner]
    energies, coeff = np.linalg.eigh(h[np.ix_(idx, idx)])
    assert energies[1] - energies[0] > TOL
    info = {
        "system": molecule,
        "R": r,
        "E0": e0,
        "gap": full_e[1] - e0,
        "E_HF": rhf,
        "F_HF": g[0] ** 2,
        "E_two": energies[0],
        "F_two": (coeff[:, 0] @ g[idx]) ** 2,
        "F_bound": upper,
        "rho_id": rho_id,
        "rho_c": rho_c,
        "irreps": "-".join(map(str, irreps)),
    }
    records, spin_records = [], []
    for name, c, labels in bases(x, flip, pivot):
        a, target = c.T @ h @ c, g @ c
        proj = c.T @ singlet @ c
        d = a.diagonal()
        tied = np.flatnonzero(d <= d.min() + TOL)
        weights = target[tied] ** 2
        meta = {
            "system": molecule,
            "R": r,
            "basis": name,
            "dim": len(a),
            "E_single": d.min(),
            "F_single_min": weights.min(),
            "F_single_max": weights.max(),
            "E_sub": np.linalg.eigvalsh(a)[0],
            "F_sub": target @ target,
        }
        if name == "matched":
            rows = np.searchsorted(x, labels)
            spin = ss[np.ix_(select, select)]
            info.update(support_controls(h, g, spin, singlet, rows))
            assert abs(info["E_ed"] - meta["E_sub"]) < TOL
            assert info["E_ed"] <= info["E_two"] + TOL
        # Shift the origin to keep numerical errors small during the Ritz solves.
        shifted = a - np.eye(len(a)) * d.min()
        if name == "clifford":
            scans = orbital_sign_scan(shifted, labels, m, pivot)
            for method, values in scans.items():
                info[f"E_{method}_min"] = values.min() + d.min()
                info[f"E_{method}_max"] = values.max() + d.min()
        for degree, method, mask, f, count, peak, total in filters(shifted, labels, m):
            energy, fidelity = f @ a @ f, (target @ f) ** 2
            if degree == 4 and method == "HZ" and name in ("matched", "clifford"):
                control = spin_controls(h, g, singlet, c, labels, m, f, degree)
                assert control["E_projected"] >= info["E_closed_pure"] - TOL
                if control["feasible_masks"]:
                    assert control["E_pure"] >= info["E_pure"] - TOL
                spin_records.append(
                    dict(system=molecule, R=r, basis=name, degree=degree, **control)
                )
            if name == "clifford" and degree == 4:
                if method.endswith("Z"):
                    assert energy <= info[f"E_{method[0]}_min"] + TOL
                else:
                    assert abs(energy - scans[method][0] - d.min()) < TOL
            assert abs(f @ f - 1) < TOL and energy >= meta["E_sub"] - TOL
            assert fidelity <= meta["F_sub"] + TOL
            p0 = f @ proj @ f
            assert fidelity <= p0 + TOL and p0 <= 1 + TOL
            diagonal = d @ (f * f)
            records.append(
                dict(
                    **meta,
                    degree=degree,
                    method=method,
                    mask=mask,
                    masks=count,
                    E=energy,
                    F=fidelity,
                    singlet=p0,
                    penalty=diagonal - d.min(),
                    cross=energy - diagonal,
                    peak=peak,
                    total=total,
                )
            )
    return info, records, spin_records, dm


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: format(v, ".13g") if isinstance(v, float) else v
                    for k, v in row.items()
                }
            )


if __name__ == "__main__":
    references, results, spin_results = [], [], []
    for molecule in ("H4", "H6", "H2O"):
        dm = None
        for step in range(9, 22):
            if step > 9:
                *_, dm = integrals(molecule, step / 10 - 0.05, dm)
            print(molecule, step / 10, flush=True)
            info, records, spin, dm = calculate(molecule, step / 10, dm)
            references.append(info)
            results.extend(records)
            spin_results.extend(spin)
    write_csv(OUT / "references.csv", references)
    write_csv(OUT / "filters.csv", results)
    write_csv(OUT / "spin.csv", spin_results)
