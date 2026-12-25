"""Regenerate the manuscript's LaTeX tabulations and TikZ data from the CSVs."""

import argparse
import csv
from io import StringIO
from math import ceil, log, log1p
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SYSTEMS = ("H4", "H6", "H2O")
POINTS = [(n, i / 10) for n in SYSTEMS for i in range(9, 22)]
TOL = 1e-8


def read(file):
    with (ROOT / file).open() as stream:
        for row in csv.DictReader(stream):
            for k, v in row.items():
                if k not in ("system", "basis", "method", "irreps"):
                    row[k] = None if v == "" else float(v)
            yield row


refs = {(a["system"], a["R"]): a for a in read("references.csv")}
data = {
    (a["system"], a["R"], a["basis"], a["method"], a["degree"]): a
    for a in read("filters.csv")
}
assert sorted(refs) == sorted(POINTS)


def get(key, basis="clifford", method="HZ", degree=4):
    return data[(*key, basis, method, degree)]


def reference(key, name):
    if name == "single":
        return get(key)["E_single"], get(key)["F_single_max"]
    return refs[key]["E_" + name], refs[key]["F_" + name]


def wins(rows, comparator):
    return sum(rows[k]["E"] < comparator(k)[0] - TOL for k in rows), sum(
        rows[k]["F"] > comparator(k)[1] + TOL for k in rows
    )


def bound_count(rows):
    return sum(row["F"] > refs[k]["F_bound"] + TOL for k, row in rows.items())


def reference_rows(name):
    return {k: {"E": refs[k]["E_" + name], "F": refs[k]["F_" + name]} for k in POINTS}


def summary():
    for b, method, label in [
        ("HF", None, "RHF"),
        ("two", None, "Two determinants"),
        ("ed", None, r"ED on $\mathcal S$"),
        ("occupation", "HZ", "All determinants"),
        ("matched", "HZ", "Matched determinants"),
        ("clifford", "D", "Clifford"),
        ("clifford", "DZ", "Clifford"),
        ("clifford", "H", "Clifford"),
        ("clifford", "HZ", "Clifford"),
    ]:
        if method is None:
            rows = reference_rows(b)
            fit = "--"
            p0 = mean(refs[k]["p0_ed"] for k in POINTS) if b == "ed" else 1.0
        else:
            rows = {k: get(k, b, method) for k in POINTS}
            fit = r"$\mathsf " + method.replace("Z", r"_{Z}") + "$"
            p0 = mean(v["singlet"] for v in rows.values())
        energy = mean(1000 * (row["E"] - refs[k]["E0"]) for k, row in rows.items())
        fidelity = mean(row["F"] for row in rows.values())
        yield (
            label,
            fit,
            f"{energy:.1f}",
            f"{fidelity:.3f}",
            f"{p0:.3f}",
            *(wins(rows, lambda k: reference(k, "HF")) if b != "HF" else ("--", "--")),
        )


def snapshot():
    for ref, label in [
        ("HF", "RHF"),
        ("two", "Two determinants"),
        ("single", "Lowest Clifford label"),
        ("occupation", "All determinants"),
        ("matched", "Matched determinants"),
        ("clifford", "Clifford"),
        ("ed", r"ED on $\mathcal S$"),
        ("pure", r"Singlet ED on $\mathcal S$"),
        ("closed_pure", r"Singlet ED on $\mathcal S^+$"),
    ]:
        values = []
        for n in SYSTEMS:
            k = (n, 1.5)
            if ref in ("occupation", "matched", "clifford"):
                row = get(k, ref)
                e, f = row["E"], row["F"]
            else:
                e, f = reference(k, ref)
            values.extend([f"{(e - refs[k]['E0']) * 1000:.1f}", f"{f:.4f}"])
        yield (label, *values)


def spin_rows():
    rows = list(read("spin.csv"))
    assert len(rows) == 2 * len(POINTS)
    for system, molecule in zip(SYSTEMS, (r"$\four$", r"$\six$", r"$\water$")):
        for basis in ("matched", "clifford"):
            scan = {
                (system, v["R"]): v
                for v in rows
                if v["system"] == system and v["basis"] == basis
            }
            assert set(scan) == {k for k in POINTS if k[0] == system}
            fitted = {k: get(k, basis) for k in scan}
            for k, v in scan.items():
                fit, ref = fitted[k], refs[k]
                assert v["degree"] == 4 and 0 <= v["feasible_masks"] <= fit["masks"]
                assert abs(v["F_projected"] * fit["singlet"] - fit["F"]) < TOL
                assert v["E_projected"] >= ref["E_closed_pure"] - TOL
                assert 0 <= v["outside"] <= 1
                feasible = v["feasible_masks"] > 0
                assert feasible == (
                    system != "H6"
                    and not (
                        system == "H2O" and basis == "clifford" and 1.4 <= k[1] <= 1.9
                    )
                )
                if feasible:
                    assert v["min_residual"] < 1e-12
                    assert v["E_pure"] >= max(ref["E_pure"], fit["E"]) - TOL
                    assert 0 <= v["F_pure"] <= fit["F_sub"] + TOL
                else:
                    assert v["min_residual"] > 1e-4
                    assert v["mask_pure"] is v["E_pure"] is v["F_pure"] is None
            yield (
                molecule,
                basis.title(),
                f"{1000 * mean(v['E'] - refs[k]['E0'] for k, v in fitted.items()):.1f}",
                f"{mean(v['F'] for v in fitted.values()):.3f}",
                f"{mean(v['singlet'] for v in fitted.values()):.3f}",
                f"{1000 * mean(v['E_projected'] - refs[k]['E0'] for k, v in scan.items()):.1f}",
                f"{mean(v['F_projected'] for v in scan.values()):.3f}",
                f"{100 * mean(v['outside'] for v in scan.values()):.2f}",
                sum(v["feasible_masks"] > 0 for v in scan.values()),
            )


def phase():
    k = ("H6", 1.5)
    for method in ("D", "DZ", "H", "HZ"):
        row = get(k, method=method)
        mask = int(row["mask"])
        yield (
            r"$\mathsf " + method.replace("Z", r"_{Z}") + "$",
            mask,
            mask.bit_count(),
            f"{1000 * row['penalty']:.1f}",
            f"{1000 * row['cross']:+.1f}",
            f"{1000 * (row['E'] - refs[k]['E0']):.1f}",
            f"{row['F']:.4f}",
            f"{row['singlet']:.4f}",
        )


def degrees():
    for degree in range(6):
        rows = {k: get(k, degree=degree) for k in POINTS}
        dz = [get(k, method="DZ", degree=degree) for k in POINTS]
        yes = sum(v["peak"] > v["penalty"] + TOL for v in dz)
        no = sum(v["total"] < v["penalty"] - TOL for v in dz)
        actual = sum(v["E"] < v["E_single"] - TOL for v in dz)
        assert yes <= actual <= len(dz) - no
        if degree == 4:
            assert (yes, actual) == (35, 39)
            assert {
                k for k, v in zip(POINTS, dz) if v["peak"] <= v["penalty"] + TOL
            } == {("H2O", i / 10) for i in range(15, 19)}
            assert all(
                v["E"] < get(k, method="D")["E"] - TOL for k, v in zip(POINTS, dz)
            )
            assert (
                sum(
                    get(k, method="D")["E"] < v["E_single"] - TOL
                    for k, v in zip(POINTS, dz)
                )
                == 2
            )
        if degree == 5:
            v = get(("H2O", 1.5), method="DZ", degree=degree)
            assert v["total"] < v["penalty"] - TOL
            assert {k for k, v in zip(POINTS, dz) if v["E"] >= v["E_single"] - TOL} == {
                k for k in POINTS if k[0] == "H4" or k in [("H2O", 1.5), ("H2O", 1.6)]
            }
            assert sum(rows[k]["F"] < get(k)["F"] - TOL for k in POINTS) == 20
        yield (
            degree,
            yes,
            no,
            len(dz) - yes - no,
            actual,
            f"{1000 * mean(v['E'] - refs[k]['E0'] for k, v in zip(POINTS, dz)):.1f}",
            f"{1000 * mean(v['E'] - refs[k]['E0'] for k, v in rows.items()):.1f}",
            f"{mean(v['F'] for v in rows.values()):.3f}",
        )


def degree_means():
    for degree in range(6):
        values = []
        for basis, method in [
            ("clifford", "DZ"),
            ("occupation", "HZ"),
            ("matched", "HZ"),
            ("clifford", "HZ"),
        ]:
            rows = {k: get(k, basis, method, degree) for k in POINTS}
            if degree and method == "HZ":
                for k, row in rows.items():
                    assert row["E"] <= get(k, basis, method, degree - 1)["E"] + TOL
            error = mean(1000 * (v["E"] - refs[k]["E0"]) for k, v in rows.items())
            fidelity = mean(v["F"] for v in rows.values())
            values.extend([f"{error:.1f}", f"{fidelity:.3f}"])
        yield (degree, *values)


def h4_scans():
    rows = list(read("dqi.csv"))
    assert len(rows) == 52
    assert (
        round(1000 * min(v["gap"] for (n, _), v in refs.items() if n == "H4"), 2)
        == 11.47
    )
    baseline = {}
    for (system, r), v in refs.items():
        if system == "H4":
            baseline[r] = {
                "E": v["E_two"],
                "F": v["F_two"],
                "p_accept": 1,
                "p_ground": v["F_two"],
            }
    yield "two", 0, baseline
    grouped = []
    for degree in range(1, 5):
        scan = {v["R"]: v for v in rows if v["degree"] == degree}
        assert sorted(scan) == [r for n, r in POINTS if n == "H4"]
        for r, v in scan.items():
            key = ("H4", r)
            fit = get(key, degree=degree)
            assert v["system"] == "H4" and v["qubits"] == 12
            assert abs(v["F_fit"] - 1) < 1e-10
            assert abs(v["E"] - fit["E"]) < TOL and abs(v["F"] - fit["F"]) < TOL
            assert abs(v["p_ground"] - v["p_accept"] * v["F"]) < TOL
            if degree == 1:
                assert abs(v["p_accept"] - 1) < TOL
            else:
                assert v["p_ground"] < get(key, degree=1)["F"] < v["F"]
        sample = scan[1.5]
        if degree == 4:
            assert round(sample["F_fit_zero"], 4) == 0.3007
            assert round(min(v["p_accept"] for v in scan.values()), 3) == 0.294
            assert round(max(v["p_accept"] for v in scan.values()), 3) == 0.509
            assert sum(v["F"] > baseline[r]["F"] + TOL for r, v in scan.items()) == 12
            assert all(v["p_ground"] < baseline[r]["F"] - TOL for r, v in scan.items())
        yield "HZ", degree, scan
        # The three-qubit loader prepares the same state with unit acceptance.
        grouped.append(
            {
                r: {"E": v["E"], "F": v["F"], "p_accept": 1, "p_ground": v["F"]}
                for r, v in scan.items()
            }
        )
    for degree, scan in enumerate(grouped, start=1):
        yield "grouped", degree, scan


def circuit_label(method, degree):
    return {"two": "Two det.", "HZ": f"DQI {degree}", "grouped": f"Grouped {degree}"}[
        method
    ]


def circuits():
    fields = ("p_accept", "F", "p_ground")
    cx = {(v["method"], v["degree"], v["R"]): v["cx"] for v in read("resources.csv")}
    for method, degree, scan in h4_scans():
        if method == "grouped" and degree != 4:
            continue
        # Repetitions at a fixed geometry precede the average over the scan.
        gates = {r: cx[method, degree, r] for r in scan}
        yield (
            circuit_label(method, degree),
            *(f"{mean(v[k] for v in scan.values()):.4f}" for k in fields),
            f"{mean(gates.values()):.1f}",
            f"{mean(gates[r] / v['p_accept'] for r, v in scan.items()):.1f}",
            f"{mean(gates[r] / v['p_ground'] for r, v in scan.items()):.1f}",
        )


def attempts_95(p):
    """Smallest independent-trial budget with success probability at least 95%."""
    assert 0 < p <= 1
    if p == 1:
        return 1
    n = ceil(log(0.05) / log1p(-p))
    assert (1 - p) ** n <= 0.05 < (1 - p) ** (n - 1)
    return n


def resources():
    costs = list(read("resources.csv"))
    assert len(costs) == 9 * 13
    for method, degree, scan in h4_scans():
        rows = {
            v["R"]: v for v in costs if v["degree"] == degree and v["method"] == method
        }
        assert rows.keys() == scan.keys()
        for r, v in rows.items():
            assert v["system"] == "H4"
            if method == "HZ":
                assert all(v[k] == scan[r][k] for k in ("cx", "depth", "qubits"))
                assert (v["load_u"], v["load_cx"], v["load_depth"]) == (15, 11, 23)
            elif method == "grouped":
                assert (v["load_u"], v["load_cx"], v["load_depth"]) == (7, 4, 9)
                assert (v["qubits"], v["cx"], v["ecr"]) == (8, 13, 34)
            else:
                assert (v["u"], v["cx"], v["qubits"]) == (5, 3, 8)
        # A fresh trial starts at the same geometry. Average the resulting
        # waiting times, not the success probabilities, across the scan.
        accepted = mean(1 / v["p_accept"] for v in scan.values())
        ground = mean(1 / v["p_ground"] for v in scan.values())
        if degree in (0, 4):
            ecr = mean(v["ecr"] / scan[r]["p_ground"] for r, v in rows.items())
            assert round(ecr, 1) == {"two": 7.5, "HZ": 220.5, "grouped": 40.5}[method]
        worst = max(attempts_95(v["p_ground"]) for v in scan.values())
        gates = []
        for one, two, depth in [
            ("u", "cx", "depth"),
            ("native_1q", "ecr", "native_depth"),
        ]:
            a, b, d = (mean(v[k] for v in rows.values()) for k in (one, two, depth))
            gates.extend(f"{x:.1f}" for x in (a, b, a + b, d))
        yield (
            circuit_label(method, degree),
            *gates,
            f"{accepted:.2f}",
            f"{ground:.2f}",
            worst,
        )


def lines(system, obs):
    controls = {"rhf": "HF", "twodet": "two", "supportED": "ed"}
    for style in ("rhf", "twodet", "matched", "clifford", "supportED"):
        series = []
        for k in POINTS:
            if k[0] != system:
                continue
            if style in controls:
                e, f = reference(k, controls[style])
            else:
                row = get(k, style)
                e, f = row["E"], row["F"]
            y = f if obs == "F" else 1000 * (e - refs[k]["E0"])
            series.append(f"({k[1]:.1f},{y:.6f})")
        yield r"\draw[" + style + r"] plot coordinates {" + " ".join(series) + "};"


def verify_controls(c):
    two, ed = reference_rows("two"), reference_rows("ed")
    assert wins(c, lambda k: reference(k, "two")) == (34, 28)
    assert bound_count(two) == 29 and bound_count(ed) == 32
    assert wins(ed, lambda k: reference(k, "two")) == (39, 39)
    assert [bound_count({k: two[k] for k in POINTS if k[0] == n}) for n in SYSTEMS] == [
        10,
        9,
        10,
    ]
    assert sum(c[k]["F"] > ed[k]["F"] + TOL for k in POINTS if k[0] == "H4") == 7
    assert round(mean(c[k]["F_sub"] for k in POINTS), 3) == 0.880
    assert round(mean(r["F_closed_pure"] for r in refs.values()), 3) == 0.929
    closed_error = 1000 * mean(r["E_closed_pure"] - r["E0"] for r in refs.values())
    assert round(closed_error, 1) == 21.1
    for k, r in refs.items():
        assert abs(r["E_ed"] - c[k]["E_sub"]) < TOL
        assert r["F_ed"] <= c[k]["F_sub"] + TOL
        assert (r["spin_leakage"] > TOL) == (k[0] != "H2O" or k[1] >= 1.4)
        assert r["E_closed_pure"] <= r["E_pure"] + TOL
        assert (r["p0_closed"] < TOL) == (k[0] == "H2O" and k[1] >= 2.0)
        if k[0] != "H2O":
            assert r["E_pure"] > r["E_ed"] + TOL
    for method, counts, best_mean in [("D", (5, 8), 473.2), ("H", (11, 14), 398.6)]:
        low, high = (f"E_{method}_{s}" for s in ("min", "max"))
        for k, r in refs.items():
            assert r[low] - TOL <= get(k, method=method)["E"] <= r[high] + TOL
            assert get(k, method=method + "Z")["E"] <= r[low] + TOL
        below = tuple(
            sum(r[v] < r["E_HF"] - TOL for r in refs.values()) for v in (high, low)
        )
        error = 1000 * mean(r[low] - r["E0"] for r in refs.values())
        assert below == counts and round(error, 1) == best_mean
        print(
            method,
            "wins over RHF across orbital signs",
            below,
            "best mean error",
            error,
        )


def verify():
    # Fixed probabilities, certified energy gain, lower fidelity.
    key = ("H4", 2.1)
    unmasked, masked = [get(key, method=m, degree=3) for m in ("D", "DZ")]
    assert abs(unmasked["penalty"] - masked["penalty"]) < TOL
    assert masked["peak"] > masked["penalty"] + TOL
    assert masked["E"] < unmasked["E"] - TOL and masked["F"] < unmasked["F"] - TOL
    for row, expected in [(unmasked, (282.0, 0.607)), (masked, (266.2, 0.571))]:
        error = 1000 * (row["E"] - refs[key]["E0"])
        assert (round(error, 1), round(row["F"], 3)) == expected

    c = {k: get(k) for k in POINTS}
    verify_controls(c)
    assert wins(c, lambda k: reference(k, "single")) == (39, 39)
    assert wins(c, lambda k: reference(k, "HF")) == (37, 32)
    assert wins(c, lambda k: (get(k, "matched")["E"], get(k, "matched")["F"])) == (
        19,
        32,
    )
    assert bound_count(c) == 25
    matched = {k: get(k, "matched") for k in POINTS}
    assert bound_count(matched) == 24
    assert wins(
        matched, lambda k: (get(k, "occupation")["E"], get(k, "occupation")["F"])
    ) == (39, 29)
    assert all(refs[k]["rho_id"] > refs[k]["rho_c"] for k in POINTS)
    for n in SYSTEMS:
        sub = {k: v for k, v in c.items() if k[0] == n}
        for k, v in sub.items():
            assert get(k, "matched")["masks"] == v["masks"]
            assert (get(k, "occupation")["masks"], v["masks"]) == {
                "H4": (32, 8),
                "H6": (512, 128),
                "H2O": (256, 64),
            }[n]
        print(
            n,
            "E and F wins vs RHF",
            wins(sub, lambda k: reference(k, "HF")),
            "above stabilizer bound",
            bound_count(sub),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        type=Path,
        nargs="?",
        default=Path("data.tex"),
        help="file to write or check (default: data.tex in the current directory)",
    )
    parser.add_argument("--check", action="store_true", help="compare without writing")
    args = parser.parse_args()
    verify()
    with StringIO() as out:
        print(
            "% Generated by experiments/report.py from the molecular benchmarks.",
            file=out,
        )
        for name, rows, breaks in [
            ("Summary", summary, (3, 5)),
            ("Snapshot", snapshot, (3, 6)),
            ("Spin", spin_rows, (2, 4)),
            ("Phase", phase, ()),
            ("Degree", degrees, ()),
            ("Comparison", degree_means, ()),
            ("Circuit", circuits, (1, 5)),
            ("Resource", resources, (1, 5)),
        ]:
            print("\\newcommand{\\" + name + "Rows}{%", file=out)
            for index, row in enumerate(rows()):
                if index in breaks:
                    print(r"  \addlinespace[2.5pt]", file=out)
                print("  " + " & ".join(map(str, row)) + r" \\", file=out)
            print("}", file=out)
        for name, system in zip(("Four", "Six", "Water"), SYSTEMS):
            for obs in ("E", "F"):
                print("\\newcommand{\\" + name + obs + "}{%", file=out)
                for line in lines(system, obs):
                    print("  " + line, file=out)
                print("}", file=out)
        if args.check:
            assert args.path.read_text() == out.getvalue(), f"Outdated {args.path}"
        else:
            args.path.write_text(out.getvalue())
