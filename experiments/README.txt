DQI-Inspired Polynomial Filters for Molecular Trial States
Reproducing the numerical results

Keep the scripts and CSV files together. Run these commands from that
directory. No manuscript files, TeX installation or quantum hardware are
needed.

Tables and plot coordinates from the archived results

    python3 report.py

This uses only the Python standard library and the five CSV files. It
writes data.tex in the current directory. An optional path changes the
output, for example "python3 report.py tables.tex". To compare a local
data.tex with the CSVs without writing it, run "python3 report.py --check".

Full reproduction

The reference run used Python 3.14.10, NumPy 2.5.4, SciPy 1.18.1,
PySCF 2.15.1 and Qiskit 2.6.2. The optional shell.nix uses the local
nixpkgs channel. Package versions can affect orbital ordering and gate
counts.

Run the following in a working copy. These commands replace the five
CSV files and data.tex.

    python3 benchmark.py
    python3 check.py
    python3 dqi.py
    python3 report.py

benchmark.py writes references.csv, filters.csv and spin.csv for the
three molecular scans. check.py verifies the energy and fidelity bounds,
spin diagnostics and orbital signs. dqi.py writes dqi.csv and
resources.csv for the H4 preparations. To compare the circuits against
the archived CSVs without replacing them, run "python3 dqi.py --check".

Numerical conventions

The hydrogen chains lie along z. Water lies in the xz plane with its
bisector along z. Start symmetry-adapted RHF at 0.9 angstrom with the
minao guess. Use the previous density every 0.05 angstrom and retain
every second geometry. The SCF energy tolerance is 1e-12 hartree.
Choose the first AO coefficient within 1e-10 of the largest magnitude
in each orbital and make it positive. The low bits of an integer label
store beta occupations. Each spin block starts with the first active
orbital in its least significant bit.

The Krylov basis stops at degree eight or a residual norm below 1e-10
after two orthogonalization passes. For energies tied within 1e-10
hartree, use the smallest mask. In check.py the conditional expectation
algorithm chooses the smallest maximizing group, eliminates its lowest
set bit and assigns the free bits from low to high. Ties within 2e-12
hartree favor bit zero.

Additional controls

The CSVs retain controls omitted from the short paper. In references.csv
the suffixes ed, pure, closed and closed_pure give exact diagonalization
on the selected set, its singlet subspace, the set enlarged by missing
spin partners and the singlet subspace of that enlarged set. The file
also gives the stabilizer fidelity bound, diagonal Pauli weights and
energy extrema over spatial orbital signs. In spin.csv the projected
columns allow weight outside the selected set. The pure columns keep
the set fixed and are blank if no feasible mask exists.

Table 3 uses all-to-all CNOT counts including loading, before routing.
The last two columns average cx/p_accept and cx/p_ground over bond
lengths. For deterministic preparations use p_accept = 1. The grouped
circuit has the same conditional fidelity as DQI at each degree.
The extra native counts in resources.csv use the directed edges on
sites 0,1,2,3,4,15,22,21,20,19,18,14 of IBM Brisbane. The source is
https://github.com/Qiskit/qiskit-ibm-runtime/blob/7a99d12423c21a34253342db5a3faf63ab0f8b6e/qiskit_ibm_runtime/fake_provider/backends/brisbane/conf_brisbane.json
See dqi.py for the routing seed, basis gates and compiler settings.
