# DQI-Inspired Polynomial Filters for Molecular Trial States

[arXiv:2612.40258](https://arxiv.org/abs/2612.40258) · [PDF](https://arxiv.org/pdf/2612.40258)

The manuscript source is in [paper/main.tex](paper/main.tex). The [experiments/](experiments/) directory contains the scripts, per-geometry results, and reproduction instructions.

## Build and verify

Run these commands from the repository root in the supplied Nix shell. The shell includes `just`. If it is not active, use `nix-shell --run 'just check'`.

| Command                                        | Effect                                                                                                                                                |
| ---------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `just`                                         | Typeset the current paper and build the source archive.                                                                                               |
| `just check`                                   | Compile the archive without shell escape or BibTeX and compare the extracted PDF text.                                                               |
| `python3 -B experiments/dqi.py`                | Simulate the H4 circuits at degrees one through four and save the scan. Add `--check` to compare with the existing CSV without writing it.            |
| `just reproduce`                               | Recompute all 39 geometries, run the numerical checks, regenerate the tables and figure data, then rebuild the PDF and archive.                       |
| `python3 experiments/report.py paper/data.tex` | Refresh the manuscript tables and plot coordinates from the saved CSVs alone.                                                                         |

Running `just` creates `output/pdf/clifford-filters.pdf`, `output/arxiv-source.tar.gz`, and `output/arxiv-abstract.txt`. The source archive contains the manuscript TeX files, TikZ plots and circuit diagram, generated numerical tables and coordinates, bibliography database, and compiled bibliography. It can be typeset without Python.

The reference run used Python 3.14.10, NumPy 2.5.4, PySCF 2.15.1, Qiskit 2.6.2 and TeX Live 2025. The Nix expression uses the local nixpkgs channel. Different PySCF versions or SCF starting densities can change the converged RHF branch, especially in stretched water. The manuscript reports the density continuation and orbital sign conventions. After changing the setup, check the prose as well as the generated tables.

## Numerical files

- [benchmark.py](experiments/benchmark.py) builds the active-space Hamiltonians and trial states. [check.py](experiments/check.py) independently constructs the eight-qubit Clifford matrix, decomposes the Hamiltonian into Pauli strings and checks the filter and energy bounds. It also checks the sizes of the spin-complete supports by spatial occupation pattern and recomputes the zero-mask energy extrema by rephasing the one- and two-electron integrals.
- [references.csv](experiments/references.csv) contains exact energies, gaps in the fixed spin-population sector, RHF and two-determinant references, the stabilizer fidelity upper bound, retained Pauli weights, and active orbital irrep IDs.
- [filters.csv](experiments/filters.csv) has one row per system, distance, basis, polynomial degree and objective. Energies, penalties, cross terms, peak and total are in hartree. Distances are in angstrom. All fidelities are squared overlaps. The `E_sub` and `F_sub` columns are the lowest energy and largest possible fidelity on the selected support. The `singlet` column is a probability. The mask is an integer with the beta occupations in the low bits.
- [report.py](experiments/report.py) reads CSVs next to the script and writes `data.tex` in the current directory unless given an output path. The repository build explicitly targets [paper/data.tex](paper/data.tex). The direct wave function scans cover degrees zero through five for every basis. Higher degrees are retained until the degree-eight cap or numerical saturation of the polynomial space.

### Phase and spin controls

The conditional expectation calculation in [check.py](experiments/check.py) fixes the sign of the largest coupling group, eliminates its lowest set bit and assigns the remaining bits in ascending order. It uses the degree-four Clifford diagonal fit. It beats the lowest label at all 39 geometries and matches the exhaustive optimum at 15. The mean energy excess over the optimum is 2.31 mEh. The single-group condition alone certifies 35 geometries.

[spin.csv](experiments/spin.csv) contains 78 degree-four comparisons on the matched determinant support. The two controls answer different questions.

- Projecting the fitted HZ state onto the singlet sector gives the conditional energy and fidelity in the projected columns. The outside column records the projected probability on determinants absent from the original support.
- Requiring the polynomial state itself to be a singlet keeps the support fixed. The square of the minimum residual is the least nonsinglet probability over all masks and polynomials. The count of feasible masks uses a singular-value cutoff of 1e-10. When no mask qualifies, the three fields for the constrained optimum are empty. The check script verifies feasibility using total spin squared directly and constructs the projector independently as a polynomial in that operator.

### H4 circuit simulation

[dqi.py](experiments/dqi.py) refits the polynomial in a monomial basis at each saved Clifford HZ mask. It expands the polynomial in four formal signs before using the relation between the first three parities. Only these expansion coefficients enter the four-qubit state preparation. The eight data qubits start in the zero state. Qiskit simulates the resulting circuit after decomposition into single-qubit gates and CNOTs. The degree-one weighted DQI circuit clears all work qubits reversibly. At degrees two through four the simulation uses the postselected circuit in [Figure 2](paper/circuit.tex).

[dqi.csv](experiments/dqi.csv) records all 52 calculations. `p_accept` is the accepted branch probability and `F` is its conditional ground-state fidelity. `p_ground` is their product, the probability of acceptance followed by the ground energy under ideal phase estimation. No phase-estimation circuit is simulated. `F_fit` compares the accepted state to the direct polynomial state. The control fields `p_zero` and `F_fit_zero` use the degree-one circuit and retain the all-zero work outcome at every degree. The `cx` and `depth` columns count gates and layers before routing or measurement at optimization level zero. Compiler versions may affect these counts.

For a deterministic control, the same script sums each pair of coefficients with the same parity and loads the eight resulting amplitudes on three data bits. The grouped circuit uses eight qubits in total and agrees with the accepted DQI state at all 52 points. Its success probability for an ideal ground-energy outcome is the fidelity itself.

[resources.csv](experiments/resources.csv) contains 117 compilations covering both preparations at four degrees and the two-determinant reference at all 13 geometries. Counts include coefficient loading. The routed counts use the same directed 12-site cycle from the [IBM Brisbane configuration](https://github.com/Qiskit/qiskit-ibm-runtime/blob/7a99d12423c21a34253342db5a3faf63ab0f8b6e/qiskit_ibm_runtime/fake_provider/backends/brisbane/conf_brisbane.json). The report computes waiting times at each geometry before averaging. Counts exclude readout, resets and phase estimation.

### Additional controls in `references.csv`

| Fields                                     | Meaning                                                                                                                                                                                                                                                                                                                  |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `E_ed`, `F_ed`, `p0_ed`                    | Energy, fidelity and singlet probability of the lowest state on the matched determinant support. Its energy equals `E_sub` for both matched and Clifford filters. Its fidelity can lie below the projection weight `F_sub`.                                                                                              |
| `spin_leakage`                             | Frobenius norm of the block of total spin squared connecting the matched support to its complement. A nonzero value means the support is not invariant.                                                                                                                                                                  |
| `*_pure`                                   | Diagonalization in the intersection of the selected space with the singlet sector. The dimension is the number of singlet basis vectors.                                                                                                                                                                                 |
| `*_closed`, `*_closed_pure`                | Diagonalization after adding all missing spin partners, respectively with all spins or restricted to singlets. These use a larger determinant set whenever `spin_leakage` is nonzero.                                                                                                                                    |
| `E_D_min`, `E_D_max`, `E_H_min`, `E_H_max` | Per-geometry degree-four energy extrema over all spatial orbital signs, shared between the two spin blocks. There are 16 choices for H4 and 64 each for H6 and water. The maximum energies give the count of points that beat RHF for every choice, and the minima give the count that beat RHF for at least one choice. |

## Scope and prior work

An exploratory OpenAlex search and review of arXiv papers on 21 December 2026 covered decoded quantum interferometry with chemistry, molecular ground-state preparation and stabilizers, plus CAFQA, commuting Pauli diagonalization and stabilizer subspaces. The closest overlaps include the following.

- [Hamiltonian DQI](https://arxiv.org/abs/2510.07913), especially Section 5.1 and Appendix B, connects simultaneous Clifford diagonalization and spectral sampling. [General Pauli HDQI](https://arxiv.org/abs/2601.18773) and [multivariate DQI](https://arxiv.org/abs/2605.10666) address weighted settings.
- [Carmel and Lindner](https://arxiv.org/abs/2612.04667) analyze the classical reach of HDQI through expectation values, correlation functions and sampling. [Relative decoding](https://arxiv.org/abs/2609.35101) gives a broader polynomial state transduction framework.
- [Ralli et al.](https://arxiv.org/abs/2506.04223) propose DQI-SCF for discrete mean-field optimization.
- [CAFQA](https://arxiv.org/abs/2202.12924) searches a Clifford ansatz. [Selected stabilizer subspaces](https://arxiv.org/abs/2610.21907) use multiple stabilizers in a variational expansion.

Proposition 1 bounds the energy attainable by Pauli Z masks at fixed real amplitudes. It does not guarantee optimal signs or higher fidelity. On the same determinant support, the degree-four Clifford fit has a mean error of 97.5 mEh and fidelity of 0.719, compared with 96.3 mEh and 0.728 for its unrotated counterpart. The search does not establish priority. The circuit demonstration uses the eight allowed H4 labels. The H6 and water scans evaluate states directly. No full CAFQA search, hardware execution or end-to-end resource estimate is reported.
