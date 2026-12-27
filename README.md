# Verification scripts for "An obstruction to the Kerr metric in conformal reductions of geodesic orbit spaces"

Francisco R. Villatoro, Escuela de Ingenierías Industriales, Universidad de Málaga (frvillatoro@uma.es)

This repository contains the scripts that verify the explicit formulas of the article and of its
supplementary material, and the script that generates Figs. 2 and 3. The proofs of the article do not
depend on these scripts. The formulas of Sec. V are derived by the scripts from the Kerr metric itself.

## Contents

| File | Purpose |
|---|---|
| `verify_kerr_test.py` | Symbolic derivation of the formulas of Sec. V from the Kerr metric: Hamiltonian (15), null rays of constant latitude (16)-(18), discriminant and critical latitudes (19)-(20), Gram matrix and its invariants (23)-(25), rational recovery of the radius (26)-(27), zero rotation (28)-(32), Euclidean form (40), and the data of the principal rays used in Eq. (S1) of the supplementary material |
| `verify_gram_numerics.py` | Independent numerical test: a non-principal ray is integrated from Hamilton's equations, a Jacobi field is obtained by finite differences, and the Gram invariants are compared with the closed expressions (23)-(24) |
| `verify_examples.py` | Examples of the article: helical quotient (11), two-dimensional black hole at finite level (44)-(47) in both signatures, subtracted Schwarzschild geometry (52)-(53), duality lemma (49)-(51) |
| `verify_supplement.py` | Formulas of the supplementary material (S2)-(S11) |
| `make_figures.py` | Figures 2 and 3 (four PDF panels: `fig2_left.pdf`, `fig2_right.pdf`, `fig3_left.pdf`, `fig3_right.pdf`) |

## Requirements

Python 3 with SymPy, NumPy, SciPy and Matplotlib (`pip install -r requirements.txt`).
The results quoted in the article were obtained with Python 3.13, SymPy 1.14.0, NumPy 2.5.3,
SciPy 1.18.1 and Matplotlib 3.11.2.

## Usage

```
python verify_kerr_test.py
python verify_gram_numerics.py
python verify_examples.py
python verify_supplement.py
python make_figures.py            # writes the four panels to ./figures
```

Every symbolic check prints `True`. The numerical checks of `verify_examples.py` print maximum errors at
rounding level. `verify_gram_numerics.py` prints the drift of the latitude and of the null constraint, also
at rounding level, and a table in which the numerical and the closed values of the Gram invariants agree
to eight significant digits or better.

## License

MIT License (see `LICENSE`).
