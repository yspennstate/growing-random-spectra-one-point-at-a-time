# Growing random spectra one point at a time and the order of the eigenvalues

Yitzchak Shmalo, Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem.

Paper: [Growing_Spectra.pdf](Growing_Spectra.pdf) (source: [Growing_Spectra.tex](Growing_Spectra.tex)). Zenodo: [doi:10.5281/zenodo.25177808](https://doi.org/10.5281/zenodo.25177808).

## Abstract

Lyons asked for natural monotone couplings of orthogonal polynomial ensembles. Given a configuration from either of two nested finite-rank projections, we give a rule for sampling the other configuration. The two rules use different clocks and have the same law of the first point kept and the time at which it is kept. We also give a characterization of comparison under all common changes of weight. For weighted Bergman processes on a domain in C^d it is equivalent to the existence, at each point, of a holomorphic function whose squared modulus touches the ratio of the weights from below. We obtain increasing couplings for the spherical ensembles, the Fock and ball processes, and the Gaussian orthogonal ensemble with fixed variance.

We then consider the order in which the points are added. No stationary ordering exists for any fixed-weight univariate orthogonal polynomial ensemble admitting all sizes. On the circle the obstruction already occurs in a finite list. Nevertheless four Haar unitary eigenvalues can be split into two exchangeable pairs, each with the eigenvalue law of a Haar unitary of size two. We give an explicit rule and prove that the split persists under perturbations satisfying three moment conditions.

## Contents

- `Growing_Spectra.tex`, `Growing_Spectra.pdf`: the paper. Build with `tectonic Growing_Spectra.tex`.
- `code/`: exact-arithmetic checks of the finite identities in the paper (the matching rule, the small grids, the finite comparison, the window bound) and numerical examples of the conditional laws. Run `python code/verify.py` and `python code/examples.py` (Python 3.10 or later; NumPy and SciPy for the numerical tests). `Verification.txt` records the output of a full run.
- `Research_Index.csv`: index of the separate research and review assignments described in the AI declaration of the paper.

The finite programs check only the identities stated in the text; they do not establish the analytic claims.
