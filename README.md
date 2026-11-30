# Dynamical Memory Capacity

Code accompanying the paper

> M. Aguilera and D. De Martino, *Storing Infinite Dynamical Attractors in
> Nonreciprocal Associative Neural Networks*.

It implements the dynamical mean-field (MF) theory for nonreciprocal Hopfield
networks storing an extensive number of dynamical attractors (limit cycles and
chaotic attractors), together with the microscopic spin simulations used to
validate it, and generates all figures of the paper.

## Requirements

Python ≥ 3.10 with

```
numpy scipy torch numba matplotlib seaborn pandas
```

`torch` is used for the MF solvers and the microscopic simulations; a CUDA GPU
is used automatically if available (otherwise CPU). The microscopic
simulations at `N = 500,000` are computationally expensive.

All scripts are run from the repository root (they use relative paths such as
`img/` and `cache/`), e.g. `python memory_capacity.py`. Figures are written to `img/`.

The main parameters (system sizes, sample counts, ranges, ...) can be changed
from the command line; the defaults reproduce the paper. See `python <script>.py --help`.

## Repository layout

### Core modules (`core/`)

Library code imported by the figure scripts (as `from core.<module> import ...`).

| File | Content |
|---|---|
| `core/meanfield_isotropic.py` | `MeanFieldHopfield`: MF equations solved directly (isotropic eigenphases, `K = 0`; Gaussian averages over `z`). |
| `core/meanfield_montecarlo.py` | `MeanFieldHopfieldMC`: MF equations solved by Monte Carlo sampling of the effective single-spin process (coherent eigenphases, `K ≠ 0`), with control-variate estimators of `χ` and `D`. |
| `core/meanfield_zero_load.py` | Zero-load (`α = 0`) overlap map, spectral radius of `χ`, and Lyapunov exponents. |
| `core/spin_simulation.py` | Microscopic simulation of the spin network (`run_spin_simulation`). |
| `core/rotation_matrices.py` | 2×2 rotation matrices `Ω_φ` and SO(M) matrices from eigen/plane angles. |
| `core/gaussian_integration.py` | Gaussian expectations on a uniform grid (torch), used by `meanfield_isotropic.py`. |
| `core/spectral_radius.py` | Estimation of the spectral radius `γ_χ` of the response matrix. |

### Figure scripts (repository root)

| Figure | Script | Notes |
|---|---|---|
| Fig. 1a | `memory_capacity.py --mode coherent` | → `img/Fig1a.pdf`. |
| Fig. 1b | `memory_capacity.py` (default `--mode isotropic`) | → `img/Fig1b.pdf`. |
| Fig. 1 insets | `eigenvalue_insets.py` | → `img/Fig1a_eigenvalues.pdf`, `img/Fig1b_eigenvalues.pdf`. |
| Fig. 2a | `chaotic_attractor.py` | Runs the `α = 0` dynamics of the 4×4 chaotic matrix (`eigen_angles = [0.22819907, 1.73024939]π`, `plane_angles = [0.23693737, 1.29573937]π`, `β = 14.7329`) → `img/Fig2a.pdf`; also prints the spectral radius of `χ` and the Lyapunov exponents. |
| Fig. 2b | `overlap_vs_load.py` | Coherent and isotropic MF + micro sweeps over `α` → `img/Fig2b.pdf` (data in `img/Fig2b_data.npz`). |
| Fig. 3 | `partial_coherence.py` | Plots precomputed `α_c(β, σ_φ, φ)` from `N = 50,000` simulations stored in `cache/ALPHAC_avg10.dat` and plots α_c/α^AGS(β) for every (β, φ) → `img/Fig3.pdf`. |
| Fig. 4 | `phase_diagram.py` | Phase diagram of the `α = 0` dynamics (`β_c`, `β*`, `β_χ`) → `img/Fig4.pdf`. |
| End Matter (chaotic A) | `chaotic_attractor_search.py` | Island-model genetic algorithm searching SO(4) matrices with chaotic `α = 0` dynamics and `γ_χ < 1`. |

## Caching

Long computations are cached and reused on re-runs:

- `memory_capacity.py` and `phase_diagram.py` cache results under `cache/`.
- `overlap_vs_load.py` caches under `~/dynamical_hopfield_cache/sweep_alpha_attractor`
  (set by `CACHE_DIR` at the top of the script).

Delete the corresponding cache folders to recompute from scratch.

## Acknowledgements

The code was written by the authors. Claude Code (Anthropic) was used to help
reorganise the original code into this repository (file layout, command-line
options, documentation and comments).

## License

See `LICENSE`.
