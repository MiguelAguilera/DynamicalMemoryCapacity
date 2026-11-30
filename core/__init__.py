"""
core -- Mean-field solvers, microscopic simulation and utilities.

Library modules used by the figure scripts in the repository root:

    meanfield_isotropic    MF equations solved directly (isotropic eigenphases, K = 0)
    meanfield_montecarlo   MF equations solved by Monte Carlo sampling (coherent, K != 0)
    meanfield_zero_load    zero-load (α = 0) overlap map, γ_χ and Lyapunov exponents
    spin_simulation        microscopic simulation of the spin network
    rotation_matrices      rotation / SO(M) coupling matrices with prescribed eigenphases
    gaussian_integration   Gaussian expectations on a uniform grid
    spectral_radius        spectral radius of the response matrix χ

Scripts are run from the repository root (e.g. ``python memory_capacity.py``);
modules with an example ``__main__`` are run as ``python -m core.<module>``.
"""
