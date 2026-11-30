"""
chaotic_attractor.py -- Strange attractor of the 4x4 chaotic matrix (Fig. 2a).

Integrates the zero-load (α = 0) mean-field overlap map of
``core/meanfield_zero_load.py`` for the 4x4 orthogonal matrix A found by
``chaotic_attractor_search.py`` (End Matter, "Chaotic attractor search"), at β = 14.7329 and
Δ = 0.1, and draws the strange attractor projected onto (m_1, m_2, m_3).
It also prints the matrix A, its eigenvalues, the ||χ^n||^{1/n} sequence and
the two leading Lyapunov exponents (≈ 0.032 and ≈ -0.001 in the paper).

Usage
-----
    python chaotic_attractor.py        # run from the repository root
    python chaotic_attractor.py --help # options (beta, Delta, T, seed)

Outputs
-------
    img/Fig2a.pdf                      # 3D phase portrait (saved by mf.plot())
    Prints A, its eigenvalues, the ||χ^n||^{1/n} sequence and the two leading
    Lyapunov exponents; shows diagnostic plots.
"""

import argparse

import numpy as np
from matplotlib import pyplot as plt

from core.meanfield_zero_load import MeanFieldHopfield
from core.rotation_matrices import soL_from_eigen_angles

if __name__ == "__main__":
    # --- parameters ---
    M = 4
    beta = 5.0
    Delta = 0.1
    T = 500_000

    # Placeholder values; overwritten by the paper's matrix below.
    eigen_angles = [0.25 * np.pi, 0.25 * np.pi]
    plane_angles = np.random.rand(M // 2) * np.pi*0

    # Chaotic attractor used in the paper (Fig. 2, End Matter): eigenphases
    # φ1 ≈ 0.23π and φ2 ≈ 2π - 1.73π ≈ 0.27π, at β = 14.7329.
    eigen_angles = np.array([0.22819907, 1.73024939]) * np.pi
    plane_angles = np.array([0.23693737, 1.29573937]) * np.pi
    beta = 14.7329

    # --- command-line arguments (defaults are the paper's values above) ---
    parser = argparse.ArgumentParser(
        description="Strange attractor of the 4x4 chaotic matrix at zero load (Fig. 2a)."
    )
    parser.add_argument("--beta", type=float, default=beta,
                        help="inverse temperature (default: %(default)s)")
    parser.add_argument("--Delta", type=float, default=Delta,
                        help="update probability (default: %(default)s)")
    parser.add_argument("--T", type=int, default=T,
                        help="time steps (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=None,
                        help="seed for the small random perturbation of m_0 "
                             "(default: unseeded)")
    args = parser.parse_args()
    beta, Delta, T = args.beta, args.Delta, args.T
    if args.seed is not None:
        np.random.seed(args.seed)


    A0 = soL_from_eigen_angles(L=M, eigen_angles=eigen_angles, plane_angles=plane_angles)
    print(A0)

    print("eigenvalues of A:", np.linalg.eigvals(A0))

    # --- build and run ---
    mf = MeanFieldHopfield(M=M, beta=beta, Delta=Delta, T=T, A0=A0)
    # Note: the β_c formula is exact only for 2x2 rotations; for M = 4 this is
    # the value for a single rotation by φ1, printed for reference.
    print(f"beta_c = {mf.beta_critical(phi=eigen_angles[0]):.4f}")

    m0 = np.zeros(M)
    m0[0] = 1.0
    m0[1:] += np.random.rand(M - 1) * 0.01
    mf.reset(m0=m0)
    mf.run()    
    # --- plots (saves img/Fig2a.pdf) ---
    mf.plot()

    # --- spectral analysis of χ (varrho) ---
    # The printed "estimate" is max_n ||χ^n||^{1/n}, dominated by n = 1; the
    # large-n roots approximate γ_χ (< 1 for the paper's matrix).
    rho_hat, details = mf.varrho_spectral_radius(
        n_list=(1, 2, 3, 5, 8, 13, 21, 34, 50, 100),
        iters=100,
    )
    print(f"\nSpectral radius estimate: {rho_hat:.6f}")
    for n, norm_n, root_n in details:
        print(f"  n = {n:3d}   ||varrho^n|| = {norm_n:.6e}   ^(1/n) = {root_n:.6f}")

    # --- Lyapunov exponents ---
    lam, lam_t = mf.lyapunov_exponents(T_burn=5000, n_exp=2)
    print(f"\nLyapunov exponents: {lam}")


    # --- Lyapunov convergence plot ---
    # (The time axis offset uses 1000 steps, while T_burn above is 5000.)
    time = (1000 + 1 + np.arange(lam_t.shape[0])) * Delta
    fig, ax = plt.subplots()
    for i in range(lam_t.shape[1]):
        ax.plot(time, lam_t[:, i], label=rf"$\lambda_{{{i+1}}}$")
    ax.axhline(0, color="k", linewidth=0.5, linestyle="--")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\lambda$", rotation=0, labelpad=20)
    ax.legend()
    plt.show()