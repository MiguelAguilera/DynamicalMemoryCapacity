"""
spectral_radius.py -- Spectral analysis of the causal response matrix χ.

When the retarded kernel vanishes (K = 0, e.g. at zero load α = 0), the
response matrix χ (called `varrho` in the code) is strictly lower triangular,

    varrho[t, s] = Δ (1 - Δ)^{t-s-1} kappa[s],    t > s,

and zero otherwise (paper, Eq. for χ_{t,s} with isotropic eigenphases). Its
causal structure allows O(N) matrix-vector products without forming the N x N
matrix, so power-iteration estimates of ||χ^n||_2 are cheap even for long
trajectories. These norms are used to estimate the spectral radius
γ_χ = lim_n ||χ^n||^{1/n}, which decides whether the noise covariance R stays
bounded (γ_χ < 1) or diverges (γ_χ > 1); see the boundary β_χ in Fig. 4 and the
fitness of the genetic algorithm (End Matter).

Notation (code -> paper):
    kappa[t]  local susceptibility β (1 - <tanh^2(β h_t)>)
    Delta     update probability Δ
    varrho    response matrix χ

Main objects
------------
    apply_varrho, apply_varrho_T        matrix-free products χ x and χ^T x
    estimate_spectral_norm(s)           power-iteration estimates of ||χ^n||_2
    estimate_spectral_radius            estimate of γ_χ from a list of powers n
    build_varrho_matrix                 explicit χ (validation only)

Usage
-----
    python -m core.spectral_radius         # quick self-test of the routines
"""

import numpy as np
from numba import njit
from typing import Optional, Sequence, Tuple, List

# =============================================================================
# Core matrix-free products: χ x and χ^T x
# =============================================================================
# JIT-compiled with Numba so that the O(N) scalar recursions run at native
# speed rather than through the Python interpreter.

@njit(cache=True)
def apply_varrho(x: np.ndarray, kappa: np.ndarray, Delta: float) -> np.ndarray:
    """Compute y = χ x in O(N) via a forward recursion.

    The recursion is::

        z_t = (1 - Δ) z_{t-1} + kappa[t] x[t],   z_{-1} = 0
        y_t = Δ z_{t-1}

    Parameters
    ----------
    x : np.ndarray, shape (N,)
        Input vector.
    kappa : np.ndarray, shape (N,)
        Local susceptibilities.
    Delta : float
        Update probability Δ.

    Returns
    -------
    np.ndarray, shape (N,)
        χ x.
    """
    a = 1.0 - Delta
    N = len(x)
    y = np.empty(N)
    z = 0.0
    for t in range(N):
        y[t] = Delta * z
        z = a * z + kappa[t] * x[t]
    return y


@njit(cache=True)
def apply_varrho_T(y: np.ndarray, kappa: np.ndarray, Delta: float) -> np.ndarray:
    """Compute x = χ^T y in O(N) via a backward recursion.

    The recursion is::

        w_t = y[t+1] + (1 - Δ) w_{t+1},   w_{N-1} = 0
        x_t = kappa[t] Δ w_t

    Parameters
    ----------
    y : np.ndarray, shape (N,)
        Input vector.
    kappa : np.ndarray, shape (N,)
        Local susceptibilities.
    Delta : float
        Update probability Δ.

    Returns
    -------
    np.ndarray, shape (N,)
        χ^T y.
    """
    a = 1.0 - Delta
    N = len(y)
    x = np.empty(N)
    w = 0.0
    for t in range(N - 1, -1, -1):
        if t < N - 1:
            w = y[t + 1] + a * w
        else:
            w = 0.0
        x[t] = kappa[t] * Delta * w
    return x


# =============================================================================
# Iterated products: χ^n x and (χ^T)^n x
# =============================================================================

@njit(cache=True)
def apply_varrho_n(x: np.ndarray, kappa: np.ndarray, Delta: float, n: int) -> np.ndarray:
    """Compute χ^n x by n successive forward sweeps, O(n N)."""
    for _ in range(n):
        x = apply_varrho(x, kappa, Delta)
    return x


@njit(cache=True)
def apply_varrho_T_n(x: np.ndarray, kappa: np.ndarray, Delta: float, n: int) -> np.ndarray:
    """Compute (χ^T)^n x by n successive backward sweeps, O(n N)."""
    for _ in range(n):
        x = apply_varrho_T(x, kappa, Delta)
    return x


# =============================================================================
# Spectral norm estimation via power iteration
# =============================================================================

def estimate_spectral_norm(
    kappa: np.ndarray,
    Delta: float,
    n: int = 1,
    iters: int = 60,
    seed: int = 0,
) -> float:
    """Estimate ||χ^n||_2 (largest singular value of χ^n) by power iteration.

    Power iteration is applied to (χ^n)^T χ^n; cost O(iters n N), with no
    matrix stored.

    Parameters
    ----------
    kappa : np.ndarray, shape (N,)
        Susceptibility sequence.
    Delta : float
        Update probability Δ.
    n : int, optional
        Matrix power.
    iters : int, optional
        Number of power-iteration steps.
    seed : int, optional
        RNG seed for the initial vector.

    Returns
    -------
    float
        Estimated ||χ^n||_2 (0.0 if the iteration collapses or diverges).
    """
    N = len(kappa)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=N)
    x /= np.linalg.norm(x) + 1e-30

    for _ in range(iters):
        # x -> (χ^n)^T χ^n x
        y = apply_varrho_n(x, kappa, Delta, n)
        z = apply_varrho_T_n(y, kappa, Delta, n)
        nz = np.linalg.norm(z)
        if nz < 1e-30 or not np.isfinite(nz):
            return 0.0
        x = z / nz

    # Final estimate: ||χ^n x|| with x ≈ top right singular vector
    y = apply_varrho_n(x, kappa, Delta, n)
    return float(np.linalg.norm(y))


# =============================================================================
# Batch estimation over multiple powers
# =============================================================================

def estimate_spectral_norms(
    kappa: np.ndarray,
    Delta: float,
    n_list: Sequence[int] = (1, 2, 3, 5, 8, 13, 21, 34),
    iters: int = 60,
    seed: int = 0,
    kappa_burn: int = 0,
    kappa_window: Optional[int] = None,
) -> List[Tuple[int, float, float]]:
    """Estimate ||χ^n||_2 and its n-th root for each n in `n_list`.

    The susceptibility sequence can be restricted to a tail segment via
    `kappa_burn` / `kappa_window` to focus on the stationary regime. Powers
    n outside 0 < n < (segment length) are dropped.

    Parameters
    ----------
    kappa : np.ndarray, shape (T,)
        Full susceptibility sequence.
    Delta : float
        Update probability Δ.
    n_list : sequence of int, optional
        Powers to evaluate.
    iters : int, optional
        Power-iteration steps per n.
    seed : int, optional
        RNG seed.
    kappa_burn : int, optional
        Number of initial time steps to discard.
    kappa_window : int, optional
        If set, use only the last `kappa_window` steps (after the burn-in).

    Returns
    -------
    list of (int, float, float)
        Tuples (n, ||χ^n||, ||χ^n||^{1/n}), sorted by n.
    """
    kappa = np.asarray(kappa, dtype=float)
    T = len(kappa)

    # --- select stationary segment ---
    start = int(kappa_burn)
    if kappa_window is not None:
        start = max(start, T - int(kappa_window))
    kappa_seg = kappa[start:]

    N = len(kappa_seg)
    n_list = sorted({int(n) for n in n_list if 0 < int(n) < N})
    if not n_list:
        return []

    results = []
    for n in n_list:
        sigma = estimate_spectral_norm(kappa_seg, Delta, n=n, iters=iters, seed=seed)
        root = sigma ** (1.0 / n) if sigma > 0 else 0.0
        results.append((n, sigma, root))

    return results


# =============================================================================
# Spectral radius estimate: γ_χ from ||χ^n||^{1/n}
# =============================================================================

def estimate_spectral_radius(
    kappa: np.ndarray,
    Delta: float,
    n_list: Sequence[int] = (1, 2, 3, 5, 8, 13, 21, 34),
    iters: int = 60,
    seed: int = 0,
    kappa_burn: int = 0,
    kappa_window: Optional[int] = None,
) -> Tuple[float, List[Tuple[int, float, float]]]:
    """Estimate the spectral radius γ_χ = lim_{n→∞} ||χ^n||^{1/n}.

    The estimate is the maximum of ||χ^n||^{1/n} over the supplied `n_list`.
    Note that ||χ^n||^{1/n} ≥ γ_χ for every n (Gelfand's formula), so this
    maximum is an upper bound that is dominated by the smallest n in the list;
    to approximate the limit, pass only large powers (as done in
    phase_diagram.py) or inspect the per-n roots in `details`.

    Parameters
    ----------
    kappa, Delta, n_list, iters, seed, kappa_burn, kappa_window
        As in `estimate_spectral_norms`.

    Returns
    -------
    rho_hat : float
        Maximum of ||χ^n||^{1/n} over n_list (NaN if no valid n).
    details : list of (int, float, float)
        Per-n results from `estimate_spectral_norms`.
    """
    details = estimate_spectral_norms(
        kappa, Delta, n_list=n_list, iters=iters, seed=seed,
        kappa_burn=kappa_burn, kappa_window=kappa_window,
    )
    if not details:
        return np.nan, []

    rho_hat = max(entry[2] for entry in details)
    return rho_hat, details


# =============================================================================
# Explicit matrix construction (validation / small systems only)
# =============================================================================

def build_varrho_matrix(kappa: np.ndarray, Delta: float) -> np.ndarray:
    """Build the full N x N matrix χ (O(N^2) storage; validation only).

    Entries are varrho[t, s] = Δ (1 - Δ)^{t-s-1} kappa[s] for t > s, else 0.

    Parameters
    ----------
    kappa : np.ndarray, shape (N,)
        Susceptibility sequence.
    Delta : float
        Update probability Δ.

    Returns
    -------
    np.ndarray, shape (N, N)
        Strictly lower-triangular response matrix.
    """
    kappa = np.asarray(kappa, dtype=float)
    N = len(kappa)
    a = 1.0 - Delta
    varrho = np.zeros((N, N), dtype=float)
    for s in range(N - 1):
        lags = np.arange(N - s - 1, dtype=float)
        varrho[s + 1 :, s] = Delta * a ** lags * kappa[s]
    return varrho


# =============================================================================
# Quick self-test
# =============================================================================

if __name__ == "__main__":
    np.random.seed(0)

    N, Delta = 500, 0.1
    kappa = 0.8 * np.ones(N)

    # --- compare matrix-free vs explicit for n = 1 ---
    varrho = build_varrho_matrix(kappa, Delta)
    x = np.random.randn(N)

    y_mat = varrho @ x
    y_mf = apply_varrho(x, kappa, Delta)
    print(f"matvec error:  {np.max(np.abs(y_mat - y_mf)):.2e}")

    sigma_svd = np.linalg.svd(varrho, compute_uv=False)[0]
    sigma_pi = estimate_spectral_norm(kappa, Delta, n=1, iters=100)
    print(f"||varrho||  SVD = {sigma_svd:.6f},  power iter = {sigma_pi:.6f}")

    # --- spectral radius over multiple n ---
    rho_hat, details = estimate_spectral_radius(kappa, Delta, iters=100)
    print(f"\nspectral radius estimate: {rho_hat:.6f}")
    for n, norm_n, root_n in details:
        print(f"  n={n:3d}  ||varrho^n|| = {norm_n:.6e}  ^(1/n) = {root_n:.6f}")