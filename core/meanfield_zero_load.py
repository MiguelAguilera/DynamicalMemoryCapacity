"""
meanfield_zero_load.py -- Zero-load (α = 0) mean-field dynamics; Fig. 2a attractor.

Implements the α = 0 limit of the dynamical mean-field theory, in which there is
no quenched disorder: the Gaussian noise (covariance R) and the retarded kernel K
vanish, and the dynamics reduce to a deterministic map for the pattern overlaps
m_t (paper, End Matter, "Phase diagram of two-pattern cycles at α = 0"):

    varphi_t = sum_{a,b} σ_a A_{ab} m_t^b,
    m_{t+1}  = (1 - Δ) m_t + (Δ / 2^M) sum_σ σ tanh(β varphi_t).

The module also provides the local susceptibility kappa_t, which defines the
response matrix χ at α = 0, the spectral radius γ_χ (via spectral_radius.py),
and Lyapunov exponents. It is used by chaotic_attractor.py (Fig. 2a),
phase_diagram.py (Fig. 4) and chaotic_attractor_search.py (chaotic-attractor search, End
Matter).

Notation (code -> paper):
    m_t^a          overlap with target pattern a
    varphi_t       effective field (without noise) for each σ
    kappa_t        susceptibility β <1 - tanh^2(β varphi_t)>
    varrho_{t,s}   response matrix χ (strictly lower triangular)
    A              orthogonal coupling matrix A ∈ O(M)
    Delta, beta    update probability Δ, inverse temperature β

Main objects
------------
MeanFieldHopfield : zero-load overlap map with methods reset(), run(),
                    beta_critical(), varrho_spectral_radius(),
                    lyapunov_exponents() and plot() (which saves
                    img/Fig2a.pdf for M >= 3).
"""

import itertools
from typing import Optional, Sequence, Union

import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns

from core.rotation_matrices import soL_from_eigen_angles, rotation_matrix_2D
from core.spectral_radius import estimate_spectral_norms, estimate_spectral_radius

# Type aliases
ArrayLike = Union[np.ndarray, Sequence[float]]

# =============================================================================
# Plotting configuration
# =============================================================================
plt.rc("text", usetex=True)
plt.rc("font", size=22, family="serif", serif=["latin modern roman"])
plt.rc("legend", fontsize=20)
plt.rc("text.latex", preamble=r"\usepackage{amsmath,bm}")


# =============================================================================
# Mean-field model at zero load
# =============================================================================
class MeanFieldHopfield:
    """Zero-load (α = 0) mean-field dynamics with coupling matrix A ∈ O(M).

    State variables are the overlap vector m_t ∈ R^M and the average local
    susceptibility kappa_t = β <1 - tanh^2(β varphi_t)>. Averages over the
    target patterns are computed exactly by enumerating all 2^M realisations
    σ ∈ {-1, +1}^M, which limits M to small values.

    Parameters
    ----------
    M : int, optional
        Number of target patterns (dimension of A); overridden by A0's shape.
    beta : float, optional
        Inverse temperature β.
    Delta : float, optional
        Update probability Δ (Δ = 1: parallel/synchronous updates).
    T : int, optional
        Number of time steps.
    A0 : np.ndarray, shape (M, M), optional
        Coupling matrix. If None: 2x2 rotation by π/4 for M = 2, otherwise an
        SO(M) matrix with all eigenphases π/4 and no mixing.
    H : np.ndarray, shape (M,), optional
        External field projected on the patterns (default: zero).
    """

    def __init__(
        self,
        M: int = 2,
        beta: float = 2.0,
        Delta: float = 0.1,
        T: int = 10_000,
        A0: Optional[np.ndarray] = None,
        H: Optional[np.ndarray] = None,
    ):
        self.M = M
        self.beta = beta
        self.Delta = Delta
        self.T = T

        # --- coupling matrix A ---
        if A0 is not None:
            self.A = np.asarray(A0, dtype=float)
            self.M = self.A.shape[0]
        elif M == 2:
            self.A = rotation_matrix_2D(np.pi / 4)
        else:
            self.A = soL_from_eigen_angles(
                L=M,
                eigen_angles=0.25 * np.pi * np.ones(M // 2),
                plane_angles=None,
            )

        # --- external field ---
        self.H =np.zeros(self.M, dtype=float) if H is None else np.asarray(H, dtype=float)

        # --- pattern realisations: all σ ∈ {-1, +1}^M (rows of S) ---
        self.S =np.array(
            list(itertools.product([-1, 1], repeat=self.M)), dtype=float
        )  # shape [2^M, M]
        self.SA = self.S @ self.A   # precomputed S @ A, shape [2^M, M]
        self.SH = self.S @ self.H   # precomputed S @ H, shape [2^M]

        # --- storage (allocated in reset) ---
        self.ms = None
        self.kappas = None
        self.reset()

    # --- analytic critical β (valid for M = 2, rotation by φ) ---
    def beta_critical(self, phi: Optional[float] = None) -> float:
        """Return the Neimark-Sacker point β_c(φ) where retrieval sets in.

        Obtained by linearising the overlap map around m = 0 for a 2x2
        rotation by φ (paper, End Matter)::

            β_c = [-(1-Δ) cos φ + sqrt((1-Δ)^2 cos^2 φ + Δ(2-Δ))] / Δ

        Parameters
        ----------
        phi : float, optional
            Eigenphase φ; if None it is inferred from A[0, 0], assuming A is a
            2D rotation.

        Returns
        -------
        float
            Critical inverse temperature β_c.
        """
        if phi is None:
            # infer phi from A (assumes 2D rotation)
            phi = np.arccos(np.clip(self.A[0, 0], -1, 1))
        c = np.cos(phi)
        g = self.Delta
        return (-(1 - g) * c + np.sqrt((1 - g) ** 2 * c ** 2 + g * (2 - g))) / g

    # --- reset ---
    def reset(self, m0: Optional[ArrayLike] = None) -> None:
        """Initialise the state and storage arrays.

        Parameters
        ----------
        m0 : array-like, shape (M,), optional
            Initial overlaps (default: m = (1, 0, ..., 0), aligned with the
            first pattern).
        """
        if m0 is None:
            self.m = np.zeros(self.M, dtype=float)
            self.m[0] = 1.0
        else:
            self.m = np.array(m0, dtype=float).reshape(self.M)

        self.ms = np.zeros((self.T, self.M), dtype=float)
        self.kappas = np.zeros(self.T, dtype=float)

        # store initial condition
        self.ms[0] = self.m
        self.kappas[0] = self.beta * np.mean(1 - np.tanh(self.beta * (self.SA @ self.m + self.SH)) ** 2)

    # --- single step ---
    def step(self) -> None:
        """Advance the deterministic α = 0 mean-field map by one step.

        Updates `self.m` and `self.kappa`::

            varphi  = (S A) m + S H
            m_{t+1} = (1 - Δ) m_t + (Δ / 2^M) S^T tanh(β varphi)
            kappa   = β <1 - tanh^2(β varphi)>
        """
        varphi = self.SA @ self.m + self.SH           # [2^M]
        tanh_bv = np.tanh(self.beta * varphi)          # [2^M]

        dm = -self.m + (1.0 / 2 ** self.M) * (self.S.T @ tanh_bv)
        self.m = self.m + self.Delta * dm

        # average local susceptibility
        self.kappa = self.beta * np.mean(1 - tanh_bv ** 2)

    # --- run ---
    def run(self) -> None:
        """Run the trajectory for T steps, storing m in `ms` and kappa in `kappas`."""
        for t in range(self.T - 1):
            self.step()
            self.ms[t + 1] = self.m
            self.kappas[t + 1] = self.kappa

    # --- spectral analysis of the response matrix χ ---
    def varrho_spectral_norms(
        self,
        n_list: Sequence[int] = (1, 2, 3, 5, 8, 13, 21, 34),
        iters: int = 100,
        kappa_burn: int = 0,
        kappa_window: Optional[int] = None,
    ):
        """Estimate ||χ^n||_2 for several n by matrix-free power iteration.

        Thin wrapper around `spectral_radius.estimate_spectral_norms` using
        the stored susceptibilities `kappas`.

        Returns
        -------
        list of (int, float, float)
            Tuples (n, ||χ^n||, ||χ^n||^{1/n}).
        """
        return estimate_spectral_norms(
            self.kappas, self.Delta,
            n_list=n_list, iters=iters,
            kappa_burn=kappa_burn, kappa_window=kappa_window,
        )

    def varrho_spectral_radius(
        self,
        n_list: Sequence[int] = (1, 2, 3, 5, 8, 13, 21, 34),
        iters: int = 100,
        kappa_burn: int = 0,
        kappa_window: Optional[int] = None,
    ):
        """Estimate the spectral radius γ_χ of the response matrix.

        Thin wrapper around `spectral_radius.estimate_spectral_radius`: the
        estimate is max_n ||χ^n||^{1/n} over `n_list`, which is an upper bound
        dominated by the smallest n (see that function's docstring).

        Returns
        -------
        rho_hat : float
            Maximum of ||χ^n||^{1/n} over n_list.
        details : list of (int, float, float)
            Per-n tuples (n, ||χ^n||, ||χ^n||^{1/n}).
        """
        return estimate_spectral_radius(
            self.kappas, self.Delta,
            n_list=n_list, iters=iters,
            kappa_burn=kappa_burn, kappa_window=kappa_window,
        )

    # --- Jacobian of the mean-field map ---
    def jacobian(self, m: np.ndarray) -> np.ndarray:
        """Return the Jacobian of the map at state m.

        J = (1 - Δ) I + (Δ / 2^M) S^T diag(β sech^2(β varphi)) S A.

        Parameters
        ----------
        m : np.ndarray, shape (M,)
            Overlap vector.

        Returns
        -------
        np.ndarray, shape (M, M)
            Jacobian J.
        """
        varphi = self.SA @ m + self.SH
        sech2 = self.beta * (1.0 - np.tanh(self.beta * varphi) ** 2)
        return (1.0 - self.Delta) * np.eye(self.M) \
             + (self.Delta / 2 ** self.M) * (self.S.T * sech2) @ self.S @ self.A

    # --- Lyapunov exponents (Benettin QR algorithm) ---
    def lyapunov_exponents(
        self,
        T_burn: int = 1000,
        n_exp: Optional[int] = None,
    ) -> tuple:
        """Compute Lyapunov exponents from the stored trajectory `ms`.

        Uses Benettin's QR algorithm: `n_exp` orthonormal tangent vectors are
        propagated through the Jacobian, re-orthonormalised by QR at every
        step, and log|R_ii| is accumulated after the burn-in.

        Parameters
        ----------
        T_burn : int, optional
            Transient steps discarded before accumulating.
        n_exp : int, optional
            Number of exponents (default: M).

        Returns
        -------
        lam : np.ndarray, shape (n_exp,)
            Final exponents, in nats per unit time (one time unit = 1/Δ steps).
        lam_t : np.ndarray, shape (T_accum, n_exp)
            Running estimates after the burn-in.
        """
        if n_exp is None:
            n_exp = self.M

        Q = np.eye(self.M, n_exp)
        log_sum = np.zeros(n_exp)
        count = 0

        T_accum = self.T - 1 - T_burn
        lam_t = np.zeros((max(T_accum, 1), n_exp))

        for t in range(self.T - 1):
            J = self.jacobian(self.ms[t])
            Q = J @ Q
            Q, R = np.linalg.qr(Q)

            if t >= T_burn:
                log_sum += np.log(np.abs(np.diag(R)))
                count += 1
                lam_t[count - 1] = log_sum / (count * self.Delta)

        lam = log_sum / (count * self.Delta)
        return lam, lam_t[:count]

    # --- plotting ---
    def plot(self) -> None:
        """Plot overlaps, susceptibility and the phase portrait of the trajectory.

        For M >= 3 the phase portrait is the 3D projection onto (m_1, m_2, m_3)
        of the second half of the trajectory, saved as img/Fig2a.pdf; for
        M = 2 a 2D portrait is shown (not saved).
        """
        time = np.arange(self.T) * self.Delta

        # --- pattern overlaps ---
        fig, ax = plt.subplots()
        ax.plot(time, self.ms)
        ax.set_xlabel(r"$t$")
        ax.set_ylabel(r"$\bm m$", rotation=0, labelpad=20)
        ax.set_title("Pattern overlaps")

        # --- susceptibility ---
        fig, ax = plt.subplots()
        ax.plot(time, self.kappas)
        ax.set_xlabel(r"$t$")
        ax.set_ylabel(r"$\kappa$", rotation=0, labelpad=20)
        ax.set_title("Local susceptibility")

        # --- phase portrait ---
        burn = self.T // 2  # discard transient
        if self.M >= 3:
            from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
            fig = plt.figure()
            ax3 = fig.add_subplot(111, projection="3d")

            ax3.xaxis.pane.set_facecolor((1, 1, 1, 1))
            ax3.yaxis.pane.set_facecolor((1, 1, 1, 1))
            ax3.zaxis.pane.set_facecolor((1, 1, 1, 1))
            ax3.xaxis.pane.set_alpha(1.0)
            ax3.yaxis.pane.set_alpha(1.0)
            ax3.zaxis.pane.set_alpha(1.0)

            ax3.plot(
                self.ms[burn:, 0], self.ms[burn:, 1], self.ms[burn:, 2],
                "k.", markersize=1, alpha=0.02, rasterized=True
            )
            ax3.set_xlabel(r"$m_1$", labelpad=10)
            ax3.set_ylabel(r"$m_2$", labelpad=10)
            ax3.set_zlabel(r"$m_3$")

            lims = [self.ms[burn:, :3].min(), self.ms[burn:, :3].max()]
            ax3.set_xlim(lims)
            ax3.set_ylim(lims)
            ax3.set_zlim(lims)
            plt.tight_layout()
            # partially transparent figure background, but keep the axis panes opaque
            fig.patch.set_alpha(0.5)
            ax3.set_facecolor((1, 1, 1, 1))
            plt.savefig("img/Fig2a.pdf", dpi=600, transparent=True)
        elif self.M == 2:
            fig, ax2 = plt.subplots()
            ax2.plot(self.ms[burn:, 0], self.ms[burn:, 1], "k.", markersize=1)
            ax2.set_xlabel(r"$m_1$")
            ax2.set_ylabel(r"$m_2$")
            ax2.set_aspect("equal", adjustable="box")

        plt.show()
