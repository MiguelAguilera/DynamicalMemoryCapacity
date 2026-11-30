"""
meanfield_isotropic.py -- Mean-field equations for isotropic eigenphases (K = 0).

Solves the dynamical mean-field (DMFT) equations of the paper for the case in
which the eigenvalues of the disorder couplings Â are uniformly distributed on
the unit circle ("isotropic eigenphases"). The retarded kernel then vanishes,
K = 0, and the quenched noise covariance obeys the Lyapunov equation

    R = q + χ R χ^T,

so the effective single-spin process is driven only by coloured Gaussian noise
z ~ N(0, α R). The overlaps m, the response χ and the correlations q (through
D) are then computed directly from Gaussian averages over z, with no Monte
Carlo sampling (see the "Isotropic eigenphases" section of the paper and
`gaussian_integration.py`).

This solver provides the isotropic mean-field curves of Fig. 1b (`memory_capacity.py`)
and Fig. 2b (`overlap_vs_load.py`). Coherent eigenphases (K ≠ 0) are handled by
`meanfield_montecarlo.py`.

Notation (code -> paper)
------------------------
    m           overlaps m_t with the target patterns
    varrhos     local susceptibility κ_t = β (1 - <tanh²>)
    varrho_mat  response matrix χ_{t,s}
    q_mat       spin autocorrelation q_{t,s}
    R_mat       noise covariance R_{t,s}
    tt_mat      <tanh(β h_t) tanh(β h_s)> (shifted by one index)
    tx_mat      D_{t,s} = <tanh(β h_t) x_s> (shifted by one index)
    alpha1      noise variance α R_{t,t} ("effective alpha")
    Delta       update probability Δ;  beta: inverse temperature β

Main objects
------------
MeanFieldHopfield : mean-field dynamics with methods reset(), step(), run(),
                    plot().
"""

import itertools

import numpy as np
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import torch
from matplotlib import pyplot as plt

# Local utilities: Gaussian quadrature and coupling matrices.
from core.gaussian_integration import gaussian_expect, gaussian_expect_2d, make_gaussian_grid, make_gaussian_grid_2d
from core.rotation_matrices import rotation_matrix_2D, soL_from_eigen_angles

# =============================================================================
# Torch and plotting configuration
# =============================================================================
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

plt.rc("text", usetex=True)
plt.rc("font", size=22, family="serif", serif=["latin modern roman"])
plt.rc("legend", fontsize=20)
plt.rc("text.latex", preamble=r"\usepackage{amsmath,bm}")


# =============================================================================
# Helpers
# =============================================================================
def _window_size(Delta: float, eps: float, T: int) -> int:
    """Return the single-sided memory window W used to truncate the history.

    Since R = sum_n χ^n q (χ^T)^n and χ decays as (1 - Δ)^lag, the
    contribution of q at lag k on one side and lag l on the other is
    suppressed by (1 - Δ)^(k + l). Truncating both sides at W bounds the
    neglected terms by (1 - Δ)^(2W), so W is chosen such that
    (1 - Δ)^(2W) < eps, i.e. W = ceil(log(eps) / (2 log(1 - Δ))).

    Parameters
    ----------
    Delta : float
        Update probability Δ.
    eps : float
        Truncation tolerance. eps = 0 disables truncation (W = T).
    T : int
        Number of time steps (full history length).

    Returns
    -------
    int
        Window size W (T if eps == 0, 1 if Δ >= 1).
    """
    if eps == 0:
        return T
    if Delta >= 1.0:
        return 1
    return int(np.ceil(np.log(eps) / 2 / np.log(1.0 - Delta)))  # Factor 2: two-sided suppression in the series for R


# =============================================================================
# Mean-field solver
# =============================================================================
class MeanFieldHopfield:
    """Mean-field dynamics of the nonreciprocal Hopfield network, K = 0.

    Integrates the overlaps m_t together with the time-time matrices χ, q
    and R of the isotropic-eigenphase DMFT. The target block is encoded by
    the M x M matrix A (`A0`); the disorder enters only through the load
    α and the noise covariance α R.

    Parameters
    ----------
    beta : float
        Inverse temperature β.
    L : int
        Number of target patterns M, used only when `A0` is None.
    alpha : float
        Memory load α = P / N. With α = 0 there is no quenched noise.
    T : int
        Number of time steps stored (including the initial condition).
    A0 : np.ndarray or torch.Tensor, optional
        M x M coupling matrix of the target block. If None, a rotation by
        π/4 (M = 2) or a block rotation with eigenphases π/4 is used.
    Delta : float
        Update probability Δ (Δ = 1: parallel dynamics).
    Nint : int
        Number of points of the 1D Gaussian quadrature grid.
    Nint2 : int
        Number of points per axis of the 2D Gaussian quadrature grid.
    zmax : float
        Truncation of the quadrature grids (in standard deviations).
    eps_max : float
        Tolerance setting the memory window (see `_window_size`).
    device : torch.device, optional
        Device (CUDA if available by default).
    dtype : torch.dtype
        Floating-point dtype.

    Notes
    -----
    A0 may be given as a numpy array or torch tensor; it is moved to
    (device, dtype).
    """

    def __init__(
        self,
        beta: float = 4.0,
        L: int = 2,
        alpha: float = 0.0,
        T: int = 100,
        A0: np.ndarray | torch.Tensor | None = None,  # Numpy or torch
        Delta: float = 1.0,
        Nint: int = 10000,
        Nint2: int = 100,
        zmax: float = 6.0,
        eps_max: float = 1E-12, # Sets the memory window via _window_size()
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        # --- basic numerical / model settings ---
        if A0 is not None:
            self.M = A0.shape[0]  # Infer M from the provided matrix
        else:
            self.M = L  # Otherwise default to L

        self.beta = beta
        self.alpha = alpha
        self.T = T
        self.Tmem = _window_size(Delta, eps=eps_max, T=T)  # Memory window for the χ, q, R recursions
        self.Delta = Delta
        self.zmax = zmax
        self.dtype = dtype

        # --- device selection ---
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # --- state variables (initialised in reset()) ---
        self.m = None
        self.varrho_odd = 0
        self.varrho_even = 0

        # Time series containers (initialised in reset()).
        self.ms = None
        self.varrhos = None
        self.alpha1 = None

        # Warning flag (currently unused, kept for compatibility).
        self._rho_warning_printed = True

        # --- Gaussian integration grids ---
        #   1D grid: E_z[F(mu + sqrt(var) z)]
        #   2D grid: E_{u,v}[F1(...) F2(...)] for correlated pairs
        self.z, self.w, self.dz = make_gaussian_grid(
            Nint=Nint, zmax=self.zmax, device=self.device, dtype=self.dtype
        )

        self.u, self.v, self.w2, self.du, self.dv = make_gaussian_grid_2d(
            Nint=Nint2, zmax=self.zmax, device=self.device, dtype=self.dtype
        )

        # --- pattern configurations and coupling matrix ---
        #   S: all σ ∈ {-1, +1}^M (realisations of the target patterns ξ_i),
        #      shape [2^M, M]
        #   A: orthogonal matrix coupling the target patterns
        #   SA = S @ A, so the field for configuration σ is (σ^T A m)
        self.S = torch.tensor(
            list(itertools.product([-1, 1], repeat=self.M)),
            dtype=self.dtype,
            device=self.device,
        )

        if A0 is None:
            # Default A:
            # - M = 2: 2D rotation by π/4
            # - otherwise: block rotation with all eigenphases π/4
            if L == 2:
                self.A = torch.from_numpy(rotation_matrix_2D(np.pi / 4)).to(
                    device=self.device, dtype=self.dtype
                )
            else:
                self.A = torch.from_numpy(
                    soL_from_eigen_angles(
                        L=self.M,
                        eigen_angles=0.25 * np.pi * np.ones(self.M // 2),
                        plane_angles=None,
                    )
                ).to(device=self.device, dtype=self.dtype)
        else:
            # Clone (torch) or convert (numpy-like) the user-provided A0.
            if isinstance(A0, torch.Tensor):
                self.A = A0.clone().to(device=self.device, dtype=self.dtype)
            else:
                A0_np = np.asarray(A0)
                self.A = torch.from_numpy(A0_np).to(device=self.device, dtype=self.dtype)

        self.SA = self.S @ self.A

        # Initialise dynamics and storage.
        self.reset()

    def reset(self) -> None:
        """Initialise (or reset) the dynamical variables and storage.

        The overlaps start aligned with the first target pattern,
        m_0 = (1, 0, ..., 0); q and R start as identity matrices and χ as zero.
        """
        # --- initial conditions ---
        self.m = torch.zeros(self.M, device=self.device, dtype=self.dtype)
        self.m[0] = 1.0 # Start aligned with the first pattern


        # --- time series (length T; index 0 holds the initial condition) ---
        self.ms = torch.zeros((self.T, self.M), device=self.device, dtype=self.dtype)
        self.ms[0, :] = self.m


        self.varrhos = torch.zeros(self.T, device=self.device, dtype=self.dtype)
        self.alpha1 = torch.zeros(self.T, device=self.device, dtype=self.dtype)

        # --- time-time matrices χ, q, R ---
        self.varrho_mat = torch.zeros((self.T, self.T), device=self.device, dtype=self.dtype)
        self.q_mat = torch.eye(self.T, device=self.device, dtype=self.dtype)
        self.R_mat = torch.eye(self.T, device=self.device, dtype=self.dtype)

        # "tt": <tanh(β h_t) tanh(β h_s)> (diagonal is <tanh²>)
        self.tt_mat = torch.eye(self.T, device=self.device, dtype=self.dtype) * 0

        # "tx" (= D) and "xt": mixed tanh-spin correlations, updated recursively
        self.xt_mat = torch.zeros((self.T, self.T), device=self.device, dtype=self.dtype)
        self.tx_mat = torch.zeros((self.T, self.T), device=self.device, dtype=self.dtype)

    def step(self, t: int) -> None:
        """Advance the mean-field dynamics by one time step.

        Uses the state at index t and writes the new values at index t + 1:
        overlaps m, susceptibility κ, response χ, correlations (tt, D, q) and
        the noise covariance R.

        Parameters
        ----------
        t : int
            Current time index (0 <= t < T - 1).
        """
        beta = self.beta
        Delta = self.Delta

        # Left edge of the memory window: entries older than t0 are neglected.
        t0 = max(0, t + 1 - self.Tmem)

        # --- signal field for each pattern configuration σ ---
        #   g[σ] = σ^T A m_t
        g = self.SA @ self.m  # shape [2^M]

        # --- first and second moments of tanh(β (g + z)), z ~ N(0, α R_tt) ---
        if self.alpha == 0:
            # No quenched noise: deterministic fields
            m1 = torch.tanh(beta * g)
            m2 = torch.tanh(beta * g) ** 2
            var = 0.0
        else:
            # Quenched-noise variance α R_{t,t}
            var = self.alpha * self.R_mat[t, t]

            # E_z[tanh(β g + β z)]: mean β g, variance β² α R_tt
            m1 = gaussian_expect(
                beta * g,
                beta**2 * var,
                F=torch.tanh,
                z=self.z,
                w=self.w,
                dz=self.dz,
            )

            # E_z[tanh²(β g + β z)]
            m2 = gaussian_expect(
                beta * g,
                beta**2 * var,
                F=lambda x: torch.tanh(x) ** 2,
                z=self.z,
                w=self.w,
                dz=self.dz,
            )

        # <tanh²> averaged over the 2^M configurations σ
        t2 = torch.mean(m2)

        # --- overlap update (partially synchronous dynamics) ---
        #   m_{t+1} = (1 - Δ) m_t + Δ 2^{-M} Σ_σ σ <tanh(β h_t^σ)>
        dm = -self.m + (1.0 / (2**self.M)) * (self.S.T @ m1)

        self.m = self.m + Delta * dm

        # --- record time series ---
        self.ms[t + 1, :] = self.m
        self.varrhos[t + 1] = beta * (1 - t2)  # κ_t = β (1 - <tanh²>)
        self.alpha1[t + 1] = var

        # --- response χ: χ_{t+1,t} = Δ κ_t, older lags decay by (1 - Δ) ---
        #   i.e. χ_{t,s} = Δ (1 - Δ)^{t-s-1} κ_s
        self.varrho_mat[t+1, t]    = self.varrhos[t+1] * Delta
        self.varrho_mat[t+1, t0:t] = self.varrho_mat[t, t0:t] * (1 - Delta)
        # Entries before t0 stay zero (never written, never read).

        # --- two-time tanh correlations: tt_mat[t+1, s+1] = <tanh(β h_t) tanh(β h_s)> ---
        gt = beta * (self.SA @ self.ms[t, :])          # [2^M]
        gs = beta * (self.SA @ self.ms[t0:t, :].T).T   # Restricted to the window [t0, t)

        if self.alpha == 0:
            # Deterministic: product of tanh values
            tt_all = torch.tanh(gt).unsqueeze(0) * torch.tanh(gs)  # [t, 2^M]
        else:
            # Jointly Gaussian noise at times t and s (scaled by β):
            #   var1 = Var(z_t), var2 = Var(z_s), cov12 = Cov(z_t, z_s)
            var1 = (beta**2) * self.alpha * self.R_mat[t, t]  # Scalar
            var2  = (beta**2) * self.alpha * torch.diagonal(self.R_mat[t0:t, t0:t])
            cov12 = (beta**2) * self.alpha * self.R_mat[t, t0:t]   # Restricted to the window [t0, t)

            tt_all = gaussian_expect_2d(
                gt.unsqueeze(0),          # [1, 2^M] broadcast over t
                gs,                       # [t, 2^M]
                var1,                     # Scalar
                var2.unsqueeze(1),         # [t, 1]
                cov12.unsqueeze(1),        # [t, 1]
                torch.tanh,
                torch.tanh,
                u=self.u,
                v=self.v,
                w2=self.w2,
                du=self.du,
                dv=self.dv,
            )  # [t, 2^M]

        tt_mean = tt_all.mean(dim=1)  # Average over configurations σ -> [t]

        # Store symmetric entries (note the +1 offset in storage indices).
        self.tt_mat[t+1, t0+1 : t+1] = tt_mean
        self.tt_mat[t0+1 : t+1, t+1] = tt_mean

        # Diagonal: <tanh²> = t2.
        self.tt_mat[t + 1, t + 1] = t2

        # --- D (tx_mat) and q recursions ---
        #   D_{t,s} = (1 - Δ) D_{t,s-1} + Δ <tanh(β h_t) tanh(β h_{s-1})>
        #   q_{t+1,s} = (1 - Δ) q_{t,s} + Δ D_{t,s},   q_{t,t} = 1
        if t0 == 0:
            # Initial-spin column s = 0. The initial spins have conditional
            # mean <x_0>_σ = σ·m_0 (consistent with m_0 = 2^{-M} Σ_σ σ <x_0>_σ
            # and with the micro simulation, which starts at s = ξ^1) and are
            # independent of the noise z, so
            #   D_{t,0} = 2^{-M} Σ_σ (σ·m_0) <tanh(β h_t^σ)>_z,
            #   q_{t+1,0} = (1 - Δ) q_{t,0} + Δ D_{t,0}.
            mu0 = (self.S @ self.ms[0, :]).clamp(-1.0, 1.0)   # <x_0>_σ, [2^M]
            self.tx_mat[t+1, 0] = torch.mean(mu0 * m1)
            self.q_mat[t+1, 0] = (1-Delta)*self.q_mat[t, 0] + Delta*self.tx_mat[t+1, 0]
            self.q_mat[0, t+1] = self.q_mat[t+1, 0]
        else:
            self.tx_mat[t+1, t0] = self.tt_mat[t+1, t0]   # Seed at the left edge of the window

        for s in range(t0, t+1):                        # Window only (full history: range(0, t+1))
            self.tx_mat[t+1, s+1] = (1-Delta)*self.tx_mat[t+1, s] + Delta*self.tt_mat[t+1, s+1]
            self.tx_mat[s+1, t+1] = (1-Delta)*self.tx_mat[s+1, t] + Delta*self.tt_mat[s+1, t+1]

            self.q_mat[t+1, s+1]  = (1-Delta)*self.q_mat[t, s+1]  + Delta*self.tx_mat[t+1, s+1]
            self.q_mat[s+1, t+1]  = self.q_mat[t+1, s+1]
        self.q_mat[t + 1, t + 1] = 1.0


        # --- noise covariance: new row/column of R = q + χ R χ^T ---
        # Since χ is strictly lower triangular, row t+1 of R only needs R up
        # to time t:  R_{s,t+1} = q_{s,t+1} + Σ_{a,b} χ_{s,a} R_{a,b} χ_{t+1,b}.
        Rt = self.R_mat[t0:t+1, t0:t+1]
        R_ = self.varrho_mat[t0:t+1, t0:t+1]
        c  = self.varrho_mat[t+1, t0:t+1]
        u  = self.q_mat[t0:t+1, t+1]

        x   = Rt @ c
        r   = u + R_ @ x
        rtt = self.q_mat[t+1, t+1] + c @ x

        self.R_mat[t0:t+1, t+1] = r
        self.R_mat[t+1, t0:t+1] = r
        self.R_mat[t+1, t+1]    = rtt


    @torch.no_grad()
    def run(self) -> None:
        """Run the dynamics for T - 1 steps from the current state."""
        for t in range(self.T - 1):
            self.step(t)

    def plot(self) -> None:
        """Plot diagnostic figures of the stored trajectories and matrices.

        Shows α R_tt, κ_t, the overlaps m_t, a phase portrait (M = 2 or
        M >= 3) and heat maps of χ, q, tt, D and R; prints a check that χ is
        strictly lower triangular.
        """
        time = (torch.arange(self.T, dtype=self.dtype) * self.Delta).cpu().numpy()

        ms_np = self.ms.cpu().numpy()
        rhos_np = self.varrhos.cpu().numpy()


        # --- noise variance α R_tt ---
        plt.figure()
        plt.plot(time, self.alpha1.cpu().numpy())
        plt.xlabel("Time")
        plt.ylabel(r"$\alpha_{\mathrm{eff}}$")
        plt.title("Effective Alpha Dynamics")

        # --- susceptibility κ_t ---
        plt.figure()
        plt.plot(time, rhos_np, label=r"$\varrho$")
        plt.xlabel("Time")
        plt.legend()

        # --- overlaps m_t ---
        plt.figure()
        plt.plot(time, ms_np)
        plt.ylabel(r"$\bm m$", rotation=0)
        plt.xlabel(r"$t$")

        # --- phase portrait (second half of the trajectory) ---
        if self.M >= 3:
            from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

            fig = plt.figure()
            ax = fig.add_subplot(111, projection="3d")
            ax.plot(
                ms_np[self.T // 2 :, 0],
                ms_np[self.T // 2 :, 1],
                ms_np[self.T // 2 :, 2],
                "k.",
                markersize=1,
            )
            ax.set_xlabel(r"$m_1$")
            ax.set_ylabel(r"$m_2$")
            ax.set_zlabel(r"$m_3$")

            m_min = np.min(ms_np[self.T // 2 :, :])
            m_max = np.max(ms_np[self.T // 2 :, :])
            ax.set_xlim([m_min, m_max])
            ax.set_ylim([m_min, m_max])
            ax.set_zlim([m_min, m_max])

            # Transparent background
            ax.set_facecolor("none")

        elif self.M == 2:
            plt.figure()
            plt.plot(ms_np[self.T // 2 :, 0], ms_np[self.T // 2 :, 1], "k.", markersize=1)
            plt.xlabel(r"$m_1$")
            plt.ylabel(r"$m_2$")

            m_min = np.min(ms_np[self.T // 2 :, :])
            m_max = np.max(ms_np[self.T // 2 :, :])
            plt.xlim([m_min, m_max])
            plt.ylim([m_min, m_max])
            plt.gca().set_aspect("equal", adjustable="box")

        # --- causality check: χ must be strictly lower triangular ---
        A = self.varrho_mat
        print("max on/above diagonal:", torch.triu(A, diagonal=0).abs().max().item())
        print("max strictly below diag:", torch.tril(A, diagonal=-1).abs().max().item())

        # --- heat maps of the time-time matrices ---
        plt.figure()
        plt.imshow(self.varrho_mat[:, :].cpu().numpy(), aspect="auto", origin="upper")
        plt.xlabel(r"$\tau$")
        plt.ylabel(r"$t$")
        plt.title(r"$\varrho(t, \tau)$")
        plt.colorbar()

        plt.figure()
        plt.imshow(self.q_mat[:, :].cpu().numpy(), aspect="auto", origin="upper")
        plt.xlabel(r"$\tau$")
        plt.ylabel(r"$t$")
        plt.title(r"$q(t, \tau)$")
        plt.colorbar()

        plt.figure()
        plt.hist(self.q_mat.cpu().numpy().flatten(), bins=50)
        plt.xlabel(r"$q$")
        plt.title(r"Histogram of $q(t, \tau)$ values")

        plt.figure()
        plt.imshow(self.tt_mat[:, :].cpu().numpy(), aspect="auto", origin="upper")
        plt.xlabel(r"$\tau$")
        plt.ylabel(r"$t$")
        plt.title(r"$t(t) t(\tau)$")
        plt.colorbar()


        plt.figure()
        plt.imshow(self.tx_mat[:, :].cpu().numpy(), aspect="auto", origin="upper")
        plt.xlabel(r"$\tau$")
        plt.ylabel(r"$t$")
        plt.title(r"$t(t) x(\tau)$")
        plt.colorbar()

        plt.figure()
        plt.imshow(self.R_mat[:, :].cpu().numpy(), aspect="auto", origin="upper")
        plt.xlabel(r"$\tau$")
        plt.ylabel(r"$t$")
        plt.title(r"$R(t, \tau)$")
        plt.colorbar()


        plt.show()


# =============================================================================
# Example: single run with a 2D rotation (limit cycle)
# =============================================================================
if __name__ == "__main__":
    phi = 0.05 * np.pi
    beta  = 50
    alpha = 0.202
    T=1000
    A0 = rotation_matrix_2D(phi)
    L=2


    mf = MeanFieldHopfield(L=L, Delta=0.1, A0=A0, alpha=alpha, T=T, beta=beta)


    print(mf.A)
    mf.run()

    print(f"Effective alpha: {mf.alpha1[-1].item():.4f}")
    mf.plot()
