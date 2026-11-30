"""
meanfield_montecarlo.py -- Monte Carlo solver of the mean-field equations.

Solves the dynamical mean-field (DMFT) equations of the paper by Monte Carlo
sampling of the effective single-spin process

    h_t^σ = σ^T A m_t + α Σ_{s<t} K_{t,s} x_s + z_t,    z ~ N(0, α R),

with 2^M pattern configurations σ and `Nsamples` trajectories per σ. This is
needed for coherent eigenphases, where the retarded kernel K ≠ 0 makes the
single-spin process non-Markovian (Fig. 1a and the coherent curves of
Fig. 2b; see the "Coherent eigenphases" section and the End Matter,
"Recursive computation of K, R"). The response χ and the correlations D are
estimated by splitting each spin into its conditional mean given the field
history plus a zero-mean residual, which reduces the sampling variance while
keeping the estimators unbiased ("control variate"; End Matter, "Numerical
setup").

Two eigenvalue modes are supported:

- 'isotropic': eigenphases uniform on the unit circle, K = 0 and
  R = q + χ R χ^T.
- 'coherent': all eigenvalues in pairs e^{±iφ_k}; per angle φ_k the complex
  matrices G_k, S_k obey G = e^{iφ}(I + χ G) and
  S = q + e^{iφ} χ S + e^{-iφ} S χ^T - χ S χ^T, and K = mean_k Re[G_k],
  R = mean_k Re[S_k].

Notation (code -> paper)
------------------------
    m            overlaps m_t
    varrhos      local susceptibility κ_t = β (1 - <tanh²>)
    varrho_mat   response matrix χ_{t,s}
    q_mat        spin autocorrelation q_{t,s}
    R_mat        noise covariance R_{t,s}
    K_mat        retarded kernel K_{t,s}
    tt_mat       <tanh(β h_t) tanh(β h_s)> (shifted by one index)
    tx_mat       D_{t,s} = <tanh(β h_t) x_s> (shifted by one index)
    S_mats, G_mats  per-angle complex matrices S_k, G_k (coherent mode)
    x_samples, tau_samples  sampled spins x_t and update gates τ_t
    Delta, beta, alpha      Δ, β, α

Main objects
------------
MeanFieldHopfieldMC : Monte Carlo mean-field dynamics with methods reset(),
                      step(), run(), plot().

Usage
-----
    python -m core.meanfield_montecarlo      # example single run (diagnostic plots)
"""

import itertools
from math import tau

import numpy as np
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import torch
from matplotlib import pyplot as plt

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
# Monte Carlo mean-field solver
# =============================================================================
class MeanFieldHopfieldMC:
    """Monte Carlo solver of the mean-field dynamics.

    Two eigenvalue modes are selected with the ``mode`` argument:

    ``mode='isotropic'`` (default)
        Eigenphases of the disorder couplings uniformly distributed on the
        unit circle. The retarded kernel K vanishes and R is updated with the
        Lyapunov recursion R = q + χ R χ^T.

    ``mode='coherent'``
        All eigenvalues come in coherent pairs e^{±iφ_k}. For each angle the
        retarded kernel is K = Re[G], with

            G = e^{iφ} (I + χ G),

        solved causally row by row, and the noise covariance is R = Re[S],
        with the Lyapunov-type recursion

            S = q + e^{iφ} χ S + e^{-iφ} S χ^T - χ S χ^T,

        also solved causally by a lower-triangular linear system at each
        step. K and R are averaged over the angles φ_k.

    In both modes the retarded coupling α Σ_s K_{t,s} x_s enters the field.
    Since only the strictly lower-triangular part of K is filled (unless
    ``include_diag``), the coupling only involves s < t; the equal-time term
    is cancelled by the diagonal exclusion J_ii = 0 (End Matter).

    Parameters
    ----------
    beta : float
        Inverse temperature β.
    L : int
        Number of target patterns M, used only when `A0` is None.
    alpha : float
        Memory load α.
    T : int
        Number of time steps stored (including the initial condition).
    A0 : np.ndarray or torch.Tensor, optional
        M x M coupling matrix of the target block. If None, a rotation by
        π/4 (M = 2) or a block rotation with eigenphases π/4 is used.
    Delta : float
        Update probability Δ.
    Nsamples : int
        Number of sampled trajectories per pattern configuration σ.
    Nextra : int, optional
        If > 0, number of extra noise draws per trajectory used to estimate
        the moments of tanh(β h_t) (the overlaps m and κ) with lower
        variance; the trajectories themselves are not extended.
    m_init : np.ndarray or torch.Tensor, optional
        Initial overlaps m_0 (default: aligned with the first pattern).
    device : torch.device, optional
        Device (CUDA if available by default).
    dtype : torch.dtype
        Floating-point dtype.
    mode : {'isotropic', 'coherent'}
        Eigenvalue mode (see above).
    phi : float or sequence of float
        Eigenphase(s) φ_k of the disorder couplings (coherent mode only).
    max_range_varrho : int, optional
        Maximum lag of the χ estimator (None: full history; 0 if Δ = 1).
    include_diag : bool
        If False (default), drop the n = 0 identity term of G/K, i.e. the
        equal-time self-coupling cancelled by J_ii = 0.
    """

    def __init__(
        self,
        beta: float = 4.0,
        L: int = 2,
        alpha: float = 0.0,
        T: int = 100,
        A0: np.ndarray | torch.Tensor | None = None,
        Delta: float = 1.0,
        Nsamples: int = 10000,
        Nextra: int = None,  # Extra noise draws for the moments only (no trajectory)
        m_init: np.ndarray | torch.Tensor | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        mode: str = "isotropic",  # 'isotropic' or 'coherent'
        phi: float = 0.0,       # Eigenphase(s) φ, used only for mode='coherent'
        max_range_varrho: int | None = None,  # Max lag of the χ estimator (None: no limit)
        include_diag: bool = False,  # If False, drop the n=0 identity term from G/K (no self-coupling)
        ):
        if A0 is not None:
            self.M = A0.shape[0]
        else:
            self.M = L

        self.beta = beta
        self.alpha = alpha
        self.T = T
        self.Delta = Delta
        self.Nsamples = Nsamples
        self.Nextra = Nextra
        self.dtype = dtype
        self.mode = mode

        self.m_init = m_init
        # Normalise phi to a list so that a single float and a list both work.
        if isinstance(phi, (list, tuple, np.ndarray)):
            self.phis = [float(p) for p in phi]
        else:
            self.phis = [float(phi)]
        self.n_pairs = len(self.phis)
        if Delta == 1:
            self.max_range_varrho = 0  # Parallel dynamics: no memory beyond one step
        elif max_range_varrho is None:    # Default: full history
            self.max_range_varrho = T # min(int(np.ceil(np.log(0.001)/np.log(1 - Delta))), T - 1)
        else:
            self.max_range_varrho = max_range_varrho

        self.include_diag = include_diag

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        # --- pattern configurations σ ∈ {-1, +1}^M and coupling matrix A ---
        self.S = torch.tensor(
            list(itertools.product([-1, 1], repeat=self.M)),
            dtype=self.dtype, device=self.device,
        )

        if A0 is None:
            if L == 2:
                self.A = torch.from_numpy(rotation_matrix_2D(np.pi / 4)).to(
                    device=self.device, dtype=self.dtype)
            else:
                self.A = torch.from_numpy(
                    soL_from_eigen_angles(
                        L=self.M,
                        eigen_angles=0.25 * np.pi * np.ones(self.M // 2),
                        plane_angles=None,
                    )
                ).to(device=self.device, dtype=self.dtype)
        else:
            if isinstance(A0, torch.Tensor):
                self.A = A0.clone().to(device=self.device, dtype=self.dtype)
            else:
                self.A = torch.from_numpy(np.asarray(A0)).to(
                    device=self.device, dtype=self.dtype)

        # Signal field for configuration σ is (σ^T A m), i.e. SA @ m.
        self.SA = self.S @ self.A

        # --- retarded kernel K (stays zero in isotropic mode) ---
        self.K_mat = torch.zeros((T, T), device=self.device, dtype=self.dtype)

        self.reset()

    # =========================================================================
    # Reset / initialisation
    # =========================================================================
    def reset(self) -> None:
        """Initialise (or reset) order parameters, matrices and MC samples.

        Allocates the time series, the time-time matrices (χ, q, R, tt, D, K),
        the Gaussian innovations used to sample z ~ N(0, α R), the sampled
        trajectories x and update gates τ, and, in coherent mode, one pair
        (S_k, G_k) per eigenphase φ_k.
        """
        dev, dt = self.device, self.dtype
        T, M, Ns = self.T, self.M, self.Nsamples
        n_cfg = 2 ** M

        # --- order parameters ---
        if self.m_init is not None:
            if isinstance(self.m_init, torch.Tensor):
                self.m = self.m_init.clone().to(device=self.device, dtype=dt)
            else:
                self.m = torch.from_numpy(np.asarray(self.m_init)).to(
                    device=self.device, dtype=dt)
        else:
            self.m = torch.zeros(M, device=dev, dtype=dt)
            self.m[0] = 1.0

        # --- time series ---
        self.ms = torch.zeros((T, M), device=dev, dtype=dt)
        self.ms[0, :] = self.m
        self.varrhos = torch.zeros(T, device=dev, dtype=dt)
        self.alpha1 = torch.zeros(T, device=dev, dtype=dt)

        # --- time-time matrices ---
        self.varrho_mat = torch.zeros((T, T), device=dev, dtype=dt)
        self.q_mat = torch.zeros((T, T), device=dev, dtype=dt)
        self.q_mat[0, 0] = 1.0
        self.R_mat = torch.zeros((T, T), device=dev, dtype=dt)
        self.R_mat[0, 0] = 1.0
        self.tt_mat = torch.zeros((T, T), device=dev, dtype=dt)
        self.tt_mat[0, 0] = 1.0
        self.tx_mat = torch.zeros((T, T), device=dev, dtype=dt)

        # K_mat: zero for isotropic; populated for coherent.
        self.K_mat = torch.zeros((T, T), device=dev, dtype=dt)

        # --- Monte Carlo state ---
        # eps: i.i.d. standard normal innovations; z_t = Σ_s L_{t,s} eps_s with
        # L the Cholesky factor of R, so z ~ N(0, R) (scaled by sqrt(α) later).
        self.eps = torch.randn(n_cfg, Ns, T, device=dev, dtype=torch.float32)
        self.z_cache = torch.zeros((T, n_cfg, Ns), device=dev, dtype=torch.float32)

        self.L_chol = torch.zeros((T, T), device=dev, dtype=dt)

        self._extend_cholesky(0)
        self._compute_z(0)

        # Spin samples x_t ∈ {±1}, update gates τ_t, and tanh(β h_t) for
        # every sample.
        #
        # Initial spins are drawn consistently with the initial overlaps:
        # ⟨x_0⟩_σ = σ·m_0, so that 2^{-M} Σ_σ σ ⟨x_0⟩_σ = m_0 (exact whenever
        # ||m_0||_1 <= 1; otherwise the mean is clipped to [-1, 1]). For the
        # default m_0 = (1, 0, ..., 0) this gives x_0 = σ_1 deterministically,
        # matching the microscopic simulation, which starts at s = ξ^1.
        self.x_samples = torch.zeros((n_cfg, Ns, T), device=dev, dtype=torch.int8)
        mu0 = (self.S @ self.m).clamp(-1.0, 1.0)                 # ⟨x_0⟩_σ, [2^M]
        p_plus = (0.5 * (1.0 + mu0)).float().unsqueeze(1).expand(n_cfg, Ns)
        self.x_samples[:, :, 0] = (2.0 * torch.bernoulli(p_plus) - 1.0).to(torch.int8)
        self.tau_samples   = torch.zeros((n_cfg, Ns, T), device=dev, dtype=torch.int8)
        self.tanh_h_samples = torch.zeros((n_cfg, Ns, T), device=dev, dtype=torch.float32)

        # --- coherent mode: one (S_k, G_k) pair per eigenphase φ_k ---
        # Real dtype if e^{iφ} is real (φ = 0 or π), complex128 otherwise.
        if self.mode == "coherent":
            self.is_real_phi = [abs(np.sin(p)) < 1e-12 for p in self.phis]
            self.S_mats = []
            self.G_mats = []
            for phi_k, is_real in zip(self.phis, self.is_real_phi):
                cdtype = dt if is_real else torch.complex128
                S_k = torch.zeros((T, T), device=dev, dtype=cdtype)
                G_k = torch.zeros((T, T), device=dev, dtype=cdtype)
                if is_real:
                    ephi0 = float(np.cos(phi_k))
                    S_k[0, 0] = self.q_mat[0, 0]
                    G_k[0, 0] = ephi0
                else:
                    S_k[0, 0] = complex(self.q_mat[0, 0].item(), 0.0)
                    G_k[0, 0] = torch.exp(torch.tensor(1j * phi_k, dtype=torch.complex128)).to(cdtype)
                self.S_mats.append(S_k)
                self.G_mats.append(G_k)
            if self.include_diag:
                self.K_mat[0, 0] = float(np.mean([np.cos(p) for p in self.phis]))

        # C_accum: running conditional mean of x_t given the field history,
        # C_t = (1 - Δ) C_{t-1} + Δ tanh(β h_t). D_cache stores the residual
        # x_{t+1} - C_t used by the control-variate estimators.
        self.C_accum = torch.zeros((n_cfg, Ns), device=dev, dtype=torch.float32)
        self._force = None   # Set by overlap_vs_load.apply_warm_start to replay an inherited window
        self.D_cache = torch.zeros((n_cfg, Ns, T), device=dev, dtype=torch.float32)

        # --- precomputed quantities for the vectorised D/q and χ updates ---
        # pw[k] = (1-Δ)^k ;  P[i, j] = (1-Δ)^(i-j) for i >= j, else 0.
        # float64 for the D recurrence (8 MB at T=1000, negligible cost).
        lam = 1.0 - self.Delta
        k64 = torch.arange(T, device=dev, dtype=torch.float64)
        self.pw64 = lam ** k64
        self.P64 = torch.tril(lam ** (k64[:, None] - k64[None, :]).clamp(min=0))
        self.pw = self.pw64.to(dt)
        # W_s = τ_{s+1} (x_{s+1} - tanh(β h_s)) and a_s = mean(D_s W_s),
        # both fixed once step s is done.
        self.W_cache = torch.zeros((n_cfg, Ns, T), device=dev, dtype=torch.float32)
        self.a_cache = torch.zeros(T, device=dev, dtype=torch.float32)

    # =========================================================================
    # Incremental Cholesky factorisation of R
    # =========================================================================
    def _extend_cholesky(self, t: int) -> None:
        """Extend the Cholesky factor L of R to include row t.

        Rows with a vanishing pivot (|L_tt| < 1e-12, i.e. z_t fully determined
        by earlier noise) are handled without branching: `L_solve` is L with
        each degenerate row i replaced by the unit row e_i, and the matching
        entries of the right-hand side are zeroed, so a single triangular
        solve gives l[i] = 0 for those rows.

        Parameters
        ----------
        t : int
            Row of L to compute (rows < t must already be available).
        """
        if t == 0:
            T = self.T
            self.L_solve = torch.zeros((T, T), device=self.device, dtype=self.dtype)
            self.chol_ok = torch.zeros(T, device=self.device, dtype=self.dtype)
            l = torch.zeros(0, device=self.device, dtype=self.dtype)
            d = torch.sqrt(self.R_mat[0, 0].clamp(min=0))
        else:
            r = self.R_mat[t, :t] * self.chol_ok[:t]
            l = torch.linalg.solve_triangular(
                self.L_solve[:t, :t], r.unsqueeze(1), upper=False
            ).squeeze(1)
            d = torch.sqrt((self.R_mat[t, t] - l @ l).clamp(min=0))

        ok = (d.abs() >= 1e-12).to(self.dtype)
        self.L_chol[t, :t] = l
        self.L_chol[t, t] = d
        self.chol_ok[t] = ok
        self.L_solve[t, :t] = l * ok
        self.L_solve[t, t] = ok * d + (1 - ok)

    def _compute_z(self, t: int) -> None:
        """Set z_cache[t] = L[t, :t+1] @ eps[..., :t+1], a sample of z_t ~ N(0, R_tt)."""
        self.z_cache[t] = self.L_chol[t, :t+1] @ self.eps[:, :, :t+1].float().permute(0, 2, 1)


    # =========================================================================
    # R / K updates (mode-specific)
    # =========================================================================
    def _update_R_isotropic(self, t: int) -> None:
        """Add row/column t+1 of R from R = q + χ R χ^T (isotropic mode).

        Because χ is strictly lower triangular, the new row only needs R up
        to time t: R_{s,t+1} = q_{s,t+1} + Σ_{a,b} χ_{s,a} R_{a,b} χ_{t+1,b}.
        """
        Rt  = self.R_mat[:t + 1, :t + 1]
        R_  = self.varrho_mat[:t + 1, :t + 1]
        c   = self.varrho_mat[t + 1, :t + 1]
        u   = self.q_mat[:t + 1, t + 1]
        qtt = self.q_mat[t + 1, t + 1]

        x   = Rt @ c
        r   = u + R_ @ x
        rtt = qtt + c @ x

        self.R_mat[:t + 1, t + 1] = r
        self.R_mat[t + 1, :t + 1] = r
        self.R_mat[t + 1, t + 1]  = rtt

    def _update_G_K_coherent(self, t: int) -> None:
        """Add row t+1 of every G_k and set K = (1/n_pairs) Re[Σ_k G_k].

        Row n = t+1 of G = e^{iφ} (I + χ G) is G_{n,:n} = e^{iφ} χ_{n,:n} G_{:n,:n}
        and G_{n,n} = e^{iφ}. The diagonal of K is only set if
        `include_diag` (it is cancelled by J_ii = 0 otherwise).
        """
        n = t + 1
        row_sum = torch.zeros(n, device=self.device, dtype=self.dtype)
        diag_sum = 0.0

        for k, phi_k in enumerate(self.phis):
            if self.is_real_phi[k]:
                # Real eigenvalue cos(φ) = ±1: real arithmetic
                ephi = float(np.cos(phi_k))
                c  = self.varrho_mat[n, :n]
                G0 = self.G_mats[k][:n, :n]
                g_row = ephi * (c @ G0)
                self.G_mats[k][n, :n] = g_row
                self.G_mats[k][n, n]  = ephi
                row_sum  += g_row
                diag_sum += ephi
            else:
                # Complex eigenvalue e^{iφ}: complex128 arithmetic
                cdtype = torch.complex128
                c    = self.varrho_mat[n, :n].to(cdtype)
                ephi = torch.exp(torch.tensor(1j * phi_k, dtype=cdtype))
                G0   = self.G_mats[k][:n, :n]
                g_row = ephi * (c @ G0)
                self.G_mats[k][n, :n] = g_row
                self.G_mats[k][n, n]  = ephi
                row_sum  += g_row.real.to(self.dtype)
                diag_sum += ephi.real.item()

        self.K_mat[n, :n] = row_sum / self.n_pairs
        if self.include_diag:
            self.K_mat[n, n] = diag_sum / self.n_pairs

    def _update_S_R_coherent(self, t: int) -> None:
        """Add row/column t+1 of every S_k and set R = (1/n_pairs) Re[Σ_k S_k].

        Row n = t+1 of S = q + e^{iφ} χ S + e^{-iφ} S χ^T - χ S χ^T is linear
        in the unknown row s = S_{n,:n} with a lower-triangular operator
        (I - e^{-iφ} χ); it is obtained by a triangular solve, and the
        diagonal S_{n,n} follows from the solved row. A small regularisation
        (1e-8) is added in the complex case to keep near-marginal systems
        solvable.
        """
        n = t + 1
        REG = 1e-8
        self.R_mat[:n+1, :n+1].zero_()

        for k, phi_k in enumerate(self.phis):
            if self.is_real_phi[k]:
                # --- real eigenvalue cos(φ) = ±1 ---
                ephi = float(np.cos(phi_k))
                c    = self.varrho_mat[n, :n]
                rho0 = self.varrho_mat[:n, :n]
                eye  = torch.eye(n, device=self.device, dtype=self.dtype)

                S0  = self.S_mats[k][:n, :n]
                cS0 = c @ S0
                rhs = self.q_mat[n, :n] + ephi * cS0 - cS0 @ rho0.T
                LHS = eye - ephi * rho0

                s_new = torch.linalg.solve_triangular(
                    LHS, rhs.unsqueeze(1), upper=False
                ).squeeze(1)

                s_diag = (self.q_mat[n, n]
                        + 2.0 * ephi * (c @ s_new)
                        - (c @ S0 @ c))

                self.S_mats[k][n, :n] = s_new
                self.S_mats[k][:n, n] = s_new
                self.S_mats[k][n, n]  = s_diag

                self.R_mat[:n+1, :n+1].add_(self.S_mats[k][:n+1, :n+1])
            else:
                # --- complex eigenvalue e^{iφ}; S is Hermitian ---
                cdtype = torch.complex128
                c    = self.varrho_mat[n, :n].to(cdtype)
                rho0 = self.varrho_mat[:n, :n].to(cdtype)
                eye  = torch.eye(n, device=self.device, dtype=cdtype)

                ephi  = torch.exp(torch.tensor(1j * phi_k, dtype=cdtype))
                ephic = ephi.conj()
                S0    = self.S_mats[k][:n, :n]
                cS0   = c @ S0

                rhs = self.q_mat[n, :n].to(cdtype) + ephi * cS0 - cS0 @ rho0.T
                LHS = eye - ephic * rho0

                diag_min = torch.diag(LHS).abs().min().item()
                if diag_min < 1e-3:
                    print(f"  [S/R solve] t={t} phi_idx={k}  min|diag(LHS)|={diag_min:.2e}"
                        f"  (near-marginal; regularization active)")

                LHS_reg = LHS + REG * eye
                s_new = torch.linalg.solve_triangular(
                    LHS_reg, rhs.unsqueeze(1), upper=False
                ).squeeze(1)

                s_diag = (self.q_mat[n, n].item()
                        + 2.0 * torch.real(ephi * (c @ s_new.conj()))
                        - torch.real(c @ S0 @ c.conj()))

                self.S_mats[k][n, :n] = s_new
                self.S_mats[k][:n, n] = s_new.conj()
                self.S_mats[k][n, n]  = s_diag.real.to(cdtype)

                self.R_mat[:n+1, :n+1].add_(self.S_mats[k][:n+1, :n+1].real.to(self.dtype))

        self.R_mat[:n+1, :n+1].div_(self.n_pairs)

    # =========================================================================
    # Single time step
    # =========================================================================
    def step(self, t: int) -> None:
        """Advance the Monte Carlo mean-field dynamics by one time step.

        Uses the state at time t to sample the fields h_t, update the
        overlaps m_{t+1}, draw the spins x_{t+1}, and add row/column t+1 of
        χ, tt, D, q, R (and K in coherent mode). Finally extends the Cholesky
        factor of R and samples z_{t+1}.

        Parameters
        ----------
        t : int
            Current time index (0 <= t < T - 1).
        """
        beta = self.beta
        Delta = self.Delta
        alpha = self.alpha
        n_cfg = 2 ** self.M

        g = self.SA @ self.m                              # [2^M]

        # --- effective field and moments of tanh(β h_t) via MC ---
        if alpha == 0:
            # No quenched noise: deterministic field for each σ
            tanh_h = torch.tanh(beta * g)                 # [2^M]
            m1 = tanh_h
            m2 = tanh_h ** 2
            var = 0.0

            tanh_h_store = tanh_h.unsqueeze(1).expand(n_cfg, self.Nsamples)
        else:
            var = alpha * self.R_mat[t, t]
            sqrt_alpha = (torch.tensor(alpha, device=self.device, dtype=self.dtype)).sqrt()
            z_t = self.z_cache[t]   # [n_cfg, Nsamples]


            # Retarded coupling α Σ_{s<=t} K_{t,s} x_s
            if t > 0 and self.K_mat[t, :t+1].abs().sum() > 0:
                coupling = alpha * (
                    self.K_mat[None, t, :t+1] * self.x_samples[:, :, :t+1]
                ).sum(dim=2)                              # [2^M, Nsamples]
            else:
                coupling = 0.0


            h = g.unsqueeze(1) + sqrt_alpha * z_t + coupling   # [2^M, Nsamples]

            tanh_h = torch.tanh(beta * h)                 # [2^M, Nsamples]
            tanh_h_store = tanh_h  # Stored for the χ estimator


            if self.Nextra is not None and self.Nextra > 0:
                # Lower-variance moments: many fresh noise draws for the
                # Markovian part of the field, plus a trajectory-based
                # correction for the retarded term.
                R = self.Nextra                      # z draws per trajectory sample
                sd = (alpha * self.R_mat[t, t]).clamp(min=0).sqrt()
                s1 = torch.zeros(n_cfg, device=self.device, dtype=self.dtype)
                s2 = torch.zeros(n_cfg, device=self.device, dtype=self.dtype)
                CH = 64                              # Chunk over R to bound memory
                for i in range(0, R, CH):
                    r = min(CH, R - i)
                    z = torch.randn(n_cfg, self.Nsamples, r,
                                    device=self.device, dtype=self.dtype)
                    # Field WITHOUT the retarded term: only the marginal of
                    # z_t matters, so fresh draws are exact here.
                    th = torch.tanh(beta * (g[:, None, None] + sd * z))
                    s1 += th.sum(dim=(1, 2))
                    s2 += (th ** 2).sum(dim=(1, 2))
                m1 = s1 / (self.Nsamples * R)
                m2 = s2 / (self.Nsamples * R)
                # Effect of the retarded term, from the trajectories with their
                # own z_t, so the correlation between z_t and the retarded term
                # is kept.
                if torch.is_tensor(coupling):
                    th0 = torch.tanh(beta * (g.unsqueeze(1) + sqrt_alpha * z_t))
                    m1 = m1 + (tanh_h - th0).mean(dim=1)
                    m2 = m2 + (tanh_h ** 2 - th0 ** 2).mean(dim=1)
            else:
                m1 = tanh_h.mean(dim=1)                   # [2^M]
                m2 = (tanh_h ** 2).mean(dim=1)            # [2^M]


        # --- warm-start replay: force the inherited window ---
        # During t < Tinit - 1, (tanh_h, τ, x) are taken from a previous run
        # (see overlap_vs_load.apply_warm_start) instead of being sampled.
        _f = self._force
        _replay = (_f is not None) and (t < _f['Tinit'] - 1)
        if _replay:
            tanh_h_store = _f['tanh_h_samples'][:, :, t]
            _th = tanh_h_store.float()
            m1 = _th.mean(dim=1).to(self.dtype)
            m2 = (_th ** 2).mean(dim=1).to(self.dtype)

        # <tanh²> averaged over configurations σ
        t2 = m2.mean()

        # --- overlap update: m_{t+1} = (1-Δ) m_t + Δ 2^{-M} Σ_σ σ <tanh(β h_t^σ)> ---
        dm = -self.m + (1.0 / n_cfg) * (self.S.T @ m1)
        self.m = self.m + Delta * dm

        # --- record ---
        self.ms[t + 1, :] = self.m
        self.varrhos[t + 1] = beta * (1 - t2)  # κ_t = β (1 - <tanh²>)
        self.alpha1[t + 1] = var

        # --- sample update gates τ_{t+1} and spins x_{t+1} ---
        tau = torch.bernoulli(
            torch.full((n_cfg, self.Nsamples), Delta,
                       device=self.device, dtype=self.dtype)
        )
        if _replay:
            tau = _f['tau_samples'][:, :, t + 1].to(tau.dtype)

        self.tanh_h_samples[:, :, t] = tanh_h_store   # [n_cfg, Ns]
        self.tau_samples[:, :, t+1]  = tau       # [n_cfg, Ns]; τ_{t+1} gates the update at t+1

        # Glauber update: P(x_{t+1} = +1) = (1 + tanh(β h_t)) / 2 if τ = 1,
        # otherwise x_{t+1} = x_t.
        if alpha == 0:
            prob_up = 0.5 * (1.0 + tanh_h.unsqueeze(1))          # [2^M, Ns]
        else:
            prob_up = 0.5 * (1.0 + tanh_h)                       # [2^M, Ns]

        new_spin = 2.0 * torch.bernoulli(prob_up) - 1.0          # [2^M, Ns]
        self.x_samples[:, :, t + 1] = (
            (1.0 - tau) * self.x_samples[:, :, t]
            + tau * new_spin
        )
        if _replay:
            self.x_samples[:, :, t + 1] = _f['x_samples'][:, :, t + 1]
        # --- conditional mean C_t and residual D_t = x_{t+1} - C_t ---
        # C_accum is accumulated from t = 0 as in a normal run (also after a
        # warm-start replay).
        if t == 0:
            self.C_accum[:] = Delta * self.tanh_h_samples[:, :, 0]
        else:
            self.C_accum[:] = (1 - Delta) * self.C_accum + Delta * self.tanh_h_samples[:, :, t]
        self.D_cache[:, :, t] = self.x_samples[:, :, t+1].float() - self.C_accum.float()

        # --- response χ (control-variate estimator) ---
        # χ[t+1, s] = β mean[((1-Δ)^(t-s) D_s + C_t) W_s]
        #           = β ((1-Δ)^(t-s) a_s + mean[C_t W_s]),
        # with W_s = τ_{s+1} (x_{s+1} - tanh(β h_s)) and a_s = mean(D_s W_s),
        # both fixed after step s, so the loop over s becomes one reduction.
        W_t = self.tau_samples[:, :, t+1].float() * (
            self.x_samples[:, :, t+1].float() - self.tanh_h_samples[:, :, t].float()
        )
        self.W_cache[:, :, t] = W_t
        self.a_cache[t] = (self.D_cache[:, :, t] * W_t).mean()

        s_min = max(0, t - self.max_range_varrho)
        if t > s_min:
            # Elementwise product + mean on purpose: an einsum/matmul here would
            # run in TF32 under the global allow_tf32 setting.
            cross = (self.C_accum.float().unsqueeze(-1)
                     * self.W_cache[:, :, s_min:t]).mean(dim=(0, 1))      # [t - s_min]
            decay = self.pw[t - torch.arange(s_min, t, device=self.device)]
            self.varrho_mat[t+1, s_min:t] = beta * (decay * self.a_cache[s_min:t] + cross)

        # Lag-one response, exact: χ_{t+1,t} = Δ κ_t.
        self.varrho_mat[t+1, t] = Delta * beta * (1 - t2)


        # --- two-time tanh correlations: tt[t+1, s+1] = <tanh(β h_t) tanh(β h_s)> ---

        gt = self.SA @ self.ms[t, :]

        if t > 0:
            gs = (self.SA @ self.ms[:t, :].T).T          # [t, 2^M]

            if alpha == 0:
                tt_all = torch.tanh(beta * gt).unsqueeze(0) * torch.tanh(beta * gs)
                tt_mean = tt_all.mean(dim=1)
                self.tt_mat[t+1, 1:t+1] = tt_mean
                self.tt_mat[1:t+1, t+1] = tt_mean
            else:
                # Fields recomputed from the cached noise z and the sampled
                # trajectories, so correlations between times are preserved.
                sqrt_alpha = torch.tensor(alpha, device=self.device, dtype=self.dtype).sqrt()
                z_t = self.z_cache[t].float()
                h_t = gt.unsqueeze(1) + sqrt_alpha * z_t

                if self.K_mat[t, :t+1].abs().sum() > 0:
                    coupling_t = alpha * (
                        self.K_mat[None, t, :t+1] * self.x_samples[:, :, :t+1].float()
                    ).sum(dim=2)
                    h_t = h_t + coupling_t

                tanh_ht = torch.tanh(beta * h_t)          # (n_cfg, Ns); computed once

                # Loop over earlier times s in chunks to bound memory.
                CHUNK = 256
                for s0 in range(0, t, CHUNK):
                    s1 = min(s0 + CHUNK, t)
                    h_s_chunk = gs[s0:s1].unsqueeze(2) + sqrt_alpha * self.z_cache[s0:s1].float()

                    if self.K_mat[t, :t+1].abs().sum() > 0:
                        coupling_chunk = alpha * torch.einsum(
                            'su, cnu -> scn',
                            self.K_mat[s0:s1, :t+1],
                            self.x_samples[:, :, :t+1].float()
                        )
                        h_s_chunk = h_s_chunk + coupling_chunk

                    tt_chunk = (tanh_ht.unsqueeze(0) * torch.tanh(beta * h_s_chunk)).mean(dim=2).mean(dim=1)
                    self.tt_mat[t+1, s0+1:s1+1] = tt_chunk
                    self.tt_mat[s0+1:s1+1, t+1] = tt_chunk

        self.tt_mat[t + 1, t + 1] = t2

        # --- D (tx_mat) and q ---
        # Column 0 is measured directly against the initial spins x_0.
        self.tt_mat[t + 1, 0] = (tanh_h_store * self.x_samples[:, :, 0]).mean()
        self.tt_mat[0, t + 1] = self.tt_mat[t + 1, 0]

        self.tx_mat[t + 1, 0] = self.tt_mat[t + 1, 0]

        # q column 0: q_{t+1, 0} = (1-Δ) q_{t, 0} + Δ D_{t+1, 0}
        self.q_mat[t + 1, 0] = (
            (1 - Delta) * self.q_mat[t, 0]
            + Delta * self.tx_mat[t + 1, 0]
        )
        self.q_mat[0, t + 1] = self.q_mat[t + 1, 0]

        # Row t+1 of D is a linear recurrence in s:
        #   y_k = (1-Δ) y_{k-1} + Δ a_k,   k = 1..t+1,   a_k = tt[t+1, k]
        # with closed form y_k = (1-Δ)^k y_0 + Δ Σ_{j<=k} (1-Δ)^(k-j) a_j (float64).
        a_row = self.tt_mat[t + 1, 1:t + 2].double()
        y0 = self.tx_mat[t + 1, 0].double()
        tx_row = self.pw64[1:t + 2] * y0 + Delta * (self.P64[:t + 1, :t + 1] @ a_row)
        self.tx_mat[t + 1, 1:t + 2] = tx_row.to(self.dtype)

        # --- exact correction to D_{t,s} for K != 0 (control variate) ---
        # D_{t,s} = <tanh_t xhat_s> + <[tanh(β h_t) - tanh(β h0_t)] (x_s - xhat_s)>,
        # where xhat_s is the conditional mean of x_s and h0_t the field without
        # the retarded coupling. The correction vanishes identically for K = 0.
        if alpha != 0 and t > 0 and (not _replay) and torch.is_tensor(coupling):
            th0 = torch.tanh(beta * (g.unsqueeze(1) + sqrt_alpha * self.z_cache[t]))
            dth = (tanh_h_store - th0).float()                                   # [n_cfg, Ns]
            x0  = self.x_samples[:, :, 0].float().unsqueeze(-1)                  # [n_cfg, Ns, 1]
            e   = self.D_cache[:, :, :t] - self.pw[1:t + 1] * x0                 # x_s - xhat_s, s = 1..t
            corr = (dth.unsqueeze(-1) * e).mean(dim=(0, 1))                      # [t]
            # Apply only when the Cholesky innovation variance leaves room for it.
            safe = (self.L_chol[t, t] ** 2 > 1e-2).to(self.dtype)
            self.tx_mat[t + 1, 1:t + 1] += safe * corr.to(self.dtype)

        # Column t+1 of D depends only on column t (incl. D[t+1, t] set above).
        self.tx_mat[1:t + 2, t + 1] = (
            (1 - Delta) * self.tx_mat[1:t + 2, t]
            + Delta * self.tt_mat[1:t + 2, t + 1]
        )

        # q_{t+1,s} = (1-Δ) q_{t,s} + Δ D_{t,s}; the s = t+1 entry is set to 1 below.
        q_row = (1 - Delta) * self.q_mat[t, 1:t + 1] + Delta * self.tx_mat[t + 1, 1:t + 1]
        self.q_mat[t + 1, 1:t + 1] = q_row
        self.q_mat[1:t + 1, t + 1] = q_row

        self.q_mat[t + 1, t + 1] = 1.0

        # --- R (and K in coherent mode) ---
        if self.mode == "isotropic":
            self._update_R_isotropic(t)
        else:  # coherent
            self._update_G_K_coherent(t)
            self._update_S_R_coherent(t)

        # --- extend Cholesky factor and sample z for the next step ---
        if t + 1 < self.T:
            self._extend_cholesky(t + 1)
            self._compute_z(t + 1)

    # =========================================================================
    # Full run
    # =========================================================================
    @torch.no_grad()
    def run(self) -> None:
        """Run the dynamics for T - 1 steps from the current state."""
        for t in range(self.T - 1):
            self.step(t)

    # =========================================================================
    # Plotting
    # =========================================================================
    def plot(self) -> None:
        """Plot diagnostic figures of the stored trajectories and matrices.

        Shows α R_tt, κ_t, the decay of χ with the lag compared with
        (1-Δ)^lag, the overlaps m_t, a phase portrait, and heat maps of χ, q,
        tt, D, R (plus K and S_k in coherent mode). Does not call plt.show().
        """
        time = (torch.arange(self.T, dtype=self.dtype) * self.Delta).cpu().numpy()
        ms_np   = self.ms.cpu().numpy()
        rhos_np = self.varrhos.cpu().numpy()

        plt.figure(); plt.plot(time, self.alpha1.cpu().numpy())
        plt.xlabel("Time"); plt.ylabel(r"$\alpha_{\mathrm{eff}}$")
        plt.title("Effective Alpha Dynamics")

        plt.figure()
        plt.plot(time, rhos_np, label=r"$\varrho$")
        plt.xlabel("Time"); plt.legend()

        # --- decay of χ(t, s) with the lag, normalised by χ(s+1, s) ---
        varrho_np = self.varrho_mat.cpu().numpy()
        T_mem = varrho_np.shape[0]
        T_med = T_mem // 2
        decay = (1 - self.Delta) ** np.arange(T_med)
        varrho_avg = np.zeros(T_mem)
        L_avg = min(100, T_med - 1)

        plt.figure()
        for ts in range(T_med - L_avg, T_med + L_avg):
            if varrho_np[ts + 1, ts] != 0:
                varrho_avg[0:T_mem - (ts + 1)] += (
                    varrho_np[ts + 1:, ts] / varrho_np[ts + 1, ts] / (2 * L_avg)
                )

        for ts in range(T_med - L_avg, T_med + L_avg):
            if varrho_np[ts + 1, ts] > np.max(varrho_np[T_med - L_avg:T_med + L_avg, :]) * 0.7:
                plt.plot(varrho_np[ts + 1:, ts] / varrho_np[ts + 1, ts], ':')

        plt.plot(varrho_avg, 'r-', label='avg')
        plt.plot(decay, 'k--', label=r'$(1-\Delta)^\tau$')
        plt.xlabel(r'lag $t-s$')
        plt.ylabel(r'$\varrho(t-s)$')
        plt.title(r'Response function $\varrho(t-s)$ from memory window')
        plt.legend()

        # --- overlaps and phase portrait (second half of the trajectory) ---
        plt.figure(); plt.plot(time, ms_np)
        plt.ylabel(r"$\bm m$", rotation=0); plt.xlabel(r"$t$")

        if self.M >= 3:
            from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
            fig = plt.figure()
            ax = fig.add_subplot(111, projection="3d")
            ax.plot(ms_np[self.T // 2:, 0], ms_np[self.T // 2:, 1],
                    ms_np[self.T // 2:, 2], "k.", markersize=1)
            ax.set_xlabel(r"$m_1$"); ax.set_ylabel(r"$m_2$"); ax.set_zlabel(r"$m_3$")
            m_min = np.min(ms_np[self.T // 2:, :]); m_max = np.max(ms_np[self.T // 2:, :])
            ax.set_xlim([m_min, m_max]); ax.set_ylim([m_min, m_max]); ax.set_zlim([m_min, m_max])
            ax.set_facecolor("none")
        elif self.M == 2:
            plt.figure()
            plt.plot(ms_np[self.T // 2:, 0], ms_np[self.T // 2:, 1], "k.", markersize=1)
            plt.xlabel(r"$m_1$"); plt.ylabel(r"$m_2$")
            m_min = np.min(ms_np[self.T // 2:, :]); m_max = np.max(ms_np[self.T // 2:, :])
            plt.xlim([m_min, m_max]); plt.ylim([m_min, m_max])
            plt.gca().set_aspect("equal", adjustable="box")

        # --- heat maps (K and S_k added in coherent mode) ---
        base_mats = [
            (self.varrho_mat, r"$\varrho(t, \tau)$"),
            (self.q_mat,      r"$q(t, \tau)$"),
            (self.tt_mat,     r"$t(t)\,t(\tau)$"),
            (self.tx_mat,     r"$t(t)\,x(\tau)$"),
            (self.R_mat,      r"$R(t, \tau)$"),
        ]
        if self.mode == "coherent":
            base_mats.append((self.K_mat, r"$K(t, \tau)$"))
            for k, phi_k in enumerate(self.phis):
                label = rf"$\phi_{k}={phi_k/np.pi:.3f}\pi$"
                if self.is_real_phi[k]:
                    base_mats.append(
                        (self.S_mats[k].cpu(), rf"$S_{k}(t,\tau)$  {label}")
                    )
                else:
                    base_mats += [
                        (torch.tensor(self.S_mats[k].real.cpu().numpy()),
                         rf"$\operatorname{{Re}}[S_{k}](t,\tau)$  {label}"),
                        (torch.tensor(self.S_mats[k].imag.cpu().numpy()),
                         rf"$\operatorname{{Im}}[S_{k}](t,\tau)$  {label}"),
                    ]


        for mat, title in base_mats:
            plt.figure()
            plt.imshow(mat.cpu().numpy(), aspect="auto", origin="upper")
            plt.xlabel(r"$\tau$"); plt.ylabel(r"$t$"); plt.title(title); plt.colorbar()

        plt.figure()
        plt.hist(self.q_mat.cpu().numpy().flatten(), bins=50)
        plt.xlabel(r"$q$"); plt.title(r"Histogram of $q(t, \tau)$ values")


# =============================================================================
# Example: single coherent-mode run
# =============================================================================
if __name__ == "__main__":
    # Earlier parameter choices; only the last assignments are effective.
    alpha = 0.035
    phi = 0.25 * np.pi
    beta  = 1 / 0.04
    Delta = 0.1

    phi = 0.3 * np.pi
    beta= 50
    alpha = 0.2

    phi = 0.00 * np.pi
    beta = 50
    alpha = 0.134


    phi = 0.0 * np.pi
    beta = 50
    alpha = 0.10
    alpha = 0.075
    alpha=0.056
    beta = 2
    M=2
    A0    = rotation_matrix_2D(phi)


    T = 1000
    Nsamples = 5_000

    mode = "coherent"  # "isotropic" or "coherent"

    print()
    print("=" * 60)
    # Format φ as a single value or as a comma-separated list.
    if isinstance(phi, (list, tuple, np.ndarray)):
        phi_str = ", ".join(f"{p/np.pi:.3f}π" for p in phi)
    else:
        phi_str = f"{phi/np.pi:.3f}π"
    print(f"Running {mode} eigenvalue mode  (φ = [{phi_str}])")
    print("=" * 60)
    m_init = np.array([0.3, -0.4,0.1,-0.1])  # Small nonzero initial overlaps (overridden below)
    m_init = None

    seed_mf = 2000  # Same seed_mf as memory_capacity.py, for direct comparison
    torch.manual_seed(seed_mf)
    np.random.seed(seed_mf)

    mf = MeanFieldHopfieldMC(
        L=M, Delta=Delta, A0=A0, alpha=alpha,
        T=T, beta=beta, Nsamples=Nsamples,
        mode=mode, phi=phi, include_diag=False, m_init = m_init,
        Nextra=200
    )
    print("Initial coupling matrix A:")
    print(mf.A)
    import time

    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t0 = time.perf_counter()
    mf.run()
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t1 = time.perf_counter()
    print(f"mf.run() took {t1 - t0:.2f} s")
    print(f"Effective alpha ({mode}, φ=[{phi_str}]): {mf.alpha1[-1].item():.4f}")

    mf.plot()
    plt.show()
