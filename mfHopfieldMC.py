import itertools
from math import tau

import numpy as np
import torch
from matplotlib import pyplot as plt

from rotation_matrices import rotation_matrix_2D, soL_from_eigen_angles

# -----------------------------------------------------------------------------
# Torch + plotting configuration
# -----------------------------------------------------------------------------
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

plt.rc("text", usetex=True)
plt.rc("font", size=22, family="serif", serif=["latin modern roman"])
plt.rc("legend", fontsize=20)
plt.rc("text.latex", preamble=r"\usepackage{amsmath,bm}")


class MeanFieldHopfieldMC:
    """
    Monte Carlo version of the mean-field Hopfield dynamics.

    Two eigenvalue modes are supported, selected via the ``mode`` argument:

    ``mode='uniform'`` (default)
        All eigenvalues equal to 1.  The retarded kernel K vanishes and R is
        updated with the existing recursive formula.  This is the original
        behaviour.

    ``mode='conjugate'``
        All eigenvalues come in conjugate pairs e^{±iφ}.  The retarded kernel
        K = Re[G] is non-zero and is updated via

            G = e^{iφ}(I + ρ G),

        solved causally row-by-row.  The response matrix R = Re[S] is updated
        via the Lyapunov recursion

            S = q + e^{iφ} ρ S + e^{-iφ} S ρᵀ − ρ S ρᵀ,

        also solved causally by a lower-triangular linear system at each step.

    In both modes the coupling term α Σ_{τ<=t} K_{t,τ} x_τ is included;
    K_{t,s} = 0 for s > t is enforced by construction (only the sub-diagonal 
    part is ever used).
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
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        mode: str = "uniform",  # 'uniform' or 'conjugate'
        phi: float = 0.0,       # rotation angle, used only for mode='conjugate'
        max_range_varrho: int | None = None,  # max range for varrho estimation (None for no limit)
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
        self.dtype = dtype
        self.mode = mode
        self.phi = phi
        if Delta == 1:
            max_range_varrho = 0  # no memory, only current time contributes
        elif max_range_varrho is None:    #Estimate from Delta. time for varrho to decay to ~0.1% of initial value
            self.max_range_varrho = min(int(np.ceil(np.log(0.001)/np.log(1 - Delta))), T - 1)
        else:
            self.max_range_varrho = max_range_varrho

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        # ----- configuration space & coupling matrix -------------------------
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

        self.SA = self.S @ self.A

        # ----- retarded coupling (K_mat is zero for uniform mode) -----------
        self.K_mat = torch.zeros((T, T), device=self.device, dtype=self.dtype)

        self.reset()

    # --------------------------------------------------------------------- #
    #  Reset / initialisation                                                #
    # --------------------------------------------------------------------- #
    def reset(self) -> None:
        dev, dt = self.device, self.dtype
        T, M, Ns = self.T, self.M, self.Nsamples
        n_cfg = 2 ** M

        # order parameters
        self.m = torch.zeros(M, device=dev, dtype=dt)
        self.m[0] = 1.0

        # time series
        self.ms = torch.zeros((T, M), device=dev, dtype=dt)
        self.ms[0, :] = self.m
        self.varrhos = torch.zeros(T, device=dev, dtype=dt)
        self.alpha1 = torch.zeros(T, device=dev, dtype=dt)

        # time-time matrices
        self.varrho_mat = torch.zeros((T, T), device=dev, dtype=dt)
        self.q_mat = torch.zeros((T, T), device=dev, dtype=dt)
        self.q_mat[0, 0] = 1.0
        self.R_mat = torch.zeros((T, T), device=dev, dtype=dt)
        self.R_mat[0, 0] = 1.0
        self.tt_mat = torch.zeros((T, T), device=dev, dtype=dt)
        self.tt_mat[0, 0] = 1.0
        self.xt_mat = torch.zeros((T, T), device=dev, dtype=dt)
        self.tx_mat = torch.zeros((T, T), device=dev, dtype=dt)

        # K_mat: zero for uniform; populated for conjugate
        self.K_mat = torch.zeros((T, T), device=dev, dtype=dt)

        # ----- Monte Carlo specific ----------------------------------------
        self.eps = torch.randn(n_cfg, Ns, T, device=dev, dtype=dt)
        self.z_cache = torch.zeros((T, n_cfg, Ns), device=dev, dtype=dt)

        self.L_chol = torch.zeros((T, T), device=dev, dtype=dt)

        self._extend_cholesky(0)
        self._compute_z(0)

        self.x_samples = torch.zeros((n_cfg, Ns, T), device=dev, dtype=dt)
        self.x_samples[:, :, 0] = 2.0 * torch.bernoulli(
            0.5 * torch.ones(n_cfg, Ns, device=dev, dtype=dt)
        ) - 1.0
        self.tau_samples   = torch.zeros((n_cfg, Ns, T), device=dev, dtype=dt)
        self.tanh_h_samples = torch.zeros((n_cfg, Ns, T), device=dev, dtype=dt)

        # ----- conjugate-mode complex matrices --------------------------------
        if self.mode == "conjugate":
            cdtype = torch.complex64
            self.S_mat = torch.zeros((T, T), device=dev, dtype=cdtype)
            self.G_mat = torch.zeros((T, T), device=dev, dtype=cdtype)
            # Initialise t=0: S_{00} = q_{00} = 1,  G_{00} = e^{iφ}
            self.S_mat[0, 0] = complex(self.q_mat[0, 0].item(), 0.0)
            self.G_mat[0, 0] = torch.exp(torch.tensor(1j * self.phi, dtype=torch.complex128)).to(cdtype)
            # K[0,0] = cos(φ); the diagonal is never used in coupling but we
            # store it for completeness
            self.K_mat[0, 0] = float(np.cos(self.phi))

    # --------------------------------------------------------------------- #
    #  Incremental Cholesky                                                  #
    # --------------------------------------------------------------------- #
    def _extend_cholesky(self, t: int) -> None:
        """Extend the Cholesky factor L to include row *t*."""
        if t == 0:
            self.L_chol[0, 0] = torch.sqrt(self.R_mat[0, 0].clamp(min=0))
            return

        r = self.R_mat[t, :t]
        L_sub = self.L_chol[:t, :t]
        diag = torch.diag(L_sub)

        if (diag.abs() < 1e-12).any():
            l = torch.zeros(t, device=self.device, dtype=self.dtype)
            for i in range(t):
                if L_sub[i, i].abs() < 1e-12:
                    l[i] = 0.0
                else:
                    l[i] = (r[i] - L_sub[i, :i] @ l[:i]) / L_sub[i, i]
        else:
            l = torch.linalg.solve_triangular(
                L_sub, r.unsqueeze(1), upper=False
            ).squeeze(1)

        self.L_chol[t, :t] = l
        self.L_chol[t, t] = torch.sqrt((self.R_mat[t, t] - l @ l).clamp(min=0))

    def _compute_z(self, t: int) -> None:
        """Set z_cache[t, :] = L[t, :t+1] @ eps[:, :t+1]^T ."""
        self.z_cache[t] = self.L_chol[t, :t+1] @ self.eps[:, :, :t+1].permute(0, 2, 1)


    # --------------------------------------------------------------------- #
    #  R / K updates (mode-specific)                                         #
    # --------------------------------------------------------------------- #
    def _update_R_uniform(self, t: int) -> None:
        """Update R_mat for uniform eigenvalue mode (original formula)."""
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

    def _update_G_K_conjugate(self, t: int) -> None:
        """Update G_mat and K_mat for conjugate eigenvalue mode.

        G is strictly lower-triangular (G_{ij} = 0 for i < j), which follows
        from the causal structure of ρ.  The new row is

            G_{t+1, :t+1} = e^{iφ} · ρ_{t+1, :t+1} @ G_{:t+1, :t+1}

        and the diagonal is G_{t+1, t+1} = e^{iφ}.

        K = Re[G].  Only the strictly sub-diagonal part (s < t) is used in
        the coupling;
        """
        cdtype = torch.complex64
        ephi = torch.exp(torch.tensor(1j * self.phi, dtype=torch.complex128)).to(cdtype)

        c  = self.varrho_mat[t + 1, :t + 1].to(cdtype)   # (t+1,) row of ρ
        G0 = self.G_mat[:t + 1, :t + 1]                   # (t+1)×(t+1) block

        # New row of G (lower-triangular update)
        g_row = ephi * (c @ G0)                            # (t+1,)

        self.G_mat[t + 1, :t + 1] = g_row
        self.G_mat[t + 1, t + 1]  = ephi                  # diagonal = e^{iφ}

        # K = Re[G]; diagonal stored but excluded from coupling by construction
        self.K_mat[t + 1, :t + 1] = g_row.real
        self.K_mat[t + 1, t + 1]  = ephi.real.item()

    def _update_S_R_conjugate(self, t: int) -> None:
        """Update S_mat and R_mat = Re[S] via the Lyapunov recursion
            S = q + e^{iφ} ρ S + e^{-iφ} S ρᵀ − ρ S ρᵀ
        Moving the implicit term e^{-iφ} S ρᵀ to the LHS gives a triangular system:
            (I − e^{-iφ} ρ₀) s = q + e^{iφ}(c @ S₀) − (c @ S₀) @ ρ₀ᵀ
        where c = ρ_{t+1,:n} and ρ₀ = ρ_{:n,:n} strictly lower-triangular.
        """
        cdtype = torch.complex64
        ephi  = torch.exp(torch.tensor(1j * self.phi, dtype=torch.complex128)).to(cdtype)
        ephic = ephi.conj()

        n    = t + 1
        c    = self.varrho_mat[n, :n].to(cdtype)       # ρ_{t+1,:n}   (n,)
        rho0 = self.varrho_mat[:n, :n].to(cdtype)      # strictly lower-tri (n×n)
        S0   = self.S_mat[:n, :n]                       # fully known (n×n)

        cS0 = c @ S0                                    # (n,)  reused below

        # RHS: terms 1 + 2 + 4
        rhs = self.q_mat[n, :n].to(cdtype) + ephi * cS0 - cS0 @ rho0.T

        # LHS: (I − e^{-iφ} ρ₀), lower-triangular with unit diagonal
        LHS = torch.eye(n, device=self.device, dtype=cdtype) - ephic * rho0

        s_new = torch.linalg.solve_triangular(
            LHS, rhs.unsqueeze(1), upper=False
        ).squeeze(1)

        # Diagonal
        s_diag = (self.q_mat[n, n].item()
                + 2.0 * torch.real(ephi * (c @ s_new.conj()))
                - torch.real(c @ S0 @ c.conj()))

        self.S_mat[n, :n]  = s_new
        self.S_mat[:n, n]  = s_new.conj()
        self.S_mat[n, n]   = s_diag.real.to(cdtype)
        self.R_mat[:n+1, :n+1] = self.S_mat[:n+1, :n+1].real

    # --------------------------------------------------------------------- #
    #  Single time step                                                      #
    # --------------------------------------------------------------------- #
    def step(self, t: int) -> None:
        beta = self.beta
        Delta = self.Delta
        alpha = self.alpha
        n_cfg = 2 ** self.M

        g = self.SA @ self.m                              # [2^M]

        # ---- effective field & moments via MC -------------------------------
        if alpha == 0:
            tanh_h = torch.tanh(beta * g)                 # [2^M]
            m1 = tanh_h
            m2 = tanh_h ** 2
            var = 0.0
            
            tanh_h_store = tanh_h.unsqueeze(1).expand(n_cfg, self.Nsamples) 
        else:
            var = alpha * self.R_mat[t, t]
            sqrt_alpha = (torch.tensor(alpha, device=self.device, dtype=self.dtype)).sqrt()
            z_t = self.z_cache[t]   # [n_cfg, Nsamples]


            # Retarded coupling α Σ_{τ<=t} K_{t,τ} x_τ
            if t > 0 and self.K_mat[t, :t+1].abs().sum() > 0:
                coupling = alpha * (
                    self.K_mat[None, t, :t+1] * self.x_samples[:, :, :t+1]
                ).sum(dim=2)                              # [2^M, Nsamples]
            else:
                coupling = 0.0


            h = g.unsqueeze(1) + sqrt_alpha * z_t + coupling   # [2^M, Nsamples]

            tanh_h = torch.tanh(beta * h)                 # [2^M, Nsamples]
            m1 = tanh_h.mean(dim=1)                       # [2^M]
            m2 = (tanh_h ** 2).mean(dim=1)                # [2^M]
            tanh_h_store = tanh_h  # store for later use in varrho estimator

        t2 = m2.mean()

        # ---- dynamics -------------------------------------------------------
        dm = -self.m + (1.0 / n_cfg) * (self.S.T @ m1)
        self.m = self.m + Delta * dm

        # ---- record ---------------------------------------------------------
        self.ms[t + 1, :] = self.m
        self.varrhos[t + 1] = beta * (1 - t2)
        self.alpha1[t + 1] = var

        # ---- update samples -----------------------------------------------
        tau = torch.bernoulli(
            torch.full((n_cfg, self.Nsamples), Delta,
                       device=self.device, dtype=self.dtype)
        )

        self.tanh_h_samples[:, :, t] = tanh_h_store   # [n_cfg, Ns]
        self.tau_samples[:, :, t+1]  = tau       # [n_cfg, Ns]  — τ_{s+1} gates update at t+1

        if alpha == 0:
            prob_up = 0.5 * (1.0 + tanh_h.unsqueeze(1))          # [2^M, Ns]
        else:
            prob_up = 0.5 * (1.0 + tanh_h)                       # [2^M, Ns]

        new_spin = 2.0 * torch.bernoulli(prob_up) - 1.0          # [2^M, Ns]
        self.x_samples[:, :, t + 1] = (
            (1.0 - tau) * self.x_samples[:, :, t]
            + tau * new_spin
        )

        # ---- varrho MC estimator ----------------------------------------
        # varrho_{t+1, s} = β * mean over (cfg, samples) of:
        #   x_{t+1} * tau_{s+1} * (x_{s+1} - tanh(β h_s))
        x_next = self.x_samples[:, :, t+1]   # [n_cfg, Ns]

        s_min = max(0, t - self.max_range_varrho)  # limit to recent history for stability
        for s in range(s_min, t):
            residual = (
                self.x_samples[:, :, s+1]        # x_{s+1}
                - self.tanh_h_samples[:, :, s]   # tanh(β h_s)
            )                                     # [n_cfg, Ns]
            self.varrho_mat[t+1, s] = (
                beta * (x_next * self.tau_samples[:, :, s+1] * residual).mean()
            )
        self.varrho_mat[t+1, t] = Delta * beta * (1 - self.tanh_h_samples[:, :, t]**2).mean()

        # self.varrho_mat[t + 1, t] = self.varrhos[t + 1] * Delta
            # if s < t:
            #     bound = 10 * (1 - Delta)**((t - s) / 3)
            #     self.varrho_mat[t+1, s] = torch.clamp(
            #         self.varrho_mat[t+1, s], -bound, bound
            #     )

        # for s in range(t+1):
        #     residual = (
        #         self.x_samples[:, :, s+1]
        #         - self.tanh_h_samples[:, :, s]
        #     )
        #     varrho_upd = beta * (
        #         x_next * self.tau_samples[:, :, s+1] * residual
        #     ).mean()

        #     if s < t:
        #         self.varrho_mat[t+1, s] = (1 - Delta) * self.varrho_mat[t, s] + Delta * varrho_upd
        #     else:  # s == t, no previous estimate
        #         self.varrho_mat[t+1, t] = varrho_upd

        # # # ---- varrho_mat (geometric cascade) ---------------------------------
        # # self.varrho_mat[t + 1, t] = self.varrhos[t + 1] * Delta
        # # self.varrho_mat[t + 1, :t] = self.varrho_mat[t, :t] * (1 - Delta)

        # # Lag-1 response (direct):
        # self.varrho_mat[t + 1, t] = self.varrhos[t + 1] * Delta

        # # Longer lags: include retarded K contribution
        # self.varrho_mat[t + 1, :t] = self.varrho_mat[t, :t] * (1 - Delta)

        # ---- tt correlations via MC -----------------------------------------
        gt = self.SA @ self.ms[t, :]             # [2^M]

        if t > 0:
            gs = (self.SA @ self.ms[:t, :].T).T  # [t, 2^M]

            if alpha == 0:
                tt_all = torch.tanh(beta * gt).unsqueeze(0) * torch.tanh(beta * gs)  # [t, 2^M]
            else:
                sqrt_alpha = torch.tensor(alpha, device=self.device, dtype=self.dtype).sqrt()
                z_t    = self.z_cache[t]      # [n_cfg, Ns]
                z_prev = self.z_cache[:t]     # [t, n_cfg, Ns]

                h_t = gt.unsqueeze(1) + sqrt_alpha * z_t             # [2^M, Ns]
                h_s = gs.unsqueeze(2) + sqrt_alpha * z_prev          # [t, 2^M, Ns]

                tt_all = (torch.tanh(beta * h_t).unsqueeze(0)
                        * torch.tanh(beta * h_s)).mean(dim=2)      # [t, 2^M]

            tt_mean = tt_all.mean(dim=1)                             # [t]
            self.tt_mat[t + 1, 1:t + 1] = tt_mean
            self.tt_mat[1:t + 1, t + 1] = tt_mean

        self.tt_mat[t + 1, t + 1] = t2

        # ---- tx  and  q  ----------------------------------------------------
        self.tx_mat[t + 1, 0] = self.tt_mat[t + 1, 0]

        for s in range(0, t + 1):
            self.tx_mat[t + 1, s + 1] = (
                (1 - Delta) * self.tx_mat[t + 1, s]
                + Delta * self.tt_mat[t + 1, s + 1]
            )
            self.tx_mat[s + 1, t + 1] = (
                (1 - Delta) * self.tx_mat[s + 1, t]
                + Delta * self.tt_mat[s + 1, t + 1]
            )
            self.q_mat[t + 1, s + 1] = (
                (1 - Delta) * self.q_mat[t, s + 1]
                + Delta * self.tx_mat[t + 1, s + 1]
            )
            self.q_mat[s + 1, t + 1] = self.q_mat[t + 1, s + 1]

        self.q_mat[t + 1, t + 1] = 1.0

        # ---- R (and K for conjugate mode) -----------------------------------
        if self.mode == "uniform":
            self._update_R_uniform(t)
        else:  # conjugate
            self._update_G_K_conjugate(t)
            self._update_S_R_conjugate(t)

        # ---- extend Cholesky & cache z for next step ------------------------
        if t + 1 < self.T:
            self._extend_cholesky(t + 1)
            self._compute_z(t + 1)

    # --------------------------------------------------------------------- #
    #  Run full simulation                                                  #
    # --------------------------------------------------------------------- #
    @torch.no_grad()
    def run(self) -> None:
        for t in range(self.T - 1):
            self.step(t)

    # --------------------------------------------------------------------- #
    #  Plotting                                                             #
    # --------------------------------------------------------------------- #
    def plot(self) -> None:
        time = (torch.arange(self.T, dtype=self.dtype) * self.Delta).cpu().numpy()
        ms_np   = self.ms.cpu().numpy()
        rhos_np = self.varrhos.cpu().numpy()

        plt.figure(); plt.plot(time, self.alpha1.cpu().numpy())
        plt.xlabel("Time"); plt.ylabel(r"$\alpha_{\mathrm{eff}}$")
        plt.title("Effective Alpha Dynamics")

        plt.figure()
        plt.plot(time, rhos_np, label=r"$\varrho$")
        plt.xlabel("Time"); plt.legend()

        # ---- varrho decay plot ------------------------------------------------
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

        # Show extra matrices for conjugate mode
        base_mats = [
            (self.varrho_mat, r"$\varrho(t, \tau)$"),
            (self.q_mat,      r"$q(t, \tau)$"),
            (self.tt_mat,     r"$t(t)\,t(\tau)$"),
            (self.tx_mat,     r"$t(t)\,x(\tau)$"),
            (self.R_mat,      r"$R(t, \tau)$"),
        ]
        if self.mode == "conjugate":
            base_mats += [
                (self.K_mat, r"$K(t, \tau)$"),
                (torch.tensor(self.S_mat.real.cpu().numpy()),
                 r"$\operatorname{Re}[S](t,\tau)$"),
                (torch.tensor(self.S_mat.imag.cpu().numpy()),
                 r"$\operatorname{Im}[S](t,\tau)$"),
            ]


        for mat, title in base_mats:
            plt.figure()
            plt.imshow(mat.cpu().numpy(), aspect="auto", origin="upper")
            plt.xlabel(r"$\tau$"); plt.ylabel(r"$t$"); plt.title(title); plt.colorbar()

        plt.figure()
        plt.hist(self.q_mat.cpu().numpy().flatten(), bins=50)
        plt.xlabel(r"$q$"); plt.title(r"Histogram of $q(t, \tau)$ values")

        plt.show()


# --------------------------------------------------------------------------- #
#  Main                                                                       #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    alpha = 0.035
    theta = 0.25 * np.pi
    beta  = 1 / 0.04

    theta = 0.3 * np.pi
    beta=50
    alpha = 0.031
    A0    = rotation_matrix_2D(theta)
    phi = theta

    T = 1000
    Nsamples = 10000

    mode = "conjugate"  # "uniform" or "conjugate"

    print()
    print("=" * 60)
    print(f"Running {mode} eigenvalue mode  (φ = {phi/np.pi:.3f} π)")
    print("=" * 60)
    
    mf = MeanFieldHopfieldMC(
        L=2, Delta=0.1, A0=A0, alpha=alpha,
        T=T, beta=beta, Nsamples=Nsamples,
        mode=mode, phi=phi,
    )
    print("Initial coupling matrix A:")
    print(mf.A)
    mf.run()
    print(f"Effective alpha ({mode}, φ={phi:.3f}): {mf.alpha1[-1].item():.4f}")

    # Quick sanity check: K_mat should be strictly lower-triangular
    K = mf.K_mat
    print(f"K diagonal max (should be cos φ ≈ {np.cos(phi):.4f}, never used): "
          f"{torch.diag(K).abs().max().item():.4f}")
    print(f"K upper-triangular max (should be ~0): "
          f"{torch.triu(K, diagonal=1).abs().max().item():.6f}")

    mf.plot()