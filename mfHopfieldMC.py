import itertools
from math import tau

import numpy as np
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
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
        m_init: np.ndarray | torch.Tensor | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        mode: str = "uniform",  # 'uniform' or 'conjugate'
        phi: float = 0.0,       # rotation angle, used only for mode='conjugate'
        max_range_varrho: int | None = None,  # max range for varrho estimation (None for no limit)
        include_diag: bool = False,  # if False, drop the n=0 identity term from G/K (removes self-coupling)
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

        self.m_init = m_init
        # normalise phi to a list so single float and list both work
        if isinstance(phi, (list, tuple, np.ndarray)):
            self.phis = [float(p) for p in phi]
        else:
            self.phis = [float(phi)]
        self.n_pairs = len(self.phis)
        if Delta == 1:
            self.max_range_varrho = 0  # no memory, only current time contributes
        elif max_range_varrho is None:    #Estimate from Delta. time for varrho to decay to ~0.1% of initial value
            self.max_range_varrho = T # min(int(np.ceil(np.log(0.001)/np.log(1 - Delta))), T - 1)
        else:
            self.max_range_varrho = max_range_varrho

        self.include_diag = include_diag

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
        if self.m_init is not None:
            if isinstance(self.m_init, torch.Tensor):
                self.m = self.m_init.clone().to(device=self.device, dtype=dt)
            else:
                self.m = torch.from_numpy(np.asarray(m_init)).to(
                    device=self.device, dtype=dt)
        else:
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
        self.eps = torch.randn(n_cfg, Ns, T, device=dev, dtype=torch.float16)
        self.z_cache = torch.zeros((T, n_cfg, Ns), device=dev, dtype=torch.float16)

        self.L_chol = torch.zeros((T, T), device=dev, dtype=dt)

        self._extend_cholesky(0)
        self._compute_z(0)

        self.x_samples = torch.zeros((n_cfg, Ns, T), device=dev, dtype=torch.int8)
        self.x_samples[:, :, 0] = 2.0 * torch.bernoulli(
            0.5 * torch.ones(n_cfg, Ns, device=dev, dtype=torch.int8)
        ) - 1.0
        self.tau_samples   = torch.zeros((n_cfg, Ns, T), device=dev, dtype=torch.int8)
        self.tanh_h_samples = torch.zeros((n_cfg, Ns, T), device=dev, dtype=torch.float16)

        # ----- conjugate-mode complex matrices: one (S_k, G_k) per angle ------
        if self.mode == "conjugate":
            cdtype = torch.complex128
            self.S_mats = []
            self.G_mats = []
            for phi_k in self.phis:
                S_k = torch.zeros((T, T), device=dev, dtype=cdtype)
                G_k = torch.zeros((T, T), device=dev, dtype=cdtype)
                S_k[0, 0] = complex(self.q_mat[0, 0].item(), 0.0)
                G_k[0, 0] = torch.exp(torch.tensor(1j * phi_k, dtype=torch.complex128)).to(cdtype)
                self.S_mats.append(S_k)
                self.G_mats.append(G_k)
            # K[0,0] = mean_k cos(phi_k)  (only when include_diag=True)
            if self.include_diag:
                self.K_mat[0, 0] = float(np.mean([np.cos(p) for p in self.phis]))

        self.C_accum = torch.zeros((n_cfg, Ns), device=dev, dtype=torch.float16)
        self.C_accum_prev = torch.zeros((n_cfg, Ns), device=dev, dtype=torch.float16)   # add
        self._skip_c_accum_once = False 
        self.D_cache = torch.zeros((n_cfg, Ns, T), device=dev, dtype=torch.float16)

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
        self.z_cache[t] = self.L_chol[t, :t+1] @ self.eps[:, :, :t+1].float().permute(0, 2, 1)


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
        """Update all G_k matrices and set K = (1/n_pairs) Re[Σ_k G_k]."""
        cdtype = torch.complex128
        n = t + 1
        c = self.varrho_mat[n, :n].to(cdtype)

        g_rows, g_diags = [], []
        for k, phi_k in enumerate(self.phis):
            ephi = torch.exp(
                torch.tensor(1j * phi_k, dtype=torch.complex128)
            ).to(cdtype)
            G0    = self.G_mats[k][:n, :n]
            g_row = ephi * (c @ G0)
            self.G_mats[k][n, :n] = g_row
            self.G_mats[k][n, n] = ephi
            g_rows.append(g_row)
            g_diags.append(ephi)

        mean_row  = sum(g_rows)  / self.n_pairs
        mean_diag = sum(g_diags) / self.n_pairs
        self.K_mat[n, :n] = mean_row.real
        if self.include_diag:
            self.K_mat[n, n] = mean_diag.real.item()

    def _update_S_R_conjugate(self, t: int) -> None:
        """Update all S_k matrices and set R = (1/n_pairs) Re[Σ_k S_k]."""
        cdtype = torch.complex128
        n    = t + 1
        c    = self.varrho_mat[n, :n].to(cdtype)
        rho0 = self.varrho_mat[:n, :n].to(cdtype)
        eye  = torch.eye(n, device=self.device, dtype=cdtype)

        REG = 1e-8

        for k, phi_k in enumerate(self.phis):
            ephi  = torch.exp(torch.tensor(1j * phi_k, dtype=torch.complex128)).to(cdtype)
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

        # Accumulate Re[S_k] in-place to avoid allocating a temporary complex tensor
        self.R_mat[:n+1, :n+1].zero_()
        for k in range(self.n_pairs):
            self.R_mat[:n+1, :n+1].add_(self.S_mats[k][:n+1, :n+1].real.to(self.dtype)
)
        self.R_mat[:n+1, :n+1].div_(self.n_pairs)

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

        # # ---- varrho MC estimator ----------------------------------------
        # # varrho_{t+1, s} = β * mean over (cfg, samples) of:
        # #   x_{t+1} * tau_{s+1} * (x_{s+1} - tanh(β h_s))
        # x_next = self.x_samples[:, :, t+1]   # [n_cfg, Ns]

        # s_min = max(0, t - self.max_range_varrho)  # limit to recent history for stability
        # for s in range(s_min, t):
        #     residual = (
        #         self.x_samples[:, :, s+1]        # x_{s+1}
        #         - self.tanh_h_samples[:, :, s]   # tanh(β h_s)
        #     )                                     # [n_cfg, Ns]
        #     self.varrho_mat[t+1, s] = (
        #         beta * (x_next * self.tau_samples[:, :, s+1] * residual).mean()
        #     )
        # self.varrho_mat[t+1, t] = Delta * beta * (1 - self.tanh_h_samples[:, :, t]**2).mean()


        self.C_accum_prev = self.C_accum.clone()
        if self._skip_c_accum_once:
            self._skip_c_accum_once = False
            self.C_accum[:] = (1 - Delta) * self.C_accum_prev + Delta * self.tanh_h_samples[:, :, t]
        elif t == 0:
            self.C_accum[:] = Delta * self.tanh_h_samples[:, :, 0]
        else:
            self.C_accum[:] = (1 - Delta) * self.C_accum + Delta * self.tanh_h_samples[:, :, t]
        self.D_cache[:, :, t] = self.x_samples[:, :, t+1].float() - self.C_accum.float()

        s_min = max(0, t - self.max_range_varrho)
        for s in range(s_min, t):
            decay = (1 - Delta) ** (t - s)
            x_tilde = decay * self.D_cache[:, :, s].float() + self.C_accum.float()

            residual = (
                self.x_samples[:, :, s+1].float()
                - self.tanh_h_samples[:, :, s].float()
            )
            self.varrho_mat[t+1, s] = beta * (
                x_tilde * self.tau_samples[:, :, s+1].float() * residual
            ).mean()

        self.varrho_mat[t+1, t] = Delta * beta * (1 - self.tanh_h_samples[:, :, t].float()**2).mean()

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
        # [2^M]


        # ---- tt correlations via MC -----------------------------------------
        
        gt = self.SA @ self.ms[t, :]     

        if t > 0:
            gs = (self.SA @ self.ms[:t, :].T).T          # [t, 2^M]

            if alpha == 0:
                tt_all = torch.tanh(beta * gt).unsqueeze(0) * torch.tanh(beta * gs)
                tt_mean = tt_all.mean(dim=1)
                self.tt_mat[t+1, 1:t+1] = tt_mean
                self.tt_mat[1:t+1, t+1] = tt_mean
            else:
                sqrt_alpha = torch.tensor(alpha, device=self.device, dtype=self.dtype).sqrt()
                z_t = self.z_cache[t].float()
                h_t = gt.unsqueeze(1) + sqrt_alpha * z_t

                if self.K_mat[t, :t+1].abs().sum() > 0:
                    coupling_t = alpha * (
                        self.K_mat[None, t, :t+1] * self.x_samples[:, :, :t+1].float()
                    ).sum(dim=2)
                    h_t = h_t + coupling_t

                tanh_ht = torch.tanh(beta * h_t)          # (n_cfg, Ns) — compute once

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

        # # ---- tt correlations via MC -----------------------------------------
        # gt = self.SA @ self.ms[t, :]    

        # if t > 0:
        #     gs = (self.SA @ self.ms[:t, :].T).T  # [t, 2^M]

        #     if alpha == 0:
        #         tt_all = torch.tanh(beta * gt).unsqueeze(0) * torch.tanh(beta * gs)  # [t, 2^M]
        #     else:
        #         sqrt_alpha = torch.tensor(alpha, device=self.device, dtype=self.dtype).sqrt()
        #         z_t    = self.z_cache[t]      # [n_cfg, Ns]
        #         z_prev = self.z_cache[:t]     # [t, n_cfg, Ns]

        #         h_t = gt.unsqueeze(1) + sqrt_alpha * z_t             # [2^M, Ns]
        #         h_s = gs.unsqueeze(2) + sqrt_alpha * z_prev          # [t, 2^M, Ns]

        #         # Include retarded K coupling in tt_mat fields
        #         if self.K_mat[t, :t+1].abs().sum() > 0:
        #             coupling_t = alpha * (
        #                 self.K_mat[None, t, :t+1] * self.x_samples[:, :, :t+1]
        #             ).sum(dim=2)                                      # [n_cfg, Ns]
        #             h_t = h_t + coupling_t
 
        #             coupling_s = alpha * torch.einsum(
        #                 'su, cnu -> scn', self.K_mat[:t, :t+1], self.x_samples[:, :, :t+1].float()
        #             )
        #             h_s = h_s + coupling_s                                          # [t, n_cfg, Ns]

        #         tt_all = (torch.tanh(beta * h_t).unsqueeze(0)
        #                 * torch.tanh(beta * h_s)).mean(dim=2)      # [t, 2^M]

        #     tt_mean = tt_all.mean(dim=1)                             # [t]
        #     self.tt_mat[t + 1, 1:t + 1] = tt_mean
        #     self.tt_mat[1:t + 1, t + 1] = tt_mean

        self.tt_mat[t + 1, t + 1] = t2

        # ---- tx  and  q  ----------------------------------------------------
        self.tt_mat[t + 1, 0] = (tanh_h_store * self.x_samples[:, :, 0]).mean()
        self.tt_mat[0, t + 1] = self.tt_mat[t + 1, 0]  

        self.tx_mat[t + 1, 0] = self.tt_mat[t + 1, 0]

        # q column 0: q_{t+1, 0} = (1-Δ) q_{t, 0} + Δ tx_{t+1, 0}
        self.q_mat[t + 1, 0] = (
            (1 - Delta) * self.q_mat[t, 0]
            + Delta * self.tx_mat[t + 1, 0]
        )
        self.q_mat[0, t + 1] = self.q_mat[t + 1, 0]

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
            base_mats.append((self.K_mat, r"$K(t, \tau)$"))
            for k, phi_k in enumerate(self.phis):
                label = rf"$\phi_{k}={phi_k/np.pi:.3f}\pi$"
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

        # plt.show()


# --------------------------------------------------------------------------- #
#  Main                                                                       #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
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

    phi = 0.20 * np.pi
    beta = 50
    alpha = 0.04

    A0    = rotation_matrix_2D(phi)

    M = 4
    eigen_angles = np.array([0.22819907, 1.73024939]) * np.pi
    plane_angles = np.array([0.23693737, 1.29573937]) * np.pi
    beta = 14.7329
    Delta = 0.1

    alpha = 0.014
    A0 = soL_from_eigen_angles(eigen_angles=eigen_angles, plane_angles=plane_angles, L=M)
    phi = eigen_angles

    # M=2
    # beta = 5
    # alpha = 0.04
    # eigen_angles = np.array([0.2]) * np.pi
    # A0 = rotation_matrix_2D(eigen_angles[0])
    # phi = eigen_angles[0]




    T = 1000
    Nsamples = 5_000

    mode = "conjugate"  # "uniform" or "conjugate"

    print()
    print("=" * 60)
    # if phi is float, format as single value; if list/array, format as comma-separated list
    if isinstance(phi, (list, tuple, np.ndarray)):
        phi_str = ", ".join(f"{p/np.pi:.3f}π" for p in phi)
    else:
        phi_str = f"{phi/np.pi:.3f}π"   
    print(f"Running {mode} eigenvalue mode  (φ = [{phi_str}])")
    print("=" * 60)
    m_init = np.array([0.3, -0.4,0.1,-0.1])  # small nonzero initial magnetization
    mf = MeanFieldHopfieldMC(
        L=M, Delta=Delta, A0=A0, alpha=alpha,
        T=T, beta=beta, Nsamples=Nsamples,
        mode=mode, phi=phi, include_diag=False, m_init = m_init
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

    # # Quick sanity check: K_mat should be strictly lower-triangular
    # K = mf.K_mat
    # print(f"K diagonal max (should be cos φ ≈ {np.cos(phi):.4f}, never used): "
    #       f"{torch.diag(K).abs().max().item():.4f}")
    # print(f"K upper-triangular max (should be ~0): "
    #       f"{torch.triu(K, diagonal=1).abs().max().item():.6f}")

    mf.plot()

# # ---- Cumulative sum of |varrho| along columns ----------------------------
#     varrho_np = mf.varrho_mat.cpu().numpy()
#     T_plot = mf.T

#     # Pick representative columns 
#     col_indices = np.linspace(T_plot // 10, T_plot - 2, 20, dtype=int)

#     fig, axes = plt.subplots(2, 1, figsize=(12, 8))

#     ax = axes[0]
#     for ci in col_indices:
#         col = varrho_np[ci+1:, ci]  # varrho_{ci+1, ci}, varrho_{ci+2, ci}, ...
#         cumsum = np.cumsum(col)      # from diagonal outward (already in order)
#         taus = np.arange(len(cumsum))
#         ax.plot(taus, cumsum, lw=0.8, alpha=0.7, label=f's={ci}')
#         # budget line d_s / Delta
#         d_s = varrho_np[ci + 1, ci]
#         ax.axhline(d_s / Delta, color=ax.get_lines()[-1].get_color(),
#                    ls='--', lw=0.5, alpha=0.5)
#     ax.set_xlabel(r'lag $\tau$ (from diagonal outward)')
#     ax.set_ylabel(r'$\sum_{\tau^\prime=0}^{\tau} \varrho_{s+\tau^\prime+1,\,s}$')
#     ax.set_title(r'Cumulative $\varrho$ column sum vs lag (dashed = $d_s / \Delta$)')
#     ax.legend(fontsize=8, ncol=2)

#     # Normalised version: cumsum / (d_s / Delta)
#     ax = axes[1]
#     for ci in col_indices:
#         col = varrho_np[ci+1:, ci]
#         cumsum = np.cumsum(col)
#         d_s = varrho_np[ci + 1, ci]
#         budget = d_s / Delta
#         if abs(budget) > 1e-10:
#             ax.plot(np.arange(len(cumsum)), cumsum / budget,
#                     lw=0.8, alpha=0.7, label=f's={ci}')
#     ax.axhline(1.0, color='k', ls='--', lw=1, label=r'budget $d_s/\Delta$')
#     ax.set_xlabel(r'lag $\tau$ (from diagonal outward)')
#     ax.set_ylabel(r'fraction of $d_s / \Delta$ budget')
#     ax.set_title(r'Normalised cumulative column sum')
#     ax.legend(fontsize=8, ncol=2)

#     fig.suptitle(
#         rf'Column $\ell^1$-norm accumulation: $\alpha={alpha}$, $\beta={beta}$',
#         fontsize=14,
#     )
#     fig.tight_layout()


    # # ---- Cumulative sum of varrho along columns: mean & median ---------------
    # varrho_np = mf.varrho_mat.cpu().numpy()
    # T_plot = mf.T
    # Delta = mf.Delta

    # # Use columns from second quarter — past transient but with enough runway
    # col_start = T_plot // 4
    # col_end = T_plot // 2
    # col_indices = np.arange(col_start, col_end)
    # max_lag = T_plot - col_end - 1  # all columns have at least this many entries

    # cumsums = []
    # cumsums_norm = []
    # for ci in col_indices:
    #     col = varrho_np[ci+1:ci+1+max_lag, ci]
    #     cs = np.cumsum(col)
    #     d_s = varrho_np[ci + 1, ci]
    #     budget = d_s / Delta
    #     cumsums.append(cs)
    #     if abs(budget) > 1e-12:
    #         cumsums_norm.append(cs / budget)

    # cumsums = np.array(cumsums)
    # cumsums_norm = np.array(cumsums_norm)

    # taus = np.arange(max_lag)

    # fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # ax = axes[0]
    # mean_cs = cumsums.mean(axis=0)
    # std_cs = cumsums.std(axis=0)
    # median_cs = np.median(cumsums, axis=0)
    # ax.plot(taus, mean_cs, '-', color='C0', lw=1.5, label='mean')
    # ax.fill_between(taus, mean_cs - std_cs, mean_cs + std_cs, color='C0', alpha=0.2)
    # ax.plot(taus, median_cs, '-', color='C1', lw=1.5, label='median')
    # d_vals = np.array([varrho_np[ci+1, ci] for ci in col_indices])
    # ax.axhline(np.mean(d_vals) / Delta, color='k', ls='--', lw=1, label=r'mean $d_s/\Delta$')
    # ax.axhline(np.median(d_vals) / Delta, color='k', ls=':', lw=1, label=r'median $d_s/\Delta$')
    # ax.set_xlabel(r'lag $\tau$')
    # ax.set_ylabel(r'$\sum_{\tau^\prime=0}^{\tau} \varrho_{s+\tau^\prime+1,\,s}$')
    # ax.set_title(r'Cumulative column sum (aggregated over columns)')
    # ax.legend(fontsize=10)

    # ax = axes[1]
    # mean_norm = cumsums_norm.mean(axis=0)
    # std_norm = cumsums_norm.std(axis=0)
    # median_norm = np.median(cumsums_norm, axis=0)
    # ax.plot(taus, mean_norm, '-', color='C0', lw=1.5, label='mean')
    # ax.fill_between(taus, mean_norm - std_norm, mean_norm + std_norm, color='C0', alpha=0.2)
    # ax.plot(taus, median_norm, '-', color='C1', lw=1.5, label='median')
    # ax.axhline(1.0, color='k', ls='--', lw=1, label=r'budget $d_s/\Delta$')
    # ax.set_xlabel(r'lag $\tau$')
    # ax.set_ylabel(r'fraction of $d_s / \Delta$ budget')
    # ax.set_title(r'Normalised cumulative column sum (aggregated)')
    # ax.legend(fontsize=10)

    # fig.suptitle(
    #     rf'Column cumsum statistics: $\alpha={alpha}$, $\beta={beta}$',
    #     fontsize=14,
    # )
    # fig.tight_layout()
    # plt.show()