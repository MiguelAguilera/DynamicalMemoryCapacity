import itertools

import numpy as np
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import torch
from matplotlib import pyplot as plt

# Local utilities. The star-import is intentional here because the code relies on
# several functions from this module (e.g., make_gaussian_grid, gaussian_expect, ...).
from Gaussian_integration import gaussian_expect, gaussian_expect_2d, make_gaussian_grid, make_gaussian_grid_2d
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


def _window_size(Delta: float, eps: float, T: int) -> int:
    """
    Single-sided memory window W such that (1-Delta)^W < eps.
 
    Since R = sum_n varrho^n q (varrho^T)^n, the contribution of q at lag k
    on one side and lag l on the other is suppressed by (1-Delta)^(k+l).
    We truncate each side independently at W, i.e. we require
    (1-Delta)^W < eps, giving W = ceil(log(eps)/log(1-Delta)).
 
    Special case: eps=0 disables truncation entirely, setting W=T (full history).
    """
    if eps == 0:
        return T
    if Delta >= 1.0:
        return 1
    return int(np.ceil(np.log(eps) / 2 / np.log(1.0 - Delta)))  # the factor of 2 accounts for the two-sided suppression in R's series expansion



class MeanFieldHopfield:
    """
    Mean-field dynamics for a Hopfield-like model with (optional) Gaussian disorder.

    State:
        m(t):   magnetization-like order parameter in R^M
        t2(t):  mean squared activation, t2 = <tanh(...)^2>

    Also maintains several time-time matrices (varrho, q, R, tt, tx, xt) used in the
    extended mean-field / response-correlation bookkeeping.

    Notes:
        - Functionality is preserved exactly; this is a cleanup + commenting pass.
        - A0 may be provided as numpy or torch, and is moved to (device, dtype).
    """

    def __init__(
        self,
        beta: float = 4.0,
        L: int = 2,
        alpha: float = 0.0,
        T: int = 100,
        A0: np.ndarray | torch.Tensor | None = None,  # allow numpy or torch
        Delta: float = 1.0,
        Nint: int = 10000,
        Nint2: int = 100,
        zmax: float = 6.0,
        eps_max: float = 1E-12, # controls memory window size via _window_size()
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        # ---------------------------------------------------------------------
        # Basic numerical / model settings
        # ---------------------------------------------------------------------
        if A0 is not None:
            self.M = A0.shape[0]  # infer dimension from provided matrix
        else:
            self.M = L  # otherwise default to L

        self.beta = beta
        self.alpha = alpha
        self.T = T
        self.Tmem = _window_size(Delta, eps=eps_max, T=T)  # memory window for varrho recursion
        self.Delta = Delta
        self.zmax = zmax
        self.dtype = dtype

        # Device selection
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ---------------------------------------------------------------------
        # State variables (initialized in reset())
        # ---------------------------------------------------------------------
        self.m = None
        self.t2 = None
        self.varrho_odd = 0
        self.varrho_even = 0

        # Time series containers (initialized in reset())
        self.ms = None
        self.t2s = None
        self.varrhos = None
        self.alpha1 = None

        # Warning flag for rho condition (currently unused, but kept)
        self._rho_warning_printed = True

        # ---------------------------------------------------------------------
        # Precompute Gaussian integration grids
        #   1D grid: used for E_z[phi(mu + sqrt(var)*z)]
        #   2D grid: used for E_{u,v}[phi1(...)phi2(...)] with covariance
        # ---------------------------------------------------------------------
        self.z, self.w, self.dz = make_gaussian_grid(
            Nint=Nint, zmax=self.zmax, device=self.device, dtype=self.dtype
        )

        self.u, self.v, self.w2, self.du, self.dv = make_gaussian_grid_2d(
            Nint=Nint2, zmax=self.zmax, device=self.device, dtype=self.dtype
        )

        # ---------------------------------------------------------------------
        # Precompute configuration space and coupling matrix
        #   S: all {−1, +1}^M configurations, shape [2^M, M]
        #   A: rotation / orthogonal matrix defining pattern mixing
        #   SA = S @ A: transformed configurations used in the effective field
        # ---------------------------------------------------------------------
        self.S = torch.tensor(
            list(itertools.product([-1, 1], repeat=self.M)),
            dtype=self.dtype,
            device=self.device,
        )

        if A0 is None:
            # Default A choice:
            # - for M=2: simple 2D rotation by pi/4
            # - otherwise: block-rotation using soL_from_eigen_angles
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
            # If user provides A0, clone (if torch) or convert (if numpy-like).
            if isinstance(A0, torch.Tensor):
                self.A = A0.clone().to(device=self.device, dtype=self.dtype)
            else:
                A0_np = np.asarray(A0)
                self.A = torch.from_numpy(A0_np).to(device=self.device, dtype=self.dtype)

        self.SA = self.S @ self.A

        # Initialize dynamics + storage
        self.reset()

    def reset(self) -> None:
        """Initialize / reset dynamical variables and storage."""
        # ---------------------------------------------------------------------
        # Initial conditions
        # ---------------------------------------------------------------------
        self.m = torch.zeros(self.M, device=self.device, dtype=self.dtype)
        self.m[0] = 1.0 # start with m aligned to first pattern

        self.t2 = torch.tensor(1.0, device=self.device, dtype=self.dtype)

        # ---------------------------------------------------------------------
        # Time series storage (length T; we store the initial condition at index 0)
        # ---------------------------------------------------------------------
        self.ms = torch.zeros((self.T, self.M), device=self.device, dtype=self.dtype)
        self.ms[0, :] = self.m

        self.t2s = torch.zeros(self.T, device=self.device, dtype=self.dtype)
        self.t2s[0] = self.t2

        self.varrhos = torch.zeros(self.T, device=self.device, dtype=self.dtype)
        self.alpha1 = torch.zeros(self.T, device=self.device, dtype=self.dtype)

        # ---------------------------------------------------------------------
        # Time-time matrices used in the extended mean-field bookkeeping
        # ---------------------------------------------------------------------
        self.varrho_mat = torch.zeros((self.T, self.T), device=self.device, dtype=self.dtype)
        self.q_mat = torch.eye(self.T, device=self.device, dtype=self.dtype)
        self.R_mat = torch.eye(self.T, device=self.device, dtype=self.dtype)

        # "tt": correlations of tanh fields t(t)t(tau) (the diagonal is t2)
        self.tt_mat = torch.eye(self.T, device=self.device, dtype=self.dtype) * 0

        # "xt" and "tx": mixed correlations updated by discrete-time recursion
        self.xt_mat = torch.zeros((self.T, self.T), device=self.device, dtype=self.dtype)
        self.tx_mat = torch.zeros((self.T, self.T), device=self.device, dtype=self.dtype)

    def step(self, t: int) -> None:
        """
        One step of the dynamics.

        Convention:
            This step uses the current state at index t, and writes new values at t+1.
        """
        beta = self.beta
        Delta = self.Delta

        t0 = max(0, t + 1 - self.Tmem)

        # ---------------------------------------------------------------------
        # Effective field for each configuration
        #   g[cfg] = (S @ A)[cfg, :] dot m
        # ---------------------------------------------------------------------
        g = self.SA @ self.m  # shape [2^M]

        # ---------------------------------------------------------------------
        # Compute first and second moments of tanh(beta * effective_field + noise)
        # ---------------------------------------------------------------------
        if self.alpha == 0:
            # Deterministic / no-disorder case
            m1 = torch.tanh(beta * g)
            m2 = torch.tanh(beta * g) ** 2
            var = 0.0
        else:
            # Disorder variance term (uses R_mat at (t,t))
            var = self.alpha * self.R_mat[t, t]

            # E_z[tanh(mu + sqrt(var)*z)] with mu = beta*g and var = beta^2 * var
            m1 = gaussian_expect(
                beta * g,
                beta**2 * var,
                phi=torch.tanh,
                z=self.z,
                w=self.w,
                dz=self.dz,
            )

            # E_z[tanh^2(...)]
            m2 = gaussian_expect(
                beta * g,
                beta**2 * var,
                phi=lambda x: torch.tanh(x) ** 2,
                z=self.z,
                w=self.w,
                dz=self.dz,
            )

        # Scalar t2 = average over configurations
        t2 = torch.mean(m2)

        # ---------------------------------------------------------------------
        # Dynamical equations (partially sinchronous dynamics)
        # ---------------------------------------------------------------------
        dm = -self.m + (1.0 / (2**self.M)) * (self.S.T @ m1)
        dt2 = -self.t2 + t2

        self.m = self.m + Delta * dm
        self.t2 = self.t2 + Delta * dt2

        # ---------------------------------------------------------------------
        # Record time series
        # ---------------------------------------------------------------------
        self.ms[t + 1, :] = self.m
        self.t2s[t + 1] = self.t2
        self.varrhos[t + 1] = beta * (1 - t2)
        self.alpha1[t + 1] = var

        # ---------------------------------------------------------------------
        # Update varrho(t, tau) matrix (discrete-time recursion)
        # ---------------------------------------------------------------------
        self.varrho_mat[t+1, t]    = self.varrhos[t+1] * Delta
        self.varrho_mat[t+1, t0:t] = self.varrho_mat[t, t0:t] * (1 - Delta)
        # entries before t0 stay zero (never written, never read)
        # self.varrho_mat[t + 1, t] = self.varrhos[t + 1] * Delta
        # self.varrho_mat[t + 1, :t] = self.varrho_mat[t, :t] * (1 - Delta)

        # ---------------------------------------------------------------------
        # Build tt correlations: tt_mat[t+1, s+1] ~ <tanh(h_t) tanh(h_s)>
        # ---------------------------------------------------------------------
        gt = beta * (self.SA @ self.ms[t, :])          # [2^M]
        # gs = beta * (self.SA @ self.ms[:t, :].T).T     # [t, 2^M]
        gs = beta * (self.SA @ self.ms[t0:t, :].T).T   # was [:t], now [t0:t]

        if self.alpha == 0:
            # Deterministic: just product of tanh values
            tt_all = torch.tanh(gt).unsqueeze(0) * torch.tanh(gs)  # [t, 2^M]
        else:
            # Gaussian-correlated fields:
            #   var1  = Var(h_t), var2 = Var(h_s), cov12 = Cov(h_t, h_s)
            var1 = (beta**2) * self.alpha * self.R_mat[t, t]  # scalar
            # var2 = (beta**2) * self.alpha * torch.diagonal(self.R_mat[:t, :t])  # [t]
            # cov12 = (beta**2) * self.alpha * self.R_mat[t, :t]  # [t]
            var2  = (beta**2) * self.alpha * torch.diagonal(self.R_mat[t0:t, t0:t])
            cov12 = (beta**2) * self.alpha * self.R_mat[t, t0:t]   # was [:t], now [t0:t]

            tt_all = gaussian_expect_2d(
                gt.unsqueeze(0),          # [1, 2^M] broadcast over t
                gs,                       # [t, 2^M]
                var1,                     # scalar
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

        tt_mean = tt_all.mean(dim=1)  # average over configurations -> [t]

        # Store symmetric entries (note the +1 offset in storage indices)
        self.tt_mat[t+1, t0+1 : t+1] = tt_mean
        self.tt_mat[t0+1 : t+1, t+1] = tt_mean
        # self.tt_mat[t + 1, 1 : t + 1] = tt_mean
        # self.tt_mat[1 : t + 1, t + 1] = tt_mean

        # Diagonal: <tanh^2> = t2
        self.tt_mat[t + 1, t + 1] = self.t2s[t + 1]

        # ---------------------------------------------------------------------
        # Update tx and q matrices
        # ---------------------------------------------------------------------
        self.tx_mat[t+1, t0] = self.tt_mat[t+1, t0]   # seed at left edge of window

        for s in range(t0, t+1):                        # was range(0, t+1)
            self.tx_mat[t+1, s+1] = (1-Delta)*self.tx_mat[t+1, s] + Delta*self.tt_mat[t+1, s+1]
            self.tx_mat[s+1, t+1] = (1-Delta)*self.tx_mat[s+1, t] + Delta*self.tt_mat[s+1, t+1]

            self.q_mat[t+1, s+1]  = (1-Delta)*self.q_mat[t, s+1]  + Delta*self.tx_mat[t+1, s+1]
            self.q_mat[s+1, t+1]  = self.q_mat[t+1, s+1]
        self.q_mat[t + 1, t + 1] = 1.0
        
        # self.tx_mat[t + 1, 0] = self.tt_mat[t + 1, 0]  # depends on x_0 convention

        # for s in range(0, t + 1):
        #     self.tx_mat[t + 1, s + 1] = (1 - Delta) * self.tx_mat[t + 1, s] + Delta * self.tt_mat[t + 1, s + 1]
        #     self.tx_mat[s + 1, t + 1] = (1 - Delta) * self.tx_mat[s + 1, t] + Delta * self.tt_mat[s + 1, t + 1]

        #     self.q_mat[t + 1, s + 1] = (1 - Delta) * self.q_mat[t, s + 1] + Delta * self.tx_mat[t + 1, s + 1]
        #     self.q_mat[s + 1, t + 1] = self.q_mat[t + 1, s + 1]

        # self.q_mat[t + 1, t + 1] = 1.0

        # The xt recursion is intentionally disabled
        # self.xt_mat[0, t+1] = self.tt_mat[0, t+1]
        # for s in range(0, t+1):
        #     self.xt_mat[t+1, s+1] = (1 - Delta) * self.xt_mat[t, s+1] + Delta * self.tt_mat[t+1, s+1]
        #     self.xt_mat[s+1, t+1] = (1 - Delta) * self.xt_mat[s, t+1] + Delta * self.tt_mat[s+1, t+1]

        # ---------------------------------------------------------------------
        # Update R on the (t+2)x(t+2) prefix (kept identical algebra/order)
        # ---------------------------------------------------------------------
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

        # Rt = self.R_mat[: t + 1, : t + 1]
        # R_ = self.varrho_mat[: t + 1, : t + 1]
        # c = self.varrho_mat[t + 1, : t + 1]
        # u = self.q_mat[: t + 1, t + 1]
        # qtt = self.q_mat[t + 1, t + 1]

        # x = Rt @ c
        # r = u + R_ @ x
        # rtt = qtt + c @ x

        # self.R_mat[: t + 1, t + 1] = r
        # self.R_mat[t + 1, : t + 1] = r
        # self.R_mat[t + 1, t + 1] = rtt

    @torch.no_grad()
    def run(self) -> None:
        """Run the full simulation for T steps."""
        for t in range(self.T - 1):
            # if (t + 1) % 50 == 0:
                # print(f"Step {t+1}/{self.T-1}")
            self.step(t)

    def plot(self) -> None:
        """Plot the stored trajectories (same figures as original)."""
        time = (torch.arange(self.T, dtype=self.dtype) * self.Delta).cpu().numpy()

        ms_np = self.ms.cpu().numpy()
        t2s_np = self.t2s.cpu().numpy()
        rhos_np = self.varrhos.cpu().numpy()

        # t2
        plt.figure()
        plt.plot(time, t2s_np)
        plt.xlabel("Time")
        plt.ylabel("T2")
        plt.title("T2 Dynamics")

        # effective alpha
        plt.figure()
        plt.plot(time, self.alpha1.cpu().numpy())
        plt.xlabel("Time")
        plt.ylabel(r"$\alpha_{\mathrm{eff}}$")
        plt.title("Effective Alpha Dynamics")

        # rho vs q
        plt.figure()
        plt.plot(time, rhos_np, label=r"$\varrho$")
        plt.plot(time, t2s_np, label=r"$q$")
        plt.xlabel("Time")
        plt.legend()

        # m vector
        plt.figure()
        plt.plot(time, ms_np)
        plt.ylabel(r"$\bm m$", rotation=0)
        plt.xlabel(r"$t$")

        # Phase portrait / trajectory view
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

            # transparent background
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

        # Diagnostics on varrho_mat triangular structure
        A = self.varrho_mat
        print("max on/above diagonal:", torch.triu(A, diagonal=0).abs().max().item())
        print("max strictly below diag:", torch.tril(A, diagonal=-1).abs().max().item())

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

        # plt.figure()
        # plt.imshow(self.xt_mat[:, :].cpu().numpy(), aspect="auto", origin="upper")
        # plt.xlabel(r"$\tau$")
        # plt.ylabel(r"$t$")
        # plt.title(r"$x(t) t(\tau)$")
        # plt.colorbar()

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

        # (sanity check tesdt: the R recursion is equivalent to summing varrho^n q (with appropriate indexing))
        # term = torch.clone(self.q_mat)
        # R = term.cpu().numpy()
        # for n in range(1, 200):
        #     term =  self.varrho_mat @ term @  self.varrho_mat.T
        #     R = R + term.cpu().numpy()

        plt.show()


if __name__ == "__main__":
    alpha = 0.056
    theta = 0.25 * np.pi
    beta = 1 / 0.04
    T=1000
    A0 = rotation_matrix_2D(theta)
    L=2
    # mf = MeanFieldHopfield(L=L, Delta=0.1, A0=A0, alpha=alpha, T=T, beta=beta)
        
    L=4
    eigen_angles = np.array([0.22819907, 1.73024939]) * np.pi
    plane_angles = np.array([0.23693737, 1.29573937]) * np.pi
    beta = 14.7329
    alpha = 0.018
    T=10000

    A0 = soL_from_eigen_angles(L=L, eigen_angles=eigen_angles, plane_angles=plane_angles)
    mf = MeanFieldHopfield(L=L, Delta=0.1, A0=A0, alpha=alpha, T=T, beta=beta)


    print(mf.A)
    mf.run()

    print(f"Effective alpha: {mf.alpha1[-1].item():.4f}")
    mf.plot()