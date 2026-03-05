#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
from matplotlib import pyplot as plt
from numba import njit

from rotation_matrices import rotation_matrix_2D, soL_from_eigen_angles, random_soL

plt.rc('text', usetex=True)
plt.rc('font', size=22, family='serif', serif=['latin modern roman'])
plt.rc('legend', fontsize=20)
plt.rc('text.latex', preamble=r'\usepackage{amsmath,bm}')

# Example usage:
# A, p = random_so4()
# print(p)
# print("orthogonal:", np.allclose(A.T @ A, np.eye(4)))
# print("det:", np.linalg.det(A))


# ----------------------------
# Top-level runner
def run_spin_simulation(
    N: int = 10_000,
    T: int = 40,
    L: int = 2,
    beta: float = 2.0,
    alpha: float = 0.0,
    Delta: float = 1.0,
    A0: np.ndarray | None = None,
    ncycles: int | None = None,
    seed: int | None = 0,
    m1_init: np.ndarray | None = None,
    s_init: np.ndarray | None = None,
    entropy_production: bool = False,
    plot: bool = True,
    mem: int = 20,
    verbose: bool = True,
    DTYPE=np.float64,
):
    """
    Runs the spin simulation with:
      - patterns arranged in cycles of variable phase shifts (length L=2)
      - only keeps the full overlap history for the first 10 patterns.
    """
    if seed is not None:
        np.random.seed(seed)

    # Decide number of cycles and patterns
    ncycles = int(1 + N * alpha / L) if ncycles is None else ncycles
    M = L * ncycles
    alpha_eff = M / N

    if verbose:
        print(f"[spin-sim] N={N} T={T}")
        print(f"  cycle length L={L}")
        print(f"  ncycles={ncycles}, M={M}, alpha(target)={alpha}, alpha(eff)={alpha_eff:.4g}")
        print(f"  beta={beta} Delta={Delta}")

    # External field
    H = np.zeros(N, dtype=DTYPE)

    # Stored patterns (±1)
    xis = (np.random.randint(0, 2, (M, N)) * 2 - 1).astype(DTYPE)

    xisA = np.empty_like(xis)

    
    
    if L==2:
    # if False:
        # For L=2, we can just use simple 2D rotations for the cycles
        As = [rotation_matrix_2D(np.random.rand() * 2 * np.pi) for _ in range(ncycles)]
        if A0 is None:
            A0 = rotation_matrix_2D(0.25 * np.pi)
        else:
            A0 = A0.copy()
        As[0] = A0
    else:
        rng = np.random.default_rng(0)
        As = [random_soL(L, rng=rng)[0] for _ in range(ncycles)]
        # As = [rotation_matrix_2D((np.random.rand() * 2 - 1)* np.pi) for _ in range(ncycles)]
        if A0 is None:
            A0, _ = random_soL(L, eigen_angles=0.25 * np.pi * np.ones(L // 2), plane_angles= [] , rng=rng)
        else:
            A0 = A0.copy()

        As[0] =  A0

    if verbose:
        print("matrices:")
        for A in As:
            print(A)

    # Decompose each 4-pattern cycle into "shifted" parts
    for c in range(ncycles):
        i0 = c * L
        i1 = i0 + L
        Xi_block = xis[i0:i1, :]        # shape (L, N)
        A = As[c]                       # shape (L, L)
        xisA[i0:i1, :] = A.T @ Xi_block # also (L, N)

    # Binary indices for m1_init grouping (ONLY first cycle of length L)
    inds = 2**np.arange(L, dtype=DTYPE)[::-1]

    # ----------------------------
    # Initial state s from m1_init
    # ----------------------------
    if s_init is not None:
        s = s_init.copy().astype(DTYPE)
    elif m1_init is not None:
        m1_init = np.asarray(m1_init, dtype=DTYPE)
        if m1_init.shape[0] != 2**L:
            raise ValueError(f"m1_init must have shape (2**L,) = ({2**L},), got {m1_init.shape}")
        s = np.zeros(N, dtype=DTYPE)
        for i in range(N):
            # use only the first cycle patterns for binary coding
            binary_array = (xis[0:L, i] + 1) / 2
            binary_index = int(np.dot(binary_array, inds))
            p_plus = (1 + m1_init[binary_index]) / 2
            s[i] = np.random.choice([1.0, -1.0], p=[p_plus, 1 - p_plus])
    else:
        # default: start aligned with first pattern of the first cycle
        s = xis[0, :].copy()
        if verbose:
            print("[spin-sim] m1_init=None → s = xis[0]")

    # Warm-compile numba kernel with a quick call (tiny T=2)
    _ = _simulation_kernel(s.copy(), H, xis, xisA, 2, beta, Delta, N, mem)

    # Run the full simulation
    m_hist_K, varrho, s, h_final, EP, q_mem, varrho_mem, tt_next, xt_mat, tx_mat = _simulation_kernel(
        s.copy(), H, xis, xisA, T, beta, Delta, N, mem, entropy_production, seed = seed)

    # ms_final: distribution of "local magnetizations" at final time for each pattern-state of first cycle
    inds_full = 2**np.arange(L, dtype=DTYPE)[::-1]
    ms_final = [[] for _ in range(2**L)]
    for i in range(N):
        # again, only first L patterns for binary indexing
        binary_array = (xis[0:L, i] + 1) / 2
        binary_index = int(np.dot(binary_array, inds_full))
        ms_final[binary_index].append(np.tanh(beta * h_final[i]))

    ms_final = [np.array(v) for v in ms_final]

    if verbose:
        varrho_end = beta * np.mean(1.0 - np.tanh(beta * h_final) ** 2)
        if entropy_production:
            print(f"[spin-sim] EP-like={EP:.6g} ; varrho_end={varrho_end:.6g} ; "
                  f"mean(1-m^2)={np.mean(1-np.tanh(beta * h_final)**2):.6g}")
        else:
            print(f"[spin-sim] varrho_end={varrho_end:.6g} ; mean(1-m^2)={np.mean(1-np.tanh(beta * h_final)**2):.6g}")
        
    out = {
        "m_hist": m_hist_K,
        "ms_final": ms_final,
        "varrho": varrho,              # NEW
        "q_mem": q_mem,                # NEW (or None)
        "varrho_mem": varrho_mem,      # NEW (or None)
        "tt_next": tt_next,              # NEW (or None)
        "xt_mat": xt_mat,              # NEW (or None)
        "tx_mat": tx_mat,              # NEW (or None)
        "s_last": s,
        "s": s,
        "EP": EP,
        "H": H,
        "xis": xis,
        "xisA": xisA,                  # optional but useful
        "h_final": h_final,
        "params": dict(
            N=N, T=T, beta=beta, alpha=alpha, alpha_eff=alpha_eff,
            Delta=Delta,
            mem=mem, seed=seed,
            L=L,
            ncycles=ncycles,
            entropy_production=entropy_production,
        ),
    }

    if plot:
        _plot_results(out, beta, alpha, Delta)

    return out


# ----------------------------
# Numba kernel: only keep last h,s and m for first 10 patterns
# ----------------------------
@njit
def _simulation_kernel(s, H, xis, xisA, T, beta, Delta, N, mem, entropy_production=False, seed=0):

    DTYPE=np.float64

    np.random.seed(seed)
    M = xis.shape[0]
    K = min(50, M)  # number of patterns for which we keep full history

    EP = 0.0 if entropy_production else None

    # work arrays
    h = np.zeros(N, dtype=DTYPE)

    std_last = 0.0

    # overlaps history for first K patterns only
    m_hist_K = np.zeros((K, T), dtype=DTYPE)
    varrho = np.zeros(T, dtype=DTYPE)

    invN = np.float64(1.0 / N)
    m = (xis @ s) * invN
    for k in range(K):
        m_hist_K[k, 0] = m[k]

    # memory-window buffers (filled only near the end)
    if mem is not None:
        snext_mem = np.zeros((mem, N), dtype=DTYPE)
        s_mem = np.zeros((mem, N), dtype=DTYPE)
        s1_mem = np.zeros((mem, N), dtype=DTYPE)
        ms_mem = np.zeros((mem, N), dtype=DTYPE)
        inds_mem = np.zeros((mem, N), dtype=DTYPE)
        q_mem = np.eye(mem, dtype=DTYPE)
        varrho_mem = np.zeros((mem, mem), dtype=DTYPE)
        tt_next = np.zeros((mem, mem), dtype=DTYPE)  # update self-correlation
        xt_mat = np.zeros((mem, mem), dtype=DTYPE)  # update spin-update correlation
        tx_mat = np.zeros((mem, mem), dtype=DTYPE)  # update update-spin correlation
    else:
        q_mem = None
        varrho_mem = None
        tt_next = None
        xt_mat = None
        tx_mat = None

    # remember initial configuration for EP term if needed
    s_prev = s.copy()

    varrho_diff = 0.0

    for t in range(0, T - 1):
        # local fields: h_i = H_i + sum_nu m_nu * xisA[nu, i]


        # async update mask
        inds = np.random.rand(N) < Delta
        h_inds = H[inds] + (m @ xisA[:,inds])  # (Ninds,)
        ms = np.tanh(beta * h_inds)

        # proposals sampled from ms
        s_new = ((np.random.rand(len(ms)) * 2.0 - 1.0) < ms).astype(DTYPE) * 2.0 - 1.0

        # update spins
        # s_updated = (1.0 - r) * s + r * s_new
        s_updated = s.copy()
        s_updated[inds] = s_new

        r = np.zeros(N, dtype=DTYPE)
        r[inds] = 1.0

        # --- memory window bookkeeping (near the end) ---
        if mem is not None:
            if t >= T - mem:
                # map late-time t to memory index 0..mem-1
                t_next = t - (T - mem) + 1

                # store PRE-update state/field/mask (same convention as your first code)
                snext_mem[t_next, :] = s_updated.copy()
                s_mem[t_next, :] = s.copy()
                ms_mem[t_next, :] = ms.copy()
                inds_mem[t_next, :] = inds.copy()
                # s1_mem[t_next, :] = s_new.copy()  # for varrho_mem later

                # q correlations (kept symmetric)
                for tau in range(t_next):
                    inds_t_tau = inds_mem[t_next, :] * inds_mem[tau, :]
                    inds_t = inds_mem[t_next, :]
                    inds_tau = inds_mem[tau, :]
                    q_mem[t_next, tau] = np.mean(snext_mem[t_next, :] * snext_mem[tau, :])
                    q_mem[tau, t_next] = q_mem[t_next, tau]
                    # tt_next[t_next, tau] = np.mean( ms_mem[t_next, :] * np.tanh(beta * h_mem[tau, :]) )
                    tt_next[t_next, tau] = np.mean(snext_mem[t_next, inds_t_tau]  * snext_mem[tau, inds_t_tau])
                    tt_next[tau, t_next] = tt_next[t_next, tau]
                    xt_mat[t_next, tau] = np.mean(snext_mem[t_next, inds_tau] * snext_mem[tau, inds_tau])
                    xt_mat[tau, t_next] = np.mean(snext_mem[tau, inds_t] * snext_mem[t_next, inds_t])
                    tx_mat[t_next, tau] = np.mean(snext_mem[t_next, inds_t]  * snext_mem[tau, inds_t])
                    tx_mat[tau, t_next] = np.mean(snext_mem[tau, inds_tau]  * snext_mem[t_next, inds_tau])

                # varrho_mem (same approximations you used before)
                if t_next > 0:
                    inds_t = inds_mem[t_next, :]
                    varrho_mem[t_next, t_next - 1] = beta * np.mean( snext_mem[t_next, inds_t] *
                            (snext_mem[t_next, inds_t] - ms_mem[t_next, inds_t]) )

                if t_next > 1:
                    for lag in range(2, t_next):
                        # use stored fields at the earlier time (t_next - lag)
                        inds_lag = inds_mem[t_next - lag, :]
                        varrho_mem[t_next, t_next - lag] = beta * np.mean( snext_mem[t_next, inds_lag] *
                            (snext_mem[t_next - lag, inds_lag] - ms_mem[t_next - lag, inds_lag]) )

                        
        # commit update
        s = s_updated.copy()

        # overlaps at t+1
        m = (xis @ s) * invN
        for k in range(K):
            m_hist_K[k, t + 1] = m[k]

        if entropy_production:
            # forward field for EP term
            hf = H + (m @ xisA)
            # backward field is just current h (before update), and s_prev is initial state
            EP += np.mean((s - s_prev) * (beta * h)) / T \
                - np.log(np.cosh(beta * h)).mean() / T \
                + np.log(np.cosh(beta * hf)).mean()


        # response-like scalar
        varrho[t + 1] =beta * Delta * np.mean(1.0 - ms**2)
        # varrho[t + 1] =beta * np.mean(r*(1.0 - ms**2)) 
        # varrho[t + 1] =beta * np.mean(r*(1.0 - ms * s_updated)) 
        # varrho[t + 1] = beta * np.mean(s_updated * r * (s_updated - ms))

        # varrho_diff += (varrho[t + 1] - varrho_mem[t + 1, t]) / T
        # print(t, varrho[t + 1], varrho_mem[t + 1, t], varrho_diff * T / (1+t))

        std_last = np.std(h)
    
    # print(f"varrho_diff={varrho_diff:.10g}")

    return m_hist_K, varrho, s, h, EP, q_mem, varrho_mem, tt_next, xt_mat, tx_mat



# ----------------------------
# Plotting (adjusted to new output)
# ----------------------------
def _plot_results(out, beta: float, alpha: float, Delta: float = 1.0):
    m_hist = out["m_hist"]
    h_final = out["h_final"]
    varrho = out.get("varrho", None)
    q_mem = out.get("q_mem", None)
    tt_next = out.get("tt_next", None)
    xt_mat = out.get("xt_mat", None)
    tx_mat = out.get("tx_mat", None)
    varrho_mem = out.get("varrho_mem", None)

    plt.figure()
    plt.hist(1.0 - np.tanh(beta * h_final) ** 2, bins=50, density=True)
    plt.ylabel(r'Density $1-m^2$')
    plt.xlabel(r'$1-m^2$')

    plt.figure()
    plt.hist(h_final, bins=50, density=True)
    plt.ylabel(r'Density $h$')
    plt.xlabel(r'$h$')

    plt.figure()
    plt.plot(m_hist.T)
    plt.xlabel(r'$t$')
    plt.ylabel(r'$m_k$ (first K patterns)')
    plt.title('Overlap dynamics (first patterns)')

    if varrho is not None:
        plt.figure()
        plt.plot(varrho)
        plt.xlabel(r'$t$')
        plt.ylabel(r'$\varrho$')
        plt.title(r'Response function $\varrho(t)$')

    if q_mem is not None:

        #plot points for varrho(t-s) = varrho_mem[t,s]
        plt.figure()
        # for ts in range(varrho_mem.shape[0]):
        T_med = varrho_mem.shape[0] // 2
        T = varrho_mem.shape[0]
        decay = (1 - Delta) ** np.arange(T_med)
        varrho_avg = np.zeros(T)
        L=100
        for ts in range(T_med-L, T_med+L):
            varrho_avg[0:T-(ts+1)] += varrho_mem[ts+1:,ts] / varrho_mem[ts+1, ts] / (2*L)

        for ts in range(T_med-L, T_med+L):
            if varrho_mem[ts+1, ts] > np.max(varrho_mem[T_med-L:T_med+L,:])*0.7:
                plt.plot(varrho_mem[ts+1:,ts] / varrho_mem[ts+1, ts],':')

            # sub_diag = np.diagonal(varrho_mem, offset=-ts)
            # plt.plot(ts * np.ones_like(sub_diag), sub_diag)
        plt.plot(varrho_avg, 'r-')
        plt.plot(decay, 'k--')
        plt.xlabel(r'lag $t-s$')
        plt.ylabel(r'$\varrho(t-s)$')
        plt.title(r'Response function $\varrho(t-s)$ from memory window')

        plt.figure()
        plt.imshow(q_mem, cmap='viridis', aspect='auto', origin='upper')
        plt.colorbar()
        plt.title(r'$q(t,s) = \langle x(t)x(s) \rangle$')

        plt.figure()
        plt.hist(q_mem.flatten(), bins=50)
        plt.xlabel(r'$q$')
        plt.title(r'Histogram of $q(t,s)$ values')

        plt.figure()
        plt.imshow(tt_next, cmap='viridis', aspect='auto', origin='upper')
        plt.colorbar()
        plt.title(r'$\langle \tanh(\beta h(t)) \tanh(\beta h(s)) \rangle$')

        plt.figure()
        plt.imshow(xt_mat, cmap='viridis', aspect='auto', origin='upper')
        plt.colorbar()
        plt.title(r'$\langle x(t) \tanh(\beta h(s)) \rangle$')

        plt.figure()
        plt.imshow(tx_mat, cmap='viridis', aspect='auto', origin='upper')
        plt.colorbar()
        plt.title(r'$\langle \tanh(\beta h(t)) x(s) \rangle$')

        plt.figure()
        plt.imshow(tx_mat.T, cmap='viridis', aspect='auto', origin='upper')
        plt.colorbar()
        plt.title(r'$\langle s(s) \tanh(\beta h(t)) \rangle$ (transposed)')


        # diff_q = np.zeros_like(q_mem)
        # for i in range(1, q_mem.shape[0]):
        #     for j in range(0,i):
        #         diff_q[i, j] = (q_mem[i, j] - q_mem[i - 1, j])

        # plt.figure()
        # plt.imshow(diff_q, cmap='viridis', aspect='auto', origin='upper')
        # plt.colorbar()
        # plt.title(r'Difference matrix $\Delta q$ (memory window)')  

        plt.figure()
        plt.imshow(varrho_mem, cmap='viridis', aspect='auto', origin='upper')
        plt.colorbar()
        plt.title(r'$\varrho$ (memory window)')



        term = q_mem.copy()
        # # term = np.eye(q_mem.shape[0])
        R = term.copy()
        for n in range(100):
            term = varrho_mem @ term @ varrho_mem.T
            R += term
        plt.figure()
        plt.imshow(term, cmap='viridis', aspect='auto', origin='upper')
        plt.colorbar()
        plt.title(r'$\varrho^{%d}$' % n)

        plt.figure()
        plt.imshow(R, cmap='viridis', aspect='auto', origin='upper')
        plt.colorbar()
        plt.title(r'Resulting $R = \sum_{n=0}^{100} \varrho^{n} q (\varrho^T)^{n}$')

        plt.figure()
        plt.plot(np.diag(R)*alpha)
        plt.xlabel(r'$t$')
        plt.ylabel(r'$\alpha_{\mathrm{eff}}$')
        plt.title(r'Effective $\alpha$ dynamics')

        print(np.max(varrho_mem), np.min(varrho_mem))
        print(np.max(varrho), np.min(varrho))
        # plt.figure()
        # plt.imshow(varrho_mem @ q_mem @ varrho_mem.T, cmap='viridis', aspect='auto', origin='upper')
        # plt.colorbar()
        # plt.title(r'$\varrho q \varrho^T$')

        # plt.figure()
        # plt.imshow(varrho_mem @ varrho_mem @ q_mem @ varrho_mem.T @ varrho_mem.T, cmap='viridis', aspect='auto', origin='upper')
        # plt.colorbar()
        # plt.title(r'$\varrho^2 q (\varrho^T)^2$')

        # plt.figure()
        # plt.imshow(varrho_mem @ varrho_mem @ varrho_mem @ q_mem @ varrho_mem.T @ varrho_mem.T @ varrho_mem.T,
        #            cmap='viridis', aspect='auto')
        # plt.colorbar()
        # plt.title(r'$\varrho^3 q (\varrho^T)^3$')
        
        # plt.figure()
        # plt.imshow(varrho_mem @ varrho_mem @ varrho_mem @ varrho_mem @ q_mem @ varrho_mem.T @ varrho_mem.T @ varrho_mem.T @ varrho_mem.T,
        #            cmap='viridis', aspect='auto')
        # plt.colorbar()
        # plt.title(r'$\varrho^4 q (\varrho^T)^4$')

        # # 1D Fourier transform using last row (Toeplitz-ish diagnostic)
        # rho_lags = varrho_mem[-1, ::-1]
        # q_lags = q_mem[-1, ::-1]
        # varrho_ft = np.fft.fft(rho_lags)
        # q_ft = np.fft.fft(q_lags)

        # plt.figure()
        # plt.plot(np.abs(varrho_ft), label=r'$|\hat{\varrho}|$')
        # plt.plot(np.abs(q_ft), label=r'$|\hat{q}|$')
        # plt.plot(q_ft / np.abs(1 - varrho_ft) ** 2, label=r'$q/|1-\hat{\varrho}|^{2}$')
        # plt.legend()

        # lam = np.fft.fft(rho_lags)
        # spec_radius = np.max(np.abs(lam))
        # print("spectral radius (rho):", spec_radius)

    plt.tight_layout()
    plt.show()


# ----------------------------
# Example usage
# ----------------------------
if __name__ == "__main__":
    N = 50_000
    alpha = 0.056
    theta = 0.25 * np.pi
    beta = 1/0.04
    T = 1000

    A0 = rotation_matrix_2D(theta)

    L = 2
    m1_init = np.zeros(2**L)
    m1_init[:2] = -1
    m1_init[2:] = 1

    out = run_spin_simulation(
        N=N,
        T=T,
        L=L,
        beta=beta,#1.82,
        A0=A0,
        alpha=alpha,
        # ncycles=1,
        Delta=0.1,
        # m1_init=m1_init,   # or None to start exactly at xis[0]
        plot=True,
        mem=None,
        verbose=True,
        entropy_production=False,
        seed = 42
    )
