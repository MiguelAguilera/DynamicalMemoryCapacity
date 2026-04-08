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
    Au: np.ndarray | None = None,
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
      - only keeps the full overlap history for the first 50 patterns.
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

    if L == 2:
        if Au is None:
            As = [rotation_matrix_2D(np.random.rand() * 2 * np.pi) for _ in range(ncycles)]
        else:
            As = [Au.copy() for _ in range(ncycles)]
        if A0 is None:
            A0 = rotation_matrix_2D(0.25 * np.pi)
        else:
            A0 = A0.copy()
        As[0] = A0
    else:
        rng = np.random.default_rng(0)
        if Au is None:
            As = [random_soL(L, rng=rng)[0] for _ in range(ncycles)]
        else:
            As = [Au.copy() for _ in range(ncycles)]
        if A0 is None:
            A0, _ = random_soL(L, eigen_angles=0.25 * np.pi * np.ones(L // 2), plane_angles=[], rng=rng)
        else:
            A0 = A0.copy()
        As[0] = A0

    if verbose:
        print("matrices:")
        for A in As:
            print(A)

    # Decompose each L-pattern cycle into "shifted" parts
    for c in range(ncycles):
        i0 = c * L
        i1 = i0 + L
        Xi_block = xis[i0:i1, :]         # shape (L, N)
        A = As[c]                         # shape (L, L)
        xisA[i0:i1, :] = A.T @ Xi_block  # shape (L, N)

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
            binary_array = (xis[0:L, i] + 1) / 2
            binary_index = int(np.dot(binary_array, inds))
            p_plus = (1 + m1_init[binary_index]) / 2
            s[i] = np.random.choice([1.0, -1.0], p=[p_plus, 1 - p_plus])
    else:
        s = xis[0, :].copy()
        if verbose:
            print("[spin-sim] m1_init=None → s = xis[0]")

    # Warm-compile numba kernel with a quick call (tiny T=2, mem=2)
    _ = _simulation_kernel(s.copy(), H, xis, xisA, 2, beta, Delta, N, 2)

    # Run the full simulation
    m_hist_K, varrho, s, h_final, EP, q_mem, varrho_mem, tt_next, xt_mat, tx_mat = _simulation_kernel(
        s.copy(), H, xis, xisA, T, beta, Delta, N, mem, entropy_production, seed=seed)

    # ms_final: distribution of "local magnetizations" at final time for each pattern-state of first cycle
    inds_full = 2**np.arange(L, dtype=DTYPE)[::-1]
    ms_final = [[] for _ in range(2**L)]
    for i in range(N):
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
        "varrho": varrho,
        "q_mem": q_mem,
        "varrho_mem": varrho_mem,
        "tt_next": tt_next,
        "xt_mat": xt_mat,
        "tx_mat": tx_mat,
        "s_last": s,
        "s": s,
        "EP": EP,
        "H": H,
        "xis": xis,
        "xisA": xisA,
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
# Numba kernel
# ----------------------------
@njit
def _simulation_kernel(s, H, xis, xisA, T, beta, Delta, N, mem, entropy_production=False, seed=0):

    DTYPE = np.float64

    np.random.seed(seed)
    M = xis.shape[0]
    K = min(50, M)

    EP = 0.0 if entropy_production else None

    # overlaps history for first K patterns only
    m_hist_K = np.zeros((K, T), dtype=DTYPE)
    varrho = np.zeros(T, dtype=DTYPE)

    invN = np.float64(1.0 / N)
    m = (xis @ s) * invN
    m_hist_K[:, 0] = m[:K]

    # memory-window buffers (filled only near the end)
    if mem is not None:
        snext_mem = np.zeros((mem, N), dtype=DTYPE)
        s_mem     = np.zeros((mem, N), dtype=DTYPE)
        ms_mem    = np.zeros((mem, N), dtype=DTYPE)  # full-N tanh(beta*h), stored only in mem window
        inds_mem  = np.zeros((mem, N), dtype=DTYPE)  # float update mask (0/1)
        q_mem        = np.eye(mem, dtype=DTYPE)
        varrho_mem   = np.zeros((mem, mem), dtype=DTYPE)
        tt_next      = np.zeros((mem, mem), dtype=DTYPE)
        xt_mat       = np.zeros((mem, mem), dtype=DTYPE)
        tx_mat       = np.zeros((mem, mem), dtype=DTYPE)
    else:
        q_mem = None
        varrho_mem = None
        tt_next = None
        xt_mat = None
        tx_mat = None

    s_prev = s.copy()


    for t in range(0, T - 1):

        # --- sparse async update (performance path) ---

        inds = np.random.rand(N) < Delta          # boolean, shape (N,)
        h_inds = H[inds] + (m @ xisA[:, inds])   # shape (N_updated,)

        # inds_int = np.where(inds)[0]          # integer indices, numba-safe
        # # Self-coupling subtraction
        # J_diag = np.zeros(len(inds_int), dtype=DTYPE)
        # for k in range(M):
        #     J_diag += xis[k, inds_int] * xisA[k, inds_int]
        # J_diag /= N
        # h_inds = H[inds] + (m @ xisA[:, inds]) - J_diag * s[inds]

        ms_inds = np.tanh(beta * h_inds)

        s_new = ((np.random.rand(len(ms_inds)) * 2.0 - 1.0) < ms_inds).astype(DTYPE) * 2.0 - 1.0
        s_updated = s.copy()
        s_updated[inds] = s_new

        # float update mask for memory bookkeeping
        r = np.zeros(N, dtype=DTYPE)
        r[inds] = 1.0

        # --- memory window bookkeeping (last `mem` steps only) ---
        if mem is not None:
            if t >= T - mem:
                t_next = t - (T - mem) + 1

                # compute full-N field only here (mem times total — cheap)
                h_full  = H + (m @ xisA)
                ms_full = np.tanh(beta * h_full)

                snext_mem[t_next, :] = s_updated
                s_mem[t_next, :]     = s
                ms_mem[t_next, :]    = ms_full   # (N,) ✓
                inds_mem[t_next, :]  = r          # float mask (N,) ✓

                # q and cross-correlations — all full-N weighted sums, no fancy indexing
                for tau in range(t_next):
                    r_t   = inds_mem[t_next, :]
                    r_tau = inds_mem[tau, :]
                    r_tt  = r_t * r_tau           # intersection mask

                    n_t   = max(np.sum(r_t),   1.0)
                    n_tau = max(np.sum(r_tau), 1.0)
                    n_tt  = max(np.sum(r_tt),  1.0)

                    # q(t,s) = <x(t) x(s)> unconditional
                    q_val = np.mean(snext_mem[t_next, :] * snext_mem[tau, :])
                    q_mem[t_next, tau] = q_val
                    q_mem[tau, t_next] = q_val

                    # tt_next: conditional on both updated
                    tt_next[t_next, tau] = np.sum(snext_mem[t_next, :] * snext_mem[tau, :] * r_tt) / n_tt
                    tt_next[tau, t_next] = tt_next[t_next, tau]

                    # xt_mat[t,tau] = <x(t) x(tau)> conditional on tau updated
                    xt_mat[t_next, tau] = np.sum(snext_mem[t_next, :] * snext_mem[tau, :] * r_tau) / n_tau
                    xt_mat[tau, t_next] = np.sum(snext_mem[tau, :] * snext_mem[t_next, :] * r_t)   / n_t

                    # tx_mat[t,tau] = <x(t) x(tau)> conditional on t updated
                    tx_mat[t_next, tau] = np.sum(snext_mem[t_next, :] * snext_mem[tau, :] * r_t)   / n_t
                    tx_mat[tau, t_next] = np.sum(snext_mem[tau, :] * snext_mem[t_next, :] * r_tau) / n_tau

                # varrho_mem: response function estimates
                if t_next > 0:
                    r_t = inds_mem[t_next, :]
                    n_t = max(np.sum(r_t), 1.0)
                    varrho_mem[t_next, t_next - 1] = beta * Delta * np.sum(
                        snext_mem[t_next, :] * (snext_mem[t_next, :] - ms_mem[t_next, :]) * r_t
                    ) / n_t

                if t_next > 1:
                    for lag in range(2, t_next):
                        r_lag = inds_mem[t_next - lag, :]
                        n_lag = max(np.sum(r_lag), 1.0)
                        varrho_mem[t_next, t_next - lag] = beta * Delta * np.sum(
                            snext_mem[t_next, :] * (snext_mem[t_next - lag, :] - ms_mem[t_next - lag, :]) * r_lag
                        ) / n_lag

        # commit update
        s = s_updated.copy()

        # overlaps at t+1
        m = (xis @ s) * invN
        m_hist_K[:, t + 1] = m[:K]

        if entropy_production:
            hf = H + (m @ xisA)
            h  = H + (m @ xisA)   # reuse name for backward field (same here)
            EP += np.mean((s - s_prev) * (beta * h)) / T \
                - np.log(np.cosh(beta * h)).mean() / T \
                + np.log(np.cosh(beta * hf)).mean()

        # response scalar (uses sparse ms_inds — no extra cost)
        varrho[t + 1] = beta * Delta * np.mean(1.0 - ms_inds**2)

    # compute h_final once after the loop
    h_last = H + (m @ xisA)

    return m_hist_K, varrho, s, h_last, EP, q_mem, varrho_mem, tt_next, xt_mat, tx_mat


# ----------------------------
# Plotting
# ----------------------------
def _plot_results(out, beta: float, alpha: float, Delta: float = 1.0):
    m_hist     = out["m_hist"]
    h_final    = out["h_final"]
    varrho     = out.get("varrho", None)
    q_mem      = out.get("q_mem", None)
    tt_next    = out.get("tt_next", None)
    xt_mat     = out.get("xt_mat", None)
    tx_mat     = out.get("tx_mat", None)
    varrho_mem = out.get("varrho_mem", None)

    plt.figure()
    plt.hist(1.0 - np.tanh(beta * h_final) ** 2, bins=50, density=True)
    plt.ylabel(r'Density $1-m^2$')
    plt.xlabel(r'$1-m^2$')

    plt.figure()
    plt.hist(h_final, bins=50, density=True)
    x_gauss  = np.linspace(np.min(h_final), np.max(h_final), 200)
    std_gauss = np.std(h_final)
    plt.plot(x_gauss, 1 / (std_gauss * np.sqrt(2 * np.pi)) * np.exp(-x_gauss**2 / (2 * std_gauss**2)),
             'r--', label='Gaussian fit')
    plt.legend()
    plt.ylabel(r'Density $h$')
    plt.xlabel(r'$h$')

    plt.figure()
    plt.plot(m_hist.T)
    plt.xlabel(r'$t$')
    plt.title('Overlap dynamics (first patterns)')

    # first L patterns only
    plt.figure()
    plt.plot(m_hist[:2, :].T)
    plt.ylabel(r"$\bm m$", rotation=0); plt.xlabel(r"$t$")

    plt.figure()
    plt.plot(m_hist.T)
    plt.ylabel(r"$\bm m$", rotation=0); plt.xlabel(r"$t$")

    if varrho is not None:
        plt.figure()
        plt.plot(varrho)
        plt.xlabel(r'$t$')
        plt.ylabel(r'$\varrho$')
        plt.title(r'Response function $\varrho(t)$')

    if q_mem is not None:
        plt.figure()
        T_mem  = varrho_mem.shape[0]
        T_med  = T_mem // 2
        decay  = (1 - Delta) ** np.arange(T_med)
        varrho_avg = np.zeros(T_mem)
        L = min(100, T_med - 1)
        for ts in range(T_med - L, T_med + L):
            if varrho_mem[ts + 1, ts] != 0:
                varrho_avg[0:T_mem - (ts + 1)] += varrho_mem[ts + 1:, ts] / varrho_mem[ts + 1, ts] / (2 * L)

        for ts in range(T_med - L, T_med + L):
            if varrho_mem[ts + 1, ts] > np.max(varrho_mem[T_med - L:T_med + L, :]) * 0.7:
                plt.plot(varrho_mem[ts + 1:, ts] / varrho_mem[ts + 1, ts], ':')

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

        plt.figure()
        plt.imshow(varrho_mem, cmap='viridis', aspect='auto', origin='upper')
        plt.colorbar()
        plt.title(r'$\varrho$ (memory window)')

        term = q_mem.copy()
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
        plt.plot(np.diag(R) * alpha)
        plt.xlabel(r'$t$')
        plt.ylabel(r'$\alpha_{\mathrm{eff}}$')
        plt.title(r'Effective $\alpha$ dynamics')

        print(np.max(varrho_mem), np.min(varrho_mem))
        print(np.max(varrho),     np.min(varrho))

    plt.tight_layout()
    plt.show()


# ----------------------------
# Example usage
# ----------------------------
if __name__ == "__main__":
    N     = 50_00
    theta = 0.25 * np.pi
    beta  = 1 / 0.04
    alpha = 0.035
    Delta = 0.1
    T     = 5000

    A0 = rotation_matrix_2D(theta)
    Au = rotation_matrix_2D(theta)

    L = 2
    m1_init = np.zeros(2**L)
    m1_init[:2] = -1
    m1_init[2:]  =  1

    out = run_spin_simulation(
        N=N,
        T=T,
        L=L,
        beta=beta,
        A0=A0,
        Au=Au,
        alpha=alpha,
        Delta=Delta,
        plot=True,
        mem=400,
        verbose=True,
        entropy_production=False,
        seed=42,
    )