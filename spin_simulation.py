#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Bit-packed + sparse-update Hopfield-like spin simulation

Main changes vs your original:
1) Only compute local fields for spins that are actually updated (Bernoulli mask with prob Delta).
2) Store patterns and spins as packed bits (uint64), compute overlap updates using bitwise AND + popcount.
3) Avoid building xisA entirely: use h_i = H_i + sum_c (A_c m_c) · xi_c(i), where xi_c(i) are the L patterns in cycle c.

Notes / limitations (kept simple for speed):
- mem window bookkeeping is not implemented here (mem must be None).
- entropy_production is not implemented here (entropy_production must be False).

This is aimed at regimes like N=50k, L=2, Delta<1, and alpha up to ~0.3.
"""

import numpy as np
from matplotlib import pyplot as plt
from numba import njit

from rotation_matrices import rotation_matrix_2D, random_soL

plt.rc("text", usetex=True)
plt.rc("font", size=22, family="serif", serif=["latin modern roman"])
plt.rc("legend", fontsize=20)
plt.rc("text.latex", preamble=r"\usepackage{amsmath,bm}")


# ----------------------------
# Bit utilities
# ----------------------------

@njit(inline="always")
def popcount64(x):
    # Numba-safe popcount for uint64 (Hacker's Delight)
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(inline="always")
def get_bit(mat_bits, row, i):
    # bit=1 corresponds to +1; bit=0 corresponds to -1
    w = i >> 6
    b = i & 63
    return (mat_bits[row, w] >> np.uint64(b)) & np.uint64(1)


@njit(inline="always")
def set_bit(arr_bits, i):
    w = i >> 6
    b = i & 63
    arr_bits[w] |= (np.uint64(1) << np.uint64(b))


@njit(inline="always")
def write_spin_bit(s_bits, i, bit01):
    w = i >> 6
    b = i & 63
    mask = (np.uint64(1) << np.uint64(b))
    if bit01 == 1:
        s_bits[w] |= mask
    else:
        s_bits[w] &= ~mask


def make_random_patterns_bits(M, N, seed=0):
    """Create M random patterns of length N packed as uint64 words (bit=1 -> +1, bit=0 -> -1)."""
    rng = np.random.default_rng(seed)
    W = (N + 63) // 64
    xis_bits = rng.integers(0, np.iinfo(np.uint64).max, size=(M, W), dtype=np.uint64)

    # mask unused bits in last word
    rem = N & 63
    if rem != 0:
        mask = (np.uint64(1) << np.uint64(rem)) - np.uint64(1)
        xis_bits[:, -1] &= mask
    return xis_bits


def spins_bits_to_pm1(s_bits, N, dtype=np.float32):
    s = np.empty(N, dtype=dtype)
    for i in range(N):
        w = i >> 6
        b = i & 63
        bit = (s_bits[w] >> np.uint64(b)) & np.uint64(1)
        s[i] = 1.0 if bit == 1 else -1.0
    return s


# ----------------------------
# Numba kernel: sparse spin updates + bit overlap updates
# ----------------------------

@njit(cache=True, fastmath=True)
def _simulation_kernel_bits_sparse(
    s_bits, H, xis_bits, As, T, beta, Delta, N, L, seed=0
):
    """
    Inputs
    - s_bits: uint64[W]
    - H: float32[N]
    - xis_bits: uint64[M, W] (M = L*ncycles)
    - As: float32[ncycles, L, L]
    """
    np.random.seed(seed)

    beta  = np.float32(beta)
    Delta = np.float32(Delta)
    invN  = np.float32(1.0) / np.float32(N)

    M = xis_bits.shape[0]
    W = xis_bits.shape[1]
    ncycles = M // L
    K = min(50, M)

    # Initial overlaps via Hamming distance:
    # m_nu = (1/N) sum_i xi_i s_i = (N - 2*Hamming(xi, s))/N in bit encoding
    m = np.empty(M, dtype=np.float32)
    for nu in range(M):
        dist = 0
        for w in range(W):
            dist += popcount64(xis_bits[nu, w] ^ s_bits[w])
        m[nu] = (np.float32(N) - np.float32(2.0) * np.float32(dist)) * invN

    m_hist_K = np.zeros((K, T), dtype=np.float32)
    varrho   = np.zeros(T, dtype=np.float32)

    for k in range(K):
        m_hist_K[k, 0] = m[k]

    # Work arrays
    w_cycle = np.zeros((ncycles, L), dtype=np.float32)     # w_cycle[c,:] = A_c @ m_c
    # Optional micro-optimization for L=2: precompute 4 contributions per cycle
    contrib4 = np.zeros((ncycles, 4), dtype=np.float32)    # only used if L==2

    mask_up = np.zeros(W, dtype=np.uint64)  # flips -1 -> +1
    mask_dn = np.zeros(W, dtype=np.uint64)  # flips +1 -> -1

    # Pre-allocated arrays for mask popcounts (per word)
    mu_pc = np.empty(W, dtype=np.int32)
    md_pc = np.empty(W, dtype=np.int32)

    for t in range(T - 1):

        # w_cycle[c,:] = As[c] @ m_c
        for c in range(ncycles):
            base = c * L
            for a in range(L):
                acc = np.float32(0.0)
                for b in range(L):
                    acc += np.float32(As[c, a, b]) * m[base + b]
                w_cycle[c, a] = acc

        # If L==2, precompute the 4 possible contributions per cycle:
        # bits (b0,b1) mapped to idx = (b0<<1)|b1:
        # 00: -w0 - w1
        # 01: -w0 + w1
        # 10:  w0 - w1
        # 11:  w0 + w1
        if L == 2:
            for c in range(ncycles):
                w0 = w_cycle[c, 0]
                w1 = w_cycle[c, 1]
                contrib4[c, 0] = -w0 - w1
                contrib4[c, 1] = -w0 + w1
                contrib4[c, 2] =  w0 - w1
                contrib4[c, 3] =  w0 + w1

        # reset flip masks
        for w in range(W):
            mask_up[w] = np.uint64(0)
            mask_dn[w] = np.uint64(0)

        # varrho accumulator over updated spins only (then scaled by 1/N)
        sum_1m2_updated = np.float32(0.0)

        # --- sparse updates: only compute h_i for updated spins ---
        for i in range(N):
            if np.random.random() < Delta:
                hi = np.float32(H[i])

                if L == 2:
                    # sum over cycles with 2-bit index
                    for c in range(ncycles):
                        base = c * 2
                        w = i >> 6
                        b = i & 63
                        b0 = int((xis_bits[base + 0, w] >> np.uint64(b)) & np.uint64(1))
                        b1 = int((xis_bits[base + 1, w] >> np.uint64(b)) & np.uint64(1))
                        idx = (b0 << 1) | b1
                        hi += contrib4[c, idx]
                else:
                    # general L (slower): hi += sum_a w_cycle[c,a] * xi_{c,a}(i)
                    for c in range(ncycles):
                        base = c * L
                        for a in range(L):
                            bit = get_bit(xis_bits, base + a, i)
                            xi = np.float32(1.0) if bit == 1 else np.float32(-1.0)
                            hi += w_cycle[c, a] * xi

                ms = np.float32(np.tanh(beta * hi))
                sum_1m2_updated += (np.float32(1.0) - ms * ms)

                # sample new spin
                p_plus = np.float32(0.5) * (np.float32(1.0) + ms)
                new_bit = 1 if (np.random.random() < p_plus) else 0

                # old spin
                widx = i >> 6
                bidx = i & 63
                old_bit = int((s_bits[widx] >> np.uint64(bidx)) & np.uint64(1))

                if new_bit != old_bit:
                    # record flip in appropriate mask
                    if old_bit == 0 and new_bit == 1:
                        set_bit(mask_up, i)
                    else:
                        set_bit(mask_dn, i)

                    # write new spin
                    write_spin_bit(s_bits, i, new_bit)

        # varrho(t+1) = beta * mean_i [ r_i * (1 - tanh(beta h_i)^2) ]
        # We only summed over updated spins, so sum_1m2_updated / N already includes r factor in expectation.
        varrho[t + 1] = beta * (sum_1m2_updated * invN)

        # Precompute popcount of masks per word (used for all patterns)
        for w in range(W):
            mu_pc[w] = popcount64(mask_up[w])
            md_pc[w] = popcount64(mask_dn[w])

        # --- incremental overlap update using AND+popcount (all patterns, all words) ---
        # Δm_nu = (2/N) * ( sum_{i in up} ξ_{nu,i} - sum_{i in down} ξ_{nu,i} )
        # sum_{i in subset} ξ = 2*popcount(pattern & mask) - popcount(mask)
        scale = np.float32(2.0) * invN
        for nu in range(M):
            sum_up = 0
            sum_dn = 0
            for w in range(W):
                mu = mask_up[w]
                md = mask_dn[w]
                if mu != 0:
                    sum_up += (popcount64(xis_bits[nu, w] & mu) << 1) - mu_pc[w]
                if md != 0:
                    sum_dn += (popcount64(xis_bits[nu, w] & md) << 1) - md_pc[w]
            m[nu] += scale * np.float32(sum_up - sum_dn)

        # store first K overlaps
        for k in range(K):
            m_hist_K[k, t + 1] = m[k]

    return m_hist_K, varrho, s_bits, m


@njit(cache=True, fastmath=True)
def _compute_h_final_bits(s_bits, H, xis_bits, As, m, N, L):
    """Compute h_i for all spins once at the end (costly but only once)."""
    beta_dummy = np.float32(1.0)
    M = xis_bits.shape[0]
    W = xis_bits.shape[1]
    ncycles = M // L

    w_cycle = np.zeros((ncycles, L), dtype=np.float32)
    contrib4 = np.zeros((ncycles, 4), dtype=np.float32)

    for c in range(ncycles):
        base = c * L
        for a in range(L):
            acc = np.float32(0.0)
            for b in range(L):
                acc += np.float32(As[c, a, b]) * m[base + b]
            w_cycle[c, a] = acc

    if L == 2:
        for c in range(ncycles):
            w0 = w_cycle[c, 0]
            w1 = w_cycle[c, 1]
            contrib4[c, 0] = -w0 - w1
            contrib4[c, 1] = -w0 + w1
            contrib4[c, 2] =  w0 - w1
            contrib4[c, 3] =  w0 + w1

    h = np.empty(N, dtype=np.float32)
    for i in range(N):
        hi = np.float32(H[i])
        if L == 2:
            for c in range(ncycles):
                base = c * 2
                w = i >> 6
                b = i & 63
                b0 = int((xis_bits[base + 0, w] >> np.uint64(b)) & np.uint64(1))
                b1 = int((xis_bits[base + 1, w] >> np.uint64(b)) & np.uint64(1))
                idx = (b0 << 1) | b1
                hi += contrib4[c, idx]
        else:
            for c in range(ncycles):
                base = c * L
                for a in range(L):
                    bit = get_bit(xis_bits, base + a, i)
                    xi = np.float32(1.0) if bit == 1 else np.float32(-1.0)
                    hi += w_cycle[c, a] * xi
        h[i] = hi

    return h


# ----------------------------
# Top-level runner
# ----------------------------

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
    mem: int | None = None,
    verbose: bool = True,
    compute_h_final: bool = True,
):
    if mem is not None:
        raise ValueError("This fast bit/sparse implementation requires mem=None.")
    if entropy_production:
        raise ValueError("Entropy production is not implemented in this fast bit/sparse implementation.")

    if seed is not None:
        np.random.seed(seed)

    # Decide number of cycles and patterns
    ncycles = int(1 + N * alpha / L) if ncycles is None else ncycles
    M = L * ncycles
    alpha_eff = M / N

    if verbose:
        print(f"[spin-sim(bits+sparse)] N={N} T={T} L={L}")
        print(f"  ncycles={ncycles}, M={M}, alpha(target)={alpha}, alpha(eff)={alpha_eff:.4g}")
        print(f"  beta={beta} Delta={Delta}")

    # External field
    H = np.zeros(N, dtype=np.float32)

    # Patterns as bits (M, W)
    xis_bits = make_random_patterns_bits(M, N, seed=seed)

    # Rotation matrices As as ndarray (ncycles, L, L) float32
    As_list = [random_soL(L)[0] for _ in range(ncycles)]
    if A0 is None:
        A0, _ = random_soL(L, eigen_angles=0.25 * np.pi * np.ones(L // 2), plane_angles=[])
    As_list[0] = A0

    As = np.empty((ncycles, L, L), dtype=np.float32)
    for c in range(ncycles):
        As[c, :, :] = As_list[c].astype(np.float32)

    # ----------------------------
    # Initialize spins as bits
    # ----------------------------
    W = (N + 63) // 64

    if s_init is not None:
        s_init = np.asarray(s_init)
        if s_init.shape[0] != N:
            raise ValueError("s_init must have length N.")
        s_bits = np.zeros(W, dtype=np.uint64)
        for i in range(N):
            if s_init[i] > 0:
                set_bit(s_bits, i)

    elif m1_init is None:
        # default: start aligned with first pattern
        s_bits = xis_bits[0].copy()
        if verbose:
            print("[spin-sim(bits+sparse)] m1_init=None and s_init=None -> s = xi_0")

    else:
        # Sample based on first L patterns in cycle 0
        m1_init = np.asarray(m1_init, dtype=np.float32)
        if m1_init.shape[0] != 2**L:
            raise ValueError(f"m1_init must have shape (2**L,) = ({2**L},), got {m1_init.shape}")
        s_bits = np.zeros(W, dtype=np.uint64)

        for i in range(N):
            idx = 0
            for a in range(L):
                idx = (idx << 1) | int(get_bit(xis_bits, a, i))
            p_plus = 0.5 * (1.0 + float(m1_init[idx]))
            if np.random.rand() < p_plus:
                set_bit(s_bits, i)

    # Warm compile (tiny T=2)
    _ = _simulation_kernel_bits_sparse(s_bits.copy(), H, xis_bits, As, 2, beta, Delta, N, L, seed=seed)

    # Run simulation
    m_hist_K, varrho, s_bits_out, m_final = _simulation_kernel_bits_sparse(
        s_bits.copy(), H, xis_bits, As, T, beta, Delta, N, L, seed=seed
    )

    # Compute final fields (optional; this is the only O(MN) piece left, but it's done once)
    if compute_h_final:
        h_final = _compute_h_final_bits(s_bits_out, H, xis_bits, As, m_final, N, L)
    else:
        h_final = None

    # Reconstruct s in ±1 for convenience
    s = spins_bits_to_pm1(s_bits_out, N, dtype=np.float32)

    # ms_final grouping by first cycle (length L)
    ms_final = None
    if h_final is not None:
        ms_final_lists = [[] for _ in range(2**L)]
        for i in range(N):
            idx = 0
            for a in range(L):
                idx = (idx << 1) | int(get_bit(xis_bits, a, i))
            ms_final_lists[idx].append(np.tanh(beta * float(h_final[i])))
        ms_final = [np.array(v, dtype=np.float32) for v in ms_final_lists]

    out = {
        "m_hist": m_hist_K,
        "varrho": varrho,
        "s_bits": s_bits_out,
        "s": s,
        "m_final": m_final,
        "H": H,
        "xis_bits": xis_bits,
        "As": As,
        "h_final": h_final,
        "ms_final": ms_final,
        "EP": None,
        "params": dict(
            N=N, T=T, beta=beta, alpha=alpha, alpha_eff=alpha_eff,
            Delta=Delta, L=L, ncycles=ncycles,
            entropy_production=False, mem=None,
        ),
    }

    if plot:
        _plot_results(out, beta, alpha, Delta)

    return out


# ----------------------------
# Plotting
# ----------------------------

def _plot_results(out, beta: float, alpha: float, Delta: float = 1.0):
    m_hist = out["m_hist"]
    h_final = out["h_final"]
    varrho = out.get("varrho", None)

    if h_final is not None:
        plt.figure()
        plt.hist(1.0 - np.tanh(beta * h_final) ** 2, bins=50, density=True)
        plt.ylabel(r"Density $1-m^2$")
        plt.xlabel(r"$1-m^2$")

        plt.figure()
        plt.hist(h_final, bins=50, density=True)
        plt.ylabel(r"Density $h$")
        plt.xlabel(r"$h$")

    plt.figure()
    plt.plot(m_hist.T)
    plt.xlabel(r"$t$")
    plt.ylabel(r"$m_k$ (first K patterns)")
    plt.title("Overlap dynamics (first patterns)")

    if varrho is not None:
        plt.figure()
        plt.plot(varrho)
        plt.xlabel(r"$t$")
        plt.ylabel(r"$\varrho$")
        plt.title(r"Response function $\varrho(t)$")

    plt.tight_layout()
    plt.show()


# ----------------------------
# Example usage
# ----------------------------

if __name__ == "__main__":
    N = 50_000
    alpha = 0.01
    theta = 0.25 * np.pi
    beta = 1 / 0.4
    T = 1000

    A0 = rotation_matrix_2D(theta)

    L = 2
    m1_init = np.zeros(2**L, dtype=np.float32)
    m1_init[:2] = -1
    m1_init[2:] = 1

    out = run_spin_simulation(
        N=N,
        T=T,
        L=L,
        beta=beta,
        A0=A0,
        alpha=alpha,
        Delta=0.1,
        seed=0,
        # m1_init=m1_init,    # optional
        plot=True,
        mem=None,
        verbose=True,
        entropy_production=False,
        compute_h_final=True,
    )

    print("Done. Final varrho:", out["varrho"][-1])