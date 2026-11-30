#!/usr/bin/env python3
"""
spin_simulation.py -- Microscopic simulation of the nonreciprocal spin network.

Simulates N binary spins x_i ∈ {±1} with couplings
J_ij = (1/N) sum_υ sum_{a,b} A^υ_{ab} ξ^a_{i,υ} ξ^b_{j,υ} (paper, Eq. for J_ij),
built from 1 + L' blocks ("cycles") of L patterns each: block 0 holds the
target attractor A^0 = A0, the other blocks act as quenched disorder with load
α = P/N. Spins are updated with probability Δ per step by Glauber dynamics at
inverse temperature β. These simulations provide the "micro" results of
Figs. 1-3 (N = 500,000 in Figs. 1-2, N = 50,000 in Fig. 3).

Memory-efficient implementation: the M x N pattern matrix is never stored.
  1. xi_hash(seed, mu, i) -> ±1 deterministically (counter-based hash).
  2. Overlaps m are updated incrementally from the sparse spin changes,
     O(M Δ N) per step.
  3. Local fields are computed on the fly, block by block: A_c m_c is
     precomputed per block and dotted with the generated pattern columns.
  4. The diagonal J_ii can be removed (include_diag=False), as in the theory
     (J_ii = 0).

Main objects
------------
    run_spin_simulation     run a simulation and return overlaps, response,
                            correlations and (optionally) entropy production
    xi_hash                 deterministic ±1 pattern entries

Usage
-----
    python -m core.spin_simulation      # example run, from the repository root

Outputs
-------
    Diagnostic plots only (nothing is written to disk).
"""

import numpy as np
from numba import njit, prange, uint64, float32, int64, boolean

# matplotlib is imported inside _plot_results only, so that the simulation
# itself needs just numpy and numba (e.g. on cluster nodes).
from core.rotation_matrices import rotation_matrix_2D, random_soL, soL_from_eigen_angles

DTYPE = np.float32
FM = {'reassoc', 'nsz', 'contract'}  # Numba fastmath flags used by the kernels

# =============================================================================
# Core hash: (seed, mu, i) -> ±1
# =============================================================================
# xi[mu, i] = sign bit of  F( F(seed + mu*K_MU) + i*K_I ),
# where F is the splitmix64 finalizer (xor-shift / multiply, bijective).
#
# Split into two rounds so kernels can hoist the mu-dependent part:
#   _pattern_key(seed, mu)  -> g_mu        (round 1, depends on mu only)
#   _xi_from_key(g_mu, i)   -> ±1          (round 2, top bit of the output)
#   xi_hash(seed, mu, i)    = both rounds  (convenience, same values)
#
# Field kernels precompute G[mu] = g_mu once per call (M hashes),
# so each pattern value costs a single finalizer in the hot loop.
# Patterns are bit-identical to the original two-round _hash_mix.

_K_MU = uint64(0x9E3779B97F4A7C15)
_K_I  = uint64(0x517CC1B727220A95)
_M1   = uint64(0xBF58476D1CE4E5B9)
_M2   = uint64(0x94D049BB133111EB)

@njit(inline='always')
def _finalize(h):
    """Apply the splitmix64 finalizer (bijective uint64 mixing)."""
    h ^= h >> uint64(30); h *= _M1
    h ^= h >> uint64(27); h *= _M2
    h ^= h >> uint64(31)
    return h

@njit(inline='always')
def _pattern_key(seed, mu):
    """Round 1 of _hash_mix: depends only on (seed, mu)."""
    return _finalize(uint64(seed) + uint64(mu) * _K_MU)

@njit(inline='always')
def _pattern_keys(seed, M):
    """Return the round-1 keys g_mu for all patterns mu = 0..M-1."""
    G = np.empty(M, dtype=np.uint64)
    for mu in range(M):
        G[mu] = _pattern_key(seed, mu)
    return G

@njit(inline='always')
def _xi_from_key(g, i):
    """Round 2 of _hash_mix + top-bit sign. Identical to xi_hash(seed, mu, i)."""
    b = _finalize(g + uint64(i) * _K_I) >> uint64(63)
    return float32(int64(b) * 2 - 1)


# Active pattern generator.
@njit(inline='always')
def xi_hash(seed, mu, i):
    """Return the deterministic ±1 pattern entry ξ^mu_i for pattern mu, site i."""
    return _xi_from_key(_pattern_key(seed, mu), i)


# =============================================================================
# Pattern rows, overlaps and local fields (Numba kernels)
# =============================================================================
# Pattern index mu = c * L + l: block ("cycle") c, pattern l within the block.
# Block c = 0 is the target attractor (A0); blocks c >= 1 are the disorder.

# --- generate a full row xi[mu, :] into a pre-allocated buffer ---
@njit
def _generate_row(seed, mu, N, out):
    """Fill out[:N] with xi_hash(seed, mu, 0..N-1)."""
    for i in range(N):
        out[i] = xi_hash(seed, mu, i)


@njit(parallel=True, fastmath=FM)
def compute_overlaps_full(s, N, L, ncycles, seed):
    """Compute all overlaps m[mu] = (1/N) sum_i ξ^mu_i s_i from scratch.

    Used once at initialisation; afterwards overlaps are updated
    incrementally by `update_overlaps_sparse`.

    Parameters
    ----------
    s : np.ndarray, shape (N,)
        Spin configuration.
    N, L, ncycles : int
        Number of spins, patterns per block and number of blocks.
    seed : int
        Pattern seed.

    Returns
    -------
    np.ndarray, shape (L * ncycles,)
        Overlaps (float32).
    """
    M = L * ncycles
    m = np.empty(M, dtype=float32)
    invN = float32(1.0 / N)
    for mu in prange(M):
        g = _pattern_key(seed, mu)
        acc = float32(0.0)
        for i in range(N):
            acc += _xi_from_key(g, i) * s[i]
        m[mu] = acc * invN
    return m


@njit(parallel=True, fastmath=FM)
def update_overlaps_sparse(m, ds_vals, changed_inds, n_changed, N, L, ncycles, seed):
    """Update overlaps in place from sparse spin changes.

    m[mu] += (1/N) sum_{i changed} ξ^mu_i ds_i, with ds_i = s_i(new) - s_i(old).

    Parameters
    ----------
    m : np.ndarray, shape (M,)
        Overlaps, modified in place.
    ds_vals : np.ndarray, shape (n_changed,)
        Spin changes (±2) at the changed sites.
    changed_inds : np.ndarray of int64, shape (n_changed,)
        Indices of the changed sites.
    n_changed, N, L, ncycles : int
        Number of changed sites, spins, patterns per block, blocks.
    seed : int
        Pattern seed.
    """
    M = L * ncycles
    invN = float32(1.0 / N)
    for mu in prange(M):
        g = _pattern_key(seed, mu)
        acc = float32(0.0)
        for j in range(n_changed):
            acc += _xi_from_key(g, changed_inds[j]) * ds_vals[j]
        m[mu] += acc * invN


# Local fields h_i = H_i + sum_c (A_c m_c)^T ξ_{c,i}, i.e. H_i + sum_j J_ij s_j
# including the diagonal term (removed by the caller if include_diag=False).
# Key trick: precompute Am[c, :] = A_c @ m[c*L:(c+1)*L] (tiny: ncycles * L),
# so the inner loop is a scalar multiply-accumulate over L * ncycles.

@njit(parallel=True, fastmath=FM)
def compute_field_at_sites(H, m, site_indices, n_sites, N, L, ncycles, seed, As_flat):
    """Compute the local fields h_i at a subset of sites.

    Parameters
    ----------
    H : np.ndarray, shape (N,)
        External fields.
    m : np.ndarray, shape (M,)
        Current overlaps.
    site_indices : np.ndarray of int64, shape (n_sites,)
        Sites at which to evaluate the field.
    n_sites, N, L, ncycles : int
        Number of sites requested, spins, patterns per block, blocks.
    seed : int
        Pattern seed.
    As_flat : np.ndarray, shape (ncycles, L, L)
        Coupling matrices A_c of all blocks.

    Returns
    -------
    np.ndarray, shape (n_sites,)
        Local fields (float32).
    """
    M = L * ncycles
    G = _pattern_keys(seed, M)                 # M hashes, negligible vs n_sites*M

    Am = np.empty(M, dtype=float32)
    for c in range(ncycles):
        for l in range(L):
            acc = float32(0.0)
            for l2 in range(L):
                acc += As_flat[c, l, l2] * m[c * L + l2]
            Am[c * L + l] = acc

    h = np.empty(n_sites, dtype=float32)
    for j in prange(n_sites):
        site = site_indices[j]
        val = float32(0.0)
        for mu in range(M):
            val += Am[mu] * _xi_from_key(G[mu], site)
        h[j] = H[site] + val
    return h


@njit(parallel=True, fastmath=FM)
def compute_field_full(H, m, N, L, ncycles, seed, As_flat):
    """Compute the local fields h_i at all N sites (see compute_field_at_sites)."""
    M = L * ncycles
    G = _pattern_keys(seed, M)

    Am = np.empty(M, dtype=float32)
    for c in range(ncycles):
        for l in range(L):
            acc = float32(0.0)
            for l2 in range(L):
                acc += As_flat[c, l, l2] * m[c * L + l2]
            Am[c * L + l] = acc

    h = np.empty(N, dtype=float32)
    for i in prange(N):
        val = float32(0.0)
        for mu in range(M):
            val += Am[mu] * _xi_from_key(G[mu], i)
        h[i] = H[i] + val
    return h


@njit(parallel=True, fastmath=FM)
def compute_J_diag(N, L, ncycles, seed, As_flat):
    """Compute the self-couplings J_ii = (1/N) sum_c ξ_{c,i}^T A_c ξ_{c,i}.

    Computed once at initialisation; subtracting J_ii s_i from the field
    implements the diagonal exclusion J_ii = 0 of the model.

    Returns
    -------
    np.ndarray, shape (N,)
        Diagonal couplings (float32).
    """
    M = L * ncycles
    G = _pattern_keys(seed, M)
    J = np.empty(N, dtype=float32)
    invN = float32(1.0 / N)
    for i in prange(N):
        x = np.empty(L, dtype=float32)          # xi_c_i, generated once per cycle
        val = float32(0.0)
        for c in range(ncycles):
            for l in range(L):
                x[l] = _xi_from_key(G[c * L + l], i)
            for l in range(L):
                for l2 in range(L):
                    val += As_flat[c, l2, l] * x[l] * x[l2]
        J[i] = val * invN
    return J


# --- classify a site by its target-block pattern bits ---
@njit
def classify_site(seed, L, i):
    """Return the index (0..2^L - 1) of the target-pattern signs at site i.

    The L target patterns ξ^0_i, ..., ξ^{L-1}_i are read as binary digits
    (+1 -> 1, -1 -> 0), the first pattern being the most significant bit.
    Used to set initial conditions per pattern realisation σ (m1_init) and
    to group the final magnetisations.
    """
    idx = 0
    for l in range(L):
        bit = 1 if xi_hash(seed, l, i) > 0 else 0
        idx = idx * 2 + bit
    return idx


# =============================================================================
# Main simulation runner
# =============================================================================
def run_spin_simulation(
    N: int = 10_000,
    T: int = 40,
    L: int = 2,
    beta: float = 2.0,
    alpha: float = 0.0,
    Delta: float = 1.0,
    A0=None,
    Au=None,
    ncycles=None,
    seed: int = 0,
    m1_init=None,
    s_init=None,
    entropy_production: bool = False,
    plot: bool = True,
    mem: int = 20,
    verbose: bool = True,
    include_diag: bool = False,
):
    """Run a microscopic simulation of the network.

    Parameters
    ----------
    N : int
        Number of spins.
    T : int
        Number of time steps.
    L : int
        Patterns per block (M in the paper: size of each A^υ).
    beta : float
        Inverse temperature β.
    alpha : float
        Load α = P/N; sets ncycles = 1 + N α / L when ncycles is None.
    Delta : float
        Update probability Δ.
    A0 : np.ndarray, shape (L, L), optional
        Target coupling matrix (default: rotation by π/4 for L = 2, or an
        SO(L) matrix with eigenphases π/4).
    Au : np.ndarray, shape (L, L), optional
        Disorder blocks. None: independent random rotations / random SO(L)
        matrices (isotropic eigenphases). Given: every block equals Au
        (coherent eigenphases when Au = A0).
    ncycles : int, optional
        Total number of blocks, including the target one.
    seed : int
        Base seed (patterns, disorder matrices and dynamics use derived seeds).
    m1_init : array-like, shape (2^L,), optional
        Initial magnetisation per target-pattern realisation (see
        `classify_site`).
    s_init : np.ndarray, shape (N,), optional
        Initial spin configuration (takes precedence over m1_init).
        Default: s = ξ^0 (aligned with the first target pattern).
    entropy_production : bool
        Also compute the entropy production per step.
    plot : bool
        Show diagnostic plots.
    mem : int or None
        Length of the final time window over which two-time quantities
        (q, χ, ...) are recorded; None disables them.
    verbose : bool
        Print progress.
    include_diag : bool
        Keep the self-couplings J_ii (default False: J_ii = 0 as in the theory).

    Returns
    -------
    dict
        Keys include "m_hist" (first K <= 50 overlaps over time), "varrho"
        (equal-time susceptibility β Δ <1 - tanh^2> per step), "q_mem",
        "varrho_mem" (two-time correlations and response χ on the final
        window), "s_last", "h_final", "EP" and per-step entropy production
        histories, and "params".
    """
    if seed is None:
        seed = 0
    xi_seed = seed + 999_999  # separate seed domain for pattern generation
    disorder_seed = seed + 555_555  # non-condensed rotation-matrix disorder

    np.random.seed(seed)

    ncycles = int(1 + N * alpha / L) if ncycles is None else ncycles
    M = L * ncycles

    if verbose:
        mem_saved_gb = M * N * 4 / 1e9
        print(f"[hash-sim] N={N} T={T} L={L}")
        print(f"  ncycles={ncycles}, M={M}")
        print(f"  beta={beta} Delta={Delta} include_diag={include_diag}")
        print(f"  Memory saved by hash: ~{mem_saved_gb:.1f} GB  ({M}x{N} float32 matrix)")

    H = np.zeros(N, dtype=DTYPE)

    # --- coupling matrices A_c of all blocks (tiny: ncycles * L * L) ---
    # Block 0 is the target A0; the others are random (isotropic) or copies of Au.
    if L == 2:
        rng = np.random.default_rng(disorder_seed)
        if Au is None:
            As = [rotation_matrix_2D(rng.uniform(0, 2 * np.pi)) for _ in range(ncycles)]
        else:
            As = [Au.copy() for _ in range(ncycles)]
        if A0 is None:
            A0 = rotation_matrix_2D(0.25 * np.pi)
        As[0] = A0.copy()
    else:
        rng = np.random.default_rng(disorder_seed)
        if Au is None:
            As = [random_soL(L, rng=rng)[0] for _ in range(ncycles)]
        else:
            As = [Au.copy() for _ in range(ncycles)]
        if A0 is None:
            A0, _ = random_soL(L, eigen_angles=0.25 * np.pi * np.ones(L // 2),
                            plane_angles=[], rng=rng)
        As[0] = A0.copy()


    # Pack As into a (ncycles, L, L) float32 array for numba
    As_flat = np.array(As, dtype=DTYPE)

    # --- initial state ---
    if s_init is not None:
        s = s_init.copy().astype(DTYPE)
    elif m1_init is not None:
        m1_init = np.asarray(m1_init, dtype=DTYPE)
        s = np.zeros(N, dtype=DTYPE)
        for i in range(N):
            bin_idx = classify_site(xi_seed, L, i)
            p_plus = (1 + m1_init[bin_idx]) / 2
            s[i] = np.random.choice([1.0, -1.0], p=[p_plus, 1 - p_plus])
    else:
        # Start aligned with the first target pattern: s = ξ^0.
        s = np.empty(N, dtype=DTYPE)
        for i in range(N):
            s[i] = xi_hash(xi_seed, 0, i)

    # --- diagonal self-coupling J_ii (computed once) ---
    J_diag_full = None
    if not include_diag:
        if verbose:
            print("  Computing J_diag (hash-based, parallel)...")
        J_diag_full = compute_J_diag(N, L, ncycles, xi_seed, As_flat)

    # --- initial overlaps (computed once from scratch) ---
    if verbose:
        print("  Computing initial overlaps (full, parallel)...")
    m = compute_overlaps_full(s, N, L, ncycles, xi_seed)

    # --- warm-compile Numba kernels ---
    _dummy_sites = np.array([0, 1], dtype=np.int64)
    _dummy_ds = np.array([0.0, 0.0], dtype=DTYPE)
    _ = compute_field_at_sites(H, m, _dummy_sites, 2, N, L, ncycles, xi_seed, As_flat)
    _ = update_overlaps_sparse(m.copy(), _dummy_ds, _dummy_sites, 2, N, L, ncycles, xi_seed)

    if verbose:
        print("  Numba kernels compiled. Starting simulation...")

    # --- run simulation ---
    m_hist_K, varrho, s, h_final, ep, q_mem, varrho_mem, tt_next, xt_mat, tx_mat = \
        _simulation_kernel_hash(
            s, H, m, T, beta, Delta, N, L, ncycles, xi_seed, As_flat,
            mem, entropy_production, seed, include_diag, J_diag_full,
            verbose,
        )

    # --- post-processing: final magnetisations tanh(β h_i), grouped by σ ---
    ms_final = [[] for _ in range(2**L)]
    for i in range(N):
        bin_idx = classify_site(xi_seed, L, i)
        ms_final[bin_idx].append(np.tanh(beta * h_final[i]))
    ms_final = [np.array(v) for v in ms_final]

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
        "EP": float(ep["total"].sum()),                          # total over the run, per spin
        # sigma_t / N for the transition t -> t+1, and its split:
        #   total = signal (target block J^0) + disorder (other blocks) + logcosh
        "ep_hist":         ep["total"]   if entropy_production else None,
        "ep_signal_hist":  ep["signal"]  if entropy_production else None,
        "ep_logcosh_hist": ep["logcosh"] if entropy_production else None,
        "H": H,
        "h_final": h_final,
        "params": dict(
            N=N, T=T, beta=beta, alpha=alpha,
            Delta=Delta, mem=mem, seed=seed, L=L, ncycles=ncycles,
            entropy_production=entropy_production, include_diag=include_diag,
        ),
    }

    if plot:
        _plot_results(out, beta, alpha, Delta)

    return out


# =============================================================================
# Simulation kernel (Python time loop calling the Numba kernels)
# =============================================================================
def _simulation_kernel_hash(
    s, H, m, T, beta, Delta, N, L, ncycles, xi_seed, As_flat,
    mem, entropy_production, seed, include_diag, J_diag_full,
    verbose,
):
    """Run the T-step stochastic dynamics; see `run_spin_simulation`.

    Returns
    -------
    tuple
        (m_hist_K, varrho, s, h_last, ep, q_mem, varrho_mem, tt_next,
        xt_mat, tx_mat), where `ep` is a dict with the "total", "signal" and
        "logcosh" entropy-production histories.
    """
    np.random.seed(seed)
    M = L * ncycles
    K = min(50, M)

    ep_hist     = np.zeros(T - 1, dtype=np.float64)   # sigma_t / N for transition t -> t+1
    ep_sig_hist = np.zeros(T - 1, dtype=np.float64)   # bilinear part from the target block J^0
    ep_lnc_hist = np.zeros(T - 1, dtype=np.float64)   # log-cosh (total-difference) part
    # Target block only (patterns mu < L, i.e. cycle c = 0), no external field:
    # gives the condensed field h^0_i = xi_i^T A0 m^0 with the same hash patterns.
    As0_flat = np.ascontiguousarray(As_flat[:1])
    H0 = np.zeros_like(H)

    m_hist_K = np.zeros((K, T), dtype=DTYPE)
    varrho = np.zeros(T, dtype=DTYPE)
    m_hist_K[:K, 0] = m[:K]

    invN = DTYPE(1.0 / N)

    # Memory-window buffers: spins, magnetisations and update indicators τ over
    # the last `mem` steps, used to estimate q, χ and related matrices.
    if mem is not None:
        snext_mem = np.zeros((mem, N), dtype=DTYPE)
        s_mem     = np.zeros((mem, N), dtype=DTYPE)
        ms_mem    = np.zeros((mem, N), dtype=DTYPE)
        inds_mem  = np.zeros((mem, N), dtype=DTYPE)
        q_mem        = np.eye(mem, dtype=DTYPE)
        varrho_mem   = np.zeros((mem, mem), dtype=DTYPE)
        tt_next      = np.zeros((mem, mem), dtype=DTYPE)
        xt_mat       = np.zeros((mem, mem), dtype=DTYPE)
        tx_mat       = np.zeros((mem, mem), dtype=DTYPE)
    else:
        q_mem = varrho_mem = tt_next = xt_mat = tx_mat = None

    s_prev = s.copy()

    for t in range(T - 1):

        if verbose and t % 100 == 0:
            print(f"    t={t}/{T}", end='\r')

        # --- sparse asynchronous update: each spin is updated w.p. Δ (τ_i,t = 1) ---
        update_mask = np.random.rand(N) < Delta
        site_indices = np.where(update_mask)[0].astype(np.int64)
        n_sites = len(site_indices)

        # Compute field at updated sites only
        h_inds = compute_field_at_sites(H, m, site_indices, n_sites, N, L, ncycles,
                                        xi_seed, As_flat)

        if not include_diag and J_diag_full is not None:
            h_inds -= J_diag_full[site_indices] * s[site_indices]

        ms_inds = np.tanh(beta * h_inds).astype(DTYPE)

        if entropy_production:
            # forward condensed field at the updated sites (m is still m_t here)
            h0_f = compute_field_at_sites(H0, m, site_indices, n_sites, N, L, 1,
                                          xi_seed, As0_flat)

        # Glauber update: s_i = +1 with probability (1 + tanh(β h_i)) / 2
        s_new_vals = ((np.random.rand(n_sites) * 2.0 - 1.0) < ms_inds).astype(DTYPE) * 2.0 - 1.0

        s_updated = s.copy()
        s_updated[site_indices] = s_new_vals

        # --- memory-window bookkeeping (only during the last `mem` steps) ---
        r = np.zeros(N, dtype=DTYPE)
        r[site_indices] = 1.0

        if mem is not None and t >= T - mem:
            t_next = t - (T - mem) + 1

            h_full = compute_field_full(H, m, N, L, ncycles, xi_seed, As_flat)
            if not include_diag and J_diag_full is not None:
                h_full -= J_diag_full * s
            ms_full = np.tanh(beta * h_full).astype(DTYPE)

            snext_mem[t_next, :] = s_updated
            s_mem[t_next, :]     = s
            ms_mem[t_next, :]    = ms_full
            inds_mem[t_next, :]  = r

            _mem_window_correlations(
                snext_mem, ms_mem, inds_mem,
                q_mem, varrho_mem, tt_next, xt_mat, tx_mat,
                t_next, beta, Delta, N,
            )

        # --- incremental overlap update ---
        ds = s_updated[site_indices] - s[site_indices]
        nonzero = ds != 0
        if np.any(nonzero):
            changed_inds = site_indices[nonzero].astype(np.int64)
            ds_vals = ds[nonzero].astype(DTYPE)
            n_changed = len(changed_inds)
            update_overlaps_sparse(m, ds_vals, changed_inds, n_changed, N, L, ncycles, xi_seed)

        # Commit the new configuration
        s_prev = s.copy()
        s = s_updated

        m_hist_K[:K, t + 1] = m[:K]

        if entropy_production:
            # tau-resolved EP: only updated sites contribute. Reversed field at
            # those sites is built from x_{t+1} (m is already m_{t+1}, s is
            # x_{t+1}, s_prev is x_t), with the same J_ii treatment as forward.
            h_rev = compute_field_at_sites(H, m, site_indices, n_sites, N, L, ncycles,
                                           xi_seed, As_flat)
            if not include_diag and J_diag_full is not None:
                h_rev -= J_diag_full[site_indices] * s[site_indices]
            bh_f  = beta * h_inds.astype(np.float64)        # forward field (diag removed)
            bh_r  = beta * h_rev.astype(np.float64)
            x_new = s[site_indices].astype(np.float64)
            x_old = s_prev[site_indices].astype(np.float64)
            lnc = np.sum(np.logaddexp(bh_r, -bh_r) - np.logaddexp(bh_f, -bh_f)) / N
            ep_hist[t] = np.sum(x_new * bh_f - x_old * bh_r) / N + lnc
            ep_lnc_hist[t] = lnc
            # Target-block share of the bilinear term. Its O(1/N) self-coupling
            # (1/N) xi_i^T A0 xi_i is left in h0 and is negligible.
            h0_r = compute_field_at_sites(H0, m, site_indices, n_sites, N, L, 1,
                                          xi_seed, As0_flat)
            ep_sig_hist[t] = beta * np.sum(x_new * h0_f.astype(np.float64)
                                           - x_old * h0_r.astype(np.float64)) / N

        # Equal-time susceptibility β Δ <1 - tanh^2(β h)> over the updated sites
        varrho[t + 1] = beta * Delta * np.mean(1.0 - ms_inds**2)

    # Final field (diagonal removed as in the dynamics)
    h_last = compute_field_full(H, m, N, L, ncycles, xi_seed, As_flat)
    if not include_diag and J_diag_full is not None:
        h_last -= J_diag_full * s

    if verbose:
        print()

    ep = {"total": ep_hist, "signal": ep_sig_hist, "logcosh": ep_lnc_hist}
    return m_hist_K, varrho, s, h_last, ep, q_mem, varrho_mem, tt_next, xt_mat, tx_mat


# =============================================================================
# Memory-window correlation helper
# =============================================================================
def _mem_window_correlations(snext_mem, ms_mem, inds_mem,
                             q_mem, varrho_mem, tt_next, xt_mat, tx_mat,
                             t_next, beta, Delta, N):
    """Fill row/column `t_next` of the memory-window matrices (in place).

    Computes the correlations q(t, s), conditional correlations given the
    update indicators r = τ, and the response χ (`varrho_mem`) estimated as
    χ_{t,s} = β Δ <x_t r_{s+1} (x_{s+1} - tanh(β h_s))> / <r_{s+1}>
    (cf. the paper's empirical definition of χ).

    Vectorised with 4 BLAS matrix-vector products::

      Sx   = S @ x_t             -> q
      Sxr  = S @ (x_t * r_t)     -> xt[:,t], tx[t,:]
      SRx  = (S*R) @ x_t         -> xt[t,:], tx[:,t]
      SRxr = (S*R) @ (x_t * r_t) -> tt_next (symmetric)
    """
    # --- q and cross-correlation matrices ---
    if t_next > 0:
        x_t  = snext_mem[t_next, :]         # (N,)
        r_t  = inds_mem[t_next, :]          # (N,)
        S    = snext_mem[:t_next, :]         # (t_next, N)
        R    = inds_mem[:t_next, :]          # (t_next, N)

        invN  = 1.0 / N
        n_t   = max(np.sum(r_t), 1.0)
        n_tau = np.maximum(R.sum(axis=1), 1.0)    # (t_next,)
        n_tt  = np.maximum(R @ r_t, 1.0)          # (t_next,)

        x_t_rt = x_t * r_t                         # (N,)

        # 2 plain matvecs
        Sx  = S @ x_t                               # (t_next,)
        Sxr = S @ x_t_rt                            # (t_next,)

        # 2 weighted matvecs, chunked to cap temp memory
        _CHUNK = max(1, 100_000_000 // (N * 4))
        SRx  = np.empty(t_next, dtype=S.dtype)
        SRxr = np.empty(t_next, dtype=S.dtype)
        for c0 in range(0, t_next, _CHUNK):
            c1 = min(c0 + _CHUNK, t_next)
            SR_chunk = S[c0:c1] * R[c0:c1]
            SRx[c0:c1]  = SR_chunk @ x_t
            SRxr[c0:c1] = SR_chunk @ x_t_rt

        # q(t,s) unconditional
        q_vec = Sx * invN
        q_mem[t_next, :t_next] = q_vec
        q_mem[:t_next, t_next] = q_vec

        # tt_next: conditional on both updated (symmetric)
        tt_vec = SRxr / n_tt
        tt_next[t_next, :t_next] = tt_vec
        tt_next[:t_next, t_next] = tt_vec

        # xt_mat[t,tau] cond on tau updated;  xt_mat[tau,t] cond on t updated
        xt_mat[t_next, :t_next] = SRx / n_tau
        xt_mat[:t_next, t_next] = Sxr / n_t

        # tx_mat[t,tau] cond on t updated;  tx_mat[tau,t] cond on tau updated
        tx_mat[t_next, :t_next] = Sxr / n_t
        tx_mat[:t_next, t_next] = SRx / n_tau

    # --- varrho: subdiagonal ---
    if t_next > 0:
        r_t = inds_mem[t_next, :]
        n_t = max(np.sum(r_t), 1.0)
        x_t = snext_mem[t_next, :]
        varrho_mem[t_next, t_next - 1] = beta * Delta * np.sum(
            x_t * (x_t - ms_mem[t_next, :]) * r_t
        ) / n_t

    # --- varrho: higher lags (vectorized) ---
    if t_next > 2:
        x_t = snext_mem[t_next, :]
        # lag in [2, t_next) => k = t_next-lag+1 in (1, t_next-1]
        k_range   = np.arange(t_next - 1, 1, -1)   # t_next-1 … 2
        col_range = k_range - 1                       # t_next-2 … 1

        diff_block = snext_mem[k_range, :] - ms_mem[k_range, :]
        r_block    = inds_mem[k_range, :]
        n_block    = np.maximum(r_block.sum(axis=1), 1.0)

        n_k = len(k_range)
        vals = np.empty(n_k, dtype=diff_block.dtype)
        _CHUNK_V = max(1, 100_000_000 // (N * 4))
        for c0 in range(0, n_k, _CHUNK_V):
            c1 = min(c0 + _CHUNK_V, n_k)
            vals[c0:c1] = (diff_block[c0:c1] * r_block[c0:c1]) @ x_t

        varrho_mem[t_next, col_range] = beta * Delta * vals / n_block


# =============================================================================
# Plotting
# =============================================================================
def _plot_results(out, beta, alpha, Delta=1.0):
    """Show diagnostic plots of a `run_spin_simulation` output dictionary."""
    from matplotlib import pyplot as plt

    plt.rc('text', usetex=True)
    plt.rc('font', size=22, family='serif', serif=['latin modern roman'])
    plt.rc('legend', fontsize=20)
    plt.rc('text.latex', preamble=r'\usepackage{amsmath,bm}')

    m_hist     = out["m_hist"]
    h_final    = out["h_final"]
    varrho     = out.get("varrho")
    q_mem      = out.get("q_mem")
    varrho_mem = out.get("varrho_mem")
    tt_next    = out.get("tt_next")
    xt_mat     = out.get("xt_mat")
    tx_mat     = out.get("tx_mat")

    plt.figure(); plt.hist(1 - np.tanh(beta * h_final)**2, bins=50, density=True)
    plt.ylabel(r'Density $1-m^2$'); plt.xlabel(r'$1-m^2$')

    plt.figure(); plt.hist(h_final, bins=50, density=True)
    x = np.linspace(np.min(h_final), np.max(h_final), 200)
    std = np.std(h_final)
    plt.plot(x, np.exp(-x**2/(2*std**2))/(std*np.sqrt(2*np.pi)), 'r--', label='Gaussian')
    plt.legend(); plt.ylabel(r'Density $h$'); plt.xlabel(r'$h$')

    plt.figure(); plt.plot(m_hist.T); plt.xlabel(r'$t$'); plt.title('Overlaps (first patterns)')
    plt.figure(); plt.plot(m_hist[:2, :].T); plt.ylabel(r"$\bm m$", rotation=0); plt.xlabel(r"$t$")
    plt.figure(); plt.plot(m_hist.T); plt.ylabel(r"$\bm m$", rotation=0); plt.xlabel(r"$t$")

    if varrho is not None:
        plt.figure(); plt.plot(varrho); plt.xlabel(r'$t$'); plt.ylabel(r'$\varrho$')

    if q_mem is not None:
        T_mem = varrho_mem.shape[0]; T_med = T_mem // 2
        decay = (1 - Delta)**np.arange(T_med)
        varrho_avg = np.zeros(T_mem)
        L_avg = min(100, T_med - 1)
        for ts in range(T_med - L_avg, T_med + L_avg):
            if varrho_mem[ts + 1, ts] != 0:
                varrho_avg[:T_mem-(ts+1)] += varrho_mem[ts+1:, ts] / varrho_mem[ts+1, ts] / (2*L_avg)
        plt.figure()
        for ts in range(T_med - L_avg, T_med + L_avg):
            if varrho_mem[ts+1, ts] > np.max(varrho_mem[T_med-L_avg:T_med+L_avg, :]) * 0.7:
                plt.plot(varrho_mem[ts+1:, ts] / varrho_mem[ts+1, ts], ':')
        plt.plot(varrho_avg, 'r-'); plt.plot(decay, 'k--')
        plt.xlabel(r'lag $t-s$'); plt.ylabel(r'$\varrho(t-s)$')

        for title, mat in [
            (r'$q(t,s)$', q_mem),
            (r'$\langle \tanh h(t)\tanh h(s)\rangle$', tt_next),
            (r'xt', xt_mat), (r'tx', tx_mat), (r'$\varrho$ mem', varrho_mem),
        ]:
            plt.figure(); plt.imshow(mat, cmap='viridis', aspect='auto', origin='upper')
            plt.colorbar(); plt.title(title)

        plt.figure(); plt.hist(q_mem.flatten(), bins=50); plt.xlabel(r'$q$')

        # Isotropic-case noise covariance R = sum_n χ^n q (χ^T)^n
        term = q_mem.copy(); R = term.copy()
        for n in range(100):
            term = varrho_mem @ term @ varrho_mem.T
            R += term
        plt.figure(); plt.imshow(R, cmap='viridis', aspect='auto', origin='upper')
        plt.colorbar(); plt.title(r'$R = \sum \varrho^n q (\varrho^T)^n$')
        plt.figure(); plt.plot(np.diag(R) * alpha)
        plt.xlabel(r'$t$'); plt.ylabel(r'$\alpha_{\mathrm{eff}}$')

    plt.tight_layout(); plt.show()


# =============================================================================
# Main: example run (2x2 limit cycle, isotropic disorder)
# =============================================================================
if __name__ == "__main__":
    N     = 500_000
    phi = 0.05 * np.pi
    beta  = 50
    alpha = 0.202

    Delta = 0.1
    T     = 1000


    A0 = rotation_matrix_2D(phi)
    Au=None                         # None: isotropic disorder; Au = A0: coherent
    L=2


    import time
    t0 = time.perf_counter()
    out = run_spin_simulation(
        N=N, T=T, L=L, beta=beta, A0=A0, Au=Au,
        alpha=alpha, Delta=Delta,
        plot=True, mem=None, verbose=True,
        entropy_production=False, include_diag=False, seed=1,
    )
    t1 = time.perf_counter()
    print(f"run_spin_simulation() took {t1 - t0:.2f} s")
    t1 = time.perf_counter()
    print(f"mf.run() took {t1 - t0:.2f} s")