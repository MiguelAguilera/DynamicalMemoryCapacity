#!/usr/bin/env python3
"""
partial_coherence_sweep.py -- Microscopic simulations behind Fig. 3 (partial coherence).

For each (beta, phi, sigma_phi) and seed, measures the critical load alpha_c
of a 2D limit cycle whose disorder blocks have eigenphases drawn from a normal
distribution centred at phi with standard deviation sigma_phi:

  * N spins, blocks of L = 2 patterns; block 0 is the target rotation
    A^0 = Omega_phi, blocks g >= 1 rotate by phi + sigma_phi * N(0, 1).
    Couplings without self-interaction (J_ii = 0, as in the theory).
  * Start at x = xi^0 and load the network gradually: p = 1, 6, 11, ... blocks
    (step 5). At each load run TRANSIENT + TOTTIME = 600 steps with update
    probability Delta (gamma), WITHOUT resetting the state between loads.
  * Over the last TOTTIME steps record <max_g |m_g|^2> and <|m_0|^2>, and
    the block with the largest overlap at t = MEASURE_START - 1 (INI) and at
    the last step (FIN). Stop when FIN != 0 (target lost) or p > P2.
  * alpha_c = 2 (p_ok - 1) / N, with p_ok the last load at which the target
    still wins (p_ok - 1 disorder blocks of 2 patterns each).

This is the protocol of the original C++ simulation used for the paper data
(cache/ALPHAC_avg10.dat, N = 50,000, 10 realisations), reimplemented with the
hash-based kernels of core/spin_simulation.py, so memory is O(N + P) and the
pattern matrix is never stored.

Output: one .npz per run in
    cache/partial_coherence_micro/N<N>_gamma<gamma>_Jii<0|kept>/seed<k>/
        beta<beta>_phi<phi/pi>pi_sigma<sigma>.npz
holding p, m2_max, m0_sq, INI, FIN (one entry per load), p_ok and alpha_c, and
the parameters (N, P2, beta, theta0, sigma, gamma, seed, block_angles,
runtime_s, ...). Existing files are skipped, so runs can be interrupted and
resumed. `python partial_coherence.py --data <that folder>` plots Fig. 3 from
them.

Usage
-----
    python partial_coherence_sweep.py                    # Fig. 3 grid, 10 seeds, 12 parallel jobs
    python partial_coherence_sweep.py --N 2000 --betas 5 --thetas 5 --sigmas 1.0 --jobs 1
    python partial_coherence_sweep.py --list             # task table (index, seed, beta, phi, sigma)
    python partial_coherence_sweep.py --task 17          # run task 17 only (e.g. one SLURM array task)
    python partial_coherence_sweep.py --help             # all options

N = 50,000 costs ~2 h on one core for a point with alpha_c ~ 0.16 (time grows
as alpha_c^2); --threads-per-job uses several cores per run (6.8x on 8 cores).
"""
import argparse
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))

# Fig. 3 grid: beta, phi = k pi / 100, sigma_phi (strings, as they enter file names and seeds)
BETAS = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
THETA_K = [0, 5, 10, 15, 20]
SIGMAS = ["0.001"] + [f"{0.5 * k:.1f}" for k in range(1, 11)]   # 0.001, 0.5 .. 5.0
SEEDS = list(range(10))

TOTTIME, TRANSIENT, MEASURE_START, P_STEP = 500, 100, 250, 5


def out_name(k, beta, sigma):
    """File name of one run."""
    return f"beta{beta:.1f}_phi{k / 100:.2f}pi_sigma{float(sigma):.3f}.npz"


def default_outdir(N, gamma, include_diag):
    """cache/partial_coherence_micro/N<N>_gamma<gamma>_Jii<0|kept>/ in the repository."""
    return os.path.join(REPO, "cache", "partial_coherence_micro",
                        f"N{N}_gamma{gamma:g}_Jii{'kept' if include_diag else '0'}")


def run_seed(seed, beta, k, sigma):
    """Random seed of one run, derived from the realisation index and the point."""
    return seed * 1_000_003 + zlib.crc32(f"{beta}|{k}|{sigma}".encode()) % 1_000_003


def task_table(betas, thetas, sigmas, seeds):
    """All (seed, beta, k, sigma) runs, presumably expensive first.

    Cost grows as alpha_c^2, which is largest at small phi, large beta and
    large sigma_phi; ordering this way lets the long runs start first.
    """
    pts = sorted(((b, k, s) for b in betas for k in thetas for s in sigmas),
                 key=lambda t: (t[1], -t[0], -float(t[2])))
    return [(seed, b, k, s) for (b, k, s) in pts for seed in seeds]


# =============================================================================
# Worker (imports numba lazily, after NUMBA_NUM_THREADS is set)
# =============================================================================
_K = {}


def _kernels():
    """Compile (once per process) the two block-range kernels and import core."""
    if _K:
        return _K
    sys.path.insert(0, REPO)
    import numpy as np
    from numba import njit, prange, float32
    from core.spin_simulation import (_pattern_key, _xi_from_key,
                                      compute_field_at_sites, update_overlaps_sparse, FM)

    @njit(parallel=True, fastmath=FM)
    def overlaps_range(s, N, mu0, mu1, seed, out):
        """out[mu] = (1/N) sum_i xi^mu_i s_i for mu in [mu0, mu1)."""
        invN = float32(1.0 / N)
        for mu in prange(mu0, mu1):
            g = _pattern_key(seed, mu)
            acc = float32(0.0)
            for i in range(N):
                acc += _xi_from_key(g, i) * s[i]
            out[mu] = acc * invN

    @njit(parallel=True, fastmath=FM)
    def jdiag_add(J, N, L, c0, c1, seed, As):
        """J_i += (1/N) sum_{c0 <= c < c1} xi_{c,i}^T A_c xi_{c,i}."""
        invN = float32(1.0 / N)
        for i in prange(N):
            x = np.empty(L, dtype=float32)
            val = float32(0.0)
            for c in range(c0, c1):
                for l in range(L):
                    x[l] = _xi_from_key(_pattern_key(seed, c * L + l), i)
                for l in range(L):
                    for l2 in range(L):
                        val += As[c, l, l2] * x[l] * x[l2]
            J[i] += val * invN

    _K.update(np=np, overlaps_range=overlaps_range, jdiag_add=jdiag_add,
              field=compute_field_at_sites, upd=update_overlaps_sparse)
    return _K


def run_point(N, P2, beta, theta0, sigma, gamma, seed, include_diag, path):
    """Run the load sweep for one (beta, theta0, sigma) and write the result to `path` (.npz)."""
    K = _kernels()
    np = K["np"]
    L = 2
    t_start = time.time()
    rng = np.random.default_rng(seed)
    xi_seed = seed + 999_999            # same seed domain as run_spin_simulation

    # Block angles: block 0 fixed, others theta0 + sigma * N(0,1) (sigma < 1e-6 -> theta0)
    ang = np.full(P2, theta0)
    if sigma >= 1e-6:
        ang[1:] = theta0 + sigma * rng.standard_normal(P2 - 1)
    c, s_ = np.cos(ang), np.sin(ang)
    As = np.empty((P2, 2, 2), dtype=np.float32)       # [[cos, -sin], [sin, cos]]
    As[:, 0, 0], As[:, 0, 1], As[:, 1, 0], As[:, 1, 1] = c, -s_, s_, c

    H = np.zeros(N, dtype=np.float32)
    s = np.empty(N, dtype=np.float32)                 # s = xi^0
    from core.spin_simulation import xi_hash
    for i in range(N):
        s[i] = xi_hash(xi_seed, 0, i)
    m = np.zeros(L * P2, dtype=np.float32)
    J = np.zeros(N, dtype=np.float32)

    rows = []                                          # (p, <|m|^2>_max, <|m0|^2>, INI, FIN)
    p_have, p = 0, 1
    while True:
        # add blocks p_have..p-1: their overlaps from the current state, their J_ii
        K["overlaps_range"](s, N, L * p_have, L * p, xi_seed, m)
        if not include_diag:
            K["jdiag_add"](J, N, L, p_have, p, xi_seed, As)
        p_have = p

        ARE = m0 = 0.0
        INI = FIN = -1
        for t in range(TOTTIME + TRANSIENT):
            idx = np.flatnonzero(rng.random(N) < gamma).astype(np.int64)
            n = len(idx)
            h = K["field"](H, m, idx, n, N, L, p, xi_seed, As)
            if not include_diag:
                h -= J[idx] * s[idx]
            new = np.where(rng.random(n) * 2.0 - 1.0 < np.tanh(beta * h), 1.0, -1.0).astype(np.float32)
            ds = new - s[idx]
            ch = ds != 0
            if ch.any():
                K["upd"](m, ds[ch], idx[ch], int(ch.sum()), N, L, p, xi_seed)
                s[idx] = new
            if t >= TRANSIENT:
                area = (m[:L * p].reshape(p, L).astype(np.float64) ** 2).sum(1)
                that = int(np.argmax(area))
                ARE += area[that]
                m0 += area[0]
                if t < MEASURE_START:
                    INI = that
                else:
                    FIN = that
        rows.append((p, ARE / TOTTIME, m0 / TOTTIME, INI, FIN))
        p += P_STEP
        if not (FIN == 0 and p <= P2):
            break

    secs = time.time() - t_start
    r = np.array(rows, dtype=float)
    p_arr, fin = r[:, 0].astype(int), r[:, 4].astype(int)
    p_ok = int(p_arr[fin == 0].max()) if (fin == 0).any() else 0
    alpha_c = 2 * (p_ok - 1) / N if p_ok else 0.0       # p_ok - 1 disorder blocks of 2 patterns
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        np.savez(f,
                 # per load p: number of blocks, <max_g |m_g|^2>, <|m_0|^2>, winner at
                 # t = MEASURE_START - 1 and at the last step
                 p=p_arr, m2_max=r[:, 1], m0_sq=r[:, 2],
                 INI=r[:, 3].astype(int), FIN=fin,
                 # summary: last load with the target retrieved, alpha_c = 2 (p_ok - 1) / N
                 p_ok=p_ok, alpha_c=alpha_c,
                 # parameters and provenance
                 N=N, P2=P2, beta=beta, theta0=theta0, sigma=sigma, gamma=gamma,
                 seed=seed, include_diag=include_diag,
                 tottime=TOTTIME, transient=TRANSIENT, measure_start=MEASURE_START, p_step=P_STEP,
                 block_angles=ang[:p_arr.max()].astype(np.float32),
                 runtime_s=secs, code="partial_coherence_sweep.py")
    os.replace(tmp, path)
    return secs


def _worker(args):
    return args[-1], run_point(*args)


# =============================================================================
# Main
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, default=50_000, help="number of spins (default: %(default)s)")
    ap.add_argument("--P2", type=int, default=None,
                    help="maximum number of blocks (default: 0.16 N, i.e. alpha up to 0.32)")
    ap.add_argument("--gamma", type=float, default=0.1,
                    help="update probability Delta (default: %(default)s)")
    ap.add_argument("--betas", type=float, nargs="+", default=BETAS,
                    help="inverse temperatures (default: %(default)s)")
    ap.add_argument("--thetas", type=int, nargs="+", default=THETA_K,
                    help="eigenphases phi = k pi / 100, given as k (default: %(default)s)")
    ap.add_argument("--sigmas", nargs="+", default=SIGMAS,
                    help="standard deviations sigma_phi (default: 0.001 0.5 ... 5.0)")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS,
                    help="realisations (default: 0 ... 9); outputs go to <outdir>/seed<k>/")
    ap.add_argument("--include-diag", action="store_true",
                    help="keep the self-couplings J_ii (default: J_ii = 0)")
    ap.add_argument("--outdir", default=None,
                    help="output folder (default: cache/partial_coherence_micro/N<N>_gamma<g>_Jii<0|kept>)")
    ap.add_argument("--jobs", type=int, default=12, help="runs in parallel (default: %(default)s)")
    ap.add_argument("--threads-per-job", type=int, default=1,
                    help="numba threads per run (default: %(default)s)")
    ap.add_argument("--list", action="store_true", help="print the task table and exit")
    ap.add_argument("--task", type=int, default=None,
                    help="run only this entry of the task table (e.g. $SLURM_ARRAY_TASK_ID)")
    a = ap.parse_args()

    P2 = a.P2 or max(1, round(0.16 * a.N))
    outdir = a.outdir or default_outdir(a.N, a.gamma, a.include_diag)
    os.environ["NUMBA_NUM_THREADS"] = str(a.threads_per_job)   # inherited by the workers
    table = task_table(a.betas, a.thetas, a.sigmas, a.seeds)

    if a.list:
        for i, (seed, b, k, sg) in enumerate(table):
            print(i, seed, b, f"{k / 100:.2f}", sg)
        return
    if a.task is not None:
        if not 0 <= a.task < len(table):
            sys.exit(f"--task must be in 0..{len(table) - 1} (see --list)")
        table = [table[a.task]]

    tasks = []
    for seed, b, k, sg in table:
        d = os.path.join(outdir, f"seed{seed}")
        path = os.path.join(d, out_name(k, b, sg))
        if os.path.exists(path):
            continue
        os.makedirs(d, exist_ok=True)
        tasks.append((a.N, P2, b, k * np.pi / 100, float(sg), a.gamma,
                      run_seed(seed, b, k, sg), a.include_diag, path))
    total = len(tasks)
    print(f"N={a.N} P2={P2} gamma={a.gamma} J_ii={'kept' if a.include_diag else '0'} -> {outdir}\n"
          f"{total} runs to do | jobs={a.jobs} x {a.threads_per_job} threads | Start: {time.ctime()}",
          flush=True)
    if total == 0:
        return
    if total == 1 or a.jobs == 1:
        for t in tasks:
            secs = run_point(*t)
            print(f"done: {os.path.relpath(t[-1], outdir)}  ({secs:.0f} s)  {time.strftime('%H:%M:%S')}",
                  flush=True)
        return

    import multiprocessing as mp
    done = 0
    with ProcessPoolExecutor(max_workers=a.jobs, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(_worker, t) for t in tasks]
        for f in as_completed(futs):
            path, secs = f.result()
            done += 1
            print(f"[{done}/{total}] done: {os.path.relpath(path, outdir)}  ({secs:.0f} s)  "
                  f"{time.strftime('%H:%M:%S')}", flush=True)
    print(f"All {total} runs complete\nEnd: {time.ctime()}")


if __name__ == "__main__":
    main()
