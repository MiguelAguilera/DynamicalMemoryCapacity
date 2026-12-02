"""
memory_capacity.py -- Critical capacity alpha_c(T) for 2D limit-cycle attractors (Fig. 1).

Computes the critical memory load alpha_c as a function of temperature
T = 1/beta for 2x2 rotation matrices A^0 = Omega_phi at several eigenphases phi,
using both the mean-field (MF) theory and microscopic spin simulations
(N = 500,000). alpha_c is found by bisection on alpha: it is the largest load
for which the retrieval overlap ||m|| exceeds half its value at alpha = 0
(End Matter, "Calculation of the memory load capacity").

Two settings are selected by EIGENVALUE_MODE:

- "coherent"  : all disorder blocks equal A^0 (coherent eigenphases). MF is
                solved by Monte Carlo sampling of the effective single-spin
                process (MeanFieldHopfieldMC, n_reps_mf replicates) -> Fig. 1a.
- "isotropic" : disorder blocks are random rotations with eigenphases drawn
                uniformly in [0, 2pi) (K = 0). MF is solved directly with
                Gaussian averages (MeanFieldHopfield) -> Fig. 1b.

Speed-ups relative to the plain bisection, all based on monotonicity:

1. beta is swept DOWNWARD (low T first). An alpha that was unstable at a larger
   beta is unstable at a smaller beta, so every bisection midpoint above the
   inherited bound is inferred as "unstable" instead of simulated. This skips
   the expensive high-alpha simulations (including the alpha_max probe).
   The bisection itself is unchanged: same dyadic midpoints, same final cell,
   so results and cache entries match the plain bisection when ||m|| is monotone.

2. For the mean-field Monte Carlo replicates, the inherited bound is the MAX
   over replicates of the previous upper bracket, so a single noisy replicate
   cannot tighten the bound for the others. Each microscopic seed inherits its
   own previous bracket. A note is printed whenever an inferred bound decides
   the final bracket.

3. Optional theta carry-over: thetas are processed from largest alpha_c (phi=0) to
   smallest, and the first point of each curve (beta_max, shared by all curves)
   inherits the bound from the previous theta at beta_max. Only the first theta
   then pays for the alpha_max probe. This assumes alpha_c decreases with |theta|.

Notation: `theta` in this script is the eigenphase phi of the paper; `K` is the
length of the tail window used to average ||m|| (not the retarded kernel K).

Usage
-----
    python memory_capacity.py                   # Fig. 1b (isotropic, default)
    python memory_capacity.py --mode coherent   # Fig. 1a
    python memory_capacity.py --help            # all options (sizes, ranges, ...)

    Subsets are selected with lists (omitted = all), e.g.
    python memory_capacity.py --kind micro --thetas 0.05 --seeds 0 1000
    python memory_capacity.py --kind micro --thetas 0.05 --seeds 0 --check-only
    (run from the repository root)

Outputs
-------
    img/Fig1a.pdf                   # --mode coherent
    img/Fig1b.pdf                   # --mode isotropic
    cache/{mf,mf_coherent,micro,micro_coherent}/   # per-point ||m|| cache
"""

import argparse
import os
import sys
from statistics import NormalDist

import numpy as np

from core.spin_simulation import run_spin_simulation
from core.rotation_matrices import rotation_matrix_2D

# torch is needed by the mean-field solvers only. The microscopic simulation is
# numpy/numba, so a microscopic-only run (e.g. a cluster job with --kind micro)
# works without it.
try:
    import torch
    from core.meanfield_isotropic import MeanFieldHopfield
    from core.meanfield_montecarlo import MeanFieldHopfieldMC
    HAVE_TORCH = True
except ImportError:
    torch = None
    HAVE_TORCH = False

# matplotlib (and seaborn, for the style) are needed to draw the figure only.
try:
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except ImportError:
    plt = None
    HAVE_MPL = False

# SciPy is optional: it is only used for Student-t quantiles in "ci95" error bars.
try:
    from scipy.stats import t as student_t
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

# Plot style (LaTeX rendering; requires a working LaTeX installation)
if HAVE_MPL:
    try:
        import seaborn as sns
        sns.set_style("white")
    except ImportError:
        print("[memory_capacity] seaborn not installed; using the matplotlib default style")
    plt.rc("text", usetex=True)
    plt.rc("font", size=18, family="serif", serif=["latin modern roman"])
    plt.rc("legend", fontsize=14)
    plt.rc("text.latex", preamble=r"\usepackage{amsmath,bm,newtxmath,newtxtext}")


# =============================================================================
# Global parameters
# =============================================================================

EIGENVALUE_MODE = "isotropic"  # "isotropic" (Fig. 1b) or "coherent" (Fig. 1a)

# MC samples of the effective single-spin process for MeanFieldHopfieldMC
# (used only in coherent mode)
Nsamples = 20_000
Nextra = 1000

# Alpha search interval
alpha_min = 0.0
alpha_max = 0.3

# Beta grid construction
Nbeta = 2**4
beta_max = 50.0

# Toggle microscopic simulation (and its plotting)
RUN_MICRO = True

# Cache overwrite flags
overwrite_mf = False
overwrite_micro = False

# Model / simulation parameters
Delta = 0.1  # update probability Δ
if EIGENVALUE_MODE == "isotropic":
    T = 1_000  # number of time steps
elif EIGENVALUE_MODE == "coherent":
    T = 1_000

K = 50  # tail window: ||m|| is the RMS overlap over the last K steps
L = 2   # passed as `L` to the solvers; also the number of overlap components in ||m||

# Optional truncation of the response range in MeanFieldHopfieldMC
# (`varrho` = χ in the paper); None means no truncation.
MAX_RANGE_VARRHO_coherent = None

# Spin simulation settings
N_spin = 500_000

# Eigenphases phi of the target rotation A^0 = Omega_phi
thetas = np.pi * np.array([0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.0])

# Replicates for MF MC (coherent mode only; ignored in isotropic mode)
n_reps_mf = 10
# Replicates for microscopic simulation
n_reps = 10

fill_bars = False  # If True, show micro error bars as filled regions instead of horizontal bars

# Random seeds (kept deterministic)
seed = 0
if HAVE_TORCH:
    torch.manual_seed(seed)
np.random.seed(seed)

# Threshold fractions (relative to amplitude at alpha ~ 0)
mf_fraction = 0.5
micro_fraction = 0.5

# Bisection settings
max_bisect_iter = 10
alpha_tol = 1e-4  # Note: 0.3 / 2**10 ~ 2.9e-4, so max_bisect_iter sets the resolution

# Error bar choice: "std", "sem", or "ci95"
micro_err_mode = "std"
micro_ci_level = 0.95

# Error bar choice for MF MC replicates
mf_mc_err_mode = "std"
mf_mc_ci_level = 0.95


# =============================================================================
# Monotonicity-based skipping
# =============================================================================

# Inherited bound: the largest unstable alpha found across seeds (or MF-MC
# replicates) at the previous beta.

# Process thetas from largest alpha_c (phi = 0) to smallest and seed the first
# point of each curve (beta_max) with the bound of the previous theta at beta_max.
USE_THETA_CARRY = True

# Simulation counters, per kind: number of real simulations and sum of alpha
# (sum of alpha is a rough cost proxy, since micro cost grows with P = alpha N)
SIM_STATS = {}


def _record_sim(kind: str, alpha: float, computed: bool = False) -> None:
    """Count evaluations requested by the bisection and real (non-cached) computations.

    Parameters
    ----------
    kind : str
        Simulation stream ("mf", "mf_coherent", "micro", "micro_coherent").
    alpha : float
        Memory load of the evaluation.
    computed : bool
        If True, count a real computation; otherwise a bisection request.
    """
    st = SIM_STATS.setdefault(
        kind, {"n_req": 0, "alpha_req": 0.0, "n_comp": 0, "alpha_comp": 0.0}
    )
    if computed:
        st["n_comp"] += 1
        st["alpha_comp"] += float(alpha)
    else:
        st["n_req"] += 1
        st["alpha_req"] += float(alpha)


def inherited_bound(prev_his):
    """Return the unstable-region bound inherited from the previous beta.

    The bound is the largest previous upper bracket across seeds.

    Parameters
    ----------
    prev_his : list of float or None
        Previous upper brackets (one per seed). None means that stream gave no
        valid unstable point (e.g. stable at alpha_max, or no previous point),
        in which case no bound is returned.

    Returns
    -------
    float or None
        Inherited bound, or None if any stream has no valid bracket.
    """
    if len(prev_his) == 0 or any(h is None for h in prev_his):
        return None
    return float(max(prev_his))


# =============================================================================
# Simple disk cache (MF / micro kept separate)
# =============================================================================

# One npz file per (kind, theta, Delta, T, K, L[, seed]) holding a
# {"beta=...|alpha=..." -> ||m||} dictionary.
CACHE_ROOT = "cache"  # Folder created automatically
KEY_DECIMALS = 10

# --check-only: replay the bisection from the cache and stop at the first
# missing entry instead of computing it (set from the command line).
CHECK_ONLY = False


def _tag_float(x: float, nd: int = 10) -> str:
    """Format a float into a filename-safe token (replace '.' with 'p')."""
    return f"{x:.{nd}f}".replace(".", "p")


def _theta_tag(theta: float) -> str:
    """Store theta in units of pi for readability and stability in filenames."""
    return _tag_float(theta / np.pi, 10)


def _cache_path(
    kind: str,
    theta: float,
    Delta: float,
    T: int,
    K: int,
    L: int,
    N_spin: int | None = None,
    seed_micro: int | None = None,
    Nsamples: int | None = None,
    seed_mf: int | None = None,
    Nextra: int | None = None,
) -> str:
    """Build a cache filename from the model/simulation parameters.

    MF and micro caches are stored in separate subfolders of CACHE_ROOT.
    For micro kinds the cache is per seed (N_spin and seed_micro in the name);
    for "mf_coherent", Nsamples, Nextra and seed_mf are included.

    Returns
    -------
    str
        Path ``CACHE_ROOT/<kind>/<parameter tag>.npz``.
    """
    fname = (
        f"thetaPi={_theta_tag(theta)}"
        f"_Delta={_tag_float(Delta, 6)}"
        f"_T={T}_K={K}_L={L}"
    )

    if kind in ("micro", "micro_coherent"):
        if N_spin is None or seed_micro is None:
            raise ValueError(f"For kind='{kind}', N_spin and seed_micro must be provided")
        fname += f"_Nspin={N_spin}_seed={seed_micro}"

    if kind == "mf_coherent":
        if Nsamples is None or seed_mf is None:
            raise ValueError("For kind='mf_coherent', Nsamples and seed_mf must be provided")
        fname += f"_Nsamples={Nsamples}_Nextra={Nextra}_seed={seed_mf}"

    fname += ".npz"
    return os.path.join(CACHE_ROOT, kind, fname)


def _load_cache(path: str) -> dict[str, float]:
    """Load {key -> value} dict from npz cache file. Return empty dict if missing."""
    if not os.path.exists(path):
        return {}
    data = np.load(path, allow_pickle=True)
    keys = data["keys"].tolist()
    vals = data["vals"].tolist()
    return dict(zip(keys, vals))


def _save_cache(path: str, d: dict[str, float]) -> None:
    """Write {key -> value} dict to npz cache file.

    The file is written to a temporary name and then renamed, so a run that is
    killed mid-write (e.g. a cluster job hitting its time limit) cannot leave a
    truncated cache file behind.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = np.array(list(d.keys()), dtype=object)
    vals = np.array([d[k] for k in d.keys()], dtype=float)
    tmp = f"{path}.tmp{os.getpid()}.npz"
    np.savez(tmp, keys=keys, vals=vals)
    os.replace(tmp, path)


def _make_key(beta: float, alpha: float) -> str:
    """Create a stable string key for caching, rounding inputs to KEY_DECIMALS."""
    b = np.round(float(beta), KEY_DECIMALS)
    a = np.round(float(alpha), KEY_DECIMALS)
    return f"beta={b:.{KEY_DECIMALS}f}|alpha={a:.{KEY_DECIMALS}f}"


def cached_m_norm(
    kind: str,
    theta: float,
    beta: float,
    alpha: float,
    compute_fn,
    N_spin_cache: int | None = None,
    seed_micro_cache: int | None = None,
    Nsamples_cache: int | None = None,
    seed_mf_cache: int | None = None,
    Nextra_cache: int | None = None,
    overwrite: bool = False,
):
    """Return ||m|| at (beta, alpha), reading/writing the disk cache.

    For micro and mf_coherent the cache is per seed, so no averaging is done
    inside the cache layer.

    Parameters
    ----------
    kind : str
        Cache subfolder / simulation stream.
    theta : float
        Eigenphase phi of A^0.
    beta, alpha : float
        Inverse temperature and memory load.
    compute_fn : callable
        ``compute_fn(beta, alpha) -> ||m||``, called on a cache miss.
    N_spin_cache, seed_micro_cache, Nsamples_cache, seed_mf_cache, Nextra_cache
        Extra parameters that enter the cache filename (see `_cache_path`).
    overwrite : bool
        Recompute and overwrite the cached value even if present.

    Returns
    -------
    float
        ||m|| (from the cache or freshly computed).
    """
    path = _cache_path(
        kind, theta, Delta, T, K, L,
        N_spin=N_spin_cache,
        seed_micro=seed_micro_cache,
        Nsamples=Nsamples_cache,
        seed_mf=seed_mf_cache,
        Nextra=Nextra_cache,
    )
    cache = _load_cache(path)
    key = _make_key(beta, alpha)

    if (not overwrite) and (key in cache):
        return cache[key]

    if CHECK_ONLY:
        # Replay mode: report the first entry this stream still needs and stop
        # (exit code 2 = work left; read by slurm/submit_missing.sh).
        print(f"[CACHE MISS {kind}] {path} | {key} | n={len(cache)}")
        print("INCOMPLETE")
        sys.exit(2)

    val = float(compute_fn(beta, alpha))
    _record_sim(kind, alpha, computed=True)
    existed_before = key in cache
    cache[key] = val
    _save_cache(path, cache)

    if overwrite and existed_before:
        print(f"[CACHE OVERWRITE {kind}] {path} | {key} | n={len(cache)}")
    else:
        print(f"[CACHE SAVE {kind}] {path} | n={len(cache)}")
    return val


# =============================================================================
# Error bar helpers
# =============================================================================

def _tcrit_95_fallback(df: int) -> float:
    """Return the 97.5th percentile of Student's t for df = 1..30 (1.96 otherwise).

    Used only if SciPy is unavailable and conf_level = 0.95.
    """
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
        26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
    }
    return table.get(df, 1.96)


def compute_errorbar(vals, mode: str = "std", conf_level: float = 0.95) -> float:
    """Compute an error bar from replicate values (non-finite values ignored).

    Parameters
    ----------
    vals : array_like
        Replicate values.
    mode : {"std", "sem", "ci95"}
        - "std": sample standard deviation (Bessel-corrected)
        - "sem": standard error of the mean
        - "ci95": half-width of the confidence interval for the mean
    conf_level : float
        Confidence level for "ci95".

    Returns
    -------
    float
        Error bar; 0.0 if fewer than two finite values.
    """
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]

    n = len(vals)
    if n <= 1:
        return 0.0

    s = np.std(vals, ddof=1)

    if mode == "std":
        return float(s)

    if mode == "sem":
        return float(s / np.sqrt(n))

    if mode == "ci95":
        if not (0.0 < conf_level < 1.0):
            raise ValueError("conf_level must satisfy 0 < conf_level < 1.")

        sem = s / np.sqrt(n)
        alpha = 1.0 - conf_level

        if HAVE_SCIPY:
            tcrit = float(student_t.ppf(1.0 - alpha / 2.0, df=n - 1))
        elif np.isclose(conf_level, 0.95):
            tcrit = _tcrit_95_fallback(n - 1)
        else:
            tcrit = float(NormalDist().inv_cdf(1.0 - alpha / 2.0))

        return float(tcrit * sem)

    raise ValueError(f"Unknown error mode: {mode}. Use 'std', 'sem', or 'ci95'.")


def errorbar_mode_label(mode: str, conf_level: float = 0.95) -> str:
    """Return a short legend label for an error-bar mode."""
    if mode == "std":
        return "STD"
    if mode == "sem":
        return "SEM"
    if mode == "ci95":
        return f"{int(round(100 * conf_level))}% CI"
    raise ValueError(f"Unknown error mode: {mode}.")


def finite_mean(vals) -> float:
    """Return the mean of the finite values (NaN if none), without runtime warnings."""
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return np.nan
    return float(np.mean(vals))


# =============================================================================
# Helper functions (raw compute)
# =============================================================================

def mf_m_norm_compute(theta, beta, alpha, K: int = 10):
    """Run the isotropic MF equations and return the RMS overlap ||m||.

    Parameters
    ----------
    theta : float
        Eigenphase phi of the target rotation A^0 = Omega_phi.
    beta, alpha : float
        Inverse temperature and memory load.
    K : int
        Tail window: ||m|| = sqrt(<|m_t|^2>) over the last K time steps.

    Returns
    -------
    float
        ||m||.
    """
    A0 = rotation_matrix_2D(theta)

    sim = MeanFieldHopfield(
        beta=float(beta),
        alpha=float(alpha),
        A0=A0,
        T=T,
        L=L,
        Delta=Delta,
    )
    sim.run()

    # ||m||^2 per time step is the diagonal of the Gram matrix of the last K overlaps
    m_hist_mf = sim.ms
    m_last_mf = m_hist_mf[-K:, :]
    Kdiag = torch.diag(m_last_mf @ m_last_mf.T)
    return float(torch.mean(Kdiag).sqrt())


def micro_m_norm_compute_single_seed(theta, beta, alpha, seed_micro: int, K: int = 10):
    """Run one microscopic spin simulation (isotropic disorder) and return ||m||.

    Disorder blocks are random rotations (default of `run_spin_simulation`).
    Arguments as in `mf_m_norm_compute`; `seed_micro` seeds the simulation.
    """
    A0 = rotation_matrix_2D(theta)

    out = run_spin_simulation(
        N=N_spin,
        T=T,
        beta=float(beta),
        alpha=float(alpha),
        A0=A0,
        Delta=Delta,
        seed=seed_micro,
        m1_init=None,
        plot=False,
        mem=None,
        verbose=False,
    )

    # Keep only the L target-pattern overlaps over the last K steps
    m_hist_micro = out["m_hist"]
    m_last_micro = m_hist_micro[:L, -K:].T
    Kmat = np.diag(m_last_micro @ m_last_micro.T)
    return float(np.mean(Kmat) ** 0.5)


def mf_m_norm_compute_coherent_seeded(theta, beta, alpha, seed_mf: int, K: int = 10):
    """Run the coherent MF equations (Monte Carlo, MeanFieldHopfieldMC) and return ||m||.

    The single-spin process is sampled with `Nsamples` samples using random
    seed `seed_mf`. Other arguments as in `mf_m_norm_compute`.
    """
    torch.manual_seed(seed_mf)
    np.random.seed(seed_mf)

    A0 = rotation_matrix_2D(theta)

    sim = MeanFieldHopfieldMC(
        beta=float(beta),
        alpha=float(alpha),
        A0=A0,
        T=T,
        L=L,
        Delta=Delta,
        Nsamples=Nsamples,
        mode="coherent",
        max_range_varrho=MAX_RANGE_VARRHO_coherent,
        phi=theta,
        Nextra=Nextra,
    )
    sim.run()

    m_hist_mf = sim.ms
    m_last_mf = m_hist_mf[-K:, :]
    Kdiag = torch.diag(m_last_mf @ m_last_mf.T)
    return float(torch.mean(Kdiag).sqrt())


def micro_m_norm_compute_single_seed_coherent(theta, beta, alpha, seed_micro: int, K: int = 10):
    """Run one microscopic spin simulation with Au = A0 (coherent eigenphases) and return ||m||.

    All disorder blocks equal the target rotation A^0. Arguments as in
    `micro_m_norm_compute_single_seed`.
    """
    A0 = rotation_matrix_2D(theta)

    out = run_spin_simulation(
        N=N_spin,
        T=T,
        beta=float(beta),
        alpha=float(alpha),
        A0=A0,
        Au=A0,
        Delta=Delta,
        seed=seed_micro,
        m1_init=None,
        plot=False,
        mem=None,
        verbose=False,
    )

    m_hist_micro = out["m_hist"]
    m_last_micro = m_hist_micro[:L, -K:].T
    Kmat = np.diag(m_last_micro @ m_last_micro.T)
    return float(np.mean(Kmat) ** 0.5)


# =============================================================================
# Cached wrappers
# =============================================================================

def mf_m_norm(theta, beta, alpha, K: int = 10, overwrite: bool = False):
    """Cached mean-field ||m||."""
    return cached_m_norm(
        kind="mf",
        theta=theta,
        beta=beta,
        alpha=alpha,
        compute_fn=lambda b, a: mf_m_norm_compute(theta, b, a, K=K),
        overwrite=overwrite,
    )


def micro_m_norm_single_seed(theta, beta, alpha, seed_micro: int, K: int = 10, overwrite: bool = False):
    """Cached microscopic ||m|| for a single seed."""
    return cached_m_norm(
        kind="micro",
        theta=theta,
        beta=beta,
        alpha=alpha,
        compute_fn=lambda b, a: micro_m_norm_compute_single_seed(theta, b, a, seed_micro=seed_micro, K=K),
        N_spin_cache=N_spin,
        seed_micro_cache=seed_micro,
        overwrite=overwrite,
    )


def mf_m_norm_coherent_seeded(theta, beta, alpha, seed_mf: int, K: int = 10, overwrite: bool = False):
    """Cached mean-field ||m|| in coherent mode, per seed."""
    return cached_m_norm(
        kind="mf_coherent",
        theta=theta,
        beta=beta,
        alpha=alpha,
        compute_fn=lambda b, a: mf_m_norm_compute_coherent_seeded(theta, b, a, seed_mf=seed_mf, K=K),
        Nsamples_cache=Nsamples,
        seed_mf_cache=seed_mf,
        Nextra_cache=Nextra,
        overwrite=overwrite,
    )


def micro_m_norm_single_seed_coherent(theta, beta, alpha, seed_micro: int, K: int = 10, overwrite: bool = False):
    """Cached microscopic ||m|| for a single seed in coherent mode (Au=A0)."""
    return cached_m_norm(
        kind="micro_coherent",
        theta=theta,
        beta=beta,
        alpha=alpha,
        compute_fn=lambda b, a: micro_m_norm_compute_single_seed_coherent(theta, b, a, seed_micro=seed_micro, K=K),
        N_spin_cache=N_spin,
        seed_micro_cache=seed_micro,
        overwrite=overwrite,
    )


# m_func factories (avoid late-binding issues with lambdas inside loops).
# Each returns a function m_func(beta, alpha) -> ||m|| for the bisection.

def make_mf_m_func(theta):
    """Return m_func(beta, alpha) for the cached isotropic MF."""
    return lambda b, a: mf_m_norm(theta, b, a, K=K, overwrite=overwrite_mf)


def make_mf_conj_m_func(theta, seed_mf):
    """Return m_func(beta, alpha) for the cached coherent MF-MC with seed `seed_mf`."""
    return lambda b, a: mf_m_norm_coherent_seeded(theta, b, a, seed_mf=seed_mf, K=K, overwrite=overwrite_mf)


def make_micro_m_func(theta, seed_micro):
    """Return m_func(beta, alpha) for the cached micro simulation (mode set by EIGENVALUE_MODE)."""
    if EIGENVALUE_MODE == "coherent":
        return lambda b, a: micro_m_norm_single_seed_coherent(
            theta, b, a, seed_micro=seed_micro, K=K, overwrite=overwrite_micro
        )
    return lambda b, a: micro_m_norm_single_seed(
        theta, b, a, seed_micro=seed_micro, K=K, overwrite=overwrite_micro
    )


# =============================================================================
# Bisection with inferred outcomes
# =============================================================================

# Extra halvings allowed when no stable point is found within max_bisect_iter.
# Smallest alpha probed: alpha_max / 2**(max_bisect_iter + max_refine_iter).
# Keep it above ~1e-9 so cache keys (KEY_DECIMALS = 10) stay distinct.
max_refine_iter = 14
# After the refinement finds a stable point, bracket [a, 2a]; these extra
# halvings set the relative precision (3 -> bracket width a/8).
refine_rel_iter = 3


def bisection_alpha_c(
    beta,
    m_func,
    fraction,
    known_unstable=None,
    kind: str = "",
):
    """Find alpha_c(beta) by bisection on alpha in [alpha_min, alpha_max].

    alpha_c is the largest alpha such that ||m|| > fraction * m(alpha_min).

    Stage 1 is the plain dyadic bisection (max_bisect_iter steps), so all
    requested points coincide with the plain bisection and with the cache.
    Outcomes implied by the inherited bound are inferred instead of simulated:
        alpha >= known_unstable  -> unstable

    Stage 2 runs only if stage 1 found no stable point (alpha_c below the
    resolution alpha_max / 2**max_bisect_iter): keep halving the upper end
    until a stable point appears, then refine refine_rel_iter more steps.
    All stage-2 points are still dyadic midpoints of [alpha_min, alpha_max].

    m0 = m(alpha_min) is computed lazily, only when a real simulation is needed.

    Parameters
    ----------
    beta : float
        Inverse temperature.
    m_func : callable
        ``m_func(beta, alpha) -> ||m||``.
    fraction : float
        Retrieval threshold as a fraction of m(alpha_min).
    known_unstable : float or None
        Upper bound inherited from the previous beta (or phi): larger alphas
        are inferred unstable without simulating.
    kind : str
        Stream label, used for counters and messages.

    Returns
    -------
    alpha_c : float
        Midpoint of the final bracket. If still no stable point after the
        refinement, the midpoint of [alpha_min, hi] (an upper-bounded estimate).
        alpha_max if stable at alpha_max. NaN if m0 <= 0.
    lo : float
        Upper end of the stable side of the final bracket.
    hi : float or None
        Lower end of the unstable side; None if no unstable point was established.
    """
    # Mutable holder so the nested helpers can set the lazily computed threshold
    state = {"thr": None}

    def threshold():
        """Return fraction * m0, computing m0 on first use (inf if m0 <= 0)."""
        if state["thr"] is None:
            m0 = m_func(beta, alpha_min)
            _record_sim(kind, alpha_min)
            if m0 <= 0:
                print(f"[beta={beta:.3f}] Warning: m0 <= 0 ({m0:.4e}), alpha_c will be NaN.")
                state["thr"] = np.inf
            else:
                state["thr"] = fraction * m0
                print(f"[beta={beta:.3f}] m0={m0:.4f}, threshold={state['thr']:.4f}")
        return state["thr"]

    def thr_invalid():
        """Return True if m0 has been computed and was non-positive."""
        return state["thr"] is not None and not np.isfinite(state["thr"])

    def is_stable(alpha):
        """Return True if retrieval survives at `alpha` (inferred from bounds when possible)."""
        if alpha <= alpha_min:
            return True
        if known_unstable is not None and alpha >= known_unstable:
            print(f"  alpha={alpha:.6f}: skipped, not simulated (assumed unstable: alpha >= {known_unstable:.6f}, already unstable at previous beta)")
            return False
        thr = threshold()
        if not np.isfinite(thr):
            return False
        m = m_func(beta, alpha)
        _record_sim(kind, alpha)
        print(f"  alpha={alpha:.6f}, ||m||={m:.4f}")
        return m > thr

    if is_stable(alpha_max):
        print(f"[beta={beta:.3f}] stable at alpha_max. Returning alpha_max={alpha_max:.4f} as lower bound.")
        return alpha_max, alpha_max, None

    # --- Stage 1: plain dyadic bisection (unchanged, cache-compatible) ---
    lo, hi = alpha_min, alpha_max
    never_stable = True

    for it in range(max_bisect_iter):
        mid = 0.5 * (lo + hi)
        if is_stable(mid):
            lo = mid
            never_stable = False
        else:
            hi = mid

        if (hi - lo) < alpha_tol:
            break

    # --- Stage 2: refinement below the stage-1 resolution ---
    refined = False
    if never_stable and not thr_invalid():
        print(f"[beta={beta:.3f}] ({kind}) no stable point above {hi:.3e}, refining below resolution")
        for it in range(max_refine_iter):
            mid = 0.5 * (lo + hi)  # lo == alpha_min here
            if is_stable(mid):
                lo = mid
                never_stable = False
                refined = True
                break
            hi = mid
            if thr_invalid():
                break

        if refined:
            # Bracket is [a, 2a]; a few more halvings for relative precision
            for it in range(refine_rel_iter):
                mid = 0.5 * (lo + hi)
                if is_stable(mid):
                    lo = mid
                else:
                    hi = mid

    # --- Diagnostics ---
    if known_unstable is not None and hi >= known_unstable:
        print(
            f"[beta={beta:.3f}] NOTE ({kind}): inherited bound active "
            f"(hi={hi:.5e} >= bound={known_unstable:.5e}); "
            f"alpha_c is pinned at the previous beta's bracket"
        )

    # --- Result ---
    if thr_invalid():
        # m0 <= 0: outcomes above were not informative, so return no bracket
        print("  -> alpha_c = nan (m0 <= 0)")
        return np.nan, alpha_min, None

    if never_stable:
        alpha_c = 0.5 * (alpha_min + hi)
        print(
            f"  -> NOTE ({kind}): no stable point down to {hi:.3e}; "
            f"returning {alpha_c:.3e} (alpha_c < {hi:.3e})"
        )
    else:
        alpha_c = 0.5 * (lo + hi)
        print(f"  -> alpha_c ≈ {alpha_c:.6f}")

    return alpha_c, lo, hi


# =============================================================================
# Main: bisection sweep over (theta, beta)
# =============================================================================

if __name__ == "__main__":
    # --- command-line arguments (defaults are the values set above) ---
    parser = argparse.ArgumentParser(
        description="Critical capacity alpha_c(T) of 2D limit cycles (Fig. 1)."
    )
    parser.add_argument("--mode", choices=["isotropic", "coherent"], default=EIGENVALUE_MODE,
                        help="eigenphases of the disorder blocks: 'isotropic' (Fig. 1b) "
                             "or 'coherent' (Fig. 1a) (default: %(default)s)")
    parser.add_argument("--thetas", type=float, nargs="+", default=None, metavar="PHI",
                        help="eigenphases phi of A^0, in units of pi "
                             "(default: 0.3 0.25 0.2 0.15 0.1 0.05 0)")
    parser.add_argument("--Nbeta", type=int, default=Nbeta,
                        help="number of temperature steps per curve (default: %(default)s)")
    parser.add_argument("--beta-max", type=float, default=beta_max,
                        help="largest inverse temperature (default: %(default)s)")
    parser.add_argument("--alpha-max", type=float, default=alpha_max,
                        help="upper end of the bisection interval (default: %(default)s)")
    parser.add_argument("--max-bisect-iter", type=int, default=max_bisect_iter,
                        help="bisection steps (default: %(default)s)")
    parser.add_argument("--Delta", type=float, default=Delta,
                        help="update probability (default: %(default)s)")
    parser.add_argument("--T", type=int, default=T,
                        help="time steps per run (default: %(default)s)")
    parser.add_argument("--K", type=int, default=K,
                        help="tail window for ||m|| (default: %(default)s)")
    parser.add_argument("--Nsamples", type=int, default=Nsamples,
                        help="MC samples, coherent mode (default: %(default)s)")
    parser.add_argument("--n-reps-mf", type=int, default=n_reps_mf,
                        help="MF-MC replicates, coherent mode (default: %(default)s)")
    parser.add_argument("--N-spin", type=int, default=N_spin,
                        help="spins in the microscopic simulation (default: %(default)s)")
    parser.add_argument("--micro-seeds", "--seeds", dest="seeds", type=int, nargs="+",
                        default=None, metavar="SEED",
                        help="seeds of the microscopic replicates "
                             f"(default: {n_reps} replicates, seeds 0 1000 ... {1000 * (n_reps - 1)})")
    parser.add_argument("--overwrite-mf", action="store_true",
                        help="recompute MF results even if cached")
    parser.add_argument("--overwrite-micro", action="store_true",
                        help="recompute microscopic results even if cached")

    # What to run. Defaults = everything; give lists to run a subset, e.g. one
    # cluster job per (phi, seed): --kind micro --thetas 0.05 --seeds 0
    parser.add_argument("--kind", choices=("both", "mf", "micro"), default="both",
                        help="mean-field ('mf'), microscopic ('micro') or both (default)")
    parser.add_argument("--check-only", action="store_true",
                        help="compute nothing: exit 0 if everything selected is already "
                             "cached, else print the first missing entry and exit 2")
    parser.add_argument("--no-plot", action="store_true",
                        help="stop after filling the cache, without plotting")
    args = parser.parse_args()

    EIGENVALUE_MODE = args.mode
    if args.thetas is not None:
        thetas = np.pi * np.array(args.thetas)
    Nbeta = args.Nbeta
    beta_max = args.beta_max
    alpha_max = args.alpha_max
    max_bisect_iter = args.max_bisect_iter
    Delta = args.Delta
    T = args.T
    K = args.K
    Nsamples = args.Nsamples
    n_reps_mf = args.n_reps_mf
    N_spin = args.N_spin
    MICRO_SEEDS = (list(args.seeds) if args.seeds is not None
                   else [seed + 1000 * k for k in range(n_reps)])
    n_reps = len(MICRO_SEEDS)
    overwrite_mf = overwrite_mf or args.overwrite_mf
    overwrite_micro = overwrite_micro or args.overwrite_micro
    CHECK_ONLY = args.check_only
    NO_PLOT = args.no_plot or args.check_only
    RUN_MF = args.kind in ("both", "mf")
    RUN_MICRO = RUN_MICRO and args.kind in ("both", "micro")

    if CHECK_ONLY and (overwrite_mf or overwrite_micro):
        sys.exit("--check-only cannot be combined with --overwrite-mf / --overwrite-micro")
    # Fail now rather than halfway through a job. A cached replay (--check-only)
    # never calls the mean-field solvers, so it does not need torch.
    if RUN_MF and (not HAVE_TORCH) and (not CHECK_ONLY):
        sys.exit("the mean-field streams need pytorch: install it, or pass --kind micro "
                 "(the microscopic simulation does not use torch)")
    if (not NO_PLOT) and (not HAVE_MPL):
        sys.exit("plotting needs matplotlib: install it, or pass --no-plot")

    # Result arrays, indexed [theta, beta] (and [.., replicate] for runs)
    mf_alpha_c = np.zeros((len(thetas), Nbeta + 1))
    betas_all = np.zeros((len(thetas), Nbeta + 1))
    beta_cs = np.zeros(len(thetas))

    # MF replicates are only needed for the stochastic (Monte Carlo) coherent solver
    RUN_MF_REPS = (EIGENVALUE_MODE == "coherent")

    if RUN_MF_REPS:
        mf_alpha_c_runs = np.full((len(thetas), Nbeta + 1, n_reps_mf), np.nan)
        mf_alpha_c_mean = np.full((len(thetas), Nbeta + 1), np.nan)
        mf_alpha_c_err = np.full((len(thetas), Nbeta + 1), np.nan)
    else:
        mf_alpha_c_runs = None
        mf_alpha_c_mean = None
        mf_alpha_c_err = None

    if RUN_MICRO:
        micro_alpha_c_runs = np.full((len(thetas), Nbeta + 1, n_reps), np.nan)
        micro_alpha_c_mean = np.full((len(thetas), Nbeta + 1), np.nan)
        micro_alpha_c_err = np.full((len(thetas), Nbeta + 1), np.nan)
    else:
        micro_alpha_c_runs = None
        micro_alpha_c_mean = None
        micro_alpha_c_err = None

    print("=== BISECTION SEARCH FOR ALPHA_c(beta) (MF" + (" + MICRO" if RUN_MICRO else "") + f") [{EIGENVALUE_MODE} mode] ===")
    print(f"Cache policy: overwrite_mf={overwrite_mf}, overwrite_micro={overwrite_micro}")
    print(f"Cache root: {os.path.abspath(CACHE_ROOT)}")
    print(
        f"Selection: kind={args.kind}, phi/pi={[round(t / np.pi, 4) for t in thetas]}, "
        f"micro seeds={MICRO_SEEDS}, check_only={CHECK_ONLY}"
    )
    print(
        f"Inherited bounds: downward beta sweep, max over seeds, theta carry={USE_THETA_CARRY}"
    )
    if RUN_MF_REPS:
        print(f"MF MC replicates: n_reps_mf={n_reps_mf}")

    # Process thetas from largest alpha_c (phi = 0) to smallest; results are stored
    # at the original index itheta, so plotting order is unchanged.
    if USE_THETA_CARRY:
        theta_order = np.argsort(np.abs(thetas), kind="stable")
    else:
        theta_order = np.arange(len(thetas))

    carry = None  # bounds at beta_max from the previous theta

    for itheta in theta_order:
        theta = thetas[itheta]
        # Retrieval onset at alpha = 0 (Neimark-Sacker bifurcation, End Matter):
        # beta_c(phi) = [-(1-Δ) cos(phi) + sqrt((1-Δ)^2 cos^2(phi) + Δ(2-Δ))] / Δ
        beta_c = (
            (-(1 - Delta) * np.cos(theta) + np.sqrt((1 - Delta) ** 2 * np.cos(theta) ** 2 + Delta * (2 - Delta)))
            / Delta
        )
        beta_cs[itheta] = beta_c

        # Temperature grid uniform in T between 1/beta_max and T_c = 1/beta_c;
        # betas is ordered from beta_c (index 0) to beta_max (index Nbeta).
        Ts = 1.0 / beta_max + (1.0 / beta_c - 1.0 / beta_max) * np.arange(Nbeta + 1) / Nbeta
        betas = 1 / Ts[::-1]
        betas_all[itheta, :] = betas

        print("\n" + "=" * 80)
        print(f"theta = {theta:.6f} rad  (theta/pi={theta / np.pi:.6f})")
        print(f"Critical beta from theory: beta_c ≈ {beta_c:.3f}")

        # Inherited state for this curve
        if USE_THETA_CARRY and carry is not None:
            mf_hi = carry["mf_hi"]
            mf_reps_his = list(carry["mf_reps_his"])
            micro_his = list(carry["micro_his"])
        else:
            mf_hi = None
            mf_reps_his = [None] * n_reps_mf
            micro_his = [None] * n_reps

        first_point = True

        # Downward sweep in beta: largest beta (lowest T) first
        for ib in reversed(range(Nbeta + 1)):
            beta = betas[ib]
            print(f"\n######## beta = {beta:.3f} ########")

            if beta <= beta_c:
                print(f"Skipping beta={beta:.3f} since no memory is expected.")
                mf_alpha_c[itheta, ib] = 0.0
                if RUN_MF_REPS:
                    mf_alpha_c_runs[itheta, ib, :] = 0.0
                    mf_alpha_c_mean[itheta, ib] = 0.0
                    mf_alpha_c_err[itheta, ib] = 0.0
                if RUN_MICRO:
                    micro_alpha_c_runs[itheta, ib, :] = 0.0
                    micro_alpha_c_mean[itheta, ib] = 0.0
                    micro_alpha_c_err[itheta, ib] = 0.0
                continue

            # --- Mean-field bisection ---
            if not RUN_MF:
                mf_ac = np.nan

            elif RUN_MF_REPS:
                ku_mf = inherited_bound(mf_reps_his)
                new_his = []
                for k in range(n_reps_mf):
                    seed_mf_k = seed + 2000 * k  # Offset from micro seeds (which use 1000*k)
                    print(f"\n---- MF MC seed {seed_mf_k} (bound={ku_mf}) ----")
                    ac_k, _, hi_k = bisection_alpha_c(
                        beta,
                        m_func=make_mf_conj_m_func(theta, seed_mf_k),
                        fraction=mf_fraction,
                        known_unstable=ku_mf,
                        kind="mf_coherent",
                    )
                    mf_alpha_c_runs[itheta, ib, k] = ac_k
                    new_his.append(hi_k)
                mf_reps_his = new_his

                vals_mf = mf_alpha_c_runs[itheta, ib, :]
                mf_alpha_c_mean[itheta, ib] = finite_mean(vals_mf)
                mf_alpha_c_err[itheta, ib] = compute_errorbar(
                    vals_mf, mode=mf_mc_err_mode, conf_level=mf_mc_ci_level
                )
                mf_ac = mf_alpha_c_mean[itheta, ib]
                mf_alpha_c[itheta, ib] = mf_ac

            else:
                ku_mf = inherited_bound([mf_hi])
                print(f"\n---- MF (bound={ku_mf}) ----")
                mf_ac, _, mf_hi = bisection_alpha_c(
                    beta,
                    m_func=make_mf_m_func(theta),
                    fraction=mf_fraction,
                    known_unstable=ku_mf,
                    kind="mf",
                )
                mf_alpha_c[itheta, ib] = mf_ac

            # --- Microscopic bisection: one run per seed ---
            if RUN_MICRO:
                micro_kind = "micro_coherent" if EIGENVALUE_MODE == "coherent" else "micro"

                new_his = list(micro_his)
                for k, seed_k in enumerate(MICRO_SEEDS):
                    # Per-seed inherited bound: seed k inherits its OWN previous
                    # bracket, not the max across seeds
                    ku_micro = inherited_bound([micro_his[k]])
                    print(f"\n---- MICRO seed {seed_k} (bound={ku_micro}) ----")
                    ac_k, _, hi_k = bisection_alpha_c(
                        beta,
                        m_func=make_micro_m_func(theta, seed_k),
                        fraction=micro_fraction,
                        known_unstable=ku_micro,
                        kind=micro_kind,
                    )
                    micro_alpha_c_runs[itheta, ib, k] = ac_k
                    new_his[k] = hi_k
                micro_his = new_his

                vals = micro_alpha_c_runs[itheta, ib, :]
                micro_alpha_c_mean[itheta, ib] = finite_mean(vals)
                micro_alpha_c_err[itheta, ib] = compute_errorbar(
                    vals, mode=micro_err_mode, conf_level=micro_ci_level
                )

            # Bounds at beta_max are carried to the next theta
            if first_point:
                carry = {
                    "mf_hi": mf_hi,
                    "mf_reps_his": list(mf_reps_his),
                    "micro_his": list(micro_his),
                }
                first_point = False

    print("\n=== Simulation counts ===")
    for kind, st in SIM_STATS.items():
        print(
            f"{kind:>16s}: {st['n_req']:6d} requested (sum alpha = {st['alpha_req']:.3f}), "
            f"{st['n_comp']:6d} computed, not cached (sum alpha = {st['alpha_comp']:.3f})"
        )

    if CHECK_ONLY:
        print("COMPLETE: every entry needed by this stream is already cached")
        sys.exit(0)
    if NO_PLOT:
        print("[memory_capacity] cache filled; plotting skipped (--no-plot)")
        sys.exit(0)


    # =============================================================================
    # Plot: alpha_c (x-axis) vs T (y-axis), one curve per eigenphase phi
    # =============================================================================

    markers = ["s", "d", "^", "v", "p", "*", "x", "o"]
    markersize = 4
    cmap = plt.get_cmap("inferno")

    # Colour-map coordinates
    INFERNO_WARM = 0.8
    INFERNO_AT_03PI = 0.08   # 90% of the way from 0.8 to 0.0
    INFERNO_DARK = 0.0

    PHI_KNEE = 0.30 * np.pi
    PHI_MAX = 0.50 * np.pi


    def phase_to_cmap_value(phi):
        """Map eigenphase(s) phi to inferno colour-map coordinates (piecewise linear).

            phi = 0        -> inferno(0.8)
            phi = 0.30 pi  -> inferno(0.08)
            phi = 0.50 pi  -> inferno(0.0)
        """
        phi = np.asarray(phi, dtype=float)
        phi = np.clip(np.abs(phi), 0.0, PHI_MAX)

        return np.interp(
            phi,
            [0.0, PHI_KNEE, PHI_MAX],
            [INFERNO_WARM, INFERNO_AT_03PI, INFERNO_DARK],
        )


    colors = cmap(phase_to_cmap_value(thetas))

    micro_err_label = errorbar_mode_label(micro_err_mode, micro_ci_level)
    if RUN_MF_REPS:
        mf_mc_err_label = errorbar_mode_label(mf_mc_err_mode, mf_mc_ci_level)

    plt.figure()

    for itheta, theta in enumerate(thetas):
        Ts = 1.0 / betas_all[itheta, :]

        # MF: line (with a ±error band over MC replicates in coherent mode)
        if RUN_MF_REPS:
            plt.plot(
                mf_alpha_c_mean[itheta, :],
                Ts,
                "-" + markers[itheta % len(markers)],
                color=colors[itheta],
                markersize=markersize,
                label=rf"$\phi={theta/np.pi:.2f}\pi$",
            )
            plt.fill_betweenx(
                Ts,
                mf_alpha_c_mean[itheta, :] - mf_alpha_c_err[itheta, :],
                mf_alpha_c_mean[itheta, :] + mf_alpha_c_err[itheta, :],
                color=colors[itheta],
                alpha=0.2,
            )
        else:
            plt.plot(
                mf_alpha_c[itheta, :],
                Ts,
                "-" + markers[itheta % len(markers)],
                color=colors[itheta],
                markersize=markersize,
                label=rf"$\phi={theta/np.pi:.2f}\pi$",
            )

        # Micro: mean over seeds with horizontal error bars (or a filled band)
        if RUN_MICRO:
            if fill_bars:
                plt.fill_betweenx(
                    Ts,
                    micro_alpha_c_mean[itheta, :] - micro_alpha_c_err[itheta, :],
                    micro_alpha_c_mean[itheta, :] + micro_alpha_c_err[itheta, :],
                    color=colors[itheta],
                    alpha=0.1,
                )
            else:
                plt.errorbar(
                    micro_alpha_c_mean[itheta, :],
                    Ts,
                    xerr=micro_alpha_c_err[itheta, :],
                    fmt="o",
                    color=colors[itheta],
                    markersize=markersize,
                    capsize=3,
                    alpha=0.5,
                )
        print(f"\n=== theta={theta:.6f} rad (theta/pi={theta/np.pi:.6f}) ===")
        print(mf_alpha_c[itheta, :])
        print(Ts)

    plt.ylabel(r"$T$", rotation=0, labelpad=10)
    plt.xlabel(r"$\alpha_c$")
    plt.axis([0, 0.28, 0, None])
    plt.legend(ncol=1, loc="upper right")
    plt.tight_layout()
    os.makedirs("img", exist_ok=True)
    if EIGENVALUE_MODE == "isotropic":
        plt.savefig("img/Fig1b.pdf", bbox_inches="tight")
    elif EIGENVALUE_MODE == "coherent":
        plt.savefig("img/Fig1a.pdf", bbox_inches="tight")
    plt.show()