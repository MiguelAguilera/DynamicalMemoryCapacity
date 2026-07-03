import os
from statistics import NormalDist

import numpy as np
import torch
import matplotlib.pyplot as plt

from mfHopfield import MeanFieldHopfield
from mfHopfieldMC import MeanFieldHopfieldMC
from spin_simulation_hash import run_spin_simulation
from rotation_matrices import rotation_matrix_2D

try:
    from scipy.stats import t as student_t
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

import seaborn as sns

sns.set_style("white")
plt.rc("text", usetex=True)
plt.rc("font", size=18, family="serif", serif=["latin modern roman"])
plt.rc("legend", fontsize=14)
plt.rc("text.latex", preamble=r"\usepackage{amsmath,bm,newtxmath,newtxtext}")


# =============================================================================
# Global parameters
# =============================================================================

EIGENVALUE_MODE = "uniform"  # "uniform" or "conjugate"

# MC samples for MeanFieldHopfieldMC (used only in conjugate mode)
Nsamples = 20_000

# Alpha search interval
alpha_min = 0.0
alpha_max = 0.3

# Beta grid construction
Nbeta = 2**4
beta_max = 50.0

# Micro bisection speed-up: skip points far from MF estimate (expensive + not informative)
SKIP_REL_AROUND_CRIT = 0.02  # skip if |alpha - alpha_c_hint| > 0.02

# Toggle microscopic simulation (and its plotting)
RUN_MICRO = True  # set to False to skip micro simulation + plotting

# Cache overwrite flags
overwrite_mf = False
overwrite_micro = False

# Model / simulation parameters
Delta = 0.1
T = 10000

# Delta = 1.0
# T = 100

K = 50
L = 2

# Spin simulation settings
N_spin = 100_000

thetas = np.pi * np.array([0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.0])
# thetas = np.pi * np.array([0.3, 0.25, 0.2, 0.15])

# thetas = np.pi * np.array([0.3, 0.25, 0.2, 0.15])

# Replicates for MF MC (conjugate mode only; ignored in uniform mode)
n_reps_mf = 2
# Replicates for microscopic simulation
n_reps = 5

fill_bars = False  # if True, show micro error bars as filled regions instead of horizontal bars

# Random seeds (kept deterministic)
seed = 0
torch.manual_seed(seed)
np.random.seed(seed)

# Threshold fractions (relative to amplitude at alpha ~ 0)
mf_fraction = 0.5
micro_fraction = 0.5

# Bisection settings
max_bisect_iter = 10
alpha_tol = 1e-4

# Error bar choice: "std", "sem", or "ci95"
micro_err_mode = "std"
micro_ci_level = 0.95

# Error bar choice for MF MC replicates
mf_mc_err_mode = "std"
mf_mc_ci_level = 0.95


# =============================================================================
# Simple disk cache (MF / micro kept separate)
# =============================================================================

CACHE_ROOT = "cache"  # folder created automatically
KEY_DECIMALS = 10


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
) -> str:
    """
    Build a cache filename based on model/simulation parameters.
    MF and micro caches are stored in separate subfolders.

    For micro, cache is PER SEED.
    For mf_conjugate, Nsamples and seed_mf are included in the filename.
    """
    fname = (
        f"thetaPi={_theta_tag(theta)}"
        f"_Delta={_tag_float(Delta, 6)}"
        f"_T={T}_K={K}_L={L}"
    )

    if kind in ("micro", "micro_conjugate"):
        if N_spin is None or seed_micro is None:
            raise ValueError(f"For kind='{kind}', N_spin and seed_micro must be provided")
        fname += f"_Nspin={N_spin}_seed={seed_micro}"

    if kind == "mf_conjugate":
        if Nsamples is None or seed_mf is None:
            raise ValueError("For kind='mf_conjugate', Nsamples and seed_mf must be provided")
        fname += f"_Nsamples={Nsamples}_seed={seed_mf}"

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
    """Write {key -> value} dict to npz cache file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = np.array(list(d.keys()), dtype=object)
    vals = np.array([d[k] for k in d.keys()], dtype=float)
    np.savez(path, keys=keys, vals=vals)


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
    overwrite: bool = False,
):
    """
    Cache wrapper for returning ||m||.

    For micro, cache is per-seed, so no averaging is done inside the cache layer.
    For mf_conjugate, cache is per-seed as well.
    """
    path = _cache_path(
        kind, theta, Delta, T, K, L,
        N_spin=N_spin_cache,
        seed_micro=seed_micro_cache,
        Nsamples=Nsamples_cache,
        seed_mf=seed_mf_cache,
    )
    cache = _load_cache(path)
    key = _make_key(beta, alpha)

    if (not overwrite) and (key in cache):
        return cache[key]

    val = float(compute_fn(beta, alpha))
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
    """
    97.5th percentile of Student's t for df=1..30.
    Used only if SciPy is unavailable and conf_level=0.95.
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
    """
    Compute error bar from replicate values.

    Parameters
    ----------
    vals : array-like
        Replicate values, possibly containing NaNs.
    mode : {"std", "sem", "ci95"}
        - "std": sample standard deviation
        - "sem": standard error of the mean
        - "ci95": half-width of the confidence interval for the mean
    conf_level : float
        Confidence level used when mode="ci95".

    Returns
    -------
    float
        Error bar half-width.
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
    """Return a short label for the legend."""
    if mode == "std":
        return "STD"
    if mode == "sem":
        return "SEM"
    if mode == "ci95":
        return f"{int(round(100 * conf_level))}% CI"
    raise ValueError(f"Unknown error mode: {mode}.")


def finite_mean(vals) -> float:
    """NaN-safe mean without runtime warnings for all-NaN arrays."""
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return np.nan
    return float(np.mean(vals))


# =============================================================================
# Helper functions (raw compute)
# =============================================================================

def mf_m_norm_compute(theta, beta, alpha, K: int = 10):
    """
    Run mean-field simulation and return ||m|| averaged over the last K time steps.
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

    m_hist_mf = sim.ms
    m_last_mf = m_hist_mf[-K:, :]
    Kdiag = torch.diag(m_last_mf @ m_last_mf.T)
    return float(torch.mean(Kdiag).sqrt())


def micro_m_norm_compute_single_seed(theta, beta, alpha, seed_micro: int, K: int = 10):
    """
    Run one microscopic spin simulation for one seed and return ||m||.

    Returns
    -------
    float
        sqrt(mean_t (||m(t)||^2)) on the last K steps.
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

    m_hist_micro = out["m_hist"]
    m_last_micro = m_hist_micro[:L, -K:].T
    Kmat = np.diag(m_last_micro @ m_last_micro.T)
    return float(np.mean(Kmat) ** 0.5)


def mf_m_norm_compute_conjugate_seeded(theta, beta, alpha, seed_mf: int, K: int = 10):
    """
    Run MeanFieldHopfieldMC in conjugate mode with a specific random seed.
    Returns ||m|| averaged over last K steps.
    """
    # Set both torch and numpy seeds so that the MC sampling is reproducible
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
        mode="conjugate",
        phi=theta,
    )
    sim.run()

    m_hist_mf = sim.ms
    m_last_mf = m_hist_mf[-K:, :]
    Kdiag = torch.diag(m_last_mf @ m_last_mf.T)
    return float(torch.mean(Kdiag).sqrt())


def micro_m_norm_compute_single_seed_conjugate(theta, beta, alpha, seed_micro: int, K: int = 10):
    """
    Run one microscopic spin simulation with Au=A0 (conjugate eigenvalues) and return ||m||.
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
# Cached wrappers (bisection calls these)
# =============================================================================

def mf_m_norm(theta, beta, alpha, K: int = 10, overwrite: bool = False):
    """Cached mean-field ||m||."""
    return cached_m_norm(
        kind="mf",
        theta=theta,
        beta=beta,
        alpha=alpha,
        compute_fn=lambda b, a: mf_m_norm_compute(theta, b, a, K=K),
        N_spin_cache=None,
        seed_micro_cache=None,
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


def mf_m_norm_conjugate_seeded(theta, beta, alpha, seed_mf: int, K: int = 10, overwrite: bool = False):
    """Cached mean-field ||m|| in conjugate mode, per seed."""
    return cached_m_norm(
        kind="mf_conjugate",
        theta=theta,
        beta=beta,
        alpha=alpha,
        compute_fn=lambda b, a: mf_m_norm_compute_conjugate_seeded(theta, b, a, seed_mf=seed_mf, K=K),
        N_spin_cache=None,
        seed_micro_cache=None,
        Nsamples_cache=Nsamples,
        seed_mf_cache=seed_mf,
        overwrite=overwrite,
    )


def micro_m_norm_single_seed_conjugate(theta, beta, alpha, seed_micro: int, K: int = 10, overwrite: bool = False):
    """Cached microscopic ||m|| for a single seed in conjugate mode (Au=A0)."""
    return cached_m_norm(
        kind="micro_conjugate",
        theta=theta,
        beta=beta,
        alpha=alpha,
        compute_fn=lambda b, a: micro_m_norm_compute_single_seed_conjugate(theta, b, a, seed_micro=seed_micro, K=K),
        N_spin_cache=N_spin,
        seed_micro_cache=seed_micro,
        overwrite=overwrite,
    )


# =============================================================================
# Bisection
# =============================================================================

def bisection_alpha_c(
    beta,
    m_func,
    fraction,
    m_kwargs=None,
    alpha_c_hint=None,
    skip_rel=None,
    enable_skip: bool = False,
):
    """
    Find alpha_c(beta) by bisection on alpha in [alpha_min, alpha_max],
    where alpha_c is defined as the largest alpha such that ||m|| > fraction * m(alpha_min).
    """
    if m_kwargs is None:
        m_kwargs = {}

    m0 = m_func(beta, alpha_min, **m_kwargs)
    if m0 <= 0:
        print(f"[beta={beta:.3f}] Warning: m0 <= 0 ({m0:.4e}), returning NaN.")
        return np.nan

    threshold = fraction * m0
    print(f"[beta={beta:.3f}] m0={m0:.4f}, threshold={threshold:.4f}")

    def eval_m(alpha: float) -> float:
        if not enable_skip:
            return m_func(beta, alpha, **m_kwargs)

        if skip_rel is None or alpha_c_hint is None:
            return m_func(beta, alpha, **m_kwargs)

        hint = float(alpha_c_hint)
        if not np.isfinite(hint):
            hint = 0.0
        if hint < 0.0:
            hint = 0.0

        if abs(alpha - alpha_min) < 1e-15:
            return m0

        lo_band = hint - skip_rel
        hi_band = hint + skip_rel

        if alpha < lo_band:
            return 2 * threshold

        if alpha > hi_band:
            return 0 * threshold

        return m_func(beta, alpha, **m_kwargs)

    m_max = eval_m(alpha_max)
    if m_max > threshold:
        print(
            f"[beta={beta:.3f}] m(alpha_max)={m_max:.4f} > threshold. "
            f"Returning alpha_max={alpha_max:.4f} as lower bound."
        )
        return alpha_max

    lo, hi = alpha_min, alpha_max
    never_stable = True

    for it in range(max_bisect_iter):
        mid = 0.5 * (lo + hi)
        m_mid = eval_m(mid)
        print(f"  iter={it:02d}, alpha={mid:.6f}, ||m||={m_mid:.4f}")

        if m_mid > threshold:
            lo = mid
            never_stable = False
        else:
            hi = mid

        if (hi - lo) < alpha_tol:
            break

    alpha_c = 0.5 * (lo + hi)
    if never_stable:
        alpha_c = np.nan

    print(f"  -> alpha_c ≈ {alpha_c:.6f}")
    return alpha_c


# =============================================================================
# Main
# =============================================================================

# --- MF arrays ---
# In conjugate mode, we always store per-rep results and derive mean/err.
# In uniform mode (deterministic MF), only mf_alpha_c is used.
mf_alpha_c = np.zeros((len(thetas), Nbeta + 1))
betas_all = np.zeros((len(thetas), Nbeta + 1))
beta_cs = np.zeros(len(thetas))

RUN_MF_REPS = (EIGENVALUE_MODE == "conjugate")

if RUN_MF_REPS:
    mf_alpha_c_runs = np.full((len(thetas), Nbeta + 1, n_reps_mf), np.nan)
    mf_alpha_c_mean = np.full((len(thetas), Nbeta + 1), np.nan)
    mf_alpha_c_err  = np.full((len(thetas), Nbeta + 1), np.nan)
else:
    mf_alpha_c_runs = None
    mf_alpha_c_mean = None
    mf_alpha_c_err  = None

# --- Micro arrays ---
if RUN_MICRO:
    micro_alpha_c_runs = np.full((len(thetas), Nbeta + 1, n_reps), np.nan)
    micro_alpha_c_mean = np.full((len(thetas), Nbeta + 1), np.nan)
    micro_alpha_c_err  = np.full((len(thetas), Nbeta + 1), np.nan)
else:
    micro_alpha_c_runs = None
    micro_alpha_c_mean = None
    micro_alpha_c_err  = None

print("=== BISECTION SEARCH FOR ALPHA_c(beta) (MF" + (" + MICRO" if RUN_MICRO else "") + f") [{EIGENVALUE_MODE} mode] ===")
print(f"Cache policy: overwrite_mf={overwrite_mf}, overwrite_micro={overwrite_micro}")
if RUN_MF_REPS:
    print(f"MF MC replicates: n_reps_mf={n_reps_mf}")

for itheta, theta in enumerate(thetas):
    beta_c = (
        (-(1 - Delta) * np.cos(theta) + np.sqrt((1 - Delta) ** 2 * np.cos(theta) ** 2 + Delta * (2 - Delta)))
        / Delta
    )
    beta_cs[itheta] = beta_c

    Ts = 1.0 / beta_max + (1.0 / beta_c - 1.0 / beta_max) * np.arange(Nbeta + 1) / Nbeta
    betas = 1 / Ts[::-1]
    betas_all[itheta, :] = betas

    print("\n" + "=" * 80)
    print(f"theta = {theta:.6f} rad  (theta/pi={theta / np.pi:.6f})")
    print(f"Critical beta from theory: beta_c ≈ {beta_c:.3f}")

    for ib, beta in enumerate(betas):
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

        # =================================================================
        # Mean-field bisection
        # =================================================================
        if RUN_MF_REPS:
            # --- Conjugate mode: always run through seeded path ---
            for k in range(n_reps_mf):
                seed_mf_k = seed + 2000 * k  # offset from micro seeds (which use 1000*k)
                print(f"\n---- MF MC seed {seed_mf_k} ----")

                ac_k = bisection_alpha_c(
                    beta,
                    m_func=lambda b, a, theta=theta, seed_mf_k=seed_mf_k: mf_m_norm_conjugate_seeded(
                        theta, b, a, seed_mf=seed_mf_k, K=K, overwrite=overwrite_mf
                    ),
                    fraction=mf_fraction,
                    m_kwargs={},
                    enable_skip=False,
                )
                mf_alpha_c_runs[itheta, ib, k] = ac_k

            vals_mf = mf_alpha_c_runs[itheta, ib, :]
            mf_alpha_c_mean[itheta, ib] = finite_mean(vals_mf)
            mf_alpha_c_err[itheta, ib] = compute_errorbar(
                vals_mf,
                mode=mf_mc_err_mode,
                conf_level=mf_mc_ci_level,
            )
            # Store mean in the scalar array too (used as hint for micro skip)
            mf_ac = mf_alpha_c_mean[itheta, ib]
            mf_alpha_c[itheta, ib] = mf_ac

        else:
            # --- Uniform mode (deterministic) ---
            mf_ac = bisection_alpha_c(
                beta,
                m_func=lambda b, a, theta=theta: mf_m_norm(theta, b, a, K=K, overwrite=overwrite_mf),
                fraction=mf_fraction,
                m_kwargs={},
                enable_skip=False,
            )
            mf_alpha_c[itheta, ib] = mf_ac

        # =================================================================
        # Microscopic bisection: one run per seed
        # =================================================================
        if RUN_MICRO:
            for k in range(n_reps):
                seed_k = seed + 1000 * k
                print(f"\n---- MICRO seed {seed_k} ----")

                if EIGENVALUE_MODE == "conjugate":
                    ac_k = bisection_alpha_c(
                        beta,
                        m_func=lambda b, a, theta=theta, seed_k=seed_k: micro_m_norm_single_seed_conjugate(
                            theta, b, a, seed_micro=seed_k, K=K, overwrite=overwrite_micro
                        ),
                        fraction=micro_fraction,
                        m_kwargs={},
                        alpha_c_hint=mf_ac,
                        skip_rel=SKIP_REL_AROUND_CRIT,
                        enable_skip=True,
                    )
                else:
                    ac_k = bisection_alpha_c(
                        beta,
                        m_func=lambda b, a, theta=theta, seed_k=seed_k: micro_m_norm_single_seed(
                            theta, b, a, seed_micro=seed_k, K=K, overwrite=overwrite_micro
                        ),
                        fraction=micro_fraction,
                        m_kwargs={},
                        alpha_c_hint=mf_ac,
                        skip_rel=SKIP_REL_AROUND_CRIT,
                        enable_skip=True,
                    )
                micro_alpha_c_runs[itheta, ib, k] = ac_k

            vals = micro_alpha_c_runs[itheta, ib, :]
            micro_alpha_c_mean[itheta, ib] = finite_mean(vals)
            micro_alpha_c_err[itheta, ib] = compute_errorbar(
                vals,
                mode=micro_err_mode,
                conf_level=micro_ci_level,
            )


# =============================================================================
# Plot
# =============================================================================

markers = ["s", "d", "^", "v", "p", "*", "x", "o"]
markersize = 4
cmap = plt.get_cmap("inferno")
colors = cmap(np.linspace(0.0, 0.8, len(thetas)))

micro_err_label = errorbar_mode_label(micro_err_mode, micro_ci_level)
if RUN_MF_REPS:
    mf_mc_err_label = errorbar_mode_label(mf_mc_err_mode, mf_mc_ci_level)

plt.figure()

for itheta, theta in enumerate(thetas):
    beta_c = (
        (-(1 - Delta) * np.cos(theta) + np.sqrt((1 - Delta) ** 2 * np.cos(theta) ** 2 + Delta * (2 - Delta)))
        / Delta
    )
    beta_cs[itheta] = beta_c

    Ts = 1.0 / beta_max + (1.0 / beta_c - 1.0 / beta_max) * np.arange(Nbeta + 1) / Nbeta
    betas = 1 / Ts[::-1]
    betas_all[itheta, :] = betas
    Ts = 1.0 / betas_all[itheta, :]

    if RUN_MF_REPS:
        # MF MC mean curve
        plt.plot(
            mf_alpha_c_mean[itheta, :],
            Ts,
            "-" + markers[itheta % len(markers)],
            color=colors[itheta],
            markersize=markersize,
            label=rf"$\phi={theta/np.pi:.2f}\pi$",
        )
        # MF MC fill region
        plt.fill_betweenx(
            Ts,
            mf_alpha_c_mean[itheta, :] - mf_alpha_c_err[itheta, :],
            mf_alpha_c_mean[itheta, :] + mf_alpha_c_err[itheta, :],
            color=colors[itheta],
            alpha=0.2,
        )
    else:
        # Deterministic MF curve (no error band)
        plt.plot(
            mf_alpha_c[itheta, :],
            Ts,
            "-" + markers[itheta % len(markers)],
            color=colors[itheta],
            markersize=markersize,
            label=rf"$\phi={theta/np.pi:.2f}\pi$",
        )

    # Micro mean + horizontal error bars in alpha_c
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
                # label=rf"$\theta={theta/np.pi:.2f}\pi$ micro ({micro_err_label})",
            )
    print(f"\n=== theta={theta:.6f} rad (theta/pi={theta/np.pi:.6f}) ===")
    print(mf_alpha_c[itheta, :])
    print(Ts)
plt.ylabel(r"$T$", rotation=0, labelpad=10)
plt.xlabel(r"$\alpha_c(\beta)$")
plt.axis([0, None, 0, None])
plt.legend(ncol=1, loc="upper right")
plt.tight_layout()
os.makedirs("img", exist_ok=True)
plt.savefig(f"img/alpha_c_vs_beta_bisection_multi_theta_{EIGENVALUE_MODE}.pdf", bbox_inches="tight")
plt.show()