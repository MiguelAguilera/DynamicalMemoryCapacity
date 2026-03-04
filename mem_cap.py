import os
import inspect  # currently unused (kept to avoid any potential import-time side effects)
import numpy as np
import torch
import matplotlib.pyplot as plt
import spin_simulation  # currently unused (kept to avoid any potential import-time side effects)

from mfHopfield import MeanFieldHopfield
from spin_simulation import run_spin_simulation
from rotation_matrices import rotation_matrix_2D

# =============================================================================
# Global parameters
# =============================================================================

# Alpha search interval
alpha_min = 0.0
alpha_max = 0.3

# Beta grid construction
Nbeta = 20
beta_max = 20.0  # (currently unused, but kept)

# Micro bisection speed-up: skip points far from MF estimate (expensive + not informative)
SKIP_REL_AROUND_CRIT = 0.01  # skip if |alpha - alpha_c_hint| > 0.01

# Toggle microscopic simulation (and its plotting)
RUN_MICRO = True  # set to False to skip micro simulation + plotting

# Cache overwrite flags
overwrite_mf = False
overwrite_micro = False

# Model / simulation parameters
Delta = 0.1
T = 1000
K = 50
L = 2

# Candidate theta lists (kept as commented options). Only the LAST assignment is used.
# thetas = np.array([np.pi * 0.25, np.pi * 0.35, np.pi * 0.45])
# thetas = np.array([np.pi * 0.30, np.pi * 0.25, np.pi * 0.20, np.pi * 0.15, np.pi * 0.10, np.pi * 0.05])
# thetas = np.array([np.pi * 0.0, np.pi * 0.05, np.pi * 0.10, np.pi * 0.15, np.pi * 0.20, np.pi * 0.25, np.pi * 0.30, np.pi * 0.35, np.pi * 0.40])
# thetas = np.array([0, np.pi * 0.05, np.pi * 0.10, np.pi * 0.15])
# thetas = np.array([0, np.pi * 0.05, np.pi * 0.10])

# ACTIVE theta list (this is what the script uses)
thetas = np.array([
    np.pi * 0.25, np.pi * 0.0, np.pi * 0.05, np.pi * 0.10,
    np.pi * 0.15, np.pi * 0.20, np.pi * 0.25, np.pi * 0.30
])

# Replicates for microscopic simulation
n_reps = 5

# Random seeds (kept deterministic)
seed = 0
torch.manual_seed(seed)
np.random.seed(seed)

# Spin simulation settings
N_spin = 50_000

# Threshold fractions (relative to amplitude at alpha ~ 0)
mf_fraction = 0.5
micro_fraction = 0.5

# Bisection settings
max_bisect_iter = 10
alpha_tol = 1e-4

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
    return _tag_float(theta / np.pi, 10)  # theta/pi in name


def _cache_path(
    kind: str,
    theta: float,
    Delta: float,
    T: int,
    K: int,
    L: int,
    N_spin: int | None = None,
    n_reps: int | None = None,
) -> str:
    """
    Build a cache filename based on model/simulation parameters.
    MF and micro caches are stored in separate subfolders.
    """
    fname = (
        f"thetaPi={_theta_tag(theta)}"
        f"_Delta={_tag_float(Delta, 6)}"
        f"_T={T}_K={K}_L={L}"
    )

    # Add micro-specific settings to filename
    if kind == "micro":
        if N_spin is None or n_reps is None:
            raise ValueError("For kind='micro', N_spin and n_reps must be provided")
        fname += f"_Nspin={N_spin}_nreps={n_reps}"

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
    n_reps_cache: int | None = None,
    overwrite: bool = False,
):
    """
    Cache wrapper for returning ||m||.

    Parameters
    ----------
    kind : {'mf', 'micro'}
        Cache namespace and filename format.
    compute_fn : callable
        Signature compute_fn(beta, alpha) -> float.
    overwrite : bool
        If True, recompute even if key exists in cache.

    Notes
    -----
    This function preserves the original logging behavior.
    """
    path = _cache_path(
        kind, theta, Delta, T, K, L,
        N_spin=N_spin_cache,
        n_reps=n_reps_cache,
    )
    cache = _load_cache(path)
    key = _make_key(beta, alpha)

    # Cache hit (unless overwrite)
    if (not overwrite) and (key in cache):
        return cache[key]

    # Cache miss (or forced overwrite)
    val = float(compute_fn(beta, alpha))
    cache[key] = val
    _save_cache(path, cache)

    # Keep original print logic (even though overwrite message may appear on first write)
    if overwrite and key in cache:
        print(f"[CACHE OVERWRITE {kind}] {path} | {key} | n={len(cache)}")
    else:
        print(f"[CACHE SAVE {kind}] {path} | n={len(cache)}")
    return val


# =============================================================================
# Helper functions (raw compute)
# =============================================================================

def mf_m_norm_compute(theta, beta, alpha, K: int = 10):
    """
    Run mean-field simulation and return ||m|| averaged over the last K time steps.

    Returns
    -------
    float
        sqrt(mean_t (||m(t)||^2)) over the last K steps.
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

    m_hist_mf = sim.ms  # expected shape: (T+1, L) or similar
    m_last_mf = m_hist_mf[-K:, :]  # last K rows
    Kdiag = torch.diag(m_last_mf @ m_last_mf.T)  # squared norms for each of last K times
    return float(torch.mean(Kdiag).sqrt())


def micro_m_norm_compute(theta, beta, alpha, n_reps: int = 5, K: int = 10):
    """
    Run microscopic spin simulation n_reps times and return averaged ||m||.

    Each replicate uses a different seed = seed + 1000*k.

    Returns
    -------
    float
        Mean over replicates of sqrt(mean_t (||m(t)||^2)) on the last K steps.
    """
    A0 = rotation_matrix_2D(theta)
    vals = []

    for k in range(n_reps):
        out = run_spin_simulation(
            N=N_spin,
            T=T,
            beta=float(beta),
            alpha=float(alpha),
            A0=A0,
            Delta=Delta,
            seed=seed + 1000 * k,
            m1_init=None,
            plot=False,
            mem=None,
            verbose=False,
        )

        m_hist_micro = out["m_hist"]
        # Take the last K time points, keep first L components, then transpose to shape (K, L)
        m_last_micro = m_hist_micro[:L, -K:].T
        Kmat = np.diag(m_last_micro @ m_last_micro.T)  # squared norms for each of last K times
        vals.append(float(np.mean(Kmat) ** 0.5))

    return float(np.mean(vals))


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
        n_reps_cache=None,
        overwrite=overwrite,
    )


def micro_m_norm(theta, beta, alpha, n_reps: int = 5, K: int = 10, overwrite: bool = False):
    """Cached microscopic ||m|| (includes N_spin and n_reps in cache key via filename)."""
    return cached_m_norm(
        kind="micro",
        theta=theta,
        beta=beta,
        alpha=alpha,
        compute_fn=lambda b, a: micro_m_norm_compute(theta, b, a, n_reps=n_reps, K=K),
        N_spin_cache=N_spin,
        n_reps_cache=n_reps,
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

    Parameters
    ----------
    beta : float
    m_func : callable
        Signature m_func(beta, alpha, **m_kwargs) -> float
    fraction : float
        Threshold fraction relative to m(alpha_min)
    alpha_c_hint : float or None
        Optional estimate used to skip expensive evaluations (micro).
    skip_rel : float or None
        Relative band width around alpha_c_hint within which evaluations are performed.
    enable_skip : bool
        If True, use skip logic in eval_m().

    Returns
    -------
    float
        Estimated alpha_c, or NaN if never stable (always below threshold).
    """
    if m_kwargs is None:
        m_kwargs = {}

    # Always compute m0 at alpha_min (needed to define the threshold)
    m0 = m_func(beta, alpha_min, **m_kwargs)
    if m0 <= 0:
        print(f"[beta={beta:.3f}] Warning: m0 <= 0 ({m0:.4e}), returning NaN.")
        return np.nan

    threshold = fraction * m0
    print(f"[beta={beta:.3f}] m0={m0:.4f}, threshold={threshold:.4f}")

    def eval_m(alpha: float) -> float:
        """
        Skip heuristic (when enabled):
        - far below alpha_c_hint => assume stable => return > threshold
        - far above alpha_c_hint => assume unstable => return < threshold

        NEW: if alpha_c_hint is NaN/inf, treat it as 0.0 so skipping is centered at 0.
        """
        if not enable_skip:
            return m_func(beta, alpha, **m_kwargs)

        if skip_rel is None or alpha_c_hint is None:
            return m_func(beta, alpha, **m_kwargs)

        # NEW: NaN/inf hint -> treat as 0 (skip around alpha_c = 0)
        hint = float(alpha_c_hint)
        if not np.isfinite(hint):
            hint = 0.0
        if hint < 0.0:
            hint = 0.0

        # Do NOT skip alpha_min (we already computed it, but keep consistent)
        if abs(alpha - alpha_min) < 1e-15:
            return m0

        lo_band =  hint - skip_rel
        hi_band =  hint + skip_rel

        # Below the band => assume still stable => definitely > threshold
        if alpha < lo_band:
            return 2 * threshold

        # Above the band => assume unstable => definitely < threshold
        if alpha > hi_band:
            return 0 * threshold

        # Within the band => actually compute
        return m_func(beta, alpha, **m_kwargs)

    # Quick check at alpha_max:
    # If still above threshold, alpha_max is a lower bound (no crossing in interval)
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

u_grid = np.linspace(1 / Nbeta, 1.0, Nbeta)[::-1]

mf_alpha_c = np.zeros((len(thetas), Nbeta))
micro_alpha_c = np.zeros((len(thetas), Nbeta)) if RUN_MICRO else None
betas_all = np.zeros((len(thetas), Nbeta))
beta_cs = np.zeros(len(thetas))

print("=== BISECTION SEARCH FOR ALPHA_c(beta) (MF" + (" + MICRO" if RUN_MICRO else "") + ") ===")
print(f"Cache policy: overwrite_mf={overwrite_mf}, overwrite_micro={overwrite_micro}")

for itheta, theta in enumerate(thetas):
    # Theoretical critical beta (as provided)
    beta_c = (
        (-(1 - Delta) * np.cos(theta) + np.sqrt((1 - Delta) ** 2 * np.cos(theta) ** 2 + Delta * (2 - Delta)))
        / Delta
    )
    beta_cs[itheta] = beta_c

    betas = beta_c / u_grid
    betas_all[itheta, :] = betas

    print("\n" + "=" * 80)
    print(f"theta = {theta:.6f} rad  (theta/pi={theta/np.pi:.6f})")
    print(f"Critical beta from theory: beta_c ≈ {beta_c:.3f}")

    for ib, beta in enumerate(betas):
        print(f"\n######## beta = {beta:.3f} ########")

        # Below critical beta: no memory expected
        if beta <= beta_c:
            print(f"Skipping beta={beta:.3f} since no memory is expected.")
            mf_alpha_c[itheta, ib] = 0
            if RUN_MICRO:
                micro_alpha_c[itheta, ib] = 0
            continue

        # Mean-field bisection
        mf_ac = bisection_alpha_c(
            beta,
            m_func=lambda b, a, theta=theta: mf_m_norm(theta, b, a, K=K, overwrite=overwrite_mf),
            fraction=mf_fraction,
            m_kwargs={},
            enable_skip=False,  # MF: no skipping needed
        )
        mf_alpha_c[itheta, ib] = mf_ac

        # Microscopic bisection (optionally skipped far from MF estimate)
        if RUN_MICRO:
            micro_alpha_c[itheta, ib] = bisection_alpha_c(
                beta,
                m_func=lambda b, a, theta=theta: micro_m_norm(
                    theta, b, a, n_reps=n_reps, K=K, overwrite=overwrite_micro
                ),
                fraction=micro_fraction,
                m_kwargs={},
                alpha_c_hint=mf_ac,               # MF critical point guides skipping
                skip_rel=SKIP_REL_AROUND_CRIT,    # relative band width around hint
                enable_skip=True,                 # enable skipping for micro
            )

# =============================================================================
# Plot
# =============================================================================

import seaborn as sns

sns.set_style("white")
plt.rc("text", usetex=True)
plt.rc("font", size=18, family="serif", serif=["latin modern roman"])
plt.rc("legend", fontsize=14)
plt.rc("text.latex", preamble=r"\usepackage{amsmath,bm,newtxmath}")

markers = ["o", "s", "d", "^", "v", "p", "*", "x"]
markersize = 4
colors = plt.cm.inferno(np.linspace(0.0, 0.8, len(thetas)))

plt.figure()
for itheta, theta in enumerate(thetas):
    # Recompute beta_c and grids (kept as in original code)
    beta_c = (
        (-(1 - Delta) * np.cos(theta) + np.sqrt((1 - Delta) ** 2 * np.cos(theta) ** 2 + Delta * (2 - Delta)))
        / Delta
    )
    beta_cs[itheta] = beta_c

    betas = beta_c / u_grid
    betas_all[itheta, :] = betas

    Ts = 1.0 / betas_all[itheta, :]
    plt.plot(
        mf_alpha_c[itheta, :],
        Ts,
        "-" + markers[itheta % len(markers)],
        color=colors[itheta],
        markersize=markersize,
        label=rf"$\theta={theta/np.pi:.2f}\pi$",
    )

    if RUN_MICRO:
        plt.plot(
            micro_alpha_c[itheta, :],
            Ts,
            "--" + markers[itheta % len(markers)],
            color=colors[itheta],
            markersize=markersize,
        )

plt.ylabel(r"$T$", rotation=0, labelpad=10)
plt.xlabel(r"$\alpha_c(\beta)$")
plt.axis([0, None, 0, None])
plt.legend(ncol=1, loc="upper right")
plt.tight_layout()
plt.savefig("img/alpha_c_vs_beta_bisection_multi_theta.pdf", bbox_inches="tight")

plt.show()