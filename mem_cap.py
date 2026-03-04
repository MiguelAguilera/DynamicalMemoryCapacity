import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from mfHopfield import MeanFieldHopfield
from spin_simulation import run_spin_simulation
from rotation_matrices import rotation_matrix_2D
import inspect, spin_simulation

# ----------------------------
# Global parameters
# ----------------------------
alpha_min = 0.0
alpha_max = 0.3

Nbeta = 20
beta_max = 20.0

SKIP_REL_AROUND_CRIT = 0.20   # 20% skip points with |beta-beta_c|/beta_c < this, since they are very expensive and not very informative for the plot

RUN_MICRO = True   # <-- set to False to skip micro simulation + plotting

# NEW: overwrite flags for cache control
overwrite_mf = False
overwrite_micro = False

Delta = 0.1
T = 1000
K = 50
L = 2

# >>> CHANGE: theta is now an ARRAY
thetas = np.array([np.pi*0.25, np.pi*0.35, np.pi*0.45])
# thetas = np.array([np.pi*0.25, np.pi*0.20, np.pi*0.30, np.pi*0.15, np.pi*0.1, np.pi*0.05, 0.0])
thetas = np.array([np.pi*0.30, np.pi*0.25, np.pi*0.20, np.pi*0.15, np.pi*0.1, np.pi*0.05])
thetas = np.array([np.pi*0.0, np.pi*0.05, np.pi*0.10, np.pi*0.15, np.pi*0.20, np.pi*0.25, np.pi*0.30, np.pi*0.35, np.pi*0.40])
# thetas = np.array([0, np.pi*0.05, np.pi*0.10, np.pi*0.15])
# thetas = np.array([0, np.pi*0.05, np.pi*0.10])9
thetas = np.array([np.pi*0.25, np.pi*0.0, np.pi*0.05, np.pi*0.10, np.pi*0.15, np.pi*0.20, np.pi*0.25, np.pi*0.30])
# thetas = np.array([np.pi*0.25])
n_reps = 5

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

# ----------------------------
# Simple disk cache (MF / micro kept separate)
# ----------------------------
CACHE_ROOT = "cache"  # folder created automatically
KEY_DECIMALS = 10


def _tag_float(x: float, nd=10) -> str:
    return f"{x:.{nd}f}".replace(".", "p")

def _theta_tag(theta: float) -> str:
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
    if not os.path.exists(path):
        return {}
    data = np.load(path, allow_pickle=True)
    keys = data["keys"].tolist()
    vals = data["vals"].tolist()
    return dict(zip(keys, vals))

def _save_cache(path: str, d: dict[str, float]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = np.array(list(d.keys()), dtype=object)
    vals = np.array([d[k] for k in d.keys()], dtype=float)
    np.savez(path, keys=keys, vals=vals)

def _make_key(beta: float, alpha: float) -> str:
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
    overwrite: bool = False,   # NEW
):
    """
    kind: 'mf' or 'micro'
    compute_fn: callable(beta, alpha) -> float
    overwrite: if True, force recomputation and overwrite cached entry
    """
    path = _cache_path(
        kind, theta, Delta, T, K, L,
        N_spin=N_spin_cache,
        n_reps=n_reps_cache,
    )
    cache = _load_cache(path)
    key = _make_key(beta, alpha)

    if (not overwrite) and (key in cache):
        # print(f"[CACHE HIT {kind}] {path} | {key}")
        return cache[key]

    # print(f"[CACHE MISS {kind}] {path} | {key}")
    val = float(compute_fn(beta, alpha))
    cache[key] = val
    _save_cache(path, cache)

    if overwrite and key in cache:
        print(f"[CACHE OVERWRITE {kind}] {path} | {key} | n={len(cache)}")
    else:
        print(f"[CACHE SAVE {kind}] {path} | n={len(cache)}")
    return val

# ----------------------------
# Helper functions (raw compute)
# ----------------------------
def mf_m_norm_compute(theta, beta, alpha, K=10):
    """Run mean-field simulation and return ||m|| at late times."""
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

def micro_m_norm_compute(theta, beta, alpha, n_reps=5, K=10):
    """Run microscopic spin simulation n_reps times and return averaged ||m||."""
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
        m_last_micro = m_hist_micro[:L, -K:].T  # (K, L)
        Kmat = np.diag(m_last_micro @ m_last_micro.T)
        vals.append(float(np.mean(Kmat) ** 0.5))
    return float(np.mean(vals))

# ----------------------------
# Cached wrappers (bisection calls these)
# ----------------------------
def mf_m_norm(theta, beta, alpha, K=10, overwrite=False):
    return cached_m_norm(
        kind="mf",
        theta=theta,
        beta=beta,
        alpha=alpha,
        compute_fn=lambda b, a: mf_m_norm_compute(theta, b, a, K=K),
        N_spin_cache=None,
        n_reps_cache=None,
        overwrite=overwrite,   # NEW
    )

def micro_m_norm(theta, beta, alpha, n_reps=5, K=10, overwrite=False):
    return cached_m_norm(
        kind="micro",
        theta=theta,
        beta=beta,
        alpha=alpha,
        compute_fn=lambda b, a: micro_m_norm_compute(theta, b, a, n_reps=n_reps, K=K),
        N_spin_cache=N_spin,
        n_reps_cache=n_reps,
        overwrite=overwrite,   # NEW
    )

# ----------------------------
# Bisection
# ----------------------------
def bisection_alpha_c(
    beta,
    m_func,
    fraction,
    m_kwargs=None,
    alpha_c_hint=None,          # NEW: critical point estimate to guide skipping
    skip_rel=None,              # NEW: e.g. 0.20
    enable_skip=False,          # NEW
):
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
        If enable_skip and alpha is >20% above/below alpha_c_hint,
        skip the expensive evaluation and return something safely
        above/below threshold.
        """
        if not enable_skip:
            return m_func(beta, alpha, **m_kwargs)

        if skip_rel is None or alpha_c_hint is None or (not np.isfinite(alpha_c_hint)) or alpha_c_hint <= 0:
            return m_func(beta, alpha, **m_kwargs)

        # Do NOT skip alpha_min (we already computed it, but keep consistent)
        if abs(alpha - alpha_min) < 1e-15:
            return m0

        lo_band = (1.0 - skip_rel) * alpha_c_hint
        hi_band = (1.0 + skip_rel) * alpha_c_hint

        # Below the band => assume still stable => definitely > threshold
        if alpha < lo_band:
            return 2 * threshold

        # Above the band => assume unstable => definitely < threshold
        if alpha > hi_band:
            return 0 * threshold

        # Within the band => actually compute
        return m_func(beta, alpha, **m_kwargs)

    # Use eval_m everywhere instead of m_func directly
    m_max = eval_m(alpha_max)
    if m_max > threshold:
        print(f"[beta={beta:.3f}] m(alpha_max)={m_max:.4f} > threshold. "
              f"Returning alpha_max={alpha_max:.4f} as lower bound.")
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
# ----------------------------
# Main
# ----------------------------
u_grid = np.linspace(1 / Nbeta, 1.0, Nbeta)[::-1]

mf_alpha_c = np.zeros((len(thetas), Nbeta))
micro_alpha_c = np.zeros((len(thetas), Nbeta)) if RUN_MICRO else None
betas_all = np.zeros((len(thetas), Nbeta))
beta_cs = np.zeros(len(thetas))

print("=== BISECTION SEARCH FOR ALPHA_c(beta) (MF" + (" + MICRO" if RUN_MICRO else "") + ") ===")
print(f"Cache policy: overwrite_mf={overwrite_mf}, overwrite_micro={overwrite_micro}")

for itheta, theta in enumerate(thetas):
    beta_c = (-(1-Delta)*np.cos(theta) + np.sqrt((1-Delta)**2*np.cos(theta)**2 + Delta*(2-Delta)))/Delta
    beta_cs[itheta] = beta_c

    betas = beta_c / u_grid
    betas_all[itheta, :] = betas

    print("\n" + "="*80)
    print(f"theta = {theta:.6f} rad  (theta/pi={theta/np.pi:.6f})")
    print(f"Critical beta from theory: beta_c ≈ {beta_c:.3f}")

    for ib, beta in enumerate(betas):
        print(f"\n######## beta = {beta:.3f} ########")

        if beta <= beta_c:
            print(f"Skipping beta={beta:.3f} since no memory is expected.")
            mf_alpha_c[itheta, ib] = 0
            if RUN_MICRO:
                micro_alpha_c[itheta, ib] = 0
            continue

        mf_ac = bisection_alpha_c(
            beta,
            m_func=lambda b, a, theta=theta: mf_m_norm(theta, b, a, K=K, overwrite=overwrite_mf),
            fraction=mf_fraction,
            m_kwargs={},
            enable_skip=False,   # MF: no skipping needed
        )
        mf_alpha_c[itheta, ib] = mf_ac

        if RUN_MICRO:
            micro_alpha_c[itheta, ib] = bisection_alpha_c(
                beta,
                m_func=lambda b, a, theta=theta: micro_m_norm(theta, b, a, n_reps=n_reps, K=K, overwrite=overwrite_micro),
                fraction=micro_fraction,
                m_kwargs={},
                alpha_c_hint=mf_ac,                 # <- MF critical point guides skipping
                skip_rel=SKIP_REL_AROUND_CRIT,      # <- 0.20
                enable_skip=True,                   # <- turn skipping ON for micro
    )

# ----------------------------
# Plot
# ----------------------------
import seaborn as sns
sns.set_style("white")
plt.rc('text', usetex=True)
plt.rc('font', size=18, family='serif', serif=['latin modern roman'])
plt.rc('legend', fontsize=14)
plt.rc('text.latex', preamble=r'\usepackage{amsmath,bm,newtxmath}')

markers = ['o', 's', 'd', '^', 'v', 'p', '*', 'x']
# dashes = [(1,0), (5,2), (2,2), (1,1), (3,1), (5,1), (7,1), (10,1), (15,1)]
markersize = 4
colors = plt.cm.inferno(np.linspace(0., 0.8, len(thetas)))
plt.figure()
for itheta, theta in enumerate(thetas):
    beta_c = (-(1-Delta)*np.cos(theta) + np.sqrt((1-Delta)**2*np.cos(theta)**2 + Delta*(2-Delta)))/Delta
    beta_cs[itheta] = beta_c

    betas = beta_c / u_grid
    betas_all[itheta, :] = betas

    Ts = 1.0 / betas_all[itheta, :]
    plt.plot(mf_alpha_c[itheta, :], Ts,'-' + markers[itheta % len(markers)], color=colors[itheta], markersize=markersize, label=rf'$\theta={theta/np.pi:.2f}\pi$')
    if RUN_MICRO:
        plt.plot(micro_alpha_c[itheta, :], Ts, '--' + markers[itheta % len(markers)], color=colors[itheta], markersize=markersize)#, label=rf'Micro $\theta={theta/np.pi:.2f}\pi$')

plt.ylabel(r'$T$', rotation=0, labelpad=10)
plt.xlabel(r'$\alpha_c(\beta)$')
plt.axis([0, None, 0, None])
plt.legend(ncol=1, loc='upper right')
plt.tight_layout()
plt.savefig('img/alpha_c_vs_beta_bisection_multi_theta.pdf', bbox_inches='tight')


# x = [0.00029, 0.00033, 0.00085, 0.02374, 0.03683, 0.04317,
#      0.04711, 0.04962, 0.05114, 0.05319, 0.05627, 0.05595]
# y = [0.666667, 0.5, 0.333333, 0.25, 0.2, 0.166667,
#      0.142857, 0.125, 0.111111, 0.1, 0.01, 0.001]

# plt.plot(x, y, marker='o', linestyle='-')

# plt.show()



plt.show()