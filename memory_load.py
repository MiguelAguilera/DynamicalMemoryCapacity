"""
Sweep ||m|| vs alpha at fixed beta for an attractor (chaotic, quasiperiodic, ...).

Two eigenvalue modes, now computed and plotted together:
    "uniform"           — non-condensed patterns share A0's eigenvalue structure.
                          Uses deterministic MeanFieldHopfield (exact 2^M enumeration,
                          no MC noise, no replicates).

    "conjugate"         — non-condensed patterns have conjugate pairs
                          e^{±i phi_k} taken from the eigen-angles of A0.
                          Uses MeanFieldHopfieldMC with mode="conjugate"
                          and phi=eigen_angles.tolist().
                          Multiple replicates produce error bands.

Usage:
    python sweep_alpha_attractor.py
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from mfHopfield import MeanFieldHopfield
from mfHopfieldMC import MeanFieldHopfieldMC
from spin_simulation_hash import run_spin_simulation
from rotation_matrices import soL_from_eigen_angles

import seaborn as sns

sns.set_style("white")
plt.rc("text", usetex=True)
plt.rc("font", size=18, family="serif", serif=["latin modern roman"])
plt.rc("legend", fontsize=14)
plt.rc("text.latex", preamble=r"\usepackage{amsmath,bm,newtxmath}")


# =============================================================================
# Which modes to run
# =============================================================================
RUN_UNIFORM   = False
RUN_CONJUGATE = True

# =============================================================================
# Sweep parameters
# =============================================================================
N_alpha = 201
alpha_min = 0.0
alpha_max = 0.025
alphas = np.linspace(alpha_min, alpha_max, N_alpha)

# N_alpha = 41
# alpha_min = 0.012
# alpha_max = 0.013
# alphas = np.linspace(alpha_min, alpha_max, N_alpha)

# =============================================================================
# Attractor parameters
# =============================================================================
# M = 2
# eigen_angles = np.array([0.25]) * np.pi
# plane_angles = None
# beta = 4.0
# Delta = 0.1

M = 4
eigen_angles = np.array([0.22819907, 1.73024939]) * np.pi
plane_angles = np.array([0.23693737, 1.29573937]) * np.pi
beta = 14.7329
Delta = 0.1


_a0_kwargs = dict(L=M, eigen_angles=eigen_angles)
if plane_angles is not None:
    _a0_kwargs["plane_angles"] = plane_angles
A0 = soL_from_eigen_angles(**_a0_kwargs)

T = 1000          # time steps
K = 50            # tail window for ||m|| averaging
Tinit = 10        # warm-start window: init each run from last Tinit steps of previous run
L_cond = M        # number of condensed patterns
Nsamples = 20_000 # MC samples (conjugate only)

# Warm-start carries R/K/S/G/varrho/samples forward at every alpha>0 step.
# Two known caveats to watch for via the [WS diag] / [R growth] prints:
#   - alpha=0 -> alpha>0 boundary: R_mat grown while alpha=0 has zero effect
#     on that run's own m (sqrt(0)*z=0), so it can be arbitrarily large and
#     inject spurious noise once carried into the first alpha>0 step.
#   - alpha>0 -> alpha>0 steps: carrying the full state forward risks
#     hysteresis, where a new alpha's run relaxes back toward the previous
#     point's branch instead of finding its own self-consistent solution.

# If True, ignore the warm-start chain entirely: every alpha point is an
# independent run starting from m=[1,0,0,0] (the same initial condition for
# every alpha)
COLD_START_EVERY_ALPHA = False

# Replicates (conjugate MF only; uniform MF is deterministic)
n_reps_mf = 3
seed_base = 0

# Error mode: "std", "sem", or "ci95"
err_mode = "std"

# --- Microscopic simulation ---
RUN_MICRO = True
N_spin = 500_000
n_reps_micro = 3

# Cache
CACHE_DIR = os.path.expanduser("~/Desktop/dynamical_hopfield_cache/sweep_alpha_attractor/")
overwrite_mf = False
overwrite_micro = False


# =============================================================================
# Cache helpers
# =============================================================================

def _tag_float(x, nd=8):
    return f"{x:.{nd}f}".replace(".", "p")


def _angles_tag():
    """Encode eigen_angles and plane_angles (in units of pi) into a filename-safe string."""
    ea = "_".join(_tag_float(a / np.pi, 8) for a in eigen_angles)
    if plane_angles is not None:
        pa = "_".join(_tag_float(a / np.pi, 8) for a in plane_angles)
        return f"ea={ea}_pa={pa}"
    return f"ea={ea}"


def _cache_path_uniform():
    fname = (
        f"uniform"
        f"_beta={_tag_float(beta)}"
        f"_Delta={_tag_float(Delta, 6)}"
        f"_T={T}_K={K}_L={L_cond}_M={M}"
        f"_{_angles_tag()}"
        f".npz"
    )
    return os.path.join(CACHE_DIR, fname)


def _cache_path_uniform_ws(alpha, ws_init):
    fname = (
        f"uniform_ws"
        f"_beta={_tag_float(beta)}"
        f"_Delta={_tag_float(Delta, 6)}"
        f"_T={T}_L={L_cond}_M={M}"
        f"_{_angles_tag()}"
        f"_Tinit={Tinit}"
        f"_alpha={_tag_float(alpha)}"
        f"_init={_init_hash(ws_init)}"
        f".npz"
    )
    return os.path.join(CACHE_DIR, fname)


def _cache_path_conjugate(seed_mf):
    phi_tag = "_".join(_tag_float(p / np.pi, 6) for p in eigen_angles)
    fname = (
        f"conjugate"
        f"_phi={phi_tag}"
        f"_beta={_tag_float(beta)}"
        f"_Delta={_tag_float(Delta, 6)}"
        f"_T={T}_K={K}_L={L_cond}_M={M}"
        f"_{_angles_tag()}"
        f"_Nsamples={Nsamples}"
        f"_Tinit={Tinit}"
        f"_seed={seed_mf}"
        f".npz"
    )
    return os.path.join(CACHE_DIR, fname)


def _cache_path_conjugate_ws(seed_mf, alpha, ws_init, light=True):
    """Per-(seed, alpha) cache file storing the warm-start dict (ws_last).
    `light` is encoded in the filename so a light (ms-only) cache entry never
    collides with a heavy (full-state) one for the same (seed, alpha, init)."""
    phi_tag = "_".join(_tag_float(p / np.pi, 6) for p in eigen_angles)
    fname = (
        f"conjugate_ws"
        f"_phi={phi_tag}"
        f"_beta={_tag_float(beta)}"
        f"_Delta={_tag_float(Delta, 6)}"
        f"_T={T}_L={L_cond}_M={M}"
        f"_{_angles_tag()}"
        f"_Nsamples={Nsamples}"
        f"_Tinit={Tinit}"
        f"_seed={seed_mf}"
        f"_alpha={_tag_float(alpha)}"
        f"_init={_init_hash(ws_init)}"
        f"_light={int(light)}"
        f".npz"
    )
    return os.path.join(CACHE_DIR, fname)


def _save_ws(path, ws):
    """Save a warm-start dict to a compressed .npz file, tagged with _WS_VERSION."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {k: np.asarray(v) for k, v in ws.items()}
    payload["_ws_version"] = np.array(_WS_VERSION)
    np.savez_compressed(path, **payload)


def _load_ws(path):
    """
    Load a warm-start dict from a .npz file.

    Raises ValueError if the file is stale (wrong _WS_VERSION or missing 'ms').
    The caller catches this and falls through to recomputation rather than
    crashing or silently returning wrong data.
    """
    data = np.load(path, allow_pickle=False)
    stored = str(data["_ws_version"].item()) if "_ws_version" in data.files else "0"
    if stored != _WS_VERSION:
        raise ValueError(
            f"warm-start version mismatch (file='{stored}', code='{_WS_VERSION}'): {path}"
        )
    ws = {}
    for k in data.files:
        if k == "_ws_version":
            continue
        arr = data[k]
        ws[k] = int(arr) if arr.ndim == 0 and k == "Tinit" else arr
    if "ms" not in ws:
        raise ValueError(f"warm-start missing required field 'ms': {path}")
    return ws


def _cache_path_micro(eigenvalue_mode, seed_micro):
    """Per-seed cache file for microscopic spin simulation."""
    fname = (
        f"micro_{eigenvalue_mode}"
        f"_beta={_tag_float(beta)}"
        f"_Delta={_tag_float(Delta, 6)}"
        f"_T={T}_K={K}_L={L_cond}_M={M}"
        f"_{_angles_tag()}"
        f"_Nspin={N_spin}"
        f"_seed={seed_micro}"
        f".npz"
    )
    return os.path.join(CACHE_DIR, fname)


def _cache_path_micro_slast(eigenvalue_mode, seed_micro, alpha, s_init):
    """Per-(seed, alpha) cache file storing the final spin state s_last."""
    fname = (
        f"micro_{eigenvalue_mode}"
        f"_slast"
        f"_beta={_tag_float(beta)}"
        f"_Delta={_tag_float(Delta, 6)}"
        f"_T={T}_L={L_cond}_M={M}"
        f"_{_angles_tag()}"
        f"_Nspin={N_spin}"
        f"_seed={seed_micro}"
        f"_alpha={_tag_float(alpha)}"
        f"_init={_init_hash(s_init)}"
        f".npz"
    )
    return os.path.join(CACHE_DIR, fname)


def _save_slast(path, s_last):
    """
    Save s_last compactly and losslessly.  Spin values are ±1 (sometimes 0
    for an inactive/dead unit), so they fit in int8 — but we verify this at
    runtime rather than assuming it, so a different representation falls
    back safely to its original dtype instead of silently corrupting data.
    Combined with savez_compressed, this typically shrinks each file 4-8x
    from dtype alone, plus further gains from compression.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = np.asarray(s_last)
    if np.issubdtype(arr.dtype, np.floating) and np.all(np.isin(arr, [-1, 0, 1])):
        arr = arr.astype(np.int8)
    np.savez_compressed(path, s_last=arr)


def _load_slast(path):
    """Load s_last saved by _save_slast."""
    with np.load(path) as data:
        return data['s_last']


def _load_cache(path):
    if not os.path.exists(path):
        return {}
    data = np.load(path, allow_pickle=True)
    return dict(zip(data["keys"].tolist(), data["vals"].tolist()))


def _save_cache(path, d):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = np.array(list(d.keys()), dtype=object)
    vals = np.array([float(np.asarray(d[k]).flat[0]) for k in d.keys()], dtype=float)
    np.savez(path, keys=keys, vals=vals)


# Bump this whenever the warm-start dict schema changes.
# _load_ws treats any version mismatch as a cache miss rather than crashing.
_WS_VERSION = "13"


def _init_hash(init):
    """
    Stable 8-hex-char hash of an init condition (plain array, warm-start dict,
    or None).

    For warm-start dicts we hash the full ms trajectory (all Tinit×M values).
    Two runs with the same full m trajectory but different noise history
    won't arise in a deterministic alpha sweep, so this is sufficient to
    uniquely fingerprint the warm-start.
    """
    if init is None:
        return "none"
    if isinstance(init, dict):
        ms  = np.asarray(init["ms"], dtype=np.float64).ravel()
        arr = ms
    else:
        arr = np.asarray(init, dtype=np.float64).ravel()
    bits = arr.view(np.uint64)
    # Vectorised XOR-fold then murmur3-style finalizer
    h = int(np.bitwise_xor.reduce(bits)) ^ len(bits)
    h ^= h >> 30
    h = (h * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 27
    h = (h * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 31
    return f"{h & 0xFFFFFFFF:08x}"


def _alpha_key(alpha, init=None):
    return f"alpha={np.round(float(alpha), 12):.12f}_init={_init_hash(init)}"


# =============================================================================
# Warm-start helpers (standalone — no changes to MeanFieldHopfieldMC needed)
# =============================================================================


def extract_warm_start_conjugate(sim, Tinit: int, light: bool = False) -> dict:
    """
    Extract the last Tinit steps of sim's state.

    light=True  → only {'Tinit', 'ms'} is saved.  Use this when the
                  ws_last will be discarded or only its final m is needed.
                  Cuts file size from ~hundreds of MB to a few KB.
    light=False → full extraction: trajectory, all 2D time-time matrices,
                  MC sample arrays, conjugate S/G matrices.  Needed when the
                  consumer will call apply_warm_start_conjugate.

    Pure extraction — nothing is recomputed.  For each 2-D matrix [T, T] we
    take the bottom-right [Tinit, Tinit] subblock; for each time-indexed array
    [..., T] we take the last Tinit slice.
    """
    T     = sim.T
    Tinit = min(Tinit, T)
    i0    = T - Tinit          # old-sim index: i0..T-1  →  new-sim: 0..Tinit-1

    if light:
        return {
            'Tinit': Tinit,
            'ms':    sim.ms[i0:].cpu().numpy().copy(),   # [Tinit, M] — tiny
        }

    ws = {
        'Tinit': Tinit,
        # --- trajectory ---
        'ms':      sim.ms[i0:].cpu().numpy().copy(),          # [Tinit, M]
        'varrhos': sim.varrhos[i0:].cpu().numpy().copy(),     # [Tinit]
        'alpha1':  sim.alpha1[i0:].cpu().numpy().copy(),      # [Tinit]
        # --- all 2D time-time matrices (bottom-right [Tinit,Tinit] block) ---
        'varrho_mat': sim.varrho_mat[i0:, i0:].cpu().numpy().copy(),
        'q_mat':      sim.q_mat[i0:, i0:].cpu().numpy().copy(),
        'tt_mat':     sim.tt_mat[i0:, i0:].cpu().numpy().copy(),
        'tx_mat':     sim.tx_mat[i0:, i0:].cpu().numpy().copy(),
        'R_mat':      sim.R_mat[i0:, i0:].cpu().numpy().copy(),
        'K_mat':      sim.K_mat[i0:, i0:].cpu().numpy().copy(),
        # L_chol is NOT stored: the subblock diagonal is a tiny residual that
        # causes division-by-zero in _extend_cholesky.  It is recomputed from
        # R_mat in apply_warm_start_conjugate instead.
        # --- MC arrays ---
        'eps':            sim.eps[:, :, i0:].cpu().numpy().copy(),          # [n_cfg, Ns, Tinit]
        'x_samples':      sim.x_samples[:, :, i0:].cpu().numpy().copy(),   # [n_cfg, Ns, Tinit]
        'tau_samples':    sim.tau_samples[:, :, i0:].cpu().numpy().copy(),
        'tanh_h_samples': sim.tanh_h_samples[:, :, i0:].cpu().numpy().copy(),
        'D_cache':        sim.D_cache[:, :, i0:].cpu().numpy().copy(),
        'C_accum':        sim.C_accum.cpu().numpy().copy(),                 # [n_cfg, Ns]
    }
    if sim.mode == 'conjugate':
        ws['S_mats'] = np.stack(
            [Sk[i0:, i0:].cpu().numpy().copy() for Sk in sim.S_mats]
        )  # [n_pairs, Tinit, Tinit] complex64
        ws['G_mats'] = np.stack(
            [Gk[i0:, i0:].cpu().numpy().copy() for Gk in sim.G_mats]
        )
    return ws


def apply_warm_start_conjugate(sim, ws: dict) -> int:
    """
    Fill slots 0..Tinit-1 of sim with the warm-start state from ws.
    Pure copy — nothing is recomputed.

    After this call the sim looks as if it had already run Tinit steps at
    the old alpha.  The caller runs step(Tinit-1) onwards; step(Tinit-1)
    produces ms[Tinit], the first new data point at the new alpha.

    The only discontinuity is that alpha changes at step Tinit; all internal
    matrices (R, K, S, G, L_chol, z_cache, varrho) are copied exactly as the
    old sim held them, so the step(Tinit) update sees a fully populated
    history as if the new sim itself had computed those steps.
    """
    Tinit = int(ws['Tinit'])
    if Tinit == 0:
        return 0

    dev, dt = sim.device, sim.dtype

    def _t(arr, d=None):
        return torch.as_tensor(np.asarray(arr), dtype=d or dt, device=dev)

    # --- trajectory ---
    sim.ms[0:Tinit]      = _t(ws['ms'])
    sim.m                = sim.ms[Tinit - 1].clone()
    sim.varrhos[0:Tinit] = _t(ws['varrhos'])
    sim.alpha1[0:Tinit]  = _t(ws['alpha1'])

    # --- 2D matrices: top-left [Tinit, Tinit] block ---
    sim.varrho_mat[0:Tinit, 0:Tinit] = _t(ws['varrho_mat'])
    sim.q_mat[0:Tinit,   0:Tinit]    = _t(ws['q_mat'])
    sim.tt_mat[0:Tinit,  0:Tinit]    = _t(ws['tt_mat'])
    sim.tx_mat[0:Tinit,  0:Tinit]    = _t(ws['tx_mat'])
    sim.R_mat[0:Tinit,   0:Tinit]    = _t(ws['R_mat'])
    sim.K_mat[0:Tinit,   0:Tinit]    = _t(ws['K_mat'])

    # L_chol is rebuilt rather than copied, since the old subblock's diagonal
    # is a residual that can be near-zero and make the extension singular.
    # z_cache is rebuilt alongside it from the inherited eps, which keeps
    # cross-period noise covariance exact (L_chol is lower-triangular).
    sim.eps[:, :, 0:Tinit] = _t(ws['eps'], d=torch.float16)
    for t in range(Tinit):
        sim._extend_cholesky(t)
        sim._compute_z(t)

    # --- MC arrays ---
    sim.x_samples[:, :, 0:Tinit]      = _t(ws['x_samples'],     d=torch.int8)
    sim.tau_samples[:, :, 0:Tinit]    = _t(ws['tau_samples'],   d=torch.int8)
    sim.tanh_h_samples[:, :, 0:Tinit] = _t(ws['tanh_h_samples'],d=torch.float16)
    sim.D_cache[:, :, 0:Tinit]        = _t(ws['D_cache'],        d=torch.float16)
    sim.C_accum[:]                    = _t(ws['C_accum'],         d=torch.float16)

    # --- conjugate-mode complex matrices ---
    if sim.mode == 'conjugate' and 'S_mats' in ws:
        for k in range(sim.n_pairs):
            sim.S_mats[k][0:Tinit, 0:Tinit] = _t(ws['S_mats'][k], d=torch.complex64)
            sim.G_mats[k][0:Tinit, 0:Tinit] = _t(ws['G_mats'][k], d=torch.complex64)

    return Tinit


def extract_warm_start_uniform(sim, Tinit: int) -> dict:
    """Extract last Tinit steps of a MeanFieldHopfield sim.  No MC arrays —
    just the trajectory and the five 2D time-time matrices."""
    T     = sim.T
    Tinit = min(Tinit, T)
    i0    = T - Tinit
    return {
        'Tinit':       Tinit,
        'ms':          sim.ms[i0:].cpu().numpy().copy(),
        't2s':         sim.t2s[i0:].cpu().numpy().copy(),
        'varrhos':     sim.varrhos[i0:].cpu().numpy().copy(),
        'alpha1':      sim.alpha1[i0:].cpu().numpy().copy(),
        'varrho_mat':  sim.varrho_mat[i0:, i0:].cpu().numpy().copy(),
        'q_mat':       sim.q_mat[i0:, i0:].cpu().numpy().copy(),
        'R_mat':       sim.R_mat[i0:, i0:].cpu().numpy().copy(),
        'tt_mat':      sim.tt_mat[i0:, i0:].cpu().numpy().copy(),
        'tx_mat':      sim.tx_mat[i0:, i0:].cpu().numpy().copy(),
    }


def apply_warm_start_uniform(sim, ws: dict) -> int:
    """Fill slots 0..Tinit-1 of a MeanFieldHopfield sim from ws.
    Returns Tinit so the caller can start the step loop at Tinit-1."""
    Tinit = int(ws['Tinit'])
    if Tinit == 0:
        return 0
    dev, dt = sim.device, sim.dtype
    _t = lambda a: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)

    sim.ms[0:Tinit]          = _t(ws['ms'])
    sim.t2s[0:Tinit]         = _t(ws['t2s'])
    sim.varrhos[0:Tinit]     = _t(ws['varrhos'])
    sim.alpha1[0:Tinit]      = _t(ws['alpha1'])

    sim.varrho_mat[0:Tinit, 0:Tinit] = _t(ws['varrho_mat'])
    sim.q_mat[0:Tinit,  0:Tinit]     = _t(ws['q_mat'])
    sim.R_mat[0:Tinit,  0:Tinit]     = _t(ws['R_mat'])
    sim.tt_mat[0:Tinit, 0:Tinit]     = _t(ws['tt_mat'])
    sim.tx_mat[0:Tinit, 0:Tinit]     = _t(ws['tx_mat'])

    sim.m  = sim.ms[Tinit - 1].clone()
    sim.t2 = sim.t2s[Tinit - 1].clone()
    return Tinit


# =============================================================================
# Compute functions
# =============================================================================

def compute_m_norm_uniform(alpha, ws_init=None):
    sim = MeanFieldHopfield(
        beta=float(beta),
        alpha=float(alpha),
        A0=A0,
        T=T,
        L=L_cond,
        Delta=Delta,
    )
    if ws_init is not None:
        t_start = apply_warm_start_uniform(sim, ws_init) - 1
        t_start = max(0, t_start)
    else:
        t_start = 0
    with torch.no_grad():
        for t in range(t_start, sim.T - 1):
            sim.step(t)
    m_hist = sim.ms
    m_tail = m_hist[-K:, :]
    norms_sq = torch.sum(m_tail ** 2, dim=1)
    ws_last = extract_warm_start_uniform(sim, Tinit)
    return float(torch.mean(norms_sq).sqrt()), ws_last


def compute_m_norm_conjugate(alpha, seed_mf, ws_init=None, extract_light=True):
    """
    extract_light: passed straight to extract_warm_start_conjugate for the
    OUTGOING ws_last.  Set False only when the consumer of this ws_last will
    need the heavy fields (apply_warm_start_conjugate); True saves the heavy
    MC sample arrays from being computed and written to disk when they'd be
    discarded unread.
    """
    torch.manual_seed(seed_mf)
    np.random.seed(seed_mf)
    sim = MeanFieldHopfieldMC(
        beta=float(beta),
        alpha=float(alpha),
        A0=A0,
        T=T,
        L=L_cond,
        Delta=Delta,
        Nsamples=Nsamples,
        mode="conjugate",
        phi=eigen_angles.tolist(),
    )
    if ws_init is not None:
        Tinit_used = apply_warm_start_conjugate(sim, ws_init)
        t_start = max(0, Tinit_used - 1)

        # Warm-start diagnostics: flags anomalies at the alpha=0 -> alpha>0
        # boundary and lets hysteresis be spotted from ||m|| behaviour below.
        tb = Tinit_used - 1   # boundary step index in new sim
        if tb >= 0:
            R_diag = sim.R_mat[tb, tb].item()
            z_std  = sim.z_cache[tb].float().std().item()
            K_max  = sim.K_mat[tb, :tb+1].abs().max().item() if tb > 0 else 0.0
            v_sub  = sim.varrho_mat[tb, tb-1].item() if tb > 0 else 0.0
            print(f"  [WS diag] t_start={t_start}  R_mat[{tb},{tb}]={R_diag:.4f}"
                  f"  z_std={z_std:.4f}  var=alpha*R={alpha*R_diag:.6f}"
                  f"  K_max={K_max:.4f}  varrho_sub={v_sub:.4f}"
                  f"  ||m_ws||={sim.ms[tb].norm().item():.4f}")
    else:
        t_start = 0

    with torch.no_grad():
        # run first 10 new steps with per-step ‖m‖ print, then the rest silently
        n_diag = min(10, sim.T - 1 - t_start)
        for t in range(t_start, t_start + n_diag):
            sim.step(t)
            print(f"  [WS diag] step {t:4d} → ||m||={sim.ms[t+1].norm().item():.4f}")
        for t in range(t_start + n_diag, sim.T - 1):
            sim.step(t)

    # R_mat[t,t] growth curve over the whole run — helps spot the alpha=0
    # latent-divergence issue (R growing with no effect on m while alpha=0).
    checkpoints = sorted(set([0, T // 10, T // 4, T // 2, 3 * T // 4, T - 1]))
    diag_str = "  ".join(f"R[{t},{t}]={sim.R_mat[t, t].item():.3g}" for t in checkpoints)
    print(f"  [R growth] alpha={alpha:.6f}  {diag_str}")

    m_hist = sim.ms
    m_tail = m_hist[-K:, :]
    norms_sq = torch.sum(m_tail ** 2, dim=1)
    ws_last = extract_warm_start_conjugate(sim, Tinit, light=extract_light)
    return float(torch.mean(norms_sq).sqrt()), ws_last


def compute_m_norm_micro(alpha, seed_micro, eigenvalue_mode, s_init=None):
    extra_kwargs = {}
    if eigenvalue_mode == "conjugate":
        extra_kwargs["Au"] = A0

    out = run_spin_simulation(
        N=N_spin,
        T=T,
        L=L_cond,
        beta=float(beta),
        alpha=float(alpha),
        A0=A0,
        Delta=Delta,
        seed=seed_micro,
        m1_init=None,
        s_init=s_init,
        plot=False,
        mem=None,
        verbose=False,
        **extra_kwargs,
    )
    m_hist = out["m_hist"]
    m_tail = m_hist[:L_cond, -K:].T
    norms_sq = np.sum(m_tail ** 2, axis=1)
    s_last = out["s_last"].copy()
    return float(np.mean(norms_sq) ** 0.5), s_last


# =============================================================================
# Cached wrappers
# =============================================================================

def cached_m_norm_uniform(alpha, ws_init=None):
    path = _cache_path_uniform()
    ws_path = _cache_path_uniform_ws(alpha, ws_init)
    cache = _load_cache(path)
    key = _alpha_key(alpha, ws_init)
    if (not overwrite_mf) and (key in cache) and os.path.exists(ws_path):
        val = float(np.asarray(cache[key]).flat[0])
        ws_last = _load_ws(ws_path)
        return val, ws_last
    val, ws_last = compute_m_norm_uniform(alpha, ws_init=ws_init)
    cache[key] = val
    _save_cache(path, cache)
    _save_ws(ws_path, ws_last)
    print(f"[CACHE uniform] alpha={alpha:.6f}, ||m||={val:.6f}  (n={len(cache)})")
    return val, ws_last


def cached_m_norm_conjugate(alpha, seed_mf, ws_init=None, extract_light=True):
    path = _cache_path_conjugate(seed_mf)
    ws_path = _cache_path_conjugate_ws(seed_mf, alpha, ws_init, light=extract_light)
    cache = _load_cache(path)
    key = _alpha_key(alpha, ws_init)
    if (not overwrite_mf) and (key in cache) and os.path.exists(ws_path):
        try:
            ws_last = _load_ws(ws_path)
            val = float(np.asarray(cache[key]).flat[0])
            print(f"[CACHE hit]  alpha={alpha:.6f}, seed={seed_mf}, ||m||={val:.6f}")
            return val, ws_last
        except (ValueError, KeyError, Exception) as e:
            print(f"[CACHE miss] Stale or corrupt ws file ({e}); recomputing.")
    val, ws_last = compute_m_norm_conjugate(alpha, seed_mf, ws_init=ws_init,
                                              extract_light=extract_light)
    cache[key] = val
    _save_cache(path, cache)
    _save_ws(ws_path, ws_last)
    print(f"[CACHE conjugate] alpha={alpha:.6f}, seed={seed_mf}, ||m||={val:.6f}  (n={len(cache)})")
    return val, ws_last


def cached_m_norm_micro(alpha, seed_micro, eigenvalue_mode, s_init=None):
    path = _cache_path_micro(eigenvalue_mode, seed_micro)
    slast_path = _cache_path_micro_slast(eigenvalue_mode, seed_micro, alpha, s_init)
    cache = _load_cache(path)
    key = _alpha_key(alpha, s_init)

    # If scalar norm is cached and s_last file exists, return both from disk
    if (not overwrite_micro) and (key in cache) and os.path.exists(slast_path):
        val = float(np.asarray(cache[key]).flat[0])
        s_last = _load_slast(slast_path)
        return val, s_last

    # Otherwise (re)compute
    val, s_last = compute_m_norm_micro(alpha, seed_micro, eigenvalue_mode, s_init=s_init)

    # Save scalar norm in the shared .npz cache (scalar only, as before)
    cache[key] = val
    _save_cache(path, cache)

    # Save s_last compactly (int8 + compression when values allow it)
    _save_slast(slast_path, s_last)

    print(f"[CACHE micro/{eigenvalue_mode}] alpha={alpha:.6f}, seed={seed_micro}, ||m||={val:.6f}  (n={len(cache)})")
    return val, s_last


# =============================================================================
# Error bar helper
# =============================================================================

def compute_errorbar(vals, mode="std"):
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
    return float(s)


# =============================================================================
# Main sweep
# =============================================================================
if __name__ == "__main__":
    print(f"Sweeping alpha in [{alpha_min}, {alpha_max}] with {N_alpha} points")
    print(f"beta = {beta}, Delta = {Delta}, M = {M}")
    print(f"eigen_angles / pi = {eigen_angles / np.pi}")
    if plane_angles is not None:
        print(f"plane_angles / pi = {plane_angles / np.pi}")
    print(f"Eigenvalues of A0: {np.linalg.eigvals(A0)}")
    print(f"Run uniform MF: {RUN_UNIFORM}   |   Run conjugate MF: {RUN_CONJUGATE}")
    if RUN_CONJUGATE:
        phi_str = ", ".join(f"phi_{j+1}={eigen_angles[j]/np.pi:.4f}π"
                            for j in range(len(eigen_angles)))
        print(f"Conjugate pairs:  {phi_str}")
        print(f"MF replicates: {n_reps_mf}, Nsamples: {Nsamples}, Tinit: {Tinit}",
              f"warm_start_mode: {'cold_every_alpha' if COLD_START_EVERY_ALPHA else 'full'}")
    if RUN_MICRO:
        print(f"Micro: N={N_spin}, replicates={n_reps_micro}")
    print()

    # =================================================================
    # Uniform MF sweep
    # =================================================================
    m_uniform_mean = None
    if RUN_UNIFORM:
        m_uniform = np.zeros(N_alpha)
        # Seed from alpha=0
        print("[MF uniform] Seeding from alpha=0 ...")
        _, ws_init_uniform = cached_m_norm_uniform(0.0, ws_init=None)
        for ia, alpha in enumerate(alphas):
            print(f"[MF uniform] alpha = {alpha:.6f} ({ia+1}/{N_alpha})")
            val, ws_init_uniform = cached_m_norm_uniform(alpha, ws_init=ws_init_uniform)
            m_uniform[ia] = val
        m_uniform_mean = m_uniform

    # =================================================================
    # Conjugate MF sweep
    # =================================================================
    m_conjugate_mean = None
    m_conjugate_err = None
    if RUN_CONJUGATE:
        m_conj_all = np.full((N_alpha, n_reps_mf), np.nan)
        if COLD_START_EVERY_ALPHA:
            # Every alpha point fully independent: m=[1,0,0,0], R/K/S/G/varrho
            # rebuilt from scratch, no chain at all.  Apples-to-apples baseline
            # against the chained (warm-started) sweep over the SAME alpha
            # range and CURRENT bug-fixed settings.
            print("[MF conjugate] Cold-start mode: every alpha independent ...")
            for ia, alpha in enumerate(alphas):
                print(f"\n[MF conjugate] alpha = {alpha:.6f} ({ia+1}/{N_alpha})")
                for k in range(n_reps_mf):
                    seed_k = seed_base + 2000 * k
                    val, _ = cached_m_norm_conjugate(alpha, seed_mf=seed_k, ws_init=None)
                    m_conj_all[ia, k] = val
        else:
            # Seed each replicate from its own alpha=0 run
            ws_init_conj = {}     # seed_k -> warm-start dict (last Tinit steps)
            print("[MF conjugate] Seeding replicates from alpha=0 ...")
            for k in range(n_reps_mf):
                seed_k = seed_base + 2000 * k
                val0, ws_init_conj[seed_k] = cached_m_norm_conjugate(0.0, seed_mf=seed_k, ws_init=None)
                # Store seeding result directly for the alpha=0 sweep point so we
                # don't run alpha=0 twice (which would compound R_mat inflation).
                if len(alphas) > 0 and alphas[0] == 0.0:
                    m_conj_all[0, k] = val0
            for ia, alpha in enumerate(alphas):
                # Skip alpha=0: already handled by seeding above.
                if alpha == 0.0:
                    continue
                print(f"\n[MF conjugate] alpha = {alpha:.6f} ({ia+1}/{N_alpha})")
                for k in range(n_reps_mf):
                    seed_k = seed_base + 2000 * k
                    val, ws_init_conj[seed_k] = cached_m_norm_conjugate(
                        alpha, seed_mf=seed_k, ws_init=ws_init_conj[seed_k],
                        extract_light=False,
                    )
                    m_conj_all[ia, k] = val
        m_conjugate_mean = np.nanmean(m_conj_all, axis=1)
        m_conjugate_err  = np.array([compute_errorbar(m_conj_all[ia, :], mode=err_mode)
                                     for ia in range(N_alpha)])

    # =================================================================
    # Microscopic sweeps (one per active mode)
    # =================================================================
    micro_results = {}   # eigenvalue_mode -> (mean, err)
    if RUN_MICRO:
        for ev_mode in ["uniform", "conjugate"]:
            run_this = (ev_mode == "uniform" and RUN_UNIFORM) or \
                       (ev_mode == "conjugate" and RUN_CONJUGATE)
            if not run_this:
                continue

            m_micro_all = np.full((N_alpha, n_reps_micro), np.nan)
            # Seed each replicate from its own alpha=0 run
            s_init_micro = {}  # seed_k -> s_last
            print(f"[MICRO {ev_mode}] Seeding replicates from alpha=0 ...")
            for k in range(n_reps_micro):
                seed_k = seed_base + 1000 * k
                _, s_init_micro[seed_k] = cached_m_norm_micro(0.0, seed_k, ev_mode, s_init=None)

            for ia, alpha in enumerate(alphas):
                print(f"\n[MICRO {ev_mode}] alpha = {alpha:.6f} ({ia+1}/{N_alpha})")
                for k in range(n_reps_micro):
                    seed_k = seed_base + 1000 * k
                    val, s_init_micro[seed_k] = cached_m_norm_micro(
                        alpha, seed_k, ev_mode, s_init=s_init_micro[seed_k]
                    )
                    m_micro_all[ia, k] = val

            micro_results[ev_mode] = (
                np.nanmean(m_micro_all, axis=1),
                np.array([compute_errorbar(m_micro_all[ia, :], mode=err_mode)
                          for ia in range(N_alpha)]),
            )

    # =================================================================
    # Plot
    # =================================================================
    fig, ax = plt.subplots(figsize=(6, 3))

    # Inferno: uniform in purple range, conjugate in orange range
    _cmap = plt.cm.inferno
    c_uni_mf,  c_uni_mi  = _cmap(0.20), _cmap(0.6)   # purple dark/light
    c_conj_mf, c_conj_mi = _cmap(0.40), _cmap(0.80)   # orange dark/light
    #   MF = squares + solid line,  Micro = circles + errorbars

    # --- Uniform ---
    if m_uniform_mean is not None:
        ax.plot(alphas, m_uniform_mean, "s-", color=c_uni_mf, markersize=4,
                label="MF (uniform)", zorder=1)
        if "uniform" in micro_results:
            mm, me = micro_results["uniform"]
            ax.errorbar(alphas, mm, yerr=me, fmt="o", color=c_uni_mi,
                        markersize=4, capsize=3, alpha=0.5,
                        label="micro (uniform)", zorder=2)

    # --- Conjugate ---
    if m_conjugate_mean is not None:
        ax.plot(alphas, m_conjugate_mean, "s-", color=c_conj_mf, markersize=4,
                label="MF (conjugate)", zorder=1)
        if m_conjugate_err is not None:
            ax.fill_between(alphas,
                            m_conjugate_mean - m_conjugate_err,
                            m_conjugate_mean + m_conjugate_err,
                            color=c_conj_mi, alpha=0.2)
        if "conjugate" in micro_results:
            mm, me = micro_results["conjugate"]
            ax.errorbar(alphas, mm, yerr=me, fmt="o", color=c_conj_mi,
                        markersize=4, capsize=3, alpha=0.5,
                        label="micro (conjugate)", zorder=2)

    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$\|\bm{m}\|$", rotation=0, labelpad=25)
    ax.set_xlim(alpha_min, alpha_max)
    ax.set_ylim(0, None)
    # reorder legend: MF uni, Micro uni, MF conj, Micro conj
    handles, labels = ax.get_legend_handles_labels()
    order = ["MF (uniform)", "micro (uniform)", "MF (conjugate)", "micro (conjugate)"]
    ordered = [(h, l) for o in order for h, l in zip(handles, labels) if l == o]
    if ordered:
        ax.legend(*zip(*ordered), loc="lower left", borderpad=0.3,
                  handletextpad=0.3, labelspacing=0.2, handlelength=1.5)

    fig.tight_layout()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    outpath = os.path.join(script_dir, "img", "m_vs_alpha_attractor.pdf")
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath, bbox_inches="tight")
    print(f"\nSaved plot to {outpath}")
    plt.show()