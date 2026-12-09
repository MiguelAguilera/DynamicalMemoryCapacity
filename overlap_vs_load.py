"""
overlap_vs_load.py -- Retrieval overlap ||m|| vs memory load alpha for the chaotic attractor (Fig. 2b).

Sweeps the load alpha at fixed beta for a 4x4 orthogonal target matrix
A^0 in SO(4) whose alpha = 0 overlap dynamics is chaotic (the matrix found by
chaotic_attractor_search.py, End Matter "Chaotic attractor search"; beta = 14.7329,
Delta = 0.1). ||m|| is the RMS overlap over the last K time steps. The
mean-field (MF) theory is compared with microscopic spin simulations
(N = 500,000) in two eigenvalue settings, computed and plotted together:

- "isotropic" : disorder blocks are random orthogonal matrices with uniformly
                distributed eigenphases, so the retarded kernel K = 0. MF is
                solved with the deterministic MeanFieldHopfield (no MC noise,
                no replicates).
- "coherent"  : all disorder blocks share the eigenphases of A^0, i.e.
                coherent conjugate pairs e^{±i phi_k}. MF is solved by Monte
                Carlo sampling of the effective single-spin process
                (MeanFieldHopfieldMC, mode="coherent", phi=eigen_angles);
                n_reps_mf replicates give the error band.

The sweep is run as a continuation in alpha: each point is warm-started from
the end of the previous one (see the "Warm-start" sections below), and every
point is cached on disk so the sweep can be resumed.

Notation: `varrho` in the solvers is the response function χ of the paper;
`R_mat`, `K_mat`, `q_mat` are R, K and q; `S`/`G` are the complex auxiliary
matrices of the recursions for R and K. `L_cond` is the number of target
(condensed) patterns M.

Usage
-----
    python overlap_vs_load.py           # run from the repository root
    python overlap_vs_load.py --help    # all options (sizes, ranges, ...)
    python overlap_vs_load.py --no-plot # fill the cache only (no LaTeX needed)

Outputs
-------
    img/Fig2b.pdf                   # the figure
    ~/dynamical_hopfield_cache/sweep_alpha_attractor/   # cache (CACHE_DIR)
"""

import argparse
import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from core.meanfield_isotropic import MeanFieldHopfield
from core.meanfield_montecarlo import MeanFieldHopfieldMC
from core.spin_simulation import run_spin_simulation
from core.rotation_matrices import soL_from_eigen_angles

import seaborn as sns

# Plot style (LaTeX rendering; requires a working LaTeX installation)
sns.set_style("white")
plt.rc("text", usetex=True)
plt.rc("font", size=18, family="serif", serif=["latin modern roman"])
plt.rc("legend", fontsize=14)
plt.rc("text.latex", preamble=r"\usepackage{amsmath,bm,newtxmath}")


# =============================================================================
# Which modes to run
# =============================================================================

RUN_ISOTROPIC   = True
RUN_COHERENT = True

# =============================================================================
# Sweep parameters
# =============================================================================

N_alpha = 101
alpha_min = 0.0
alpha_max = 0.025
alphas = np.linspace(alpha_min, alpha_max, N_alpha)


# =============================================================================
# Attractor parameters
# =============================================================================


# Chaotic attractor of Fig. 2 (found by chaotic_attractor_search.py): A^0 in SO(4) with
# eigenphases phi_1 ~ 0.23 pi and phi_2 ~ 2 pi - 1.73 pi = 0.27 pi
M = 4
eigen_angles = np.array([0.22819907, 1.73024939]) * np.pi
plane_angles = np.array([0.23693737, 1.29573937]) * np.pi
beta = 14.7329
Delta = 0.1


# Build A^0 from its eigen-angles and Givens plane angles
_a0_kwargs = dict(L=M, eigen_angles=eigen_angles)
if plane_angles is not None:
    _a0_kwargs["plane_angles"] = plane_angles
A0 = soL_from_eigen_angles(**_a0_kwargs)

T = 1000          # Time steps
K = 50            # Tail window for ||m|| averaging
Tinit_isotropic   = 50  # Warm-start window (isotropic mode): init each run from last Tinit steps of previous run
Tinit_coherent = 50  # Warm-start window (coherent mode)
L_cond = M        # Number of condensed (target) patterns
Nsamples = 10_000 # MC samples (coherent only)

# Warm-start strategy for alpha>0 → alpha>0 chain steps of the coherent MF
# (the alpha=0 boundary always uses "m_only" regardless of this flag — see
# sweep loop).
# "full"   — carry R/K/S/G/varrho/samples forward; cheap (Tinit fresh steps
#            per point) but risks HYSTERESIS: the new alpha's run may just
#            relax back toward the previous point's branch instead of
#            discovering the true self-consistent solution at the new alpha,
#            because it inherits a configuration already settled under
#            slightly different physics.
# "m_only" — only carry m forward; every point runs the full T steps with
#            R/K/S/G/varrho rebuilt from scratch.  Slower (no compute saved
#            beyond a better initial m), but each alpha point is
#            independently self-consistent with no inherited branch bias.
WARM_START_MODE = "full"

# If True, ignore the warm-start chain entirely (coherent MF): every alpha
# point is an independent run starting from m=[1,0,0,0] (the same initial
# condition for every alpha)
COLD_START_EVERY_ALPHA = False

# Same ablation, for the isotropic (deterministic) branch. With the corrected
# warm-start now carrying q/R/tt/tx/varrho forward alongside m (not just m),
# this is the direct test of whether the isotropic MF transition location is
# a genuine self-consistent result or an artifact of continuation riding a
# metastable branch: True reruns every alpha independently from
# m=[1,0,0,0], (cold reset(), no ws_init at all); False chains
# ws_init forward as before (m_only at alpha=0, full thereafter).
COLD_START_EVERY_ALPHA_ISOTROPIC = False

# Replicates (coherent MF only; isotropic MF is deterministic)
n_reps_mf = 5
seed_base = 0

# Error mode: "std", "sem", or "ci95"
err_mode = "std"

# --- Microscopic simulation ---
RUN_MICRO = True
N_spin = 500_000
n_reps_micro = 10

# Cache: one scalar-||m|| file per stream plus one warm-start/final-state file
# per (alpha, init). Kept outside the repository because the files can be large.
CACHE_DIR = os.path.expanduser("~/dynamical_hopfield_cache/sweep_alpha_attractor")
overwrite_mf = False
overwrite_micro = False


# =============================================================================
# Cache helpers
# =============================================================================

def _tag_float(x, nd=8):
    """Format a float into a filename-safe token (replace '.' with 'p')."""
    return f"{x:.{nd}f}".replace(".", "p")


def _angles_tag():
    """Encode eigen_angles and plane_angles (in units of pi) into a filename-safe string."""
    ea = "_".join(_tag_float(a / np.pi, 8) for a in eigen_angles)
    if plane_angles is not None:
        pa = "_".join(_tag_float(a / np.pi, 8) for a in plane_angles)
        return f"ea={ea}_pa={pa}"
    return f"ea={ea}"


def _cache_path_isotropic():
    """Return the path of the {alpha key -> ||m||} cache for the isotropic MF."""
    fname = (
        f"isotropic"
        f"_beta={_tag_float(beta)}"
        f"_Delta={_tag_float(Delta, 6)}"
        f"_T={T}_K={K}_L={L_cond}_M={M}"
        f"_{_angles_tag()}"
        f".npz"
    )
    return os.path.join(CACHE_DIR, fname)


def _cache_path_isotropic_ws(alpha, ws_init, ws_mode="full"):
    """Return the per-(alpha, init) cache path of the isotropic warm-start dict (ws_last).

    `ws_mode` is encoded in the filename so an m_only cache entry never
    collides with a full one for the same (alpha, init).
    """
    fname = (
        f"isotropic_ws"
        f"_beta={_tag_float(beta)}"
        f"_Delta={_tag_float(Delta, 6)}"
        f"_T={T}_L={L_cond}_M={M}"
        f"_{_angles_tag()}"
        f"_Tinit={Tinit_isotropic}"
        f"_alpha={_tag_float(alpha)}"
        f"_init={_init_hash(ws_init)}"
        f"_mode={ws_mode}"
        f".npz"
    )
    return os.path.join(CACHE_DIR, fname)


def _cache_path_coherent(seed_mf):
    """Return the path of the {alpha key -> ||m||} cache for the coherent MF (per seed)."""
    phi_tag ="_".join(_tag_float(p / np.pi, 6) for p in eigen_angles)
    fname = (
        f"coherent"
        f"_phi={phi_tag}"
        f"_beta={_tag_float(beta)}"
        f"_Delta={_tag_float(Delta, 6)}"
        f"_T={T}_K={K}_L={L_cond}_M={M}"
        f"_{_angles_tag()}"
        f"_Nsamples={Nsamples}"
        f"_Tinit={Tinit_coherent}_ws{_WS_VERSION}"
        f"_seed={seed_mf}"
        f".npz"
    )
    return os.path.join(CACHE_DIR, fname)


def _cache_path_coherent_ws(seed_mf, alpha, ws_init, light=True):
    """Return the per-(seed, alpha, init) cache path of the coherent warm-start dict (ws_last).

    `light` is encoded in the filename so a light (ms-only) cache entry never
    collides with a heavy (full-state) one for the same (seed, alpha, init).
    """
    phi_tag = "_".join(_tag_float(p / np.pi, 6) for p in eigen_angles)
    fname = (
        f"coherent_ws"
        f"_phi={phi_tag}"
        f"_beta={_tag_float(beta)}"
        f"_Delta={_tag_float(Delta, 6)}"
        f"_T={T}_L={L_cond}_M={M}"
        f"_{_angles_tag()}"
        f"_Nsamples={Nsamples}"
        f"_Tinit={Tinit_coherent}_ws{_WS_VERSION}"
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
    """Load a warm-start dict from a .npz file.

    The caller catches the ValueError below and falls through to
    recomputation rather than crashing or silently returning wrong data.

    Raises
    ------
    ValueError
        If the file is stale (wrong _WS_VERSION or missing 'ms').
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
    """Return the per-seed {alpha key -> ||m||} cache path for the microscopic simulation."""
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
    """Return the per-(seed, alpha, init) cache path of the final spin state s_last."""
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
    """Save the final spin state s_last compactly and losslessly.

    Float arrays whose values are all ±1 are stored as int8; any other
    content keeps its original dtype, so nothing is silently corrupted.
    Combined with savez_compressed, this typically shrinks each file 4-8x
    from dtype alone, plus further gains from compression.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = np.asarray(s_last)
    if np.issubdtype(arr.dtype, np.floating) and np.all(np.isin(arr, [-1, 1])):
        arr = arr.astype(np.int8)
    np.savez_compressed(path, s_last=arr)


def _load_slast(path):
    """Load s_last saved by _save_slast."""
    with np.load(path) as data:
        return data['s_last']


def _load_cache(path):
    """Load a {key -> value} dict from an npz cache file; empty dict if missing."""
    if not os.path.exists(path):
        return {}
    data = np.load(path, allow_pickle=True)
    return dict(zip(data["keys"].tolist(), data["vals"].tolist()))


def _save_cache(path, d):
    """Write a {key -> scalar} dict to an npz cache file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = np.array(list(d.keys()), dtype=object)
    vals = np.array([float(np.asarray(d[k]).flat[0]) for k in d.keys()], dtype=float)
    np.savez(path, keys=keys, vals=vals)


# Bump this whenever the warm-start dict schema or its replay changes (e.g.
# z_cache → eps; "16": the replay is done in float32 instead of float16;
# "17": an m_only start draws its initial spins from the inherited m).
# _load_ws treats any version mismatch as a cache miss rather than crashing.
_WS_VERSION = "17"


def _init_hash(init):
    """Return a stable 8-hex-character hash of an initial condition.

    Parameters
    ----------
    init : np.ndarray, dict or None
        A plain array (e.g. a spin state), a warm-start dict, or None
        (hashed as "none"). For warm-start dicts the full `ms` trajectory
        (all Tinit x M values) is hashed, not only ms[-1].

    Returns
    -------
    str
        Hash used in cache keys and filenames.
    """
    if init is None:
        return "none"
    if isinstance(init, dict):
        # Hash the full ms trajectory. R_mat is no longer stored in ws so
        # we can't use it; ms[0:Tinit] is sufficient to uniquely fingerprint
        # the warm-start (two runs with the same full m trajectory but different
        # noise history won't arise in a deterministic alpha sweep).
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
    """Return the cache key for a (alpha, initial condition) pair."""
    return f"alpha={np.round(float(alpha), 12):.12f}_init={_init_hash(init)}"


# =============================================================================
# Warm-start helpers, coherent mode (MeanFieldHopfieldMC)
# =============================================================================

def extract_warm_start(sim, Tinit: int, light: bool = False) -> dict:
    """Extract the last Tinit steps of a MeanFieldHopfieldMC run as a warm-start dict.

    Pure extraction -- nothing is recomputed; for each time-indexed array
    [..., T] the last Tinit slice is taken.

    Parameters
    ----------
    sim : MeanFieldHopfieldMC
        Finished simulation.
    Tinit : int
        Length of the inherited window (clipped to sim.T).
    light : bool
        If True, only {'Tinit', 'ms'} is saved. Use this whenever ws_last will
        only be consumed via apply_m_only_start (which reads nothing but
        ws['ms'][-1]), i.e. whenever WARM_START_MODE is not "full"; it cuts
        the file size from ~hundreds of MB to a few KB.
        If False, the overlaps plus the MC sample arrays (x, tau, tanh h) and
        the noise draws `eps` are saved, as needed by apply_warm_start.

    Returns
    -------
    dict
        Warm-start dict.
    """
    T     = sim.T
    Tinit = min(Tinit, T)
    i0    = T - Tinit          # old-sim index: i0..T-1  →  new-sim: 0..Tinit-1

    if light:
        return {
            'Tinit': Tinit,
            'ms':    sim.ms[i0:].cpu().numpy().copy(),   # [Tinit, M] — tiny
        }

    # Option C: inherit ONLY the microstate. Everything else (varrho/q/tt/tx/
    # R/K/S/G/L_chol/z_cache/C_accum/D_cache) is regenerated by sim's own code
    # path during the replay in apply_warm_start.
    #
    # DEAD (previously stored, no longer needed): varrhos, alpha1, varrho_mat,
    # q_mat, tt_mat, tx_mat, R_mat, K_mat, D_cache, C_accum, C_accum_prev,
    # S_mats, G_mats.
    ws = {
        'Tinit':          Tinit,
        'ms':             sim.ms[i0:].cpu().numpy().copy(),
        'x_samples':      sim.x_samples[:, :, i0:].cpu().numpy().copy(),
        'tau_samples':    sim.tau_samples[:, :, i0:].cpu().numpy().copy(),
        'tanh_h_samples': sim.tanh_h_samples[:, :, i0:].cpu().numpy().copy(),
        'eps':            sim.eps[:, :, i0:].cpu().numpy().copy(),
    }
    return ws


def apply_m_only_start(sim, ws: dict) -> int:
    """Warm-start a MeanFieldHopfieldMC run from the previous run's last overlap only.

    Sets sim.ms[0] (and sim.m) from the previous run's last m, leaving
    everything else exactly as reset() already set it (R_mat[0,0]=1, K_mat=0,
    etc. -- identical to a Tinit=0 cold start).

    Use this specifically for the alpha=0 → alpha>0 boundary: R_mat built
    during an alpha=0 run can grow without bound with zero effect on m
    (since the noise term sqrt(alpha)*z = 0 regardless of R's magnitude),
    so copying that R_mat into an alpha>0 run injects a huge, physically
    spurious noise variance.  Carrying over only m avoids this while still
    giving the new run a sensible starting point instead of [1,0,0,0].

    Returns 0 always (no warm-start steps to skip — the new run starts
    fresh at t=0 with this m as its initial condition).
    """
    sim.m       = torch.as_tensor(np.asarray(ws['ms'][-1]), dtype=sim.dtype, device=sim.device)
    sim.ms[0]   = sim.m
    return 0


def apply_warm_start(sim, ws: dict) -> int:
    """Warm-start a MeanFieldHopfieldMC run by replaying the inherited window.

    Forces the sampled (tanh_h, tau, x) for steps 0..Tinit-2 (via sim._force)
    so that ms/varrhos/varrho_mat/q_mat/tt_mat/tx_mat/C_accum/D_cache
    reproduce the old run exactly (the window is stored and replayed in the
    solver's float32), while R/S/K/G/L_chol/z_cache are rebuilt incrementally by
    step() itself -- always leading principal blocks, so the Cholesky factor
    is self-consistent and needs no reconstruction.

    Returns
    -------
    int
        Tinit; the caller then starts at t = Tinit-1, the first genuinely new step.
    """
    Tinit = int(ws['Tinit'])
    if Tinit == 0:
        return 0
    dev, dt = sim.device, sim.dtype

    def _t(a, d=None):
        """Convert to a tensor on the simulation's device (default dtype: sim.dtype)."""
        return torch.as_tensor(np.asarray(a), dtype=d or dt, device=dev)

    # Initial state of the replay: first inherited overlap and samples
    sim.ms[0]                = _t(ws['ms'][0])
    sim.m                    = sim.ms[0].clone()
    sim.x_samples[:, :, 0]   = _t(ws['x_samples'][:, :, 0],   d=torch.int8)
    sim.tau_samples[:, :, 0] = _t(ws['tau_samples'][:, :, 0], d=torch.int8)

    # eps must be in place before any _compute_z; reset() already ran
    # _compute_z(0) against the throwaway random eps, so redo it.
    sim.eps[:, :, 0:Tinit] = _t(ws['eps'])
    sim._compute_z(0)

    # Replay steps 0..Tinit-2 with the inherited samples forced
    sim._force = {
        'Tinit':          Tinit,
        'x_samples':      _t(ws['x_samples'],      d=torch.int8),
        'tau_samples':    _t(ws['tau_samples'],    d=torch.int8),
        'tanh_h_samples': _t(ws['tanh_h_samples']),
    }
    with torch.no_grad():
        for t in range(Tinit - 1):
            sim.step(t)
    sim._force = None

    return Tinit


# =============================================================================
# Warm-start helpers, isotropic mode (MeanFieldHopfield)
# =============================================================================
#
# MeanFieldHopfield is deterministic (exact 2^M enumeration): no L_chol,
# z_cache, eps, or MC sample arrays exist, so a full warm-start is a plain
# block-copy of the five 2D time-time matrices plus the time series
# (ms, varrhos, alpha1) — no reconstruction step needed (unlike the coherent
# MC case, which replays the inherited window).
#
# The alpha=0 -> alpha>0 boundary still needs "m_only", though: R_mat is
# updated every step regardless of alpha (see step()'s R-update block,
# which runs unconditionally), but it's only ever *read* when alpha != 0
# (var = alpha * R_mat[t, t]). So R_mat can grow arbitrarily during an
# alpha=0 run with zero effect on that run's own trajectory, then inject a
# spurious variance the instant it's carried into an alpha>0 run. Copying
# only (m) at that one boundary avoids this; every alpha>0 -> alpha>0
# step is a full copy, since R/q/tt/tx there were built with real feedback.

def extract_warm_start_isotropic(sim, Tinit: int) -> dict:
    """Extract the last Tinit steps of a MeanFieldHopfield run as a warm-start dict.

    Time series are sliced to the last Tinit entries and each [T, T] matrix
    to its bottom-right [Tinit, Tinit] block.
    """
    T     = sim.T
    Tinit = min(Tinit, T)
    i0    = T - Tinit
    return {
        'Tinit':      Tinit,
        'ms':         sim.ms[i0:].cpu().numpy().copy(),
        'varrhos':    sim.varrhos[i0:].cpu().numpy().copy(),
        'alpha1':     sim.alpha1[i0:].cpu().numpy().copy(),
        'varrho_mat': sim.varrho_mat[i0:, i0:].cpu().numpy().copy(),
        'q_mat':      sim.q_mat[i0:, i0:].cpu().numpy().copy(),
        'R_mat':      sim.R_mat[i0:, i0:].cpu().numpy().copy(),
        'tt_mat':     sim.tt_mat[i0:, i0:].cpu().numpy().copy(),
        'tx_mat':     sim.tx_mat[i0:, i0:].cpu().numpy().copy(),
    }


def apply_warm_start_isotropic(sim, ws: dict) -> int:
    """Fill slots 0..Tinit-1 of a MeanFieldHopfield run from a warm-start dict.

    Full copy: trajectory plus all five 2D time-time matrices.

    Returns
    -------
    int
        Tinit, so the caller can start the step loop at Tinit-1.
    """
    Tinit = int(ws['Tinit'])
    if Tinit == 0:
        return 0
    dev, dt = sim.device, sim.dtype
    _t = lambda a: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)

    sim.ms[0:Tinit]      = _t(ws['ms'])
    sim.varrhos[0:Tinit] = _t(ws['varrhos'])
    sim.alpha1[0:Tinit]  = _t(ws['alpha1'])

    sim.varrho_mat[0:Tinit, 0:Tinit] = _t(ws['varrho_mat'])
    sim.q_mat[0:Tinit,  0:Tinit]     = _t(ws['q_mat'])
    sim.R_mat[0:Tinit,  0:Tinit]     = _t(ws['R_mat'])
    sim.tt_mat[0:Tinit, 0:Tinit]     = _t(ws['tt_mat'])
    sim.tx_mat[0:Tinit, 0:Tinit]     = _t(ws['tx_mat'])

    sim.m  = sim.ms[Tinit - 1].clone()
    return Tinit


def apply_m_only_start_isotropic(sim, ws: dict) -> int:
    """Warm-start a MeanFieldHopfield run from the previous run's last overlap only.

    Isotropic-mode analogue of apply_m_only_start: q_mat/R_mat/tt_mat/tx_mat/
    varrho_mat stay at their cold reset() values. Use this specifically for
    the alpha=0 -> alpha>0 boundary (see the section note above).

    Returns
    -------
    int
        Always 0: the new run starts fresh at t=0 with this m as its initial condition.
    """
    sim.m      = torch.as_tensor(np.asarray(ws['ms'][-1]),  dtype=sim.dtype, device=sim.device)
    sim.ms[0]  = sim.m
    return 0


# =============================================================================
# Compute functions
# =============================================================================

def compute_m_norm_isotropic(alpha, ws_init=None, ws_mode="full"):
    """Run the isotropic MF (MeanFieldHopfield) at load alpha and return ||m||.

    Parameters
    ----------
    alpha : float
        Memory load.
    ws_init : dict or None
        Warm-start dict from the previous alpha; None for a cold start.
    ws_mode : {"full", "m_only"}
        "full"   -> apply_warm_start_isotropic (copy m and all five 2D
                    time-time matrices -- everything).
        "m_only" -> apply_m_only_start_isotropic (copy only m;
                    q/R/tt/tx/varrho reset to cold defaults).
        Use "m_only" when ws_init came from an alpha=0 run (see note above);
        "full" for every subsequent alpha>0 -> alpha>0 step.

    Returns
    -------
    m_norm : float
        RMS overlap over the last K steps.
    ws_last : dict
        Warm-start dict for the next alpha.
    """
    sim = MeanFieldHopfield(
        beta=float(beta),
        alpha=float(alpha),
        A0=A0,
        T=T,
        L=L_cond,
        Delta=Delta,
    )
    if ws_init is not None:
        if ws_mode == "m_only":
            Tinit_used = apply_m_only_start_isotropic(sim, ws_init)
        else:
            Tinit_used = apply_warm_start_isotropic(sim, ws_init)
        t_start = max(0, Tinit_used - 1)
    else:
        t_start = 0

    with torch.no_grad():
        for t in range(t_start, sim.T - 1):
            sim.step(t)

    # ||m|| = sqrt(<|m_t|^2>) over the last K steps
    m_hist = sim.ms
    m_tail = m_hist[-K:, :]
    norms_sq = torch.sum(m_tail ** 2, dim=1)
    ws_last = extract_warm_start_isotropic(sim, Tinit_isotropic)
    return float(torch.mean(norms_sq).sqrt()), ws_last


def compute_m_norm_coherent(alpha, seed_mf, ws_init=None, ws_mode="full", extract_light=True):
    """Run the coherent MF (MeanFieldHopfieldMC) at load alpha and return ||m||.

    Parameters
    ----------
    alpha : float
        Memory load.
    seed_mf : int
        Seed for torch and numpy (Monte Carlo sampling).
    ws_init : dict or None
        Warm-start dict from the previous alpha; None for a cold start.
    ws_mode : {"full", "m_only"}
        "full"   -> apply_warm_start (replay the inherited window: m, varrho,
                    R/K/S/G, samples -- everything).
        "m_only" -> apply_m_only_start (copy only m; R/K reset to cold defaults).
        Use "m_only" when ws_init came from an alpha=0 run: R_mat grown during
        alpha=0 has no effect on that run's own m (sqrt(0)*z=0) but would
        inject spurious noise if copied wholesale into an alpha>0 run.
    extract_light : bool
        Passed straight to extract_warm_start for the OUTGOING ws_last. Set
        False only when the consumer of this ws_last will use ws_mode="full"
        (apply_warm_start needs the heavy fields); True (default) is correct
        whenever the next step will use "m_only" or discard ws_last entirely
        (cold start), and avoids writing the heavy MC sample arrays to disk.

    Returns
    -------
    m_norm : float
        RMS overlap over the last K steps.
    ws_last : dict
        Warm-start dict for the next alpha.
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
        mode="coherent",
        phi=eigen_angles.tolist(),
        # m_only start: begin from the inherited overlap, so that the initial
        # spin samples are drawn consistently with it (<x_0>_sigma = sigma . m)
        # instead of with the default m_0 = (1, 0, ...).
        m_init=(np.asarray(ws_init["ms"][-1]) if (ws_init is not None and ws_mode == "m_only") else None),
    )
    if ws_init is not None:
        if ws_mode == "m_only":
            Tinit_used = apply_m_only_start(sim, ws_init)
        else:
            Tinit_used = apply_warm_start(sim, ws_init)
        t_start = max(0, Tinit_used - 1)

    else:
        t_start = 0

    with torch.no_grad():
        # The first 10 new steps run in a separate loop; the result is the
        # same as a single loop over all steps.
        n_diag = min(10, sim.T - 1 - t_start)
        for t in range(t_start, t_start + n_diag):
            sim.step(t)
        for t in range(t_start + n_diag, sim.T - 1):
            sim.step(t)

    # --- R_mat[t,t] growth curve over the WHOLE run (printed diagnostic) ---
    # Confirms whether R is growing "latently" (with no effect on m, since
    # alpha may be 0 or small) — the signature of the alpha-boundary issue:
    # R_mat built while sqrt(alpha)*z ≈ 0 can grow unboundedly with zero
    # consequence, then explode the noise once warm-started into a run
    # where alpha is no longer negligible.
    checkpoints = sorted(set([0, T // 10, T // 4, T // 2, 3 * T // 4, T - 1]))
    diag_str = "  ".join(f"R[{t},{t}]={sim.R_mat[t, t].item():.3g}" for t in checkpoints)
    print(f"  [R growth] alpha={alpha:.6f}  {diag_str}")

    # ||m|| = sqrt(<|m_t|^2>) over the last K steps
    m_hist = sim.ms
    m_tail = m_hist[-K:, :]
    norms_sq = torch.sum(m_tail ** 2, dim=1)
    ws_last = extract_warm_start(sim, Tinit_coherent, light=extract_light)
    return float(torch.mean(norms_sq).sqrt()), ws_last


def compute_m_norm_micro(alpha, seed_micro, eigenvalue_mode, s_init=None):
    """Run one microscopic spin simulation at load alpha and return ||m||.

    Parameters
    ----------
    alpha : float
        Memory load.
    seed_micro : int
        Seed of the spin simulation.
    eigenvalue_mode : {"isotropic", "coherent"}
        "coherent" sets every disorder block to A^0 (Au = A0); "isotropic"
        uses the default random disorder blocks of run_spin_simulation.
    s_init : np.ndarray or None
        Initial spin state (final state of the previous alpha), or None.

    Returns
    -------
    m_norm : float
        RMS overlap of the target patterns over the last K steps.
    s_last : np.ndarray
        Final spin state, used to initialise the next alpha.
    """
    extra_kwargs = {}
    if eigenvalue_mode == "coherent":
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
    # Keep only the L_cond target-pattern overlaps over the last K steps
    m_hist = out["m_hist"]
    m_tail = m_hist[:L_cond, -K:].T
    norms_sq = np.sum(m_tail ** 2, axis=1)
    s_last = out["s_last"].copy()
    return float(np.mean(norms_sq) ** 0.5), s_last


# =============================================================================
# Cached wrappers
# =============================================================================
#
# Each wrapper returns (||m||, warm-start state) from disk if both the scalar
# and the state file exist, and otherwise computes and caches them.

def cached_m_norm_isotropic(alpha, ws_init=None, ws_mode="full"):
    """Cached version of compute_m_norm_isotropic (same arguments and returns)."""
    path = _cache_path_isotropic()
    ws_path = _cache_path_isotropic_ws(alpha, ws_init, ws_mode=ws_mode)
    cache = _load_cache(path)
    key = _alpha_key(alpha, ws_init)
    if (not overwrite_mf) and (key in cache) and os.path.exists(ws_path):
        try:
            ws_last = _load_ws(ws_path)
            val = float(np.asarray(cache[key]).flat[0])
            return val, ws_last
        except (ValueError, KeyError, Exception) as e:
            print(f"[CACHE miss] Stale or corrupt ws file ({e}); recomputing.")
    val, ws_last = compute_m_norm_isotropic(alpha, ws_init=ws_init, ws_mode=ws_mode)
    cache[key] = val
    _save_cache(path, cache)
    _save_ws(ws_path, ws_last)
    print(f"[CACHE isotropic] alpha={alpha:.6f}, ||m||={val:.6f}  (n={len(cache)})")
    return val, ws_last


def cached_m_norm_coherent(alpha, seed_mf, ws_init=None, ws_mode="full", extract_light=True):
    """Cached version of compute_m_norm_coherent (same arguments and returns)."""
    path = _cache_path_coherent(seed_mf)
    ws_path = _cache_path_coherent_ws(seed_mf, alpha, ws_init, light=extract_light)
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
    val, ws_last = compute_m_norm_coherent(alpha, seed_mf, ws_init=ws_init, ws_mode=ws_mode,
                                              extract_light=extract_light)
    cache[key] = val
    _save_cache(path, cache)
    _save_ws(ws_path, ws_last)
    print(f"[CACHE coherent] alpha={alpha:.6f}, seed={seed_mf}, ||m||={val:.6f}  (n={len(cache)})")
    return val, ws_last


def cached_m_norm_micro(alpha, seed_micro, eigenvalue_mode, s_init=None):
    """Cached version of compute_m_norm_micro (same arguments and returns)."""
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
    """Compute an error bar from replicate values (non-finite values ignored).

    Parameters
    ----------
    vals : array_like
        Replicate values.
    mode : {"std", "sem"}
        Sample standard deviation (Bessel-corrected) or standard error of the
        mean. Any other value falls back to "std".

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
    return float(s)


# =============================================================================
# Main sweep
# =============================================================================

if __name__ == "__main__":
    # --- command-line arguments (defaults are the values set above) ---
    parser = argparse.ArgumentParser(
        description="Retrieval overlap ||m|| vs memory load alpha for the chaotic attractor (Fig. 2b)."
    )
    parser.add_argument("--alpha-min", type=float, default=alpha_min,
                        help="smallest load (default: %(default)s)")
    parser.add_argument("--alpha-max", type=float, default=alpha_max,
                        help="largest load (default: %(default)s)")
    parser.add_argument("--N-alpha", type=int, default=N_alpha,
                        help="number of load values (default: %(default)s)")
    parser.add_argument("--beta", type=float, default=beta,
                        help="inverse temperature (default: %(default)s)")
    parser.add_argument("--Delta", type=float, default=Delta,
                        help="update probability (default: %(default)s)")
    parser.add_argument("--T", type=int, default=T,
                        help="time steps per run (default: %(default)s)")
    parser.add_argument("--K", type=int, default=K,
                        help="tail window for ||m|| (default: %(default)s)")
    parser.add_argument("--Nsamples", type=int, default=Nsamples,
                        help="MC samples, coherent MF (default: %(default)s)")
    parser.add_argument("--n-reps-mf", type=int, default=n_reps_mf,
                        help="coherent MF replicates (default: %(default)s)")
    parser.add_argument("--N-spin", type=int, default=N_spin,
                        help="spins in the microscopic simulation (default: %(default)s)")
    parser.add_argument("--n-reps-micro", type=int, default=n_reps_micro,
                        help="microscopic replicates (default: %(default)s)")
    parser.add_argument("--mode", nargs="+", choices=["isotropic", "coherent"],
                        default=["isotropic", "coherent"],
                        help="eigenphases of the disorder blocks, one or both "
                             "(default: %(default)s)")
    parser.add_argument("--kind", choices=("both", "mf", "micro"), default="both",
                        help="mean-field ('mf'), microscopic ('micro') or both (default)")
    parser.add_argument("--mf-seeds", type=int, nargs="+", metavar="SEED", default=None,
                        help="seeds of the coherent MF replicates (default: n-reps-mf "
                             "replicates, seeds 0 2000 4000 ...); one seed = one alpha chain")
    parser.add_argument("--micro-seeds", type=int, nargs="+", metavar="SEED", default=None,
                        help="seeds of the microscopic replicates (default: n-reps-micro "
                             "replicates, seeds 0 1000 2000 ...); one seed = one alpha chain")
    # Older spellings, kept working but hidden: --no-isotropic / --no-coherent
    # (now --mode) and --no-micro (now --kind mf).
    parser.add_argument("--no-isotropic", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-coherent", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-micro", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cache-dir", default=CACHE_DIR,
                        help="cache directory (default: %(default)s)")
    parser.add_argument("--overwrite-mf", action="store_true",
                        help="recompute MF results even if cached")
    parser.add_argument("--overwrite-micro", action="store_true",
                        help="recompute microscopic results even if cached")
    parser.add_argument("--no-plot", action="store_true",
                        help="stop after filling the cache, without plotting "
                             "(e.g. on a cluster without LaTeX)")
    args = parser.parse_args()

    alpha_min = args.alpha_min
    alpha_max = args.alpha_max
    N_alpha = args.N_alpha
    alphas = np.linspace(alpha_min, alpha_max, N_alpha)
    beta = args.beta
    Delta = args.Delta
    T = args.T
    K = args.K
    Nsamples = args.Nsamples
    n_reps_mf = args.n_reps_mf
    MF_SEEDS = (list(args.mf_seeds) if args.mf_seeds is not None
                else [seed_base + 2000 * k for k in range(n_reps_mf)])   # offset from micro seeds (1000*k)
    n_reps_mf = len(MF_SEEDS)
    N_spin = args.N_spin
    n_reps_micro = args.n_reps_micro
    MICRO_SEEDS = (list(args.micro_seeds) if args.micro_seeds is not None
                   else [seed_base + 1000 * k for k in range(n_reps_micro)])
    n_reps_micro = len(MICRO_SEEDS)
    RUN_MF = args.kind in ("both", "mf")
    RUN_ISOTROPIC = RUN_ISOTROPIC and "isotropic" in args.mode and not args.no_isotropic
    RUN_COHERENT = RUN_COHERENT and "coherent" in args.mode and not args.no_coherent
    RUN_MICRO = RUN_MICRO and args.kind in ("both", "micro") and not args.no_micro
    CACHE_DIR = args.cache_dir
    overwrite_mf = overwrite_mf or args.overwrite_mf
    overwrite_micro = overwrite_micro or args.overwrite_micro

    print(f"Sweeping alpha in [{alpha_min}, {alpha_max}] with {N_alpha} points")
    print(f"beta = {beta}, Delta = {Delta}, M = {M}")
    print(f"eigen_angles / pi = {eigen_angles / np.pi}")
    if plane_angles is not None:
        print(f"plane_angles / pi = {plane_angles / np.pi}")
    print(f"Eigenvalues of A0: {np.linalg.eigvals(A0)}")
    print(f"Run isotropic MF: {RUN_ISOTROPIC and RUN_MF}   |   Run coherent MF: {RUN_COHERENT and RUN_MF}")
    if RUN_COHERENT and RUN_MF:
        phi_str = ", ".join(f"phi_{j+1}={eigen_angles[j]/np.pi:.4f}π"
                            for j in range(len(eigen_angles)))
        print(f"Coherent pairs:  {phi_str}")
        print(f"MF replicates: seeds {MF_SEEDS}, Nsamples: {Nsamples}, Tinit: {Tinit_coherent}",
              f"warm_start_mode: {'cold_every_alpha' if COLD_START_EVERY_ALPHA else WARM_START_MODE}")
    if RUN_MICRO:
        print(f"Micro: N={N_spin}, seeds={MICRO_SEEDS}")
    print()

    # =========================================================================
    # Isotropic MF sweep
    # =========================================================================

    m_isotropic_mean = None
    if RUN_ISOTROPIC and RUN_MF:
        m_isotropic = np.full(N_alpha, np.nan)
        if COLD_START_EVERY_ALPHA_ISOTROPIC:
            # Every alpha point fully independent: m=[1,0,0,0],
            # q/R/tt/tx/varrho rebuilt from scratch (reset()'s cold
            # defaults), no chain at all. Direct hysteresis check against
            # the chained sweep below over the SAME alpha range.
            print("[MF isotropic] Cold-start mode: every alpha independent ...")
            for ia, alpha in enumerate(alphas):
                print(f"[MF isotropic] alpha = {alpha:.6f} ({ia+1}/{N_alpha})")
                val, _ = cached_m_norm_isotropic(alpha, ws_init=None)
                m_isotropic[ia] = val
        else:
            # Seed from alpha=0, then chain forward: m_only at the alpha=0
            # boundary (see note above extract_warm_start_isotropic), full
            # thereafter.
            print("[MF isotropic] Seeding from alpha=0 ...")
            val0, ws_init_isotropic = cached_m_norm_isotropic(0.0, ws_init=None)
            prev_alpha_isotropic = 0.0
            if len(alphas) > 0 and alphas[0] == 0.0:
                m_isotropic[0] = val0
            for ia, alpha in enumerate(alphas):
                if alpha == 0.0:
                    continue
                print(f"[MF isotropic] alpha = {alpha:.6f} ({ia+1}/{N_alpha})")
                mode = "m_only" if prev_alpha_isotropic == 0.0 else "full"
                val, ws_init_isotropic = cached_m_norm_isotropic(
                    alpha, ws_init=ws_init_isotropic, ws_mode=mode,
                )
                m_isotropic[ia] = val
                prev_alpha_isotropic = alpha
        m_isotropic_mean = m_isotropic

    # =========================================================================
    # Coherent MF sweep (n_reps_mf Monte Carlo replicates)
    # =========================================================================

    m_coherent_mean = None
    m_coherent_err = None
    if RUN_COHERENT and RUN_MF:
        m_conj_all = np.full((N_alpha, n_reps_mf), np.nan)
        if COLD_START_EVERY_ALPHA:
            # Every alpha point fully independent: m=[1,0,0,0], R/K/S/G/varrho
            # rebuilt from scratch, no chain at all.  Apples-to-apples baseline
            # against m_only / full over the SAME alpha range and CURRENT
            # bug-fixed settings.
            print("[MF coherent] Cold-start mode: every alpha independent ...")
            for ia, alpha in enumerate(alphas):
                print(f"\n[MF coherent] alpha = {alpha:.6f} ({ia+1}/{N_alpha})")
                for k, seed_k in enumerate(MF_SEEDS):
                    val, _ = cached_m_norm_coherent(alpha, seed_mf=seed_k, ws_init=None)
                    m_conj_all[ia, k] = val
        else:
            # Seed each replicate from its own alpha=0 run
            ws_init_conj = {}     # seed_k -> warm-start dict (last Tinit steps)
            prev_alpha_conj = {}  # k -> alpha used to produce ws_init_conj[seed_k]
            print("[MF coherent] Seeding replicates from alpha=0 ...")
            for k, seed_k in enumerate(MF_SEEDS):
                val0, ws_init_conj[seed_k] = cached_m_norm_coherent(0.0, seed_mf=seed_k, ws_init=None)
                prev_alpha_conj[k] = 0.0
                # Store seeding result directly for the alpha=0 sweep point so we
                # don't run alpha=0 twice (which would compound R_mat inflation).
                if len(alphas) > 0 and alphas[0] == 0.0:
                    m_conj_all[0, k] = val0
            for ia, alpha in enumerate(alphas):
                # Skip alpha=0: already handled by seeding above.
                if alpha == 0.0:
                    continue
                print(f"\n[MF coherent] alpha = {alpha:.6f} ({ia+1}/{N_alpha})")
                for k, seed_k in enumerate(MF_SEEDS):
                    # The seeding ws (alpha=0) has R_mat/K_mat/S_mat/G_mat grown
                    # under a regime where sqrt(alpha)*z = 0 — they can be
                    # arbitrarily large with zero effect on that run's own m.
                    # Copying them wholesale into the first alpha>0 step injects
                    # huge spurious noise.  Use m_only for that one transition;
                    # every subsequent alpha step (alpha>0 → alpha>0) uses the
                    # full copy since R/K were built self-consistently with real
                    # noise feedback already active.
                    mode = "m_only" if prev_alpha_conj[k] == 0.0 else WARM_START_MODE
                    # The ws_last produced HERE is consumed by the NEXT
                    # iteration using WARM_START_MODE (prev_alpha_conj[k]
                    # will be nonzero by then).  Only "full" needs the heavy
                    # MC sample arrays; everything else only reads ws['ms'].
                    val, ws_init_conj[seed_k] = cached_m_norm_coherent(
                        alpha, seed_mf=seed_k, ws_init=ws_init_conj[seed_k], ws_mode=mode,
                        extract_light=(WARM_START_MODE != "full"),
                    )
                    m_conj_all[ia, k] = val
                    prev_alpha_conj[k] = alpha
        # Mean and error bar over replicates, per alpha
        m_coherent_mean = np.nanmean(m_conj_all, axis=1)
        m_coherent_err  =np.array([compute_errorbar(m_conj_all[ia, :], mode=err_mode)
                                     for ia in range(N_alpha)])

    # =========================================================================
    # Microscopic sweeps (one per active mode)
    # =========================================================================

    micro_results = {}   # eigenvalue_mode -> (mean, err)
    if RUN_MICRO:
        for ev_mode in ["isotropic", "coherent"]:
            run_this = (ev_mode == "isotropic" and RUN_ISOTROPIC) or \
                       (ev_mode == "coherent" and RUN_COHERENT)
            if not run_this:
                continue

            m_micro_all = np.full((N_alpha, n_reps_micro), np.nan)
            # Seed each replicate from its own alpha=0 run; each alpha is then
            # started from the final spin state of the previous alpha
            s_init_micro = {}  # seed_k -> s_last
            print(f"[MICRO {ev_mode}] Seeding replicates from alpha=0 ...")
            for seed_k in MICRO_SEEDS:
                _, s_init_micro[seed_k] = cached_m_norm_micro(0.0, seed_k, ev_mode, s_init=None)

            for ia, alpha in enumerate(alphas):
                print(f"\n[MICRO {ev_mode}] alpha = {alpha:.6f} ({ia+1}/{N_alpha})")
                for k, seed_k in enumerate(MICRO_SEEDS):
                    val, s_init_micro[seed_k] = cached_m_norm_micro(
                        alpha, seed_k, ev_mode, s_init=s_init_micro[seed_k]
                    )
                    m_micro_all[ia, k] = val

            micro_results[ev_mode] = (
                np.nanmean(m_micro_all, axis=1),
                np.array([compute_errorbar(m_micro_all[ia, :], mode=err_mode)
                          for ia in range(N_alpha)]),
            )

    # =========================================================================
    # Plot (Fig. 2b)
    # =========================================================================

    if args.no_plot:
        print("[overlap_vs_load] cache filled; plotting skipped (--no-plot)")
        raise SystemExit(0)

    fig, ax = plt.subplots(figsize=(6, 3))

    # Inferno: isotropic in purple range, coherent in orange range
    _cmap = plt.cm.inferno
    c_uni_mf,  c_uni_mi  = _cmap(0.20), _cmap(0.6)   # purple dark/light
    c_conj_mf, c_conj_mi = _cmap(0.40), _cmap(0.80)   # orange dark/light
    # MF = squares + solid line, micro = circles + error bars

    # --- Isotropic ---
    if m_isotropic_mean is not None:
        ax.plot(alphas, m_isotropic_mean, "s-", color=c_uni_mf, markersize=4,
                label="MF (isotropic)", zorder=1)
        if "isotropic" in micro_results:
            mm, me = micro_results["isotropic"]
            ax.errorbar(alphas, mm, yerr=me, fmt="o", color=c_uni_mi,
                        markersize=4, capsize=3, alpha=0.5,
                        label="micro (isotropic)", zorder=2)

    # --- Coherent ---
    if m_coherent_mean is not None:
        ax.plot(alphas, m_coherent_mean, "s-", color=c_conj_mf, markersize=4,
                label="MF (coherent)", zorder=1)
        if m_coherent_err is not None:
            ax.fill_between(alphas,
                            m_coherent_mean - m_coherent_err,
                            m_coherent_mean + m_coherent_err,
                            color=c_conj_mi, alpha=0.2)
        if "coherent" in micro_results:
            mm, me = micro_results["coherent"]
            ax.errorbar(alphas, mm, yerr=me, fmt="o", color=c_conj_mi,
                        markersize=4, capsize=3, alpha=0.5,
                        label="micro (coherent)", zorder=2)

    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$\|\bm{m}\|$", rotation=0, labelpad=25)
    ax.set_xlim(alpha_min, alpha_max)
    ax.set_ylim(0, None)
    # Reorder legend: MF isotropic, micro isotropic, MF coherent, micro coherent
    handles, labels = ax.get_legend_handles_labels()
    order = ["MF (isotropic)", "micro (isotropic)", "MF (coherent)", "micro (coherent)"]
    ordered = [(h, l) for o in order for h, l in zip(handles, labels) if l == o]
    if ordered:
        # Compact legend: less spacing and shorter handles
        ax.legend(*zip(*ordered), loc="lower left", borderpad=0.3, handletextpad=0.3, labelspacing=0.2, handlelength=1.5)

    fig.tight_layout()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    outpath = os.path.join(script_dir, "img", "Fig2b.pdf")
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath, bbox_inches="tight")
    print(f"\nSaved plot to {outpath}")
    plt.show()