"""
partial_coherence.py -- Critical capacity vs. eigenphase spread (Fig. 3).

Plots the critical load α_c(β, σ_φ, φ) of 2D limit cycles whose disorder
eigenphases are drawn from a normal distribution centred at φ with standard
deviation σ_φ, as estimated from microscopic simulations with N = 50,000
spins (Fig. 3 of the paper, "Partial coherence"). This script only loads,
normalises and plots precomputed results: by default the paper data in
``cache/ALPHAC_avg10.dat``, or, with ``--data <folder>``, the per-run .npz
files written by ``partial_coherence_sweep.py`` (which runs the simulations).

Capacities are normalised by the classical value α^AGS(β) = α_c(β, 0, 0)
(φ = 0, σ_φ = 0), and one curve is drawn per (β, φ).

Data format (``ALPHAC_avg10.dat``), one line per (β, φ, σ_φ):

    BETA THETA SIGMA ALPHAC1 ... ALPHACN ALPHAC_AVG ALPHAC_STD

  - THETA (= φ) is written like "0PI", "0.05PI" (meaning φ = value * π).
  - ALPHAC1..ALPHACN are N independent trial values of α_c. They are
    expanded into N separate rows, and their mean and sample standard
    deviation give the curves and error bands. ALPHAC_AVG/ALPHAC_STD are
    not used. N is auto-detected from the column count.

Usage
-----
    python partial_coherence.py          # run from the repository root (paper data)
    python partial_coherence.py --data cache/partial_coherence_micro/N50000_gamma0.1_Jii0
    python partial_coherence.py --help   # all options

Outputs
-------
    img/Fig3.pdf                              # α_c/α^AGS vs σ_φ per (β, φ)
"""

import argparse
import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# =============================================================================
# Plot style and configuration
# =============================================================================

sns.set_style("white")
plt.rc("text", usetex=True)
plt.rc("font", size=18, family="serif", serif=["latin modern roman"])
plt.rc("legend", fontsize=14)
plt.rc("text.latex", preamble=r"\usepackage{amsmath,bm,newtxmath}")

DATA_PATH = "cache/ALPHAC_avg10.dat"  # precomputed α_c trials (N = 50,000)


# =============================================================================
# Data loading
# =============================================================================

def parse_phi(phi_str):
    """Convert a string like '0PI', '0.05PI', '1.5PI' into a float (radians)."""
    m = re.match(r"^\s*([+-]?[0-9]*\.?[0-9]+)\s*PI\s*$", str(phi_str), re.IGNORECASE)
    if not m:
        raise ValueError(f"Could not parse PHI value: {phi_str!r}")
    return float(m.group(1)) * np.pi


def load_data_avgN(path):
    """Load an AVG-N-format data file (N independent trials per line).

    Columns on disk: ``beta theta sigma alphac1 ... alphacN alphac_avg
    alphac_std``. Only the N trial columns are used; N is auto-detected from
    the column count (total columns minus the 5 fixed columns beta, theta,
    sigma, alphac_avg, alphac_std). Blank lines and lines starting with '#'
    are skipped.

    Parameters
    ----------
    path : str
        Data file path.

    Returns
    -------
    dict of np.ndarray
        Long-format table with keys ``beta``, ``phi`` (radians), ``sigma``
        (= σ_φ) and ``alpha_c``, one entry per trial: all lines for trial 1
        first, then all lines for trial 2, and so on.
    """
    with open(path) as f:
        rows = [line.split() for line in f if line.strip() and not line.lstrip().startswith("#")]
    total_cols = len(rows[0]) if rows else 0
    n_trials = total_cols - 5
    if n_trials < 1:
        raise ValueError(
            f"load_data_avgN: file {path!r} has {total_cols} columns, "
            f"too few for the beta/theta/sigma/...trials.../avg/std "
            f"layout (expected at least 6)"
        )

    beta = np.array([float(r[0]) for r in rows])
    phi = np.array([parse_phi(r[1]) for r in rows])
    sigma = np.array([float(r[2]) for r in rows])
    trials = np.array([[float(x) for x in r[3:3 + n_trials]] for r in rows])  # (lines, N)

    # Expand the N trial columns into N entries per line, so that downstream
    # averaging treats them as N repeated runs.
    return {
        "beta": np.tile(beta, n_trials),
        "phi": np.tile(phi, n_trials),
        "sigma": np.tile(sigma, n_trials),
        "alpha_c": trials.T.ravel(),
    }


# Retrieval threshold on the target overlap (see `alpha_c_from_run`).
M0_THRESHOLD = 0.1


def alpha_c_from_run(r, m0_threshold=M0_THRESHOLD):
    """Critical load of one run of partial_coherence_sweep.py.

    A load counts as retrieved if the target block has the largest overlap at
    its last step (FIN = 0, the rule the simulation stops on) AND its overlap
    is still substantial, sqrt(<|m_0|^2>) >= m0_threshold (time average over
    the measured steps of that load). alpha_c = 2 (p - 1) / N at the last load
    before the first one that fails.

    The overlap condition matters only in the symmetric case (phi = 0,
    sigma_phi ~ 0): there, after the memory is lost, a leftover overlap of
    ~0.06-0.15 with the target can still beat the chance overlaps of the other
    blocks for many loads, so FIN = 0 alone overestimates alpha_c and makes it
    noisy. Elsewhere the memory collapses abruptly and both rules agree.
    m0_threshold = 0 reproduces the FIN = 0 rule (the stored ``alpha_c``).
    """
    p, fin, m0 = r["p"], r["FIN"], np.sqrt(r["m0_sq"])
    ok = (fin == 0) & (m0 >= m0_threshold)
    bad = np.flatnonzero(~ok)
    last = (bad[0] - 1) if len(bad) else len(ok) - 1
    return 2 * (int(p[last]) - 1) / int(r["N"]) if last >= 0 else 0.0


def load_sweep_cache(folder, m0_threshold=M0_THRESHOLD):
    """Load the per-run .npz files written by partial_coherence_sweep.py.

    α_c is recomputed from the stored per-load overlaps with
    `alpha_c_from_run` (retrieval threshold `m0_threshold`).

    Parameters
    ----------
    folder : str
        Folder holding ``seed<k>/beta<..>_phi<..>pi_sigma<..>.npz`` files, e.g.
        ``cache/partial_coherence_micro/N50000_gamma0.1_Jii0``.
    m0_threshold : float
        Minimum target overlap for a load to count as retrieved.

    Returns
    -------
    dict of np.ndarray
        Same table as `load_data_avgN`: keys ``beta``, ``phi`` (radians),
        ``sigma`` and ``alpha_c``, one entry per run.
    """
    files = sorted(glob.glob(os.path.join(folder, "seed*", "*.npz")))
    if not files:
        raise ValueError(f"load_sweep_cache: no seed*/*.npz files in {folder!r}")
    cols = {"beta": [], "phi": [], "sigma": [], "alpha_c": []}
    for path in files:
        with np.load(path) as r:
            for key, name in (("beta", "beta"), ("phi", "theta0"), ("sigma", "sigma")):
                cols[key].append(float(r[name]))
            cols["alpha_c"].append(alpha_c_from_run(r, m0_threshold))
    return {k: np.array(v) for k, v in cols.items()}


def load_data(path, m0_threshold=M0_THRESHOLD):
    """Load α_c data from an AVG-N text file or from a partial_coherence_sweep.py cache folder.

    `m0_threshold` applies to cache folders only (a text file holds α_c alone).
    """
    return load_sweep_cache(path, m0_threshold) if os.path.isdir(path) else load_data_avgN(path)


def select(d, mask):
    """Return the entries of a table (dict of equal-length arrays) where `mask` is True."""
    return {k: v[mask] for k, v in d.items()}


# =============================================================================
# Normalisation and error bars
# =============================================================================

def compute_alpha_ags(d):
    """Compute the classical reference α^AGS(β) = α_c(β, φ=0, σ_φ=0).

    For each β, the reference is the mean α_c at φ = 0 and the smallest
    sampled σ_φ (exactly 0 if present).

    Returns
    -------
    dict
        α^AGS for every β (float -> float).

    Raises
    ------
    ValueError
        If some β has no φ = 0 entries.
    """
    ref = {}
    for b in np.unique(d["beta"]):
        phi0 = (d["beta"] == b) & (d["phi"] == 0)
        if not phi0.any():
            raise ValueError(f"compute_alpha_ags: no phi=0 rows found for beta={b}")
        s0 = d["sigma"][phi0].min()
        ref[b] = d["alpha_c"][phi0 & (d["sigma"] == s0)].mean()
    return ref


def normalize_by_ags(d):
    """Normalise every entry by α^AGS(β).

    The reference does not change with φ: every φ curve for a given β is
    divided by the same φ = 0, σ_φ = 0 value, so φ = 0 is exactly 1 at
    σ_φ = 0 while other φ curves show their ratio relative to φ = 0.

    Returns
    -------
    dict of np.ndarray
        Copy of ``d`` with an added ``alpha_c_norm`` = α_c / α^AGS(β).
    """
    ref = compute_alpha_ags(d)
    out = dict(d)
    out["alpha_c_norm"] = d["alpha_c"] / np.array([ref[b] for b in d["beta"]])
    return out


def aggregate(d, y_col, err_mode="std"):
    """Mean and error of ``y_col`` over repeated trials at each (β, φ, σ_φ).

    Returns
    -------
    dict of np.ndarray
        Keys ``beta``, ``phi``, ``sigma``, ``mean``, ``err``, one entry per
        distinct (β, φ, σ_φ), sorted by β, then φ, then σ_φ.
    """
    order = np.lexsort((d["sigma"], d["phi"], d["beta"]))   # stable: trials keep their order
    keys = np.stack([d["beta"], d["phi"], d["sigma"]], axis=1)[order]
    vals = d[y_col][order]
    starts = np.flatnonzero(np.r_[True, np.any(keys[1:] != keys[:-1], axis=1)])
    groups = np.split(vals, starts[1:])
    return {
        "beta": keys[starts, 0], "phi": keys[starts, 1], "sigma": keys[starts, 2],
        "mean": np.array([np.nanmean(g) for g in groups]),
        "err": np.array([compute_errorbar(g, mode=err_mode) for g in groups]),
    }


def compute_errorbar(vals, mode="std"):
    """Compute an error bar from replicate values (non-finite values ignored).

    Same convention as ``compute_errorbar`` in ``overlap_vs_load.py``: "std" ->
    sample standard deviation (ddof=1), "sem" -> std / sqrt(n). No extra
    multiplier (a 1-std or 1-SEM band). Returns 0 for n <= 1.
    """
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n <= 1:
        return 0.0
    s = np.std(vals, ddof=1)
    if mode == "sem":
        return float(s / np.sqrt(n))
    return float(s)


# =============================================================================
# Plotting
# =============================================================================

# Distinct marker shapes to cycle through for β (colour alone gets hard
# to tell apart once there are several β values).
_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p"]


def plot_by_beta(d, out_path, y_col="alpha_c_norm",
                  y_label=r"$\alpha_c/\alpha_c^{\mathrm{AGS}}$",
                  err_mode="std"):
    """Plot one curve per (β, φ): colour encodes φ, marker shape encodes β.

    Each curve shows the mean of ``y_col`` across repeated trials at each
    (β, φ, σ_φ), with a shaded ± error band (see ``compute_errorbar``).
    With the default ``y_col`` this produces Fig. 3 (``img/Fig3.pdf``).

    Instead of one legend entry per curve, two compact legends map colours
    to φ and marker shapes to β.

    Parameters
    ----------
    d : dict of np.ndarray
        Table with keys ``beta``, ``phi``, ``sigma`` and ``y_col``.
    out_path : str
        Output file path.
    y_col : str
        Column to plot.
    y_label : str
        LaTeX y-axis label.
    err_mode : {"std", "sem"}
        Error type of the bands.
    """
    fig, ax = plt.subplots(figsize=(6, 3))

    phis = list(np.unique(d["phi"]))
    betas = list(np.unique(d["beta"]))
    cmap = plt.get_cmap("inferno")
    phi_colors = dict(zip(phis, cmap(np.linspace(0.0, 0.8, len(phis)))[::-1]))
    beta_markers = dict(zip(betas, [_MARKERS[i % len(_MARKERS)] for i in range(len(betas))]))

    # Aggregate repeated trials at each (β, φ, σ_φ) into mean + error.
    agg = aggregate(d, y_col, err_mode=err_mode)

    # One curve per (β, φ); agg is sorted by β, φ, σ_φ.
    curve_keys = np.stack([agg["beta"], agg["phi"]], axis=1)
    for beta, phi in np.unique(curve_keys, axis=0):
        sub = select(agg, (agg["beta"] == beta) & (agg["phi"] == phi))
        color = phi_colors[phi]
        ax.plot(
            sub["sigma"], sub["mean"],
            marker=beta_markers[beta], linestyle="-",
            color=color, markersize=4, linewidth=1,
            zorder=1,
        )
        ax.fill_between(
            sub["sigma"], sub["mean"] - sub["err"], sub["mean"] + sub["err"],
            color=color, alpha=0.2, linewidth=0, zorder=0,
        )

    ax.set_xlabel(r"$\sigma_\phi$")
    ax.set_ylabel(y_label, labelpad=5)
    ax.set_xlim(0, agg["sigma"].max())
    y_lo = (agg["mean"] - agg["err"]).min()
    y_hi = (agg["mean"] + agg["err"]).max()
    margin = 0.08 * (y_hi - y_lo)
    ax.set_ylim(y_lo - margin, y_hi + margin)

    # --- two-part legend: colours -> φ, markers -> β ---
    # Stacked vertically (φ on top, β below), same x-anchor. The gap between
    # them is computed from the rendered height of the φ legend, so they
    # never overlap regardless of the number of entries.
    phi_handles = [
        plt.Line2D([0], [0], color=phi_colors[phi], lw=2,
                   label=rf"${phi / np.pi:.2f}\pi$")
        for phi in phis
    ]
    beta_handles = [
        plt.Line2D([0], [0], color="black", marker=beta_markers[beta],
                   linestyle="", markersize=5, label=rf"${beta:g}$")
        for beta in betas
    ]
    phi_legend = ax.legend(
        handles=phi_handles, title=r"$\phi$", loc="upper left",
        bbox_to_anchor=(1.02, 1.02), borderaxespad=0.,
        borderpad=0.3, handletextpad=0.4, labelspacing=0.3,
        handlelength=1.3, fontsize=12, title_fontsize=12, frameon=False,
    )
    ax.add_artist(phi_legend)

    # Measure the φ legend's rendered height, convert it to axes-fraction
    # units, then anchor the β legend just below it.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    phi_bbox = phi_legend.get_window_extent(renderer)
    ax_bbox = ax.get_window_extent(renderer)
    phi_height_frac = phi_bbox.height / ax_bbox.height
    gap_frac = 0.15
    beta_top_y = 1.02 - phi_height_frac - gap_frac

    ax.legend(
        handles=beta_handles, title=r"$\beta$", loc="upper left",
        bbox_to_anchor=(1.04, beta_top_y), borderaxespad=0.,
        borderpad=0.0, handletextpad=0.0, labelspacing=0.2,
        columnspacing=0.0, ncol=2,
        fontsize=12, title_fontsize=12, frameon=False,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved figure to {out_path}")


# =============================================================================
# Main
# =============================================================================

def main():
    """Load the α_c data, normalise it and produce Fig. 3."""
    # --- command-line arguments ---
    parser = argparse.ArgumentParser(
        description="Critical capacity vs. eigenphase spread (Fig. 3)."
    )
    parser.add_argument("--data", default=DATA_PATH,
                        help="α_c data: an AVG-N text file, or a cache folder written by "
                             "partial_coherence_sweep.py (default: %(default)s)")
    parser.add_argument("--m0-threshold", type=float, default=M0_THRESHOLD,
                        help="cache folders only: a load counts as retrieved if the target block "
                             "wins and its overlap is >= this value; 0 = win only "
                             "(default: %(default)s)")
    parser.add_argument("--out", default=None,
                        help="output figure (default: img/Fig3.pdf next to this script)")
    args = parser.parse_args()

    # --- output paths (img/ next to this script) ---
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(script_dir, "img")
    os.makedirs(out_dir, exist_ok=True)

    # --- load data and restrict to 3 <= β <= 50, σ_φ <= 5 ---
    d = load_data(args.data, args.m0_threshold)
    d = select(d, (d["beta"] >= 3.0) & (d["beta"] <= 50.0) & (d["sigma"] <= 5.0))

    # Fig. 3: keep φ <= 0.20π (φ = 0.25π, 0.30π sit in a qualitatively
    # different, much noisier regime close to the instability boundary) and
    # plot α_c / α^AGS(β) for every (β, φ).
    d_fig3 = normalize_by_ags(select(d, d["phi"] <= 0.20 * np.pi))
    plot_by_beta(d_fig3, args.out or os.path.join(out_dir, "Fig3.pdf"))

    plt.show()


if __name__ == "__main__":
    main()
