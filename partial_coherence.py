"""
partial_coherence.py -- Critical capacity vs. eigenphase spread (Fig. 3).

Plots the critical load α_c(β, σ_φ, φ) of 2D limit cycles whose disorder
eigenphases are drawn from a normal distribution centred at φ with standard
deviation σ_φ, as estimated from microscopic simulations with N = 50,000
spins (Fig. 3 of the paper, "Partial coherence"). The simulation results are
precomputed and read from ``cache/ALPHAC_avg10.dat``; this script only
loads, normalises and plots them.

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
    python partial_coherence.py          # run from the repository root
    python partial_coherence.py --help   # all options

Outputs
-------
    img/Fig3.pdf                              # α_c/α^AGS vs σ_φ per (β, φ)
"""

import argparse
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
    sigma, alphac_avg, alphac_std).

    Parameters
    ----------
    path : str
        Data file path.

    Returns
    -------
    pandas.DataFrame
        Long-format table with columns ``beta``, ``phi`` (radians),
        ``sigma`` (= σ_φ) and ``alpha_c``, one row per trial.
    """
    with open(path) as f:
        first_line = f.readline()
    total_cols = len(first_line.split())
    n_trials = total_cols - 5
    if n_trials < 1:
        raise ValueError(
            f"load_data_avgN: file {path!r} has {total_cols} columns, "
            f"too few for the beta/theta/sigma/...trials.../avg/std "
            f"layout (expected at least 6)"
        )

    trial_cols = [f"alphac{i + 1}" for i in range(n_trials)]
    names = ["beta", "theta_raw", "sigma"] + trial_cols + ["alphac_avg", "alphac_std"]
    df = pd.read_csv(path, sep=r"\s+", header=None, names=names, comment="#")
    df["phi"] = df["theta_raw"].apply(parse_phi)

    # Expand the N trial columns into N long-format rows per original line,
    # so that downstream averaging treats them as N repeated runs.
    long_df = df.melt(
        id_vars=["beta", "phi", "sigma"],
        value_vars=trial_cols,
        var_name="trial",
        value_name="alpha_c",
    )
    return long_df[["beta", "phi", "sigma", "alpha_c"]].reset_index(drop=True)


# =============================================================================
# Normalisation and error bars
# =============================================================================

def compute_alpha_ags(df):
    """Compute the classical reference α^AGS(β) = α_c(β, φ=0, σ_φ=0).

    For each β, the reference is the mean α_c at φ = 0 and the smallest
    sampled σ_φ (exactly 0 if present).

    Returns
    -------
    pandas.Series
        α^AGS indexed by β.

    Raises
    ------
    ValueError
        If some β has no φ = 0 rows.
    """

    def _ref(g):
        phi0 = g[g["phi"] == 0]
        if phi0.empty:
            raise ValueError(
                f"compute_alpha_ags: no phi=0 rows found for beta={g['beta'].iloc[0]}"
            )
        s0 = phi0["sigma"].min()
        return phi0.loc[phi0["sigma"] == s0, "alpha_c"].mean()

    return df.groupby("beta").apply(_ref, include_groups=False)


def normalize_by_ags(df):
    """Normalise every row by α^AGS(β).

    The reference does not change with φ: every φ curve for a given β is
    divided by the same φ = 0, σ_φ = 0 value, so φ = 0 is exactly 1 at
    σ_φ = 0 while other φ curves show their ratio relative to φ = 0.

    Returns
    -------
    pandas.DataFrame
        Copy of ``df`` with an added ``alpha_c_norm`` = α_c / α^AGS(β).
    """
    df = df.copy()
    ref = compute_alpha_ags(df)
    df["alpha_c_norm"] = df.apply(lambda r: r["alpha_c"] / ref.loc[r["beta"]], axis=1)
    return df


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


def plot_by_beta(df, out_path, y_col="alpha_c_norm",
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
    df : pandas.DataFrame
        Columns ``beta``, ``phi``, ``sigma`` and ``y_col``.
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

    phis = sorted(df["phi"].unique())
    betas = sorted(df["beta"].unique())
    cmap = plt.get_cmap("inferno")
    phi_colors = dict(zip(phis, cmap(np.linspace(0.0, 0.8, len(phis)))[::-1]))
    beta_markers = dict(zip(betas, [_MARKERS[i % len(_MARKERS)] for i in range(len(betas))]))

    # Aggregate repeated trials at each (β, φ, σ_φ) into mean + error.
    agg = (
        df.groupby(["beta", "phi", "sigma"])[y_col]
        .apply(lambda vals: pd.Series({
            "mean": np.nanmean(vals),
            "err": compute_errorbar(vals, mode=err_mode),
        }))
        .unstack()
        .reset_index()
    )

    for (beta, phi), sub in agg.groupby(["beta", "phi"]):
        sub = sub.sort_values("sigma")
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
                        help="α_c data file in AVG-N format (default: %(default)s)")
    args = parser.parse_args()

    # --- output paths (img/ next to this script) ---
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(script_dir, "img")
    os.makedirs(out_dir, exist_ok=True)

    # --- load data and restrict to 3 <= β <= 50, σ_φ <= 5 ---
    df = load_data_avgN(args.data)
    df = df[df["beta"] >= 3.0]
    df = df[df["beta"] <= 50.0]
    df = df[df["sigma"] <= 5.0]

    # Fig. 3: keep φ <= 0.20π (φ = 0.25π, 0.30π sit in a qualitatively
    # different, much noisier regime close to the instability boundary) and
    # plot α_c / α^AGS(β) for every (β, φ).
    df_fig3 = normalize_by_ags(df[df["phi"] <= 0.20 * np.pi])
    plot_by_beta(df_fig3, os.path.join(out_dir, "Fig3.pdf"))

    plt.show()


if __name__ == "__main__":
    main()
