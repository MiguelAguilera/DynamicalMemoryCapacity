"""
phase_diagram.py -- Phase diagram of two-pattern cycles at zero load (Fig. 4).

For a single stored 2x2 rotation A = Ω_φ (α = 0) and Δ = 0.1, computes three
critical lines in the (φ, β) plane:

- β_c(φ): Neimark--Sacker bifurcation of m = 0 (analytic, from
  ``MeanFieldHopfield.beta_critical``), the onset of retrieval;
- β*(φ): heteroclinic bifurcation where the limit cycle collapses onto
  fixed points, located by bisection on β using an attractor classifier;
- β_χ(φ): line where the spectral radius γ_χ of the response matrix χ
  crosses one, located by bisection on β. For γ_χ > 1 the noise variance
  R_{t,t} diverges and the attractor cannot be stored at any α > 0.

The lines partition the plane into regions I (paramagnetic), II (unstable
limit cycles), III (stable limit cycles) and IV (fixed points), plotted in
the End Matter of the paper (Fig. 4).

Usage
-----
    python phase_diagram.py         # run from the repository root
    python phase_diagram.py --help        # all options

Outputs
-------
    img/Fig4.pdf                    # phase diagram
    cache/mf_alpha0/*.npz           # cached critical lines
"""

import argparse
import os

import numpy as np
from matplotlib import pyplot as plt
from matplotlib import colormaps as cm
from core.meanfield_zero_load import MeanFieldHopfield
from core.rotation_matrices import rotation_matrix_2D
from core.spectral_radius import estimate_spectral_radius

import seaborn as sns

# =============================================================================
# Plot style
# =============================================================================

sns.set_style("white")
plt.rc("text", usetex=True)
plt.rc("font", size=18, family="serif", serif=["latin modern roman"])
plt.rc("legend", fontsize=14)
plt.rc("text.latex", preamble=r"\usepackage{amsmath,bm,newtxmath,newtxtext}")

# =============================================================================
# Cache (stores the critical lines)
# =============================================================================

CACHE_ROOT = "cache"
CACHE_KIND = "mf_alpha0"
KEY_DECIMALS = 10


def _tag_float(x: float, nd: int = 10) -> str:
    """Format a float for use in a file name (``0.1`` -> ``0p100000``)."""
    return f"{x:.{nd}f}".replace(".", "p")


def _cache_path(Delta: float, T: int, n_phi: int) -> str:
    """Return the cache file path; one file per (Δ, T, φ-grid size)."""
    fname = (
        f"Delta={_tag_float(Delta, 6)}"
        f"_T={T}"
        f"_Nphi={n_phi}"
        f".npz"
    )
    return os.path.join(CACHE_ROOT, CACHE_KIND, fname)


def _load_results(Delta, T, n_phi):
    """Load cached critical-line arrays; return a dict, or None if absent."""
    path = _cache_path(Delta, T, n_phi)
    if not os.path.exists(path):
        return None
    data = np.load(path)
    return {k: data[k] for k in data.files}


def _save_results(Delta, T, n_phi, **arrays):
    """Save critical-line arrays to cache."""
    path = _cache_path(Delta, T, n_phi)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **arrays)
    print(f"[CACHE SAVE {CACHE_KIND}] {path}")


# =============================================================================
# Attractor classifier
# =============================================================================

#                        peak_ratio=8.0):


def classify_attractor(ms, burn=0, window=None,
                       v_eps=1e-10, amp_eps=1e-6,
                       peak_ratio=8.0, n_chunks=5, decay_ratio=0.5):
    """Classify the tail of an overlap trajectory as a fixed point or a cycle.

    Parameters
    ----------
    ms : np.ndarray, shape (T, M)
        Overlap trajectory m_t.
    burn : int
        Minimum index of the analysed tail.
    window : int or None
        Length of the analysed tail (whole trajectory if None).
    v_eps, amp_eps : float
        Thresholds on mean speed and amplitude below which the tail is
        considered stationary.
    peak_ratio : float
        Spectral peak-to-median ratio of the FFT test (see note below).
    n_chunks : int
        Number of chunks for the envelope-decay test.
    decay_ratio : float
        If the amplitude of the last chunk is below ``decay_ratio`` times
        that of the first, the oscillation is decaying and the tail is
        classified as a fixed point.

    Returns
    -------
    str
        ``"fixed"`` or ``"cycle"``.

    Notes
    -----
    Both outcomes of the final spectral-peak test return ``"cycle"``, so
    any tail that survives the stationarity and decay tests is a cycle.
    """
    T = ms.shape[0]
    if window is None:
        window = T
    start = max(burn, T - window - 1)
    tail = ms[start:T]

    # --- stationarity test: negligible speed and amplitude ---
    diffs = np.diff(tail, axis=0)
    v_mean = np.mean(np.linalg.norm(diffs, axis=1))
    amp = np.max(np.std(tail, axis=0))
    if (v_mean < v_eps) and (amp < amp_eps):
        return "fixed"

    # Analyse the component with the largest fluctuations.
    j = int(np.argmax(np.std(tail, axis=0)))
    y = tail[:, j] - np.mean(tail[:, j])

    # Envelope-decay test: is the oscillation amplitude shrinking over
    # the window (relaxing to a fixed point, however slowly — e.g. a
    # weakly damped spiral near a bifurcation) or sustained (genuine cycle)?
    n = len(y)
    chunk = n // n_chunks
    if chunk >= 10:
        chunk_amp = np.array([np.std(y[k*chunk:(k+1)*chunk]) for k in range(n_chunks)])
        if chunk_amp[0] > 0 and (chunk_amp[-1] / chunk_amp[0]) < decay_ratio:
            return "fixed"

    if np.std(y) < amp_eps:
        return "fixed"

    # --- spectral-peak test ---
    Y = np.fft.rfft(y)
    P = (Y * np.conjugate(Y)).real
    if len(P) <= 2:
        return "fixed"
    Pnz = P[1:]
    k_peak = int(np.argmax(Pnz)) + 1
    peak = P[k_peak]
    floor = np.median(Pnz)
    if floor > 0 and (peak / floor) > peak_ratio:
        return "cycle"
    return "cycle"


# =============================================================================
# Simulation helpers
# =============================================================================

def _run_sim(phi, beta, Delta, T, m0=None):
    """Run the α = 0 dynamics with A = Ω_φ; return overlaps and local
    susceptibilities ``(ms, kappas)``."""
    if m0 is None:
        m0 = np.array([1.0, 0.0])
    A0 = rotation_matrix_2D(phi)
    sim = MeanFieldHopfield(M=2, beta=beta, Delta=Delta, T=T, A0=A0)
    sim.reset(m0=m0)
    sim.run()
    return sim.ms, sim.kappas


def _beta_critical(phi, Delta):
    """Return the analytic Neimark--Sacker point β_c(φ) for A = Ω_φ."""
    A0 = rotation_matrix_2D(phi)
    tmp = MeanFieldHopfield(M=2, beta=1.0, Delta=Delta, T=10, A0=A0)
    return tmp.beta_critical(phi=phi)


def is_fixed_for_params(phi, beta, Delta=0.1,
                        T=100_000, burn=30_000, window=30_000,
                        m0=None, **clf_kwargs):
    """Return True if the α = 0 dynamics at (φ, β) settles on a fixed point."""
    ms, _ = _run_sim(phi, beta, Delta, T, m0=m0)
    return classify_attractor(ms, burn=burn, window=window, **clf_kwargs) == "fixed"


# =============================================================================
# Bisection: cycle -> fixed-point transition β*
# =============================================================================

def find_transition_beta(phi, Delta=0.1,
                         T=100_000, burn=30_000, window=30_000,
                         rel_tol=1e-3, max_iter=30,
                         beta_hi_init=50.0, beta_margin=1e-3,
                         m0=None, **clf_kwargs):
    """Locate the heteroclinic bifurcation β*(φ) by bisection on β.

    The bracket starts at [β_c + ``beta_margin``, ``beta_hi_init``]; the
    upper end is doubled (up to 10 times) until it yields a fixed point.

    Parameters
    ----------
    phi : float
        Rotation angle φ of A = Ω_φ.
    Delta : float
        Update probability Δ.
    T, burn, window : int
        Simulation length and classifier window (see ``classify_attractor``).
    rel_tol : float
        Relative tolerance on the bracket width.
    max_iter : int
        Maximum number of bisection steps.
    beta_hi_init, beta_margin : float
        Initial upper bound and offset above β_c for the lower bound.
    m0 : np.ndarray or None
        Initial overlaps.
    **clf_kwargs
        Extra arguments for ``classify_attractor``.

    Returns
    -------
    beta_star : float
        Upper end of the final bracket (NaN if no fixed point was found).
    beta_c : float
        Analytic β_c(φ).
    """
    beta_c = _beta_critical(phi, Delta)
    beta_lo = beta_c + beta_margin
    beta_hi = beta_hi_init

    common = dict(Delta=Delta, T=T, burn=burn, window=window, m0=m0)

    lo_fixed = is_fixed_for_params(phi, beta_lo, **common, **clf_kwargs)
    hi_fixed = is_fixed_for_params(phi, beta_hi, **common, **clf_kwargs)

    # Expand the upper bound until it is in the fixed-point phase.
    expand = 0
    while (not hi_fixed) and expand < 10:
        beta_hi *= 2.0
        hi_fixed = is_fixed_for_params(phi, beta_hi, **common, **clf_kwargs)
        expand += 1

    if lo_fixed:
        # Already fixed immediately above beta_c: no cycling region exists,
        # so the cycle->fixed transition coincides with beta_c.
        return beta_lo, beta_c

    if not hi_fixed:
        return np.nan, beta_c

    # --- bisection: beta_lo is a cycle, beta_hi a fixed point ---
    for _ in range(max_iter):
        beta_mid = 0.5 * (beta_lo + beta_hi)
        mid_fixed = is_fixed_for_params(phi, beta_mid, **common, **clf_kwargs)
        if mid_fixed:
            beta_hi = beta_mid
        else:
            beta_lo = beta_mid
        if abs(beta_hi - beta_lo) / max(1.0, abs(beta_hi)) < rel_tol:
            break

    return beta_hi, beta_c


# =============================================================================
# Bisection: spectral-radius boundary β_χ (γ_χ = 1)
# =============================================================================

def rho_g_tail_for_params(phi, beta, Delta=0.1,
                          T=100_000, kappa_burn=30_000, kappa_window=2_000,
                          m0=None,
                          n_list=(10, 15, 20, 30, 40, 60, 80, 100)):
    """Estimate the spectral radius γ_χ of χ at (φ, β).

    Runs the α = 0 dynamics and estimates ||χ^n||^{1/n} for the powers in
    ``n_list`` from the local susceptibilities (``kappas``) in the tail.

    Returns
    -------
    g_tail : float
        Largest ||χ^n||^{1/n} among the last four entries of ``n_list``
        (NaN if no estimate is available); used as the γ_χ estimate.
    results : list of tuple
        ``(n, ||χ^n||, ||χ^n||^{1/n})`` for each n.
    """
    _, kappas = _run_sim(phi, beta, Delta, T, m0=m0)

    rho_hat, results = estimate_spectral_radius(
        kappas, Delta,
        n_list=n_list,
        kappa_burn=kappa_burn,
        kappa_window=kappa_window,
    )

    if len(results) == 0:
        return np.nan, results

    g_tail = max(root for (n, normn, root) in results[-4:])
    return g_tail, results


def find_rho_stability_beta(phi, Delta=0.1,
                            T=100_000, kappa_burn=30_000, kappa_window=2_000,
                            rel_tol=1e-3, max_iter=30,
                            beta_hi_init=50.0, beta_margin=1e-3,
                            g_thresh=0.999,
                            m0=None,
                            n_list=(10, 15, 20, 30, 40, 60)):
    """Locate β_χ(φ), where γ_χ crosses ``g_thresh`` (≈ 1), by bisection.

    "Stable" means γ_χ < ``g_thresh`` (bounded R_{t,t}). The bracket starts
    at [β_c + ``beta_margin``, ``beta_hi_init``]; the upper end is doubled
    (up to 10 times) until it is stable.

    Returns
    -------
    beta_chi : float
        Upper (stable) end of the final bracket; β_c + margin if already
        stable there, NaN if no stable β was found.
    beta_c : float
        Analytic β_c(φ).
    g : float
        γ_χ estimate at the returned β.
    """
    beta_c = _beta_critical(phi, Delta)
    beta_lo = beta_c + beta_margin
    beta_hi = beta_hi_init

    common = dict(Delta=Delta, T=T, kappa_burn=kappa_burn,
                  kappa_window=kappa_window, m0=m0, n_list=n_list)

    g_lo, _ = rho_g_tail_for_params(phi, beta_lo, **common)
    lo_stable = (g_lo < g_thresh)

    g_hi, _ = rho_g_tail_for_params(phi, beta_hi, **common)
    hi_stable = (g_hi < g_thresh)

    # Expand the upper bound until it is stable.
    expand = 0
    while (not hi_stable) and expand < 10:
        beta_hi *= 2.0
        g_hi, _ = rho_g_tail_for_params(phi, beta_hi, **common)
        hi_stable = (g_hi < g_thresh)
        expand += 1

    if lo_stable:
        return beta_lo, beta_c, g_lo
    if not hi_stable:
        return np.nan, beta_c, g_hi

    # --- bisection: beta_lo unstable, beta_hi stable ---
    for _ in range(max_iter):
        beta_mid = 0.5 * (beta_lo + beta_hi)
        g_mid, _ = rho_g_tail_for_params(phi, beta_mid, **common)
        if g_mid < g_thresh:
            beta_hi = beta_mid
            g_hi = g_mid
        else:
            beta_lo = beta_mid
            g_lo = g_mid
        if abs(beta_hi - beta_lo) / max(1.0, abs(beta_hi)) < rel_tol:
            break

    return beta_hi, beta_c, g_hi


# =============================================================================
# Compute or load critical lines
# =============================================================================

def compute_critical_lines(phis, Delta, T, m0,
                           burn, window, clf_kwargs,
                           kappa_burn, kappa_window, n_list,
                           overwrite=False):
    """Compute (or load from cache) the critical lines on a φ grid.

    The cache file is keyed on (Δ, T, len(phis)); the φ grid itself is
    stored inside the file so that a mismatch can be detected. Other
    settings (m0, classifier and spectral parameters) are not part of the
    key.

    Returns
    -------
    betas_c, betas_star, betas_rho, gvals_rho : np.ndarray
        β_c(φ), β*(φ), β_χ(φ), and the γ_χ estimate at β_χ.
    """
    n_phi = len(phis)

    if not overwrite:
        cached = _load_results(Delta, T, n_phi)
        if cached is not None:
            # Verify that the φ grid matches.
            if np.allclose(cached["phis"], phis):
                print(f"[CACHE HIT {CACHE_KIND}] "
                      f"{_cache_path(Delta, T, n_phi)}")
                return (cached["betas_c"], cached["betas_star"],
                        cached["betas_rho"], cached["gvals_rho"])
            else:
                print(f"[CACHE MISMATCH {CACHE_KIND}] phi grid differs — recomputing")

    betas_star = np.zeros(n_phi)
    betas_c = np.zeros(n_phi)
    betas_rho = np.zeros(n_phi)
    gvals_rho = np.zeros(n_phi)

    for i, phi in enumerate(phis):
        beta_star, beta_c = find_transition_beta(
            phi, Delta=Delta,
            T=T, burn=burn, window=window,
            rel_tol=1e-3, max_iter=30,
            beta_hi_init=50.0, m0=m0,
            **clf_kwargs,
        )
        betas_star[i] = beta_star
        betas_c[i] = beta_c

        beta_rho, _, g_at = find_rho_stability_beta(
            phi, Delta=Delta,
            T=T, kappa_burn=kappa_burn, kappa_window=kappa_window,
            rel_tol=1e-3, max_iter=30,
            beta_hi_init=50.0, g_thresh=0.999,
            m0=m0, n_list=n_list,
        )
        betas_rho[i] = beta_rho
        gvals_rho[i] = g_at

        print(
            f"[{i+1:02d}/{n_phi}] phi={phi/np.pi:.4f}π  "
            f"beta_c={beta_c:.6f}  beta*={beta_star:.6f}  "
            f"beta_rho={beta_rho:.6f}  g_tail~{g_at:.4f}"
        )

    _save_results(Delta, T, n_phi,
                  phis=phis,
                  betas_c=betas_c,
                  betas_star=betas_star,
                  betas_rho=betas_rho,
                  gvals_rho=gvals_rho)

    return betas_c, betas_star, betas_rho, gvals_rho


# =============================================================================
# Main
# =============================================================================

def main():
    """Compute the critical lines and plot the phase diagram (Fig. 4)."""
    # --- parameters (overridable from the command line) ---
    parser = argparse.ArgumentParser(
        description="Phase diagram of two-pattern cycles at zero load (Fig. 4)."
    )
    parser.add_argument("--Delta", type=float, default=0.1,
                        help="update probability (default: %(default)s)")
    parser.add_argument("--T", type=int, default=10000,
                        help="time steps per run (default: %(default)s)")
    parser.add_argument("--N-phi", type=int, default=1001,
                        help="number of phi values in [-pi, pi] (default: %(default)s)")
    parser.add_argument("--overwrite", action="store_true",
                        help="recompute the critical lines even if cached")
    args = parser.parse_args()

    Delta = args.Delta
    T = args.T
    N_phi = args.N_phi

    overwrite = args.overwrite

    phis = np.linspace(-np.pi, np.pi, N_phi)

    burn = T // 2
    window = T
    clf_kwargs = dict(v_eps=1e-10, amp_eps=1e-6, peak_ratio=8.0)

    m0 = np.array([1.0, 0.0])

    kappa_burn = burn
    kappa_window = 2000
    n_list = (10, 15, 20, 30, 40, 60)

    betas_c, betas_star, betas_rho, gvals_rho = compute_critical_lines(
        phis, Delta, T, m0,
        burn, window, clf_kwargs,
        kappa_burn, kappa_window, n_list,
        overwrite=overwrite,
    )

    # --- diagnostic line plots ---
    plt.figure()
    plt.plot(phis, betas_star, "k", label=r"$\beta^*$ (cycle$\to$fixed)")
    plt.plot(phis, betas_c, "--k", label=r"$\beta_c$ analytic")
    plt.plot(phis, betas_rho, "-.", color="gray",
             label=r"$\beta_\chi$ ($g_\mathrm{tail}<1$)")
    plt.xlabel(r"$\phi$")
    plt.ylabel(r"$\beta$")
    plt.legend()
    plt.tight_layout()

    plt.figure()
    plt.plot(phis, gvals_rho, "k")
    plt.axhline(0.999, linestyle="--", color="gray")
    plt.xlabel(r"$\phi / \pi$")
    plt.ylabel(r"$g_\mathrm{tail}$ at $\beta_\chi$")
    plt.tight_layout()

    # --- filled phase diagram (Fig. 4) ---
    plt.figure(figsize=(5, 3.5))

    plt.plot(phis, betas_star, "k", lw=1.5, label=r"$\beta^*$")
    plt.plot(phis, betas_rho, "-.", color="gray", lw=1.5, label=r"$\beta_\chi$")
    plt.plot(phis, betas_c, "--k", lw=1.5, label=r"$\beta_c$")

    plt.ylim(0, 80)
    ymin, ymax = plt.ylim()

    # Missing lines (NaN) are pushed to the top of the plot; at each φ the
    # three lines are sorted so the four bands between them can be filled.
    betas_star_filled = np.nan_to_num(betas_star, nan=ymax)
    betas_c_filled    = np.nan_to_num(betas_c,    nan=ymax)
    betas_rho_filled  = np.nan_to_num(betas_rho,  nan=ymax)

    curves_filled = np.vstack([
        betas_c_filled,
        betas_star_filled,
        betas_rho_filled,
    ])
    curves_sorted = np.sort(curves_filled, axis=0)

    cmap = cm.get_cmap("inferno")
    fill_kw = dict(linewidth=0, edgecolor="none", antialiased=False)

    plt.fill_between(phis, ymin,             curves_sorted[0], color=cmap(0.15), alpha=0.35, **fill_kw)
    plt.fill_between(phis, curves_sorted[0], curves_sorted[1], color=cmap(0.40), alpha=0.35, **fill_kw)
    plt.fill_between(phis, curves_sorted[1], curves_sorted[2], color=cmap(0.65), alpha=0.35, **fill_kw)
    plt.fill_between(phis, curves_sorted[2], ymax,             color=cmap(0.90), alpha=0.35, **fill_kw)

    plt.plot(phis, betas_star, "k", lw=1.5)
    plt.plot(phis, betas_rho, "-.", color="gray", lw=1.5)
    plt.plot(phis, betas_c, "--k", lw=1.5)

    plt.axis([-np.pi, np.pi, 0, 6])
    plt.xlabel(r"$\phi$")
    plt.ylabel(r"$\beta$", rotation = 0, labelpad=10)
    plt.legend(loc="lower right")
    plt.tight_layout()

    # x ticks at multiples of π/2.
    xticks = np.arange(-np.pi, np.pi + 0.01, np.pi / 2)
    xtick_labels = [r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"]

    plt.xticks(xticks, xtick_labels)

    # Region labels: I paramagnetic, II unstable cycles (γ_χ > 1),
    # III stable cycles, IV fixed points.
    plt.text(-0.75*np.pi, 4.0, r"\textbf{I}",
            fontsize=16, fontweight="bold",
            color="black", ha="center", va="center")

    plt.text(-0.4*np.pi, 4.0, r"\textbf{II}",
            fontsize=16, fontweight="bold",
            color="black", ha="center", va="center")

    plt.text(-0.17*np.pi, 2., r"\textbf{III}",
            fontsize=16, fontweight="bold",
            color="black", ha="center", va="center")

    plt.text(0.0, 4.0, r"\textbf{IV}",
            fontsize=16, fontweight="bold",
            color="black", ha="center", va="center")
    os.makedirs("img", exist_ok=True)
    plt.savefig("img/Fig4.pdf")
    plt.show()


if __name__ == "__main__":
    main()