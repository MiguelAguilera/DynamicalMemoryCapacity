"""
eigenvalue_insets.py -- Schematic eigenvalue insets for Fig. 1.

Draws the eigenvalues λ_r = e^{±iφ_r} of the disorder coupling matrix on the
unit circle, coloured by eigenphase with the same inferno colour map as the
capacity curves, and overlays a few illustrative oscillation traces m_1(t).
These are the eigenvalue insets of Fig. 1 of the paper:

- coherent eigenphases (all φ_r = φ)      -> Fig. 1a inset;
- isotropic eigenphases (φ_r ~ U[0, 2π))  -> Fig. 1b inset.

The traces come from a simplified 2D map
m_{t+1} = (1 - Δ) m_t + Δ tanh(β R(φ) m_t) and are purely illustrative.

Usage
-----
    python eigenvalue_insets.py    # run from the repository root

Outputs
-------
    img/Fig1a_eigenvalues.pdf       # coherent eigenphases (Fig. 1a inset)
    img/Fig1b_eigenvalues.pdf       # isotropic eigenphases (Fig. 1b inset)
"""

from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt


# =============================================================================
# Plot style and output directory
# =============================================================================

plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'font.size': 12,
    'axes.linewidth': 0.8,
})

output_dir = Path('img')
output_dir.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Colour mapping (shared with the memory-capacity figures, Fig. 1)
# =============================================================================
#
#   φ = 0       -> inferno(0.80), warm
#   φ = 0.30π   -> inferno(0.08), nearly darkest
#   φ = 0.50π   -> inferno(0.00), darkest
#
# The mapping is piecewise linear:
#
#   [0, 0.30π]     : inferno coordinate 0.80 -> 0.08
#   [0.30π, 0.50π] : inferno coordinate 0.08 -> 0.00

cmap_full = plt.cm.inferno

INFERNO_WARM = 0.80
INFERNO_AT_03PI = 0.08
INFERNO_DARK = 0.00

PHI_KNEE = 0.30 * np.pi
PHI_MAX = 0.50 * np.pi


def fold_to_quarter(theta):
    """Fold angles into [0, π/2] using the symmetries θ ~ -θ and θ ~ π - θ.

    Parameters
    ----------
    theta : float or np.ndarray
        Eigenphase(s) in radians.

    Returns
    -------
    np.ndarray
        Folded angle(s) in [0, π/2].
    """
    theta = np.mod(theta, 2 * np.pi)

    # Conjugation symmetry
    theta = np.where(
        theta > np.pi,
        2 * np.pi - theta,
        theta,
    )

    # Reflection about the imaginary axis
    theta = np.where(
        theta > np.pi / 2,
        np.pi - theta,
        theta,
    )

    return theta


def phase_to_cmap_value(phi):
    """Map a folded phase φ in [0, π/2] to an inferno colour-map coordinate.

    Piecewise linear: φ = 0 -> 0.80, φ = 0.30π -> 0.08, φ = 0.50π -> 0.00.

    Parameters
    ----------
    phi : float or np.ndarray
        Folded eigenphase(s); values are clipped to [0, π/2].

    Returns
    -------
    np.ndarray
        Colour-map coordinate(s) in [0, 1].
    """
    phi = np.asarray(phi, dtype=float)
    phi = np.clip(phi, 0.0, PHI_MAX)

    return np.interp(
        phi,
        [0.0, PHI_KNEE, PHI_MAX],
        [INFERNO_WARM, INFERNO_AT_03PI, INFERNO_DARK],
    )


def color_of(theta):
    """Return the RGBA colour associated with an eigenphase."""
    folded = fold_to_quarter(theta)
    cmap_value = phase_to_cmap_value(folded)

    return cmap_full(cmap_value)


# =============================================================================
# Illustrative dynamics for the inset traces
# =============================================================================

def rotation_matrix(phi):
    """Return the 2x2 rotation matrix [[cos φ, -sin φ], [sin φ, cos φ]].

    Note: this is the transpose of Ω_φ in the paper (opposite rotation
    sense); it is only used for the illustrative traces.
    """
    c = np.cos(phi)
    s = np.sin(phi)

    return np.array([
        [c, -s],
        [s,  c],
    ])


def simulate(phi, beta, Delta, T, m0):
    """Iterate the simplified 2D map m_t = (1 - Δ) m_{t-1} + Δ tanh(β R m_{t-1}).

    Parameters
    ----------
    phi : float
        Rotation angle of R.
    beta : float
        Inverse temperature β.
    Delta : float
        Update probability Δ.
    T : int
        Number of time steps.
    m0 : np.ndarray, shape (2,)
        Initial state.

    Returns
    -------
    np.ndarray, shape (T, 2)
        Trajectory m_t.
    """
    R = rotation_matrix(phi)

    m = np.zeros((T, 2))
    m[0] = m0

    for t in range(1, T):
        m[t] = (
            (1 - Delta) * m[t - 1]
            + Delta * np.tanh(
                beta * (R @ m[t - 1])
            )
        )

    return m


# Change the seed for a different reproducible realization.
rng = np.random.default_rng(1)


# =============================================================================
# Eigenvalue distributions
# =============================================================================
# Each distribution contains n_pairs conjugate pairs e^{±iφ_r} (except the
# isotropic one, which draws n_total independent phases), centred at φ0.

n_pairs = 50
n_total = 2 * n_pairs

phi0 = 0.25 * np.pi


# --- A) Delta distribution: coherent eigenphases (Fig. 1a inset) ---
delta_phis = np.full(
    n_pairs,
    phi0,
)

delta_angles = np.concatenate([
    delta_phis,
    -delta_phis,
])


# --- B) Narrow Gaussian distribution (no longer plotted) ---
# Kept because these draws advance `rng`: removing them would change the
# random isotropic eigenphases of the Fig. 1b inset below.
sigma_gauss = 0.04 * np.pi

gauss_phis = np.abs(
    rng.normal(
        loc=phi0,
        scale=sigma_gauss,
        size=n_pairs,
    )
)

gauss_angles = np.concatenate([
    gauss_phis,
    -gauss_phis,
])


# --- B2) Slightly wider Gaussian distribution (no longer plotted; same reason) ---
sigma_gauss_wide = 0.05 * np.pi

gauss_wide_phis = np.abs(
    rng.normal(
        loc=phi0,
        scale=sigma_gauss_wide,
        size=n_pairs,
    )
)

gauss_wide_angles = np.concatenate([
    gauss_wide_phis,
    -gauss_wide_phis,
])


# --- C) Isotropic eigenphases (Fig. 1b inset) ---
isotropic_angles = rng.uniform(
    low=0.0,
    high=2 * np.pi,
    size=n_total,
)


# =============================================================================
# Oscillation traces displayed inside each circle
# =============================================================================

beta = 3.0
Delta = 0.3
T = 500

m0 = np.array([
    0.05,
    0.0,
])

t_axis = np.arange(T)

n_show = 200   # number of final time steps shown
n_traces = 4   # traces per inset


# Delta traces
delta_trace_phis = np.full(
    n_traces,
    phi0,
)


# Narrow-Gaussian traces (no longer plotted; kept for the same `rng` reason)
gauss_trace_phis = np.sort(
    rng.normal(
        loc=phi0,
        scale=sigma_gauss,
        size=n_traces,
    )
)


# Wider-Gaussian traces (no longer plotted; kept for the same `rng` reason)
gauss_wide_trace_phis = np.sort(
    rng.normal(
        loc=phi0,
        scale=sigma_gauss_wide,
        size=n_traces,
    )
)


# Isotropic reference traces (fixed, evenly spaced phases)
isotropic_trace_phis = np.array([
    0.15,
    0.25,
    0.35,
    0.45,
]) * np.pi


# --- trace layout: vertical scaling and offsets of the stacked traces ---
amp_scale = 0.18
offset_step = 0.456

centers = (
    np.arange(n_traces)
    - (n_traces - 1) / 2
) * offset_step


# =============================================================================
# Drawing functions
# =============================================================================

def draw_inset_traces(ax_circ, trace_phis):
    """Draw stacked m_1(t) traces, one per angle, inside the circle axes.

    Parameters
    ----------
    ax_circ : matplotlib.axes.Axes
        Axes containing the unit-circle panel.
    trace_phis : array_like
        Rotation angles of the simulated traces (also set their colours).
    """
    inset = ax_circ.inset_axes([
        0.2,
        0.2,
        0.6,
        0.6,
    ])

    inset.set_facecolor('none')

    for i, phi in enumerate(trace_phis):
        m = simulate(
            phi=phi,
            beta=beta,
            Delta=Delta,
            T=T,
            m0=m0,
        )

        inset.plot(
            t_axis[-n_show:],
            amp_scale * m[-n_show:, 0] + centers[i],
            color=color_of(phi),
            lw=1.4,
            alpha=0.95,
        )

    half_height = centers[-1] + amp_scale

    inset.set_ylim(
        -half_height - 0.15,
        half_height + 0.15,
    )

    inset.axis('off')


def draw_circle_panel(ax, angles):
    """Draw the unit circle and the eigenvalues e^{iφ} coloured by phase.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    angles : array_like
        Eigenphases φ_r in radians.
    """
    circle = plt.Circle(
        (0, 0),
        1.0,
        fill=False,
        color='0.75',
        lw=1.3,
    )

    ax.add_patch(circle)

    ax.axhline(
        0,
        color='0.88',
        lw=0.9,
        zorder=0,
    )

    ax.axvline(
        0,
        color='0.88',
        lw=0.9,
        zorder=0,
    )

    colors = [
        color_of(angle)
        for angle in angles
    ]

    ax.scatter(
        np.cos(angles),
        np.sin(angles),
        s=30,
        c=colors,
        zorder=3,
        edgecolor='white',
        linewidth=0.3,
    )

    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)

    ax.set_aspect('equal')
    ax.axis('off')


def make_single_distribution_figure(
    angles,
    trace_phis,
    filename,
):
    """Build and save a single eigenvalue-circle panel with inset traces.

    Parameters
    ----------
    angles : array_like
        Eigenphases to draw on the circle.
    trace_phis : array_like
        Angles of the inset traces.
    filename : str
        Output file name inside ``img/``.

    Returns
    -------
    matplotlib.figure.Figure
        The created figure.
    """
    fig, ax = plt.subplots(
        figsize=(2.4, 3.0)
    )

    fig.text(
        0.5,
        0.9,
        r'$\lambda_r=e^{\pm i\phi_r}$',
        ha='center',
        va='top',
        fontsize=20,
    )

    draw_circle_panel(
        ax,
        angles,
    )

    draw_inset_traces(
        ax,
        trace_phis,
    )

    fig.savefig(
        output_dir / filename,
        bbox_inches='tight',
        pad_inches=0.00,
        transparent=True,
    )

    return fig


# =============================================================================
# Main: single-distribution figures (Fig. 1 insets)
# =============================================================================

if __name__ == "__main__":
    # Delta distribution (Fig. 1a inset)
    fig_delta = make_single_distribution_figure(
        angles=delta_angles,
        trace_phis=delta_trace_phis,
        filename='Fig1a_eigenvalues.pdf',
    )


    # Isotropic distribution (Fig. 1b inset)
    fig_isotropic = make_single_distribution_figure(
        angles=isotropic_angles,
        trace_phis=isotropic_trace_phis,
        filename='Fig1b_eigenvalues.pdf',
    )


    plt.show()