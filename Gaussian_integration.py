#!/usr/bin/env python3
"""
Gaussian_integration.py

Small torch utilities for 1D and 2D Gaussian expectations on a uniform grid.

- 1D:  E[phi(g + z)] where z ~ N(0, var)
- 2D:  E[phi1(g1 + z1) * phi2(g2 + z2)] where (z1,z2) ~ N(0, Σ)

"""

from __future__ import annotations

import math
from typing import Callable, Tuple

import numpy as np
import torch

# -----------------------------------------------------------------------------
# Defaults (used only if you call make_gaussian_grid* without specifying device)
# -----------------------------------------------------------------------------
DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEFAULT_DTYPE = torch.float32


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _as_tensor_like(x, ref: torch.Tensor) -> torch.Tensor:
    """Convert x to a tensor on the same (device, dtype) as ref."""
    return torch.as_tensor(x, device=ref.device, dtype=ref.dtype)


def _norm_pdf(z: torch.Tensor) -> torch.Tensor:
    """Standard normal pdf evaluated elementwise at z."""
    # Keep it explicit (no torch.distributions) and stable across devices.
    two_pi = torch.tensor(2.0 * np.pi, device=z.device, dtype=z.dtype)
    return torch.exp(-0.5 * z * z) / torch.sqrt(two_pi)


# -----------------------------------------------------------------------------
# 1D Gaussian grid (uniform in z)
# -----------------------------------------------------------------------------
def make_gaussian_grid(
    Nint: int = 1000,
    zmax: float = 6.0,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Build a *uniform* integration grid for a standard normal variable Z ~ N(0,1),
    truncated to [-zmax, zmax].

    Returns
    -------
    z : [Nint, 1]
        Grid points.
    w : [Nint, 1]
        Standard normal pdf weights evaluated at z.
    dz : float
        Uniform spacing in z.
    """
    if device is None:
        device = DEFAULT_DEVICE
    if dtype is None:
        dtype = DEFAULT_DTYPE

    z = torch.linspace(-zmax, zmax, Nint, device=device, dtype=dtype).view(-1, 1)
    dz = (2.0 * zmax) / (Nint - 1)
    w = _norm_pdf(z)
    return z, w, dz


# -----------------------------------------------------------------------------
# 2D Gaussian grid (uniform tensor-product in u,v)
# -----------------------------------------------------------------------------
def make_gaussian_grid_2d(
    Nint: int = 400,
    zmax: float = 6.0,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """
    Build a tensor-product grid for two independent standard normals (U,V),
    both truncated to [-zmax, zmax].

    Returns
    -------
    u, v : [Nint, Nint]
        Meshgrid arrays (indexing="ij").
    w2 : [Nint, Nint]
        Product pdf weights: ϕ(u)ϕ(v) on the grid.
    du, dv : float
        Uniform spacings (equal here).
    """
    if device is None:
        device = DEFAULT_DEVICE
    if dtype is None:
        dtype = DEFAULT_DTYPE

    z = torch.linspace(-zmax, zmax, Nint, device=device, dtype=dtype)
    dz = (2.0 * zmax) / (Nint - 1)

    u, v = torch.meshgrid(z, z, indexing="ij")  # [Nint, Nint]
    w1 = _norm_pdf(z)                           # [Nint]
    w2 = w1[:, None] * w1[None, :]              # [Nint, Nint]
    return u, v, w2, dz, dz


# -----------------------------------------------------------------------------
# 1D Gaussian expectation
# -----------------------------------------------------------------------------
@torch.no_grad()
def gaussian_expect(
    g_vec: torch.Tensor,
    var: torch.Tensor | float,
    phi: Callable[[torch.Tensor], torch.Tensor],
    *,
    z: torch.Tensor,
    w: torch.Tensor,
    dz: float,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Approximate E[ phi(g + sqrt(var) * Z) ] with Z ~ N(0,1) via uniform quadrature.

    Parameters
    ----------
    g_vec:
        Mean term "g" (any shape). In your mean-field code this is typically [2^M].
    var:
        Variance term (scalar or tensor broadcastable to g_vec).
    phi:
        Nonlinearity to apply (e.g. torch.tanh).
    z, w, dz:
        Precomputed 1D grid from make_gaussian_grid.
    eps:
        Small floor to avoid sqrt(0) / negative due to tiny numerical noise.

    Returns
    -------
    Tensor with the same shape as g_vec.
    """
    # Ensure (device, dtype) consistency. Use z as canonical reference.
    z = _as_tensor_like(z, z)
    w = _as_tensor_like(w, z)

    g = _as_tensor_like(g_vec, z)
    var = _as_tensor_like(var, g)

    # Stabilize variance and scale the integration variable.
    var_safe = torch.clamp(var, min=eps)
    s = torch.sqrt(var_safe)

    # Insert the integration axis at the front:
    #   Z_base: [Nz, 1, 1, ...] to broadcast over g's shape.
    Z_base = z.view(z.shape[0], *([1] * g.ndim))
    W_base = w.view(w.shape[0], *([1] * g.ndim))

    # Broadcast g and s to [Nz, ...]
    G = g.unsqueeze(0)
    S = s.unsqueeze(0)

    arg = G + S * Z_base
    out = torch.sum(W_base * phi(arg), dim=0) * dz
    return out


# -----------------------------------------------------------------------------
# 2D Gaussian expectation: product of two functions with covariance
# -----------------------------------------------------------------------------
@torch.no_grad()
def gaussian_expect_2d(
    g1: torch.Tensor,
    g2: torch.Tensor,
    var1: torch.Tensor | float,
    var2: torch.Tensor | float,
    cov12: torch.Tensor | float,
    phi1: Callable[[torch.Tensor], torch.Tensor],
    phi2: Callable[[torch.Tensor], torch.Tensor],
    *,
    u: torch.Tensor,
    v: torch.Tensor,
    w2: torch.Tensor,
    du: float,
    dv: float,
    eps: float = 1e-12,
    clamp_invalid: bool = True,
) -> torch.Tensor:
    """
    Approximate E[ phi1(g1 + z1) * phi2(g2 + z2) ] where (z1,z2) is jointly Gaussian:

        Var(z1) = var1
        Var(z2) = var2
        Cov(z1,z2) = cov12

    We parameterize using independent U,V ~ N(0,1):
        z1 = s1 * U,                 s1 = sqrt(var1)
        z2 = a * U + b * V,          a = cov12/s1,  b = sqrt(var2 - cov12^2/var1)

    This turns the correlated 2D Gaussian into an expectation over independent (U,V),
    which we integrate on a tensor-product grid (u,v,w2).

    Shapes/broadcasting
    -------------------
    In your mean-field code you pass:
        g1: [1, 2^M]
        g2: [t, 2^M]
        var1: scalar
        var2: [t, 1]
        cov12: [t, 1]
    and this function returns [t, 2^M] via broadcasting.
    """
    ref = u  # canonical (device, dtype)

    g1 = _as_tensor_like(g1, ref)
    g2 = _as_tensor_like(g2, ref)
    var1 = _as_tensor_like(var1, ref)
    var2 = _as_tensor_like(var2, ref)
    cov12 = _as_tensor_like(cov12, ref)

    # Stabilize var1 for the division and sqrt.
    var1_safe = torch.clamp(var1, min=eps)
    s1 = torch.sqrt(var1_safe)

    a = cov12 / s1
    b2 = var2 - (cov12 * cov12) / var1_safe

    # Covariance consistency: b^2 must be >= 0. Clamp by default (as original).
    if clamp_invalid:
        b2 = torch.clamp(b2, min=0.0)
    else:
        if torch.any(b2 < -1e-10):
            raise ValueError("Invalid covariance: var2 - cov12^2/var1 is negative somewhere.")
        b2 = torch.clamp(b2, min=0.0)

    b = torch.sqrt(b2)

    # Add two grid axes in front and broadcast across the g-shape.
    grid_shape = (u.shape[0], u.shape[1])
    expand_ones = (1,) * g1.ndim  # number of trailing singleton dims to match g

    U = u.view(*grid_shape, *expand_ones)    # [Nu, Nv, 1, 1, ...]
    V = v.view(*grid_shape, *expand_ones)
    W = w2.view(*grid_shape, *expand_ones)

    # Broadcast parameters to [Nu, Nv, ...]
    G1 = g1.unsqueeze(0).unsqueeze(0)
    G2 = g2.unsqueeze(0).unsqueeze(0)

    S1 = s1.unsqueeze(0).unsqueeze(0)
    A = a.unsqueeze(0).unsqueeze(0)
    B = b.unsqueeze(0).unsqueeze(0)

    # Correlated noise expressed via independent U,V
    z1 = S1 * U
    z2 = A * U + B * V

    x1 = G1 + z1
    x2 = G2 + z2

    integrand = phi1(x1) * phi2(x2)          # [Nu, Nv, ...]
    out = torch.sum(W * integrand, dim=(0, 1)) * (du * dv)
    return out