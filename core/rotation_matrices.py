"""
rotation_matrices.py -- Orthogonal coupling matrices with prescribed eigenphases.

NumPy utilities to build the pattern-coupling matrices A^υ used throughout the
paper: 2x2 rotation matrices (limit-cycle attractors, Figs. 1, 3, 4) and
special-orthogonal matrices A ∈ SO(L) with prescribed eigenphases φ_k, i.e.
eigenvalues e^{±iφ_k} (chaotic attractor with M = 4, Fig. 2 and End Matter).
A general SO(L) matrix is built as A = U D U^T, where D is block diagonal with
2x2 rotations by the eigenphases and U is a product of Givens rotations
parametrised by "plane angles".

Conventions: plane pairs (i, j) use 1-based indices with i < j; all angles are
in radians.

Main objects
------------
    rotation_matrix_2D      2x2 rotation matrix by a given angle
    soL_from_eigen_angles   SO(L) matrix with prescribed eigenphases
    random_soL              SO(L) matrix with random mixing (and phases)
    cyclic_shift_matrix     L x L (signed) cyclic shift
    givens_rotation         L x L Givens rotation in one coordinate plane
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

PlanePair = Tuple[int, int]


# =============================================================================
# Small standalone helpers
# =============================================================================
def rotation_matrix_2D(angle: float, dtype=float) -> np.ndarray:
    """Return the 2x2 rotation matrix [[cos, -sin], [sin, cos]] by `angle`.

    Its eigenvalues are e^{±i angle}, so it encodes a two-pattern limit cycle
    with eigenphase φ = angle.

    Parameters
    ----------
    angle : float
        Rotation angle (radians).
    dtype : data-type, optional
        Output dtype.

    Returns
    -------
    np.ndarray, shape (2, 2)
        Rotation matrix.
    """
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]], dtype=dtype)

def cyclic_shift_matrix(L: int, shift: int = 1, sign: float = 1.0, dtype=float) -> np.ndarray:
    """Return the L x L cyclic shift matrix.

    Acts on the standard basis by shifting coordinates forward by `shift`
    (mod L); the wrap-around element of the last row is multiplied by `sign`
    (sign = -1 gives a "signed" cyclic shift).

    Parameters
    ----------
    L : int
        Dimension.
    shift : int, optional
        Shift, must be in [0, L-1].
    sign : float, optional
        Factor applied to the wrap-around element.
    dtype : data-type, optional
        Output dtype.

    Returns
    -------
    np.ndarray, shape (L, L)
        Shift matrix.
    """
    if not (0 <= shift < L):
        raise ValueError(f"shift must be in [0, {L-1}], got {shift}.")

    R = np.zeros((L, L), dtype=dtype)
    cols = (np.arange(L) + shift) % L
    R[np.arange(L), cols] = 1.0
    R[L - 1, cols[L - 1]] = sign
    return R


def givens_rotation(L: int, i: int, j: int, angle: float, dtype=float) -> np.ndarray:
    """Return the L-dimensional Givens rotation in the (i, j) plane.

    Parameters
    ----------
    L : int
        Dimension.
    i, j : int
        Plane indices (1-based, distinct).
    angle : float
        Rotation angle (radians).
    dtype : data-type, optional
        Output dtype.

    Returns
    -------
    np.ndarray, shape (L, L)
        Identity except for a 2x2 rotation acting on coordinates i and j.
    """
    if not (1 <= i <= L and 1 <= j <= L and i != j):
        raise ValueError(f"Require 1 <= i,j <= {L}, i != j. Got (i,j)=({i},{j}).")

    c, s = np.cos(angle), np.sin(angle)
    R = np.eye(L, dtype=dtype)

    i0, j0 = i - 1, j - 1  # to 0-based
    R[i0, i0] = c
    R[i0, j0] = -s
    R[j0, i0] = s
    R[j0, j0] = c
    return R


# =============================================================================
# Plane-pair utilities
# =============================================================================
def all_plane_pairs(L: int) -> List[PlanePair]:
    """Return all planes (i, j), 1-based with i < j, in lexicographic order."""
    return [(i, j) for i in range(1, L + 1) for j in range(i + 1, L + 1)]


def default_plane_pairs(L: int, K: int) -> List[PlanePair]:
    """Return the first K planes in lexicographic order.

    The order is (1,2), (1,3), ..., (1,L), (2,3), ...; raises ValueError if K
    exceeds the number of planes L(L-1)/2.
    """
    pairs = all_plane_pairs(L)
    if K > len(pairs):
        raise ValueError(f"Requested K={K} planes but only {len(pairs)} exist for L={L}.")
    return pairs[:K]


# =============================================================================
# Core SO(L) construction
# =============================================================================
def _blockdiag_from_eigen_angles(L: int, eigen_angles: np.ndarray, dtype=float) -> np.ndarray:
    """Build D = blockdiag(R2(φ_1), ..., R2(φ_m), [1 if L odd]), m = L // 2."""
    m = L // 2
    if eigen_angles.shape != (m,):
        raise ValueError(f"eigen_angles must have shape ({m},), got {eigen_angles.shape}.")

    D = np.eye(L, dtype=dtype)
    for k, th in enumerate(eigen_angles):
        a = 2 * k
        D[a : a + 2, a : a + 2] = rotation_matrix_2D(th, dtype=dtype)
    return D


def _orthogonal_mix_matrix(
    L: int,
    plane_angles: Optional[Union[str, Sequence[float]]],
    plane_pairs: Optional[Sequence[PlanePair]],
    rng: Optional[np.random.Generator],
    dtype=float,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[List[PlanePair]]]:
    """Build the mixing matrix U ∈ SO(L) as a product of Givens rotations.

    Parameters
    ----------
    L : int
        Dimension.
    plane_angles : None, "random" or sequence of float
        - None: U = I (no mixing).
        - "random": draw K angles uniformly in [0, 2π), with
          K = len(plane_pairs), or K = L // 2 default planes if plane_pairs
          is None.
        - Sequence: use these angles with `plane_pairs` (default: the first
          len(plane_angles) planes of `default_plane_pairs`).
    plane_pairs : sequence of (int, int) or None
        Planes (1-based) paired with the angles.
    rng : np.random.Generator or None
        Random generator for the "random" option.
    dtype : data-type, optional
        Output dtype.

    Returns
    -------
    U : np.ndarray, shape (L, L)
        Mixing matrix.
    used_plane_angles : np.ndarray or None
        Angles actually used (None if no mixing).
    used_plane_pairs : list of (int, int) or None
        Planes actually used (None if no mixing).
    """
    if plane_angles is None:
        return np.eye(L, dtype=dtype), None, None

    if isinstance(plane_angles, str):
        if plane_angles.lower() != "random":
            raise ValueError("plane_angles as a string must be 'random' or None.")

        if rng is None:
            rng = np.random.default_rng()

        # Default number of mixing rotations: K = L // 2 (one per eigenphase
        # block).
        if plane_pairs is None:
            K = L // 2
            plane_pairs = default_plane_pairs(L, K)
        else:
            plane_pairs = list(plane_pairs)
            K = len(plane_pairs)

        used_angles = rng.uniform(0.0, 2.0 * np.pi, size=K)
        U = np.eye(L, dtype=dtype)
        for ang, (i, j) in zip(used_angles, plane_pairs):
            U = U @ givens_rotation(L, i, j, ang, dtype=dtype)

        return U, used_angles, list(plane_pairs)

    # Explicit list/array of angles
    used_angles = np.asarray(plane_angles, dtype=float).ravel()
    K = used_angles.shape[0]

    if plane_pairs is None:
        plane_pairs = default_plane_pairs(L, K)
    else:
        plane_pairs = list(plane_pairs)

    if len(plane_pairs) != K:
        raise ValueError(f"plane_pairs must have same length as plane_angles ({K}).")

    U = np.eye(L, dtype=dtype)
    for ang, (i, j) in zip(used_angles, plane_pairs):
        U = U @ givens_rotation(L, i, j, ang, dtype=dtype)

    return U, used_angles, plane_pairs


def soL_from_eigen_angles(
    L: int,
    eigen_angles: Sequence[float],
    *,
    plane_angles: Optional[Union[str, Sequence[float]]] = None,
    plane_pairs: Optional[Sequence[PlanePair]] = None,
    rng: Optional[np.random.Generator] = None,
    dtype=float,
) -> np.ndarray:
    """Construct A ∈ SO(L) with prescribed eigenphases.

    The eigenvalues of A are e^{±iφ_k} for k = 1..floor(L/2), plus an extra
    eigenvalue 1 if L is odd. Construction::

        D = blockdiag(R2(φ_1), ..., R2(φ_m), [1 if L odd])
        U = product of Givens rotations over the given planes/angles
        A = U D U^T

    Parameters
    ----------
    L : int
        Dimension.
    eigen_angles : sequence of float
        The m = floor(L/2) eigenphases φ_k (radians).
    plane_angles : None, "random" or sequence of float, optional
        - None: U = I (no mixing).
        - "random": random angles for the given plane_pairs (or defaults).
        - Sequence: use these angles with plane_pairs (or defaults).
    plane_pairs : sequence of (int, int), optional
        Plane indices (1-based) paired with `plane_angles`.
    rng : np.random.Generator, optional
        Random generator used when plane_angles == "random".
    dtype : data-type, optional
        Output dtype.

    Returns
    -------
    np.ndarray, shape (L, L)
        Orthogonal matrix A.
    """
    m = L // 2
    eig = np.asarray(eigen_angles, dtype=float)
    if eig.shape != (m,):
        raise ValueError(f"eigen_angles must have length {m} for L={L}, got {eig.shape}.")

    D = _blockdiag_from_eigen_angles(L, eig, dtype=dtype)
    U, _, _ = _orthogonal_mix_matrix(L, plane_angles, plane_pairs, rng=rng, dtype=dtype)
    return U @ D @ U.T


# =============================================================================
# Random SO(L) generator with reproducible parameters
# =============================================================================
@dataclass(frozen=True)
class RandomSoLParams:
    """Parameters (eigenphases, plane angles and planes) defining a random_soL matrix."""
    eigen_angles: np.ndarray
    plane_angles: np.ndarray
    plane_pairs: List[PlanePair]


def random_soL(
    L: int,
    *,
    eigen_angles: Optional[Sequence[float]] = None,
    plane_angles: Optional[Sequence[float]] = None,
    rng: Optional[np.random.Generator] = None,
    dtype=float,
) -> Tuple[np.ndarray, RandomSoLParams]:
    """Create a random SO(L) matrix, optionally with prescribed eigenphases.

    Parameters
    ----------
    L : int
        Dimension.
    eigen_angles : sequence of float, optional
        Eigenphases; if None, m = floor(L/2) phases are drawn uniformly in
        [0, 2π).
    plane_angles : sequence of float, optional
        Mixing angles; if None, one angle is drawn for *every* plane i < j
        (K = L(L-1)/2), giving a well-scrambled U. If given, they are used
        with the deterministic `default_plane_pairs(L, K)`.
    rng : np.random.Generator, optional
        Random generator.
    dtype : data-type, optional
        Output dtype.

    Returns
    -------
    A : np.ndarray, shape (L, L)
        The resulting SO(L) matrix.
    params : RandomSoLParams
        The angles/planes used, so that A can be reproduced.
    """
    if rng is None:
        rng = np.random.default_rng()

    m = L // 2
    if eigen_angles is None:
        eig = rng.uniform(0.0, 2.0 * np.pi, size=m)
    else:
        eig = np.asarray(eigen_angles, dtype=float)
        if eig.shape != (m,):
            raise ValueError(f"eigen_angles must have length {m} for L={L}, got {eig.shape}.")

    if plane_angles is None:
        pairs = all_plane_pairs(L)
        angs = rng.uniform(0.0, 2.0 * np.pi, size=len(pairs))
    else:
        angs = np.asarray(plane_angles, dtype=float).ravel()
        pairs = default_plane_pairs(L, angs.shape[0])

    A = soL_from_eigen_angles(
        L,
        eig,
        plane_angles=angs,     # explicit list => deterministic mixing
        plane_pairs=pairs,
        rng=rng,
        dtype=dtype,
    )

    params = RandomSoLParams(
        eigen_angles=eig.astype(float),
        plane_angles=angs.astype(float),
        plane_pairs=list(pairs),
    )
    return A, params