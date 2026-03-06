"""
soL_utils.py

Small NumPy utilities for constructing special-orthogonal matrices SO(L) with
prescribed eigen-angles, plus some related helpers.

Conventions:
- Plane pairs are (i, j) with 1-based indices, i < j.
- Angles are in radians.

Main entry points:
- soL_from_eigen_angles(...)
- random_soL(...)

Also includes:
- cyclic_shift_matrix(...)
- rotation_matrix_2d(...)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

PlanePair = Tuple[int, int]


# ----------------------------
# small standalone helpers
# ----------------------------
def rotation_matrix_2D(angle: float, dtype=float) -> np.ndarray:
    """2D rotation matrix R(angle)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]], dtype=dtype)

def cyclic_shift_matrix(L: int, shift: int = 1, sign: float = 1.0, dtype=float) -> np.ndarray:
    """
    Return the LxL cyclic shift matrix.

    Acts on standard basis by shifting coordinates forward by `shift` (mod L),
    except the wrap-around element may be multiplied by `sign`.

    Notes:
    - `shift` must be in [0, L-1].
    - If sign=-1, this is a "signed" cyclic shift.
    """
    if not (0 <= shift < L):
        raise ValueError(f"shift must be in [0, {L-1}], got {shift}.")

    R = np.zeros((L, L), dtype=dtype)
    cols = (np.arange(L) + shift) % L
    R[np.arange(L), cols] = 1.0
    R[L - 1, cols[L - 1]] = sign
    return R


def givens_rotation(L: int, i: int, j: int, angle: float, dtype=float) -> np.ndarray:
    """
    L-D Givens rotation in the (i,j) plane (1-based indices).

    Returns an LxL matrix equal to identity except for a 2x2 rotation acting on
    coordinates i and j.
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


# ----------------------------
# plane-pair utilities
# ----------------------------
def all_plane_pairs(L: int) -> List[PlanePair]:
    """All planes (i,j) with 1-based indices, i < j, in deterministic order."""
    return [(i, j) for i in range(1, L + 1) for j in range(i + 1, L + 1)]


def default_plane_pairs(L: int, K: int) -> List[PlanePair]:
    """
    Pick K planes deterministically:
      (1,2),(1,3),...,(1,L),(2,3),... (lexicographic by i then j).
    """
    pairs = all_plane_pairs(L)
    if K > len(pairs):
        raise ValueError(f"Requested K={K} planes but only {len(pairs)} exist for L={L}.")
    return pairs[:K]


# ----------------------------
# core SO(L) construction
# ----------------------------
def _blockdiag_from_eigen_angles(L: int, eigen_angles: np.ndarray, dtype=float) -> np.ndarray:
    """
    Build the canonical block diagonal D with 2x2 rotation blocks:
      D = blockdiag(R2(theta_1), R2(theta_2), ..., [1 if L odd])
    """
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
    """
    Build U in SO(L) as a product of Givens rotations.

    Returns: (U, used_plane_angles, used_plane_pairs)
    - If plane_angles is None -> U = I, used_* = None.
    - If plane_angles == "random" -> draws K random angles where K=len(plane_pairs) or K=L//2 if plane_pairs None?
      (We choose: if plane_pairs is None, require K=L//2 planes via default_plane_pairs.)
    - Else -> uses explicit angles and pairs (pairs default to default_plane_pairs).
    """
    if plane_angles is None:
        return np.eye(L, dtype=dtype), None, None

    if isinstance(plane_angles, str):
        if plane_angles.lower() != "random":
            raise ValueError("plane_angles as a string must be 'random' or None.")

        if rng is None:
            rng = np.random.default_rng()

        # Choose a sensible default number of mixing rotations if not provided.
        # Here: K = L//2 (matches the number of eigen-angle blocks), same as your original spirit.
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
    """
    Construct A in SO(L) with eigenvalues {e^{± i theta_k}} for k=1..floor(L/2),
    and if L is odd, an additional eigenvalue 1.

    Construction:
      D = blockdiag(R2(theta_1), R2(theta_2), ..., [1 if L odd])
      U = product of Givens rotations over specified planes/angles
      A = U D U^T

    Parameters
    ----------
    L:
      Dimension.
    eigen_angles:
      Length m=floor(L/2), angles theta_k in radians.
    plane_angles:
      - None: U = I (no mixing).
      - "random": choose random angles for the given plane_pairs (or defaults).
      - sequence of floats: use these angles with plane_pairs (or defaults).
    plane_pairs:
      Sequence of (i,j) plane indices (1-based) paired with plane_angles.
    rng:
      np.random.Generator for randomness when plane_angles="random".
    """
    m = L // 2
    eig = np.asarray(eigen_angles, dtype=float)
    if eig.shape != (m,):
        raise ValueError(f"eigen_angles must have length {m} for L={L}, got {eig.shape}.")

    D = _blockdiag_from_eigen_angles(L, eig, dtype=dtype)
    U, _, _ = _orthogonal_mix_matrix(L, plane_angles, plane_pairs, rng=rng, dtype=dtype)
    return U @ D @ U.T


# ----------------------------
# random-ish SO(L) generator with params
# ----------------------------
@dataclass(frozen=True)
class RandomSoLParams:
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
    """
    Create a "random-ish" SO(L) matrix with prescribed eigen-angles.

    - If eigen_angles is None: sample m=floor(L/2) angles uniformly in [0,2π).
    - If plane_angles is None: sample one mixing angle for *every* plane i<j (K=L(L-1)/2).
      This tends to produce a fairly scrambled U.
    - If plane_angles is provided: use those angles with deterministic default_plane_pairs(L, K).

    Returns
    -------
    A: np.ndarray
      The resulting SO(L) matrix.
    params: RandomSoLParams
      The angles/pairs used so you can reproduce A.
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