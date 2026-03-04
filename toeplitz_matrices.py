import numpy as np

# -------------------------
# Helpers: build matrices from a
# -------------------------

def circulant_matrix_from_a(a):
    """C[i,j] = a[(i-j) mod N].  Here a has length N."""
    a = np.asarray(a)
    N = a.size
    i = np.arange(N)
    diff = np.subtract.outer(i, i)
    return a[diff % N]

def skew_circulant_matrix_from_a(a):
    """
    Skew-circulant / negacyclic:
      S[i,j] =  a[(i-j) mod N]   if i >= j
              -a[(i-j) mod N]   if i <  j
    """
    a = np.asarray(a)
    N = a.size
    i = np.arange(N)
    diff = np.subtract.outer(i, i)
    S = a[diff % N].copy()
    S[diff < 0] *= -1
    return S

def orth_error(A):
    N = A.shape[0]
    return float(np.linalg.norm(A.T @ A - np.eye(N)))

def unit_circle_error(A):
    w = np.linalg.eigvals(A)
    return float(np.max(np.abs(np.abs(w) - 1.0)))

# -------------------------
# 1) EXACT orthogonal constructions from phases
# -------------------------

def orthogonal_circulant_from_phases(N, theta=None, lam0=1, lamN2=1, rng=None, dtype=float):
    """
    Real orthogonal circulant.
    Choose phases theta for Fourier indices k=1..p where p=floor((N-1)/2):
        lambda[k] = exp(i theta[k-1]), lambda[N-k] = conj(lambda[k])
    Additionally:
        lambda[0]   = ±1  (lam0)
        lambda[N/2] = ±1  (lamN2) if N even

    Returns: (A, a, lam)
      a: length-N real vector defining the circulant via C[i,j]=a[(i-j) mod N]
      lam: eigenvalues in Fourier domain (np.fft.fft(a))
    """
    rng = np.random.default_rng() if rng is None else rng
    p = (N - 1) // 2
    if theta is None:
        theta = rng.uniform(0, 2*np.pi, size=p)
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (p,):
        raise ValueError(f"theta must have shape ({p},)")

    lam = np.empty(N, dtype=np.complex128)
    lam[0] = 1 if lam0 >= 0 else -1

    for k in range(1, p + 1):
        lam[k] = np.exp(1j * theta[k-1])
        lam[N-k] = np.conj(lam[k])

    if N % 2 == 0:
        lam[N//2] = 1 if lamN2 >= 0 else -1

    a = np.fft.ifft(lam).real.astype(dtype, copy=False)
    A = circulant_matrix_from_a(a)
    return A, a, lam


def orthogonal_skew_circulant_from_phases(N, phi=None, mid_sign=1, rng=None, dtype=float):
    """
    Real orthogonal skew-circulant / negacyclic.

    Define the "skew-circulant spectrum":
        mu[k] = sum_{j=0}^{N-1} a[j] * exp(-i (2k+1)pi j / N)
    In NumPy: mu = fft( a * exp(-i*pi*j/N) )

    For real a, the symmetry is:
        mu[N-1-k] = conj(mu[k])

    Parameterization:
      - if N even: choose phases phi[0..N/2-1] for k=0..N/2-1 (pairs with N-1-k)
      - if N odd : choose phases phi[0..(N-3)/2] for k=0..(N-3)/2 and set mu[mid]=±1
                  where mid=(N-1)//2 is the fixed point of the pairing.

    Returns: (A, a, mu)
      a: length-N real vector defining the matrix via the sign-flip rule above
      mu: skew-circulant eigenvalues (unit modulus if orthogonal)
    """
    rng = np.random.default_rng() if rng is None else rng

    if N % 2 == 0:
        pairs = N // 2
        if phi is None:
            phi = rng.uniform(0, 2*np.pi, size=pairs)
        phi = np.asarray(phi, dtype=float)
        if phi.shape != (pairs,):
            raise ValueError(f"phi must have shape ({pairs},) for even N")

        mu = np.empty(N, dtype=np.complex128)
        for k in range(pairs):
            mu[k] = np.exp(1j * phi[k])
            mu[N-1-k] = np.conj(mu[k])

    else:
        pairs = (N - 1) // 2
        if phi is None:
            phi = rng.uniform(0, 2*np.pi, size=pairs)
        phi = np.asarray(phi, dtype=float)
        if phi.shape != (pairs,):
            raise ValueError(f"phi must have shape ({pairs},) for odd N")

        mu = np.empty(N, dtype=np.complex128)
        for k in range(pairs):
            mu[k] = np.exp(1j * phi[k])
            mu[N-1-k] = np.conj(mu[k])

        mid = (N - 1) // 2
        mu[mid] = 1 if mid_sign >= 0 else -1

    # mu = fft(a * exp(-i*pi*j/N))  =>  a = ifft(mu) * exp(+i*pi*j/N)
    j = np.arange(N)
    b = np.fft.ifft(mu)
    a = (b * np.exp(1j*np.pi*j/N)).real.astype(dtype, copy=False)

    A = skew_circulant_matrix_from_a(a)
    return A, a, mu

