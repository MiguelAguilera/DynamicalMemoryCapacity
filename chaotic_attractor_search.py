"""
chaotic_attractor_search.py -- Island-model genetic search for chaotic stored attractors.

Searches 4x4 orthogonal coupling matrices A in SO(M), parametrised by M/2
eigenphases and M/2 Givens plane angles, together with the inverse
temperature β, for which the zero-load (α = 0) mean-field overlap dynamics
is chaotic (positive leading Lyapunov exponent) while the spectral radius
of the response, γ_χ, stays below one so the attractor can be stored at
α > 0. This is the "Chaotic attractor search" of the paper's End Matter;
the best solution found is the matrix used for Fig. 2.

Each candidate is evaluated with ``meanfield_zero_load.MeanFieldHopfield``.
Islands evolve independently with tournament selection, BLX-α crossover,
Gaussian mutation with a per-island adaptive step size, and elitism; every
``migration_interval`` generations the best individuals migrate along a
ring.

Usage
-----
    python chaotic_attractor_search.py          # run from the repository root
    python chaotic_attractor_search.py --help   # all options

Outputs
-------
    Progress and the best solution (eigen/plane angles, β, λ₁, λ₂, γ_χ)
    are printed to stdout; no files are written.
"""

import argparse

import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

from core.rotation_matrices import soL_from_eigen_angles
from core.meanfield_zero_load import MeanFieldHopfield


# =============================================================================
# Objective evaluation
# =============================================================================

def evaluate_system(
    x,
    *,
    M=4,
    Delta=0.1,
    T=20_000,
    T_burn=2_000,
    T_end=1_000,
    n_exp=2,
    n_repeats=1,
    beta_range=(1.0, 20.0),
    seed=None,
):
    """Evaluate the GA objective (to be minimised) for one candidate.

    Builds A in SO(M) from the candidate angles, runs the α = 0 mean-field
    dynamics, and computes the two leading Lyapunov exponents and the
    spectral radius γ_χ of the response matrix. The objective rewards a
    large leading exponent λ₁ and penalises λ₁ below a floor or γ_χ close
    to/above one.

    Parameters
    ----------
    x : array_like, shape (M + 1,)
        Genome ``[φ_1, ..., φ_{M/2}, ψ_1, ..., ψ_{M/2}, β]``: eigenphases,
        Givens plane angles (both taken modulo 2π) and inverse temperature
        (clipped to ``beta_range``).
    M : int
        Dimension of A (number of target patterns).
    Delta : float
        Update probability Δ.
    T : int
        Number of time steps of the mean-field run.
    T_burn : int
        Transient discarded before accumulating Lyapunov exponents.
    T_end : int
        Window of final time steps used to estimate γ_χ.
    n_exp : int
        Number of Lyapunov exponents to compute.
    n_repeats : int
        Number of independent runs (random initial conditions) averaged.
    beta_range : tuple of float
        Allowed interval for β.
    seed : int or None
        Seed for the random perturbation of the initial overlaps.

    Returns
    -------
    J : float
        Objective value (lower is better).
    metrics : dict
        ``lambda1``, ``lambda2``, ``rho`` (= γ_χ), ``beta``,
        ``eigen_angles`` and ``plane_angles`` of the candidate.
    """

    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)

    ne = M // 2  # number of conjugate eigenvalue pairs e^{±iφ}

    # --- decode genome ---
    angle_vec = x[:-1] % (2 * np.pi)
    beta_raw = x[-1]

    eigen_angles = angle_vec[:ne]
    plane_angles = angle_vec[ne:ne + ne]

    beta_min, beta_max = beta_range
    beta = float(np.clip(beta_raw, beta_min, beta_max))

    lambda_vals = []
    rho_vals = []

    # --- run the α = 0 dynamics and measure chaos / stability ---
    for _ in range(n_repeats):
        A0 = soL_from_eigen_angles(
            L=M,
            eigen_angles=eigen_angles,
            plane_angles=plane_angles,
        )

        mf = MeanFieldHopfield(
            M=M,
            beta=beta,
            Delta=Delta,
            T=T,
            A0=A0,
        )

        m0 = np.zeros(M)
        m0[0] = 1.0
        m0[1:] += rng.random(M - 1) * 0.01

        mf.reset(m0=m0)
        mf.run()

        # Leading Lyapunov exponents of the overlap map, and spectral
        # radius γ_χ of the response (`varrho` = χ in the paper).
        lam, _ = mf.lyapunov_exponents(T_burn=T_burn, n_exp=n_exp)
        rho, _ = mf.varrho_spectral_radius(
            n_list=(1, 2, 3, 5, 8, 13, 21, 34, 50, 100),
            iters=80,
            kappa_window=T_end,
        )

        lambda_vals.append(lam)
        rho_vals.append(rho)

    lambda_vals = np.mean(lambda_vals, axis=0)
    lambda1 = float(lambda_vals[0])
    lambda2 = float(lambda_vals[1])
    rho = float(np.mean(rho_vals))

    # --- objective ---
    # Linear penalties when λ₁ falls below a floor or when γ_χ approaches
    # one (γ_χ > 1 would make R diverge, so the attractor could not be
    # stored at α > 0).
    J = 0.0
    lambda1_floor = -0.05
    rho_floor = 0.98

    if lambda1 < lambda1_floor:
        J += 10.0 * (lambda1_floor - lambda1)
    if rho >= rho_floor:
        J += 10.0 * (rho - rho_floor)
    # Chaos reward: always subtract λ₁ (larger λ₁ gives lower J).
    J -= lambda1


    metrics = dict(
        lambda1=lambda1,
        lambda2=lambda2,
        rho=rho,
        beta=beta,
        eigen_angles=eigen_angles,
        plane_angles=plane_angles,
    )

    return J, metrics


# =============================================================================
# GA operators
# =============================================================================

def _tournament_select(population, k, rng):
    """Pick the best (lowest J) of k individuals drawn with replacement."""
    indices = rng.integers(0, len(population), size=k)
    best = min(indices, key=lambda i: population[i][0])
    return population[best]


def _blx_alpha_crossover(p1, p2, alpha, rng):
    """BLX-α crossover: sample each gene uniformly from the parents' range
    extended by a fraction ``alpha`` of its width on each side."""
    lo = np.minimum(p1, p2)
    hi = np.maximum(p1, p2)
    span = hi - lo
    return rng.uniform(lo - alpha * span, hi + alpha * span)


def _gaussian_mutate(x, sigma, rng):
    """Add independent Gaussian noise of standard deviation ``sigma`` to every gene."""
    return x + sigma * rng.standard_normal(x.shape)


# =============================================================================
# Island (sub-population)
# =============================================================================

class Island:
    """One GA sub-population with its own adaptive mutation step σ.

    The population is a list of ``(J, x, metrics)`` tuples kept sorted by
    increasing J (best first). σ adapts once per migration interval:

    - if the island improved  → σ *= shrink_factor   (exploit)
    - if it stagnated         → σ *= grow_factor     (explore)

    and is clamped to [σ_min, σ_max] to prevent collapse or blow-up.

    Parameters
    ----------
    island_id : int
        Index of the island.
    pop_x : np.ndarray, shape (island_size, M + 1)
        Initial genomes; they are evaluated in parallel on construction.
    sigma : float
        Initial mutation step.
    executor : concurrent.futures.Executor
        Pool used to evaluate fitness in parallel.
    sigma_min, sigma_max : float
        Bounds for the adaptive σ.
    shrink_factor, grow_factor : float
        Multiplicative σ updates after improvement / stagnation.
    tournament_k : int
        Tournament size for parent selection.
    crossover_alpha : float
        BLX-α extension fraction.
    n_elite : int
        Number of best individuals copied unchanged to the next generation.
    rng : np.random.Generator
        Island-specific random generator.
    """

    def __init__(
        self,
        island_id,
        pop_x,
        *,
        sigma,
        executor,
        sigma_min=0.02,
        sigma_max=5.0,
        shrink_factor=0.85,
        grow_factor=1.3,
        tournament_k=3,
        crossover_alpha=0.3,
        n_elite=2,
        rng,
    ):
        self.island_id = island_id
        self.sigma = float(sigma)
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.shrink_factor = shrink_factor
        self.grow_factor = grow_factor
        self.tournament_k = tournament_k
        self.crossover_alpha = crossover_alpha
        self.n_elite = n_elite
        self.rng = rng
        self.executor = executor

        # Evaluate the initial population in parallel.
        seeds = [rng.integers(1_000_000_000) for _ in pop_x]
        futures = {
            self.executor.submit(evaluate_system, x, seed=s): x.copy()
            for x, s in zip(pop_x, seeds)
        }
        self.population = []  # list of (J, x, metrics)
        for fut in as_completed(futures):
            x = futures[fut]
            J, metrics = fut.result()
            self.population.append((J, x, metrics))
        self.population.sort(key=lambda z: z[0])

        self.best_J_at_last_adapt = self.population[0][0]

    @property
    def size(self):
        """Number of individuals in the island."""
        return len(self.population)

    @property
    def best(self):
        """Best ``(J, x, metrics)`` tuple of the island."""
        return self.population[0]

    # --- one generation ---

    def evolve(self, found_chaos):
        """Run one generation of selection, crossover and mutation.

        Parameters
        ----------
        found_chaos : bool
            Once a chaotic solution has been found globally, children with
            λ₁ < 0 receive an extra quadratic penalty.
        """
        pop = self.population
        new_pop = list(pop[: self.n_elite])  # elitism

        # Generate all children and their evaluation seeds in the main
        # process, so the run is reproducible given the island RNG.
        n_children = self.size - self.n_elite
        children = []
        seeds = []
        for _ in range(n_children):
            _, p1, _ = _tournament_select(pop, self.tournament_k, self.rng)
            _, p2, _ = _tournament_select(pop, self.tournament_k, self.rng)

            child = _blx_alpha_crossover(
                p1, p2, self.crossover_alpha, self.rng
            )
            child = _gaussian_mutate(child, self.sigma, self.rng)
            children.append(child)
            seeds.append(self.rng.integers(1_000_000_000))

        # Evaluate all children in parallel.
        futures = {
            self.executor.submit(evaluate_system, c, seed=s): c.copy()
            for c, s in zip(children, seeds)
        }
        for fut in as_completed(futures):
            child = futures[fut]
            J, metrics = fut.result()

            if found_chaos and metrics["lambda1"] < 0:
                J += 5.0 * metrics["lambda1"] ** 2

            new_pop.append((J, child, metrics))

        new_pop.sort(key=lambda z: z[0])
        self.population = new_pop[: self.size]

    # --- adaptive σ (called every migration interval) ---

    def adapt_sigma(self):
        """Shrink σ if the island improved since the last call, grow it otherwise."""
        current_best = self.population[0][0]
        if current_best < self.best_J_at_last_adapt - 1e-8:
            self.sigma *= self.shrink_factor
        else:
            self.sigma *= self.grow_factor
        self.sigma = np.clip(self.sigma, self.sigma_min, self.sigma_max)
        self.best_J_at_last_adapt = current_best

    # --- migration ---

    def emigrate(self, n_migrants):
        """Return copies of the best ``n_migrants`` individuals."""
        return [(J, x.copy(), m) for J, x, m in self.population[:n_migrants]]

    def immigrate(self, migrants):
        """Insert migrants in place of the worst individuals and re-sort."""
        n = len(migrants)
        self.population[-n:] = migrants
        self.population.sort(key=lambda z: z[0])


# =============================================================================
# Island-model GA
# =============================================================================

def island_ga_chaos_search(
    *,
    M=4,
    n_islands=6,
    island_size=20,
    n_elite=2,
    n_iter=500,
    migration_interval=10,
    n_migrants=2,
    tournament_k=3,
    crossover_alpha=0.3,
    sigma0=0.5,
    n_workers=10,
    beta_range=(1.0, 20.0),
    seed=0,
):
    """Run the island-model genetic algorithm searching for chaotic attractors.

    Architecture
    ------------
    - ``n_islands`` sub-populations evolve independently.
    - Every ``migration_interval`` generations the best ``n_migrants``
      from each island migrate to the next island in a ring topology
      (island i → island (i+1) % n_islands).
    - Each island maintains its own adaptive mutation σ (``Island``
      defaults): improved → σ *= 0.85 (exploit), stagnated → σ *= 1.3
      (explore), clamped to [0.02, 5.0].
    - Initial σ values are spread log-uniformly across islands between
      0.05 and ``3 * sigma0``.
    - Evaluations per generation: n_islands × (island_size - n_elite).
    - Fitness evaluations run in parallel over ``n_workers`` processes.
    - Initial populations are drawn randomly: angles ∈ [0, 2π),
      β ∈ beta_range.

    Parameters
    ----------
    M : int
        Dimension of A (genome length is M + 1).
    n_islands, island_size, n_elite : int
        Number of islands, individuals per island, and elite individuals.
    n_iter : int
        Number of generations.
    migration_interval, n_migrants : int
        Migration period (generations) and number of migrants per island.
    tournament_k : int
        Tournament size.
    crossover_alpha : float
        BLX-α extension fraction.
    sigma0 : float
        Scale of the initial mutation steps.
    n_workers : int
        Number of worker processes.
    beta_range : tuple of float
        Range for the initial β values.
    seed : int
        Master random seed.

    Returns
    -------
    best_x : np.ndarray
        Best genome found.
    best_metrics : dict
        Metrics of the best genome (see ``evaluate_system``).
    """
    rng = np.random.default_rng(seed)
    ne = M // 2
    dim = 2 * ne + 1  # eigen_angles + plane_angles + beta

    with ProcessPoolExecutor(max_workers=n_workers) as executor:

        # --- build islands with random initial populations ---
        # Spread the initial σ log-uniformly across islands so that some
        # islands exploit (small σ) while others explore (large σ).
        sigma_min_island = 0.05
        sigma_max_island = sigma0 * 3.0
        log_sigmas = np.linspace(
            np.log(sigma_min_island), np.log(sigma_max_island), n_islands
        )
        island_sigmas = np.exp(log_sigmas)

        islands = []
        for i in range(n_islands):
            pop_x = np.empty((island_size, dim))
            pop_x[:, :2 * ne] = rng.uniform(0, 2 * np.pi, size=(island_size, 2 * ne))
            pop_x[:, -1] = rng.uniform(*beta_range, size=island_size)

            island = Island(
                island_id=i,
                pop_x=pop_x,
                sigma=island_sigmas[i],
                executor=executor,
                tournament_k=tournament_k,
                crossover_alpha=crossover_alpha,
                n_elite=n_elite,
                rng=np.random.default_rng(rng.integers(1 << 62)),
            )
            islands.append(island)

        # --- global tracking ---
        global_best = min(islands, key=lambda isl: isl.best[0]).best
        best_J, best_x, best_metrics = global_best
        found_chaos = False

        print(f"\n=== ISLAND-MODEL GA  ({n_islands} islands × {island_size}, {n_workers} workers) ===\n")

        for gen in range(1, n_iter + 1):

            # --- evolve each island independently ---
            for isl in islands:
                isl.evolve(found_chaos)

            # --- migration (ring topology) ---
            if gen % migration_interval == 0:
                emigrants = [isl.emigrate(n_migrants) for isl in islands]
                for i, isl in enumerate(islands):
                    donor = (i - 1) % n_islands  # receive from previous island
                    isl.immigrate(emigrants[donor])
                    isl.adapt_sigma()

            # --- global best ---
            gen_best = min(islands, key=lambda isl: isl.best[0]).best
            if gen_best[0] < best_J:
                best_J, best_x, best_metrics = gen_best
                best_x = best_x.copy()

            if best_metrics["lambda1"] > 0.01:
                found_chaos = True

            # --- logging ---
            λ1 = best_metrics["lambda1"]
            λ2 = best_metrics["lambda2"]
            ρ  = best_metrics["rho"]
            β  = best_metrics["beta"]

            sigmas = [f"{isl.sigma:.3f}" for isl in islands]

            print(
                f"[{gen:03d}] "
                f"J={best_J:+.4f}  "
                f"λ₁={λ1:+.4f}  "
                f"λ₂={λ2:+.4f}  "
                f"ρ={ρ:.4f}  "
                f"β={β:6.2f}  "
                f"σ=[{', '.join(sigmas)}]"
            )

            if λ1 > 0.02:
                print("  >>> CHAOTIC, CONTROLLED REGIME FOUND <<<")
                print(f"  eigen_angles / π = {best_metrics['eigen_angles'] / np.pi}")
                print(f"  plane_angles / π = {best_metrics['plane_angles'] / np.pi}")
                print(f"  beta = {best_metrics['beta']:.4f}")
                print(f"  λ₁, λ₂ = {best_metrics['lambda1']:.4f}, {best_metrics['lambda2']:.4f}")
            elif λ1 > -0.01 and λ2 > -0.01:
                print("  >>> QUASIPERIODIC REGIME FOUND <<<")
                print(f"  eigen_angles / π = {best_metrics['eigen_angles'] / np.pi}")
                print(f"  plane_angles / π = {best_metrics['plane_angles'] / np.pi}")
                print(f"  beta = {best_metrics['beta']:.4f}")
                print(f"  λ₁, λ₂ = {best_metrics['lambda1']:.4f}, {best_metrics['lambda2']:.4f}")

        print("\n=== SEARCH COMPLETE ===\n")
    return best_x, best_metrics


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    # Settings used for the End Matter search (10 islands × 20 individuals);
    # the main ones can be overridden from the command line.
    parser = argparse.ArgumentParser(
        description="Island-model genetic search for chaotic stored attractors (End Matter)."
    )
    parser.add_argument("--n-islands", type=int, default=10,
                        help="number of islands (default: %(default)s)")
    parser.add_argument("--island-size", type=int, default=20,
                        help="individuals per island (default: %(default)s)")
    parser.add_argument("--n-iter", type=int, default=2000,
                        help="generations (default: %(default)s)")
    parser.add_argument("--migration-interval", type=int, default=10,
                        help="generations between migrations (default: %(default)s)")
    parser.add_argument("--n-workers", type=int, default=10,
                        help="parallel worker processes (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=2,
                        help="random seed (default: %(default)s)")
    args = parser.parse_args()

    best_x, best_metrics = island_ga_chaos_search(
        M=4,
        n_islands=args.n_islands,
        island_size=args.island_size,
        n_elite=2,
        n_iter=args.n_iter,
        migration_interval=args.migration_interval,
        n_migrants=2,
        tournament_k=2,
        crossover_alpha=0.3,
        sigma0=0.5,
        n_workers=args.n_workers,
        seed=args.seed,
    )

    print("=== BEST SOLUTION FOUND ===")
    print("eigen_angles / π =", best_metrics["eigen_angles"] / np.pi)
    print("plane_angles / π =", best_metrics["plane_angles"] / np.pi)
    print(f"beta = {best_metrics['beta']:.4f}")
    print(f"λ₁   = {best_metrics['lambda1']:.4f}")
    print(f"λ₂   = {best_metrics['lambda2']:.4f}")
    print(f"ρ    = {best_metrics['rho']:.4f}")