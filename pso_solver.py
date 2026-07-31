"""
pso_solver.py
Penalty-function PSO, following Section 4.1.1 / Eq. (31)-(32) of Zhou et al.
2020. This is the SINGLE-OBJECTIVE version (line-layer only). The paper's
full method also does minmax multi-objective fitness (4.1.2) and roulette
global-best selection (4.1.3) across line+station layers -- that is the
next extension once this base case is verified.

Penalty method: F(x) = J(x) + mu * violation_penalty(x)
mu grows across an outer loop until violation is negligible (paper's Step 1-3
in 4.1.1), but for a tractable teaching-scale demo we use a large FIXED mu
and document that as a simplification -- growing mu adaptively is a clear,
well-scoped next step for your report's "improvements/limitations" section.
"""

import numpy as np


def penalty_fitness(model, PA_flat, shape, mu=1e4):
    PA = PA_flat.reshape(shape)
    J, viol, _ = model.simulate(PA)
    total_violation = sum(viol.values())
    return J + mu * total_violation, J, total_violation


def run_pso(model, shape, n_particles=40, n_iters=150,
            w=0.5, c1=2.0, c2=2.0, mu=1e4, pa_upper=None, seed=0):
    """
    shape: (N, K) shape of the decision matrix PA
    pa_upper: (N,K) upper bound for PA (defaults to model.PI, i.e. can't
              board more than demand present)
    Returns best PA matrix, best J, convergence history (list of best fitness
    per iteration) -- ALWAYS return history so convergence can be plotted
    and inspected, never just a final number.
    """
    rng = np.random.default_rng(seed)
    N, K = shape
    d = N * K
    if pa_upper is None:
        pa_upper = model.PI
    upper = np.asarray(pa_upper, dtype=float).flatten()
    lower = np.zeros(d)

    # init particles
    X = rng.uniform(low=0, high=upper, size=(n_particles, d))
    V = np.zeros((n_particles, d))

    fitness = np.array([penalty_fitness(model, X[i], shape, mu)[0] for i in range(n_particles)])
    pbest = X.copy()
    pbest_fit = fitness.copy()
    g_idx = int(np.argmin(pbest_fit))
    gbest = pbest[g_idx].copy()
    gbest_fit = pbest_fit[g_idx]

    history = [gbest_fit]

    for it in range(n_iters):
        r1 = rng.random((n_particles, d))
        r2 = rng.random((n_particles, d))
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest[None, :] - X)
        X = X + V
        X = np.clip(X, lower, upper)

        fitness = np.array([penalty_fitness(model, X[i], shape, mu)[0] for i in range(n_particles)])
        improved = fitness < pbest_fit
        pbest[improved] = X[improved]
        pbest_fit[improved] = fitness[improved]

        g_idx = int(np.argmin(pbest_fit))
        if pbest_fit[g_idx] < gbest_fit:
            gbest = pbest[g_idx].copy()
            gbest_fit = pbest_fit[g_idx]

        history.append(gbest_fit)

    best_PA = gbest.reshape(shape)
    best_J, best_viol, _ = model.simulate(best_PA)
    return best_PA, best_J, best_viol, history
