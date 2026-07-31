"""
run_demo.py
Small-scale (N=4 stations, K=5 trains) test case to verify the flow model
and PSO solver actually work before scaling to the paper's real N=12, K=15
setup with digitized Fig. 6 data.

ALL numeric inputs here are SYNTHETIC placeholders -- replace PI (demand)
with values digitized from Fig. 6, and set C, theta, Z_max to whatever
your group documents as assumptions (the paper does not disclose these).
"""

import numpy as np
from flow_model import MetroLineModel
from pso_solver import run_pso

rng = np.random.default_rng(42)

N, K = 4, 5

PI = np.array([
    [400, 420, 450, 470, 500],
    [150, 160, 170, 180, 190],
    [100, 105, 110, 115, 120],
    [ 80,  85,  90,  95, 100],
], dtype=float)

PO = np.array([
    [  0,   0,   0,   0,   0],
    [ 50,  55,  60,  60,  65],
    [ 80,  85,  90,  95, 100],
    [120, 130, 140, 150, 160],
], dtype=float)

C = 300.0
theta = 1.0
Z_max = np.array([2000, 1500, 1200, 1200])

model = MetroLineModel(N, K, PI, PO, C, theta, Z_max)


def greedy_baseline(model):
    N, K = model.N, model.K
    PA = np.zeros((N, K))
    onboard = np.zeros(K)
    for n in range(N):
        for k in range(K):
            onboard[k] = max(onboard[k] - model.PO[n, k], 0.0)
            room = model.C * model.theta - onboard[k]
            board = min(model.PI[n, k], max(room, 0.0))
            PA[n, k] = board
            onboard[k] += board
    return PA


PA_nocontrol = greedy_baseline(model)
J_nc, viol_nc, _ = model.simulate(PA_nocontrol)
print("=== No-control (greedy, capacity-respecting) baseline ===")
print(f"J (total retention effect) = {J_nc:.1f}")
print(f"Constraint violations: {viol_nc}")
assert J_nc > 0, "Baseline scenario produced zero stranding -- not a meaningful test"

# --- Sanity check 2: run PSO to find a better (lower-J), feasible allocation ---
print("\n=== Running PSO ===")
best_PA, best_J, best_viol, history = run_pso(
    model, shape=(N, K), n_particles=40, n_iters=150, mu=1e4, seed=0
)
print(f"Best J found = {best_J:.1f}")
print(f"Constraint violations at best solution: {best_viol}")
print(f"Total violation magnitude: {sum(best_viol.values()):.4f}")

# --- Assertions (this is the 'never claim done without testing' part) ---
assert history[-1] <= history[0], "PSO did not improve over initialization"
assert best_J <= J_nc + 1e-6, f"PSO result ({best_J}) is not better than no-control baseline ({J_nc})"
total_viol = sum(best_viol.values())
assert total_viol < 1.0, f"PSO solution still violates constraints: {best_viol}"
print(f"\nImprovement over no-control baseline: {J_nc:.1f} -> {best_J:.1f} "
      f"({100*(1 - best_J/J_nc):.1f}% reduction in stranding)")

print("\n=== Convergence (best fitness every 30 iters) ===")
for i in range(0, len(history), 30):
    print(f"  iter {i:4d}: {history[i]:.1f}")
print(f"  iter {len(history)-1:4d}: {history[-1]:.1f}  (final)")

print("\nAll sanity checks PASSED.")
print("\nBest PA (passengers allowed to board), rounded:")
print(np.round(best_PA).astype(int))
