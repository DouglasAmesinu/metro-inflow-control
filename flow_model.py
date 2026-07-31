"""
flow_model.py
Implements the passenger-flow transfer process and the LINE-LAYER
objective/constraints from:

Zhou, H., Liu, Y., Zhao, Y. (2020) "Passenger inflow control with
hierarchical coordination for overloaded metro lines."
IET Intelligent Transport Systems, 14(11), 1418-1425.

WHAT THIS COVERS (and what it deliberately does NOT, yet):
  - Eq (6): PT_n^k  passenger transfer recursion (onboard count along stations)
  - Eq (7): DET_n^k stranded-passenger recursion
  - Eq (8): RC_n^k  remaining train capacity
  - Eq (9): v_n^k   retention coefficient
  - Eq (12): line-layer objective J
  - Eq (13),(14): train capacity constraints
  - Eq (15): platform infrastructure constraint

  NOT YET implemented (flag these honestly in your report):
  - Eq (18)-(20): interval passenger-flow transfer constraint (needs r(n,m)
    across all downstream station pairs -- a second modeling layer)
  - Section 3.2: station-layer multi-objective (min J, max utilisation)
  - Section 4.1.2/4.1.3: full multi-objective minmax + roulette selection
    (this scaffold uses a single-objective penalty-PSO instead)

All parameter values (C, theta, Z_max, PO) are NOT disclosed in the paper's
visible text/tables -- they are ASSUMPTIONS you must state explicitly in
your report. Values below are placeholders for a small toy case; replace
with digitized Fig. 6 values once available.
"""

import numpy as np


class MetroLineModel:
    def __init__(self, N, K, PI, PO, C, theta, Z_max, TS=None):
        """
        N: number of stations
        K: number of trains
        PI: (N,K) array, passenger flow demand at station n for train k (Eq. 5)
        PO: (N,K) array, passengers alighting at station n from train k
        C:  rated passenger capacity of a train
        theta: max full-load coefficient
        Z_max: (N,) array, max platform capacity per station
        TS: (N,K) array of sampling-period lengths; defaults to all-ones
        """
        self.N, self.K = N, K
        self.PI = np.asarray(PI, dtype=float)
        self.PO = np.asarray(PO, dtype=float)
        self.C = C
        self.theta = theta
        self.Z_max = np.asarray(Z_max, dtype=float)
        self.TS = np.ones((N, K)) if TS is None else np.asarray(TS, dtype=float)

        assert self.PI.shape == (N, K)
        assert self.PO.shape == (N, K)
        assert self.Z_max.shape == (N,)

    def simulate(self, PA):
        """
        Given a candidate boarding-allocation matrix PA (N,K) -- the decision
        variable the PSO searches over -- simulate the flow-transfer process
        train-by-train, station-by-station, and return:
          J        : line-layer objective (Eq. 12), to MINIMIZE
          viol     : dict of constraint violation magnitudes (0 if satisfied)
        """
        PA = np.asarray(PA, dtype=float)
        N, K = self.N, self.K

        PT = np.zeros((N, K))   # onboard count (Eq. 6)
        RC = np.zeros((N, K))   # remaining capacity (Eq. 8)
        DET = np.zeros((N, K))  # stranded passengers (Eq. 7)
        v = np.zeros((N, K))    # retention coefficient (Eq. 9)

        for k in range(K):
            for n in range(N):
                pt_prev = PT[n - 1, k] if n > 0 else 0.0
                PT[n, k] = pt_prev + PA[n, k] - self.PO[n, k]
                RC[n, k] = self.C * self.theta - PT[n, k]

                det_prev = DET[n, k - 1] if k > 0 else 0.0
                DET[n, k] = self.PI[n, k] - PA[n, k] + det_prev
                v[n, k] = 1.0 if self.PI[n, k] > PA[n, k] else 0.0

        J = float(np.sum(v * DET * self.TS))

        # --- constraint violations (Eq. 13-15), summed as non-negative penalties ---
        viol = {}

        # Eq 13: PT_n^k <= C*theta  (train never over capacity)
        over_capacity = np.maximum(PT - self.C * self.theta, 0.0)
        viol["train_capacity"] = float(np.sum(over_capacity))

        # Eq 14: total boarding across the line <= N*K*C*theta
        total_cap = self.N * self.K * self.C * self.theta
        viol["total_capacity"] = float(max(np.sum(PA) - total_cap, 0.0))

        # Eq 15: platform crowding constraint (v_n^{k-1} term folded in)
        v_prev = np.zeros((N, K))
        v_prev[:, 1:] = v[:, :-1]
        det_prev_full = np.zeros((N, K))
        det_prev_full[:, 1:] = DET[:, :-1]
        platform_load = self.PI + self.PO + v_prev * det_prev_full
        over_platform = np.maximum(platform_load - self.Z_max[:, None], 0.0)
        viol["platform_capacity"] = float(np.sum(over_platform))

        # PA must be non-negative and cannot exceed demand (sanity bound,
        # not explicit in the paper but implied: you can't board more than
        # the number of people present)
        neg = np.maximum(-PA, 0.0)
        over_demand = np.maximum(PA - self.PI, 0.0)
        viol["bounds"] = float(np.sum(neg) + np.sum(over_demand))

        return J, viol, {"PT": PT, "RC": RC, "DET": DET, "v": v}
