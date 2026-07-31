# Metro Passenger Inflow Control — Replication Project

Replication of the methodology in:

> Zhou, H., Liu, Y., Zhao, Y. (2020). "Passenger inflow control with hierarchical
> coordination for overloaded metro lines." *IET Intelligent Transport Systems*,
> 14(11), 1418–1425. https://doi.org/10.1049/iet-its.2019.0731

## Status: Work in progress — toy-scale validation only

This is **not** a full-scale reproduction of the paper yet. What exists here is a
verified, working implementation of a *subset* of the paper's model, tested on a
small synthetic case. See "What's implemented" below before assuming any result
matches the paper's actual Tables 1 and 2.

## The problem

During peak hours, uncoordinated station-by-station crowd control on a metro line
can leave the line worse off overall — a station may admit passengers without
regard for capacity already used further down the line. The paper proposes a
hierarchical (line / station / ticket-gate) coordinated control model, formulated
as a Linear Program and solved with a penalty-function Particle Swarm Optimisation
(PSO) algorithm, to minimize total passenger stranding across the whole line.

## What's implemented

| Component | Paper reference | Status |
|---|---|---|
| Passenger flow-transfer recursion | Eq. 6–9 | ✅ Implemented |
| Line-layer objective function | Eq. 12 | ✅ Implemented |
| Train capacity constraint | Eq. 13–14 | ✅ Implemented |
| Platform capacity constraint | Eq. 15 | ✅ Implemented |
| Interval passenger-transfer constraint | Eq. 18–20 | ❌ Not yet implemented |
| Station-layer multi-objective | Section 3.2 | ❌ Not yet implemented |
| Penalty-function PSO (single-objective) | Section 4.1.1 | ✅ Implemented |
| Minimax multi-objective fitness | Section 4.1.2 | ❌ Not yet implemented |
| Roulette-wheel global-best selection | Section 4.1.3 | ❌ Not yet implemented |

## Files

- `flow_model.py` — simulates passenger boarding/alighting/stranding along the
  line for a given candidate allocation, and checks constraint violations.
- `pso_solver.py` — penalty-function PSO solver that searches for a low-stranding,
  feasible allocation.
- `run_demo.py` — small synthetic test case (4 stations, 5 trains) with sanity
  assertions. Run this first to confirm the code works before trusting anything
  built on top of it.

## Running it

```bash
pip install -r requirements.txt
python run_demo.py
```

Expected output: a no-control baseline objective, a PSO-optimised objective that
is strictly lower, zero constraint violations at the PSO solution, and a
convergence log showing steady improvement across iterations. If any of the
assertions in `run_demo.py` fail, **do not treat the code as working** — fix the
failure before using its output anywhere else, including the report.

## Data and known limitations

The paper's dataset (Beijing Metro Line 5, July 2013 AFC records) is proprietary
and not publicly available. Current results use synthetic placeholder data for
demand, train capacity, and platform capacity — **not** the paper's real numbers.
Real-scale validation requires:

1. Digitising demand from the paper's Figure 6 (inbound flow by station/period).
2. Scaling the model to the paper's full case: 12 stations, 15 trains.
3. Implementing the interval transfer constraint and station-layer objective
   (see table above).
4. Comparing resulting flow-control percentages, at the pattern level, against
   the paper's Tables 1 and 2 — exact numerical match is not expected given the
   data substitution above.

## Team

[Add team member names here]

## Course

[Add course name/code here]
