"""
Farmer's problem demo: Progressive Hedging vs Sample Average Approximation.

Run with:
    python examples/farmer/run.py

Requires:
    - ipopt  (for PH augmented sub-problems with quadratic penalty)
    - glpk   (for SAA extensive form — a pure LP)

Install solvers:
    conda install -c conda-forge ipopt glpk
    # or
    pip install idaes-pse && idaes get-extensions

Expected output (approximate):
    PH consensus: wheat=170, corn=80, beets=250 acres
    PH expected cost: -$108,390
    SAA expected cost: -$108,390
"""

from __future__ import annotations

import logging
import sys

import numpy as np

# Make sure the package root is on the path when running directly
sys.path.insert(0, str(__file__.rsplit("examples", 1)[0]))

from examples.farmer.model import (
    FIRST_STAGE_VARS,
    PROBABILITIES,
    SCENARIOS,
    build_farmer_extensive_form,
    build_scenario_model,
)
from ph.solver import ProgressiveHedging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# PH scenario callables
# ---------------------------------------------------------------------------


def make_scenario_fn(scenario_id: str, ph_solver: str = "ipopt"):
    """Return a PH-compatible callable for one farmer scenario."""

    def fn(w, x_bar, rho):
        return build_scenario_model(
            scenario_id,
            w=w,
            x_bar=x_bar,
            rho=rho,
            solver=ph_solver if (w is not None) else "glpk",
        )

    fn.__name__ = f"farmer_{scenario_id}"
    return fn


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def run_ph(rho: float = 1.0, max_iter: int = 200, tol: float = 1e-4) -> None:
    print("\n" + "=" * 60)
    print("  Progressive Hedging — Farmer's Problem")
    print("=" * 60)

    scenario_ids = list(SCENARIOS.keys())
    probabilities = [PROBABILITIES[s] for s in scenario_ids]
    scenarios = [make_scenario_fn(s) for s in scenario_ids]

    ph = ProgressiveHedging(
        scenarios=scenarios,
        probabilities=probabilities,
        rho=rho,
        max_iter=max_iter,
        tol=tol,
    )
    result = ph.solve()

    print(f"\n  Converged: {result.converged}  ({result.iterations} iterations)")
    print("\n  Consensus first-stage allocation:")
    for crop, acres in zip(FIRST_STAGE_VARS, result.consensus_x):
        print(f"    {crop:<8s}: {acres:7.1f} acres")
    print(f"\n  Expected cost (PH): ${result.objective_value:,.0f}")

    print("\n  Convergence history (primal residual per iteration):")
    for i, res in enumerate(result.convergence_history, start=1):
        bar = "#" * int(40 * res / max(result.convergence_history))
        print(f"    iter {i:3d} | {res:.4e} | {bar}")

    return result


def run_saa() -> None:
    print("\n" + "=" * 60)
    print("  Sample Average Approximation — Farmer's Problem (extensive form)")
    print("=" * 60)

    from pyomo.environ import value

    model, get_first_stage = build_farmer_extensive_form(solver="glpk")
    x = get_first_stage()
    obj = float(value(model.obj))

    print("\n  Optimal first-stage allocation (SAA):")
    for crop, acres in zip(FIRST_STAGE_VARS, x):
        print(f"    {crop:<8s}: {acres:7.1f} acres")
    print(f"\n  Expected cost (SAA): ${obj:,.0f}")

    return x, obj


def main():
    ph_result = run_ph(rho=1.0, max_iter=200, tol=1e-4)
    saa_x, saa_obj = run_saa()

    print("\n" + "=" * 60)
    print("  Comparison")
    print("=" * 60)
    print(f"  {'Method':<6s}  {'wheat':>8s}  {'corn':>8s}  {'beets':>8s}  {'E[cost]':>12s}")
    print(f"  {'PH':<6s}  {ph_result.consensus_x[0]:>8.1f}  "
          f"{ph_result.consensus_x[1]:>8.1f}  "
          f"{ph_result.consensus_x[2]:>8.1f}  "
          f"${ph_result.objective_value:>11,.0f}")
    print(f"  {'SAA':<6s}  {saa_x[0]:>8.1f}  {saa_x[1]:>8.1f}  {saa_x[2]:>8.1f}  "
          f"${saa_obj:>11,.0f}")
    print()


if __name__ == "__main__":
    main()
