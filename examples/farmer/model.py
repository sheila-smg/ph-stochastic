"""
Farmer's stochastic programming problem — Pyomo model factory.

This is the canonical benchmark for two-stage stochastic programming,
introduced by Birge & Louveaux (1997) and widely used to illustrate
Progressive Hedging.

Problem description
-------------------
A farmer has 500 acres and must decide in spring how many acres to devote
to wheat, corn, and sugar beets before knowing the summer yield.  Three
equally-likely scenarios describe weather outcomes (bad, average, good).

First stage:  plant  x = [x_w, x_c, x_b]  (acres per crop)
              subject to  x_w + x_c + x_b ≤ 500,  x ≥ 0.

Second stage (per scenario):
  Yield factors: bad = 0.8×, average = 1.0×, good = 1.2×.
  Mean yields: wheat 2.5 t/acre, corn 3 t/acre, beets 20 t/acre.

  Variables:
    w_w, w_c        — purchase wheat / corn (at higher price) if yield is low
    s_w, s_c        — sell surplus wheat / corn
    s_b1, s_b2      — sell beets below / above quota (6 000 t)

  Balance constraints:
    yield_w + w_w − s_w ≥ 200  (wheat feed requirement)
    yield_c + w_c − s_c ≥ 240  (corn feed requirement)
    s_b1 + s_b2 = yield_b,  s_b1 ≤ 6 000

  Objective (minimise total cost):
    planting: 150 x_w + 230 x_c + 260 x_b
    purchase: 238 w_w + 210 w_c
    revenue:  −170 s_w − 150 s_c − 36 s_b1 − 10 s_b2

Known optimal:
    x* ≈ [170, 80, 250] acres,  E[cost] ≈ −$108 390 (net profit).

References
----------
Birge, J.R. & Louveaux, F. (1997).  Introduction to Stochastic Programming.
    Springer, New York.  (Example 1.1, Chapter 1.)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from pyomo.environ import (
    ConcreteModel,
    Constraint,
    Expression,
    NonNegativeReals,
    Objective,
    SolverFactory,
    Var,
    minimize,
    value,
)

# ---------------------------------------------------------------------------
# Problem data
# ---------------------------------------------------------------------------

TOTAL_LAND = 500.0  # acres

PLANTING_COST = {"wheat": 150.0, "corn": 230.0, "beets": 260.0}  # $/acre
MEAN_YIELD = {"wheat": 2.5, "corn": 3.0, "beets": 20.0}          # t/acre
PURCHASE_PRICE = {"wheat": 238.0, "corn": 210.0}                  # $/t
SELL_PRICE = {"wheat": 170.0, "corn": 150.0}                      # $/t
BEET_QUOTA_PRICE = 36.0    # $/t  (below quota)
BEET_EXCESS_PRICE = 10.0   # $/t  (above quota)
BEET_QUOTA = 6_000.0       # t
WHEAT_REQUIREMENT = 200.0  # t (feed)
CORN_REQUIREMENT = 240.0   # t (feed)

SCENARIOS: Dict[str, float] = {
    "bad":     0.8,
    "average": 1.0,
    "good":    1.2,
}
PROBABILITIES: Dict[str, float] = {k: 1.0 / 3.0 for k in SCENARIOS}

# Order used for the first-stage variable vector
FIRST_STAGE_VARS = ["wheat", "corn", "beets"]


# ---------------------------------------------------------------------------
# Scenario sub-problem builder (used by ProgressiveHedging)
# ---------------------------------------------------------------------------


def build_scenario_model(
    scenario_id: str,
    w: Optional[np.ndarray] = None,
    x_bar: Optional[np.ndarray] = None,
    rho: float = 0.0,
    solver: str = "ipopt",
) -> Tuple[np.ndarray, float]:
    """Build and solve one scenario sub-problem, optionally with PH augmentation.

    This is the callable interface consumed by
    :class:`ph.solver.ProgressiveHedging`.

    When *w* and *x_bar* are ``None`` the function solves the plain
    (unaugmented) scenario sub-problem.  Otherwise the PH penalty

        w · x + (ρ/2) · ‖x − x̄‖²

    is added to the first-stage objective.

    Parameters
    ----------
    scenario_id : str
        One of ``"bad"``, ``"average"``, or ``"good"``.
    w : np.ndarray of shape (3,) or None
        Lagrange multipliers for ``[wheat, corn, beets]``.
    x_bar : np.ndarray of shape (3,) or None
        Current consensus estimate ``[x̄_w, x̄_c, x̄_b]``.
    rho : float
        PH penalty parameter.
    solver : str
        Pyomo solver name.  Defaults to ``"ipopt"`` (needed for quadratic
        penalty; ``"glpk"`` works for the cold-start LP).

    Returns
    -------
    x : np.ndarray of shape (3,)
        Optimal first-stage allocation ``[x_wheat, x_corn, x_beets]``.
    obj : float
        Un-augmented objective value (planting cost + second-stage net cost).
    """
    yield_factor = SCENARIOS[scenario_id]
    augmented = w is not None and x_bar is not None

    model = ConcreteModel(name=f"farmer_{scenario_id}")

    # ---- First-stage variables ------------------------------------------
    model.x_wheat = Var(within=NonNegativeReals)
    model.x_corn = Var(within=NonNegativeReals)
    model.x_beets = Var(within=NonNegativeReals)

    # ---- Second-stage variables -----------------------------------------
    model.w_wheat = Var(within=NonNegativeReals)   # purchase wheat
    model.w_corn = Var(within=NonNegativeReals)    # purchase corn
    model.s_wheat = Var(within=NonNegativeReals)   # sell wheat
    model.s_corn = Var(within=NonNegativeReals)    # sell corn
    model.s_beets1 = Var(within=NonNegativeReals)  # sell beets (≤ quota)
    model.s_beets2 = Var(within=NonNegativeReals)  # sell beets (> quota)

    # ---- Constraints ----------------------------------------------------
    model.land = Constraint(
        expr=model.x_wheat + model.x_corn + model.x_beets <= TOTAL_LAND
    )

    yield_w = yield_factor * MEAN_YIELD["wheat"] * model.x_wheat
    yield_c = yield_factor * MEAN_YIELD["corn"] * model.x_corn
    yield_b = yield_factor * MEAN_YIELD["beets"] * model.x_beets

    model.wheat_balance = Constraint(
        expr=yield_w + model.w_wheat - model.s_wheat >= WHEAT_REQUIREMENT
    )
    model.corn_balance = Constraint(
        expr=yield_c + model.w_corn - model.s_corn >= CORN_REQUIREMENT
    )
    model.beet_balance = Constraint(
        expr=model.s_beets1 + model.s_beets2 == yield_b
    )
    model.beet_quota = Constraint(expr=model.s_beets1 <= BEET_QUOTA)

    # ---- Un-augmented objective -----------------------------------------
    planting_cost = (
        PLANTING_COST["wheat"] * model.x_wheat
        + PLANTING_COST["corn"] * model.x_corn
        + PLANTING_COST["beets"] * model.x_beets
    )
    second_stage_cost = (
        PURCHASE_PRICE["wheat"] * model.w_wheat
        + PURCHASE_PRICE["corn"] * model.w_corn
        - SELL_PRICE["wheat"] * model.s_wheat
        - SELL_PRICE["corn"] * model.s_corn
        - BEET_QUOTA_PRICE * model.s_beets1
        - BEET_EXCESS_PRICE * model.s_beets2
    )
    model.base_obj = Expression(expr=planting_cost + second_stage_cost)

    # ---- PH penalty term ------------------------------------------------
    if augmented:
        ph_linear = (
            w[0] * model.x_wheat
            + w[1] * model.x_corn
            + w[2] * model.x_beets
        )
        ph_quadratic = (rho / 2.0) * (
            (model.x_wheat - x_bar[0]) ** 2
            + (model.x_corn - x_bar[1]) ** 2
            + (model.x_beets - x_bar[2]) ** 2
        )
        model.obj = Objective(
            expr=model.base_obj + ph_linear + ph_quadratic,
            sense=minimize,
        )
    else:
        model.obj = Objective(expr=model.base_obj, sense=minimize)

    # ---- Solve ----------------------------------------------------------
    opt = SolverFactory(solver)
    opt.solve(model, tee=False)

    x = np.array([
        value(model.x_wheat),
        value(model.x_corn),
        value(model.x_beets),
    ])
    obj = float(value(model.base_obj))

    return x, obj


# ---------------------------------------------------------------------------
# Extensive-form builder (used by SAA)
# ---------------------------------------------------------------------------


def build_farmer_extensive_form(
    solver: str = "glpk",
) -> Tuple[ConcreteModel, callable]:
    """Build the extensive form of the farmer's problem for SAA.

    The extensive form solves all three scenarios simultaneously with
    shared first-stage variables, minimising expected cost.

    Parameters
    ----------
    solver : str
        Pyomo solver name.

    Returns
    -------
    model : ConcreteModel
        Pyomo model (solved).
    get_first_stage : callable
        Zero-argument function that returns the optimal
        ``[x_wheat, x_corn, x_beets]`` as a numpy array.
    """
    model = ConcreteModel(name="farmer_extensive")

    # Shared first-stage variables
    model.x_wheat = Var(within=NonNegativeReals)
    model.x_corn = Var(within=NonNegativeReals)
    model.x_beets = Var(within=NonNegativeReals)

    model.land = Constraint(
        expr=model.x_wheat + model.x_corn + model.x_beets <= TOTAL_LAND
    )

    total_cost_expr = (
        PLANTING_COST["wheat"] * model.x_wheat
        + PLANTING_COST["corn"] * model.x_corn
        + PLANTING_COST["beets"] * model.x_beets
    )

    # Per-scenario second-stage variables and expected second-stage cost
    for s_id, yield_factor in SCENARIOS.items():
        prob = PROBABILITIES[s_id]

        w_w = Var(within=NonNegativeReals)
        w_c = Var(within=NonNegativeReals)
        s_w = Var(within=NonNegativeReals)
        s_c = Var(within=NonNegativeReals)
        s_b1 = Var(within=NonNegativeReals)
        s_b2 = Var(within=NonNegativeReals)

        setattr(model, f"w_wheat_{s_id}", w_w)
        setattr(model, f"w_corn_{s_id}", w_c)
        setattr(model, f"s_wheat_{s_id}", s_w)
        setattr(model, f"s_corn_{s_id}", s_c)
        setattr(model, f"s_beets1_{s_id}", s_b1)
        setattr(model, f"s_beets2_{s_id}", s_b2)

        yield_w = yield_factor * MEAN_YIELD["wheat"] * model.x_wheat
        yield_c = yield_factor * MEAN_YIELD["corn"] * model.x_corn
        yield_b = yield_factor * MEAN_YIELD["beets"] * model.x_beets

        setattr(model, f"wheat_bal_{s_id}",
                Constraint(expr=yield_w + w_w - s_w >= WHEAT_REQUIREMENT))
        setattr(model, f"corn_bal_{s_id}",
                Constraint(expr=yield_c + w_c - s_c >= CORN_REQUIREMENT))
        setattr(model, f"beet_bal_{s_id}",
                Constraint(expr=s_b1 + s_b2 == yield_b))
        setattr(model, f"beet_quota_{s_id}",
                Constraint(expr=s_b1 <= BEET_QUOTA))

        scenario_cost = (
            PURCHASE_PRICE["wheat"] * w_w
            + PURCHASE_PRICE["corn"] * w_c
            - SELL_PRICE["wheat"] * s_w
            - SELL_PRICE["corn"] * s_c
            - BEET_QUOTA_PRICE * s_b1
            - BEET_EXCESS_PRICE * s_b2
        )
        total_cost_expr = total_cost_expr + prob * scenario_cost

    model.obj = Objective(expr=total_cost_expr, sense=minimize)

    opt = SolverFactory(solver)
    opt.solve(model, tee=False)

    def get_first_stage():
        return np.array([
            value(model.x_wheat),
            value(model.x_corn),
            value(model.x_beets),
        ])

    return model, get_first_stage
