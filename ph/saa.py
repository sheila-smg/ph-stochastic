"""
Sample Average Approximation (SAA) utilities.

SAA approximates a stochastic program by replacing the expectation with a
sample average over a finite set of scenarios.  The resulting deterministic
*extensive form* is solved directly (all scenarios and all stages in one LP/MIP),
giving an upper bound on the true stochastic optimum that tightens as the
number of scenarios grows.

Contrast with :class:`ph.solver.ProgressiveHedging`, which solves the same
problem by scenario decomposition.  SAA is exact for a given scenario set but
scales quadratically in the number of scenarios; PH scales linearly.

Contents
--------
* :func:`utils_lists_dates` — generic date/stage timeline builder
  (re-exported from :mod:`ph.utils`).
* :func:`scenario_forward_prices` — forward-price matrix builder for
  multi-maturity, multi-stage problems.
* :class:`ExtensiveFormResult` — typed result container.
* :func:`sample_average_approximation` — solve a scenario set as an extensive
  form Pyomo model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ph.utils import utils_lists_dates  # re-export convenience

log = logging.getLogger(__name__)

__all__ = [
    "utils_lists_dates",
    "scenario_forward_prices",
    "ExtensiveFormResult",
    "sample_average_approximation",
]


# ---------------------------------------------------------------------------
# Forward-price helpers (generic, domain-independent)
# ---------------------------------------------------------------------------


def scenario_forward_prices(
    n_decisions: int,
    n_days: int,
    list_stages: List,
    dict_date_index: Dict,
    list_start_dates: List,
    scenario_number: int,
    matrix_mean_scenarios_forward: np.ndarray,
) -> np.ndarray:
    """Build the forward-price matrix for a single scenario.

    Fills a ``(n_decisions, n_days)`` matrix where entry ``[stage, day]``
    is the forward price observable at *stage* for delivery on *day*, using
    the scenario's representative forward curve.

    Parameters
    ----------
    n_decisions : int
        Number of decision stages.
    n_days : int
        Number of simulation days.
    list_stages : list
        Decision-stage dates (output of :func:`utils_lists_dates`).
    dict_date_index : dict
        Date→index mapping (output of :func:`utils_lists_dates`).
    list_start_dates : list
        Maturity-change boundary dates (output of :func:`utils_lists_dates`).
    scenario_number : int
        Row index into *matrix_mean_scenarios_forward*.
    matrix_mean_scenarios_forward : np.ndarray,
            shape (n_scenarios, n_days_total, n_maturities)
        Representative forward curves for each scenario.

    Returns
    -------
    matrix_forward_prices : np.ndarray, shape (n_decisions, n_days)
    """
    n_maturities = matrix_mean_scenarios_forward.shape[2]
    matrix_forward_prices = np.zeros((n_decisions, n_days))

    for i, stage_date in enumerate(list_stages):
        stage_idx = dict_date_index[stage_date]
        for j in range(n_maturities - i - 1):
            col_start = dict_date_index[list_start_dates[j + i + 1]]
            col_end = dict_date_index[list_start_dates[j + i + 2]]
            matrix_forward_prices[i, col_start:col_end] = (
                matrix_mean_scenarios_forward[scenario_number, stage_idx, j]
            )

    return matrix_forward_prices


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class ExtensiveFormResult:
    """Result of an SAA extensive-form solve.

    Attributes
    ----------
    objective_value : float
        Optimal extensive-form objective (expected cost/revenue).
    first_stage_x : np.ndarray
        Optimal first-stage variable values.
    solver_status : str
        Solver termination status string.
    """

    objective_value: float
    first_stage_x: np.ndarray
    solver_status: str = "ok"


# ---------------------------------------------------------------------------
# Generic SAA driver
# ---------------------------------------------------------------------------


def sample_average_approximation(
    build_extensive_form: Callable,
    solver: str = "glpk",
) -> ExtensiveFormResult:
    """Solve a stochastic program via Sample Average Approximation.

    This driver accepts a *factory function* that builds a Pyomo
    ``ConcreteModel`` representing the full extensive form — i.e. all
    scenarios combined with non-anticipativity constraints — and solves it.

    The separation of model-building from solving keeps this function
    generic and reusable across problem types.

    Parameters
    ----------
    build_extensive_form : callable() -> (ConcreteModel, first_stage_vars)
        A zero-argument callable that returns:

        * A Pyomo ``ConcreteModel`` with a single ``Objective``.
        * A dict or array of first-stage variable values **after** the model
          has been solved (the function is responsible for solving or may
          return an un-solved model; in the latter case the driver calls
          the solver here).

    solver : str, optional
        Pyomo solver name (default: ``"glpk"``).  Use ``"ipopt"`` for
        problems with quadratic constraints.

    Returns
    -------
    ExtensiveFormResult

    Examples
    --------
    >>> from examples.farmer.model import build_farmer_extensive_form
    >>> result = sample_average_approximation(build_farmer_extensive_form)
    >>> print(f"SAA objective: {result.objective_value:.2f}")
    """
    from pyomo.environ import SolverFactory, value

    model, get_first_stage = build_extensive_form()

    opt = SolverFactory(solver)
    solver_result = opt.solve(model, tee=False)
    status = str(solver_result.solver.termination_condition)

    obj_val = float(value(model.component("obj") or list(model.component_objects())[0]))
    x = np.asarray(get_first_stage(), dtype=float)

    return ExtensiveFormResult(
        objective_value=obj_val,
        first_stage_x=x,
        solver_status=status,
    )
