"""
Tests for ph.solver.ProgressiveHedging.

These tests use *analytical* scenario functions that do not require any
external LP/QP solver, so the test suite runs anywhere.

The analytical scenario functions solve the augmented sub-problems in
closed form by differentiating the Lagrangian.
"""

from __future__ import annotations

import numpy as np
import pytest

from ph.solver import PHResult, ProgressiveHedging


# ---------------------------------------------------------------------------
# Analytical scenario helpers
# ---------------------------------------------------------------------------


def _make_quadratic_scenario(c: float, lb: float = 0.0):
    """Scenario for  min c·x + w·x + (ρ/2)·(x − x̄)²,  x ≥ lb.

    Closed-form unconstrained minimiser:
        x* = x̄ − (c + w) / ρ   (projected to x ≥ lb)
    """

    def fn(w, x_bar, rho):
        c_vec = np.array([c])
        if w is None:
            # Cold start: unconstrained minimum of c·x is at lb (lb ≥ 0)
            x = np.array([max(lb, 0.0)])
            obj = c * x[0]
        else:
            x_unconstrained = x_bar - (c_vec + w) / rho
            x = np.maximum(x_unconstrained, lb)
            obj = c * x[0]
        return x, float(obj)

    return fn


def _make_linear_scenario(costs: np.ndarray, lb: np.ndarray):
    """Multi-variable scenario  min costs·x + w·x + (ρ/2)·‖x − x̄‖²,  x ≥ lb."""

    def fn(w, x_bar, rho):
        if w is None:
            x = lb.copy()
            obj = float(costs @ x)
        else:
            x_unconstrained = x_bar - (costs + w) / rho
            x = np.maximum(x_unconstrained, lb)
            obj = float(costs @ x)
        return x, obj

    return fn


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestProgressiveHedging:

    def test_identical_scenarios_converge_immediately(self):
        """When all scenarios are identical, cold start is already consensus."""
        scenarios = [_make_quadratic_scenario(1.0, lb=1.0) for _ in range(3)]
        probabilities = [1 / 3, 1 / 3, 1 / 3]

        ph = ProgressiveHedging(scenarios, probabilities, rho=10.0, tol=1e-4)
        result = ph.solve()

        assert result.converged
        assert np.isclose(result.consensus_x[0], 1.0, atol=1e-3)
        # Objective: c·x with c=1, x=1 for all scenarios
        assert np.isclose(result.objective_value, 1.0, atol=1e-3)

    def test_two_scenarios_binding_lb(self):
        """Both scenarios have the same cost and same lower bound: trivially convergent."""
        # Scenario 0: c=1, lb=3  → x≥3 at cold start
        # Scenario 1: c=1, lb=3  → x≥3 at cold start
        # Cold start already satisfies consensus; should converge in 1 iteration.
        s0 = _make_quadratic_scenario(1.0, lb=3.0)
        s1 = _make_quadratic_scenario(1.0, lb=3.0)

        ph = ProgressiveHedging(
            [s0, s1], [0.5, 0.5], rho=10.0, max_iter=100, tol=1e-4
        )
        result = ph.solve()

        assert result.converged
        assert np.isclose(result.consensus_x[0], 3.0, atol=1e-3)

    def test_convergence_history_decreasing(self):
        """Primal residual should generally decrease across iterations."""
        scenarios = [_make_quadratic_scenario(c, lb=0.0) for c in [1.0, 2.0, 3.0]]
        probabilities = [1 / 3, 1 / 3, 1 / 3]

        ph = ProgressiveHedging(scenarios, probabilities, rho=5.0, max_iter=200, tol=1e-6)
        result = ph.solve()

        hist = result.convergence_history
        assert len(hist) > 0
        # First entry should be the largest (not strictly always, but for well-behaved problems)
        assert hist[-1] < hist[0] + 1e-6  # residual decreased overall

    def test_multivariable_convergence(self):
        """PH converges for a 3-variable problem with different lower bounds."""
        lb = np.array([10.0, 5.0, 20.0])
        costs = np.array([1.0, 2.0, 3.0])

        # Two scenarios with the same costs but different lower bounds
        s0 = _make_linear_scenario(costs, lb)
        s1 = _make_linear_scenario(costs, lb * 0.5)

        ph = ProgressiveHedging([s0, s1], [0.5, 0.5], rho=20.0, max_iter=300, tol=1e-4)
        result = ph.solve()

        assert result.converged
        assert len(result.consensus_x) == 3
        # Consensus must be at least lb (the harder lower bound applies)
        assert np.all(result.consensus_x >= lb - 1e-2)

    def test_invalid_probabilities_raise(self):
        """Invalid probability inputs should raise ValueError."""
        s = _make_quadratic_scenario(1.0)

        with pytest.raises(ValueError, match="sum to 1"):
            ProgressiveHedging([s, s], [0.3, 0.3], rho=1.0)

        with pytest.raises(ValueError, match="non-negative"):
            ProgressiveHedging([s, s], [1.5, -0.5], rho=1.0)

        with pytest.raises(ValueError, match="match"):
            ProgressiveHedging([s, s, s], [0.5, 0.5], rho=1.0)

    def test_invalid_rho_raises(self):
        s = _make_quadratic_scenario(1.0)
        with pytest.raises(ValueError, match="positive"):
            ProgressiveHedging([s], [1.0], rho=-1.0)

    def test_ph_result_fields(self):
        """PHResult should have all expected fields."""
        s = _make_quadratic_scenario(1.0, lb=5.0)
        ph = ProgressiveHedging([s], [1.0], rho=1.0)
        result = ph.solve()

        assert isinstance(result, PHResult)
        assert isinstance(result.consensus_x, np.ndarray)
        assert isinstance(result.objective_value, float)
        assert isinstance(result.converged, bool)
        assert isinstance(result.iterations, int)
        assert isinstance(result.convergence_history, list)
        assert result.iterations == len(result.convergence_history)

    def test_single_scenario(self):
        """Single scenario (trivial case) should converge in one iteration."""
        s = _make_quadratic_scenario(2.0, lb=3.0)
        ph = ProgressiveHedging([s], [1.0], rho=10.0, tol=1e-4)
        result = ph.solve()

        assert result.converged
        assert np.isclose(result.consensus_x[0], 3.0, atol=1e-3)
