"""
Progressive Hedging (PH) algorithm — implemented from scratch.

Reference:
    Rockafellar, R.T. & Wets, R. J.-B. (1991).
    Scenarios and Policy Aggregation in Optimization Under Uncertainty.
    Mathematics of Operations Research, 16(1), 119–147.

Algorithm summary
-----------------
Given a two-stage stochastic program

    min  Σ_s p_s · f_s(x, y_s)
    s.t. x ∈ X                        (first-stage, non-anticipative)
         (x, y_s) ∈ C_s  for all s   (second-stage per scenario)

PH solves by scenario decomposition with an augmented Lagrangian:

    (0) Cold start: solve each sub-problem independently (w_s = 0).
    (1) Compute consensus  x̄ = Σ_s p_s · x_s.
    For k = 1, 2, ...:
        (a) Update multipliers:  w_s ← w_s + ρ · (x_s − x̄)
        (b) Solve augmented sub-problems:
                min  f_s(x_s, y_s) + w_s · x_s + (ρ/2) · ‖x_s − x̄‖²
        (c) Recompute consensus x̄.
        (d) Check convergence:  max_s ‖x_s − x̄‖ < tol.
"""

import logging
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class PHResult:
    """Container for Progressive Hedging results.

    Attributes
    ----------
    consensus_x : np.ndarray
        Probability-weighted consensus of first-stage variable values.
    objective_value : float
        Expected (probability-weighted) objective value at convergence.
    converged : bool
        Whether the primal residual tolerance was met.
    iterations : int
        Number of PH iterations performed.
    convergence_history : list of float
        Maximum primal residual max_s ‖x_s − x̄‖ recorded after each iteration.
    """

    consensus_x: np.ndarray
    objective_value: float
    converged: bool
    iterations: int
    convergence_history: List[float] = field(default_factory=list)


# Type alias: a scenario callable.
#   Signature:  fn(w, x_bar, rho) -> (x, obj)
#   - w      : np.ndarray | None   — current Lagrange multipliers
#   - x_bar  : np.ndarray | None   — current consensus estimate
#   - rho    : float               — penalty parameter
#   During the cold start (iteration 0) w and x_bar are None; the function
#   should solve the original unaugmented sub-problem and return x and obj.
ScenarioFn = Callable[
    [Optional[np.ndarray], Optional[np.ndarray], float],
    Tuple[np.ndarray, float],
]


class ProgressiveHedging:
    """
    Progressive Hedging stochastic optimizer (Rockafellar & Wets, 1991).

    Solves two-stage stochastic programs by decomposing across scenarios and
    iteratively driving solutions toward a non-anticipative consensus via an
    augmented Lagrangian penalty.

    Parameters
    ----------
    scenarios : list of callable
        One callable per scenario.  Each callable has the signature::

            fn(w: np.ndarray | None, x_bar: np.ndarray | None, rho: float)
                -> (x: np.ndarray, obj: float)

        *w* and *x_bar* are ``None`` during the cold-start solve (iteration 0),
        signalling that the unaugmented sub-problem should be solved.  From
        iteration 1 onward they carry the current Lagrange multipliers and
        consensus estimate respectively.

        *x* must be a 1-D array of **first-stage** variable values (same length
        for all scenarios).  *obj* is the **un-augmented** scenario objective
        value (used to compute the expected objective at convergence).

    probabilities : array-like of float
        Scenario probabilities.  Must be non-negative and sum to 1.

    rho : float
        Augmented Lagrangian penalty parameter.  Controls the trade-off between
        convergence speed and solution quality.  A common heuristic is to set
        ρ ≈ 1 – 10 times the expected magnitude of the objective per unit of x.

    max_iter : int, optional
        Maximum number of PH iterations (default: 100).

    tol : float, optional
        Convergence tolerance.  Stops when max_s ‖x_s − x̄‖ < *tol*
        (default: 1e-4).

    Examples
    --------
    >>> ph = ProgressiveHedging(scenarios, probabilities, rho=1.0)
    >>> result = ph.solve()
    >>> print(result.consensus_x, result.objective_value)
    """

    def __init__(
        self,
        scenarios: List[ScenarioFn],
        probabilities: List[float],
        rho: float,
        max_iter: int = 100,
        tol: float = 1e-4,
    ) -> None:
        self.scenarios = scenarios
        self.probabilities = np.asarray(probabilities, dtype=float)
        self.rho = rho
        self.max_iter = max_iter
        self.tol = tol

        self._validate()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def solve(self) -> PHResult:
        """Run the Progressive Hedging algorithm.

        Returns
        -------
        PHResult
            See :class:`PHResult` for field descriptions.
        """
        n_s = len(self.scenarios)

        # ----------------------------------------------------------------
        # Step 0 — Cold start: solve un-augmented sub-problems
        # ----------------------------------------------------------------
        log.info("PH cold start: solving un-augmented sub-problems (%d scenarios).", n_s)
        x_s: List[np.ndarray] = []
        obj_s: List[float] = []

        for s, fn in enumerate(self.scenarios):
            x, obj = fn(None, None, self.rho)
            x_s.append(np.asarray(x, dtype=float))
            obj_s.append(float(obj))
            log.debug("  Scenario %d: x=%s  obj=%.6f", s, x_s[-1], obj_s[-1])

        n_vars = x_s[0].shape[0]

        # ----------------------------------------------------------------
        # Step 1 — Initial consensus  x̄ = Σ_s p_s · x_s
        # ----------------------------------------------------------------
        x_bar = self._consensus(x_s)
        log.info("Initial consensus x̄ = %s", np.round(x_bar, 4))

        # Lagrange multipliers, one vector per scenario, initialised to 0
        w_s: List[np.ndarray] = [np.zeros(n_vars) for _ in range(n_s)]

        convergence_history: List[float] = []
        converged = False

        # ----------------------------------------------------------------
        # Steps 2 – 4: PH iteration loop
        # ----------------------------------------------------------------
        for iteration in range(1, self.max_iter + 1):

            # (a) Update multipliers:  w_s ← w_s + ρ · (x_s − x̄)
            for s in range(n_s):
                w_s[s] = w_s[s] + self.rho * (x_s[s] - x_bar)

            # (b) Solve augmented sub-problem for every scenario:
            #     min f_s(x_s, y_s) + w_s · x_s + (ρ/2) · ‖x_s − x̄‖²
            for s, fn in enumerate(self.scenarios):
                x, obj = fn(w_s[s], x_bar, self.rho)
                x_s[s] = np.asarray(x, dtype=float)
                obj_s[s] = float(obj)

            # (c) Recompute consensus x̄
            x_bar = self._consensus(x_s)

            # (d) Convergence check:  max_s ‖x_s − x̄‖ < tol
            residuals = [np.linalg.norm(x_s[s] - x_bar) for s in range(n_s)]
            max_residual = float(max(residuals))
            convergence_history.append(max_residual)

            log.info(
                "Iter %3d | x̄ = %s | residual = %.2e",
                iteration,
                np.round(x_bar, 4),
                max_residual,
            )

            if max_residual < self.tol:
                converged = True
                log.info(
                    "PH converged in %d iterations (residual = %.2e < tol = %.2e).",
                    iteration,
                    max_residual,
                    self.tol,
                )
                break

        if not converged:
            log.warning(
                "PH did not converge within %d iterations (final residual = %.2e).",
                self.max_iter,
                convergence_history[-1] if convergence_history else float("nan"),
            )

        # Expected objective at consensus
        objective_value = float(
            sum(self.probabilities[s] * obj_s[s] for s in range(n_s))
        )

        return PHResult(
            consensus_x=x_bar,
            objective_value=objective_value,
            converged=converged,
            iterations=len(convergence_history),
            convergence_history=convergence_history,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _consensus(self, x_s: List[np.ndarray]) -> np.ndarray:
        """Compute x̄ = Σ_s p_s · x_s."""
        return sum(self.probabilities[s] * x_s[s] for s in range(len(x_s)))

    def _validate(self) -> None:
        if len(self.scenarios) != len(self.probabilities):
            raise ValueError(
                f"Number of scenarios ({len(self.scenarios)}) must match "
                f"number of probabilities ({len(self.probabilities)})."
            )
        p_sum = self.probabilities.sum()
        if not np.isclose(p_sum, 1.0, atol=1e-6):
            raise ValueError(
                f"Probabilities must sum to 1 (got {p_sum:.8f})."
            )
        if np.any(self.probabilities < 0):
            raise ValueError("All probabilities must be non-negative.")
        if self.rho <= 0:
            raise ValueError(f"Penalty parameter rho must be positive (got {self.rho}).")
