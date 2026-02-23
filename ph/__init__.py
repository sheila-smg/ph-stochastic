"""
ph-stochastic: Progressive Hedging stochastic optimizer.

Reference:
    Rockafellar, R.T. & Wets, R. J.-B. (1991).
    Scenarios and Policy Aggregation in Optimization Under Uncertainty.
    Mathematics of Operations Research, 16(1), 119–147.
"""

from ph.solver import PHResult, ProgressiveHedging

__all__ = ["ProgressiveHedging", "PHResult"]
