"""
Scenario tree generation for multi-stage stochastic programming.

Scenarios are constructed by partitioning Monte-Carlo simulations into
percentile buckets at each decision stage.  The resulting tree tracks which
simulations belong to each (scenario, stage) combination and derives
conditional probabilities by dividing child-node counts by parent-node counts.

Typical workflow
----------------
1. Run a Monte-Carlo simulation of the uncertain quantity (e.g. prices).
2. Call :func:`get_scenarios_probabilities` to bucket simulations into
   scenario ranges at each stage.
3. Call :func:`get_matrix_simulations_scenarios` to map the full
   scenario × stage grid to actual simulation indices.
4. Call :func:`get_representative_scenario_mean` to assign a representative
   value to each (scenario, day) cell.
5. Call :func:`conditional_probability` to compute the conditional probability
   of each node in the scenario tree.
6. Call :func:`dictionary_children` to extract the parent→children map for
   use by PySP or custom scenario-tree solvers.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _create_range_boundaries(
    n_simulations: int, n_ranges: int
) -> Tuple[int, int, List[int], List[int]]:
    """Compute percentile-bucket boundaries.

    Returns
    -------
    n_per_range : int
        Number of simulations per range (floor division).
    dr : int
        Percentile width of each range.
    list_ranges : list of int
        Percentile boundaries (0, dr, 2*dr, …, 100).
    list_sim_ranges : list of int
        Simulation-count boundaries (0, n_per_range, …, n_simulations).
    """
    n_per_range = n_simulations // n_ranges
    dr = 100 // n_ranges

    list_ranges = [min(dr * i, 100) for i in range(n_ranges + 1)]
    list_ranges[-1] = 100  # ensure last boundary is exactly 100

    list_sim_ranges = [n_per_range * i for i in range(n_ranges + 1)]
    list_sim_ranges[-1] = n_simulations  # include all remaining simulations

    return n_per_range, dr, list_ranges, list_sim_ranges


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_scenarios_probabilities(
    n_ranges: int,
    n_decisions: int,
    simulations: np.ndarray,
    days_per_month_cum: np.ndarray,
) -> np.ndarray:
    """Partition simulations into percentile buckets at each decision stage.

    At each decision stage *t* the simulations are ranked by their value on
    the last day of stage *t* and split into *n_ranges* equal-sized buckets.
    The result is an object array of shape ``(n_ranges, n_decisions)`` where
    each cell contains the array of simulation indices that fall in that bucket
    at that stage.

    Parameters
    ----------
    n_ranges : int
        Number of percentile buckets (scenarios per stage).
    n_decisions : int
        Number of decision stages.
    simulations : np.ndarray, shape (n_simulations, n_days)
        Monte-Carlo simulation matrix (rows = paths, columns = days).
    days_per_month_cum : np.ndarray of int, shape (n_decisions,)
        Cumulative number of simulation days up to and including each stage.
        Used to pick the ranking column for each stage.

    Returns
    -------
    matrix_scenarios : np.ndarray of dtype object, shape (n_ranges, n_decisions)
        Each cell is a 1-D integer array of simulation indices.
    """
    n_simulations, n_days = simulations.shape
    _, _, _, list_sim_ranges = _create_range_boundaries(n_simulations, n_ranges)

    matrix_scenarios = np.empty((n_ranges, n_decisions), dtype=object)

    # Prepend simulation index column for tracking after sorting
    idx_col = np.arange(n_simulations).reshape(-1, 1)
    sims = np.hstack([idx_col, simulations.astype(float)])

    for stage in range(n_decisions):
        # Rank by value on the last day of this stage
        if stage < n_decisions - 1:
            rank_col = int(days_per_month_cum[stage])  # 1-based offset from the index col
        else:
            rank_col = n_days  # last column (0-indexed in original = n_days col in sims)

        sims = sims[sims[:, rank_col].argsort()]
        for bucket in range(n_ranges):
            matrix_scenarios[bucket, stage] = sims[
                list_sim_ranges[bucket] : list_sim_ranges[bucket + 1], 0
            ].astype(int)

    return matrix_scenarios


def get_matrix_simulations_scenarios(
    matrix_scenarios: np.ndarray,
) -> Tuple[List[np.ndarray], List[List[int]]]:
    """Map full scenario×stage grid to lists of simulation indices.

    Builds every combination of (bucket_stage_0, bucket_stage_1, …) and
    intersects the simulation sets to find which simulations belong to each
    leaf path through the scenario tree.  Empty intersections (no simulations
    survive all stage filters) are dropped.

    Parameters
    ----------
    matrix_scenarios : np.ndarray of dtype object, shape (n_ranges, n_decisions)
        Output of :func:`get_scenarios_probabilities`.

    Returns
    -------
    matrix_simulations_scenarios : list of np.ndarray
        Each element is the array of simulation indices in that scenario path.
    matrix_description_scenarios : list of list of int
        Each element is the bucket index path, e.g. ``[0, 2, 1]`` means
        bucket 0 at stage 0, bucket 2 at stage 1, bucket 1 at stage 2.
    """
    n_ranges, n_decisions = matrix_scenarios.shape

    # Generate all (n_ranges ^ n_decisions) path descriptions
    descriptions: List[List[int]] = [[b] for b in range(n_ranges)]
    for _ in range(1, n_decisions):
        descriptions = [path + [b] for path in descriptions for b in range(n_ranges)]

    sim_lists: List[Optional[np.ndarray]] = []
    valid_desc: List[List[int]] = []

    for path in descriptions:
        # Start with simulations in bucket path[0] at stage 0
        sims = matrix_scenarios[path[0], 0].copy()
        for stage in range(1, n_decisions):
            sims = np.intersect1d(sims, matrix_scenarios[path[stage], stage])
        if len(sims) > 0:
            sim_lists.append(sims)
            valid_desc.append(path)

    return sim_lists, valid_desc


def get_representative_scenario_mean(
    simulations: np.ndarray,
    matrix_simulations_scenarios: List[np.ndarray],
) -> np.ndarray:
    """Compute the mean simulation path for each scenario.

    For each scenario (leaf node), the representative is the element-wise
    mean across all simulation paths that belong to that scenario.

    Parameters
    ----------
    simulations : np.ndarray, shape (n_simulations, n_days)
        Full Monte-Carlo simulation matrix.
    matrix_simulations_scenarios : list of np.ndarray
        Output of :func:`get_matrix_simulations_scenarios`.

    Returns
    -------
    matrix_mean_scenarios : np.ndarray, shape (n_scenarios, n_days)
        Row *s* is the mean path for scenario *s*.
    """
    n_scenarios = len(matrix_simulations_scenarios)
    n_days = simulations.shape[1]
    matrix_mean_scenarios = np.zeros((n_scenarios, n_days))

    for s, indices in enumerate(matrix_simulations_scenarios):
        matrix_mean_scenarios[s] = simulations[indices.astype(int)].mean(axis=0)

    return matrix_mean_scenarios


def conditional_probability(
    matrix_scenarios_expanded: np.ndarray,
    n_simulations: int,
) -> Dict[int, Dict[str, float]]:
    """Build conditional probabilities for every node in the scenario tree.

    Probabilities at stage 0 are 1 (root).  At subsequent stages, the
    unconditional probability of each node is ``len(node_sims) / n_simulations``.
    Conditional probabilities are obtained by dividing by the parent's
    unconditional probability.

    Parameters
    ----------
    matrix_scenarios_expanded : np.ndarray of dtype object, shape (n_scenarios, n_decisions)
        Scenario × stage bucket matrix (output of
        :func:`get_scenarios_probabilities`).
    n_simulations : int
        Total number of Monte-Carlo simulations.

    Returns
    -------
    dict_scenarios : dict[int, dict[str, float]]
        Keys are stage indices (0, 1, …, n_decisions).  Values are dicts
        mapping node-name strings to conditional probabilities.
    """
    n_decisions = matrix_scenarios_expanded.shape[1]

    # Root node uses "[]" key so the rename at the end yields "Node__"
    dict_scenarios: Dict[int, Dict[str, float]] = {0: {"[]": 1.0}}

    # Compute unconditional probabilities at each stage
    for stage in range(1, n_decisions + 1):
        dict_scenarios[stage] = {}
        step_matrix = matrix_scenarios_expanded[:, :stage]
        sim_lists, desc_lists = get_matrix_simulations_scenarios(step_matrix)

        for sims, desc in zip(sim_lists, desc_lists):
            prob = len(sims) / n_simulations
            key = str([int(d) for d in desc])
            dict_scenarios[stage][key] = prob

    # Convert to conditional probabilities: P(node | parent)
    for i in range(n_decisions):
        current_stage = n_decisions - i
        if current_stage <= 1:
            break
        parent_stage = current_stage - 1
        for node_key, prob in dict_scenarios[current_stage].items():
            # Parent key: drop the last element
            parsed = node_key.strip("[]").split(", ")
            parent_key = str([int(x) for x in parsed[:-1]])
            parent_prob = dict_scenarios[parent_stage].get(parent_key, 1.0)
            if parent_prob > 0:
                dict_scenarios[current_stage][node_key] = round(prob / parent_prob, 6)

    # Rename keys to human-friendly node names: "[0, 1]" → "Node_0_1_"
    def _node_name(raw_key: str) -> str:
        return "Node_" + raw_key.strip("[]").replace(", ", "_") + "_"

    return {
        stage: {_node_name(k): v for k, v in nodes.items()}
        for stage, nodes in dict_scenarios.items()
    }


def _node_path(name: str) -> List[int]:
    """Extract the integer path from a node name.

    Examples
    --------
    >>> _node_path("Node__")
    []
    >>> _node_path("Node_0_")
    [0]
    >>> _node_path("Node_0_2_")
    [0, 2]
    """
    inner = name[len("Node_") : -1]  # strip "Node_" prefix and trailing "_"
    if inner == "":
        return []
    return [int(x) for x in inner.split("_")]


def dictionary_children(
    dict_scenarios: Dict[int, Dict[str, float]],
) -> Dict[str, List[str]]:
    """Build a parent → children mapping for the scenario tree.

    A node at stage *k* is a child of a node at stage *k-1* if and only if
    the parent's path is a proper prefix of the child's path and the child's
    path is exactly one element longer.

    Parameters
    ----------
    dict_scenarios : dict[int, dict[str, float]]
        Output of :func:`conditional_probability`.

    Returns
    -------
    dict_children : dict[str, list[str]]
        Maps each non-leaf node name to the list of its child node names.
    """
    dict_children: Dict[str, List[str]] = {}
    stages = sorted(dict_scenarios.keys())
    for stage_k, stage_k1 in zip(stages[:-1], stages[1:]):
        for parent_name in dict_scenarios[stage_k]:
            parent_path = _node_path(parent_name)
            p_len = len(parent_path)
            children = [
                child_name
                for child_name in dict_scenarios[stage_k1]
                if _node_path(child_name)[:p_len] == parent_path
                and len(_node_path(child_name)) == p_len + 1
            ]
            dict_children[parent_name] = children
    return dict_children
