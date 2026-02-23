"""
Tests for ph.scenarios — scenario tree generation.
"""

from __future__ import annotations

import numpy as np
import pytest

from ph.scenarios import (
    conditional_probability,
    dictionary_children,
    get_matrix_simulations_scenarios,
    get_representative_scenario_mean,
    get_scenarios_probabilities,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_simulations(n_sims: int = 30, n_days: int = 10, seed: int = 0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_sims, n_days))


# ---------------------------------------------------------------------------
# Tests: get_scenarios_probabilities
# ---------------------------------------------------------------------------


class TestGetScenariosProbabilities:

    def test_output_shape(self):
        sims = _make_simulations(60, 10)
        n_ranges, n_decisions = 3, 2
        cum_days = np.array([5, 10])
        matrix = get_scenarios_probabilities(n_ranges, n_decisions, sims, cum_days)
        assert matrix.shape == (n_ranges, n_decisions)

    def test_all_simulations_covered(self):
        """Every simulation index appears in exactly one bucket per stage."""
        n_sims = 30
        sims = _make_simulations(n_sims, 10)
        n_ranges, n_decisions = 3, 2
        cum_days = np.array([5, 10])
        matrix = get_scenarios_probabilities(n_ranges, n_decisions, sims, cum_days)

        for stage in range(n_decisions):
            all_indices = np.concatenate([matrix[b, stage] for b in range(n_ranges)])
            assert len(all_indices) == n_sims
            assert len(np.unique(all_indices)) == n_sims

    def test_bucket_sizes_equal(self):
        """Each bucket should contain floor(n_sims / n_ranges) simulations."""
        n_sims, n_ranges = 30, 3
        sims = _make_simulations(n_sims, 10)
        cum_days = np.array([5, 10])
        matrix = get_scenarios_probabilities(n_ranges, 2, sims, cum_days)

        for stage in range(2):
            for b in range(n_ranges):
                assert len(matrix[b, stage]) == n_sims // n_ranges


# ---------------------------------------------------------------------------
# Tests: get_matrix_simulations_scenarios
# ---------------------------------------------------------------------------


class TestGetMatrixSimulationsScenarios:

    def test_probabilities_sum_to_one(self):
        """Scenario probabilities (= sim counts / total) should sum to 1."""
        n_sims = 27
        sims = _make_simulations(n_sims, 10)
        cum_days = np.array([5, 10])
        matrix = get_scenarios_probabilities(3, 2, sims, cum_days)

        sim_lists, _ = get_matrix_simulations_scenarios(matrix)

        total = sum(len(s) for s in sim_lists)
        assert total == n_sims  # no sim is lost or double-counted

        prob_sum = sum(len(s) / n_sims for s in sim_lists)
        assert np.isclose(prob_sum, 1.0, atol=1e-9)

    def test_descriptions_unique(self):
        """Every scenario path description should be unique."""
        sims = _make_simulations(30, 10)
        matrix = get_scenarios_probabilities(3, 2, sims, np.array([5, 10]))
        _, descriptions = get_matrix_simulations_scenarios(matrix)

        desc_strs = [str(d) for d in descriptions]
        assert len(desc_strs) == len(set(desc_strs))

    def test_no_empty_scenarios(self):
        """All returned scenarios should contain at least one simulation."""
        sims = _make_simulations(60, 10)
        matrix = get_scenarios_probabilities(3, 2, sims, np.array([5, 10]))
        sim_lists, _ = get_matrix_simulations_scenarios(matrix)
        for sims_in_scenario in sim_lists:
            assert len(sims_in_scenario) > 0


# ---------------------------------------------------------------------------
# Tests: get_representative_scenario_mean
# ---------------------------------------------------------------------------


class TestGetRepresentativeScenarioMean:

    def test_shape(self):
        n_sims, n_days = 30, 10
        sims = _make_simulations(n_sims, n_days)
        matrix = get_scenarios_probabilities(3, 2, sims, np.array([5, 10]))
        sim_lists, _ = get_matrix_simulations_scenarios(matrix)

        means = get_representative_scenario_mean(sims, sim_lists)
        assert means.shape == (len(sim_lists), n_days)

    def test_single_simulation_per_scenario(self):
        """If each scenario has one simulation, mean == that simulation."""
        sims = np.eye(5)  # 5 simulations, 5 days (identity matrix)
        sim_lists = [np.array([i]) for i in range(5)]

        means = get_representative_scenario_mean(sims, sim_lists)
        np.testing.assert_allclose(means, sims, atol=1e-12)


# ---------------------------------------------------------------------------
# Tests: conditional_probability
# ---------------------------------------------------------------------------


class TestConditionalProbability:

    def _build_tree(self, n_sims=27, n_ranges=3, n_decisions=2):
        sims = _make_simulations(n_sims, 10)
        cum_days = np.array([5, 10])
        matrix = get_scenarios_probabilities(n_ranges, n_decisions, sims, cum_days)
        return conditional_probability(matrix, n_sims)

    def test_root_probability_is_one(self):
        tree = self._build_tree()
        # Root node is "Node__" with probability 1
        assert "Node__" in tree[0]
        assert np.isclose(tree[0]["Node__"], 1.0)

    def test_leaf_conditional_probs_sum_to_one_per_parent(self):
        """For each parent node, the conditional probabilities of its children
        must sum to 1 (they are P(child | parent), not unconditional probs)."""
        n_decisions = 2
        n_ranges = 3
        tree = self._build_tree(n_decisions=n_decisions, n_ranges=n_ranges)
        children_map = dictionary_children(tree)

        # For every node that has children, their conditional probs sum to 1
        for parent, child_names in children_map.items():
            if not child_names:
                continue
            child_sum = sum(
                tree[stage][name]
                for stage in tree
                for name in child_names
                if name in tree.get(stage, {})
            )
            assert np.isclose(child_sum, 1.0, atol=1e-4), (
                f"Children of {parent} have conditional probs summing to {child_sum}"
            )

    def test_all_probabilities_positive(self):
        tree = self._build_tree()
        for stage_dict in tree.values():
            for prob in stage_dict.values():
                assert prob >= 0.0

    def test_node_names_are_strings(self):
        tree = self._build_tree()
        for stage_dict in tree.values():
            for name in stage_dict:
                assert isinstance(name, str)
                assert name.startswith("Node_")


# ---------------------------------------------------------------------------
# Tests: dictionary_children
# ---------------------------------------------------------------------------


class TestDictionaryChildren:

    def test_root_has_children(self):
        sims = _make_simulations(27, 10)
        matrix = get_scenarios_probabilities(3, 2, sims, np.array([5, 10]))
        tree = conditional_probability(matrix, 27)
        children = dictionary_children(tree)

        # Root node "Node__" should have children in stage 1
        assert "Node__" in children, f"Root not found; keys: {list(children.keys())[:5]}"
        assert len(children["Node__"]) > 0

    def test_children_are_in_next_stage(self):
        """Children of stage-k nodes must appear in stage-(k+1) nodes."""
        sims = _make_simulations(27, 10)
        matrix = get_scenarios_probabilities(3, 2, sims, np.array([5, 10]))
        tree = conditional_probability(matrix, 27)
        children = dictionary_children(tree)

        stage_0_nodes = set(tree[0].keys())
        stage_1_nodes = set(tree[1].keys())

        for parent in stage_0_nodes:
            for child in children.get(parent, []):
                assert child in stage_1_nodes
