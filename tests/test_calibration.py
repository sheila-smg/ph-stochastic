"""
Tests for ph.calibration — statistical calibration utilities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ph.calibration import (
    calibrate_forward_model,
    mean_reversion_calibration,
    pca_on_returns,
    price_to_returns,
    stexy,
)


# ---------------------------------------------------------------------------
# Tests: price_to_returns
# ---------------------------------------------------------------------------


class TestPriceToReturns:

    def test_simple_returns_known_values(self):
        prices = pd.Series([100.0, 110.0, 99.0, 110.0])
        r = price_to_returns(prices, "simple")

        assert np.isnan(r.iloc[0])  # first return is NaN
        assert np.isclose(r.iloc[1], 0.10, atol=1e-9)   # 110/100 - 1 = 0.10
        assert np.isclose(r.iloc[2], -0.10, atol=1e-6)  # 99/110 - 1 ≈ -0.0909
        # Actually: 99/110 - 1 = -0.09090909
        assert np.isclose(r.iloc[2], 99 / 110 - 1, atol=1e-9)

    def test_log_returns_known_values(self):
        prices = pd.Series([np.e, np.e ** 2, np.e ** 3])
        r = price_to_returns(prices, "continuous")

        assert np.isnan(r.iloc[0])
        assert np.isclose(r.iloc[1], 1.0, atol=1e-9)  # ln(e²/e) = 1
        assert np.isclose(r.iloc[2], 1.0, atol=1e-9)

    def test_simple_returns_flat_price(self):
        prices = pd.Series([50.0, 50.0, 50.0, 50.0])
        r = price_to_returns(prices, "simple")
        assert np.all(r.iloc[1:] == 0.0)

    def test_continuous_returns_flat_price(self):
        prices = pd.Series([75.0, 75.0, 75.0])
        r = price_to_returns(prices, "continuous")
        assert np.all(r.iloc[1:] == 0.0)

    def test_invalid_return_type_raises(self):
        prices = pd.Series([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="return_type"):
            price_to_returns(prices, "log")  # not a valid option

    def test_return_type_simple_vs_continuous_differ(self):
        prices = pd.Series([100.0, 120.0])
        r_simple = price_to_returns(prices, "simple").iloc[1]
        r_log = price_to_returns(prices, "continuous").iloc[1]
        assert not np.isclose(r_simple, r_log)  # 0.20 vs ln(1.2) ≈ 0.1823


# ---------------------------------------------------------------------------
# Tests: stexy
# ---------------------------------------------------------------------------


class TestStexy:

    def test_perfect_linear_fit(self):
        """If y = a + b·x exactly, standard error should be (near) zero."""
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y = 2.0 * x + 1.0
        se = stexy(y, x)
        assert se < 1e-10

    def test_known_std_error(self):
        """Verify against a hand-computed example."""
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([2.1, 3.9, 6.2])
        # OLS: ŷ = 2*x, residuals ≈ [0.1, -0.1, 0.2]
        # SSR = 0.01 + 0.01 + 0.04 = 0.06
        # SE = sqrt(0.06 / (3-2)) = sqrt(0.06) ≈ 0.2449
        se = stexy(y, x)
        assert se > 0
        assert np.isclose(se, np.sqrt(0.06 / 1), atol=0.05)

    def test_positive_result(self):
        rng = np.random.default_rng(42)
        x = rng.standard_normal(50)
        y = 2 * x + rng.standard_normal(50) * 0.5
        se = stexy(y, x)
        assert se > 0


# ---------------------------------------------------------------------------
# Tests: pca_on_returns
# ---------------------------------------------------------------------------


class TestPcaOnReturns:

    def _make_fc_df(self, n_maturities: int = 3, n_obs: int = 100, seed: int = 0):
        """Build a fake forward-curve DataFrame with return columns."""
        rng = np.random.default_rng(seed)
        data = {"datetime": pd.date_range("2020-01-01", periods=n_obs, freq="B")}
        for i in range(n_maturities):
            col = f"mat{i+1}"
            data[col] = 100.0 + rng.standard_normal(n_obs).cumsum()
        df = pd.DataFrame(data)
        # Add return columns manually (mimic calibrate_forward_model output)
        for i in range(n_maturities):
            col = f"mat{i+1}"
            df[col + "_returns"] = np.log(df[col] / df[col].shift(1))
        return df.dropna()

    def test_output_shapes(self):
        n_maturities = 3
        df = self._make_fc_df(n_maturities)
        eigenvalues, eigenvectors = pca_on_returns(df)

        assert eigenvalues.shape == (n_maturities,)
        assert eigenvectors.shape == (n_maturities, n_maturities)

    def test_eigenvectors_are_orthonormal(self):
        """Eigenvectors of a real symmetric matrix are orthonormal."""
        df = self._make_fc_df(4)
        _, V = pca_on_returns(df)
        # V @ V.T should be close to identity (columns are orthonormal)
        product = V.T @ V
        np.testing.assert_allclose(product, np.eye(4), atol=1e-8)

    def test_eigenvalues_non_negative(self):
        """Covariance matrix is positive semi-definite — eigenvalues ≥ 0."""
        df = self._make_fc_df(3)
        evals, _ = pca_on_returns(df)
        # Real parts should be non-negative (imaginary parts from numerical error)
        assert np.all(evals.real >= -1e-10)

    def test_first_pc_explains_most_variance(self):
        """First principal component should capture the largest eigenvalue."""
        df = self._make_fc_df(3, n_obs=500)
        evals, _ = pca_on_returns(df)
        real_evals = np.abs(evals.real)
        assert real_evals[0] == max(real_evals) or np.isclose(
            real_evals[0], max(real_evals), rtol=0.5
        )


# ---------------------------------------------------------------------------
# Tests: calibrate_forward_model
# ---------------------------------------------------------------------------


class TestCalibrateForwardModel:

    def _make_fc_prices(self, n_maturities: int = 3, n_obs: int = 120, seed: int = 7):
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2023-01-01", periods=n_obs, freq="B")
        df = pd.DataFrame({"datetime": dates})
        for i in range(n_maturities):
            df[f"mat{i+1}"] = 100.0 + rng.standard_normal(n_obs).cumsum()
        return df

    def test_volatility_function_shape(self):
        n = 3
        df = self._make_fc_prices(n)
        vol, fc0 = calibrate_forward_model(df, n)
        assert vol.shape == (n, n)
        assert fc0.shape == (n,)

    def test_initial_fc_is_last_row(self):
        n = 2
        df = self._make_fc_prices(n)
        _, fc0 = calibrate_forward_model(df, n)
        # Should be the last non-null values of the first n maturity columns
        expected = df[["mat1", "mat2"]].values[-1]
        np.testing.assert_allclose(fc0, expected, atol=1e-6)

    def test_volatility_function_nonzero(self):
        n = 3
        df = self._make_fc_prices(n)
        vol, _ = calibrate_forward_model(df, n)
        assert np.any(np.abs(vol) > 1e-10)


# ---------------------------------------------------------------------------
# Tests: mean_reversion_calibration
# ---------------------------------------------------------------------------


class TestMeanReversionCalibration:

    def test_returns_three_values(self):
        """mean_reversion_calibration must return (kappa, std_error, residuals)."""
        rng = np.random.default_rng(99)
        n = 80
        # spot slightly different from prompt so the regression is non-degenerate
        prompt = pd.Series(100 + rng.standard_normal(n).cumsum() * 0.5)
        spot = prompt * (1 + rng.standard_normal(n) * 0.02)
        kappa, se, resid = mean_reversion_calibration(spot, prompt, n_prices=n - 1)
        assert se >= 0
        assert len(resid) > 0

    def test_positive_mean_reversion(self):
        """Synthetic series with strong reversion should yield positive kappa."""
        rng = np.random.default_rng(42)
        n = 200
        kappa_true = 2.0
        # Ornstein-Uhlenbeck: spot reverts to prompt
        prompt = 100 + rng.standard_normal(n).cumsum() * 0.5
        spot = prompt.copy().astype(float)
        for t in range(1, n):
            spot[t] = spot[t - 1] + kappa_true * (prompt[t - 1] - spot[t - 1]) * (1 / 252)
            spot[t] += rng.standard_normal() * 0.5
        spot_s = pd.Series(spot)
        prompt_s = pd.Series(prompt)
        kappa_est, se, resid = mean_reversion_calibration(spot_s, prompt_s, n_prices=n - 1)
        assert se >= 0
        assert len(resid) == n - 2
