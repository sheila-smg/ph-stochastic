"""
Statistical calibration utilities for stochastic forward-curve models.

Provides functions to:

* Convert price series to simple or log returns.
* Calibrate a forward-curve volatility model via PCA on historical returns.
* Estimate mean-reversion speed from spot and prompt-month prices.

These utilities follow the two-factor model convention common in commodity
markets: a mean-reverting spot factor and a long-run factor captured by the
front-month forward price.

References
----------
Schwartz, E.S. (1997). The Stochastic Behavior of Commodity Prices:
    Implications for Valuation and Hedging.  Journal of Finance, 52(3),
    923–973.
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Return calculations
# ---------------------------------------------------------------------------


def price_to_returns(
    prices: pd.Series,
    return_type: str = "simple",
) -> pd.Series:
    """Convert a price series to simple or log (continuous) returns.

    Parameters
    ----------
    prices : pd.Series
        Time series of prices.  Must be a numeric pandas Series.
    return_type : {"simple", "continuous"}
        * ``"simple"``     — arithmetic returns:  r_t = P_t / P_{t-1} − 1
        * ``"continuous"`` — log returns:         r_t = ln(P_t / P_{t-1})

    Returns
    -------
    pd.Series
        Return series (first element is NaN).

    Raises
    ------
    ValueError
        If *return_type* is not one of the supported options.

    Examples
    --------
    >>> import pandas as pd
    >>> p = pd.Series([100.0, 110.0, 105.0])
    >>> price_to_returns(p, "simple")
    0         NaN
    1    0.100000
    2   -0.045455
    dtype: float64
    """
    if return_type == "simple":
        return (prices / prices.shift(1)) - 1
    elif return_type == "continuous":
        return np.log(prices / prices.shift(1))
    else:
        raise ValueError(
            f"return_type must be 'simple' or 'continuous', got '{return_type}'."
        )


# ---------------------------------------------------------------------------
# Forward-curve calibration
# ---------------------------------------------------------------------------


def pca_on_returns(
    fc_prices: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply PCA to the returns columns of a forward-curve price dataframe.

    Expects a DataFrame that has columns named ``"<maturity>_returns"``
    (produced by :func:`calibrate_forward_model`).

    Parameters
    ----------
    fc_prices : pd.DataFrame
        Forward-curve DataFrame with return columns.

    Returns
    -------
    eigen_values : np.ndarray, shape (n_maturities,)
        Eigenvalues of the returns covariance matrix, in the order returned
        by ``np.linalg.eig`` (not necessarily sorted).
    eigen_vectors : np.ndarray, shape (n_maturities, n_maturities)
        Corresponding eigenvectors (columns).
    """
    returns = fc_prices[[c for c in fc_prices.columns if "returns" in c]]
    # Drop rows with NaN or infinite values
    returns = returns[returns.isna().sum(axis=1) == 0]
    returns = returns[(returns == np.inf).sum(axis=1) == 0]
    returns = returns[(returns == -np.inf).sum(axis=1) == 0]

    covariance_matrix = returns.cov().to_numpy()
    eigen_values, eigen_vectors = np.linalg.eig(covariance_matrix)
    return eigen_values, eigen_vectors


def calibrate_forward_model(
    fc_prices: pd.DataFrame,
    n_maturities: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calibrate a multi-factor forward-curve volatility model via PCA.

    Computes the volatility loading matrix Σ such that the covariance of
    forward returns is approximated as Σ Σᵀ.  Each column of Σ corresponds
    to one principal component; the first column captures the dominant
    parallel shift of the curve.

    Steps:

    1. Select the *n_maturities* forward-price columns (assumed to be the
       2nd through (n_maturities+1)-th columns, with the 1st being "datetime").
    2. Fill weekday gaps by linear interpolation.
    3. Compute continuous log returns.
    4. Eigendecompose the returns covariance matrix.
    5. Return the volatility loading matrix  V[:, i] = eigenvec_i * √eigenval_i.

    Parameters
    ----------
    fc_prices : pd.DataFrame
        Forward-curve price history.  Must contain a ``"datetime"`` column
        and at least *n_maturities* price columns in the following columns.
    n_maturities : int
        Number of forward-curve maturities to use.

    Returns
    -------
    volatility_function : np.ndarray, shape (n_maturities, n_maturities)
        Volatility loading matrix.  Column *i* = eigenvector_i × √eigenvalue_i.
    initial_fc : np.ndarray, shape (n_maturities,)
        Last observed forward curve (used as starting point for simulation).
    """
    maturities = list(fc_prices.iloc[:, 1 : n_maturities + 1].columns)
    df = fc_prices[["datetime"] + maturities].copy()

    # Ensure a contiguous daily grid (business days only)
    full_grid = pd.date_range(df["datetime"].min(), df["datetime"].max())
    df = pd.DataFrame(full_grid, columns=["datetime"]).merge(df, on="datetime", how="left")
    df = df[~df["datetime"].dt.weekday.isin([5, 6])]

    for col in maturities:
        df[col] = df[col].interpolate()
        df[col + "_returns"] = price_to_returns(df[col], return_type="continuous")

    returns = df[[c for c in df.columns if "returns" in c]]
    returns = returns[returns.isna().sum(axis=1) == 0]

    covariance_matrix = np.cov(returns.to_numpy(), rowvar=False)
    eigen_values, eigen_vectors = np.linalg.eig(covariance_matrix)

    volatility_function = np.zeros((n_maturities, n_maturities))
    for i in range(n_maturities):
        for j in range(n_maturities):
            volatility_function[j, i] = eigen_vectors[j, i] * np.sqrt(
                np.abs(eigen_values[i])
            )

    initial_fc = df[maturities].values[-1, :]
    return volatility_function, initial_fc


# ---------------------------------------------------------------------------
# Mean-reversion calibration
# ---------------------------------------------------------------------------


def stexy(yvalues: np.ndarray, xvalues: np.ndarray) -> float:
    """Standard error of the regression of y on x (simple OLS).

    This is the residual standard deviation of the OLS fit
    ``y = a + b·x``, computed without using matrix algebra.

    Parameters
    ----------
    yvalues : array-like
        Dependent variable values.
    xvalues : array-like
        Independent variable values (same length as *yvalues*).

    Returns
    -------
    float
        Standard error of the regression  √( SSR / (n − 2) ).

    Examples
    --------
    >>> import numpy as np
    >>> x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    >>> y = 2 * x + np.array([0.1, -0.1, 0.05, -0.05, 0.0])
    >>> round(stexy(y, x), 4)
    0.0791
    """
    yvalues = np.asarray(yvalues, dtype=float)
    xvalues = np.asarray(xvalues, dtype=float)
    n = len(xvalues)
    x_bar = xvalues.mean()
    y_bar = yvalues.mean()

    ss_xy = np.sum((xvalues - x_bar) * (yvalues - y_bar))
    ss_xx = np.sum((xvalues - x_bar) ** 2)
    ss_yy = np.sum((yvalues - y_bar) ** 2)

    ssr = ss_yy - ss_xy ** 2 / ss_xx  # sum of squared residuals
    return float(np.sqrt(ssr / (n - 2)))


def mean_reversion_calibration(
    spot: pd.Series,
    prompt: pd.Series,
    n_prices: int,
) -> Tuple[float, float, np.ndarray]:
    """Estimate mean-reversion speed from spot and prompt-forward price series.

    Uses OLS regression of Δ(S/F) on log(S/F) to extract the mean-reversion
    coefficient κ, following the Schwartz (1997) two-factor model.

    Regression equation::

        Δln(S_t / F_t) = −κ · ln(S_{t-1} / F_{t-1}) + ε_t

    Parameters
    ----------
    spot : pd.Series
        Historical spot price series.
    prompt : pd.Series
        Historical prompt-month forward price series (same index as *spot*).
    n_prices : int
        Number of observations to use (rows from index 1 onward).

    Returns
    -------
    mean_reversion : float
        Estimated mean-reversion speed κ (positive values indicate reversion).
    std_error : float
        Standard error of the regression.
    residuals : np.ndarray
        OLS residuals (prompt returns unexplained by the regression).
    """
    soverf = spot / prompt

    spot_returns = price_to_returns(spot, "continuous").iloc[1:n_prices].to_numpy()
    prompt_returns = price_to_returns(prompt, "continuous").iloc[1:n_prices].to_numpy()
    soverf_returns = price_to_returns(soverf, "continuous").iloc[1:n_prices].to_numpy()
    soverf_log = np.log(soverf.iloc[1:n_prices].to_numpy())

    # OLS: regress Δ(S/F) on log(S/F)
    poly = np.polyfit(soverf_log, soverf_returns, 1)
    mean_reversion = float(-poly[0])

    y_fit = np.polyval(poly, spot_returns)
    residuals = prompt_returns - y_fit
    std_error = stexy(soverf_returns, soverf_log)

    return mean_reversion, std_error, residuals
