"""
Date and working-day utilities for multi-stage stochastic programming.

These helpers support the construction of decision stage timelines for
problems where decisions are made at the start of each calendar month,
while the underlying uncertainty evolves on a daily (business-day) basis.
"""

import datetime as dt
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def list_working_days(start_date, length: int) -> List[pd.Timestamp]:
    """Return a list of *length* consecutive business days starting from *start_date*.

    Weekends (Saturday = 5, Sunday = 6) are skipped.  Public holidays are
    **not** filtered out (use a calendar library such as ``pandas_market_calendars``
    for exchange-specific calendars).

    Parameters
    ----------
    start_date : date-like
        First date of the sequence (inclusive).  Accepts any type accepted by
        ``pd.Timestamp``.
    length : int
        Number of business days to return.

    Returns
    -------
    list of pd.Timestamp

    Examples
    --------
    >>> days = list_working_days("2024-01-01", 5)
    >>> [d.strftime("%Y-%m-%d") for d in days]
    ['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05']
    """
    date_range = pd.date_range(start_date, periods=2 * length)
    working = [d for d in date_range if d.weekday() not in (5, 6)]
    return working[:length]


def utils_lists_dates(
    start_date,
    n_decisions: int,
    n_days: int,
) -> Tuple[List[pd.Timestamp], Dict[pd.Timestamp, int], List[pd.Timestamp]]:
    """Build decision-stage and maturity-change timelines for a multi-stage problem.

    Constructs three objects used by scenario and SAA routines:

    * **list_stages** — the date of each decision stage (one per calendar
      month).  Stage *k* begins on the first business day of month *k*.
    * **dict_date_index** — a mapping from every business day in the
      horizon to its sequential index (0-based).
    * **list_start_dates** — ``list_stages`` extended with the last day of
      the simulation horizon (used to mark forward-curve maturity change
      boundaries).

    Parameters
    ----------
    start_date : date-like
        First business day of the simulation horizon.
    n_decisions : int
        Number of decision stages (= number of calendar months).
    n_days : int
        Total number of business days in the simulation horizon.

    Returns
    -------
    list_stages : list of pd.Timestamp
    dict_date_index : dict[pd.Timestamp, int]
    list_start_dates : list of pd.Timestamp
    """
    date_range = pd.date_range(start_date, start_date + pd.to_timedelta(n_days * 2, "D"))
    date_range = [d for d in date_range if d.weekday() not in (5, 6)]
    date_range = date_range[: n_days + 1]

    month_range = [pd.to_datetime(d).month for d in date_range]
    unique_months, first_idx = np.unique(month_range, return_index=True)
    # Preserve calendar order (unique months may not be sorted if year wraps)
    unique_months = unique_months[np.argsort(first_idx)]

    days_per_month = [month_range.count(m) for m in unique_months]
    cumulative = np.cumsum(days_per_month)

    dict_date_index: Dict[pd.Timestamp, int] = dict(
        zip(date_range, range(len(date_range)))
    )

    # First business day of each decision stage
    list_stages = [date_range[0]]
    for i in range(1, n_decisions):
        list_stages.append(date_range[cumulative[i - 1]])

    # Append last day to form maturity-change boundary list
    list_start_dates = list(list_stages) + [date_range[-1]]

    return list_stages, dict_date_index, list_start_dates
