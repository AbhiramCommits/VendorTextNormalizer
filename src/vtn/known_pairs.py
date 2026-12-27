"""Entity pairs that are known without looking at any name.

A bank holding company reports nearly the same total assets to the FDIC (through its banks)
and to the SEC. If a pair sits in the same state, agrees for at least four quarters, and
no other candidate does, it is treated as known. This covers only companies that are
mostly a bank, so it says nothing about, for example, brokers that own a small bank.
"""

import warnings

import numpy as np
import pandas as pd

from vtn.resolve import harmonize_units


def pairs_from_assets(df_a: pd.DataFrame, df_b: pd.DataFrame, min_quarters: int = 4) -> dict[str, str]:
    """Returns vendor A key -> vendor B key for every pair that asset totals settle."""

    def table(df: pd.DataFrame) -> pd.DataFrame:
        totals = harmonize_units(df).groupby(["entity_key", "date"])["value_harmonized"].sum()
        wide = totals.unstack()
        return np.log(wide.where(wide > 0))

    log_a, log_b = table(df_a), table(df_b)
    quarters = log_a.columns.intersection(log_b.columns)
    log_a, log_b = log_a[quarters], log_b[quarters]
    state_a = df_a.groupby("entity_key")["state"].first()
    state_b = df_b.groupby("entity_key")["state"].first()

    pairs: dict[str, str] = {}
    for state in sorted(set(state_a) & set(state_b) - {""}):
        keys_a, keys_b = state_a.index[state_a == state], state_b.index[state_b == state]
        gap = log_b.loc[keys_b].to_numpy()[None] - log_a.loc[keys_a].to_numpy()[:, None]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            middle, spread = np.nanmedian(gap, axis=2), np.nanstd(gap, axis=2)
        shared = (~np.isnan(gap)).sum(axis=2)
        fits = (shared >= min_quarters) & (middle > -0.005) & (middle < 0.03) & (spread < 0.01)
        for i, j in zip(*np.nonzero(fits)):
            if fits[i].sum() == 1 and fits[:, j].sum() == 1:
                pairs[keys_a[i]] = keys_b[j]
    return pairs
