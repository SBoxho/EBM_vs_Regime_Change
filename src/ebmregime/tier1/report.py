"""Per-symbol wrappers around the slice report (:mod:`report.slice`).

The slice functions filter by data set, target and lag but not by symbol: on a multi-symbol
``run_compare`` output they would pool symbols silently (``_series`` indexes by ``tau_a`` only).
These wrappers split every frame by its ``symbol`` column and call the slice function once per symbol.
"""

from __future__ import annotations

import pandas as pd

from ..report import slice as R


def _only(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if "symbol" not in df.columns:
        raise ValueError("frame has no 'symbol' column")
    return df[df.symbol == symbol]


def symbols_of(*frames: pd.DataFrame) -> list[str]:
    return sorted(set().union(*(set(f.symbol.unique()) for f in frames)))


def positive_control(windows: pd.DataFrame, window_features: pd.DataFrame, prereg=None,
                     data: str = "real") -> dict[str, dict]:
    return {s: R.positive_control(_only(windows, s), _only(window_features, s), prereg, data)
            for s in symbols_of(windows, window_features)}


def floor_table(windows: pd.DataFrame, window_features: pd.DataFrame, data: str = "real") -> pd.DataFrame:
    out = [R.floor_table(_only(windows, s), _only(window_features, s), data).assign(symbol=s)
           for s in symbols_of(windows, window_features)]
    return pd.concat(out, ignore_index=True)


def gamma(pairs: pd.DataFrame, data: str, target: str, col: str = "DR_adj_tot", prereg=None) -> pd.DataFrame:
    out = [R.gamma(_only(pairs, s), data, target, col, prereg).assign(symbol=s) for s in symbols_of(pairs)]
    return pd.concat(out, ignore_index=True)


__all__ = ["floor_table", "gamma", "positive_control", "symbols_of"]
