"""Effective sample size of an autocorrelated series (PLAN §9.2; Bayley & Hammersley 1946).

    n_eff = n / (1 + 2 * sum_{k=1}^{K} (1 - k/n) * rho_k)

* ``rho_k`` is the sample autocorrelation at lag k: sum_{t} (x_t - xbar)(x_{t+k} - xbar) divided by
  sum_t (x_t - xbar)^2 (the usual biased estimator, so the sequence is positive semi-definite).
* K follows Geyer's initial-positive-sequence rule as PLAN §9.2 states it: stop at the first k with
  rho_k + rho_{k+1} < 0, so K = k - 1 (lags 1..k-1 are summed). K is capped at floor(n / 10).
* Short series: with n < 10 the cap is 0, so n_eff = n (no correction is estimable). A constant
  series (zero variance) has undefined autocorrelation and returns NaN. Non-finite values are dropped
  first, which treats the remaining values as consecutive; pass gap-free series.

Nothing here caps n_eff at n: a negative rho_1 that Geyer's rule keeps (rho_1 + rho_2 >= 0) can give
n_eff slightly above n, exactly as the formula says.
"""

from __future__ import annotations

import numpy as np


def autocorr(x, max_lag: int) -> np.ndarray:
    """Sample autocorrelations rho_1..rho_max_lag (biased estimator). NaN if the variance is 0."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    max_lag = int(min(max(max_lag, 0), n - 1)) if n > 0 else 0
    d = x - x.mean() if n else x
    c0 = float(np.dot(d, d))
    if n == 0 or c0 <= 0:
        return np.full(max_lag, np.nan)
    return np.array([float(np.dot(d[:n - k], d[k:])) / c0 for k in range(1, max_lag + 1)])


def geyer_k(rho: np.ndarray, cap: int) -> int:
    """K: the last lag summed. Stops at the first k with rho_k + rho_{k+1} < 0 (K = k - 1), at most ``cap``.
    ``rho[i]`` is rho_{i+1}; a missing rho_{k+1} (series too short) counts as 0."""
    cap = int(max(cap, 0))
    for k in range(1, cap + 1):
        r_k = rho[k - 1] if k - 1 < len(rho) else 0.0
        r_k1 = rho[k] if k < len(rho) else 0.0
        if r_k + r_k1 < 0:
            return k - 1
    return cap


def neff_detail(x) -> dict:
    """``{"n", "n_eff", "K", "rho1", "tau"}`` with tau = 1 + 2 sum (1 - k/n) rho_k (the inflation factor)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = int(len(x))
    if n == 0:
        return {"n": 0, "n_eff": 0.0, "K": 0, "rho1": np.nan, "tau": np.nan}
    if n == 1:
        return {"n": 1, "n_eff": 1.0, "K": 0, "rho1": np.nan, "tau": 1.0}
    if np.all(x == x[0]):
        return {"n": n, "n_eff": np.nan, "K": 0, "rho1": np.nan, "tau": np.nan}
    cap = n // 10
    rho = autocorr(x, cap + 1)
    K = geyer_k(rho, cap)
    k = np.arange(1, K + 1)
    tau = 1.0 + 2.0 * float(np.sum((1.0 - k / n) * rho[:K]))
    n_eff = n / tau if tau > 0 else np.nan
    return {"n": n, "n_eff": float(n_eff), "K": int(K), "rho1": float(rho[0]) if len(rho) else np.nan,
            "tau": float(tau)}


def neff(x) -> float:
    """n_eff of the series ``x`` (PLAN §9.2)."""
    return neff_detail(x)["n_eff"]


__all__ = ["autocorr", "geyer_k", "neff", "neff_detail"]
