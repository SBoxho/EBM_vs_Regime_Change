"""n_eff helper (PLAN §9.2): iid, AR(1), Geyer truncation, cap and short-series edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from ebmregime.report.neff import autocorr, geyer_k, neff, neff_detail


def _ar1(n: int, phi: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n + 500)
    x = np.empty_like(e)
    x[0] = e[0]
    for t in range(1, len(e)):
        x[t] = phi * x[t - 1] + e[t]
    return x[500:]


def test_iid_series_gives_n_eff_close_to_n():
    n = 20_000
    vals = [neff(np.random.default_rng(s).standard_normal(n)) / n for s in range(5)]
    assert np.all(np.abs(np.array(vals) - 1.0) < 0.1)


def test_ar1_half_gives_a_third():
    # n_eff / n -> (1 - phi) / (1 + phi) = 1/3 for phi = 0.5
    n = 20_000
    vals = np.array([neff(_ar1(n, 0.5, s)) / n for s in range(5)])
    assert np.all(np.abs(vals - 1.0 / 3.0) < 0.04)
    assert abs(vals.mean() - 1.0 / 3.0) < 0.02


def test_formula_matches_hand_computation():
    x = _ar1(200, 0.6, 7)
    d = neff_detail(x)
    rho = autocorr(x, 21)
    K = d["K"]
    assert 1 <= K <= 20
    # Geyer: every pair before K is non-negative, the pair at K + 1 is negative (unless capped)
    assert all(rho[k - 1] + rho[k] >= 0 for k in range(1, K + 1))
    if K < 20:
        assert rho[K] + rho[K + 1] < 0
    tau = 1 + 2 * sum((1 - k / 200) * rho[k - 1] for k in range(1, K + 1))
    assert d["n_eff"] == pytest.approx(200 / tau)


def test_cap_is_n_over_10():
    x = np.cumsum(np.random.default_rng(1).standard_normal(50))    # random walk: rho stays high
    d = neff_detail(x)
    assert d["K"] == 5
    assert d["n_eff"] < 50 / 3


def test_geyer_stops_at_first_negative_pair():
    rho = np.array([0.5, 0.2, -0.3, 0.4, 0.4])
    assert geyer_k(rho, cap=4) == 1          # rho_2 + rho_3 < 0 -> stop at k = 2, K = 1
    assert geyer_k(np.array([-0.4, 0.1]), cap=1) == 0
    assert geyer_k(np.array([0.3, 0.3, 0.3]), cap=2) == 2


def test_short_series_edge_cases():
    assert neff([]) == 0.0
    assert neff([1.0]) == 1.0
    # n < 10: cap = 0, so no correction is estimable and n_eff = n
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    d = neff_detail(x)
    assert d["K"] == 0 and d["n_eff"] == 5.0
    # constant series: autocorrelation undefined
    assert np.isnan(neff(np.ones(30)))
    # non-finite values are dropped
    assert neff_detail([1.0, np.nan, 2.0, 3.0])["n"] == 3
