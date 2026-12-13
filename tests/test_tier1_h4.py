import numpy as np
import pandas as pd

from ebmregime.tier1 import h4 as H


def test_skill_vol_and_dir():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    assert H._skill(y, y, 1.5, "vol") == 1.0
    assert abs(H._skill(y, np.full(4, 1.5), 1.5, "vol")) < 1e-12
    yb = np.array([0.0, 1.0, 1.0, 0.0])
    assert abs(H._skill(yb, np.full(4, 0.5), 0.5, "dir")) < 1e-12
    assert H._skill(yb, np.array([0.1, 0.9, 0.9, 0.1]), 0.5, "dir") > 0.5


def test_psi_zero_for_same_and_positive_for_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=20000)
    assert H.psi_one(ref, rng.normal(size=5000), False) < 0.01
    assert H.psi_one(ref, rng.normal(1.0, 1.0, size=5000), False) > 0.5
    lev = rng.integers(0, 24, size=20000).astype(float)
    assert H.psi_one(lev, rng.integers(0, 24, size=5000).astype(float), True) < 0.02
    assert H.psi_one(lev, np.zeros(100), True) > 1.0


def test_partial_r_matches_t_formula():
    rng = np.random.default_rng(1)
    n = 200
    X = np.column_stack([rng.normal(size=n), rng.normal(size=n), np.ones(n)])
    y = -0.3 * X[:, 0] + 0.5 * X[:, 1] + rng.normal(size=n)
    beta, resid = H.ols(X, y)
    df = n - X.shape[1]
    s2 = resid @ resid / df
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0])
    t = beta[0] / se
    assert np.isclose(H.partial_r(X, y, 0), t / np.sqrt(t ** 2 + df))


def _synthetic(b: float, n: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    taus = pd.date_range("2019-01-01", periods=n, freq="MS").strftime("%Y-%m-%d")
    rows = []
    for s in ("AAA", "BBB"):
        D = rng.normal(size=n)
        ctrl = {k: rng.normal(size=n) for k in ("skill_avail_prev", "C", "log_sigma", "PSI", "D_pred")}
        dS = b * D + 0.2 * ctrl["C"] + rng.normal(scale=0.5, size=n) + (0.3 if s == "BBB" else 0.0)
        rows.append(pd.DataFrame({"symbol": s, "tau_b": taus, "D": D, "dS": dS, **ctrl}))
    return pd.concat(rows, ignore_index=True)


def test_regression_recovers_negative_b_and_null():
    neg = H.regression(_synthetic(-0.8), alpha=0.01, reps=499, seed=1)
    assert -1.0 < neg["b"] < -0.6 and neg["p_b"] < 0.01 and not neg["no_useful"]
    null = H.regression(_synthetic(0.0, n=400), alpha=0.05, reps=499, seed=2)
    assert null["p_b"] > 0.01 and abs(null["partial_r"]) < 0.15


def test_placebo_shift_detects_lead_relation_only_when_present():
    sig = H.placebo_shift(_synthetic(-0.8), draws=199, seed=3)
    assert sig["p"] < 0.02
    none = H.placebo_shift(_synthetic(0.0), draws=199, seed=4)
    assert none["p"] > 0.02


def test_r_lag_alignment():
    x = np.arange(10, dtype=float); x -= x.mean()
    d = {"A": x}
    s_ = {"A": np.roll(x, 2)}      # s_[t] = x[t-2] for t >= 2: D leads dS by 2
    assert H.r_lag(d, s_, 2) > 0.99
