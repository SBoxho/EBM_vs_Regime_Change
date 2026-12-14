import numpy as np
import pandas as pd
import pytest

from ebmregime import panel as P
from ebmregime.runner.jobs import fit_code_files
from ebmregime.tier2 import analysis as A
from ebmregime.tier2 import fit as F


def test_tier2_outside_fit_code_hash():
    assert not any(f.startswith("tier2/") for f in fit_code_files())


def test_stage_job_counts():
    J, E = F.all_jobs(), F.e_jobs()
    n = {k: len(v) for k, v in {**E, **J}.items()}
    assert n == {"E_h24": 13725, "E_h24_sur": 7470, "F_interactions": 3320, "G_15m": 2490, "G_15m_sur": 3735,
                 "H_naive": 280, "I_window": 4620, "I_window_sur": 6930, "J_bags1": 2490, "J_expanding": 830}
    assert all(j.horizon == 24 for j in E["E_h24"] + E["E_h24_sur"])
    assert {j.arm for j in J["I_window"]} == {"window6", "window24"}


def test_arm_taus():
    full = F.arm_taus("bags1", "BTCUSDT")
    assert len(full) == 83 and full[0] == "2019-12-01"
    assert F.arm_taus("naive", "BTCUSDT") == full[::3]
    w24 = F.arm_taus("window24", "BTCUSDT")
    assert w24[0] == "2020-12-01" and len(w24) == 71


def test_keys_distinct_from_primary():
    from ebmregime.runner.jobs import job_key

    j = F.arm_jobs("bags1", ["BTCUSDT"], ["vol"], n_half=0)[0]
    prim = j.__class__(**{**j.as_dict(), "arm": "primary"})
    assert F.key_fn(j) != job_key(prim)


def _synthetic_X(n=600, seed=0):
    rng = np.random.default_rng(seed)
    cols = {}
    for name, t in zip(P.feature_names(), P.feature_types()):
        cols[name] = rng.integers(0, 24 if name == "hour" else 7, n).astype(float) if t == "nominal" else rng.normal(size=n)
    return pd.DataFrame(cols)


def test_export_mains_with_pairs_matches_model():
    from interpret.glassbox import ExplainableBoostingRegressor

    from ebmregime.models.ebm import eval_terms_from_export

    X = _synthetic_X()
    y = X.iloc[:, 0] * X.iloc[:, 1] + X.iloc[:, 2] + np.random.default_rng(1).normal(size=len(X)) * 0.1
    m = ExplainableBoostingRegressor(interactions=2, outer_bags=1, max_rounds=200, n_jobs=1, random_state=0,
                                     feature_names=P.feature_names(), feature_types=P.feature_types())
    m.fit(X, y)
    ex = F.export_mains(m)
    assert ex["pairs"].shape[1] == 2 and 1 <= len(ex["pairs"]) <= 2
    contrib = m.eval_terms(X)[:, :len(P.feature_names())]
    assert np.allclose(eval_terms_from_export(ex, X), contrib, atol=1e-5)


@pytest.mark.skipif(not (F.REPO_ROOT / "data/interim/panel15m/BTCUSDT.parquet").exists(), reason="15m panel not built")
def test_panel15m_offset0_is_the_1h_panel():
    from ebmregime.tier2.panel15m import load_panel15m

    p15, p1 = load_panel15m(), P.load_panel("BTCUSDT")
    on = p15[p15.index.minute == 0]
    cols = P.feature_names() + ["features_ok", "y_vol_h8", "y_dir_h8"]
    b = p1.loc[on.index.min():on.index.max(), cols]
    a = on[cols].reindex(b.index)
    for c in cols:
        assert np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), equal_nan=True), c
    assert set(p15.index.minute.unique()) == {0, 15, 30, 45}


def test_null_jaccard_and_jaccard():
    j0 = A.null_jaccard(5, 16)
    assert 0.015 < j0 < 0.03
    assert A.jaccard([(0, 1), (2, 3)], [(0, 1)]) == 0.5


def test_bh():
    out = A.bh({"a": 0.001, "b": 0.03, "c": 0.04, "d": 0.5}, q=0.10)
    assert out["a"]["reject"] and out["b"]["reject"] and out["c"]["reject"] and not out["d"]["reject"]


def test_paired_stats_ratio():
    taus = pd.date_range("2020-12-01", periods=40, freq="MS").strftime("%Y-%m-%d")
    rows = []
    for t in taus:
        for f in range(3):
            rows.append({"symbol": "BTCUSDT", "target": "vol", "lag": 12, "tau_a": t, "tau_b": t, "feature": f,
                         "arm_g": 2.0, "prim_g": 1.0, "arm_s2_seed_a": 0.1, "arm_s2_seed_b": 0.1,
                         "prim_s2_seed_a": 0.05, "prim_s2_seed_b": 0.05})
    s = A.paired_stats(pd.DataFrame(rows), "vol", reps=199)
    assert np.isclose(s["Q_median"], 2.0) and np.isclose(s["seed_floor_ratio_median"], 2.0)


def test_pool_row_rank_one_when_real_largest():
    rng = np.random.default_rng(0)
    rows = []
    for i, t in enumerate(pd.date_range("2019-12-01", periods=30, freq="MS").strftime("%Y-%m-%d")):
        for d in A.MEMBERS:
            g = 3.0 if d == "real" else 1.0 + 0.1 * rng.normal()
            rows.append({"symbol": "BTCUSDT", "data": d, "target": "vol", "lag": 12, "tau_a": t, "tau_b": t, "G": g, "S": 0.0})
    r = A.pool_row(pd.DataFrame(rows), "BTCUSDT", 12)
    assert r["rank"] == 1 and r["M_real"] > 2.5
