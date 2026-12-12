"""Arm C baseline: XGB fit and interventional TreeSHAP on the pair cells, on a synthetic panel."""

import numpy as np
import pandas as pd
import pytest
from baseline_synth import make_job, synth_panel

from ebmregime import panel as P
from ebmregime.baselines import common as B
from ebmregime.baselines import xgb as XG
from ebmregime.config import load_config
from ebmregime.runner.jobs import job_key

_job = make_job


@pytest.fixture
def synth(monkeypatch):
    pnl = synth_panel()
    monkeypatch.setattr(B, "job_panel", lambda job: pnl)
    return pnl


def test_xgb_key_independent_of_ebm_and_linear():
    job = _job("xgb")
    assert B.key_fn(job) != job_key(job)
    assert len({B.code_hash(m) for m in B.MODELS}) == 3
    assert B.key_fn(job) != B.key_fn(_job("xgb", r=1))


def test_split_rows_matches_xgb_split():
    from ebmregime.splits import tail_start, xgb_split

    ts = pd.date_range("2020-01-01", periods=3000, freq="h", tz="UTC")
    for a, b in zip(XG.split_rows(ts, 8, 0.15), xgb_split(ts, 8, 0.15)):
        np.testing.assert_array_equal(a, b)
    vs = tail_start(ts, 0.15)
    tr, va = XG.split_rows(ts[::2], 8, 0.15, vs)
    assert (ts[::2][va] >= vs).all() and (ts[::2][tr] + pd.Timedelta(hours=9) <= vs).all()


def test_xgb_shap_additivity_and_cells(synth):
    pr = load_config("prereg")
    pnl = synth
    job = _job("xgb", "vol")
    rows, vs = B.window_rows(job, pnl, pr)
    X = pnl[P.feature_names()].iloc[rows]
    y = pnl.y_vol_h8.to_numpy()[rows]
    tr, va = XG.split_rows(pnl.index[rows], 8, 0.15, vs)
    booster, info = XG.fit_xgb(X, y, tr, va, "regressor", 7, pr["models"]["xgb"])
    assert info["n_trees"] == info["best_iteration"] + 1
    ref = XG.pair_reference(pnl, "BTCUSDT", "real", "vol", "2020-01-01", "2020-02-01", 8, pr)
    assert len(ref["bg"]) == 100 and len(ref["ev"]) >= 2000
    res = XG.shap_pair(booster, ref)
    scale = np.abs(res["margin"]).max()
    assert res["additivity_max_abs"] <= 1e-4 * max(1.0, scale)
    off = res["offsets"]
    for j in range(ref["grid"].n_features):
        f = res["shape"][off[j]:off[j + 1]]
        assert abs(np.sum(ref["grid"].weights[j] * f)) < 1e-10
    # the rv_ratio_4h SHAP shape is increasing (true effect +0.5 x)
    j = P.feature_names().index("rv_ratio_4h")
    assert np.corrcoef(ref["grid"].x_rep[j], res["shape"][off[j]:off[j + 1]])[0, 1] > 0.9


def test_xgb_cell_shapes_fill_empty_cells():
    pr = load_config("prereg")
    pnl = synth_panel(4)
    ref = XG.pair_reference(pnl, "BTCUSDT", "real", "vol", "2020-01-01", "2020-02-01", 8, pr)
    grid = ref["grid"]
    for j in range(grid.n_features):
        assert np.isin(np.arange(len(grid.weights[j])), grid.cell_of_row[j][ref["ev"]]).all()
    with pytest.raises(AssertionError):
        XG.cell_shapes(np.zeros((3, grid.n_features)), grid, ref["ev"][:3])


def test_xgb_job_deterministic(synth):
    a1, m1 = XG.run_job(_job("xgb", "dir", tau="2020-02-01"))
    a2, m2 = XG.run_job(_job("xgb", "dir", tau="2020-02-01"))
    assert set(a1) == set(a2) and len(m1["pairs"]) == 3
    for k in a1:
        np.testing.assert_array_equal(a1[k], a2[k])
    a3, _ = XG.run_job(_job("xgb", "dir", tau="2020-02-01", r=1))
    assert not np.array_equal(a1["test_pred"], a3["test_pred"])
    for i, p in enumerate(m1["pairs"]):
        w, off = a1[f"pair{i}_weights"], a1[f"pair{i}_offsets"]
        assert len(w) == off[-1] == len(a1[f"pair{i}_shape"])
        assert p["additivity_max_abs"] < 1e-4


def test_xgb_surrogate_job_shap_at_headline_lag_only(synth):
    a, m = XG.run_job(_job("xgb", "vol", tau="2020-02-01", data="surrogate:0"))
    assert [(p["tau_a"], p["tau_b"], p["lag"]) for p in m["pairs"]] == [("2020-02-01", "2021-02-01", 12)]
    assert {k for k in a if k.startswith("pair")} == {f"pair0_{s}" for s in ("shape", "offsets", "weights", "margin",
                                                                            "ev_rows")}
