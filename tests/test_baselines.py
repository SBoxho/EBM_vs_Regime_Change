"""Arm D baselines (linear, HAR), the baseline grids and cache keys, on a synthetic panel."""

import numpy as np
import pytest
from baseline_synth import make_job, synth_panel

from ebmregime import panel as P
from ebmregime.baselines import common as B
from ebmregime.baselines import jobs as J
from ebmregime.baselines import linear as L
from ebmregime.config import load_config
from ebmregime.explain import cell_shapes_many, make_cells
from ebmregime.runner import jobs as RJ
from ebmregime.runner.jobs import Job, job_key


@pytest.fixture
def synth(monkeypatch):
    pnl = synth_panel()
    monkeypatch.setattr(B, "job_panel", lambda job: pnl)
    return pnl


_job = make_job


# --------------------------------------------------------------------------- grids

def test_arm_grids_counts():
    d = J.arm_d_jobs()
    assert len(d) == 305 * 3 * 11 + 305
    assert sum(j.model == "har" for j in d) == 305
    lin = [j for j in d if j.model == "linear"]
    assert {(j.protocol, j.r) for j in lin if j.protocol == "seed"} == {("seed", 0)}
    c = J.arm_c_jobs()
    assert len(c) == 13725 and {j.model for j in c} == {"xgb"}
    assert len(set(c)) == len(c)
    # a linear half-sample draws exactly the rows of the EBM half-sample with the same r
    ebm = {(j.symbol, j.tau, j.target, j.r): j.sample_seed for j in RJ.expand_grid(
        RJ.load_grid("configs/grid_tier1.yaml")) if j.protocol == "half"}
    assert all(ebm[(j.symbol, j.tau, j.target, j.r)] == j.sample_seed for j in lin if j.protocol == "half")


def test_surrogate_arm_jobs():
    # D-72 item 4: XGB the 5 seed fits, linear the full-window fit, vol only
    j = J.arm_jobs("C", ["ETHUSDT"], ["surrogate:0", "surrogate:1"])
    assert len(j) == 2 * 83 * 5 and {x.target for x in j} == {"vol"} and {x.protocol for x in j} == {"seed"}
    d = J.arm_jobs("D", ["BTCUSDT", "ETHUSDT"], [f"surrogate:{i}" for i in range(20)])
    assert len(d) == 3320 and {x.model for x in d} == {"linear"} and {(x.protocol, x.r) for x in d} == {("seed", 0)}
    assert {x.target for x in d} == {"vol"}


# --------------------------------------------------------------------------- keys

def test_keys_independent_of_ebm_hash(monkeypatch):
    job = _job("linear")
    k = B.key_fn(job)
    assert k != job_key(job)                                   # not the EBM key of the same fields

    def boom(*a, **kw):
        raise AssertionError("baseline key must not read the EBM fit-code hash")

    monkeypatch.setattr(RJ, "fit_code_hash", boom)
    monkeypatch.setattr(RJ, "_fit_code_hash_default", boom)
    assert B.key_fn(job) == k
    assert B.code_hash("linear") != B.code_hash("har")
    rels = set(B.DEPS) | set(B.COMMON) | {f for v in B.MODEL_FILES.values() for f in v}
    assert not rels & {"models/ebm.py", "runner/execute.py", "runner/jobs.py"}
    assert B.key_fn(_job("linear", "vol", "half", 1)) != B.key_fn(_job("linear", "vol", "half", 2))
    with pytest.raises(ValueError):
        B.key_fn(Job(model="ebm", symbol="BTCUSDT", tau="2020-01-01", target="vol", protocol="seed", r=0, seed=1,
                     sample_seed=None))


# --------------------------------------------------------------------------- linear shapes

def test_linear_raw_unit_shapes_recover_truth():
    pnl = synth_panel(1)
    X, y = pnl[P.feature_names()], pnl.y_vol_h8.to_numpy()
    ex = L.fit_linear(X, y, "regressor", {"C": 1.0, "ridge_alpha": 1.0})
    cont = [f for f in P.feature_names() if f not in P.nominal_features()]
    beta = dict(zip(cont, ex["coef_raw"]))
    assert abs(beta["rv_ratio_4h"] - 0.5) < 0.02 and abs(beta["rv_level_pct"] + 0.2) < 0.03
    assert abs(beta["ret_1h"]) < 0.02
    C = L.eval_terms(ex, X)
    np.testing.assert_allclose(L.predict(ex, X, "regressor"), float(ex["intercept"][0]) + C.sum(1))
    grid = make_cells(X.iloc[:5000], nominal=P.nominal_features())
    sh = cell_shapes_many(C[None, :5000], grid)
    j = P.feature_names().index("rv_ratio_4h")
    xr = grid.x_rep[j]
    # a linear term's cell shape is beta * (cell mean of x - weighted mean): slope beta across cells
    assert np.corrcoef(xr, sh[j][0])[0, 1] > 0.99
    jh = P.feature_names().index("hour")
    truth = 0.3 * np.sin(2 * np.pi * grid.x_rep[jh] / 24)
    truth -= np.sum(grid.weights[jh] * truth)
    np.testing.assert_allclose(sh[jh][0], truth, atol=0.05)
    for j, f in enumerate(sh):
        np.testing.assert_allclose(f[0] @ grid.weights[j], 0, atol=1e-12)


def test_linear_contributions_do_not_depend_on_feature_scale():
    pnl = synth_panel(2)
    X, y = pnl[P.feature_names()], pnl.y_dir_h8.to_numpy()
    a = L.fit_linear(X, y, "classifier", {"C": 1.0, "ridge_alpha": 1.0})
    X2 = X.copy()
    X2["ret_1h"] *= 10.0
    b = L.fit_linear(X2, y, "classifier", {"C": 1.0, "ridge_alpha": 1.0})
    np.testing.assert_allclose(L.eval_terms(a, X), L.eval_terms(b, X2), atol=1e-6)
    np.testing.assert_allclose(L.predict(a, X, "classifier"), L.predict(b, X2, "classifier"), atol=1e-7)
    from sklearn.linear_model import LogisticRegression  # noqa: F401  (sanity: probabilities in (0, 1))
    p = L.predict(a, X, "classifier")
    assert ((p > 0) & (p < 1)).all()


def test_har_is_ols_on_vol_features():
    pnl = synth_panel(3)
    ex = L.fit_har(pnl, pnl.y_vol_h8.to_numpy())
    A = np.column_stack([np.ones(len(pnl)), pnl[list(L.HAR_FEATURES)].to_numpy()])
    ref = np.linalg.lstsq(A, pnl.y_vol_h8.to_numpy(), rcond=None)[0]
    np.testing.assert_allclose(np.r_[ex["intercept"], ex["coef"]], ref)


def test_linear_job_deterministic_and_half_rows(synth):
    for target in ("vol", "dir"):
        a1, m1 = L.run_job(_job("linear", target))
        a2, m2 = L.run_job(_job("linear", target))
        for k in a1:
            np.testing.assert_array_equal(a1[k], a2[k])
        assert m1["skill"] == m2["skill"]
    ah, mh = L.run_job(_job("linear", "vol", "half", 3))
    assert mh["n_rows_fit"] < m1["n_rows_fit"] * 0.6
    ar, mr = L.run_job(_job("har"))
    assert mr["qlike"] >= 0 and mr["skill"] > 0
    with pytest.raises(ValueError):
        L.run_job(_job("har", "dir"))


def test_pair_list_and_lags():
    pr = load_config("prereg")
    assert B.pair_list("BTCUSDT", "2019-12-01", [1, 12], pr) == [("2019-12-01", "2020-01-01", 1),
                                                                   ("2019-12-01", "2020-12-01", 12)]
    assert len(B.pair_list("BTCUSDT", "2022-06-01", [1, 12], pr)) == 4
    assert B.pair_list("SOLUSDT", "2026-10-01", [1, 12], pr) == [("2026-09-01", "2026-10-01", 1),
                                                                   ("2025-10-01", "2026-10-01", 12)]
    assert B.pair_lags(_job("linear")) == (1, 12)
    assert B.pair_lags(_job("linear", data="surrogate:3")) == (12,)


def test_pair_xref_matches_ebm_pair_builder(synth):
    """Same X_ref rows and cells as the EBM pair builder (``runner.compare``)."""
    from ebmregime.runner import compare as C

    pr = load_config("prereg")
    X, grid = B.pair_xref(synth, "BTCUSDT", "real", "vol", "2020-01-01", "2020-02-01", 8, pr)
    ma = C._fit_mask(synth, "2020-01-01", "vol", 8, pr)
    mb = C._fit_mask(synth, "2020-02-01", "vol", 8, pr)
    pos = C._xref([ma, mb], pr, "BTCUSDT", "real", "vol", "2020-01-01", "2020-02-01", "pair")
    assert X.index.equals(synth.index[pos])
    g2 = C._cells(X, pr)
    for j in range(grid.n_features):
        np.testing.assert_array_equal(grid.cell_of_row[j], g2.cell_of_row[j])
        np.testing.assert_array_equal(grid.weights[j], g2.weights[j])


def test_linear_job_stores_pair_shapes(synth):
    from ebmregime.explain import cell_shapes

    pr = load_config("prereg")
    a, m = L.run_job(_job("linear", "vol", tau="2020-02-01"))
    assert [(p["tau_a"], p["tau_b"], p["lag"]) for p in m["pairs"]] == B.pair_list(
        "BTCUSDT", "2020-02-01", (1, 12), pr)
    p0 = m["pairs"][0]
    X, grid = B.pair_xref(synth, "BTCUSDT", "real", "vol", p0["tau_a"], p0["tau_b"], 8, pr)
    np.testing.assert_allclose(a["pair0_shape"], np.concatenate(cell_shapes(L.eval_terms(a, X), grid)))
    np.testing.assert_array_equal(a["pair0_weights"], np.concatenate(grid.weights))
    off = a["pair0_offsets"]
    for j in range(len(off) - 1):
        assert abs(a["pair0_shape"][off[j]:off[j + 1]] @ a["pair0_weights"][off[j]:off[j + 1]]) < 1e-10
    ah, mh = L.run_job(_job("linear", "vol", "half", 2, tau="2020-02-01"))
    assert mh["pairs"] == [] and not any(k.startswith("pair") for k in ah)
    asur, msur = L.run_job(_job("linear", "vol", tau="2020-02-01", data="surrogate:0"))
    assert [(p["tau_a"], p["tau_b"], p["lag"]) for p in msur["pairs"]] == [("2020-02-01", "2021-02-01", 12)]
