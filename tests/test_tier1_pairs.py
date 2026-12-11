"""Tier 1 arm A grid and symbol-aware pair building, checked against the BTC slice."""

import numpy as np
import pandas as pd
import pytest

from ebmregime import panel as P
from ebmregime import surfloor as S
from ebmregime import surfloor_perm as Q
from ebmregime.config import REPO_ROOT, load_config
from ebmregime.report import slice as R
from ebmregime.runner import cache
from ebmregime.runner.jobs import expand_grid, job_key, load_grid
from ebmregime.tier1 import pairs as TP
from ebmregime.tier1 import report as TR

SLICE = REPO_ROOT / "results" / "slice" / "compare"
SUR = REPO_ROOT / "results" / "surfloor"


def _cached(keys, root=None):
    done = cache.finished_keys(root)
    return all(k in done for k in keys)


# --------------------------------------------------------------------------- arm A grid

def test_tier1_grid_expands_to_13725():
    pr = load_config("prereg")
    jobs = expand_grid(load_grid("configs/grid_tier1.yaml"), pr)
    assert len(jobs) == 13725
    win = pd.DataFrame([{"symbol": j.symbol, "tau": j.tau} for j in jobs]).drop_duplicates()
    assert win.groupby("symbol").size().to_dict() == {"BTCUSDT": 83, "ETHUSDT": 83, "SOLUSDT": 56, "XRPUSDT": 83}
    assert {j.target for j in jobs} == {"dir", "vol", "shuf"} and {j.data for j in jobs} == {"real"}
    assert {j.horizon for j in jobs} == {8}


def test_tier1_btc_jobs_are_the_slice_real_jobs():
    pr = load_config("prereg")
    t1 = [j for j in expand_grid(load_grid("configs/grid_tier1.yaml"), pr) if j.symbol == "BTCUSDT"]
    sl = [j for j in expand_grid(load_grid("configs/grid_slice.yaml"), pr) if j.data == "real"]
    assert set(t1) == set(sl) and len(t1) == 83 * 3 * 15


@pytest.mark.skipif(not all(P.panel_path(s).exists() for s in ("BTCUSDT", "ETHUSDT", "XRPUSDT", "SOLUSDT")),
                    reason="panels not built")
def test_tier1_btc_slice_fits_cached():
    pr = load_config("prereg")
    btc = [j for j in expand_grid(load_grid("configs/grid_tier1.yaml"), pr) if j.symbol == "BTCUSDT"]
    if not cache.cache_root().exists():
        pytest.skip("fit cache absent")
    assert _cached([job_key(j) for j in btc])


# --------------------------------------------------------------------------- pair builders on the slice

def _pair_jobs(symbol, data, target, tau_a, tau_b, source):
    from ebmregime import surfloor_tier1 as T

    pr = load_config("prereg")
    jobs = [j for j in T.seed_jobs(symbol, [data], [target], pr) if j.tau in (tau_a, tau_b)]
    kf = Q.key_fn if source == "perm" else job_key
    ka = [kf(j) for j in sorted(jobs, key=lambda j: j.r) if j.tau == tau_a]
    kb = [kf(j) for j in sorted(jobs, key=lambda j: j.r) if j.tau == tau_b]
    return ka, kb, pr


@pytest.mark.skipif(not (SUR / "real_pairs.parquet").exists(), reason="slice real pairs absent")
def test_pair_task_reproduces_slice_real_pair():
    ka, kb, pr = _pair_jobs("BTCUSDT", "real", "vol", "2019-12-01", "2020-12-01", "runner")
    if not _cached(ka + kb):
        pytest.skip("slice fits absent")
    new = pd.DataFrame(TP.pair_task("BTCUSDT", "runner", "real", "vol", "2019-12-01", "2020-12-01", 12, ka, kb, pr))
    old = pd.read_parquet(SUR / "real_pairs.parquet")
    old = old[(old.target == "vol") & (old.lag == 12) & (old.tau_a == "2019-12-01")].set_index("feature")
    new = new.set_index("feature").loc[old.index]
    for c in ("g", "s2_seed_a", "s2_seed_b"):
        np.testing.assert_allclose(new[c].to_numpy(), old[c].to_numpy(), rtol=1e-12, atol=0)
    assert (new.symbol == "BTCUSDT").all()


@pytest.mark.skipif(not (SUR / "perm_control_pairs.parquet").exists(), reason="perm pairs absent")
def test_pair_task_reproduces_slice_perm_pair():
    ka, kb, pr = _pair_jobs("BTCUSDT", "surrogate:3", "dir", "2021-05-01", "2021-06-01", "perm")
    if not _cached(ka + kb, Q.CACHE):
        pytest.skip("perm fits absent")
    new = pd.DataFrame(TP.pair_task("BTCUSDT", "perm", "surrogate:3", "dir", "2021-05-01", "2021-06-01", 1, ka, kb,
                                    pr)).set_index("feature")
    old = pd.read_parquet(SUR / "perm_control_pairs.parquet",
                          filters=[("data", "==", "surrogate:3"), ("target", "==", "dir"), ("lag", "==", 1),
                                   ("tau_a", "==", "2021-05-01")]).set_index("feature")
    np.testing.assert_allclose(new.loc[old.index, "g"].to_numpy(), old.g.to_numpy(), rtol=1e-12, atol=0)


def test_perm_source_rejects_real():
    with pytest.raises(ValueError):
        TP._pnl_and_reader("BTCUSDT", "real", "perm")
    with pytest.raises(ValueError):
        TP._pnl_and_reader("BTCUSDT", "real", "nope")


def test_build_tasks_counts_without_cache_check():
    tasks = TP.build_tasks([("SOLUSDT", "runner", ["real"], ["vol"]), ("ETHUSDT", "perm", ["surrogate:0"], ["dir"])],
                           [1, 12], check_cache=False)
    assert len(tasks) == (55 + 44) + (82 + 71)


# --------------------------------------------------------------------------- symbol-aware totals

def _toy_pairs(rng, symbol=None):
    rows = []
    taus = pd.date_range("2020-01-01", periods=20, freq="MS").strftime("%Y-%m-%d")
    for d in ("real", "surrogate:0", "surrogate:1"):
        for i in range(8):
            for f in ("f0", "f1"):
                rows.append({"data": d, "target": "vol", "tau_a": taus[i], "tau_b": taus[i + 12], "lag": 12,
                             "feature": f, "g": rng.gamma(5, 1), "s2_seed_a": 0.1, "s2_seed_b": 0.2})
    df = pd.DataFrame(rows)
    return df if symbol is None else df.assign(symbol=symbol)


def test_totals_and_wide_keep_symbols_apart():
    rng = np.random.default_rng(1)
    btc = _toy_pairs(rng)                      # slice-style frame, no symbol column
    eth = _toy_pairs(rng, "ETHUSDT")
    tot = TP.totals(pd.concat([TP.with_symbol(btc), eth], ignore_index=True))
    old = S.totals(btc)
    mine = tot[tot.symbol == "BTCUSDT"].drop(columns="symbol").reset_index(drop=True)
    pd.testing.assert_frame_equal(mine, old)
    members = ["real", "surrogate:0", "surrogate:1"]
    w = TP.wide(tot, "vol", 12, members)
    assert w.shape == (16, 3) and list(w.columns) == members
    pd.testing.assert_frame_equal(TP.wide(tot, "vol", 12, members, ["BTCUSDT"]).droplevel("symbol"),
                                  S._wide(old, "vol", 12, members), check_names=False)
    adj = TP.wide(tot, "vol", 12, members, adj=True)
    np.testing.assert_allclose(adj.to_numpy(), w.to_numpy() - 0.6)


# --------------------------------------------------------------------------- report wrappers

@pytest.mark.skipif(not (SLICE / "windows.parquet").exists(), reason="slice compare outputs absent")
def test_report_wrappers_per_symbol():
    w = pd.read_parquet(SLICE / "windows.parquet")
    wf = pd.read_parquet(SLICE / "window_features.parquet")
    fake_w = w.assign(symbol="ETHUSDT", skill=-1.0)        # a second symbol that must not leak into BTC
    fake_wf = wf.assign(symbol="ETHUSDT", snr=0.0)
    out = TR.positive_control(pd.concat([w, fake_w]), pd.concat([wf, fake_wf]))
    ref = R.positive_control(w, wf)
    assert set(out) == {"BTCUSDT", "ETHUSDT"}
    assert out["BTCUSDT"]["n_features_snr_above"] == ref["n_features_snr_above"]
    assert out["BTCUSDT"]["oos_r2_positive_share"] == ref["oos_r2_positive_share"]
    assert out["ETHUSDT"]["oos_r2_positive_share"] == 0.0
    ft = TR.floor_table(pd.concat([w, fake_w]), pd.concat([wf, fake_wf]))
    pd.testing.assert_frame_equal(ft[ft.symbol == "BTCUSDT"].drop(columns="symbol").reset_index(drop=True),
                                  R.floor_table(w, wf))
