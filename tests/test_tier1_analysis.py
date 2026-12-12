"""Tier 1 analysis (D-72): D-66 reproduction on the stored BTC pairs, synthetic panels with known
answers, Holm on hand-computed p values, and the baseline pair builder."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ebmregime import panel as P
from ebmregime.stability import floor as F
from ebmregime.tier1 import analysis as A
from ebmregime.tier1 import baseline_pairs as BP
from ebmregime.tier1 import pairs as TP

SURF = Path(__file__).resolve().parents[1] / "results" / "surfloor"
REPS = 199


# --------------------------------------------------------------------------- synthetic totals

def synth_tot(symbols=("BTCUSDT", "ETHUSDT"), n_sur=20, lag=12, n_pairs=40, real_factor=1.0, sd=0.05,
              share=0.2, seed=0, target="vol", start="2019-01-01"):
    """Totals with G_sur ~ lognormal(sd) around 1 and G_real = real_factor * the same, S = share * G_sur mean."""
    rng = np.random.default_rng(seed)
    taus = pd.date_range(start, periods=n_pairs + lag, freq="MS").strftime("%Y-%m-%d").tolist()
    rows = []
    for s in symbols:
        for i in range(n_pairs):
            a, b = taus[i], taus[i + lag]
            for k in range(n_sur):
                rows.append({"symbol": s, "data": f"surrogate:{k}", "target": target, "lag": lag, "tau_a": a,
                             "tau_b": b, "G": float(np.exp(sd * rng.normal())), "S": 0.0})
            rows.append({"symbol": s, "data": "real", "target": target, "lag": lag, "tau_a": a, "tau_b": b,
                         "G": float(real_factor * np.exp(sd * rng.normal())), "S": share})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- D-66

@pytest.mark.skipif(not (SURF / "perm_ext_vol_pairs.parquet").exists(), reason="slice results not present")
def test_btc_reproduces_d66():
    pf = pd.concat([TP.with_symbol(pd.read_parquet(SURF / "real_pairs.parquet")),
                    TP.with_symbol(pd.read_parquet(SURF / "perm_control_pairs.parquet")),
                    TP.with_symbol(pd.read_parquet(SURF / "perm_ext_vol_pairs.parquet"))], ignore_index=True)
    pf = pf[(pf.target == "vol") & (pf.lag == 12)]
    pf = pf[~pf.duplicated(["data", "tau_a", "feature"])]          # perm_control also holds real: keep one copy
    tot = TP.totals(pf)
    b = A.h1_block(A._complete(TP.wide(tot, "vol", 12, A.members(120), ["BTCUSDT"]), "BTC"))
    assert b["k"] == 121 and b["n_pairs"] == 71
    assert round(b["M"], 2) == 1.30 and b["rank"] == 4 and round(b["U"], 2) == 0.65
    assert b["tests"]["1"]["p_upper"] == pytest.approx(4 / 121)
    assert A.h1_decision(b["tests"], 0.01) == "inconclusive"


# --------------------------------------------------------------------------- H1

def test_rank_test_shift_and_h1_decisions():
    drift = synth_tot(n_sur=120, real_factor=2.0)
    t = A.h1_vol(drift, n_sur=120)
    assert t["pooled"]["n_pairs"] == 80 and t["pooled"]["k"] == 121
    assert t["pooled"]["tests"]["1.25"]["p_upper"] == pytest.approx(1 / 121) and t["decision"] == "drift"
    assert t["pooled"]["M"] == pytest.approx(2.0, rel=0.1)
    # real exactly like the surrogates, tight null: real / 1.25 ranks last, real / 0.8 first
    stable = synth_tot(n_sur=120, real_factor=1.0, sd=0.01)
    s = A.h1_vol(stable, n_sur=120)
    assert s["pooled"]["tests"]["1.25"]["p_lower"] == pytest.approx(1 / 121)
    assert s["pooled"]["tests"]["0.8"]["p_upper"] == pytest.approx(1 / 121)
    assert s["decision"] == "stable up to retraining noise"
    # wide null: nothing decidable
    wide_null = synth_tot(n_sur=120, real_factor=1.3, sd=1.0, n_pairs=5)
    assert A.h1_vol(wide_null, n_sur=120)["decision"] == "inconclusive"
    # small but detectable drift inside the margin
    t = {"1": {"p_upper": 0.005, "p_lower": 1}, "1.25": {"p_upper": 0.9, "p_lower": 0.005},
         "0.8": {"p_upper": 0.005, "p_lower": 1}}
    assert A.h1_decision(t, 0.01) == "stable: detectable but practically negligible drift"


def test_h1_pool_requires_every_member():
    tot = synth_tot(n_sur=120)
    tot = tot.drop(tot.index[(tot.data == "surrogate:7") & (tot.symbol == "ETHUSDT")][:1])
    with pytest.raises(ValueError, match="incomplete"):
        A.h1_vol(tot, n_sur=120)


def test_borrowed_ratio_for_symbols_without_floor():
    tot = pd.concat([synth_tot(n_sur=20, sd=0.0), synth_tot(("XRPUSDT",), n_sur=0, real_factor=1.5, sd=0.0)])
    r = A.borrowed_ratio(tot, "XRPUSDT", "vol", 12, 20)
    assert len(r) == 40 and np.allclose(r, 1.5)
    out = A.h1_vol(tot, n_sur=20)
    assert out["exploratory"]["XRPUSDT"]["M"] == pytest.approx(1.5)


# --------------------------------------------------------------------------- bootstrap, H2

def test_calendar_bootstrap_keeps_symbols_together():
    keys = np.repeat(np.arange(30), 2)                              # two symbols per calendar key
    sym = np.tile([0, 1], 30)
    seen = []

    def stat(rows):
        k = keys[rows]
        for u in np.unique(k):
            assert sorted(sym[rows][k == u].tolist()) == sorted([0, 1] * int((k == u).sum() // 2))
        seen.append(len(rows))
        return 0.0

    A.calendar_bootstrap(keys, stat, 4.0, reps=50, seed=1)
    assert set(seen) == {60}


def test_h2_known_share():
    tot = synth_tot(n_sur=120, share=0.1)                          # S = 0.1, mean G_sur about 1
    out = A.h2(tot, n_sur=120, reps=REPS, seed=3)
    assert out["est"] == pytest.approx(0.1, rel=0.05) and out["n_pairs"] == 80
    assert out["p"] == pytest.approx(1 / (REPS + 1)) and out["decision"].startswith("a single default fit")
    big = A.h2(synth_tot(n_sur=120, share=0.8), n_sur=120, reps=REPS, seed=3)
    assert big["decision"] == "retraining noise alone matters"
    mid = A.h2(synth_tot(n_sur=120, share=0.35, sd=0.6, n_pairs=12), n_sur=120, reps=REPS, seed=3)
    assert mid["decision"] == "report the estimate"


# --------------------------------------------------------------------------- H3

def synth_h3(b=0.6, n=80, symbols=("BTCUSDT", "ETHUSDT", "XRPUSDT"), noise=0.2, seed=0):
    rng = np.random.default_rng(seed)
    taus = pd.date_range("2019-01-01", periods=n, freq="MS").strftime("%Y-%m-%d").tolist()
    C = rng.uniform(0, 0.5, n)
    rows = []
    for k, s in enumerate(symbols):
        sig = np.exp(rng.normal(-3.5, 0.3, n))
        y = 0.1 * k + b * C + 0.2 * np.log(sig) + noise * rng.normal(size=n)
        rows.append(pd.DataFrame({"symbol": s, "tau": taus, "C": C, "sigma": sig, "log_r": y,
                                  "log_sigma": np.log(sig)}))
    return pd.concat(rows, ignore_index=True)


def test_ols_fe_and_h3_decisions():
    df = synth_h3(b=0.6, noise=0.0)
    beta, resid = A.ols_fe(df)
    assert beta[0] == pytest.approx(0.6) and beta[1] == pytest.approx(0.2) and np.abs(resid).max() < 1e-10
    pos = A.h3_fit(synth_h3(b=1.5), reps=REPS, seed=1, null_sd=0.25)
    assert pos["decision"] == "concentrated" and pos["p"] == pytest.approx(1 / (REPS + 1))
    zero = A.h3_fit(synth_h3(b=0.0, noise=0.05, n=200), reps=REPS, seed=1, null_sd=0.25)
    assert zero["ci95"][0] < 0 < zero["ci95"][1] and zero["decision"] == "not concentrated"


def test_h3_frame_references():
    """Floor symbols use their own surrogates (Delta = 1), others the BTC + ETH surrogates."""
    tot = pd.concat([synth_tot(n_sur=120, lag=1, real_factor=2.0, sd=0.0),
                     synth_tot(("XRPUSDT",), n_sur=0, lag=1, real_factor=3.0, sd=0.0)])
    taus = sorted(set(tot.tau_b))
    cov = pd.concat([pd.DataFrame({"symbol": s, "tau": taus, "C": 0.1, "sigma": 0.02})
                     for s in ("BTCUSDT", "ETHUSDT", "XRPUSDT")])
    df = A.h3_frame(tot, cov, n_sur=120)
    assert df.groupby("symbol").log_r.mean().round(6).to_dict() == {
        "BTCUSDT": round(np.log(2.0), 6), "ETHUSDT": round(np.log(2.0), 6), "XRPUSDT": round(np.log(3.0), 6)}


def test_covariates_sigma_is_previous_day():
    from ebmregime.config import load_config
    from ebmregime.regimes import regime_change_covariates

    pr = load_config("prereg")
    idx = pd.date_range("2016-01-01", "2027-01-01", freq="h", tz="UTC", inclusive="left")
    rng = np.random.default_rng(0)
    state = pd.Series(pd.array(rng.integers(0, 3, len(idx)), dtype="Int8"), index=idx)
    pnl = pd.DataFrame({"r1_vol_2y": state})
    days = pd.date_range("2016-01-01", "2027-01-01", freq="D", tz="UTC", inclusive="left")
    daily = pd.DataFrame({"s": np.arange(len(days), dtype=float)}, index=days)
    cov = A.covariates("BTCUSDT", pr, panel=pnl, daily=daily)
    t = pd.Timestamp(cov.tau.iloc[5], tz="UTC")
    assert cov.sigma.iloc[5] == daily.s.loc[t - pd.Timedelta(days=1)]
    ref = regime_change_covariates(state, pd.DatetimeIndex([pd.Timestamp(x, tz="UTC") for x in cov.tau]), 12)
    np.testing.assert_allclose(cov.C.to_numpy(), ref.C.to_numpy())


# --------------------------------------------------------------------------- H5

def test_h5_paired_difference():
    ebm = synth_tot(n_sur=120, real_factor=1.5, sd=0.02, seed=1)
    same = synth_tot(n_sur=20, real_factor=1.5, sd=0.02, seed=2)
    other = synth_tot(n_sur=20, real_factor=0.5, sd=0.02, seed=3)
    out = A.h5(ebm, {"xgb": same, "linear": other}, reps=999)   # smallest two-sided p 0.002 < 0.01 / 2
    assert out["models"]["xgb"]["decision"] == "drift is a property of the data"
    assert abs(out["models"]["xgb"]["est"]) < 0.05
    assert out["models"]["linear"]["est"] == pytest.approx(np.log(3.0), abs=0.05)
    assert out["models"]["linear"]["decision"] == "model-specific"
    assert out["p"] == pytest.approx(min(1.0, 2 * min(out["models"]["xgb"]["p"], out["models"]["linear"]["p"])))
    with pytest.raises(ValueError):
        A.h5(ebm, {"xgb": synth_tot(n_sur=20, n_pairs=30)}, reps=REPS)


# --------------------------------------------------------------------------- Holm

def test_holm_hand_computed():
    h = A.holm({"H1-vol": 0.004, "H2": 0.02, "H3": 0.012, "H4": 0.3, "H5": 0.011})
    assert {k: v["reject"] for k, v in h.items()} == {"H1-vol": True, "H2": True, "H3": True, "H4": False,
                                                      "H5": True}
    assert [h[k]["level"] for k in ("H1-vol", "H5", "H3", "H2", "H4")] == pytest.approx(
        [0.01, 0.0125, 0.05 / 3, 0.025, 0.05])
    # step-down stops at the first failure: 0.05 <= 0.05 is not rejected after 0.03 > 0.0167 fails
    h = A.holm({"a": 0.01, "b": 0.011, "c": 0.03, "d": 0.04, "e": 0.05})
    assert [h[k]["reject"] for k in "abcde"] == [True, True, False, False, False]
    i = A.interim_levels({"H1-vol": 0.0083, "H2": 0.02})
    assert i["H1-vol"]["reject"] and not i["H2"]["reject"] and i["H2"]["level"] == 0.01


# --------------------------------------------------------------------------- baseline pairs

def _fake_fit(shapes, weights, tau_a="2020-01-01", tau_b="2021-01-01"):
    off = np.concatenate(([0], np.cumsum([len(s) for s in shapes])))
    return ({"pair0_shape": np.concatenate(shapes), "pair0_offsets": off, "pair0_weights": np.concatenate(weights)},
            {"pairs": [{"i": 0, "tau_a": tau_a, "tau_b": tau_b, "lag": 12}]})


def test_baseline_pair_rows_match_floor_identities():
    rng = np.random.default_rng(0)
    J = len(P.feature_names())
    w = [np.full(5, 0.2) for _ in range(J)]
    fa = [_fake_fit([rng.normal(size=5) for _ in range(J)], w) for _ in range(5)]
    fb = [_fake_fit([rng.normal(size=5) for _ in range(J)], w) for _ in range(5)]
    rows = BP.pair_rows("xgb", "BTCUSDT", "real", "vol", "2020-01-01", "2021-01-01", 12, fa, fb)
    Sa = np.stack([f[0]["pair0_shape"][:5] for f in fa])
    Sb = np.stack([f[0]["pair0_shape"][:5] for f in fb])
    assert rows[0]["g"] == pytest.approx(F.cross_mean_d2(Sa, Sb, w[0]))
    assert rows[0]["s2_seed_a"] == pytest.approx(0.5 * F.pair_mean_d2(Sa, w[0]))
    lin = BP.pair_rows("linear", "BTCUSDT", "real", "vol", "2020-01-01", "2021-01-01", 12, fa[:1], fb[:1])
    assert lin[0]["g"] == pytest.approx(float(np.sum(w[0] * (Sa[0] - Sb[0]) ** 2)))
    assert np.isnan(lin[0]["s2_seed_a"]) and lin[0]["a2_a"] == pytest.approx(float(np.sum(w[0] * Sa[0] ** 2)))
    with pytest.raises(KeyError):
        BP.pair_rows("xgb", "BTCUSDT", "real", "vol", "2020-01-01", "2020-02-01", 1, fa, fb)


def test_baseline_pairs_from_linear_jobs(monkeypatch):
    """End to end on the synthetic panel: both windows' linear fits store the shared pair."""
    from baseline_synth import make_job, synth_panel

    from ebmregime.baselines import common as B
    from ebmregime.baselines import linear as L

    pnl = synth_panel()
    monkeypatch.setattr(B, "job_panel", lambda job: pnl)
    fa = [L.run_job(make_job("linear", "vol", tau="2020-01-01"))]
    fb = [L.run_job(make_job("linear", "vol", tau="2020-02-01"))]
    rows = BP.pair_rows("linear", "BTCUSDT", "real", "vol", "2020-01-01", "2020-02-01", 1, fa, fb)
    assert len(rows) == len(P.feature_names()) and all(r["g"] >= 0 for r in rows)
    tot = TP.totals(pd.DataFrame(rows))
    assert tot.G.iloc[0] == pytest.approx(sum(r["g"] for r in rows))
