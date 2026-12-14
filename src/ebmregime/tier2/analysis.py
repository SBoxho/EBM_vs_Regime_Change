"""Tier 2 statistics as pre-specified in D-77 (all exploratory; BH-FDR q = 0.10 over six p's).

* Item 1 (E, G, I): D-62 pooled rank of real vol against surrogates 0-8 (pool of 10, descriptive), at
  every lag, next to the matched 10-member value at h = 8, 1h bars, 12-month windows (Tier 1 pairs).
* Item 2 (H, J): Q = G_arm / G_primary on the primary's pair X_ref at Δ = 12; median log Q with a
  calendar stationary-bootstrap 95% CI and two-sided p; seed-floor ratio; paired skill difference;
  for H the best_iteration ratio.
* Item 3 (F): between-window Jaccard of the selected pair sets at Δ = 12 against random selection;
  selection frequencies, stable pairs, π correlations.
* Item 4: Benjamini-Hochberg over the six p's (H dir/vol, J dir/vol, F dir/vol).

Run: ``python -m ebmregime.tier2.run analysis`` → ``results/tier2/analysis.json``.
"""

from __future__ import annotations

import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config
from ..tier1.analysis import REPS, _ci, _seed, calendar_block, calendar_bootstrap, load_ebm_pairs
from ..tier1.pairs import totals as t1_totals
from ..tier1.pairs import wide
from .pairs import OUT

N_SUR = 9
MEMBERS = ["real"] + [f"surrogate:{i}" for i in range(N_SUR)]
Q_BH = 0.10


# --------------------------------------------------------------------------- item 1

def totals(pf: pd.DataFrame) -> pd.DataFrame:
    t = pf.assign(S=lambda d: d.s2_seed_a + d.s2_seed_b)
    return (t.groupby(["symbol", "data", "target", "lag", "tau_a", "tau_b"], as_index=False)[["g", "S"]].sum()
             .rename(columns={"g": "G"}))


def pool_row(tot: pd.DataFrame, symbol: str, lag: int, target: str = "vol") -> dict:
    from ..surfloor import pooled_stats

    w = wide(tot, target, lag, MEMBERS, symbols=[symbol])
    if w.empty or w.dropna().empty:
        return {"n": 0}
    st = pooled_stats(w)
    U, M = st.U, st.M
    r = int((U > U["real"]).sum() + 1)
    cal = pooled_stats(w[MEMBERS[1:]])
    return {"n": int(st.n["real"]), "M_real": float(M["real"]), "U_real": float(U["real"]), "rank": r,
            "p_upper": float((U >= U["real"]).sum() / len(U)), "M_null_max": float(M.drop("real").max()),
            "cal_median_M": float(cal.M.median())}


def pools(tot: pd.DataFrame, symbols, lags) -> dict:
    return {s: {str(l): pool_row(tot, s, int(l)) for l in lags} for s in symbols}


def item1(prereg) -> dict:
    lags = list(prereg["stability"]["lags_months"])
    t8 = t1_totals(load_ebm_pairs())
    matched = pools(t8, ["BTCUSDT", "ETHUSDT"], lags)
    out = {"matched_h8_1h_12m": matched}
    e = pd.concat([pd.read_parquet(OUT / "E_h24.parquet"), pd.read_parquet(OUT / "E_h24_sur.parquet")])
    out["E_h24"] = pools(totals(e), ["BTCUSDT", "ETHUSDT"], lags)
    g = pd.read_parquet(OUT / "G_15m.parquet")
    out["G_15m"] = pools(totals(g), ["BTCUSDT"], lags)
    i = pd.read_parquet(OUT / "I_window.parquet")
    out["I_window"] = {arm: pools(totals(i[i.arm == arm]), ["BTCUSDT"], lags) for arm in ("window6", "window24")}
    out["headline_lags"] = {"E_h24": 12, "G_15m": 12, "window6": [12, 6], "window24": [12, 24]}
    return out


# --------------------------------------------------------------------------- item 2

def _p_two_sided(draws: np.ndarray, reps: int) -> float:
    lo = (1 + np.sum(draws <= 0)) / (reps + 1)
    hi = (1 + np.sum(draws >= 0)) / (reps + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def paired_stats(pf: pd.DataFrame, target: str, reps: int = REPS, lag: int = 12) -> dict:
    s = pf[(pf.target == target) & (pf.lag == lag)]
    per = s.groupby(["symbol", "tau_a", "tau_b"]).agg(
        Ga=("arm_g", "sum"), Gp=("prim_g", "sum"),
        Sa=("arm_s2_seed_a", "sum"), Sa2=("arm_s2_seed_b", "sum"),
        Sp=("prim_s2_seed_a", "sum"), Sp2=("prim_s2_seed_b", "sum")).reset_index()
    lq = np.log(per.Ga / per.Gp).to_numpy(float)
    sratio = ((per.Sa + per.Sa2) / (per.Sp + per.Sp2)).to_numpy(float)
    block, degen = calendar_block(per.tau_b, lq, lag)
    draws = calendar_bootstrap(per.tau_b, lambda rows: np.median(lq[rows]), block, reps,
                               _seed("T2", target, str(len(per))))
    return {"n_pairs": int(len(per)), "median_log_Q": float(np.median(lq)), "Q_median": float(np.exp(np.median(lq))),
            "ci95_log_Q": list(_ci(draws)), "p": _p_two_sided(draws, reps), "block": block,
            "seed_floor_ratio_median": float(np.median(sratio))}


def _ensemble_skill(keys, source: str, target: str) -> float:
    from ..tier1.h4 import _skill
    from .pairs import _read

    preds, ytr, y = [], [], None
    for k in keys:
        a, m = _read(k, source)
        preds.append(a["test_pred"].astype(float))
        y = a["test_y"].astype(float)
        ytr.append(float(m["y_train_mean"]))
    return _skill(y, np.mean(preds, axis=0), float(np.mean(ytr)), target)


def _best_iter(keys, source: str) -> float:
    from .pairs import _read

    return float(np.mean([np.mean(_read(k, source)[0]["best_iteration"]) for k in keys]))


def skill_compare(jobs, target: str, prereg, with_best_iter: bool = False) -> dict:
    from ..runner.jobs import job_key
    from .. import surfloor_tier1 as T
    from . import fit as F
    from .pairs import _groups

    g = _groups([j for j in jobs if j.target == target], F.key_fn)
    rows = []
    for (d, sym, tgt), gg in g.items():
        prim = _groups(T.seed_jobs(sym, ["real"], [tgt], prereg), job_key)[("real", sym, tgt)]
        for tau, kk in gg.items():
            r = {"tau": tau, "skill_arm": _ensemble_skill(kk["seed"], "tier2", tgt),
                 "skill_prim": _ensemble_skill(prim[tau]["seed"], "runner", tgt)}
            if with_best_iter:
                r["bi_ratio"] = _best_iter(kk["seed"], "tier2") / _best_iter(prim[tau]["seed"], "runner")
            rows.append(r)
    df = pd.DataFrame(rows)
    out = {"n_windows": int(len(df)), "median_skill_arm": float(df.skill_arm.median()),
           "median_skill_primary": float(df.skill_prim.median()),
           "median_skill_diff": float((df.skill_arm - df.skill_prim).median())}
    if with_best_iter:
        out["median_best_iteration_ratio"] = float(df.bi_ratio.median())
    return out


def item2(prereg, reps: int = REPS) -> dict:
    from . import fit as F

    J = F.all_jobs(prereg)
    out = {}
    for name, arm, jobs in (("H_naive", "naive", J["H_naive"]), ("J_bags1", "bags1", J["J_bags1"])):
        pf = pd.read_parquet(OUT / f"{name}.parquet")
        out[name] = {t: {**paired_stats(pf, t, reps), **skill_compare(jobs, t, prereg, with_best_iter=arm == "naive")}
                     for t in ("dir", "vol")}
    ex = totals(pd.read_parquet(OUT / "J_expanding.parquet").assign(data="real"))
    out["J_expanding_lag1_G"] = {t: ex[ex.target == t].sort_values("tau_b")[["tau_b", "G"]]
                                 .assign(G=lambda d: d.G.round(6)).values.tolist() for t in ("dir", "vol")}
    return out


# --------------------------------------------------------------------------- item 3

def jaccard(a, b) -> float:
    a, b = set(map(tuple, a)), set(map(tuple, b))
    u = len(a | b)
    return len(a & b) / u if u else np.nan


def null_jaccard(k: int = 5, n_feat: int = 16) -> float:
    """E[J] of two independent random k-subsets of the P = n(n-1)/2 pairs (hypergeometric overlap)."""
    P = n_feat * (n_feat - 1) // 2
    return float(sum(comb(k, x) * comb(P - k, k - x) / comb(P, k) * x / (2 * k - x) for x in range(k + 1)))


def _pi(sets, n_feat: int = 16) -> np.ndarray:
    idx = {(i, j): n for n, (i, j) in enumerate((i, j) for i in range(n_feat) for j in range(i + 1, n_feat))}
    v = np.zeros(len(idx))
    for s in sets:
        for p in s:
            v[idx[tuple(p)]] += 1
    return v / len(sets)


def selection_stats(sel: pd.DataFrame, target: str, k: int, reps: int = REPS, lag: int = 12,
                    stable: float = 0.6) -> dict:
    s = sel[sel.target == target]
    rows = []
    for sym, g in s.groupby("symbol"):
        by = {r.tau: r.sets for r in g.itertuples()}
        taus = sorted(by)
        for a in taus:
            b = (pd.Timestamp(a) + pd.DateOffset(months=lag)).strftime("%Y-%m-%d")
            if b not in by:
                continue
            J = np.mean([jaccard(x, y) for x in by[a] for y in by[b]])
            pa, pb = _pi(by[a]), _pi(by[b])
            sa, sb = {i for i in np.flatnonzero(pa > stable)}, {i for i in np.flatnonzero(pb > stable)}
            js = len(sa & sb) / len(sa | sb) if sa | sb else np.nan
            rows.append({"symbol": sym, "tau_b": b, "J": J, "J_stable": js,
                         "pi_corr": float(np.corrcoef(pa, pb)[0, 1]) if pa.std() > 0 and pb.std() > 0 else np.nan,
                         "n_stable_a": len(sa)})
    df = pd.DataFrame(rows)
    within = [np.mean([jaccard(x, y) for i, x in enumerate(r.sets) for y in r.sets[i + 1:]]) for r in s.itertuples()]
    J0 = null_jaccard(k)
    x = df.J.to_numpy(float)
    block, _ = calendar_block(df.tau_b, x, lag)
    draws = calendar_bootstrap(df.tau_b, lambda rows: np.median(x[rows]), block, reps, _seed("T2F", target))
    return {"n_pairs": int(len(df)), "median_J_between": float(np.median(x)), "null_J": J0,
            "ci95_J": list(_ci(draws)), "p": float((1 + np.sum(draws <= J0)) / (reps + 1)),
            "median_J_within_window": float(np.median(within)), "median_J_stable": float(df.J_stable.median()),
            "median_pi_corr": float(df.pi_corr.median()), "median_n_stable": float(df.n_stable_a.median()),
            "block": block}


def item3(prereg, reps: int = REPS) -> dict:
    sel = pd.read_json(OUT / "F_selection.json", orient="records")
    k = int(prereg["models"]["ebm_interactions"]["interactions"])
    return {t: selection_stats(sel, t, k, reps) for t in ("dir", "vol")}


# --------------------------------------------------------------------------- item 4 and report

def bh(pvals: dict, q: float = Q_BH) -> dict:
    names = sorted(pvals, key=lambda k: pvals[k])
    m = len(names)
    k_max = max([i for i, n in enumerate(names, 1) if pvals[n] <= q * i / m], default=0)
    return {n: {"p": float(pvals[n]), "rank": i, "threshold": q * i / m, "reject": i <= k_max}
            for i, n in enumerate(names, 1)}


def report(reps: int = REPS) -> dict:
    prereg = load_config("prereg")
    res = {"item1": item1(prereg), "item2": item2(prereg, reps), "item3": item3(prereg, reps)}
    ps = {f"{a}_{t}": res["item2"][a][t]["p"] for a in ("H_naive", "J_bags1") for t in ("dir", "vol")}
    ps |= {f"F_{t}": res["item3"][t]["p"] for t in ("dir", "vol")}
    res["bh"] = bh(ps)
    return res


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Tier 2 statistics (D-77)")
    ap.add_argument("--reps", type=int, default=REPS)
    a = ap.parse_args(argv)
    res = report(a.reps)
    Path(OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps(res["bh"], indent=1))
    return 0


__all__ = ["bh", "item1", "item2", "item3", "jaccard", "null_jaccard", "paired_stats", "pool_row", "report",
           "selection_stats"]
