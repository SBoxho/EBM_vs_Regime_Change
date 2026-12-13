"""H4, the early-warning test (PLAN §9.5) as pre-specified in D-75, and the final Holm family (D-72 item 5).

Inputs are cached fits and the Tier 1 pair tables; nothing is fitted here.

* :func:`window_skill`: per window, the test-month skill of the seed-ensemble mean (``Skill``) and the
  skill on the rows of the test month whose labels are observed by the next cut-off (``Skill_avail``).
* :func:`pred_distance`: d2_pred of consecutive windows on the pair X_ref of the D-57 pair statistic.
* :func:`psi`: the added month against the previous model's training window, mean over features.
* :func:`frame`, :func:`regression`, :func:`ccf`, :func:`placebo_shift`, :func:`h4`: the tests.

Run: ``python -m ebmregime.tier1.h4 report [--workers 16] [--reps 9999]`` → ``results/tier1/h4.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .. import panel as P
from ..config import load_config
from .analysis import (FAMILY, FWER, OUT, REPS, _ci, _seed, calendar_block, calendar_bootstrap, covariates,
                       h3_frame, holm, load_ebm_pairs)
from .pairs import totals

H = 8
PLACEBO_DRAWS = 999
LEADS = (0, 1, 2)
CCF_LAGS = tuple(range(-3, 4))
PSI_BINS = 10
PSI_FLOOR = 1e-4
REGRESSORS = ("D", "skill_avail_prev", "C", "log_sigma", "PSI", "D_pred")


# --------------------------------------------------------------------------- inputs from cached fits

def _groups(symbol: str, target: str, prereg) -> dict:
    """tau -> list of seed-fit keys (real data, runner cache) for ``symbol`` and ``target``."""
    from .. import surfloor_tier1 as T
    from ..runner.compare import group_jobs
    from ..runner.jobs import job_key

    jobs = T.seed_jobs(symbol, ["real"], [target], prereg)
    g = group_jobs(jobs, {j: job_key(j) for j in jobs})
    (grp,) = [v for (d, s, t), v in g.items() if d == "real" and s == symbol and t == target]
    return {tau: list(v["seed"]) for tau, v in grp.items()}


def _skill(y: np.ndarray, p: np.ndarray, clim: float, target: str) -> float:
    if len(y) == 0:
        return np.nan
    if target == "vol":
        den = np.sum((y - clim) ** 2)
        return float(1.0 - np.sum((y - p) ** 2) / den) if den > 0 else np.nan
    eps = 1e-12

    def ll(q):
        q = np.clip(q, eps, 1 - eps)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    base = ll(np.full_like(y, clim))
    return float(1.0 - ll(p) / base) if base > 0 else np.nan


def skill_task(symbol: str, target: str, tau: str, tau_next: str, keys, horizon: int = H) -> dict:
    """Skill of the seed-ensemble mean on [tau, tau_next) and on its rows with ts + (h + 1) h <= tau_next."""
    from ..runner.compare import _fit

    preds, ytr, y, ts = [], [], None, None
    for k in keys:
        arrays, meta = _fit(k)
        preds.append(arrays["test_pred"].astype(float))
        y, ts = arrays["test_y"].astype(float), np.asarray(arrays["test_ts"], dtype=np.int64)
        ytr.append(float(meta["y_train_mean"]))
    p, clim = np.mean(preds, axis=0), float(np.mean(ytr))
    cut = pd.Timestamp(tau_next, tz="UTC").value - (horizon + 1) * 3_600_000_000_000
    av = ts <= cut
    per_fit = [_skill(y, q, clim, target) for q in preds]
    return {"symbol": symbol, "target": target, "tau": tau, "n_test": int(len(y)), "n_avail": int(av.sum()),
            "skill": _skill(y, p, clim, target), "skill_avail": _skill(y[av], p[av], clim, target),
            "skill_per_fit_mean": float(np.mean(per_fit))}


def pred_task(symbol: str, target: str, tau_a: str, tau_b: str, keys_a, keys_b, prereg, horizon: int = H) -> dict:
    """d2_pred: mean over the 5 x 5 cross pairs of seed fits of mean over the pair X_ref of (eta_a - eta_b)^2.
    The X_ref is the one of the D-57 pair statistic (``tier1.pairs.pair_task``)."""
    from ..models.ebm import eval_terms_from_export
    from ..runner import compare as C

    pnl = C._panel(symbol, "real")
    ma = C._fit_mask(pnl, tau_a, target, horizon, prereg)
    mb = C._fit_mask(pnl, tau_b, target, horizon, prereg)
    pos = C._xref([ma, mb], prereg, symbol, "real", target, tau_a, tau_b, "pair")
    X = pnl.iloc[pos][P.feature_names()]

    def etas(keys):
        out = []
        for k in keys:
            arrays, _ = C._fit(k)
            out.append(float(arrays["intercept"][0]) + eval_terms_from_export(arrays, X).sum(axis=1))
        return np.stack(out)

    Ea, Eb = etas(keys_a), etas(keys_b)
    d2 = float(np.mean([np.mean((ea - eb) ** 2) for ea in Ea for eb in Eb]))
    return {"symbol": symbol, "target": target, "tau_a": tau_a, "tau_b": tau_b, "d2_pred": d2, "n_ref": int(len(pos))}


def psi_one(ref: np.ndarray, new: np.ndarray, nominal: bool) -> float:
    """PSI of ``new`` against ``ref`` (D-75 item 3): deciles of ``ref`` for continuous features, one bin per
    level for nominal ones; shares floored at 1e-4."""
    ref, new = ref[np.isfinite(ref)], new[np.isfinite(new)]
    if len(ref) == 0 or len(new) == 0:
        return np.nan
    if nominal:
        levels = np.unique(np.concatenate([ref, new]))
        p = np.array([(ref == v).mean() for v in levels])
        q = np.array([(new == v).mean() for v in levels])
    else:
        edges = np.unique(np.quantile(ref, np.arange(1, PSI_BINS) / PSI_BINS))
        p = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=len(edges) + 1) / len(ref)
        q = np.bincount(np.searchsorted(edges, new, side="right"), minlength=len(edges) + 1) / len(new)
    p, q = np.maximum(p, PSI_FLOOR), np.maximum(q, PSI_FLOOR)
    return float(np.sum((q - p) * np.log(q / p)))


def psi(pnl: pd.DataFrame, tau_prev: str, tau: str, train_months: int) -> float:
    """Mean over the features of PSI(added month [tau_prev, tau) vs the 12 months before tau_prev)."""
    t0, t1 = pd.Timestamp(tau_prev, tz="UTC"), pd.Timestamp(tau, tz="UTC")
    ok = pnl["features_ok"].to_numpy(bool)
    idx = pnl.index
    ref = ok & (idx >= t0 - pd.DateOffset(months=train_months)) & (idx < t0)
    new = ok & (idx >= t0) & (idx < t1)
    nominal = set(P.nominal_features())
    vals = [psi_one(pnl[f].to_numpy(float)[ref], pnl[f].to_numpy(float)[new], f in nominal)
            for f in P.feature_names()]
    return float(np.nanmean(vals))


def _next_tau(tau: str) -> str:
    return (pd.Timestamp(tau) + pd.DateOffset(months=1)).strftime("%Y-%m-%d")


def compute_inputs(symbols, targets=("vol", "dir"), workers: int = 16, prereg=None) -> dict:
    """Skill per window, d2_pred per consecutive pair and PSI per consecutive pair, from cached fits."""
    from joblib import Parallel, delayed

    prereg = prereg or load_config("prereg")
    tm = int(prereg["windows"]["train_months"])
    sk, pr = [], []
    for s in symbols:
        for t in targets:
            g = _groups(s, t, prereg)
            taus = sorted(g)
            sk += [delayed(skill_task)(s, t, a, b, g[a]) for a, b in zip(taus, taus[1:] + [_next_tau(taus[-1])])]
            pr += [delayed(pred_task)(s, t, a, b, g[a], g[b], prereg) for a, b in zip(taus, taus[1:])]
    par = Parallel(n_jobs=workers, verbose=0)
    skill = pd.DataFrame(par(sk))
    pred = pd.DataFrame(par(pr))
    rows = []
    for s in symbols:
        pnl = P.load_panel(s)
        taus = sorted(_groups(s, "vol", prereg))
        rows += [{"symbol": s, "tau_a": a, "tau_b": b, "PSI": psi(pnl, a, b, tm)} for a, b in zip(taus, taus[1:])]
    return {"skill": skill, "pred": pred, "psi": pd.DataFrame(rows)}


# --------------------------------------------------------------------------- the H4 frame

def frame(tot: pd.DataFrame, inputs: dict, cov: pd.DataFrame, target: str = "vol", d_target: str | None = None
          ) -> pd.DataFrame:
    """One row per consecutive pair t = (tau_a, tau_b) of a symbol: dS (Skill_t - Skill_avail_{t-1}), D
    (log G at lag 1 of ``d_target``, default ``target``), skill_avail_prev, C, log_sigma, PSI, D_pred."""
    d_target = d_target or target
    g = tot[(tot.data == "real") & (tot.target == d_target) & (tot.lag == 1)][["symbol", "tau_a", "tau_b", "G"]]
    sk = inputs["skill"][inputs["skill"].target == target]
    cur = sk[["symbol", "tau", "skill"]].rename(columns={"tau": "tau_b"})
    prev = sk[["symbol", "tau", "skill_avail"]].rename(columns={"tau": "tau_a", "skill_avail": "skill_avail_prev"})
    pr = inputs["pred"][inputs["pred"].target == target][["symbol", "tau_a", "tau_b", "d2_pred"]]
    df = (g.merge(cur, on=["symbol", "tau_b"]).merge(prev, on=["symbol", "tau_a"])
           .merge(pr, on=["symbol", "tau_a", "tau_b"]).merge(inputs["psi"], on=["symbol", "tau_a", "tau_b"])
           .merge(cov[["symbol", "tau", "C", "sigma"]].rename(columns={"tau": "tau_b"}), on=["symbol", "tau_b"],
                  how="left"))
    df["D"] = np.log(df.G)
    df["D_pred"] = np.log(df.d2_pred)
    df["log_sigma"] = np.log(df.sigma)
    df["dS"] = df.skill - df.skill_avail_prev
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["dS", *REGRESSORS])
    return df.sort_values(["symbol", "tau_b"]).reset_index(drop=True)


# --------------------------------------------------------------------------- regression

def _design(df: pd.DataFrame, regressors=REGRESSORS) -> tuple[np.ndarray, np.ndarray, list[str]]:
    syms = sorted(df.symbol.unique())
    Dm = (df.symbol.to_numpy()[:, None] == np.array(syms)[None, :]).astype(float)
    X = np.column_stack([df[r].to_numpy(float) for r in regressors] + [Dm])
    return X, df.dS.to_numpy(float), list(regressors) + [f"fe_{s}" for s in syms]


def ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta, y - X @ beta


def partial_r(X: np.ndarray, y: np.ndarray, j: int = 0) -> float:
    """Partial correlation of column j with y given the other columns (Frisch-Waugh); equals
    t_j / sqrt(t_j^2 + df) of the OLS."""
    others = np.delete(X, j, axis=1)
    rx = X[:, j] - others @ np.linalg.lstsq(others, X[:, j], rcond=None)[0]
    ry = y - others @ np.linalg.lstsq(others, y, rcond=None)[0]
    den = np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2))
    return float(np.sum(rx * ry) / den) if den > 0 else np.nan


def newey_west_se(X: np.ndarray, resid: np.ndarray, keys, lag: int) -> np.ndarray:
    """HAC (Bartlett) standard errors with time = calendar key: scores are summed over the rows of a key."""
    uk, inv = np.unique(np.asarray(keys), return_inverse=True)
    sc = np.zeros((len(uk), X.shape[1]))
    np.add.at(sc, inv, X * resid[:, None])
    S = sc.T @ sc
    for l in range(1, int(lag) + 1):
        w = 1.0 - l / (lag + 1.0)
        G = sc[l:].T @ sc[:-l]
        S += w * (G + G.T)
    B = np.linalg.pinv(X.T @ X)
    return np.sqrt(np.diag(B @ S @ B))


def regression(df: pd.DataFrame, alpha: float, reps: int = REPS, seed: int | None = None, multiplier: float = 1.0,
               bound: float = 0.2) -> dict:
    """D-75 test 3 and the decision branches of item 5 (without the placebo, which :func:`h4` adds)."""
    X, y, names = _design(df)
    beta, resid = ols(X, y)
    block, degen = calendar_block(df.tau_b, resid, 1, multiplier)

    def stat(rows):
        Xr, yr = X[rows], y[rows]
        keep = Xr[:, len(REGRESSORS):].sum(axis=0) > 0          # a symbol may be absent from a draw
        Xr = np.column_stack([Xr[:, :len(REGRESSORS)], Xr[:, len(REGRESSORS):][:, keep]])
        return ols(Xr, yr)[0][0], partial_r(Xr, yr, 0)

    s = _seed("H4", f"x{multiplier:g}") if seed is None else seed
    draws = np.array([stat(r) for r in _rows_draws(df.tau_b, block, reps, s)])
    b_d, pr_d = draws[:, 0], draws[:, 1]
    p_b = float((1 + np.sum(b_d >= 0)) / (reps + 1))
    pr = partial_r(X, y, 0)
    lo, hi = _ci(pr_d, 1.0 - 2.0 * alpha)
    nw = newey_west_se(X, resid, df.tau_b, int(np.ceil(block)))
    return {"n": int(len(df)), "symbols": {k: int(v) for k, v in df.symbol.value_counts().sort_index().items()},
            "coef": {n: float(v) for n, v in zip(names, beta)}, "b": float(beta[0]), "ci95_b": list(_ci(b_d)),
            "p_b": p_b, "partial_r": pr, "partial_r_ci": [lo, hi], "partial_r_ci_level": 1.0 - 2.0 * alpha,
            "no_useful": bool(-bound < lo and hi < bound), "block": block, "block_degenerate": degen,
            "newey_west": {"se_b": float(nw[0]), "t_b": float(beta[0] / nw[0]) if nw[0] > 0 else np.nan,
                           "lag": int(np.ceil(block))}}


def _rows_draws(keys, block: float, reps: int, seed: int):
    """Row positions of each calendar stationary-bootstrap draw (as ``analysis.calendar_bootstrap``)."""
    out = []
    calendar_bootstrap(keys, lambda rows: out.append(rows) or 0.0, block, reps, seed)
    return out


# --------------------------------------------------------------------------- CCF and placebos

def _demeaned(df: pd.DataFrame, col: str) -> dict:
    return {s: (g[col].to_numpy(float) - g[col].mean()) for s, g in df.groupby("symbol", sort=True)}


def r_lag(d: dict, s_: dict, k: int) -> float:
    """corr(D_t, dS_{t+k}) pooled over symbols, on series demeaned within symbol."""
    xs, ys = [], []
    for sym in d:
        x, y = d[sym], s_[sym]
        n = len(x)
        if k >= 0:
            xs.append(x[:n - k]), ys.append(y[k:])
        else:
            xs.append(x[-k:]), ys.append(y[:n + k])
    x, y = np.concatenate(xs), np.concatenate(ys)
    den = np.sqrt(np.sum(x ** 2) * np.sum(y ** 2))
    return float(np.sum(x * y) / den) if den > 0 else np.nan


def T_stat(d: dict, s_: dict, leads=LEADS) -> float:
    """max over k in leads of -r(k): the decay direction of b < 0 (D-75 test 2)."""
    return float(max(-r_lag(d, s_, k) for k in leads))


def ccf(df: pd.DataFrame, reps: int = REPS, seed: int | None = None) -> dict:
    d, s_ = _demeaned(df, "D"), _demeaned(df, "dS")
    obs = {k: r_lag(d, s_, k) for k in CCF_LAGS}
    block, _ = calendar_block(df.tau_b, df.D.to_numpy(float), 1)
    rng = np.random.default_rng(_seed("H4", "ccf") if seed is None else seed)
    from arch.bootstrap import StationaryBootstrap

    draws = {k: [] for k in CCF_LAGS}
    syms = sorted(d)
    n = {sy: len(d[sy]) for sy in syms}
    bss = {sy: StationaryBootstrap(block, np.arange(n[sy]), seed=rng) for sy in syms}
    gens = {sy: bss[sy].bootstrap(reps) for sy in syms}
    for _ in range(reps):
        idx = {sy: next(gens[sy])[0][0] for sy in syms}
        dd = {sy: d[sy][idx[sy]] - d[sy][idx[sy]].mean() for sy in syms}
        ss = {sy: s_[sy][idx[sy]] - s_[sy][idx[sy]].mean() for sy in syms}
        for k in CCF_LAGS:
            draws[k].append(r_lag(dd, ss, k))
    return {str(k): {"r": obs[k], "ci95": list(_ci(np.array(draws[k])))} for k in CCF_LAGS} | {"block": block}


def placebo_shift(df: pd.DataFrame, draws: int = PLACEBO_DRAWS, min_shift: int = 6, seed: int | None = None) -> dict:
    """Circular shifts of each symbol's D by its own offset in [min_shift, n_s - min_shift] (D-75 test 2)."""
    d, s_ = _demeaned(df, "D"), _demeaned(df, "dS")
    T = T_stat(d, s_)
    rng = np.random.default_rng(_seed("H4", "placebo") if seed is None else seed)
    Ts = np.empty(draws)
    for i in range(draws):
        dd = {sy: np.roll(x, int(rng.integers(min_shift, len(x) - min_shift + 1))) for sy, x in d.items()}
        Ts[i] = T_stat(dd, s_)
    return {"T": T, "p": float(np.sum(Ts >= T) / draws), "draws": draws, "min_shift": min_shift,
            "T_null_median": float(np.median(Ts)), "T_null_q95": float(np.quantile(Ts, 0.95))}


def placebo_block_perm(df: pd.DataFrame, block: float, draws: int = PLACEBO_DRAWS, seed: int | None = None) -> dict:
    """Second placebo: within each symbol, D in blocks of length round(block), blocks permuted."""
    d, s_ = _demeaned(df, "D"), _demeaned(df, "dS")
    T = T_stat(d, s_)
    L = max(1, int(round(block)))
    rng = np.random.default_rng(_seed("H4", "blockperm") if seed is None else seed)
    Ts = np.empty(draws)
    for i in range(draws):
        dd = {}
        for sy, x in d.items():
            blocks = [x[j:j + L] for j in range(0, len(x), L)]
            dd[sy] = np.concatenate([blocks[j] for j in rng.permutation(len(blocks))])
        Ts[i] = T_stat(dd, s_)
    return {"T": T, "p": float(np.sum(Ts >= T) / draws), "block": L}


# --------------------------------------------------------------------------- H4 and the family

def h4(tot: pd.DataFrame, inputs: dict, cov: pd.DataFrame, other_p: dict, reps: int = REPS) -> dict:
    df = frame(tot, inputs, cov, "vol")
    shift = placebo_shift(df)
    # final Holm over the five; alpha_H4 is the level of H4's rank (D-72 item 5)
    reg0 = regression(df, alpha=FWER / len(FAMILY), reps=reps)
    p_h4 = max(reg0["p_b"], shift["p"])
    fam = holm({**other_p, "H4": p_h4})
    a = fam["H4"]["level"]
    reg = regression(df, alpha=a, reps=reps) if a != FWER / len(FAMILY) else reg0
    if reg["b"] < 0 and p_h4 <= a:
        dec = "early warning"
    elif reg["no_useful"]:
        dec = "no useful early warning"
    else:
        dec = "inconclusive"
    out = {"n": reg["n"], "symbols": reg["symbols"], "regression": reg, "placebo_shift": shift,
           "placebo_block_perm": placebo_block_perm(df, reg["block"]), "ccf": ccf(df, reps=min(reps, 1999)),
           "p_H4": p_h4, "alpha_H4": a, "decision": dec}
    # sensitivities (reported, not gating)
    out["sens_2x_block"] = {k: regression(df, alpha=a, reps=reps, multiplier=2.0)[k] for k in ("b", "ci95_b", "p_b", "block")}
    r3 = h3_frame(tot, cov).rename(columns={"tau": "tau_b"})[["symbol", "tau_b", "log_r"]]
    dfr = df.merge(r3, on=["symbol", "tau_b"]).assign(D=lambda x: x.log_r)
    out["sens_log_r"] = {k: regression(dfr, alpha=a, reps=reps)[k] for k in ("n", "b", "ci95_b", "p_b")}
    dfs = frame(tot, inputs, cov, "vol", d_target="shuf")
    out["placebo_explanations"] = {k: regression(dfs, alpha=a, reps=reps)[k] for k in ("n", "b", "ci95_b", "p_b")}
    dfd = frame(tot, inputs, cov, "dir")
    out["exploratory_dir"] = {k: regression(dfd, alpha=a, reps=reps)[k]
                              for k in ("n", "b", "ci95_b", "p_b", "partial_r", "partial_r_ci")}
    out["skill_summary"] = (inputs["skill"].groupby(["target", "symbol"]).skill.median().unstack().to_dict())
    return out, fam


def report(workers: int = 16, reps: int = REPS, out_dir: Path = OUT) -> dict:
    pf = load_ebm_pairs()
    tot = totals(pf)
    syms = sorted(tot[tot.data == "real"].symbol.unique())
    cov = pd.concat([covariates(s) for s in syms], ignore_index=True)
    inp_path = Path(out_dir) / "h4_inputs.parquet"
    if inp_path.exists():
        allin = pd.read_parquet(inp_path)
        inputs = {k: allin[allin.kind == k].drop(columns="kind").dropna(axis=1, how="all") for k in ("skill", "pred", "psi")}
    else:
        inputs = compute_inputs(syms, workers=workers)
        pd.concat([v.assign(kind=k) for k, v in inputs.items()], ignore_index=True).to_parquet(inp_path)
    prev = json.loads((Path(out_dir) / "analysis.json").read_text(encoding="utf-8"))
    other = {"H1-vol": prev["H1-vol"]["pooled"]["p"], "H2": prev["H2"]["p"], "H3": prev["H3"]["p"], "H5": prev["H5"]["p"]}
    res, fam = h4(tot, inputs, cov, other, reps)
    decisions = {"H1-vol": prev["H1-vol"]["pooled"], "H2": prev["H2"], "H3": prev["H3"], "H5": prev["H5"]}
    return {"H4": res, "family_final": fam, "other_inputs": other,
            "note": "Final Holm over H1-vol, H2, H3, H4, H5 (D-72 item 5). Other hypotheses' branches are "
                    "re-read at their final Holm level in the D-76 entry.",
            "prev_decisions": {k: v.get("decision") for k, v in decisions.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="H4 early warning and final Holm family (D-75)")
    ap.add_argument("cmd", choices=["report"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--out", default=str(OUT / "h4.json"))
    a = ap.parse_args(argv)
    res = report(a.workers, a.reps)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"H4": {k: res["H4"][k] for k in ("n", "p_H4", "alpha_H4", "decision")},
                      "family_final": res["family_final"]}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
