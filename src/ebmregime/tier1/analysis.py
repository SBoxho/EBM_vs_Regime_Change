"""Tier 1 confirmatory statistics as pre-specified in D-72 (H1-vol, H2, H3, H5) and the Holm
mechanics of the D-70 family. Outside every fit-code hash.

Inputs are per-pair totals (:func:`tier1.pairs.totals`: symbol, data, target, lag, tau_a, tau_b, G, S)
of EBM and of the baselines, so every function runs on synthetic frames in tests. :func:`main`
(``report``) reads the Tier 1 pair files and writes ``results/tier1/analysis.json``.

* **H1-vol** (item 1): D-62 pooled rank over BTC and ETH jointly (member i = surrogate i of both
  symbols), Delta = 12; the shifted-null p_upper(c) / p_lower(c) (real G divided by c, all members
  re-ranked) at c = 1, 1.25, 0.8; decision :func:`h1_decision`. Each floor symbol alone is reported;
  XRP and SOL get the borrowed-reference M only (:func:`borrowed_ratio`).
* **H2** (item 3): share(p) = S_real(p) / mean surrogate G(p) at Delta = 12, median over the pairs of
  BTC and ETH, stationary bootstrap over calendar tau_a with the same blocks for both symbols.
* **H3** (item 2): log r_t = a + b C_t + c log sigma_tau + symbol FE, Delta = 1, vol; r_t referenced to
  the symbol's own surrogates (BTC, ETH) or to the BTC + ETH surrogates (XRP, SOL); bootstrap over
  calendar tau_t with the same blocks for all symbols.
* **H5** (item 4): d_m(p) = log r_EBM(p) - log r_m(p) at Delta = 12, median over the BTC and ETH
  pairs, for m = XGB and LR; two-sided bootstrap p; H5 p = min(1, 2 min(p_XGB, p_LR)).
* **Holm** (item 5): :func:`holm`, and :func:`interim_levels` until H4 exists.

Bootstrap block length (PLAN §9.1): ``stats.bootstrap.block_length`` (b_sb, floor max(3, Delta)) of
the series of per-calendar means (across symbols) of the statistic's per-row input (share, d; for H3
the OLS residual), so the blocks are calendar blocks shared by all symbols.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import REPO_ROOT, load_config
from ..surfloor import pooled_stats
from .pairs import OUT, totals, wide

FLOOR_SYMBOLS = ("BTCUSDT", "ETHUSDT")
N_SUR_VOL, N_SUR_DIR, N_SUR_BASE = 120, 20, 20       # D-71, D-72 item 4
H1_HI, H1_LO = 1.25, 0.8
H5_EQ = float(np.log(1.25))
REPS = 9999
FWER = 0.05
FAMILY = ("H1-vol", "H2", "H3", "H4", "H5")


def members(n_sur: int) -> list[str]:
    return ["real"] + [f"surrogate:{i}" for i in range(n_sur)]


def _seed(*parts) -> int:
    from ..splits import stable_seed

    return stable_seed(int(load_config("prereg")["replicates"]["base_seed"]), "tier1_analysis", *parts)


# --------------------------------------------------------------------------- pooled rank (D-62)

def rank_test(w: pd.DataFrame, c: float = 1.0, member: str = "real") -> dict:
    """D-62 pooled rank of ``member`` in the pool ``w`` (pairs x members) after dividing its G by c."""
    v = w.dropna().copy()
    v[member] = v[member] / float(c)
    st = pooled_stats(v)
    U = st["U"]
    k = len(U)
    u0 = float(U[member])
    return {"c": float(c), "k": k, "n_pairs": int(st.loc[member, "n"]), "U": u0, "M": float(st.loc[member, "M"]),
            "rank": int(1 + (U.drop(member) > u0).sum()),
            "p_upper": float((U >= u0).sum() / k), "p_lower": float((U <= u0).sum() / k)}


def h1_decision(t: dict, alpha: float) -> str:
    """D-72 item 1 decision from the shifted-null tests ``t`` (keys "1", "1.25", "0.8")."""
    if t["1.25"]["p_upper"] <= alpha:
        return "drift"
    if t["1.25"]["p_lower"] <= alpha and t["0.8"]["p_upper"] <= alpha:
        if t["1"]["p_upper"] <= alpha or t["1"]["p_lower"] <= alpha:
            return "stable: detectable but practically negligible drift"
        return "stable up to retraining noise"
    return "inconclusive"


def _complete(w: pd.DataFrame, what: str) -> pd.DataFrame:
    if w.empty or w.isna().any().any():
        bad = w.columns[w.isna().any()].tolist() if not w.empty else list(w.columns)
        raise ValueError(f"{what}: incomplete pool (members with missing pairs: {bad[:5]})")
    return w


def h1_block(w: pd.DataFrame) -> dict:
    t = {str(c): rank_test(w, c) for c in (1.0, H1_HI, H1_LO)}
    t = {"1": t["1.0"], "1.25": t["1.25"], "0.8": t["0.8"]}
    return {"n_pairs": t["1"]["n_pairs"], "k": t["1"]["k"], "M": t["1"]["M"], "U": t["1"]["U"],
            "rank": t["1"]["rank"], "p": t["1.25"]["p_upper"], "tests": t}


def borrowed_ratio(tot: pd.DataFrame, symbol: str, target: str, lag: int, n_sur: int,
                   ref_symbols=FLOOR_SYMBOLS) -> pd.Series:
    """r(p) = G_real(p) / median of the ``ref_symbols`` surrogate G at the same (tau_a, tau_b)."""
    sur = members(n_sur)[1:]
    s = tot[(tot.target == target) & (tot.lag == int(lag))]
    real = s[(s.symbol == symbol) & (s.data == "real")].set_index(["tau_a", "tau_b"]).G
    ref = s[s.symbol.isin(list(ref_symbols)) & s.data.isin(sur)].groupby(["tau_a", "tau_b"]).G.median()
    return (real / ref.reindex(real.index)).dropna()


def h1_vol(tot: pd.DataFrame, n_sur: int = N_SUR_VOL, lag: int = 12, alpha: float = FWER / 5) -> dict:
    mem = members(n_sur)
    out = {"lag": lag, "alpha": alpha,
           "pooled": h1_block(_complete(wide(tot, "vol", lag, mem, FLOOR_SYMBOLS), "H1-vol pooled"))}
    out["decision"] = h1_decision(out["pooled"]["tests"], alpha)
    for s in FLOOR_SYMBOLS:
        out[s] = h1_block(_complete(wide(tot, "vol", lag, mem, [s]), f"H1-vol {s}"))
    others = sorted(set(tot[tot.data == "real"].symbol) - set(FLOOR_SYMBOLS))
    out["exploratory"] = {}
    for s in others:
        r = borrowed_ratio(tot, s, "vol", lag, n_sur)
        out["exploratory"][s] = {"n_pairs": int(len(r)), "M": float(np.median(r)) if len(r) else np.nan}
    return out


# --------------------------------------------------------------------------- calendar bootstrap

def calendar_block(keys, x, delta: int, multiplier: float = 1.0) -> tuple[float, bool]:
    from ..stats.bootstrap import block_length

    s = pd.Series(np.asarray(x, dtype=float)).groupby(np.asarray(keys)).mean().sort_index()
    return block_length(s.to_numpy(), delta, multiplier)


def calendar_bootstrap(keys, stat_fn, block: float, reps: int = REPS, seed: int = 0) -> np.ndarray:
    """Stationary bootstrap of the calendar index; a draw takes every row (all symbols) of each drawn
    calendar key. ``stat_fn(rows)`` gets row positions."""
    from arch.bootstrap import StationaryBootstrap

    uk, inv = np.unique(np.asarray(keys), return_inverse=True)
    groups = [np.flatnonzero(inv == t) for t in range(len(uk))]
    bs = StationaryBootstrap(block, np.arange(len(uk)), seed=np.random.default_rng(seed))
    out = np.empty(reps)
    for b, (pos, _) in enumerate(bs.bootstrap(reps)):
        out[b] = stat_fn(np.concatenate([groups[t] for t in pos[0]]))
    return out


def _ci(draws: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1.0 - level) / 2.0
    lo, hi = np.quantile(draws, [a, 1.0 - a])
    return float(lo), float(hi)


def _boot_median(keys, x, delta, reps, seed, multiplier=1.0):
    x = np.asarray(x, dtype=float)
    block, degen = calendar_block(keys, x, delta, multiplier)
    draws = calendar_bootstrap(keys, lambda rows: np.median(x[rows]), block, reps, seed)
    return draws, block, degen


# --------------------------------------------------------------------------- H2

def h2(tot: pd.DataFrame, n_sur: int = N_SUR_VOL, lag: int = 12, alpha: float = FWER / 5, reps: int = REPS,
       seed: int | None = None, bands=None) -> dict:
    """D-72 item 3: seed share under the surrogate floor (mean), median over the floor symbols' pairs."""
    bands = bands or load_config("prereg")["hypotheses"]["h2"]
    lo_band, hi_band = float(bands["reliable_ci_upper_below"]), float(bands["matters_ci_lower_above"])
    sur = members(n_sur)[1:]
    s = tot[(tot.target == "vol") & (tot.lag == int(lag)) & tot.symbol.isin(FLOOR_SYMBOLS)]
    key = ["symbol", "tau_a", "tau_b"]
    real = s[s.data == "real"].set_index(key).S
    g = s[s.data.isin(sur)].groupby(key).G
    cnt = g.size().reindex(real.index)
    if cnt.isna().any() or (cnt != n_sur).any():
        raise ValueError(f"H2: every pair needs {n_sur} surrogate G")
    share = (real / g.mean().reindex(real.index))
    share_med = (real / g.median().reindex(real.index))
    keys = share.index.get_level_values("tau_a")
    draws, block, degen = _boot_median(keys, share.to_numpy(), lag, reps, _seed("H2") if seed is None else seed)
    p_rel = float((1 + np.sum(draws >= lo_band)) / (reps + 1))
    p_mat = float((1 + np.sum(draws <= hi_band)) / (reps + 1))
    lo, hi = _ci(draws)
    dec = ("a single default fit is algorithmically reliable" if p_rel <= alpha else
           "retraining noise alone matters" if p_mat <= alpha else "report the estimate")
    return {"n_pairs": int(len(share)), "est": float(np.median(share)), "est_median_ref": float(np.median(share_med)),
            "ci95": [lo, hi], "block": block, "block_degenerate": degen, "p": p_rel, "p_matters": p_mat,
            "alpha": alpha, "decision": dec,
            "by_symbol": {k: float(np.median(v)) for k, v in share.groupby(level="symbol")}}


# --------------------------------------------------------------------------- H3

def h3_frame(tot: pd.DataFrame, cov: pd.DataFrame, n_sur: int = N_SUR_VOL, target: str = "vol", lag: int = 1
             ) -> pd.DataFrame:
    """Rows (symbol, tau = tau_b, log_r, C, log_sigma): r_t = G_real / median surrogate G at the pair,
    own surrogates for the floor symbols, BTC + ETH surrogates otherwise (D-72 item 2). ``cov`` has
    columns symbol, tau, C, sigma."""
    sur = members(n_sur)[1:]
    s = tot[(tot.target == target) & (tot.lag == int(lag))]
    rows = []
    for symbol in sorted(s[s.data == "real"].symbol.unique()):
        real = s[(s.symbol == symbol) & (s.data == "real")].set_index(["tau_a", "tau_b"]).G
        if symbol in FLOOR_SYMBOLS:
            g = s[(s.symbol == symbol) & s.data.isin(sur)].groupby(["tau_a", "tau_b"]).G
            if (g.size().reindex(real.index) != n_sur).any():
                raise ValueError(f"H3 {symbol}: every pair needs {n_sur} surrogate G")
            ref = g.median()
        else:
            ref = s[s.symbol.isin(FLOOR_SYMBOLS) & s.data.isin(sur)].groupby(["tau_a", "tau_b"]).G.median()
        r = real / ref.reindex(real.index)
        rows.append(pd.DataFrame({"symbol": symbol, "tau": real.index.get_level_values("tau_b"),
                                  "log_r": np.log(r.to_numpy())}))
    df = pd.concat(rows, ignore_index=True)
    df = df.merge(cov[["symbol", "tau", "C", "sigma"]], on=["symbol", "tau"], how="left")
    df["log_sigma"] = np.log(df.sigma)
    return df.replace([np.inf, -np.inf], np.nan).dropna(subset=["log_r", "C", "log_sigma"]).reset_index(drop=True)


def ols_fe(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """OLS of log_r on C, log_sigma and one dummy per symbol (no separate intercept). Returns
    ``(beta, resid)`` with beta[0] = b (C), beta[1] = c (log sigma)."""
    syms = sorted(df.symbol.unique())
    D = (df.symbol.to_numpy()[:, None] == np.array(syms)[None, :]).astype(float)
    X = np.column_stack([df.C.to_numpy(float), df.log_sigma.to_numpy(float), D])
    y = df.log_r.to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta, y - X @ beta


def h3_fit(df: pd.DataFrame, alpha: float = FWER / 5, reps: int = REPS, seed: int | None = None,
           multiplier: float = 1.0, null_sd: float | None = None) -> dict:
    null_sd = float(load_config("prereg")["hypotheses"]["h3"]["null_upper_sd_per_unit_C"]) if null_sd is None \
        else null_sd
    beta, resid = ols_fe(df)
    block, degen = calendar_block(df.tau, resid, 1, multiplier)
    C, ls, lr, sy = df.C.to_numpy(float), df.log_sigma.to_numpy(float), df.log_r.to_numpy(float), df.symbol.to_numpy()

    def stat(rows):
        return ols_fe(pd.DataFrame({"C": C[rows], "log_sigma": ls[rows], "log_r": lr[rows], "symbol": sy[rows]}))[0][0]

    draws = calendar_bootstrap(df.tau, stat, block, reps, _seed("H3", f"x{multiplier:g}") if seed is None else seed)
    p = float((1 + np.sum(draws <= 0)) / (reps + 1))
    lo, hi = _ci(draws)
    sd = float(np.std(lr, ddof=1))
    not_conc = bool(lo <= 0 <= hi and hi < null_sd * sd)
    dec = "concentrated" if p <= alpha else "not concentrated" if not_conc else "inconclusive"
    return {"n": int(len(df)), "symbols": {k: int(v) for k, v in df.symbol.value_counts().sort_index().items()},
            "b": float(beta[0]), "c": float(beta[1]), "ci95": [lo, hi], "p": p, "sd_log_r": sd,
            "null_bound": null_sd * sd, "block": block, "block_degenerate": degen, "alpha": alpha, "decision": dec}


def h3_surrogate_slopes(tot: pd.DataFrame, cov: pd.DataFrame, n_sur: int = N_SUR_VOL, lag: int = 1) -> dict:
    """Descriptive (D-72 item 2): each floor-symbol surrogate's log r_s(t) (referenced to the other
    surrogates) regressed on the real C and sigma with symbol FE; b of the BTC + ETH real fit ranked."""
    sur = members(n_sur)[1:]
    s = tot[(tot.target == "vol") & (tot.lag == int(lag)) & tot.symbol.isin(FLOOR_SYMBOLS)]
    w = s.pivot_table(index=["symbol", "tau_a", "tau_b"], columns="data", values="G", aggfunc="first")
    W = w[sur].to_numpy(float)
    covk = cov.set_index(["symbol", "tau"])[["C", "sigma"]]
    base = pd.DataFrame({"symbol": w.index.get_level_values("symbol"), "tau": w.index.get_level_values("tau_b")})
    base = base.join(covk, on=["symbol", "tau"])
    bs = []
    for i in range(W.shape[1]):
        ref = np.median(np.delete(W, i, axis=1), axis=1)
        df = base.assign(log_r=np.log(W[:, i] / ref), log_sigma=np.log(base.sigma)).dropna()
        bs.append(ols_fe(df)[0][0])
    real = h3_frame(tot[tot.symbol.isin(FLOOR_SYMBOLS)], cov, n_sur, lag=lag)
    b_real = float(ols_fe(real)[0][0])
    bs = np.asarray(bs)
    return {"b_real_btc_eth": b_real, "rank": int(1 + np.sum(bs > b_real)), "k": int(len(bs) + 1),
            "b_sur_median": float(np.median(bs)), "b_sur_q025_q975": [float(np.quantile(bs, .025)),
                                                                     float(np.quantile(bs, .975))]}


def covariates(symbol: str, prereg=None, panel: pd.DataFrame | None = None, daily: pd.DataFrame | None = None
               ) -> pd.DataFrame:
    """C_t (r1_vol_2y, ``regimes.regime_change_covariates``) and sigma_tau (R1's trailing 30-day vol s on
    the day before tau) for every tau of the symbol's schedule."""
    from .. import panel as P
    from ..regimes import regime_change_covariates
    from ..runner.jobs import grid_taus

    prereg = prereg or load_config("prereg")
    taus = grid_taus(symbol, prereg)
    ts = pd.DatetimeIndex([pd.Timestamp(t, tz="UTC") for t in taus])
    pnl = P.load_panel(symbol) if panel is None else panel
    cov = regime_change_covariates(pnl[prereg["hypotheses"]["h3"]["regime"]], ts, int(prereg["windows"]["train_months"]))
    if daily is None:
        from ..data import store
        from ..regimes import daily_inputs, daily_regimes
        from ..series import hourly_inputs

        h = hourly_inputs(store.load("grid_15m", symbol), store.load("bars_1h", symbol))
        daily = daily_regimes(daily_inputs(h), prereg["regimes"])
    sigma = daily["s"].reindex(ts.floor("D") - pd.Timedelta(days=1)).to_numpy(float)
    return pd.DataFrame({"symbol": symbol, "tau": taus, "C": cov["C"].to_numpy(float), "sigma": sigma})


def h3(tot: pd.DataFrame, cov: pd.DataFrame, n_sur: int = N_SUR_VOL, alpha: float = FWER / 5, reps: int = REPS
       ) -> dict:
    df = h3_frame(tot, cov, n_sur)
    out = h3_fit(df, alpha, reps)
    out["block_x2"] = {k: v for k, v in h3_fit(df, alpha, reps, multiplier=2.0).items()
                       if k in ("ci95", "p", "block", "decision")}
    fl = df[df.symbol.isin(FLOOR_SYMBOLS)]
    out["btc_eth_only"] = {k: v for k, v in h3_fit(fl, alpha, reps).items()
                           if k in ("n", "b", "ci95", "p", "decision")}
    out["surrogate_slopes"] = h3_surrogate_slopes(tot, cov, n_sur)
    return out


# --------------------------------------------------------------------------- H5

def log_ratio(tot: pd.DataFrame, n_sur: int, lag: int = 12, target: str = "vol", symbols=FLOOR_SYMBOLS) -> pd.Series:
    """log r(p) = log G_real(p) - log median surrogate G(p), indexed (symbol, tau_a, tau_b)."""
    sur = members(n_sur)[1:]
    key = ["symbol", "tau_a", "tau_b"]
    s = tot[(tot.target == target) & (tot.lag == int(lag)) & tot.symbol.isin(list(symbols))]
    real = s[s.data == "real"].set_index(key).G
    g = s[s.data.isin(sur)].groupby(key).G
    if (g.size().reindex(real.index) != n_sur).any():
        raise ValueError(f"log_ratio: every pair needs {n_sur} surrogate G")
    return np.log(real / g.median().reindex(real.index))


def snr(pf: pd.DataFrame, n_sur: int, lag: int = 12, target: str = "vol", symbols=FLOOR_SYMBOLS) -> float:
    """Median over (pair, feature) of A^2 / sigma^2_sur, with A^2 = mean of the real pair's a2_a, a2_b and
    sigma^2_sur = 1/2 mean surrogate g_j (D-57 definition, amplitudes on the pair X_ref)."""
    sur = members(n_sur)[1:]
    key = ["symbol", "tau_a", "tau_b", "feature"]
    s = pf[(pf.target == target) & (pf.lag == int(lag)) & pf.symbol.isin(list(symbols))]
    real = s[s.data == "real"].set_index(key)
    a2 = 0.5 * (real.a2_a + real.a2_b)
    s2 = 0.5 * s[s.data.isin(sur)].groupby(key).g.mean()
    return float(np.median((a2 / s2.reindex(a2.index)).dropna()))


def paired_difference(lr_e: pd.Series, lr_m: pd.Series, lag: int, alpha: float, reps: int, seed: int) -> dict:
    if not lr_e.index.sort_values().equals(lr_m.index.sort_values()):
        raise ValueError("H5: EBM and baseline pairs differ")
    d = (lr_e - lr_m.reindex(lr_e.index))
    keys = d.index.get_level_values("tau_a")
    draws, block, degen = _boot_median(keys, d.to_numpy(), lag, reps, seed)
    n1 = reps + 1
    p_two = float(min(1.0, 2.0 * min(1 + np.sum(draws <= 0), 1 + np.sum(draws >= 0)) / n1))
    p_eq = float(max((1 + np.sum(draws >= H5_EQ)) / n1, (1 + np.sum(draws <= -H5_EQ)) / n1))
    lo, hi = _ci(draws)
    a = alpha / 2.0                                        # Bonferroni over the two comparisons
    dec = ("model-specific" if p_two <= a else "drift is a property of the data" if p_eq <= a else "inconclusive")
    return {"n_pairs": int(len(d)), "est": float(np.median(d)), "ci95": [lo, hi], "p": p_two, "p_equivalence": p_eq,
            "block": block, "block_degenerate": degen, "decision": dec}


def h5(ebm_tot: pd.DataFrame, base_tots: dict, n_sur_ebm: int = N_SUR_VOL, n_sur_base: int = N_SUR_BASE,
       lag: int = 12, alpha: float = FWER / 5, reps: int = REPS, ebm_pf=None, base_pfs=None) -> dict:
    lr_e = log_ratio(ebm_tot, n_sur_ebm, lag)
    out = {"alpha": alpha, "lag": lag, "models": {}}
    for m, t in base_tots.items():
        out["models"][m] = paired_difference(lr_e, log_ratio(t, n_sur_base, lag), lag, alpha, reps, _seed("H5", m))
    ps = [v["p"] for v in out["models"].values()]
    out["p"] = float(min(1.0, len(ps) * min(ps)))
    if ebm_pf is not None and base_pfs is not None:
        out["snr"] = {"ebm": snr(ebm_pf, n_sur_ebm, lag), **{m: snr(pf, n_sur_base, lag) for m, pf in base_pfs.items()}}
    return out


# --------------------------------------------------------------------------- Holm

def holm(pvals: dict, fwer: float = FWER) -> dict:
    """Holm step-down over ``pvals`` (name -> p): the k-th smallest is rejected if it and every smaller
    one satisfy p_(i) <= fwer / (m - i + 1). Returns per name p, rank, level and reject."""
    names = sorted(pvals, key=lambda k: (pvals[k], k))
    m = len(names)
    out, going = {}, True
    for i, k in enumerate(names, start=1):
        level = fwer / (m - i + 1)
        going = going and pvals[k] <= level
        out[k] = {"p": float(pvals[k]), "rank": i, "level": level, "reject": bool(going)}
    return out


def interim_levels(pvals: dict, m: int = len(FAMILY), fwer: float = FWER) -> dict:
    """Before H4 exists (D-72 item 5): each p against the Bonferroni bound fwer / m, which implies Holm
    rejection whatever the missing members give."""
    a = fwer / m
    return {k: {"p": float(p), "level": a, "reject": bool(p <= a)} for k, p in pvals.items()}


# --------------------------------------------------------------------------- report

SURF = REPO_ROOT / "results" / "surfloor"


def load_ebm_pairs(tier1_dir: Path = OUT, surf_dir: Path = SURF) -> pd.DataFrame:
    """EBM per-feature pair rows: real (all symbols) and ETH perm from ``results/tier1``; BTC perm from
    the slice (``perm_control_pairs`` surrogates 0-19, ``perm_ext_vol_pairs`` 20-119)."""
    from .pairs import with_symbol

    parts = [pd.read_parquet(Path(tier1_dir) / "ebm_real_pairs.parquet"),
             pd.read_parquet(Path(tier1_dir) / "ebm_perm_eth_pairs.parquet")]
    ctl = with_symbol(pd.read_parquet(Path(surf_dir) / "perm_control_pairs.parquet"))
    parts += [ctl[ctl.data.str.startswith("surrogate:")],
              with_symbol(pd.read_parquet(Path(surf_dir) / "perm_ext_vol_pairs.parquet"))]
    return pd.concat(parts, ignore_index=True)


def report(reps: int = REPS, tier1_dir: Path = OUT, surf_dir: Path = SURF) -> dict:
    pf = load_ebm_pairs(tier1_dir, surf_dir)
    tot = totals(pf)
    syms = sorted(tot[tot.data == "real"].symbol.unique())
    cov = pd.concat([covariates(s) for s in syms], ignore_index=True)
    base_pf = {m: pd.concat([pd.read_parquet(Path(tier1_dir) / f"{m}_real_pairs.parquet"),
                             pd.read_parquet(Path(tier1_dir) / f"{m}_sur_pairs.parquet")], ignore_index=True)
               for m in ("xgb", "linear")}
    a = FWER / len(FAMILY)
    res = {"H1-vol": h1_vol(tot, alpha=a), "H2": h2(tot, alpha=a, reps=reps), "H3": h3(tot, cov, alpha=a, reps=reps),
           "H5": h5(tot, {m: totals(p) for m, p in base_pf.items()}, alpha=a, reps=reps, ebm_pf=pf, base_pfs=base_pf)}
    ps = {"H1-vol": res["H1-vol"]["pooled"]["p"], "H2": res["H2"]["p"], "H3": res["H3"]["p"], "H5": res["H5"]["p"]}
    res["family"] = {"interim_bonferroni": interim_levels(ps), "holm_without_H4": holm(ps),
                     "note": "H4 is computed at M5; final Holm decisions are made when it exists (D-72 item 5)."}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Tier 1 confirmatory statistics (D-72)")
    ap.add_argument("cmd", choices=["report"])
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--out", default=str(OUT / "analysis.json"))
    a = ap.parse_args(argv)
    res = report(a.reps)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps(res["family"], indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
