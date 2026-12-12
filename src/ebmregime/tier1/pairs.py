"""Symbol-aware pair building for the surrogate-referenced floor (D-57, D-60, D-62) across symbols.

The slice code assumes one symbol: :func:`surfloor.pair_seed_task` and
:func:`surfloor_perm.pair_perm_task` read ``SYMBOL = "BTCUSDT"``, and :func:`surfloor.totals` /
:func:`surfloor._wide` index pairs by ``tau_a`` only, so two symbols would collide. Here:

* :func:`pair_task`: the same computation (pair X_ref from both windows' fit rows, 50 pooled cells,
  re-centred shapes of the 5 seed-only fits, ``g_j = d2_cross_j``, the seed floors and the shape
  amplitudes ``a2``) for any
  symbol, on real data (runner cache) or on a perm surrogate (perm cache). The X_ref seed parts are
  those of the slice (``symbol, data, target, tau_a, tau_b, "pair"``), so a BTC pair gives the
  slice's numbers exactly. Rows carry a ``symbol`` column.
* :func:`build_tasks` / :func:`cmd_pairs`: every pair at the given lags for a list of
  ``(symbol, source, data list, targets)``; refuses to start if a fit is missing.
* :func:`totals` and :func:`wide`: per-pair totals and the pairs x members matrix with a
  ``(symbol, tau_a)`` index, the input of :func:`surfloor.pooled_stats`.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import panel as P
from ..config import REPO_ROOT, load_config

H = 8
OUT = REPO_ROOT / "results" / "tier1"
SOURCES = ("runner", "perm")


def _pnl_and_reader(symbol: str, data: str, source: str):
    from .. import surfloor_perm as Q
    from ..runner import compare as C

    if source == "runner":
        return C._panel(symbol, data), C._fit
    if source == "perm":
        if data == "real":
            raise ValueError("perm source is for surrogate data sets only")
        return Q.perm_panel(symbol, int(data.split(":")[1])), Q._fit
    raise ValueError(f"source must be one of {SOURCES}, got {source!r}")


def pair_task(symbol, source, data, target, tau_a, tau_b, lag, keys_a, keys_b, prereg, horizon: int = H
              ) -> list[dict]:
    """Per-feature cross-window distance g and seed floors of one pair (as the slice's pair builders)."""
    from ..explain import cell_shapes_many
    from ..models.ebm import eval_terms_from_export
    from ..runner import compare as C
    from ..stability import floor as F

    pnl, reader = _pnl_and_reader(symbol, data, source)
    ma = C._fit_mask(pnl, tau_a, target, horizon, prereg)
    mb = C._fit_mask(pnl, tau_b, target, horizon, prereg)
    pos = C._xref([ma, mb], prereg, symbol, data, target, tau_a, tau_b, "pair")
    X = pnl.iloc[pos][P.feature_names()]
    grid = C._cells(X, prereg)

    def shapes(keys):
        return cell_shapes_many(np.stack([eval_terms_from_export(reader(k)[0], X) for k in keys]), grid)

    Sa, Sb = shapes(list(keys_a)), shapes(list(keys_b))
    return [{"symbol": symbol, "data": data, "target": target, "tau_a": tau_a, "tau_b": tau_b, "lag": int(lag),
             "feature": name, "g": F.cross_mean_d2(Sa[j], Sb[j], grid.weights[j]),
             "s2_seed_a": 0.5 * F.pair_mean_d2(Sa[j], grid.weights[j]),
             "s2_seed_b": 0.5 * F.pair_mean_d2(Sb[j], grid.weights[j]),
             "a2_a": amplitude2(Sa[j], grid.weights[j]), "a2_b": amplitude2(Sb[j], grid.weights[j])}
            for j, name in enumerate(P.feature_names())]


def amplitude2(F, w) -> float:
    """Mean over the fits (rows of ``F``) of the weighted squared shape, sum_k w_k f_k^2: the amplitude
    A^2 of D-57 on the pair X_ref cells (the SNR numerator reported with H5, D-72 item 4)."""
    F = np.atleast_2d(np.asarray(F, dtype=float))
    return float(np.mean(F ** 2 @ np.asarray(w, dtype=float)))


def _jobs_and_keys(symbol: str, source: str, data_list, targets, prereg):
    from .. import surfloor_perm as Q
    from .. import surfloor_tier1 as T
    from ..runner.jobs import job_key

    jobs = T.seed_jobs(symbol, list(data_list), list(targets), prereg)
    kf = Q.key_fn if source == "perm" else job_key
    return jobs, {j: kf(j) for j in jobs}


def build_tasks(specs, lags, prereg=None, check_cache: bool = True):
    """``specs``: iterable of ``(symbol, source, data_list, targets)``. Returns the delayed pair tasks
    for every lag in ``lags`` (consecutive taus of each window list), after checking every seed fit
    is cached (``check_cache``)."""
    from joblib import delayed

    from .. import surfloor_perm as Q
    from ..runner import cache
    from ..runner.compare import group_jobs

    prereg = prereg or load_config("prereg")
    tasks, done = [], {}
    for symbol, source, data_list, targets in specs:
        jobs, keys = _jobs_and_keys(symbol, source, data_list, targets, prereg)
        if check_cache:
            root = Q.CACHE if source == "perm" else None
            if source not in done:
                done[source] = cache.finished_keys(root)
            missing = [k for k in keys.values() if k not in done[source]]
            if missing:
                raise RuntimeError(f"{symbol} {source}: {len(missing)} seed fits missing (first {missing[0][:12]})")
        for (data, sym, target), g in group_jobs(jobs, keys).items():
            taus = list(g)
            for lag in lags:
                for i in range(len(taus) - int(lag)):
                    a, b = taus[i], taus[i + int(lag)]
                    tasks.append(delayed(pair_task)(sym, source, data, target, a, b, int(lag), g[a]["seed"],
                                                    g[b]["seed"], prereg))
    return tasks


def cmd_pairs(specs, out_name: str, workers: int = 16, lags=None, out_dir: Path | None = None) -> pd.DataFrame:
    """Compute every pair of ``specs`` (see :func:`build_tasks`) and write ``<out_dir>/<out_name>.parquet``."""
    from joblib import Parallel

    prereg = load_config("prereg")
    lags = list(lags or prereg["stability"]["lags_months"])
    tasks = build_tasks(specs, lags, prereg)
    t0 = time.time()
    res = Parallel(n_jobs=workers, backend="loky", batch_size=8, verbose=2)(tasks)
    df = pd.DataFrame([r for rr in res for r in rr])
    out = Path(out_dir) if out_dir is not None else OUT
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / f"{out_name}.parquet")
    print(f"{len(tasks)} pairs in {time.time() - t0:.0f} s -> {out / out_name}.parquet", flush=True)
    return df


# --------------------------------------------------------------------------- symbol-aware totals

def with_symbol(pf: pd.DataFrame, symbol: str = "BTCUSDT") -> pd.DataFrame:
    """Slice pair frames have no ``symbol`` column (BTC only); add it."""
    return pf if "symbol" in pf.columns else pf.assign(symbol=symbol)


def totals(pf: pd.DataFrame) -> pd.DataFrame:
    """Per (symbol, data, target, lag, tau_a, tau_b): G = sum_j g_j and S = sum_j seed floors."""
    t = with_symbol(pf).assign(S=lambda d: d.s2_seed_a + d.s2_seed_b)
    return (t.groupby(["symbol", "data", "target", "lag", "tau_a", "tau_b"], as_index=False)[["g", "S"]].sum()
             .rename(columns={"g": "G"}))


def wide(tot: pd.DataFrame, target: str, lag: int, members, symbols=None, adj: bool = False,
         value: str = "G") -> pd.DataFrame:
    """Pairs x members (columns in ``members`` order), index ``(symbol, tau_a)``, for ``symbols``
    (default: all in ``tot``). ``adj`` uses G - S. Rows with a missing member are kept (NaN);
    :func:`surfloor.pooled_stats` drops them."""
    sub = tot[(tot.target == target) & (tot.lag == int(lag)) & tot.data.isin(list(members))]
    if symbols is not None:
        sub = sub[sub.symbol.isin(list(symbols))]
    val = (sub[value] - sub.S) if adj else sub[value]
    w = sub.assign(v=val).pivot_table(index=["symbol", "tau_a"], columns="data", values="v", aggfunc="first")
    return w.reindex(columns=list(members)).sort_index()


__all__ = ["OUT", "amplitude2", "build_tasks", "cmd_pairs", "pair_task", "totals", "wide", "with_symbol"]
