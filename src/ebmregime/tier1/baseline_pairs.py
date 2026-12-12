"""Per-pair drift G of the baselines (H5, D-72 item 4) from the shapes their fits stored.

A baseline fit stores its re-centred shapes on every pair X_ref that contains its window
(``pair{i}_shape / _offsets / _weights`` and ``meta["pairs"]``; ``baselines.linear`` and
``baselines.xgb``), on the EBM pair X_ref and cells. For a pair (tau_a, tau_b) this module reads
the fits of both windows and computes, per feature j, the same quantities as the EBM pair builder
(:func:`tier1.pairs.pair_task`):

* ``g_j = cross_mean_d2(S_a,j, S_b,j, w_j)`` over the fits of the two windows (XGB: the 5 seed-only
  fits each; linear: the one full-window fit each, so g_j is the weighted squared distance);
* the seed floors ``s2_seed = 1/2 pair_mean_d2`` (XGB only; NaN for one fit);
* the amplitudes ``a2`` (:func:`tier1.pairs.amplitude2`).

Output rows have the columns of the EBM pair frames plus ``model``, so :func:`tier1.pairs.totals` and
:func:`tier1.pairs.wide` apply unchanged.

CLI: ``python -m ebmregime.tier1.baseline_pairs --model xgb|linear [--symbols ...] [--data real |
--sur-range LO HI] [--lags 12] --out NAME [--workers 16]``.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .. import panel as P
from ..config import load_config
from .pairs import OUT, amplitude2

MODELS = ("xgb", "linear")


def fit_jobs(model: str, symbols, data_list, target: str = "vol", prereg=None):
    """The fits whose shapes enter G: XGB the 5 seed-only fits, linear the r = 0 full-window fit."""
    from ..baselines import jobs as BJ

    prereg = prereg or load_config("prereg")
    if model == "xgb":
        jobs = BJ.xgb_jobs(symbols, [target], data_list, prereg, protocols=("seed",))
    elif model == "linear":
        jobs = [j for j in BJ.linear_jobs(symbols, [target], data_list, prereg) if j.protocol == "seed"]
    else:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    return jobs


def _shapes_of(arrays: dict, meta: dict, tau_a: str, tau_b: str):
    """Per-feature shapes and weights of one fit on the pair (tau_a, tau_b), or None."""
    for p in meta.get("pairs", []):
        if p["tau_a"] == tau_a and p["tau_b"] == tau_b:
            i = int(p["i"])
            sh, off, w = arrays[f"pair{i}_shape"], arrays[f"pair{i}_offsets"], arrays[f"pair{i}_weights"]
            return ([sh[off[j]:off[j + 1]] for j in range(len(off) - 1)],
                    [w[off[j]:off[j + 1]] for j in range(len(off) - 1)])
    return None


def pair_rows(model: str, symbol: str, data: str, target: str, tau_a: str, tau_b: str, lag: int,
              fits_a: list, fits_b: list) -> list[dict]:
    """``fits_*``: list of ``(arrays, meta)`` of the window's fits. Rows per feature, as the EBM builder."""
    from ..stability import floor as F

    def stack(fits):
        got = [_shapes_of(a, m, tau_a, tau_b) for a, m in fits]
        if any(g is None for g in got):
            raise KeyError(f"{model} {symbol} {data} {target}: pair {tau_a}/{tau_b} missing in a fit")
        S = [np.stack([g[0][j] for g in got]) for j in range(len(got[0][0]))]
        return S, got[0][1]

    Sa, wa = stack(fits_a)
    Sb, wb = stack(fits_b)
    for x, y in zip(wa, wb):
        if not np.array_equal(x, y):
            raise AssertionError(f"pair {tau_a}/{tau_b}: the two windows' fits disagree on the cell weights")
    names = P.feature_names()
    if len(Sa) != len(names):
        raise ValueError(f"{len(Sa)} shapes for {len(names)} features")
    out = []
    for j, name in enumerate(names):
        floor_a = 0.5 * F.pair_mean_d2(Sa[j], wa[j]) if len(Sa[j]) > 1 else np.nan
        floor_b = 0.5 * F.pair_mean_d2(Sb[j], wb[j]) if len(Sb[j]) > 1 else np.nan
        out.append({"model": model, "symbol": symbol, "data": data, "target": target, "tau_a": tau_a,
                    "tau_b": tau_b, "lag": int(lag), "feature": name,
                    "g": F.cross_mean_d2(Sa[j], Sb[j], wa[j]), "s2_seed_a": floor_a, "s2_seed_b": floor_b,
                    "a2_a": amplitude2(Sa[j], wa[j]), "a2_b": amplitude2(Sb[j], wb[j])})
    return out


def group_task(model: str, symbol: str, data: str, target: str, by_tau: dict, lags, root) -> list[dict]:
    """All pairs at ``lags`` of one (symbol, data, target): reads each fit once."""
    from ..runner import cache

    taus = sorted(by_tau)
    fits = {t: [cache.read(k, root) for k in by_tau[t]] for t in taus}
    rows = []
    for lag in lags:
        for i in range(len(taus) - int(lag)):
            a, b = taus[i], taus[i + int(lag)]
            rows += pair_rows(model, symbol, data, target, a, b, int(lag), fits[a], fits[b])
    return rows


def build(model: str, symbols, data_list, lags=(12,), target: str = "vol", workers: int = 16, root=None,
          check_cache: bool = True) -> pd.DataFrame:
    from joblib import Parallel, delayed

    from ..baselines import common as B
    from ..runner import cache

    root = B.cache_root() if root is None else root
    jobs = fit_jobs(model, symbols, data_list, target)
    keys = {j: B.key_fn(j) for j in jobs}
    if check_cache:
        done = cache.finished_keys(root)
        missing = [k for k in keys.values() if k not in done]
        if missing:
            raise RuntimeError(f"{model}: {len(missing)} of {len(keys)} fits missing (first {missing[0][:12]})")
    groups: dict = defaultdict(lambda: defaultdict(list))
    for j in sorted(jobs, key=lambda j: j.r):
        groups[(j.symbol, j.data, j.target)][j.tau].append(keys[j])
    tasks = [delayed(group_task)(model, s, d, t, dict(g), list(lags), root) for (s, d, t), g in groups.items()]
    res = Parallel(n_jobs=workers, backend="loky", verbose=2)(tasks)
    return pd.DataFrame([r for rr in res for r in rr])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="baseline per-pair drift G from the cached pair shapes (H5)")
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    ap.add_argument("--data", nargs="+", default=["real"])
    ap.add_argument("--sur-range", nargs=2, type=int, default=None, metavar=("LO", "HI"))
    ap.add_argument("--lags", nargs="+", type=int, default=[12])
    ap.add_argument("--target", default="vol")
    ap.add_argument("--out", required=True, help="file name (no extension) under results/tier1/")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)
    data = [f"surrogate:{i}" for i in range(*a.sur_range)] if a.sur_range else a.data
    t0 = time.time()
    df = build(a.model, a.symbols, data, a.lags, a.target, a.workers)
    OUT.mkdir(parents=True, exist_ok=True)
    path = Path(OUT) / f"{a.out}.parquet"
    df.to_parquet(path)
    print(f"{len(df)} rows in {time.time() - t0:.0f} s -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
