"""Arm C: XGBoost with interventional TreeSHAP (PLAN §6.1, §7, §10; D-23, D-24; ``prereg.models.xgb``).

One job = one fit plus its SHAP shapes on every pair X_ref it belongs to:

* **Fit.** ``hist`` trees, depth 3, eta 0.05, up to 1,000 rounds with early stopping after 50 on the
  time-ordered validation tail (the same tail as EBM: the last 15% of the replicate's rows, with the
  h rows before it purged; ``splits.xgb_split`` for the full window, the full window's ``val_start``
  for a half-sample), subsample / colsample 0.8, min_child_weight 5, one thread, ``random_state`` =
  the job seed. Hour and day of week are integer codes (D-24). The booster is cut to
  ``best_iteration + 1`` trees, and that cut model is the one predicted with and explained.
* **Pairs.** For every lag of :func:`common.pair_lags` (1 and 12 on real data, 12 on a perm
  surrogate, D-72) the pairs ``(tau - lag, tau)`` and ``(tau, tau + lag)`` that exist in the
  symbol's schedule (at most 4). X_ref is the EBM pair X_ref (union of both windows' fit rows,
  capped at 20,000, same seed parts), and the cells are the EBM pair cells built from it.
* **SHAP.** Interventional TreeSHAP on the raw margin; background = 100 rows of X_ref, evaluation =
  2,000 rows of X_ref (both drawn with seeds from the pair, so every fit of both windows uses the same
  rows), plus one row from any cell the 2,000 miss. Cell mean of each feature's SHAP over the eval rows
  in each cell, re-centred under the X_ref cell weights: the same cells and weights as the EBM shapes.
  The additivity check (sum of SHAP + expected value = raw margin) is stored per pair.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .. import panel as P
from ..splits import stable_seed
from ..splits.windows import label_time
from . import common as B


def split_rows(ts: pd.DatetimeIndex, horizon: int, tail_frac: float, val_start=None):
    """Indices ``(train, val)`` into ``ts``: pre-tail unpurged rows and the validation tail (D-13).
    ``val_start`` defaults to the tail start of ``ts`` (``splits.xgb_split``)."""
    from ..splits import xgb_split

    if val_start is None:
        return xgb_split(ts, horizon, tail_frac)
    idx = pd.DatetimeIndex(ts)
    vs = pd.Timestamp(val_start)
    tail = np.asarray(idx >= vs)
    purged = ~tail & np.asarray(label_time(idx, horizon) > vs)
    return np.flatnonzero(~tail & ~purged), np.flatnonzero(tail)


def make_model(kind: str, seed: int, cfg: dict):
    import xgboost as xgb

    common = dict(tree_method=cfg["tree_method"], max_depth=int(cfg["max_depth"]), learning_rate=float(cfg["eta"]),
                  n_estimators=int(cfg["n_estimators_max"]), early_stopping_rounds=int(cfg["early_stopping_rounds"]),
                  subsample=float(cfg["subsample"]), colsample_bytree=float(cfg["colsample_bytree"]),
                  min_child_weight=float(cfg["min_child_weight"]), n_jobs=int(cfg["n_jobs"]), random_state=int(seed))
    if kind == "classifier":
        return xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **common)
    return xgb.XGBRegressor(objective="reg:squarederror", eval_metric="rmse", **common)


def fit_xgb(X: pd.DataFrame, y: np.ndarray, tr: np.ndarray, va: np.ndarray, kind: str, seed: int, cfg: dict):
    """Fit with early stopping on rows ``va``; return the booster cut to the best iteration and info."""
    m = make_model(kind, seed, cfg)
    t0 = time.perf_counter()
    m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])], verbose=False)
    best = int(m.best_iteration)
    booster = m.get_booster()[: best + 1]
    return booster, {"fit_seconds": round(time.perf_counter() - t0, 4), "best_iteration": best,
                     "n_trees": best + 1, "n_train": int(len(tr)), "n_val": int(len(va))}


def margin(booster, X: pd.DataFrame) -> np.ndarray:
    import xgboost as xgb

    return np.asarray(booster.predict(xgb.DMatrix(X), output_margin=True), dtype=np.float64)


def pair_reference(panel: pd.DataFrame, symbol: str, data: str, target: str, tau_a: str, tau_b: str,
                   horizon: int, pr) -> dict:
    """EBM pair X_ref and cells (:func:`common.pair_xref`), plus the SHAP background and evaluation
    rows (positions into X_ref)."""
    X, grid = B.pair_xref(panel, symbol, data, target, tau_a, tau_b, horizon, pr)
    xr = pr["explain"]["x_ref"]
    sh = pr["models"]["xgb"]["shap"]
    n = len(X)
    rng_b = np.random.default_rng(stable_seed(int(xr["seed"]), symbol, data, target, tau_a, tau_b, "shap_background"))
    rng_e = np.random.default_rng(stable_seed(int(xr["seed"]), symbol, data, target, tau_a, tau_b, "shap_eval"))
    bg = np.sort(rng_b.choice(n, size=min(int(sh["background_rows"]), n), replace=False))
    ev = np.sort(rng_e.choice(n, size=min(int(sh["eval_rows"]), n), replace=False))
    extra = []
    for j in range(grid.n_features):
        hit = np.zeros(len(grid.weights[j]), dtype=bool)
        hit[grid.cell_of_row[j][ev]] = True
        for k in np.flatnonzero(~hit):
            extra.append(int(np.flatnonzero(grid.cell_of_row[j] == k)[0]))
    ev = np.union1d(ev, np.asarray(extra, dtype=np.int64))
    return {"X": X, "grid": grid, "bg": bg, "ev": ev}


def cell_shapes(contrib: np.ndarray, grid, rows: np.ndarray) -> np.ndarray:
    """Concatenated re-centred cell shapes (sum_j K_j,) from contributions ``contrib`` (len(rows), J) of
    the X_ref rows ``rows``: per feature the mean over the rows in each cell, re-centred under the
    X_ref cell weights."""
    out = []
    for j in range(grid.n_features):
        cell = grid.cell_of_row[j][rows]
        K = len(grid.weights[j])
        cnt = np.bincount(cell, minlength=K)
        if (cnt == 0).any():
            raise AssertionError(f"feature {j}: {int((cnt == 0).sum())} cells without evaluation rows")
        f = np.bincount(cell, weights=contrib[:, j], minlength=K) / cnt
        out.append(f - np.sum(grid.weights[j] * f))
    return np.concatenate(out)


def shap_pair(booster, ref: dict) -> dict:
    import shap

    X = ref["X"]
    expl = shap.TreeExplainer(booster, data=X.iloc[ref["bg"]], feature_perturbation="interventional",
                              model_output="raw")
    Xe = X.iloc[ref["ev"]]
    sv = np.asarray(expl.shap_values(Xe), dtype=np.float64)
    mg = margin(booster, Xe)
    ev0 = float(np.ravel(expl.expected_value)[0])
    return {"shape": cell_shapes(sv, ref["grid"], ref["ev"]), "offsets": np.asarray(ref["grid"].offsets),
            "margin": mg.astype(np.float32), "expected_value": ev0,
            "additivity_max_abs": float(np.max(np.abs(sv.sum(axis=1) + ev0 - mg)))}


def run_job(job) -> tuple[dict, dict]:
    """XGB fit + SHAP shapes on every pair X_ref containing the job's window."""
    if job.model != "xgb":
        raise ValueError(job.model)
    pr = B.prereg()
    cfg = pr["models"]["xgb"]
    panel = B.job_panel(job)
    rows, vs = B.window_rows(job, panel, pr)
    names = P.feature_names()
    ycol = P.target_column(job.target, job.horizon)
    X = panel[names].iloc[rows]
    y = panel[ycol].to_numpy()[rows]
    kind = "regressor" if job.target == "vol" else "classifier"
    if kind == "classifier":
        if not np.isin(y, (0.0, 1.0)).all():
            raise ValueError(f"{ycol}: labels must be 0/1")
        y = y.astype(np.int64)
    tr, va = split_rows(panel.index[rows], job.horizon, float(pr["validation"]["tail_frac"]), vs)
    booster, info = fit_xgb(X, y, tr, va, kind, int(job.seed), cfg)

    te = B.test_positions(job, panel)
    yte = panel[ycol].to_numpy()[te]
    eta = margin(booster, panel[names].iloc[te]) if len(te) else np.zeros(0)
    pred = 1.0 / (1.0 + np.exp(-eta)) if kind == "classifier" else eta
    clim = float(np.mean(y[np.r_[tr, va]]))           # rows passed to the fit, as EBM's y_train_mean

    arrays = {"test_ts": B.ns(panel.index[te]), "test_pred": np.asarray(pred, np.float32),
              "test_y": np.asarray(yte, np.float32), "best_iteration": np.asarray(info["best_iteration"], np.int32)}
    pairs = []
    t0 = time.perf_counter()
    for i, (a, b, lag) in enumerate(B.pair_list(job.symbol, job.tau, B.pair_lags(job, pr), pr)):
        ref = pair_reference(panel, job.symbol, job.data, job.target, a, b, job.horizon, pr)
        res = shap_pair(booster, ref)
        arrays[f"pair{i}_shape"] = res["shape"]
        arrays[f"pair{i}_offsets"] = res["offsets"].astype(np.int64)
        arrays[f"pair{i}_weights"] = np.concatenate(ref["grid"].weights)
        arrays[f"pair{i}_margin"] = res["margin"]
        arrays[f"pair{i}_ev_rows"] = ref["ev"].astype(np.int32)
        pairs.append({"i": i, "tau_a": a, "tau_b": b, "lag": lag, "n_ref": len(ref["X"]), "n_eval": len(ref["ev"]),
                      "expected_value": res["expected_value"], "additivity_max_abs": res["additivity_max_abs"]})
    info["shap_seconds"] = round(time.perf_counter() - t0, 4)
    meta = {"job": job.as_dict(), "kind": kind, "fit_info": info, "pairs": pairs, "y_train_mean": clim,
            "n_rows_passed": int(len(rows)), "n_test": int(len(te)), "skill": B.skill(job.target, yte, pred, clim),
            "qlike": B.qlike(yte, pred) if job.target == "vol" else None,
            "val_start": None if vs is None else pd.Timestamp(vs).isoformat(), **B.provenance()}
    return arrays, meta


__all__ = ["cell_shapes", "fit_xgb", "pair_reference", "run_job", "shap_pair", "split_rows"]
