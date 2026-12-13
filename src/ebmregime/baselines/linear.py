"""Arm D: logistic (dir, shuf) and ridge (vol) regression, and the HAR-style OLS skill benchmark.

PLAN §7 and ``prereg.models.linear``: L2 penalty (C = 1 for logistic, alpha = 1 for ridge) on the
standardised continuous features, one-hot hour and day of week (D-24). The scaler is fitted on the
replicate's own rows; coefficients are mapped back to raw feature units, so a continuous term's
contribution is ``c_j(x) = beta_raw_j * x`` and a nominal term's is the coefficient of the level
(PLAN §6.1 step 3). Shapes then come from the common cells exactly as for EBM.

The models are deterministic (lbfgs / closed form), so the job's seed is not used; PLAN §7 gives the
linear arm 1 full-window fit plus the 10 half-samples, and its seed floor is exactly zero.

The linear models have no early stopping and so no validation tail: they are fitted on every
training row of the window (calendar window plus the label purge at tau, PLAN §7).

HAR (vol only, full window): unpenalised OLS of ``y_vol`` on the vol-family features
(``rv_ratio_4h = log RV_4/RV_168``, ``rv_ratio_24h = log RV_24/RV_168``, ``rv_level_pct``), i.e. the
HAR decomposition in log-ratio form. Skill benchmark only; its shapes are not compared.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .. import panel as P
from . import common as B

HAR_FEATURES = ("rv_ratio_4h", "rv_ratio_24h", "rv_level_pct")


def _split_features():
    nom = P.nominal_features()
    return [f for f in P.feature_names() if f not in nom], nom


def design(X: pd.DataFrame, mu: np.ndarray, sd: np.ndarray, levels: dict[str, np.ndarray]) -> np.ndarray:
    """Standardised continuous columns followed by the one-hot columns of each nominal feature."""
    cont, nom = _split_features()
    parts = [(X[cont].to_numpy(float) - mu) / sd]
    for f in nom:
        x = X[f].to_numpy()
        parts.append((x[:, None] == levels[f][None, :]).astype(float))
    return np.hstack(parts)


def fit_linear(X: pd.DataFrame, y: np.ndarray, kind: str, cfg: dict) -> dict:
    """Fit logistic (``kind="classifier"``) or ridge (``"regressor"``); return the raw-unit export."""
    from sklearn.linear_model import LogisticRegression, Ridge

    cont, nom = _split_features()
    xc = X[cont].to_numpy(float)
    mu = xc.mean(axis=0)
    sd = xc.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    levels = {f: np.unique(X[f].to_numpy()) for f in nom}
    Z = design(X, mu, sd, levels)
    if kind == "classifier":
        m = LogisticRegression(C=float(cfg["C"]), solver="lbfgs", max_iter=10_000, tol=1e-10)
        m.fit(Z, np.asarray(y, dtype=np.int64))
        coef, b0 = m.coef_[0], float(m.intercept_[0])
        n_iter = int(np.max(m.n_iter_))
    elif kind == "regressor":
        m = Ridge(alpha=float(cfg["ridge_alpha"]))
        m.fit(Z, np.asarray(y, float))
        coef, b0, n_iter = np.asarray(m.coef_, float), float(m.intercept_), 0
    else:
        raise ValueError(kind)
    nc = len(cont)
    beta_raw = coef[:nc] / sd
    out = {"intercept": np.asarray([b0 - float(np.sum(coef[:nc] * mu / sd))]),
           "coef_raw": beta_raw.astype(np.float64), "scaler_mu": mu, "scaler_sd": sd,
           "coef_std": coef[:nc].astype(np.float64), "n_iter": np.asarray(n_iter, dtype=np.int32)}
    off = nc
    for f in nom:
        k = len(levels[f])
        out[f"levels_{f}"] = levels[f].astype(np.int64)
        out[f"coef_{f}"] = coef[off:off + k].astype(np.float64)
        off += k
    return out


def eval_terms(export: dict, X: pd.DataFrame) -> np.ndarray:
    """(n, J) per-term contributions in the panel's feature order: beta_raw * x (continuous), the level
    coefficient (nominal; 0 for a level unseen in training)."""
    cont, nom = _split_features()
    names = P.feature_names()
    C = np.zeros((len(X), len(names)))
    beta = dict(zip(cont, export["coef_raw"]))
    for j, f in enumerate(names):
        x = X[f].to_numpy()
        if f in beta:
            C[:, j] = beta[f] * x.astype(float)
        else:
            lv, cf = export[f"levels_{f}"], export[f"coef_{f}"]
            idx = np.searchsorted(lv, x)
            idx = np.clip(idx, 0, len(lv) - 1)
            hit = lv[idx] == x
            C[:, j] = np.where(hit, cf[idx], 0.0)
    return C


def predict(export: dict, X: pd.DataFrame, kind: str) -> np.ndarray:
    eta = float(export["intercept"][0]) + eval_terms(export, X).sum(axis=1)
    return 1.0 / (1.0 + np.exp(-eta)) if kind == "classifier" else eta


def fit_har(X: pd.DataFrame, y: np.ndarray) -> dict:
    A = np.column_stack([np.ones(len(X)), X[list(HAR_FEATURES)].to_numpy(float)])
    beta, *_ = np.linalg.lstsq(A, np.asarray(y, float), rcond=None)
    return {"intercept": beta[:1].copy(), "coef": beta[1:].copy()}


def predict_har(export: dict, X: pd.DataFrame) -> np.ndarray:
    return float(export["intercept"][0]) + X[list(HAR_FEATURES)].to_numpy(float) @ export["coef"]


def kind_for(target: str) -> str:
    return "regressor" if target == "vol" else "classifier"


def run_job(job) -> tuple[dict, dict]:
    """Fit job for ``model`` "linear" or "har"; returns ``(arrays, meta)`` like the EBM fit job."""
    if job.model not in ("linear", "har"):
        raise ValueError(job.model)
    if job.model == "har" and (job.target != "vol" or job.protocol != "seed"):
        raise ValueError("HAR is the vol skill benchmark: target vol, full window only")
    pr = B.prereg()
    panel = B.job_panel(job)
    rows, vs = B.window_rows(job, panel, pr)
    names = P.feature_names()
    ycol = P.target_column(job.target, job.horizon)
    X = panel[names].iloc[rows]
    y = panel[ycol].to_numpy()[rows]
    kind = kind_for(job.target)
    if kind == "classifier" and not np.isin(y, (0.0, 1.0)).all():
        raise ValueError(f"{ycol}: labels must be 0/1")
    t0 = time.perf_counter()
    if job.model == "linear":
        export = fit_linear(X, y, kind, pr["models"]["linear"])
    else:
        export = fit_har(X, y)
    fit_seconds = time.perf_counter() - t0
    te = B.test_positions(job, panel)
    Xte = panel[names].iloc[te]
    yte = panel[ycol].to_numpy()[te]
    if len(te) == 0:
        pred = np.zeros(0)
    elif job.model == "linear":
        pred = predict(export, Xte, kind)
    else:
        pred = predict_har(export, Xte)
    clim = float(np.mean(y))
    arrays = dict(export)
    pairs = []
    if job.model == "linear" and job.protocol == "seed":
        pairs = _pair_shapes(job, panel, export, pr, arrays)
    arrays["test_ts"] = B.ns(panel.index[te])
    arrays["test_pred"] = np.asarray(pred, dtype=np.float32)
    arrays["test_y"] = np.asarray(yte, dtype=np.float32)
    meta = {"job": job.as_dict(), "kind": kind, "fit_info": {"fit_seconds": round(fit_seconds, 4)},
            "y_train_mean": clim, "n_rows_fit": int(len(rows)), "n_test": int(len(te)),
            "skill": B.skill(job.target, yte, pred, clim),
            "qlike": B.qlike(yte, pred) if job.target == "vol" else None,
            "first_row_ts": panel.index[rows[0]].isoformat(), "last_row_ts": panel.index[rows[-1]].isoformat(),
            "val_start": None if vs is None else pd.Timestamp(vs).isoformat(), "pairs": pairs, **B.provenance()}
    return arrays, meta


def _pair_shapes(job, panel, export, pr, arrays) -> list[dict]:
    """Re-centred cell shapes of the full-window fit on every pair X_ref containing the window (the
    pairs of :func:`common.pair_lags`), stored as ``pair{i}_shape / _offsets / _weights``: the same
    cells and weights as the EBM and XGB shapes, so the H5 G of each model is computed alike (D-72)."""
    from ..explain import cell_shapes

    out = []
    for i, (a, b, lag) in enumerate(B.pair_list(job.symbol, job.tau, B.pair_lags(job, pr), pr)):
        X, grid = B.pair_xref(panel, job.symbol, job.data, job.target, a, b, job.horizon, pr)
        arrays[f"pair{i}_shape"] = np.concatenate(cell_shapes(eval_terms(export, X), grid))
        arrays[f"pair{i}_offsets"] = np.asarray(grid.offsets, dtype=np.int64)
        arrays[f"pair{i}_weights"] = np.concatenate(grid.weights)
        out.append({"i": i, "tau_a": a, "tau_b": b, "lag": lag, "n_ref": len(X)})
    return out


__all__ = ["HAR_FEATURES", "eval_terms", "fit_har", "fit_linear", "predict", "predict_har", "run_job"]
