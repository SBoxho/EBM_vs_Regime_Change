"""Shared plumbing of the baseline arms (PLAN §10; arms C and D of §11.2).

* **Jobs** are :class:`runner.jobs.Job` with ``model`` in :data:`MODELS` (the EBM runner refuses
  them). ``data="real"`` is the real panel; ``data="surrogate:<i>"`` is perm surrogate ``i`` of the
  symbol (D-60 generator via :func:`surfloor_perm.perm_panel`), never the frozen with-replacement one.
* **Cache key** ``job_key(job, code=code_hash(job.model))``: prereg and data hashes as for EBM, but
  the code part hashes only the files a baseline fit depends on (:data:`DEPS` plus the model's own
  module and :data:`COMMON`) and the library versions. It does not include ``fit_code_hash``, so an
  edit to the EBM fit code (``models/ebm.py``, ``runner/execute.py``) leaves baseline keys unchanged.
* **Cache root** ``data/cache/fits_baseline`` (env ``EBMREGIME_BASELINE_CACHE`` overrides).
* **Rows** (same windows and purge as EBM, PLAN §7): ``train_rows`` of the window at tau. Protocol
  "half" uses the frozen ``splits.half_sample`` draw with the job's ``sample_seed``.
* **Pairs** (:func:`pair_list`, :func:`pair_xref`): the pairs ``(tau - lag, tau)`` and ``(tau, tau + lag)``
  of the symbol's schedule, with the EBM pair X_ref and cells (same seed parts as
  ``runner.compare.pair_task``). Lags (:func:`pair_lags`): ``prereg.models.xgb.shap.lags_months``
  (1 and 12) on real data; 12 only on perm surrogates, which serve the H5 floor at Delta = 12 (D-72).
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache

import numpy as np
import pandas as pd

from .. import panel as P
from ..config import REPO_ROOT, load_config

MODELS = ("linear", "har", "xgb")
HEADLINE_LAG = 12                     # Delta = 12, the H1/H5 lag (PLAN §2; prereg stability comment)
CACHE = REPO_ROOT / "data" / "cache" / "fits_baseline"
ENV_VAR = "EBMREGIME_BASELINE_CACHE"
PACKAGE = REPO_ROOT / "src" / "ebmregime"

# files (relative to src/ebmregime) whose bytes determine a baseline fit, besides the model module
DEPS = ("config.py", "series.py", "panel.py", "splits/__init__.py", "splits/bags.py", "splits/windows.py",
        "surfloor_perm.py", "explain/__init__.py", "explain/cells.py")
COMMON = ("baselines/common.py",)
MODEL_FILES = {"linear": ("baselines/linear.py",), "har": ("baselines/linear.py",),
               "xgb": ("baselines/xgb.py",)}


def cache_root():
    env = os.environ.get(ENV_VAR)
    return REPO_ROOT / env if env and not os.path.isabs(env) else (env or CACHE)


def _lib_versions(model: str) -> str:
    import sklearn

    v = [f"sklearn={sklearn.__version__}", f"numpy={np.__version__}"]
    if model == "xgb":
        import shap
        import xgboost

        v += [f"xgboost={xgboost.__version__}", f"shap={shap.__version__}"]
    return ";".join(v)


@lru_cache(maxsize=8)
def code_hash(model: str) -> str:
    """sha256 over the LF-normalised bytes of DEPS + COMMON + the model's module, then the library
    versions. Independent of ``runner.jobs.fit_code_hash``."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    h = hashlib.sha256(f"baseline\0{model}\0".encode())
    for rel in sorted(set(DEPS + COMMON + MODEL_FILES[model])):
        data = (PACKAGE / rel).read_bytes().replace(b"\r\n", b"\n")
        h.update(f"{rel}\0{len(data)}\0".encode())
        h.update(data)
    h.update(_lib_versions(model).encode())
    return h.hexdigest()


def key_fn(job) -> str:
    from ..runner.jobs import job_key

    if job.model not in MODELS:
        raise ValueError(f"not a baseline job: {job.model}")
    return job_key(job, code=code_hash(job.model))


@lru_cache(maxsize=1)
def prereg() -> dict:
    return load_config("prereg")


def job_panel(job) -> pd.DataFrame:
    if job.data == "real":
        return P.load_panel(job.symbol)
    from ..surfloor_perm import perm_panel

    return perm_panel(job.symbol, int(job.surrogate_index))


def window_rows(job, panel: pd.DataFrame, pr=None) -> tuple[np.ndarray, pd.Timestamp | None]:
    """Positions (into ``panel``, time order) of the rows of this replicate, and the half-sample's
    ``val_start`` (None for the full window). Full window: ``train_rows``; "half": the
    ``splits.half_sample`` draw of the job's ``sample_seed``."""
    from ..splits import half_sample

    pr = pr or prereg()
    v = pr["validation"]
    tr = np.flatnonzero(P.train_rows(panel, job.tau, job.target, job.horizon, int(pr["windows"]["train_months"])))
    if len(tr) == 0:
        raise ValueError(f"no training rows for {job}")
    if job.protocol == "seed":
        return tr.astype(np.int64), None
    mask, vs = half_sample(panel.index[tr], job.horizon, float(v["tail_frac"]), int(v["block_hours"]),
                           int(job.sample_seed))
    return tr[mask].astype(np.int64), vs


def pair_lags(job, pr=None) -> tuple[int, ...]:
    """Lags whose pair shapes a fit stores: 1 and 12 on real data, 12 on a surrogate (D-72 item 4)."""
    pr = pr or prereg()
    if job.data == "real":
        return tuple(int(x) for x in pr["models"]["xgb"]["shap"]["lags_months"])
    return (HEADLINE_LAG,)


def pair_list(symbol: str, tau: str, lags, pr=None) -> list[tuple[str, str, int]]:
    """The pairs ``(tau_a, tau_b, lag)`` of the symbol's schedule that contain ``tau``."""
    from ..runner.jobs import grid_taus

    taus = grid_taus(symbol, pr or prereg())
    i = taus.index(tau)
    out = []
    for lag in lags:
        lag = int(lag)
        if i - lag >= 0:
            out.append((taus[i - lag], tau, lag))
        if i + lag < len(taus):
            out.append((tau, taus[i + lag], lag))
    return out


def pair_xref(panel: pd.DataFrame, symbol: str, data: str, target: str, tau_a: str, tau_b: str,
              horizon: int, pr=None):
    """The EBM pair X_ref (union of both windows' fit rows, capped, seed parts
    ``symbol, data, target, tau_a, tau_b, "pair"``) and its cell grid, as ``runner.compare.pair_task``."""
    from ..explain import make_cells, make_xref
    from ..splits import stable_seed

    pr = pr or prereg()
    xr, ce = pr["explain"]["x_ref"], pr["explain"]["cells"]
    tm, tf = int(pr["windows"]["train_months"]), float(pr["validation"]["tail_frac"])
    ma = P.fit_rows(panel, tau_a, target, horizon, tm, tf)
    mb = P.fit_rows(panel, tau_b, target, horizon, tm, tf)
    pos = make_xref([ma, mb], cap=int(xr["cap_rows"]),
                    seed=stable_seed(int(xr["seed"]), symbol, data, target, tau_a, tau_b, "pair"))
    X = panel.iloc[pos][P.feature_names()]
    grid = make_cells(X, n_cells=int(ce["n"]), min_rows=int(ce["min_rows"]), nominal=P.nominal_features())
    return X, grid


def test_positions(job, panel: pd.DataFrame) -> np.ndarray:
    return np.flatnonzero(P.test_rows(panel, job.tau, job.target, job.horizon))


test_positions.__test__ = False


def skill(target: str, y: np.ndarray, pred: np.ndarray, clim: float) -> float:
    """PLAN §3: R2_OOS against the training climatology (vol); log-loss skill against the training
    base rate (dir, shuf). ``pred`` is a probability for classifiers."""
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    if len(y) == 0:
        return float("nan")
    if target == "vol":
        return float(1.0 - np.sum((y - pred) ** 2) / np.sum((y - clim) ** 2))
    eps = 1e-12

    def ll(q):
        q = np.clip(q, eps, 1 - eps)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    return float(1.0 - ll(pred) / ll(np.full_like(y, clim)))


def qlike(y: np.ndarray, pred: np.ndarray) -> float:
    """QLIKE of a log variance-ratio forecast: mean of exp(e) - e - 1 with e = y - pred (PLAN §3)."""
    e = np.asarray(y, float) - np.asarray(pred, float)
    return float(np.mean(np.exp(e) - e - 1.0)) if len(e) else float("nan")


def ns(idx) -> np.ndarray:
    return np.asarray(pd.DatetimeIndex(idx).as_unit("ns").asi8, dtype=np.int64)


def provenance() -> dict:
    from ..runner.execute import provenance as p

    return p()


__all__ = ["CACHE", "MODELS", "cache_root", "code_hash", "job_panel", "key_fn", "pair_lags", "pair_list", "pair_xref",
           "qlike", "skill", "window_rows"]
