"""Fit jobs of the Tier 2 arms (PLAN §7, §10, §11.2; D-77; D-78 note).

Arm E (h = 24) is the primary EBM at another horizon and runs through the unchanged runner (real data,
runner cache) and the unchanged perm path (surrogates, perm cache). The other arms change the fit
protocol, so they run here, in their own cache root with their own code hash (``fit_code_hash`` plus
this module and :mod:`panel15m`); the frozen ``runner/execute.py`` stays untouched.

``Job.arm`` names the arm (it enters the cache key):

* ``interactions5`` (F): ``prereg.models.ebm`` with ``interactions=5`` (``ebm_interactions``), same bags.
* ``bars15m`` (G): primary protocol on the 15m panel (:mod:`panel15m`); surrogates are its perm panels.
* ``naive`` (H): interpret 0.7.8 pure defaults (random validation split, default pairs), no bags; the
  rows are the window's train rows (label observed by tau).
* ``window6`` / ``window24`` (I): primary protocol with 6- or 24-month windows; surrogates are the 1h
  perm panels of D-60.
* ``bags1`` (J): primary protocol with ``outer_bags = 1``.
* ``expanding`` (J): primary protocol, training rows from the start of the panel up to tau.

Exports store main effects in the primary format (so every shape and pair tool applies) plus
``pairs`` (k x 2 feature indices of the selected interaction terms, k = 0 without pairs).
"""

from __future__ import annotations

import copy
import hashlib
from functools import lru_cache

import numpy as np
import pandas as pd

from .. import panel as P
from ..config import REPO_ROOT, load_config
from ..runner.jobs import Job, grid_taus, job_key
from ..splits import half_sample, replicate_plan, time_ordered_bags
from ..splits.windows import train_mask

CACHE = REPO_ROOT / "data" / "cache" / "fits_tier2"
ARMS = ("interactions5", "bars15m", "naive", "window6", "window24", "bags1", "expanding")
TRAIN_MONTHS = {"window6": 6, "window24": 24, "expanding": 1200}
SURROGATE_ARMS = ("bars15m", "window6", "window24")


@lru_cache(maxsize=1)
def _prereg() -> dict:
    return load_config("prereg")


# --------------------------------------------------------------------------- panels and rows

def arm_panel(job: Job) -> pd.DataFrame:
    from .. import surfloor_perm as Q
    from . import panel15m as G

    if job.arm == "bars15m":
        return G.load_panel15m(job.symbol) if job.data == "real" else G.perm15m_panel(job.symbol, job.surrogate_index)
    if job.data == "real":
        return P.load_panel(job.symbol)
    if job.arm not in SURROGATE_ARMS:
        raise ValueError(f"arm {job.arm} has no surrogates (D-77)")
    return Q.perm_panel(job.symbol, job.surrogate_index)


def train_months(arm: str, prereg=None) -> int:
    return TRAIN_MONTHS.get(arm, int((prereg or _prereg())["windows"]["train_months"]))


def train_rows(panel: pd.DataFrame, job: Job, prereg=None) -> np.ndarray:
    """Boolean mask: usable training rows of the arm's window at ``job.tau``."""
    usable = P.usable_mask(panel, job.target, job.horizon)
    return train_mask(panel.index, job.tau, train_months(job.arm, prereg), job.horizon, usable)


def fit_rows(panel: pd.DataFrame, job: Job, prereg=None) -> np.ndarray:
    """Rows a full-window fit passes to ``fit`` (the pair X_ref uses these, as ``P.fit_rows``)."""
    prereg = prereg or _prereg()
    tr = train_rows(panel, job, prereg)
    if job.arm == "naive":
        return tr
    pos = np.flatnonzero(tr)
    keep = ~P.purged_before_tail(panel.index[pos], job.horizon, float(prereg["validation"]["tail_frac"]))
    out = np.zeros(len(panel), dtype=bool)
    out[pos[keep]] = True
    return out


def fit_inputs(job: Job, panel: pd.DataFrame, prereg=None) -> dict:
    """As ``runner.execute.fit_inputs`` with the arm's window and bag count."""
    prereg = prereg or _prereg()
    v = prereg["validation"]
    h = int(job.horizon)
    pos = np.flatnonzero(train_rows(panel, job, prereg)).astype(np.int64)
    if len(pos) == 0:
        raise ValueError(f"no training rows for {job}")
    if job.arm == "naive":
        return {"rows": pos, "bags": None, "train_rows": pos, "val_start": None}
    ts_tr = panel.index[pos]
    common = dict(n_bags=1 if job.arm == "bags1" else int(v["outer_bags"]), tail_frac=float(v["tail_frac"]),
                  block_hours=int(v["block_hours"]), bag_train_frac=float(v["bag_train_frac"]))
    if job.protocol == "half":
        mask, vs = half_sample(ts_tr, h, float(v["tail_frac"]), int(v["block_hours"]), int(job.sample_seed))
        rows = pos[mask]
        bags = time_ordered_bags(ts_tr[mask], h, seed=int(job.seed), val_start=vs, block_origin=ts_tr[0], **common)
    else:
        rows, vs = pos, None
        bags = time_ordered_bags(ts_tr, h, seed=int(job.seed), **common)
    return {"rows": rows, "bags": bags, "train_rows": pos, "val_start": vs}


# --------------------------------------------------------------------------- models and export

def models_cfg(arm: str, prereg=None) -> dict:
    m = copy.deepcopy((prereg or _prereg())["models"])
    if arm == "interactions5":
        m["ebm"]["overrides"]["interactions"] = int(m["ebm_interactions"]["interactions"])
    return m


def _fit_naive(X, y, kind: str, seed: int):
    import time

    from ..models.ebm import _estimator_class

    est = _estimator_class(kind)(random_state=int(seed), n_jobs=1, feature_names=P.feature_names(),
                                 feature_types=P.feature_types())
    t0 = time.perf_counter()
    est.fit(X, y)
    return est, {"n_rows_fit": int(len(X)), "best_iteration": np.asarray(est.best_iteration_).astype(np.int32),
                 "fit_seconds": float(time.perf_counter() - t0)}


def export_mains(model) -> dict[str, np.ndarray]:
    """Main effects in the primary export format, plus ``pairs`` (k x 2) of the interaction terms."""
    from ..models.ebm import _nominal_categories

    n_feat = len(model.feature_names_in_)
    terms = [tuple(t) for t in model.term_features_]
    if terms[:n_feat] != [(j,) for j in range(n_feat)]:
        raise ValueError(f"expected the {n_feat} main effects first, in feature order; got {terms[:n_feat]}")
    pairs = [t for t in terms[n_feat:]]
    if any(len(t) != 2 for t in pairs):
        raise ValueError(f"expected pairs after the main effects, got {pairs}")
    out = {"intercept": np.asarray(model.intercept_, dtype=np.float64).reshape(1),
           "term_features": np.arange(n_feat, dtype=np.int32),
           "pairs": np.asarray(pairs, dtype=np.int32).reshape(-1, 2)}
    for j in range(n_feat):
        scores = np.asarray(model.term_scores_[j])
        bins = model.bins_[j][0]
        if model.feature_types_in_[j] == "continuous":
            out[f"cuts_{j}"] = np.asarray(bins, dtype=np.float64)
        else:
            out[f"cats_{j}"] = _nominal_categories(bins, j)
        out[f"scores_{j}"] = scores.astype(np.float32)
    return out


def _ns(idx) -> np.ndarray:
    return np.asarray(pd.DatetimeIndex(idx).as_unit("ns").asi8, dtype=np.int64)


def run_tier2_job(job: Job) -> tuple[dict, dict]:
    """One Tier 2 fit; same arrays and meta as ``runner.execute.run_fit_job``."""
    from ..models.ebm import fit_ebm
    from ..runner.execute import model_kind, provenance

    if job.arm not in ARMS:
        raise ValueError(f"unknown Tier 2 arm {job.arm!r}")
    prereg = _prereg()
    panel = arm_panel(job)
    inp = fit_inputs(job, panel, prereg)
    rows, bags = inp["rows"], inp["bags"]
    names = P.feature_names()
    ycol = P.target_column(job.target, job.horizon)
    X = panel[names].iloc[rows]
    y = panel[ycol].to_numpy()[rows]
    kind = model_kind(job.target, prereg)
    if kind == "classifier":
        if not np.isin(y, (0.0, 1.0)).all():
            raise ValueError(f"{ycol}: classifier labels must be 0/1 on the train rows")
        y = y.astype(np.int64)
    if job.arm == "naive":
        model, fit_info = _fit_naive(X, y, kind, int(job.seed))
        fitted = np.ones(len(rows), dtype=bool)
    else:
        model, fit_info = fit_ebm(X, y, bags, kind, int(job.seed), models_cfg(job.arm, prereg),
                                  outer_bags=1 if job.arm == "bags1" else None)
        fitted = (bags != 0).any(axis=1)
    te = np.flatnonzero(P.test_rows(panel, job.tau, job.target, job.horizon))
    X_te = panel[names].iloc[te]
    if len(te) == 0:
        pred = np.zeros(0)
    elif kind == "classifier":
        pred = model.predict_proba(X_te)[:, 1]
    else:
        pred = model.predict(X_te)
    arrays = export_mains(model)
    arrays["test_ts"] = _ns(panel.index[te])
    arrays["test_pred"] = np.asarray(pred, dtype=np.float32)
    arrays["test_y"] = np.asarray(panel[ycol].to_numpy()[te], dtype=np.float32)
    arrays["best_iteration"] = np.asarray(fit_info["best_iteration"], dtype=np.int32)
    scalars = {k: v for k, v in fit_info.items()
               if np.ndim(v) == 0 and isinstance(v, (int, float, bool, str, np.generic))}
    ts_rows = panel.index[rows]
    meta = {"job": job.as_dict(), "kind": kind, "fit_info": scalars, "y_train_mean": float(np.mean(y[fitted])),
            "n_test": int(len(te)), "n_train_rows_window": int(len(inp["train_rows"])),
            "n_rows_passed": int(len(rows)), "first_row_ts": ts_rows[0].isoformat(),
            "last_row_ts": ts_rows[-1].isoformat(),
            "val_start": None if inp["val_start"] is None else pd.Timestamp(inp["val_start"]).isoformat(),
            **provenance()}
    return arrays, meta


# --------------------------------------------------------------------------- keys and jobs

@lru_cache(maxsize=1)
def code_hash() -> str:
    from ..runner.jobs import fit_code_hash

    h = hashlib.sha256(fit_code_hash().encode())
    for f in ("fit.py", "panel15m.py"):
        h.update((REPO_ROOT / "src/ebmregime/tier2" / f).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def _data_hash(job: Job) -> str:
    from . import panel15m as G

    return G.data_hash15m(job.symbol) if job.arm == "bars15m" else P.data_hash(job.symbol)


def key_fn(job: Job) -> str:
    return job_key(job, code=code_hash(), data=_data_hash(job))


def arm_taus(arm: str, symbol: str, prereg=None) -> list[str]:
    """The arm's retrain cut-offs: the primary schedule, every 3rd for ``naive`` (3-month step), and from
    first_tau + 12 months for ``window24`` (a 24-month window needs 24 months of valid features)."""
    prereg = prereg or _prereg()
    taus = grid_taus(symbol, prereg)
    if arm == "naive":
        return taus[::3]
    if arm == "window24":
        first = (pd.Timestamp(taus[0]) + pd.DateOffset(months=12)).strftime("%Y-%m-%d")
        return [t for t in taus if t >= first]
    return taus


def arm_jobs(arm: str, symbols, targets, data_list=("real",), n_seed: int | None = None, n_half: int | None = None,
             horizon: int = 8, prereg=None) -> list[Job]:
    """Jobs of an arm: replicate seeds from ``splits.replicate_plan`` (the primary's), the first ``n_seed``
    seed fits and ``n_half`` half-samples (default all of ``prereg.replicates``)."""
    prereg = prereg or _prereg()
    out = []
    for symbol in symbols:
        for data in data_list:
            for target in targets:
                for tau in arm_taus(arm, symbol, prereg):
                    for rep in replicate_plan(symbol, tau, target, prereg["replicates"]):
                        lim = n_seed if rep["protocol"] == "seed" else n_half
                        if lim is not None and int(rep["r"]) >= lim:
                            continue
                        out.append(Job(model="ebm", arm=arm, symbol=symbol, tau=tau, target=target,
                                       horizon=int(horizon), protocol=rep["protocol"], r=int(rep["r"]),
                                       seed=int(rep["seed"]),
                                       sample_seed=None if rep["sample_seed"] is None else int(rep["sample_seed"]),
                                       data=str(data)))
    if len(set(out)) != len(out):
        raise AssertionError("duplicate Tier 2 jobs")
    return out


def surrogates(lo: int = 0, hi: int = 9) -> list[str]:
    return [f"surrogate:{i}" for i in range(lo, hi)]


def all_jobs(prereg=None) -> dict[str, list[Job]]:
    """Every Tier 2 fit of this module (D-77, D-78), by stage. Arm E is in :func:`e_jobs`."""
    prereg = prereg or _prereg()
    btc, both = ["BTCUSDT"], ["BTCUSDT", "ETHUSDT"]
    dv = ["dir", "vol"]
    return {
        "F_interactions": arm_jobs("interactions5", both, dv, n_half=5, prereg=prereg),
        "G_15m": arm_jobs("bars15m", btc, dv, prereg=prereg),
        "G_15m_sur": arm_jobs("bars15m", btc, ["vol"], surrogates(), n_half=0, prereg=prereg),
        "H_naive": arm_jobs("naive", btc, dv, n_half=0, prereg=prereg),
        "I_window": arm_jobs("window6", btc, dv, prereg=prereg) + arm_jobs("window24", btc, dv, prereg=prereg),
        "I_window_sur": (arm_jobs("window6", btc, ["vol"], surrogates(), n_half=0, prereg=prereg)
                         + arm_jobs("window24", btc, ["vol"], surrogates(), n_half=0, prereg=prereg)),
        "J_bags1": arm_jobs("bags1", btc, dv, prereg=prereg),
        "J_expanding": arm_jobs("expanding", btc, dv, n_half=0, prereg=prereg),
    }


def e_jobs(prereg=None) -> dict[str, list[Job]]:
    """Arm E: real fits (runner path, all symbols, 3 targets, 15 replicates) and the h = 24 perm
    surrogates 0-8 of BTC and ETH, vol, seed-only (perm path)."""
    from .. import surfloor_tier1 as T
    from ..runner.jobs import expand_grid

    prereg = prereg or _prereg()
    cfg = {"model": "ebm", "arm": "primary", "symbols": list(prereg["symbols"]["panel"]), "horizon": 24,
           "taus": "all", "data": [{"source": "real", "targets": ["dir", "vol", "shuf"]}]}
    sur = [j for s in ("BTCUSDT", "ETHUSDT") for j in T.seed_jobs(s, surrogates(), ["vol"], prereg, horizon=24)]
    return {"E_h24": expand_grid(cfg, prereg), "E_h24_sur": sur}


__all__ = ["ARMS", "CACHE", "all_jobs", "arm_jobs", "arm_panel", "arm_taus", "code_hash", "e_jobs",
           "export_mains", "fit_inputs", "fit_rows", "key_fn", "run_tier2_job", "train_months"]
