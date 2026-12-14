"""Tier 2 pairs (D-77): the D-57 pair statistic per arm, and the paired arm-against-primary comparison.

* :func:`pair_task`: per-feature g, seed floors and amplitudes of one pair of an arm, on the arm's own
  panel and windows (arms E, G, I and their surrogates). The X_ref and cells are built from both
  windows' fit rows as in ``tier1.pairs.pair_task``; the X_ref seed carries the arm and horizon, so
  arms never share an X_ref draw by accident. For arm E (``arm="primary"``, h = 24) this is exactly the
  Tier 1 computation at h = 24.
* :func:`paired_task`: arms H and J (D-77 item 2). On the primary's pair X_ref and cells at the same
  (tau_a, tau_b), g of the arm's fits and g of the primary's fits (5 seed-only fits each), and their
  seed floors.
* :func:`selection_task`: arm F (D-77 item 3): the selected pair sets of every fit of a window.

Sources: ``runner`` (frozen cache), ``perm`` (perm cache) and ``tier2`` (``tier2.fit.CACHE``).
"""

from __future__ import annotations

import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .. import panel as P
from ..config import REPO_ROOT, load_config

OUT = REPO_ROOT / "results" / "tier2"


@lru_cache(maxsize=256)
def _read(key: str, source: str):
    from .. import surfloor_perm as Q
    from ..runner import cache
    from . import fit as F

    root = {"runner": None, "perm": Q.CACHE, "tier2": F.CACHE}[source]
    return cache.read(key, root)


def _panel(arm: str, symbol: str, data: str) -> pd.DataFrame:
    from .. import surfloor_perm as Q
    from . import fit as F

    if arm == "primary":
        return P.load_panel(symbol) if data == "real" else Q.perm_panel(symbol, int(data.split(":")[1]))
    return F.arm_panel(SimpleNamespace(arm=arm, symbol=symbol, data=data,
                                       surrogate_index=None if data == "real" else int(data.split(":")[1])))


def _mask(pnl, arm: str, tau: str, target: str, horizon: int, prereg) -> np.ndarray:
    from ..runner import compare as C
    from . import fit as F

    if arm == "primary":
        return C._fit_mask(pnl, tau, target, horizon, prereg)
    return F.fit_rows(pnl, SimpleNamespace(arm=arm, tau=tau, target=target, horizon=horizon), prereg)


def _shapes(keys, source: str, X, grid):
    from ..explain import cell_shapes_many
    from ..models.ebm import eval_terms_from_export

    return cell_shapes_many(np.stack([eval_terms_from_export(_read(k, source)[0], X) for k in keys]), grid)


def _rows(head: dict, Sa, Sb, grid, prefix: str = "") -> list[dict]:
    from ..stability import floor as Fl
    from ..tier1.pairs import amplitude2

    return [{**head, "feature": name, f"{prefix}g": Fl.cross_mean_d2(Sa[j], Sb[j], grid.weights[j]),
             f"{prefix}s2_seed_a": 0.5 * Fl.pair_mean_d2(Sa[j], grid.weights[j]),
             f"{prefix}s2_seed_b": 0.5 * Fl.pair_mean_d2(Sb[j], grid.weights[j]),
             f"{prefix}a2_a": amplitude2(Sa[j], grid.weights[j]), f"{prefix}a2_b": amplitude2(Sb[j], grid.weights[j])}
            for j, name in enumerate(P.feature_names())]


def pair_task(arm, source, symbol, data, target, tau_a, tau_b, lag, keys_a, keys_b, horizon, prereg) -> list[dict]:
    from ..runner import compare as C

    pnl = _panel(arm, symbol, data)
    ma, mb = _mask(pnl, arm, tau_a, target, horizon, prereg), _mask(pnl, arm, tau_b, target, horizon, prereg)
    parts = (symbol, data, target, tau_a, tau_b, "pair") + (() if arm == "primary" and horizon == 8 else (arm, horizon))
    pos = C._xref([ma, mb], prereg, *parts)
    X = pnl.iloc[pos][P.feature_names()]
    grid = C._cells(X, prereg)
    head = {"arm": arm, "horizon": int(horizon), "symbol": symbol, "data": data, "target": target,
            "tau_a": tau_a, "tau_b": tau_b, "lag": int(lag)}
    return _rows(head, _shapes(keys_a, source, X, grid), _shapes(keys_b, source, X, grid), grid)


def paired_task(arm, symbol, target, tau_a, tau_b, lag, arm_a, arm_b, prim_a, prim_b, prereg) -> list[dict]:
    """g of the arm and of the primary on the primary's pair X_ref (the Tier 1 X_ref of that pair)."""
    from ..runner import compare as C

    pnl = P.load_panel(symbol)
    ma, mb = C._fit_mask(pnl, tau_a, target, 8, prereg), C._fit_mask(pnl, tau_b, target, 8, prereg)
    pos = C._xref([ma, mb], prereg, symbol, "real", target, tau_a, tau_b, "pair")
    X = pnl.iloc[pos][P.feature_names()]
    grid = C._cells(X, prereg)
    head = {"arm": arm, "symbol": symbol, "target": target, "tau_a": tau_a, "tau_b": tau_b, "lag": int(lag)}
    arm_rows = _rows(head, _shapes(arm_a, "tier2", X, grid), _shapes(arm_b, "tier2", X, grid), grid, "arm_")
    prim_rows = _rows(head, _shapes(prim_a, "runner", X, grid), _shapes(prim_b, "runner", X, grid), grid, "prim_")
    return [{**a, **{k: v for k, v in p.items() if k.startswith("prim_")}} for a, p in zip(arm_rows, prim_rows)]


def selection_task(symbol, target, tau, keys) -> dict:
    """Arm F: the selected pairs (sorted tuples) of every fit of one window."""
    sets = [sorted(tuple(sorted(map(int, p))) for p in _read(k, "tier2")[0]["pairs"]) for k in keys]
    return {"symbol": symbol, "target": target, "tau": tau, "sets": sets}


# --------------------------------------------------------------------------- task building

def _groups(jobs, key_fn) -> dict:
    """{(data, symbol, target): {tau: {"seed": [key...], "half": [key...]}}}, replicates sorted by r."""
    g: dict = defaultdict(lambda: defaultdict(lambda: {"seed": [], "half": []}))
    for j in sorted(jobs, key=lambda j: j.r):
        g[(j.data, j.symbol, j.target)][j.tau][j.protocol].append(key_fn(j))
    return {k: dict(sorted(v.items())) for k, v in g.items()}


def _month_lag(a: str, b: str) -> int:
    ta, tb = pd.Timestamp(a), pd.Timestamp(b)
    return (tb.year - ta.year) * 12 + tb.month - ta.month


def pair_tasks(arm: str, source: str, jobs, key_fn, lags, horizon: int, prereg) -> list:
    """Every pair (tau_a, tau_b) of the jobs' windows whose month gap is in ``lags``."""
    from joblib import delayed

    lags = set(int(x) for x in lags)
    out = []
    for (data, sym, target), g in _groups(jobs, key_fn).items():
        taus = list(g)
        for i, a in enumerate(taus):
            for b in taus[i + 1:]:
                lag = _month_lag(a, b)
                if lag in lags:
                    out.append(delayed(pair_task)(arm, source, sym, data, target, a, b, lag, g[a]["seed"],
                                                  g[b]["seed"], horizon, prereg))
    return out


def paired_tasks(arm: str, jobs, lags, prereg) -> list:
    """Arms H and J: each pair of the arm's windows at a lag in ``lags``, with the primary's seed fits."""
    from joblib import delayed

    from ..runner.jobs import job_key
    from .. import surfloor_tier1 as T
    from . import fit as F

    lags = set(int(x) for x in lags)
    out = []
    for (data, sym, target), g in _groups(jobs, F.key_fn).items():
        prim = _groups(T.seed_jobs(sym, ["real"], [target], prereg), job_key)[("real", sym, target)]
        taus = list(g)
        for i, a in enumerate(taus):
            for b in taus[i + 1:]:
                lag = _month_lag(a, b)
                if lag in lags:
                    out.append(delayed(paired_task)(arm, sym, target, a, b, lag, g[a]["seed"], g[b]["seed"],
                                                    prim[a]["seed"], prim[b]["seed"], prereg))
    return out


def run(tasks, out_name: str, workers: int = 16, out_dir: Path | None = None) -> pd.DataFrame:
    from joblib import Parallel

    t0 = time.time()
    res = Parallel(n_jobs=workers, backend="loky", batch_size=8, verbose=2)(tasks)
    rows = [r for rr in res for r in (rr if isinstance(rr, list) else [rr])]
    df = pd.DataFrame(rows)
    out = Path(out_dir) if out_dir is not None else OUT
    out.mkdir(parents=True, exist_ok=True)
    if "sets" in df.columns:
        df["sets"] = df["sets"].map(lambda s: [[list(p) for p in x] for x in s])
        df.to_json(out / f"{out_name}.json", orient="records")
    else:
        df.to_parquet(out / f"{out_name}.parquet")
    print(f"{len(tasks)} tasks in {time.time() - t0:.0f} s -> {out / out_name}", flush=True)
    return df


def specs(prereg=None) -> dict:
    """Every Tier 2 pair stage (D-77): name -> list of delayed tasks."""
    from joblib import delayed

    from .. import surfloor_perm as Q
    from ..runner.jobs import job_key
    from . import fit as F

    prereg = prereg or load_config("prereg")
    lags = list(prereg["stability"]["lags_months"])
    J, E = F.all_jobs(prereg), F.e_jobs(prereg)
    sel = [delayed(selection_task)(s, t, tau, g["seed"] + g["half"])
           for (d, s, t), gg in _groups(J["F_interactions"], F.key_fn).items() for tau, g in gg.items()]
    return {
        "E_h24": pair_tasks("primary", "runner", E["E_h24"], job_key, lags, 24, prereg),
        "E_h24_sur": pair_tasks("primary", "perm", E["E_h24_sur"], Q.key_fn, lags, 24, prereg),
        "G_15m": pair_tasks("bars15m", "tier2", J["G_15m"] + J["G_15m_sur"], F.key_fn, lags, 8, prereg),
        "I_window": pair_tasks("window6", "tier2", [j for j in J["I_window"] + J["I_window_sur"] if j.arm == "window6"],
                               F.key_fn, lags, 8, prereg)
                    + pair_tasks("window24", "tier2", [j for j in J["I_window"] + J["I_window_sur"] if j.arm == "window24"],
                                 F.key_fn, lags, 8, prereg),
        "H_naive": paired_tasks("naive", J["H_naive"], [12], prereg),
        "J_bags1": paired_tasks("bags1", J["J_bags1"], [12], prereg),
        "J_expanding": pair_tasks("expanding", "tier2", J["J_expanding"], F.key_fn, [1], 8, prereg),
        "F_selection": sel,
    }


__all__ = ["OUT", "pair_task", "pair_tasks", "paired_task", "paired_tasks", "run", "selection_task", "specs"]
