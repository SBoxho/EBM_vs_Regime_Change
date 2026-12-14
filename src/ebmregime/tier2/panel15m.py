"""The 15m-bar panel of arm G (PLAN §11.2; D-77 item 1; D-78 note).

Features keep their clock-time definitions (``ret_1h`` is a one-hour return, ``qv_z_24h`` a 24-hour
volume z-score, ...) and are sampled every 15 minutes. For each offset o in {0, 15, 30, 45} minutes the
15m grid is shifted by -o, aggregated to hourly bars with the unchanged ``data.bars.aggregate``, and
run through the unchanged feature and target builders; the four hourly panels are shifted back by +o
and interleaved. A row stamped ts therefore holds the hour-bar [ts, ts + 1h) and its label over the
next 8 hours (32 bars), known at ts + 9 h, so the time-based purge, bags and test months of
``splits`` apply unchanged with horizon 8 (hours). Offset 0 reproduces the 1h panel exactly.

Archive flags exist for whole hours only: an offset bar is ``volume_suspect`` (or price-conflicted,
hence invalid) if either archive hour it overlaps is.

Written to ``data/interim/panel15m/<SYM>.parquet`` (never committed).
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config, repo_path
from ..splits import stable_seed

OFFSETS_MIN = (0, 15, 30, 45)
SYMBOL = "BTCUSDT"
MEAN_BLOCK_ROWS = 4 * 252          # 252 h at 15m (D-77 item 1)
PURGE_ROWS = 4 * (8 + 1)           # a 15m row's label is known 9 h later: 36 rows


def panel_dir() -> Path:
    return repo_path(load_config("data")["paths"]["interim"]) / "panel15m"


def _offset_bars(grid15: pd.DataFrame, bars1h: pd.DataFrame, o: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shifted 15m grid and its hourly bars with archive flags, for offset ``o`` minutes."""
    from ..data.bars import aggregate

    shift = pd.Timedelta(minutes=o)
    g = grid15.copy()
    g.index = g.index - shift
    agg = aggregate(g, "15m", "1h")
    if o == 0:
        vs = bars1h["volume_suspect"].reindex(agg.index, fill_value=False)
        pc = bars1h["price_conflict"].reindex(agg.index, fill_value=False)
    else:
        # offset bar [HH:o, HH+1:o) overlaps archive hours HH and HH+1 (real clock)
        real = agg.index + shift
        a, b = real.floor("h"), real.floor("h") + pd.Timedelta(hours=1)
        f = lambda col: (bars1h[col].reindex(a, fill_value=False).to_numpy()  # noqa: E731
                         | bars1h[col].reindex(b, fill_value=False).to_numpy())
        vs = pd.Series(f("volume_suspect"), index=agg.index)
        pc = pd.Series(f("price_conflict"), index=agg.index)
    out = agg.copy()
    out["volume_suspect"] = vs.astype(bool).to_numpy()
    out["price_conflict"] = pc.astype(bool).to_numpy()
    out.loc[out["price_conflict"], "valid"] = False
    out.loc[out["price_conflict"], ["open", "high", "low", "close"]] = np.nan
    return g, out


def offset_panel(sym: str, o: int, dcfg: dict, fcfg: dict, pcfg: dict) -> pd.DataFrame:
    """Hourly panel (features, features_ok, targets, valid) of offset ``o``, index shifted back by +o."""
    from ..data import store
    from ..features.build import build_features
    from ..series import hourly_inputs
    from ..targets.build import build_targets

    def inputs(s):
        g, bars = _offset_bars(store.load("grid_15m", s), store.load("bars_1h", s), o)
        return hourly_inputs(g, bars)

    h = inputs(sym)
    partner = inputs(fcfg["cross_partner"][sym])
    feats = build_features(h, partner, fcfg)
    targs = build_targets(h, sym, pcfg, dcfg)
    p = pd.concat([feats, targs, h[["valid"]]], axis=1)
    p.index = p.index + pd.Timedelta(minutes=o)
    return p


def build(sym: str = SYMBOL) -> pd.DataFrame:
    from ..data.download import manifest_hash

    dcfg, fcfg, pcfg = load_config("data"), load_config("features"), load_config("prereg")
    parts = [offset_panel(sym, o, dcfg, fcfg, pcfg) for o in OFFSETS_MIN]
    panel = pd.concat(parts).sort_index()
    if panel.index.has_duplicates:
        raise AssertionError("offset panels overlap")
    start = pd.Timestamp(dcfg["symbols"][sym]["analysis_start"], tz="UTC")
    panel = panel.loc[start:]
    out = panel_dir()
    out.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out / f"{sym}.parquet")
    info = {"symbol": sym, "offsets_min": list(OFFSETS_MIN), "rows": len(panel),
            "features_ok_share": round(float(panel["features_ok"].mean()), 4),
            "manifest_hash": manifest_hash(repo_path(dcfg["paths"]["manifest"]))}
    (out / f"{sym}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    _load.cache_clear()
    return panel


@lru_cache(maxsize=2)
def _load(sym: str) -> pd.DataFrame:
    p = panel_dir() / f"{sym}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run python -m ebmregime.tier2.run panel15m")
    return pd.read_parquet(p)


def load_panel15m(sym: str = SYMBOL) -> pd.DataFrame:
    return _load(sym)


@lru_cache(maxsize=2)
def data_hash15m(sym: str = SYMBOL) -> str:
    d = panel_dir()
    h = hashlib.sha256()
    h.update(json.loads((d / f"{sym}.json").read_text(encoding="utf-8"))["manifest_hash"].encode())
    h.update((d / f"{sym}.parquet").read_bytes())
    return h.hexdigest()


def perm15m_seed(index: int, sym: str = SYMBOL) -> int:
    return stable_seed(int(load_config("prereg")["surrogates"]["seed"]), sym, "perm_surrogate_15m", int(index))


@lru_cache(maxsize=2)
def perm15m_panel(sym: str, index: int) -> pd.DataFrame:
    """D-60 block permutation of the 15m panel: mean block 1,008 rows (252 h), labels purged 36 rows
    before every block end (D-77 item 1)."""
    from ..stability.surrogate import surrogate_bounds
    from ..surfloor_perm import make_perm_surrogate, target_horizons

    pnl = load_panel15m(sym)
    start, end = surrogate_bounds(sym)
    purge = {c: 4 * (h + 1) for c, h in target_horizons(pnl.columns).items()}   # 36 rows at h = 8
    return make_perm_surrogate(pnl, start, end, float(MEAN_BLOCK_ROWS), perm15m_seed(index, sym), purge=purge)
