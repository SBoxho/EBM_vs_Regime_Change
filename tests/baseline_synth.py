"""Synthetic panel and job helpers shared by the baseline tests (no real data)."""

import numpy as np
import pandas as pd

from ebmregime import panel as P
from ebmregime.config import load_config
from ebmregime.runner.jobs import Job


def synth_panel(seed=0, start="2019-01-01", end="2020-04-01"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="h", tz="UTC", inclusive="left")
    n = len(idx)
    names = P.feature_names()
    df = pd.DataFrame(rng.normal(size=(n, len(names))), index=idx, columns=names)
    df["rv_level_pct"] = rng.uniform(size=n)
    df["hour"] = idx.hour.astype(np.int64)
    df["dow"] = idx.day_of_week.astype(np.int64)
    hour_eff = 0.3 * np.sin(2 * np.pi * df.hour / 24)
    df["features_ok"] = True
    df["y_vol_h8"] = 0.5 * df.rv_ratio_4h - 0.2 * df.rv_level_pct + hour_eff + 0.3 * rng.normal(size=n)
    eta = 0.8 * df.ret_1h + hour_eff
    df["y_dir_h8"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(float)
    df["y_shuf_h8"] = rng.integers(0, 2, n).astype(float)
    return df


def make_job(model, target="vol", protocol="seed", r=0, tau="2020-01-01", data="real", symbol="BTCUSDT"):
    from ebmregime.splits import replicate_plan

    pr = load_config("prereg")
    rep = [x for x in replicate_plan(symbol, tau, target, pr["replicates"]) if x["protocol"] == protocol][r]
    return Job(model=model, symbol=symbol, tau=tau, target=target, protocol=protocol, r=r, seed=int(rep["seed"]),
               sample_seed=rep["sample_seed"], data=data)
