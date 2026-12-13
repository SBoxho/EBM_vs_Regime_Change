"""Tier 1 EBM pair sets (D-57, D-62, D-72) from the cached seed fits.

    python scripts/tier1_pairs.py plan                 # pair counts and missing fits of every set
    python scripts/tier1_pairs.py ebm-real [--workers 16]
    python scripts/tier1_pairs.py ebm-perm-eth [--workers 16]

* ``ebm-real``: real data, all four symbols, targets dir / vol / shuf, every lag of
  ``prereg.stability.lags_months`` -> ``results/tier1/ebm_real_pairs.parquet``.
* ``ebm-perm-eth``: ETH perm surrogates, vol 0-119 and dir 0-19 (D-71), every lag ->
  ``results/tier1/ebm_perm_eth_pairs.parquet``. The BTC perm pairs are the slice's
  (``results/surfloor/perm_control_pairs``, ``perm_ext_vol_pairs``), read by ``tier1.analysis``.

Baseline pair sets are built by ``python -m ebmregime.tier1.baseline_pairs``.
"""

from __future__ import annotations

import argparse
import json
import sys

from ebmregime.config import load_config
from ebmregime.tier1 import pairs as TP

SYMBOLS = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "SOLUSDT"]
SETS = {
    "ebm-real": [(s, "runner", ["real"], ["dir", "vol", "shuf"]) for s in SYMBOLS],
    "ebm-perm-eth": [("ETHUSDT", "perm", [f"surrogate:{i}" for i in range(120)], ["vol"]),
                     ("ETHUSDT", "perm", [f"surrogate:{i}" for i in range(20)], ["dir"])],
}
OUT_NAME = {"ebm-real": "ebm_real_pairs", "ebm-perm-eth": "ebm_perm_eth_pairs"}


def plan() -> dict:
    from ebmregime import surfloor_perm as Q
    from ebmregime.runner import cache

    pr = load_config("prereg")
    lags = list(pr["stability"]["lags_months"])
    done = {"runner": cache.finished_keys(None), "perm": cache.finished_keys(Q.CACHE)}
    out = {}
    for name, specs in SETS.items():
        n_pairs, n_fits, missing = 0, 0, 0
        for spec in specs:
            symbol, source, data_list, targets = spec
            jobs, keys = TP._jobs_and_keys(symbol, source, data_list, targets, pr)
            n_fits += len(keys)
            missing += sum(k not in done[source] for k in keys.values())
            n_pairs += len(TP.build_tasks([spec], lags, pr, check_cache=False))
        out[name] = {"pairs": n_pairs, "fits": n_fits, "fits_missing": missing}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Tier 1 EBM pair sets")
    ap.add_argument("cmd", choices=["plan", *SETS])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        print(json.dumps(plan(), indent=1))
        return 0
    TP.cmd_pairs(SETS[a.cmd], OUT_NAME[a.cmd], workers=a.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
