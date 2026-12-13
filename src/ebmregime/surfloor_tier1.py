"""Symbol-generic perm-surrogate jobs for Tier 1 (arm B; D-60 generator, D-71 budget; lead-owned).

:func:`surfloor.seed_jobs` hard-codes ``SYMBOL = "BTCUSDT"``. This module builds the same seed-only
jobs for any symbol, target set and surrogate index range, and runs them through the unchanged
perm path of :mod:`surfloor_perm` (``run_perm_job``, ``key_fn``, ``CACHE``). Because the job fields,
the key function and the cache root are unchanged, BTC jobs built here have exactly the keys of
:func:`surfloor.seed_jobs` / :func:`surfloor_ext.ext_jobs`, so the cached BTC fits are reused.

No surrogate count is hard-coded here: callers pass the index range (D-71 sets them).

CLI: ``python -m ebmregime.surfloor_tier1 {plan,fit} --symbol ETHUSDT --target vol --lo 0 --hi 120``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from . import surfloor_perm as Q
from .config import load_config

H = 8


def datasets(lo: int, hi: int) -> list[str]:
    """``["surrogate:lo", ..., "surrogate:hi-1"]``."""
    if not 0 <= int(lo) <= int(hi):
        raise ValueError(f"need 0 <= lo <= hi, got {lo}, {hi}")
    return [f"surrogate:{i}" for i in range(int(lo), int(hi))]


def seed_jobs(symbol: str, data_list, targets, prereg=None, horizon: int = H):
    """Seed-only jobs (protocol i, prereg replicate seeds) of ``symbol`` for each data set and target,
    every window of ``prereg.windows``. Same fields and order as :func:`surfloor.seed_jobs`."""
    from .runner.jobs import expand_grid

    prereg = prereg or load_config("prereg")
    cfg = {"model": "ebm", "arm": "primary", "symbols": [symbol], "horizon": int(horizon), "taus": "all",
           "data": [{"source": d, "targets": list(targets)} for d in data_list]}
    return [j for j in expand_grid(cfg, prereg) if j.protocol == "seed"]


def perm_jobs(symbol: str, target: str, lo: int, hi: int, prereg=None):
    """Seed-only jobs of perm surrogates ``lo..hi-1`` of ``symbol`` for one target."""
    return seed_jobs(symbol, datasets(lo, hi), [target], prereg)


def jobs_for(spec, prereg=None):
    """``spec``: iterable of ``(symbol, target, lo, hi)``. Concatenated jobs; duplicates rejected."""
    prereg = prereg or load_config("prereg")
    out = [j for sym, tgt, lo, hi in spec for j in perm_jobs(sym, tgt, lo, hi, prereg)]
    if len(set(out)) != len(out):
        raise ValueError("overlapping job specs")
    return out


def plan(jobs, root=None) -> dict:
    """Cache dry-run in the style of :func:`runner.run.plan_jobs` with the perm key and cache root.
    Returns totals and per (symbol, target) counts of jobs and cached jobs, and the missing keys."""
    from .runner.run import plan_jobs

    keyed, finished = plan_jobs(jobs, Q.CACHE if root is None else root, key_fn=Q.key_fn)
    tot, cached = Counter(), Counter()
    missing = []
    for k, j in keyed:
        g = (j.symbol, j.target)
        tot[g] += 1
        if k in finished:
            cached[g] += 1
        else:
            missing.append((k, j))
    groups = {f"{s} {t}": {"jobs": tot[(s, t)], "cached": cached[(s, t)]} for s, t in sorted(tot)}
    n_cached = sum(cached.values())
    return {"n_jobs": len(keyed), "n_cached": n_cached, "n_todo": len(keyed) - n_cached, "groups": groups,
            "missing": missing}


def cmd_fit(spec, workers: int = 16, limit: int | None = None, log_path=None) -> dict:
    """Run the perm-surrogate seed fits of ``spec`` (resumable; cached keys are skipped)."""
    from .runner.run import run_jobs

    jobs = jobs_for(spec)
    print(f"{len(jobs)} seed-only perm-surrogate jobs {list(spec)}, cache {Q.CACHE}", flush=True)
    s = run_jobs(jobs, n_workers=workers, job_fn=Q.run_perm_job, key_fn=Q.key_fn, root=Q.CACHE, limit=limit,
                 log_path=log_path)
    print(json.dumps(s, default=str), flush=True)
    return s


def _parse_spec(args) -> list[tuple[str, str, int, int]]:
    return [(args.symbol, t, int(args.lo), int(args.hi)) for t in args.target]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="perm-surrogate seed fits for any symbol (D-60, D-71)")
    ap.add_argument("cmd", choices=["plan", "fit"])
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--target", nargs="+", required=True, choices=["dir", "vol", "shuf"])
    ap.add_argument("--lo", type=int, required=True)
    ap.add_argument("--hi", type=int, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--log", default=None, help="progress log (default <cache>/progress.jsonl)")
    a = ap.parse_args(argv)
    spec = _parse_spec(a)
    if a.cmd == "plan":
        p = plan(jobs_for(spec))
        p.pop("missing")
        print(json.dumps(p, indent=1))
        return 0
    s = cmd_fit(spec, a.workers, a.limit, a.log)
    return 0 if s["n_errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
