"""Baseline grids, the job function and the CLI (arms C and D of PLAN §11.2).

* Arm D (``arm_d_jobs``): linear (logistic for dir/shuf, ridge for vol) with 1 full-window fit
  (protocol "seed", r = 0) + the 10 half-samples per window and target (PLAN §7), and HAR (vol,
  full window). Seeds and half-sample draws come from ``splits.replicate_plan``, so a linear
  half-sample uses exactly the rows of the EBM half-sample with the same r.
* Arm C (``arm_c_jobs``): XGB with the full 5 + 10 replicates per window and target.
* H5 surrogate floor (D-72 item 4): on perm surrogates (``--data surrogate:<i>``), vol only; linear
  1 full-window fit per window, XGB the 5 seed-only fits per window; pair shapes at Delta = 12 only.
* Both run through :func:`runner.run.run_jobs` with :func:`run_baseline_job`, :func:`common.key_fn`
  and the baseline cache root.

CLI: ``python -m ebmregime.baselines.jobs {plan,fit} --arm C|D [--symbols ...] [--data real]
[--workers 16] [--limit N] [--log PATH]``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from ..config import load_config
from ..runner.jobs import Job, grid_taus
from ..splits import replicate_plan
from . import common as B

TARGETS = ("dir", "vol", "shuf")


def _jobs(model: str, symbols, targets, data_list, keep, prereg, horizon: int = 8) -> list[Job]:
    out = []
    for symbol in symbols:
        for data in data_list:
            for target in targets:
                for tau in grid_taus(symbol, prereg):
                    for rep in replicate_plan(symbol, tau, target, prereg["replicates"]):
                        if not keep(rep):
                            continue
                        out.append(Job(model=model, arm="primary", symbol=symbol, tau=tau, target=target,
                                       horizon=horizon, protocol=rep["protocol"], r=int(rep["r"]),
                                       seed=int(rep["seed"]),
                                       sample_seed=None if rep["sample_seed"] is None else int(rep["sample_seed"]),
                                       data=data))
    return out


def _full_and_half(rep) -> bool:
    return rep["protocol"] == "half" or rep["r"] == 0


def linear_jobs(symbols, targets=TARGETS, data_list=("real",), prereg=None) -> list[Job]:
    prereg = prereg or load_config("prereg")
    return _jobs("linear", symbols, targets, data_list, _full_and_half, prereg)


def har_jobs(symbols, prereg=None) -> list[Job]:
    prereg = prereg or load_config("prereg")
    return _jobs("har", symbols, ["vol"], ["real"], lambda r: r["protocol"] == "seed" and r["r"] == 0, prereg)


def xgb_jobs(symbols, targets=TARGETS, data_list=("real",), prereg=None, protocols=("seed", "half")) -> list[Job]:
    prereg = prereg or load_config("prereg")
    return _jobs("xgb", symbols, targets, data_list, lambda r: r["protocol"] in protocols, prereg)


def arm_d_jobs(symbols=None, prereg=None) -> list[Job]:
    prereg = prereg or load_config("prereg")
    symbols = symbols or prereg["symbols"]["panel"]
    return linear_jobs(symbols, prereg=prereg) + har_jobs(symbols, prereg)


def arm_c_jobs(symbols=None, prereg=None) -> list[Job]:
    prereg = prereg or load_config("prereg")
    symbols = symbols or prereg["symbols"]["panel"]
    return xgb_jobs(symbols, prereg=prereg)


def run_baseline_job(job: Job):
    """Picklable job function for :func:`runner.run.run_jobs`."""
    if job.model in ("linear", "har"):
        from .linear import run_job
    elif job.model == "xgb":
        from .xgb import run_job
    else:
        raise ValueError(f"not a baseline model: {job.model}")
    return run_job(job)


def plan(jobs, root=None) -> dict:
    from ..runner.run import plan_jobs

    keyed, finished = plan_jobs(jobs, B.cache_root() if root is None else root, key_fn=B.key_fn)
    tot, cached = Counter(), Counter()
    for k, j in keyed:
        g = f"{j.model} {j.symbol} {j.data} {j.target} {j.protocol}"
        tot[g] += 1
        cached[g] += k in finished
    n_cached = sum(cached.values())
    return {"n_jobs": len(keyed), "n_cached": n_cached, "n_todo": len(keyed) - n_cached,
            "groups": {g: {"jobs": tot[g], "cached": cached[g]} for g in sorted(tot)}}


def run(jobs, workers: int = 16, limit=None, log_path=None, max_errors: int = 20) -> dict:
    from ..runner.run import run_jobs

    root = B.cache_root()
    print(f"{len(jobs)} baseline jobs, cache {root}", flush=True)
    return run_jobs(jobs, n_workers=workers, job_fn=run_baseline_job, key_fn=B.key_fn, root=root, limit=limit,
                    log_path=log_path, max_errors=max_errors)


def arm_jobs(arm: str, symbols=None, data_list=("real",), prereg=None) -> list[Job]:
    prereg = prereg or load_config("prereg")
    symbols = symbols or prereg["symbols"]["panel"]
    if arm == "D":
        if list(data_list) == ["real"]:
            return arm_d_jobs(symbols, prereg)
        return _jobs("linear", symbols, ["vol"], data_list, lambda r: r["protocol"] == "seed" and r["r"] == 0, prereg)
    if arm == "C":
        if list(data_list) == ["real"]:
            return arm_c_jobs(symbols, prereg)
        return xgb_jobs(symbols, ["vol"], data_list, prereg, protocols=("seed",))
    raise ValueError(f"arm must be C or D, got {arm!r}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="baseline arms C (XGB + TreeSHAP) and D (linear, HAR)")
    ap.add_argument("cmd", choices=["plan", "fit"])
    ap.add_argument("--arm", required=True, choices=["C", "D"])
    ap.add_argument("--symbols", nargs="+", default=None)
    ap.add_argument("--data", nargs="+", default=["real"],
                    help="real, or perm surrogates as surrogate:<i> (vol only, seed-only for XGB)")
    ap.add_argument("--sur-range", nargs=2, type=int, default=None, metavar=("LO", "HI"),
                    help="shorthand for --data surrogate:LO .. surrogate:HI-1")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--log", default=None)
    a = ap.parse_args(argv)
    data = [f"surrogate:{i}" for i in range(*a.sur_range)] if a.sur_range else a.data
    jobs = arm_jobs(a.arm, a.symbols, data)
    if a.cmd == "plan":
        print(json.dumps(plan(jobs), indent=1))
        return 0
    s = run(jobs, a.workers, a.limit, a.log)
    print(json.dumps(s, default=str), flush=True)
    return 0 if s["n_errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
