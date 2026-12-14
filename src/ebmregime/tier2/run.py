"""Tier 2 command line (D-77).

    python -m ebmregime.tier2.run panel15m                       # build the BTC 15m panel (arm G)
    python -m ebmregime.tier2.run plan                           # dry-run: jobs, cached, to run, per stage
    python -m ebmregime.tier2.run fit STAGE [--workers 16]       # one fit stage (names from ``plan``)
    python -m ebmregime.tier2.run pairs STAGE [--workers 16]     # one pair stage
    python -m ebmregime.tier2.run analysis [--reps 9999]         # D-77 statistics
"""

from __future__ import annotations

import argparse
import json
import sys


def _stages():
    from .. import surfloor_perm as Q
    from ..runner.jobs import job_key
    from . import fit as F

    st = {}
    E = F.e_jobs()
    st["E_h24"] = (E["E_h24"], None, job_key, None)               # runner path, frozen cache
    st["E_h24_sur"] = (E["E_h24_sur"], Q.run_perm_job, Q.key_fn, Q.CACHE)
    for name, jobs in F.all_jobs().items():
        st[name] = (jobs, F.run_tier2_job, F.key_fn, F.CACHE)
    return st


def cmd_plan() -> dict:
    from ..runner.run import plan_jobs

    out = {}
    for name, (jobs, _, kf, root) in _stages().items():
        keyed, finished = plan_jobs(jobs, root, key_fn=kf)
        n_c = sum(k in finished for k, _ in keyed)
        out[name] = {"jobs": len(keyed), "cached": n_c, "to_run": len(keyed) - n_c}
    tot = {k: sum(v[k] for v in out.values()) for k in ("jobs", "cached", "to_run")}
    print(f"{'stage':<16}{'jobs':>8}{'cached':>8}{'to run':>8}")
    for k, v in out.items():
        print(f"{k:<16}{v['jobs']:>8}{v['cached']:>8}{v['to_run']:>8}")
    print(f"{'total':<16}{tot['jobs']:>8}{tot['cached']:>8}{tot['to_run']:>8}")
    return out


def cmd_fit(stage: str, workers: int, log=None) -> dict:
    from ..runner.run import run_jobs

    jobs, fn, kf, root = _stages()[stage]
    kw = {} if fn is None else {"job_fn": fn}
    s = run_jobs(jobs, n_workers=workers, key_fn=kf, root=root, log_path=log, **kw)
    print(json.dumps(s, default=str), flush=True)
    if s.get("n_errors"):
        raise SystemExit(1)
    return s


def cmd_pairs(stage: str, workers: int):
    from .pairs import run, specs

    return run(specs()[stage], stage, workers)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Tier 2 (D-77)")
    ap.add_argument("cmd", choices=["panel15m", "plan", "fit", "pairs", "analysis"])
    ap.add_argument("stage", nargs="?")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--log", default=None)
    ap.add_argument("--reps", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "panel15m":
        from .panel15m import build

        p = build()
        print(f"15m panel: {len(p)} rows")
    elif a.cmd == "plan":
        cmd_plan()
    elif a.cmd == "fit":
        cmd_fit(a.stage, a.workers, a.log)
    elif a.cmd == "pairs":
        cmd_pairs(a.stage, a.workers)
    else:
        from .analysis import main as amain

        return amain([] if a.reps is None else ["--reps", str(a.reps)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
