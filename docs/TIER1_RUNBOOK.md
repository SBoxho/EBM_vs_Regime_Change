# Tier 1 runbook

How to run the Tier 1 grid (PLAN §11.2 arms A–D, as amended by D-71, D-72 and D-73), watch it, resume it, and what comes after. The chain only fits and builds pairs. The confirmatory analysis (D-72) is a separate step.

## What runs

`scripts/tier1_chain.sh` runs these stages in order. Each stage's log is `results/tier1/<stage>.log` and the chain log is `results/tier1/chain.log`.

| Stage | What | Fits to run | Wall-h (est., D-73) |
|---|---|---|---|
| `b_eth_perm_vol` | ETH perm surrogates 0–119, vol, 5 seed-only fits per window (D-71) | 49,800 | ≈ 7.7 |
| `b_eth_perm_dir` | ETH perm surrogates 0–19, dir | 8,300 | ≈ 1.3 |
| `a_ebm` | Arm A, EBM primary, 4 symbols × 3 targets × 15 replicates (BTC cached) | 9,990 | ≈ 0.75 |
| `d_real` | Arm D: linear (full window + 10 half-samples) and HAR, real | 10,370 | ≈ 0.35 |
| `d_sur` | Linear, perm surrogates 0–19 of BTC and ETH, vol (H5 floor, D-72 item 4) | 3,320 | ≈ 0.15 |
| `c_real` | Arm C: XGB + interventional TreeSHAP, 15 replicates, real | 13,725 | ≈ 1.35 |
| `c_sur` | XGB, perm surrogates 0–19 of BTC and ETH, vol, 5 seed fits (H5 floor) | 16,600 | ≈ 1.9 |
| `pairs_ebm_real` | EBM pairs, real, all symbols, targets and lags | — | ≈ 0.05 |
| `pairs_ebm_perm_eth` | EBM pairs, ETH perm (vol 0–119, dir 0–19), all lags | — | ≈ 0.4 |
| `pairs_xgb_*`, `pairs_linear_*` | Baseline per-pair G from the stored shapes (vol) | — | < 0.1 |
| **Total** | | **≈ 112,000** | **≈ 14 h** |

BTC perm surrogates (vol 0–119, dir 0–19) and the BTC arm A fits are already cached, so they are not refitted.

## Before launching

- Commit everything; the chain logs `git rev-parse HEAD` at its start.
- Check the cache hashes are unchanged: `.venv/Scripts/python.exe -m pytest -q tests/test_cache_invariants.py`.
- Dry-run (no fits): see "Dry-run commands" below.
- **The machine must not sleep.** D-66 lost about 5 h to sleep. On Windows: Settings → System → Power → "When plugged in, put my device to sleep after" → **Never**, and keep the laptop on mains power with the lid open (or the lid action set to "Do nothing" when plugged in).

## Launch

From Git Bash in the repository:

```bash
nohup bash scripts/tier1_chain.sh > /dev/null 2>&1 &
```

`WORKERS=12 bash scripts/tier1_chain.sh` runs with fewer workers, for example to keep the machine usable.

## Watch

- `cat results/tier1/chain.log`: one line per stage start, end or failure.
- `tail -3 results/tier1/<stage>.log`: the stage's progress line (done / to do / rate / ETA).
- `results/tier1/<stage>.progress.jsonl`: one line per finished fit.

## Resume or retry

- **Interrupted** (sleep, reboot, crash): rerun the same command. Stages with a `.done` file are skipped. The interrupted fit stage replans from its cache and runs only the missing fits.
- **Failed stage:** the chain stops and logs `STAGE <name> FAILED`. Read `results/tier1/<name>.log`, fix the cause, and rerun.
- **Redo a stage:** delete `results/tier1/<stage>.done`. Fits are still taken from the cache.

## After the chain

1. Analysis (D-72), at 9,999 bootstrap draws:
   `.venv/Scripts/python.exe -m ebmregime.tier1.analysis report`
   It writes `results/tier1/analysis.json` and prints the family table.
   - H1-vol: BTC + ETH pooled rank (121 members), shifted null at 1, 1.25 and 0.8. BTC and ETH alone are reported next to it, and XRP and SOL get the borrowed-reference M.
   - H2: seed share under the surrogate floor.
   - H3: four-symbol regression with symbol fixed effects. Also reported: the 2× block, BTC + ETH only, and the surrogate-slope check.
   - H5: XGB and LR paired differences, and each model's SNR on the pair X_ref.
   - Family: interim Bonferroni at 0.01 (H4 comes at M5), plus Holm without H4.
2. Descriptive, per symbol (`ebmregime.tier1.report`): positive control, half-sample floor table (the seed share D-72 item 3 uses for XRP and SOL), γ(Δ).
3. Log the results in DECISIONS as the next entry, with the numbers and any deviation.

## Dry-run commands

```bash
PY=.venv/Scripts/python.exe
$PY -m ebmregime.surfloor_tier1 plan --symbol ETHUSDT --target vol --lo 0 --hi 120
$PY -m ebmregime.surfloor_tier1 plan --symbol ETHUSDT --target dir --lo 0 --hi 20
$PY scripts/run_grid.py configs/grid_tier1.yaml --dry-run
$PY -m ebmregime.baselines.jobs plan --arm D
$PY -m ebmregime.baselines.jobs plan --arm D --symbols BTCUSDT ETHUSDT --sur-range 0 20
$PY -m ebmregime.baselines.jobs plan --arm C
$PY -m ebmregime.baselines.jobs plan --arm C --symbols BTCUSDT ETHUSDT --sur-range 0 20
$PY scripts/tier1_pairs.py plan
```

## Caches

| Cache | Root | Key code hash |
|---|---|---|
| EBM fits (arm A) | `data/cache/fits` | `fit_code_hash()` = `5d2f0c66…` |
| Perm-surrogate EBM fits (arm B) | `data/cache/fits_perm` | `surfloor_perm.code_hash()` = `c20d8c80…` |
| Baselines (arms C, D) | `data/cache/fits_baseline` | `baselines.common.code_hash(model)` |

All three are gitignored. `tests/test_cache_invariants.py` pins the first two hashes. Editing a baseline module changes that model's key and refits only that model.
