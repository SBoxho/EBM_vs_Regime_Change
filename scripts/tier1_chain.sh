#!/usr/bin/env bash
# Tier 1 launch chain (PLAN §11.2 arms A-D; D-71, D-72, D-73). Runbook: docs/TIER1_RUNBOOK.md.
#
#   bash scripts/tier1_chain.sh              # WORKERS=16 by default
#
# * Each stage writes results/tier1/<stage>.log; the chain log is results/tier1/chain.log.
# * Stops at the first failing stage (non-zero exit; fit stages fail on any fit error).
# * Resumable: a finished stage leaves results/tier1/<stage>.done and is skipped on rerun; an
#   interrupted fit stage resumes from its fit cache (finished fits are never redone). To redo a
#   stage, delete its .done file.
# * Fits only and pair building. The confirmatory analysis is a separate, deliberate step
#   (python -m ebmregime.tier1.analysis report).
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python.exe}   # override for Linux/macOS: PY=.venv/bin/python
D=results/tier1
mkdir -p "$D"
L=$D/chain.log
W=${WORKERS:-16}
FLOOR="BTCUSDT ETHUSDT"
ALL="BTCUSDT ETHUSDT XRPUSDT SOLUSDT"

stage() {
  local name=$1; shift
  if [ -f "$D/$name.done" ]; then
    echo "STAGE $name skipped (done $(cat "$D/$name.done"))" >> "$L"; return 0
  fi
  echo "STAGE $name start $(date '+%F %H:%M')" >> "$L"
  if ! "$@" > "$D/$name.log" 2>&1; then
    echo "STAGE $name FAILED $(date '+%F %H:%M') (see $D/$name.log)" >> "$L"; exit 1
  fi
  date '+%F %H:%M' > "$D/$name.done"
  echo "STAGE $name done $(date '+%F %H:%M'): $(tail -1 "$D/$name.log" | cut -c1-200)" >> "$L"
}

echo "CHAIN start $(date '+%F %H:%M') workers=$W commit=$(git rev-parse --short HEAD)" >> "$L"

# B. ETH perm surrogates (D-71): vol 0-119, dir 0-19; 5 seed-only fits per window (58,100 fits, ~9 h)
stage b_eth_perm_vol $PY -m ebmregime.surfloor_tier1 fit --symbol ETHUSDT --target vol --lo 0 --hi 120 \
  --workers "$W" --log "$D/b_eth_perm_vol.progress.jsonl"
stage b_eth_perm_dir $PY -m ebmregime.surfloor_tier1 fit --symbol ETHUSDT --target dir --lo 0 --hi 20 \
  --workers "$W" --log "$D/b_eth_perm_dir.progress.jsonl"

# A. EBM primary, 4 symbols (13,725 jobs; BTC cached)
stage a_ebm $PY scripts/run_grid.py configs/grid_tier1.yaml --workers "$W"

# D. Linear + HAR, real; linear on perm surrogates 0-19 of BTC and ETH, vol (H5 floor, D-72)
stage d_real $PY -m ebmregime.baselines.jobs fit --arm D --workers "$W" --log "$D/d_real.progress.jsonl"
stage d_sur $PY -m ebmregime.baselines.jobs fit --arm D --symbols $FLOOR --sur-range 0 20 \
  --workers "$W" --log "$D/d_sur.progress.jsonl"

# C. XGB + TreeSHAP, real; XGB on perm surrogates 0-19 of BTC and ETH, vol (H5 floor, D-72)
stage c_real $PY -m ebmregime.baselines.jobs fit --arm C --workers "$W" --log "$D/c_real.progress.jsonl"
stage c_sur $PY -m ebmregime.baselines.jobs fit --arm C --symbols $FLOOR --sur-range 0 20 \
  --workers "$W" --log "$D/c_sur.progress.jsonl"

# Pairs: EBM real (all symbols, targets, lags) and ETH perm; baselines (vol)
stage pairs_ebm_real $PY scripts/tier1_pairs.py ebm-real --workers "$W"
stage pairs_ebm_perm_eth $PY scripts/tier1_pairs.py ebm-perm-eth --workers "$W"
stage pairs_xgb_real $PY -m ebmregime.tier1.baseline_pairs --model xgb --symbols $ALL --data real --lags 1 12 \
  --out xgb_real_pairs --workers "$W"
stage pairs_xgb_sur $PY -m ebmregime.tier1.baseline_pairs --model xgb --symbols $FLOOR --sur-range 0 20 --lags 12 \
  --out xgb_sur_pairs --workers "$W"
stage pairs_linear_real $PY -m ebmregime.tier1.baseline_pairs --model linear --symbols $ALL --data real --lags 1 12 \
  --out linear_real_pairs --workers "$W"
stage pairs_linear_sur $PY -m ebmregime.tier1.baseline_pairs --model linear --symbols $FLOOR --sur-range 0 20 \
  --lags 12 --out linear_sur_pairs --workers "$W"

echo "CHAIN ALL DONE $(date '+%F %H:%M')" >> "$L"
