#!/usr/bin/env bash
# Tier 2 launch chain (PLAN §11.2 arms E-J; D-77, D-78).
#
#   bash scripts/tier2_chain.sh              # WORKERS=16 by default
#
# * Each stage writes results/tier2/<stage>.log; the chain log is results/tier2/chain.log.
# * Stops at the first failing stage. Resumable: a finished stage leaves results/tier2/<stage>.done
#   and is skipped on rerun; an interrupted fit stage resumes from its fit cache.
# * Fits and pairs only. The D-77 statistics are a separate step: python -m ebmregime.tier2.run analysis
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python.exe}   # override for Linux/macOS: PY=.venv/bin/python
D=results/tier2
mkdir -p "$D"
L=$D/chain.log
W=${WORKERS:-16}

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

[ -f data/interim/panel15m/BTCUSDT.parquet ] || stage panel15m $PY -m ebmregime.tier2.run panel15m

# fits: cheap and descriptive stages first, the slow naive arm last
for S in E_h24 E_h24_sur F_interactions G_15m G_15m_sur I_window I_window_sur J_bags1 J_expanding H_naive; do
  stage "fit_$S" $PY -m ebmregime.tier2.run fit "$S" --workers "$W" --log "$D/fit_$S.progress.jsonl"
done

# pairs
for S in E_h24 E_h24_sur G_15m I_window H_naive J_bags1 J_expanding F_selection; do
  stage "pairs_$S" $PY -m ebmregime.tier2.run pairs "$S" --workers "$W"
done

echo "CHAIN ALL DONE $(date '+%F %H:%M')" >> "$L"
