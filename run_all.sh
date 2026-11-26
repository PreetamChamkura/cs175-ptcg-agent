#!/usr/bin/env bash
# Full pipeline: expert data -> BC -> PPO (scratch vs BC init, 2 seeds) -> eval -> plots.
# Usage: ./run_all.sh [total_ppo_steps]
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-.venv/bin/python}"
export PYTHONPATH=.
STEPS="${1:-1000000}"
SEEDS="${SEEDS:-0 1}"
W="${WORKERS:-10}"
mkdir -p runs/bc results

[ -d data/expert ] || $PY -m ptcg.collect_expert --games 3000 --workers "$W" --out data/expert

for s in $SEEDS; do
  [ -f "runs/bc/bc_seed$s.pt" ] && [ -f "runs/bc/bc_seed${s}_metrics.json" ] || \
    $PY -u -m ptcg.train_bc --data data/expert --out runs/bc --seed "$s" --workers "$W" | tee "runs/bc/train_seed$s.log"
done

for s in $SEEDS; do
  [ -f "runs/ppo_scratch_s$s/final.pt" ] || \
    $PY -u -m ptcg.ppo --init scratch --seed "$s" --total_steps "$STEPS" --workers "$W" --out "runs/ppo_scratch_s$s" \
      | tee "runs/ppo_scratch_s$s.log"
  [ -f "runs/ppo_bc_s$s/final.pt" ] || \
    $PY -u -m ptcg.ppo --init "runs/bc/bc_seed$s.pt" --seed "$s" --total_steps "$STEPS" --workers "$W" --out "runs/ppo_bc_s$s" \
      | tee "runs/ppo_bc_s$s.log"
done

$PY -u -m ptcg.evaluate --games 500 --workers "$W" --out results | tee results/eval.log
$PY -m ptcg.plots --runs runs --results results
