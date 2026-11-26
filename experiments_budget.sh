#!/usr/bin/env bash
# Supplementary experiment: fresh PPO runs to 500k steps that keep checkpoints at
# 100k / 250k / 500k, so fixed training budgets can be compared with 500-game
# evaluations (the main grid only kept the 1.5M-step final weights).
set -u
cd "$(dirname "$0")"
export PYTHONPATH=.
PY=.venv/bin/python
mkdir -p runs/budget
COMMON="--total_steps 500000 --workers 5 --eval_every 1000000 --eval_games 100 --save_at 100000 250000 500000"
run() { local name=$1 init=$2 seed=$3
  [ -f "runs/budget/${name}_s$seed/final.pt" ] && return
  $PY -u -m ptcg.ppo --init "$init" --seed "$seed" --out "runs/budget/${name}_s$seed" $COMMON > "runs/budget/${name}_s$seed.log" 2>&1; }
streamA() { for s in 0 1 2; do run ppo_scratch scratch $s; done; }
streamB() { for s in 0 1 2; do run ppo_bc runs/bc/bc_seed$s.pt $s; done; }
streamA & streamB & wait; echo ALL_DONE
