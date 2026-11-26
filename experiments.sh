#!/usr/bin/env bash
# Main experiment grid, run as two parallel streams (5 rollout workers each).
# Stream A: PPO from scratch; Stream B: PPO from BC. Then the shaping stretch goal.
cd "$(dirname "$0")"
export PYTHONPATH=.
PY=.venv/bin/python
STEPS=${STEPS:-1500000}
COMMON="--total_steps $STEPS --workers 5 --eval_every 150000 --eval_games 200"
run() { # name init seed extra...
  local name=$1 init=$2 seed=$3; shift 3
  [ -f "runs/${name}_s$seed/final.pt" ] && return
  $PY -u -m ptcg.ppo --init "$init" --seed "$seed" --out "runs/${name}_s$seed" $COMMON "$@" > "runs/${name}_s$seed.log" 2>&1
}
streamA() { for s in 0 1 2; do run ppo_scratch scratch $s; done; run ppo_scratch_shaped scratch 0 --shaping 0.5; }
streamB() { for s in 0 1 2; do run ppo_bc runs/bc/bc_seed$s.pt $s; done; run ppo_scratch_shaped scratch 1 --shaping 0.5; }
streamA & streamB & wait
echo ALL_DONE
