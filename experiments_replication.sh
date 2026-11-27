#!/usr/bin/env bash
# Replication on fresh seeds (see REPLICATION_PROTOCOL.md): new BC model and
# BC-initialized PPO to 750k steps, checkpoints every 50k, seeds 3-5 in parallel.
set -u
cd "$(dirname "$0")"
export PYTHONPATH=.
PY=.venv/bin/python
OUT=runs/replication
mkdir -p "$OUT/bc"
SAVE=$(seq 50000 50000 750000 | tr '\n' ' ')
stream() { local s=$1
  [ -f "$OUT/bc/bc_seed$s.pt" ] && [ -f "$OUT/bc/bc_seed${s}_metrics.json" ] || \
    $PY -u -m ptcg.train_bc --data data/expert --out "$OUT/bc" --seed "$s" --workers 3 > "$OUT/bc/train_seed$s.log" 2>&1
  [ -f "$OUT/ppo_bc_s$s/final.pt" ] || \
    $PY -u -m ptcg.ppo --init "$OUT/bc/bc_seed$s.pt" --seed "$s" --out "$OUT/ppo_bc_s$s" \
      --total_steps 750000 --workers 3 --eval_every 10000000 --eval_games 100 --save_at $SAVE \
      > "$OUT/ppo_bc_s$s.log" 2>&1; }
for s in 3 4 5; do stream $s & done
wait; echo ALL_DONE
