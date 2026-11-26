"""Generate behavior-cloning data: the rule-based expert plays itself.

Every decision is logged as (game id, seat, observation, chosen option
indices, game result) to gzipped JSON lines, one file per worker.

    python -m ptcg.collect_expert --games 3000 --workers 10 --out data/expert
"""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import os
import random
import time

from .agents import RuleAgent
from .engine import Battle, first_player_answer, is_first_decision


def _worker(args):
    wid, game_ids, out_dir, seed = args
    rng = random.Random(seed)
    agents = [RuleAgent(random.Random(seed + 1)), RuleAgent(random.Random(seed + 2))]
    path = os.path.join(out_dir, f"expert_{wid:02d}.jsonl.gz")
    n_dec = 0
    with gzip.open(path, "wt") as fh:
        for gid in game_ids:
            first = gid % 2
            b = Battle()
            obs = b.start()
            rows = []
            while not b.done:
                if is_first_decision(obs):
                    choice = first_player_answer(obs, first)
                else:
                    seat = b.to_move
                    choice = agents[seat].act(obs)
                    rows.append({"seat": seat, "obs": {"select": obs["select"], "current": obs["current"]},
                                 "choice": choice})
                obs = b.select(choice)
            res = b.result
            b.close()
            for r in rows:
                r["game"] = gid
                r["reward"] = 0 if res == 2 else (1 if res == r["seat"] else -1)
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            n_dec += len(rows)
    return n_dec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    ap.add_argument("--out", default="data/expert")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    chunks = [list(range(w, a.games, a.workers)) for w in range(a.workers)]
    t = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        n = sum(pool.map(_worker, [(w, c, a.out, a.seed * 1000 + 17 * w) for w, c in enumerate(chunks)]))
    print(f"{a.games} games, {n} decisions in {time.time() - t:.1f}s -> {a.out}")


if __name__ == "__main__":
    main()
