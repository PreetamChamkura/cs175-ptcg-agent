"""Final evaluation: every agent vs the random and rule-based baselines, plus
head-to-head matches, each with a 95% Wilson confidence interval.

Each matchup is balanced: half the games the agent goes first, half second,
and it sits in each seat equally often.

    python -m ptcg.evaluate --games 500 --out results
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
import zlib

from .matches import make_pool, run_matches


def discover_agents(runs="runs"):
    agents = {"Random": ("random",), "Rule-based": ("rule",)}
    for p in sorted(glob.glob(os.path.join(runs, "bc", "bc_seed*.pt"))):
        s = p.split("seed")[-1].split(".")[0]
        agents[f"BC (seed {s})"] = ("policy", p, True)
    for kind, label in (("ppo_scratch", "PPO scratch"), ("ppo_bc", "PPO from BC"), ("ppo_bc_shaped", "PPO from BC + shaping"),
                        ("ppo_scratch_shaped", "PPO scratch + shaping")):
        for p in sorted(glob.glob(os.path.join(runs, f"{kind}_s[0-9]*", "final.pt"))):
            s = p.split(f"{kind}_s")[-1].split(os.sep)[0]
            agents[f"{label} (seed {s})"] = ("policy", p, True)
    return agents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=500)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--h2h", nargs="*", default=None, help="pairs 'A|B' for head-to-head (default: auto)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    agents = discover_agents(a.runs)
    print("agents:", list(agents))
    pool = make_pool(a.workers)
    results = []
    t = time.time()
    for name, spec in agents.items():
        for opp in ("Random", "Rule-based"):
            r = run_matches(pool, spec, agents[opp], a.games, seed=zlib.crc32(f'{name}|{opp}'.encode()) % 1000)
            results.append({"agent": name, "opponent": opp, **r})
            print(f"{name:28s} vs {opp:11s}: {r['win_rate']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]  "
                  f"(first {r['win_rate_going_first']:.2f} / second {r['win_rate_going_second']:.2f})", flush=True)
    # head-to-head: same-seed pairs among learned agents
    pairs = []
    if a.h2h:
        pairs = [tuple(x.split("|")) for x in a.h2h]
    else:
        for s in sorted({n.split("seed ")[-1].rstrip(")") for n in agents if "seed" in n}):
            names = [n for n in agents if n.endswith(f"(seed {s})")]
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    pairs.append((names[j], names[i]))
    for x, y in pairs:
        r = run_matches(pool, agents[x], agents[y], a.games, seed=zlib.crc32(f'{x}|{y}'.encode()) % 1000)
        results.append({"agent": x, "opponent": y, **r})
        print(f"{x:28s} vs {y:28s}: {r['win_rate']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]", flush=True)
    pool.close()
    with open(os.path.join(a.out, "eval.json"), "w") as f:
        json.dump(results, f, indent=1)
    print(f"done in {(time.time() - t) / 60:.1f} min -> {a.out}/eval.json")


if __name__ == "__main__":
    main()
