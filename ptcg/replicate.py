"""Replication on fresh seeds, following REPLICATION_PROTOCOL.md.

Stage 1 (selection): every candidate (the BC model plus each 50k checkpoint)
plays 200 games vs the rule-based agent; the best per seed is selected (ties go
to the earlier checkpoint). Stage 2 (test): the selected checkpoints play 500
new games vs Rule-based, Random and their own BC model; the 500k checkpoints
play 500 games vs Rule-based (fixed-budget rule).

    python -m ptcg.replicate --runs runs/replication --results results
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import zlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .matches import make_pool, run_matches, wilson  # noqa: E402
from .plots import COLORS, INK, INK2, SURFACE, _style  # noqa: E402

SEEDS = (3, 4, 5)
REFERENCE = 0.607  # pooled 500k result over seeds 0-2 (REPORT.md section 3.4)


def _seed(tag):
    return zlib.crc32(tag.encode()) % 1000


def candidates(runs, s):
    out = [(0, os.path.join(runs, "bc", f"bc_seed{s}.pt"))]
    for p in glob.glob(os.path.join(runs, f"ppo_bc_s{s}", "ckpt_*k.pt")):
        out.append((int(re.search(r"ckpt_(\d+)k", p).group(1)) * 1000, p))
    return sorted(out)


def select(pool, runs, games):
    rows = []
    for s in SEEDS:
        for step, p in candidates(runs, s):
            r = run_matches(pool, ("policy", p, True), ("rule",), games, seed=_seed(f"select|{p}"))
            rows.append({"seed": s, "step": step, "path": p, **r})
            print(f"select s{s} {step // 1000:>4d}k vs rule: {r['win_rate']:.3f}", flush=True)
    chosen = {}
    for s in SEEDS:
        sub = [r for r in rows if r["seed"] == s]
        best = max(r["win_rate"] for r in sub)
        chosen[s] = min((r for r in sub if r["win_rate"] == best), key=lambda r: r["step"])
    return rows, chosen


def test(pool, runs, chosen, games):
    rows = []

    def play(kind, s, step, p, opp_name, opp_spec):
        r = run_matches(pool, ("policy", p, True), opp_spec, games, seed=_seed(f"test|{kind}|{p}|{opp_name}"))
        rows.append({"rule": kind, "seed": s, "step": step, "opponent": opp_name, **r})
        print(f"test {kind:9s} s{s} {step // 1000:>4d}k vs {opp_name:10s}: {r['win_rate']:.3f} "
              f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]", flush=True)

    for s in SEEDS:
        c = chosen[s]
        bc = os.path.join(runs, "bc", f"bc_seed{s}.pt")
        play("selected", s, c["step"], c["path"], "Rule-based", ("rule",))
        play("selected", s, c["step"], c["path"], "Random", ("random",))
        play("selected", s, c["step"], c["path"], "own BC", ("policy", bc, True))
        play("fixed500k", s, 500_000, os.path.join(runs, f"ppo_bc_s{s}", "ckpt_500k.pt"), "Rule-based", ("rule",))
    return rows


def pooled(rows, kind, opp):
    sub = [r for r in rows if r["rule"] == kind and r["opponent"] == opp]
    w, n = sum(r["wins"] for r in sub), sum(r["n"] for r in sub)
    lo, hi = wilson(w, n)
    return {"rule": kind, "opponent": opp, "n": n, "wins": w, "win_rate": w / n, "ci_low": lo, "ci_high": hi}


def plot(sel, chosen, test_rows, out):
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=SURFACE)
    _style(ax)
    shades = (COLORS["PPO from BC"], INK2, INK)
    for (s, c) in zip(SEEDS, shades):
        sub = sorted((r for r in sel if r["seed"] == s), key=lambda r: r["step"])
        xs = [r["step"] / 1000 for r in sub]
        ax.plot(xs, [r["win_rate"] for r in sub], color=c, lw=1.6, marker="o", ms=4, label=f"seed {s}, selection games (200)")
        ch = chosen[s]
        t = next(r for r in test_rows if r["rule"] == "selected" and r["seed"] == s and r["opponent"] == "Rule-based")
        ax.errorbar(ch["step"] / 1000, t["win_rate"], yerr=[[t["win_rate"] - t["ci_low"]], [t["ci_high"] - t["win_rate"]]],
                    fmt="D", ms=8, color=c, markeredgecolor=SURFACE, markeredgewidth=1.5, capsize=3, elinewidth=1.2)
    ax.plot([], [], "D", color=INK2, ms=7, label="selected checkpoint, test games (500, 95% CI)")
    ax.axhline(0.5, color=INK2, lw=1, ls="--", label="rule-based mirror (0.50)")
    ax.axhline(REFERENCE, color=INK, lw=1, ls=":", label=f"seeds 0-2 at 500k ({REFERENCE:.3f})")
    ax.set_xlabel("PPO steps (thousands; 0 = BC model)", color=INK2, fontsize=9)
    ax.set_ylabel("win rate vs rule-based agent", color=INK2, fontsize=9)
    ax.set_title("Fresh-seed replication: checkpoint selection and held-out test", color=INK, fontsize=11, loc="left")
    ax.set_ylim(0.4, 0.78)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/replication")
    ap.add_argument("--results", default="results")
    ap.add_argument("--select_games", type=int, default=200)
    ap.add_argument("--test_games", type=int, default=500)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--plot_only", action="store_true")
    a = ap.parse_args()
    path = os.path.join(a.results, "replication.json")
    if a.plot_only:
        res = json.load(open(path))
        sel, test_rows = res["selection"], res["test"]
        chosen = {int(k): v for k, v in res["chosen"].items()}
    else:
        for s in SEEDS:
            assert len(candidates(a.runs, s)) == 16, f"seed {s}: expected 16 candidates"
        pool = make_pool(a.workers)
        sel, chosen = select(pool, a.runs, a.select_games)
        test_rows = test(pool, a.runs, chosen, a.test_games)
        pool.close()
        summary = [pooled(test_rows, k, o) for k, o in
                   (("selected", "Rule-based"), ("selected", "Random"), ("selected", "own BC"), ("fixed500k", "Rule-based"))]
        res = {"protocol": "REPLICATION_PROTOCOL.md", "selection": sel, "chosen": chosen, "test": test_rows, "pooled": summary}
        json.dump(res, open(path, "w"), indent=1)
    plot(sel, chosen, test_rows, os.path.join(a.results, "replication.png"))
    for s, c in sorted(chosen.items()):
        print(f"seed {s}: selected {c['step'] // 1000}k (selection score {c['win_rate']:.3f})")
    for p in res["pooled"]:
        print(f"POOLED {p['rule']:9s} vs {p['opponent']:10s}: {p['win_rate']:.3f} [{p['ci_low']:.3f}, {p['ci_high']:.3f}] n={p['n']}")


if __name__ == "__main__":
    main()
