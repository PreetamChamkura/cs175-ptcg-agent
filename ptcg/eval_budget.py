"""Fixed-budget comparison: evaluate the 100k / 250k / 500k checkpoints of the
supplementary runs (experiments_budget.sh) with 500 games each vs Rule-based and
Random, then plot win rate against training budget. The main grid's 1.5M-step
final weights (results/eval.json) are added as the last budget point.

    python -m ptcg.eval_budget --runs runs/budget --results results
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

from .matches import make_pool, run_matches  # noqa: E402
from .plots import COLORS, GRID, INK, INK2, SURFACE, _style  # noqa: E402

KINDS = (("ppo_bc", "PPO from BC"), ("ppo_scratch", "PPO scratch"))
OPPS = {"Rule-based": ("rule",), "Random": ("random",)}


def evaluate(runs, games, workers):
    pool = make_pool(workers)
    rows = []
    for kind, label in KINDS:
        for p in sorted(glob.glob(os.path.join(runs, f"{kind}_s[0-9]*", "ckpt_*k.pt"))):
            seed = int(re.search(r"_s(\d+)", p).group(1))
            budget = int(re.search(r"ckpt_(\d+)k", p).group(1)) * 1000
            for opp, spec in OPPS.items():
                r = run_matches(pool, ("policy", p, True), spec, games,
                                seed=zlib.crc32(f"budget|{p}|{opp}".encode()) % 1000)
                rows.append({"config": label, "seed": seed, "budget": budget, "opponent": opp, **r})
                print(f"{label:12s} s{seed} {budget // 1000:>4d}k vs {opp:10s}: {r['win_rate']:.3f} "
                      f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]", flush=True)
    pool.close()
    return rows


def add_main_grid(rows, eval_json):
    """Append the 1.5M-step finals from the main grid (separate training runs)."""
    for r in json.load(open(eval_json)):
        m = re.match(r"(PPO from BC|PPO scratch) \(seed (\d+)\)$", r["agent"])
        if m and r["opponent"] in OPPS:
            rows.append({"config": m.group(1), "seed": int(m.group(2)), "budget": 1_500_000,
                         "source": "main grid", **{k: r[k] for k in ("opponent", "n", "wins", "win_rate", "ci_low", "ci_high")}})
    return rows


def bc_reference(eval_json):
    rows = json.load(open(eval_json))
    return {o: float(np.mean([r["win_rate"] for r in rows if r["agent"].startswith("BC") and r["opponent"] == o]))
            for o in OPPS}


def plot(rows, bc_ref, out):
    budgets = sorted({r["budget"] for r in rows})
    x_of = {b: i for i, b in enumerate(budgets)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    for ax, opp in zip(axes, ("Rule-based", "Random")):
        _style(ax)
        for k, (_, label) in enumerate(KINDS):
            c = COLORS[label]
            off = (k - 0.5) * 0.12
            sub = [r for r in rows if r["config"] == label and r["opponent"] == opp]
            means = []
            for b in budgets:
                pts = [r for r in sub if r["budget"] == b]
                for r in pts:
                    ax.errorbar(x_of[b] + off, r["win_rate"], yerr=[[r["win_rate"] - r["ci_low"]], [r["ci_high"] - r["win_rate"]]],
                                fmt="o", ms=4, color=c, alpha=0.45, elinewidth=1, capsize=0)
                means.append(np.mean([r["win_rate"] for r in pts]) if pts else np.nan)
            xs = np.arange(len(budgets)) + off
            main = [i for i, b in enumerate(budgets) if b == 1_500_000]
            own = [i for i in range(len(budgets)) if i not in main]
            ax.plot(xs[own], np.array(means)[own], color=c, lw=2, marker="o", ms=8,
                    markeredgecolor=SURFACE, markeredgewidth=2, label=f"{label} (seed mean)")
            if main and own:  # main-grid finals are separate runs: dashed link, no shared line
                i = main[0]
                ax.plot([xs[own[-1]], xs[i]], [means[own[-1]], means[i]], color=c, lw=1.5, ls="--")
                ax.plot(xs[i], means[i], color=c, marker="o", ms=8, markeredgecolor=SURFACE, markeredgewidth=2, ls="none")
        if opp == "Rule-based":
            ax.axhline(0.5, color=INK2, lw=1, ls="--", label="rule-based mirror (0.50)")
        ax.axhline(bc_ref[opp], color=INK, lw=1.2, ls=":", label=f"BC only ({bc_ref[opp]:.2f})")
        ax.set_xticks(range(len(budgets)), [f"{b / 1e6:g}M\n(main grid)" if b >= 1e6 else f"{b // 1000}k" for b in budgets])
        ax.set_xlim(-0.5, len(budgets) - 0.5)
        ax.set_xlabel("training budget (environment steps)", color=INK2, fontsize=9)
        ax.set_title(f"Win rate vs {opp.lower()} agent", color=INK, fontsize=11, loc="left")
    axes[0].set_ylim(0.25, 0.7)
    axes[1].set_ylim(0.6, 1.0)
    axes[0].set_ylabel("win rate, 500 games per point (95% Wilson CI)", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK)
    axes[1].legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/budget")
    ap.add_argument("--results", default="results")
    ap.add_argument("--games", type=int, default=500)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--plot_only", action="store_true")
    a = ap.parse_args()
    path = os.path.join(a.results, "budget_eval.json")
    if a.plot_only:
        rows = json.load(open(path))
    else:
        rows = evaluate(a.runs, a.games, a.workers)
        json.dump(rows, open(path, "w"), indent=1)
    ev = os.path.join(a.results, "eval.json")
    allrows = add_main_grid([r for r in rows if r.get("source") != "main grid"], ev)
    plot(allrows, bc_reference(ev), os.path.join(a.results, "budget_win_rates.png"))
    for opp in OPPS:
        for _, label in KINDS:
            line = []
            for b in sorted({r["budget"] for r in allrows}):
                v = [r["win_rate"] for r in allrows if r["config"] == label and r["opponent"] == opp and r["budget"] == b]
                line.append(f"{b // 1000}k={np.mean(v):.3f}" if v else "")
            print(f"{label:12s} vs {opp:10s}: " + "  ".join(line))


if __name__ == "__main__":
    main()
