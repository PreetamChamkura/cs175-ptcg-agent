"""Figures for the report: learning curves, BC training, final win rates.

    python -m ptcg.plots --runs runs --results results
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {"PPO from BC": "#2a78d6", "PPO scratch": "#eb6834", "PPO from BC + shaping": "#1baf7a",
          "PPO scratch + shaping": "#6250d6", "BC": "#1baf7a"}
RUN_KINDS = (("ppo_bc", "PPO from BC"), ("ppo_scratch", "PPO scratch"), ("ppo_bc_shaped", "PPO from BC + shaping"),
             ("ppo_scratch_shaped", "PPO scratch + shaping"))


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_curves(runs):
    out = {}
    for kind, label in RUN_KINDS:
        seeds = []
        for d in sorted(glob.glob(os.path.join(runs, f"{kind}_s[0-9]*"))):
            p = os.path.join(d, "curve.jsonl")
            if os.path.exists(p) and os.path.getsize(p) > 0:
                seeds.append(read_jsonl(p))
        if seeds:
            out[label] = seeds
    return out


def _mean_curve(seeds, key):
    n = min(len(s) for s in seeds)
    steps = np.array([s[i]["step"] for i in range(n) for s in seeds[:1]])
    vals = np.array([[s[i][key] for i in range(n)] for s in seeds])
    los = np.array([[s[i][key + "_lo"] for i in range(n)] for s in seeds])
    his = np.array([[s[i][key + "_hi"] for i in range(n)] for s in seeds])
    return steps, vals, los, his


XMAX = 1.52e6


def plot_learning_curves(curves, out, bc_ref=None, rule_ref=0.5):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    for ax, key, title in ((axes[0], "vs_rule", "Win rate vs rule-based agent"),
                           (axes[1], "vs_random", "Win rate vs random agent")):
        _style(ax)
        for label, seeds in curves.items():
            steps, vals, los, his = _mean_curve(seeds, key)
            c = COLORS[label]
            for v in vals:  # individual seeds, faint
                ax.plot(steps, v, color=c, lw=1, alpha=0.35)
            ax.plot(steps, vals.mean(0), color=c, lw=2, label=f"{label} (mean of {len(seeds)} seeds)")
            ax.fill_between(steps, los.mean(0), his.mean(0), color=c, alpha=0.12, lw=0)
        if key == "vs_rule":
            ax.axhline(rule_ref, color=INK2, lw=1, ls="--", label=f"rule-based mirror ({rule_ref:.2f})")
        if bc_ref and key in bc_ref:
            ax.axhline(bc_ref[key], color=INK, lw=1.2, ls=":", label=f"BC only, final eval ({bc_ref[key]:.2f})")
        ax.set_xscale("function", functions=(lambda x: np.sqrt(np.maximum(x, 0)), lambda y: y ** 2))
        ax.set_xlim(0, XMAX)
        ax.set_xticks([0, 2.5e4, 1e5, 2.5e5, 5e5, 1e6, 1.5e6])
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("environment steps (learner decisions, square-root scale)", color=INK2, fontsize=9)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1e6:g}M" if x >= 1e6 else f"{x / 1e3:.0f}k"))
    axes[0].set_ylabel("win rate (greedy policy, 95% Wilson band)", color=INK2, fontsize=9)
    for ax in axes:
        ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_bc(runs, out):
    files = sorted(glob.glob(os.path.join(runs, "bc", "bc_seed*_metrics.json")))
    if not files:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), facecolor=SURFACE)
    for ax in axes:
        _style(ax)
    for i, f in enumerate(files):
        m = json.load(open(f))
        h = m["history"]
        ep = [r["epoch"] + 1 for r in h]
        alpha = 1.0 if i == 0 else 0.5
        axes[0].plot(ep, [r["train_loss"] for r in h], color="#2a78d6", lw=2, alpha=alpha, label="train" if i == 0 else None)
        axes[0].plot(ep, [r["val_loss"] for r in h], color="#eb6834", lw=2, alpha=alpha, label="validation" if i == 0 else None)
        axes[1].plot(ep, [r["val_acc"] for r in h], color="#2a78d6", lw=2, alpha=alpha, label="exact match" if i == 0 else None)
        axes[1].plot(ep, [r["val_equiv_acc"] for r in h], color="#1baf7a", lw=2, alpha=alpha,
                     label="equivalent action" if i == 0 else None)
    axes[0].set_title("BC cross-entropy loss", loc="left", color=INK, fontsize=11)
    axes[1].set_title("BC validation accuracy", loc="left", color=INK, fontsize=11)
    for ax in axes:
        ax.set_xlabel("epoch", color=INK2, fontsize=9)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_final(results, out):
    rows = json.load(open(results))
    base = [r for r in rows if r["opponent"] in ("Random", "Rule-based")]
    agents = list(dict.fromkeys(r["agent"] for r in base))
    fig, ax = plt.subplots(figsize=(11, 0.42 * len(agents) + 1.4), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(agents))
    for k, (opp, c) in enumerate((("Random", "#eb6834"), ("Rule-based", "#2a78d6"))):
        vals = {r["agent"]: r for r in base if r["opponent"] == opp}
        w = np.array([vals[a]["win_rate"] for a in agents])
        lo = np.array([vals[a]["ci_low"] for a in agents])
        hi = np.array([vals[a]["ci_high"] for a in agents])
        yy = y + (k - 0.5) * 0.38
        ax.barh(yy, w, height=0.34, color=c, label=f"vs {opp}")
        ax.errorbar(w, yy, xerr=[w - lo, hi - w], fmt="none", ecolor=INK, elinewidth=1, capsize=2)
        for yi, wi, hii in zip(yy, w, hi):
            ax.text(hii + 0.012, yi, f"{wi:.2f}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y, agents, color=INK, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.06)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.axvline(0.5, color=INK2, lw=1, ls="--")
    ax.set_xlabel(f"win rate over {base[0]['n']} games (95% Wilson CI)", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def steps_to_threshold(curves, thr):
    out = {}
    for label, seeds in curves.items():
        per = []
        for s in seeds:
            hit = next((r["step"] for r in s if r["vs_rule"] >= thr), None)
            per.append(hit)
        out[label] = per
    return out


def curve_summary(curves):
    """Per-run mean win rate vs rule in step windows (less noisy than first crossing)."""
    wins = {"<=100k": (0, 1.0e5), "100k-500k": (1.0e5, 5.0e5), "500k-1M": (5.0e5, 1.0e6), ">=1M": (1.0e6, 1e12)}
    out = {}
    for label, seeds in curves.items():
        row = {}
        for name, (lo, hi) in wins.items():
            for key in ("vs_rule", "vs_random"):
                per = [float(np.mean([r[key] for r in s if lo <= r["step"] < hi and r["step"] > 0] or [np.nan])) for s in seeds]
                row[f"{key} {name}"] = {"per_seed": per, "mean": float(np.nanmean(per))}
        row["vs_rule peak"] = {"per_seed": [max(r["vs_rule"] for r in s) for s in seeds]}
        row["vs_rule final"] = {"per_seed": [s[-1]["vs_rule"] for s in seeds]}
        out[label] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    os.makedirs(a.results, exist_ok=True)
    curves = load_curves(a.runs)
    bc_ref = None
    ev = os.path.join(a.results, "eval.json")
    if os.path.exists(ev):
        rows = json.load(open(ev))
        bc = [r for r in rows if r["agent"].startswith("BC")]
        if bc:
            bc_ref = {"vs_rule": np.mean([r["win_rate"] for r in bc if r["opponent"] == "Rule-based"]),
                      "vs_random": np.mean([r["win_rate"] for r in bc if r["opponent"] == "Random"])}
        plot_final(ev, os.path.join(a.results, "final_win_rates.png"))
    if curves:
        plot_learning_curves(curves, os.path.join(a.results, "learning_curves.png"), bc_ref)
        thr = {str(t): steps_to_threshold(curves, t) for t in (0.4, 0.5, 0.6)}
        json.dump(thr, open(os.path.join(a.results, "steps_to_threshold.json"), "w"), indent=1)
        print(json.dumps(thr, indent=1))
        json.dump(curve_summary(curves), open(os.path.join(a.results, "curve_summary.json"), "w"), indent=1)
    plot_bc(a.runs, os.path.join(a.results, "bc_training.png"))
    print("figures ->", a.results)


if __name__ == "__main__":
    main()
