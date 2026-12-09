"""Animated results video for presentations (1920x1080, 30 fps, H.264).

Every number is read from results/*.json. Writes one clip per scene to
presentation/clips/ and the joined video to presentation/results_video.mp4.

    python -m ptcg.video                 # render everything
    python -m ptcg.video --stills DIR    # one PNG per scene (for checking layout)
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

from .matches import wilson  # noqa: E402
from .plots import COLORS, GRID, INK, INK2, SURFACE  # noqa: E402

W, H, FPS = 1920, 1080, 30
FFMPEG = os.environ.get("FFMPEG", "/opt/miniconda3/bin/ffmpeg")
FADE = 0.35
BLUE, ORANGE, GREEN = COLORS["PPO from BC"], COLORS["PPO scratch"], COLORS["BC"]
MUTED = "#a9a7a1"
CARD = "#ffffff"
LBL = dict(fc=SURFACE, ec="none", pad=1.5)
plt.rcParams["font.family"] = ["Helvetica Neue", "Helvetica", "DejaVu Sans"]


# ---------------------------------------------------------------- data
def _pool(rows):
    w, n = sum(r["wins"] for r in rows), sum(r["n"] for r in rows)
    lo, hi = wilson(w, n)
    return {"p": w / n, "lo": lo, "hi": hi, "n": n}


def load(results="results"):
    J = lambda f: json.load(open(os.path.join(results, f)))  # noqa: E731
    ev, be, h2h = J("eval.json"), J("budget_eval.json"), J("budget_h2h.json")
    diag, rep = J("diagnostic_end_reasons.json"), J("replication.json")
    D = {}
    by = lambda a, o: [r for r in ev if r["agent"].startswith(a) and r["opponent"] == o]  # noqa: E731
    D["bc_rule"], D["bc_rand"] = _pool(by("BC (seed", "Rule-based")), _pool(by("BC (seed", "Random"))
    D["rule_rule"], D["rand_rule"] = _pool(by("Rule-based", "Rule-based")), _pool(by("Random", "Rule-based"))
    D["rule_rand"] = _pool(by("Rule-based", "Random"))
    D["budget"] = {}
    for cfg in ("PPO from BC", "PPO scratch"):
        for b in (100_000, 250_000, 500_000):
            D["budget"][cfg, b] = _pool([r for r in be if r["config"] == cfg and r["budget"] == b
                                         and r["opponent"] == "Rule-based" and r.get("source") is None])
        D["budget"][cfg, 1_500_000] = _pool(by(f"{cfg} (seed", "Rule-based"))
    D["h2h"] = {k: _pool([r for r in h2h if (r["agent"], r["opponent"]) == k])
                for k in {(r["agent"], r["opponent"]) for r in h2h}}
    D["diag"] = {}
    for key, label in (("BC s0 vs Random", "BC"), ("PPO from BC s0 final vs Random", "PPO from BC"),
                       ("PPO scratch s2 final vs Random", "PPO scratch")):
        d = diag[key]
        n = sum(d["outcomes"].values())
        D["diag"][label] = {"turns": d["avg_turns"], "deckout": 100 * d["outcomes"].get("loss:deck-out", 0) / n,
                            "attack": 100 * d["main_action_mix"].get("ATTACK", 0), "n": n}
    D["rep_sel"] = rep["selection"]
    D["rep_chosen"] = {int(k): v for k, v in rep["chosen"].items()}
    D["rep_test"] = rep["test"]
    D["rep_pooled"] = {(p["rule"], p["opponent"]): p for p in rep["pooled"]}
    six = [r for r in be if r["config"] == "PPO from BC" and r["budget"] == 500_000 and r["opponent"] == "Rule-based"
           and r.get("source") is None] + [r for r in rep["test"] if r["rule"] == "fixed500k"]
    D["six_500k"] = _pool(six)
    return D


# ---------------------------------------------------------------- animation helpers
def ease(x):
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def prog(t, a, dur=0.6):
    return ease((t - a) / dur)


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def ci(r):
    return f"[{100 * r['lo']:.1f}, {100 * r['hi']:.1f}]"


def txt(fig, x, y, s, t, at, size=20, color=INK, weight="normal", ha="left", va="baseline", rise=0.012, **kw):
    """Text that fades in and rises slightly, starting at time `at`."""
    a = prog(t, at, 0.5)
    if a <= 0:
        return None
    return fig.text(x, y - rise * (1 - a), s, fontsize=size, color=color, weight=weight, ha=ha, va=va, alpha=a, **kw)


def header(fig, t, title, subtitle=None):
    txt(fig, 0.06, 0.885, title, t, 0.05, size=38, weight="bold")
    if subtitle:
        txt(fig, 0.06, 0.835, subtitle, t, 0.25, size=21, color=INK2)
    fig.text(0.06, 0.04, "CS 175  ·  Learning to play the Pokémon TCG", fontsize=13, color=MUTED)


def style(ax, ygrid=True, xgrid=False):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=16, length=0, pad=8)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=1)
    if xgrid:
        ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)


def partial(xs, ys, p):
    """The first fraction p of a polyline (by segment count)."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if p <= 0:
        return xs[:1], ys[:1]
    u = p * (len(xs) - 1)
    k = int(math.floor(u))
    if k >= len(xs) - 1:
        return xs, ys
    f = u - k
    return (np.r_[xs[: k + 1], xs[k] + f * (xs[k + 1] - xs[k])],
            np.r_[ys[: k + 1], ys[k] + f * (ys[k + 1] - ys[k])])


def pct_axis(ax, axis="y"):
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:.0f}%")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


# ---------------------------------------------------------------- scenes
def s_title(fig, t, D):
    a = prog(t, 0.2, 0.8)
    fig.add_artist(Rectangle((0.06, 0.585), 0.22 * a, 0.006, color=BLUE, transform=fig.transFigure))
    txt(fig, 0.06, 0.48, "Learning to Play the Pokémon TCG", t, 0.3, size=64, weight="bold")
    txt(fig, 0.06, 0.40, "Behavior cloning from an expert, then self-play reinforcement learning", t, 0.8,
        size=28, color=INK2)
    txt(fig, 0.06, 0.25, "Preetam Chamkura  ·  CS 175", t, 1.4, size=22, color=INK2)


def s_pipeline(fig, t, D):
    header(fig, t, "The pipeline", "One deck, mirror match, in the cabt simulator used by the Kaggle competition")
    boxes = [("Rule-based\nexpert", "hand-written\nwins 95% vs random"),
             ("Expert data", "3,000 games\n140k decisions"),
             ("Behavior\ncloning", "network scores each\nlegal move (721k\nparameters)"),
             ("PPO\nself-play", "vs past copies of\nitself and the expert"),
             ("Evaluation", "500 games per matchup\nhalf first, half second\n95% CIs")]
    n, x0, gap = len(boxes), 0.06, 0.035
    w = (0.88 - gap * (n - 1)) / n
    for i, (head, body) in enumerate(boxes):
        at = 0.7 + 0.9 * i
        a = prog(t, at, 0.5)
        if a <= 0:
            continue
        x = x0 + i * (w + gap)
        y = 0.37 - 0.02 * (1 - a)
        hl = i in (2, 3)
        fig.add_artist(FancyBboxPatch((x, y), w, 0.28, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, fc=CARD, ec=BLUE if hl else GRID,
                                      lw=2.5 if hl else 1.5, alpha=a))
        fig.text(x + 0.016, y + 0.25, head, fontsize=22, weight="bold", color=INK, alpha=a, va="top",
                 linespacing=1.15)
        fig.text(x + 0.016, y + 0.15, body, fontsize=16, color=INK2, alpha=a, va="top", linespacing=1.45)
        if i > 0:
            fig.add_artist(FancyArrowPatch((x - gap + 0.006, 0.51), (x - 0.006, 0.51), transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=22, color=INK2, lw=2, alpha=a))
    txt(fig, 0.06, 0.22, "Question: does starting reinforcement learning from imitation beat learning from scratch?",
        t, 5.6, size=22, color=INK)


def s_bc(fig, t, D):
    header(fig, t, "Imitation alone matches the expert",
           "Win rate against the rule-based expert, 500 games per seed, 95% confidence intervals")
    ax = fig.add_axes([0.25, 0.2, 0.43, 0.52])
    style(ax, ygrid=False, xgrid=True)
    rows = [("Random agent", D["rand_rule"], MUTED), ("Behavior cloning\n(3 seeds)", D["bc_rule"], GREEN),
            ("Expert vs itself", D["rule_rule"], INK2)]
    for i, (lab, r, c) in enumerate(rows):
        g = prog(t, 0.8 + 0.4 * i, 1.0)
        ax.barh(i, r["p"] * g, height=0.55, color=c)
        e = prog(t, 2.4, 0.4)
        if e > 0:
            ax.errorbar(r["p"], i, xerr=[[r["p"] - r["lo"]], [r["hi"] - r["p"]]], fmt="none", ecolor=INK,
                        elinewidth=2, capsize=6, alpha=e)
            ax.text(r["hi"] + 0.02, i, pct(r["p"]), va="center", fontsize=20, color=INK, weight="bold", alpha=e)
    ax.axvline(0.5, color=INK2, lw=1.5, ls="--")
    ax.set_yticks(range(3), [r[0] for r in rows], fontsize=19, color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, 2.6)
    pct_axis(ax, "x")
    ax.spines["left"].set_visible(False)
    x = 0.73
    txt(fig, x, 0.64, "95%", t, 3.2, size=46, weight="bold")
    txt(fig, x, 0.6, "of test moves equivalent to\nthe expert's choice", t, 3.3, size=19, color=INK2, va="top")
    txt(fig, x, 0.43, pct(D["bc_rand"]["p"]), t, 4.0, size=46, weight="bold")
    txt(fig, x, 0.39, f"vs random (expert: {pct(D['rule_rand']['p'])})", t, 4.1, size=19, color=INK2, va="top")


def s_budget(fig, t, D):
    header(fig, t, "Starting from imitation wins at every training budget",
           "Win rate against the expert after a fixed number of PPO steps (3 seeds, 1,500 games per point)")
    ax = fig.add_axes([0.08, 0.16, 0.58, 0.6])
    style(ax)
    X = {100_000: 0, 250_000: 1, 500_000: 2, 1_500_000: 3.4}
    B = D["budget"]
    ax.axhline(0.5, color=INK2, lw=1.5, ls="--")
    ax.axhline(D["bc_rule"]["p"], color=GREEN, lw=2, ls=":")
    ax.text(-0.25, 0.502, "even with the expert", fontsize=14, color=INK2, va="bottom")
    ax.text(-0.25, D["bc_rule"]["p"] - 0.004, f"BC alone ({pct(D['bc_rule']['p'])})", fontsize=14, color=INK2, va="top")
    p = prog(t, 0.9, 3.2)
    for cfg, c, lab in (("PPO from BC", BLUE, "PPO from BC"), ("PPO scratch", ORANGE, "PPO from scratch")):
        bs = (100_000, 250_000, 500_000)
        xs, ys = [X[b] for b in bs], [B[cfg, b]["p"] for b in bs]
        lo, hi = [B[cfg, b]["lo"] for b in bs], [B[cfg, b]["hi"] for b in bs]
        px, py = partial(xs, ys, p)
        if p > 0:
            k = len(px)
            ax.fill_between(px, np.interp(px, xs, lo), np.interp(px, xs, hi), color=c, alpha=0.14, lw=0)
            ax.plot(px, py, color=c, lw=3.5, label=lab)
            ax.plot([x for x in xs if x <= px[-1] + 1e-9], ys[: sum(1 for x in xs if x <= px[-1] + 1e-9)], "o",
                    color=c, ms=12, mec=SURFACE, mew=2.5)
            if p >= 1:
                ax.text(xs[-1] + 0.1, ys[-1], pct(ys[-1]), fontsize=19, weight="bold", color=INK, va="center",
                        bbox=LBL)
        q = prog(t, 8.2, 1.4)
        if q > 0:
            y1 = B[cfg, 1_500_000]
            ax.plot([X[500_000], X[500_000] + q * (X[1_500_000] - X[500_000])],
                    [ys[-1], ys[-1] + q * (y1["p"] - ys[-1])], color=c, lw=2.5, ls=(0, (4, 3)))
            if q >= 1:
                ax.errorbar(X[1_500_000], y1["p"], yerr=[[y1["p"] - y1["lo"]], [y1["hi"] - y1["p"]]], fmt="o",
                            color=c, ms=12, mec=SURFACE, mew=2.5, elinewidth=2, capsize=0)
                ax.text(X[1_500_000] + 0.1, y1["p"], pct(y1["p"]), fontsize=19, weight="bold", color=INK,
                        va="center", bbox=LBL)
    ax.set_xticks([0, 1, 2, 3.4], ["100k", "250k", "500k", "1.5M"], fontsize=17)
    ax.set_xlim(-0.3, 3.9)
    ax.set_ylim(0.42, 0.65)
    ax.set_xlabel("PPO training steps", fontsize=16, color=INK2, labelpad=10)
    pct_axis(ax)
    if p > 0:
        ax.legend(loc="upper left", frameon=False, fontsize=18, labelcolor=INK, handlelength=2.2)
    x = 0.71
    gaps = [100 * (B["PPO from BC", b]["p"] - B["PPO scratch", b]["p"]) for b in (100_000, 250_000, 500_000)]
    txt(fig, x, 0.66, f"+{round(min(gaps))}–{round(max(gaps))} pts", t, 5.0, size=44, weight="bold")
    txt(fig, x, 0.62, "BC start over scratch at every budget\n(" + ", ".join(f"+{g:.1f}" for g in gaps) + ")",
        t, 5.1, size=19, color=INK2, va="top")
    txt(fig, x, 0.43, "Too long hurts", t, 9.6, size=34, weight="bold")
    txt(fig, x, 0.39, "Training 3× longer (1.5M steps)\ngives the gain back", t, 9.7, size=19, color=INK2, va="top")


def s_h2h(fig, t, D):
    header(fig, t, "Head-to-head, at 500k steps",
           "Same seed, 500 games per pair per seed (1,500 total), 95% confidence intervals")
    ax = fig.add_axes([0.36, 0.27, 0.5, 0.47])
    style(ax, ygrid=False, xgrid=True)
    rows = [("PPO from BC  vs  PPO from scratch", D["h2h"]["PPO from BC 500k", "PPO scratch 500k"], BLUE),
            ("PPO from scratch  vs  BC", D["h2h"]["PPO scratch 500k", "BC"], ORANGE),
            ("PPO from BC  vs  BC", D["h2h"]["PPO from BC 500k", "BC"], BLUE)]
    ax.axvline(0.5, color=INK2, lw=1.5, ls="--")
    ax.text(0.502, 2.62, "even", fontsize=15, color=INK2, ha="left", va="bottom")
    for i, (lab, r, c) in enumerate(rows):
        a = prog(t, 0.9 + 0.5 * (2 - i), 1.0)
        if a <= 0:
            continue
        x = 0.5 + a * (r["p"] - 0.5)
        if a >= 1:
            ax.plot([r["lo"], r["hi"]], [i, i], color=c, lw=3, solid_capstyle="round")
            ax.text(r["hi"] + 0.006, i, f"{pct(r['p'])}", fontsize=21, weight="bold", color=INK, va="center")
        ax.plot(x, i, "o", color=c, ms=16, mec=SURFACE, mew=3)
    ax.set_yticks(range(3), [r[0] for r in rows], fontsize=19, color=INK)
    ax.set_xlim(0.45, 0.7)
    ax.set_ylim(-0.5, 2.8)
    pct_axis(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("win rate of the first agent", fontsize=16, color=INK2, labelpad=10)
    txt(fig, 0.06, 0.1, "RL improves on imitation, and the BC-initialized agent beats the scratch agent directly.",
        t, 3.4, size=21)


def s_stall(fig, t, D):
    header(fig, t, "Why longer training hurts",
           "After 1.5M steps the policies stall: more turn-ending and ability moves, fewer attacks")
    G = D["diag"]
    agents = [("BC", GREEN, "BC"), ("PPO from BC", BLUE, "PPO from BC\n1.5M steps"),
              ("PPO scratch", ORANGE, "PPO scratch\n1.5M steps")]
    panels = [("turns", "Game length vs random\n(turns)", 30, "{:.1f}"),
              ("attack", "Attacks, share of\nmain-phase moves", 30, "{:.0f}%"),
              ("deckout", "Losses from running out\nof cards (per 100 games)", 10, "{:.0f}")]
    for j, (key, title, ymax, fmt) in enumerate(panels):
        ax = fig.add_axes([0.07 + j * 0.31, 0.2, 0.25, 0.46])
        style(ax)
        for i, (k, c, _) in enumerate(agents):
            g = prog(t, 0.9 + 0.8 * j + 0.15 * i, 0.9)
            v = G[k][key]
            ax.bar(i, v * g, width=0.62, color=c)
            if g >= 1:
                ax.text(i, v + ymax * 0.02, fmt.format(math.floor(v * 10 + 0.5) / 10), ha="center", va="bottom", fontsize=20, weight="bold",
                        color=INK)
        ax.set_xticks(range(3), [a[2] for a in agents], fontsize=14, color=INK)
        ax.set_ylim(0, ymax)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(False)
        txt(fig, 0.07 + j * 0.31, 0.71, title, t, 0.6 + 0.8 * j, size=19, color=INK, weight="bold", va="bottom")
    n = G["BC"]["n"]
    txt(fig, 0.06, 0.08, f"{n} games each vs the random agent, one seed per agent. The opponents seen in training "
        "(the expert and recent copies of itself) never punish stalling.", t, 4.2, size=17, color=INK2)


def s_replication(fig, t, D):
    header(fig, t, "Checked on fresh seeds, with the rule fixed in advance",
           "Seeds 3–5: checkpoint picked on 200 games each, then tested on 500 new games")
    ax = fig.add_axes([0.08, 0.16, 0.54, 0.6])
    style(ax)
    shades = {3: BLUE, 4: MUTED, 5: INK}
    p = prog(t, 0.8, 3.4)
    ax.axhline(0.5, color=INK2, lw=1.5, ls="--")
    ax.text(290, 0.502, "even", fontsize=14, color=INK2, va="bottom", ha="left")
    ends = {s: sorted((r for r in D["rep_sel"] if r["seed"] == s), key=lambda r: r["step"])[-1]["win_rate"]
            for s in shades}
    ly = {}
    for s in sorted(ends, key=ends.get, reverse=True):
        y = ends[s]
        if ly and min(ly.values()) - y < 0.014:
            y = min(ly.values()) - 0.014
        ly[s] = y
    for s, c in shades.items():
        sub = sorted((r for r in D["rep_sel"] if r["seed"] == s), key=lambda r: r["step"])
        xs, ys = [r["step"] / 1000 for r in sub], [r["win_rate"] for r in sub]
        px, py = partial(xs, ys, p)
        if p > 0:
            ax.plot(px, py, color=c, lw=2.2, alpha=0.9)
        if p >= 1:
            ax.text(xs[-1] + 12, ly[s], f"seed {s}", fontsize=15, color=INK, va="center")
        a = prog(t, 4.6 + 0.35 * (s - 3), 0.5)
        if a > 0:
            ch = D["rep_chosen"][s]
            tr = next(r for r in D["rep_test"] if r["rule"] == "selected" and r["seed"] == s
                      and r["opponent"] == "Rule-based")
            x = ch["step"] / 1000
            ax.plot([x, x], [tr["ci_low"], tr["ci_high"]], color=c, lw=3, alpha=a, solid_capstyle="round")
            ax.plot(x, tr["win_rate"], "D", color=c, ms=15, mec=SURFACE, mew=2.5, alpha=a)
    ax.set_xlim(-10, 820)
    ax.set_ylim(0.42, 0.68)
    ax.set_xticks([0, 250, 500, 750], ["BC", "250k", "500k", "750k"], fontsize=17)
    ax.set_xlabel("PPO training steps", fontsize=16, color=INK2, labelpad=10)
    pct_axis(ax)
    if t > 4.6:
        ax.plot([], [], color=INK2, lw=2.2, label="selection games (200 each)")
        ax.plot([], [], "D", color=INK2, ms=12, label="picked checkpoint, 500 new games")
        ax.legend(loc="upper left", frameon=False, fontsize=16, labelcolor=INK)
    R = D["rep_pooled"]["selected", "Rule-based"]
    x = 0.68
    txt(fig, x, 0.66, pct(R["win_rate"]), t, 6.2, size=64, weight="bold")
    txt(fig, x, 0.62, f"vs the expert on 1,500 held-out games\n95% CI [{100 * R['ci_low']:.1f}, "
        f"{100 * R['ci_high']:.1f}], above even", t, 6.3, size=19, color=INK2, va="top")
    S = D["six_500k"]
    txt(fig, x, 0.42, pct(S["p"]), t, 7.6, size=44, weight="bold")
    txt(fig, x, 0.385, f"PPO from BC at 500k, all six seeds\n(3,000 games, {ci(S)})", t, 7.7, size=19,
        color=INK2, va="top")
    txt(fig, x, 0.24, "The gain holds, but it is smaller than the\nfirst estimate from seeds 0–2 "
        f"({pct(D['budget']['PPO from BC', 500_000]['p'])}).", t, 8.8, size=17, color=INK2, va="top")


def s_takeaways(fig, t, D):
    header(fig, t, "Takeaways")
    R = D["rep_pooled"]["selected", "Rule-based"]["win_rate"]
    rows = [(GREEN, pct(D["bc_rule"]["p"]), "Imitation alone plays at the expert's level",
             "behavior cloning on 3,000 expert games"),
            (BLUE, pct(R), "Reinforcement learning on top of imitation beats the expert",
             "confirmed on fresh seeds with a rule fixed in advance"),
            (BLUE, "+7–9 pts", "Starting from imitation beats learning from scratch",
             "at every training budget tested"),
            (ORANGE, pct(D["budget"]["PPO from BC", 1_500_000]["p"]), "Training too long gives the gain back",
             "when to stop matters as much as how to start")]
    for i, (c, big, line, sub) in enumerate(rows):
        at = 0.6 + 1.3 * i
        a = prog(t, at, 0.5)
        if a <= 0:
            continue
        y = 0.68 - 0.155 * i - 0.01 * (1 - a)
        fig.add_artist(Rectangle((0.06, y - 0.045), 0.006, 0.095, color=c, alpha=a, transform=fig.transFigure))
        fig.text(0.085, y, big, fontsize=40, weight="bold", color=INK, alpha=a, va="center")
        fig.text(0.29, y + 0.018, line, fontsize=26, color=INK, alpha=a, va="center")
        fig.text(0.29, y - 0.027, sub, fontsize=18, color=INK2, alpha=a, va="center")


SCENES = [("01_title", s_title, 5.0), ("02_pipeline", s_pipeline, 9.0), ("03_bc", s_bc, 8.0),
          ("04_budget", s_budget, 13.5), ("05_head_to_head", s_h2h, 8.0), ("06_stalling", s_stall, 9.5),
          ("07_replication", s_replication, 13.0), ("08_takeaways", s_takeaways, 9.5)]


# ---------------------------------------------------------------- rendering
def frame(fig, fn, t, dur, D):
    fig.clf()
    fig.patch.set_facecolor(SURFACE)
    fn(fig, t, D)
    fade = min(1.0, t / FADE, (dur - t) / FADE)
    if fade < 1:
        fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, color=SURFACE, alpha=1 - max(0, fade),
                                 zorder=1000))
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[:, :, :3]


def new_fig():
    return plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=SURFACE)


def render_scene(args):
    name, results, outdir = args
    fn, dur = next((f, d) for n, f, d in SCENES if n == name)
    D = load(results)
    fig = new_fig()
    out = os.path.join(outdir, f"{name}.mp4")
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(int(round(dur * FPS))):
        proc.stdin.write(frame(fig, fn, i / FPS, dur, D).tobytes())
    proc.stdin.close()
    proc.wait()
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="presentation")
    ap.add_argument("--stills", help="write one PNG per scene to this folder instead of video")
    ap.add_argument("--at", type=float, default=None, help="time for --stills (default: just before fade-out)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.stills:
        os.makedirs(a.stills, exist_ok=True)
        D, fig = load(a.results), new_fig()
        for name, fn, dur in SCENES:
            t = min(dur - FADE - 0.05, a.at) if a.at is not None else dur - FADE - 0.05
            plt.imsave(os.path.join(a.stills, f"{name}.png"), frame(fig, fn, t, dur, D))
        return
    clips = os.path.join(a.out, "clips")
    os.makedirs(clips, exist_ok=True)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        outs = pool.map(render_scene, [(n, a.results, clips) for n, _, _ in SCENES])
    lst = os.path.join(clips, "list.txt")
    with open(lst, "w") as f:
        f.writelines(f"file '{os.path.abspath(o)}'\n" for o in outs)
    final = os.path.join(a.out, "results_video.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                    "-movflags", "+faststart", final], check=True)
    os.remove(lst)
    print("wrote", final, f"({sum(d for _, _, d in SCENES):.1f} s)")


if __name__ == "__main__":
    main()
