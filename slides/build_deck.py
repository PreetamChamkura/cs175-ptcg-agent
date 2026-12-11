"""Final-presentation deck (.pptx, converted to Google Slides on upload).

Follows the course's presentation guideline: introduction, overview, process,
results, innovation and impact, reflection, conclusion and Q&A. Charts are drawn
from results/*.json. Output goes to presentation/deck/ (git-ignored).

    PYTHONPATH=. .venv/bin/python slides/build_deck.py
"""
from __future__ import annotations

import copy
import json
import os
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from lxml import etree  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.oxml.ns import qn  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

from ptcg.video import load  # noqa: E402

OUT = "presentation/deck"
VIDEO_URL = "https://drive.google.com/file/d/1iM4JdVqlEmqfvb7LBJ9EEPstU_cT3fYE/view"  # gameplay video
# Kaggle validation episode (replay and agent logs downloaded from the submission page).
KAGGLE = {"episode": 130176956, "steps": 107, "avg_ms": 3.6, "max_s": 0.08, "rating": 600}
FONT = "Arial"
BG, INK, INK2, MUTED = "#FAFAFA", "#1A1A1A", "#595959", "#8C8C8C"
ACCENT, GREEN, ORANGE = "#2A78D6", "#1BAF7A", "#EB6834"
BAR, LINE, GRIDC, AXIS = "#BFBFBF", "#A6A6A6", "#E6E6E6", "#BFBFBF"
TINT, CARD = "#E8F0FA", "#F0F0F0"
DARK = "#16191D"
W, H, L = 13.333, 7.5, 0.6
CW = W - 2 * L

plt.rcParams.update({"font.family": FONT, "font.size": 14, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})


# ------------------------------------------------------------------ charts
def _clean(ax, grid=False):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, labelsize=14)
    ax.set_facecolor("none")
    if grid:
        ax.grid(axis="y", color=GRIDC, lw=1)
        ax.set_axisbelow(True)


def _pctfmt(ax, axis="y"):
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:.0f}%")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def _save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=250, transparent=True)
    plt.close(fig)
    return p


def fig_bc(D):
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    fig.subplots_adjust(left=0.27, right=0.97, top=0.92, bottom=0.04)
    rows = [("Random agent", D["rand_rule"], BAR), ("Behavior cloning\n(3 seeds)", D["bc_rule"], GREEN),
            ("Expert vs itself", D["rule_rule"], LINE)]
    for i, (lab, r, c) in enumerate(rows):
        ax.barh(i, r["p"], height=0.62, color=c)
        ax.plot([r["lo"], r["hi"]], [i, i], color=INK, lw=1.6)
        ax.text(r["hi"] + 0.015, i, f"{100 * r['p']:.1f}%", va="center", fontsize=16, weight="bold")
    ax.axvline(0.5, color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax.text(0.505, 2.45, "50%: even with the expert", fontsize=12, color=INK2, va="bottom")
    ax.set_yticks(range(3), [r[0] for r in rows], fontsize=14, color=INK)
    ax.set_xticks([])
    ax.set_xlim(0, 0.75)
    ax.set_ylim(-0.5, 2.75)
    _clean(ax)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(AXIS)
    return _save(fig, "chart_bc.png")


def fig_budget(D):
    B = D["budget"]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    fig.subplots_adjust(left=0.09, right=0.69, top=0.95, bottom=0.14)
    X = {100_000: 0, 250_000: 1, 500_000: 2, 1_500_000: 3.3}
    ax.axhline(0.5, color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax.axhline(D["bc_rule"]["p"], color=GREEN, lw=1.6, ls=":")
    ax.text(-0.2, 0.503, "50%: even with the expert", fontsize=12, color=INK2, va="bottom",
            bbox=dict(fc=BG, ec="none", pad=0.5), zorder=5)
    ax.text(1.2, D["bc_rule"]["p"] - 0.004, f"BC alone {100 * D['bc_rule']['p']:.1f}%", fontsize=12,
            color=INK2, va="top", bbox=dict(fc=BG, ec="none", pad=0.5))
    for cfg, c, name in (("PPO from BC", ACCENT, "PPO from BC"), ("PPO scratch", ORANGE, "PPO scratch")):
        bs = (100_000, 250_000, 500_000)
        xs, ys = [X[b] for b in bs], [B[cfg, b]["p"] for b in bs]
        ax.fill_between(xs, [B[cfg, b]["lo"] for b in bs], [B[cfg, b]["hi"] for b in bs], color=c, alpha=0.13, lw=0)
        ax.plot(xs, ys, color=c, lw=2.5)
        e = B[cfg, 1_500_000]
        ax.plot([xs[-1], X[1_500_000]], [ys[-1], e["p"]], color=c, lw=2, ls=(0, (4, 3)))
        for x, y in ((xs[0], ys[0]), (xs[-1], ys[-1]), (X[1_500_000], e["p"])):
            ax.plot(x, y, "o", color=c, ms=7, mec=BG, mew=1.5)
        off = 0.012
        below = cfg == "PPO scratch"
        ax.text(xs[0], ys[0] + (-off if below else off), f"{100 * ys[0]:.1f}%", ha="center",
                va="top" if below else "bottom", fontsize=13, color=INK)
        ax.text(xs[-1], ys[-1] + off, f"{100 * ys[-1]:.1f}%", ha="center", va="bottom", fontsize=13, color=INK)
        ax.text(X[1_500_000] + 0.12, e["p"], f"{100 * e['p']:.1f}%  {name}", va="center", fontsize=13,
                color=INK, clip_on=False, bbox=dict(fc=BG, ec="none", pad=1))
    ax.set_xticks([0, 1, 2, 3.3], ["100k", "250k", "500k", "1.5M"])
    ax.set_xlim(-0.25, 3.45)
    ax.set_ylim(0.44, 0.65)
    ax.set_yticks([0.45, 0.5, 0.55, 0.6, 0.65])
    _pctfmt(ax)
    _clean(ax, grid=True)
    ax.set_xlabel("PPO training steps", fontsize=13, labelpad=6)
    return _save(fig, "chart_budget.png")


def fig_stall(D):
    G = D["diag"]
    agents = [("BC", GREEN, "BC"), ("PPO from BC", ACCENT, "PPO from BC\n1.5M steps"),
              ("PPO scratch", ORANGE, "PPO scratch\n1.5M steps")]
    panels = [("turns", "Game length (turns)", 29, "{:.1f}"), ("attack", "Attacks, % of main-phase moves", 29, "{:.0f}%"),
              ("deckout", "Deck-out losses per 100 games", 9.5, "{:.0f}")]
    fig, axes = plt.subplots(1, 3, figsize=(12.1, 3.7))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.17, wspace=0.18)
    for ax, (key, title, ymax, fmt) in zip(axes, panels):
        for i, (k, c, _) in enumerate(agents):
            v = G[k][key]
            ax.bar(i, v, width=0.62, color=c)
            ax.text(i, v + ymax * 0.025, fmt.format(np.floor(v * 10 + 0.5) / 10), ha="center", va="bottom",
                    fontsize=15, weight="bold")
        ax.set_xticks(range(3), [a[2] for a in agents], fontsize=13, color=INK)
        ax.set_yticks([])
        ax.set_ylim(0, ymax)
        _clean(ax)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color(AXIS)
        ax.set_title(title, fontsize=14, color=INK, loc="left", pad=10)
    return _save(fig, "chart_stall.png")


def fig_replication(D):
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    fig.subplots_adjust(left=0.09, right=0.87, top=0.95, bottom=0.14)
    ax.axhline(0.5, color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax.text(170, 0.496, "50%: even with the expert", fontsize=12, color=INK2, va="top")
    ends = {}
    for s in (3, 4, 5):
        sub = sorted((r for r in D["rep_sel"] if r["seed"] == s), key=lambda r: r["step"])
        xs, ys = [r["step"] / 1000 for r in sub], [r["win_rate"] for r in sub]
        ax.plot(xs, ys, color=LINE, lw=1.6)
        ends[s] = ys[-1]
    ly = {}
    for s in sorted(ends, key=ends.get, reverse=True):
        y = ends[s] if not ly else min(ends[s], min(ly.values()) - 0.016)
        ly[s] = y
        ax.text(760, y, f"seed {s}", va="center", fontsize=13, color=INK2, clip_on=False)
    for s in (3, 4, 5):
        ch = D["rep_chosen"][s]
        t = next(r for r in D["rep_test"] if r["rule"] == "selected" and r["seed"] == s and r["opponent"] == "Rule-based")
        x = ch["step"] / 1000
        ax.plot([x, x], [t["ci_low"], t["ci_high"]], color=ACCENT, lw=2.2)
        ax.plot(x, t["win_rate"], "D", color=ACCENT, ms=10, mec=BG, mew=1.5)
        ax.text(x - 14, t["win_rate"], f"{100 * t['win_rate']:.1f}%", ha="right", va="center", fontsize=13,
                weight="bold", bbox=dict(fc=BG, ec="none", pad=1))
    ax.set_xlim(-10, 755)
    ax.set_ylim(0.42, 0.66)
    ax.set_yticks([0.45, 0.5, 0.55, 0.6, 0.65])
    ax.set_xticks([0, 250, 500, 750], ["BC", "250k", "500k", "750k"])
    _pctfmt(ax)
    _clean(ax, grid=True)
    ax.set_xlabel("PPO training steps", fontsize=13, labelpad=6)
    return _save(fig, "chart_replication.png")


def poster():
    p = os.path.join(OUT, "video_poster.png")
    subprocess.run(["/opt/miniconda3/bin/ffmpeg", "-v", "error", "-y", "-ss", "37", "-i",
                    "presentation/gameplay_video.mp4", "-frames:v", "1", p], check=True)
    from PIL import Image, ImageDraw  # play button, so the still reads as a video
    im = Image.open(p).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    g = ImageDraw.Draw(ov)
    cx, cy, r = im.width // 2, im.height // 2, 110
    g.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(0, 0, 0, 150), outline=(255, 255, 255, 230), width=8)
    g.polygon([(cx - 36, cy - 56), (cx - 36, cy + 56), (cx + 62, cy)], fill=(255, 255, 255, 240))
    Image.alpha_composite(im, ov).convert("RGB").save(p)
    return p


# ------------------------------------------------------------------ pptx helpers
def rgb(h):
    return RGBColor.from_string(h.lstrip("#"))


def _runs(p, text, size, color, bold=False):
    """Add runs to paragraph p; **double asterisks** mark bold spans."""
    parts = text.split("**")
    for i, part in enumerate(parts):
        if not part:
            continue
        r = p.add_run()
        r.text = part
        f = r.font
        f.name, f.size, f.color.rgb = FONT, Pt(size), rgb(color)
        f.bold = bold or (i % 2 == 1)


def _para_props(p, space_after=0, bullet=False, indent=0.28):
    pPr = p._p.get_or_add_pPr()
    for tag in ("a:spcAft", "a:buNone", "a:buChar", "a:buFont"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    if space_after:
        sa = etree.SubElement(pPr, qn("a:spcAft"))
        etree.SubElement(sa, qn("a:spcPts")).set("val", str(int(space_after * 100)))
    if bullet:
        pPr.set("marL", str(Inches(indent)))
        pPr.set("indent", str(-Inches(indent)))
        etree.SubElement(pPr, qn("a:buFont")).set("typeface", FONT)
        etree.SubElement(pPr, qn("a:buChar")).set("char", "•")
    else:
        etree.SubElement(pPr, qn("a:buNone"))


def text(slide, x, y, w, h, lines, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT, bullets=False,
         space_after=6, anchor=MSO_ANCHOR.TOP, inset=0.1, name=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(inset)
    tf.margin_top = tf.margin_bottom = Inches(0.05)
    if isinstance(lines, str):
        lines = [lines]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _para_props(p, space_after=space_after if i < len(lines) - 1 else 0, bullet=bullets)
        _runs(p, line, size, color, bold)
    return tb


def box(slide, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, line=None, radius=0.06):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(1.5)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.text_frame.text = ""
    return s


def boxed_text(slide, x, y, w, h, fill, head, body, head_size=17, body_size=14, line=None, head_color=INK):
    box(slide, x, y, w, h, fill, line=line)
    lines = [f"**{head}**"] + ([body] if body else [])
    t = text(slide, x + 0.08, y + 0.1, w - 0.16, h - 0.2, lines, size=body_size, color=INK2, space_after=6, inset=0.1)
    r = t.text_frame.paragraphs[0].runs[0]
    r.font.size, r.font.color.rgb = Pt(head_size), rgb(head_color)
    return t


def arrow(slide, x1, y1, x2, y2, kind=MSO_CONNECTOR.STRAIGHT, color=INK2):
    c = slide.shapes.add_connector(kind, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(1.75)
    ln = c.line._get_or_add_ln()
    etree.SubElement(ln, qn("a:tailEnd")).attrib.update({"type": "triangle", "w": "med", "len": "med"})
    return c


def circle_num(slide, x, y, d, label, fill=ACCENT):
    s = box(slide, x, y, d, d, fill, shape=MSO_SHAPE.OVAL)
    tf = s.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _runs(p, label, 16, "#FFFFFF", bold=True)
    return s


def table(slide, x, y, w, rows, col_w, size=14, row_h=0.5):
    nr, nc = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tbl = gt.table
    tblPr = tbl._tbl.tblPr
    tblPr.set("firstRow", "1")
    tblPr.set("bandRow", "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.1)
            cell.margin_top = cell.margin_bottom = Inches(0.06)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            _para_props(p)
            _runs(p, val, size, INK if (i == 0 or j == 0) else INK2, bold=(i == 0 or j == 0))
            tcPr = cell._tc.get_or_add_tcPr()
            for el in list(tcPr):
                tcPr.remove(el)
            for side in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
                ln = etree.SubElement(tcPr, qn(side))
                if side == "a:lnB":
                    ln.set("w", "12700")
                    sf = etree.SubElement(ln, qn("a:solidFill"))
                    etree.SubElement(sf, qn("a:srgbClr")).set("val", "BFBFBF" if i == 0 else "E0E0E0")
                else:
                    ln.set("w", "0")
                    etree.SubElement(ln, qn("a:noFill"))
            etree.SubElement(tcPr, qn("a:noFill"))
    return gt


# Spoken script for the 5-minute recorded presentation, one entry per slide.
# It replaces the longer per-slide notes passed to Deck.slide() below.
SCRIPT = [
    "Hi, I'm Preetam. My CS 175 project, done solo, teaches an agent to play the Pokémon Trading Card Game: first by imitating an expert, then by improving it with self-play.",
    "The headline: an agent that imitates an expert and then trains against itself beats that expert, and it beats an agent trained by self-play alone.",
    "Why is this hard? You can't see the opponent's hand or your deck order. Luck matters: going first alone is worth about 30 points of win rate. The legal moves change every turn. And the only reward is a win or loss at the end. Imitation then self-play is how AlphaGo and AlphaStar were built; I tested whether it pays off at course-project scale.",
    "The main question: at the same number of training steps, does starting from the imitation policy beat starting from scratch? Every win rate here is 500 games, half going first and half second, with a 95% confidence interval.",
    "The pipeline: I wrote a rule-based expert, recorded 3,000 games of it playing itself, trained a network to copy its moves, then improved that network with PPO against older copies of itself and the expert.",
    "The model is a pointer network. It encodes the game state and each legal move, then scores every move against the state, so one network works whether there are 3 legal moves or 40. A small value head supports PPO.",
    "I changed five things from the proposal. The environment forced two: the only official deck is the simulator's sample deck, and no expert shipped for it, so I wrote one. Results forced the others, including fixed-budget checkpoints and a pre-registered replication.",
    "Four things went wrong: PPO collapsed with my first settings, longer training made the agent worse, picking the 500k budget after seeing the curves risked cherry-picking, and a memory leak killed long runs. Each fix is on its card.",
    "This is a frame from a full game I recorded, linked from this slide: our agent in blue against the expert in orange. On turn 4 it hits for 300 damage, and it wins on turn 10 by taking all six prize cards.",
    "First result: imitation alone reaches the expert's level. The BC agent wins about half its games against the expert, the same as the expert against itself, and 95 percent of its moves are equivalent to the expert's choice.",
    "The main comparison: at 100k, 250k and 500k steps, PPO from BC is 7 to 9 points ahead of PPO from scratch. Scratch at 500k is still behind BC-initialized PPO at 100k. Both decline at 1.5M steps.",
    "Why does longer training hurt? Against a random opponent, the 1.5M-step policies play games three times longer, attack less, and even lose by running out of cards. Their training opponents never punish slow play, and a win/loss reward gives little push to finish.",
    "To rule out a lucky pick, I fixed the checkpoint rule and pushed it to GitHub before training three new seeds. They win 57.8 percent on new games, with the interval above 50. That's lower than my first 60.7, and pooling all six seeds gives 57.7, the number I'd quote.",
    "I also submitted the agent to the Kaggle competition. It passed the validation game cleanly, 107 steps with no errors, at about 4 milliseconds per decision. It starts at a rating of 600, which moves as it plays ranked games.",
    "What's new: a policy that handles any set of legal moves, a replication with the rule fixed in advance, and diagnostics explaining why long training failed. The recipe fits any game with a cheap scripted expert.",
    "What I learned: running RL at scale on a laptop, statistics for noisy outcomes, and fixing the analysis plan before seeing data. The surprises: longer training hurt, going first matters hugely, reward shaping didn't help, and my first seeds overstated the gain.",
    "To sum up: imitation matches the expert, self-play on top of it beats the expert, confirmed on fresh seeds, and starting from imitation beats starting from scratch at every budget. Next I'd widen the opponent pool, keep the policy close to BC, and try other decks.",
    "Thanks for watching.",
]


# ------------------------------------------------------------------ slides
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    def slide(self, section=None, title=None, dark=False, notes=""):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(DARK if dark else BG)
        if section:
            text(s, L, 0.4, CW, 0.35, section.upper(), size=13, color=ACCENT, bold=True, name="section")
        if title:
            text(s, L, 0.72, CW, 1.1, title, size=30, color=INK, bold=True, name="title", space_after=0)
        if not dark:
            text(s, W - L - 1.0, H - 0.45, 1.0, 0.3, str(self.n), size=11, color=MUTED, align=PP_ALIGN.RIGHT)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    def save(self, path):
        assert len(SCRIPT) == len(self.prs.slides), "one script entry per slide"
        for s, words in zip(self.prs.slides, SCRIPT):
            s.notes_slide.notes_text_frame.text = words
        self.prs.save(path)


def build(D, figs, path):
    d = Deck()
    R = D["rep_pooled"]["selected", "Rule-based"]
    S6 = D["six_500k"]
    B = D["budget"]
    h2h = D["h2h"]
    gaps = [100 * (B["PPO from BC", b]["p"] - B["PPO scratch", b]["p"]) for b in (100_000, 250_000, 500_000)]
    g_lo, g_hi = round(min(gaps)), round(max(gaps))
    pc = lambda r: f"{100 * r:.1f}%"  # noqa: E731

    # 1 Title
    s = d.slide(dark=True, notes="Hi, I'm Preetam. This is my CS 175 final project, done solo: teaching an agent to "
                "play the Pokémon Trading Card Game by imitating an expert first, then improving it with self-play.")
    text(s, 0.9, 2.3, 11.5, 1.1, "Learning to Play the Pokémon TCG", size=44, color="#FFFFFF", bold=True)
    text(s, 0.9, 3.45, 11.5, 0.6, "Imitation learning, then self-play reinforcement learning", size=22, color="#C9CDD2")
    text(s, 0.9, 5.3, 11.5, 0.5, "Preetam Chamkura (solo team)  ·  CS 175 Final Project", size=16, color="#C9CDD2")

    # 2 Agenda
    s = d.slide(title="Agenda", notes="Here is the plan for the talk, and the project in four lines. The headline: "
                "an agent that imitates an expert and then trains against itself ends up beating that expert, and "
                "it beats an agent trained by self-play alone.")
    items = ["Project overview: the problem and objectives", "Research and development process", "Results and analysis",
             "Innovation and impact", "Reflection and learning", "Conclusion and Q&A"]
    for i, it in enumerate(items):
        y = 2.05 + i * 0.72
        circle_num(s, L, y, 0.48, str(i + 1))
        text(s, L + 0.7, y - 0.02, 5.4, 0.52, it, size=18, anchor=MSO_ANCHOR.MIDDLE)
    box(s, 7.3, 1.95, W - L - 7.3, 4.75, TINT, radius=0.04)
    text(s, 7.5, 2.15, W - L - 7.7, 0.5, "**The project in brief**", size=20)
    text(s, 7.5, 2.8, W - L - 7.7, 3.8, [
        "Trained an agent for the Pokémon TCG in cabt, the simulator used by the Kaggle competition",
        "Behavior cloning from a hand-written expert, then PPO self-play",
        f"PPO from BC wins **{pc(R['win_rate'])}** against the expert on held-out games, confirmed on fresh seeds",
        f"Starting from imitation beats RL from scratch by **{g_lo} to {g_hi} points** at every budget tested"],
        size=17, color=INK, bullets=True, space_after=12)

    # 3 Problem
    s = d.slide("Project overview", "Card games are hard for reinforcement learning: hidden cards, chance, "
                "changing moves and a sparse reward",
                notes="Why is this hard? Four reasons. You can't see the opponent's hand or your deck order. Luck "
                "matters a lot: in this mirror match, going first alone is worth about 30 points of win rate. The set "
                "of legal moves changes every turn. And the only reward is win or loss at the very end. Imitation "
                "then self-play is how AlphaGo and AlphaStar were built; I wanted to see if it pays off at the scale "
                "of a course project.")
    cards = [("Hidden information", "Neither player sees the other's hand or the order of their own deck"),
             ("Chance", "Shuffles and coin flips: going first alone is worth about 30 points in the mirror match"),
             ("Changing moves", "Legal moves change at every decision, and some decisions pick several cards"),
             ("Sparse reward", "The only signal is a win or a loss, after dozens of decisions")]
    cw = (CW - 3 * 0.35) / 4
    for i, (h_, b_) in enumerate(cards):
        x = L + i * (cw + 0.35)
        box(s, x, 2.15, cw, 2.75, CARD, radius=0.05)
        circle_num(s, x + 0.2, 2.35, 0.48, str(i + 1))
        text(s, x + 0.1, 3.0, cw - 0.2, 1.8, [f"**{h_}**", b_], size=15, color=INK2, space_after=6)
        t = s.shapes[-1].text_frame.paragraphs[0].runs[0]
        t.font.size, t.font.color.rgb = Pt(18), rgb(INK)
    text(s, L, 5.25, CW, 1.2, ["**Why it matters:** imitation first, then self-play, is the recipe behind AlphaGo "
                               "and AlphaStar. This project tests whether it pays off at course-project scale, "
                               "where an expert is cheap to write but compute is limited."], size=17, color=INK)

    # 4 Objectives
    s = d.slide("Project overview", "Objective: test whether imitation then RL beats RL alone at the same "
                "training budget",
                notes="Four objectives, each with a measurement fixed up front. The main question is objective "
                "three: at the same number of training steps, does starting from the imitation policy beat starting "
                "from scratch? Every win rate in this talk is 500 games, half going first and half second, with a "
                "95% confidence interval.")
    table(s, L, 2.05, CW, [["Objective", "How it is measured"],
                           ["1  Imitate the expert", "Behavior-cloning win rate against the expert, near 50%"],
                           ["2  Improve on the expert", "PPO win rate against the expert, with the confidence interval above 50%"],
                           ["3  Compare starting points", "PPO from BC vs PPO from scratch at 100k, 250k and 500k steps, "
                            "and head-to-head"],
                           ["4  Stretch: reward shaping", "Prize-difference shaping vs the plain win/loss reward"]],
          col_w=[3.6, CW - 3.6], size=16, row_h=0.62)
    text(s, L, 5.35, CW, 0.9, ["**Expected outcome:** BC near the expert's level, and PPO from BC ahead of PPO from "
                               "scratch at matched budgets."], size=17)
    text(s, L, 6.75, CW - 1.2, 0.35, "Every win rate: 500 games per matchup, half going first and half second, 95% "
         "Wilson confidence interval; 3 seeds per configuration.", size=11, color=MUTED)

    # 5 Pipeline
    s = d.slide("Research and development", "The pipeline: expert games, behavior cloning, then PPO self-play",
                notes="The process end to end. I wrote a rule-based expert for the deck, recorded 3,000 games of it "
                "playing itself, trained a network to copy its moves, then improved that network with PPO, playing "
                "against older copies of itself and the expert. Everything is evaluated the same way.")
    steps = [("Rule-based expert", "Hand-written for the deck; wins 95% against random", CARD),
             ("Expert data", "3,000 games, 140k decisions; split 80/10/10 by game", CARD),
             ("Behavior cloning", "Network learns to pick the expert's move (cross-entropy)", TINT),
             ("PPO self-play", "Plays past copies of itself and the expert; win/loss reward", TINT),
             ("Evaluation", "500 games per matchup vs expert, random and each other", CARD)]
    bw, gap = 2.1, (CW - 5 * 2.1) / 4
    for i, (h_, b_, f_) in enumerate(steps):
        x = L + i * (bw + gap)
        boxed_text(s, x, 2.2, bw, 2.2, f_, h_, b_, head_size=17, body_size=14)
        if i:
            arrow(s, x - gap + 0.06, 3.3, x - 0.06, 3.3)
    text(s, L, 4.85, CW, 1.6, [
        "**Simulator:** cabt, the engine used by the Kaggle competition, driven through ctypes so one process runs "
        "many games",
        "**Setting:** mirror match with the simulator's sample deck; the harness decides who goes first, so every "
        "matchup is balanced"], size=16, bullets=True, space_after=10)

    # 6 Model
    s = d.slide("Research and development", "The policy scores every legal move, so one network handles any decision",
                notes="The model is a pointer network. It encodes the game state once, encodes each legal move, and "
                "scores every move against the state. A softmax over those scores picks the move, so the same network "
                "works whether there are 3 legal moves or 40. A small value head predicts the result, which PPO needs.")
    bh = 1.05
    boxed_text(s, L, 2.15, 2.3, bh, CARD, "Game state", "", head_size=16)
    boxed_text(s, 3.4, 2.15, 2.3, bh, TINT, "State encoder", "vector h", head_size=16)
    boxed_text(s, 6.4, 2.15, 2.7, bh, CARD, "Value head", "predicts win or loss", head_size=16)
    boxed_text(s, L, 3.85, 2.3, bh, CARD, "Each legal move i", "", head_size=16)
    boxed_text(s, 3.4, 3.85, 2.3, bh, TINT, "Move encoder", "vector oᵢ for each move", head_size=16)
    boxed_text(s, 6.4, 3.85, 2.7, bh, TINT, "Score each move", "MLP([h, oᵢ, h·oᵢ])", head_size=16)
    boxed_text(s, 9.65, 3.85, W - L - 9.65, bh, CARD, "Softmax over legal moves", "picks the move", head_size=16)
    arrow(s, L + 2.36, 2.67, 3.34, 2.67)
    arrow(s, 5.76, 2.67, 6.34, 2.67)
    arrow(s, L + 2.36, 4.37, 3.34, 4.37)
    arrow(s, 5.76, 4.37, 6.34, 4.37)
    arrow(s, 9.16, 4.37, 9.59, 4.37)
    arrow(s, 4.55, 3.26, 7.75, 3.79, kind=MSO_CONNECTOR.ELBOW)
    notes3 = [("721k parameters", "card-embedding table, state and move encoders"),
              ("Multi-card choices", "a sequence of picks, ending with a STOP option"),
              ("One network, two stages", "cross-entropy for BC, clipped PPO objective with GAE")]
    nw = (CW - 2 * 0.35) / 3
    for i, (h_, b_) in enumerate(notes3):
        text(s, L + i * (nw + 0.35), 5.35, nw, 1.2, [f"**{h_}**", b_], size=15, color=INK2, space_after=4)
        r = s.shapes[-1].text_frame.paragraphs[0].runs[0]
        r.font.color.rgb, r.font.size = rgb(INK), Pt(16)

    # 7 Adaptations
    s = d.slide("Research and development", "Five changes from the proposal, each forced by the environment or "
                "by early results",
                notes="I changed five things from the proposal. The first two were forced by the environment: the "
                "only official deck list is the sample deck that ships with the simulator, and no expert agent ships "
                "for it, so I wrote one. The last two came from results: the first PPO runs collapsed, and the long "
                "runs lost their gains, so I added fixed-budget checkpoints and a pre-registered replication.")
    table(s, L, 2.0, CW, [["Proposal", "What changed", "Why"],
                          ["The proposal's sample deck", "The sample deck that ships with the simulator",
                           "Only official deck list in the environment"],
                          ["Use the provided rule-based agent", "Wrote a rule-based expert", "No expert ships for this deck"],
                          ["About 0.5M parameters", "721k parameters", "Card-embedding table and move encoder"],
                          ["PPO settings fixed in advance", "Retuned: lr 1e-4, entropy 0.001, half the games vs the expert",
                           "First runs collapsed"],
                          ["One final comparison", "Added fixed-budget checkpoints and a pre-registered replication",
                           "The 1.5M-step finals lost the gain"]],
          col_w=[3.3, 5.0, CW - 8.3], size=15, row_h=0.72)

    # 8 Challenges
    s = d.slide("Research and development", "Four challenges, and how each was resolved",
                notes="Four things went wrong. PPO collapsed with my first settings. Longer training made the agent "
                "worse. Choosing the 500k budget after seeing the curves risked a cherry-picked result. And a memory "
                "leak in the parallel rollouts kept killing long runs. Each fix is on the right of its card.")
    ch = [("PPO collapsed", "With lr 3e-4 and entropy 0.01, PPO from BC fell from 55% to 31% against the expert.",
           "Lower lr and entropy, half the games against the expert; tuned on one seed."),
          ("Longer training hurt", "Win rate peaked near 500k steps, then fell back by 1.5M.",
           "Fixed-budget checkpoints, and a diagnosis of how games end."),
          ("Risk of a post-hoc result", "The 500k budget was chosen after seeing the learning curves.",
           "A selection rule written before training, tested on three fresh seeds."),
          ("Memory leak in parallel rollouts", "Shared-memory segments piled up over thousands of rollout tasks.",
           "Send weights to workers as plain numpy arrays.")]
    cw2, chh = (CW - 0.35) / 2, 2.15
    for i, (h_, prob, fix) in enumerate(ch):
        x, y = L + (i % 2) * (cw2 + 0.35), 2.0 + (i // 2) * (chh + 0.3)
        box(s, x, y, cw2, chh, CARD, radius=0.05)
        text(s, x + 0.15, y + 0.12, cw2 - 0.3, chh - 0.2, [f"**{h_}**", prob, f"**Fix:** {fix}"], size=15,
             color=INK2, space_after=6)
        r = s.shapes[-1].text_frame.paragraphs[0].runs[0]
        r.font.size, r.font.color.rgb = Pt(18), rgb(INK)

    # 9 Video
    s = d.slide("Results and analysis", "Watch the agent play a full game against the expert",
                notes="This is one real game, start to finish, on the competition engine. Our submitted agent is "
                "blue, at the bottom; the rule-based expert is orange, at the top. Every agent move is the "
                "network's own choice. On turn 4 it evolves into its ex and hits for 300 damage, and it goes on to "
                "take all six prize cards and win on turn 10. Cards are shown by type and HP, not by name, because "
                "of the competition rules. Click the picture to play it; it runs about a minute and a half.")
    vw, vh = 9.6, 5.4
    pic = s.shapes.add_picture(figs["poster"], Inches((W - vw) / 2), Inches(1.75), Inches(vw), Inches(vh))
    pic.name = "video_poster"
    pic.click_action.hyperlink.address = VIDEO_URL

    # 10 BC
    s = d.slide("Results and analysis", f"Behavior cloning matches the expert: {pc(D['bc_rule']['p'])} against it, "
                f"versus {pc(D['rule_rule']['p'])} for the expert itself",
                notes="First result: imitation alone gets you to the expert's level. The BC agent wins about half its "
                "games against the expert, the same as the expert against itself. 95 percent of its test moves are "
                "equivalent to the expert's choice; exact matches are lower because many moves are interchangeable.")
    text(s, L, 1.95, 7.4, 0.35, "Win rate against the rule-based expert, 500 games per seed (95% CI)", size=14, color=INK2)
    s.shapes.add_picture(figs["bc"], Inches(L), Inches(2.35), Inches(7.4), Inches(4.1))
    text(s, 8.45, 2.3, W - L - 8.45, 4.2, [
        "**95%** of BC's test moves are equivalent to the expert's choice; exact match is 65% because many moves "
        "are interchangeable",
        f"Against random, BC wins **{pc(D['bc_rand']['p'])}**; the expert wins {pc(D['rule_rand']['p'])}",
        "Trained on 3,000 expert games (140k decisions)"], size=17, bullets=True, space_after=14)

    # 11 Budget
    s = d.slide("Results and analysis", f"Starting from BC beats starting from scratch at every budget, by "
                f"{g_lo} to {g_hi} points",
                notes="The main comparison. At 100k, 250k and 500k steps, PPO started from BC is 7 to 9 points ahead "
                "of PPO from scratch. Scratch at 500k steps is still behind BC-initialized PPO at 100k. Both fall back "
                "at 1.5M steps, which is the next slide.")
    text(s, L, 1.95, 7.4, 0.35, "Win rate against the expert by PPO training steps, 3 seeds (95% CI)", size=14, color=INK2)
    s.shapes.add_picture(figs["budget"], Inches(L), Inches(2.3), Inches(7.4), Inches(4.2))
    text(s, 8.45, 2.3, W - L - 8.45, 4.3, [
        f"Scratch PPO at 500k steps (**{pc(B['PPO scratch', 500_000]['p'])}**) still trails PPO from BC at 100k "
        f"(**{pc(B['PPO from BC', 100_000]['p'])}**)",
        f"Head-to-head at 500k, PPO from BC beats scratch **{pc(h2h['PPO from BC 500k', 'PPO scratch 500k']['p'])}** "
        f"and its own BC start **{pc(h2h['PPO from BC 500k', 'BC']['p'])}**",
        "Both fall back by 1.5M steps"], size=17, bullets=True, space_after=14)

    # 12 Stalling
    s = d.slide("Results and analysis", "Training 3× longer gave the gain back: the policies learned to stall",
                notes="Why does longer training hurt? Against a random opponent, the 1.5M-step policies play games "
                "three times longer, attack less, and even lose by running out of cards, which BC never does. Their "
                "training opponents, the expert and recent copies of themselves, never punish slow play, and with only "
                "a win/loss reward there is little push to finish quickly.")
    text(s, L, 1.95, CW, 0.35, "How games end against the random agent, after 1.5M PPO steps vs BC", size=14, color=INK2)
    s.shapes.add_picture(figs["stall"], Inches(L), Inches(2.3), Inches(CW), Inches(3.7))
    text(s, L, 6.05, CW, 0.75, [
        "**Why:** the training opponents (the expert and recent copies of itself) never punish slow play, and a "
        "win/loss reward with discount 0.995 gives little reason to finish sooner."], size=16)
    text(s, L, 6.85, CW - 1.2, 0.3, "100 games per agent against the random agent; one seed per agent.", size=11,
         color=MUTED)

    # 13 Replication
    first = B["PPO from BC", 500_000]["p"]
    s = d.slide("Results and analysis", f"Fresh seeds confirm the gain over the expert: {pc(R['win_rate'])}, "
                f"below the first estimate of {pc(first)}",
                notes="To make sure the result wasn't a lucky pick, I wrote down the checkpoint-selection rule and "
                "pushed it to GitHub before training three new seeds. The picked checkpoints win 57.8 percent on new "
                "games, with the interval above 50. That's lower than my first estimate of 60.7, and pooling all six "
                "seeds at 500k gives 57.7, which I'd quote as the result.")
    text(s, L, 1.95, 7.4, 0.35, "Win rate against the expert by checkpoint, seeds 3 to 5", size=14, color=INK2)
    s.shapes.add_picture(figs["replication"], Inches(L), Inches(2.3), Inches(7.4), Inches(4.2))
    text(s, 8.45, 2.3, W - L - 8.45, 4.3, [
        f"Picked checkpoints on 1,500 new games: **{pc(R['win_rate'])}** [{100 * R['ci_low']:.1f}, "
        f"{100 * R['ci_high']:.1f}]",
        "Selection rule pushed to GitHub before training seeds 3 to 5",
        "Picked checkpoints scored 2 to 5 points lower on new games than in selection",
        f"All six seeds at 500k: **{pc(S6['p'])}** [{100 * S6['lo']:.1f}, {100 * S6['hi']:.1f}]"],
        size=17, bullets=True, space_after=12)
    text(s, L, 6.75, 7.4, 0.35, "Gray: 200 selection games per checkpoint. Blue: picked checkpoint, 500 new games "
         "(95% CI).", size=11, color=MUTED)

    # 14 Kaggle submission
    K = KAGGLE
    K0 = {r["opponent"]: r["win_rate"] for r in json.load(open("results/budget_eval.json"))
          if r["config"] == "PPO from BC" and r["seed"] == 0 and r["budget"] == 500_000}
    s = d.slide("Results and analysis", "The agent is entered in the Kaggle competition and passed its validation game",
                notes="Last result: I submitted the PPO-from-BC agent to the Kaggle competition. Kaggle first plays a "
                "validation game, two copies of the agent against each other, and it finished cleanly in "
                f"{K['steps']} steps with no errors. Decisions took about {K['avg_ms']:.0f} milliseconds on Kaggle's "
                f"servers. It starts at a rating of {K['rating']}, which moves as it plays ranked games against other "
                "entries.")
    bigs = [("Passed", f"Validation game: two copies of the agent play a full game, {K['steps']} steps, no errors"),
            (f"{K['avg_ms']:.1f} ms", f"Average time per decision on Kaggle's servers; slowest {K['max_s']:.2f} s, "
             "while loading"),
            (str(K["rating"]), "Starting rating; it moves as ranked games against other entries are played")]
    bw3 = (CW - 2 * 0.35) / 3
    for i, (num, lab) in enumerate(bigs):
        x = L + i * (bw3 + 0.35)
        text(s, x, 2.0, bw3, 0.9, f"**{num}**", size=44, color=INK)
        text(s, x, 2.9, bw3, 0.8, lab, size=15, color=INK2)
    box(s, L, 4.05, CW, 2.45, CARD, radius=0.04)
    text(s, L + 0.25, 4.2, CW - 0.5, 0.45, "**What was submitted**", size=20)
    text(s, L + 0.25, 4.75, CW - 0.5, 1.7, [
        f"PPO from BC, 500k steps, seed 0: won **{pc(K0['Rule-based'])}** against the expert and "
        f"**{pc(K0['Random'])}** against random in local tests (500 games each)",
        "Numpy-only inference in a 2.8 MB archive; no network access during play, as the rules require",
        "Local testing in Kaggle's own runner caught a loading bug before submission: Kaggle runs the agent file "
        "without __file__ set"], size=16, bullets=True, space_after=8)
    text(s, L, 6.75, CW, 0.35, f"Kaggle episode {K['episode']}, December 2026. Rating at submission; the "
         "leaderboard shows the current value.", size=11, color=MUTED)

    # 15 Innovation and impact
    s = d.slide("Innovation and impact", "What is new here, and where it applies",
                notes="What's new: a policy that handles any set of legal moves, a replication with the rule fixed in "
                "advance, and diagnostics that explain why long training failed. Where it applies: the agent is "
                "entered in the Kaggle competition, and the same recipe works for any game with a cheap scripted "
                "expert.")
    colw = (CW - 0.5) / 2
    for j, (head, items) in enumerate([
        ("Innovation", ["A pointer policy that handles a changing set of legal moves, including multi-card picks",
                        "A pre-registered replication on fresh seeds, so the headline number is not a post-hoc pick",
                        "Diagnostics that explain late-training failure from how games end"]),
        ("Impact and applications", ["A numpy-only agent, submitted to the Kaggle competition and through its validation game",
                                     "The recipe transfers to any game or simulator with a cheap scripted expert: "
                                     "other card games, board games, game-testing bots",
                                     "For practitioners: when to stop training mattered as much as how to start"])]):
        x = L + j * (colw + 0.5)
        box(s, x, 2.0, colw, 3.75, TINT if j == 0 else CARD, radius=0.04)
        text(s, x + 0.2, 2.2, colw - 0.4, 0.5, f"**{head}**", size=20)
        text(s, x + 0.2, 2.85, colw - 0.4, 3.6, items, size=17, bullets=True, space_after=14)

    # 15 Reflection
    s = d.slide("Reflection and learning", "Evaluation design taught me as much as model design",
                notes="What I learned. The skills: running RL at scale on a laptop, statistics for noisy game "
                "outcomes, and fixing an analysis plan before seeing the data. The surprises: longer training made "
                "the agent worse, luck of going first is huge, reward shaping didn't help, and my first three seeds "
                "overstated the gain.")
    for j, (head, items) in enumerate([
        ("Skills gained", ["Running RL at scale on a laptop: parallel rollouts, PPO debugging",
                           "Statistics for noisy games: confidence intervals, seed variance",
                           "Reproducibility: fixing the analysis plan before seeing the data"]),
        ("Unexpected findings", ["Longer training made the agent worse",
                                 "Going first is worth about 30 points in the mirror match",
                                 "Prize-difference reward shaping did not help",
                                 f"The first three seeds overstated the gain: {pc(first)} vs {pc(S6['p'])} over six"])]):
        x = L + j * (colw + 0.5)
        box(s, x, 2.0, colw, 3.75, CARD, radius=0.04)
        text(s, x + 0.2, 2.2, colw - 0.4, 0.5, f"**{head}**", size=20)
        text(s, x + 0.2, 2.85, colw - 0.4, 3.6, items, size=17, bullets=True, space_after=14)

    # 16 Conclusion
    s = d.slide("Conclusion", "Imitation then self-play beats the expert, and beats RL from scratch",
                notes="To sum up: imitation alone matches the expert, self-play on top of it beats the expert, "
                "confirmed on fresh seeds, and starting from imitation beats starting from scratch at every budget. "
                "Next I'd widen the opponent pool and keep the policy close to BC to stop the late-training decline, "
                "and try other decks.")
    bigs = [(pc(D["bc_rule"]["p"]), "BC alone vs the expert", GREEN),
            (pc(R["win_rate"]), "PPO from BC vs the expert, held-out games on fresh seeds", ACCENT),
            (f"+{g_lo}–{g_hi} pts", "PPO from BC over PPO from scratch at every budget", ACCENT)]
    bw3 = (CW - 2 * 0.35) / 3
    for i, (num, lab, c) in enumerate(bigs):
        x = L + i * (bw3 + 0.35)
        text(s, x, 1.95, bw3, 0.9, f"**{num}**", size=44, color=INK)
        text(s, x, 2.85, bw3, 0.75, lab, size=15, color=INK2)
    text(s, L, 3.95, CW, 0.45, "**Next steps**", size=20)
    text(s, L, 4.45, CW, 2.2, [
        "Stop the late-training decline: a broader opponent pool and a KL penalty toward the BC policy",
        "Test beyond one deck: other decks and non-mirror matchups",
        "Model hidden information: remember which cards the opponent has revealed"],
        size=17, bullets=True, space_after=10)

    # 17 Q&A
    s = d.slide(dark=True, notes="Thanks for listening. Happy to take questions or feedback.")
    text(s, 0.9, 2.6, 11.5, 1.1, "Questions and feedback", size=44, color="#FFFFFF", bold=True)
    text(s, 0.9, 3.75, 11.5, 0.6, "Thank you", size=22, color="#C9CDD2")
    text(s, 0.9, 5.3, 11.5, 0.5, "Preetam Chamkura  ·  CS 175 Final Project", size=16, color="#C9CDD2")

    d.save(path)
    return d.n


def main():
    os.makedirs(OUT, exist_ok=True)
    D = load("results")
    figs = {"bc": fig_bc(D), "budget": fig_budget(D), "stall": fig_stall(D), "replication": fig_replication(D),
            "poster": poster()}
    path = os.path.join(OUT, "CS175_PTCG_final_presentation.pptx")
    n = build(D, figs, path)
    print("wrote", path, n, "slides")


if __name__ == "__main__":
    main()
