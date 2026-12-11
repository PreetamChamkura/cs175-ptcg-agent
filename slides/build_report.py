"""Build the CS 175 final report (Word) from the course template.

Fills the template's title block, replaces its instructions with the report
text, and adds figures from results/ plus two made here (pipeline diagram and
dataset statistics). Cards are described by category and HP only.

    python slides/build_report.py --template ~/Downloads/CS175_final_report_template.docx
Output: presentation/report/CS175_final_report.docx (git-ignored).
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Inches, Pt, RGBColor  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from ptcg.plots import COLORS, GRID, INK, INK2, SURFACE, _style  # noqa: E402

OUT = "presentation/report"
TITLE = "Learning to Play the Pokémon Trading Card Game with Imitation Learning and Self-Play RL"
BLUE = COLORS["PPO from BC"]
plt.rcParams["font.family"] = ["Helvetica Neue", "Helvetica", "DejaVu Sans"]


# ------------------------------------------------------------------ figures
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(6.5, 1.55), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 24)
    ax.axis("off")
    boxes = [("Rule-based\nexpert", "written for the deck"),
             ("Expert games", "3,000 games,\n140k decisions"),
             ("Behavior cloning", "pointer network,\n721k parameters"),
             ("PPO self-play", "vs expert and\npast snapshots"),
             ("Evaluation", "500 games,\n95% Wilson CI"),
             ("Kaggle agent", "numpy-only,\n2.8 MB")]
    w, gap, y0, h = 14.2, 2.8, 4, 17
    for k, (t, s) in enumerate(boxes):
        x = k * (w + gap)
        main = k in (2, 3)
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                    fc="#e8f1fc" if main else "#f3f2ef", ec=BLUE if main else "#b9b7b0", lw=1.1))
        ax.text(x + w / 2, y0 + h - 4.6, t, ha="center", va="center", fontsize=7.6, weight="bold", color=INK,
                linespacing=1.0)
        ax.text(x + w / 2, y0 + 5.2, s, ha="center", va="center", fontsize=6.2, color=INK2, linespacing=1.15)
        if k:
            ax.add_patch(FancyArrowPatch((x - gap + 0.3, y0 + h / 2), (x - 0.3, y0 + h / 2),
                                         arrowstyle="-|>", mutation_scale=8, color="#7d7b75", lw=1))
    ax.text(50, 1.2, "all games run on the cabt engine (Kaggle's simulator), many battles per process",
            ha="center", fontsize=6.4, color=INK2, style="italic")
    p = os.path.join(OUT, "fig_pipeline.png")
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def dataset_stats():
    from ptcg.engine import Ctx, Sel
    rows = []
    for f in sorted(glob.glob("data/expert/*.jsonl.gz")):
        for line in gzip.open(f, "rt"):
            r = json.loads(line)
            s, c = r["obs"]["select"], r["obs"]["current"]
            rows.append((r["game"], s["type"], s["context"], len(s["option"]), s["maxCount"], c["turn"]))
    games = collections.defaultdict(list)
    for x in rows:
        games[x[0]].append(x)
    kinds = collections.Counter()
    for _, t, ctx, *_ in rows:
        if ctx == Ctx.MAIN and t == Sel.MAIN:
            kinds["Main-phase turn action"] += 1
        elif ctx == Ctx.TO_HAND:
            kinds["Search: take a card"] += 1
        elif ctx in (Ctx.SETUP_ACTIVE, Ctx.SETUP_BENCH, Ctx.MULLIGAN):
            kinds["Setup"] += 1
        elif ctx in (Ctx.DISCARD, Ctx.DISCARD_ENERGY):
            kinds["Discard"] += 1
        elif ctx in (Ctx.SWITCH, Ctx.TO_ACTIVE):
            kinds["Choose new Active"] += 1
        elif ctx == Ctx.ATTACH_TO:
            kinds["Choose a target"] += 1
        else:
            kinds["Other"] += 1
    n_opt = [x[3] for x in rows]
    dpg = [len(v) for v in games.values()]
    turns = [max(x[5] for x in v) for v in games.values()]
    return dict(n=len(rows), games=len(games), n_opt=n_opt, kinds=kinds, dpg=dpg, turns=turns,
                multi=sum(x[4] > 1 for x in rows) / len(rows))


def fig_data(S):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.15), dpi=300, gridspec_kw=dict(width_ratios=[1.05, 1]))
    for ax in (a1, a2):
        _style(ax)
        ax.tick_params(labelsize=7)
    cap = 20
    counts = collections.Counter(min(n, cap) for n in S["n_opt"])
    xs = list(range(1, cap + 1))
    a1.bar(xs, [counts[x] / S["n"] for x in xs], color=BLUE, width=0.78)
    a1.set_xticks([1, 5, 10, 15, 20], ["1", "5", "10", "15", "20+"])
    a1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    a1.set_xlabel("legal options at the decision", fontsize=7.5, color=INK2)
    a1.set_title("(a) Legal options per decision", fontsize=8.5, loc="left", color=INK)
    items = S["kinds"].most_common()[::-1]
    a2.barh([k for k, _ in items], [v / S["n"] for _, v in items], color=BLUE, height=0.62)
    for i, (_, v) in enumerate(items):
        a2.text(v / S["n"] + 0.01, i, f"{v / S['n']:.1%}", va="center", fontsize=6.6, color=INK2)
    a2.set_xlim(0, 0.8)
    a2.grid(axis="y", visible=False)
    a2.grid(axis="x", color=GRID, lw=0.8)
    a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    a2.set_title("(b) Decisions by kind", fontsize=8.5, loc="left", color=INK)
    fig.tight_layout(w_pad=1.5)
    p = os.path.join(OUT, "fig_data.png")
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def fig_game_frame():
    p = os.path.join(OUT, "fig_game_frame.png")
    subprocess.run(["/opt/miniconda3/bin/ffmpeg", "-v", "error", "-y", "-ss", "37", "-i",
                    "presentation/gameplay_video.mp4", "-frames:v", "1", p], check=True)
    return p


# ------------------------------------------------------------------ docx helpers
class Report:
    def __init__(self, template):
        self.doc = Document(template)
        self.body = self.doc.element.body
        self.nfig = self.ntab = 0

    # title block
    def fill_header(self, title, number, student):
        ps = self.doc.paragraphs
        runs = ps[1].runs
        ti = next(i for i, r in enumerate(runs) if r.text == "title goes here")
        ni = next(i for i, r in enumerate(runs) if r.text == "number goes here")
        runs[ti].text = title
        if number:
            runs[ni].text = number
        else:  # no project number: drop the line break and the whole "Project Number:" line
            for r in runs[ti + 1 : ni + 1]:
                r._r.getparent().remove(r._r)
        p = ps[2]
        for r in list(p.runs)[2:]:
            r._r.getparent().remove(r._r)
        for e in p._p.findall(qn("w:proofErr")):
            p._p.remove(e)
        p.add_run(student)
        # drop the template's instructions: everything after the name block
        keep = {ps[0]._p, ps[1]._p, ps[2]._p}
        for el in list(self.body):
            if el.tag == qn("w:sectPr") or el in keep:
                continue
            self.body.remove(el)

    def _runs(self, p, text, size=None, italic=False):
        """Add text with **bold** spans."""
        for i, part in enumerate(text.split("**")):
            if part:
                r = p.add_run(part)
                r.bold = i % 2 == 1 or None
                r.italic = italic or None
                if size:
                    r.font.size = Pt(size)

    def heading(self, text):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.bold = True
        r.font.size = Pt(12.5)
        return p

    def sub(self, text):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.bold = True
        r.font.size = Pt(11)
        return p

    def para(self, text, after=6):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_after = Pt(after)
        self._runs(p, text)
        return p

    def caption(self, kind, text):
        if kind == "Figure":
            self.nfig += 1
            n = self.nfig
        else:
            self.ntab += 1
            n = self.ntab
        p = self.doc.add_paragraph()
        p.paragraph_format.space_after = Pt(8 if kind == "Figure" else 3)
        p.paragraph_format.keep_with_next = kind == "Table"
        r = p.add_run(f"{kind} {n}. ")
        r.bold, r.font.size = True, Pt(9.5)
        self._runs(p, text, size=9.5)
        return n

    def figure(self, path, width, text):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(path, width=Inches(width))
        return self.caption("Figure", text)

    def table(self, rows, widths, caption, bold_cells=(), size=9, align=None):
        n = self.caption("Table", caption)
        t = self.doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        tblPr = t._tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for side in ("top", "bottom", "insideH"):
            b = OxmlElement(f"w:{side}")
            b.set(qn("w:val"), "single")
            b.set(qn("w:sz"), "8" if side != "insideH" else "4")
            b.set(qn("w:color"), "808080" if side != "insideH" else "D0D0D0")
            borders.append(b)
        tblPr.append(borders)
        layout = OxmlElement("w:tblLayout")
        layout.set(qn("w:type"), "fixed")
        tblPr.append(layout)
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                c = t.cell(i, j)
                c.width = Inches(widths[j])
                p = c.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.space_before = Pt(0)
                if align and align[j] == "r":
                    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                elif align and align[j] == "c":
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                self._runs(p, str(val), size=size)
                if i == 0 or (i, j) in bold_cells:
                    for r in p.runs:
                        r.bold = True
                if i == 0:
                    sh = OxmlElement("w:shd")
                    sh.set(qn("w:val"), "clear")
                    sh.set(qn("w:color"), "auto")
                    sh.set(qn("w:fill"), "EEF0F3")
                    c._tc.get_or_add_tcPr().append(sh)
        for col, wd in zip(t.columns, widths):
            col.width = Inches(wd)
        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)
        sp.paragraph_format.line_spacing = Pt(6)
        return n

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def page_numbers(self):
        fp = self.doc.sections[0].footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for code in ("begin", None, "end"):
            r = fp.add_run()
            r.font.size = Pt(9)
            if code is None:
                it = OxmlElement("w:instrText")
                it.set(qn("xml:space"), "preserve")
                it.text = "PAGE"
                r._r.append(it)
            else:
                fc = OxmlElement("w:fldChar")
                fc.set(qn("w:fldCharType"), code)
                r._r.append(fc)

    def save(self, path):
        self.doc.save(path)


# ------------------------------------------------------------------ content
def build(template, out):
    os.makedirs(OUT, exist_ok=True)
    S = dataset_stats()
    F = dict(pipe=fig_pipeline(), data=fig_data(S), frame=fig_game_frame())
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
    one = sum(n == 1 for n in S["n_opt"]) / S["n"]
    ten = sum(n >= 10 for n in S["n_opt"]) / S["n"]

    R = Report(template)
    R.fill_header(TITLE,
                  None, "Preetam Chamkura, pchamkur, pchamkur@uci.edu (solo project)")
    R.page_numbers()

    # 1
    R.heading("1. Introduction and Problem Statement")
    R.para(
        "This project trains an agent to play the Pokémon Trading Card Game (TCG) in cabt, the game simulator used "
        "by Kaggle's Pokémon TCG AI Battle Challenge [13]. At every decision point the agent receives an "
        "observation from the engine: its own hand, both boards (Active and Benched Pokémon with their HP, "
        "attached Energy and Tools), both discard piles, the number of prize cards each side has left, and a list "
        "of the legal options for the current decision. It must return the index of one option (or several, for "
        "decisions that pick multiple cards). The opponent's hand and both deck orders are hidden, the number and "
        "meaning of the legal options change at every decision (from 1 to 50 in my data), and the only reward is "
        "+1 for a win or −1 for a loss at the end of the game. To keep the scope feasible, both players use the "
        "simulator's official sample deck in a mirror match. The question is: **at the same number of training "
        "steps, does reinforcement learning (PPO self-play) started from a behavior-cloned policy beat PPO started "
        "from scratch, and can either beat the expert it learned from?**")
    R.para(
        "I wrote a rule-based expert, recorded 3,000 of its games against itself (140,254 decisions), trained a "
        "pointer network to imitate it (behavior cloning, BC), and then improved that network with PPO. Every win "
        "rate below is measured over complete games with a 95% Wilson interval [12]. BC alone matches the expert "
        "(0.495 win rate against it; 95.4% of its moves are equivalent to the expert's). PPO started from BC is 7–9 "
        "points ahead of PPO from scratch at every budget tested (100k, 250k and 500k steps), and at 500k steps it "
        "beats the expert 0.607 of the time on the first three seeds. A replication on three fresh seeds, with the "
        "checkpoint rule written down before training, gives a smaller but still significant 0.578 [0.553, 0.603]; "
        "over all six seeds the 500k checkpoints win 0.577. Training to 1.5M steps gave the gain back. The final "
        "agent passed the Kaggle competition's validation game.")

    # 2
    R.heading("2. Related Work")
    R.para(
        "Imitation followed by reinforcement learning is the recipe behind several game-playing systems. AlphaGo [1] "
        "first trained a policy network to predict human expert moves and then improved it by policy-gradient "
        "self-play; AlphaStar [2] trained on human StarCraft II replays and then ran multi-agent RL against a league "
        "of past and specialized agents, which kept it from forgetting strategies or overfitting to its latest self. "
        "Deep Q-learning from Demonstrations [8] mixes demonstrations into value-based RL. Behavior cloning alone "
        "suffers from compounding errors off the expert's states [7], one reason to follow it with RL. I use PPO [3] with generalized advantage estimation [4], and test "
        "potential-based reward shaping [6], which provably leaves the optimal policy unchanged.")
    R.para(
        "Card games add hidden information. Poker was solved at a superhuman level with counterfactual-regret "
        "methods (DeepStack [9], Libratus [10]); DouZero [11] reached top level in the card game Dou Dizhu with "
        "Monte-Carlo self-play and an encoding of each legal move fed to the network alongside the state. Scoring "
        "each legal action against a state encoding is also how pointer networks [5] and AlphaStar's action heads "
        "handle output sets whose size changes; my policy uses the same idea. This project does not propose a new "
        "algorithm. It runs a controlled comparison of standard methods (BC, PPO, PPO from BC, shaping) in a new "
        "environment, at course-project scale on one laptop, with matched training budgets, balanced evaluation "
        "and a pre-registered replication.")

    # 3
    R.heading("3. Data Sets")
    R.para(
        "**Environment and card data.** All games run on the cabt engine in kaggle-environments 1.33.3 [13]. I call "
        "its native library directly through ctypes so that one process can hold many battles at once (the "
        "Kaggle interface runs one battle at a time). The engine also provides the card database "
        "(card type, HP, weakness, attack costs and damage), which the encoder uses as static card features. Under "
        "the competition rules the card data is not redistributed, so this report describes cards by category and "
        "HP only. Table 1 shows the deck both players use.")
    R.table([["Category", "Cards", "Details"],
             ["Pokémon", "10", "6 Basic (2 with 150 HP, 4 with 90 HP) and 4 Stage 1 ex (350 HP)"],
             ["Items", "5", "including 1 ACE SPEC"],
             ["Tools", "2", "attached to a Pokémon"],
             ["Supporters", "8", "one per turn: draw and search"],
             ["Stadium", "2", "shared card in play"],
             ["Energy", "33", "basic Energy of one type"],
             ["Total", "60", ""]],
            [1.2, 0.6, 4.2], "The sample deck used by both players (mirror match).", bold_cells={(7, 0), (7, 1)},
            align="lrl")
    R.para(
        f"**Expert dataset.** Two copies of my rule-based expert (Section 4.1) played {S['games']:,} games against "
        f"each other. Every decision was logged as (observation, legal options, chosen option(s), final result), "
        f"giving **{S['n']:,} decisions**. The split is 80/10/10 **by game** (2,400 / 300 / 300 games; 111,593 / "
        "13,988 / 14,388 decisions), so no game contributes to two splits. Table 2 and Figure 1 summarize the data.")
    R.table([["Statistic", "Value"],
             ["Decisions per game (both players)", f"mean {mean(S['dpg']):.1f}, median {med(S['dpg'])}, range "
                                                    f"{min(S['dpg'])}–{max(S['dpg'])}"],
             ["Game length in turns", f"mean {mean(S['turns']):.1f}, median {med(S['turns'])}, max "
                                      f"{max(S['turns'])}"],
             ["Legal options per decision", f"mean {mean(S['n_opt']):.1f}, median {med(S['n_opt'])}, max "
                                            f"{max(S['n_opt'])}"],
             ["Decisions with a single legal option", f"{one:.1%} (forced; not used for training)"],
             ["Decisions with 10 or more options", f"{ten:.1%}"],
             ["Decisions that pick several cards", f"{S['multi']:.1%}"],
             ["Games won by the player going first", "65.3%"]],
            [3.0, 3.0], "Statistics of the expert dataset (3,000 games of the expert against itself).")
    R.para(
        "Three properties of the data shaped the method. First, the action set changes size and meaning at every "
        "decision, which rules out a fixed output layer (Section 4.2). Second, the expert breaks ties randomly "
        "between options that are identical in practice, such as two copies of the same Energy card in hand, so "
        "exact-match accuracy is capped well below 100%; I therefore also report equivalent-action accuracy, which "
        "counts a prediction as correct when the chosen option has the same features and card ids as the expert's. "
        "Third, going first is worth about 30 points of win rate (65.3% here, 0.67 vs 0.37 in the evaluation "
        "mirror), so every evaluation balances who goes first exactly.")
    R.figure(F["data"], 6.3,
             "The expert dataset. (a) The number of legal options varies widely, so the policy must score a "
             "variable-length list. (b) Most decisions are free-choice turn actions; the rest are follow-up "
             "selections such as which card to take from the deck.")

    # 4
    R.heading("4. Description of Technical Approach")
    R.figure(F["pipe"], 6.4, "The pipeline. The two shaded stages train the same network.")
    R.sub("4.1 Rule-based expert")
    R.para(
        "The expert (agents.py) is a greedy, priority-based player written for the sample deck: evolve, then play "
        "Basic Pokémon, search for cards, play draw Supporters, attach Energy, and attack. It picks attacks with a "
        "damage estimate that includes weakness and resistance and prefers knockouts, and it has heuristics for each "
        "follow-up choice (what to discard, search for or target). It wins 95% of games against a random player and "
        "52% against itself.")
    R.sub("4.2 Observation encoder and pointer policy")
    R.para(
        "The encoder turns an observation into a **state** and a list of **options**. The state has 86 global "
        "features (turn, decision type, prize and deck counts, which once-per-turn actions are used, and so on), 12 "
        "Pokémon slots with a card id and 30 slot features each (HP, damage, attached Energy by type, Tool, status), "
        "and the hand, both discard piles and any revealed cards as sets of card ids. Each card is a learned 32-d "
        "embedding concatenated with 43 static card features. Each legal option becomes a 112-d feature row (option "
        "type, the area and slot it refers to, the referenced card's features, and attack, Energy and target "
        "information) plus up to two card ids and an attack id. The network (721,090 parameters) builds a 256-d "
        "state vector h and an embedding oᵢ for each option, and scores option i with an MLP on h, oᵢ and their elementwise product. A "
        "softmax over the legal options only (others masked) gives the policy, so the same network handles 2 or 50 "
        "options. A value head predicts the game result in [−1, 1]. A decision that picks several cards is turned "
        "into a sequence of single picks: each pick sees what is already chosen, chosen options are masked, and a "
        "STOP option becomes legal once the minimum is met.")
    R.sub("4.3 Behavior cloning")
    R.para(
        "BC minimizes cross-entropy to the expert's choice plus 0.5 × the squared error between the value head and "
        "the game result (training the value head gives PPO a sensible critic from the start). Training uses AdamW "
        "(learning rate 1e-3, weight decay 1e-4) with a cosine schedule for 20 epochs, batch 512, keeping the epoch "
        "with the lowest validation loss; 3 seeds.")
    R.sub("4.4 PPO self-play")
    R.para(
        "PPO uses clipping 0.2, GAE with γ = 0.995 and λ = 0.95, 8,192 learner decisions per iteration, 4 epochs of "
        "minibatch 1,024, Adam with learning rate 1e-4, entropy coefficient 0.001, value coefficient 0.5 and gradient "
        "clipping 0.5. The reward is ±1 at the end of the game. Each rollout plays the expert with probability 0.5 "
        "and otherwise a policy drawn from a pool of the last 10 learner snapshots (one every 5 iterations) and the "
        "current weights. Rollouts run on 5 CPU worker processes, with weights sent to them as numpy arrays; the "
        "update runs on the laptop GPU (MPS). A 1.5M-step run (about 50k games) takes about 25 minutes. As a stretch "
        "goal I added potential-based shaping [6] with Φ(s) = (opponent's prizes left − my prizes left)/6 and "
        "shaping reward 0.5·(γΦ(s′) − Φ(s)).")
    R.sub("4.5 What did not work at first")
    R.para(
        "The first PPO settings (learning rate 3e-4, entropy 0.01, expert in 20% of games) collapsed: PPO from BC "
        "fell from 0.55 to 0.31 against the expert between 150k and 750k steps, and policy entropy rose instead of "
        "falling. I compared two settings on one BC-initialized seed for 450k steps and kept the better one (expert in "
        "50% of games, the values above). Long runs were also killed by a memory leak, as shared-memory segments "
        "piled up over thousands of rollout tasks; sending weights as plain arrays fixed it. Finally, the Kaggle "
        "runner executes the agent file without a __file__ variable, so my first export could not find its weights; "
        "testing the unpacked archive the way Kaggle loads it caught this before submission.")
    R.sub("4.6 Evaluation protocol")
    R.para(
        "Policies play greedily (highest-probability option). Each matchup is 500 games, half going first and half "
        "second (the harness answers the engine's 'go first?' question; agents never learn it), with a 95% Wilson "
        "score interval. Learning curves use 200 games against the expert and 100 against random at fixed step "
        "counts. Because earlier weights looked stronger than the 1.5M-step ones, I re-trained 3 seeds of each "
        "configuration to 500k steps with checkpoints at 100k, 250k and 500k fixed in advance. To test "
        "the result without any after-the-fact choice, I wrote a replication protocol and pushed it to GitHub before "
        "training seeds 3–5: each seed gets a new BC model and a PPO run to 750k steps, the best of its 16 "
        "checkpoints is chosen on 200 games, and the chosen checkpoint is then tested on 500 new games per opponent.")

    # 5
    R.heading("5. Software")
    R.para("**(a) Code written for this project** (Python, about 4,100 lines), in the src/ directory:")
    R.table([["Module", "Purpose (input → output)"],
             ["engine.py, agents.py", "ctypes wrapper for the cabt engine (battles, choices, observations); random "
                                      "agent and rule-based expert"],
             ["collect_expert.py", "expert self-play in parallel workers → gzipped JSON-lines dataset"],
             ["encoder.py, model.py", "observation → state tensors and option rows; pointer network with value head"],
             ["train_bc.py, policy_agent.py", "behavior cloning with game-level splits; plays a network as an agent"],
             ["ppo.py", "PPO self-play: rollout workers, opponent pool, GAE, shaping → checkpoints, curves"],
             ["matches.py, evaluate.py, eval_budget.py, budget_h2h.py, replicate.py, diagnose_endings.py",
              "balanced matches with Wilson intervals; fixed-budget, head-to-head and pre-registered evaluations; "
              "game-ending diagnostics"],
             ["numpy_policy.py, export_kaggle.py", "numpy-only inference and the Kaggle submission archive"],
             ["plots.py, video.py, gameplay_video.py, build_deck.py, build_report.py",
              "figures, results and gameplay videos, slides and this report"]],
            [2.4, 4.1], "Project modules.", size=8.5)
    R.para(
        "**(b) Code by others.** The cabt game engine in kaggle-environments 1.33.3 (Kaggle and The Pokémon "
        "Company, used under the competition rules) [13]; PyTorch 2.14 for the network and training; NumPy 2.5 for "
        "arrays and the Kaggle agent's inference; Matplotlib 3.11 and Pillow 12.3 for figures and video frames; "
        "FFmpeg 8.0 for video encoding; python-pptx 1.0 and python-docx 1.2 for the slides and this report. All "
        "were used as libraries, unmodified. No external datasets were used.")

    # 6
    R.heading("6. Experiments and Evaluation")
    R.para(
        "**Setup.** Configurations: BC (3 seeds), PPO from scratch (3), PPO from BC (3) and PPO from scratch with "
        "shaping (2). Opponents: a random player, the rule-based expert, and other agents head-to-head. The main "
        "metric is win rate against the expert; win rate against random checks robustness. Everything ran on one "
        "Apple M3 Pro laptop. The engine shuffles with its own random source and cannot be seeded, so seeds control "
        "network initialization, sampling and the opponent schedule.")
    R.para(
        "**Behavior cloning.** On the test games the three BC seeds reach 95.0–95.8% equivalent-action accuracy "
        "(64.8–65.4% exact-option, 76.9–77.4% on main-phase decisions). In play, BC wins **0.495** [0.469, 0.520] "
        "against the expert, the same as the expert against itself (0.522), and 0.942 against random (expert: "
        "0.954). Imitation alone reproduces the expert's strength.")
    R.table([["Training steps", "PPO from BC vs expert", "vs random", "PPO scratch vs expert", "vs random"],
             ["0 (start)", "0.495 (= BC)", "0.942", "≈ 0.0", "≈ 0.0"],
             ["100k", "**0.562** [0.537, 0.587]", "0.971", "0.470 [0.445, 0.495]", "0.933"],
             ["250k", "**0.578** [0.553, 0.603]", "0.968", "0.507 [0.482, 0.533]", "0.943"],
             ["500k", "**0.607** [0.582, 0.632]", "0.967", "0.530 [0.505, 0.555]", "0.947"],
             ["1.5M (main grid)", "0.492 [0.467, 0.517]", "0.857", "0.465 [0.440, 0.490]", "0.781"]],
            [1.25, 1.75, 0.75, 1.75, 0.75],
            "Main result: win rate at fixed training budgets (3 seeds × 500 games = 1,500 games per cell, 95% "
            "Wilson interval).", align="lcccc")
    R.para(
        "**Imitation then RL beats RL alone.** At every fixed budget PPO from BC is 7–9 points ahead of PPO from "
        "scratch against the expert (Table 4, Figure 3), and it also wins head-to-head (0.545 [0.519, 0.570] at "
        "500k). PPO from scratch needs about 500k steps to reach the level PPO from BC has at 100k. RL also improves "
        "on imitation: at 500k, PPO from BC beats its own BC starting point 0.631 [0.606, 0.655] head-to-head and "
        "the expert 0.607, while staying strong against random (0.967). The learning curves (Figure 4, Appendix A) show the same "
        "picture with denser, noisier evaluations: PPO from BC first reaches 0.50 against the expert at 0–64k "
        "steps, PPO from scratch at 104k–204k.")
    R.figure("results/budget_win_rates.png", 6.4,
             "Fixed-budget checkpoints. Large points are seed means, small points are seeds. PPO from BC (blue) is "
             "ahead of PPO from scratch (orange) at every budget, and both fall back at 1.5M steps.")
    R.para(
        "**Replication on fresh seeds.** Seeds 0–2 were used to choose the 500k budget, so I tested the claim on "
        "seeds 3–5 under the pre-registered protocol (Table 5). The selected checkpoints win **0.578** [0.553, 0.603] "
        "against the expert on 1,500 new games: the lower bound is above 0.5, so the gain over the expert holds, but "
        "it is smaller than the 0.607 from seeds 0–2. The plain 500k rule gives 0.546 on these seeds, and pooling "
        "the 500k checkpoints over all six seeds gives **0.577** [0.559, 0.594] (3,000 games), which I take as the "
        "best estimate. Selection scores were 2–5 points optimistic, as expected from choosing on 200 games.")
    R.table([["Seed", "Chosen step", "Selection score", "Test vs expert", "vs random", "vs own BC", "500k vs expert"],
             ["3", "750k", "0.615", "0.568 [0.524, 0.611]", "0.960", "0.598", "0.556"],
             ["4", "600k", "0.625", "0.598 [0.554, 0.640]", "0.970", "0.602", "0.578"],
             ["5", "450k", "0.600", "0.568 [0.524, 0.611]", "0.938", "0.540", "0.504"],
             ["Pooled", "", "", "**0.578** [0.553, 0.603]", "0.956", "0.580", "0.546"]],
            [0.6, 0.85, 0.95, 1.55, 0.75, 0.8, 1.0],
            "Pre-registered replication on fresh seeds (test: 500 new games per opponent per seed).",
            bold_cells={(4, 0)}, align="ccccccc")
    R.para(
        "**Why longer training hurts.** I played 100 games against random with three greedy policies and recorded "
        "how each game ended (Table 6, Appendix A). The 1.5M-step PPO policies play games almost three times longer than BC, "
        "spend many more actions ending the turn or using abilities, attack about half as often, and lose 6–8% of "
        "games by running out of cards, which BC never does. Their training opponents, the expert and recent copies of themselves, never punish slow "
        "play, and a sparse win/loss reward with γ = 0.995 gives little push to finish a game that looks safe.")
    R.para(
        "**Reward shaping and the Kaggle submission.** Prize-based shaping made no measurable difference (0.486 vs "
        "0.465 against the expert at 1.5M; 0.490 head-to-head against unshaped PPO, 2 seeds). The submitted agent is "
        "PPO from BC at 500k steps (seed 0; 0.608 against the expert and 0.966 against random over 500 games each), "
        "exported to numpy-only inference (2.8 MB). It passed Kaggle's validation game (107 steps, no errors, about "
        "3.6 ms per decision) and started at the initial rating of 600.")

    # 7
    R.heading("7. Discussion and Conclusion")
    R.para(
        "**What I learned.** Imitation is a strong starting point: a network trained on 3,000 expert games already "
        "plays at the expert's level, and PPO from that start beats PPO from scratch at every budget I tested. What "
        "agreed with my expectations was the sample-efficiency gain. What surprised me was how much the evaluation "
        "design mattered. My first three seeds overstated the gain (0.607 against 0.577 over six seeds); a peak read "
        "off a learning curve is optimistic; and longer training made agents worse in a way that win rate against "
        "the training opponents barely showed but win rate against random exposed. Luck is large too: going first "
        "is worth 30 points, and the seed-to-seed spread (SD 0.07–0.08 at 1.5M steps) is as large as the effects "
        "measured, so three seeds detect the BC-vs-scratch gap but not a small effect like shaping.")
    R.para(
        "**Limitations.** The study uses one deck in a mirror match, so it says nothing about other decks or "
        "matchups. The expert is simple, and the opponent set (expert plus recent self-copies) is narrow, which is "
        "the root of the late-training decline. Hyperparameters were tuned on one BC-initialized seed, which could "
        "slightly favor that configuration. The network sees only the current observation, so it cannot remember "
        "which cards the opponent has revealed.")
    R.para(
        "**Future directions.** With a research lab's resources I would first widen the opponent pool (random, BC "
        "and many past policies, as in AlphaStar's league [2]) and add a KL penalty toward the BC policy, to keep "
        "the early gains without the drift. Next I would add memory, such as a recurrent or transformer encoder "
        "over the game history, so the agent can model hidden information, and train across many decks so that one "
        "policy generalizes to matchups it has not seen. Search at decision time, sampling the opponent's hidden "
        "cards from a learned model, is a natural way to go beyond the expert. More broadly, a cheap scripted "
        "expert plus imitation-then-RL is a practical recipe for games with large, changing action sets.")

    R.heading("8. Individual Contribution")
    R.para("This project was done solo: all of the work described in this report is my own.")

    # references
    R.heading("References")
    refs = [
        "D. Silver et al. Mastering the game of Go with deep neural networks and tree search. Nature 529, 2016.",
        "O. Vinyals et al. Grandmaster level in StarCraft II using multi-agent reinforcement learning. Nature 575, "
        "2019.",
        "J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. Proximal policy optimization algorithms. "
        "arXiv:1707.06347, 2017.",
        "J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. High-dimensional continuous control using "
        "generalized advantage estimation. ICLR, 2016.",
        "O. Vinyals, M. Fortunato, N. Jaitly. Pointer networks. NeurIPS, 2015.",
        "A. Y. Ng, D. Harada, S. Russell. Policy invariance under reward transformations: theory and application "
        "to reward shaping. ICML, 1999.",
        "S. Ross, G. Gordon, D. Bagnell. A reduction of imitation learning and structured prediction to no-regret "
        "online learning. AISTATS, 2011.",
        "T. Hester et al. Deep Q-learning from demonstrations. AAAI, 2018.",
        "M. Moravčík et al. DeepStack: expert-level artificial intelligence in heads-up no-limit poker. Science "
        "356, 2017.",
        "N. Brown, T. Sandholm. Superhuman AI for heads-up no-limit poker: Libratus beats top professionals. "
        "Science 359, 2018.",
        "D. Zha et al. DouZero: mastering DouDizhu with self-play deep reinforcement learning. ICML, 2021.",
        "E. B. Wilson. Probable inference, the law of succession, and statistical inference. Journal of the "
        "American Statistical Association 22, 1927.",
        "Kaggle. PTCG AI Battle Challenge Playground. kaggle.com/competitions/"
        "the-pokemon-company-ptcg-ai-battle-challenge-playground",
    ]
    for k, r in enumerate(refs, 1):
        p = R.para(f"[{k}] {r}", after=2)
        p.paragraph_format.left_indent = Inches(0.3)
        p.paragraph_format.first_line_indent = Inches(-0.3)
        for run in p.runs:
            run.font.size = Pt(9.5)

    # appendix
    R.page_break()
    R.heading("Appendix A. Additional results")
    R.figure("results/learning_curves.png", 6.4,
             "Learning curves over the 1.5M-step main grid (thin lines are seeds; bands are 95% intervals; "
             "square-root x-axis). Scratch PPO starts near 0 and needs 100–200k steps to reach the expert's level; "
             "every configuration drifts after about 500k steps, most visibly against random.")
    R.figure(F["frame"], 6.2,
             "One decision from a recorded game of the submitted agent (bottom) against the expert (top), drawn from "
             "the engine's observation: Active and Benched Pokémon with HP, attached Energy and Tools, hands, deck "
             "and discard counts, and prize cards left. Cards are labelled by category and HP only.")
    R.figure("results/replication.png", 5.6,
             "Fresh-seed replication: selection scores of every checkpoint (200 games) and the held-out test of each "
             "selected checkpoint (500 games, 95% interval).")
    R.figure("results/bc_training.png", 6.2, "Behavior cloning: loss and accuracy by epoch for the three seeds.")
    R.table([["Policy (vs random)", "Avg. turns", "Deck-out losses", "End-turn share", "Attack share"],
             ["BC (seed 0)", "7.7", "0", "0.05", "0.24"],
             ["PPO from BC, 1.5M (seed 0)", "20.3", "8", "0.18", "0.14"],
             ["PPO scratch, 1.5M (seed 2)", "25.1", "6", "0.19", "0.12"]],
            [2.3, 0.95, 1.15, 1.1, 1.0],
            "How games end against random (100 games each; shares are of main-phase actions).", align="lcccc")
    R.table([["Agent (1.5M-step weights)", "vs random", "vs expert"],
             ["Random", "0.472 [0.429, 0.516]", "0.048 [0.032, 0.070]"],
             ["Rule-based expert", "0.954 [0.932, 0.969]", "0.522 [0.478, 0.565]"],
             ["BC", "0.942 [0.929, 0.953]", "0.495 [0.469, 0.520]"],
             ["PPO from scratch", "0.781 [0.760, 0.802]", "0.465 [0.440, 0.490]"],
             ["PPO from BC", "0.857 [0.838, 0.873]", "0.492 [0.467, 0.517]"],
             ["PPO scratch + shaping (2 seeds)", "0.755 [0.727, 0.781]", "0.486 [0.455, 0.517]"]],
            [2.6, 1.7, 1.7], "Main grid after 1.5M steps (pooled over seeds, 500 games per seed per matchup).",
            align="lcc")
    R.table([["Matchup (A vs B)", "A's win rate"],
             ["PPO from BC 500k vs BC", "0.631 [0.606, 0.655]"],
             ["PPO scratch 500k vs BC", "0.581 [0.556, 0.606]"],
             ["PPO from BC 500k vs PPO scratch 500k", "0.545 [0.519, 0.570]"],
             ["PPO from BC 1.5M vs PPO scratch 1.5M", "0.561 [0.535, 0.586]"],
             ["PPO scratch + shaping vs PPO scratch (1.5M)", "0.490 [0.459, 0.521]"]],
            [3.6, 1.8], "Head-to-head results (same seed, 500 games per pair, pooled).", align="lc")
    R.heading("Appendix B. Changes from the proposal")
    R.table([["Proposal", "What was done", "Why"],
             ["One official sample deck", "The sample deck that ships with the simulator",
              "The only official deck list in the environment"],
             ["Use the rule-based agent", "Wrote a rule-based expert for this deck", "None ships with the simulator"],
             ["About 0.5M parameters", "721k parameters", "Card embeddings and option encoder; size not tuned"],
             ["BC trains the policy", "BC also trains the value head", "Gives PPO a sensible critic at the start"],
             ["Fixed PPO hyperparameters", "Retuned after the first runs collapsed", "Stability (Section 4.5)"],
             ["2 seeds (3 if time)", "3 seeds (2 for shaping), plus 3 fresh replication seeds", "Time allowed it"],
             ["Train to a fixed length", "Fixed-budget checkpoints and a pre-registered replication",
              "Long runs lost their gains"]],
            [1.8, 2.5, 2.2], "Deviations from the proposal.", size=8.5)

    R.save(out)
    individual_contribution(os.path.join(OUT, "IndividualContribution_pchamkur.pdf"))
    return out


def individual_contribution(path):
    """The separate half-page the course asks each student to submit."""
    import pymupdf
    fonts = "/Applications/Microsoft Word.app/Contents/Resources/DFonts/"
    reg, bold = fonts + "Calibri.ttf", fonts + "Calibrib.ttf"
    if not os.path.exists(reg):
        reg = bold = None
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    y = 72
    for text, size, b in (("Individual Contribution", 14, True),
                          ("CS 175 Final Project: " + TITLE, 11, False),
                          ("Preetam Chamkura, pchamkur, pchamkur@uci.edu", 11, False),
                          ("", 11, False),
                          ("This project was done solo: all of the work described in the final report is my own.", 11,
                           False)):
        if text:
            kw = dict(fontfile=bold if b else reg, fontname="cb" if b else "cr") if reg else dict(
                fontname="hebo" if b else "helv")
            spare = page.insert_textbox(pymupdf.Rect(72, y, 540, y + 200), text, fontsize=size, **kw)
            y += 200 - spare + (10 if b else 4)
        else:
            y += size
    doc.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default=os.path.expanduser("~/Downloads/CS175_final_report_template.docx"))
    ap.add_argument("--out", default=os.path.join(OUT, "CS175_final_report.docx"))
    a = ap.parse_args()
    print("wrote", build(a.template, a.out))


if __name__ == "__main__":
    main()
