"""Build project.zip for the CS 175 submission.

    python slides/build_project_zip.py
Output: presentation/project.zip (git-ignored), containing
    README.md       what is in the zip, how to run it, link to the GitHub repository
    project.ipynb   short demo notebook (runs in well under a minute on a laptop CPU)
    project.html    the notebook executed, with outputs
    data/           submitted agent's weights, a 300-game sample of expert data, result tables (JSON)
    src/            all project code
The engine's card database is not included (competition rules): ptcg/engine.py
extracts it from the installed kaggle-environments package on first use.
"""
from __future__ import annotations

import glob
import os
import shutil
import sys
import time
import zipfile

import nbformat
import numpy as np
from nbclient import NotebookClient
from nbconvert import HTMLExporter

REPO = "https://github.com/PreetamChamkura/cs175-ptcg-agent"
TITLE = "Learning to Play the Pokémon Trading Card Game with Imitation Learning and Self-Play RL"
STAGE = "presentation/project"
OUT = "presentation/project.zip"
SKIP = ("/__pycache__/", "/src/ptcg/data/", ".ipynb_checkpoints")

README = """# {TITLE}

CS 175 final project. Preetam Chamkura, pchamkur, pchamkur@uci.edu (solo project).

**GitHub repository:** {REPO}

An agent for the Pokémon Trading Card Game in cabt, the simulator used by Kaggle's Pokémon TCG AI Battle
Challenge. A rule-based expert plays 3,000 games against itself; a pointer network is trained to imitate it
(behavior cloning, BC) and then improved with PPO self-play. PPO started from BC beats PPO from scratch at every
fixed training budget and beats the expert 0.577 of the time over six seeds at 500k steps. Details are in
FinalReport.pdf.

## Files (one line each)

{FILES}

## Running the notebook

Python 3.10 or newer. From the folder that contains this README:

```bash
pip install kaggle-environments==1.33.3 numpy matplotlib pandas jupyter
jupyter notebook project.ipynb
```

The notebook needs no GPU and no PyTorch: the agent runs with numpy. On first use, `src/ptcg/engine.py` writes the
card database (`src/ptcg/data/`) from the engine library that ships with kaggle-environments. The card data is not
included in this zip because the competition rules do not allow redistributing it.

## Reproducing the full experiments

Training needs PyTorch as well (`pip install torch`) and takes several hours on a laptop. From `src/`:

```bash
PYTHONPATH=. python -m ptcg.collect_expert --games 3000 --out data/expert   # expert dataset
PYTHONPATH=. python -m ptcg.train_bc --data data/expert --out runs/bc --seed 0
PYTHONPATH=. python -m ptcg.ppo --init runs/bc/bc_seed0.pt --seed 0 --total_steps 500000 --out runs/ppo_bc_s0
PYTHONPATH=. python -m ptcg.evaluate --games 500 --out results
```

`run_all.sh`, `experiments.sh`, `experiments_budget.sh` and `experiments_replication.sh` run the full grids
used in the report.

## Code

All code was written for this project. Libraries used: kaggle-environments (cabt engine), PyTorch, NumPy,
pandas, Matplotlib, Pillow, FFmpeg, python-pptx, python-docx.
"""


DESCR = {
    "README.md": "this file: contents, how to run, link to the GitHub repository",
    "project.ipynb": "demo notebook: dataset statistics, main results, live games of the submitted agent (runs in about 10 s)",
    "project.html": "the notebook already run, with all outputs",
    "data/weights.npz": "weights of the submitted agent (PPO from BC, seed 0, 500k steps) for numpy-only inference",
    "data/expert_sample.jsonl.gz": "300 of the 3,000 expert games, one JSON row per decision (observation, options, choice, result)",
    "data/results/eval.json": "main grid after 1.5M steps: every agent vs random, the expert and head-to-head (500 games each)",
    "data/results/budget_eval.json": "fixed-budget checkpoints (100k/250k/500k) vs random and the expert, per seed",
    "data/results/budget_h2h.json": "head-to-head games between 500k-step checkpoints and BC",
    "data/results/replication.json": "pre-registered replication on seeds 3-5: checkpoint selection and held-out test",
    "data/results/curve_summary.json": "learning-curve win rates averaged over training-step ranges",
    "data/results/steps_to_threshold.json": "training steps each run needed to reach 0.4/0.5/0.6 vs the expert",
    "data/results/diagnostic_end_reasons.json": "how games end, game length and action mix for BC and 1.5M-step PPO",
    "src/REPLICATION_PROTOCOL.md": "checkpoint-selection and test rule, committed before the replication seeds were trained",
    "src/run_all.sh": "end-to-end pipeline: expert data, BC, PPO, evaluation, plots",
    "src/experiments.sh": "the 1.5M-step experiment grid used in the report",
    "src/experiments_budget.sh": "500k-step runs that keep the fixed-budget checkpoints",
    "src/experiments_replication.sh": "fresh seeds 3-5: new BC and PPO to 750k with checkpoints every 50k",
    "src/ptcg/__init__.py": "package marker",
    "src/ptcg/engine.py": "ctypes wrapper for the cabt engine: battles, choices, observations, enums, card database",
    "src/ptcg/obsutil.py": "resolves what each option refers to; damage and Energy estimates",
    "src/ptcg/agents.py": "random agent and the rule-based expert",
    "src/ptcg/collect_expert.py": "expert self-play in parallel workers, writes the gzipped JSON-lines dataset",
    "src/ptcg/encoder.py": "observation to state arrays and one feature row per legal option (plus STOP)",
    "src/ptcg/model.py": "pointer policy network with value head (PyTorch)",
    "src/ptcg/train_bc.py": "behavior cloning with an 80/10/10 split by game",
    "src/ptcg/policy_agent.py": "plays a trained network as an agent; multi-card choices as sub-picks",
    "src/ptcg/ppo.py": "PPO self-play: rollout workers, opponent pool, GAE, optional reward shaping",
    "src/ptcg/matches.py": "balanced parallel matches and 95% Wilson intervals",
    "src/ptcg/evaluate.py": "final evaluation matrix (writes eval.json)",
    "src/ptcg/eval_budget.py": "500-game evaluation of the fixed-budget checkpoints and its figure",
    "src/ptcg/budget_h2h.py": "head-to-heads between 500k-step checkpoints and BC",
    "src/ptcg/replicate.py": "pre-registered checkpoint selection and held-out test",
    "src/ptcg/diagnose_endings.py": "how games end, game length and action mix",
    "src/ptcg/plots.py": "learning curves and result figures",
    "src/ptcg/numpy_policy.py": "numpy re-implementation of the policy for the Kaggle runtime",
    "src/ptcg/export_kaggle.py": "builds the Kaggle submission archive",
    "src/ptcg/video.py": "animated results video",
    "src/ptcg/gameplay_video.py": "records and draws one full game turn by turn (no card names)",
    "src/slides/build_deck.py": "builds the presentation deck",
    "src/slides/build_report.py": "builds the final report from the course template",
    "src/slides/build_project_zip.py": "builds this zip and runs the notebook",
}


def md(s):
    return nbformat.v4.new_markdown_cell(s.strip())


def code(s):
    return nbformat.v4.new_code_cell(s.strip())


CELLS = [
    md(f"""
# {TITLE}

CS 175 final project, Preetam Chamkura (solo). **Code repository: [{REPO}]({REPO})**

This notebook gives a short tour of the project:

1. statistics of the expert dataset (a 300-game sample of the 3,000 games used for training),
2. the main results from the report, recomputed from the saved evaluation files,
3. live games of the submitted agent (PPO from BC, 500k steps) against a random player and the rule-based expert.

Training itself takes hours and is not run here; see the README for the commands. Cards are described by category
and HP only, following the competition rules.
"""),
    code("""
import gzip, json, math, os, sys, time, collections, random
T0 = time.time()
sys.path.insert(0, os.path.abspath("src" if os.path.isdir("src") else ".."))   # project.zip or the GitHub repo
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ptcg.engine import Ctx, Sel, play_game          # first import writes the card database from the engine
from ptcg.agents import RandomAgent, RuleAgent
from ptcg.encoder import encode, subpick_sample
from ptcg.numpy_policy import NumpyPolicy

def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)

def fmt(k, n):
    lo, hi = wilson(k, n)
    return f"{k / n:.3f} [{lo:.3f}, {hi:.3f}]"

pd.set_option("display.width", 140)
print("ready")
"""),
    md("""
## 1. Expert dataset

Each row is one decision: the observation, the list of legal options, the expert's choice and the final result.
The number of legal options changes at every decision, which is why the policy scores a variable-length list of
options instead of using a fixed output layer.
"""),
    code("""
rows = [json.loads(l) for l in gzip.open("data/expert_sample.jsonl.gz", "rt")]
games = collections.Counter(r["game"] for r in rows)
n_opt = np.array([len(r["obs"]["select"]["option"]) for r in rows])

def kind(r):
    s = r["obs"]["select"]; c = s["context"]
    if c == Ctx.MAIN and s["type"] == Sel.MAIN: return "Main-phase turn action"
    if c == Ctx.TO_HAND: return "Search: take a card"
    if c in (Ctx.SETUP_ACTIVE, Ctx.SETUP_BENCH, Ctx.MULLIGAN): return "Setup"
    if c in (Ctx.DISCARD, Ctx.DISCARD_ENERGY): return "Discard"
    if c in (Ctx.SWITCH, Ctx.TO_ACTIVE): return "Choose new Active"
    if c == Ctx.ATTACH_TO: return "Choose a target"
    return "Other"

kinds = collections.Counter(kind(r) for r in rows)
print(f"{len(games)} games, {len(rows):,} decisions, {len(rows) / len(games):.1f} decisions per game")
print(f"legal options per decision: mean {n_opt.mean():.1f}, median {np.median(n_opt):.0f}, max {n_opt.max()}")
print(f"single-option (forced) decisions: {(n_opt == 1).mean():.1%}; 10+ options: {(n_opt >= 10).mean():.1%}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.2))
a1.hist(np.minimum(n_opt, 20), bins=np.arange(0.5, 21.5), color="#2a78d6", rwidth=0.85)
a1.set_xlabel("legal options at the decision (20 = 20 or more)"); a1.set_ylabel("decisions")
a1.set_title("Legal options per decision", loc="left")
k = kinds.most_common()[::-1]
a2.barh([x for x, _ in k], [v / len(rows) for _, v in k], color="#2a78d6")
a2.set_title("Decisions by kind (share)", loc="left")
for ax in (a1, a2):
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
"""),
    md("""
## 2. Main results (from the saved evaluations)

Every matchup was 500 games per seed with seats and the first player balanced exactly; intervals are 95% Wilson
intervals over the pooled games. These tables are computed from `data/results/*.json`, the files written by
`ptcg.eval_budget`, `ptcg.replicate` and `ptcg.evaluate`.

**Fixed training budgets** (3 seeds × 500 games per cell). PPO started from behavior cloning is ahead of PPO from
scratch at every budget, and both decline when training continues to 1.5M steps.
"""),
    code("""
budget = pd.DataFrame(json.load(open("data/results/budget_eval.json")))
grid = pd.DataFrame(json.load(open("data/results/eval.json")))
rows_out = []
for (cfg, b, opp), g in budget.groupby(["config", "budget", "opponent"]):
    rows_out.append((cfg, f"{b // 1000}k", opp, g.wins.sum(), g.n.sum()))
for cfg in ("PPO from BC", "PPO scratch"):
    for opp in ("Rule-based", "Random"):
        g = grid[grid.agent.str.startswith(cfg + " (seed") & (grid.opponent == opp)]
        rows_out.append((cfg, "1.5M", opp, g.wins.sum(), g.n.sum()))
t = pd.DataFrame(rows_out, columns=["config", "budget", "opponent", "wins", "n"])
t["win rate [95% CI]"] = [fmt(w, n) for w, n in zip(t.wins, t.n)]
table = t.pivot_table(index="budget", columns=["opponent", "config"], values="win rate [95% CI]", aggfunc="first")
table = table.reindex(["100k", "250k", "500k", "1.5M"])[["Rule-based", "Random"]]
table
"""),
    code("""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
order = ["100k", "250k", "500k", "1.5M"]
for ax, opp in zip(axes, ["Rule-based", "Random"]):
    for cfg, col in (("PPO from BC", "#2a78d6"), ("PPO scratch", "#eb6834")):
        s = t[(t.config == cfg) & (t.opponent == opp)].set_index("budget").loc[order]
        p = s.wins / s.n
        lo, hi = zip(*[wilson(w, n) for w, n in zip(s.wins, s.n)])
        ax.errorbar(range(4), p, yerr=[p - np.array(lo), np.array(hi) - p], marker="o", color=col, label=cfg, capsize=3)
    ax.axhline(0.522 if opp == "Rule-based" else 0.954, ls=":", color="gray",
               label="expert vs itself (0.52)" if opp == "Rule-based" else "expert vs random (0.954)")
    ax.set_xticks(range(4), order); ax.set_xlabel("training steps")
    ax.set_title(f"Win rate vs {opp.lower()} agent", loc="left"); ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, fontsize=8); plt.tight_layout(); plt.show()
"""),
    md("""
**Pre-registered replication on fresh seeds 3–5.** The checkpoint rule was committed to the repository before these
seeds were trained; the chosen checkpoint of each seed was then tested on 500 new games per opponent.
"""),
    code("""
rep = json.load(open("data/results/replication.json"))
r = pd.DataFrame([x for x in rep["test"] if x["rule"] == "selected"])
r["win rate [95% CI]"] = [fmt(w, n) for w, n in zip(r.wins, r.n)]
print(r.pivot_table(index=["seed", "step"], columns="opponent", values="win rate [95% CI]", aggfunc="first").to_string())
for opp in ("Rule-based", "Random"):
    g = r[r.opponent == opp]
    print(f"pooled vs {opp}: {fmt(g.wins.sum(), g.n.sum())}")
"""),
    md("""
## 3. The submitted agent, live

The agent below is the one submitted to Kaggle: PPO from BC at 500k steps, run with numpy only (no PyTorch). It plays
games against a random player and against the rule-based expert, half of them going first. With this few games the
intervals are wide; the report's numbers use 500 to 3,000 games per matchup.
"""),
    code("""
class SubmittedAgent:
    \"\"\"Greedy numpy policy; multi-card choices are made one pick at a time with a STOP option.\"\"\"
    def __init__(self, path):
        self.pi = NumpyPolicy(np.load(path))
    def act(self, obs):
        s = obs["select"]; n = len(s["option"]); enc = encode(obs); sel = []
        while True:
            smp = subpick_sample(enc, sel, s["minCount"], s["maxCount"])
            cand = np.flatnonzero(smp["mask"])
            a = int(cand[0]) if len(cand) == 1 else self.pi.argmax(smp)
            if a == n: break
            sel.append(a)
            if len(sel) >= min(s["maxCount"], n): break
        return sel

def match(agent, opponent, n_games):
    wins, decisions = 0, 0
    for g in range(n_games):
        seat, first = g % 2, (g // 2) % 2          # balanced seats and first player
        seats = [None, None]; seats[seat], seats[1 - seat] = agent, opponent
        res, d = play_game(seats, first_player=first)
        wins += res == seat; decisions += d
    return wins, decisions / n_games

agent = SubmittedAgent("data/weights.npz")
for name, opp, n in (("random player", RandomAgent(random.Random(1)), 100), ("rule-based expert", RuleAgent(random.Random(2)), 200)):
    t1 = time.time(); w, d = match(agent, opp, n)
    print(f"vs {name:17s}: won {w}/{n} = {fmt(w, n)}   ({d:.0f} decisions per game, {time.time() - t1:.1f} s)")
print("report (500 games each): 0.966 vs random, 0.608 vs the expert")
"""),
    code("""
print(f"notebook ran in {time.time() - T0:.1f} s")
"""),
]


def build():
    shutil.rmtree(STAGE, ignore_errors=True)
    os.makedirs(f"{STAGE}/data/results")
    os.makedirs(f"{STAGE}/src/ptcg")
    os.makedirs(f"{STAGE}/src/slides")
    for f in glob.glob("ptcg/*.py"):
        shutil.copy(f, f"{STAGE}/src/ptcg/")
    for f in glob.glob("slides/*.py"):
        shutil.copy(f, f"{STAGE}/src/slides/")
    for f in glob.glob("*.sh") + ["REPLICATION_PROTOCOL.md"]:
        shutil.copy(f, f"{STAGE}/src/")
    for f in glob.glob("results/*.json"):
        shutil.copy(f, f"{STAGE}/data/results/")
    # network weights only: the export also stores a per-card feature table ("static"), which is engine card
    # data and is rebuilt from the engine at run time anyway, so it is left out of anything published
    w = np.load("submission/weights.npz")
    np.savez_compressed(f"{STAGE}/data/weights.npz", **{k: w[k] for k in w.files if k != "static"})
    shutil.copy("data/expert/expert_00.jsonl.gz", f"{STAGE}/data/expert_sample.jsonl.gz")
    with open(f"{STAGE}/README.md", "w") as f:
        f.write(README)  # placeholder until the file list is known

    nb = nbformat.v4.new_notebook(cells=CELLS)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    t = time.time()
    NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": STAGE}}).execute()
    print(f"notebook executed in {time.time() - t:.1f} s")
    nbformat.write(nb, f"{STAGE}/project.ipynb")
    html, _ = HTMLExporter().from_notebook_node(nb)
    with open(f"{STAGE}/project.html", "w") as f:
        f.write(html)

    files = sorted(os.path.relpath(os.path.join(r, n), STAGE) for r, _, ns in os.walk(STAGE) for n in ns
                   if not any(x in os.path.join(r, n) for x in SKIP))
    missing = [f for f in files if f not in DESCR]
    assert not missing, f"no README line for {missing}"
    with open(f"{STAGE}/README.md", "w") as f:
        f.write(README.replace("{TITLE}", TITLE).replace("{REPO}", REPO).replace(
            "{FILES}", "\n".join(f"- `{x}`: {DESCR[x]}" for x in files)))

    if os.path.exists(OUT):
        os.remove(OUT)
    skip = SKIP
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(STAGE):
            for name in sorted(files):
                p = os.path.join(root, name)
                if any(s in p + ("/" if os.path.isdir(p) else "") for s in skip):
                    continue
                z.write(p, os.path.join("project", os.path.relpath(p, STAGE)))
    print("wrote", OUT, f"{os.path.getsize(OUT) / 1e6:.2f} MB")

    # the same executed notebook and its data, committed to the repository under notebook/
    shutil.rmtree("notebook/data", ignore_errors=True)
    os.makedirs("notebook", exist_ok=True)
    for name in ("project.ipynb", "project.html"):
        shutil.copy(f"{STAGE}/{name}", f"notebook/{name}")
    shutil.copytree(f"{STAGE}/data", "notebook/data")
    print("copied the notebook and its data to notebook/")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.exit(build())
