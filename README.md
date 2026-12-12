# Learning to Play the Pokémon TCG with Imitation Learning and Self-Play RL

CS 175 project (Preetam Chamkura). Agents for the Pokémon Trading Card Game in
**cabt**, the official Kaggle simulator, comparing:

| Agent | What it is |
|---|---|
| Random | uniform over legal options |
| Rule-based | hand-written greedy expert for the sample deck (`ptcg/agents.py`) |
| BC | pointer policy trained by behavior cloning on the expert's games |
| PPO from scratch | clipped PPO + GAE self-play, random init |
| PPO from BC | same PPO, initialized from the BC network |
| PPO + shaping (stretch) | PPO from scratch with potential-based prize-difference shaping |

The question: does starting from imitation make self-play RL more
sample-efficient in a game with hidden information and a variable action set?
Results are in [REPORT.md](REPORT.md).

## Layout

```
ptcg/
  engine.py         ctypes wrapper over the cabt native engine (many battles per process), enums, card DB
  obsutil.py        resolve option references, damage estimates
  agents.py         RandomAgent, RuleAgent (expert)
  encoder.py        observation -> state arrays + one feature row per legal option (+ STOP row)
  model.py          PointerPolicy: state encoder h, option encoder o_i, logit = MLP([h, o_i, h*o_i]), value head
  policy_agent.py   plays with the network; multi-card selections as sub-picks with a STOP option
  collect_expert.py expert self-play data -> data/expert/*.jsonl.gz
  train_bc.py       behavior cloning (80/10/10 split by game)
  ppo.py            PPO self-play trainer (opponent pool of past snapshots + rule-based agent)
  matches.py        parallel match harness, balanced first/second, Wilson 95% CIs
  evaluate.py       final evaluation matrix
  eval_budget.py    500-game evaluation of the 100k/250k/500k checkpoints + figure
  replicate.py      pre-registered fresh-seed replication: checkpoint selection, held-out test, figure
  video.py          animated results video for presentations (output in presentation/, not committed)
  gameplay_video.py one full game of the agent vs the expert, drawn turn by turn without card names
  budget_h2h.py     head-to-heads between 500k-step checkpoints and BC
  diagnose_endings.py  how games end (prizes / no Active / deck-out), game length, action mix
  plots.py          figures
  numpy_policy.py   numpy inference (Kaggle runtime)
  export_kaggle.py  build a Kaggle submission folder
run_all.sh          sequential end-to-end pipeline
experiments.sh      the experiment grid used for the report (two parallel streams)
experiments_budget.sh  supplementary 500k-step runs that keep fixed-budget checkpoints
experiments_replication.sh  fresh seeds 3-5: new BC + PPO to 750k, checkpoints every 50k
REPLICATION_PROTOCOL.md     selection/test rule, committed before those runs were trained
REPORT.md           results, figures and discussion
slides/build_deck.py  final-presentation deck (.pptx for Google Slides; output in presentation/deck/)
slides/build_report.py  final report from the course Word template (output in presentation/report/)
slides/build_project_zip.py  project.zip for the course submission: README, demo notebook + HTML, data sample, src/
notebook/project.ipynb  demo notebook, already run: dataset statistics, main results, live games of the submitted agent
notebook/project.html   the same notebook as a web page
notebook/data/          what the notebook reads: the submitted agent's weights, 300 expert games, result tables
```

## Demo notebook

[`notebook/project.ipynb`](notebook/project.ipynb) is saved with all its outputs, so it can be read on
GitHub without running it ([`notebook/project.html`](notebook/project.html) is the same page as HTML).
To run it (about 10 seconds, no GPU or PyTorch needed):

```bash
pip install kaggle-environments==1.33.3 numpy pandas matplotlib jupyter
cd notebook && jupyter notebook project.ipynb
```

`notebook/data/` holds the submitted agent's network weights (PPO from BC, seed 0, 500k steps), a 300-game
sample of the expert dataset (one JSON row per decision: observation, legal options, the expert's choice,
the result) and copies of the result tables. The weights leave out the per-card feature table; like the
card database, it is rebuilt from the engine on first import.

## Setup

```bash
python3 -m venv --system-site-packages .venv   # reuses an existing PyTorch install
.venv/bin/pip install kaggle-environments==1.33.3 matplotlib
```

The engine's card and attack data are read from the native library on first
import and cached in `ptcg/data/` (git-ignored: the engine and card data are
used under the competition rules and are not redistributed).

## Reproduce

```bash
export PYTHONPATH=.
.venv/bin/python -m ptcg.collect_expert --games 3000 --out data/expert
for s in 0 1 2; do .venv/bin/python -m ptcg.train_bc --seed $s --out runs/bc; done
./experiments.sh                                    # PPO grid, ~2.5 h on an M3 Pro
.venv/bin/python -m ptcg.evaluate --games 500 --out results
.venv/bin/python -m ptcg.plots
./experiments_budget.sh                             # fixed-budget checkpoints, ~45 min
.venv/bin/python -m ptcg.eval_budget --runs runs/budget --results results
./experiments_replication.sh                        # fresh seeds 3-5, ~50 min
.venv/bin/python -m ptcg.replicate --runs runs/replication --results results
.venv/bin/python -m ptcg.budget_h2h
```

Or run `./run_all.sh` for a sequential version.

## Kaggle submission

```bash
.venv/bin/python -m ptcg.export_kaggle runs/budget/ppo_bc_s0/ckpt_500k.pt --out submission
tar -czf submission.tar.gz -C submission .
```

`submission/main.py` exposes `agent(obs, config)`; it returns the sample deck
when `obs["select"]` is `None` and otherwise plays greedily with numpy-only
inference (no PyTorch needed at run time). The recommended checkpoint is
PPO from BC after 500k steps (seed 0): it wins 0.61 against the rule-based
agent and 0.97 against random over 500 games each (REPORT.md §3.4).
`submission/` contains the engine's card data, so it is git-ignored and must
not be pushed to a public repository.

## Design notes

* **Action space.** Every option the engine lists is embedded and scored
  against the state; softmax runs over legal options only. Selections of
  several cards (`maxCount > 1`) become a sequence of sub-picks; a STOP row
  ends the selection once `minCount` is reached. Sub-picks with one legal
  choice are taken automatically and not trained on.
* **Who goes first.** The harness answers the engine's "go first?" question so
  each matchup is exactly half first / half second. Agents never learn it.
* **PPO defaults.** lr 1e-4, entropy 0.001, and the rule-based agent as the
  opponent in half the rollout games (the rest come from a pool of past
  snapshots). The first grid used lr 3e-4, entropy 0.01 and 20% rule games,
  and it collapsed; REPORT.md §3.6 describes the retuning.
* **Seeds.** Seeds control network init, sampling and the opponent schedule;
  the engine's shuffles and coin flips cannot be seeded.
