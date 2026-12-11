# Learning to Play the Pokémon TCG with Imitation Learning and Self-Play RL — Results

CS 175 project, Preetam Chamkura. All numbers come from the code in this
repository. Every win rate is a count over complete games, half going first and
half going second, reported with a 95% Wilson score interval.

## TL;DR

* **The pipeline works end to end.** The pieces are:
  * a cabt engine wrapper that runs many battles per process;
  * a rule-based expert;
  * 3,000 expert games (140k decisions);
  * a 721k-parameter pointer network;
  * behavior cloning (BC);
  * PPO self-play;
  * an evaluation harness;
  * a Kaggle-ready numpy agent.
* **BC reproduces the expert's strength.** Each BC seed was tested over 500
  games against each opponent. Against the rule-based expert (the mirror
  match) BC wins **0.495** (pooled 95% CI [0.469, 0.520]); the expert against
  itself wins 0.522. Against random, BC wins 0.942 and the expert 0.954. Test
  accuracy: equivalent-action **0.954**, exact-option 0.651.
* **Starting PPO from BC helps at every training budget.** These numbers
  come from 3 seeds, with 500 games per checkpoint per opponent:

  | budget | PPO from BC vs rule | scratch PPO vs rule |
  |---|---|---|
  | 100k steps | **0.562** [0.537, 0.587] | 0.470 [0.445, 0.495] |
  | 500k steps | **0.607** [0.582, 0.632] | 0.530 [0.505, 0.555] |

  * At 500k steps, every BC-init seed lies between 0.598 and 0.616.
  * The same checkpoints still win **0.967** against random.
  * They beat their own BC starting point head-to-head **0.631** [0.606,
    0.655].
  * They beat scratch PPO at the same budget **0.545** [0.519, 0.570].
* **The gain over the expert replicates on fresh seeds, but it is smaller.**
  I wrote down a checkpoint-selection rule before training three new seeds
  (new BC models and new PPO runs, §3.7). The selected checkpoints win
  **0.578** [0.553, 0.603] against the expert and 0.580 against their own BC
  models on 1,500 held-out games. The 500k rule on its own gives 0.546
  [0.521, 0.571]. Over all six seeds, PPO from BC stopped at 500k wins
  **0.577** [0.559, 0.594], so 0.607 from seeds 0–2 was on the high side.
* **Training longer hurts.** The main grid ran to 1.5M steps, and its final
  weights fall back to 0.49 (BC-init) and 0.47 (scratch) against the rule
  agent. Against random they drop to 0.86 and 0.78. Late in training the
  policies learn to drag games out (more END and ABILITY actions, fewer
  attacks). That is harmless against the opponents they train with, but
  against random it costs deck-out losses (§3.5).
* **Prize-difference shaping (stretch goal) gave no measurable benefit.** It
  was run from scratch with 2 seeds.

## 1. Setup

| | |
|---|---|
| Simulator | cabt (`kaggle-environments` 1.33.3), native engine driven through ctypes |
| Deck | the official sample deck shipped with cabt (10 Pokémon, 17 Trainers, 33 basic Energy), mirror match |
| Hardware | one Apple M3 Pro laptop (11 CPU cores; PPO updates on MPS, rollouts on CPU workers) |
| Evaluation | greedy (argmax) policies, 500 games per matchup, seats and who goes first balanced |

**Who goes first.** The engine asks the coin-flip winner whether to go first.
The harness answers that question, so every matchup is exactly half first and
half second. Agents never see this decision. Going first matters a lot in this
deck: in the rule-based mirror the first player wins 0.67 and the second
player 0.37.

## 2. Method

### 2.1 Expert data

`RuleAgent` (`ptcg/agents.py`) is a greedy, priority-based player written for
the sample deck:

* evolve > play Basics > search cards > draw supporters > attach energy > attack;
* KO-aware attack choice, using damage estimates that include weakness and
  resistance;
* heuristics for each sub-selection (which card to discard, search for or
  target).

It wins 95% against random.

Two rule agents played **3,000 games** against each other
(`ptcg/collect_expert.py`). That gives **140,254 recorded decisions** as
(observation, legal options, chosen option(s), final result). The split is
80/10/10 **by game** (2,400 / 300 / 300 games; 111,593 / 13,988 / 14,388
decisions), so no game appears in two splits.

### 2.2 Observation encoder and pointer policy

The encoder (`ptcg/encoder.py`) produces two things:

* **State.** It has these parts:
  * 86 global features (turn, phase, the selection type and context, prize
    and deck counts, energy-attached flags, and so on);
  * 12 Pokémon slots, each with a card id plus 30 slot features (HP, damage,
    attached energy by type, tool, status, and so on);
  * the hand, both discard piles, and the cards revealed by the current
    selection, all as sets of card ids.

  Each card is represented by a learned 32-d embedding concatenated with 43
  static card features (type, HP, attack costs and damage, and so on).
* **Options.** Each legal option gets a 112-d feature row: option type, the
  area and position it refers to, the referenced card's static features, and
  attack, energy and target information. It also carries up to two card ids
  and an attack id, which use the same embeddings.

The model (`ptcg/model.py`, **721,090 parameters**; the proposal targeted
~0.5M) works as follows:

* It builds the state vector `h` (256-d) and an embedding `oᵢ` for each
  option.
* It scores each option with `logitᵢ = MLP([h, oᵢ, h ⊙ oᵢ])`.
* Softmax runs over **legal options only**; illegal slots are masked to −1e9.
* A separate value head predicts the game result in [−1, 1].

**Multi-card selections.** For `maxCount > 1`, the selection is turned into a
sequence of sub-picks. Each sub-pick sees what is already chosen (as a
feature), already-chosen options are masked, and a STOP row becomes legal once
`minCount` is met. Sub-picks with only one legal choice are taken
automatically and excluded from training.

### 2.3 Behavior cloning

* Cross-entropy on the expert's choice, plus 0.5 × MSE between the value head
  and the final result.
* AdamW (lr 1e-3, weight decay 1e-4), cosine schedule, 20 epochs, batch 512.
* Keep the epoch with the best validation loss.
* 3 seeds.

### 2.4 PPO self-play

* Clipped PPO with GAE: γ = 0.995, λ = 0.95, clip 0.2.
* Each iteration collects 8,192 learner decisions; then 4 epochs of minibatch
  1,024.
* Adam, lr 1e-4, entropy coefficient 0.001, value coefficient 0.5, gradient
  clipping at 0.5.
* Reward is sparse: ±1 at the end of the game.
* **Opponents.** Each rollout task picks its opponent:
  * with probability **0.5**, the rule-based agent;
  * otherwise, a uniformly chosen policy from a pool of the last 10 learner
    snapshots (one snapshot every 5 iterations) plus the current weights.
    Pool opponents sample from their policy rather than playing greedily.
* **Shaping (stretch goal).** The potential is Φ(s) = (opponent prizes left −
  my prizes left) / 6, with Φ(terminal) = 0. The shaping reward is
  0.5 · (γΦ(s′) − Φ(s)) (Ng et al., 1999), so the optimal policy is unchanged.
* **Learning curves.** During training, the greedy policy plays 200 games
  against the rule agent and 100 against random at a dense early schedule
  (0, 10k, 20k, 30k, 40k, 60k, 80k, 100k, 150k, 200k, 300k), then every 150k.
* Each run is 1.5M learner decisions (~50k games) and takes ~25 min with 5
  rollout workers.

## 3. Results

### 3.1 Behavior cloning

![BC training](results/bc_training.png)

| seed | best epoch | test loss | exact-option acc. | equivalent-action acc. | main-phase acc. |
|---|---|---|---|---|---|
| 0 | 8 | 0.663 | 0.648 | 0.950 | 0.769 |
| 1 | 12 | 0.657 | 0.654 | 0.958 | 0.774 |
| 2 | 8 | 0.662 | 0.651 | 0.953 | 0.770 |

* **Exact-option accuracy is low by construction.** The expert breaks ties
  randomly between options that are identical in practice (for example, two
  copies of the same basic Energy in hand).
* **Equivalent-action accuracy** counts a prediction as correct when the
  chosen option has the same features and card ids as the expert's. It is the
  meaningful number: 95–96%.
* **Main-phase accuracy** is exact-match accuracy on the free-choice turn
  decisions only.

### 3.2 Final evaluation (500 games per matchup, final 1.5M-step weights)

![Final win rates](results/final_win_rates.png)

Pooled over seeds (3 seeds = 1,500 games; shaping has 2 seeds = 1,000 games).
"± sd" is the standard deviation across seeds.

| Agent | vs Random | vs Rule-based |
|---|---|---|
| Random | 0.472 [0.429, 0.516] | 0.048 [0.032, 0.070] |
| Rule-based (expert) | 0.954 [0.932, 0.969] | 0.522 [0.478, 0.565] |
| BC | **0.942** [0.929, 0.953] ± 0.011 | 0.495 [0.469, 0.520] ± 0.033 |
| PPO from scratch | 0.781 [0.760, 0.802] ± 0.062 | 0.465 [0.440, 0.490] ± 0.084 |
| PPO from BC | 0.857 [0.838, 0.873] ± 0.032 | 0.492 [0.467, 0.517] ± 0.069 |
| PPO scratch + shaping | 0.755 [0.727, 0.781] ± 0.112 | 0.486 [0.455, 0.517] ± 0.017 |

Head-to-head (same seed, 500 games per pair, pooled):

| A vs B | A's win rate |
|---|---|
| PPO from BC vs PPO scratch | **0.561** [0.535, 0.586] |
| PPO from BC vs BC | 0.507 [0.481, 0.532] |
| PPO scratch vs BC | 0.467 [0.442, 0.492] |
| PPO scratch + shaping vs PPO scratch | 0.490 [0.459, 0.521] |
| PPO scratch + shaping vs PPO from BC | 0.439 [0.409, 0.470] |
| PPO scratch + shaping vs BC | 0.439 [0.409, 0.470] |

Per-seed values are in `results/eval.json` and `results/eval.log`. The best
single agent against the rule-based expert is PPO from BC, seed 0: **0.560**
[0.516, 0.603]. Seed 1 of the same configuration reached only 0.422, so the
spread between seeds is as large as the gap between configurations.

### 3.3 Learning curves

![Learning curves](results/learning_curves.png)

Thin lines are individual seeds. Thick lines are seed means, and the band is
the mean Wilson interval of the 200-game (vs rule) or 100-game (vs random)
evaluations. The x-axis is on a square-root scale so the first 100k steps are
readable.

Mean win rate against the rule-based agent within each step window, averaged
over all evaluations in the window and then over seeds
(`results/curve_summary.json`):

| | ≤100k | 100k–500k | 500k–1M | ≥1M |
|---|---|---|---|---|
| PPO from BC (3 seeds) | **0.515** | **0.560** | **0.561** | **0.549** |
| PPO scratch (3 seeds) | 0.421 | 0.503 | 0.512 | 0.455 |
| PPO scratch + shaping (2 seeds) | 0.438 | 0.510 | 0.510 | 0.476 |

The same windows against random:

| | ≤100k | 100k–500k | 500k–1M | ≥1M |
|---|---|---|---|---|
| PPO from BC | 0.965 | 0.969 | 0.933 | 0.882 |
| PPO scratch | 0.926 | 0.947 | 0.778 | 0.738 |
| PPO scratch + shaping | 0.908 | 0.949 | 0.770 | 0.826 |

Steps until the first evaluation at or above a threshold against the rule
agent (`results/steps_to_threshold.json`; one 200-game evaluation, so noisy):

| threshold | PPO from BC | PPO scratch | PPO scratch + shaping |
|---|---|---|---|
| 0.40 | 0 / 0 / 0 (BC start) | 24k / 30k / 31k | 32k / 15k |
| 0.50 | 64k / 0 / 15k | 155k / 104k / 204k | 63k / 104k |
| 0.60 | 156k / 457k / never | never | never |

**Reading the curves:**

1. **Scratch PPO learns fast at first.** The first evaluation is ≈0.0 against
   both opponents, because a randomly initialized network played greedily
   repeats one poor line every game. It reaches ~0.9 against random by 25k
   steps and ~0.45 against the rule agent by 50k. It reaches parity with the
   expert (0.5) only after 100–200k steps, and stays near it (0.50–0.53).
2. **BC initialization starts at parity and climbs to ~0.56–0.60 against the
   rule agent** by 150–500k steps. Scratch training does not close this gap
   within 1.5M steps. §3.4 confirms it with larger evaluations.
3. **Every configuration drifts after ~500k steps.** Win rate against the rule
   agent sags slightly, and win rate against random falls sharply, most of all
   for the scratch runs. Section 3.5 explains why.
4. **Shaping** is indistinguishable from scratch PPO, given 2 seeds and these
   interval widths.

### 3.4 Fixed-budget checkpoints

The main grid kept only the 1.5M-step weights. The curves suggested that
earlier weights were stronger, but each curve point is a single 200-game
evaluation chosen after the fact, which overstates the peak. So I trained 3
fresh seeds of each configuration again, to 500k steps
(`experiments_budget.sh`). These runs save checkpoints at **100k, 250k and
500k** steps, budgets fixed before looking at any result. Each checkpoint
played 500 games against each opponent (`ptcg/eval_budget.py`).

![Fixed-budget win rates](results/budget_win_rates.png)

Pooled over 3 seeds (1,500 games per cell), with per-seed values in brackets
(seeds 0 / 1 / 2):

| budget | PPO from BC vs rule | PPO from BC vs random | scratch vs rule | scratch vs random |
|---|---|---|---|---|
| 0 (initialization) | 0.495 (= BC) | 0.942 (= BC) | ≈0.0 | ≈0.0 |
| 100k | **0.562** [0.537, 0.587] (0.57 / 0.58 / 0.54) | 0.971 | 0.470 [0.445, 0.495] (0.49 / 0.45 / 0.48) | 0.933 |
| 250k | **0.578** [0.553, 0.603] (0.60 / 0.55 / 0.59) | 0.968 | 0.507 [0.482, 0.533] (0.50 / 0.49 / 0.53) | 0.943 |
| 500k | **0.607** [0.582, 0.632] (0.61 / 0.60 / 0.62) | 0.967 | 0.530 [0.505, 0.555] (0.55 / 0.54 / 0.51) | 0.947 |
| 1.5M (main grid, §3.2) | 0.492 [0.467, 0.517] | 0.857 | 0.465 [0.440, 0.490] | 0.781 |

Head-to-head at 500k (same seed, 500 games per pair, pooled over 3 seeds;
`ptcg/budget_h2h.py`, `results/budget_h2h.json`):

| A vs B | A's win rate | per seed |
|---|---|---|
| PPO from BC 500k vs BC | **0.631** [0.606, 0.655] | 0.65 / 0.62 / 0.62 |
| PPO scratch 500k vs BC | 0.581 [0.556, 0.606] | 0.62 / 0.56 / 0.56 |
| PPO from BC 500k vs PPO scratch 500k | 0.545 [0.519, 0.570] | 0.52 / 0.59 / 0.53 |

What these runs show:

* **BC initialization gives a lasting advantage, not only a head start.** At
  every fixed budget, PPO from BC is 7–9 points ahead of scratch PPO against
  the rule agent. It is also ahead against random, and it beats scratch
  head-to-head. Scratch PPO needs ~500k steps to reach the level BC-init PPO
  has at 0–100k steps. This answers the project's question:
  imitation-then-RL is more sample-efficient than RL alone here.
* **RL improves on imitation.** By 500k steps, PPO from BC is clearly above
  both reference lines:
  * 0.607 against the expert, while BC wins 0.495 and the expert's own mirror
    0.522;
  * 0.631 head-to-head against its BC starting point.

  It does this without losing robustness against random (0.967 vs 0.942).
* **Fixed-budget runs are reproducible.** The three seeds at each budget fall
  within a few points of each other. At 1.5M steps the spread is much larger
  (0.42–0.56 for BC-init), which points to late-training drift rather than
  noise (§3.5). The fresh seeds in §3.7 spread more at 500k (0.50–0.58), so
  this agreement among seeds 0–2 was partly luck.
* The 1.5M points come from different training runs than the 100k–500k
  points. Their consistency with the main-grid learning curves (which peak
  around 0.5M) suggests the drop is a property of longer training, not of
  these particular runs.

### 3.5 What goes wrong late in training

`ptcg/diagnose_endings.py` played 100 games with each of three greedy policies
and recorded how each game ended (`results/diagnostic_end_reasons.json`).
"Active KOs" means the opponent was left with no Active Pokémon.

| policy vs Random | avg. turns | wins by prizes / by Active KOs | losses by deck-out | END share | ABILITY share | ATTACK share |
|---|---|---|---|---|---|---|
| BC (seed 0) | 7.7 | 1 / 89 | 0 | 0.05 | 0.02 | 0.24 |
| PPO from BC (seed 0), 1.5M | 20.3 | 13 / 72 | 8 | 0.18 | 0.15 | 0.14 |
| PPO scratch (seed 2), 1.5M | 25.1 | 20 / 53 | 6 | 0.19 | 0.21 | 0.12 |

The share columns are fractions of the learner's main-phase actions.

Against the rule agent the same policies play normal-length games (9.5 turns)
with an action mix close to BC's. Against random, the late PPO policies:

* play long, passive games;
* spend many more actions on END and ABILITY;
* attack half as often as BC;
* lose 6–8% of games by running out of cards.

The mechanism is opponent overfitting. Every PPO game is against either the
rule agent (50%) or a recent snapshot of the learner itself. Neither opponent
leaves the board in the states random play creates. With γ = 0.995 and a
sparse ±1 reward, nothing pushes the agent to close out a game quickly once
the outcome looks safe. Draw-and-pass lines that are harmless against an
aggressive opponent then turn into deck-outs. Training games show the same trend: learner decisions per game rose from 21
in the first 20 iterations to 35 in the last 20 (scratch seed 0), and from 24
to 36 (BC-init seed 0), with an unchanged opponent mix.

Possible fixes, not tried for lack of time:

* add random and BC policies to the opponent pool;
* use a small per-turn cost or a lower γ;
* early-stop on a held-out opponent mix.

### 3.6 Stabilizing PPO (what was tuned, and on what)

The first grid used common defaults: lr 3e-4, entropy coefficient 0.01, and
rule-agent probability 0.2. Both runs collapsed (`runs/_aborted_v1/`):

* BC-init PPO fell from 0.55 against the rule agent at 150k steps to 0.31 at
  750k.
* Scratch PPO fell from 0.50 to 0.35.
* Policy entropy rose throughout instead of falling, and the policy ENDed
  turns about 2.5× as often as BC.

I compared two settings on **BC-init seed 0** for 450k steps
(`runs/_tuning/`), both with lr 1e-4 and entropy 0.001:

* **A:** rule-agent probability 0.2 → 0.585 against the rule agent at 456k;
* **B:** rule-agent probability 0.5 → 0.610 at 456k.

B became the default for every run in the final grid. Two caveats:

* **The tuning used a BC-initialized run**, and seed 0 of it. That could
  slightly favor the BC-init configuration. Seed 0 is also the best BC-init
  seed in the final evaluation.
* **The rule-agent fraction directly sets how much of the training
  distribution is the evaluation opponent.** p = 0.5 helps the "vs rule"
  number and probably contributes to the drop against random.

### 3.7 Replication on fresh seeds (pre-registered)

The 500k result above has a weakness: running the budget experiment at all was
prompted by the main-grid curves (§5). To check it without that choice, I
wrote [REPLICATION_PROTOCOL.md](REPLICATION_PROTOCOL.md) and pushed it to
GitHub **before** training anything for it:

* **Seeds 3, 4 and 5**, never used before. Each seed gets a new BC model and a
  BC-initialized PPO run to 750k steps, with the default settings and no code
  changes.
* **Candidates:** the BC model plus checkpoints every 50k steps (16 per seed).
* **Selection:** each candidate plays 200 games against the rule agent. The
  best one per seed is kept; ties go to the earlier checkpoint.
* **Test:** the kept checkpoint plays 500 new games each against the rule
  agent (primary), random and its own BC model. Separately, the 500k
  checkpoint plays 500 games against the rule agent, which tests the "stop at
  500k" rule with no selection.

Commands: `./experiments_replication.sh`, then `python -m ptcg.replicate`.
Results are in `results/replication.json` and `results/replication.log`.

![Replication](results/replication.png)

New BC models: test equivalent-action accuracy 0.955–0.958, in line with
seeds 0–2. In the 200 selection games against the rule agent they score
0.465 / 0.470 / 0.530.

| seed | selected | selection score (biased) | test vs rule | test vs random | test vs own BC | 500k vs rule |
|---|---|---|---|---|---|---|
| 3 | 750k | 0.615 | 0.568 [0.524, 0.611] | 0.960 | 0.598 | 0.556 |
| 4 | 600k | 0.625 | 0.598 [0.554, 0.640] | 0.970 | 0.602 | 0.578 |
| 5 | 450k | 0.600 | 0.568 [0.524, 0.611] | 0.938 | 0.540 | 0.504 |
| **pooled** (1,500 games) | | | **0.578** [0.553, 0.603] | **0.956** [0.944, 0.965] | **0.580** [0.555, 0.605] | **0.546** [0.521, 0.571] |

What this shows:

* **The primary outcome replicates.** The pooled lower bound (0.553) is
  above 0.50, so PPO from BC with early stopping beats the expert on seeds
  and games not used to choose anything. It also beats its own BC starting
  point (0.580) and stays strong against random (0.956).
* **The effect is smaller than the seeds 0–2 estimate.** 0.607 lies just
  above this run's interval. The 500k rule alone gives 0.546; on seed 5 it
  is a coin flip (0.504). Pooling the 500k checkpoints over all six seeds
  gives **0.577** [0.559, 0.594] (3,000 games). That is the best single
  estimate of what this method achieves.
* **Selection scores are optimistic, as expected.** The selected checkpoints
  scored 0.600–0.625 in selection but 0.568–0.598 on new games, a drop of
  2–5 points. Early stopping based on 200 games is noisy. More selection
  games, or averaging nearby checkpoints, would choose more reliably.
* **Within 750k steps there is no collapse for seeds 3 and 4.** Seed 5 dips
  below 0.5 at 550k–600k and again at 750k. This fits the larger spread
  across seeds that §3.5 describes for longer training.

## 4. Deviations from the proposal

| Proposal | What was done | Why |
|---|---|---|
| one official sample deck | the sample deck that ships with cabt  | it is the only official deck list available in the environment |
| "the rule-based agent" | a rule agent written for this deck | no rule agent ships with cabt for this deck |
| ~0.5M-parameter pointer network | 721k parameters | the card-embedding table and option encoder; size was not tuned |
| BC trains the policy | BC also trains the value head (0.5 × MSE to the result) | gives PPO a sensible value function at initialization |
| PPO hyperparameters fixed in advance | retuned after the first grid collapsed (§3.6) | stability |
| self-play vs past versions and the rule agent | as proposed, with the rule agent in 50% of games | from tuning |
| 2 seeds (3 if time) | 3 seeds for BC, scratch PPO and BC-init PPO; 2 for shaping | time |
| ≥200 games per matchup, up to 500 for the final comparison | 200 (curves), 500 (final and budget evaluations) | as proposed |
| shaping as a stretch goal | potential-based prize shaping, from scratch, 2 seeds | as proposed |

Who goes first is decided by the harness rather than learned (§1). The engine
handles shuffles and coin flips internally and cannot be seeded, so seeds
control only network initialization, sampling and the opponent schedule.

## 5. Limitations

* **One deck, mirror match only.** Nothing here measures generalization to
  other decks or matchups.
* **The expert is weak and so is the opponent set.** Against random, the
  expert still loses ~5% of games. The deck has only 6 Basic Pokémon, and
  most games end because one side has no Active Pokémon left, so opening
  hands decide many games. The
  ceiling against the rule agent is also limited by how much the deck's draw
  variance decides games: going first alone is worth +30 points in the mirror.
* **Seed variance is large.** It is comparable to the effects being measured:
  the seed SD of the final win rate against the rule agent is 0.07–0.08.
  Three seeds can detect the BC-init vs scratch gap, but not smaller effects
  such as shaping.
* **Tuning was done on one BC-init seed** (§3.6).
* **The fixed-budget experiment came after seeing the main grid.** Its
  budgets (100k / 250k / 500k) were fixed before those runs were evaluated,
  but running it at all was prompted by the main-grid curves. The 500k
  result should be read as "stop around 0.5M steps", not as a tuned optimum.
  The pre-registered replication on fresh seeds (§3.7) addresses this: the
  gain holds, but it is smaller (0.578 with early stopping; 0.577 for 500k
  over six seeds).
* **Evaluation is greedy**, while training rollouts sample. A stochastic
  evaluation might rank the agents differently.
* **No hidden-information modeling.** The network sees only the current
  observation (no history or memory), so it cannot track which cards the
  opponent has revealed over time.

## 6. Conclusion

* **Imitation is a strong starting point.** A pointer network trained by
  behavior cloning on 3,000 expert games already matches the expert: 0.495 in
  the mirror match and 0.94 against random.
* **Self-play PPO improves on it.** Starting from BC, PPO raises the win rate
  against the expert to about **0.58** within 0.5M steps. That is 0.577 over
  six seeds at 500k, and 0.578 on a pre-registered fresh-seed test with early
  stopping. It also beats the BC policy head-to-head (0.58–0.63).
* **Imitation-then-RL wins at every budget tested.** It is consistently ahead
  of PPO from scratch: 7–9 points ahead against the expert at matched budgets,
  and 0.545 head-to-head.
* **Stopping time matters.** With the opponent mix used here (half rule
  agent, half recent self-snapshots), longer training gives up the gains and
  makes the policy passive and brittle against opponents it never saw.
* **Prize-based reward shaping did not help.**

**Kaggle agent.** The agent is PPO from BC, 500k steps, seed 0, run with
numpy-only inference. It is exported to `submission/` and checked in
`kaggle_environments`' `cabt` runner, loading the unpacked archive by file path
as Kaggle does (6/6 wins against random). That check caught a bug: Kaggle runs
`main.py` without `__file__`, so the first export could not find its weights.

It was submitted to the competition (December 2026) and passed Kaggle's
validation game (episode 130176956): two copies of the agent played a full
game of 107 steps with no errors, at 3.6 ms per decision on average (slowest
0.08 s, the first call, which loads the weights). The submission starts at a
rating of 600, Kaggle's starting value; the rating changes as ranked games are
played, so the leaderboard gives the current value.

## 7. Reproducing

See [README.md](README.md). End to end on one laptop:

| step | time |
|---|---|
| expert data | a few minutes |
| BC, 3 seeds | ~13 min each on MPS |
| PPO grid (8 runs at ~25 min, 2 in parallel) | ~2.5 h |
| fixed-budget runs | ~45 min |
| replication (BC + PPO for 3 seeds in parallel, then selection and test) | ~50 min + ~15 min |
| evaluations | ~20 min |

Figures come from `python -m ptcg.plots`, `python -m ptcg.eval_budget
--plot_only` and `python -m ptcg.replicate --plot_only`.

The engine's card data and the generated datasets are not included in the
repository (`.gitignore`), in line with the competition rules.
