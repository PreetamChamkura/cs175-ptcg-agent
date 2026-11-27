# Replication protocol: BC-initialized PPO on fresh seeds

Written and committed **before** any of these runs were trained. Its purpose is
to check the headline result of the report (BC-init PPO stopped around 500k
steps beats the rule-based expert, 0.607 pooled over seeds 0–2) without the
post-hoc choice of budget noted in REPORT.md §5.

## Runs

* Seeds **3, 4, 5**, none of which were used before for any model.
* For each seed `s`: train a new BC model (`ptcg.train_bc --seed s`, same
  expert data and default settings as seeds 0–2), then PPO from that model
  (`ptcg.ppo --init <bc model> --seed s`) with the default settings used for
  every PPO run in the report, to **750k** learner steps.
* Checkpoints at every 50k steps (50k … 750k). Together with the BC model
  itself (0 steps), that gives 16 candidates per seed.

Nothing in the training or evaluation code changes for these runs.

## Checkpoint selection (early stopping), per seed

1. Every candidate plays **200 games** against the rule-based agent (greedy
   policy, half going first / half second).
2. The selected checkpoint is the one with the highest win rate. Ties go to
   the earlier checkpoint.

Selection scores are reported, but they are biased upward (the maximum of 16
noisy estimates) and are not used as results.

## Test (selected checkpoints only, new games)

For each seed's selected checkpoint, 500 games each against:

* the rule-based agent (**primary**),
* the random agent,
* that seed's own BC model.

The engine's shuffles cannot be seeded, so test games are new draws,
independent of the selection games.

**Primary outcome:** pooled win rate against the rule-based agent over the
1,500 test games, with a 95% Wilson interval. The result replicates if the
lower bound is above 0.50. The point estimate is also compared with 0.607.

**Secondary outcome (fixed-budget rule, no selection):** the 500k checkpoint
of each seed, 500 games against the rule-based agent. This tests the
"stop around 0.5M steps" rule from the report directly.

All of these numbers are reported whatever they turn out to be.

## Commands

    ./experiments_replication.sh                 # BC + PPO for seeds 3-5
    python -m ptcg.replicate                     # selection, then test
