"""PPO self-play (clipped objective + GAE) for the pointer policy.

Opponents: frozen snapshots of the learner (an opponent pool of past
versions, including the most recent one) and the rule-based agent. Reward is
sparse: +1 win / -1 loss / 0 draw at the end of the game. Optional
potential-based shaping on the prize-card difference (Ng et al., 1999).

    python -m ptcg.ppo --init scratch --seed 0 --out runs/ppo_scratch_s0
    python -m ptcg.ppo --init runs/bc/bc_seed0.pt --seed 0 --out runs/ppo_bc_s0
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .encoder import collate
from .engine import play_game
from .matches import build_agent, make_pool, numpy_sd, run_matches
from .model import PointerPolicy
from .policy_agent import PolicyAgent


# ------------------------------------------------------------------ rollout worker
def _prize_phi(obs, seat):
    """Prize-card difference from `seat`'s view: (opp prizes left - my prizes left)/6."""
    pl = obs["current"]["players"]
    return (len(pl[1 - seat]["prize"]) - len(pl[seat]["prize"])) / 6.0


class _Recorder(PolicyAgent):
    """PolicyAgent that also stores the prize potential at each recorded pick."""

    def act(self, obs):
        before = len(self.traj)
        out = super().act(obs)
        phi = _prize_phi(obs, obs["current"]["yourIndex"])
        for i in range(before, len(self.traj)):
            self.traj[i] = self.traj[i] + (phi,)
        return out


def _rollout_task(args):
    learner_sd, opp_spec, n_games, seed = args
    rng = random.Random(seed)
    m = PointerPolicy()
    m.load_state_dict({k: torch.as_tensor(v) for k, v in learner_sd.items()})
    m.eval()
    learner = _Recorder(m, greedy=False, record=True, rng=np.random.default_rng(seed))
    opp = build_agent(opp_spec, seed + 1)
    games = []
    for _ in range(n_games):
        seat = rng.randrange(2)
        agents = [None, None]
        agents[seat], agents[1 - seat] = learner, opp
        res, _ = play_game(agents, first_player=rng.randrange(2), rng=rng)
        reward = 0.0 if res == 2 else (1.0 if res == seat else -1.0)
        traj = learner.traj
        if not traj:
            continue
        for smp, *_ in traj:
            smp["opt_f"] = smp["opt_f"].astype(np.float16)
        games.append({"traj": traj, "reward": reward})
    return games


# ------------------------------------------------------------------ PPO math
def gae(values, rewards, gamma, lam):
    T = len(values)
    adv = np.zeros(T, np.float32)
    last = 0.0
    for t in reversed(range(T)):
        nv = values[t + 1] if t + 1 < T else 0.0
        delta = rewards[t] + gamma * nv - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + np.asarray(values, np.float32)


def build_batch(games, gamma, lam, shaping):
    samples, acts, logps, advs, rets = [], [], [], [], []
    for g in games:
        tr = g["traj"]
        vals = [x[3] for x in tr]
        rew = np.zeros(len(tr), np.float32)
        rew[-1] = g["reward"]
        if shaping > 0:
            phis = [x[4] for x in tr] + [0.0]  # terminal potential = 0
            for t in range(len(tr)):
                rew[t] += shaping * (gamma * phis[t + 1] - phis[t])
        a, r = gae(vals, rew, gamma, lam)
        for t, (smp, act, lp, v, *_) in enumerate(tr):
            samples.append(smp)
            acts.append(act)
            logps.append(lp)
        advs.append(a)
        rets.append(r)
    return samples, np.array(acts), np.array(logps, np.float32), np.concatenate(advs), np.concatenate(rets)


def ppo_update(model, opt, samples, acts, old_logp, adv, ret, a, device="cpu"):
    n = len(samples)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    stats = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clipfrac": 0.0}
    k = 0
    model.train()
    # pad/collate the whole rollout once, then slice minibatches out of it
    full = []
    for smp in samples:
        smp = dict(smp)
        smp["opt_f"] = smp["opt_f"].astype(np.float32)
        full.append(smp)
    # the full padded rollout stays on CPU; only minibatches go to the device
    # (putting variable-size full rollouts on MPS fragments its allocator and leaks memory)
    B = collate(full, "cpu")
    del full
    acts_t, old_t = torch.as_tensor(acts), torch.as_tensor(old_logp)
    adv_t, ret_t = torch.as_tensor(adv, dtype=torch.float32), torch.as_tensor(ret, dtype=torch.float32)
    for ep in range(a.update_epochs):
        perm = np.random.permutation(n)
        for i in range(0, n, a.minibatch):
            idx = perm[i : i + a.minibatch]
            ti = torch.as_tensor(idx)
            b = {k: v[ti] for k, v in B.items()}
            nmax = int(b["mask"].any(0).nonzero().max()) + 1
            b["opt_f"], b["opt_ids"], b["mask"] = b["opt_f"][:, :nmax], b["opt_ids"][:, :nmax], b["mask"][:, :nmax]
            b = {k: v.to(device) for k, v in b.items()}
            mb_act, mb_old = acts_t[ti].to(device), old_t[ti].to(device)
            mb_adv, mb_ret = adv_t[ti].to(device), ret_t[ti].to(device)
            logits, v = model(b)
            logp_all = torch.log_softmax(logits, -1)
            act = mb_act
            logp = logp_all.gather(1, act[:, None]).squeeze(1)
            ratio = torch.exp(logp - mb_old)
            A = mb_adv
            pg = -torch.min(ratio * A, ratio.clamp(1 - a.clip, 1 + a.clip) * A).mean()
            vpred = torch.tanh(v)
            vl = F.mse_loss(vpred, mb_ret.clamp(-1.5, 1.5))
            p_all = logp_all.exp()
            ent = -(p_all * logp_all.masked_fill(~b["mask"], 0.0)).sum(-1).mean()
            loss = pg + a.vf_coef * vl - a.ent_coef * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.max_grad_norm)
            opt.step()
            with torch.no_grad():
                lr_ = torch.log(ratio)
                stats["approx_kl"] += float(((ratio - 1) - lr_).mean())
                stats["clipfrac"] += float(((ratio - 1).abs() > a.clip).float().mean())
            stats["pi_loss"] += pg.item()
            stats["v_loss"] += vl.item()
            stats["entropy"] += ent.item()
            k += 1
    model.eval()
    if device == "mps":
        torch.mps.empty_cache()
    return {kk: vv / max(1, k) for kk, vv in stats.items()}


# ------------------------------------------------------------------ main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="scratch", help="'scratch' or path to a BC checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--total_steps", type=int, default=1_000_000, help="learner decisions")
    ap.add_argument("--steps_per_iter", type=int, default=8192)
    ap.add_argument("--games_per_task", type=int, default=8)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--update_epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--vf_coef", type=float, default=0.5)
    ap.add_argument("--ent_coef", type=float, default=0.001)
    ap.add_argument("--max_grad_norm", type=float, default=0.5)
    ap.add_argument("--p_rule", type=float, default=0.5, help="fraction of games vs rule-based agent")
    ap.add_argument("--snapshot_every", type=int, default=5, help="iterations between pool snapshots")
    ap.add_argument("--pool_size", type=int, default=10)
    ap.add_argument("--shaping", type=float, default=0.0, help="prize-difference shaping coefficient")
    ap.add_argument("--eval_every", type=int, default=150_000, help="eval spacing after the dense early schedule")
    ap.add_argument("--eval_games", type=int, default=200)
    ap.add_argument("--save_at", type=int, nargs="*", default=[],
                    help="also save ckpt_<step>.pt the first time steps reach each of these values")
    ap.add_argument("--device", default="auto", help="device for PPO updates (rollouts always on CPU)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    model = PointerPolicy()
    if a.init != "scratch":
        sd = torch.load(a.init, map_location="cpu", weights_only=True)
        model.load_state_dict(sd["model"] if "model" in sd else sd)
    device = a.device if a.device != "auto" else ("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device).eval()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, eps=1e-5)
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(vars(a), f, indent=1)

    pool = make_pool(a.workers)
    def cpu_sd():  # numpy copy of the weights, safe to send to worker processes
        return numpy_sd(model)

    snapshots = [cpu_sd()]
    log_path = os.path.join(a.out, "log.jsonl")
    curve_path = os.path.join(a.out, "curve.jsonl")
    for p in (log_path, curve_path):
        open(p, "w").close()

    def evaluate(step):
        sd = cpu_sd()
        row = {"step": step}
        for name, spec, n in (("rule", ("rule",), a.eval_games), ("random", ("random",), a.eval_games // 2)):
            r = run_matches(pool, ("policy", sd, True), spec, n, seed=a.seed * 7 + step // 1000)
            row[f"vs_{name}"] = r["win_rate"]
            row[f"vs_{name}_lo"], row[f"vs_{name}_hi"] = r["ci_low"], r["ci_high"]
        with open(curve_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[eval] step {step:>8d}  vs rule {row['vs_rule']:.3f} [{row['vs_rule_lo']:.2f},{row['vs_rule_hi']:.2f}]"
              f"  vs random {row['vs_random']:.3f}", flush=True)

    # dense early evaluations (where sample-efficiency differences show), then every eval_every
    schedule = [0, 10_000, 20_000, 30_000, 40_000, 60_000, 80_000, 100_000, 150_000, 200_000, 300_000]
    schedule += list(range(300_000 + a.eval_every, a.total_steps, a.eval_every))
    steps, it, games_played = 0, 0, 0
    saved = set()
    t_start = time.time()
    while steps < a.total_steps:
        if schedule and steps >= schedule[0]:
            evaluate(steps)
            while schedule and steps >= schedule[0]:
                schedule.pop(0)
        t0 = time.time()
        sd = cpu_sd()
        # estimate games needed from recent average trajectory length
        est_len = 30 if it == 0 else max(5.0, last_len)
        n_tasks = max(a.workers, int(np.ceil(a.steps_per_iter / est_len / a.games_per_task)))
        tasks = []
        for i in range(n_tasks):
            if random.random() < a.p_rule:
                spec = ("rule",)
            else:
                spec = ("policy", random.choice(snapshots[-a.pool_size:] + [sd]), False)
            tasks.append((sd, spec, a.games_per_task, a.seed * 10_000_019 + it * 1000 + i))
        games = [g for part in pool.map(_rollout_task, tasks) for g in part]
        samples, acts, logps, adv, ret = build_batch(games, a.gamma, a.lam, a.shaping)
        last_len = len(samples) / max(1, len(games))
        t_roll = time.time() - t0
        stats = ppo_update(model, opt, samples, acts, logps, adv, ret, a, device)
        steps += len(samples)
        games_played += len(games)
        it += 1
        if it % a.snapshot_every == 0:
            snapshots.append(cpu_sd())
        win = float(np.mean([g["reward"] > 0 for g in games]))
        row = {"iter": it, "step": steps, "games": games_played, "train_win": win, "rollout_s": t_roll,
               "update_s": time.time() - t0 - t_roll, **stats}
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"it {it:4d} step {steps:>8d} games {games_played:>6d} win {win:.2f} ent {stats['entropy']:.3f} "
              f"kl {stats['approx_kl']:.4f} vl {stats['v_loss']:.3f} ({t_roll:.0f}s+{row['update_s']:.0f}s)", flush=True)
        save_at = [x for x in a.save_at if x <= steps and x not in saved]
        for x in save_at:
            saved.add(x)
            torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "step": steps},
                       os.path.join(a.out, f"ckpt_{x // 1000}k.pt"))
        if it % 20 == 0:
            torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "step": steps}, os.path.join(a.out, "latest.pt"))
    evaluate(steps)
    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "step": steps}, os.path.join(a.out, "final.pt"))
    print(f"done in {(time.time() - t_start) / 60:.1f} min", flush=True)
    pool.close()


if __name__ == "__main__":
    main()
