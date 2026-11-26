"""Parallel match harness shared by PPO (learning curves) and final evaluation.

Agents are described by picklable specs so worker processes can build them:
    ("random",) | ("rule",) | ("policy", state_dict_or_path, greedy: bool)
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import random

import numpy as np
import torch

from .agents import RandomAgent, RuleAgent
from .engine import play_game
from .model import PointerPolicy
from .policy_agent import PolicyAgent

_MODELS: dict = {}


def _init_worker():
    torch.set_num_threads(1)


def build_agent(spec, seed):
    kind = spec[0]
    if kind == "random":
        return RandomAgent(random.Random(seed))
    if kind == "rule":
        return RuleAgent(random.Random(seed))
    if kind == "policy":
        src, greedy = spec[1], spec[2]
        m = PointerPolicy()
        sd = torch.load(src, map_location="cpu", weights_only=True) if isinstance(src, str) else src
        sd = sd["model"] if "model" in sd else sd
        m.load_state_dict({k: torch.as_tensor(v) for k, v in sd.items()})
        m.eval()
        return PolicyAgent(m, greedy=greedy, rng=np.random.default_rng(seed))
    raise ValueError(spec)


def _match_task(args):
    spec_a, spec_b, game_idx, seed = args
    a = build_agent(spec_a, seed)
    b = build_agent(spec_b, seed + 7919)
    out = []
    for g in game_idx:
        a_seat = g % 2
        first = (g // 2) % 2  # balanced: half first, half second, both seats
        agents = [None, None]
        agents[a_seat], agents[1 - a_seat] = a, b
        res, n = play_game(agents, first_player=first)
        out.append((g, a_seat, first, res, n))
    return out


def numpy_sd(model_or_sd):
    """State dict as numpy arrays. Sending numpy (not torch tensors) to worker
    processes avoids torch's shared-memory manager, whose segments otherwise
    accumulate across thousands of tasks and exhaust memory."""
    sd = model_or_sd.state_dict() if hasattr(model_or_sd, "state_dict") else model_or_sd
    return {k: (v.detach().cpu().numpy().copy() if torch.is_tensor(v) else v) for k, v in sd.items()}


def run_matches(pool, spec_a, spec_b, n_games, seed=0, chunk=10):
    """Play n_games of A vs B. Returns dict with wins/draws/losses and Wilson CI."""
    idx = list(range(n_games))
    tasks = [(spec_a, spec_b, idx[i : i + chunk], seed * 100003 + i) for i in range(0, n_games, chunk)]
    rows = [r for part in pool.map(_match_task, tasks) for r in part]
    return summarize(rows)


def summarize(rows):
    n = len(rows)
    w = sum(1 for _, seat, _, res, _ in rows if res == seat)
    d = sum(1 for _, _, _, res, _ in rows if res == 2)
    went_first = [r for r in rows if r[2] == r[1]]
    w_first = sum(1 for _, seat, _, res, _ in went_first if res == seat)
    lo, hi = wilson(w, n)
    return {"n": n, "wins": w, "draws": d, "losses": n - w - d, "win_rate": w / n, "ci_low": lo, "ci_high": hi,
            "win_rate_going_first": w_first / max(1, len(went_first)),
            "win_rate_going_second": (w - w_first) / max(1, n - len(went_first)),
            "avg_decisions": sum(r[4] for r in rows) / n}


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def make_pool(workers=None):
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    return mp.get_context("spawn").Pool(workers, initializer=_init_worker)
