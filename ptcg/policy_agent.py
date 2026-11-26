"""Agent that plays with a PointerPolicy network.

A selection of up to maxCount options is made as a sequence of sub-picks:
each sub-pick chooses one not-yet-selected option or STOP (allowed once
minCount options are chosen). Sub-picks with a single legal choice are taken
automatically and not recorded.
"""
from __future__ import annotations

import random

import numpy as np
import torch

from .encoder import collate, encode, subpick_sample
from .engine import Ctx, Opt, normalize
from .model import PointerPolicy


def expert_subpicks(obs, choice):
    """Turn an expert's multi-index choice into the sub-pick targets we train on.

    Returns a list of (sample, target_row) for the non-forced sub-picks.
    """
    s = obs["select"]
    enc = encode(obs)
    n = len(s["option"])
    picks = list(choice) + ([n] if len(choice) < min(s["maxCount"], n) else [])
    out, sel = [], []
    for a in picks:
        smp = subpick_sample(enc, sel, s["minCount"], s["maxCount"])
        if not smp["mask"][a]:
            break  # inconsistent with our sub-pick rules; skip rest
        if smp["mask"].sum() > 1:
            out.append((smp, a))
        if a == n:
            break
        sel.append(a)
    return out


class PolicyAgent:
    name = "policy"

    def __init__(self, model: PointerPolicy, greedy=False, record=False, rng=None, name=None):
        self.model = model
        self.greedy = greedy
        self.record = record
        self.rng = rng or np.random.default_rng()
        self.traj = []  # (sample, action, logp, value) for this game
        if name:
            self.name = name

    def reset(self):
        self.traj = []

    @torch.no_grad()
    def _pick(self, smp):
        b = collate([smp])
        logits, value = self.model(b)
        logp = torch.log_softmax(logits[0], -1)
        if self.greedy:
            a = int(torch.argmax(logp))
        else:
            p = logp.exp().numpy().astype(np.float64)
            p /= p.sum()
            a = int(self.rng.choice(len(p), p=p))
        return a, float(logp[a]), float(value[0])

    def act(self, obs):
        normalize(obs)
        s = obs["select"]
        if s["context"] == Ctx.IS_FIRST:  # only reached outside our harness
            return [next(i for i, o in enumerate(s["option"]) if o["type"] == Opt.YES)]
        n = len(s["option"])
        enc = encode(obs)
        sel = []
        while True:
            smp = subpick_sample(enc, sel, s["minCount"], s["maxCount"])
            cands = np.flatnonzero(smp["mask"])
            if len(cands) == 1:
                a = int(cands[0])
            else:
                a, logp, v = self._pick(smp)
                if self.record:
                    self.traj.append((smp, a, logp, v))
            if a == n:
                break
            sel.append(a)
            if len(sel) >= min(s["maxCount"], n):
                break
        return sel


def load_policy(path, device="cpu") -> PointerPolicy:
    m = PointerPolicy()
    sd = torch.load(path, map_location=device, weights_only=True)
    m.load_state_dict(sd["model"] if "model" in sd else sd)
    m.eval()
    return m
