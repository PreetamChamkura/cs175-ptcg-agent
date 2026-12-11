"""Package a trained policy as a Kaggle cabt submission (numpy-only inference).

    python -m ptcg.export_kaggle runs/ppo_bc_s0/final.pt --out submission

Produces submission/{main.py, weights.npz, ptcg/...}; tar it with
    tar -czf submission.tar.gz -C submission .
The agent plays the official sample deck and answers greedily.
"""
from __future__ import annotations

import argparse
import os
import shutil

import numpy as np
import torch

MAIN_PY = '''import os, sys
import numpy as np

# Kaggle exec()s this file without __file__; the archive is unpacked to
# /kaggle_simulations/agent. Fall back to that, then to the working directory.
try:
    _DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _DIR = next((d for d in ("/kaggle_simulations/agent", os.getcwd())
                 if os.path.exists(os.path.join(d, "weights.npz"))), os.getcwd())
sys.path.insert(0, _DIR)
from ptcg.engine import SAMPLE_DECK, Ctx, Opt, normalize
from ptcg.encoder import encode, subpick_sample
from ptcg.numpy_policy import NumpyPolicy

_POLICY = NumpyPolicy(np.load(os.path.join(_DIR, "weights.npz")))


def agent(obs, config=None):
    if obs["select"] is None:
        return list(SAMPLE_DECK)
    obs = {"select": obs["select"], "current": obs["current"]}
    normalize(obs)
    s = obs["select"]
    if s["context"] == Ctx.IS_FIRST:
        return [next(i for i, o in enumerate(s["option"]) if o["type"] == Opt.YES)]
    n = len(s["option"])
    enc = encode(obs)
    sel = []
    while True:
        smp = subpick_sample(enc, sel, s["minCount"], s["maxCount"])
        cands = np.flatnonzero(smp["mask"])
        a = int(cands[0]) if len(cands) == 1 else _POLICY.argmax(smp)
        if a == n:
            break
        sel.append(a)
        if len(sel) >= min(s["maxCount"], n):
            break
    return sel
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", default="submission")
    a = ap.parse_args()
    sd = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    sd = sd.get("model", sd)
    os.makedirs(os.path.join(a.out, "ptcg", "data"), exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "weights.npz"), **{k: v.numpy() for k, v in sd.items()})
    here = os.path.dirname(os.path.abspath(__file__))
    for f in ("__init__.py", "engine.py", "obsutil.py", "encoder.py", "numpy_policy.py"):
        shutil.copy(os.path.join(here, f), os.path.join(a.out, "ptcg", f))
    for f in ("cards.json", "attacks.json"):
        shutil.copy(os.path.join(here, "data", f), os.path.join(a.out, "ptcg", "data", f))
    with open(os.path.join(a.out, "main.py"), "w") as f:
        f.write(MAIN_PY)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
