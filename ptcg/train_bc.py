"""Behavior cloning: train the pointer policy to copy the rule-based expert.

Data is split 80/10/10 *by game*, so states from one game never span splits.
Loss = cross-entropy over legal options (+ 0.5 * MSE of the value head to the
final game result, which warm-starts the PPO critic).

    python -m ptcg.train_bc --data data/expert --out runs/bc --seed 0
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import multiprocessing as mp
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .encoder import collate
from .engine import Sel
from .model import PointerPolicy, n_params
from .policy_agent import expert_subpicks


def _encode_file(path):
    out = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            is_main = r["obs"]["select"]["type"] == Sel.MAIN
            for smp, a in expert_subpicks(r["obs"], r["choice"]):
                smp["opt_f"] = smp["opt_f"].astype(np.float16)
                out.append((r["game"], smp, a, float(r["reward"]), is_main))
    return out


def load_dataset(data_dir, workers):
    files = sorted(glob.glob(os.path.join(data_dir, "*.jsonl.gz")))
    with mp.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_encode_file, files)
    return [x for p in parts for x in p]


def batches(items, bs, shuffle, rng, device="cpu"):
    idx = rng.permutation(len(items)) if shuffle else np.arange(len(items))
    for i in range(0, len(idx), bs):
        chunk = [items[j] for j in idx[i : i + bs]]
        smps = []
        for _, s, _, _, _ in chunk:
            s = dict(s)
            s["opt_f"] = s["opt_f"].astype(np.float32)
            smps.append(s)
        b = collate(smps, device)
        b["target"] = torch.tensor([c[2] for c in chunk], device=device)
        b["ret"] = torch.tensor([c[3] for c in chunk], dtype=torch.float32, device=device)
        b["is_main"] = torch.tensor([c[4] for c in chunk], device=device)
        yield b


@torch.no_grad()
def evaluate(model, items, bs=1024, device="cpu"):
    model.eval()
    tot = n = correct = main_n = main_c = equiv = 0
    for b in batches(items, bs, False, None, device):
        logits, v = model(b)
        loss = F.cross_entropy(logits, b["target"], reduction="sum")
        pred = logits.argmax(-1)
        ok = pred == b["target"]
        # "equivalent" = predicted option is indistinguishable from the expert's
        # (e.g. one of several identical Energy cards in hand); ties among those
        # were broken at random by the expert, so exact accuracy has a ceiling < 1.
        ar = torch.arange(len(pred), device=pred.device)
        same_f = (b["opt_f"][ar, pred] == b["opt_f"][ar, b["target"]]).all(-1)
        same_id = (b["opt_ids"][ar, pred] == b["opt_ids"][ar, b["target"]]).all(-1)
        equiv += int((same_f & same_id).sum())
        tot += float(loss)
        n += len(ok)
        correct += int(ok.sum())
        main_n += int(b["is_main"].sum())
        main_c += int((ok & b["is_main"]).sum())
    return {"loss": tot / n, "acc": correct / n, "equiv_acc": equiv / n, "main_acc": main_c / max(1, main_n), "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/expert")
    ap.add_argument("--out", default="runs/bc")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--value_coef", type=float, default=0.5)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(8)

    t = time.time()
    items = load_dataset(a.data, a.workers)
    games = np.array(sorted({it[0] for it in items}))
    perm = np.random.default_rng(1234).permutation(games)  # fixed split across seeds
    n_tr, n_va = int(0.8 * len(games)), int(0.1 * len(games))
    split = {g: 0 for g in perm[:n_tr]} | {g: 1 for g in perm[n_tr : n_tr + n_va]} | {g: 2 for g in perm[n_tr + n_va :]}
    tr = [it for it in items if split[it[0]] == 0]
    va = [it for it in items if split[it[0]] == 1]
    te = [it for it in items if split[it[0]] == 2]
    print(f"encoded {len(items)} sub-picks from {len(games)} games in {time.time() - t:.1f}s; "
          f"train/val/test = {len(tr)}/{len(va)}/{len(te)}")

    device = a.device if a.device != "auto" else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = PointerPolicy().to(device)
    print("params:", n_params(model), "device:", device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    hist, best, best_ep = [], float("inf"), -1
    ckpt = os.path.join(a.out, f"bc_seed{a.seed}.pt")
    for ep in range(a.epochs):
        model.train()
        t0, tl, tn = time.time(), 0.0, 0
        for b in batches(tr, a.bs, True, rng, device):
            logits, v = model(b)
            pl = F.cross_entropy(logits, b["target"])
            vl = F.mse_loss(torch.tanh(v), b["ret"])
            loss = pl + a.value_coef * vl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += pl.item() * len(b["target"])
            tn += len(b["target"])
        sched.step()
        ev = evaluate(model, va, device=device)
        hist.append({"epoch": ep, "train_loss": tl / tn, **{f"val_{k}": v for k, v in ev.items()}})
        print(f"ep {ep:2d} train {tl / tn:.4f} | val loss {ev['loss']:.4f} acc {ev['acc']:.4f} equiv {ev['equiv_acc']:.4f} "
              f"main {ev['main_acc']:.4f} ({time.time() - t0:.0f}s)")
        if ev["loss"] < best:
            best, best_ep = ev["loss"], ep
            torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "epoch": ep}, ckpt)
    model.load_state_dict(torch.load(ckpt, weights_only=True)["model"])
    test = evaluate(model, te, device=device)
    print(f"best epoch {best_ep}; test loss {test['loss']:.4f} acc {test['acc']:.4f} equiv {test['equiv_acc']:.4f} main {test['main_acc']:.4f}")
    with open(os.path.join(a.out, f"bc_seed{a.seed}_metrics.json"), "w") as f:
        json.dump({"history": hist, "best_epoch": best_ep, "test": test,
                   "sizes": {"train": len(tr), "val": len(va), "test": len(te), "games": len(games)}}, f, indent=1)


if __name__ == "__main__":
    main()
