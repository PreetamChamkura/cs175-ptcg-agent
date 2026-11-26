"""Head-to-heads at the 500k budget (runs/budget): PPO-from-BC vs BC and vs scratch PPO,
same seed, 500 games each.  python -m ptcg.budget_h2h  -> results/budget_h2h.json"""
import json, zlib
from .matches import make_pool, run_matches, wilson
if __name__ == "__main__":
    pool = make_pool(10); out = []
    for s in (0, 1, 2):
        bc = ("policy", f"runs/bc/bc_seed{s}.pt", True)
        b5 = ("policy", f"runs/budget/ppo_bc_s{s}/ckpt_500k.pt", True)
        s5 = ("policy", f"runs/budget/ppo_scratch_s{s}/ckpt_500k.pt", True)
        for x, xs, y, ys in [("PPO from BC 500k", b5, "BC", bc), ("PPO from BC 500k", b5, "PPO scratch 500k", s5), ("PPO scratch 500k", s5, "BC", bc)]:
            r = run_matches(pool, xs, ys, 500, seed=zlib.crc32(f"h2h500|{s}|{x}|{y}".encode()) % 1000)
            out.append({"agent": x, "opponent": y, "seed": s, **r})
            print(s, x, "vs", y, round(r["win_rate"], 3), flush=True)
    pool.close()
    for x, y in {(r["agent"], r["opponent"]) for r in out}:
        rs = [r for r in out if r["agent"] == x and r["opponent"] == y]
        w = sum(r["wins"] for r in rs); n = sum(r["n"] for r in rs); lo, hi = wilson(w, n)
        print(f"POOLED {x} vs {y}: {w/n:.3f} [{lo:.3f}, {hi:.3f}] per-seed {[round(r['win_rate'],3) for r in rs]}")
    json.dump(out, open("results/budget_h2h.json", "w"), indent=1)
