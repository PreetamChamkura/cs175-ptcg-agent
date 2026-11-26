"""Why do late PPO policies lose more to Random? Tally end reasons, game length,
and the learner's main-phase action mix over 100 greedy games per matchup.

    python -m ptcg.diagnose_endings   # writes results/diagnostic_end_reasons.json
"""
import collections
import json
import torch
torch.set_num_threads(2)
from .engine import Battle, is_first_decision, first_player_answer
from .matches import build_agent
NAMES = "NUMBER YES NO CARD TOOL_CARD ENERGY_CARD ENERGY PLAY ATTACH EVOLVE ABILITY DISCARD RETREAT ATTACK END SKILL SPECIAL".split()
REASON = {1: "prizes", 2: "deck-out", 3: "no-active"}
def run(spec, opp, n=100):
    out = collections.Counter(); turns = []; acts = collections.Counter()
    for g in range(n):
        a = build_agent(spec, g); b_ = build_agent(opp, 10_000 + g)
        seat = g % 2; first = (g // 2) % 2
        ag = [None, None]; ag[seat], ag[1 - seat] = a, b_
        b = Battle(); obs = b.start()
        while not b.done:
            if is_first_decision(obs): c = first_player_answer(obs, first)
            else:
                mover = b.to_move
                c = ag[mover].act(obs)
                if mover == seat and obs["select"]["type"] == 0:
                    acts[NAMES[obs["select"]["option"][c[0]]["type"]]] += 1
            obs = b.select(c)
        res = obs["current"]["result"]
        why = next((REASON.get(l["reason"], l["reason"]) for l in obs["logs"] if l["type"] == 23), "?")
        out[("win" if res == seat else "loss") + ":" + str(why)] += 1
        turns.append(obs["current"]["turn"]); b.close()
    tot = sum(acts.values())
    return {"outcomes": dict(out), "avg_turns": sum(turns) / n,
            "main_action_mix": {k: round(v / tot, 3) for k, v in acts.most_common(8)}}


AGENTS = [("BC s0", ("policy", "runs/bc/bc_seed0.pt", True)),
          ("PPO scratch s2 final", ("policy", "runs/ppo_scratch_s2/final.pt", True)),
          ("PPO from BC s0 final", ("policy", "runs/ppo_bc_s0/final.pt", True))]


def main():
    res = {}
    for name, spec in AGENTS:
        for oname, opp in [("Random", ("random",)), ("Rule", ("rule",))]:
            r = run(spec, opp)
            res[f"{name} vs {oname}"] = r
            print(name, "vs", oname, json.dumps(r), flush=True)
    json.dump(res, open("results/diagnostic_end_reasons.json", "w"), indent=1)


if __name__ == "__main__":
    main()
