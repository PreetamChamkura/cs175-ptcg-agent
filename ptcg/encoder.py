"""Observation / option encoder.

A raw cabt observation becomes:
  * a fixed-size state description (global numbers, 12 Pokémon slots, card-id sets)
  * one feature row per legal option, plus a final STOP row used to end
    multi-card selections early.

Card identities are passed as integer ids; the network looks up a learned
embedding concatenated with static card features (HP, type, stage, ...).
"""
from __future__ import annotations

import numpy as np

from .engine import ATTACKS, CARDS, N_ATTACK_IDS, N_CARD_IDS, N_ENERGY_TYPES, Area, Ctx, Opt
from .obsutil import energy_satisfies, energies_missing, estimate_damage, me_opp, option_refs

MAX_HAND = 24
MAX_DISCARD = 60
N_SLOTS = 12  # (active + 5 bench) x 2 players

# ---------------------------------------------------------------- static card table
def _static_card_table() -> np.ndarray:
    rows = np.zeros((N_CARD_IDS, 43), np.float32)
    for cid, c in CARDS.items():
        f = rows[cid]
        f[c["cardType"]] = 1  # 0..6
        f[7] = c["hp"] / 350
        if c["energyType"] is not None and 0 <= c["energyType"] < N_ENERGY_TYPES:
            f[8 + c["energyType"]] = 1  # 8..19
        for j, k in enumerate(("basic", "stage1", "stage2", "ex", "megaEx", "tera", "aceSpec")):
            f[20 + j] = float(bool(c.get(k)))  # 20..26
        f[27] = c["retreatCost"] / 4
        atks = [ATTACKS[a] for a in c["attacks"] if a in ATTACKS]
        f[28] = max((a["damage"] for a in atks), default=0) / 300
        f[29] = len(atks) / 3
        f[30] = min((len(a["energies"]) for a in atks), default=0) / 4
        if c.get("weakness") is not None and 0 <= c["weakness"] < N_ENERGY_TYPES:
            f[31 + c["weakness"]] = 1  # 31..42
    return rows


STATIC_CARD = _static_card_table()
STATIC_DIM = STATIC_CARD.shape[1]

SLOT_DIM = 30
GLOBAL_DIM = 7 + 2 * 6 + 1 + 11 + Ctx.N + 6
OPT_DIM = Opt.N + Area.N * 2 + 3 + 2 + 3 + 2 * SLOT_DIM


def _slot_feats(obs, pk, is_active, owner_status=None):
    f = np.zeros(SLOT_DIM, np.float32)
    if pk is None:
        return f
    c = CARDS.get(pk["id"], {})
    f[0] = 1
    f[1] = float(is_active)
    f[2] = pk["hp"] / 350
    f[3] = pk["maxHp"] / 350
    f[4] = (pk["maxHp"] - pk["hp"]) / 350
    f[5] = pk["hp"] / max(1, pk["maxHp"])
    f[6] = len(pk["energies"]) / 5
    for e in pk["energies"]:
        if 0 <= e < N_ENERGY_TYPES:
            f[7 + e] += 1 / 3  # 7..18
    f[19] = len(pk["tools"])
    f[20] = float(pk["appearThisTurn"])
    f[21] = len(pk["preEvolution"]) / 2
    if owner_status is not None and is_active:
        for j, k in enumerate(("poisoned", "burned", "asleep", "paralyzed", "confused")):
            f[22 + j] = float(owner_status[k])  # 22..26
    atks = [ATTACKS[a] for a in c.get("attacks", []) if a in ATTACKS]
    ready = [a for a in atks if energy_satisfies(pk["energies"], a["energies"])]
    f[27] = float(bool(ready))
    f[28] = max((a["damage"] for a in ready), default=0) / 300
    f[29] = min((energies_missing(pk["energies"], a["energies"]) for a in atks), default=0) / 3
    return f


def _ids(cards, n):
    out = np.zeros(n, np.int64)
    if cards:
        ids = [c["id"] for c in cards if c is not None][:n]
        out[: len(ids)] = ids
    return out


def encode(obs: dict) -> dict:
    """Encode the state and all options of `obs` (n_selected is set later)."""
    cur = obs["current"]
    s = obs["select"]
    p, opp, me = me_opp(obs)

    g = np.zeros(GLOBAL_DIM, np.float32)
    g[0] = cur["turn"] / 20
    g[1] = cur["turnActionCount"] / 20
    g[2] = float(cur["firstPlayer"] == me)
    g[3] = float(cur["supporterPlayed"])
    g[4] = float(cur["stadiumPlayed"])
    g[5] = float(cur["energyAttached"])
    g[6] = float(cur["retreated"])
    for k, pl in enumerate((p, opp)):
        b = 7 + 6 * k
        g[b] = len(pl["prize"]) / 6
        g[b + 1] = pl["handCount"] / 10
        g[b + 2] = pl["deckCount"] / 60
        g[b + 3] = len(pl["discard"]) / 30
        g[b + 4] = len(pl["bench"]) / 5
        g[b + 5] = sum(1 for c in pl["discard"] if c["id"] == 3) / 20
    g[19] = float(bool(cur["stadium"]))
    g[20 + s["type"]] = 1
    g[31 + s["context"]] = 1
    b = 31 + Ctx.N
    g[b] = s["minCount"] / 5
    g[b + 1] = s["maxCount"] / 5
    # g[b+2] = n_selected / 5 (filled per sub-pick)
    g[b + 3] = s["remainDamageCounter"] / 10
    g[b + 4] = s["remainEnergyCost"] / 5
    g[b + 5] = len(s["option"]) / 30

    slot_ids = np.zeros(N_SLOTS, np.int64)
    slot_f = np.zeros((N_SLOTS, SLOT_DIM), np.float32)
    slot_feat_by_serial = {}
    for k, pl in enumerate((p, opp)):
        pks = (pl["active"] or [])[:1] + (pl["bench"] or [])[:5]
        for j, pk in enumerate(pks):
            if pk is None:
                continue
            idx = 6 * k + (0 if (j == 0 and pl["active"]) else j)
            is_act = j == 0 and bool(pl["active"])
            slot_ids[idx] = pk["id"]
            slot_f[idx] = _slot_feats(obs, pk, is_act, pl)
            slot_feat_by_serial[(k, pk["serial"])] = slot_f[idx]

    sets = np.zeros(3, np.int64)  # stadium, contextCard, effect
    if cur["stadium"]:
        sets[0] = cur["stadium"][0]["id"]
    if s.get("contextCard"):
        sets[1] = s["contextCard"]["id"]
    if s.get("effect"):
        sets[2] = s["effect"]["id"]

    n = len(s["option"])
    opt_f = np.zeros((n + 1, OPT_DIM), np.float32)
    opt_ids = np.zeros((n + 1, 3), np.int64)  # ref card, target card, attack id
    opp_active_hp = opp["active"][0]["hp"] if opp["active"] else 0
    for i, o in enumerate(s["option"]):
        f = opt_f[i]
        t = o["type"]
        f[t] = 1
        ref, tgt = option_refs(obs, o)
        if "area" in o and 1 <= o["area"] < Area.N:
            f[Opt.N + o["area"]] = 1
        if "inPlayArea" in o and 1 <= o["inPlayArea"] < Area.N:
            f[Opt.N + Area.N + o["inPlayArea"]] = 1
        b = Opt.N + 2 * Area.N
        f[b] = float(o.get("playerIndex", me) == me)
        f[b + 1] = float(ref is not None)
        f[b + 2] = float(tgt is not None)
        f[b + 3] = o.get("number", 0) / 10
        f[b + 4] = o.get("count", 0) / 5
        if t == Opt.ATTACK:
            dmg = estimate_damage(obs, o["attackId"])
            f[b + 5] = dmg / 300
            f[b + 6] = len(ATTACKS.get(o["attackId"], {}).get("energies", [])) / 4
            f[b + 7] = float(opp_active_hp > 0 and dmg >= opp_active_hp)
            opt_ids[i, 2] = o["attackId"]
        b += 8
        owner = 0 if o.get("playerIndex", me) == me else 1
        if ref is not None:
            opt_ids[i, 0] = ref["id"]
            if "hp" in ref:
                sf = slot_feat_by_serial.get((owner, ref.get("serial")))
                if sf is not None:
                    f[b : b + SLOT_DIM] = sf
        if tgt is not None:
            opt_ids[i, 1] = tgt["id"]
            sf = slot_feat_by_serial.get((owner if t in (Opt.ENERGY, Opt.ENERGY_CARD, Opt.TOOL_CARD) else 0, tgt.get("serial")))
            if sf is not None:
                f[b + SLOT_DIM : b + 2 * SLOT_DIM] = sf
    opt_f[n, Opt.STOP] = 1

    return {
        "g": g,
        "slot_ids": slot_ids,
        "slot_f": slot_f,
        "hand": _ids(p["hand"], MAX_HAND),
        "mydisc": _ids(p["discard"], MAX_DISCARD),
        "oppdisc": _ids(opp["discard"], MAX_DISCARD),
        "sets": sets,
        "opt_f": opt_f,
        "opt_ids": opt_ids,
    }


NSEL_IDX = 31 + Ctx.N + 2


def subpick_sample(enc: dict, selected: list[int], min_count: int, max_count: int):
    """Sample for one sub-pick of a (possibly multi-) selection.

    Returns (sample, candidates) where candidates[j] is the option index (n = STOP)
    allowed at this sub-pick; sample["mask"] marks allowed rows.
    """
    n = enc["opt_f"].shape[0] - 1
    mask = np.ones(n + 1, bool)
    mask[selected] = False
    mask[n] = len(selected) >= min_count
    if len(selected) >= min(max_count, n):
        mask[:] = False
        mask[n] = True
    g = enc["g"].copy()
    g[NSEL_IDX] = len(selected) / 5
    sample = dict(enc)
    sample["g"] = g
    sample["mask"] = mask
    return sample


TENSOR_KEYS = ("g", "slot_ids", "slot_f", "hand", "mydisc", "oppdisc", "sets")


def collate(samples: list[dict], device="cpu") -> dict:
    """Stack samples, padding the option dimension to the batch maximum."""
    import torch

    out = {}
    for k in TENSOR_KEYS:
        out[k] = torch.as_tensor(np.stack([s[k] for s in samples])).to(device)
    nmax = max(s["opt_f"].shape[0] for s in samples)
    B = len(samples)
    opt_f = np.zeros((B, nmax, OPT_DIM), np.float32)
    opt_ids = np.zeros((B, nmax, 3), np.int64)
    mask = np.zeros((B, nmax), bool)
    for i, s in enumerate(samples):
        m = s["opt_f"].shape[0]
        # keep STOP as the last *real* row; padding rows after it are masked out
        opt_f[i, :m] = s["opt_f"]
        opt_ids[i, :m] = s["opt_ids"]
        mask[i, :m] = s["mask"]
    out["opt_f"] = torch.as_tensor(opt_f).to(device)
    out["opt_ids"] = torch.as_tensor(opt_ids).to(device)
    out["mask"] = torch.as_tensor(mask).to(device)
    return out
