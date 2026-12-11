"""Helpers to read cabt observations: resolve option references, estimate damage."""
from __future__ import annotations

from .engine import ATTACKS, CARDS, Area, CardType, Opt


def me_opp(obs):
    cur = obs["current"]
    me = cur["yourIndex"]
    return cur["players"][me], cur["players"][1 - me], me


def card_at(obs, area, index, player_index=None):
    """Return the card/pokemon dict at (area, index) or None."""
    cur = obs["current"]
    if player_index is None:
        player_index = cur["yourIndex"]
    p = cur["players"][player_index]
    try:
        if area == Area.HAND:
            lst = p["hand"]
        elif area == Area.ACTIVE:
            lst = p["active"]
        elif area == Area.BENCH:
            lst = p["bench"]
        elif area == Area.DISCARD:
            lst = p["discard"]
        elif area == Area.PRIZE:
            lst = p["prize"]
        elif area == Area.STADIUM:
            lst = cur["stadium"]
        elif area == Area.DECK:
            lst = obs["select"]["deck"]
        elif area == Area.LOOKING:
            lst = cur["looking"]
        else:
            return None
        if lst is None:
            return None
        return lst[index]
    except (IndexError, TypeError, KeyError):
        return None


def option_refs(obs, o):
    """(ref_card, target_card) for an option; either can be None.

    ref    = the card the option is about (card played/attached/selected)
    target = the Pokémon in play it is applied to (attach/evolve/energy owner)
    """
    t = o["type"]
    me = obs["current"]["yourIndex"]
    if t == Opt.PLAY:
        return card_at(obs, Area.HAND, o["index"], me), None
    if t in (Opt.ATTACH, Opt.EVOLVE):
        return card_at(obs, o["area"], o["index"], me), card_at(obs, o["inPlayArea"], o["inPlayIndex"], me)
    if t in (Opt.ABILITY, Opt.DISCARD):
        return card_at(obs, o["area"], o["index"], me), None
    if t == Opt.CARD:
        return card_at(obs, o["area"], o["index"], o.get("playerIndex", me)), None
    if t in (Opt.TOOL_CARD, Opt.ENERGY_CARD, Opt.ENERGY):
        pk = card_at(obs, o["area"], o["index"], o.get("playerIndex", me))
        sub = None
        if pk is not None:
            try:
                if t == Opt.TOOL_CARD:
                    sub = pk["tools"][o["toolIndex"]]
                else:
                    sub = pk["energyCards"][o["energyIndex"]]
            except (IndexError, KeyError, TypeError):
                sub = None
        return sub, pk
    if t == Opt.SKILL:
        return {"id": o["cardId"], "serial": o.get("serial", 0)}, None
    if t in (Opt.RETREAT, Opt.ATTACK):
        p, _, _ = me_opp(obs)
        return (p["active"][0] if p["active"] else None), None
    return None, None


def card(cid):
    return CARDS.get(cid)


def is_pokemon(cid):
    c = CARDS.get(cid)
    return c is not None and c["cardType"] == CardType.POKEMON


def energy_satisfies(attached: list[int], cost: list[int]) -> bool:
    """Can energies `attached` (EnergyType codes) pay attack `cost`?"""
    pool = list(attached)
    colorless = 0
    for e in cost:
        if e == 0:
            colorless += 1
            continue
        for alt in (e, 10, 11 if e in (5, 7) else -1):
            if alt in pool:
                pool.remove(alt)
                break
        else:
            return False
    return len(pool) >= colorless


def energies_missing(attached, cost) -> int:
    """Fewest extra (any-type) energies needed to pay `cost`."""
    for k in range(0, len(cost) + 1):
        if energy_satisfies(list(attached) + [10] * k, cost):
            return k
    return len(cost)


def count_in(cards_list, cid):
    return sum(1 for c in (cards_list or []) if c and c["id"] == cid)


# Attacks whose damage depends on the game state (by attack id).
DISCARD_ENERGY_ATTACK, DECK_ENERGY_ATTACK = 1042, 1046


def estimate_damage(obs, attack_id, attacker=None) -> float:
    """Expected damage of an attack against the opponent's Active, incl. weakness."""
    a = ATTACKS.get(attack_id)
    if a is None:
        return 0.0
    p, opp, _ = me_opp(obs)
    dmg = float(a["damage"])
    energy_in_discard = sum(1 for c in p["discard"] if c["id"] == 3)
    if attack_id == DISCARD_ENERGY_ATTACK:  # 20 damage per basic Energy in the discard pile
        dmg = 20.0 * energy_in_discard
    elif attack_id == DECK_ENERGY_ATTACK:  # 100 per Energy among the top 6 cards of the deck
        known = (p["hand"] or []) + p["discard"]
        for pk in p["active"] + p["bench"]:
            known += pk["energyCards"]
        energy_total = sum(1 for c in SAMPLE_DECK_IDS if c == 3)
        energy_left = max(0, energy_total - sum(1 for c in known if c["id"] == 3))
        deck_n = max(1, p["deckCount"])
        dmg = 100.0 * min(6, deck_n) * energy_left / deck_n
    if attacker is None and p["active"]:
        attacker = p["active"][0]
    if opp["active"] and attacker is not None:
        dc = CARDS.get(opp["active"][0]["id"], {})
        ac = CARDS.get(attacker["id"], {})
        if dc.get("weakness") is not None and dc.get("weakness") == ac.get("energyType"):
            dmg *= 2
        if dc.get("resistance") is not None and dc.get("resistance") == ac.get("energyType"):
            dmg = max(0.0, dmg - 30)
    return dmg


def best_attack_damage(obs, pk, ready_only=True) -> float:
    c = CARDS.get(pk["id"])
    if not c:
        return 0.0
    best = 0.0
    for aid in c["attacks"]:
        if ready_only and not energy_satisfies(pk["energies"], ATTACKS[aid]["energies"]):
            continue
        best = max(best, estimate_damage(obs, aid, pk))
    return best


def prize_value(cid) -> int:
    c = CARDS.get(cid, {})
    if c.get("megaEx"):
        return 3
    if c.get("ex"):
        return 2
    return 1


from .engine import SAMPLE_DECK as SAMPLE_DECK_IDS  # noqa: E402
