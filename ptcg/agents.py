"""Baseline agents: uniform random and a hand-written rule-based expert.

The cabt package ships only `random` and `first` agents, so the rule-based
expert used for behavior cloning is written here for the sample deck.
"""
from __future__ import annotations

import random

from .engine import ATTACKS, CARDS, Area, CardType, Ctx, Opt, Sel, normalize
from .obsutil import (best_attack_damage, card_at, energies_missing, estimate_damage, me_opp, option_refs,
                      prize_value)


class RandomAgent:
    name = "random"

    def __init__(self, rng=None):
        self.rng = rng or random.Random()

    def act(self, obs):
        s = obs["select"]
        n = len(s["option"])
        k = self.rng.randint(s["minCount"], min(s["maxCount"], n))
        return self.rng.sample(range(n), k)


def _pk_readiness(obs, pk):
    """How useful a Pokémon is in the Active spot right now."""
    c = CARDS.get(pk["id"], {})
    dmg = best_attack_damage(obs, pk, ready_only=True)
    need = min((energies_missing(pk["energies"], ATTACKS[a]["energies"]) for a in c.get("attacks", [])), default=9)
    return dmg + 0.2 * pk["hp"] - 25 * need + (40 if c.get("megaEx") else 0)


# Card ids of the sample deck that the expert treats specially. Cards are referred
# to by id and role only (competition rules: card names are not reproduced).
EVOLVING_BASIC = (418, 722)  # Basic Pokémon that evolves into the deck's Mega ex (723)
SUPPORT_BASIC = (721,)  # the deck's other Basic attacker
DRAW_SUPPORTER = (1227,)  # Supporter: shuffle hand in, draw
EVOLUTION_SEARCH_ITEM = (1145,)  # Item: search the deck for an evolution card
POKEMON_SEARCH_ITEM = (1121,)  # Item: discard 2, search for a Pokémon
ACE_SPEC_ITEM = (1092,)  # ACE SPEC Item: discard 3, search for several Trainers


class RuleAgent:
    """Greedy priority-based player for the sample deck.

    Main phase: evolve > bench basics > search items > supporter > attach energy
    > tool/stadium > switch to a ready attacker > attack (prefer KOs) > end.
    Sub-selections (search, discard, switch targets...) use a card-value table.
    """

    name = "rule"

    def __init__(self, rng=None):
        self.rng = rng or random.Random()

    # ------------------------------------------------------------ helpers
    def card_value(self, obs, cid):
        """Value of having card `cid` in hand right now (higher = keep / fetch)."""
        p, opp, me = me_opp(obs)
        c = CARDS.get(cid)
        if c is None:
            return 0.0
        in_play = p["active"] + p["bench"]
        hand = p["hand"] or []
        n_snover_play = sum(1 for pk in in_play if pk["id"] == 722)
        n_mega_hand = sum(1 for h in hand if h["id"] == 723)
        if c["cardType"] == CardType.POKEMON:
            if c.get("basic") and len(in_play) <= 2:
                return 10.0  # a thin board loses to "no Active Pokémon"
            if c.get("megaEx"):
                return 9.0 if n_snover_play > n_mega_hand else (5.0 if n_mega_hand == 0 else 2.0)
            if cid in EVOLVING_BASIC:
                return 7.0 if len(in_play) < 4 else 3.0
            if cid in SUPPORT_BASIC:
                return 6.0 if len(in_play) < 3 else 2.5
            return 4.0
        if c["cardType"] == CardType.SUPPORTER:
            if cid in DRAW_SUPPORTER:
                return 6.0 if len(hand) <= 4 else 3.5
            return 5.0
        if c["cardType"] == CardType.ITEM:
            if cid in EVOLUTION_SEARCH_ITEM:
                return 6.0 if n_snover_play and not n_mega_hand else 3.0
            if cid in POKEMON_SEARCH_ITEM:
                return 5.0
            if cid in ACE_SPEC_ITEM:
                return 4.0
            return 3.0
        if c["cardType"] == CardType.TOOL:
            return 4.0
        if c["cardType"] == CardType.STADIUM:
            return 3.5 if not obs["current"]["stadium"] else 1.0
        if c["cardType"] in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY):
            n_energy_hand = sum(1 for h in hand if CARDS.get(h["id"], {}).get("cardType") == CardType.BASIC_ENERGY)
            return 4.5 if n_energy_hand == 0 else 1.5  # discarded Energy powers the Basic attacker's attack
        return 1.0

    def _attach_target_score(self, obs, pk, is_active):
        c = CARDS.get(pk["id"], {})
        atks = c.get("attacks", [])
        need = min((energies_missing(pk["energies"], ATTACKS[a]["energies"]) for a in atks), default=0)
        max_need = max((energies_missing(pk["energies"], ATTACKS[a]["energies"]) for a in atks), default=0)
        s = 0.0
        if max_need == 0:
            return -5.0  # already fully powered
        s += 10 if need > 0 else 4
        if is_active:
            s += 6
        if c.get("megaEx"):
            s += 8
        if pk["id"] == 722:  # will evolve into the Mega ex
            s += 5
        return s

    # ------------------------------------------------------------ main phase
    def score_main(self, obs, o):
        p, opp, me = me_opp(obs)
        cur = obs["current"]
        t = o["type"]
        ref, tgt = option_refs(obs, o)
        rc = CARDS.get(ref["id"]) if ref else None
        hand = p["hand"] or []
        if t == Opt.EVOLVE:
            return 100 + (10 if o.get("inPlayArea") == Area.ACTIVE else 0) + (len(tgt["energies"]) if tgt else 0)
        if t == Opt.PLAY and rc is not None:
            ct = rc["cardType"]
            rid = ref["id"]
            if ct == CardType.POKEMON:
                n_in_play = len(p["active"]) + len(p["bench"])
                return 90 if n_in_play < 4 else (50 if n_in_play < 6 else -1)
            if rid in EVOLUTION_SEARCH_ITEM:
                n_snover = sum(1 for pk in p["active"] + p["bench"] if pk["id"] == 722)
                n_mega = sum(1 for h in hand if h["id"] == 723)
                return 85 if n_snover > n_mega else 20
            if rid in POKEMON_SEARCH_ITEM:
                return 80 if len(hand) >= 4 else 25
            if rid in ACE_SPEC_ITEM:
                return 45 if len(hand) >= 6 else 5
            if ct == CardType.SUPPORTER:
                if rid in DRAW_SUPPORTER:
                    return 70 if len(hand) <= 5 else 30
                return 72  # the other Supporter: fetch a Trainer
            if ct == CardType.STADIUM:
                return 50 if not cur["stadium"] else 5
            return 40
        if t == Opt.ATTACH and rc is not None and tgt is not None:
            if rc["cardType"] == CardType.TOOL:
                return 55 if o.get("inPlayArea") == Area.ACTIVE else 35
            return 60 + self._attach_target_score(obs, tgt, o.get("inPlayArea") == Area.ACTIVE)
        if t in (Opt.ABILITY, Opt.RETREAT):
            # switching (Stadium ability / retreat): only if a benched Pokémon is clearly better
            if not p["active"] or not p["bench"]:
                return -10
            act = _pk_readiness(obs, p["active"][0])
            best = max(_pk_readiness(obs, b) for b in p["bench"])
            gain = best - act
            if t == Opt.ABILITY:
                return 75 if gain > 30 else -10
            return 38 if gain > 60 else -10
        if t == Opt.ATTACK:
            dmg = estimate_damage(obs, o["attackId"])
            ko = opp["active"] and dmg >= opp["active"][0]["hp"]
            return 30 + (20 if ko else 0) + dmg / 50.0
        if t == Opt.END:
            return 0
        return 10

    # ------------------------------------------------------------ sub-selections
    def score_option(self, obs, o):
        s = obs["select"]
        ctx = s["context"]
        t = o["type"]
        p, opp, me = me_opp(obs)
        if t == Opt.YES:
            return 1.0
        if t == Opt.NO:
            return 0.0
        if t == Opt.NUMBER:
            return o["number"]
        ref, tgt = option_refs(obs, o)
        if t == Opt.CARD and ref is not None:
            mine = o.get("playerIndex", me) == me
            cid = ref["id"]
            c = CARDS.get(cid, {})
            if ctx == Ctx.SETUP_ACTIVE:
                return {721: 3.0, 722: 2.0}.get(cid, 1.0) + c.get("hp", 0) / 1000
            if ctx == Ctx.SETUP_BENCH:
                return 1.0
            if ctx in (Ctx.SWITCH, Ctx.TO_ACTIVE):
                if "hp" in ref and mine:
                    return _pk_readiness(obs, ref)
                if "hp" in ref:  # choosing opponent's new active: weakest / most prizes
                    return -ref["hp"] + 50 * prize_value(cid)
                return 0.0
            if ctx in (Ctx.DISCARD, Ctx.TO_DECK, Ctx.TO_DECK_BOTTOM):
                if not mine:
                    return self.card_value(obs, cid)
                return -self.card_value(obs, cid)  # discard least valuable first
            # TO_HAND, TO_FIELD, TO_BENCH, ATTACH_TO, ... : take the most valuable
            if "hp" in ref and not mine:
                return -ref["hp"]
            return self.card_value(obs, cid)
        if t in (Opt.ENERGY, Opt.ENERGY_CARD, Opt.TOOL_CARD):
            mine = o.get("playerIndex", me) == me
            return 0.0 if mine else 1.0
        return 0.0

    def act(self, obs):
        normalize(obs)
        s = obs["select"]
        opts = s["option"]
        n = len(opts)
        if s["type"] == Sel.MAIN:
            scores = [self.score_main(obs, o) for o in opts]
        else:
            scores = [self.score_option(obs, o) for o in opts]
        # small random tie-break so the expert data is not fully deterministic
        order = sorted(range(n), key=lambda i: (scores[i], self.rng.random()), reverse=True)
        lo, hi = s["minCount"], min(s["maxCount"], n)
        if s["type"] == Sel.MAIN or hi <= 1:
            k = max(lo, 1) if hi >= 1 else 0
            if hi == 1 and lo == 0 and s["type"] != Sel.MAIN and scores[order[0]] < 0:
                k = 0
        else:
            k = hi if s["context"] in (Ctx.SETUP_BENCH, Ctx.TO_HAND, Ctx.TO_BENCH, Ctx.TO_FIELD) else lo
            k = max(k, lo)
        return order[:k]
