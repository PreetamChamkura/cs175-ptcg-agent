"""Thin, fast wrapper around the cabt native engine (kaggle-environments).

The Kaggle `interpreter` keeps one global battle. For training we drive the
native library directly through ctypes, which lets one process hold many
battles at once (each battle is just a pointer).
"""
from __future__ import annotations

import ctypes
import json
import os
import random
from dataclasses import dataclass, field

from kaggle_environments.envs.cabt import cabt as _cabt
from kaggle_environments.envs.cabt.cg import sim as _sim

LIB = _sim.Battle.lib

# The official sample deck shipped with the cabt environment. Both players use it
# in a mirror match.
SAMPLE_DECK: list[int] = list(_cabt.deck)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# ---------------------------------------------------------------- enums
class Sel:  # SelectType
    MAIN, CARD, ATTACHED_CARD, CARD_OR_ATTACHED, ENERGY, SKILL, ATTACK, EVOLVE, COUNT, YES_NO, SPECIAL = range(11)


class Ctx:  # SelectContext (subset that matters for rules)
    MAIN = 0
    SETUP_ACTIVE = 1
    SETUP_BENCH = 2
    SWITCH = 3
    TO_ACTIVE = 4
    TO_BENCH = 5
    TO_FIELD = 6
    TO_HAND = 7
    DISCARD = 8
    TO_DECK = 9
    TO_DECK_BOTTOM = 10
    ATTACH_TO = 22
    DISCARD_ENERGY = 30
    IS_FIRST = 41
    MULLIGAN = 42
    N = 49


class Opt:  # OptionType
    NUMBER, YES, NO, CARD, TOOL_CARD, ENERGY_CARD, ENERGY, PLAY, ATTACH, EVOLVE, ABILITY, DISCARD, RETREAT, ATTACK, END, SKILL, SPECIAL = range(17)
    STOP = 17  # pseudo-option added by us to end a multi-select early
    N = 18


class Area:
    DECK, HAND, DISCARD, ACTIVE, BENCH, PRIZE, STADIUM, ENERGY, TOOL, PRE_EVOLUTION, PLAYER, LOOKING = range(1, 13)
    N = 13


class CardType:
    POKEMON, ITEM, TOOL, SUPPORTER, STADIUM, BASIC_ENERGY, SPECIAL_ENERGY = range(7)


N_ENERGY_TYPES = 12


# ---------------------------------------------------------------- card db
def _load_db():
    cpath, apath = os.path.join(DATA_DIR, "cards.json"), os.path.join(DATA_DIR, "attacks.json")
    if not (os.path.exists(cpath) and os.path.exists(apath)):
        os.makedirs(DATA_DIR, exist_ok=True)
        for name, path in (("AllCard", cpath), ("AllAttack", apath)):
            f = getattr(LIB, name)
            f.restype, f.argtypes = ctypes.c_char_p, []
            with open(path, "wb") as fh:
                fh.write(f())
    with open(cpath) as f:
        cards = {c["cardId"]: c for c in json.load(f)}
    with open(apath) as f:
        attacks = {a["attackId"]: a for a in json.load(f)}
    return cards, attacks


CARDS, ATTACKS = _load_db()
N_CARD_IDS = max(CARDS) + 1
N_ATTACK_IDS = max(ATTACKS) + 1


# ---------------------------------------------------------------- battles
def normalize(obs: dict) -> dict:
    """Drop face-down (None) Pokémon from active/bench lists, in place. Idempotent."""
    cur = obs.get("current")
    if cur:
        for pl in cur["players"]:
            for k in ("active", "bench"):
                if pl.get(k):
                    pl[k] = [x for x in pl[k] if x is not None]
                elif pl.get(k) is None:
                    pl[k] = []
            if pl.get("discard") is None:
                pl["discard"] = []
    return obs


def _decode(ptr) -> dict:
    sd = LIB.GetBattleData(ptr)
    return normalize(json.loads(sd.json.decode()))


class EngineError(RuntimeError):
    pass


@dataclass
class Battle:
    """One game. `obs` is the observation for the player who must act now."""

    deck0: list[int] = field(default_factory=lambda: SAMPLE_DECK)
    deck1: list[int] = field(default_factory=lambda: SAMPLE_DECK)
    ptr: int | None = None
    obs: dict | None = None
    n_decisions: int = 0

    def start(self) -> dict:
        cards = self.deck0 + self.deck1
        arg = (ctypes.c_int * len(cards))(*cards)
        sd = LIB.BattleStart(arg)
        if not sd.battlePtr:
            raise EngineError(f"BattleStart failed (errorPlayer={sd.errorPlayer}, type={sd.errorType})")
        self.ptr = sd.battlePtr
        self.obs = _decode(self.ptr)
        return self.obs

    def select(self, choice: list[int]) -> dict:
        arg = (ctypes.c_int * len(choice))(*choice)
        err = LIB.Select(self.ptr, arg, len(choice))
        if err != 0:
            raise EngineError(f"Select({choice}) failed with code {err}")
        self.n_decisions += 1
        self.obs = _decode(self.ptr)
        return self.obs

    @property
    def done(self) -> bool:
        return self.obs is not None and self.obs["current"]["result"] >= 0

    @property
    def result(self) -> int:
        """0 / 1 = that player won, 2 = draw, -1 = ongoing."""
        return self.obs["current"]["result"]

    @property
    def to_move(self) -> int:
        return self.obs["current"]["yourIndex"]

    def close(self):
        if self.ptr:
            LIB.BattleFinish(self.ptr)
            self.ptr = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def is_first_decision(obs: dict) -> bool:
    s = obs["select"]
    return s is not None and s["context"] == Ctx.IS_FIRST


def first_player_answer(obs: dict, want_first_player: int) -> list[int]:
    """Answer the 'go first?' YES/NO so that `want_first_player` goes first.

    The evaluation harness controls who goes first so matchups are exactly
    balanced (half first, half second); agents never learn this decision.
    """
    s = obs["select"]
    me = obs["current"]["yourIndex"]
    want_yes = want_first_player == me
    for i, o in enumerate(s["option"]):
        if (o["type"] == Opt.YES) == want_yes:
            return [i]
    return [0]


def play_game(agents, first_player: int | None = None, max_decisions: int = 5000, rng=random):
    """Play one full game between agents[0] (seat 0) and agents[1] (seat 1).

    Agents expose `act(obs) -> list[int]` and optional `reset()` / `game_over(result, seat)`.
    Returns the engine result (0, 1 or 2) and the number of decisions.
    """
    if first_player is None:
        first_player = rng.randrange(2)
    for a in agents:
        if hasattr(a, "reset"):
            a.reset()
    b = Battle()
    obs = b.start()
    try:
        while not b.done:
            if b.n_decisions > max_decisions:
                return 2, b.n_decisions  # treat runaway games as draws
            if is_first_decision(obs):
                choice = first_player_answer(obs, first_player)
            else:
                choice = agents[b.to_move].act(obs)
            obs = b.select(choice)
        res = b.result
        for seat, a in enumerate(agents):
            if hasattr(a, "game_over"):
                a.game_over(res, seat)
        return res, b.n_decisions
    finally:
        b.close()
