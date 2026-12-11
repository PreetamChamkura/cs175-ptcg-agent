"""Gameplay video: one full game of the submitted agent against the rule-based expert.

The board is drawn from the engine's own observations, one frame per decision.
Cards are shown by category, stage and HP only, with no card names or artwork,
because the competition rules do not allow sharing Pokémon elements.

    python -m ptcg.gameplay_video record --seed 11      # play and save games
    (the engine shuffles with its own random source, so a seed does not replay
    the same game: keep the saved JSON of the game you want to show)
    python -m ptcg.gameplay_video render GAME.json      # draw frames, encode mp4
    python -m ptcg.gameplay_video render GAME.json --stills DIR   # PNGs only
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import shutil
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

from .engine import CARDS, Area, CardType, Ctx, Opt
from .obsutil import card_at

W, H, FPS = 1920, 1080, 30
FFMPEG = os.environ.get("FFMPEG", "/opt/miniconda3/bin/ffmpeg")
AGENT_SEAT = 0
NAMES = {0: "Agent", 1: "Expert"}

# ---------------------------------------------------------------- style
TABLE, ZONE = "#141c26", "#1b2531"
LINE, MUTE, TEXT, TEXT2 = "#2f3b4a", "#7c8a9b", "#f4f6f8", "#b8c2ce"
SIDE = {0: "#4c9aff", 1: "#ff8a3d"}  # agent blue, expert orange
HILITE, DMG = "#ffd23f", "#ef4444"
FACE, FACE_INK = "#f5f3ee", "#1d232b"
CAT = {  # chip colors by card category
    "Pokémon": "#facc15", "Item": "#a78bfa", "Tool": "#84cc16", "Supporter": "#f472b6",
    "Stadium": "#2dd4bf", "Energy": "#38bdf8",
}
_F = "/System/Library/Fonts/HelveticaNeue.ttc"


def font(size, bold=False):
    return ImageFont.truetype(_F, size, index=1 if bold else 0)


# ---------------------------------------------------------------- card labels (no names)
def stage(cid):
    c = CARDS[cid]
    s = "Stage 2" if c["stage2"] else "Stage 1" if c["stage1"] else "Basic"
    return s + (" ex" if c["ex"] or c["megaEx"] else "")


def category(cid):
    t = CARDS[cid]["cardType"]
    return {CardType.POKEMON: "Pokémon", CardType.ITEM: "Item", CardType.TOOL: "Tool",
            CardType.SUPPORTER: "Supporter", CardType.STADIUM: "Stadium"}.get(t, "Energy")


def label(cid):
    c = CARDS[cid]
    if c["cardType"] == CardType.POKEMON:
        return f"{stage(cid)} ({c['hp']} HP)"
    if c["aceSpec"]:
        return "ACE SPEC Item"
    return {CardType.SPECIAL_ENERGY: "Special Energy"}.get(c["cardType"], category(cid))


def chip_label(cid):
    c = CARDS[cid]
    return f"{stage(cid)} {c['hp']}" if c["cardType"] == CardType.POKEMON else label(cid)


def a(lbl):
    return ("an " if lbl[0] in "AEIOU" else "a ") + lbl


def listing(cids):
    """'2 Energy and a Supporter'"""
    counts = {}
    for c in cids:
        counts[label(c)] = counts.get(label(c), 0) + 1
    parts = [a(k) if n == 1 else f"{n} {k}" + ("" if k.endswith("Energy") or ")" in k else "s")
             for k, n in counts.items()]
    if not parts:
        return "a card"
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


# ---------------------------------------------------------------- recording
def record(seeds, ckpt, out_dir):
    import numpy as np

    from .agents import RuleAgent
    from .engine import Battle, first_player_answer, is_first_decision
    from .policy_agent import PolicyAgent, load_policy

    model = load_policy(ckpt)
    os.makedirs(out_dir, exist_ok=True)
    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        agent, expert = PolicyAgent(model, greedy=True), RuleAgent()
        b, rec = Battle(), []
        obs = b.start()
        while not b.done and b.n_decisions < 3000:
            if is_first_decision(obs):
                ch = first_player_answer(obs, seed % 2)
            else:
                ch = (agent if b.to_move == AGENT_SEAT else expert).act(obs)
            rec.append({"obs": copy.deepcopy(obs), "choice": ch})
            obs = b.select(ch)
        rec.append({"obs": copy.deepcopy(obs), "choice": None})
        cur = obs["current"]
        print(f"seed {seed}: winner {cur['result']}, {len(rec)} decisions, {cur['turn']} turns, "
              f"prizes left {[len(p['prize']) for p in cur['players']]}")
        json.dump(rec, open(os.path.join(out_dir, f"game_{seed}.json"), "w"))
        b.close()


# ---------------------------------------------------------------- game reading
def on_field(cur, p):
    pl = cur["players"][p]
    return [("active", i, m) for i, m in enumerate(pl["active"])] + \
           [("bench", i, m) for i, m in enumerate(pl["bench"])]


def events(pre, post):
    """Damage, knockouts and prizes between two states."""
    dmg, kos, prizes = {}, [], {}
    for p in (0, 1):
        before = {m["serial"]: m for _, _, m in on_field(pre, p)}
        after = {m["serial"]: m for _, _, m in on_field(post, p)}
        under = {e["serial"] for m in after.values() for e in m.get("preEvolution") or []}
        for s, m in before.items():
            if s in after and after[s]["hp"] < m["hp"]:
                dmg[s] = m["hp"] - after[s]["hp"]
            elif s not in after and s not in under:
                kos.append((p, m))
        taken = len(pre["players"][p]["prize"]) - len(post["players"][p]["prize"])
        if taken > 0:
            prizes[p] = taken
    return dmg, kos, prizes


def describe(obs, choice):
    """(caption, kind, serials to highlight) for one decision, from the mover's view."""
    s, cur = obs["select"], obs["current"]
    me = cur["yourIndex"]
    opts = [s["option"][k] for k in choice if k < len(s["option"])]
    if s["context"] == Ctx.IS_FIRST:
        return f"Coin flip: the {NAMES[cur['yourIndex'] if any(o['type'] == Opt.YES for o in opts) else 1 - me].lower()} goes first", "setup", set()
    o = opts[0] if opts else {"type": Opt.STOP}
    t, hi = o["type"], set()
    at = lambda area, idx, pl=me: card_at(obs, area, idx, pl)  # noqa: E731
    if t == Opt.PLAY:
        c = at(Area.HAND, o["index"])
        if CARDS[c["id"]]["cardType"] == CardType.POKEMON:
            return f"puts {a(label(c['id']))} on its Bench", "play", {c["serial"]}
        return f"plays {a(label(c['id']))}", "play", hi
    if t in (Opt.ATTACH, Opt.EVOLVE):
        c, tgt = at(o["area"], o["index"]), at(o["inPlayArea"], o["inPlayIndex"])
        where = "Active" if o["inPlayArea"] == Area.ACTIVE else "Benched"
        if t == Opt.EVOLVE:
            return f"evolves its {where} {stage(tgt['id'])} into a {label(c['id'])}", "evolve", {c["serial"]}
        return f"attaches {a(label(c['id']))} to its {where} {label(tgt['id'])}", "attach", {tgt["serial"]}
    if t == Opt.ABILITY:
        if o.get("area") == Area.STADIUM:
            return "uses the Stadium in play", "play", hi
        c = at(o["area"], o["index"])
        return f"uses an ability of its {label(c['id'])}", "play", {c["serial"]}
    if t == Opt.RETREAT:
        c = cur["players"][me]["active"][0]
        return f"retreats its Active {label(c['id'])}", "play", {c["serial"]}
    if t == Opt.ATTACK:
        c = cur["players"][me]["active"][0]
        return f"attacks with its {label(c['id'])}", "attack", {c["serial"]}
    if t == Opt.END:
        return "ends its turn", "end", hi
    if t in (Opt.YES, Opt.NO):
        return f"answers {'yes' if t == Opt.YES else 'no'}", "setup", hi
    if t == Opt.CARD and opts[0].get("area") == Area.PRIZE:
        n = sum(x["type"] == Opt.CARD for x in opts)
        return f"takes {n} prize card{'s' if n > 1 else ''}", "prize", hi
    if t == Opt.CARD:
        cs = [at(x["area"], x["index"], x.get("playerIndex", me)) for x in opts if x["type"] == Opt.CARD]
        cs = [c for c in cs if c]
        ids, one = [c["id"] for c in cs], (label(cs[0]["id"]) if cs else "a card")
        hi = {c["serial"] for c in cs}
        ctx = s["context"]
        if ctx == Ctx.SETUP_ACTIVE:
            return f"places {a(one)} as its starting Active", "setup", hi
        if ctx == Ctx.SETUP_BENCH:
            return f"places {listing(ids)} on its Bench", "setup", hi
        if ctx == Ctx.TO_HAND:
            src = "deck" if opts[0]["area"] == Area.DECK else "discard pile"
            return f"takes {listing(ids)} from its {src}", "search", hi
        if ctx == Ctx.DISCARD:
            return f"discards {listing(ids)}", "search", hi
        if ctx in (Ctx.SWITCH, Ctx.TO_ACTIVE):
            return f"moves its {one} up to Active", "play", hi
        if ctx == Ctx.TO_BENCH:
            return f"puts {listing(ids)} on its Bench", "play", hi
        if ctx == Ctx.ATTACH_TO:
            if cs and CARDS[cs[0]["id"]]["cardType"] == CardType.POKEMON:
                return f"attaches the Energy to its {one}", "attach", hi
            src = {Area.DECK: "deck", Area.DISCARD: "discard pile"}.get(opts[0]["area"], "hand")
            return f"attaches {listing(ids)} from its {src}", "attach", hi
        return f"chooses {listing(ids)}", "search", hi
    return "makes a choice", "search", hi


DURATION = {"setup": 0.8, "search": 0.65, "play": 1.0, "attach": 1.0, "evolve": 1.4,
            "attack": 2.2, "end": 0.7, "prize": 0.8}


def build_frames(rec):
    """One frame spec per decision: the state after it, its caption and its effects."""
    frames, hands = [], {0: None, 1: None}
    for i in range(len(rec) - 1):
        pre, post = rec[i]["obs"], rec[i + 1]["obs"]
        mover = pre["current"]["yourIndex"]
        cap, kind, hi = describe(pre, rec[i]["choice"])
        dmg, kos, prizes = events(pre["current"], post["current"])
        extra = []
        for s, d in dmg.items():
            extra.append(f"{d} damage")
        for p, m in kos:
            extra.append(f"knocks out the {NAMES[p].lower()}'s {label(m['id'])}" if p != mover
                         else f"its {label(m['id'])} is knocked out")
        for p, n in prizes.items():
            if kind == "prize" and p == mover:
                continue
            extra.append(f"{NAMES[p].lower()} takes {n} prize card{'s' if n > 1 else ''}")
        dur = DURATION[kind] + (1.0 if kos or prizes else 0) + (0.5 if dmg and kind != "attack" else 0)
        for st in (pre, post):  # last known hands, kept only while the count still matches
            for p in (0, 1):
                pl = st["current"]["players"][p]
                if pl.get("hand") is not None and len(pl["hand"]) == pl["handCount"]:
                    hands[p] = [c["id"] for c in pl["hand"]]
        cur = post["current"]
        shown = {p: hands[p] if hands[p] is not None and len(hands[p]) == cur["players"][p]["handCount"] else None
                 for p in (0, 1)}
        frames.append(dict(cur=cur, turn=pre["current"]["turn"], mover=mover, caption=cap,
                           extra=extra, hi=hi, dmg=dmg, dur=dur, hands=shown))
    return frames


# ---------------------------------------------------------------- drawing
def rrect(d, box, r, fill=None, outline=None, width=1):
    d.rounded_rectangle(box, r, fill=fill, outline=outline, width=width)


def text(d, xy, s, size, color=TEXT, bold=False, anchor="la"):
    d.text(xy, s, font=font(size, bold), fill=color, anchor=anchor)


def card_back(d, x, y, w, h, color):
    rrect(d, (x, y, x + w, y + h), 8, fill="#26374a", outline=color, width=2)
    rrect(d, (x + 6, y + 6, x + w - 6, y + h - 6), 5, outline="#3c536c", width=2)


def pokemon(d, x, y, w, h, m, side, hi=False, dmg=None):
    if hi:
        rrect(d, (x - 7, y - 7, x + w + 7, y + h + 7), 16, outline=HILITE, width=6)
    rrect(d, (x, y, x + w, y + h), 12, fill=FACE, outline=SIDE[side], width=3)
    ex = CARDS[m["id"]]["ex"] or CARDS[m["id"]]["megaEx"]
    rrect(d, (x + 3, y + 3, x + w - 3, y + 38), 10, fill="#e9b949" if ex else "#a9c1d9")
    text(d, (x + w / 2, y + 21), stage(m["id"]), 20, FACE_INK, True, "mm")
    big = h > 220
    text(d, (x + w / 2, y + (92 if big else 80)), str(m["hp"]), 50 if big else 40, FACE_INK, True, "mm")
    text(d, (x + w / 2, y + (130 if big else 112)), f"of {m['maxHp']} HP", 18, "#5b6470", False, "mm")
    frac = max(0, m["hp"]) / m["maxHp"]
    bx0, bx1, by = x + 14, x + w - 14, y + (152 if big else 132)
    rrect(d, (bx0, by, bx1, by + 12), 6, fill="#d9d6cf")
    col = "#22c55e" if frac > 0.5 else "#f59e0b" if frac > 0.25 else DMG
    if frac > 0:
        rrect(d, (bx0, by, bx0 + max(12, (bx1 - bx0) * frac), by + 12), 6, fill=col)
    ne = len(m.get("energies") or [])
    ey = y + h - 30
    for k in range(min(ne, 6)):
        cx = x + 22 + k * 26
        d.ellipse((cx - 10, ey - 10, cx + 10, ey + 10), fill=CAT["Energy"], outline="#0e7490", width=2)
    if ne > 6:
        text(d, (x + 22 + 6 * 26, ey), f"+{ne - 6}", 18, FACE_INK, True, "lm")
    if m.get("tools"):
        rrect(d, (x + w - 62, ey - 13, x + w - 10, ey + 13), 6, fill=CAT["Tool"])
        text(d, (x + w - 36, ey), "Tool", 16, FACE_INK, True, "mm")
    if dmg:
        cx, cy = x + w + 4, y - 4
        d.ellipse((cx - 44, cy - 44, cx + 44, cy + 44), fill=DMG, outline="#ffffff", width=3)
        text(d, (cx, cy), f"-{dmg}", 30, "#ffffff", True, "mm")


def slot(d, x, y, w, h):
    rrect(d, (x, y, x + w, y + h), 12, outline=LINE, width=2)


def chip(d, x, y, w, cid):
    cat = category(cid)
    rrect(d, (x, y, x + w, y + 30), 7, fill="#223041", outline=CAT[cat], width=2)
    d.rectangle((x + 2, y + 6, x + 8, y + 24), fill=CAT[cat])
    text(d, (x + 16, y + 15), chip_label(cid), 17, TEXT, False, "lm")


AW, AH, BW, BH = 210, 280, 160, 210  # active and bench card sizes
FX0, FX1 = 380, 1540                  # field columns


def zone(d, f, p):
    cur, top = f["cur"], p != AGENT_SEAT
    pl = cur["players"][p]
    y0, y1 = (74, 486) if top else (500, 912)
    rrect(d, (20, y0, W - 20, y1), 18, fill=ZONE)
    # who
    tag = "EXPERT  ·  rule-based baseline" if top else "AGENT  ·  PPO from BC (our Kaggle submission)"
    text(d, (44, y0 + 30), tag, 22, SIDE[p], True, "lm")
    # field: Active on the left, Bench to its right, centred in the zone
    mid = y0 + 228
    ax, act_y = FX0, mid - AH / 2
    if pl["active"]:
        m = pl["active"][0]
        pokemon(d, ax, act_y, AW, AH, m, p, m["serial"] in f["hi"], f["dmg"].get(m["serial"]))
    else:
        slot(d, ax, act_y, AW, AH)
    text(d, (ax, act_y - 18), "ACTIVE", 18, MUTE, True, "lm")
    bx0, bench_y = FX0 + AW + 70, mid - BH / 2
    text(d, (bx0, bench_y - 18), "BENCH", 18, MUTE, True, "lm")
    for k in range(pl["benchMax"]):
        bx = bx0 + k * (BW + 20)
        if k < len(pl["bench"]):
            m = pl["bench"][k]
            pokemon(d, bx, bench_y, BW, BH, m, p, m["serial"] in f["hi"], f["dmg"].get(m["serial"]))
        else:
            slot(d, bx, bench_y, BW, BH)
    # left column: deck, discard, hand
    lx, ly = 44, y0 + 62
    card_back(d, lx, ly, 62, 84, SIDE[p])
    text(d, (lx + 78, ly + 28), f"{pl['deckCount']}", 30, TEXT, True, "lm")
    text(d, (lx + 78, ly + 62), "in deck", 18, TEXT2, False, "lm")
    text(d, (lx + 190, ly + 28), f"{len(pl['discard'])}", 30, TEXT, True, "lm")
    text(d, (lx + 190, ly + 62), "discarded", 18, TEXT2, False, "lm")
    hy = ly + 108
    text(d, (lx, hy), f"Hand: {pl['handCount']} card{'s' if pl['handCount'] != 1 else ''}", 20, TEXT2, True, "lm")
    hand = f["hands"][p]
    for k in range(min(pl["handCount"], 12)):
        hx, hy2 = lx + (k % 2) * 160, hy + 22 + (k // 2) * 36
        if hand is not None:
            chip(d, hx, hy2, 150, hand[k])
        else:
            rrect(d, (hx, hy2, hx + 150, hy2 + 30), 7, fill="#26374a", outline="#3c536c", width=2)
    if pl["handCount"] > 12:
        text(d, (lx, hy + 22 + 6 * 36 + 10), f"+{pl['handCount'] - 12} more", 17, TEXT2)
    # right column: prizes
    rx, ry = 1580, y0 + 62
    left = len(pl["prize"])
    text(d, (rx, ry + 4), "Prize cards left", 20, TEXT2, True, "lm")
    text(d, (W - 50, ry + 4), str(left), 40, SIDE[p], True, "rm")
    for k in range(6):
        px, py = rx + (k % 3) * 100, ry + 36 + (k // 3) * 118
        if k < left:
            card_back(d, px, py, 84, 108, SIDE[p])
        else:
            rrect(d, (px, py, px + 84, py + 108), 8, outline=LINE, width=2)


def draw(f, total_turns=None):
    img = Image.new("RGB", (W, H), TABLE)
    d = ImageDraw.Draw(img)
    cur, mover = f["cur"], f["mover"]
    text(d, (40, 38), f"Turn {f['turn']}" if f["turn"] > 0 else "Setup", 28, TEXT, True, "lm")
    text(d, (170, 38), f"{NAMES[mover]} to move", 28, SIDE[mover], True, "lm")
    text(d, (W - 40, 38), "A full game on the competition engine  ·  same 60-card deck for both sides", 22, TEXT2,
         False, "rm")
    for p in (1, 0):
        zone(d, f, p)
    if cur["stadium"]:
        st = cur["stadium"][0]
        rrect(d, (560, 18, 900, 58), 10, fill="#223041", outline=CAT["Stadium"], width=2)
        text(d, (730, 38), f"Stadium in play ({NAMES[st['playerIndex']].lower()}'s)", 19, TEXT, True, "mm")
    # caption bar
    rrect(d, (20, 926, W - 20, H - 20), 18, fill="#0d131a", outline=LINE, width=2)
    if f["caption"].startswith("Coin flip"):
        nx = 52
    else:
        d.ellipse((52, 966, 76, 990), fill=SIDE[mover])
        text(d, (96, 978), NAMES[mover], 36, SIDE[mover], True, "lm")
        nx = 96 + d.textlength(NAMES[mover] + " ", font=font(36, True))
    line = f["caption"]
    text(d, (nx, 978), line, 36, TEXT, False, "lm")
    if f["extra"]:
        ex = ", ".join(f["extra"])
        ex = ex[0].upper() + ex[1:]
        text(d, (W - 52, 978), ex, 34, HILITE, True, "rm")
    return img


def title_card(lines, sub=None):
    img = Image.new("RGB", (W, H), TABLE)
    d = ImageDraw.Draw(img)
    y = 380 if sub else 470
    for k, (s, size, col, bold) in enumerate(lines):
        text(d, (W / 2, y), s, size, col, bold, "mm")
        y += size + 34
    for s in sub or []:
        text(d, (W / 2, y + 20), s, 28, TEXT2, False, "mm")
        y += 46
    return img


# ---------------------------------------------------------------- main
def render(game, out, stills=None, win_rate=None):
    rec = json.load(open(game))
    frames = build_frames(rec)
    final = rec[-1]["obs"]["current"]
    winner = final["result"]
    turns = final["turn"]
    taken = 6 - len(final["players"][winner]["prize"]) if winner in (0, 1) else 0
    intro = title_card(
        [("Watch the agent play", 76, TEXT, True),
         ("One full game against the rule-based expert", 40, TEXT2, False)],
        ["Agent (blue, bottom): PPO from BC, 500k steps, the model submitted to Kaggle",
         "Expert (orange, top): the rule-based baseline it was tested against",
         "Cards are labelled by type and HP. Nothing is scripted: the network picks every agent move."])
    how = "all 6 prize cards" if taken == 6 else (f"{taken} prize cards, then the expert had no Pokémon left"
                                                 if winner == AGENT_SEAT else "")
    outro = title_card(
        [(f"{NAMES[winner]} wins on turn {turns}", 76, SIDE.get(winner, TEXT), True),
         (f"It took {how}" if how else "", 40, TEXT2, False)],
        [f"Over 500 games the agent beat this expert {win_rate}" if win_rate else ""])
    seq = [(intro, 5.0)] + [(draw(f), f["dur"]) for f in frames]
    seq[-1] = (seq[-1][0], seq[-1][1] + 1.5)
    seq.append((outro, 5.0))
    tmp = stills or tempfile.mkdtemp()
    os.makedirs(tmp, exist_ok=True)
    lst = []
    for k, (img, dur) in enumerate(seq):
        p = os.path.join(tmp, f"f{k:03d}.png")
        img.save(p)
        lst.append(f"file '{p}'\nduration {dur:.2f}")
    print(f"{len(seq)} frames, {sum(d for _, d in seq):.0f} s")
    if stills:
        return
    lp = os.path.join(tmp, "list.txt")
    open(lp, "w").write("\n".join(lst) + f"\nfile '{os.path.join(tmp, f'f{len(seq) - 1:03d}.png')}'\n")
    total = sum(d for _, d in seq)
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lp,
                    "-vf", f"fps={FPS},format=yuv420p,fade=t=in:st=0:d=0.5,fade=t=out:st={total - 0.6:.2f}:d=0.6",
                    "-t", f"{total:.2f}", "-c:v", "libx264", "-crf", "18", "-preset", "slow", "-movflags", "+faststart", out], check=True)
    shutil.rmtree(tmp)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--seed", type=int, nargs="+", default=[11])
    r.add_argument("--ckpt", default="runs/budget/ppo_bc_s0/ckpt_500k.pt")
    r.add_argument("--out-dir", default="presentation/games")
    v = sub.add_parser("render")
    v.add_argument("game")
    v.add_argument("--out", default="presentation/gameplay_video.mp4")
    v.add_argument("--stills")
    v.add_argument("--win-rate", default=None, help='e.g. "60.8% of the time"')
    args = ap.parse_args()
    if args.cmd == "record":
        record(args.seed, args.ckpt, args.out_dir)
    else:
        render(args.game, args.out, args.stills, args.win_rate)


if __name__ == "__main__":
    main()
