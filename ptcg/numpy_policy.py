"""Numpy re-implementation of PointerPolicy's policy head (for Kaggle submission)."""
from __future__ import annotations

import numpy as np

from .encoder import STATIC_CARD


def _relu(x):
    return np.maximum(x, 0)


class NumpyPolicy:
    def __init__(self, w):
        self.w = {k: np.asarray(w[k], np.float32) for k in w.files} if hasattr(w, "files") else w
        self.static = STATIC_CARD

    def _lin(self, name, x):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def card_vec(self, ids):
        x = np.concatenate([self.w["card_emb.weight"][ids], self.static[ids]], -1)
        return _relu(self._lin("card_proj", x)) * (ids > 0)[..., None]

    def _mean_cards(self, ids):
        v = self.card_vec(ids)
        return v.sum(-2) / max(1, int((ids > 0).sum()))

    def logits(self, s):
        slots = self._lin("slot_net.2", _relu(self._lin("slot_net.0", np.concatenate([self.card_vec(s["slot_ids"]), s["slot_f"]], -1))))
        present = (s["slot_ids"] > 0)[:, None].astype(np.float32)
        slots = slots * present
        my_bench = slots[1:6].sum(0) / max(1.0, present[1:6].sum())
        opp_bench = slots[7:12].sum(0) / max(1.0, present[7:12].sum())
        x = np.concatenate([s["g"], slots[0], my_bench, slots[6], opp_bench, self._mean_cards(s["hand"]),
                            self._mean_cards(s["mydisc"]), self._mean_cards(s["oppdisc"]), self.card_vec(s["sets"]).reshape(-1)])
        h = _relu(self._lin("state_net.2", _relu(self._lin("state_net.0", x))))
        ids = s["opt_ids"]
        o = np.concatenate([s["opt_f"].astype(np.float32), self.card_vec(ids[:, 0]), self.card_vec(ids[:, 1]),
                            self.w["atk_emb.weight"][ids[:, 2]]], -1)
        o = _relu(self._lin("opt_net.2", _relu(self._lin("opt_net.0", o))))
        hh = np.broadcast_to(h, o.shape)
        z = self._lin("score.2", _relu(self._lin("score.0", np.concatenate([hh, o, hh * o], -1))))[:, 0]
        return np.where(s["mask"], z, -1e9)

    def argmax(self, s):
        return int(np.argmax(self.logits(s)))
