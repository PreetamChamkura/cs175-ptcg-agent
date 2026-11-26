"""Pointer-style policy-value network.

The state encoder produces h; each legal option is embedded as o_i; the
policy logit for option i is MLP([h, o_i, h*o_i]). Illegal / padded options
get -inf before the softmax, so probability only goes to legal moves and the
same network handles any number of options.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import GLOBAL_DIM, OPT_DIM, SLOT_DIM, STATIC_CARD, STATIC_DIM
from .engine import N_ATTACK_IDS, N_CARD_IDS

CARD_EMB = 32
CARD_VEC = 64
SLOT_VEC = 128
H = 256


def mlp(i, h, o, n=2):
    layers, d = [], i
    for _ in range(n - 1):
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class PointerPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.card_emb = nn.Embedding(N_CARD_IDS, CARD_EMB, padding_idx=0)
        self.register_buffer("static", torch.as_tensor(STATIC_CARD))
        self.card_proj = nn.Linear(CARD_EMB + STATIC_DIM, CARD_VEC)
        self.atk_emb = nn.Embedding(N_ATTACK_IDS, 16, padding_idx=0)
        self.slot_net = mlp(CARD_VEC + SLOT_DIM, SLOT_VEC, SLOT_VEC)
        state_in = GLOBAL_DIM + 4 * SLOT_VEC + 6 * CARD_VEC
        self.state_net = nn.Sequential(nn.Linear(state_in, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())
        opt_in = OPT_DIM + 2 * CARD_VEC + 16
        self.opt_net = nn.Sequential(nn.Linear(opt_in, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())
        self.score = mlp(3 * H, 128, 1)
        self.value = mlp(H, H, 1)

    def card_vec(self, ids):
        x = torch.cat([self.card_emb(ids), self.static[ids]], -1)
        return F.relu(self.card_proj(x)) * (ids > 0).unsqueeze(-1)

    def _mean_cards(self, ids):
        v = self.card_vec(ids)
        n = (ids > 0).sum(-1, keepdim=True).clamp(min=1)
        return v.sum(-2) / n

    def state(self, b):
        slots = self.slot_net(torch.cat([self.card_vec(b["slot_ids"]), b["slot_f"]], -1))
        present = (b["slot_ids"] > 0).unsqueeze(-1).float()
        slots = slots * present
        my_act, opp_act = slots[:, 0], slots[:, 6]
        my_bench = slots[:, 1:6].sum(1) / present[:, 1:6].sum(1).clamp(min=1)
        opp_bench = slots[:, 7:12].sum(1) / present[:, 7:12].sum(1).clamp(min=1)
        sets = self.card_vec(b["sets"]).flatten(1)
        x = torch.cat([b["g"], my_act, my_bench, opp_act, opp_bench,
                       self._mean_cards(b["hand"]), self._mean_cards(b["mydisc"]), self._mean_cards(b["oppdisc"]), sets], -1)
        return self.state_net(x)

    def forward(self, b):
        """Returns masked logits [B, N] and value [B]."""
        h = self.state(b)
        ids = b["opt_ids"]
        o = torch.cat([b["opt_f"], self.card_vec(ids[..., 0]), self.card_vec(ids[..., 1]), self.atk_emb(ids[..., 2])], -1)
        o = self.opt_net(o)
        hh = h.unsqueeze(1).expand(-1, o.shape[1], -1)
        logits = self.score(torch.cat([hh, o, hh * o], -1)).squeeze(-1)
        logits = logits.masked_fill(~b["mask"], -1e9)
        return logits, self.value(h).squeeze(-1)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
