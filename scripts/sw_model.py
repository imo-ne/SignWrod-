"""Le réseau GRU et le chargement de l'ensemble final (utilisé par les scripts 19, 20 et l'application)."""
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sw_utils import build_input


class Net(nn.Module):
    def __init__(self, d_in, n_cls, hidden=96):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Dropout(0.2))
        self.gru = nn.GRU(64, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(4 * hidden, n_cls)

    def forward(self, x, valid):
        o, _ = self.gru(self.proj(x))
        m = valid.unsqueeze(-1)
        mean = (o * m).sum(1) / m.sum(1).clamp(min=1.0)
        mx = o.masked_fill(m == 0, -1e4).max(1).values
        return self.out(self.drop(torch.cat([mean, mx], dim=1)))


def load_ensemble(paths):
    """Charge les modèles sauvegardés par le script 19 -> liste de (modèle, mu, sd)."""
    out = []
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = Net(ck["d_in"], len(ck["classes"]))
        m.load_state_dict(ck["state"])
        m.eval()
        out.append((m, ck["mu"], ck["sd"]))
    return out


def predict_proba(ensemble, X, hands, valid):
    """Moyenne des probabilités de tous les modèles. X (n, L, 49, 3), hands (n, L, 2), valid (n, L)."""
    ps = []
    with torch.no_grad():
        for m, mu, sd in ensemble:
            xb = (build_input(X, hands) - mu) / sd
            lg = m(torch.from_numpy(xb.astype(np.float32)), torch.from_numpy(valid.astype(np.float32)))
            ps.append(F.softmax(lg, dim=1).numpy())
    return np.mean(ps, axis=0)
