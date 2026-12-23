"""The forecasting models. Each exposes fit_predict(cube, train_days, test_days) -> (days, H, W)."""
import lightgbm as lgb
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

from .config import SEED


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def to_map(cube, days, values):
    out = np.zeros((len(days), *cube.mask.shape), np.float32)
    out[:, cube.mask] = values.reshape(len(days), -1)
    return out


# --- Baselines -------------------------------------------------------------------

def climatology(cube, train, test):
    """How often did this cell burn in this month in earlier years?"""
    return cube.col("prior_cell")[test] * cube.mask


def fwi_only(cube, train, test):
    """The raw fire weather index, turned into a probability. It knows nothing about fuel."""
    return _logistic(cube, train, test, ["fwi"])


def fwi_local(cube, train, test):
    """FWI corrected by where fires usually happen: raw FWI peaks in the steppe, where little can burn."""
    return _logistic(cube, train, test, ["fwi", "prior_cell", "prior_near"])


def simple_logistic(cube, train, test):
    """Weather danger + local history + yesterday's fires: the baseline to beat."""
    return _logistic(cube, train, test, ["fwi", "prior_cell", "prior_near", "fire_1d", "near_1d", "region_1d"])


def _logistic(cube, train, test, names):
    X, y = cube.rows(train, names)
    Z, _ = cube.rows(test, names)

    def prep(a):
        return np.column_stack([logit(a[:, i]) if n.startswith("prior") else a[:, i]
                                for i, n in enumerate(names)])
    scale = StandardScaler().fit(prep(X))
    model = LogisticRegression(max_iter=500).fit(scale.transform(prep(X)), y)
    return to_map(cube, test, model.predict_proba(scale.transform(prep(Z)))[:, 1])


# --- Gradient boosting -----------------------------------------------------------

GBM = dict(objective="binary", learning_rate=0.03, num_leaves=7, min_child_samples=1000,
           feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
           verbosity=-1, seed=SEED, deterministic=True, force_row_wise=True)
GBM_ROUNDS = 300


def train_gbm(cube, train, names=None, params=None, rounds=GBM_ROUNDS):
    names = names or cube.names
    X, y = cube.rows(train, names)
    return lgb.train({**GBM, **(params or {})}, lgb.Dataset(X, y, feature_name=names), rounds)


def gbm(cube, train, test, names=None, params=None, rounds=GBM_ROUNDS):
    model = train_gbm(cube, train, names, params, rounds)
    return to_map(cube, test, model.predict(cube.rows(test, names or cube.names)[0]))


# --- Spatio-temporal network -----------------------------------------------------

STEPS = 5  # days of history read by the recurrent part
EPOCHS = 12


class ConvGRUCell(nn.Module):
    """A GRU whose matrix products are 3 x 3 convolutions, so memory stays a map."""

    def __init__(self, inp, hid):
        super().__init__()
        self.gates = nn.Conv2d(inp + hid, 2 * hid, 3, padding=1)
        self.cand = nn.Conv2d(inp + hid, hid, 3, padding=1)

    def forward(self, x, h):
        r, u = torch.sigmoid(self.gates(torch.cat([x, h], 1))).chunk(2, 1)
        new = torch.tanh(self.cand(torch.cat([x, r * h], 1)))
        return (1 - u) * h + u * new


class FireNet(nn.Module):
    """Pixel-wise encoder -> ConvGRU over the last days -> dilated context -> risk map."""

    def __init__(self, channels, hid=32):
        super().__init__()
        self.hid = hid
        self.encode = nn.Sequential(nn.Conv2d(channels, 48, 1), nn.GELU(), nn.Dropout2d(0.1),
                                    nn.Conv2d(48, hid, 1), nn.GELU())
        self.gru = ConvGRUCell(hid, hid)
        self.context = nn.Sequential(nn.Conv2d(hid, hid, 3, padding=2, dilation=2), nn.GELU())
        self.head = nn.Sequential(nn.Dropout2d(0.2), nn.Conv2d(3 * hid, 32, 1), nn.GELU(), nn.Conv2d(32, 1, 1))
        nn.init.constant_(self.head[-1].bias, -4.2)  # start near the 1.4 % base rate

    def forward(self, x):  # (batch, steps, channels, H, W)
        b, s, c, hh, ww = x.shape
        e = self.encode(x.reshape(b * s, c, hh, ww)).reshape(b, s, self.hid, hh, ww)
        h = e.new_zeros(b, self.hid, hh, ww)
        for t in range(s):
            h = self.gru(e[:, t], h)
        return self.head(torch.cat([e[:, -1], h, self.context(h)], 1)).squeeze(1)


def convgru(cube, train, test, epochs=EPOCHS, seeds=(0, 1), return_epochs=False):
    """Average of a few seeds. With return_epochs, also gives the forecast after every epoch."""
    skew = [i for i, n in enumerate(cube.names) if n.startswith(("prior", "rain"))]
    data = cube.X.copy()
    data[..., skew] = np.log1p(data[..., skew] * 10)
    ref = data[train][:, cube.mask]
    mean, std = ref.mean((0, 1)), ref.std((0, 1)) + 1e-6
    data = np.clip((data - mean) / std, -6, 6) * cube.mask[None, ..., None]
    data = torch.from_numpy(data.transpose(0, 3, 1, 2).copy())
    label = torch.from_numpy(cube.y.astype(np.float32))
    mask = torch.from_numpy(cube.mask)
    train, test = np.asarray(train), np.asarray(test)

    def batch(days):
        # Days before the start of a season are replaced by its first day.
        idx = days[:, None] - np.arange(STEPS - 1, -1, -1)
        first = np.searchsorted(cube.year, cube.year[days])
        return data[torch.from_numpy(np.maximum(idx, first[:, None]))]

    history = np.zeros((epochs, len(test), *cube.mask.shape), np.float32)
    for seed in seeds:
        torch.manual_seed(SEED + seed)
        rng = np.random.default_rng(SEED + seed)
        net = FireNet(data.shape[1])
        n_batches = int(np.ceil(len(train) / 16))
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.02)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=n_batches * epochs)
        for epoch in range(epochs):
            net.train()
            for days in np.array_split(rng.permutation(train), n_batches):
                out = net(batch(days))[:, mask]
                loss = nn.functional.binary_cross_entropy_with_logits(out, label[days][:, mask])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                plan.step()
            if return_epochs or epoch == epochs - 1:
                net.eval()
                with torch.no_grad():
                    p = [torch.sigmoid(net(batch(d))) for d in np.array_split(test, max(len(test) // 32, 1))]
                history[epoch] += (torch.cat(p) * mask).numpy() / len(seeds)
    return history if return_epochs else history[-1]
