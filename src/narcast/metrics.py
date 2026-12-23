"""Metrics suited to rare events, with week-block bootstrap intervals."""
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score

ALERT_SHARE = 0.05  # crews can be pre-positioned on 5 % of cells each day


def capture(p, y, share=ALERT_SHARE):
    """Share of fires located in the `share` riskiest cells of their day. Inputs (days, cells)."""
    k = max(1, round(share * p.shape[1]))
    top = np.argpartition(-p, k - 1, axis=1)[:, :k]
    return np.take_along_axis(y, top, 1).sum() / max(y.sum(), 1)


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def score(p, y, ref=None):
    out = {"ap": average_precision_score(y.ravel(), p.ravel()), "auc": roc_auc_score(y.ravel(), p.ravel()),
           "capture5": capture(p, y), "brier": brier(p, y)}
    if ref is not None:
        out["bss"] = 1 - out["brier"] / brier(ref, y)
    return {k: float(v) for k, v in out.items()}


def _weighted_ap(p, y):
    """Average precision as a function of day weights, sorting the scores only once."""
    order = np.argsort(-p, axis=None, kind="stable")
    day = order // p.shape[1]
    hit = y.ravel()[order]
    last = np.append(np.flatnonzero(np.diff(p.ravel()[order])), len(order) - 1)  # end of each tie

    def ap(weight):
        w = weight[day]
        tp, seen = np.cumsum(w * hit)[last], np.cumsum(w)[last]
        return float(np.sum(np.diff(tp, prepend=0) * tp / np.maximum(seen, 1)) / tp[-1])
    return ap


def _boot_model(p, y, weights):
    ap = _weighted_ap(p, y)
    k = max(1, round(ALERT_SHARE * p.shape[1]))
    top = np.argpartition(-p, k - 1, axis=1)[:, :k]
    hits, fires = np.take_along_axis(y, top, 1).sum(1), y.sum(1)
    return np.array([(ap(w), (w @ hits) / (w @ fires)) for w in weights])


def block_bootstrap(preds, y, week, n=1000, jobs=4):
    """Resample whole weeks (neighbouring days are correlated); every model sees the same draws.

    Drawing a week twice is the same as giving its days a weight of two.
    Returns {model: array (n, 2)} holding average precision and capture for each draw,
    so differences between two models are paired.
    """
    names, block = np.unique(week, return_inverse=True)
    weights = np.stack([np.bincount(np.random.default_rng(s).integers(len(names), size=len(names)),
                                    minlength=len(names))[block] for s in range(n)]).astype(float)
    out = Parallel(jobs)(delayed(_boot_model)(p, y, weights) for p in preds.values())
    return dict(zip(preds, out))


def interval(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]
