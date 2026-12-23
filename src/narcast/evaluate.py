"""Blend, calibrate, then score once on the held-out years 2022-2025.

The blend weight and the calibration are fitted on 2019-2021 forecasts only.
Writes reports/results.json, the figures, and data/processed/final.npz.
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from .config import PROC, REPORTS, TEST_YEARS, VALID_YEARS
from .dataset import Cube, observed
from .metrics import block_bootstrap, capture, interval, score
from .models import logit, sigmoid
from .train import MODELS


def load(name, years):
    return np.concatenate([np.load(PROC / "preds" / f"{name}_{y}.npy") for y in years])


class Calibrated:
    """Weighted mean of the two models' log-odds, then Platt scaling."""

    def fit(self, a, b, y, year):
        def mean_ap(w):
            z = w * logit(a) + (1 - w) * logit(b)
            return np.mean([average_precision_score(y[year == k].ravel(), z[year == k].ravel())
                            for k in np.unique(year)])
        self.w = float(max(np.linspace(0, 1, 11), key=mean_ap))
        z = self.w * logit(a) + (1 - self.w) * logit(b)
        platt = LogisticRegression().fit(z.reshape(-1, 1), y.ravel())
        self.a, self.b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
        return self

    def __call__(self, a, b):
        return sigmoid(self.a * (self.w * logit(a) + (1 - self.w) * logit(b)) + self.b)


def reliability(p, y, bins=8):
    edges = np.concatenate([[0], np.geomspace(0.002, 0.6, bins - 1), [1]])
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (p >= lo) & (p < hi)
        if y[s].sum() >= 5:
            out.append([float(p[s].mean()), float(y[s].mean()), int(s.sum())])
    return out


def main():
    cube = Cube()
    m = cube.mask
    seen = observed(cube.target)
    va, te = np.isin(cube.year, VALID_YEARS) & seen, np.isin(cube.year, TEST_YEARS) & seen

    def forecasts(name, years):
        return load(name, years)[seen[np.isin(cube.year, years)]][:, m]

    yv, yt = cube.y[va][:, m].astype(float), cube.y[te][:, m].astype(float)
    week = cube.target[te].astype("datetime64[W]").astype(int)
    blend = Calibrated().fit(forecasts("gbm", VALID_YEARS), forecasts("convgru", VALID_YEARS), yv, cube.year[va])

    test = {n: forecasts(n, TEST_YEARS) for n in MODELS}
    test["narcast"] = blend(test["gbm"], test["convgru"])
    ref = test["climatology"]
    # A cell with no fire pixel at all today: predicting there is a real forecast, not persistence.
    fresh = (cube.col("fire_1d")[te][:, m] == 0)

    res = {"test_years": TEST_YEARS, "valid_years": VALID_YEARS, "cells": int(m.sum()),
           "outage_days": [str(d) for d in cube.target[~seen & np.isin(cube.year, VALID_YEARS + TEST_YEARS)]],
           "blend": {"gbm_weight": blend.w, "platt_slope": blend.a, "platt_intercept": blend.b},
           "test_fires": int(yt.sum()), "base_rate": float(yt.mean()),
           "fresh_share": float((yt * fresh).sum() / yt.sum()), "models": {}, "by_year": {}, "paired": {}}
    boot = block_bootstrap({n: p for n, p in test.items() if not n.startswith("gbm_")}, yt, week)
    for n, p in test.items():
        r = score(p, yt, ref)
        r["ap_new"] = float(average_precision_score(yt[fresh], p[fresh]))
        r["capture5_new"] = float(capture(p, yt * fresh))
        if not n.startswith("gbm_"):
            r["ap_ci"], r["capture5_ci"] = interval(boot[n][:, 0]), interval(boot[n][:, 1])
        res["models"][n] = r
        print(f"{n:18s}", {k: np.round(v, 4).tolist() for k, v in r.items()}, flush=True)
    for other in ("climatology", "fwi", "fwi_local", "logistic", "gbm", "convgru"):
        gain = boot["narcast"] - boot[other]
        res["paired"][other] = {"ap": interval(gain[:, 0]), "capture5": interval(gain[:, 1])}
    year = cube.year[te]
    for k in TEST_YEARS:
        res["by_year"][k] = {"fires": int(yt[year == k].sum()),
                             **{n: score(test[n][year == k], yt[year == k], ref[year == k])
                                for n in ("climatology", "fwi_local", "logistic", "narcast")}}
    shares = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
    res["capture_curve"] = {"share": shares, **{n: [float(capture(test[n], yt, s)) for s in shares]
                                                for n in ("narcast", "logistic", "fwi_local", "fwi", "climatology")}}
    res["reliability"] = reliability(test["narcast"], yt)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    years = VALID_YEARS + TEST_YEARS
    kept = np.isin(cube.year, years)
    p = np.zeros((int(kept.sum()), *m.shape), np.float32)
    p[:, m] = blend(load("gbm", years)[:, m], load("convgru", years)[:, m])
    np.savez(PROC / "final.npz", p=p, days=np.flatnonzero(kept))
    print("paired", json.dumps(res["paired"]), "\nblend", res["blend"], "\nreliability", res["reliability"])
    print("by year", {k: (v["fires"], *[round(v[n]["ap"], 3) for n in ("fwi_local", "logistic", "narcast")])
                      for k, v in res["by_year"].items()})


if __name__ == "__main__":
    main()
