"""Hyper-parameter choice on the validation years only (2019-2021).

    python -m narcast.tune gbm
    python -m narcast.tune convgru
"""
import sys

import numpy as np

from . import models
from .config import VALID_YEARS
from .dataset import Cube
from .metrics import score


def folds(cube, years):
    for y in years:
        yield y, np.flatnonzero((cube.year < y) & (cube.year > 2012)), np.flatnonzero(cube.year == y)


def report(cube, label, preds):
    """Mean score over validation years, so one extreme season cannot decide alone."""
    s = [score(preds[y][:, cube.mask], cube.y[cube.year == y][:, cube.mask]) for y in VALID_YEARS]
    print(f"{label:58s}", " ".join(f"{k}={np.mean([r[k] for r in s]):.4f}" for k in s[0]),
          "| ap by year", [round(r["ap"], 3) for r in s], flush=True)


def tune_gbm(cube):
    grid = [dict(num_leaves=n, min_child_samples=m, learning_rate=0.03) for n in (7, 15, 31) for m in (200, 1000)]
    for g in grid:
        boosters = {y: (models.train_gbm(cube, tr, params=g, rounds=600), te) for y, tr, te in folds(cube, VALID_YEARS)}
        for rounds in (150, 300, 600):
            preds = {y: models.to_map(cube, te, b.predict(cube.rows(te)[0], num_iteration=rounds))
                     for y, (b, te) in boosters.items()}
            report(cube, f"gbm {g} rounds={rounds}", preds)


def tune_convgru(cube):
    hist = {y: models.convgru(cube, tr, te, epochs=models.EPOCHS, seeds=(0,), return_epochs=True)
            for y, tr, te in folds(cube, VALID_YEARS)}
    for e in range(models.EPOCHS):
        report(cube, f"convgru epoch={e + 1}/{models.EPOCHS}", {y: h[e] for y, h in hist.items()})


if __name__ == "__main__":
    {"gbm": tune_gbm, "convgru": tune_convgru}[sys.argv[1]](Cube())
