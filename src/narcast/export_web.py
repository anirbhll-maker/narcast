"""Pack the held-out forecasts for the static demo (docs/data.js).

Each cell-day costs 3 bytes: risk, FWI and the main reason behind the risk.
"""
import base64
import json

import numpy as np

from . import models
from .config import DOCS, LATS, LONS, PROC, REPORTS, TEST_YEARS, VALID_YEARS
from .dataset import Cube, load_wilayas
from .train import FWI, HISTORY, PRIOR, STATIC, WEATHER
from .tune import folds

GROUPS = [("Météo et sécheresse", FWI + WEATHER), ("Feux actifs récents", HISTORY),
          ("Passé du lieu", PRIOR), ("Terrain et végétation", STATIC), ("Période de l'année", ["doy"])]
FRENCH = {"Algiers": "Alger", "Bejaia": "Béjaïa", "Bordj Bou Arreridj": "Bordj Bou Arréridj"}


def b64(a):
    return base64.b64encode(a.astype(np.uint8).tobytes()).decode()


def quantise(p):
    """Log scale over [1e-4, 1] in 0..255."""
    return np.round(255 * (np.log10(np.clip(p, 1e-4, 1)) + 4) / 4)


def main_reasons(cube, days):
    """Variable group that raises each forecast the most (TreeSHAP). Slow, so kept on disk."""
    path = PROC / "reasons.npy"
    if path.exists() and path.stat().st_mtime > (PROC / "cube.npz").stat().st_mtime:
        return np.load(path)
    column = {n: i for i, n in enumerate(cube.names)}
    reason = np.empty((len(days), int(cube.mask.sum())), np.uint8)
    for year, train, test in folds(cube, VALID_YEARS + TEST_YEARS):
        contrib = models.train_gbm(cube, train).predict(cube.rows(test)[0], pred_contrib=True)
        grouped = np.stack([contrib[:, [column[n] for n in names]].sum(1) for _, names in GROUPS], 1)
        reason[np.isin(days, test)] = grouped.argmax(1).reshape(len(test), -1)
    np.save(path, reason)
    return reason


def main():
    from shapely.geometry import Point, box

    cube = Cube()
    m = cube.mask
    z = np.load(PROC / "final.npz")
    days, p = z["days"], z["p"][:, m]
    reason = main_reasons(cube, days)
    wilayas = [(FRENCH.get(n.strip("\u200e "), n.strip("\u200e ")), g) for n, g in load_wilayas()]
    cells = []
    for r, c in zip(*np.nonzero(m)):
        point = Point(LONS[c], LATS[r])
        name = min(wilayas, key=lambda w: w[1].distance(point))[0]
        cells.append([int(r), int(c), name])
    view = box(-2.6, 34.4, 9.0, 37.4)
    outlines = []
    for name, g in wilayas:
        g = g.buffer(0).intersection(view).simplify(0.015)
        for part in getattr(g, "geoms", [g]):
            if part.geom_type == "Polygon" and part.area > 0.002:
                outlines.append([[round(x, 3), round(y, 3)] for x, y in part.exterior.coords])

    pixels = cube.pixels[days][:, m]
    fires = [[[int(i), int(row[i])] for i in np.flatnonzero(row)] for row in pixels]
    data = {"dates": [str(d) for d in cube.target[days]], "cells": cells, "outlines": outlines,
            "groups": [g for g, _ in GROUPS], "risk": b64(quantise(p)),
            "fwi": b64(np.clip(cube.col("fwi")[days][:, m], 0, 127) * 2), "reason": b64(reason), "fires": fires,
            "results": json.loads((REPORTS / "results.json").read_text(encoding="utf-8"))}
    DOCS.mkdir(exist_ok=True)
    text = "window.NARCAST=" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";"
    (DOCS / "data.js").write_text(text, encoding="utf-8")
    print(f"docs/data.js: {len(text) / 1e6:.2f} MB, {len(days)} days")


if __name__ == "__main__":
    main()
