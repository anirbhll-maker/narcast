"""Rolling-origin forecasts: each year is predicted by models trained on earlier years only.

    python -m narcast.train                      # everything
    python -m narcast.train convgru 2022 2023    # one model, chosen years (to run in parallel)
"""
import copy
import sys

import numpy as np

from . import models
from .config import PROC, TEST_YEARS, VALID_YEARS
from .dataset import Cube
from .tune import folds

HISTORY = ["fire_1d", "fire_3d", "fire_7d", "fire_30d", "near_1d", "near_3d", "wide_3d", "region_1d", "region_7d"]
PRIOR = ["prior_cell", "prior_near"]
STATIC = ["tree", "shrub", "grass", "crop", "urban", "bare", "elevation", "ruggedness", "lat", "lon"]
FWI = ["ffmc", "dmc", "dc", "isi", "bui", "fwi", "fwi_7d", "fwi_anom"]
WEATHER = ["temp", "rh", "wind", "gust", "rain", "soil_top", "soil_root", "temp_3d", "rh_3d", "wind_3d",
           "rain_7d", "rain_30d", "rain_180d", "temp_trend", "soil_anom"]


def without(group):
    def fit_predict(cube, train, test):
        return models.gbm(cube, train, test, names=[n for n in cube.names if n not in group])
    return fit_predict


def gbm_known_weather(cube, train, test):
    """Upper bound: what if tomorrow's weather were known perfectly? Not a usable forecast."""
    nxt = np.minimum(np.arange(len(cube.target)) + 1, len(cube.target) - 1)
    nxt = np.where(cube.year[nxt] == cube.year, nxt, np.arange(len(nxt)))
    names = ["temp", "rh", "wind", "gust", "rain", "ffmc", "isi", "fwi"]
    ext = copy.copy(cube)
    ext.X = np.concatenate([cube.X, cube.X[nxt][..., [cube.names.index(n) for n in names]]], -1)
    ext.names = cube.names + [f"next_{n}" for n in names]
    return models.gbm(ext, train, test)


MODELS = {
    "climatology": models.climatology, "fwi": models.fwi_only, "fwi_local": models.fwi_local, "logistic": models.simple_logistic,
    "gbm": models.gbm, "convgru": models.convgru,
    "gbm_no_history": without(HISTORY), "gbm_no_prior": without(PRIOR), "gbm_no_static": without(STATIC),
    "gbm_no_fwi": without(FWI), "gbm_no_weather": without(FWI + WEATHER),
    "gbm_known_weather": gbm_known_weather,
}


def main(args):
    years = [int(a) for a in args if a.isdigit()] or VALID_YEARS + TEST_YEARS
    names = [a for a in args if not a.isdigit()] or list(MODELS)
    cube = Cube()
    (PROC / "preds").mkdir(exist_ok=True)
    for name in names:
        for year, train, test in folds(cube, years):
            np.save(PROC / "preds" / f"{name}_{year}.npy", MODELS[name](cube, train, test))
            print(name, year, "done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
