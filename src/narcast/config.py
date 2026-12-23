"""Single source of truth for the grid, the period and the paths."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
DOCS = ROOT / "docs"

# Forecast grid: 0.25 degree cells (about 25 km) over the Algerian Tell.
RES = 0.25
LAT0, LAT1 = 34.5, 37.25
LON0, LON1 = -2.25, 8.75
LATS = np.arange(LAT0, LAT1, RES) + RES / 2
LONS = np.arange(LON0, LON1, RES) + RES / 2
H, W = len(LATS), len(LONS)

YEARS = list(range(2012, 2026))
SEASON = (5, 10)  # May to October: when nearly all large fires happen

# Rolling-origin evaluation. Hyper-parameters are chosen on VALID_YEARS only;
# TEST_YEARS are scored once, by models that never saw them.
VALID_YEARS = [2019, 2020, 2021]
TEST_YEARS = [2022, 2023, 2024, 2025]
SEED = 42
