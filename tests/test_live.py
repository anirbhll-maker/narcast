"""Live forecasts must feed the model exactly what it saw in training."""
import numpy as np
import pandas as pd
import pytest

from narcast import dataset, fwi, live
from narcast.download import NODE_LATS, NODE_LONS, POWER_VARS


def test_fwi_can_resume_from_a_saved_state():
    rng = np.random.default_rng(0)
    n = 60
    args = [rng.uniform(15, 38, (n, 3)), rng.uniform(15, 80, (n, 3)), rng.uniform(0, 30, (n, 3)),
            rng.exponential(1.5, (n, 3)) * (rng.random((n, 3)) < 0.3)]
    months = np.full(n, 6)
    whole = fwi.run(*args, months)
    start = [whole[k][29] for k in ("ffmc", "dmc", "dc")]
    rest = fwi.run(*[a[30:] for a in args], months[30:], start)
    assert np.allclose(rest["fwi"], whole["fwi"][30:], rtol=1e-3, atol=1e-2)


def test_weather_gap_is_filled_and_bias_corrected():
    dates = pd.date_range("2026-01-01", periods=20)
    nodes = len(NODE_LATS) * len(NODE_LONS)
    raw = np.full((20, len(POWER_VARS), nodes), 10.0) + np.arange(20)[:, None, None] * 0.1
    recent = raw[:, :len(live.RECENT)].copy()
    recent[:, 0] += 2.0  # the other source is 2 degrees too warm
    raw[17:] = np.nan
    land = np.ones((len(NODE_LATS), len(NODE_LONS)), bool)
    wx, last = live.merge_weather(raw, recent, dates, land)
    assert last == dates[16]
    assert wx["T2M_MAX"][19] == pytest.approx(11.9, abs=1e-3)
    assert np.isfinite(wx["GWETROOT"]).all()


def test_missing_weather_stops_the_forecast():
    dates = pd.date_range("2026-01-01", periods=30)
    nodes = len(NODE_LATS) * len(NODE_LONS)
    raw = np.full((30, len(POWER_VARS), nodes), 10.0)
    raw[5:] = np.nan
    recent = np.full((30, len(live.RECENT), nodes), np.nan)
    recent[:5] = 10.0
    with pytest.raises(RuntimeError):
        live.merge_weather(raw, recent, dates, np.ones((len(NODE_LATS), len(NODE_LONS)), bool))


@pytest.mark.skipif(not (dataset.RAW / "power").exists(), reason="raw data not downloaded")
def test_live_features_equal_training_features():
    """Replay 2025 through the live path and compare with the training cube, day for day."""
    dates = pd.date_range("2012-01-01", "2025-12-31")
    mask, wx, count, maps = dataset.land_mask(), dataset.load_weather(dates), dataset.load_fires(dates), dataset.static_maps()
    full = dataset.features(dates, wx, count, mask, maps)
    k = dates.year == 2025
    past = dates[~k]
    first = np.flatnonzero(k)[0]
    fire = (count >= dataset.MIN_PIXELS).astype(float)
    months = [np.flatnonzero(past.month == m) for m in range(1, 13)]
    prior = {"fwi": np.stack([full["fwi"][i].mean(0) for i in months]),
             "soil": np.stack([full["soil_root"][i].mean(0) for i in months]),
             "fire": np.stack([(fire[i].sum(0) + 30 * 0.014) / (len(i) + 30) for i in months])}
    replay = dataset.features(dates[k], {n: v[k] for n, v in wx.items()}, count[k], mask, maps,
                              start=[full[c][first - 1] for c in ("ffmc", "dmc", "dc")], prior=prior)
    for name in full:
        assert np.allclose(replay[name][200:][:, mask], full[name][k][200:][:, mask], rtol=1e-2, atol=2e-2), name
