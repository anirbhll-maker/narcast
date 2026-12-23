"""The properties that would silently ruin the results if they broke."""
import numpy as np
import pandas as pd
import pytest

from narcast import dataset, metrics


def test_trailing_never_looks_ahead():
    x = np.zeros((10, 1, 1), np.float32)
    x[6] = 5
    s = dataset.trailing(x, 3)[:, 0, 0]
    assert s[:6].sum() == 0 and list(s[6:9]) == [5, 5, 5] and s[9] == 0


def test_prior_mean_uses_strictly_earlier_years():
    dates = pd.date_range("2012-01-01", "2014-12-31")
    x = (dates.year.to_numpy() == 2013).astype(np.float32)[:, None, None]
    out = dataset.prior_month_mean(x, dates)[:, 0, 0]
    assert out[dates.year <= 2013].max() == 0
    july = (dates.year == 2014) & (dates.month == 7)
    february = (dates.year == 2014) & (dates.month == 2)
    assert out[july] == pytest.approx(0.5)
    assert out[february] == pytest.approx(28 / 57)  # 2012 was a leap year: 29 + 28 days


def test_humidity_bounds():
    assert dataset.relative_humidity(np.array([20.0]), np.array([20.0]))[0] == pytest.approx(100)
    assert dataset.relative_humidity(np.array([40.0]), np.array([10.0]))[0] < 20


def test_box_counts_neighbours():
    x = np.zeros((1, 5, 5), np.float32)
    x[0, 2, 2] = 9
    assert dataset.box(x, 3)[0, 1, 1] == pytest.approx(9)
    assert dataset.box(x, 3)[0, 0, 0] == pytest.approx(0, abs=1e-5)


def test_capture_rewards_good_ranking():
    y = np.zeros((2, 100))
    y[:, 7] = 1
    assert metrics.capture(y + 0.0, y) == 1
    assert metrics.capture(1 - y, y) == 0


@pytest.fixture(scope="module")
def cube():
    path = dataset.PROC / "cube.npz"
    if not path.exists():
        pytest.skip("run `python -m narcast.dataset` first")
    return dataset.Cube(path)


def test_label_is_tomorrow(cube):
    """Today's fire count seen from day t + 1 must equal the label stored on day t."""
    today = np.expm1(cube.col("fire_1d"))[1:]
    consecutive = np.diff(cube.target).astype(int) == 1
    assert np.allclose(today[consecutive], cube.pixels[:-1][consecutive], rtol=1e-3)


def test_folds_train_on_the_past(cube):
    from narcast.tune import folds
    for year, train, test in folds(cube, [2019, 2025]):
        assert cube.target[train].max() < cube.target[test].min()
        assert set(cube.year[test]) == {year}


def test_known_satellite_outage_is_flagged(cube):
    days = np.array(["2022-07-26", "2022-08-01", "2022-08-11"], "datetime64[D]")
    assert dataset.observed(days).tolist() == [True, False, True]


def test_bootstrap_weights_equal_real_resampling():
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(0)
    y = (rng.random((40, 30)) < 0.1).astype(float)
    p = np.round(rng.random((40, 30)) + y / 3, 1)  # rounded to create ties
    week = np.arange(40) // 7
    got = metrics.block_bootstrap({"m": p}, y, week, n=5, jobs=1)["m"]
    for s in range(5):
        draw = np.random.default_rng(s).integers(6, size=6)
        idx = np.concatenate([np.flatnonzero(week == d) for d in draw])
        assert got[s, 0] == pytest.approx(average_precision_score(y[idx].ravel(), p[idx].ravel()))
        assert got[s, 1] == pytest.approx(metrics.capture(p[idx], y[idx]))
