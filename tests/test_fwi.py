"""Reference values: Van Wagner & Pickett (1985), first day of the published test series."""
import numpy as np
import pytest

from narcast import fwi

A = np.array


def test_reference_day():
    f = fwi.ffmc(A([17.0]), A([42.0]), A([25.0]), A([0.0]), A([85.0]))
    p = fwi.dmc(A([17.0]), A([42.0]), A([0.0]), A([6.0]), 4)
    d = fwi.dc(A([17.0]), A([0.0]), A([15.0]), 4)
    i, b = fwi.isi(A([25.0]), f), fwi.bui(p, d)
    assert f[0] == pytest.approx(87.692980, abs=1e-3)
    assert p[0] == pytest.approx(8.545051, abs=1e-3)
    assert d[0] == pytest.approx(19.014, abs=1e-3)
    assert i[0] == pytest.approx(10.853661, abs=1e-3)
    assert b[0] == pytest.approx(8.490427, abs=1e-3)
    assert fwi.fwi(i, b)[0] == pytest.approx(10.096371, abs=1e-3)


def test_rain_lowers_danger_and_drought_raises_it():
    n = 40
    base = dict(temp=np.full((n, 1), 32.0), rh=np.full((n, 1), 25.0), wind=np.full((n, 1), 15.0))
    months = np.full(n, 7)
    dry = np.zeros((n, 1))
    wet = dry.copy()
    wet[-1] = 30.0
    a, b = fwi.run(**base, rain=dry, months=months), fwi.run(**base, rain=wet, months=months)
    assert a["fwi"][-1, 0] > a["fwi"][5, 0]
    assert b["fwi"][-1, 0] < 0.5 * a["fwi"][-1, 0]
    assert all(np.isfinite(v).all() for v in a.values())
