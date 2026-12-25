"""Canadian Forest Fire Weather Index System, vectorised over a grid.

Written from the equations of Van Wagner (1987), Forestry Technical Report 35.
Three moisture codes carry a memory from one day to the next:
FFMC (fine litter, hours), DMC (duff, weeks) and DC (deep layers, months).
They combine into ISI (spread), BUI (fuel available) and FWI (intensity).
"""
import numpy as np

# Monthly day-length factors for the northern mid-latitudes.
DMC_DAYLENGTH = np.array([6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8.0, 7.0, 6.0])
DC_DAYLENGTH = np.array([-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6])


def ffmc(temp, rh, wind, rain, prev):
    mo = 147.2 * (101.0 - prev) / (59.5 + prev)
    rf = np.maximum(rain - 0.5, 1e-9)
    wet = mo + 42.5 * rf * np.exp(-100.0 / (251.0 - mo)) * (1 - np.exp(-6.93 / rf))
    wet = wet + np.where(mo > 150.0, 0.0015 * (mo - 150.0) ** 2 * np.sqrt(rf), 0.0)
    mo = np.where(rain > 0.5, np.minimum(wet, 250.0), mo)

    heat = 0.18 * (21.1 - temp) * (1 - np.exp(-0.115 * rh))
    ed = 0.942 * rh**0.679 + 11.0 * np.exp((rh - 100.0) / 10.0) + heat
    ew = 0.618 * rh**0.753 + 10.0 * np.exp((rh - 100.0) / 10.0) + heat

    def rate(h):
        k = 0.424 * (1 - h**1.7) + 0.0694 * np.sqrt(wind) * (1 - h**8)
        return k * 0.581 * np.exp(0.0365 * temp)

    h = np.clip(rh / 100.0, 0, 1)
    drying = ed + (mo - ed) * 10.0 ** (-rate(h))
    wetting = ew - (ew - mo) * 10.0 ** (-rate(1 - h))
    m = np.where(mo > ed, drying, np.where(mo < ew, wetting, mo))
    return np.clip(59.5 * (250.0 - m) / (147.2 + m), 0.0, 101.0)


def dmc(temp, rh, rain, prev, month):
    k = 1.894 * (np.maximum(temp, -1.1) + 1.1) * (100.0 - rh) * DMC_DAYLENGTH[month - 1] * 1e-4
    re = 0.92 * np.maximum(rain, 1.5) - 1.27
    mo = 20.0 + np.exp(5.6348 - prev / 43.43)
    p = np.maximum(prev, 1e-9)
    b = np.where(prev <= 33, 100.0 / (0.5 + 0.3 * prev),
                 np.where(prev <= 65, 14.0 - 1.3 * np.log(p), 6.2 * np.log(p) - 17.2))
    mr = mo + 1000.0 * re / (48.77 + b * re)
    wet = np.maximum(244.72 - 43.43 * np.log(mr - 20.0), 0.0)
    return np.where(rain > 1.5, wet, prev) + k


def dc(temp, rain, prev, month):
    pe = np.maximum((0.36 * (np.maximum(temp, -2.8) + 2.8) + DC_DAYLENGTH[month - 1]) / 2.0, 0.0)
    rd = 0.83 * np.maximum(rain, 2.8) - 1.27
    q = 800.0 * np.exp(-prev / 400.0)
    wet = np.maximum(prev - 400.0 * np.log(1.0 + 3.937 * rd / q), 0.0)
    return np.where(rain > 2.8, wet, prev) + pe


def isi(wind, ffmc_):
    m = 147.2 * (101.0 - ffmc_) / (59.5 + ffmc_)
    return 0.208 * np.exp(0.05039 * wind) * 91.9 * np.exp(-0.1386 * m) * (1 + m**5.31 / 4.93e7)


def bui(dmc_, dc_):
    s = np.maximum(dmc_ + 0.4 * dc_, 1e-9)
    low = 0.8 * dmc_ * dc_ / s
    high = dmc_ - (1 - 0.8 * dc_ / s) * (0.92 + (0.0114 * dmc_) ** 1.7)
    return np.maximum(np.where(dmc_ <= 0.4 * dc_, low, high), 0.0)


def fwi(isi_, bui_):
    fd = np.where(bui_ <= 80, 0.626 * bui_**0.809 + 2.0,
                  1000.0 / (25.0 + 108.64 * np.exp(-0.023 * bui_)))
    b = 0.1 * isi_ * fd
    return np.where(b > 1, np.exp(2.72 * (0.434 * np.log(np.maximum(b, 1.0000001))) ** 0.647), b)


def run(temp, rh, wind, rain, months, start=(85.0, 6.0, 15.0)):
    """Run the system over time. Inputs are (days, ...) arrays, wind in km/h.

    `start` holds the FFMC, DMC and DC of the day before the first one.
    """
    shape = temp.shape[1:]
    f, p, d = (np.broadcast_to(np.asarray(v, float), shape) for v in start)
    keys = ("ffmc", "dmc", "dc", "isi", "bui", "fwi")
    out = {k: np.empty(temp.shape, np.float32) for k in keys}
    rh = np.clip(rh, 1.0, 100.0)
    for t in range(len(temp)):
        f = ffmc(temp[t], rh[t], wind[t], rain[t], f)
        p = dmc(temp[t], rh[t], rain[t], p, months[t])
        d = dc(temp[t], rain[t], d, months[t])
        i, b = isi(wind[t], f), bui(p, d)
        for k, v in zip(keys, (f, p, d, i, b, fwi(i, b))):
            out[k][t] = v
    return out
