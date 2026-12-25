"""Forecast for today and tomorrow, from live public data (no API key).

    python -m narcast.live prepare     # once: train the all-year model and score it
    python -m narcast.live             # every day: download, predict, write docs/live.js

The main study covers May to October. Live forecasts are needed all year, so this
uses a LightGBM trained on every month, scored separately for the two halves of the year.
"""
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import dataset, models
from .config import DOCS, H, LAT0, LON0, RAW, RES, ROOT, SEASON, TEST_YEARS, W, YEARS
from .download import NODE_LATS, NODE_LONS, POWER, POWER_VARS, _get
from .metrics import score

LIVE = ROOT / "live"
# NOAA-20 carries the same VIIRS instrument as Suomi-NPP, whose live feed is empty.
FIRES = ("https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/"
         "J1_VIIRS_C2_Northern_and_Central_Africa_7d.csv")
FORECAST = "https://api.open-meteo.com/v1/forecast"
# Open-Meteo name and bias correction ("add" an offset, "scale" by a ratio) for each variable.
RECENT = {"T2M_MAX": ("temperature_2m_max", "add"), "T2MDEW": ("dew_point_2m_mean", "add"),
          "WS10M": ("wind_speed_10m_mean", "scale"), "WS10M_MAX": ("wind_speed_10m_max", "scale"),
          "PRECTOTCORR": ("precipitation_sum", None)}
HEAT = 0.01  # degrees: size of the squares used to remember gas flares and factories


def heat_key(lat, lon):
    return np.round(np.asarray(lat) / HEAT).astype(int) * 100000 + np.round(np.asarray(lon) / HEAT).astype(int)


# --- Once: model and memory of the past ------------------------------------------

def prepare():
    dates, f, count, mask = dataset.load_all()
    names = list(f)
    X = np.stack([np.asarray(v, np.float32)[:-1][:, mask] for v in f.values()], -1)
    y = count[1:][:, mask] >= dataset.MIN_PIXELS
    target = dates[1:]
    seen = dataset.observed(target.strftime("%Y-%m-%d"))
    year, month = target.year.to_numpy(), target.month.to_numpy()

    def train(before):
        k = (year < before) & (year > YEARS[0]) & seen
        return lgb.train(models.GBM, lgb.Dataset(X[k].reshape(-1, len(names)), y[k].ravel(), feature_name=names),
                         models.GBM_ROUNDS)

    p, ref = np.zeros(y.shape), f["prior_cell"][:-1][:, mask]
    for t in TEST_YEARS:
        k = year == t
        p[k] = train(t).predict(X[k].reshape(-1, len(names))).reshape(-1, mask.sum())
    scores = {}
    summer = (month >= SEASON[0]) & (month <= SEASON[1])
    for label, part in (("may_oct", summer), ("nov_apr", ~summer)):
        k = np.isin(year, TEST_YEARS) & part & seen
        scores[label] = {"fires": int(y[k].sum()), "base_rate": float(y[k].mean()), "mean_forecast": float(p[k].mean()),
                         **score(p[k], y[k].astype(float), ref[k]),
                         "climatology": score(ref[k], y[k].astype(float))}
        print(label, json.dumps(scores[label]))

    LIVE.mkdir(exist_ok=True)
    train(YEARS[-1] + 1).save_model(LIVE / "model.txt")
    fire = (count >= dataset.MIN_PIXELS).astype(np.float32)
    by_month = [np.flatnonzero(dates.month == m) for m in range(1, 13)]
    heat = pd.concat([pd.read_csv(RAW / "firms" / f"{t}.csv", usecols=["latitude", "longitude", "type"]) for t in YEARS])
    heat = heat[(heat["type"] != 0) & (heat.latitude > LAT0)]
    np.savez_compressed(
        LIVE / "state.npz", mask=mask, land=dataset.land_nodes(dataset.load_nodes(dates)), start=np.stack([f[k][-1] for k in ("ffmc", "dmc", "dc")]),
        prior_fwi=np.stack([f["fwi"][i].mean(0) for i in by_month]).astype(np.float32),
        prior_soil=np.stack([f["soil_root"][i].mean(0) for i in by_month]).astype(np.float32),
        prior_fire=np.stack([(fire[i].sum(0) + 30 * 0.014) / (len(i) + 30) for i in by_month]).astype(np.float32),
        heat=np.unique(heat_key(heat.latitude, heat.longitude)),
        **{f"map_{k}": v for k, v in dataset.static_maps().items()})
    (LIVE / "scores.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")


# --- Every day --------------------------------------------------------------------

def recent_weather(dates, land):
    """NASA POWER up to its last published day, then bias-corrected Open-Meteo.

    POWER runs a few days late. Offsets are measured on the weeks where both exist.
    Soil wetness has no equivalent and keeps its last known value.
    """
    nodes = [(a, b) for a in NODE_LATS for b in NODE_LONS]
    raw = np.full((len(dates), len(POWER_VARS), len(nodes)), np.nan)
    cache, first = RAW / "live_power.npy", 0
    if cache.exists():  # only the last days change
        old = np.load(cache)
        if old.shape[1:] == raw.shape[1:] and 30 < len(old) <= len(dates):
            raw[:len(old)], first = old, len(old) - 30

    def power(node):
        r = _get(POWER, {"parameters": ",".join(POWER_VARS), "community": "AG", "format": "JSON",
                         "latitude": node[0], "longitude": node[1],
                         "start": dates[first].strftime("%Y%m%d"), "end": dates[-1].strftime("%Y%m%d")})
        p = r.json()["properties"]["parameter"]
        return [[p[v].get(d.strftime("%Y%m%d"), -999.0) for d in dates[first:]] for v in POWER_VARS]

    with ThreadPoolExecutor(5) as pool:
        raw[first:] = np.array(list(pool.map(power, nodes)), float).transpose(2, 1, 0)  # day, variable, node
    raw[raw <= -900] = np.nan
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, raw)

    recent = np.full((len(dates), len(RECENT), len(nodes)), np.nan)
    for i in range(0, len(nodes), 45):
        part = nodes[i:i + 45]
        r = _get(FORECAST, {"latitude": ",".join(str(a) for a, _ in part), "longitude": ",".join(str(b) for _, b in part),
                            "daily": ",".join(n for n, _ in RECENT.values()), "wind_speed_unit": "ms",
                            "past_days": 45, "forecast_days": 1, "timezone": "Africa/Algiers"}).json()
        for j, place in enumerate(r):
            day = dates.get_indexer(pd.DatetimeIndex(place["daily"]["time"]))
            for v, (name, _) in enumerate(RECENT.values()):
                recent[day[day >= 0], v, i + j] = np.array(place["daily"][name], float)[day >= 0]
    return merge_weather(raw, recent, dates, land)


def merge_weather(raw, recent, dates, land):
    on_land = np.broadcast_to(land.ravel(), raw.shape[1:])
    last = np.flatnonzero(~(np.isnan(raw) & on_land).any((1, 2))).max()
    out = raw.copy()
    for v, (name, (_, how)) in enumerate(RECENT.items()):
        k = POWER_VARS.index(name)
        a, b = raw[:last + 1, k], recent[:last + 1, v]
        both = ~np.isnan(a) & ~np.isnan(b)
        a, b = np.where(both, a, 0).sum(0) / both.sum(0), np.where(both, b, 0).sum(0) / both.sum(0)
        new = recent[last + 1:, v]
        out[last + 1:, k] = new + (a - b) if how == "add" else new * np.clip(a / b, 0.3, 3) if how == "scale" else new
    frame = pd.DataFrame(out.reshape(len(out), -1)).ffill(limit=20)
    if frame.isna().to_numpy()[:, on_land.ravel()].any():
        raise RuntimeError("weather data incomplete: no forecast written")
    grid = frame.to_numpy().reshape(len(dates), len(POWER_VARS), len(NODE_LATS), len(NODE_LONS))
    return dataset.to_cells(grid.astype(np.float32), land), dates[last]


def recent_fires(dates, state):
    """Vegetation-fire pixels per day and cell. Days older than the 7-day feed come from past runs."""
    df = pd.read_csv(io.StringIO(_get(FIRES).text))
    if df.empty:
        raise RuntimeError("the satellite feed is empty: no forecast written")
    lat, lon = df.latitude.to_numpy(), df.longitude.to_numpy()
    r, c = np.floor((lat - LAT0) / RES).astype(int), np.floor((lon - LON0) / RES).astype(int)
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W) & (df.confidence != "low").to_numpy()
    near = np.array([heat_key(lat + i * HEAT, lon + j * HEAT) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    ok &= ~np.isin(near, state["heat"]).any(0)
    ok[ok] &= state["mask"][r[ok], c[ok]]
    new = pd.DataFrame({"date": df.acq_date[ok], "row": r[ok], "col": c[ok]})
    new = new.groupby(["date", "row", "col"]).size().rename("pixels").reset_index()

    path = LIVE / "fires.csv"
    if path.exists():
        old = pd.read_csv(path)
        # The oldest day of the feed is cut by the 7-day window: keep the earlier, complete count.
        new = pd.concat([old[old.date <= df.acq_date.min()], new[(new.date > df.acq_date.min()) | (len(old) == 0)]])
    new = new[pd.to_datetime(new.date) > dates[-1] - timedelta(days=60)].drop_duplicates(["date", "row", "col"])
    new.to_csv(path, index=False)
    count = np.zeros((len(dates), H, W), np.float32)
    day = dates.get_indexer(pd.DatetimeIndex(new.date))
    k = day >= 0
    count[day[k], new.row.to_numpy()[k], new.col.to_numpy()[k]] = new.pixels.to_numpy()[k]
    return count, f"{df.acq_date.max()} {int(df.acq_time[df.acq_date == df.acq_date.max()].max()):04d}"


def forecast():
    from .export_web import GROUPS, b64, quantise

    state = dict(np.load(LIVE / "state.npz"))
    model = lgb.Booster(model_file=LIVE / "model.txt")
    now = datetime.now(ZoneInfo("Africa/Algiers"))
    dates = pd.date_range(f"{YEARS[-1] + 1}-01-01", now.date())
    (wx, power_end), (count, last_pass) = recent_weather(dates, state["land"]), recent_fires(dates, state)
    mask = state["mask"]
    f = dataset.features(dates, wx, count, mask, {k[4:]: v for k, v in state.items() if k.startswith("map_")},
                         start=state["start"], prior={k: state[f"prior_{k}"] for k in ("fwi", "soil", "fire")})
    if list(f) != model.feature_name():
        raise RuntimeError("the model and the features do not match: run `prepare` again")
    X = np.stack([np.asarray(v[-2:], np.float32)[:, mask] for v in f.values()], -1)  # yesterday, today
    if not np.isfinite(X).all():
        raise RuntimeError("missing values in the live features")
    flat = X.reshape(-1, X.shape[-1])
    p = model.predict(flat).reshape(2, -1)
    contrib = model.predict(flat, pred_contrib=True)
    column = {n: i for i, n in enumerate(f)}
    reason = np.stack([contrib[:, [column[n] for n in g]].sum(1) for _, g in GROUPS], 1).argmax(1)
    out = {"dates": [str((dates[-1] + timedelta(days=d)).date()) for d in (0, 1)],
           "updated": now.strftime("%Y-%m-%dT%H:%M"), "last_pass_utc": last_pass, "power_end": str(power_end.date()),
           "risk": b64(quantise(p)), "fwi": b64(np.clip(f["fwi"][-2:][:, mask], 0, 127) * 2), "reason": b64(reason),
           "recent": [[int(i), int(n)] for i, n in enumerate(count[-7:].sum(0)[mask]) if n],
           "scores": json.loads((LIVE / "scores.json").read_text(encoding="utf-8"))}
    DOCS.mkdir(exist_ok=True)
    (DOCS / "live.js").write_text("window.LIVE=" + json.dumps(out, separators=(",", ":")) + ";", encoding="utf-8")
    print(f"{out['dates']} updated {out['updated']}, last satellite pass {last_pass} UTC, POWER until {out['power_end']}")
    for d in (0, 1):
        print(out["dates"][d], f"max {p[d].max():.4f}, mean {p[d].mean():.5f}")
    return p, X, list(f), mask


if __name__ == "__main__":
    prepare() if sys.argv[1:] == ["prepare"] else forecast()
