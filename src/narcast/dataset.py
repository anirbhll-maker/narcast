"""Turn raw files into one aligned cube: (day, lat, lon, feature) -> fire tomorrow.

Anti-leakage rule: a row dated t only holds what is known at the end of day t,
and its label is what the satellite saw on day t + 1.
"""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import uniform_filter
from shapely import contains_xy
from shapely.geometry import shape
from shapely.ops import unary_union

from . import fwi
from .config import H, LAT0, LATS, LON0, LONS, PROC, RAW, RES, SEASON, W, YEARS
from .download import NODE_LATS, NODE_LONS, POWER_VARS

MIN_PIXELS = 3  # a "significant fire" is at least 3 VIIRS pixels in the cell that day
WORLDCOVER = ("/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
              "ESA_WorldCover_10m_2021_v200_{}_Map.tif")
DEM = ("/vsicurl/https://copernicus-dem-90m.s3.eu-central-1.amazonaws.com/"
       "Copernicus_DSM_COG_30_{0}_DEM/Copernicus_DSM_COG_30_{0}_DEM.tif")
COVERS = {"tree": 10, "shrub": 20, "grass": 30, "crop": 40, "urban": 50, "bare": 60}


def load_wilayas():
    gj = json.loads((RAW / "wilayas.geojson").read_text(encoding="utf-8"))
    return [(f["properties"]["shapeName"], shape(f["geometry"])) for f in gj["features"]]


def land_mask():
    """Cells with at least half of their area inside Algeria."""
    country = unary_union([g.buffer(0) for _, g in load_wilayas()])
    off = (np.arange(10) - 4.5) * RES / 10
    la, lo = np.meshgrid((LATS[:, None] + off).ravel(), (LONS[:, None] + off).ravel(), indexing="ij")
    inside = contains_xy(country, lo, la)
    return inside.reshape(H, 10, W, 10).mean((1, 3)) >= 0.5


def read_mosaic(template, tiles, degrees, n, dtype):
    """Read public cloud-optimised GeoTIFFs at n samples per cell side; row 0 is south.

    Only the reduced-resolution overviews are fetched. Tiles missing from the
    bucket are open sea and stay at zero.
    """
    grid = np.zeros((H * n, W * n), dtype)
    side = int(degrees / RES) * n

    def read(tile):
        south, west, name = tile
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY=5,
                          GDAL_HTTP_RETRY_DELAY=2):
            try:
                with rasterio.open(template.format(name)) as src:
                    return south, west, src.read(1, out_shape=(side, side), resampling=Resampling.nearest)[::-1]
            except rasterio.errors.RasterioIOError as e:
                if "404" in str(e) or "not exist" in str(e) or "not recognized" in str(e):
                    return south, west, None
                raise

    missing = []
    with ThreadPoolExecutor(6) as pool:
        for south, west, tile in pool.map(read, tiles):
            if tile is None:
                missing.append((south, west))
                continue
            r0, c0 = round((south - LAT0) / RES) * n, round((west - LON0) / RES) * n
            r, c = slice(max(r0, 0), min(r0 + side, H * n)), slice(max(c0, 0), min(c0 + side, W * n))
            grid[r, c] = tile[r.start - r0:r.stop - r0, c.start - c0:c.stop - c0]
    print(f"{len(tiles) - len(missing)} tiles read, treated as sea: {missing}")
    return grid


def tile_name(south, west, pattern):
    return pattern.format(f"N{south:02d}", f"{'W' if west < 0 else 'E'}{abs(west):03d}")


def static_maps():
    """Land-cover shares (ESA WorldCover, 10 m) and relief (Copernicus DEM, 90 m) per cell."""
    path = PROC / "static.npz"
    if path.exists():
        return dict(np.load(path))
    n = 50
    tiles = [(s, w, tile_name(s, w, "{}{}")) for s in (33, 36) for w in (-3, 0, 3, 6)]
    cover = read_mosaic(WORLDCOVER, tiles, 3, n, np.uint8).reshape(H, n, W, n)
    out = {k: (cover == v).mean((1, 3)).astype(np.float32) for k, v in COVERS.items()}
    tiles = [(s, w, tile_name(s, w, "{}_00_{}_00")) for s in (34, 35, 36, 37) for w in range(-3, 9)]
    dem = read_mosaic(DEM, tiles, 1, n, np.float32).reshape(H, n, W, n)
    out |= {"elevation": dem.mean((1, 3)), "ruggedness": dem.std((1, 3))}
    PROC.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return out


def load_nodes(dates):
    """Raw MERRA-2 values at their own nodes: (day, variable, node lat, node lon)."""
    raw = np.full((len(dates), len(POWER_VARS), len(NODE_LATS), len(NODE_LONS)), np.nan, np.float32)
    keys = [d.strftime("%Y%m%d") for d in dates]
    for i, la in enumerate(NODE_LATS):
        for j, lo in enumerate(NODE_LONS):
            p = json.loads((RAW / "power" / f"{la:.1f}_{lo:.3f}.json").read_text())
            for v, name in enumerate(POWER_VARS):
                raw[:, v, i, j] = [p[name].get(k, -999.0) for k in keys]
    raw[raw <= -900] = np.nan
    return raw


def load_weather(dates):
    """MERRA-2 nodes, bilinearly interpolated to cell centres using land nodes only."""
    return to_cells(load_nodes(dates))


def land_nodes(raw):
    """Soil wetness is constant or absent over the sea, which is how sea nodes are recognised."""
    return np.nanstd(raw[:, POWER_VARS.index("GWETROOT")], axis=0) > 1e-3


def to_cells(raw, land=None):
    """(day, variable, node lat, node lon) -> {variable: (day, lat, lon)}."""
    land = land_nodes(raw) if land is None else land
    frame = raw.reshape(len(raw), -1)
    bad = np.isnan(frame).any(0)
    if bad.any():
        frame[:, bad] = pd.DataFrame(frame[:, bad]).ffill(limit=5).to_numpy()

    out = np.empty((len(raw), len(POWER_VARS), H, W), np.float32)
    for r, la in enumerate(LATS):
        for c, lo in enumerate(LONS):
            w = np.outer(np.clip(1 - abs(NODE_LATS - la) / 0.5, 0, 1),
                         np.clip(1 - abs(NODE_LONS - lo) / 0.625, 0, 1)) * land
            if w.sum() < 1e-6:  # no land node around: take the closest one
                dist = (NODE_LATS[:, None] - la) ** 2 + (NODE_LONS[None] - lo) ** 2
                w = np.zeros_like(w)
                w[np.unravel_index(np.where(land, dist, np.inf).argmin(), w.shape)] = 1
            i, j = np.nonzero(w)
            out[:, :, r, c] = (raw[:, :, i, j] * (w[i, j] / w.sum())).sum(-1)
    return {name: out[:, v] for v, name in enumerate(POWER_VARS)}


def load_fires(dates):
    """Daily count of vegetation-fire pixels per cell (static heat sources removed)."""
    df = pd.concat([pd.read_csv(RAW / "firms" / f"{y}.csv",
                                usecols=["latitude", "longitude", "acq_date", "confidence", "type"])
                    for y in YEARS])
    df = df[(df["type"] == 0) & (df["confidence"] != "l")]
    r = np.floor((df.latitude - LAT0) / RES).astype(int).to_numpy()
    c = np.floor((df.longitude - LON0) / RES).astype(int).to_numpy()
    t = (pd.to_datetime(df.acq_date) - dates[0]).dt.days.to_numpy()
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    count = np.zeros((len(dates), H, W), np.float32)
    np.add.at(count, (t[ok], r[ok], c[ok]), 1)
    return count


def observed(days):
    """False on days when the satellite saw nothing in the whole country, gas flares included.

    Flares burn all year, so such a day is a sensor outage and not a day without fire.
    """
    seen = set()
    for y in YEARS:
        seen |= set(pd.read_csv(RAW / "firms" / f"{y}.csv", usecols=["acq_date"]).acq_date)
    return np.array([str(d) in seen for d in days])


def trailing(x, days, how="sum"):
    """Sum or mean over the last `days` days, current day included."""
    c = np.cumsum(np.concatenate([np.zeros((1, *x.shape[1:])), x.astype(np.float64)]), axis=0)
    end = np.arange(1, len(x) + 1)
    start = np.maximum(end - days, 0)
    s = c[end] - c[start]
    if how == "mean":
        s = s / (end - start)[:, None, None]
    return s.astype(np.float32)


def prior_month_mean(x, dates, smooth=0.0, default=0.0):
    """Mean of x for the same cell and month over strictly earlier years."""
    out = np.zeros_like(x, np.float32)
    year, month = dates.year.to_numpy(), dates.month.to_numpy()
    for m in range(1, 13):
        total, n = np.zeros(x.shape[1:]), 0
        for y in np.unique(year):
            sel = (year == y) & (month == m)
            if n + smooth > 0:
                out[sel] = (total + smooth * default) / (n + smooth)
            total, n = total + x[sel].sum(0), n + sel.sum()
    return out


def relative_humidity(temp, dew):
    """Humidity at the hottest hour, from dew point (Magnus formula)."""
    def e(t):
        return np.exp(17.625 * t / (243.04 + t))
    return np.clip(100 * e(dew) / e(temp), 1, 100)


def box(x, size):
    """Sum over a size x size neighbourhood of cells."""
    return uniform_filter(x, size=(1, size, size), mode="constant") * size**2


def features(dates, wx, count, mask, maps, start=(85.0, 6.0, 15.0), prior=None):
    """All model inputs, as {name: (day, lat, lon)}, known at the end of each day.

    `prior` gives the monthly means of earlier years when they are not in `dates` (live use).
    """
    prior = prior or {}

    def month_mean(key, x, **kw):
        if key in prior:
            return prior[key][dates.month.to_numpy() - 1]
        return prior_month_mean(x, dates, **kw)

    temp, rain = wx["T2M_MAX"], wx["PRECTOTCORR"]
    rh = relative_humidity(temp, wx["T2MDEW"])
    danger = fwi.run(temp, rh, wx["WS10M"] * 3.6, rain, dates.month.to_numpy(), start)
    fire = (count >= MIN_PIXELS).astype(np.float32)

    f = {"temp": temp, "rh": rh, "wind": wx["WS10M"], "gust": wx["WS10M_MAX"], "rain": rain,
         "soil_top": wx["GWETTOP"], "soil_root": wx["GWETROOT"]}
    f |= danger
    f |= {"temp_3d": trailing(temp, 3, "mean"), "rh_3d": trailing(rh, 3, "mean"),
          "wind_3d": trailing(wx["WS10M"], 3, "mean"), "rain_7d": trailing(rain, 7),
          "rain_30d": trailing(rain, 30), "rain_180d": trailing(rain, 180),
          "fwi_7d": trailing(danger["fwi"], 7, "mean")}
    f["temp_trend"] = temp - f["temp_3d"]
    f["fwi_anom"] = danger["fwi"] - month_mean("fwi", danger["fwi"])
    f["soil_anom"] = wx["GWETROOT"] - month_mean("soil", wx["GWETROOT"])

    for d in (1, 3, 7, 30):
        f[f"fire_{d}d"] = np.log1p(trailing(count, d))
    f["near_1d"] = np.log1p(np.maximum(box(count, 3) - count, 0).round())
    f["near_3d"] = np.log1p(np.maximum(box(trailing(count, 3), 3) - trailing(count, 3), 0).round())
    f["wide_3d"] = np.log1p(np.maximum(box(trailing(count, 3), 7), 0).round())
    for d in (1, 7):
        region = trailing(count * mask, d).sum((1, 2))
        f[f"region_{d}d"] = np.broadcast_to(np.log1p(region)[:, None, None], count.shape)
    f["prior_cell"] = month_mean("fire", fire, smooth=30, default=0.014)
    f["prior_near"] = box(f["prior_cell"] * mask, 3) / np.maximum(box(mask[None].astype(np.float32), 3), 1e-6)

    static = {**maps, "lat": np.repeat(LATS[:, None], W, 1), "lon": np.repeat(LONS[None], H, 0)}
    f |= {k: np.broadcast_to(v[None], count.shape) for k, v in static.items()}
    doy = (dates + pd.Timedelta(days=1)).day_of_year.to_numpy()
    f["doy"] = np.broadcast_to(doy[:, None, None], count.shape)
    return f


def load_all():
    """Every day of every year: dates, features, fire pixels, land mask."""
    dates = pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[-1]}-12-31")
    mask, count = land_mask(), load_fires(dates)
    return dates, features(dates, load_weather(dates), count, mask, static_maps()), count, mask


def build():
    dates, f, count, mask = load_all()

    target_day = dates + pd.Timedelta(days=1)
    keep = np.flatnonzero((target_day.month >= SEASON[0]) & (target_day.month <= SEASON[1])
                          & (dates < dates[-1]))
    X = np.stack([np.asarray(v[keep], np.float32) for v in f.values()], -1)
    assert np.isfinite(X[:, mask]).all(), "missing values in the feature cube"
    PROC.mkdir(parents=True, exist_ok=True)
    np.savez(PROC / "cube.npz", X=X, y=(count[keep + 1] >= MIN_PIXELS), pixels=count[keep + 1], mask=mask,
             names=np.array(list(f)), target=target_day[keep].to_numpy().astype("datetime64[D]"))
    y = count[keep + 1][:, mask] >= MIN_PIXELS
    print(f"cube {X.shape}, {mask.sum()} land cells, {y.sum()} fires, base rate {y.mean():.4f}")


class Cube:
    """Season-only cube held in memory."""

    def __init__(self, path=None):
        z = np.load(path or PROC / "cube.npz")
        self.X, self.y, self.pixels, self.mask = z["X"], z["y"], z["pixels"], z["mask"]
        self.names, self.target = [str(n) for n in z["names"]], z["target"]
        self.year = self.target.astype("datetime64[Y]").astype(int) + 1970

    def col(self, name):
        return self.X[..., self.names.index(name)]

    def rows(self, days, names=None):
        """Flat (cell-day, feature) matrix and labels for the selected days."""
        X = self.X[days][:, self.mask]
        if names is not None:
            X = X[..., [self.names.index(n) for n in names]]
        return X.reshape(-1, X.shape[-1]), self.y[days][:, self.mask].ravel()


if __name__ == "__main__":
    build()
