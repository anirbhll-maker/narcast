"""Download every raw input. All sources are public and need no API key.

Files already on disk are skipped, so an interrupted run can be resumed.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from .config import RAW, YEARS

FIRMS = "https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/{y}/viirs-snpp_{y}_Algeria.csv"
POWER = "https://power.larc.nasa.gov/api/temporal/daily/point"
POWER_VARS = ["T2M_MAX", "T2MDEW", "WS10M", "WS10M_MAX", "PRECTOTCORR", "GWETTOP", "GWETROOT"]
BORDERS = "https://www.geoboundaries.org/api/current/gbOpen/DZA/ADM1/"

# Native MERRA-2 nodes covering the grid: asking for finer points returns the same data.
NODE_LATS = np.arange(34.5, 37.51, 0.5)
NODE_LONS = np.arange(-2.5, 8.76, 0.625)


def _get(url, params=None, tries=6, timeout=240):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r
            error = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            error = type(e).__name__
        time.sleep(3 * 2**k)
    raise RuntimeError(f"{url}: {error} after {tries} tries")


def _save(path, content: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(content)
    tmp.replace(path)


def fires(year):
    path = RAW / "firms" / f"{year}.csv"
    if not path.exists():
        _save(path, _get(FIRMS.format(y=year)).content)


def weather(node):
    lat, lon = node
    path = RAW / "power" / f"{lat:.1f}_{lon:.3f}.json"
    if path.exists():
        return
    r = _get(POWER, {
        "parameters": ",".join(POWER_VARS), "community": "AG", "format": "JSON",
        "latitude": lat, "longitude": lon,
        "start": f"{YEARS[0]}0101", "end": f"{YEARS[-1]}1231",
    })
    _save(path, json.dumps(r.json()["properties"]["parameter"]).encode())


def borders():
    path = RAW / "wilayas.geojson"
    if not path.exists():
        meta = _get(BORDERS).json()
        _save(path, _get(meta["simplifiedGeometryGeoJSON"]).content)


def main():
    nodes = [(a, b) for a in NODE_LATS for b in NODE_LONS]
    with ThreadPoolExecutor(10) as pool:
        jobs = [pool.submit(borders)]
        jobs += [pool.submit(fires, y) for y in YEARS]
        with ThreadPoolExecutor(5) as gentle:  # stay polite with NASA POWER
            jobs += [gentle.submit(weather, n) for n in nodes]
        for j in jobs:
            j.result()
    print(f"raw data ready in {RAW}")


if __name__ == "__main__":
    main()
