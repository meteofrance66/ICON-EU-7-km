#!/usr/bin/env python3
"""Grilles Europe ICON global (DWD, 13 km) pour les cartes des isobares du site.

Même format que les grilles Europe des pipelines CEP, GFS et ARPEGE, sur le cadre -45° à 41° de longitude, 28° à 61° N
(modèle global : tout le cadre est couvert) :

- ``pression`` : pression réduite au niveau de la mer (hPa), champ ``PMSL`` ;
- ``temperature`` : température à 2 m (°C), champ ``T_2M`` ;
- ``pluie_1h`` : pluie tombée depuis l'échéance précédente (mm), d'après le cumul ``TOT_PREC``.

Échéances : toutes les 3 h jusqu'à +180 h. Données ouvertes « v1 » du DWD (CC BY 4.0), grille native icosaédrique ramenée
au pas de 0,25° par le point de maille le plus proche (champs CLAT et CLON).

Format CEV1 (gzip) : en-tête ``<4sHHff`` (« CEV1 », largeur, hauteur, minimum, maximum), puis largeur × hauteur
entiers 16 bits petit-boutistes, ligne 0 au nord, lignes régulières en ordonnée Web Mercator, colonnes régulières en
longitude ; 65535 = valeur manquante. Valeur = minimum + q / 65534 × (maximum − minimum).
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import math
import struct
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests

import re
import urllib.error
import urllib.request

from eccodes import codes_get, codes_get_values, codes_new_from_message, codes_release
from scipy.spatial import cKDTree

LOGGER = logging.getLogger("icon_global.europe")
DEFAULT_CURRENT_INDEX_URL = "https://raw.githubusercontent.com/meteofrance66/ICON-EU-7-km/data-europe-icon-global/maps-europe/index.json"
BASE = "https://opendata.dwd.de/weather/nwp/v1/m/icon/p/"
USER_AGENT = "AlertesMeteo-ICON-Global-Europe/1.0"
MAX_HOURS = 180  # 00 et 12 UTC ; 06 et 18 UTC s'arrêtent à +120 h

def leads_of(run: str) -> list[int]:
    """Échéances du passage : +180 h pour 00 et 12 UTC, +120 h pour 06 et 18 UTC."""
    return list(range(0, (MAX_HOURS if int(run[8:10]) % 12 == 0 else 120) + 1, 3))


MAX_DISTANCE_KM = 20.0
VARIABLES = {"pmsl": "PMSL", "t_2m": "T_2M", "tot_prec": "TOT_PREC"}

BOUNDS = {"south": 28.0, "west": -45.0, "north": 61.0, "east": 41.0}
STEP = 0.25
WIDTH = round((BOUNDS["east"] - BOUNDS["west"]) / STEP) + 1


def merc(lat):
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


Y_NORTH = float(merc(BOUNDS["north"]))
Y_SOUTH = float(merc(BOUNDS["south"]))
HEIGHT = round((Y_NORTH - Y_SOUTH) / math.radians(STEP)) + 1
ROW_LATS = np.degrees(2 * np.arctan(np.exp(np.linspace(Y_NORTH, Y_SOUTH, HEIGHT))) - np.pi / 2)
# Cadre en lignes sud → nord et colonnes ouest → est, pas de 0,25°.
TARGET_LATS = BOUNDS["south"] + STEP * np.arange(round((BOUNDS["north"] - BOUNDS["south"]) / STEP) + 1)
TARGET_LONS = BOUNDS["west"] + STEP * np.arange(WIDTH)


def iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_mercator(values: np.ndarray) -> np.ndarray:
    rows = (ROW_LATS - BOUNDS["south"]) / STEP
    r0 = np.clip(np.floor(rows).astype(int), 0, values.shape[0] - 2)
    weight = (rows - r0)[:, None]
    return values[r0] * (1 - weight) + values[r0 + 1] * weight


def write_probe(values: np.ndarray, destination: Path) -> None:
    grid = to_mercator(values).astype(np.float64)
    valid = np.isfinite(grid)
    minimum = float(np.nanmin(grid)) if valid.any() else 0.0
    maximum = float(np.nanmax(grid)) if valid.any() else 1.0
    if not maximum > minimum:
        maximum = minimum + 1.0
    encoded = np.full(grid.shape, 65535, dtype="<u2")
    encoded[valid] = np.rint((grid[valid] - minimum) / (maximum - minimum) * 65534.0).astype("<u2")
    destination.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<4sHHff", b"CEV1", grid.shape[1], grid.shape[0], minimum, maximum)
    with destination.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as compressed:
        compressed.write(header)
        compressed.write(encoded.tobytes(order="C"))




def write_index(output: Path, model: str, run_text: str, run: datetime, steps: list[dict]) -> None:
    index = {
        "model": model,
        "run_time": run_text,
        "generated_at": iso(datetime.now(timezone.utc)),
        "bounds": BOUNDS,
        "grid": {"width": WIDTH, "height": HEIGHT, "projection": "mercator"},
        "steps": steps,
    }
    root = output / "maps-europe"
    root.mkdir(parents=True, exist_ok=True)
    (root / "index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Run %s publié jusqu'à +%s h (%s échéances)", run_text, steps[-1]["lead_hour"], len(steps))


def write_steps(output: Path, run: datetime, fields: dict[int, dict[str, np.ndarray]]) -> list[dict]:
    steps = []
    for lead in sorted(fields):
        probes = {}
        for key, values in fields[lead].items():
            relative = f"maps-europe/values/{key}/{lead:03d}.hkv.gz"
            write_probe(values, output / relative)
            probes[key] = relative
        steps.append({"lead_hour": lead, "valid_time": iso(run + timedelta(hours=lead)), "probes": probes})
        LOGGER.info("+%s h : %s", lead, ", ".join(sorted(probes)))
    return steps


def published(url: str) -> tuple[str | None, int]:
    try:
        response = requests.get(url, timeout=(10, 30))
        if response.status_code != 200:
            return None, -1
        data = response.json()
        return data.get("run_time"), max((s["lead_hour"] for s in data.get("steps", [])), default=-1)
    except (requests.RequestException, ValueError):
        return None, -1


def download(url: str) -> bytes:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=90) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404 or attempt == 3:
                raise
            time.sleep(2**attempt)
        except Exception:  # noqa: BLE001
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("inaccessible")


def runs(variable: str) -> list[str]:
    html = download(f"{BASE}{variable}/r/").decode()
    found = sorted({d.replace("-", "") + h for d, h in re.findall(r'href="(\d{4}-\d{2}-\d{2})T(\d{2})(?:%3A|:)00/"', html) if int(h) % 6 == 0})
    return found[-4:]


def url_of(run: str, variable: str, lead: int) -> str:
    return f"{BASE}{variable}/r/{run[:4]}-{run[4:6]}-{run[6:8]}T{run[8:10]}%3A00/s/PT{lead:03d}H00M.grib2"


def complete(run: str) -> bool:
    wanted = set(leads_of(run))
    for variable in VARIABLES.values():
        try:
            html = download(url_of(run, variable, 0).rsplit("/", 1)[0] + "/").decode()
        except urllib.error.HTTPError:
            return False
        have = {int(h) for h, mn in re.findall(r'href="PT(\d{3})H(\d{2})M\.grib2"', html) if mn == "00"}
        if not wanted <= have:
            return False
    return True


def values_of(payload: bytes) -> np.ndarray:
    gid = codes_new_from_message(payload)
    try:
        values = np.asarray(codes_get_values(gid), dtype=np.float64)
        missing = codes_get(gid, "missingValue")
        return np.where((values == missing) | (np.abs(values) > 1e20), np.nan, values)
    finally:
        codes_release(gid)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--current-index-url", default=DEFAULT_CURRENT_INDEX_URL)
    parser.add_argument("--force", action="store_true", help="reconstruire même si le run est déjà publié")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    chosen = next((r for r in reversed(runs("T_2M")) if complete(r)), None)
    if chosen is None:
        LOGGER.info("Aucun run ICON global complet à +%s h : publication précédente conservée", MAX_HOURS)
        return
    LEADS = leads_of(chosen)
    run = datetime.strptime(chosen, "%Y%m%d%H").replace(tzinfo=timezone.utc)
    run_text = iso(run)
    published_run, published_hours = published(args.current_index_url)
    if not args.force and published_run == run_text and published_hours >= LEADS[-1]:
        LOGGER.info("Run %s déjà publié : rien à faire", run_text)
        return
    # Mailles ICON proches de chaque point de la grille 0,25° (arbre sur la sphère, distance limitée à 12 km).
    lat_c = values_of(download(url_of(chosen, "CLAT", 0)))
    lon_c = values_of(download(url_of(chosen, "CLON", 0)))
    if np.nanmax(np.abs(lat_c)) > 3.2:  # degrés (« Degree N ») : conversion en radians
        lat_c, lon_c = np.deg2rad(lat_c), np.deg2rad(lon_c)
    to_xyz = lambda la, lo: np.column_stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)))  # noqa: E731
    # Mailles du cadre seulement (marge de 3°) : l'arbre porte sur quelques centaines de milliers de points au lieu de 2,9 millions.
    lon_deg = (np.rad2deg(lon_c) + 180.0) % 360.0 - 180.0
    lat_deg = np.rad2deg(lat_c)
    keep = np.flatnonzero((lat_deg >= BOUNDS["south"] - 3) & (lat_deg <= BOUNDS["north"] + 3) & (lon_deg >= BOUNDS["west"] - 3) & (lon_deg <= BOUNDS["east"] + 3))
    tree = cKDTree(to_xyz(lat_c[keep], lon_c[keep]))
    grid_lat, grid_lon = np.meshgrid(np.deg2rad(TARGET_LATS), np.deg2rad(TARGET_LONS), indexing="ij")
    distance, nearest = tree.query(to_xyz(grid_lat.ravel(), grid_lon.ravel()))
    nearest = keep[nearest]
    too_far = (distance * 6371.0 > MAX_DISTANCE_KM).reshape(grid_lat.shape)
    nearest = nearest.reshape(grid_lat.shape)

    def regrid(values: np.ndarray) -> np.ndarray:
        out = values[nearest]
        out[too_far] = np.nan
        return out

    fields: dict[int, dict[str, np.ndarray]] = {h: {} for h in LEADS}
    cumulative: dict[int, np.ndarray] = {}
    for lead in LEADS:
        fields[lead]["pression"] = regrid(values_of(download(url_of(chosen, "PMSL", lead)))) / 100.0
        fields[lead]["temperature"] = regrid(values_of(download(url_of(chosen, "T_2M", lead)))) - 273.15
        cumulative[lead] = regrid(values_of(download(url_of(chosen, "TOT_PREC", lead))))
        LOGGER.info("+%s h téléchargé", lead)
    for k, lead in enumerate(LEADS[1:], start=1):
        fields[lead]["pluie_1h"] = np.maximum(0.0, cumulative[lead] - cumulative[LEADS[k - 1]])
    steps = write_steps(args.output_dir, run, fields)
    write_index(args.output_dir, "ICON global (DWD)", run_text, run, steps)


if __name__ == "__main__":
    main()
