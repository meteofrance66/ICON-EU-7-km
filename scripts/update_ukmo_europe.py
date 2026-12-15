#!/usr/bin/env python3
"""Grilles Europe UKMO (Met Office, modèle global 10 km) pour les cartes des isobares du site.

Même format que les grilles Europe des pipelines CEP, GFS et ARPEGE, sur le cadre -45° à 41° de longitude, 28° à 61° N :

- ``pression`` : pression réduite au niveau de la mer (hPa) ;
- ``temperature`` : température à 1,5 m (°C) ;
- ``pluie_1h`` : pluie tombée depuis l'échéance précédente (mm), d'après les cumuls ``precipitation_accumulation``.

Échéances : toutes les 3 h jusqu'à +144 h, puis toutes les 6 h jusqu'à +168 h. Données ouvertes « Met Office Atmospheric Model Data »
(AWS, NetCDF, licence CC BY-SA 4.0, « Powered by Met Office data »), grille régulière de 0,14° × 0,09° ramenée au pas de 0,25°.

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
import urllib.parse

from netCDF4 import Dataset

LOGGER = logging.getLogger("ukmo.europe")
DEFAULT_CURRENT_INDEX_URL = "https://raw.githubusercontent.com/meteofrance66/ICON-EU-7-km/data-europe-ukmo/maps-europe/index.json"
BASE = "https://met-office-atmospheric-model-data.s3.eu-west-2.amazonaws.com"
PREFIX = "global-deterministic-10km"
USER_AGENT = "AlertesMeteo-UKMO-Europe/1.0"
LEADS = list(range(0, 145, 3)) + [150, 156, 162, 168]
MAX_HOURS = LEADS[-1]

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
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=120) as response:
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


def key_of(run: datetime, lead: int, field: str) -> str:
    """Les fichiers sont nommés d'après l'heure de validité : AAAAMMJJTHHMMZ-PT<échéance>H00M-<champ>.nc."""
    valid = run + timedelta(hours=lead)
    return f"{PREFIX}/{run:%Y%m%dT%H%MZ}/{valid:%Y%m%dT%H%MZ}-PT{lead:04d}H00M-{field}.nc"


def exists(key: str) -> bool:
    request = urllib.request.Request(f"{BASE}/{key}", method="HEAD", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=30):
            return True
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        raise


def list_runs() -> list[datetime]:
    """Passages des trois derniers jours (le dossier en compte des milliers : on liste jour par jour)."""
    now = datetime.now(timezone.utc)
    found: list[datetime] = []
    for back in range(3):
        day = (now - timedelta(days=back)).strftime("%Y%m%d")
        xml = download(f"{BASE}/?list-type=2&prefix={PREFIX}/{day}T&delimiter=/&max-keys=1000").decode()
        found += [datetime.strptime(x, "%Y%m%dT%H%MZ").replace(tzinfo=timezone.utc) for x in re.findall(rf"<Prefix>{PREFIX}/(\d{{8}}T\d{{4}}Z)/</Prefix>", xml)]
    return sorted(found, reverse=True)


def read_field(key: str, tmp: Path) -> np.ndarray:
    """Champ du fichier NetCDF sur le cadre Europe (lignes sud → nord, colonnes ouest → est, pas 0,25°)."""
    path = tmp / "champ.nc"
    path.write_bytes(download(f"{BASE}/{key}"))
    try:
        with Dataset(path) as d:
            name = next(k for k, v in d.variables.items() if v.dimensions == ("latitude", "longitude"))
            lat = np.asarray(d["latitude"][:], dtype=np.float64)
            lon = np.asarray(d["longitude"][:], dtype=np.float64)
            values = np.ma.filled(d[name][:].astype(np.float64), np.nan)
    finally:
        path.unlink(missing_ok=True)
    rows = np.clip(np.rint((TARGET_LATS - lat[0]) / (lat[1] - lat[0])).astype(int), 0, len(lat) - 1)
    columns = np.clip(np.rint((TARGET_LONS - lon[0]) / (lon[1] - lon[0])).astype(int), 0, len(lon) - 1)
    return values[np.ix_(rows, columns)]


def rain_between(run: datetime, lead: int, tmp: Path) -> np.ndarray | None:
    """Pluie (mm) de l'échéance précédente à celle-ci : cumuls horaires jusqu'à +54 h, de 3 h jusqu'à +144 h, de 6 h ensuite."""
    if lead <= 54:
        parts = [key_of(run, h, "precipitation_accumulation-PT01H") for h in (lead - 2, lead - 1, lead)]
    elif lead <= 144:
        parts = [key_of(run, lead, "precipitation_accumulation-PT03H")]
    else:
        parts = [key_of(run, lead, "precipitation_accumulation-PT06H")]
    total = None
    for key in parts:
        values = read_field(key, tmp) * 1000.0  # m d'eau -> mm
        total = values if total is None else total + values
    return None if total is None else np.maximum(0.0, total)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--current-index-url", default=DEFAULT_CURRENT_INDEX_URL)
    parser.add_argument("--force", action="store_true", help="reconstruire même si le run est déjà publié")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run = next((r for r in list_runs() if all(exists(key_of(r, MAX_HOURS, f)) for f in ("pressure_at_mean_sea_level", "temperature_at_screen_level"))), None)
    if run is None:
        LOGGER.info("Aucun run UKMO complet à +%s h : publication précédente conservée", MAX_HOURS)
        return
    run_text = iso(run)
    published_run, published_hours = published(args.current_index_url)
    if not args.force and published_run == run_text and published_hours >= MAX_HOURS:
        LOGGER.info("Run %s déjà publié : rien à faire", run_text)
        return
    fields: dict[int, dict[str, np.ndarray]] = {h: {} for h in LEADS}
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        for lead in LEADS:
            fields[lead]["pression"] = read_field(key_of(run, lead, "pressure_at_mean_sea_level"), tmp) / 100.0
            fields[lead]["temperature"] = read_field(key_of(run, lead, "temperature_at_screen_level"), tmp) - 273.15
            if lead > 0:
                rain = rain_between(run, lead, tmp)
                if rain is not None:
                    fields[lead]["pluie_1h"] = rain
            LOGGER.info("+%s h lu", lead)
    steps = write_steps(args.output_dir, run, fields)
    write_index(args.output_dir, "UKMO (Met Office)", run_text, run, steps)


if __name__ == "__main__":
    main()
