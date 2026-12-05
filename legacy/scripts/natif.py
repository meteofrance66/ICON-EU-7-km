"""Données ouvertes « v1 » du DWD (depuis le 3 déc. 2026) pour le format historique wp/.

Le DWD ne publie plus la grille régulière ICON-EU 0,0625° (icon-eu/grib/…grib2.bz2) : seulement la grille native
icosaédrique (768 608 mailles), non compressée, sous p/<CHAMP>/r/<AAAA-MM-JJTHH:00>/s/PT<HHH>H00M.grib2.
Ce module reconstruit l'ancienne grille régulière (1 377 × 657 points, 23,5° O → 62,5° E, 29,5° N → 70,5° N) en
prenant pour chaque point la maille native la plus proche : les cartes et le format des fichiers restent identiques.
"""
from __future__ import annotations

import re
import threading
import urllib.error

import numpy as np

BASE = 'https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/'
NI, NJ = 1377, 657
LON0, LAT0, PAS = -23.5, 29.5, 0.0625
REG_LON = LON0 + np.arange(NI) * PAS
REG_LAT = LAT0 + np.arange(NJ) * PAS
_LOCK = threading.Lock()
_GRILLE: dict = {}


def main_runs(download, variable='t_2m', keep=4):
    html = download(f'{BASE}{variable.upper()}/r/').decode()
    runs = sorted({d.replace('-', '') + h for d, h in re.findall(r'href="(\d{4}-\d{2}-\d{2})T(\d{2})(?:%3A|:)00/"', html) if int(h) % 6 == 0})
    return runs[-keep:]


def available(download, run, variable, statique=False):
    iso = f'{run[:4]}-{run[4:6]}-{run[6:8]}T{run[8:10]}%3A00'
    url = f'{BASE}{variable.upper()}/r/{iso}/s/'
    try:
        html = download(url).decode()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return {}
        raise
    steps = {int(h) for h, mn in re.findall(r'href="PT(\d{3})H(\d{2})M\.grib2"', html) if mn == '00'}
    if statique:
        steps &= {0}
    return {(run, s): f'{url}PT{s:03d}H00M.grib2' for s in steps}


def _valeurs(payload: bytes):
    from eccodes import codes_get_values, codes_new_from_message, codes_release
    with _LOCK:
        h = codes_new_from_message(payload)
        try:
            return np.asarray(codes_get_values(h), dtype=float)
        finally:
            codes_release(h)


def preparer(download, listings, run):
    """Charge CLAT/CLON du calcul et l'arbre des mailles (une fois par calcul)."""
    if _GRILLE.get('run') == run:
        return
    from scipy.spatial import cKDTree
    lat = _valeurs(download(listings['clat'][(run, 0)]))
    lon = _valeurs(download(listings['clon'][(run, 0)]))
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    arbre = cKDTree(np.column_stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la))))
    glon, glat = np.meshgrid(np.deg2rad(REG_LON), np.deg2rad(REG_LAT))
    _, idx = arbre.query(np.column_stack((np.cos(glat.ravel()) * np.cos(glon.ravel()), np.cos(glat.ravel()) * np.sin(glon.ravel()), np.sin(glat.ravel()))))
    _GRILLE.update(run=run, arbre=arbre, n=len(lat), regulier=idx)


def mailles_communes(latitudes, longitudes):
    la, lo = np.deg2rad(np.asarray(latitudes)), np.deg2rad(np.asarray(longitudes))
    d, idx = _GRILLE['arbre'].query(np.column_stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la))))
    if np.max(d) * 6371 > 20:
        raise ValueError('Commune trop éloignée de la maille ICON-EU')
    return idx


def taille_native():
    return _GRILLE['n']


def vers_regulier(valeurs_natives):
    """Valeurs natives -> tableau (NJ, NI) de l'ancienne grille régulière (maille la plus proche)."""
    return np.asarray(valeurs_natives)[_GRILLE['regulier']].reshape(NJ, NI)
