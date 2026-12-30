#!/usr/bin/env python3
"""Fetch lightweight public reference datasets into data/fetched/.

Sources (no API keys required):
- GeoNames cities15000.zip -> ASCII cities sorted by rarity sweet spot (15k-250k)
- mledoze/countries (GitHub) + GeoNames countryInfo.txt -> countries with region, population, landlocked flag
"""

from __future__ import annotations

import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FETCHED_DIR = ROOT / "data" / "fetched"

GEONAMES_CITIES_URL = "https://download.geonames.org/export/dump/cities15000.zip"
GEONAMES_COUNTRIES_URL = "https://download.geonames.org/export/dump/countryInfo.txt"
MLEDOZE_COUNTRIES_URL = "https://raw.githubusercontent.com/mledoze/countries/master/countries.json"


def _download(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "krillion-deepcut/0.1 (+https://github.com/java313/krillion-deepcut)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _is_clean_ascii(name: str) -> bool:
    return bool(name) and all(32 <= ord(ch) < 127 for ch in name)


def fetch_cities() -> int:
    print(f"Downloading {GEONAMES_CITIES_URL} ...")
    raw = _download(GEONAMES_CITIES_URL)
    cities: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()

    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        with zf.open("cities15000.txt") as handle:
            for raw_line in handle:
                cols = raw_line.decode("utf-8", errors="ignore").rstrip("\n").split("\t")
                if len(cols) < 15:
                    continue
                ascii_name = cols[2].strip()
                country = cols[8].strip()
                try:
                    pop = int(cols[14])
                except ValueError:
                    continue
                if pop < 15_000 or not _is_clean_ascii(ascii_name):
                    continue
                key = (ascii_name.lower(), country)
                if key in seen:
                    continue
                seen.add(key)
                cities.append({"name": ascii_name, "country": country, "population": pop})

    # Sort smallest valid population first (rarity sweet spot above 15k)
    cities.sort(key=lambda c: (int(c["population"]), str(c["name"])))
    out = FETCHED_DIR / "cities.json"
    out.write_text(json.dumps(cities, ensure_ascii=True), encoding="utf-8")
    print(f"Wrote {len(cities):,} cities -> {out}")
    return len(cities)


def _fetch_country_populations() -> dict[str, int]:
    print(f"Downloading {GEONAMES_COUNTRIES_URL} ...")
    raw = _download(GEONAMES_COUNTRIES_URL).decode("utf-8", errors="ignore")
    pops: dict[str, int] = {}
    for line in raw.splitlines():
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) >= 8:
            cc = cols[0].strip().upper()
            try:
                pops[cc] = int(cols[7])
            except ValueError:
                continue
    return pops


def fetch_countries() -> int:
    pops = _fetch_country_populations()
    print(f"Downloading {MLEDOZE_COUNTRIES_URL} ...")
    raw = _download(MLEDOZE_COUNTRIES_URL)
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Unexpected countries payload format")
    countries: list[dict[str, object]] = []

    for item in payload:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", {}).get("common", "")).strip()
        cca2 = str(item.get("cca2", "")).strip().upper()
        if not name or not _is_clean_ascii(name):
            continue
        countries.append(
            {
                "name": name,
                "cca2": cca2,
                "region": item.get("region", ""),
                "subregion": item.get("subregion", ""),
                "population": pops.get(cca2, int(item.get("population") or 0)),
                "landlocked": bool(item.get("landlocked", False)),
                "independent": bool(item.get("independent", False)),
                "capital": [c for c in item.get("capital", []) if isinstance(c, str) and _is_clean_ascii(c)],
            }
        )

    countries.sort(key=lambda c: (int(c["population"]), str(c["name"])))
    out = FETCHED_DIR / "countries.json"
    out.write_text(json.dumps(countries, ensure_ascii=True, indent=2), encoding="utf-8")
    print(f"Wrote {len(countries):,} countries -> {out}")
    return len(countries)


def main() -> int:
    FETCHED_DIR.mkdir(parents=True, exist_ok=True)
    failures = 0
    for label, fn in (("cities", fetch_cities), ("countries", fetch_countries)):
        try:
            fn()
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"Warning: failed to fetch {label}: {exc}", file=sys.stderr)
            failures += 1
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
