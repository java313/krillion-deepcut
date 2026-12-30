"""Prompt parser for extracting category, letter, and numeric constraints."""

from __future__ import annotations

import re
from dataclasses import dataclass

_STARTS_WITH_RE = re.compile(
    r"(?:starts?|starting|beginning)\s+with\s+(?:the\s+letter\s+)?[\"']?([a-z])[\"']?\b",
    re.IGNORECASE,
)
_ENDS_WITH_RE = re.compile(
    r"(?:ends?|ending)\s+with\s+(?:the\s+letter\s+)?[\"']?([a-z])[\"']?\b",
    re.IGNORECASE,
)
_MIN_POP_RE = re.compile(r"\(?(\d{1,3}(?:,\d{3})+|\d+)\+\s*(?:residents|people|population)?", re.IGNORECASE)

_REGIONS = {
    "europe": "Europe",
    "asia": "Asia",
    "africa": "Africa",
    "oceania": "Oceania",
    "americas": "Americas",
    "south america": "South America",
    "north america": "North America",
    "caribbean": "Caribbean",
}


@dataclass(frozen=True)
class PromptSpec:
    raw: str
    normalized: str
    starts_with: str | None = None
    ends_with: str | None = None
    min_population: int | None = None
    region: str | None = None
    require_landlocked: bool = False
    require_coastal: bool = False
    is_city: bool = False
    is_capital: bool = False
    is_country: bool = False


def parse_prompt(prompt: str) -> PromptSpec:
    cleaned = prompt.strip()
    norm = re.sub(r"\s+", " ", cleaned.lower())

    starts_match = _STARTS_WITH_RE.search(cleaned)
    ends_match = _ENDS_WITH_RE.search(cleaned)
    pop_match = _MIN_POP_RE.search(cleaned)

    min_pop = int(pop_match.group(1).replace(",", "")) if pop_match else None

    region = None
    for key, label in _REGIONS.items():
        if re.search(rf"\bin\s+{re.escape(key)}\b", norm):
            region = label
            break

    is_city = any(tok in norm for tok in ("city or town", "name a city", "city that", "town that", "world city"))
    is_capital = "capital" in norm
    is_country = any(tok in norm for tok in ("name a country", "sovereign nation", "country that", "country in"))
    require_landlocked = "landlocked" in norm and "not landlocked" not in norm
    require_coastal = any(
        tok in norm for tok in ("coastline", "coastal", "not landlocked", "borders the ocean", "borders the sea")
    )

    return PromptSpec(
        raw=cleaned,
        normalized=norm,
        starts_with=starts_match.group(1).upper() if starts_match else None,
        ends_with=ends_match.group(1).upper() if ends_match else None,
        min_population=min_pop,
        region=region,
        require_landlocked=require_landlocked,
        require_coastal=require_coastal,
        is_city=is_city,
        is_capital=is_capital,
        is_country=is_country,
    )
