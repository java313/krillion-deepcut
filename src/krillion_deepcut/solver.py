"""Hybrid solver combining curated banks, fetched public datasets, and optional LLM."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .llm_fallback import LLMConfig, query_llm_candidates
from .matcher import PromptSpec, parse_prompt

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


@dataclass(frozen=True)
class Candidate:
    answer: str
    score: int
    source: str
    note: str = ""


def _passes_letter_filters(answer: str, spec: PromptSpec) -> bool:
    stripped = answer.strip()
    if not stripped:
        return False
    if spec.starts_with and not stripped.upper().startswith(spec.starts_with):
        return False
    if spec.ends_with and not stripped.upper().endswith(spec.ends_with):
        return False
    return True


def _load_json(path: Path) -> object | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _score_city_population(pop: int) -> int:
    # Sweet spot: clearly >= 15k so it exists in trivia DBs, small enough to be obscure.
    if pop < 20_000:
        return 89
    if pop < 80_000:
        return 93
    if pop < 200_000:
        return 90
    if pop < 500_000:
        return 82
    return max(25, int(90 - 12 * math.log10(max(pop, 1) / 200_000)))


def _score_country_population(pop: int) -> int:
    if pop <= 0:
        return 75
    if pop < 100_000:
        return 92
    # Smoothly decrease from ~90 (100k) down toward ~25 (100M+)
    return max(20, min(91, int(92 - 18 * math.log10(pop / 100_000))))


class DeepCutSolver:
    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        curated_raw = _load_json(self.data_dir / "curated_categories.json")
        self.categories: dict[str, dict[str, object]] = (
            curated_raw.get("categories", {}) if isinstance(curated_raw, dict) else {}
        )
        fetched_dir = self.data_dir / "fetched"
        cities_raw = _load_json(fetched_dir / "cities.json")
        self.cities: list[dict[str, object]] = cities_raw if isinstance(cities_raw, list) else []
        countries_raw = _load_json(fetched_dir / "countries.json")
        self.countries: list[dict[str, object]] = countries_raw if isinstance(countries_raw, list) else []

    def _match_categories(self, spec: PromptSpec) -> list[str]:
        scored: list[tuple[int, str]] = []
        for name, cat in self.categories.items():
            keywords = cat.get("keywords", [])
            hits = sum(len(kw) for kw in keywords if isinstance(kw, str) and kw in spec.normalized)
            if hits > 0:
                scored.append((hits, name))
        scored.sort(reverse=True)
        return [name for _, name in scored]

    def _candidates_from_curated(self, spec: PromptSpec) -> list[Candidate]:
        out: list[Candidate] = []
        matched = self._match_categories(spec)
        if not matched:
            return out
        # Use best-matching category (and any tied secondary category with strong overlap)
        best_cat = matched[0]
        cat_data = self.categories[best_cat]
        for entry in cat_data.get("candidates", []):
            if not isinstance(entry, dict):
                continue
            answer = str(entry.get("answer", "")).strip()
            if not _passes_letter_filters(answer, spec):
                continue
            out.append(
                Candidate(
                    answer=answer,
                    score=int(entry.get("score", 75)),
                    source=f"curated:{best_cat}",
                    note=str(entry.get("note", "")),
                )
            )
        return out

    def _candidates_from_cities(self, spec: PromptSpec) -> list[Candidate]:
        if not spec.is_city or not self.cities:
            return []
        min_pop = max(spec.min_population or 15_000, 15_000)
        # Prefer obscure mid-small cities (30k-180k) to avoid missing-DB risk while staying rare.
        matches: list[tuple[int, int, dict[str, object]]] = []
        for city in self.cities:
            name = str(city.get("name", ""))
            pop = int(city.get("population") or 0)
            if pop < min_pop or not _passes_letter_filters(name, spec):
                continue
            # Prefer clean single-word ASCII city names without punctuation
            clean_bonus = 3 if name.replace(" ", "").isalpha() and " " not in name else 0
            score = _score_city_population(pop) + clean_bonus
            # Rank closer to 65k first within top tier
            distance = abs(pop - 65_000)
            matches.append((score, -distance, city))
        matches.sort(key=lambda item: (item[0], item[1], str(item[2]["name"])), reverse=True)
        out: list[Candidate] = []
        for score, _, city in matches[:15]:
            name = str(city["name"])
            cc = str(city.get("country", ""))
            pop = int(city["population"])
            out.append(
                Candidate(
                    answer=name,
                    score=min(score, 96),
                    source="fetched:geonames",
                    note=f"{cc} (~{pop:,} pop)",
                )
            )
        return out

    def _candidates_from_countries(self, spec: PromptSpec) -> list[Candidate]:
        if not self.countries or not (spec.is_country or spec.is_capital or spec.require_landlocked):
            return []
        out: list[Candidate] = []
        for country in self.countries:
            if spec.require_landlocked and not country.get("landlocked"):
                continue
            if spec.require_coastal and country.get("landlocked"):
                continue
            if spec.is_country and not spec.is_capital and country.get("independent") is False:
                continue
            if spec.region:
                region = str(country.get("region", ""))
                subregion = str(country.get("subregion", ""))
                if spec.region.lower() not in (region.lower(), subregion.lower()):
                    continue
            pop = int(country.get("population") or 0)
            if spec.is_capital:
                for cap in country.get("capital", []):
                    if _passes_letter_filters(cap, spec):
                        out.append(
                            Candidate(
                                answer=cap,
                                score=_score_country_population(pop),
                                source="fetched:countries",
                                note=f"Capital of {country['name']} (~{pop:,} pop)",
                            )
                        )
            else:
                name = str(country.get("name", ""))
                if _passes_letter_filters(name, spec):
                    note = f"{country.get('subregion') or country.get('region')} (~{pop:,} pop)"
                    if country.get("landlocked"):
                        note = f"Landlocked, {note}"
                    out.append(
                        Candidate(
                            answer=name,
                            score=_score_country_population(pop),
                            source="fetched:countries",
                            note=note,
                        )
                    )
        return out

    def solve(
        self,
        prompt: str,
        top_k: int = 5,
        use_llm: bool = True,
        llm_config: LLMConfig | None = None,
    ) -> list[Candidate]:
        spec = parse_prompt(prompt)
        candidates: list[Candidate] = []
        candidates.extend(self._candidates_from_curated(spec))
        candidates.extend(self._candidates_from_cities(spec))
        candidates.extend(self._candidates_from_countries(spec))

        # Deduplicate case-insensitively keeping highest score
        dedup: dict[str, Candidate] = {}
        for c in candidates:
            key = c.answer.lower()
            if key not in dedup or c.score > dedup[key].score:
                dedup[key] = c

        ranked = sorted(dedup.values(), key=lambda c: (-c.score, c.answer))

        # Fall back to LLM when local datasets have too few strong matches
        if use_llm and len(ranked) < top_k:
            llm_items = query_llm_candidates(prompt, top_k=top_k, config=llm_config)
            # Assign slightly descending scores so Gemini's own rarity ordering is preserved
            for idx, item in enumerate(llm_items):
                ans = item["answer"]
                if not _passes_letter_filters(ans, spec):
                    continue
                key = ans.lower()
                if key not in dedup:
                    cand = Candidate(
                        answer=ans,
                        score=max(60, 88 - idx),
                        source=item.get("source", "llm"),
                        note=item["note"],
                    )
                    dedup[key] = cand
            ranked = sorted(dedup.values(), key=lambda c: (-c.score, c.answer))

        return ranked[:top_k]
