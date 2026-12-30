import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from krillion_deepcut.browser_assistant import is_practice_url, run_assistant
from krillion_deepcut.matcher import parse_prompt
from krillion_deepcut.solver import DeepCutSolver


class MatcherTests(unittest.TestCase):
    def test_parses_city_letter_and_population(self) -> None:
        spec = parse_prompt("Name a city or town that starts with S (10,000+ residents)")
        self.assertTrue(spec.is_city)
        self.assertEqual(spec.starts_with, "S")
        self.assertEqual(spec.min_population, 10_000)

    def test_parses_country_region_and_landlocked(self) -> None:
        spec = parse_prompt("Name a landlocked country in Europe that ends with a")
        self.assertTrue(spec.is_country)
        self.assertTrue(spec.require_landlocked)
        self.assertEqual(spec.region, "Europe")
        self.assertEqual(spec.ends_with, "A")


class SolverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.solver = DeepCutSolver()

    def test_curated_movie_genre(self) -> None:
        results = self.solver.solve("Name a movie genre", top_k=5, use_llm=False)
        self.assertEqual(len(results), 5)
        self.assertTrue(all(r.source == "curated:movie_genre" for r in results))
        self.assertGreaterEqual(results[0].score, 85)

    def test_letter_filter_applied_to_curated(self) -> None:
        results = self.solver.solve("Name a musical instrument starting with C", top_k=5, use_llm=False)
        self.assertTrue(results)
        self.assertTrue(all(r.answer.upper().startswith("C") for r in results))

    def test_fetched_cities_and_countries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            fetched = data_dir / "fetched"
            fetched.mkdir(parents=True)
            (data_dir / "curated_categories.json").write_text('{"categories":{}}', encoding="utf-8")
            (fetched / "cities.json").write_text(
                json.dumps(
                    [
                        {"name": "Seattle", "country": "US", "population": 750_000},
                        {"name": "Siedlce", "country": "PL", "population": 75_000},
                        {"name": "Skien", "country": "NO", "population": 55_000},
                        {"name": "London", "country": "GB", "population": 8_900_000},
                    ]
                ),
                encoding="utf-8",
            )
            (fetched / "countries.json").write_text(
                json.dumps(
                    [
                        {
                            "name": "Austria",
                            "region": "Europe",
                            "subregion": "Central Europe",
                            "population": 9_000_000,
                            "landlocked": True,
                            "capital": ["Vienna"],
                        },
                        {
                            "name": "France",
                            "region": "Europe",
                            "subregion": "Western Europe",
                            "population": 68_000_000,
                            "landlocked": False,
                            "independent": True,
                            "capital": ["Paris"],
                        },
                        {
                            "name": "Moldova",
                            "region": "Europe",
                            "subregion": "Eastern Europe",
                            "population": 2_500_000,
                            "landlocked": True,
                            "independent": True,
                            "capital": ["Chisinau"],
                        },
                        {
                            "name": "Gibraltar",
                            "region": "Europe",
                            "subregion": "Southern Europe",
                            "population": 34_000,
                            "landlocked": False,
                            "independent": False,
                            "capital": ["Gibraltar"],
                        },
                    ]
                ),
                encoding="utf-8",
            )
            solver = DeepCutSolver(data_dir=data_dir)
            cities = solver.solve("Name a city or town that starts with S (10,000+ residents)", use_llm=False)
            self.assertEqual(cities[0].answer, "Siedlce")
            self.assertTrue(all(c.answer.startswith("S") for c in cities))

            landlocked = solver.solve("Name a landlocked country in Europe", use_llm=False)
            self.assertEqual([c.answer for c in landlocked], ["Moldova", "Austria"])

            coastal = solver.solve("Name a country with a coastline", use_llm=False)
            self.assertEqual([c.answer for c in coastal], ["France"])

    def test_llm_fallback_used_when_local_empty(self) -> None:
        fake_llm = [{"answer": "Pirogue", "note": "Traditional dugout canoe"}]
        with mock.patch("krillion_deepcut.solver.query_llm_candidates", return_value=fake_llm) as mocked:
            results = self.solver.solve("Name a traditional wooden boat starting with P", top_k=3, use_llm=True)
        mocked.assert_called_once()
        self.assertEqual(results[0].answer, "Pirogue")
        self.assertEqual(results[0].source, "llm")


class BrowserGuardTests(unittest.TestCase):
    def test_practice_url_guard(self) -> None:
        self.assertTrue(is_practice_url("https://krillion.io/unlimited/classic?game=1"))
        self.assertTrue(is_practice_url("https://krillion.io/archive/160"))
        self.assertFalse(is_practice_url("https://krillion.io/"))
        self.assertFalse(is_practice_url("https://krillion.io/party"))
        self.assertEqual(run_assistant(url="https://krillion.io/", auto_practice=True), 2)


if __name__ == "__main__":
    unittest.main()
