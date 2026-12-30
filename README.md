# krillion-deepcut

Fast, zero-dependency Python CLI assistant that suggests rare, strictly valid **Deep Cut** answers for ocean-rarity trivia games like [Krillion](https://krillion.io/).

It combines:
1. **Curated rare-answer banks** (`data/curated_categories.json`) — ASCII-clean, real entries that avoid both obvious answers and internet-famous "too clever" clichés.
2. **Public reference datasets** (`scripts/fetch_datasets.py`) — GeoNames `cities15000` (33k+ ASCII cities ranked toward the 30k–180k obscurity sweet spot) + `mledoze/countries` (GitHub) joined with GeoNames `countryInfo.txt` populations (sovereign nations, capitals, regions, landlocked status).
3. **Optional LLM fallback** (`src/krillion_deepcut/llm_fallback.py`) — queries any OpenAI-compatible endpoint (e.g., a local `llama.cpp` server at `http://127.0.0.1:8080/v1/chat/completions`) when local datasets don't have enough matches.

> **Fair play note:** This is an offline/CLI trivia helper for personal play and dataset exploration. It does **not** bypass CAPTCHAs, interact with private APIs, or bot public daily leaderboards.

## Quick Start

Requires Python 3.11+ (uses stdlib only — no pip packages needed).

```bash
# 1. Fetch public GeoNames + mledoze/countries datasets into data/fetched/
python3 scripts/fetch_datasets.py

# 2. Ask for a prompt (copy top result with --copy)
PYTHONPATH=src python3 -m krillion_deepcut.cli "Name a city or town that starts with S (10,000+ residents)" --copy

# 3. Or run interactively (REPL)
PYTHONPATH=src python3 -m krillion_deepcut.cli --interactive
```

Optional editable install:

```bash
pip install -e .
krillion-deepcut "Name a movie genre"
```

## Gemini Fast Fallback (Recommended)

Add your key to a gitignored `.env` file in the repo root:

```env
GEMINI_API_KEY=your_key_here
KRILLION_GEMINI_MODEL=gemini-flash-lite-latest
```

`llm_fallback.py` automatically falls back across fast Flash-Lite models (`gemini-flash-lite-latest` → `gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` → `gemini-2.5-flash`) on 404/429/5xx/timeouts so prompts stay snappy under the 25-second timer.

## Optional Local LLM (`llama.cpp`) Fallback

If a prompt isn't covered by your local datasets, configure an OpenAI-compatible endpoint with environment variables:

```bash
export KRILLION_LLM_ENDPOINT="http://127.0.0.1:8080/v1/chat/completions"
export KRILLION_LLM_MODEL="local-model"
# Optional for hosted APIs:
# export KRILLION_LLM_API_KEY="..."
```

Pass `--no-llm` to force strictly offline lookups.

## Firefox + geckodriver Assistant (Selenium, No Screenshots)

Reads visible DOM selectors (`.prompt`, `input.ds-input`, `button.ds-dive-btn`) directly via Firefox + `geckodriver`.

```bash
# Create local venv and install Selenium extra
python3 -m venv .venv
.venv/bin/pip install -e ".[browser]"

# Assist mode (watches prompts, prints top Deep Cut picks, fills input on choice)
.venv/bin/krillion-deepcut-firefox --auto-fill-top

# Auto-run a full practice dive from open -> play -> stop at scores (keeps Firefox open)
.venv/bin/krillion-deepcut-firefox --url https://krillion.io/unlimited/classic?game=1 --auto-practice --keep-open
```

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
