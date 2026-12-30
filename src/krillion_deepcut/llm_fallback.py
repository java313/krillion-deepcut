"""Optional LLM fallback supporting native Gemini API (fast Flash-Lite chain)
and any OpenAI-compatible HTTP endpoint (e.g., local llama.cpp server).
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ENDPOINT = "http://127.0.0.1:8080/v1/chat/completions"
DEFAULT_MODEL = "local-model"
DEFAULT_GEMINI_MODELS = (
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
)
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def load_dotenv(path: Path | None = None) -> None:
    """Minimal stdlib .env loader (does not overwrite already-set env vars)."""
    env_path = path or (_REPO_ROOT / ".env")
    if not env_path.is_file():
        return
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        return


@dataclass(frozen=True)
class LLMConfig:
    gemini_api_key: str | None = None
    gemini_models: tuple[str, ...] = DEFAULT_GEMINI_MODELS
    endpoint: str = DEFAULT_ENDPOINT
    model: str = DEFAULT_MODEL
    api_key: str | None = None
    timeout: float = 6.0

    @classmethod
    def from_env(cls) -> "LLMConfig":
        load_dotenv()
        primary = os.environ.get("KRILLION_GEMINI_MODEL")
        if primary:
            models = (primary, *[m for m in DEFAULT_GEMINI_MODELS if m != primary])
        else:
            models = DEFAULT_GEMINI_MODELS
        return cls(
            gemini_api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"),
            gemini_models=models,
            endpoint=os.environ.get("KRILLION_LLM_ENDPOINT", DEFAULT_ENDPOINT),
            model=os.environ.get("KRILLION_LLM_MODEL", DEFAULT_MODEL),
            api_key=os.environ.get("KRILLION_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"),
            timeout=float(os.environ.get("KRILLION_LLM_TIMEOUT", "6.0")),
        )


def _extract_json_array(text: str) -> list[dict[str, str]]:
    text = text.strip()
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    results: list[dict[str, str]] = []
    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict) and item.get("answer"):
                results.append(
                    {
                        "answer": str(item["answer"]).strip(),
                        "note": str(item.get("note", "LLM deep-cut suggestion")).strip(),
                    }
                )
            elif isinstance(item, str) and item.strip():
                results.append({"answer": item.strip(), "note": "LLM deep-cut suggestion"})
    return results


def _system_instruction(top_k: int) -> str:
    return (
        "You help players pick legitimate, strictly valid, obscure ('Deep Cut') answers "
        "for Krillion, a rarity trivia game where rarer valid answers score more points. "
        "Pick answers that are DEFINITELY real and widely accepted in standard English "
        "dictionaries/Wikipedia/food/geography databases (not hyper-obscure slang that gets rejected), "
        "yet rarely guessed by casual players. Avoid both obvious answers AND trendy 'clever' clichés. "
        "Use short, clean ASCII English spelling with no diacritics or parentheticals. "
        f'Return ONLY a JSON array of up to {top_k} objects: [{{"answer":"...","note":"short reason"}}].'
    )


def _query_gemini(prompt: str, top_k: int, cfg: LLMConfig) -> list[dict[str, str]]:
    assert cfg.gemini_api_key
    payload_dict = {
        "systemInstruction": {"parts": [{"text": _system_instruction(top_k)}]},
        "contents": [{"role": "user", "parts": [{"text": f"Prompt: {prompt}"}]}],
        "generationConfig": {
            "temperature": 0.35,
            "maxOutputTokens": 320,
            "responseMimeType": "application/json",
        },
    }
    encoded = json.dumps(payload_dict).encode("utf-8")

    for model in cfg.gemini_models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={cfg.gemini_api_key}"
        req = urllib.request.Request(
            url,
            data=encoded,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=cfg.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # Fall through to next fast model on 404/429/500/503
            if exc.code in (404, 429, 500, 502, 503, 504):
                continue
            return []
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            continue

        try:
            parts = data["candidates"][0]["content"]["parts"]
            content = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        except (KeyError, IndexError, TypeError):
            continue
        parsed = _extract_json_array(content)
        if parsed:
            for item in parsed:
                item.setdefault("source", f"gemini:{model}")
                item["source"] = f"gemini:{model}"
            return parsed
    return []


def _query_openai_compat(prompt: str, top_k: int, cfg: LLMConfig) -> list[dict[str, str]]:
    payload = json.dumps(
        {
            "model": cfg.model,
            "temperature": 0.35,
            "max_tokens": 320,
            "messages": [
                {"role": "system", "content": _system_instruction(top_k)},
                {"role": "user", "content": f"Prompt: {prompt}"},
            ],
        }
    ).encode("utf-8")

    headers = {"Content-Type": "application/json"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    req = urllib.request.Request(cfg.endpoint, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=cfg.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return []

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return []
    return _extract_json_array(str(content))


def query_llm_candidates(
    prompt: str,
    top_k: int = 5,
    config: LLMConfig | None = None,
) -> list[dict[str, str]]:
    """Query Gemini (if GEMINI_API_KEY is set) or fall back to an OpenAI-compatible server."""
    cfg = config or LLMConfig.from_env()
    if cfg.gemini_api_key:
        results = _query_gemini(prompt, top_k=top_k, cfg=cfg)
        if results:
            return results
    return _query_openai_compat(prompt, top_k=top_k, cfg=cfg)
