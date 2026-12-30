"""Optional OpenAI-compatible HTTP client for local llama.cpp or API fallback."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

DEFAULT_ENDPOINT = "http://127.0.0.1:8080/v1/chat/completions"
DEFAULT_MODEL = "local-model"


@dataclass(frozen=True)
class LLMConfig:
    endpoint: str = DEFAULT_ENDPOINT
    model: str = DEFAULT_MODEL
    api_key: str | None = None
    timeout: float = 8.0

    @classmethod
    def from_env(cls) -> "LLMConfig":
        return cls(
            endpoint=os.environ.get("KRILLION_LLM_ENDPOINT", DEFAULT_ENDPOINT),
            model=os.environ.get("KRILLION_LLM_MODEL", DEFAULT_MODEL),
            api_key=os.environ.get("KRILLION_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"),
            timeout=float(os.environ.get("KRILLION_LLM_TIMEOUT", "8.0")),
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


def query_llm_candidates(
    prompt: str,
    top_k: int = 5,
    config: LLMConfig | None = None,
) -> list[dict[str, str]]:
    """Ask an OpenAI-compatible endpoint (e.g. llama.cpp server) for rare valid answers.

    Returns an empty list gracefully if no server is reachable or the response is invalid.
    """
    cfg = config or LLMConfig.from_env()
    system_msg = (
        "You help players pick legitimate, strictly valid, obscure ('Deep Cut') answers "
        "for a rarity trivia game. Avoid obvious picks AND avoid internet-famous 'clever' clichés. "
        "Use clean ASCII spelling that matches standard English Wikipedia/database titles. "
        f'Return ONLY a JSON array of up to {top_k} objects: [{{"answer":"...","note":"..."}}].'
    )
    payload = json.dumps(
        {
            "model": cfg.model,
            "temperature": 0.4,
            "max_tokens": 350,
            "messages": [
                {"role": "system", "content": system_msg},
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
