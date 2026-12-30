"""Command-line interface for krillion-deepcut."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys

from .solver import Candidate, DeepCutSolver


def _copy_to_clipboard(text: str) -> bool:
    for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"]):
        if shutil.which(cmd[0]):
            try:
                subprocess.run(cmd, input=text.encode("utf-8"), check=True, timeout=3)
                return True
            except (subprocess.SubprocessError, OSError):
                continue
    return False


def _format_results(results: list[Candidate]) -> str:
    if not results:
        return "No local matches found. Fetch datasets (scripts/fetch_datasets.py) or start a local LLM server."
    lines = []
    for idx, c in enumerate(results, start=1):
        note = f" — {c.note}" if c.note else ""
        lines.append(f"{idx}. {c.answer:<24} [est {c.score:>2}] ({c.source}){note}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="krillion-deepcut",
        description="Suggest rare, valid Deep Cut answers for Krillion-style trivia prompts.",
    )
    parser.add_argument("prompt", nargs="?", help="Trivia prompt text")
    parser.add_argument("-n", "--top", type=int, default=5, help="Number of candidates to display (default: 5)")
    parser.add_argument("-i", "--interactive", action="store_true", help="Run in interactive REPL mode")
    parser.add_argument("--no-llm", action="store_true", help="Disable optional OpenAI-compatible LLM fallback")
    parser.add_argument("--copy", action="store_true", help="Copy the top answer to clipboard (wl-copy / xclip)")
    args = parser.parse_args(argv)

    solver = DeepCutSolver()

    def handle_prompt(text: str) -> None:
        results = solver.solve(text, top_k=args.top, use_llm=not args.no_llm)
        print(_format_results(results))
        if args.copy and results:
            if _copy_to_clipboard(results[0].answer):
                print(f"(Copied '{results[0].answer}' to clipboard)")

    if args.interactive or not args.prompt:
        print("krillion-deepcut REPL — paste a prompt (empty line or Ctrl+D to quit)")
        while True:
            try:
                line = input("\nprompt> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not line:
                return 0
            handle_prompt(line)
    else:
        handle_prompt(args.prompt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
