"""Firefox + geckodriver (Selenium) interactive & practice-auto runner for Krillion.

Reads visible DOM selectors directly (no screenshots) and queries DeepCutSolver
(curated banks + GeoNames/country datasets + fast Gemini Flash-Lite fallback).

Defaults to human-in-the-loop assist mode on any Krillion page, and restricts
automatic submission strictly to practice URLs (/unlimited or /archive).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from urllib.parse import urlparse

from .solver import Candidate, DeepCutSolver

DEFAULT_URL = "https://krillion.io/unlimited/classic?game=1"

PROMPT_SELECTOR = ".prompt"
COUNT_SELECTOR = ".ds-prompt-count, .rnd"
BEGIN_BTN_SELECTOR = "button.ds-begin-btn"
INPUT_SELECTOR = "input.ds-input"
DIVE_BTN_SELECTOR = "button.ds-dive-btn"
STATUS_SELECTOR = '[role="status"]'


def is_practice_url(url: str) -> bool:
    """Allow auto-submit only on endless/archive practice modes, never the daily dive."""
    parsed = urlparse(url)
    path = parsed.path.lower()
    return path.startswith("/unlimited") or path.startswith("/archive")


def build_firefox_driver(headless: bool = False):
    try:
        from selenium import webdriver
        from selenium.webdriver.firefox.options import Options
        from selenium.webdriver.firefox.service import Service
    except ImportError as exc:
        raise RuntimeError(
            "Selenium is not installed. Run inside .venv or install with: pip install '.[browser]'"
        ) from exc

    options = Options()
    if headless:
        options.add_argument("-headless")

    geckodriver_path = shutil.which("geckodriver")
    service = Service(executable_path=geckodriver_path) if geckodriver_path else Service()
    return webdriver.Firefox(service=service, options=options)


def _find_first_text(driver, selector: str) -> str:
    from selenium.common.exceptions import StaleElementReferenceException, WebDriverException
    from selenium.webdriver.common.by import By

    try:
        for el in driver.find_elements(By.CSS_SELECTOR, selector):
            text = el.text.strip()
            if text:
                return text
    except (StaleElementReferenceException, WebDriverException):
        return ""
    return ""


def _has_visible_input(driver) -> bool:
    from selenium.common.exceptions import StaleElementReferenceException, WebDriverException
    from selenium.webdriver.common.by import By

    try:
        inputs = driver.find_elements(By.CSS_SELECTOR, INPUT_SELECTOR)
        return bool(inputs and inputs[0].is_displayed())
    except (StaleElementReferenceException, WebDriverException):
        return False


def _fill_input(driver, value: str, submit: bool = False) -> bool:
    from selenium.common.exceptions import StaleElementReferenceException, WebDriverException
    from selenium.webdriver.common.by import By
    from selenium.webdriver.common.keys import Keys

    try:
        inputs = driver.find_elements(By.CSS_SELECTOR, INPUT_SELECTOR)
        if not inputs or not inputs[0].is_displayed():
            return False
        inp = inputs[0]
        inp.click()
        inp.clear()
        inp.send_keys(value)
        if submit:
            buttons = driver.find_elements(By.CSS_SELECTOR, DIVE_BTN_SELECTOR)
            if buttons and buttons[0].is_displayed():
                buttons[0].click()
            else:
                inp.send_keys(Keys.RETURN)
        return True
    except (StaleElementReferenceException, WebDriverException):
        return False


def _click_button_containing(driver, *labels: str) -> bool:
    from selenium.common.exceptions import StaleElementReferenceException, WebDriverException
    from selenium.webdriver.common.by import By

    targets = tuple(lbl.upper() for lbl in labels)
    try:
        for btn in driver.find_elements(By.CSS_SELECTOR, "button"):
            if not btn.is_displayed():
                continue
            text = btn.text.strip().upper()
            if any(t in text for t in targets):
                btn.click()
                return True
    except (StaleElementReferenceException, WebDriverException):
        return False
    return False


def _print_candidates(prompt_count: str, prompt: str, results: list[Candidate]) -> None:
    print(f"\n=== {prompt_count or 'PROMPT'} ===")
    print(prompt)
    if not results:
        print("  (no matches — check GEMINI_API_KEY in .env or enter manually)")
        return
    for idx, c in enumerate(results, start=1):
        note = f" — {c.note}" if c.note else ""
        print(f"  [{idx}] {c.answer:<24} [est {c.score:>2}] ({c.source}){note}")


def _print_score_summary(driver) -> None:
    """Print the visible final score summary from the DOM once surfaced."""
    try:
        body_text = driver.execute_script("return document.body.innerText || '';") or ""
    except Exception:
        return
    lines = [line.strip() for line in body_text.splitlines() if line.strip()]
    print("\n" + "=" * 48)
    print("FINAL SCORE SUMMARY")
    print("=" * 48)
    capture = False
    printed = 0
    for line in lines:
        up = line.upper()
        if "COMPLETE" in up and ("DIVE" in up or "GAME" in up or "#" in up):
            capture = True
        if capture:
            print(line)
            printed += 1
            if "LOGBOOK" in up or "NEXT DIVE" in up or printed >= 65:
                break
    if printed == 0:
        for line in lines[-35:]:
            print(line)


def run_assistant(
    url: str = DEFAULT_URL,
    top_k: int = 5,
    use_llm: bool = True,
    auto_fill_top: bool = False,
    auto_practice: bool = False,
    headless: bool = False,
    keep_open: bool = False,
    poll_interval: float = 0.25,
) -> int:
    if auto_practice and not is_practice_url(url):
        print(
            "Refusing --auto-practice on non-practice URL "
            f"({url}). Use /unlimited or /archive, or omit --auto-practice for assist mode.",
            file=sys.stderr,
        )
        return 2

    solver = DeepCutSolver()
    driver = build_firefox_driver(headless=headless)
    print(f"Opened Firefox via geckodriver -> {url}", flush=True)
    driver.get(url)

    mode_label = "Practice auto mode (open -> play -> stop at scores)" if auto_practice else "Assist mode"
    print(f"{mode_label} active (Ctrl+C to stop).", flush=True)

    last_prompt = ""
    pending_candidates: list[Candidate] = []
    attempt_idx = 0
    last_submit_at = 0.0
    confirmed_autocorrect_for = ""
    saw_complete = False
    try:
        while True:
            current_url = driver.current_url or url
            if auto_practice and not is_practice_url(current_url):
                print(
                    f"\nNavigated off practice mode ({current_url}); switching to assist-only.",
                    file=sys.stderr,
                )
                auto_practice = False

            if auto_practice and driver.find_elements("css selector", BEGIN_BTN_SELECTOR):
                if _click_button_containing(driver, "BEGIN DESCENT"):
                    print("Clicked BEGIN DESCENT.", flush=True)
                    time.sleep(0.5)
                    continue

            prompt = _find_first_text(driver, PROMPT_SELECTOR)
            count = _find_first_text(driver, COUNT_SELECTOR)
            has_input = _has_visible_input(driver)

            if prompt and has_input and prompt != last_prompt:
                last_prompt = prompt
                attempt_idx = 0
                confirmed_autocorrect_for = ""
                t0 = time.time()
                pending_candidates = solver.solve(prompt, top_k=top_k, use_llm=use_llm)
                dt = time.time() - t0
                _print_candidates(f"{count or 'PROMPT'} ({dt:.2f}s)", prompt, pending_candidates)

                if auto_practice and pending_candidates:
                    pick = pending_candidates[0].answer
                    if _fill_input(driver, pick, submit=True):
                        attempt_idx = 1
                        last_submit_at = time.time()
                        print(f"  -> submitted: {pick}", flush=True)
                elif auto_fill_top and pending_candidates:
                    if _fill_input(driver, pending_candidates[0].answer, submit=False):
                        print(f"  -> pre-filled '{pending_candidates[0].answer}' (press Enter in Firefox)")
                elif pending_candidates:
                    choice = input("  Pick [1-N], custom text, or Enter to skip: ").strip()
                    if choice.isdigit() and 1 <= int(choice) <= len(pending_candidates):
                        chosen = pending_candidates[int(choice) - 1].answer
                        _fill_input(driver, chosen, submit=False)
                        print(f"  -> filled '{chosen}' (review & press Enter in Firefox)")
                    elif choice:
                        _fill_input(driver, choice, submit=False)
                        print(f"  -> filled '{choice}' (review & press Enter in Firefox)")

            elif auto_practice and has_input and last_prompt:
                status = _find_first_text(driver, STATUS_SELECTOR).lower()
                if "submit again to confirm" in status and confirmed_autocorrect_for != last_prompt:
                    confirmed_autocorrect_for = last_prompt
                    print(f"  -> confirming autocorrect: {status}", flush=True)
                    _click_button_containing(driver, "DIVE")
                    last_submit_at = time.time()
                elif (
                    time.time() - last_submit_at >= 3.8
                    and attempt_idx < len(pending_candidates)
                    and not status
                    and _has_visible_input(driver)
                ):
                    # Try next candidate if the previous answer was silently rejected or cleared
                    next_pick = pending_candidates[attempt_idx].answer
                    attempt_idx += 1
                    print(f"  -> retrying next pick ({attempt_idx}/{len(pending_candidates)}): {next_pick}", flush=True)
                    _fill_input(driver, next_pick, submit=True)
                    last_submit_at = time.time()
                elif (
                    time.time() - last_submit_at >= 1.2
                    and attempt_idx < len(pending_candidates)
                    and any(w in status for w in ("not in", "try again", "invalid", "didn't recognize", "unknown"))
                ):
                    next_pick = pending_candidates[attempt_idx].answer
                    attempt_idx += 1
                    print(f"  -> rejected ({status}); trying: {next_pick}", flush=True)
                    _fill_input(driver, next_pick, submit=True)
                    last_submit_at = time.time()

            elif auto_practice and not has_input:
                if "DIVE COMPLETE" in count.upper() or "GAME COMPLETE" in count.upper():
                    saw_complete = True
                    if _click_button_containing(driver, "SURFACE"):
                        print("\nClicked SURFACE — waiting for score summary...", flush=True)
                        time.sleep(2.0)
                        _print_score_summary(driver)
                        if keep_open and not headless:
                            input("\nPress Enter to close Firefox...")
                        return 0
                if _click_button_containing(driver, "SURFACE"):
                    print("\nClicked SURFACE — waiting for score summary...", flush=True)
                    time.sleep(2.0)
                    _print_score_summary(driver)
                    if keep_open and not headless:
                        input("\nPress Enter to close Firefox...")
                    return 0
                if _click_button_containing(driver, "DESCEND"):
                    time.sleep(0.4)
                    continue
                if saw_complete:
                    _print_score_summary(driver)
                    if keep_open and not headless:
                        input("\nPress Enter to close Firefox...")
                    return 0

            time.sleep(poll_interval)
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    finally:
        driver.quit()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="krillion-deepcut-firefox",
        description="Control Firefox via geckodriver using DOM selectors (no screenshots).",
    )
    parser.add_argument("--url", default=DEFAULT_URL, help=f"Target URL (default: {DEFAULT_URL})")
    parser.add_argument("-n", "--top", type=int, default=5, help="Number of suggestions to show")
    parser.add_argument("--no-llm", action="store_true", help="Disable Gemini/local LLM fallback")
    parser.add_argument("--auto-fill-top", action="store_true", help="Pre-fill #1 suggestion without submitting")
    parser.add_argument(
        "--auto-practice",
        action="store_true",
        help="Auto-run from open to scores on /unlimited or /archive practice pages only",
    )
    parser.add_argument("--headless", action="store_true", help="Run Firefox headlessly")
    parser.add_argument("--keep-open", action="store_true", help="Keep Firefox open at scores until Enter")
    args = parser.parse_args(argv)
    return run_assistant(
        url=args.url,
        top_k=args.top,
        use_llm=not args.no_llm,
        auto_fill_top=args.auto_fill_top,
        auto_practice=args.auto_practice,
        headless=args.headless,
        keep_open=args.keep_open,
    )


if __name__ == "__main__":
    sys.exit(main())
