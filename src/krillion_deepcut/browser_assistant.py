"""Firefox + geckodriver (Selenium) interactive assistant for Krillion.

Reads visible DOM selectors directly (no screenshots) and queries DeepCutSolver.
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
    from selenium.webdriver.common.by import By

    for el in driver.find_elements(By.CSS_SELECTOR, selector):
        text = el.text.strip()
        if text:
            return text
    return ""


def _fill_input(driver, value: str, submit: bool = False) -> bool:
    from selenium.common.exceptions import StaleElementReferenceException, WebDriverException
    from selenium.webdriver.common.by import By
    from selenium.webdriver.common.keys import Keys

    try:
        inputs = driver.find_elements(By.CSS_SELECTOR, INPUT_SELECTOR)
        if not inputs:
            return False
        inp = inputs[0]
        if not inp.is_displayed():
            return False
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
    header = f"\n=== {prompt_count or 'PROMPT'} ==="
    print(header)
    print(prompt)
    if not results:
        print("  (no local matches — type your own answer or enable local LLM)")
        return
    for idx, c in enumerate(results, start=1):
        note = f" — {c.note}" if c.note else ""
        print(f"  [{idx}] {c.answer:<24} [est {c.score:>2}] ({c.source}){note}")


def run_assistant(
    url: str = DEFAULT_URL,
    top_k: int = 5,
    use_llm: bool = True,
    auto_fill_top: bool = False,
    auto_practice: bool = False,
    headless: bool = False,
    poll_interval: float = 0.35,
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
    print(f"Opened Firefox via geckodriver -> {url}")
    driver.get(url)

    if auto_practice:
        print("Practice auto mode active (Ctrl+C to stop).")
    else:
        print("Assist mode active: watching .prompt via DOM selectors (Ctrl+C to stop).")

    last_prompt = ""
    confirmed_autocorrect_for = ""
    try:
        while True:
            current_url = driver.current_url or url
            if auto_practice and not is_practice_url(current_url):
                print(
                    f"\nNavigated off practice mode ({current_url}); switching to assist-only.",
                    file=sys.stderr,
                )
                auto_practice = False

            # Check if we're on a start screen in practice mode
            if auto_practice:
                if driver.find_elements("css selector", BEGIN_BTN_SELECTOR):
                    _click_button_containing(driver, "BEGIN DESCENT")
                    time.sleep(0.5)
                    continue

            prompt = _find_first_text(driver, PROMPT_SELECTOR)
            count = _find_first_text(driver, COUNT_SELECTOR)
            has_input = bool(driver.find_elements("css selector", INPUT_SELECTOR))

            if prompt and has_input and prompt != last_prompt:
                last_prompt = prompt
                confirmed_autocorrect_for = ""
                results = solver.solve(prompt, top_k=top_k, use_llm=use_llm)
                _print_candidates(count, prompt, results)

                if auto_practice and results:
                    pick = results[0].answer
                    if _fill_input(driver, pick, submit=True):
                        print(f"  -> submitted: {pick}")
                elif auto_fill_top and results:
                    if _fill_input(driver, results[0].answer, submit=False):
                        print(f"  -> pre-filled '{results[0].answer}' (press Enter in Firefox to submit)")
                elif results:
                    choice = input("  Pick [1-N], custom text, or Enter to skip: ").strip()
                    if choice.isdigit() and 1 <= int(choice) <= len(results):
                        chosen = results[int(choice) - 1].answer
                        _fill_input(driver, chosen, submit=False)
                        print(f"  -> filled '{chosen}' (review & press Enter in Firefox)")
                    elif choice:
                        _fill_input(driver, choice, submit=False)
                        print(f"  -> filled '{choice}' (review & press Enter in Firefox)")

            elif auto_practice and has_input:
                status = _find_first_text(driver, STATUS_SELECTOR).lower()
                if "submit again to confirm" in status and confirmed_autocorrect_for != last_prompt:
                    confirmed_autocorrect_for = last_prompt
                    print("  -> confirming autocorrect suggestion")
                    _click_button_containing(driver, "DIVE")

            elif auto_practice and not has_input:
                if _click_button_containing(driver, "DESCEND"):
                    time.sleep(0.6)
                    continue
                if "DIVE COMPLETE" in (count.upper() if count else ""):
                    if _click_button_containing(driver, "SURFACE"):
                        print("\nPractice dive complete!")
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
    parser.add_argument("--no-llm", action="store_true", help="Disable local LLM fallback")
    parser.add_argument("--auto-fill-top", action="store_true", help="Pre-fill #1 suggestion without submitting")
    parser.add_argument(
        "--auto-practice",
        action="store_true",
        help="Auto-submit answers on /unlimited or /archive practice pages only",
    )
    parser.add_argument("--headless", action="store_true", help="Run Firefox headlessly")
    args = parser.parse_args(argv)
    return run_assistant(
        url=args.url,
        top_k=args.top,
        use_llm=not args.no_llm,
        auto_fill_top=args.auto_fill_top,
        auto_practice=args.auto_practice,
        headless=args.headless,
    )


if __name__ == "__main__":
    sys.exit(main())
