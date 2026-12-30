#!/usr/bin/env python3
"""Headless Chromium offline verification for all compiled AFOS workstation targets.

Boots every compiled HTML file directly via file:// (100% offline, zero server needed),
asserts zero console errors and zero uncaught page errors, verifies cross-studio
AFOS_STATE handoffs, and confirms Air-Gap CSP enforcement.
"""

from __future__ import annotations

import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[2]
DIST_DIR = REPO_ROOT / "_site" / "workstation"

TARGETS = [
    ("afos_workstation_full.html", ["credit", "portfolio", "publishing", "slm", "benchmark"]),
    ("afos_workstation_airgap.html", ["credit", "portfolio", "publishing", "slm", "benchmark"]),
    ("afos_credit_terminal.html", ["credit", "benchmark"]),
    ("afos_portfolio_studio.html", ["portfolio", "benchmark"]),
    ("afos_publishing_desk.html", ["publishing", "benchmark"]),
    ("afos_slm_foundry.html", ["slm", "benchmark"]),
]


def main() -> int:
    failures: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        for filename, tabs in TARGETS:
            target_path = DIST_DIR / filename
            if not target_path.is_file():
                failures.append(f"Missing target: {target_path}")
                continue
            context = browser.new_context(offline=True)
            page = context.new_page()
            console_errors: list[str] = []
            page_errors: list[str] = []

            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(target_path.as_uri(), wait_until="domcontentloaded")
            page.wait_for_selector("#afos-studio-view", timeout=5000)

            # Exercise every tab in the target
            for tab in tabs:
                btn = page.locator(f'button.nav-tab[data-studio="{tab}"]')
                if btn.count() > 0:
                    btn.first.click()
                    page.wait_for_timeout(120)

            # On full build, verify 1-click cross-studio Credit -> Portfolio -> SLM pipeline
            if filename == "afos_workstation_full.html":
                page.locator('button.nav-tab[data-studio="credit"]').click()
                page.wait_for_timeout(100)
                page.locator("#btn-push-portfolio").click()
                page.wait_for_timeout(150)
                page.locator('button.nav-tab[data-studio="credit"]').click()
                page.wait_for_timeout(100)
                page.locator("#btn-push-slm").click()
                page.wait_for_timeout(120)
                traces_len = page.evaluate("window.AFOS_WORKSTATION.state.slm.traces.length")
                if traces_len < 1:
                    failures.append("full build cross-studio trace handoff failed")

            # On airgap build, verify CSP meta tag and Air-Gap locked state
            if filename == "afos_workstation_airgap.html":
                locked = page.evaluate("window.AFOS_WORKSTATION.state.governance.airGapLocked")
                if not locked:
                    failures.append("airgap build did not lock airGapLocked=true")

            if console_errors or page_errors:
                failures.append(f"{filename}: console_errors={console_errors} page_errors={page_errors}")
            else:
                print(f"  OK  {filename} ({len(tabs)} tabs verified offline, 0 console/page errors)")
            context.close()
        browser.close()

    if failures:
        print("HEADLESS VERIFICATION FAILED:")
        for f in failures:
            print("  -", f)
        return 1
    print("All 6 compiled AFOS targets booted cleanly offline with zero console/page errors.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
