"""Check the shared panel workspace, browser fullscreen and image-only hover tiles."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from music_genome.dataset import load_manifest
from music_genome.settings import CACHE, ROOT

os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / ".cache/ms-playwright"))


def main():
    from playwright.sync_api import TimeoutError, expect, sync_playwright
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8502")
    args = parser.parse_args()
    track = load_manifest()[-1]
    errors, checks = [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1720, "height": 1150})
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(args.url)
        expect(page.get_by_role("tab", name="Spectrogram", exact=True)).to_have_attribute("aria-selected", "true", timeout=60000)
        for label in ("Spectrogram", "Foundation models", "Handcrafted"):
            print(f"Checking {label} fullscreen workspace…", flush=True)
            page.get_by_role("tab", name=label, exact=True).click()
            expect(page.locator(".tile-area")).to_have_count(16, timeout=60000)
            expect(page.locator('[data-testid="stSidebar"]')).not_to_be_visible()
            page.get_by_role("button", name="Enter fullscreen", exact=True).click()
            page.wait_for_function("document.fullscreenElement === document.documentElement")
            # Traversal and independent panels stay usable inside fullscreen.
            old_grid = page.locator(".grid-image").first.get_attribute("src")
            page.get_by_role("combobox", name="Grid traversal", exact=True).click()
            page.get_by_role("option", name="Spiral outward", exact=True).click()
            expect(page.get_by_role("combobox", name="Grid traversal", exact=True)).to_have_value("Spiral outward")
            expect(page.locator(".grid-image").first).not_to_have_attribute("src", old_grid, timeout=60000)
            page.get_by_text("Collection", exact=True).click()
            expect(page.get_by_role("textbox", name="Filter metadata", exact=True)).to_be_visible()
            page.get_by_text("Layout experiments", exact=True).click()
            expect(page.get_by_role("spinbutton", name="Random seed", exact=True)).to_be_visible()
            page.wait_for_function("document.fullscreenElement !== null")
            if label == "Spectrogram":
                tile = page.locator(".tile-area").first
                page.mouse.move(5, 5)
                expect(tile.locator(".tile-overlay-label")).to_have_css("opacity", "0")
                tile.hover()
                expect(tile.locator(".tile-overlay-label")).to_have_css("opacity", "1")
                tile.locator(".play").click()
                page.wait_for_function("window.__musicGenomePlayer.audio.currentTime > .25")
                page.get_by_role("combobox", name="Grid traversal", exact=True).focus()
                page.mouse.move(5, 5)
                expect(tile.locator(".tile-controls")).to_have_css("opacity", "0")
                tile.locator(".play").focus()
                expect(tile.locator(".tile-controls")).to_have_css("opacity", "1")
                page.keyboard.press("Enter")
                page.wait_for_function("window.__musicGenomePlayer.audio.paused")
                # Finish the selection rerun before typing into its replacement query input.
                detail = page.locator("summary").filter(has_text="Selected song spectrogram").locator("..")
                expect(detail.locator("img")).to_have_count(1, timeout=60000)
            # Collapse the picture while retaining the query player and matching state.
            if label == "Foundation models":
                page.get_by_text("Library song", exact=True).click()
            song = page.get_by_role("combobox", name="Choose a library song", exact=True)
            song.click()
            song.fill(track.track_id)
            try:
                page.get_by_role("option").filter(has_text=track.track_id).click(timeout=5000)
            except TimeoutError:
                page.screenshot(path=str(CACHE / "workspace_failure.png"), full_page=True)
                print({"song_input": song.input_value(), "options": page.get_by_role("option").all_text_contents()[:5]}, flush=True)
                raise
            page.get_by_role("button", name="Find similar", exact=True).click()
            expect(page.locator(".query-preview")).to_have_attribute("data-track-id", track.track_id, timeout=60000)
            if label != "Foundation models":
                query_image = page.locator(".st-key-sp_query_spectrogram img" if label == "Spectrogram" else ".st-key-hc_query_fingerprint img")
                expect(query_image).to_be_visible()
                page.get_by_text("Query representation", exact=True).click()
                expect(query_image).not_to_be_visible()
                expect(page.locator(".query-preview .play")).to_be_visible()
                page.get_by_text("Query representation", exact=True).click()
                expect(query_image).to_be_visible()
            page.get_by_text("Search & query", exact=True).click()
            expect(song).not_to_be_visible()
            expect(page.locator(".tile-area")).to_have_count(8)
            page.screenshot(path=str(ROOT / "docs/images" / (label.lower().replace(" ", "_") + "_workspace.png")), full_page=True)
            page.get_by_role("button", name="Exit fullscreen", exact=True).click()
            page.wait_for_function("document.fullscreenElement === null")
            checks.append({"view": label, "fullscreen_panels": True, "traversal": "Spiral outward",
                           "collapse_keeps_query": True})
        assert not errors, errors
        browser.close()
    report = {"checks": checks, "spectrogram_hover_and_keyboard": True, "page_errors": errors}
    (CACHE / "workspace_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
