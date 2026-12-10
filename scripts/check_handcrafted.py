"""Check full-catalog handcrafted fingerprints, query playback and MP3 upload in Chromium."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from music_genome.dataset import file_hash, load_manifest
from music_genome.settings import CACHE, ROOT
from scripts.check_tile_playback import check_reference_preview

os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / ".cache/ms-playwright"))


def main():
    from playwright.sync_api import expect, sync_playwright
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8502")
    args = parser.parse_args()
    tracks = load_manifest()
    track = tracks[-1]
    errors = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, args=["--autoplay-policy=document-user-activation-required"])
        page = browser.new_page(viewport={"width": 1600, "height": 1400})
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(args.url, wait_until="domcontentloaded")
        expect(page.get_by_role("tab", name="Handcrafted", exact=True)).to_be_visible(timeout=60000)
        page.get_by_role("tab", name="Handcrafted", exact=True).click()
        expect(page.get_by_text(f"{len(tracks):,} songs · 115 features", exact=True)).to_be_visible(timeout=60000)
        expect(page.locator(".tile-area")).to_have_count(16)
        # A library query has its own fingerprint even when a result is selected.
        song = page.get_by_role("combobox", name="Choose a library song", exact=True)
        song.fill(track.track_id)
        page.get_by_role("option").filter(has_text=track.track_id).click()
        page.get_by_role("button", name="Find similar", exact=True).click()
        query = page.locator(".st-key-hc_query_fingerprint")
        selected = page.locator(".st-key-hc_selected_fingerprint")
        expect(query.locator("img")).to_be_visible()
        expect(query.get_by_text(track.label, exact=True)).to_be_visible()
        reference_image = query.locator("img").get_attribute("src")
        check_reference_preview(page, expect, track.track_id)
        page.locator("summary").filter(has_text="Selected song fingerprint").click()
        expect(selected.locator("img")).to_be_visible()
        assert query.locator("img").get_attribute("src") == reference_image
        page.screenshot(path=str(ROOT / "docs/images/handcrafted_query.png"), full_page=True)
        print("Library fingerprint, selection and query playback passed.", flush=True)
        # Uploads use the same frozen preprocessing, fingerprint and playback helpers.
        page.get_by_text("Audio file", exact=True).click()
        page.locator('input[type="file"]').set_input_files(track.audio_path)
        expect(page.get_by_text(Path(track.audio_path).name, exact=True)).to_be_visible()
        page.get_by_role("button", name="Find similar", exact=True).click()
        expect(query.get_by_text("Uploaded query audio", exact=True)).to_be_visible(timeout=60000)
        expect(query.locator("img")).to_be_visible()
        check_reference_preview(page, expect, "upload:" + file_hash(track.audio_path))
        page.get_by_text("Download this view", exact=True).click()
        with page.expect_download() as downloaded:
            page.get_by_role("button", name="Results CSV", exact=True).click()
        result = CACHE / "handcrafted_upload_results.csv"
        downloaded.value.save_as(str(result))
        with result.open() as stream:
            first = next(csv.DictReader(stream))
        assert first["track_id"] == track.track_id and float(first["weighted_distance"]) < .001
        page.get_by_role("button", name="Reset query and filters", exact=True).click()
        expect(query).to_have_count(0)
        expect(page.locator(".tile-area")).to_have_count(16)
        assert not errors, errors
        browser.close()
    report = {"tracks": len(tracks), "checks": ["library query fingerprint", "result selection retains query fingerprint",
              "shared library query playback", "uploaded query fingerprint", "shared upload query playback",
              "layout/filter query retention", "uploaded excerpt retrieves its source", "reset clears fingerprint"],
              "page_errors": errors}
    (CACHE / "handcrafted_browser_validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
