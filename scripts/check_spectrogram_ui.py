"""Check query pictures, tensor/PCA descriptors, shared playback and exports in Streamlit."""
import argparse
import base64
import csv
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from music_genome.dataset import file_hash, load_manifest
from music_genome.grid import GAP
from music_genome.settings import ROOT
from music_genome.spectro import descriptors, display, store
from scripts.check_tile_playback import check_reference_preview

os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / ".cache/ms-playwright"))


def check_thumbnail(page, tracks, transform):
    """Check actual browser tile pixels against the selected transform's cached image."""
    track_id = page.locator(".tile-area").first.get_attribute("data-track-id")
    track = next(track for track in tracks if track.track_id == track_id)
    image = page.locator(".grid-image").first.get_attribute("src").split(",", 1)[1]
    canvas = Image.open(io.BytesIO(base64.b64decode(image))).convert("RGB")
    source, _ = store.load_images(transform, tracks)[track_id]
    expected = display.spectrogram_card(track, source, transform)
    box = display.SPECTRUM_BOX
    actual = canvas.crop(tuple(coordinate + GAP for coordinate in box))
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected.crop(box)))


def check_query_picture(page, expect, tracks, transform, track_id):
    """The visible query image must match the reference, independently of selected tiles."""
    image = page.locator(".st-key-sp_query_spectrogram img")
    expect(image).to_be_visible()
    response = page.request.get(image.evaluate("image => image.currentSrc"))
    assert response.ok
    actual = Image.open(io.BytesIO(response.body())).convert("RGB")
    source = store.load_images(transform, tracks)[track_id][0]
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(display.colourise(source)))
    return image.get_attribute("src")


def choose_transform(page, expect, name):
    previous = page.locator(".grid-image").first.get_attribute("src")
    page.get_by_text({"stft": "STFT", "mel": "Mel", "cqt": "CQT"}[name], exact=True).click()
    expect(page.get_by_text(store.label(name + "_pca") + " · cosine similarity", exact=True)).to_be_visible(timeout=60000)
    page.wait_for_function("old => document.querySelector('.grid-image')?.src !== old", arg=previous)


def main():
    from playwright.sync_api import expect, sync_playwright
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8502")
    args = parser.parse_args()
    tracks = load_manifest()
    ids = json.loads((store.ROOT / "stft_pca/track_ids.json").read_text())
    track = next(track for track in tracks if track.track_id == ids[-1])
    errors = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, args=["--autoplay-policy=document-user-activation-required"])
        page = browser.new_page(viewport={"width": 1600, "height": 1500})
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(args.url, wait_until="domcontentloaded")
        expect(page.get_by_role("tab", name="Spectrogram", exact=True)).to_be_visible(timeout=60000)
        page.get_by_role("tab", name="Spectrogram", exact=True).click()
        expect(page.get_by_text(store.label("stft_pca") + " · cosine similarity", exact=True)).to_be_visible(timeout=60000)
        expect(page.locator(".tile-area")).to_have_count(16)
        check_thumbnail(page, tracks, "stft")
        # All descriptors use the same UI and thumbnail; PCA stays the default.
        for descriptor in ("hog", "lbp", "pixels", "pca"):
            page.get_by_role("combobox", name="Descriptor", exact=True).click()
            page.get_by_role("option", name=descriptors.LABELS[descriptor], exact=True).click()
            expect(page.get_by_text(store.label("stft_" + descriptor) + " · cosine similarity", exact=True)).to_be_visible(timeout=60000)
        for transform in ("mel", "cqt", "stft"):
            choose_transform(page, expect, transform)
            check_thumbnail(page, tracks, transform)
        page.locator(".tile-area .play").first.click()
        page.wait_for_function("window.__musicGenomePlayer.audio.currentTime > .25")
        page.locator(".tile-area .play").first.click()
        assert page.evaluate("window.__musicGenomePlayer.audio.paused")
        # Show a library query's picture above the grid, then select a different result.
        song = page.get_by_role("combobox", name="Choose a library song", exact=True)
        song.fill(track.track_id)
        page.get_by_role("option").filter(has_text=track.track_id).click()
        page.get_by_role("button", name="Find similar", exact=True).click()
        expect(page.locator(".tile-area")).to_have_count(8, timeout=60000)
        reference_picture = check_query_picture(page, expect, tracks, "stft", track.track_id)
        check_reference_preview(page, expect, track.track_id)
        assert check_query_picture(page, expect, tracks, "stft", track.track_id) == reference_picture
        page.screenshot(path=str(ROOT / "docs/images/stft_pca_query.png"), full_page=True)
        print("PCA/pixel choices, library query picture and playback passed.", flush=True)
        # An uploaded query must show the same numeric spectrogram as its reference audio.
        page.get_by_text("Audio file", exact=True).click()
        page.locator('input[type="file"]').set_input_files(track.audio_path)
        expect(page.get_by_text(Path(track.audio_path).name, exact=True)).to_be_visible()
        page.get_by_role("button", name="Find similar", exact=True).click()
        expect(page.get_by_text("Query: Uploaded audio", exact=True)).to_be_visible(timeout=60000)
        check_reference_preview(page, expect, "upload:" + file_hash(track.audio_path))
        previous_plot = check_query_picture(page, expect, tracks, "stft", track.track_id)
        page.get_by_text("Download this view", exact=True).click()
        with page.expect_download() as downloaded:
            page.get_by_role("button", name="Results CSV", exact=True).click()
        result = store.ROOT / "uploaded_query_results.csv"
        downloaded.value.save_as(str(result))
        with result.open() as stream:
            rows = list(csv.DictReader(stream))
        source = next(row for row in rows if row["track_id"] == track.track_id)
        assert float(source["cosine_similarity"]) > .9999
        # A second upload must replace the visible picture instead of reusing stale pixels.
        second = next(track for track in tracks if track.track_id == ids[len(ids) // 2])
        page.locator('input[type="file"]').set_input_files(second.audio_path)
        page.get_by_role("button", name="Find similar", exact=True).click()
        expect(page.locator(".query-preview")).to_have_attribute("data-track-id", "upload:" + file_hash(second.audio_path), timeout=60000)
        image = page.locator(".st-key-sp_query_spectrogram img")
        expect(image).not_to_have_attribute("src", previous_plot)
        check_query_picture(page, expect, tracks, "stft", second.track_id)
        # Wait for the new source tile: the query picture renders before the result grid.
        source_tile = page.locator(f'.tile-area[data-track-id="{second.track_id}"]')
        expect(source_tile).to_be_visible(timeout=60000)
        source_tile.locator(".play").click()
        page.wait_for_function("window.__musicGenomePlayer.track?.context === 'collection' && window.__musicGenomePlayer.audio.currentTime > .25")
        page.get_by_role("button", name="Reset spectrogram view", exact=True).click()
        expect(page.locator(".query-preview")).to_have_count(0)
        expect(page.locator(".st-key-sp_query_spectrogram")).to_have_count(0)
        expect(page.get_by_text(store.label("stft_pca") + " · cosine similarity", exact=True)).to_be_visible()
        page.wait_for_function("window.__musicGenomePlayer.audio.paused && window.__musicGenomePlayer.track === null")
        assert not errors, errors
        browser.close()
    report = {"catalog_tracks": len(tracks), "feature_tracks": len(ids), "page_errors": errors,
              "checks": ["PCA default", "HOG/LBP/pixels/PCA selector", "STFT/Mel/CQT thumbnail pixels",
                         "visible library query image pixels", "result selection retains query image", "tile play/pause",
                         "query preview playback", "visible upload query image pixels", "layout/filter retention",
                         "PCA uploaded-source retrieval/export", "replacement upload refreshes image", "reset clears image and stops playback"]}
    store.write_json(store.ROOT / "browser_validation.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
