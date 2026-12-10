"""Check real tile playback, selection and layout changes in Chromium."""
import json
import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from music_genome.settings import CACHE, ROOT
from music_genome.dataset import file_hash, load_manifest

os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / ".cache" / "ms-playwright"))


def choose_model(page, expect, model):
    from playwright.sync_api import TimeoutError
    # A pending upload rerun may replace an open menu; retry the visible action.
    label = page.get_by_text(f"{model} · cosine similarity", exact=True)
    for _ in range(3):
        expect(page.get_by_role("button", name="Stop", exact=True)).not_to_be_visible(timeout=60000)
        if label.is_visible():
            return
        page.get_by_role("combobox", name="Embedding model", exact=True).click()
        try:
            page.get_by_role("option", name=model, exact=True).click(timeout=3000)
        except TimeoutError:
            continue
        expect(label).to_be_visible(timeout=60000)
        return
    page.screenshot(path=str(CACHE / "model_menu_failure.png"), full_page=True)
    raise AssertionError(f"Could not choose {model} after pending reruns.")


def check_reference_preview(page, expect, track_id):
    """The excluded reference remains playable while inspecting its results."""
    reference = page.locator(".query-preview")
    expect(reference).to_have_attribute("data-track-id", track_id)
    reference.locator(".play").click()
    page.wait_for_function("window.__musicGenomePlayer.track?.context === 'query' && window.__musicGenomePlayer.audio.currentTime > .25")
    reference.locator(".play").click()
    assert page.evaluate("window.__musicGenomePlayer.audio.paused")
    paused = page.evaluate("window.__musicGenomePlayer.audio.currentTime")
    reference.locator(".play").click()
    page.wait_for_function("(old) => window.__musicGenomePlayer.audio.currentTime > old + .2", arg=paused)
    # Changing a traversal or filtering every result out must retain the reference.
    page.get_by_role("combobox", name="Grid traversal", exact=True).click()
    page.get_by_role("option", name="Hilbert", exact=True).click()
    metadata = page.get_by_role("textbox", name="Filter metadata", exact=True)
    if not metadata.is_visible():
        page.get_by_text("Collection", exact=True).click()
    metadata.fill("no matching recording 7654321"); metadata.press("Enter")
    expect(page.locator(".tile-area")).to_have_count(0)
    assert page.evaluate("!window.__musicGenomePlayer.audio.paused && window.__musicGenomePlayer.track.context === 'query'")
    metadata.fill(""); metadata.press("Enter")
    expect(page.locator(".tile-area")).to_have_count(8, timeout=30000)
    # A result and the reference replace each other in the same player.
    page.locator(".tile-area .play").first.click()
    page.wait_for_function("window.__musicGenomePlayer.track.context === 'collection' && window.__musicGenomePlayer.audio.currentTime > .2")
    expect(reference).to_have_attribute("data-track-id", track_id)
    reference.locator(".play").click()
    page.wait_for_function("window.__musicGenomePlayer.track.context === 'query' && window.__musicGenomePlayer.audio.currentTime > .2")
    assert page.evaluate("window.__musicGenomePlayer.audio.duration <= 30.01")
    reference.locator(".stop").click()
    assert page.evaluate("window.__musicGenomePlayer.audio.paused && window.__musicGenomePlayer.audio.currentTime === 0")


def check_queries(page, expect):
    """Submit real forms, then verify exported results from both model spaces."""
    print("Checking query forms…", flush=True)
    track = load_manifest()[-1]
    page.get_by_role("textbox", name="Describe the music").fill("slow instrumental piano music")
    page.get_by_role("button", name="Search music", exact=True).click()
    expect(page.get_by_text("Query: slow instrumental piano music", exact=True)).to_be_visible(timeout=60000)
    expect(page.locator(".query-preview")).to_have_count(0)
    page.get_by_text("Library song", exact=True).click()
    song = page.get_by_role("combobox", name="Choose a library song")
    song.fill(track.track_id)
    page.get_by_role("option").filter(has_text=track.track_id).click()
    page.get_by_role("button", name="Find similar", exact=True).click()
    expect(page.get_by_text(f"Query: {track.label}", exact=True)).to_be_visible(timeout=30000)
    checks = ["CLAP description form", "library song form"]
    for model in ("CLAP", "MERT"):
        choose_model(page, expect, model)
        print(f"Checking {model} library preview…", flush=True)
        check_reference_preview(page, expect, track.track_id)
        checks.append(f"{model} library query reference preview")
    page.screenshot(path=str(ROOT / "docs" / "images" / "query_reference.png"), full_page=True)
    page.get_by_text("Audio file", exact=True).click()
    page.locator('input[type="file"]').set_input_files(track.audio_path)
    expect(page.get_by_text(Path(track.audio_path).name, exact=True)).to_be_visible()
    for model in ("CLAP", "MERT"):
        print(f"Checking {model} upload…", flush=True)
        choose_model(page, expect, model)
        # The old export remains visible while Streamlit finishes a model change.
        expect(page.get_by_text(f"{model} · cosine similarity", exact=True)).to_be_visible(timeout=60000)
        page.get_by_role("button", name="Find similar", exact=True).click()
        expect(page.get_by_text("Query: Uploaded audio", exact=True)).to_be_visible(timeout=60000)
        check_reference_preview(page, expect, "upload:" + file_hash(track.audio_path))
        checks.append(f"{model} uploaded query reference preview")
        if not page.get_by_role("button", name="Results CSV", exact=True).is_visible():
            page.get_by_text("Download this view", exact=True).click()
        with page.expect_download() as downloaded:
            page.get_by_role("button", name="Results CSV", exact=True).click()
        path = CACHE / f"{model.lower()}_ui_query.csv"
        downloaded.value.save_as(str(path))
        with path.open(encoding="utf-8") as stream:
            first = next(csv.DictReader(stream))
        assert first["track_id"] == track.track_id, first
        assert first["model"] == model and float(first["cosine_similarity"]) > 0.9999, first
        checks.append(f"{model} MP3 upload form and result export")
    checks.extend(["query playback survives layout/filter changes", "query/result share one player",
                   "result inspection preserves query reference"])
    return checks


def check(url="http://127.0.0.1:8501", screenshot_name="streamlit_tile_player.png", queries=False):
    from playwright.sync_api import expect, sync_playwright

    errors = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, args=["--autoplay-policy=document-user-activation-required"])
        page = browser.new_page(viewport={"width": 1440, "height": 1100})
        page.on("pageerror", lambda error: (errors.append(str(error)), print(f"Browser error: {error}", flush=True)))
        page.on("console", lambda message: print(f"Browser console: {message.text}", flush=True) if message.type == "error" else None)
        page.goto(url, wait_until="domcontentloaded")
        page.get_by_role("tab", name="Foundation models", exact=True).click()
        expect(page.locator(".tile-area")).to_have_count(16, timeout=60000)
        assert page.locator(".grid-image").count() == 1
        assert page.locator('audio[controls]').count() == 0
        first_id = page.locator(".tile-area").first.get_attribute("data-track-id")
        # A real click must start decoding immediately and survive selection reruns.
        page.locator(".tile-select").first.click()
        page.wait_for_function("window.__musicGenomePlayer?.audio.currentTime > 0.25", timeout=15000)
        page.wait_for_function("window.__musicGenomePlayer?.audio.currentTime > 1.25", timeout=15000)
        assert page.evaluate("!window.__musicGenomePlayer.audio.paused")
        page.locator(".tile-area .play").first.click()
        page.wait_for_function("window.__musicGenomePlayer.audio.paused")
        paused = page.evaluate("window.__musicGenomePlayer.audio.currentTime")
        page.wait_for_timeout(350)
        assert abs(page.evaluate("window.__musicGenomePlayer.audio.currentTime") - paused) < 0.1
        page.locator(".tile-area .play").first.click()
        page.wait_for_function("!window.__musicGenomePlayer.audio.paused")
        page.locator(".tile-area .stop").first.click()
        assert page.evaluate("window.__musicGenomePlayer.audio.paused && window.__musicGenomePlayer.audio.currentTime === 0")
        # Choosing another tile replaces the sound instead of adding a player.
        page.locator(".tile-area .play").nth(1).click()
        page.wait_for_function("window.__musicGenomePlayer.audio.currentTime > 0.25")
        assert page.evaluate("window.__musicGenomePlayer.track.track_id") != first_id
        page.locator(".tile-area .stop").nth(1).click()
        # The existing query inputs must be above the canvas.
        assert page.get_by_role("textbox", name="Describe the music").bounding_box()["y"] < page.locator(".grid-image").bounding_box()["y"]
        page.get_by_role("button", name="Find neighbours", exact=True).click()
        expect(page.get_by_role("button", name="Find neighbours", exact=True)).to_be_visible()
        expect(page.locator('.st-key-similarity_panel [data-testid="stDataFrame"]')).to_be_visible(timeout=15000)
        # Comparison playback shares the same controller and cell boundaries.
        page.get_by_text("Layout experiments", exact=True).click()
        page.get_by_text("Compare layouts", exact=True).click()
        expect(page.get_by_role("checkbox", name="Compare layouts", exact=True)).to_be_checked()
        expect(page.locator(".grid-image")).to_have_count(2, timeout=15000)
        page.locator(".tile-select").nth(8).click()
        page.wait_for_function("window.__musicGenomePlayer.audio.currentTime > 0.25")
        assert page.evaluate("!window.__musicGenomePlayer.audio.paused")
        page.locator(".tile-area .stop").nth(8).click()
        assert not errors, errors
        screenshot = ROOT / "docs" / "images" / screenshot_name
        page.get_by_text("Compare layouts", exact=True).click()
        expect(page.locator(".grid-image")).to_have_count(1)
        page.screenshot(path=str(screenshot), full_page=True)
        # Native buttons remain usable with the keyboard, without a second player.
        page.locator(".tile-area .play").first.focus()
        page.keyboard.press("Enter")
        page.wait_for_function("window.__musicGenomePlayer.audio.currentTime > 0.25")
        page.get_by_role("button", name="Reset collection", exact=True).click()
        page.wait_for_function("window.__musicGenomePlayer.audio.paused && window.__musicGenomePlayer.track === null")
        query_checks = check_queries(page, expect) if queries else []
        assert not errors, errors
        browser.close()
    report = {"browser": "Chromium", "tracks": len(load_manifest()),
              "checks": ["single canvas", "tile play", "play survives selection rerun", "pause", "resume",
                         "stop and rewind", "switch song", "top search", "side similarity", "shared comparison playback",
                         "keyboard playback", "reset stops playback", *query_checks],
              "page_errors": errors, "screenshot": str(screenshot.relative_to(ROOT))}
    (CACHE / "tile_playback_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--screenshot", default="streamlit_tile_player.png")
    parser.add_argument("--queries", action="store_true")
    args = parser.parse_args()
    check(args.url, args.screenshot, args.queries)
