"""Verify the full SQLite catalog in isolation, optionally including the live UI."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check_data(database):
    import numpy as np
    from music_genome.settings import AUDIO_ENABLED, DATA
    from music_genome.dataset import load_manifest, manifest_fingerprint
    from music_genome.atlas_sources import REPRESENTATIONS, load_representation
    from music_genome.explorer import Explorer
    from music_genome.handcrafted import HandcraftedStore, GROUPS
    from music_genome.portable.database import connect, read_representation
    from music_genome.portable.prompts import text_bank
    from music_genome.projections import projection_spec, projection_path, load_projection
    from music_genome.spectro import store
    from music_genome.analysis.foundation import experiments, semantic

    assert not AUDIO_ENABLED
    tracks = tuple(load_manifest(verify_audio=False))
    assert all(not Path(t.audio_path).exists() for t in tracks)
    checks, maps = {}, 0
    with connect(database) as connection:
        assert connection.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        for name in REPRESENTATIONS:
            source, matrix, config = load_representation(name, tracks)
            saved, ids, _ = read_representation(connection, name)
            rows = {track_id: i for i, track_id in enumerate(ids)}
            np.testing.assert_allclose(matrix, saved[[rows[t.track_id] for t in source]], atol=1e-6, rtol=1e-6)
            for method in ("UMAP", "t-SNE"):
                spec = projection_spec(source, matrix, config, method)
                xy = load_projection(projection_path(spec), source, spec)
                assert xy.shape == (len(source), 2)
                maps += 1
            checks[name] = list(matrix.shape)
            del matrix, saved
    explorer = Explorer(tracks)
    for name in ("CLAP", "MERT", *store.REPRESENTATIONS):
        _, config = explorer.feature_store(name)
        query_id = config.get("track_ids", explorer.ids)[0]
        matches = explorer.retrieve(name, {"kind": "example", "value": query_id})
        assert query_id not in dict(matches) and matches
        # Retain only the small foundation matrices for the following lab checks.
        if name not in ("CLAP", "MERT"):
            explorer.features.pop(name)
    handcrafted = HandcraftedStore(tracks)
    matches, _ = handcrafted.cached_search({"kind": "example", "value": handcrafted.ids[0]}, dict.fromkeys(GROUPS, 1))
    assert handcrafted.ids[0] not in dict(matches)
    assert len(handcrafted.query_fingerprint({"kind": "example", "value": handcrafted.ids[0]})[0]) == 115
    bank = text_bank(tracks)
    assert explorer.retrieve("CLAP", {"kind": "text", "value": next(iter(bank))})
    for name in ("CLAP", "MERT"):
        matrix, _ = explorer.feature_store(name)
        route, curve = experiments.bridge(matrix, [0, len(matrix) - 1], 5)
        assert len(route) == 5 and all(np.isfinite(curve["Fit to interpolated target"]))
        random = experiments.random_bridge(len(matrix), 0, len(matrix)-1, 5)
        targets = experiments.path_targets(matrix, [0, len(matrix)-1], 5)
        assert np.isfinite(experiments.route_scores(matrix, random, targets, 0, len(matrix)-1)["Fit to interpolated target"]).all()
    first, last = next(iter(semantic.CONTRASTS.values()))
    query = experiments.steer(explorer.features["CLAP"][0][0], bank[first], bank[last], 1)
    assert np.isclose(np.linalg.norm(query), 1)
    assert not explorer.encoders
    report = {"catalog_tracks": len(tracks), "manifest_sha256": manifest_fingerprint(tracks),
              "representations": checks, "validated_maps": maps, "saved_text_prompts": len(bank),
              "audio_files_available": 0, "model_encoders_created": 0, "library_queries": 15,
              "navigation_and_steering": "passed", "workspace": str(DATA.parent)}
    return report, tracks


def check_browser(url, tracks):
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / ".cache/ms-playwright"))
    from playwright.sync_api import sync_playwright, expect

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1600, "height": 1100})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url)
        expect(page.get_by_text("Audio-free catalog:", exact=False)).to_be_visible(timeout=60000)
        for name in ("Spectrogram", "Foundation models", "Handcrafted"):
            page.get_by_role("tab", name=name, exact=True).click()
            field = page.get_by_role("combobox", name="Choose a library song", exact=True)
            expect(field).to_be_visible(timeout=60000)
            field.fill(tracks[0].track_id)
            page.get_by_role("option").filter(has_text=tracks[0].track_id).click()
            page.get_by_role("button", name="Find similar", exact=True).click()
            expect(page.locator(".tile-select").first).to_be_visible(timeout=30000)
            page.locator(".tile-select").first.click()
            action = {"Handcrafted": "Find similar to this", "Spectrogram": "Find similar spectrograms",
                      "Foundation models": "Find neighbours"}[name]
            expect(page.get_by_role("button", name=action, exact=True)).to_be_visible()
            expect(page.get_by_text("Audio file", exact=True)).to_have_count(0)
            expect(page.locator(".tile-controls")).to_have_count(0)
            expect(page.locator('[data-testid="stException"]')).to_have_count(0)
        page.get_by_role("tab", name="Foundation models", exact=True).click()
        page.get_by_text("Saved description", exact=True).click()
        page.get_by_role("button", name="Search music", exact=True).click()
        expect(page.locator(".tile-select").first).to_be_visible(timeout=30000)
        page.get_by_role("tab", name="Analysis", exact=True).click()
        expect(page.get_by_role("button", name="Build retrieved-song bridge", exact=True)).to_be_visible(timeout=30000)
        page.get_by_role("button", name="Build retrieved-song bridge", exact=True).click()
        expect(page.get_by_role("heading", name="How closely does each route follow the intermediate targets?", exact=True)).to_be_visible(timeout=30000)
        expect(page.locator(".crossfade-player")).to_have_count(0)
        page.get_by_role("tab", name="Steer a song", exact=True).click()
        expect(page.get_by_role("combobox", name="Song to steer", exact=True)).to_be_visible(timeout=30000)
        page.get_by_role("button", name="Retrieve steered neighbours", exact=True).click()
        expect(page.locator('[data-testid="stException"]')).to_have_count(0)
        page.get_by_role("tab", name="Language correspondence", exact=True).click()
        expect(page.get_by_text("Zero-shot balanced accuracy", exact=True)).to_be_visible(timeout=30000)
        page.get_by_role("tab", name="Artist-disjoint probe", exact=True).click()
        expect(page.get_by_text("Balanced accuracy", exact=True)).to_be_visible()
        page.get_by_role("tab", name="MERT", exact=True).click()
        expect(page.get_by_role("button", name="Build retrieved-song bridge", exact=True)).to_be_visible(timeout=30000)
        expect(page.get_by_role("tab", name="Language correspondence", exact=True)).to_have_count(0)
        page.get_by_role("tab", name="Handcrafted ablation", exact=True).click()
        expect(page.get_by_role("heading", name="Handcrafted features: what makes songs sound alike?", exact=True)).to_be_visible(timeout=60000)
        page.get_by_role("tab", name="Representation comparison", exact=True).click()
        expect(page.get_by_role("heading", name="Which representation groups genres best?", exact=True)).to_be_visible(timeout=60000)
        page.get_by_role("tab", name="Embedding Atlas", exact=True).click()
        expect(page.get_by_text("7,988 songs · 512 features", exact=True)).to_be_visible(timeout=60000)
        expect(page.locator('[data-testid="stException"]')).to_have_count(0)
        expect(page.locator("audio")).to_have_count(0)
        assert not errors, errors
        browser.close()
    return {"queries_labs_analysis_atlas": "passed", "page_errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=ROOT / ".cache/portable-verification")
    parser.add_argument("--url")
    parser.add_argument("--output", type=Path, default=ROOT / "cache/exports/portable_validation.json")
    args = parser.parse_args()
    os.environ["MUSIC_GENOME_DATABASE"] = str(args.database.resolve())
    os.environ["MUSIC_GENOME_PORTABLE_CACHE"] = str(args.workspace.resolve())
    os.environ["HF_HUB_OFFLINE"] = "1"
    report, tracks = check_data(args.database)
    if args.url:
        report["browser"] = check_browser(args.url, tracks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
