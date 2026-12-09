# Validation scope

The full catalog has 8,000 checksum/CRC-verified FMA Small originals and 7,988 usable reference IDs. CLAP has 512 dimensions; MERT has 768. Both caches passed finite unit-vector, stable-ID, identical-excerpt top-1, library-query exclusion and final-page raster/Hilbert checks. Full preparation, extraction timings and per-ID exclusions are in [FMA download evidence](FMA_DOWNLOAD.md).

The automated suite covers cache provenance, exact ranking, audio preparation, queries and reference previews, ordering/traversal, pagination, exports, callbacks, projection cache identity and lazy ID-bound Atlas media. Projection checks use actual t-SNE and reject changed provenance. Media checks cover bounded byte-range responses, PNG thumbnails and unknown/path-traversal IDs.

All 23 full-catalog foundation Chromium checks passed after the tab refactor, with zero page errors. They cover real Streamlit tile play/pause/resume/stop, keyboard activation, shared comparison playback, reset, description/library/upload queries and query-reference playback in both model spaces. Atlas passed separate Chromium checks with the official component and all 7,988 CLAP points: real dot selection, the correct square thumbnail/audio ID, advancing playback, pause/resume on UMAP and t-SNE, lazy placeholder tabs and return to the foundation view, with zero page errors. The current automated suite passes 102 tests, and `pip check` reports no broken requirements. See `scripts/check_atlas.py`; browser checks require a running temporary server and Playwright Chromium.

Run `.venv/bin/python -m pytest -q` and `.venv/bin/python -m pip check`. Use `.venv/bin/python scripts/fma.py browser --queries` for query playback and `.venv/bin/python scripts/check_atlas.py` for the map. Evidence is written under `cache/fma_small`; screenshots live in `docs/images`. Stop the temporary server afterwards using `.venv/bin/python scripts/stop_streamlit.py`.

Checks establish functioning implementation and media decoding, not subjective listening quality or semantic retrieval accuracy. The [MERT diagnostic](SIMILARITY_DIAGNOSTIC.md) documents its high raw-cosine baseline without changing rankings. Individual perceptual evaluation, reports and showcase video remain future work.

## Handcrafted and representation-selector checks

Full handcrafted extraction completed for all **7,988 reference songs**, with no failures, using four CPU workers in **523.23 s**. Validation passed catalog-ID coverage, missing-value masks, frozen corpus preprocessing, matching library/reference fingerprints and self-query exclusion. Original audio and CLAP/MERT caches were retained.

Chromium passed library and uploaded query fingerprints, retaining the query fingerprint while selecting a result, shared query/tile audio playback, filter/layout persistence, retrieving an uploaded source excerpt, and reset. The representation explorer passed CLAP and Handcrafted switching with UMAP and t-SNE: correct clicked-point thumbnail/audio IDs and play/pause/resume, with zero page errors.

Reproduce with `scripts/handcrafted.py validate`, `scripts/check_handcrafted.py` and `scripts/check_atlas.py`. Local evidence is in `cache/fma_small/handcrafted_v1/validation.json`, `handcrafted_browser_validation.json` and `atlas_validation.json`. Generated screenshots are `docs/images/handcrafted_query.png` and `handcrafted_atlas.png`.

## Person 3 integration

The Person 3 review branch integrates the updated shared UI from local `main`. The combined suite passed **116 tests**, with **one native Tk test skipped** on this machine. The pre-integration shared UI suite passed 102 tests. `pip check` passed after installing Person 3's declared `scikit-image` and `matplotlib` dependencies and refreshing the local lock snapshot.

A before/after inventory verified all 8,045 source-data files and 24,173 existing cache files were retained. The catalog, CLAP/MERT matrices and handcrafted matrices retained their hashes. No data or cache paths are tracked by the fetched Person 3 branch. Its generated full spectrogram caches are not transferred by Git; the local UI reports missing caches until they are extracted.

Atlas browser checks now verify automatic top-level genre selection in all four CLAP/Handcrafted UMAP/t-SNE maps, plus correct clicked-point media and playback. All source genre tags remain available in the point metadata.

The live combined Person 3 branch also passed all four genre-coloured Atlas maps and all eight handcrafted browser checks (library/upload fingerprints, query retention, playback, source retrieval and reset), with no page errors. Browser screenshots were refreshed on that branch.
