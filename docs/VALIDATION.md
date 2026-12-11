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

## Full local spectrogram extraction and initial STFT UI

All 7,988 catalog songs were attempted on the local Mac, with four CPU workers and **291.82 s** elapsed. Each of STFT/Mel/CQT has 7,987 cached images; all six HOG/LBP stores contain the same 7,987 IDs. `fma_072059` was rejected by the unchanged near-silence threshold, recorded in `spectrogram/failures.jsonl`, and retained in the original audio/catalog. The generated cache including checkpoints occupies **1.702 GiB**.

`scripts/fma.py spectro-validate` passed image coverage, shape/orientation contract, finite unit vectors, ID alignment, stored CSLS offsets and eighteen first/middle/last re-encoding checks (all source cosines >0.9999). Source-data inventory and the existing catalog/CLAP/MERT/handcrafted hashes remained unchanged.

The Streamlit Spectrogram subtab now defaults to STFT + HOG inside the shared main shell. The automated suite passed **117 tests, one native Tk skip**. A real Chromium check passed STFT/Mel/CQT thumbnail-pixel matching, tile playback, library/upload query previews, layout/filter retention, reference retention during result selection, uploaded-source retrieval, CSV export, upload replacement refreshing its plot, and reset returning to STFT while stopping playback. There were no browser page errors.

Evidence: `cache/fma_small/spectrogram/benchmark.json`, `validation.json`, `browser_validation.json`, and `docs/images/stft_explorer.png`. Reproduce through `spectro-extract --workers 4`, `spectro-validate`, `serve`, and `spectro-browser` in the shared FMA runner.

## Direct tensor and PCA descriptors

The current Spectrogram default is **STFT + PCA (95% variance)**. STFT/Mel/CQT now each offer HOG, LBP, pooled pixels and PCA: twelve spaces with 7,987 valid reference rows each. Pixels average 4 × 4 blocks into a 2,048-value vector. PCA uses the complete 32,768-value canonical image; its frozen reference models retain 743 STFT, 1,882 Mel and 1,803 CQT components, explaining 95.0028%, 95.0017% and 95.0008% of centred reference variance respectively. This measures variance before final L2 normalisation, not perceptual retrieval accuracy.

`spectro-validate` passed all twelve spaces, including model/feature checksums, reference fit IDs, input dimensions, variance thresholds, image coverage, finite unit vectors, CSLS offsets and **36 first/middle/last source re-encoding checks**. The automated suite passed **121 tests, with one native Tk test skipped**; `pip check` passed. Tests also measure PCA reconstruction variance and prevent query-time refitting. The original six-space research figures were not recomputed for the new descriptors.

All **twelve live Chromium checks passed**, with no page errors: PCA default, all four descriptor choices, three transform thumbnails, exact visible library/upload query-image pixels, query retention during result selection, tile and reference playback, layout/filter retention, PCA uploaded-source retrieval and CSV export, replacement upload, and reset clearing the picture and stopping playback. The replacement check waits for the new source tile before playing it; the query picture renders before the result grid. Evidence is in `cache/fma_small/spectrogram/browser_validation.json` and [the current query screenshot](images/stft_pca_query.png). Reproduce with `scripts/fma.py spectro-browser` against the running shared app.

An independent preservation check found no changes to all **8,045 source-data files**, **21 existing catalog/feature/image cache hashes**, or the user's `ideas.md`. The feature-only extraction reuses numerical images without rewriting audio, image arrays or HOG/LBP arrays. See [Person 3's README](../README_PERSON_3.md) for structure, attribution and reproduction commands.

## Panel workspace, hover tiles and extended Atlas

The current suite passes **124 tests, one native Tk skip**, with no broken package requirements. Spectrogram is the default querying subtab. Live Chromium checks passed fullscreen entry/exit, real dropdown selection of Spiral outward, independently open panels, collapsed query/representation state retention and the absence of a slide-out sidebar in all three explorers. Spectrogram controls passed hover visibility, hiding without hover/focus, keyboard-focus visibility and keyboard pause. Fullscreen includes the document because Streamlit renders dropdowns in body portals; restricting fullscreen to a nested panel would hide those menus.

All **thirty default projection caches** (fifteen representations × two methods) loaded with validated vector hashes, aligned IDs and matching settings. Twelve live Atlas maps passed genre colours, real dot selection, correct thumbnail/audio IDs and play/pause/resume: CLAP, MERT, Handcrafted and STFT/Mel/CQT PCA, each with UMAP and t-SNE. Spectrogram point thumbnails also matched their numerical transform's display pixels exactly. The other HOG/LBP/pixel layouts passed cache validation through the same source/projection pipeline; this browser run did not individually click all thirty maps.

The twelve spectrogram query/browser checks and eight handcrafted checks also passed after the panel changes, including both input sources and uploaded-source retrieval. A final preservation check verified all 8,045 source files and the same 21 pre-existing catalog/feature/image hashes. No feature extraction or PCA refitting was needed for the UI/map changes.

Evidence: `cache/fma_small/workspace_validation.json`, `atlas_validation.json`, `handcrafted_browser_validation.json` and `spectrogram/browser_validation.json`. Run `scripts/check_workspace.py`, `scripts/check_atlas.py --representations CLAP MERT Handcrafted stft_pca mel_pca cqt_pca`, `scripts/check_handcrafted.py` and `scripts/fma.py spectro-browser` against the shared server. Screenshots are in [the image guide](images/README.md).

## Translucent Atlas previews

The preview-style follow-up passed four live maps: CLAP and STFT PCA in UMAP and t-SNE. Browser checks verify thumbnail opacity 0.55, opaque parent controls, measured preview padding and that the selected dot lies outside the visible card with a four-pixel clearance. Point IDs, transform pixels, genre colours and play/pause/resume checks still pass, with no page errors. Explicit 176 × 176 display dimensions reserve the image space before loading, so late image decoding cannot expand the card over its anchor. The current `atlas_validation.json` and CLAP/STFT PCA screenshots record this focused run.

## Analysis studies and modular routing

The Analysis follow-up passes **130 tests, one native Tk skip**, with no broken requirements. New planted-data checks verify self exclusion, known-artist split disjointness, shared-space text/audio matching and both directions of genre/text evaluation. Chromium passed the Analysis router, absence of the fullscreen button, CLAP language results, MERT retrieval and artist probe, handcrafted ablation and representation comparison, with no page errors. Evidence is `cache/fma_small/analysis/browser_validation.json`, `docs/images/clap_language_analysis.png` and `docs/images/mert_analysis.png`.

Full-catalog foundation computation completed offline on 7,988 original cached vectors per model. The provenance-checked report is `cache/fma_small/analysis/foundation.json`; methods, measured values and limitations are in [FOUNDATION_ANALYSIS.md](FOUNDATION_ANALYSIS.md). All 40,319 pre-existing data/cache files retained their size, modification time and inode; only new analysis artifacts were added. The earlier twelve-space comparison now states its seeded 1,500-song limit; the foundation neighbour/hubness study uses the full catalog. No claim of listening accuracy, multilingual capability or statistical significance follows from genre metrics alone.

## Semantic experiments and listening lab

The refinement passes **132 tests, one native Tk skip**. Planted checks establish endpoint/waypoint retention, no reused bridge recordings, unit-length interpolation, rejection of undefined opposite-vector midpoints, semantic steering at zero/nonzero strength, expected crossfade duration and unchanged source hashes. The pinned offline CLAP text bank and both 512-query centering interventions completed successfully.

Chromium passed nested Foundation models → CLAP/MERT routing, CLAP language contrasts/composition, absence of the MERT language tab, centering results, retrieved bridges for both models, actual crossfaded WAV playback, persistent crossfade controls during CLAP steering, handcrafted ablation and representation comparison, with zero page errors. Comparison is last. Evidence remains `cache/fma_small/analysis/browser_validation.json`; the new listening screenshot is `docs/images/clap_listening_lab.png`. All 40,319 pre-existing data/cache files from the pre-pull inventory remain unchanged; only new analysis artifacts are outside that inventory.

No embedding decoder or music generator was installed. The crossfaded audio is explicitly edited source excerpts, while vector interpolation and text directions select original library recordings. This does not validate perceptual transition quality or instrument/mood correctness. See the expanded [foundation analysis report](FOUNDATION_ANALYSIS.md) for methods and decoder feasibility sources.

## Matched listening comparison and audio-clock timeline

The preview follow-up passes **134 tests, one native Tk skip**. Pure tests verify repeatable random routes with identical endpoints, no repeated middle songs, exact WAV/interval duration agreement, and bounded short-track fades. Chromium passed source/waypoint previews, separate navigation/steering tabs, vector/random WAV playback, automatic mutual pause, midpoint crossfade gains (50% each), seek updates from overlap into solo playback, and the rest of the Analysis views, with no page errors. The screenshot is `docs/images/listening_comparison.png`.

Both timelines are driven by each audio element’s currentTime and sample-derived intervals from the shared builder. Crossfade gains are linear amplitude contributions, not perceived loudness percentages. All 40,319 pre-existing data/cache files remain unchanged. The only new artifacts are analysis/UI validation outputs.

## Inline recording previews

The table-preview follow-up passed nine targeted foundation/interface tests and the full Analysis browser workflow. Browser checks cover real row play/pause for bridge and steered results, no standalone inspection selectors or preparation button, automatic comparison players, collapsible math, and synchronized crossfade gain/seek behaviour. Shared audio playback coordinates row previews and crossfade players. No extraction or reference-vector changes were needed.

## Bidirectional steering and reduced foundation views

The latest suite passes **135 tests, one native Tk skip**. The new test verifies all 16 prompt pairs reverse exactly by swapping the same vectors, and checks opposite signed directional preferences. The offline text bank was rebuilt for the expanded contrasts. Chromium passed both Reverse retrieval and a new Happy → sad contrast, verified stale results disappear on orientation changes, and confirmed Geometry, Neighbours & hubness and Centering experiment are absent. Listening comparisons, inline preview playback, language correspondence, artist probes and cross-prong comparison also pass, with no page errors. All 40,319 original data/cache files retain their size, modification time and inode.

Fresh foundation preparation now computes the artist-disjoint probe and optional CLAP language analysis only; the semantic extension no longer computes centering. Historical geometry/retrieval results in earlier documentation or local reports remain archival and are not active panels.

## Shared song search and random cosine plot

The latest suite passes **136 tests, one native Tk skip**. New numerical checks compare each random-route score with a direct dot product against the shared target sequence, verify endpoint fit and reject mismatched route lengths. Chromium passed typing a song title and choosing its matching ID in Spectrogram, Foundation and Handcrafted query views, waypoint multiselect and steering. The guided/random target-fit plot, inline previews, automatic crossfades, seeking, reverse steering and other retained Analysis views also pass with zero page errors.
