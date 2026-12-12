# Collaboration contract

The shared [SQLite bundle](docs/REPRESENTATION_BUNDLE.md) supports exploration, library/saved-prompt queries, vector labs, Atlas and analysis without audio. Every prong must retain this through the common loaders and UI adapters. Keep extraction, storage, retrieval and rendering modular. Add stable row IDs, settings and frozen preprocessing/models for new spaces to the existing bundle workflow. Never require recordings merely to display cached fingerprints/spectrograms or run library queries/vector analysis. Audio preview is optional in this mode.

CLAP/MERT/handcrafted cover 7,988 project-filtered IDs; spectrograms cover 7,987, excluding `fma_072059`. Explicitly align their common IDs for agreement/fusion. The official Small subset has 8,000 tracks. The database preserves the exact requested CLAP NPZ, complete handcrafted folder, metadata, inventory and coverage report. Keep using feature branches and preserve downloaded data/cache files.

Every collaborator must keep feature extraction, preprocessing, similarity, ordering, grid rendering and UI code modular. Use small functions, simple code, and brief comments that explain each block.

All ordering methods must use the same cohesive pipeline: manifest → stable track IDs → filtering/query ranking → ordering → grid placement → rendering → selection/details/playback. Original, random and similarity ordering must call `ordered_ids`; raster and Hilbert must call `scanning_cells` and `render_grid`. Do not build separate renderers, click maps, filters or playback implementations for each ordering.

This also applies to Zigzag and both spirals. Comparison grids must use `Explorer.comparison` with the same collection and page. Tag browsing, navigation and exports must use `Explorer.collection` and the shared export functions. Never re-rank tracks just to change a layout or draw its path. CSV scores must come from actual retrieval; leave them empty without an active query.

Native Python, Gradio and Streamlit must use the same `Explorer`, feature caches and model adapters. Keep interface files as thin event handlers. Corpus and uploaded audio must use the same preprocessing and encoder functions. Keep MERT and CLAP caches separate; never compare vectors from different model spaces.

Streamlit is the main UI; retain the other execution formats because the assignment requires all three. Its single canvas uses `GridPage.cells` for tile boundaries. Keep playback in `tile_player.py` and `tile_player_assets/`, with one shared browser audio element across layouts. Do not create separate audio engines per ordering, mutate Streamlit's parent DOM, or put a second player below the grid. Streamlit scores belong in the side panel and its query inputs above the canvas.

**Every collaborator's prong must support query-reference preview**, for both library-song and uploaded-audio queries. Put Play/Pause/Stop near the query inputs. The active query reference must remain available when excluded from its nearest-neighbour results, when inspecting another result, and when changing filters, pages or traversals. Text-only queries have no reference recording.

Reuse `music_genome.playback.query_preview(query, lookup)` and `preview_wav(preview)` through the controller's `query_preview` method. These functions resolve stable IDs and the same bounded mono excerpt used for query analysis, independently of the embedding model. Streamlit must use `render_query_preview` and the shared `tile_player_assets/playback.js` controller. Its `query` and `collection` contexts share one audio element: playing either replaces the other; a grid rerender cannot discard the query reference. Native and Gradio adapt the same resolved preview to their existing playback control. Keep query identity separate from `selected_id`; selecting a result must not replace the query. Do not implement separate preview logic for MERT, CLAP, CNN features, raster, Hilbert or other orderings.

Show raw similarity scores with the metric and feature-space name. Use the shared `score_baseline` function for model-specific context where cosine is used. MERT's current raw cosine baseline is high; do not present these values as confidence percentages, hardcode corrections or compare numeric scales across prongs. Any change to centering, layer choice or pooling needs a declared representation configuration and the same transform for reference and query vectors. See [the measured score diagnostic](docs/SIMILARITY_DIAGNOSTIC.md).

The file-or-library query controls must use `Explorer.song_choices` and `Explorer.audio_query`. Library selections pass stable track IDs to example retrieval; uploads pass files to the same model adapter. Do not create a separate retrieval engine for dropdown selections. After moving to a new corpus, regenerate both caches and restart running interfaces.

Use the shared CSV manifest contract. Tags are JSON lists, IDs are stable, paths are relative to the manifest folder, and absent metadata stays empty. Record excerpt boundaries, source IDs, licences and hashes. Cache rows must carry track IDs and extractor settings. Never silently omit failed tracks.

The full FMA Small download has been approved. Collaborators should run `python3 scripts/download_fma.py`, then prepare the shared catalog using `prepare_fma.py`. Read [the download instructions](docs/FMA_DOWNLOAD.md) for resumable downloads, checksums, data-only dependencies and exact commands. Keep all 8,000 originals and the complete inventory; record missing licences and broken audio explicitly and use the same valid-ID intersection for later comparisons.

The full FMA corpus uses `data/fma_small` and `cache/fma_small`; run it through `scripts/fma.py`. The earlier pilot uses `data/fma_pilot` and `cache/fma_pilot` through `scripts/fma_pilot.py`. Both launchers call the same shared runner and core pipeline. `MUSIC_GENOME_DATA` and `MUSIC_GENOME_CACHE` configure the shared pipeline; model weights remain shared. FMA IDs use the stable `fma_` namespace. Preserve unknown instrument/mood labels as JSON `null`, show them as unavailable, and offer only supported tag groups. Play the supplied MP3 clips directly with the correct MIME type. Do not add duplicate WAV files or dataset-specific retrieval/layout functions.

Person 1 uses square metadata cards, with selection, ranked similarity and excerpt playback. Person 2 should implement its own interpretable feature fingerprint. **Person 3 must use the spectrogram itself as the thumbnail**, consistently switching the thumbnail and matching feature representation together. Keep numeric spectrograms separate from decorated display images.

The common data contract and architecture can guide collaboration. Each student must still implement, explore, report and disclose their individual contribution. Do not submit copies of this Person 1 app as the other two prongs. Record collaborator names, disciplines and contributions before submission.


## Feature branches and subtab ownership

Every collaborator must work on a Git feature branch. Do not work directly on `main` or overwrite another person's view. From the latest agreed base, create the branch for your prong:

```bash
git switch main
git pull --ff-only
git switch -c feature/person-2-handcrafted
# Person 3 uses feature/person-3-spectrogram.
# Person 1 uses feature/person-1-foundation.
```

Commit your code/tests/documentation, push your feature branch and open a pull request for review. Coordinate shared-core changes in the PR rather than implementing alternate ordering or playback engines. Never commit data, model weights, generated feature/projection caches or virtual environments. Preserve each person's contribution history and individual assignment deliverables.

The Streamlit shell is `app_streamlit.py`. Existing CLAP/MERT exploration is in `music_genome/ui/foundation.py`. Person 2 owns `music_genome/ui/handcrafted.py`; Person 3 must replace `music_genome/ui/spectrogram.py`. Both modules expose `render(explorer, dataset_status)` and appear under **Querying / Exploring**. Use separate widget/state prefixes for your prong and reuse the common IDs, filtering, ordering/placement and query-preview helpers. Person 3's thumbnail must remain the spectrogram itself.

The **Embedding Atlas** tab is separate and offers CLAP and Handcrafted reference features through Apple's Streamlit component. Projection code, lazy media endpoints and the UI live in `projections.py`, `atlas_media.py` and `ui/atlas.py`. Atlas uses its native image/audio detail renderers; the query/grid views keep the shared playback controller. Tab changes stop hidden playback. Do not duplicate Atlas in Gradio/native in this phase. **Embedding EDA** remains a placeholder in `ui/eda.py`.

## Full-catalog fingerprints and representation explorer

Keep the query fingerprint distinct from the selected result. Use `HandcraftedStore.query_fingerprint` and the same renderer/scale as result fingerprints. Library and uploaded queries use the frozen reference preprocessing; upload measurements are cached by content and reused when weights change. Preserve query-reference playback near its fingerprint.

`scripts/handcrafted.py extract --workers 4` now defaults to the full FMA catalog; use `validate` to check coverage, preprocessing and query fingerprints. Pass `--dataset fma_pilot` explicitly for the small pilot. Original audio and other representation caches must remain intact.

Atlas offers CLAP and Handcrafted through `atlas_sources.load_representation`, the common projection/cache functions and the existing lazy point-media server. Handcrafted maps use the frozen standardised descriptors with Euclidean distance; the separate query view retains its weighted group distance. New representations must preserve source IDs, preprocessing provenance and separate cache identity. Use `scripts/prepare_atlas.py --representations CLAP Handcrafted` to prepare both, and keep extra explanations in tooltips or collapsed help.

## Spectrogram UI and extraction

Use the common Streamlit shell and shared grid/playback helpers for the Spectrogram subtab, starting with STFT + HOG. Do not introduce a separate Streamlit application or change the feature extractor when restyling controls. Full preparation uses `scripts/fma.py spectro-extract --workers 4`; validate with `spectro-validate`, then run `spectro-browser` against the live shared app. Preserve original audio and explicitly retain the near-silence exclusion in the extraction report. Query uploads must use distinct temporary paths so plot caches cannot show an older recording; replace an active query only after validation succeeds.

## Query spectrograms and frozen PCA descriptors

Keep the active query's spectrogram visible for both library and upload input, independently of the selected-result plot. Use the cached numerical image or the shared transform functions and preserve the existing query-reference player.

The Descriptor dropdown includes direct 4×4-pooled pixels and PCA of the complete 128×256 tensor. PCA is fitted only on reference songs, with a separate saved mean/basis per transform and ≥95% explained variance before final L2 normalisation. Queries and perturbations reuse that model; never fit PCA on an upload or use the Atlas 2D projection as a retrieval descriptor. Use `--features-only --descriptors pixels pca` to extend existing images without touching audio or legacy descriptor arrays.

Person 3's individual guide and file contribution table live in `README_PERSON_3.md` and are linked from the project README. Preserve the distinction between the original Person 3 implementation and later shared integration additions.

## Shared panel workspace and extended Atlas

Spectrogram is the first querying subtab. All three views must call `ui.workspace.query_panel` and `collection_controls`, rather than adding slide-out sidebars or separate ordering controls. Keep Collection, Grid layout and Layout experiments independently collapsible. Query pictures/fingerprints must also collapse without clearing query state or its reference player. Fullscreen uses the browser API on the document so Streamlit's portal menus remain usable; do not reparent Streamlit elements or implement a separate fullscreen app.

Spectrogram cards now contain only their numerical image rendered for display. The shared tile component adds the song/artist and playback overlay on hover or keyboard focus, with visible controls on touch screens. Keep keyboard access and the one-player contract. Hover presentation must never change descriptor tensors, ranking or the shared hit map.

Atlas offers CLAP, MERT, Handcrafted and all twelve spectrogram spaces through `atlas_sources.load_representation`. Extend this registry and the shared projection/media functions for future sources. Preserve subset IDs and fitted PCA identity. Spectrogram maps reuse the same transform's image-only thumbnail through a media callback; other spaces use metadata cards. `scripts/prepare_atlas.py` prepares all registered UMAP/t-SNE maps by default; set the FMA data/cache environment as in `docs/EMBEDDING_ATLAS.md`. `scripts/check_workspace.py` checks panels/fullscreen/collapse and `scripts/check_atlas.py --representations MERT stft_pca mel_pca cqt_pca` checks the new map/media paths.

## Analysis organisation

The top-level Analysis tab has lazy CLAP, MERT, Representation comparison and Handcrafted ablation subtabs. Keep each study under `music_genome/analysis/<study>/`, with pure metrics separate from UI. Existing spectrogram analysis was already modular and remains in place. Old handcrafted imports remain compatibility adapters; preserve Person 2’s authorship. Every analysis heading must provide a short `help` tooltip stating its question, metric, sample/split and limitations. The fullscreen button has been removed.

Prepare foundation studies with `scripts/analyse_foundation.py`; UI reruns read a provenance-checked report without loading weights. CLAP text must use the same pinned checkpoint as reference audio. MERT has no aligned text encoder. Separate in-corpus genre diagnostics from artist-disjoint predictive evaluation. English descriptive prompts without independent instrument/mood labels are qualitative examples. Do not alter query vectors when diagnosing geometry.

## Foundation experiments follow-up

Analysis → Foundation models contains CLAP and MERT; language experiments are CLAP-only. Representation comparison is last. Use labelled charts from `analysis/foundation/charts.py` and describe the question, computation and interpretation in each help tooltip. Distinct-track pair cosines must not be called unrelated-song ground truth. Preserve descriptive versus held-out evaluation scope. Listening bridges and CLAP steering use the existing reference vectors and shared pure experiment functions; crossfaded source excerpts must never be labelled decoded/generated embeddings. A generative backend would require a matching encoder, trained conditioning model and explicit new provenance.

For listening comparisons, reuse `montage_with_timeline` for both audio and interval metadata. Preserve the same endpoints, playlist length and fade settings in seeded random controls. The timeline must follow actual currentTime and display both songs during overlap; do not animate a separate timer or label amplitude gain as perceived loudness. Waypoint and steering source/destination previews must remain available in their separate tabs.

Current foundation analysis omits geometry, neighbourhood/hubness and centering. Retain historical findings as documentation, not active panels or repeated preparation work. All steering pairs must support exact reversal by swapping the same cached text vectors; include orientation in result-cache identity and clear stale visible results on changes. The new contrast bank remains pinned to the reference CLAP model.
