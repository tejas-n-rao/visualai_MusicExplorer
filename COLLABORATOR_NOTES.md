# Collaboration contract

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
