# Person 1 — Foundation models and shared explorer

Person 1's shared portable integration lives in `music_genome/portable/{database,bundle,prompts}.py`, `scripts/representations.py`, `scripts/check_portable.py` and `tests/test_portable.py`. The SQLite bundle provides all representations, original collaborator caches, metadata, maps and analysis without recordings/model weights. Existing UI/playback adapters support this mode; see [usage and storage structure](docs/REPRESENTATION_BUNDLE.md).

**Tejas Rao** · working branch `feature/person-1-foundation` · [project setup](README.md) · [contribution map](CONTRIBUTIONS.md).

Person 1 implements CLAP/MERT retrieval and the common data, grid, playback and Streamlit infrastructure reused by all three prongs. Person 2's descriptors and Person 3's image descriptors remain distinct implementations.

## Representation structure

| Space | Checkpoint | Input | Representation | Similarity |
| --- | --- | --- | --- | --- |
| CLAP | `laion/larger_clap_general` | Audio at 48 kHz; text through the aligned text encoder | 512-dimensional pooled, L2-normalised vector | Exact cosine, descending |
| MERT | `m-a-p/MERT-v1-95M` | Audio at 24 kHz | 768-dimensional mean-pooled last-layer vector, L2-normalised | Exact cosine, descending |

For audio, deterministic windows cover the bounded excerpt. Window embeddings are pooled using valid duration and the final vector is normalised. Corpus tracks and uploaded queries call the same adapter. CLAP descriptions use its aligned text branch; MERT does not support text search. Checkpoint revisions and preprocessing are pinned in `music_genome/settings.py` and recorded in the cache.

Caches are separate `clap_embeddings.npz` and `mert_embeddings.npz` files under `cache/fma_small`. Each carries aligned stable IDs, vectors, model/preprocessing configuration and a manifest fingerprint. Library queries reuse the cached row and exclude that song from results. Uploaded queries do not enter the reference corpus.

## Files contributed by Person 1

| Files | Contribution |
| --- | --- |
| `scripts/download_fma.py`, `prepare_fma.py`, `prepare_fma_pilot.py` | Verified full/pilot preparation and explicit exclusion inventory |
| `music_genome/downloads.py`, `remote_zip.py`, `fma.py`, `dataset.py`, `audio.py` | Resumable download, source adaptation, stable IDs and bounded audio decoding |
| `extract_features.py`, `validate_local.py`, `music_genome/encoders.py`, `features.py`, `settings.py` | Pinned CLAP/MERT adapters, resumable feature stores and validation |
| `music_genome/explorer.py`, `similarity.py`, `grid.py`, `exports.py` | Shared query state, ranking, cohesive ordering/traversal, hit mapping and exports; Person 3 later extends these for spectrograms/CSLS |
| `music_genome/playback.py`, `tile_player.py`, `tile_player_assets/` | Model-independent query previews and the shared browser audio controller; Person 3 adds UTF-8 reads to `tile_player.py` |
| `app_streamlit.py`, `music_genome/ui/foundation.py`, `ui/eda.py` | Tab shell, foundation UI and EDA integration point; Person 3 adds an encoding fix to the shell |
| `app_native.py`, `native_ui.html`, `app_gradio.py` | Foundation interfaces using the common controller |
| `music_genome/atlas_sources.py`, `projections.py`, `atlas_media.py`, `ui/atlas.py` | Representation selector, shared UMAP/t-SNE caches, genre colours, lazy thumbnails and point playback |
| `music_genome/runner.py`, `scripts/fma.py`, `fma_pilot.py`, `prepare_atlas.py`, `stop_streamlit.py` | Shared launch/preparation/server commands; Person 3 extends the runner with spectrogram tasks |
| `scripts/check_compute.py`, `check_interfaces.py`, `check_tile_playback.py`, `check_atlas.py`, `diagnose_similarity.py`, `render_layout_preview.py` | Compute, retrieval, playback, Atlas and score diagnostics |
| Baseline `tests/`, `.streamlit/config.toml`, `.gitignore`, dependency files | Shared mechanics, UI tests, styling and reproducible environment; see the contribution map for later additions |
| `README_PERSON_1.md`, shared README/brief/collaborator notes, `docs/` foundation guides | Setup, provenance, collaboration, implementation evidence and limitations |

Person 1's later integration work also extends Person 2's files with query fingerprints, content-cached upload measurements, parallel full-corpus extraction, validation, reset handling and their tests, plus `scripts/check_handcrafted.py`. This does not transfer authorship of the original handcrafted representation from Aryan.

## Run and validate

Use the environment and dataset commands in [the main README](README.md), then:

```bash
.venv/bin/python scripts/fma.py extract --model CLAP
.venv/bin/python scripts/fma.py extract --model MERT
.venv/bin/python scripts/fma.py validate --models CLAP MERT
.venv/bin/python scripts/fma.py serve
# With the local server running:
.venv/bin/python scripts/fma.py browser --queries
.venv/bin/python scripts/check_atlas.py
```

The FMA runner loads model weights offline from the shared local Hugging Face cache. For first-time model acquisition, run `extract_features.py --model CLAP` or `--model MERT` with network access. Use **Querying / Exploring → Foundation models** in Streamlit.

## Shared UI and score interpretation

The grid uses one shared ordering/placement pipeline for original, random and similarity order, with raster, Hilbert, zigzag and spirals. Changing traversal does not change retrieval. Query and tile playback share one audio controller, and the query reference remains available while inspecting another result.

Atlas uses CLAP/MERT and spectrogram cosine projections, and Handcrafted Euclidean projections of their reference features. Source top-level genre controls point colour automatically; metadata does not create the representation. Clicking a point shows its matching thumbnail and playback; spectrogram spaces show the selected transform’s image. The shared panel workspace is in `ui/workspace.py`.

Raw cosine values are not confidence percentages. MERT has a high different-song baseline on this corpus (sampled median about 0.816). [Measured diagnostic](docs/SIMILARITY_DIAGNOSTIC.md). Implementation tests and excerpt self-retrieval do not establish perceptual retrieval quality.

## Documentation and individual work

See [data and full download evidence](docs/FMA_DOWNLOAD.md), [feature details](docs/FEATURES.md), [interface contract](docs/INTERFACES.md), [Atlas](docs/EMBEDDING_ATLAS.md), and [validation scope](docs/VALIDATION.md). Reports and research findings must identify individual contributions. Coding and documentation were developed with AI assistance; recorded checks describe implementation mechanics, not a listening study.
