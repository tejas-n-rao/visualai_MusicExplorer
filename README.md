# Music Genome

A shared music explorer comparing foundation-model embeddings, measured audio descriptors and spectrogram image descriptors. **8,000 FMA Small originals are retained; the common playable catalog contains 7,988 songs.** The other 12 remain in the inventory with explicit exclusion reasons.

## People and individual READMEs

| Person | Method and responsibility | Documentation |
| --- | --- | --- |
| **1 — Tejas Rao** | CLAP/MERT, common dataset/controller/grid/playback, shared Streamlit UI and representation Atlas | [Person 1 README](README_PERSON_1.md) |
| **2 — Aryan** | 115 interpretable audio descriptors, weighted group distances and attribute queries | [Person 2 README](README_PERSON_2.md) |
| **3 — Vedant** | STFT/Mel/CQT pictures, HOG/LBP, pixel/PCA descriptors, spectrogram thumbnails and analysis | [Person 3 README](README_PERSON_3.md) |

[CONTRIBUTIONS.md](CONTRIBUTIONS.md) maps files to contributors and identifies extensions to shared files. Person 3's implementation is maintained on `feature/person-3-spectrogram`; its guide and file attribution are in [README_PERSON_3.md](README_PERSON_3.md).

## Setup

Use Python 3.12 and run from this repository:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_fma.py
python prepare_fma.py
```

Already downloaded audio is reused. Do not delete `data/` or `cache/` when changing Git branches; both are ignored. All collaborators should use the same official release and stable `fma_` IDs. Read [download checksums, storage and exclusions](docs/FMA_DOWNLOAD.md). For the tested package snapshot use `requirements-lock.txt`.

## Use representations without audio

Download the shared **1.87 GB `music_genome.sqlite`**, then run:

```bash
.venv/bin/python scripts/representations.py serve --database /path/to/music_genome.sqlite
```

This opens the same Streamlit UI with all 15 spaces, library/saved-description queries, thumbnails, vector labs, Atlas and analysis. Recordings and model weights are unnecessary; playback, crossfades and uploads are disabled. First launch restores about 2.15 GB of caches in a separate ignored folder. See [contents, sharing commands and ID alignment](docs/REPRESENTATION_BUNDLE.md). A **31.6 MB collaborator ZIP** supplies the exact CLAP cache and complete handcrafted folder separately.

## Build representations

```bash
# Person 1 — pinned foundation models
.venv/bin/python scripts/fma.py extract --model CLAP
.venv/bin/python scripts/fma.py extract --model MERT

# Person 2 — measured descriptors, full catalog by default
.venv/bin/python scripts/handcrafted.py extract --workers 4
.venv/bin/python scripts/handcrafted.py validate

# Maps for the representations built above
.venv/bin/python scripts/prepare_atlas.py --representations CLAP MERT Handcrafted
```

The FMA runner expects downloaded model weights and loads offline. For first-time checkpoint acquisition, use `.venv/bin/python extract_features.py --model CLAP` and `--model MERT` with network access. Checkpoint revisions are pinned. Extraction resumes saved work; `--rebuild` explicitly recomputes it.

On Person 3's branch, prepare its twelve transform/descriptor spaces with:

```bash
.venv/bin/python scripts/fma.py spectro-extract --workers 4
.venv/bin/python scripts/fma.py spectro-validate
# Existing image caches can add just the new options:
.venv/bin/python scripts/fma.py spectro-extract --features-only --descriptors pixels pca
# Prepare all fifteen representations after their feature caches exist.
.venv/bin/python scripts/prepare_atlas.py
```

Generated features, model weights and audio stay local. Fetching a collaborator's code does not fetch their feature caches. The shared 32-track pilot remains available through `scripts/fma_pilot.py`; handcrafted preparation selects it with `--dataset fma_pilot`.

## Run the UI

```bash
.venv/bin/python scripts/fma.py serve
```

Open **http://127.0.0.1:8502**.

| View | What it provides |
| --- | --- |
| Querying / Exploring → Foundation models | CLAP descriptions, library/upload audio queries, tile playback and side-panel cosine scores |
| Querying / Exploring → Handcrafted | Weighted descriptor queries, attribute ranges and separate query/result fingerprints |
| Querying / Exploring → Spectrogram | STFT/PCA by default; HOG/LBP and direct pixels selectable, with visible query spectrograms and tile playback |
| Embedding Atlas | CLAP/MERT/Handcrafted and all spectrogram spaces, UMAP/t-SNE, genre colours, thumbnails and audio |
| Analysis | Foundation models → CLAP/MERT artist-disjoint probes and listening labs; CLAP language contrasts/steering; handcrafted ablation; representation comparison last |

Spectrogram is the first querying subtab. All three explorers use the same full-width workspace with independent Collection, Grid layout and Layout experiments panels. Search inputs and query representations can collapse without resetting the query. Spectrogram tiles contain only the picture; song names and playback appear on hover or keyboard focus, and remain available on touch screens.

Inactive views skip expensive work. Query-reference controls stay beside inputs, and tiles provide their own playback controls. The shared grid offers original/random/similarity order and raster/Hilbert/zigzag/spiral traversal. Collection filters, comparison, pagination and CSV/PNG exports remain available. Explanations live in tooltips or collapsed help.

The assignment requires native Python, Gradio and Streamlit deliverables. Foundation versions are available through `scripts/fma.py native` and `gradio`; Person 3 adds `spectro-native` and `spectro-gradio`. Person 2's native/Gradio view remains pending. Atlas is Streamlit-only in this phase.

## Stop a server

Press **Ctrl+C** in its terminal. Closing a browser tab does not stop the app. To stop all local Streamlit servers:

```bash
.venv/bin/python scripts/stop_streamlit.py
```

To stop only port 8502 on macOS, find its PID and send SIGTERM:

```bash
lsof -nP -iTCP:8502 -sTCP:LISTEN
kill -TERM <PID>
```

## Common modules and file ownership

| Area | Main files | Contribution |
| --- | --- | --- |
| Data | `prepare_fma*.py`, `music_genome/{dataset,audio,downloads,fma,remote_zip}.py` | Person 1, shared by all |
| Foundation models | `encoders.py`, `features.py`, `ui/foundation.py`, `extract_features.py` | Person 1 |
| Query, grids, playback | `explorer.py`, `similarity.py`, `grid.py`, `exports.py`, `playback.py`, `tile_player.py`, `tile_player_assets/` | Person 1 base; Person 3 extends shared adapters for its spaces |
| Handcrafted | `handcrafted.py`, `ui/handcrafted.py`, `scripts/handcrafted.py`, `tests/test_handcrafted.py` | Person 2 base; Person 1 adds full-catalog/UI integration and query fingerprints |
| Atlas | `atlas_sources.py`, `projections.py`, `atlas_media.py`, `ui/atlas.py`, Atlas scripts/tests | Person 1 shared integration |
| Panel workspace | `ui/workspace.py`, `scripts/check_workspace.py` | Person 1 shared UI integration for all three prongs |
| Spectrograms | `music_genome/spectro/`, `ui/spectrogram.py`, `extract_spectrograms.py`, spectrogram apps/scripts/tests/docs | Person 3 on its feature branch |

Paths in this table are relative to `music_genome/` unless otherwise qualified. The [detailed contribution map](CONTRIBUTIONS.md) lists complete paths and shared-file changes.

## Person 3 contribution files

| Files | Contribution |
| --- | --- |
| `music_genome/spectro/transforms.py` | Person 3: STFT/Mel/CQT numerical tensors and frozen audio preparation |
| `music_genome/spectro/descriptors.py` | Person 3: HOG/LBP; later shared integration: direct-pixel/PCA descriptors |
| `music_genome/spectro/pca.py` | Shared integration: corpus-fitted PCA descriptor, preserving ≥95% variance of the full canonical tensor |
| `music_genome/spectro/store.py` | Person 3 cache/query adapters, extended with fitted PCA model persistence |
| `music_genome/spectro/display.py`, `music_genome/spectro/native_audio.py` | Person 3: spectrogram thumbnails/plots and native playback |
| `music_genome/ui/spectrogram.py` | Person 3 view, extended with main styling and separate visible query pictures |
| `extract_spectrograms.py` | Person 3 extraction; extended with feature-only reuse and descriptor selection |
| `app_gradio_spectrogram.py`, `app_native_spectrogram.py` | Person 3's additional UI adapters |
| `music_genome/spectro/analysis.py`, `scripts/spectro_analysis.py` | Person 3 analysis tooling; PCA perturbations reuse the reference model |
| `scripts/validate_spectrograms.py`, `scripts/check_spectrogram_ui.py` | Shared integration: complete-cache and live-browser checks |
| `tests/test_spectrogram.py`, `tests/test_spectrogram_interfaces.py`, `tests/test_spectro_analysis.py` | Person 3 tests plus later integration/PCA/query-picture checks |
| `README_PERSON_3.md`, `docs/SPECTROGRAM*.md`, `docs/images/spectro_analysis_*.png` | Individual guide and original study/figures; the original six-space study predates PCA/pixels |

Full attribution, including Person 3's extensions to the common controller/grid/ranking modules, is in [Person 3's README](README_PERSON_3.md) and [CONTRIBUTIONS.md](CONTRIBUTIONS.md). PCA is used as a retrieval vector; the Atlas plotting layouts are separate. All new descriptors are built for the same 7,987 valid spectrogram songs.

The [250-song stability study](docs/STABILITY.md) compares gain, pitch, tempo, noise and filtering across all 15 spaces. Open **Analysis → Stability** for the measured results, including in the audio-free setup.

## Validation and interpretation

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m pip check
.venv/bin/python scripts/fma.py validate --models CLAP MERT
.venv/bin/python scripts/handcrafted.py validate
# With the local UI running and Playwright Chromium installed:
.venv/bin/python scripts/fma.py browser --queries
.venv/bin/python scripts/check_handcrafted.py
.venv/bin/python scripts/check_atlas.py
```

Scores have representation-specific meanings: foundation models use cosine; handcrafted querying uses weighted calibrated group distance; Person 3 uses its declared spectrogram ranking policy. Numeric scales are not confidence percentages and should not be compared across prongs. Atlas distances are 2D approximations and do not replace query metrics. See [validation scope](docs/VALIDATION.md) and [MERT score diagnostics](docs/SIMILARITY_DIAGNOSTIC.md).

## Collaboration and licensing

Work on individual feature branches and review shared-core changes before integration. Reuse the common ID, filtering, ordering, traversal, hit mapping and playback functions. Each student owns their method and individual report; shared infrastructure is not an independent contribution by all three. Follow [COLLABORATOR_NOTES.md](COLLABORATOR_NOTES.md) and the [project brief](Music_Genome_Project_Brief.md).

FMA metadata is CC BY 4.0; audio has track-specific licences preserved in the manifest. [Official FMA source](https://github.com/mdeff/fma). Keep local audio/model caches out of Git and preserve attribution. Individual perceptual evaluations, reports and showcase submissions remain the collaborators' responsibility.

On the local Person 3 branch, the full spectrogram extraction is complete: 7,987 valid songs per transform, with one near-silent catalog clip recorded as unavailable. STFT + PCA (95% variance) is the default in **Querying / Exploring → Spectrogram**. The original audio and the other representation caches remain intact. See [the spectrogram guide](docs/SPECTROGRAM.md).

Foundation analysis: run `.venv/bin/python scripts/analyse_foundation.py` once with the downloaded pinned CLAP checkpoint. Results are cached under `cache/fma_small/analysis/`; the Analysis UI never loads model weights on a rerun. See [measured findings and evaluation limits](docs/FOUNDATION_ANALYSIS.md). Analysis modules live under `music_genome/analysis/{foundation,comparison,handcrafted}/`; earlier handcrafted imports remain compatibility adapters.

Extend foundation experiments with `.venv/bin/python scripts/analyse_experiments.py`. The listening lab retrieves real recordings along interpolated vectors and can crossfade them; it does not decode embeddings into generated music.

Steering now offers 16 contrasts in both directions (32 orientations). Forward/Reverse swaps the exact same prompt vectors, and the source/target descriptions are displayed explicitly. Geometry, neighbourhood/hubness and centering sections have been removed from the foundation UI and preparation workflow.
