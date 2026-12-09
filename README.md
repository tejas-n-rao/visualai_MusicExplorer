# Music Genome

A shared music explorer comparing foundation-model embeddings, measured audio descriptors and spectrogram image descriptors. **8,000 FMA Small originals are retained; the common playable catalog contains 7,988 songs.** The other 12 remain in the inventory with explicit exclusion reasons.

## People and individual READMEs

| Person | Method and responsibility | Documentation |
| --- | --- | --- |
| **1 — Tejas Rao** | CLAP/MERT, common dataset/controller/grid/playback, shared Streamlit UI and representation Atlas | [Person 1 README](README_PERSON_1.md) |
| **2 — Aryan** | 115 interpretable audio descriptors, weighted group distances and attribute queries | [Person 2 README](README_PERSON_2.md) |
| **3 — Vedant** | STFT/Mel/CQT pictures, HOG/LBP spaces, spectrogram thumbnails, CSLS and analysis | [Person 3 branch guide](https://github.com/tejas-n-rao/visualai_MusicExplorer/blob/feature/person-3-spectrogram/docs/SPECTROGRAM.md) |

[CONTRIBUTIONS.md](CONTRIBUTIONS.md) maps files to contributors and identifies extensions to shared files. Person 3's implementation is maintained on `feature/person-3-spectrogram`; its local guide is `docs/SPECTROGRAM.md` when that branch is checked out.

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

## Build representations

```bash
# Person 1 — pinned foundation models
.venv/bin/python scripts/fma.py extract --model CLAP
.venv/bin/python scripts/fma.py extract --model MERT

# Person 2 — measured descriptors, full catalog by default
.venv/bin/python scripts/handcrafted.py extract --workers 4
.venv/bin/python scripts/handcrafted.py validate

# Shared representation maps
.venv/bin/python scripts/prepare_atlas.py --representations CLAP Handcrafted
```

The FMA runner expects downloaded model weights and loads offline. For first-time checkpoint acquisition, use `.venv/bin/python extract_features.py --model CLAP` and `--model MERT` with network access. Checkpoint revisions are pinned. Extraction resumes saved work; `--rebuild` explicitly recomputes it.

On Person 3's branch, prepare its six spaces with:

```bash
.venv/bin/python scripts/fma.py spectro-extract --workers 4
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
| Querying / Exploring → Spectrogram | Person 3's transform/descriptor queries and spectrogram thumbnails on its feature branch |
| Embedding Atlas | CLAP/Handcrafted selector, UMAP/t-SNE, automatic source-genre colours, clickable thumbnails and audio |
| Embedding EDA | Reserved integration point |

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
| Spectrograms | `music_genome/spectro/`, `ui/spectrogram.py`, `extract_spectrograms.py`, spectrogram apps/scripts/tests/docs | Person 3 on its feature branch |

Paths in this table are relative to `music_genome/` unless otherwise qualified. The [detailed contribution map](CONTRIBUTIONS.md) lists complete paths and shared-file changes.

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
