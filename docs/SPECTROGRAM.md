# Person 3: Spectrogram-based computer vision

Each track becomes three time-frequency pictures (STFT, log-Mel, CQT). HOG, LBP, pooled pixels and reference-fitted PCA now give twelve retrieval spaces. Every tile is the track's own spectrogram. See [the Person 3 README](../README_PERSON_3.md) for representation structure, measured PCA dimensions and file attribution.

Branch: `feature/person-3-spectrogram`.

## Run it

```bash
python scripts/fma.py spectro-extract --workers 4
python scripts/fma.py spectro-validate
python scripts/fma.py serve                    # Shared UI: Querying / Exploring -> Spectrogram
python scripts/fma.py spectro-gradio     # Gradio on http://127.0.0.1:7861
python scripts/fma.py spectro-native     # Tkinter desktop app
python -m pytest -q tests/test_spectrogram.py tests/test_spectrogram_interfaces.py
```

Extraction resumes from per-track checkpoints. Use `python extract_spectrograms.py --rebuild` to recompute everything. The apps only read caches; a missing or stale cache shows this rebuild command instead of results.

## Pipeline

| Stage | What happens | Module |
| --- | --- | --- |
| Audio | Shared `load_audio`: first 30 s, mono, resampled to 22,050 Hz, zero-padded to 30 s after recording the valid length; near-silent clips (RMS < 1e-4) are rejected | `spectro/transforms.py` |
| Transforms | STFT magnitude (Hann, n_fft 2048, hop 512); Mel power (128 bands, 0 to 11,025 Hz); CQT magnitude (C1, 84 bins, 12 per octave, hop 512) | `spectro/transforms.py` |
| dB mapping | Peak-relative dB per excerpt, clipped to [-80, 0], mapped to [0, 1]. Absolute loudness is discarded on purpose | `spectro/transforms.py` |
| Feature image | Resized to 128 x 256 (frequency x time) with anti-aliasing, then quantised to uint8. Row 0 is the lowest frequency; only display code flips it | `spectro/transforms.py` |
| HOG | 9 orientations, 16 x 16 cells, 2 x 2 blocks, L2-Hys: 3,780 dimensions | `spectro/descriptors.py` |
| LBP | Uniform, P=8, R=1, 10-bin histogram per tile over a 4 x 4 grid, L1 per tile then L2: 160 dimensions | `spectro/descriptors.py` |
| Direct pixels | Mean 4×4 pooling gives a 32×64 intensity array, flattened and L2-normalised: 2,048 dimensions | `spectro/descriptors.py` |
| PCA | Flatten all 128×256 numerical pixels, fit a corpus-only centred PCA basis to ≥95% variance, then L2-normalise the projected vector | `spectro/pca.py`, `spectro/store.py` |
| Cache | Per space: `features.npy`, `csls_offsets.npy`, `track_ids.json`, `spec.json` (settings including the hubness correction, manifest fingerprint, versions; schema 2). Per transform: `images.npy` for thumbnails | `spectro/store.py` |
| Retrieval | Shared exact cosine `rank`, ordered by CSLS (k=10): `2 * cos - r_x` demotes hub tracks while the reported score stays raw cosine; the query track is excluded; uploads go through `SpectrogramEncoder`, the identical pipeline | `explorer.py` |
| Display | Fixed magma colour map for tiles and enlarged plots with real axes. Descriptors never see these images | `spectro/display.py` |

Interpretation: HOG compares oriented edges. Vertical edges are onsets, horizontal edges are sustained harmonics, and diagonals are glides. LBP compares local texture in 16 regions. Both are position-dependent, so two songs with the same pattern at different times score lower. High raw HOG cosines (about 0.9) come from non-negative gradient histograms. Use the score baseline under "About these scores", and never read them as percentages.

## Interfaces

All three use the shared `Explorer`, ordering (`ordered_ids`), traversal (`scanning_cells`/`render_grid`), query preview and exports:

- **Streamlit** (`music_genome/ui/spectrogram.py`). State and widget keys are prefixed `sp_` and `spectro_view`. Features: transform and descriptor switches, library-song or upload query, the active query's always-visible spectrogram for both library songs and uploads, an enlarged plot of the selected track, an optional STFT/Mel/CQT side by side, scores beside the canvas, and CSV/PNG export.
- **Gradio** (`app_gradio_spectrogram.py`, port 7861). The same queries, plus a clickable canvas and an enlarged plot.
- **Native** (`app_native_spectrogram.py`). A Tkinter + Pillow window with one local audio player: winsound on Windows, afplay on macOS, paplay/aplay on Linux.

Changing transform or descriptor reruns the active query in the matching cache. Scores are never carried across spaces.

## Shared-core changes (for review)

- `grid.render_grid(..., card=None)`: an optional tile renderer. The default is still `metadata_card`.
- `Explorer.feature_store`, `Explorer.encoder` and `Explorer.card` route spectrogram IDs to `spectro.store`. CLAP and MERT behave as before.
- `Explorer.retrieve` ranks against the IDs a cache actually holds (`config["track_ids"]`). A spectrogram cache can exclude failed tracks without misaligning rows. It also passes `config["csls_offsets"]` to `rank` when a cache has them.
- `similarity.rank(..., offsets=None)` takes optional per-track CSLS offsets, and `similarity.csls_offsets` computes them. Without offsets (CLAP, MERT) ranking is unchanged.
- `runner.py`: new `spectro-extract`, `spectro-gradio` and `spectro-native` tasks.
- `tile_player.py` and `app_streamlit.py` now read assets and JSON as UTF-8. On Windows the query reference line showed `Â·` before this change.
- `tests/test_interfaces.py` now checks the implemented Spectrogram tab instead of the placeholder.
- `requirements.txt` adds `scikit-image` and `matplotlib`. `requirements-lock.txt` was refreshed during shared-UI integration on the local Mac environment.

## Measured on the 32-track FMA pilot

Windows 11, CPU only, Python 3.12, librosa 1.0.1, scikit-image 0.26.0.

| Measure | Result |
| --- | --- |
| Extraction, all three transforms | 0.28 s per track; 10.2 s total including descriptors; 0 failures |
| Descriptors, per space | 0.16 to 0.24 s for 32 tracks |
| Peak RSS during extraction | 187 MB |
| Cache size | 7.2 MB total (images 1.0 MB per transform; HOG 0.48 MB, LBP 0.02 MB per space; checkpoints 2.7 MB) |
| Library-song query, warm cache | under 0.3 ms per space |
| Uploaded-audio query (decode + transform + descriptor) | 0.10 to 0.33 s (1.07 s on the first, cold librosa call) |
| Re-encoding a corpus file | returns that track first at cosine 1.0 in all six spaces |

These timings are from the pilot only. Scaling linearly to 7,988 tracks suggests about 37 minutes of extraction and about 1.8 GB of cache including checkpoints. These are projections, not measurements. They check mechanics, not retrieval quality.

## Full corpus (FMA Small)

All 7,988 usable tracks were extracted on 2026-12-08 with `python scripts/fma.py spectro-extract --workers 10`. It took 12.8 minutes on 10 CPU workers. 7,987 tracks succeeded and 1 was rejected as near-silent (`fma_072059`, logged in `failures.jsonl`). Peak RSS was 884 MB and the cache is 1.8 GB. Results of the meta-analysis are in [SPECTROGRAM_ANALYSIS.md](SPECTROGRAM_ANALYSIS.md).

## Not done yet

- Optional visual patch retrieval (spec 5.5) and an optional pretrained CNN space.
- A listening test. Nothing here measures perceived similarity.

## Local STFT integration and full extraction

The Person 3 branch retains the tab shell, ordering/traversal, query-reference preview and tile player from `main`. **STFT + HOG** is now the Spectrogram subtab's default; Mel, CQT and LBP remain selectable. Explanations stay in tooltips or collapsed score details, and the sidebar/grid use the shared UI styling. Upload replacements keep the previous valid reference until the new one succeeds; reset stops playback.

The full local extraction attempted all **7,988 catalog tracks** using four CPU workers. **7,987 succeeded in each of STFT, Mel and CQT**, producing all six HOG/LBP stores. `fma_072059` was rejected by the existing near-silence threshold and is recorded in `failures.jsonl`; its original audio remains untouched. Existing CLAP, MERT and handcrafted caches were retained.

Measured on this Mac: **291.82 s** elapsed; generated spectrogram files including checkpoints total **1.702 GiB**. The benchmark's parent-process RSS sample during image collection was **1,260.61 MiB**; this excludes worker memory and may miss later/transient peaks. These are implementation measurements, not a retrieval-quality evaluation.

`cache/fma_small/spectrogram/validation.json` verifies image/ID coverage, shapes, normalisation, finite vectors, CSLS offsets and re-encoding checks at the first/middle/last reference IDs of every feature space. All 18 checked source/query cosines exceeded 0.9999.

Reproduce the validation and live UI check:

```bash
.venv/bin/python scripts/fma.py spectro-validate
.venv/bin/python scripts/fma.py serve
# In another terminal, with Playwright Chromium installed:
.venv/bin/python scripts/fma.py spectro-browser
```

The browser check compares the displayed thumbnail pixels with each selected transform's cached picture, exercises library/upload queries and the shared player, and checks query retention, upload replacement, export and reset. Local evidence is written under `cache/fma_small/spectrogram/`; `docs/images/stft_explorer.png` captures the main UI with STFT tiles.

## Direct pixels, PCA and visible query images

The Streamlit default is now **STFT + PCA (95% variance)**. The Descriptor dropdown also offers **Spectrogram pixels**, HOG and LBP for each transform. The active query image is shown beside its reference controls and remains separate from the selected result. Display uses lossless PNG; descriptors use the numerical image without colours or axes.

PCA fits the full 32,768-value canonical image, not the pooled 2,048-value direct-pixel vector. Retaining ≥95% of reference variance gives **743 STFT**, **1,882 Mel** and **1,803 CQT** components on the 7,987-song reference set. Queries use the saved corpus mean and basis; there is no query fitting and this PCA is not an Atlas plotting projection. Variance retention is measured before final L2 normalisation.

To add the new caches without decoding audio or rewriting existing HOG/LBP/image arrays:

```bash
.venv/bin/python scripts/fma.py spectro-extract --features-only --descriptors pixels pca
.venv/bin/python scripts/fma.py spectro-validate
```

The current numerical checks cover all twelve spaces, including 36 re-encoding checks and model/variance provenance for PCA. New pixel/PCA spaces retain the shared CSLS ranking policy; coarse or reduced vectors can coincide, so identity cosine and ranking correctness are tested separately. The earlier research figures describe the original six HOG/LBP spaces and have not been regenerated as a PCA/pixel study.
