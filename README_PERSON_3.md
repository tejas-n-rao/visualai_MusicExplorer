# Music Genome — Person 3: Spectrogram representations

The [shared SQLite bundle](docs/REPRESENTATION_BUNDLE.md) includes all twelve descriptor spaces, canonical STFT/Mel/CQT tensors, CSLS offsets, frozen PCA models/settings, maps and coverage. Query/result thumbnails use cached tensors when recordings are absent. Each space has 7,987 rows; `fma_072059` is excluded. Align stable common IDs with the 7,988-row CLAP/handcrafted caches for agreement/fusion. Retain the shared modular loaders/UI in both modes; storage/export and optional-audio integration are shared Person 1 work.

**Vedant** · branch `feature/person-3-spectrogram` · [shared project setup](README.md) · [file contribution map](CONTRIBUTIONS.md).

This prong describes a song through its time-frequency image. The current branch offers **STFT, Mel and CQT**, each with **HOG, LBP, direct pixels or PCA**: twelve separate retrieval spaces. The Streamlit default is **STFT + PCA (95% variance)**. The original HOG/LBP method and analysis are Vedant's; the later pixel/PCA and shared-UI integration is identified below.

## Run

Use the common environment and downloaded data from the [project README](README.md).

```bash
# Fresh preparation: all transforms and all four descriptor types.
.venv/bin/python scripts/fma.py spectro-extract --workers 4

# Add only the new representations to an existing spectrogram cache.
.venv/bin/python scripts/fma.py spectro-extract --features-only --descriptors pixels pca

.venv/bin/python scripts/fma.py spectro-validate
.venv/bin/python scripts/fma.py serve
```

Open http://127.0.0.1:8502 → **Querying / Exploring → Spectrogram**. Select the transform and descriptor above the query input. Audio can come from the library list or an uploaded clip. The query spectrogram and its playback control remain visible when another result is selected. Both query types use the same image preparation and reference-fitted model.

The feature-only command reads existing numerical images and leaves the audio, image arrays and HOG/LBP feature arrays intact. The complete extraction command resumes per-track image checkpoints. Generated caches are local and gitignored.

## Representation structure

All transforms share these steps:

1. Decode the first up to 30 seconds, mix to mono and resample to 22,050 Hz. Record valid duration, then zero-pad short audio to the fixed timeline. Reject near-silent excerpts at the declared RMS threshold.
2. Compute STFT magnitude, Mel power or CQT magnitude. Use peak-relative dB, clip to −80…0 dB and map to 0…1. This deliberately discards absolute recording level.
3. Resize to a **128 × 256** numerical image, with frequency on rows and time on columns, then quantise to uint8. Row 0 is the lowest frequency; display code flips rows for the familiar orientation.
4. Build one descriptor from that numerical image. Display colours, titles and axes never enter retrieval.

| Descriptor | Construction | Vector size |
| --- | --- | --- |
| HOG | Oriented-gradient histograms: 9 orientations, 16 × 16 cells, 2 × 2 blocks, L2-Hys | 3,780 |
| LBP | Uniform local binary patterns, ten-bin histograms in a 4 × 4 spatial grid | 160 |
| Spectrogram pixels | Average each 4 × 4 block, producing a 32 × 64 intensity tensor; flatten in row-major order | 2,048 |
| PCA | Flatten the complete 128 × 256 tensor, centre with the reference mean and project onto a frozen PCA basis | Variable, fitted to ≥95% reference variance |

Each final retrieval vector is L2-normalised. The direct-pixel descriptor measures coarse intensities without computing HOG or LBP. Its pooling is distinct from PCA: **PCA is fitted to all 32,768 values of the canonical image**, before any 4 × 4 pixel pooling.

## PCA as a retrieval descriptor

For a flattened tensor `x`, the descriptor is:

```text
x = feature_image.reshape(32768) / 255
z = (x - reference_mean) @ reference_components.T
descriptor = z / ||z||₂
```

The output is a one-dimensional array containing multiple PCA component scores. It is used for similarity retrieval; it is not a two-dimensional plotting layout. No whitening is applied.

One PCA model is fitted per transform on the **7,987 valid reference songs**. The solver starts at rank 512 and increases the fitted rank until the cumulative explained variance reaches 95%; it then retains the smallest qualifying prefix of the computed basis. The seed, solver settings, reference IDs, corpus fingerprint and model checksum are recorded. Uploads use the stored mean and components and never refit PCA.

| Transform | Input values | Retained components | Reference variance retained |
| --- | ---: | ---: | ---: |
| STFT | 32,768 | 743 | 95.0028% |
| Mel | 32,768 | 1,882 | 95.0017% |
| CQT | 32,768 | 1,803 | 95.0008% |

Variance retention describes the centred canonical spectrogram matrix **before final L2 normalisation**. It is not a percentage of audio information or a retrieval-accuracy score. The learned components preserve dominant variation across this reference collection; small or unseen patterns may be lost.

## Querying and display

The Streamlit view is the first querying subtab and reuses the shared `Explorer`, panel workspace controls, ordering/traversal, canvas hit map, exports and one browser player. Its query picture is shown beside the query-reference controls for both library and uploaded audio. Collapse **Query representation** to hide only the picture, or **Search & query** to hide the input panel; both retain the query. Selecting a result changes its separate detail plot and tile selection while retaining the query picture. Grid tiles contain only the spectrogram; names and playback appear on hover or keyboard focus, with touch controls retained.

Embedding Atlas also offers every transform/descriptor space. It projects the existing reference vectors through the shared UMAP/t-SNE code and shows that transform's image-only thumbnail when a dot is selected. Descriptor PCA models remain frozen and separate from these plotting projections. See [Atlas setup](docs/EMBEDDING_ATLAS.md).

All twelve spaces use cosine scores and the declared CSLS correction with ten neighbours for ranking. Returned numbers remain raw cosine values; CSLS can change their order. They are not confidence percentages. Coarse pooling or PCA can make some different recordings indistinguishable, and the correction can reorder identical-excerpt matches. Preservation of a vector on re-encoding is checked separately from retrieval quality.

The representations are aligned in time and frequency. Shifts, tempo changes or transposition can change their distances. No new listening study or perceptual-quality claim is made for the pixel/PCA additions. The original six-space research report remains [SPECTROGRAM_ANALYSIS.md](docs/SPECTROGRAM_ANALYSIS.md); its published figures do not evaluate the newer spaces.

## Cache structure

Under `cache/fma_small/spectrogram/`:

| Path | Contents |
| --- | --- |
| `checkpoints/<signature>/` | Resumable per-track numerical images |
| `transforms/<stft,mel,cqt>/` | `images.npy`, stable IDs, valid durations and transform provenance |
| `<transform>_<descriptor>/` | Unit vectors in `features.npy`, `csls_offsets.npy`, stable IDs and versioned `spec.json` |
| `<transform>_pca/pca_model.npz` | Frozen mean, components and per-component explained-variance ratios; no pickle |
| `<transform>_pca/pca.json` | Fit IDs, corpus fingerprint, solver configuration, retained variance and model checksum |
| `failures.jsonl` | Explicit failures; originals remain in the downloaded data |
| `validation.json`, `browser_validation.json` | Reproducible backend/UI checks |

There are 8,000 downloaded originals and 7,988 songs in the common playable catalog. Spectrogram extraction succeeds on 7,987; `fma_072059` is rejected as near-silent and retained in the original audio/catalog. Library, upload, thumbnail and feature rows use stable IDs throughout.

## Contribution files

| Files | Original Person 3 contribution |
| --- | --- |
| `music_genome/spectro/transforms.py` | Frozen audio-to-STFT/Mel/CQT preparation and numerical feature images |
| `music_genome/spectro/descriptors.py` | Original HOG and LBP descriptors |
| `music_genome/spectro/store.py` | Versioned image/descriptor caches, query encoder and stable-ID alignment |
| `music_genome/spectro/display.py` | Spectrogram tiles and enlarged plots; display remains separate from features |
| `music_genome/spectro/native_audio.py` | Local audio player for the native desktop app |
| `music_genome/spectro/analysis.py`, `scripts/spectro_analysis.py` | Retrieval, agreement, hubness, robustness and other analysis tooling |
| `extract_spectrograms.py` | Resumable parallel image extraction and original descriptor preparation |
| `music_genome/ui/spectrogram.py` | Spectrogram view inside the common Streamlit shell |
| `app_gradio_spectrogram.py`, `app_native_spectrogram.py` | Gradio and Tkinter adapters over the shared controller |
| `tests/test_spectrogram.py`, `tests/test_spectrogram_interfaces.py`, `tests/test_spectro_analysis.py` | Original synthetic mechanics, interface and analysis tests |
| `docs/SPECTROGRAM.md`, `docs/SPECTROGRAM_ANALYSIS.md`, `docs/images/spectro_analysis_*.png` | Implementation guide and original research write-up/figures |

Person 3 also extends Person 1's shared `explorer.py`, `grid.py`, `similarity.py`, `runner.py`, `tile_player.py`, `app_streamlit.py`, dependency file and interface tests. See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for the specific changes and original commit references.

### Later shared integration on this branch

Tejas/Codex integration adds the visible query picture, main-UI styling, safe upload replacement, playback reset, full local extraction checks, direct-pixel/PCA options and this README. The principal files are:

| Files | Integration addition |
| --- | --- |
| `music_genome/spectro/pca.py` | Reference-only PCA fitting and frozen projection |
| `music_genome/spectro/descriptors.py`, `music_genome/spectro/store.py` | Pixel/PCA descriptors, fitted-model persistence and query/reference consistency |
| `extract_spectrograms.py` | Feature-only preparation from existing images, with descriptor selection |
| `music_genome/ui/spectrogram.py`, `app_streamlit.py` | Visible query images, descriptor selector and common UI behaviour |
| `scripts/validate_spectrograms.py`, `scripts/check_spectrogram_ui.py`, `music_genome/runner.py` | Backend and live-browser validation commands |
| `tests/test_spectrogram.py`, `tests/test_interfaces.py` | PCA variance, frozen query projection, pixel structure and UI/query-retention checks |
| `scripts/spectro_analysis.py` | Apply the frozen PCA basis to perturbed queries without fitting again |
| `README_PERSON_3.md`, shared README/contribution/validation notes | Current structure, usage, attribution and evidence |

The original spectrogram method is Person 3's contribution. Later integration does not transfer its authorship. Shared integration used Codex assistance; Person 3 should retain their own AI-use disclosure for the original implementation. Each collaborator remains responsible for their own report and interpretation.

## Validation and other interfaces

```bash
.venv/bin/python -m pytest -q
.venv/bin/python scripts/fma.py spectro-validate
.venv/bin/python scripts/fma.py serve
# In another terminal, with Playwright Chromium installed:
.venv/bin/python scripts/fma.py spectro-browser
```

Backend checks cover all twelve spaces, image/ID coverage, finite unit vectors, CSLS offsets, fitted-model identity, variance retention and re-encoding at the first/middle/last reference IDs. Unit checks verify actual PCA reconstruction variance and that queries cannot call the fitter. Browser checks cover visible query-image pixels, descriptor switching, result selection, uploads, shared playback, export and reset.

The current local run passed **124 automated tests** (one native Tk skip), all twelve representation-cache validations, the spectrogram query checks and fullscreen workspace checks, with no browser page errors. All thirty default Atlas layout caches validated; selected-point image/audio checks passed for both projections of MERT and all three spectrogram PCA spaces, alongside the existing CLAP/Handcrafted maps. See [validation evidence](docs/VALIDATION.md), [the query screenshot](docs/images/stft_pca_query.png) and [the fullscreen workspace](docs/images/spectrogram_workspace.png).

Gradio (`scripts/fma.py spectro-gradio`) and native Tkinter (`spectro-native`) use the same descriptor registry and caches. Their original defaults remain Mel + HOG; the visible separate query-picture addition is in Streamlit. Native Tk could not be exercised on this machine because its Tk extension is unavailable. Stop Streamlit with Ctrl+C or `scripts/stop_streamlit.py`.
