# Music Genome — Person 2: Handcrafted features

The [shared SQLite bundle](docs/REPRESENTATION_BUNDLE.md) contains the **entire `handcrafted_v1/` folder**, including raw/scaled features, missing masks, names/groups, frozen imputation/log/scaling and calibrated group distances. It preserves all 7,988 rows. Fingerprints, weighted library queries, attribute queries, Atlas and analysis work without audio through the existing modular store. For comparison with spectrogram spaces, align the 7,987 common IDs and exclude `fma_072059`; never assume row-order equality. The bundle/ZIP exporter is shared Person 1 integration, not a change to Person 2's representation.

**Person 2: Aryan** · branch `feature/person-2-handcrafted` · builds on **Person 1 (Tejas)**'s shared app.

The [project README](README.md) covers setup and the shared app; [Person 1's README](README_PERSON_1.md) describes the foundation/shared contribution: the FMA Small dataset, the Streamlit/Gradio/native shell, and the CLAP/MERT foundation-model prong. This file covers only Person 2's prong: describing each song with **interpretable, explicitly measured audio descriptors** and searching by a **weighted, explainable distance**.

## What Person 2 reuses from Person 1 (unchanged)

Person 2's original feature branch introduced its own descriptor/UI modules and reused the shared pipeline. Subsequent Person 1 integration added query fingerprints, full-catalog extraction/validation and Atlas support. These shared-file extensions are attributed in [CONTRIBUTIONS.md](CONTRIBUTIONS.md). The descriptor prong calls these common helpers:

| Shared piece (Person 1) | Used for |
|---|---|
| `dataset.load_manifest`, `filter_tracks`, stable `fma_` track IDs | same corpus, IDs and metadata filters |
| `audio.load_audio` | same decoding/excerpt rule for corpus tracks and uploads |
| `grid.ordered_ids`, `render_grid`, `scanning_cells` | Original / Random / Similarity order and all traversals |
| `tile_player.render_canvas`, `render_query_preview` | clickable tiles, playback, query-reference preview |
| `Explorer.song_choices`, `audio_query`, `tag_choices` | library-song picker, upload handling, genre list |
| `app_streamlit.py` subtab slot | the **Querying / Exploring → Handcrafted** tab |

## Original Person 2 files

| File | Purpose |
|---|---|
| `music_genome/handcrafted.py` | feature extraction, frozen preprocessing, weighted distance, attribute ranges, cache, collection view, CSV export |
| `music_genome/ui/handcrafted.py` | the Handcrafted Streamlit subtab (replaces Person 1's placeholder) |
| `scripts/handcrafted.py` | builds the handcrafted feature cache for a dataset |
| `tests/test_handcrafted.py` | Person 2 tests on synthetic audio |
| `README_PERSON_2.md` | this file |

## Run it

Set up the shared environment and data as in the [project README](README.md). Then build Person 2's cache and start the app:

```bash
# 32-track pilot (fast; used for development)
python prepare_fma_pilot.py
python scripts/handcrafted.py extract --dataset fma_pilot --workers 1
python scripts/fma_pilot.py serve

# full FMA Small (after scripts/download_fma.py and prepare_fma.py)
python scripts/handcrafted.py extract --dataset fma_small --workers 4
python scripts/handcrafted.py validate
python scripts/prepare_atlas.py
python scripts/fma.py serve
```

Open http://127.0.0.1:8502 → **Querying / Exploring → Handcrafted**. Add `--rebuild` to recompute from scratch. Extraction resumes from atomic checkpoints tied to audio, excerpt boundaries and feature settings. The default dataset is now `fma_small`; four processes extract features in parallel. Use `--workers 1` through `--workers 8` for your machine. Existing audio and CLAP/MERT caches are retained. `validate` checks full catalog coverage, frozen preprocessing, query fingerprints and self-query exclusion.

On Windows use `.venv\Scripts\python.exe` instead of `python`.

## Features (115 per track, 6 groups)

Settings: 22,050 Hz, mono, `n_fft` 2048, hop 512, 20 MFCCs, 12 chroma bins, 128 mel bands. Frame-level values are summarised as mean and standard deviation.

| Group | Descriptors | Count |
|---|---|---|
| Rhythm | tempo (BPM, an estimate), onset rate (onsets/s), onset strength mean/std, tempogram in 8 log-spaced lag bins | 12 |
| Harmony | 12-bin chroma mean/std, 6-dim tonnetz mean/std (not chord or key labels) | 36 |
| Timbre | 20 MFCCs mean/std; spectral centroid, bandwidth and rolloff (Hz) mean/std | 46 |
| Dynamics | RMS mean/std (recording level, not calibrated loudness), 5th–95th percentile dB range | 3 |
| Texture | spectral contrast (7 bands) mean/std, zero-crossing rate mean/std | 16 |
| Repetition | chroma averaged in 0.25 s blocks; mean and max cosine over lags 1–16 (self-diagonal excluded) | 2 |

A tempo the estimator can't find is stored as **missing**, never as 0. Tracks shorter than 3 s, and files that can't be decoded, go to `failures.jsonl` instead of being dropped silently.

## Representation structure

Each song is one **115-element numeric row**, ordered by `FEATURE_NAMES` in `music_genome/handcrafted.py`. Rows are joined to the audio and metadata through `track_ids.json`; dataframe position is not the identity.

| Group | Zero-based positions | Dimensions | Internal order |
| --- | --- | --- | --- |
| Rhythm | 0–11 | 12 | Tempo, onset rate, onset strength mean/std, eight tempogram bins |
| Harmony | 12–47 | 36 | Twelve chroma means, twelve chroma stds, six tonnetz means, six tonnetz stds |
| Timbre | 48–93 | 46 | Twenty MFCC means, twenty MFCC stds, then centroid/bandwidth/rolloff mean/std pairs |
| Dynamics | 94–96 | 3 | RMS mean, RMS std, 5th–95th percentile dB range |
| Texture | 97–112 | 16 | Seven spectral-contrast mean/std pairs, then zero-crossing-rate mean/std |
| Repetition | 113–114 | 2 | Mean and maximum of the local chroma-lag profile |

The full reference matrix has shape **[7,988, 115]**. Representation files separate measurements, preprocessing and display:

| File / value | Structure and role |
| --- | --- |
| `features_raw.npy` | Float32 `[N,115]` raw measurements, with NaN for unavailable estimates |
| `missing_mask.npy` | Boolean `[N,115]` flags retaining which values were unavailable |
| `preprocessing.json` | Corpus medians, logged-column list, transformed means/stds, constant columns and six calibration scales |
| `features.npy` | Float32 `[N,115]` after frozen imputation, selected `log1p` transforms and standardisation; retrieval uses these unclipped values |
| `track_ids.json` | Stable ID per row, matching both matrices |
| `feature_names.json`, `group_spec.json` | Exact column order, groups, units, default weights and calibration |
| `spec.json` | Representation settings, source fingerprint, dimensions, metric, versions and extraction counts/timing |
| Fingerprint image | A grouped heatmap of the standardised row, clipped to ±3 only for display; not a feature vector or extraction input |

The 115 columns are not a learned embedding and do not represent class probabilities. Library queries reuse the reference row. Uploaded queries are measured with the same extractor and transformed with the same frozen medians/means/stds; no per-query scaler is fitted. Query and selected-result fingerprints stay separate.

For group `g`, the query metric is `sqrt(mean((z_g - q_g)^2)) / s_g`, multiplied by its normalised weight and summed over groups. Calibration prevents a group winning merely because it contains more descriptors. The Atlas view instead projects the same standardised matrix with Euclidean distance across columns; it does not apply query-panel weights.

## Similarity

1. **Preprocessing, fitted once on the corpus and frozen:** median imputation for missing values, `log1p` on skewed nonnegative columns, then standardisation with corpus mean/std. Constant columns get a safe scale of 1. Uploads use exactly the same fitted transform.
2. **Per-group distance:** RMS distance over the group's columns, divided by a calibration scale `s_g` (the median distance over 4,000 seeded random track pairs). This stops a group from dominating just because it has more numbers.
3. **Weighted total:** `D = Σ (w_g / Σw) · d_g / s_g`. **Lower = more similar.** Equal weights by default; a zero weight removes that group entirely.

Scores are **distances, not probabilities**, and aren't comparable to Person 1's cosine values.

## Interface

- **Query:** pick a library song or upload a clip (first 30 s analysed, max 50 MB) → **Find similar**.
- **Group weights:** six sliders (0–3), applied with **Apply weights**; the effective percentages are shown. All-zero weights are rejected.
- **Attribute ranges:** filter on raw measured values (tempo, RMS loudness, onset rate, brightness, repetition). Filtering happens before ranking, and a missing value never matches a range.
- **Grid:** Person 1's shared tiles, orderings and traversals; click a tile to select and play it.
- **Query:** a fingerprint beside the query preview for either library or uploaded audio. It stays with the query when you inspect another result. Query and result fingerprints share one frozen corpus scale. Upload measurements are cached by file content, so changing weights does not repeat extraction.
- **Selected song:** a **feature fingerprint** (all 115 standardised values, blue = below average, red = above, grey = imputed), the **per-group distance breakdown** (sums to the total), and the measured values with units.
- **Export:** results CSV with ranks, distances, weights and ranges; grid PNG.

## Cache

`cache/<dataset>/handcrafted_v1/`: `features_raw.npy`, `features.npy` (scaled), `missing_mask.npy`, `track_ids.json`, `feature_names.json`, `group_spec.json`, `preprocessing.json`, `spec.json`, `failures.jsonl`, `checkpoints/`. The cache is tied to the manifest fingerprint and feature settings; if either changes, the app asks for a rebuild. Everything is NumPy/JSON (no pickle), and it's gitignored.

## Tests and measured results

```bash
python -m pytest -q tests/test_handcrafted.py   # Person 2 tests
python -m pytest -q                             # whole project
```

- 12 Person 2 tests (synthetic sine/click fixtures, no dataset needed): finite descriptors, expected tempo and brightness, short/silent input rejected, fixed feature order, frozen preprocessing, a hand-calculated distance, weight scaling and zero weights, attribute ranges with missing values, contributions summing to the distance, and filtering before ranking.
- Whole project: **101 passed** after the full-catalog, query-fingerprint and Atlas updates.
- **FMA pilot (32 tracks)**, measured on the development laptop (CPU): 0 extraction failures, 53.9 s extraction (about 1.7 s/track), about 1 ms per query. Same-genre share in the top 3 was 0.20, against about 0.10 by chance. That's a small-sample functional check, **not** a retrieval-quality benchmark.

## Limitations

- These are acoustic proxies, not musical understanding: tempo is an estimate (half/double-time errors happen), RMS reflects the recording level, and chroma means lose chord order.
- Descriptors come from 30 s excerpts, so no claims are made about whole-song structure.
- Genre tags are used only to inspect results, never as features.

## Still to do

- Gradio and native Python versions of the Handcrafted view (the assignment requires all three formats).
- Extend perceptual evaluation; implementation checks do not establish retrieval quality.

## Collaboration and AI disclosure

- **Person 1 (Tejas):** shared dataset, app shell, grid/playback pipeline and the CLAP/MERT prong.
- **Person 2 (Aryan):** everything listed under "What Person 2 adds".
- **Person 3 (Vedant):** spectrogram/computer-vision prong.

The original Person 2 implementation was written with help from Claude (Anthropic). Later Person 1 integration and documentation used Codex assistance. It was checked by running the unit tests, the 32-track pilot extraction and the app in a browser.

## Full-catalog update

All **7,988 usable FMA Small songs** have 115 handcrafted descriptors, with **zero extraction failures**. Four CPU workers took **523.23 s** in this local run. Original audio and CLAP/MERT caches were preserved. The shared manifest still records 8,000 downloaded originals and its 12 existing exclusions.

In **Embedding Atlas**, choose **Handcrafted** (alongside CLAP, MERT and spectrogram spaces), then UMAP or t-SNE. Points start coloured by the source top-level genre. Handcrafted Atlas reads the same frozen standardised features used by this prong. Its map uses Euclidean distance across all descriptors; the weighted calibrated group distance remains the query metric in the Handcrafted subtab. Query weights do not alter the map. The handcrafted UMAP and t-SNE layouts took 26.69 s and 15.41 s respectively and are cached by representation and source identity.

## Workspace controls

The UI keeps explanations under **How these controls work** and in tooltips.

| Control | Effect |
| --- | --- |
| Rhythm | Weight estimated tempo, note attacks and rhythmic profile |
| Harmony | Weight pitch-class energy and tonal balance; these are not chord labels |
| Timbre | Weight tone colour and spectral brightness |
| Dynamics | Weight recording level and variation; not calibrated loudness |
| Texture | Weight spectral contrast and zero crossings |
| Repetition | Weight short repeating pitch patterns |
| Apply weights | Apply the relative weights to query distances; zero ignores a group and all-zero is rejected |
| Attribute ranges | Enable a descriptor, then restrict its raw measured values before selecting the top matches; missing estimates do not match |
| Metadata / Genre | Filter candidates using source metadata |
| Track ordering | Original, reproducible Random or query Similarity sequence |
| Grid traversal | Place that sequence using raster, Hilbert, zigzag or spirals; distances stay unchanged |
| Matches | Number of nearest songs to return, excluding the library query itself |
| Tracks per page | Number of visible tiles |
| Random seed | Reproduce a Random ordering |
| Reset query and filters | Clear the query and restore handcrafted controls to their defaults |

Doubling all weights leaves the ranking unchanged. Weights affect matching, not the measured fingerprint. Both fingerprint displays use the same corpus preprocessing and a fixed ±3 standard-deviation colour scale: blue below average, red above, grey imputed. Clipping applies only to the picture, not retrieval.

## Reproduce

```bash
.venv/bin/python scripts/handcrafted.py extract --workers 4
.venv/bin/python scripts/handcrafted.py validate
.venv/bin/python scripts/prepare_atlas.py --representations CLAP Handcrafted
.venv/bin/python scripts/fma.py serve
# In another terminal, with Playwright Chromium installed:
.venv/bin/python scripts/check_handcrafted.py
.venv/bin/python scripts/check_atlas.py
```

The full-catalog scripts use `data/fma_small` and `cache/fma_small`; the earlier pilot stays separate. Keep generated features and audio out of Git. Stop Streamlit with Ctrl+C or `.venv/bin/python scripts/stop_streamlit.py`.
