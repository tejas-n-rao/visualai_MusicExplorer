# Music Genome — Person 2: Handcrafted features

**Person 2: Aryan** · branch `feature/person-2-handcrafted` · builds on **Person 1 (Tejas)**'s shared app.

Person 1's [README](README.md) covers the shared project: the FMA Small dataset, the Streamlit/Gradio/native shell, and the CLAP/MERT foundation-model prong. This file covers only Person 2's prong: describing each song with **interpretable, explicitly measured audio descriptors** and searching by a **weighted, explainable distance**.

## What Person 2 reuses from Person 1 (unchanged)

Person 2 adds no copy of the shared pipeline and changes **no shared file**. It calls Person 1's modules as they are:

| Shared piece (Person 1) | Used for |
|---|---|
| `dataset.load_manifest`, `filter_tracks`, stable `fma_` track IDs | same corpus, IDs and metadata filters |
| `audio.load_audio` | same decoding/excerpt rule for corpus tracks and uploads |
| `grid.ordered_ids`, `render_grid`, `scanning_cells` | Original / Random / Similarity order and all traversals |
| `tile_player.render_canvas`, `render_query_preview` | clickable tiles, playback, query-reference preview |
| `Explorer.song_choices`, `audio_query`, `tag_choices` | library-song picker, upload handling, genre list |
| `app_streamlit.py` subtab slot | the **Querying / Exploring → Handcrafted** tab |

## What Person 2 adds

| File | Purpose |
|---|---|
| `music_genome/handcrafted.py` | feature extraction, frozen preprocessing, weighted distance, attribute ranges, cache, collection view, CSV export |
| `music_genome/ui/handcrafted.py` | the Handcrafted Streamlit subtab (replaces Person 1's placeholder) |
| `scripts/handcrafted.py` | builds the handcrafted feature cache for a dataset |
| `tests/test_handcrafted.py` | Person 2 tests on synthetic audio |
| `README_PERSON_2.md` | this file |

## Run it

Set up the shared environment and data as in Person 1's [README](README.md). Then build Person 2's cache and start the app:

```bash
# 32-track pilot (fast; used for development)
python prepare_fma_pilot.py
python scripts/handcrafted.py extract --dataset fma_pilot
python scripts/fma_pilot.py serve

# full FMA Small (after scripts/download_fma.py and prepare_fma.py)
python scripts/handcrafted.py extract --dataset fma_small
python scripts/fma.py serve
```

Open http://127.0.0.1:8502 → **Querying / Exploring → Handcrafted**. Add `--rebuild` to recompute from scratch. Extraction resumes from per-track checkpoints if interrupted.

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
- **Selected song:** a **feature fingerprint** (all 115 standardised values, blue = below average, red = above, grey = imputed), the **per-group distance breakdown** (sums to the total), and the measured values with units.
- **Export:** results CSV with ranks, distances, weights and ranges; grid PNG.

## Cache

`cache/<dataset>/handcrafted_v1/`: `features_raw.npy`, `features.npy` (scaled), `missing_mask.npy`, `track_ids.json`, `feature_names.json`, `group_spec.json`, `preprocessing.json`, `spec.json`, `failures.jsonl`, `checkpoints/`. The cache is tied to the manifest fingerprint and feature settings; if either changes, the app asks for a rebuild. Everything is NumPy/JSON (no pickle), and it's gitignored.

## Tests and measured results

```bash
python -m pytest -q tests/test_handcrafted.py   # Person 2 tests
python -m pytest -q                             # whole project
```

- 9 Person 2 tests (synthetic sine/click fixtures, no dataset needed): finite descriptors, expected tempo and brightness, short/silent input rejected, fixed feature order, frozen preprocessing, a hand-calculated distance, weight scaling and zero weights, attribute ranges with missing values, contributions summing to the distance, and filtering before ranking.
- Whole project: **96 passed** on the branch.
- **FMA pilot (32 tracks)**, measured on the development laptop (CPU): 0 extraction failures, 53.9 s extraction (about 1.7 s/track), about 1 ms per query. Same-genre share in the top 3 was 0.20, against about 0.10 by chance. That's a small-sample functional check, **not** a retrieval-quality benchmark.

## Limitations

- These are acoustic proxies, not musical understanding: tempo is an estimate (half/double-time errors happen), RMS reflects the recording level, and chroma means lose chord order.
- Descriptors come from 30 s excerpts, so no claims are made about whole-song structure.
- Genre tags are used only to inspect results, never as features.

## Still to do

- Gradio and native Python versions of the Handcrafted view (the assignment requires all three formats).
- Extract the full FMA Small corpus and record timings.
- Click-through checks in the browser for weights, ranges and upload (covered by unit tests so far).

## Collaboration and AI disclosure

- **Person 1 (Tejas):** shared dataset, app shell, grid/playback pipeline and the CLAP/MERT prong.
- **Person 2 (Aryan):** everything listed under "What Person 2 adds".
- **Person 3 (Vedant):** spectrogram/computer-vision prong.

Person 2's code was written with help from Claude (Anthropic). It was checked by running the unit tests, the 32-track pilot extraction and the app in a browser.
