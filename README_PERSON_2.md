# Music Genome — Person 2: Handcrafted features

The [shared SQLite bundle](docs/REPRESENTATION_BUNDLE.md) contains the **entire `handcrafted_v1/` folder**, including raw/scaled features, missing masks, names/groups, frozen imputation/log/scaling and calibrated group distances. It preserves all 7,988 rows. Fingerprints, weighted library queries, attribute queries, Atlas and analysis work without audio through the existing modular store. For comparison with spectrogram spaces, align the 7,987 common IDs and exclude `fma_072059`; never assume row-order equality. The bundle/ZIP exporter is shared Person 1 integration, not a change to Person 2's representation.

**Person 2: Aryan** · builds on **Person 1 (Tejas)**'s shared app · see the [project README](README.md) for setup.

## The idea in one paragraph

Instead of letting an AI model decide what a song "sounds like", we **measure it directly**: tempo, chords, brightness, loudness and so on, giving 115 numbers per song. To find similar songs we compare those numbers. Because every number has a meaning, the app can explain *why* two songs matched (for example "mostly timbre, a little rhythm"), and you can choose which musical aspects matter more.

## The six "ingredients"

| Group | What it measures | Numbers |
|---|---|---|
| Rhythm | tempo (BPM), how often notes start, beat pattern | 12 |
| Harmony | which pitches/notes are used (chroma, tonnetz) | 36 |
| Timbre | the "colour" of the sound (MFCCs, brightness) | 46 |
| Dynamics | how loud and how much the volume changes | 3 |
| Texture | busy vs smooth sound (spectral contrast, zero crossings) | 16 |
| Repetition | how much short musical patterns repeat | 2 |

All measured with **librosa** on the first 30 s of each song. A value that can't be measured (e.g. no clear tempo) is stored as *missing*, never as 0.

## How similarity works

1. **Put all numbers on the same scale** (fixed once using the whole collection; uploads use the same scale).
2. **Distance per ingredient:** how different two songs are in rhythm, harmony and so on. Each ingredient is rescaled so a group with many numbers (like timbre) can't dominate.
3. **Weighted total:** add the six distances using your slider weights. **Lower = more similar.** Scores are distances, not percentages.

## Using the app

Open **Querying / Exploring → Handcrafted**:

- **Search** with a library song or an uploaded clip (up to 50 MB) → **Find similar**.
- **Match by:** Balanced, Beat, Tone, Notes or Loudness in one click. Under **Customise → Fine-tune matching**, six sliders (0–3) set each ingredient; 0 switches it off.
- **Customise → Filter by sound:** e.g. only songs between 100–130 BPM. Layout and genre filters live here too.
- **Click a tile** to play it and read **why it matched** (e.g. "most alike in beat, tone"). **The numbers** has the distance per ingredient, and the **fingerprint** shows all 115 values as colours (blue = below average, red = above).
- **Download** the results as CSV or the grid as PNG.

## Analysis (Embedding EDA tab)

1. **Which representation groups genres best?** CLAP, MERT, handcrafted and spectrogram features are compared on the same songs using:
   - **Precision@10:** how many of a song's 10 nearest songs share its genre.
   - **ARI / AMI:** cluster the songs automatically, then measure how well the clusters match the real genres (0 = random, 1 = perfect).
2. **Ablation study:** each ingredient on its own, and what happens when one is removed (precision@7).
3. **How genres differ:** tempo, loudness, brightness and more, per genre.

On the full dataset (7,987 songs, [Vedant's meta-analysis](docs/META_ANALYSIS.md)), precision@10 is **CLAP 55%, handcrafted 34%**, random guessing 12%. So handcrafted features find same-genre songs far better than chance, but CLAP is clearly stronger, and adding handcrafted features to CLAP did not beat CLAP alone. Their strength is being explainable. (An early 32-song pilot put the two almost level; that did not hold up with more songs.)

## Run it

```bash
# small 32-song pilot
python prepare_fma_pilot.py
python scripts/handcrafted.py extract --dataset fma_pilot
python scripts/fma_pilot.py serve

# full FMA Small (after scripts/download_fma.py and prepare_fma.py)
python scripts/handcrafted.py extract --dataset fma_small --workers 4
python scripts/fma.py serve
```

Then open http://127.0.0.1:8502. On Windows use `.venv\Scripts\python.exe` instead of `python`. Add `--rebuild` to recompute everything.

All **7,988 usable FMA Small songs** have been extracted with zero failures (about 9 minutes on 4 CPU workers).

## My files

| File | What it does |
|---|---|
| `music_genome/handcrafted.py` | measuring features, scaling, weighted distance, cache |
| `music_genome/ui/handcrafted.py` | the Handcrafted tab |
| `music_genome/analysis/handcrafted/metrics.py` | analysis maths: precision@k, ablation, ARI/AMI |
| `music_genome/analysis/handcrafted/ui.py` | the analysis section in Embedding EDA |
| `scripts/handcrafted.py` | builds the feature cache |
| `tests/test_handcrafted.py`, `tests/test_handcrafted_eda.py` | tests on synthetic audio and planted data |

Reused from Person 1 without changes: the dataset loader, audio loading, the grid/tile player and the app shell. Cache files are written to `cache/<dataset>/handcrafted_v1/` (NumPy + JSON, gitignored).

## Tests

```bash
python -m pytest -q tests/test_handcrafted.py tests/test_handcrafted_eda.py
python -m pytest -q   # whole project
```

## Limitations

- These are measurements, not musical understanding: tempo can be off by half/double, loudness depends on the recording, and chroma doesn't know chord order.
- Only 30 s per song, so nothing is said about whole-song structure.
- Genre labels are only used to evaluate results, never as features.

## Team and AI disclosure

- **Person 1 (Tejas):** dataset, shared app, grid/playback and the CLAP/MERT models.
- **Person 2 (Aryan):** handcrafted features, the Handcrafted tab and the EDA analysis.
- **Person 3 (Vedant):** spectrogram / computer-vision features.

Person 2's code was written with help from Claude (Anthropic); later shared integration used Codex. Everything was checked by running the tests, the pilot extraction and the app in a browser.
