# Use Music Genome without downloading audio

Download the shared `music_genome.sqlite` and clone this repository. The database is **1,865,883,648 bytes (1.87 GB / 1.74 GiB)**. Use the usual Python 3.12 environment and requirements, then run:

```bash
.venv/bin/python scripts/representations.py serve --database /path/to/music_genome.sqlite
```

Open http://127.0.0.1:8502; add `--port 8503` to run beside the audio app. Stop with **Ctrl+C**, or find its PID using `lsof -nP -iTCP:8502 -sTCP:LISTEN` and run `kill -TERM <PID>`.

First launch verifies every asset's SHA-256 and restores about **2.15 GB** of caches under ignored `cache/portable/<database-path-hash>/`. Keep space for both the database and restored files. Later launches reuse this workspace; `MUSIC_GENOME_PORTABLE_CACHE` can select a different workspace folder. Original audio and caches remain untouched.

| Available without audio | Requires the full audio/model setup |
| --- | --- |
| All layouts, filters, library-song queries and exports | Playback and crossfades |
| Handcrafted weights, attributes and query/result fingerprints | Uploaded-audio queries |
| Cached spectrogram query/result thumbnails | Recomputing transforms from recordings |
| Searches using 39 saved CLAP descriptions and bidirectional steering | Arbitrary new descriptions require CLAP text-encoder weights |
| CLAP/MERT navigation, random controls and cosine plots | Listening to those routes |
| Atlas and all prepared analysis | New analyses requiring audio measurements |

The UI identifies this mode and removes audio upload/playback controls. Every space keeps its existing feature, ranking and rendering functions. Prepared Atlas maps depend on exact features and package versions: use `requirements-lock.txt`, or recompute a map locally without audio.

## Contents and coverage

| Representation | Tracks | Dimensions |
| --- | ---: | ---: |
| CLAP | 7,988 | 512 |
| MERT | 7,988 | 768 |
| Handcrafted | 7,988 | 115 |
| STFT / Mel / CQT HOG | 7,987 each | 3,780 each |
| STFT / Mel / CQT LBP | 7,987 each | 160 each |
| STFT / Mel / CQT pooled pixels | 7,987 each | 2,048 each |
| STFT / Mel / CQT PCA | 7,987 each | 743 / 1,882 / 1,803 |

The database also contains the exact metadata CSV, 8,000-row inventory and preparation report; original CLAP/MERT NPZ files; **every file in `handcrafted_v1/`**, including raw/scaled arrays, missing masks, feature/group definitions, frozen preprocessing and checkpoints; three canonical numerical spectrogram image arrays, descriptor settings, CSLS offsets and PCA models; projection files; prepared foundation analyses and CLAP text vectors. Duplicate foundation/spectrogram extraction journals, recordings and Hugging Face weights are omitted.

**There is no universal “standard 7,988-track FMA Small list.”** The official Small subset has 8,000 tracks. This project's manifest excludes five tracks without a supplied licence, six decoding failures and one silent excerpt. The inventory preserves these exclusions. Spectrogram extraction separately excludes near-silent **`fma_072059`**, leaving 7,987. For agreement/fusion across CLAP, handcrafted, STFT-PCA, Mel-PCA and CQT-PCA, align their **7,987 common IDs** explicitly; never assume equal row order or fill in missing vectors.

- Manifest identity (IDs, audio hashes and excerpt boundaries): `195e2ae143c5c002fb640159e4aa7c082b3eaf534344a17ebdce5e7bea472534`.
- Exact `metadata.csv` SHA-256: `de085cc8119eccd0354fe35a6e8bce9d1baa67323c83c283f1023c46fa7bd887`.
- The bundled `data/representation_coverage.json` records dimensions, missing IDs and common IDs.

## Share and rebuild

With all existing caches present, create a bundle; existing output filenames are preserved:

```bash
.venv/bin/python scripts/representations.py build --output cache/exports/music_genome.sqlite
.venv/bin/python scripts/representations.py inspect --database cache/exports/music_genome.sqlite
.venv/bin/python scripts/check_portable.py --database cache/exports/music_genome.sqlite
# Optional live-UI check; requires Playwright Chromium.
.venv/bin/python scripts/check_portable.py --database cache/exports/music_genome.sqlite --url http://127.0.0.1:8502
```

Export just the collaborator's requested caches and metadata:

```bash
.venv/bin/python scripts/representations.py collaborator-zip \
  --database cache/exports/music_genome.sqlite \
  --output cache/exports/clap_handcrafted_collaborator.zip
```

The ZIP is **31,597,504 bytes (31.6 MB)** and contains `cache/fma_small/clap_embeddings.npz`, the complete `cache/fma_small/handcrafted_v1/`, and metadata, inventory, preparation and representation-coverage reports under `data/fma_small/`. These are byte-identical to the source caches. Extract from the repository root after retaining any local changes. Either artifact can be shared as a file through Drive; neither has been uploaded automatically. Generated database/ZIP files stay ignored by Git.

For a standalone cache copy, run `scripts/representations.py extract --database bundle.sqlite --output /new/folder`. This creates `data/` and `cache/` inside that folder. `serve` performs this automatically in its own workspace.

## SQLite and Python access

`tracks` indexes metadata by stable ID. `representations` records dimensions, metric, configuration and matrix asset/key. `representation_tracks` maps matrix row indices to IDs. `assets` stores exact original files as raw/zlib BLOBs with byte length and SHA-256. `info` records schema and catalog identity. Storage uses built-in SQLite and NumPy files, without pickle or a vector extension.

Read matrices without extracting the database:

```python
from music_genome.portable.database import connect, read_representation

with connect("music_genome.sqlite") as db:
    clap, clap_ids, config = read_representation(db, "CLAP")
    handcrafted, handcrafted_ids, config = read_representation(db, "Handcrafted")
    common = [row[0] for row in db.execute("""
        SELECT track_id FROM representation_tracks
        WHERE representation IN ('CLAP', 'Handcrafted', 'stft_pca', 'mel_pca', 'cqt_pca')
        GROUP BY track_id HAVING COUNT(DISTINCT representation) = 5
        ORDER BY track_id
    """)]
    clap_rows = {track_id: i for i, track_id in enumerate(clap_ids)}
    handcrafted_rows = {track_id: i for i, track_id in enumerate(handcrafted_ids)}
    clap_aligned = clap[[clap_rows[i] for i in common]]
    handcrafted_aligned = handcrafted[[handcrafted_rows[i] for i in common]]
```

The reader returns unit-length CLAP/MERT/spectrogram rows and original frozen standardised handcrafted rows. It does not apply handcrafted query weights. Keep each representation's declared metric/preprocessing for fusion or agreement; numeric scales differ.

The portable modules are shared Person 1 integration. Collaborators must register new spaces through the existing loaders, include IDs/settings/frozen preprocessing, and extend this workflow instead of implementing separate retrieval or rendering.
