# Music Genome — Visual Intelligence Studio

## 1. Project overview

**Project title:** Music Genome: Exploring Musical Similarity Across Learned, Acoustic and Time-Frequency Representations

**Objective:** Build interactive visual exploration applications that allow users to organise, compare, query and retrieve music using different computational representations of audio.

The central question is: **What makes two pieces of music similar, and how does the definition of similarity change depending on how music is represented?**

The project is divided into three independent methodological prongs, one per student:

1. Foundation model-based audio and text embeddings.
2. Handcrafted musical and acoustic feature representations.
3. Waveform-derived spectrograms and computer vision features.

All three prongs should use a common music corpus and consistent track identifiers where practical. Each student must independently implement a complete visual explorer, rather than dividing the work into frontend, backend and machine learning roles. The project is an exploratory retrieval system, not primarily a genre classifier or a music generation system.

This brief defines the implementation scope and technical context for a coding agent. It does not prescribe the final research analysis or assume any experimental findings.

## 2. Dataset

### Shared dataset: Free Music Archive Small

- Repository: https://github.com/mdeff/fma
- FMA Small is the only project corpus: 8,000 supplied thirty-second MP3s, approximately 7.2 GiB compressed.
- The complete release is downloaded and checksum-verified. The validated reference catalog contains 7,988 usable tracks. Five rows lack a source licence, six files fail decoding and one decoded excerpt is silent; all originals and an 8,000-row inventory are retained.
- Use stable IDs such as `fma_000002`, and the common manifest in `data/fma_small/metadata.csv`.
- Preserve the original MP3s and source channels/sample rates. Each extractor applies its own required preprocessing; avoid duplicate WAV copies.
- Genre labels are supplied. Instrument/mood fields are unknown (`null`); disable unsupported filters and do not invent annotations.
- Download with `python scripts/download_fma.py`; prepare the shared manifest with `python prepare_fma.py`. See [FMA_DOWNLOAD.md](docs/FMA_DOWNLOAD.md).
- The earlier FMA pilot remains optional. Do not add a second corpus to the current implementation.

### Dataset preparation requirements

- For changes to preparation or extraction, validate a small FMA subset before rebuilding the full corpus.
- Use a reproducible subset manifest and deterministic sampling seed.
- Validate audio files, handle decoding failures and avoid silent omissions.
- Assign a stable `track_id` to every item.
- Retain title, artist, album (where available), genre, instrumentation and mood/theme tags, source audio path, excerpt boundaries and licence information where available.
- Preserve multi-label annotations; do not invent missing metadata or infer ground-truth tags.
- Keep a canonical audio excerpt for each track. Resample it separately as required by each feature extractor.
- Verify dataset access, individual track licensing and redistribution conditions before downloading or publishing any audio. Do not commit raw audio to the GitHub repository unless redistribution is explicitly permitted.

## 3. Three-person methodological split

### Person 1 — Foundation model-based musical retrieval

**Objective:** Represent music using pretrained audio models that capture learned musical and semantic characteristics. Enable both example-based and natural-language music search.

#### Methodology

- Use [MERT](https://huggingface.co/m-a-p/MERT-v1-95M) for music-specific audio embeddings.
- Use a music-capable [CLAP](https://github.com/LAION-AI/CLAP) checkpoint for aligned audio and text embeddings.
- Use each checkpoint's required sample rate, audio length, preprocessing and pooling procedure.
- For models producing frame-level representations, aggregate frames or windows into a fixed-dimensional track vector using documented pooling.
- L2-normalise embeddings and compute cosine similarity within each model's feature space.
- Cache MERT and CLAP embeddings separately. Never compare MERT vectors directly against CLAP text vectors.
- Use exact vector search initially; optionally introduce FAISS for efficient retrieval.

#### Visual representation

- Display square metadata cards for Person 1, as requested for the initial implementation. Use the actual title, artist, tags and excerpt duration where available.
- Provide the dedicated representation explorer in the Embedding Atlas tab described in Section 8, with cached UMAP and t-SNE layouts.
- Show track metadata, model selection, similarity rank and similarity score when an item is selected.
- Retrieval is driven by learned audio embeddings, not by the metadata card's pixels. Person 3 uses spectrogram thumbnails.

#### Querying

- **Query by example:** Select a track and retrieve its nearest neighbours.
- **Query by audio:** Upload an audio excerpt and encode it with the selected model to retrieve similar tracks.
- **Query by natural language:** Use CLAP's text encoder to retrieve music matching descriptions such as `slow instrumental jazz with piano` or `energetic electronic music`.
- Allow switching between MERT and CLAP for audio-to-audio retrieval. Clearly disable text search when MERT is selected.
- Optional: expose layer or pooling selection if embeddings have already been cached for those configurations.

#### Expected implementation stack

Python, PyTorch, Hugging Face Transformers, CLAP-compatible inference library, NumPy, scikit-learn, optional FAISS.

### Person 2 — Handcrafted musical and acoustic feature explorer

**Objective:** Build an interpretable music representation using explicit signal-processing and music-information-retrieval descriptors. Allow users to define which aspects of musical similarity matter to them.

#### Methodology

Extract features directly from the canonical audio excerpts using `librosa` or equivalent libraries.

| Feature group | Candidate descriptors |
| --- | --- |
| Rhythm | Estimated tempo, onset rate, tempogram summaries |
| Harmony | Chroma, tonal centroid (Tonnetz) features |
| Timbre | MFCCs, spectral centroid, spectral bandwidth, spectral rolloff |
| Dynamics | RMS energy, energy variation |
| Texture | Spectral contrast, zero-crossing rate |
| Local repetition | Chroma-based self-similarity or recurrence summaries |

- Aggregate frame-level descriptors into fixed-length vectors using statistics such as mean and standard deviation.
- Fit feature scalers on the reference corpus, save them and reuse them for new queries.
- Group features by musical dimension and normalise group distances to comparable scales so that larger feature groups do not dominate merely because of dimensionality.
- Support cosine or Euclidean distance, as appropriate to the feature representation.
- Implement weighted similarity using a sum of per-group distances: `d(q, x) = sum(w_g * d_g(q, x))`, where nonnegative weights are normalised to sum to one.
- Reject configurations in which all weights are zero.

#### Visual representation

- Display each track using an interpretable feature fingerprint, such as a grouped feature heatmap.
- Show the underlying musical attributes and optional chromagram or waveform in the details panel.
- Use consistent scales across tracks for meaningful visual comparison.

#### Querying

- **Query by example:** Retrieve tracks with similar handcrafted feature vectors.
- **Weighted similarity:** Adjust the importance of rhythm, harmony, timbre, dynamics and other feature groups; recompute neighbour rankings.
- **Attribute-based query:** Specify a tempo range or desired measurable characteristics, with optional metadata filters.
- **Query by audio:** Extract the same handcrafted features from an uploaded excerpt and retrieve comparable tracks.
- Explain retrieved results using per-group distances or feature differences.

Example: retrieve music with similar rhythmic properties to a reference track while reducing the influence of harmony and timbre.

#### Expected implementation stack

Python, librosa, SciPy, NumPy, Pandas, scikit-learn, Matplotlib.

### Person 3 — Spectrogram-based computer vision and retrieval

**Objective:** Treat audio similarity as an image-analysis problem by transforming raw waveforms into time-frequency images and applying classical or learned visual feature extraction.

#### Methodology

Generate alternative time-frequency representations from the same canonical audio excerpts:

- STFT magnitude or log-power spectrogram.
- Log-Mel spectrogram.
- Constant-Q transform (CQT).

For each representation:

- Use a consistent sample rate, window/hop parameters, frequency range, amplitude scaling and image dimensions across the corpus.
- Store the numeric time-frequency array separately from its display thumbnail. Do not extract features from axes, text labels, decorative colour maps or image borders.
- Extract image descriptors using HOG (Histogram of Oriented Gradients), LBP (Local Binary Patterns) or other suitable classical computer vision methods.
- Optionally compare against pretrained image CNN embeddings using the checkpoint's required image preprocessing.
- Cache features separately for each representation/descriptor combination.
- Use cosine or Euclidean similarity, with appropriate feature normalisation.

#### Visual representation

- Display spectrograms directly in the main grid.
- Allow switching between STFT, Mel and CQT thumbnails and the corresponding feature spaces.
- Provide an enlarged spectrogram with time and frequency axes in the details panel.
- Allow playback of the associated audio excerpt where permitted.

#### Querying

- **Query by example:** Select a spectrogram and retrieve visually similar spectrograms.
- **Query by audio:** Transform an uploaded audio excerpt into the selected representation and retrieve similar items.
- **Representation-based querying:** Switch between STFT, Mel and CQT, or between HOG and LBP, and update retrieval results.
- Optional **visual patch query:** Select a time-frequency region within a spectrogram and retrieve similar regions from other tracks. This requires a separately indexed collection of consistently sized audio windows or time-frequency patches, not just track-level embeddings.

#### Expected implementation stack

Python, librosa, OpenCV, scikit-image, NumPy, SciPy, scikit-learn, Matplotlib, optional PyTorch.

## 4. Common application requirements

Each student must implement the complete functionality below for their own methodological prong. A shared dataset specification is encouraged, but individual implementations and submissions must remain distinct.

### 4.1 Grid-based visual exploration

The main interface must support at least three arrangements:

1. **Original/raster order:** Display tracks in a stable dataset order, left to right and top to bottom.
2. **Random order:** Display the same collection in a randomly shuffled order, with optional reproducible seed.
3. **Similarity-based order:** Organise tracks according to the selected feature representation and distance metric.

For similarity-based order, a query-centric grid ranks tracks from most to least similar to the selected or uploaded item. Optionally, a global arrangement can place similar tracks near each other using a low-dimensional projection and grid assignment or locality-preserving ordering. A UMAP scatterplot by itself is not a replacement for the required grid.

### 4.2 Interaction and querying

- Select an item directly from the grid.
- Inspect its visual representation and available metadata.
- Retrieve its top-K nearest neighbours, with configurable K.
- Highlight retrieved tracks within the current grid or display a ranked result grid.
- Show the active feature representation, distance metric and ranking or similarity score.
- Support the prong-specific query types defined in Section 3.
- Allow search/filtering by available track, artist and tag metadata.
- Provide audio playback for individual excerpts where licensing and application constraints permit.
- Allow returning to the original collection and resetting the query.
- Distinguish metadata search from feature-space retrieval in the interface.

### 4.3 Visual design and scalability

- Use a clean, consistent grid with readable thumbnails and minimal clutter.
- Do not render thousands of full-resolution images or audio players at once. Use pagination, a bounded visible grid or another suitable lazy-loading mechanism.
- Provide an item details panel and a clear query/result state.
- Retain the selected query across layout changes where sensible.
- Perform expensive feature extraction offline and load cached outputs in interactive applications.
- Ensure that all feature arrays align with the same stable track identifiers.
- Handle empty search results, invalid uploads, unavailable audio and missing feature caches gracefully.

## 5. Implementation architecture

The assignment requires three execution formats **per student**:

- Native Python: a runnable visual exploration implementation in a Python virtual environment, independent of Gradio and Streamlit.
- Gradio: an interactive application with the core visual exploration and query functionality.
- Streamlit: an interactive application with the same essential functionality.

Within each student's implementation, all three interfaces should reuse the same dataset-loading, feature extraction, similarity and grid logic. Avoid implementing three separate retrieval engines.

### Suggested pipeline

```text
Raw audio + metadata
        |
Dataset validation and excerpt preparation
        |
Stable track manifest
        |
Prong-specific feature extraction + thumbnail generation
        |
Cached embeddings/features + metadata + thumbnails
        |
Similarity search and grid arrangement
        |
Native Python | Gradio | Streamlit
```

### Suggested repository structure (per student)

```text
music-genome-<prong>/
├── data/                       # Local data; normally gitignored
├── cache/                      # Generated features and thumbnails
├── prepare_fma.py
├── extract_features.py
├── visual_analysis.py
├── similarity.py
├── grid_generator.py
├── app_native.py
├── app_gradio.py
├── app_streamlit.py
├── tests/
├── configs/
├── requirements.txt
├── .gitignore
└── README.md
```

### Shared data contract

Use a manifest such as `metadata.csv` or `metadata.parquet` containing:

```text
track_id, title, artist, album, genre_tags, instrument_tags,
mood_tags, audio_path, excerpt_start_s, excerpt_duration_s,
source_dataset, source_track_id, licence
```

Use a consistent encoding for multi-label fields, and leave unavailable fields null. Each feature cache should contain or be accompanied by an ordered list of `track_id` values, feature dimensions, extractor/model version, preprocessing parameters and any required scaler or normalisation information.

## 6. Assignment deliverables and constraints

Each student is responsible for:

- A GitHub repository with reproducible setup and run instructions, dataset provenance, dependencies and screenshots.
- A working native Python implementation.
- A working Gradio application.
- A working Streamlit application.
- A 3–5 page individual Visual Data Exploration Report (excluding references).
- An approximately three-minute individual showcase video, with its YouTube link in the report and README.
- AI usage, attribution and collaboration disclosures.

The assignment requires meaningful visual representations, stable identifiers, feature extraction, documented similarity metrics, the three mandatory grid arrangements, item inspection and retrieval/highlighting. Larger datasets (more than 10,000 items where practical), multimodality, thoughtful interfaces and originality may earn additional credit. Dataset scale is not a substitute for correctness or quality.

The project must demonstrate individual implementation, exploration and reporting. Sharing domain knowledge and agreeing on a common data contract is acceptable; do not submit identical copies of one application.

## 7. Implementation priorities for the coding agent

Collaborators must follow the modularity and shared ordering pipeline in [COLLABORATOR_NOTES.md](COLLABORATOR_NOTES.md). All interfaces and ordering methods reuse the same core functions for filtering, retrieval, placement, selection and playback.

1. Preserve the validated FMA Small catalog and stable IDs; use its inventory to account for all 8,000 originals.
2. Implement and cache the selected prong's primary feature representation and thumbnails.
3. Implement and test similarity retrieval, track-ID alignment and query preprocessing.
4. Implement the three mandatory grid arrangements and item-level inspection.
5. Deliver the native Python, Gradio and Streamlit interfaces using the same core logic.
6. Add prong-specific query mechanisms after the baseline works.
7. Benchmark resource usage and scale to the larger corpus only after the pilot is stable.

The full FMA Small download and both foundation-model caches have been validated locally: 8,000 originals, 7,988 usable reference IDs. Preserve the per-track inventory and recorded timings; revalidate after dependency or corpus changes. Prefer a functioning, reproducible implementation over unnecessary complexity. Do not fabricate data, metadata, retrieval results or claims about model performance.

The final comparative research experiments, higher-level analyses and interpretation of findings are intentionally outside the scope of this implementation brief.


Note: Make readble, brief readmes when implementing each feature.

## 8. Shared Streamlit workspace and branch workflow

**Representation-only distribution:** store all 15 spaces, metadata, canonical numerical spectrogram thumbnails, frozen preprocessing/PCA models, prepared analyses, CLAP text-bank vectors and maps in one SQLite database. Launch with `scripts/representations.py serve --database <file>`. Exploration, library/saved-description queries, vector labs, Atlas and analysis must work without recordings/model weights. Disable audio uploads, playback and crossfade construction in this mode. Restore caches into a separate ignored workspace and reuse the same modular feature, ranking, ordering and UI functions. See [REPRESENTATION_BUNDLE.md](docs/REPRESENTATION_BUNDLE.md).

Preserve the exact CLAP NPZ and entire handcrafted cache folder for collaborators, plus metadata, the 8,000-row source inventory and coverage report. CLAP/MERT/handcrafted cover 7,988 project-filtered tracks; spectrograms omit near-silent `fma_072059` and cover 7,987. Agreement/fusion must explicitly align the 7,987-ID intersection rather than assuming row-order equality.

This section records the current integration direction and takes precedence over earlier optional-view or single-page suggestions. Keep all three methodological prongs separate and modular while exposing them in one Streamlit shell.

### Tab structure

```text
Querying / Exploring
  Foundation models     # Person 1: existing CLAP/MERT querying and grid
  Handcrafted           # Person 2: measured features and query/result fingerprints
  Spectrogram           # Person 3: placeholder, collaborator implementation
Embedding Atlas         # CLAP / Handcrafted selector; UMAP and t-SNE
Embedding EDA           # Placeholder for later embedding analysis
```

- The existing querying/exploring UI belongs only in the Foundation models subtab.
- Person 2 implements `music_genome/ui/handcrafted.py`; Person 3 implements `music_genome/ui/spectrogram.py`. Both export `render(explorer, dataset_status)`. Replace the placeholder body with the actual prong; do not add a second application shell.
- Keep prong-specific controls/state namespaced. Reuse the common catalog, stable IDs, ordering/placement, query-reference preview and audio helpers. All ordering methods within a prong must follow the same cohesive function pipeline.
- Person 3 must use the spectrogram itself as its thumbnail. Person 1 uses square metadata thumbnails. Empty placeholders must remain visibly unavailable rather than returning fabricated features or results.
- Hidden tabs must not run inference or expensive projections. Switching views stops hidden playback while retaining the active query data.

### Representation explorer in Embedding Atlas

- Use Apple's official [Embedding Atlas Streamlit component](https://apple.github.io/embedding-atlas/streamlit.html), not a replacement plotting library.
- Offer a representation selector for CLAP audio embeddings and Handcrafted descriptors. Read the existing ID-aligned feature stores; never generate text embeddings from metadata to stand in for the audio vectors. Handcrafted maps reuse the frozen corpus preprocessing.
- Offer UMAP and t-SNE for either representation over the same usable reference IDs, with deterministic seeds, recorded settings and dependency versions. Cache each layout by source-vector identity, corpus fingerprint and projection configuration.
- On clicking a dot, show the correct square metadata thumbnail and an audio play/pause option through Atlas's native detail renderers. Resolve media by stable track ID and load it on demand rather than embedding the entire audio corpus into the page.
- Pan/zoom and selection operate in the map. Explain that 2D distances approximate the original space; retrieval continues to use the original representation and its declared metric. Handcrafted maps use Euclidean distance on standardised features, while its query tab keeps weighted calibrated group distance.
- The Atlas view is Streamlit-only in this phase. Do not add an Atlas implementation to Gradio or native Python now. Existing grid/query deliverables in those formats remain intact.
- Embedding EDA is a placeholder only; do not invent analyses or findings.

### Git collaboration

- All collaborators must work on feature branches, never directly on `main`.
- Suggested branches: `feature/person-1-foundation`, `feature/person-2-handcrafted`, `feature/person-3-spectrogram`; use a separate branch for shared-shell or Atlas work.
- Start from the latest agreed base, keep changes in the owned view/feature modules, and open a pull request for review and integration. Avoid unrelated edits to another collaborator's subtab or the shared shell.
- Keep raw audio, model weights, generated projections/caches and virtual environments out of Git. Commit code, tests, dependency declarations and short feature documentation.
- Retain individual contribution history and the assignment's individual reports/submissions. Shared infrastructure does not replace each person's methodological work.
- See [COLLABORATOR_NOTES.md](COLLABORATOR_NOTES.md) for the exact module contract and branch instructions.

### Local job control

Stop the current Streamlit processes during this reorganization. `python scripts/stop_streamlit.py` stops Streamlit servers without terminating unrelated Python tasks. Validation may start a temporary local server; stop it again after checks so no Streamlit jobs remain running by default.

### Query fingerprints and concise UI

- Display the Handcrafted query fingerprint beside its reference preview for both library songs and uploads. Keep it separate from the selected-result fingerprint, using the same frozen preprocessing and colour scale.
- Use the full 7,988-song reference catalog. Preserve all 8,000 downloaded originals and the existing exclusion inventory. Handcrafted extraction is resumable and parallel; scripts default to the full catalog and provide validation.
- Keep names, counts, metadata and controls visible. Put explanatory paragraphs, fingerprint legends, metric details and control guides in tooltips or collapsed help.

### Readmes and default Atlas colours

Use `README.md` as the shared project guide, `README_PERSON_1.md` for foundation/shared work, `README_PERSON_2.md` for the exact handcrafted representation structure, and `CONTRIBUTIONS.md` for file attribution including shared-file extensions. Preserve each collaborator's original commit history when integrating branches. Atlas defaults to colouring points by the supplied top-level genre in every representation and projection; keep the complete genre list as metadata.

### Spectrogram query picture and tensor descriptors

In the Spectrogram subtab, show the active library/upload query's spectrogram beside its reference controls, retaining it when a result is selected. Offer direct spectrogram-intensity pixels and corpus-fitted PCA beside HOG/LBP. PCA should reduce the complete canonical numerical tensor to a one-dimensional feature vector retaining at least 95% of reference variance; use the same frozen mean/basis for queries. This PCA is a retrieval representation, separate from 2D Atlas layout. Document Person 3's representations and file contributions in `README_PERSON_3.md` and the shared project README.

### Panel workspace and complete representation Atlas

Place Spectrogram first under Querying / Exploring. Use a shared full-width explorer with independent Collection, Grid layout and Layout experiments panels, including the same raster/Hilbert/zigzag/spiral functions in every prong. Support browser fullscreen with usable controls and dropdowns. Query input panels and query pictures/fingerprints can collapse while retaining the active query and reference player.

Spectrogram grid thumbnails contain only the spectrogram; name/artist and play/pause/stop appear as a hover or keyboard-focus overlay, with touch access retained. Atlas includes MERT and all twelve spectrogram feature spaces alongside CLAP and Handcrafted, using the same source/projection/media pipeline, automatic genre colours and correct transform thumbnails. Preserve downloaded data and existing feature caches while preparing new local projection caches.

### Analysis workspace

Rename Embedding EDA to Analysis and provide lazy CLAP, MERT, Representation comparison and Handcrafted ablation subtabs. Foundation studies include original-space geometry, exact full-catalog genre neighbours and hubness, a fixed artist-disjoint genre probe, and CLAP-only English text/audio correspondence with explicit prompt templates and qualitative listening examples. Add concise metric/scope help to every analysis section. Separate study folders own pure computation and UI; retain already modular spectrogram studies and compatibility imports for existing work. Remove the fullscreen button while retaining the panel workspace.

### Foundation analysis refinement

Nest CLAP/MERT within Foundation models in Analysis, with representation comparison last. Remove the MERT language tab; add explicit axes and technical, accessible metric help explaining the question, computation, interpretation and scope. Extend CLAP with controlled attribute contrasts, negation/composition stress tests and text-direction retrieval. Both models support a paired mean-centering study and listening bridges along interpolated vectors. Preserve source audio and distinguish retrieved/crossfaded playback from embedding decoding or new synthesis.
