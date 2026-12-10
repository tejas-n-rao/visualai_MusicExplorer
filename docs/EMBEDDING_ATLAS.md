# Representation explorer

The **Embedding Atlas** tab uses [Apple's official Streamlit component](https://apple.github.io/embedding-atlas/streamlit.html). Choose **CLAP**, **MERT**, **Handcrafted** or any of the twelve **STFT/Mel/CQT × HOG/LBP/pixels/PCA** spaces, then **UMAP** or **t-SNE**. Foundation/handcrafted maps cover 7,988 songs; spectrogram maps cover the 7,987 valid image rows. Clicking a dot pins a square thumbnail and Play/Pause controls. Spectrogram maps use the selected transform's image-only thumbnail; the other spaces use metadata cards. Points start coloured by the source top-level genre, retaining all genre tags in their metadata. Pan, zoom, search and colour controls remain available inside Atlas.

The main UI shows controls and a compact song/feature count. Projection details live in collapsed settings; other explanations use tooltips or collapsed help. No generated topic labels are drawn on the map. Genre colour is the default in every representation and both projections, and does not use inferred genre predictions.

Point previews use translucent thumbnails and card surfaces while keeping text and playback controls opaque. Extra padding separates the card from the selected dot and shifts it slightly right. Atlas measures this padding, retaining its own above/below placement and edge clamping. The shared styling is in `music_genome/atlas_assets/preview.css`; `atlas_component.py` passes it into the pinned official component's shadow root through its stylesheet prop. The installed package and original thumbnail images remain unchanged.

## Prepare and run

```bash
.venv/bin/python scripts/handcrafted.py extract --workers 4
.venv/bin/python scripts/handcrafted.py validate
.venv/bin/python scripts/fma.py spectro-extract --workers 4
MUSIC_GENOME_DATA=data/fma_small MUSIC_GENOME_CACHE=cache/fma_small .venv/bin/python scripts/prepare_atlas.py
.venv/bin/python scripts/fma.py serve
```

Open http://127.0.0.1:8502 → Embedding Atlas. All fifteen representations have local default UMAP/t-SNE caches. `prepare_atlas.py` defaults to every registered representation and both methods; use `--representations MERT stft_pca` or `--methods UMAP` for a subset. Use the same data/cache environment as the FMA runner when preparing maps. The UI exposes seed, neighbors/minimum distance and perplexity under Projection settings. New configurations require an explicit computation.

| Representation | Reference input | Map metric | UMAP time | t-SNE time |
| --- | --- | --- | --- | --- |
| CLAP | Existing 512-dimensional audio vectors | Cosine | 88.38 s | 18.40 s |
| Handcrafted | Existing 115 frozen standardised descriptors | Euclidean | 26.69 s | 15.41 s |

These are local single-run measurements, excluding feature extraction. Two-dimensional distances approximate the source space. The Handcrafted query subtab continues to use its weighted calibrated group distance; query weights do not change its Atlas map. No second scaler or metadata embedding is fitted for Atlas.

## Shared modules

- `atlas_sources.py`: loads validated reference features with ID alignment. Handcrafted source identity includes preprocessing, feature order and settings.
- `projections.py`: one UMAP/t-SNE pipeline for every representation; caches carry model, exact vector hash, manifest fingerprint, metric, seed, parameters and dependency versions. Every space has a separate cache namespace; spectrogram identity includes its descriptor configuration and PCA model checksum when fitted.
- `atlas_media.py`: loopback-only, catalog-ID-bound thumbnail/audio routes, lazy PNG generation and bounded MP3 byte-range streaming. Audio is not packed into the dataframe. A thumbnail callback reuses the spectrogram renderer; one server per transform serves all its descriptor spaces.
- `ui/atlas.py`: thin controls and the official component. Inactive tabs do not perform projection work.
- `scripts/check_atlas.py`: browser checks for selectable representations and both projections, clicked-point media IDs, play/pause/resume and tab transitions.

The tested component stays pinned to `embedding-atlas==0.20.0` for compatibility with Transformers 4 and the existing UI stack. Native image/audio renderers provide the point card. WebGL is used where WebGPU is unavailable. The local media service is owned by the Streamlit process; remote hosting would require same-origin media routing.

Atlas remains Streamlit-only. Future representations must extend the common source loader and projection pipeline, rather than duplicating the map or media service. See [collaborator instructions](../COLLABORATOR_NOTES.md).

MERT uses 768-dimensional frozen reference vectors and cosine geometry. Spectrogram maps use each cached unit-vector descriptor with cosine geometry. The fitted descriptor PCA remains separate from the Atlas 2D layout: no query or map operation refits that descriptor model. The original timing table above describes earlier CLAP/Handcrafted preparation only.
