# Representation explorer

The **Embedding Atlas** tab uses [Apple's official Streamlit component](https://apple.github.io/embedding-atlas/streamlit.html). Choose **CLAP** or **Handcrafted**, then **UMAP** or **t-SNE**. Every prepared map covers the same 7,988 usable reference songs. Clicking a dot pins its square metadata thumbnail and Play/Pause controls. Points are coloured automatically by the source top-level genre (eight FMA categories); all supplied genre tags remain in the point metadata. Pan, zoom, search and colour controls remain available inside Atlas.

The main UI shows controls and a compact song/feature count. Projection details live in collapsed settings; other explanations use tooltips or collapsed help. No generated topic labels are drawn on the map. Genre colour is the default in both representations and both projections, and does not use inferred genre predictions.

## Prepare and run

```bash
.venv/bin/python scripts/handcrafted.py extract --workers 4
.venv/bin/python scripts/handcrafted.py validate
.venv/bin/python scripts/prepare_atlas.py --representations CLAP Handcrafted
.venv/bin/python scripts/fma.py serve
```

Open http://127.0.0.1:8502 → Embedding Atlas. Both models' default layouts are cached locally. `prepare_atlas.py` defaults to both representations and methods; use `--representations CLAP` or `--methods UMAP` for a subset. The UI exposes seed, neighbors/minimum distance and perplexity under Projection settings. New configurations require an explicit computation.

| Representation | Reference input | Map metric | UMAP time | t-SNE time |
| --- | --- | --- | --- | --- |
| CLAP | Existing 512-dimensional audio vectors | Cosine | 88.38 s | 18.40 s |
| Handcrafted | Existing 115 frozen standardised descriptors | Euclidean | 26.69 s | 15.41 s |

These are local single-run measurements, excluding feature extraction. Two-dimensional distances approximate the source space. The Handcrafted query subtab continues to use its weighted calibrated group distance; query weights do not change its Atlas map. No second scaler or metadata embedding is fitted for Atlas.

## Shared modules

- `atlas_sources.py`: loads validated reference features with ID alignment. Handcrafted source identity includes preprocessing, feature order and settings.
- `projections.py`: one UMAP/t-SNE pipeline for both representations; caches carry model, exact vector hash, manifest fingerprint, metric, seed, parameters and dependency versions. CLAP and Handcrafted cache namespaces are separate.
- `atlas_media.py`: loopback-only, catalog-ID-bound thumbnail/audio routes, lazy PNG generation and bounded MP3 byte-range streaming. Audio is not packed into the dataframe.
- `ui/atlas.py`: thin controls and the official component. Inactive tabs do not perform projection work.
- `scripts/check_atlas.py`: browser checks for both representations and projections, clicked-point media IDs, play/pause/resume and tab transitions.

The tested component stays pinned to `embedding-atlas==0.20.0` for compatibility with Transformers 4 and the existing UI stack. Native image/audio renderers provide the point card. WebGL is used where WebGPU is unavailable. The local media service is owned by the Streamlit process; remote hosting would require same-origin media routing.

Atlas remains Streamlit-only. Future representations must extend the common source loader and projection pipeline, rather than duplicating the map or media service. See [collaborator instructions](../COLLABORATOR_NOTES.md).
