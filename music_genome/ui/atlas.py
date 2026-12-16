"""Apple Embedding Atlas over selectable reference representations."""
import pandas as pd
import streamlit as st

from ..atlas_media import start_media_server
from ..atlas_sources import REPRESENTATIONS, load_representation, representation_label
from ..projections import compute_projection, load_projection, projection_path, projection_spec
from ..spectro import store as spectrograms
from ..spectro.display import card_renderer
from ..settings import AUDIO_ENABLED


@st.cache_resource
def representation_source(name, tracks):
    tracks, matrix, config = load_representation(name, tracks)
    matrix.flags.writeable = False
    return tracks, matrix, config


@st.cache_resource
def media_server(tracks, transform=None):
    """Share one metadata server and one per transform; fetch pictures only on demand."""
    if transform:
        images = spectrograms.load_images(transform, tracks)
        return start_media_server(tuple(track for track in tracks if track.track_id in images),
                                  thumbnail=card_renderer(transform, images))
    return start_media_server(tracks)


def atlas_frame(tracks, xy, base_url):
    """URLs load only when Atlas renders a point's thumbnail or audio control."""
    if xy.shape != (len(tracks), 2):
        raise ValueError("Atlas coordinates must match the catalog IDs.")
    rows = []
    for index, (track, point) in enumerate(zip(tracks, xy)):
        # The FMA adapter puts the source's top-level genre first.
        genre = track.genre_tags[0] if track.genre_tags else "Unknown"
        tags = ", ".join(track.genre_tags or ())
        rows.append({"__row_index__": index, "track_id": track.track_id, "title": track.label,
                     "artist": track.artist, "genre": genre, "genre_tags": tags,
                     "description": f"{track.label} · {track.artist} · {tags} · {track.track_id}",
                     "thumbnail": f"{base_url}/thumbnail/{track.track_id}",
                     "audio": f"{base_url}/audio/{track.track_id}", "x": float(point[0]), "y": float(point[1])})
    frame = pd.DataFrame(rows)
    return frame if AUDIO_ENABLED else frame.drop(columns="audio")


def atlas_state(styles):
    """Start every representation/map with genre colours and the normal Atlas views."""
    return {"columnStyles": styles, "charts": {
        "1": {"type": "embedding", "title": "Embedding", "pointSize": 3,
              "data": {"x": "x", "y": "y", "text": "description", "category": "genre"}},
        "2": {"type": "predicates", "title": "Filters"},
        "3": {"type": "instances", "title": "Songs"},
        "4": {"type": "count-plot", "title": "Genre", "data": {"field": "genre"}},
    }}


def render(explorer):
    from ..atlas_component import embedding_atlas

    st.caption("Every dot is a song, coloured by genre. Dots that sit close together sound alike to the chosen method. "
               "Click a dot to see the song.")
    # Every representation uses the same map, cache and point-media pipeline.
    source_control, method_control = st.columns(2, vertical_alignment="bottom")
    name = source_control.selectbox("Representation", REPRESENTATIONS, format_func=representation_label,
                                   key="atlas_representation")
    method = method_control.radio("Projection", ["UMAP", "t-SNE"], horizontal=True, key="atlas_method",
                                  help="Two ways to flatten many measurements onto a 2D map. Distances are approximate in both.")
    with st.expander("Customise"):
        with st.form("atlas_settings"):
            seed = st.number_input("Projection seed", value=42, min_value=0, step=1)
            neighbors, min_dist, perplexity = 15, .1, 30
            if method == "UMAP":
                neighbors = st.slider("Neighbors", 5, 50, 15)
                min_dist = st.slider("Minimum distance", 0., 1., .1, step=.05)
            else:
                perplexity = st.slider("Perplexity", 5, 80, 30)
            recompute = st.form_submit_button("Apply projection settings")
        st.caption("CLAP, MERT and spectrograms: cosine. Handcrafted: Euclidean on the frozen standardised features. "
                   "Query weights apply in Handcrafted search. Two-dimensional distances are approximate.")
    # Reuse validated reference features and matching coordinate caches.
    catalog = tuple(explorer.tracks)
    try:
        tracks, matrix, config = representation_source(name, catalog)
        spec = projection_spec(tracks, matrix, config, method, seed, neighbors, min_dist, perplexity)
        path = projection_path(spec)
        if not path.exists() and not recompute:
            if not st.button(f"Compute {method} projection", key="compute_atlas"):
                st.info("This map has not been made yet. Press the button to create it once; it is saved for next time.")
                return
        if not path.exists():
            with st.spinner(f"Computing {name} {method}…"):
                xy = compute_projection(tracks, matrix, spec)
        else:
            xy = load_projection(path, tracks, spec)
        transform = spectrograms.split(name)[0] if name in spectrograms.REPRESENTATIONS else None
        server = media_server(catalog, transform)
    except (ValueError, OSError) as exc:
        st.error(str(exc))
        return
    # Native detail renderers fetch only the selected recording.
    frame = atlas_frame(tracks, xy, f"http://127.0.0.1:{server.server_port}")
    styles = {"thumbnail": {"renderer": "image", "display": "full", "options": {"size": 176}},
              "audio": {"renderer": "audio", "display": "full"},
              "title": {"display": "hidden"}, "artist": {"display": "hidden"},
              "description": {"display": "hidden"}, "x": {"display": "hidden"}, "y": {"display": "hidden"},
              "__row_index__": {"display": "hidden"}}
    if not AUDIO_ENABLED:
        styles.pop("audio")
    st.caption(f"{len(frame):,} songs · {matrix.shape[1]} features")
    # Empty labels work with the pinned component version.
    embedding_atlas(frame, x="x", y="y", text="description", labels=[],
                    show_table=False, show_charts=False, point_size=3,
                    initial_state=atlas_state(styles), key=f"atlas_{path.stem}_genre")
