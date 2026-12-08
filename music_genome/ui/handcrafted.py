"""Person 2 (Aryan): handcrafted-descriptor querying view.

Owns its own state ("hc_" prefix) and calls only music_genome.handcrafted plus the shared, unmodified
helpers: filter_tracks/ordered_ids (via handcrafted.collection), render_grid, render_canvas,
render_query_preview, Explorer.song_choices/audio_query/tag_choices and grid_png.
"""
import math
import tempfile
from pathlib import Path

import streamlit as st

from music_genome import handcrafted as hc
from music_genome.exports import grid_png
from music_genome.grid import render_grid
from music_genome.settings import LAYOUTS, ORDERS
from music_genome.tile_player import render_canvas, render_query_preview

GROUP_HELP = {"rhythm": "tempo, onsets, tempogram", "harmony": "chroma, tonnetz", "timbre": "MFCCs, spectral shape",
              "dynamics": "RMS level", "texture": "spectral contrast, zero crossings", "repetition": "chroma lag similarity"}
DEFAULTS = {"order": "Original", "layout": "Raster", "seed": 42, "columns": 4, "page": 1, "page_size": 16, "k": 8,
            "metadata_filter": "", "tag_group": "Genre", "tag": "", "selected_id": None, "query": None,
            "weights": {g: 1.0 for g in hc.GROUPS}, "attribute_ranges": {}}


def render(explorer, dataset_status):
    """Person 2 entry point."""
    st.subheader("Handcrafted representations")
    try:
        if st.session_state.get("hc_store_for") is not explorer:
            st.session_state.hc_store, st.session_state.hc_store_for = hc.HandcraftedStore(explorer.tracks), explorer
        store = st.session_state.hc_store
    except ValueError as exc:
        st.info(f"{exc}\n\nThen restart the app.")
        return
    state = {**DEFAULTS, **st.session_state.get("hc_view", {})}
    st.session_state.hc_view = state
    st.session_state.setdefault("hc_order", state["order"])

    def set_query(kind, value):
        """Run the weighted search now so errors surface at the input, then switch to similarity order."""
        view = st.session_state.hc_view
        query = {"kind": kind, "value": value}
        store.cached_search(query, view["weights"])
        view.update(query=query, order="Similarity", page=1)
        if kind == "example":
            view["selected_id"] = value
        st.session_state.hc_order = "Similarity"

    def select_tile(track_id):
        st.session_state.hc_view["selected_id"] = track_id

    # Query inputs above the grid: library song or uploaded audio.
    with st.container(border=True, key="hc_search_bar"):
        st.markdown("### Find music by measured characteristics")
        mode = st.radio("Search method", ["Library song", "Audio file"], horizontal=True, key="hc_mode",
                        label_visibility="collapsed")
        try:
            if mode == "Library song":
                with st.form("hc_library", border=False):
                    field, action = st.columns([5, 1], vertical_alignment="bottom")
                    labels = {track_id: label for label, track_id in explorer.song_choices()}
                    song_id = field.selectbox("Choose a library song", list(labels), index=None,
                                              format_func=labels.get, key="hc_song",
                                              placeholder="Search by song, artist or track ID")
                    if action.form_submit_button("Find similar", type="primary", width="stretch"):
                        resolved = explorer.audio_query("Library song", song_id=song_id)
                        set_query(resolved["kind"], resolved["value"])
            else:
                with st.form("hc_audio", border=False):
                    upload = st.file_uploader("Upload an audio clip (first 30 s analysed)",
                                              type=["wav", "mp3", "flac", "ogg"], key="hc_upload")
                    if st.form_submit_button("Find similar", type="primary"):
                        if upload is None or upload.size > 50 * 1024**2:
                            raise ValueError("Choose an audio file under 50 MB.")
                        folder = st.session_state.setdefault("_hc_uploads", tempfile.TemporaryDirectory(prefix="hc-query-"))
                        for old in Path(folder.name).iterdir():
                            old.unlink()
                        target = Path(folder.name) / f"query{Path(upload.name).suffix}"
                        target.write_bytes(upload.getvalue())
                        with st.spinner("Measuring the uploaded audio…"):
                            set_query("audio", str(target))
        except (ValueError, OSError, RuntimeError) as exc:
            st.error(str(exc))
        try:
            render_query_preview(explorer, state, key="hc_query_preview")
        except (ValueError, OSError, RuntimeError) as exc:
            st.info(f"Query preview unavailable: {exc}")

    # Sidebar: group weights, attribute ranges, metadata filter and grid layout.
    with st.sidebar:
        st.header("Handcrafted controls")
        with st.form("hc_weights_form"):
            st.caption("Group weights (0 = ignore that group). Applied on Apply.")
            proposed = {g: st.slider(f"{g.title()} — {GROUP_HELP[g]}", 0.0, 3.0, float(state["weights"][g]), 0.25,
                                     key=f"hc_w_{g}") for g in hc.GROUPS}
            if st.form_submit_button("Apply weights", width="stretch"):
                if sum(proposed.values()) <= 0:
                    st.error("At least one weight must be above zero.")
                else:
                    state["weights"] = proposed
        total = sum(state["weights"].values())
        st.caption("Effective: " + ", ".join(f"{g} {w / total:.0%}" for g, w in state["weights"].items()))
        with st.expander("Attribute ranges (raw values)", expanded=bool(state["attribute_ranges"])):
            ranges = {}
            for label, name in hc.ATTRIBUTES.items():
                column = store.raw[:, hc.FEATURE_NAMES.index(name)]
                valid = column[~(column != column)]
                low, high = float(valid.min()), float(valid.max())
                if st.checkbox(label, value=label in state["attribute_ranges"], key=f"hc_use_{name}") and high > low:
                    current = state["attribute_ranges"].get(label, (low, high))
                    ranges[label] = st.slider(f"{label} range", low, high, tuple(map(float, current)), key=f"hc_r_{name}")
            if ranges != state["attribute_ranges"]:
                state["attribute_ranges"], state["page"] = ranges, 1
            st.caption("Tracks with a missing value never match a range.")
        state["metadata_filter"] = st.text_input("Filter metadata", value=state["metadata_filter"], key="hc_filter",
                                                 placeholder="Artist, title or tags")
        tags = {value: label for label, value in explorer.tag_choices("Genre")}
        state["tag"] = st.selectbox("Genre", list(tags), format_func=tags.get, key="hc_tag",
                                    index=list(tags).index(state["tag"]) if state["tag"] in tags else 0)
        with st.expander("Grid layout", expanded=True):
            orders = ORDERS if state["query"] else [o for o in ORDERS if o != "Similarity"]
            if st.session_state.hc_order not in orders:
                st.session_state.hc_order = "Original"
            state["order"] = st.selectbox("Track ordering", orders, key="hc_order")
            state["layout"] = st.selectbox("Grid traversal", LAYOUTS, index=LAYOUTS.index(state["layout"]), key="hc_layout")
            state["k"] = st.select_slider("Matches", [8, 16, 32, 64], value=state["k"], key="hc_k")
            state["page_size"] = st.select_slider("Tracks per page", [8, 16, 32, 64], value=state["page_size"], key="hc_page_size")
            state["seed"] = st.number_input("Random seed", value=int(state["seed"]), step=1, key="hc_seed")
        if st.button("Reset query and filters", width="stretch", key="hc_reset"):
            st.session_state.pop("hc_view", None)
            st.rerun()

    # One ordering + one shared renderer for every layout.
    try:
        ids, matches, parts = hc.collection(explorer.tracks, store, state)
        pages = max(1, math.ceil(len(ids) / state["page_size"]))
        state["page"] = max(1, min(int(state["page"]), pages))
        grid = render_grid(explorer.tracks, ids, int(state["columns"]), state["layout"], state["page"],
                           page_size=int(state["page_size"]), selected_id=state["selected_id"], matches=matches,
                           show_scores=False, tile_controls=True)
    except (ValueError, OSError, RuntimeError) as exc:
        st.error(str(exc))
        return

    def change_page(step):
        view = st.session_state.hc_view
        view["page"] = max(1, min(int(view["page"]) + step, pages))

    collection, side = st.columns([3, 1], gap="large")
    with collection:
        previous, count, following = st.columns([1, 3, 1], vertical_alignment="center")
        previous.button("← Previous", disabled=grid.page <= 1, on_click=change_page, args=(-1,), key="hc_prev", width="stretch")
        note = " · filter-only result (stable ID order)" if state["attribute_ranges"] and not state["query"] else ""
        count.caption(f"{grid.total:,} tracks · page {grid.page} of {grid.pages}{note}")
        following.button("Next →", disabled=grid.page >= grid.pages, on_click=change_page, args=(1,), key="hc_next", width="stretch")
        render_canvas(grid, explorer, state, "hc_grid", on_select=select_tile)
        if not grid.total:
            st.info("No tracks match these filters or ranges.")
        selected = state["selected_id"]
        if selected in store.row:
            z, raw, missing = store.fingerprint(selected)
            st.image(hc.fingerprint_image(z, missing), caption=f"Feature fingerprint of {explorer.lookup[selected].label}: "
                     "blue = below corpus average, red = above (±3 sd), grey = imputed", width="stretch")
        with st.expander("Download this view"):
            a, b = st.columns(2)
            a.download_button("Results CSV", hc.results_csv(explorer.lookup, ids, matches, state),
                              "handcrafted_results.csv", mime="text/csv", key="hc_csv")
            b.download_button("Grid PNG", grid_png(grid), "handcrafted_page.png", mime="image/png", key="hc_png")

    with side:
        st.subheader("Similarity")
        st.caption("Weighted group distance · lower = more similar · not a probability")
        if matches:
            st.dataframe([{"Song": explorer.lookup[i].label, "Distance": d} for i, d in matches], hide_index=True,
                         height=min(350, 36 * (len(matches) + 1)),
                         column_config={"Distance": st.column_config.NumberColumn(format="%.3f")})
        st.divider()
        if selected in explorer.lookup:
            track = explorer.lookup[selected]
            st.markdown(f"**{track.label}**")
            st.caption(f"{track.artist or 'Artist unavailable'} · {', '.join(track.genre_tags or ()) or 'no genre'}")
            if st.button("Find similar to this", key="hc_find_selected", width="stretch"):
                set_query("example", selected)
                st.rerun()
            if selected in parts:
                st.caption("Distance by group (weighted; sums to the total)")
                st.dataframe([{"Group": g, "Contribution": parts[selected][g]} for g in hc.GROUPS], hide_index=True,
                             column_config={"Contribution": st.column_config.NumberColumn(format="%.3f")})
            if selected in store.row:
                _, raw, missing = store.fingerprint(selected)
                with st.expander("Measured values"):
                    shown = [n for n in hc.FEATURE_NAMES if not any(s in n for s in ("mfcc", "chroma", "tonnetz", "contrast", "tempogram"))]
                    st.dataframe([{"Descriptor": n, "Value": None if missing[hc.FEATURE_NAMES.index(n)] else
                                   float(raw[hc.FEATURE_NAMES.index(n)]), "Unit": hc.unit_of(n)} for n in shown], hide_index=True)
        else:
            st.caption("Select a tile to inspect, listen and see its fingerprint.")
