"""Foundation-model querying view."""
import tempfile
from pathlib import Path

import streamlit as st

from music_genome.explorer import initial_state
from music_genome.exports import collection_csv, grid_png
from music_genome.settings import LAYOUTS, MODELS, ORDERS, TAG_GROUPS
from music_genome.tile_player import render_canvas, render_query_preview


def render(explorer, dataset_status):
    """Person 1 entry point; preserve shared query, grid and playback adapters."""
    downloaded = dataset_status.get("downloaded_tracks", len(explorer.tracks))
    # Retain query state, including when upgrading an already-open session.
    state = {**initial_state(), **st.session_state.get("view", {})}
    state.update(show_scores=False, tile_controls=True)
    st.session_state.view = state
    for key, field in [("ui_model", "model"), ("ui_order", "order"), ("ui_seed", "seed")]:
        st.session_state.setdefault(key, state[field])


    def set_query(kind, value):
        """Search actions share the same controller and reference feature caches."""
        if not value:
            raise ValueError("Enter a description, choose a song or upload an audio file.")
        view = st.session_state.view
        query = {"kind": kind, "value": value}
        explorer.retrieve(view["model"], query)
        view.update(query=query, order="Similarity", page=1)
        if kind != "audio" and "_query_uploads" in st.session_state:
            st.session_state.pop("_query_uploads").cleanup()
        if kind == "example":
            view["selected_id"] = value
        st.session_state.ui_order = "Similarity"


    def select_tile(track_id):
        """Inspect a result while retaining the active query reference."""
        st.session_state.view["selected_id"] = track_id


    def change_model():
        view = st.session_state.view
        view["model"] = st.session_state.ui_model
        if view["model"] == "MERT" and (view["query"] or {}).get("kind") == "text":
            view.update(query=None, order="Original", page=1)
            st.session_state.ui_order = "Original"


    def change_page(step):
        st.session_state.view = explorer.move_page(st.session_state.view, step)


    def shuffle():
        view = explorer.reshuffle(st.session_state.view)
        st.session_state.view = view
        st.session_state.ui_order, st.session_state.ui_seed = view["order"], view["seed"]


    def query_selected():
        set_query("example", st.session_state.view["selected_id"])


    # Restore the active query input after returning from another tab.
    query = state.get("query") or {}
    if query.get("kind") == "example":
        st.session_state.setdefault("library_song", query["value"])
    elif query.get("kind") == "text":
        st.session_state.setdefault("description_input", query["value"])

    # The main query inputs are above the collection, not buried in the sidebar.
    with st.container(border=True, key="search_bar"):
        heading, model_column, k_column = st.columns([4, 1, 1])
        heading.markdown("### Find music")
        with model_column:
            state["model"] = st.selectbox("Embedding model", list(MODELS), index=0,
                                           key="ui_model", on_change=change_model)
        with k_column:
            state["k"] = st.selectbox("Matches", [8, 16, 32, 64], index=[8, 16, 32, 64].index(state["k"]), key="match_count")
        modes = ["Description", "Library song", "Audio file"] if state["model"] == "CLAP" else ["Library song", "Audio file"]
        if st.session_state.get("search_mode") not in modes:
            st.session_state.search_mode = state.get("search_mode", modes[0]) if state.get("search_mode") in modes else modes[0]
        mode = st.radio("Search method", modes, index=None, horizontal=True, key="search_mode",
                        label_visibility="collapsed")
        state["search_mode"] = mode
        try:
            if mode == "Description":
                with st.form("description_search", border=False):
                    field, action = st.columns([5, 1], vertical_alignment="bottom")
                    description = field.text_input("Describe the music", placeholder="Slow instrumental jazz with piano",
                                                    key="description_input")
                    submitted = action.form_submit_button("Search music", type="primary", width="stretch")
                if submitted:
                    with st.spinner("Finding music…"):
                        set_query("text", description.strip())
            elif mode == "Library song":
                with st.form("library_search", border=False):
                    field, action = st.columns([5, 1], vertical_alignment="bottom")
                    labels = {track_id: label for label, track_id in explorer.song_choices()}
                    song_id = field.selectbox("Choose a library song", list(labels), index=None,
                                              format_func=labels.get, key="library_song",
                                              placeholder="Search by song, artist or track ID")
                    submitted = action.form_submit_button("Find similar", type="primary", width="stretch")
                if submitted:
                    resolved = explorer.audio_query("Library song", song_id=song_id)
                    set_query(resolved["kind"], resolved["value"])
            else:
                with st.form("audio_search", border=False):
                    upload = st.file_uploader("Upload an audio clip", type=["wav", "mp3", "flac", "ogg"])
                    submitted = st.form_submit_button("Find similar", type="primary")
                if submitted:
                    if upload is None or upload.size > 25 * 1024**2:
                        raise ValueError("Choose an audio file under 25 MB.")
                    if "_query_uploads" not in st.session_state:
                        st.session_state._query_uploads = tempfile.TemporaryDirectory(prefix="music-query-")
                    with tempfile.NamedTemporaryFile(suffix=Path(upload.name).suffix, delete=False,
                                                     dir=st.session_state._query_uploads.name) as target:
                        target.write(upload.getvalue())
                        resolved = explorer.audio_query("Audio file", audio_path=target.name)
                    try:
                        with st.spinner("Finding similar music…"):
                            set_query(resolved["kind"], resolved["value"])
                    except (ValueError, OSError, RuntimeError):
                        Path(target.name).unlink(missing_ok=True)
                        raise
                    for previous in Path(st.session_state._query_uploads.name).iterdir():
                        if str(previous) != target.name:
                            previous.unlink()
        except (ValueError, OSError, RuntimeError) as exc:
            st.error(str(exc))
        try:
            render_query_preview(explorer, state)
        except (ValueError, OSError, RuntimeError) as exc:
            st.info(f"Query preview unavailable: {exc}")

    # Keep collection tools compact; experiments remain available on demand.
    with st.sidebar:
        st.header("Collection")
        if dataset_status.get("excluded_tracks"):
            with st.expander("Dataset status"):
                st.caption(f"{downloaded:,} originals downloaded; {dataset_status['excluded_tracks']} excluded from this catalog.")
                # Show useful reasons without internal decoder paths or tracebacks.
                exclusions = [{"Track": row["track_id"], "Reason": "Licence unavailable" if "licence" in row["error"] else (
                    "Silent audio" if "silent" in row["error"] else "Audio could not be decoded")}
                    for row in dataset_status["exclusions"]]
                st.dataframe(exclusions, hide_index=True, width="stretch")
        old_filter = (state["metadata_filter"], state["tag_group"], state["tag"], state["page_size"])
        state["metadata_filter"] = st.text_input("Filter metadata", value=state["metadata_filter"], placeholder="Artist, title or tags",
                                                key="foundation_filter_metadata")
        available_groups = [group for group, field in TAG_GROUPS.items()
                            if any(getattr(track, field) for track in explorer.tracks)]
        groups = available_groups or ["Genre"]
        group = st.selectbox("Tag group", groups, index=groups.index(state["tag_group"]) if state["tag_group"] in groups else 0)
        tags = {value: label for label, value in explorer.tag_choices(group)}
        state["tag_group"] = group
        state["tag"] = st.selectbox("Tag", list(tags), format_func=tags.get, key=f"tag_{group}",
                                   index=list(tags).index(state["tag"]) if state["tag"] in tags else 0)
        with st.expander("Grid layout", expanded=True):
            orders = ORDERS if state["query"] else [order for order in ORDERS if order != "Similarity"]
            if st.session_state.ui_order not in orders:
                st.session_state.ui_order = "Original"
            state["order"] = st.selectbox("Track ordering", orders, index=0, key="ui_order")
            state["layout"] = st.selectbox("Grid traversal", LAYOUTS, index=LAYOUTS.index(state["layout"]))
            state["columns"] = st.slider("Columns", 2, 6, int(state["columns"]))
            state["page_size"] = st.select_slider("Tracks per page", options=[8, 16, 32, 64], value=state["page_size"])
            st.button("Shuffle again", on_click=shuffle, width="stretch")
        with st.expander("Layout experiments"):
            state["compare"] = st.checkbox("Compare layouts", value=state["compare"])
            state["compare_layout"] = st.selectbox("Second traversal", LAYOUTS, index=LAYOUTS.index(state["compare_layout"]))
            state["show_path"] = st.checkbox("Show numbered scan path", value=state["show_path"])
            state["seed"] = st.number_input("Random seed", value=None, step=1, key="ui_seed") or 0
        if old_filter != (state["metadata_filter"], state["tag_group"], state["tag"], state["page_size"]):
            state["page"] = 1
        if st.button("Reset collection", width="stretch"):
            st.session_state.clear()
            st.rerun()

    try:
        grid, _, details, _ = explorer.build(state)
        state["page"] = grid.page
        _, matches = explorer.collection(state)
    except (ValueError, OSError, RuntimeError) as exc:
        st.error(str(exc))
        st.stop()

    collection, side = st.columns([3, 1], gap="large")
    with collection:
        previous, count, following = st.columns([1, 3, 1], vertical_alignment="center")
        previous.button("← Previous", disabled=grid.page <= 1, on_click=change_page, args=(-1,), width="stretch")
        count.caption(f"{grid.total:,} tracks · {len(grid.cells)} on this page · Page {grid.page} of {grid.pages}")
        following.button("Next →", disabled=grid.page >= grid.pages, on_click=change_page, args=(1,), width="stretch")
        comparison = explorer.comparison(state)
        if comparison:
            first, second = st.columns(2)
            with first:
                st.caption(state["layout"])
                render_canvas(grid, explorer, state, "music_grid_primary", on_select=select_tile)
            with second:
                st.caption(state["compare_layout"])
                render_canvas(comparison, explorer, state, "music_grid_comparison", on_select=select_tile)
        else:
            render_canvas(grid, explorer, state, "music_grid_primary", on_select=select_tile)
        if not grid.total:
            st.info("No tracks match these filters.")
        with st.expander("Download this view"):
            csv_column, png_column = st.columns(2)
            csv_column.download_button("Results CSV", collection_csv(explorer, state), "music_genome_collection.csv",
                                        mime="text/csv", width="stretch")
            png_column.download_button("Grid PNG", grid_png(grid), "music_genome_page.png", mime="image/png", width="stretch")

    # Keep scores beside the canvas and reference controls beside the query inputs.
    with side, st.container(key="similarity_panel"):
        st.subheader("Similarity")
        st.caption(f"{state['model']} · cosine similarity")
        query = state["query"]
        if query:
            reference = explorer.lookup[query["value"]].label if query["kind"] == "example" else (
                query["value"] if query["kind"] == "text" else "Uploaded audio")
            st.caption(f"Query: {reference}")
        if matches:
            rows = [{"Song": explorer.lookup[track_id].label, "Cosine": score}
                    for track_id, score in matches]
            st.dataframe(rows, hide_index=True, width="stretch", height=min(350, 36 * (len(rows) + 1)),
                         column_config={"Song": st.column_config.TextColumn(width=115),
                                        "Cosine": st.column_config.NumberColumn(width=75, format="%.3f")})
            with st.expander("About these scores"):
                st.caption("Raw cosine scores are not confidence percentages; scales differ by model.")
                baseline = explorer.score_baseline(state["model"])
                if baseline:
                    st.write(f"Different library tracks: median cosine {baseline['median']:.3f}; "
                             f"5th–95th percentile {baseline['p05']:.3f}–{baseline['p95']:.3f}.")
                    st.caption(f"{baseline['sampled_pairs']:,} seeded pairs, across the full reference library. "
                               "This describes the embedding baseline, not semantic accuracy. Rankings use raw cosine.")
                if state["model"] == "MERT":
                    st.caption("These mean-pooled MERT features share a strong common direction, "
                               "which raises cosines even for different recordings.")
        elif query:
            st.caption("No matches within these filters.")
        st.divider()
        st.markdown("**Selected song**")
        if state["selected_id"] in explorer.lookup:
            track = explorer.lookup[state["selected_id"]]
            st.write(track.label)
            st.caption(track.artist or "Artist unavailable")
            if "cosine_similarity" in details:
                st.metric("Similarity", f"{details['cosine_similarity']:.3f}")
            st.button("Find neighbours", on_click=query_selected, width="stretch")
            with st.expander("Track details"):
                st.json(details)
