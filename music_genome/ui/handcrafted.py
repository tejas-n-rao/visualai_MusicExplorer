"""Person 2 (Aryan): handcrafted-descriptor querying view.

Owns its own state ("hc_" prefix) and calls only music_genome.handcrafted plus the shared, unmodified
helpers: filter_tracks/ordered_ids (via handcrafted.collection), render_grid, render_canvas,
render_query_preview, Explorer.song_choices/audio_query/tag_choices and grid_png.
"""
import math
import tempfile
import uuid
from pathlib import Path

import streamlit as st

from music_genome import handcrafted as hc
from music_genome.exports import grid_png
from music_genome.grid import render_grid
from music_genome.tile_player import render_canvas, render_query_preview
from .song_picker import pick_song
from .workspace import collection_controls

GROUP_HELP = {"rhythm": "tempo, onsets, tempogram", "harmony": "chroma, tonnetz", "timbre": "MFCCs, spectral shape",
              "dynamics": "RMS level", "texture": "spectral contrast, zero crossings", "repetition": "chroma lag similarity"}
GROUP_EXPLANATION = {
    "rhythm": "Match estimated tempo and the frequency/strength of note attacks.",
    "harmony": "Match pitch-class energy and tonal balance; these are not chord labels.",
    "timbre": "Match tone colour and spectral brightness, such as dark versus bright sound.",
    "dynamics": "Match recording level and its variation; RMS is not calibrated loudness.",
    "texture": "Match spectral contrast and zero crossings, which describe noisiness and spectral texture.",
    "repetition": "Match short repeating pitch patterns within the excerpt.",
}
PLAIN = {"rhythm": "beat", "harmony": "notes", "timbre": "tone", "dynamics": "loudness",
         "texture": "texture", "repetition": "repetition"}
# One-click weights: the focus group gets most of the say, the others still break ties.
PRESETS = {"Balanced": {g: 1.0 for g in hc.GROUPS},
           **{name: {g: 3.0 if g == focus else 0.25 for g in hc.GROUPS} for name, focus in
              (("Beat", "rhythm"), ("Tone", "timbre"), ("Notes", "harmony"), ("Loudness", "dynamics"))}}
DEFAULTS = {"order": "Original", "layout": "Raster", "seed": 42, "columns": 4, "page": 1, "page_size": 16, "k": 8,
            "metadata_filter": "", "tag_group": "Genre", "tag": "", "selected_id": None, "query": None,
            "weights": {g: 1.0 for g in hc.GROUPS}, "attribute_ranges": {}}


def render_fingerprint(heading, label, values, missing, key):
    """Query and selected-song strips share the same scale, groups and legend."""
    with st.expander("Query representation" if heading == "Query fingerprint" else heading), st.container(key=key):
        st.markdown(f"**{heading}**")
        st.image(hc.fingerprint_image(values, missing), width="stretch")
        st.caption(label, help="Blue = below corpus average; red = above; grey = imputed. "
                   "The shared corpus scale is clipped to ±3 standard deviations for display only.")


def closest_groups(contributions, weights):
    """Active groups from most to least alike, undoing the weights so emphasis does not look like difference."""
    active = [g for g in hc.GROUPS if weights[g] > 0]
    return sorted(active, key=lambda g: contributions[g] / weights[g])


def why(contributions, weights):
    """Short reason for a match, e.g. "beat, tone"."""
    return ", ".join(PLAIN[g] for g in closest_groups(contributions, weights)[:2])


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
    st.caption("Find songs that measure alike: beat, notes, tone and loudness.",
               help=f"{len(store.ids):,} songs, {len(hc.FEATURE_NAMES)} measurements each.")
    if store.spec["failed_tracks"]:
        st.info(f"{store.spec['failed_tracks']} catalog songs have no handcrafted features; extraction reasons are recorded locally.")

    def set_query(kind, value):
        """Run the weighted search now so errors surface at the input, then switch to similarity order."""
        view = st.session_state.hc_view
        query = {"kind": kind, "value": value}
        store.cached_search(query, view["weights"])
        view.update(query=query, order="Similarity", page=1)
        if kind == "example":
            view["selected_id"] = value
            if "_hc_uploads" in st.session_state:
                st.session_state.pop("_hc_uploads").cleanup()
        st.session_state.hc_order = "Similarity"

    def select_tile(track_id):
        st.session_state.hc_view["selected_id"] = track_id

    def reset_controls():
        """Reset this prong's query and widgets together, retaining its feature store."""
        folder = st.session_state.pop("_hc_uploads", None)
        if folder:
            folder.cleanup()
        for key in list(st.session_state):
            if key.startswith("hc_") and key not in ("hc_store", "hc_store_for"):
                del st.session_state[key]
        st.session_state._playback_epoch = uuid.uuid4().hex

    def set_weights(weights):
        """Keep the sliders and the active weights in step."""
        st.session_state.hc_view["weights"] = dict(weights)
        for g in hc.GROUPS:
            st.session_state[f"hc_w_{g}"] = float(weights[g])

    def choose_preset():
        if st.session_state.hc_preset:
            set_weights(PRESETS[st.session_state.hc_preset])

    def apply_weights():
        proposed = {g: st.session_state[f"hc_w_{g}"] for g in hc.GROUPS}
        if sum(proposed.values()) > 0:
            st.session_state.hc_view["weights"] = proposed

    for g in hc.GROUPS:
        st.session_state.setdefault(f"hc_w_{g}", float(state["weights"][g]))
    # Hand-tuned weights match no preset, so none is highlighted.
    st.session_state.hc_preset = next((name for name, w in PRESETS.items() if w == state["weights"]), None)

    # Search stays above the grid; every other control lives in one closed panel.
    with st.container(border=True, key="hc_search_bar"):
        from music_genome.settings import AUDIO_ENABLED
        source, match_by = st.columns(2, vertical_alignment="bottom")
        match_by.segmented_control("Match by", list(PRESETS), key="hc_preset", on_change=choose_preset,
                                   help="What counts most when comparing songs. Fine-tune it under Customise.")
        mode = source.radio("Search method", ["Library song", "Audio file"] if AUDIO_ENABLED else ["Library song"], horizontal=True, key="hc_mode",
                        label_visibility="collapsed")
        try:
            if mode == "Library song":
                with st.form("hc_library", border=False):
                    field, action = st.columns([5, 1], vertical_alignment="bottom")
                    song_id = pick_song(explorer,"Choose a library song","hc_song",container=field)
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
                        if "_hc_uploads" not in st.session_state:
                            st.session_state._hc_uploads = tempfile.TemporaryDirectory(prefix="hc-query-")
                        folder = Path(st.session_state._hc_uploads.name)
                        with tempfile.NamedTemporaryFile(dir=folder, suffix=Path(upload.name).suffix, delete=False) as target:
                            target.write(upload.getvalue())
                        try:
                            with st.spinner("Measuring the uploaded audio…"):
                                set_query("audio", target.name)
                        except (ValueError, OSError, RuntimeError):
                            Path(target.name).unlink(missing_ok=True)
                            raise
                        for old in folder.iterdir():
                            if str(old) != target.name:
                                old.unlink()
        except (ValueError, OSError, RuntimeError) as exc:
            st.error(str(exc))
        try:
            render_query_preview(explorer, state, key="hc_query_preview")
            if state["query"]:
                values, _, missing = store.query_fingerprint(state["query"])
                query = state["query"]
                label = explorer.lookup[query["value"]].label if query["kind"] == "example" else "Uploaded query audio"
                render_fingerprint("Query fingerprint", label, values, missing, "hc_query_fingerprint")
        except (ValueError, OSError, RuntimeError) as exc:
            st.info(f"Query preview unavailable: {exc}")

    with st.expander("Customise"):
        collection_controls(explorer, state, "hc_", reset_controls, "Reset query and filters", matches=True)
        weights_panel, ranges_panel = st.columns(2)
        with weights_panel, st.expander("Fine-tune matching"):
            with st.form("hc_weights_form"):
                for g in hc.GROUPS:
                    st.slider(f"{PLAIN[g].title()} ({g})" if PLAIN[g] != g else g.title(), 0.0, 3.0, step=0.25,
                              key=f"hc_w_{g}", help=f"{GROUP_EXPLANATION[g]} Uses {GROUP_HELP[g]}.")
                if (st.form_submit_button("Apply weights", width="stretch", on_click=apply_weights)
                        and not any(st.session_state[f"hc_w_{g}"] for g in hc.GROUPS)):
                    st.error("At least one weight must be above zero.")
        with ranges_panel, st.expander("Filter by sound"):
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

    # One ordering + one shared renderer for every layout.
    try:
        ids, matches, parts = hc.collection(explorer.tracks, store, state)
        pages = max(1, math.ceil(len(ids) / state["page_size"]))
        state["page"] = max(1, min(int(state["page"]), pages))
        grid = render_grid(explorer.tracks, ids, int(state["columns"]), state["layout"], state["page"],
                           page_size=int(state["page_size"]), selected_id=state["selected_id"], matches=matches,
                           show_scores=False, tile_controls=True, show_path=state.get("show_path", False))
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
        filtered = state["metadata_filter"] or state["tag"] or state["attribute_ranges"]
        count.caption(f"{grid.total:,} {'matches' if matches is not None and state['order'] == 'Similarity' else 'songs'}"
                      f" · page {grid.page} of {grid.pages}" + (" · filters on" if filtered else ""))
        following.button("Next →", disabled=grid.page >= grid.pages, on_click=change_page, args=(1,), key="hc_next", width="stretch")
        render_canvas(grid, explorer, state, "hc_grid", on_select=select_tile)
        if not grid.total:
            st.info("No tracks match these filters or ranges.")
        selected = state["selected_id"]
        if selected in store.row:
            z, _, missing = store.fingerprint(selected)
            render_fingerprint("Selected song fingerprint", explorer.lookup[selected].label,
                               z, missing, "hc_selected_fingerprint")
        with st.expander("Download this view"):
            a, b = st.columns(2)
            a.download_button("Results CSV", hc.results_csv(explorer.lookup, ids, matches, state),
                              "handcrafted_results.csv", mime="text/csv", key="hc_csv")
            b.download_button("Grid PNG", grid_png(grid), "handcrafted_page.png", mime="image/png", key="hc_png")

    with side:
        if matches:
            st.subheader("Closest songs")
            st.dataframe([{"Song": explorer.lookup[i].label, "Alike in": why(parts[i], state["weights"])}
                          for i, _ in matches], hide_index=True, height=min(350, 36 * (len(matches) + 1)),
                         column_config={"Song": st.column_config.TextColumn(width=125),
                                        "Alike in": st.column_config.TextColumn(width=135)})
            st.divider()
        elif selected not in explorer.lookup:
            st.caption("Search for a song above, or click a tile to see what it is like.")
        if selected in explorer.lookup:
            track = explorer.lookup[selected]
            st.markdown(f"**{track.label}**")
            st.caption(f"{track.artist or 'Artist unavailable'} · {', '.join(track.genre_tags or ()) or 'no genre'}")
            # Callback runs before widgets are drawn, so it may change the hc_order dropdown's value.
            st.button("Find similar to this", key="hc_find_selected", width="stretch",
                      on_click=set_query, args=("example", selected))
            if selected in parts:
                ranked = closest_groups(parts[selected], state["weights"])
                st.markdown(f"Most alike in **{why(parts[selected], state['weights'])}**"
                            + (f", least in **{PLAIN[ranked[-1]]}**." if len(ranked) > 2 else "."))
            with st.expander("The numbers"):
                if selected in parts:
                    st.caption(f"Distance {sum(parts[selected].values()):.3f}",
                               help="Lower = more similar; not a probability. Weighted group contributions sum to the total.")
                    st.dataframe([{"Group": g, "Contribution": parts[selected][g]} for g in hc.GROUPS], hide_index=True,
                                 column_config={"Contribution": st.column_config.NumberColumn(format="%.3f")})
                if selected in store.row:
                    _, raw, missing = store.fingerprint(selected)
                    shown = [n for n in hc.FEATURE_NAMES if not any(s in n for s in ("mfcc", "chroma", "tonnetz", "contrast", "tempogram"))]
                    st.dataframe([{"Descriptor": n, "Value": None if missing[hc.FEATURE_NAMES.index(n)] else
                                   float(raw[hc.FEATURE_NAMES.index(n)]), "Unit": hc.unit_of(n)} for n in shown], hide_index=True)
