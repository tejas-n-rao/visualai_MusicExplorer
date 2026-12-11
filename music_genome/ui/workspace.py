"""Shared explorer panels for every representation."""
from contextlib import contextmanager

import streamlit as st

from ..settings import LAYOUTS, ORDERS, TAG_GROUPS


@contextmanager
def query_panel(key):
    """Hide query inputs and previews together without changing the query."""
    with st.container(key=key), st.expander("Search & query", expanded=True):
        yield


def collection_controls(explorer, state, prefix, reset, reset_label, shuffle=None, matches=False):
    """Edit collection, placement and experiments through one shared set of panels."""
    before = tuple(state[field] for field in ("metadata_filter", "tag_group", "tag", "page_size"))
    filters, layout, experiments = st.columns([1, 1.2, 1], gap="medium")
    with filters, st.expander("Collection", expanded=False):
        state["metadata_filter"] = st.text_input("Filter metadata", value=state["metadata_filter"],
            placeholder="Artist, title or tags", key=prefix + "filter")
        groups = [group for group, field in TAG_GROUPS.items()
                  if any(getattr(track, field) for track in explorer.tracks)] or ["Genre"]
        state["tag_group"] = st.selectbox("Tag group", groups, key=prefix + "tag_group",
            index=groups.index(state["tag_group"]) if state["tag_group"] in groups else 0)
        tags = {value: label for label, value in explorer.tag_choices(state["tag_group"])}
        state["tag"] = st.selectbox("Tag", list(tags), format_func=tags.get,
            key=prefix + "tag_" + state["tag_group"], index=list(tags).index(state["tag"]) if state["tag"] in tags else 0)
        st.button(reset_label, on_click=reset, key=prefix + "reset", width="stretch")
    with layout, st.expander("Grid layout", expanded=True):
        order, traversal = st.columns(2)
        orders = ORDERS if state["query"] else [value for value in ORDERS if value != "Similarity"]
        if st.session_state.get(prefix + "order", state["order"]) not in orders:
            st.session_state[prefix + "order"] = "Original"
        state["order"] = order.selectbox("Track ordering", orders, key=prefix + "order")
        state["layout"] = traversal.selectbox("Grid traversal", LAYOUTS,
            index=LAYOUTS.index(state["layout"]), key=prefix + "layout")
        columns, size = st.columns(2)
        state["columns"] = columns.slider("Columns", 2, 8, int(state["columns"]), key=prefix + "columns")
        state["page_size"] = size.select_slider("Tracks per page", [8, 16, 32, 64],
            value=state["page_size"], key=prefix + "page_size")
        if matches:
            state["k"] = st.select_slider("Matches", [8, 16, 32, 64], value=state["k"], key=prefix + "k")
        if shuffle:
            st.button("Shuffle again", on_click=shuffle, key=prefix + "shuffle", width="stretch")
    with experiments, st.expander("Layout experiments", expanded=False):
        if "compare" in state:
            state["compare"] = st.checkbox("Compare layouts", value=state["compare"], key=prefix + "compare")
            state["compare_layout"] = st.selectbox("Second traversal", LAYOUTS,
                index=LAYOUTS.index(state["compare_layout"]), key=prefix + "compare_layout")
        state["show_path"] = st.checkbox("Show numbered scan path", value=state.get("show_path", False), key=prefix + "path")
        st.session_state.setdefault(prefix + "seed", int(state["seed"]))
        state["seed"] = st.number_input("Random seed", value=None, step=1, key=prefix + "seed") or 0
    if before != tuple(state[field] for field in ("metadata_filter", "tag_group", "tag", "page_size")):
        state["page"] = 1
