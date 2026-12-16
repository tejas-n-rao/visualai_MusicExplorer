"""Tabbed Streamlit shell; each representation owns an independent view module."""
import json
import uuid

import streamlit as st

from music_genome.dataset import load_manifest
from music_genome.explorer import Explorer
from music_genome.settings import DATA, AUDIO_ENABLED
from music_genome.tile_player import render_playback_guard
from music_genome.ui import atlas, eda, foundation, handcrafted, spectrogram

st.set_page_config(page_title="Music Genome", page_icon="♫", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
    .block-container { max-width: none; padding: 1.5rem 2.5rem; }
    [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none; }
    .st-key-explorer_workspace [data-testid="stExpander"] { border-radius: 12px; background: #142133; }
    .st-key-explorer_workspace [data-testid="stExpander"] summary { font-weight: 600; }
    h1 { letter-spacing: -.04em; }
    .st-key-search_bar, .st-key-hc_search_bar, .st-key-sp_search_bar { background: #1c2b3d; border-radius: 12px; }
    .st-key-similarity_panel, .st-key-sp_similarity_panel { position: sticky; top: 4rem; }
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_tracks():
    return tuple(load_manifest() if AUDIO_ENABLED else load_manifest(verify_audio=False))


def activate(view):
    """Stop hidden playback when switching tabs, retaining the query state."""
    if st.session_state.get("_active_music_view") != view:
        st.session_state._active_music_view = view
        st.session_state._playback_epoch = uuid.uuid4().hex
    render_playback_guard()


try:
    if "explorer" not in st.session_state:
        st.session_state.explorer = Explorer(load_tracks())
    explorer = st.session_state.explorer
except ValueError as exc:
    st.info(str(exc))
    st.stop()

try:
    status = json.loads((DATA / "preparation_report.json").read_text(encoding="utf-8"))
    if status.get("dataset") != explorer.tracks[0].source_dataset:
        status = {}
except (OSError, ValueError):
    status = {}

st.title("Music Genome")
count = len(explorer.tracks)
downloaded = status.get("downloaded_tracks", count)
if AUDIO_ENABLED:
    st.caption(f"Explore {count:,} songs by how they sound. **Querying** finds songs that sound alike, **Embedding Atlas** "
               "maps them all, and **Analysis** shows which method works best.",
               help=f"{explorer.tracks[0].source_dataset}: {count:,} usable of {downloaded:,} downloaded songs.")
else:
    st.caption(f"{explorer.tracks[0].source_dataset} · {count:,} songs · Representations only")
    st.info("Audio-free catalog: explore, query library songs and saved CLAP prompts, use vector labs, and view analysis. Playback, crossfades and uploaded-audio queries require the audio setup.")

# Hidden views do not run inference, projection work or their sidebar controls.
querying, embedding_map, embedding_eda = st.tabs(
    ["Querying / Exploring", "Embedding Atlas", "Analysis"], key="main_tab", on_change="rerun")
if querying.open:
    with querying, st.container(key="explorer_workspace"):
        vision, learned, acoustic = st.tabs(
            ["Spectrogram", "Foundation models", "Handcrafted"], key="representation_tab", on_change="rerun")
        if learned.open:
            with learned:
                activate("query/foundation")
                foundation.render(explorer, status)
        if acoustic.open:
            with acoustic:
                activate("query/handcrafted")
                handcrafted.render(explorer, status)
        if vision.open:
            with vision:
                activate("query/spectrogram")
                spectrogram.render(explorer, status)
if embedding_map.open:
    with embedding_map:
        activate("atlas")
        atlas.render(explorer)
if embedding_eda.open:
    with embedding_eda:
        activate("eda")
        eda.render(explorer)
