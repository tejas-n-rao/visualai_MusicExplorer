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
    [data-testid="stHeader"] { background: transparent; }
    h1 { letter-spacing: -.03em; padding: 0 !important; }
    /* Help text stays secondary by hue, not by fading it below readable contrast. */
    [data-testid="stCaptionContainer"] { opacity: 1; color: #a7b9c9; }
    [data-testid="stCaptionContainer"] p { color: inherit; }
    [data-testid="stCaptionContainer"] strong { color: #e6edf4; }
    /* Dark text on mint: white fails contrast at about 1.6:1. */
    [data-testid^="stBaseButton-primary"], [data-testid^="stBaseButton-primary"] p { color: #0b1a17 !important; font-weight: 600; }
    [data-testid^="stBaseButton-primary"]:hover { background: #8fecd0; border-color: #8fecd0; }
    /* Main tabs are the navigation; tabs inside a page read as a quieter switcher. */
    [data-testid="stTab"] p { font-size: 1.05rem; font-weight: 600; }
    [role="tabpanel"] [role="tablist"] { width: fit-content; max-width: 100%; gap: 4px; padding: 4px; border: 0; border-radius: 10px; background: #17222f; }
    [role="tabpanel"] [role="tablist"]::before, [role="tabpanel"] [role="tablist"]::after { display: none; }
    [role="tabpanel"] [data-testid="stTab"] { height: auto; padding: 6px 14px; border-radius: 7px; transition: background-color .15s ease-out; }
    [role="tabpanel"] [data-testid="stTab"] p { font-size: .92rem; font-weight: 500; }
    [role="tabpanel"] [data-testid="stTab"]:hover { background: #1e2d3f; }
    [role="tabpanel"] [data-testid="stTab"][aria-selected="true"] { background: #2a3f56; }
    [role="tabpanel"] [data-testid="stTab"] .react-aria-SelectionIndicator { display: none; }
    [data-testid="stMetricValue"], [data-testid="stDataFrame"] { font-variant-numeric: tabular-nums; }
    ::selection { background: #71e2c0; color: #0b1a17; }
    * { scrollbar-color: #34465d transparent; }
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
