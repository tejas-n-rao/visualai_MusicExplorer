"""Streamlit adapter for one Pillow canvas and one browser audio player."""
import base64
import mimetypes
import uuid
from pathlib import Path

import streamlit as st
from streamlit import runtime

from .exports import grid_png
from .grid import GAP, PITCH, TILE
from .playback import preview_wav

ASSETS = Path(__file__).with_name("tile_player_assets")


@st.cache_resource
def component():
    """Register the small component once, shared by both grid layouts."""
    return st.components.v2.component(
        "music_genome.tile_player",
        html='<div class="music-grid"></div><p class="playback-error" role="status"></p>',
        css=(ASSETS / "player.css").read_text(encoding="utf-8"),
        js=(ASSETS / "playback.js").read_text(encoding="utf-8") + (ASSETS / "player.js").read_text(encoding="utf-8"),
    )


@st.cache_resource
def query_component():
    """Use the same audio controller for the query reference and result tiles."""
    return st.components.v2.component(
        "music_genome.query_preview",
        html='<div class="music-grid"></div><p class="playback-error" role="status"></p>',
        css=(ASSETS / "player.css").read_text(encoding="utf-8"),
        js=(ASSETS / "playback.js").read_text(encoding="utf-8") + (ASSETS / "query.js").read_text(encoding="utf-8"),
    )


def render_playback_guard():
    """Reset the shared player even when a newly opened tab has no audio controls."""
    return query_component()(key="music_playback_guard", height="content", data={
        "preview": None, "context": "guard",
        "epoch": st.session_state.setdefault("_playback_epoch", uuid.uuid4().hex)})


def render_query_preview(explorer, state, key="music_query_preview"):
    """Keep one private excerpt per session and leave the active query unchanged."""
    preview = explorer.query_preview(state["query"])
    data = {"preview": None, "epoch": st.session_state.setdefault("_playback_epoch", uuid.uuid4().hex)}
    if preview:
        identity = (preview.track_id, Path(preview.audio_path).stat().st_mtime_ns, preview.duration)
        if st.session_state.get("_query_preview_identity") != identity:
            st.session_state._query_preview_wav = preview_wav(preview)
            st.session_state._query_preview_identity = identity
        url = runtime.get_instance().media_file_mgr.add(st.session_state._query_preview_wav, "audio/wav", key)
        data["preview"] = {"track_id": preview.track_id, "title": preview.title, "artist": preview.artist,
                           "duration": preview.duration, "source": preview.source, "audio_url": url}
    else:
        st.session_state.pop("_query_preview_identity", None)
        st.session_state.pop("_query_preview_wav", None)
    # Render the empty state too, so clearing a query stops an old reference.
    return query_component()(key=key, data=data, height="content")


def audio_url(track):
    """Let Streamlit serve only visible excerpts; browsers fetch on play."""
    from .settings import AUDIO_ENABLED
    if not AUDIO_ENABLED or not Path(track.audio_path).is_file():
        return None
    # Keep the runtime-specific media adapter in this single function.
    return runtime.get_instance().media_file_mgr.add(
        track.audio_path, mimetypes.guess_type(track.audio_path)[0] or "application/octet-stream",
        f"music_genome.audio.{track.track_id}")


def canvas_data(grid, lookup, selected_id, resolve_audio=audio_url):
    """Use the renderer's cell map for every interactive tile boundary."""
    tiles = []
    for (row, col), track_id in grid.cells.items():
        track = lookup[track_id]
        tiles.append({"track_id": track_id, "title": track.label, "artist": track.artist,
                      "audio_url": resolve_audio(track), "duration": track.excerpt_duration_s,
                      "left": (GAP + col * PITCH) / grid.image.width * 100,
                      "top": (GAP + row * PITCH) / grid.image.height * 100,
                      "width": TILE / grid.image.width * 100, "height": TILE / grid.image.height * 100})
    return {"image": "data:image/png;base64," + base64.b64encode(grid_png(grid)).decode(),
            "width": grid.image.width, "height": grid.image.height,
            "tiles": tiles, "selected_id": selected_id}


def render_canvas(grid, explorer, state, key, on_select=None, hover_overlay=False):
    """Selection updates Python; play, pause and stop stay inside the tile."""
    def select():
        track_id = st.session_state.get(key, {}).get("selected")
        if track_id in grid.cells.values() and track_id in explorer.lookup:
            if on_select:
                on_select(track_id)
            else:
                st.session_state.view["selected_id"] = track_id

    data = canvas_data(grid, explorer.lookup, state["selected_id"])
    data["hover_overlay"] = hover_overlay
    data["epoch"] = st.session_state.setdefault("_playback_epoch", uuid.uuid4().hex)
    return component()(key=key, data=data,
                       on_selected_change=select, height="content")
