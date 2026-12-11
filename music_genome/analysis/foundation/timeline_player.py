"""Audio-clock driven crossfade timeline, shared by vector and random playlists."""
from pathlib import Path
import streamlit as st
from streamlit import runtime

ASSETS=Path(__file__).with_name('player_assets')


@st.cache_resource
def component():
    return st.components.v2.component('music_genome.crossfade_timeline',
        html='<div class="crossfade-player"></div>',
        css=(ASSETS/'timeline.css').read_text(),js=(ASSETS/'timeline.js').read_text())


def render(audio, segments, title, key):
    url=runtime.get_instance().media_file_mgr.add(audio,'audio/wav',key)
    component()(key=key,data={'url':url,'segments':segments,'title':title},height='content')
