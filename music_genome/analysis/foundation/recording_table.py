"""Result tables with inline controls over the project's shared audio player."""
from pathlib import Path
import uuid
import streamlit as st
from music_genome.tile_player import ASSETS as PLAYER_ASSETS, audio_url
from music_genome.settings import AUDIO_ENABLED

ASSETS=Path(__file__).with_name('player_assets')


@st.cache_resource
def component():
    return st.components.v2.component('music_genome.recording_table',
        html='<div class="recording-table"></div>',css=(ASSETS/'table.css').read_text(),
        js=(PLAYER_ASSETS/'playback.js').read_text()+(ASSETS/'table.js').read_text())


def render(explorer, ids, key, extra=None, title='Recordings'):
    """Use the same row/player adapter for waypoints, results and random controls."""
    rows=[]
    for index,track_id in enumerate(ids):
        track=explorer.lookup[track_id]
        cells={'Song':track.label,'Artist':track.artist or 'Artist unavailable',
               'Genre':', '.join(track.genre_tags or ())}
        if extra: cells.update(extra[index])
        rows.append({'track_id':track_id,'title':track.label,'artist':track.artist,
                     'audio_url':audio_url(track),'duration':track.excerpt_duration_s,'cells':cells})
    if not AUDIO_ENABLED:
        st.caption(title)
        st.dataframe([row['cells'] for row in rows], hide_index=True, width='stretch')
        return
    component()(key=key,data={'rows':rows,'columns':list(rows[0]['cells']) if rows else [],'title':title,
        'context':'analysis-table:'+key,'epoch':st.session_state.setdefault('_playback_epoch',uuid.uuid4().hex)},height='content')
