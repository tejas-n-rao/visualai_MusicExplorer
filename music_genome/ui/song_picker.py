"""Consistent name/artist/ID autocomplete for every library-song input."""
import streamlit as st


def pick_song(explorer,label,key,ids=None,index=None,container=None,multiple=False,default=None):
    """Keep stable IDs as values; filter the displayed song metadata as the user types."""
    widget=container if container is not None else st
    options=list(ids if ids is not None else explorer.ids)
    labels={i:f'{explorer.lookup[i].label} — {explorer.lookup[i].artist or "Artist unavailable"} [{i}]' for i in options}
    kwargs=dict(label=label,options=options,format_func=labels.get,key=key,filter_mode='contains',
                placeholder='Type a song name, artist or track ID…',
                help='Click the field and type part of a song name, artist or track ID. Choose a matching entry; the value is its stable track ID. Repeated titles are distinguished by artist and ID.')
    if multiple:
        return widget.multiselect(**kwargs,default=default,max_selections=4)
    return widget.selectbox(**kwargs,index=index)
