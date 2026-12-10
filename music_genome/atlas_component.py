"""Pass local preview styles into the pinned official Atlas component's shadow root."""
from pathlib import Path

from embedding_atlas.options import make_embedding_atlas_props
from embedding_atlas.streamlit import _embedding_atlas

ASSETS = Path(__file__).with_name("atlas_assets")


def embedding_atlas(data_frame, *, key, **options):
    """Use Atlas's stylesheet prop, which its Python convenience options do not expose."""
    props = make_embedding_atlas_props(**options)
    props["stylesheet"] = (ASSETS / "preview.css").read_text()
    return _embedding_atlas(data_frame=data_frame, props=props, key=key, default={})
