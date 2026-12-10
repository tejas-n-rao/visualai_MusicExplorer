"""Exercise UI state transitions against a tiny test-only feature matrix."""
import numpy as np

from music_genome.explorer import Explorer, initial_state
from music_genome.settings import ROOT
from music_genome.similarity import normalise


def test_gradio_selection_query_and_layout(tracks, monkeypatch):
    import gradio as gr

    import app_gradio

    explorer = Explorer(tracks)
    explorer.features["CLAP"] = normalise(np.random.default_rng(42).normal(size=(20, 8))), {}
    monkeypatch.setattr(app_gradio, "Explorer", lambda: explorer)
    app = app_gradio.create_app()
    handlers = {function.fn.__name__: function.fn for function in app.fns.values()}
    state = initial_state()
    selected = handlers["select"](state, gr.SelectData(None, {"index": [20, 20], "value": None}))
    assert selected[4]["selected_id"] == tracks[0].track_id
    queried = handlers["query_selected"](selected[4])
    assert queried[-2:] == ("Similarity", 1)
    state = queried[4]
    result = handlers["controls"]("CLAP", "Similarity", "Hilbert", 42, 4, 1, 8, "", state)
    assert "Similarity / Hilbert" in result[1]
    assert result[4]["query"] == state["query"]
    library = handlers["audio_query"]("Library song", tracks[-1].track_id, None, initial_state())
    assert library[4]["query"] == {"kind": "example", "value": tracks[-1].track_id}
    assert library[4]["selected_id"] == tracks[-1].track_id
    preview = handlers["preview_reference"]({**library[4], "selected_id": tracks[0].track_id})
    assert preview[3]["label"] == "Query reference"
    import io
    import soundfile as sf
    assert sf.info(io.BytesIO(preview[3]["value"])).duration == 1
    assert preview[4]["query"]["value"] == tracks[-1].track_id
    advanced = handlers["advanced"](8, "Genre", "test", True, True, "Spiral inward", library[4])
    assert advanced[4]["compare"] and advanced[5]["visible"]
    comparison = explorer.comparison(advanced[4])
    (row, col), track_id = next(iter(comparison.cells.items()))
    from music_genome.grid import GAP, PITCH
    result = handlers["select_comparison"](advanced[4], gr.SelectData(
        None, {"index": [GAP + col * PITCH + 10, GAP + row * PITCH + 10], "value": None}))
    assert result[4]["selected_id"] == track_id


def test_streamlit_canvas_query_layout_and_reset(tracks, monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    import music_genome.explorer as controller
    import music_genome.dataset as dataset

    st.cache_resource.clear()
    explorer = Explorer(tracks)
    explorer.features["CLAP"] = normalise(np.random.default_rng(42).normal(size=(20, 8))), {}
    monkeypatch.setattr(controller, "Explorer", lambda catalog=None: explorer)
    monkeypatch.setattr(dataset, "load_manifest", lambda: tracks)
    app = AppTest.from_file(str(ROOT / "app_streamlit.py"))
    app.session_state["representation_tab"] = "Foundation models"
    app.run(timeout=30)
    assert not app.exception
    assert len([node for node in app if getattr(node, "type", "") == "bidi_component"]) == 4
    assert len(app.get("audio")) == 0 and len(app.get("imgs")) == 0
    app.radio[0].set_value("Library song").run()
    next(box for box in app.selectbox if box.label == "Choose a library song").select(tracks[0].track_id)
    next(button for button in app.button if button.label == "Find similar").click().run()
    assert not app.exception
    assert app.session_state["view"]["order"] == "Similarity"
    assert app.session_state["view"]["selected_id"] == tracks[0].track_id
    assert len(app.dataframe[0].value) == 8
    app.text_input(key="ui_filter").set_value("no matching song 7654321").run()
    assert app.session_state["view"]["metadata_filter"] == "no matching song 7654321"
    app.text_input(key="ui_filter").set_value("").run()
    assert app.session_state["view"]["metadata_filter"] == ""
    assert len(app.dataframe[0].value) == 8
    next(box for box in app.selectbox if box.label == "Grid traversal").select("Hilbert").run()
    assert not app.exception
    assert app.session_state["view"]["query"]["value"] == tracks[0].track_id
    next(button for button in app.button if button.label == "Reset collection").click().run()
    assert not app.exception
    assert app.session_state["view"]["query"] is None
    app.radio[0].set_value("Library song").run()
    next(box for box in app.selectbox if box.label == "Choose a library song").select(tracks[-1].track_id)
    next(button for button in app.button if button.label == "Find similar").click().run()
    assert not app.exception
    assert app.session_state["view"]["query"] == {"kind": "example", "value": tracks[-1].track_id}
    assert app.session_state["view"]["selected_id"] == tracks[-1].track_id
    app.radio[0].set_value("Audio file").run()
    assert not app.exception
    next(box for box in app.checkbox if box.label == "Compare layouts").check().run()
    next(box for box in app.selectbox if box.label == "Second traversal").select("Spiral outward").run()
    assert not app.exception
    assert app.session_state["view"]["compare"]
    assert app.session_state["view"]["query"]["value"] == tracks[-1].track_id
    assert len([node for node in app if getattr(node, "type", "") == "bidi_component"]) == 5
    next(button for button in app.button if button.label == "Shuffle again").click().run()
    assert not app.exception
    assert app.session_state["view"]["order"] == "Random"
    assert app.session_state["view"]["seed"] == 43
    next(button for button in app.button if button.label == "Next →").click().run()
    assert not app.exception
    assert app.session_state["view"]["page"] == 2
    st.cache_resource.clear()


def test_streamlit_tabs_skip_inactive_views_and_retain_foundation_query(tracks, monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    import music_genome.explorer as controller
    import music_genome.dataset as dataset
    from music_genome.ui import atlas

    st.cache_resource.clear()
    explorer = Explorer(tracks)
    explorer.features["CLAP"] = normalise(np.random.default_rng(42).normal(size=(20, 8))), {}
    monkeypatch.setattr(controller, "Explorer", lambda catalog=None: explorer)
    monkeypatch.setattr(dataset, "load_manifest", lambda: tracks)
    calls = []
    monkeypatch.setattr(atlas, "render", lambda value: calls.append(value))
    app = AppTest.from_file(str(ROOT / "app_streamlit.py"))
    app.session_state["representation_tab"] = "Foundation models"
    app.run(timeout=30)
    app.radio[0].set_value("Library song").run()
    next(box for box in app.selectbox if box.label == "Choose a library song").select(tracks[0].track_id)
    next(button for button in app.button if button.label == "Find similar").click().run()
    query = dict(app.session_state["view"]["query"])
    app.session_state["representation_tab"] = "Handcrafted"
    app.run()
    assert not app.exception and "Handcrafted representations" in [node.value for node in app.subheader]
    assert not app.selectbox and not calls
    # Person 3's view keeps its own namespaced state and asks for a rebuild when caches are missing.
    app.session_state["representation_tab"] = "Spectrogram"
    app.run()
    assert not app.exception and not calls
    assert app.session_state["spectro_view"]["model"] == "stft_pca"
    assert any("extract_spectrograms.py" in node.value for node in app.code)
    assert dict(app.session_state["view"]["query"]) == query
    app.session_state["main_tab"] = "Embedding Atlas"
    app.run()
    assert not app.exception and calls == [explorer]
    app.session_state["main_tab"] = "Embedding EDA"
    app.run()
    assert not app.exception and len(calls) == 1
    app.session_state["main_tab"] = "Querying / Exploring"
    app.session_state["representation_tab"] = "Foundation models"
    app.run()
    assert not app.exception and app.session_state["view"]["query"] == query
    assert app.session_state["_active_music_view"] == "query/foundation"
    st.cache_resource.clear()
