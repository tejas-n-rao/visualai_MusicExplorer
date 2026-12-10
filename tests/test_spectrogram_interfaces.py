"""Person 3 interfaces: Gradio and native handlers share one Explorer and agree on results."""
import pytest

import extract_spectrograms
from music_genome.explorer import Explorer, initial_state
from music_genome.spectro import store


@pytest.fixture
def explorer(tmp_path, monkeypatch, tracks):
    monkeypatch.setattr(store, "ROOT", tmp_path / "spectrogram")
    extract_spectrograms.extract(tracks=tracks[:6])
    return Explorer(tracks[:6])


def test_gradio_spectrogram_query_switch_and_parity(explorer, monkeypatch):
    import gradio as gr

    import app_gradio_spectrogram as app
    monkeypatch.setattr(app, "Explorer", lambda: explorer)
    handlers = {f.fn.__name__: f.fn for f in app.create_app().fns.values()}
    state = app.start_state()
    selected = handlers["select"](state, gr.SelectData(None, {"index": [20, 20], "value": None}))
    first = explorer.tracks[0].track_id
    assert selected[4]["selected_id"] == first and selected[6] is not None  # enlarged plot rendered
    queried = handlers["query_selected"](selected[4])
    assert queried[-2:] == ("Similarity", 1)
    # Switching the descriptor reruns the same query in the matching cache.
    switched = handlers["controls"]("cqt", "lbp", "Similarity", "Hilbert", 42, 4, 1, 8, "", queried[4])
    assert switched[4]["model"] == "cqt_lbp" and "CQT + LBP" in switched[1]
    expected = explorer.retrieve("cqt_lbp", {"kind": "example", "value": first})
    assert explorer.collection(switched[4])[1] == expected[:8]
    upload = handlers["audio_query"]("Audio file", None, explorer.tracks[3].audio_path, app.start_state())
    assert explorer.collection(upload[4])[1][0][0] == explorer.tracks[3].track_id


def test_native_spectrogram_app_flow(explorer, monkeypatch):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("No display for Tk")
    import app_native_spectrogram as native
    root.withdraw()
    app = native.SpectrogramApp(root, explorer)
    try:
        label = next(label for label, track_id in explorer.song_choices() if track_id == explorer.tracks[1].track_id)
        app.song.set(label)
        app.query_library()
        assert app.state["query"] == {"kind": "example", "value": explorer.tracks[1].track_id}
        app.transform.set("stft")
        app.change_space()
        assert app.state["model"] == "stft_hog"
        assert app.results.size() == len(explorer.tracks) - 1
        # Same settings as the Gradio/Streamlit adapters give the same ranking.
        state = {**initial_state(), "model": "stft_hog", "query": app.state["query"], "order": "Similarity"}
        assert explorer.collection(state)[1] == explorer.collection(app.state)[1]
        # Clicking the first tile selects the top-ranked track.
        top = explorer.collection(app.state)[1][0][0]
        event = type("Event", (), {"x": 20, "y": 20})()
        app.click(event)
        assert app.state["selected_id"] == top
    finally:
        app.close()
