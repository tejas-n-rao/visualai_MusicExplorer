"""Person 3 Gradio app: spectrogram tiles, HOG/LBP retrieval and enlarged time-frequency plots."""
import uuid

import gradio as gr

from music_genome.explorer import Explorer, initial_state
from music_genome.exports import collection_csv, grid_png
from music_genome.playback import preview_wav
from music_genome.settings import CACHE, LAYOUTS, ORDERS
from music_genome.spectro import descriptors, store, transforms
from music_genome.spectro.display import detail_figure, figure_image

TRANSFORM_CHOICES = [(transforms.LABELS[t], t) for t in transforms.TRANSFORMS]
DESCRIPTOR_CHOICES = [(descriptors.LABELS[d], d) for d in descriptors.DESCRIPTORS]


def start_state():
    return {**initial_state(), "model": "mel_hog"}


def create_app():
    try:
        explorer = Explorer()
    except ValueError as exc:
        with gr.Blocks(analytics_enabled=False) as empty:
            gr.Markdown(f"# Music Genome · Spectrogram\n{exc}")
        return empty

    def detail(state):
        """Enlarged plot for the selected track, or the uploaded query when nothing is selected."""
        transform = store.split(state["model"])[0]
        track = explorer.lookup.get(state["selected_id"])
        query = state.get("query") or {}
        path, title = (track.audio_path, track.label) if track else (
            (query["value"], "uploaded query") if query.get("kind") == "audio" else (None, None))
        return figure_image(detail_figure(path, transform, title)[0]) if path else None

    def present(state):
        try:
            explorer.feature_store(state["model"])
            grid, summary, details, audio = explorer.build(state)
            comparison = explorer.comparison(state)
            if state.get("playback_context") == "query":
                reference = explorer.query_preview(state["query"])
                audio = gr.update(value=preview_wav(reference) if reference else None, label="Query reference")
            else:
                audio = gr.update(value=audio, label="Selected excerpt")
            summary = summary.replace(state["model"], store.label(state["model"]))
            details = {**details, "active_model": store.label(state["model"])} if details else details
            return (grid.image, summary, details, audio, {**state, "page": grid.page},
                    gr.update(value=comparison.image if comparison else None, visible=comparison is not None),
                    detail(state))
        except (ValueError, OSError, RuntimeError) as exc:
            raise gr.Error(f"{exc} (run python extract_spectrograms.py if a cache is missing)") from exc

    def controls(transform, descriptor, order, layout, seed, columns, page, k, metadata_filter, state):
        # Changing transform or descriptor reruns the same query in the matching cache.
        state = {**state, "model": f"{transform}_{descriptor}", "order": order, "layout": layout,
                 "seed": int(seed), "columns": int(columns), "page": int(page), "k": int(k),
                 "metadata_filter": metadata_filter}
        if order == "Similarity" and not state["query"]:
            state["order"] = "Original"
        result = present(state)
        return (*result, result[4]["order"], result[4]["page"])

    def select(state, evt: gr.SelectData):
        track_id = explorer.build(state)[0].track_at(*evt.index)
        return present({**state, "selected_id": track_id or state["selected_id"], "playback_context": "selected"})

    def select_comparison(state, evt: gr.SelectData):
        grid = explorer.comparison(state)
        track_id = grid.track_at(*evt.index) if grid else None
        return present({**state, "selected_id": track_id or state["selected_id"], "playback_context": "selected"})

    def navigate(step, state):
        state = explorer.move_page(state, step)
        return (*present(state), state["page"])

    def shuffle(state):
        state = explorer.reshuffle(state)
        return (*present(state), state["order"], state["seed"], state["page"])

    def query(kind, value, state):
        state = {**state, "query": {"kind": kind, "value": value}, "order": "Similarity", "page": 1}
        return (*present(state), "Similarity", 1)

    def audio_query(source, song_id, path, state):
        try:
            resolved = explorer.audio_query(source, song_id, path)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        state = {**state, "selected_id": resolved["value"] if resolved["kind"] == "example" else None}
        return query(resolved["kind"], resolved["value"], state)

    def query_selected(state):
        if not state["selected_id"]:
            raise gr.Error("Click a spectrogram tile first.")
        return query("example", state["selected_id"], state)

    def preview_reference(state):
        if explorer.query_preview(state["query"]) is None:
            raise gr.Error("Choose a library-song or uploaded-audio query first.")
        return present({**state, "playback_context": "query"})

    def export(state):
        directory = CACHE / "exports"
        directory.mkdir(parents=True, exist_ok=True)
        stem = directory / uuid.uuid4().hex
        csv_path, png_path = stem.with_suffix(".csv"), stem.with_suffix(".png")
        csv_path.write_text(collection_csv(explorer, state), encoding="utf-8")
        png_path.write_bytes(grid_png(explorer.build(state)[0]))
        return str(csv_path), str(png_path)

    with gr.Blocks(title="Music Genome · Spectrogram", analytics_enabled=False) as demo:
        state = gr.State(start_state())
        gr.Markdown("# Music Genome · Spectrogram\nPerson 3 · each tile is the track's own spectrogram · "
                    "retrieval compares HOG or LBP image descriptors with cosine similarity, "
                    "ordered with CSLS (k=10) to demote hub tracks")
        with gr.Row():
            with gr.Column(scale=1):
                transform = gr.Radio(TRANSFORM_CHOICES, value="mel", label="Transform")
                descriptor = gr.Radio(DESCRIPTOR_CHOICES, value="hog", label="Descriptor")
                source = gr.Radio(["Library song", "Audio file"], value="Library song", label="Query source")
                song = gr.Dropdown(explorer.song_choices(), label="Library song", filterable=True, value=None)
                upload = gr.Audio(type="filepath", label="Audio query (first 30 s)", sources=["upload"], visible=False)
                audio_search = gr.Button("Find similar spectrograms", variant="primary")
                example = gr.Button("Find neighbours of selected tile")
                reference_button = gr.Button("Preview query reference")
                k = gr.Slider(1, 64, value=8, step=1, label="Nearest neighbours K")
                order = gr.Dropdown(ORDERS, value="Original", label="Track ordering")
                layout = gr.Dropdown(LAYOUTS, value="Raster", label="Grid traversal")
                metadata_filter = gr.Textbox(label="Metadata filter", placeholder="Track, artist or genre words")
                seed = gr.Number(42, precision=0, label="Random seed")
                shuffle_button = gr.Button("Shuffle again")
                columns = gr.Slider(2, 6, value=4, step=1, label="Columns")
                page = gr.Number(1, precision=0, minimum=1, label="Page")
                with gr.Row():
                    previous = gr.Button("← Previous")
                    next_page = gr.Button("Next →")
                apply = gr.Button("Apply view")
                audio = gr.Audio(label="Selected excerpt", interactive=False)
                reset = gr.Button("Reset")
                with gr.Accordion("Export this view", open=False):
                    export_button = gr.Button("Prepare CSV and PNG")
                    csv_download = gr.File(label="Ranked results CSV")
                    png_download = gr.File(label="Current page PNG")
            with gr.Column(scale=3):
                status = gr.Textbox(label="Current view", interactive=False)
                with gr.Row():
                    canvas = gr.Image(label="Click a spectrogram · mint = selected · gold = retrieved", type="pil",
                                      interactive=False)
                    comparison_canvas = gr.Image(label="Same tracks · second traversal", type="pil",
                                                 interactive=False, visible=False)
                plot = gr.Image(label="Selected spectrogram (full resolution, real axes)", type="pil", interactive=False)
                details = gr.JSON(label="Selected track metadata")
        outputs = [canvas, status, details, audio, state, comparison_canvas, plot]
        view_inputs = [transform, descriptor, order, layout, seed, columns, page, k, metadata_filter, state]
        demo.load(present, state, outputs)
        apply.click(controls, view_inputs, outputs + [order, page])
        transform.change(controls, view_inputs, outputs + [order, page])
        descriptor.change(controls, view_inputs, outputs + [order, page])
        canvas.select(select, state, outputs)
        comparison_canvas.select(select_comparison, state, outputs)
        previous.click(lambda s: navigate(-1, s), state, outputs + [page])
        next_page.click(lambda s: navigate(1, s), state, outputs + [page])
        shuffle_button.click(shuffle, state, outputs + [order, seed, page])
        audio_search.click(audio_query, [source, song, upload, state], outputs + [order, page])
        example.click(query_selected, state, outputs + [order, page])
        reference_button.click(preview_reference, state, outputs)
        export_button.click(export, state, [csv_download, png_download])
        source.change(lambda value: (gr.update(visible=value == "Library song"),
                                      gr.update(visible=value == "Audio file")), source, [song, upload])
        reset.click(lambda: (*present(start_state()), "mel", "hog", "Original", "Raster", 42, 4, 1, 8, "", None, None),
                    outputs=outputs + [transform, descriptor, order, layout, seed, columns, page, k,
                                       metadata_filter, song, upload])
    return demo


if __name__ == "__main__":
    create_app().queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", server_port=7861,
                                                           max_file_size="25mb")
