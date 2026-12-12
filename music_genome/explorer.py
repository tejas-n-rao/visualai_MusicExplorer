"""One controller for ordering, queries, selection and all three interfaces."""
import math
from pathlib import Path

from .dataset import file_hash, filter_tracks, load_manifest, metadata, tag_choices
from .encoders import AudioEncoder
from .features import load_features
from .grid import ordered_ids, render_grid
from .similarity import rank, score_baseline
from .playback import query_preview
from .spectro import store as spectro_store


def initial_state():
    return {"model": "CLAP", "order": "Original", "layout": "Raster", "seed": 42,
            "columns": 4, "page": 1, "page_size": 16, "k": 8, "metadata_filter": "",
            "tag_group": "Genre", "tag": "", "show_path": False, "compare": False,
            "compare_layout": "Hilbert", "selected_id": None, "query": None}


class Explorer:
    def __init__(self, tracks=None):
        self.tracks = tracks if tracks is not None else load_manifest()
        self.lookup = {t.track_id: t for t in self.tracks}
        self.ids = [t.track_id for t in self.tracks]
        self.features, self.encoders, self.results = {}, {}, {}
        self.score_baselines = {}

    def song_choices(self):
        """Give every interface searchable labels with unambiguous track IDs."""
        return sorted([(f"{t.label} — {t.artist or 'Artist unavailable'} [{t.track_id}]", t.track_id)
                       for t in self.tracks], key=lambda item: item[0].casefold())

    def tag_choices(self, group="Genre"):
        return tag_choices(self.tracks, group)

    def query_preview(self, query):
        """All interfaces resolve the active reference through this adapter."""
        return query_preview(query, self.lookup)

    def feature_store(self, model):
        """Load one feature space; spectrogram spaces may cover a subset of valid IDs."""
        if model not in self.features:
            loader = spectro_store.load_features if model in spectro_store.REPRESENTATIONS else load_features
            self.features[model] = loader(model, self.tracks)
        return self.features[model]

    def encoder(self, model):
        """Corpus and query vectors come from the same adapter for each space."""
        if model not in self.encoders:
            self.encoders[model] = (spectro_store.SpectrogramEncoder(model)
                                    if model in spectro_store.REPRESENTATIONS else AudioEncoder(model))
        return self.encoders[model]

    def card(self, model):
        """Person 3 tiles show the active spectrogram; other spaces keep metadata cards."""
        if model not in spectro_store.REPRESENTATIONS:
            return None
        from .spectro.display import card_renderer
        transform = spectro_store.split(model)[0]
        return card_renderer(transform, spectro_store.load_images(transform, self.tracks))

    def score_baseline(self, model):
        """Keep descriptive score context specific to the active feature space."""
        self.feature_store(model)
        if model not in self.score_baselines:
            self.score_baselines[model] = score_baseline(self.features[model][0])
        return self.score_baselines[model]

    def audio_query(self, source, song_id=None, audio_path=None):
        """Resolve library/file input to the existing retrieval types."""
        if source == "Library song":
            if song_id not in self.lookup:
                raise ValueError("Choose a song from the library list first.")
            return {"kind": "example", "value": song_id}
        if source == "Audio file":
            if not audio_path or not Path(audio_path).is_file():
                raise ValueError("Upload an audio file first.")
            return {"kind": "audio", "value": str(audio_path)}
        raise ValueError("Choose Library song or Audio file as the query source.")

    def retrieve(self, model, query):
        """Load reference caches first; only new text/audio queries load a model."""
        matrix, config = self.feature_store(model)
        ids = config.get("track_ids", self.ids)
        kind, value = query["kind"], query["value"]
        if kind == "text" and model != "CLAP":
            raise ValueError("Text search is available with CLAP only. Reset the query to use MERT.")
        key = (model, kind, file_hash(value) if kind == "audio" else value)
        if key in self.results:
            return self.results[key]
        excluded = None
        if kind == "example":
            if value not in self.lookup:
                raise ValueError("Select an available track first.")
            if value not in ids:
                raise ValueError(f"This track has no {model} features (extraction failed); choose another.")
            vector = matrix[ids.index(value)]
            excluded = value
        elif kind in ("text", "audio"):
            from .settings import AUDIO_ENABLED
            if not AUDIO_ENABLED:
                from .portable.prompts import text_bank
                bank = text_bank(tuple(self.tracks)) if kind == "text" else {}
                if kind != "text" or value not in bank:
                    raise ValueError("Use a library song or a saved CLAP prompt in representations-only mode.")
                vector = bank[value]
            else:
                encoder = self.encoder(model)
                if any(encoder.config[key] != config[key] for key in encoder.config):
                    raise ValueError("Query encoder differs from the feature cache. Extract features again.")
                vector = encoder.encode_text(value) if kind == "text" else encoder.encode_audio(value)
        else:
            raise ValueError(f"Unknown query type: {kind}")
        matches = rank(matrix, vector, ids, len(ids), exclude_id=excluded, offsets=config.get("csls_offsets"))
        # Bound query history so uploaded queries do not grow memory indefinitely.
        if len(self.results) >= 32:
            self.results.pop(next(iter(self.results)))
        self.results[key] = matches
        return matches

    def collection(self, state):
        """Resolve filtering and ranking once for grids, comparison and export."""
        state = {**initial_state(), **state}
        filtered = filter_tracks(self.tracks, state["metadata_filter"], state["tag_group"], state["tag"])
        allowed = {t.track_id for t in filtered}
        matches = None
        if state["query"]:
            matches = [(track_id, score) for track_id, score in self.retrieve(state["model"], state["query"])
                       if track_id in allowed][:int(state["k"])]
        ids = ordered_ids([t.track_id for t in filtered], state["order"], state["seed"], matches)
        return ids, matches

    def move_page(self, state, step):
        """Clamp previous/next navigation to the current filtered collection."""
        state = {**initial_state(), **state}
        ids, _ = self.collection(state)
        if not 1 <= int(state["page_size"]) <= 64:
            raise ValueError("Use 1–64 tracks per page.")
        pages = max(1, math.ceil(len(ids) / int(state["page_size"])))
        current = max(1, min(int(state["page"]), pages))
        return {**state, "page": max(1, min(current + step, pages))}

    def reshuffle(self, state):
        """Change the seeded order while retaining the active query and selection."""
        return {**state, "order": "Random", "seed": int(state["seed"]) + 1, "page": 1}

    def comparison(self, state):
        """Render the same sequence, page and scores with a second traversal."""
        if not state.get("compare"):
            return None
        return self.build({**state, "layout": state.get("compare_layout", "Hilbert")})[0]

    def build(self, state):
        """Retain the query while changing layout, page, seed or metadata filters."""
        state = {**initial_state(), **state}
        ids, matches = self.collection(state)
        grid = render_grid(self.tracks, ids, int(state["columns"]), state["layout"],
                           int(state["page"]), page_size=int(state["page_size"]),
                           selected_id=state["selected_id"], matches=matches, show_path=state["show_path"],
                           show_scores=state.get("show_scores", True), tile_controls=state.get("tile_controls", False),
                           card=self.card(state["model"]))
        query_label = state["query"]["kind"] if state["query"] else "none"
        summary = (f"{len(self.tracks)} tracks · {len(grid.cells)} visible / {grid.total} shown · page {grid.page}/{grid.pages} · "
                   f"{state['model']} / cosine · query: {query_label} · "
                   f"{state['order']} / {state['layout']} · {state['page_size']} per page")
        details, audio = {}, None
        if state["selected_id"] in self.lookup:
            track = self.lookup[state["selected_id"]]
            details = metadata(track)
            details["active_model"] = state["model"]
            details["metric"] = "cosine similarity (not a probability)"
            for index, (track_id, score) in enumerate(matches or []):
                if track_id == track.track_id:
                    details.update(similarity_rank=index + 1, cosine_similarity=score)
            if Path(track.audio_path).is_file():
                audio = track.audio_path
        return grid, summary, details, audio

