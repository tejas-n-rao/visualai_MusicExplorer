"""Resolve query audio independently of models, grids and interface frameworks."""
import io
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

from .audio import load_audio
from .dataset import file_hash
from .settings import AUDIO_ENABLED


@dataclass(frozen=True)
class QueryPreview:
    track_id: str
    title: str
    artist: str
    audio_path: str
    duration: float
    source: str


def query_preview(query, lookup):
    """Keep the query reference separate from the inspected result tile."""
    if not AUDIO_ENABLED or not query or query["kind"] == "text":
        return None
    if query["kind"] == "example":
        track = lookup.get(query["value"])
        if track is None:
            raise ValueError("The query song is no longer in this catalog.")
        preview = QueryPreview(track.track_id, track.label, track.artist, track.audio_path,
                               min(30, track.excerpt_duration_s), "Library song")
    elif query["kind"] == "audio":
        path = Path(query["value"])
        if not path.is_file():
            raise ValueError("Query audio is unavailable. Upload the clip again.")
        preview = QueryPreview("upload:" + file_hash(path), "Uploaded audio", "", str(path),
                               min(30, sf.info(path).duration), "Audio file")
    else:
        raise ValueError("Unknown audio query type.")
    if not Path(preview.audio_path).is_file():
        raise ValueError("Query audio is unavailable. Choose another song.")
    return preview


def preview_wav(preview):
    """Play the same bounded, mono excerpt that enters the query adapter."""
    audio, rate = load_audio(preview.audio_path, duration_s=preview.duration)
    output = io.BytesIO()
    sf.write(output, audio, rate, format="WAV", subtype="PCM_16")
    return output.getvalue()
