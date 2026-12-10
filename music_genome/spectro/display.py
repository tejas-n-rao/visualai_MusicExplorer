"""Display-only rendering: spectrogram tiles and the enlarged plot with real axes.

Colour maps live here only. Descriptors never see these images.
"""
from functools import lru_cache

import numpy as np
from PIL import Image

from ..grid import TILE
from . import transforms

SPECTRUM_BOX = (0, 0, TILE, TILE)


@lru_cache(maxsize=1)
def colour_table():
    """Fixed 256-entry magma table so every tile shares one colour scale."""
    try:
        from matplotlib import colormaps
        return (colormaps["magma"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    except ImportError:
        grey = np.arange(256, dtype=np.uint8)
        return np.stack([grey] * 3, axis=1)


def colourise(image):
    """uint8 feature image (row 0 = low frequency) -> RGB with low frequencies at the bottom."""
    return Image.fromarray(colour_table()[np.flipud(np.asarray(image))])


def spectrogram_card(track, image, transform, rank=None, score=None, selected=False,
                     highlighted=False, tile_controls=False):
    """Image-only square; the browser adds metadata and playback on hover."""
    if image is None:
        return Image.new("RGB", (TILE, TILE), "#101824")
    return colourise(image).resize((TILE, TILE), Image.Resampling.BILINEAR)


def card_renderer(transform, images):
    """Adapter with the shared render_grid card signature."""
    def render(track, rank=None, score=None, selected=False, highlighted=False, tile_controls=False):
        image = images.get(track.track_id, (None, None))[0]
        return spectrogram_card(track, image, transform, rank, score, selected, highlighted, tile_controls)
    return render


def detail_figure(path, transform, title=""):
    """Full-resolution transform with time/frequency axes, colour bar and valid duration."""
    import librosa.display
    from matplotlib.figure import Figure
    audio, valid_s = transforms.load_waveform(path)
    unit = transforms.native_transform(audio, transform)
    db = (unit - 1.0) * transforms.TOP_DB
    figure = Figure(figsize=(7, 3.2), layout="constrained")
    axis = figure.subplots()
    common = {"sr": transforms.SAMPLE_RATE, "hop_length": transforms.HOP, "x_axis": "time", "ax": axis,
              "cmap": "magma", "vmin": -transforms.TOP_DB, "vmax": 0}
    if transform == "stft":
        mesh = librosa.display.specshow(db, y_axis="linear", **common)
    elif transform == "mel":
        mesh = librosa.display.specshow(db, y_axis="mel", fmax=transforms.SAMPLE_RATE // 2, **common)
    else:
        mesh = librosa.display.specshow(db, y_axis="cqt_hz", fmin=transforms.CQT_FMIN,
                                        bins_per_octave=transforms.CQT_BINS_PER_OCTAVE, **common)
    if valid_s < transforms.DURATION_S - 0.05:
        axis.axvline(valid_s, color="#71e2c0", linestyle="--", linewidth=1, label=f"valid audio ends {valid_s:.1f}s")
        axis.legend(loc="upper right", fontsize=7)
    axis.set_title(f"{transforms.LABELS[transform]} · {title}"[:80], fontsize=10)
    figure.colorbar(mesh, ax=axis, format="%+2.0f dB", label="peak-relative dB")
    return figure, valid_s


def figure_image(figure, dpi=110):
    """Rasterise a Matplotlib figure for interfaces that show PIL images."""
    import io
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")
