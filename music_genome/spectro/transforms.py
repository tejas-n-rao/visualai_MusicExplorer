"""Turn one canonical excerpt into STFT, log-Mel and CQT arrays and feature images.

Array orientation everywhere: rows are frequency (row 0 = lowest), columns are time
(column 0 = excerpt start). Only display code flips rows so low frequencies sit at the bottom.
"""
import numpy as np

from ..audio import load_audio

# Frozen settings; any change needs a new cache (see TRANSFORM_CONFIG["version"]).
SAMPLE_RATE = 22050
DURATION_S = 30
N_FFT = 2048
HOP = 512
N_MELS = 128
CQT_FMIN = 32.703  # C1
CQT_BINS = 84
CQT_BINS_PER_OCTAVE = 12
TOP_DB = 80.0
IMAGE_SHAPE = (128, 256)  # frequency rows x time columns
SILENCE_RMS = 1e-4

TRANSFORMS = ("stft", "mel", "cqt")
LABELS = {"stft": "STFT", "mel": "Mel", "cqt": "CQT"}

TRANSFORM_CONFIG = {
    "version": 1, "sample_rate": SAMPLE_RATE, "duration_s": DURATION_S,
    "excerpt_rule": "first 30 s of the canonical excerpt (same as shared load_audio); "
                    "shorter audio zero-padded to 30 s after recording valid length",
    "downmix": "mean of channels; scipy resample_poly to 22050 Hz",
    "stft": {"window": "hann", "n_fft": N_FFT, "hop_length": HOP, "center": True,
             "scale": "magnitude, amplitude_to_db"},
    "mel": {"n_fft": N_FFT, "hop_length": HOP, "n_mels": N_MELS, "fmin": 0, "fmax": SAMPLE_RATE // 2,
            "center": True, "scale": "power, power_to_db"},
    "cqt": {"hop_length": HOP, "fmin": CQT_FMIN, "n_bins": CQT_BINS,
            "bins_per_octave": CQT_BINS_PER_OCTAVE, "scale": "magnitude, amplitude_to_db"},
    "db_mapping": f"peak-relative dB per excerpt, clipped to [-{TOP_DB:g}, 0], mapped to [0, 1]; "
                  "discards absolute loudness",
    "feature_image": {"shape": list(IMAGE_SHAPE), "resize": "skimage.transform.resize order=1, anti_aliasing",
                      "dtype": "uint8 (round(x * 255))"},
    "silence_rms": SILENCE_RMS,
}


def fit_timeline(audio):
    """Pad or cut a 22,050 Hz mono signal to the fixed 30-second timeline."""
    audio = np.asarray(audio, dtype=np.float32)[:SAMPLE_RATE * DURATION_S]
    # Reject near-silent clips before any logarithm can invent structure.
    if len(audio) == 0 or float(np.sqrt(np.mean(audio ** 2))) < SILENCE_RMS:
        raise ValueError("Audio excerpt is near-silent.")
    fixed = np.zeros(SAMPLE_RATE * DURATION_S, dtype=np.float32)
    fixed[:len(audio)] = audio
    return fixed, len(audio) / SAMPLE_RATE


def load_waveform(path):
    """Decode, downmix and resample, then pad to the fixed 30-second timeline."""
    audio, _ = load_audio(path, SAMPLE_RATE, duration_s=DURATION_S)
    return fit_timeline(audio)


def to_unit(db):
    """Map peak-relative dB in [-TOP_DB, 0] to [0, 1]."""
    return (np.clip(db, -TOP_DB, 0.0) / TOP_DB + 1.0).astype(np.float32)


def native_transform(audio, name):
    """Full-resolution transform in [0, 1]; used for features and the detail plot."""
    import librosa
    if name == "stft":
        magnitude = np.abs(librosa.stft(audio, n_fft=N_FFT, hop_length=HOP, window="hann", center=True))
        db = librosa.amplitude_to_db(magnitude, ref=np.max, top_db=TOP_DB)
    elif name == "mel":
        power = librosa.feature.melspectrogram(y=audio, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP,
                                               n_mels=N_MELS, fmin=0, fmax=SAMPLE_RATE // 2, center=True)
        db = librosa.power_to_db(power, ref=np.max, top_db=TOP_DB)
    elif name == "cqt":
        magnitude = np.abs(librosa.cqt(audio, sr=SAMPLE_RATE, hop_length=HOP, fmin=CQT_FMIN,
                                       n_bins=CQT_BINS, bins_per_octave=CQT_BINS_PER_OCTAVE))
        db = librosa.amplitude_to_db(magnitude, ref=np.max, top_db=TOP_DB)
    else:
        raise ValueError(f"Unknown transform: {name}")
    if not np.isfinite(db).all():
        raise ValueError(f"{name} produced non-finite values.")
    return to_unit(db)


def feature_image(unit):
    """Resize a [0, 1] transform to the fixed grayscale feature image (uint8)."""
    from skimage.transform import resize
    small = resize(unit, IMAGE_SHAPE, order=1, anti_aliasing=True, preserve_range=True)
    return np.round(np.clip(small, 0, 1) * 255).astype(np.uint8)


def images_from_waveform(audio, names=TRANSFORMS):
    """Feature images from an already decoded 22,050 Hz signal (used by robustness tests)."""
    fixed, valid_s = fit_timeline(audio)
    return {name: feature_image(native_transform(fixed, name)) for name in names}, valid_s


def feature_images(path, names=TRANSFORMS):
    """uint8 feature images for the requested transforms from one decode of the excerpt."""
    audio, valid_s = load_waveform(path)
    return {name: feature_image(native_transform(audio, name)) for name in names}, valid_s
