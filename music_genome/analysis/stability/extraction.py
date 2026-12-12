"""Build paired randomized queries using the project's frozen extractors."""
import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from music_genome import handcrafted as hc
from music_genome.audio import load_audio
from music_genome.dataset import file_hash
from music_genome.encoders import AudioEncoder
from music_genome.settings import CACHE
from music_genome.spectro import descriptors, store, transforms
from music_genome.spectro.analysis import perturb

# Gain is a linear level change. Floating-point WAV avoids clipping and quantization.
RANGES = {"gain": (-15, -3), "pitch": (1, 3), "tempo": (1.07, 1.20),
          "noise": (12, 25), "lowpass": (1800, 4500)}
SEED = 42


def sample(tracks):
    """Sample without replacement, then randomly allocate 50 songs to each treatment."""
    eligible = set.intersection(*(set(json.loads((store.ROOT / name / "track_ids.json").read_text()))
                                  for name in store.REPRESENTATIONS))
    eligible &= set(json.loads((CACHE / "handcrafted_v1/track_ids.json").read_text()))
    pool = sorted(t.track_id for t in tracks if t.track_id in eligible and t.genre_tags)
    rng = np.random.default_rng(SEED)
    ids = rng.choice(pool, 250, replace=False)
    kinds = rng.permutation(np.repeat(list(RANGES), 50))
    records = []
    for track_id, kind in zip(ids, kinds):
        value = rng.uniform(*RANGES[kind])
        if kind == "pitch" and rng.random() < .5:
            value = -value
        if kind == "tempo" and rng.random() < .5:
            value = 1 / value
        records.append(dict(track_id=str(track_id), treatment=str(kind), value=float(value),
                            noise_seed=int(rng.integers(2**31))))
    return records


def measure(tracks, plan, folder):
    """Cache each completed trial locally. The five sham trials measure re-encoding drift."""
    import torch
    torch.set_num_threads(4)
    lookup = {t.track_id: t for t in tracks}
    models = {name: AudioEncoder(name, window_batch_size=3) for name in ("CLAP", "MERT")}
    pcas = {name: store.load_pca(name)[0] for name in transforms.TRANSFORMS}
    prep = hc.HandcraftedStore(tracks).prep
    trials = [(r, False) for r in plan] + [(r, True) for r in plan[:5]]
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        wav = Path(directory) / "query.wav"
        for index, (row, sham) in enumerate(trials):
            track = lookup[row["track_id"]]
            path = folder / (track.track_id + ("_sham" if sham else "") + ".npz")
            if path.exists():
                continue
            if file_hash(track.audio_path) != track.audio_sha256:
                raise ValueError(f"Source audio changed: {track.track_id}")
            wave, rate = load_audio(track.audio_path, start_s=track.excerpt_start_s, duration_s=track.excerpt_duration_s)
            if not sham:
                wave = perturb(wave, f"{row['treatment']}:{row['value']}", rate, row["noise_seed"])
            sf.write(wav, wave[:30 * rate], rate, subtype="FLOAT")
            vectors = {name: model.encode_audio(wav) for name, model in models.items()}
            vectors["Handcrafted"] = hc.apply_preprocessing(hc.describe_file(wav), prep)[0]
            images, _ = transforms.feature_images(wav)
            for transform, image in images.items():
                for descriptor in descriptors.DESCRIPTORS:
                    vectors[f"{transform}_{descriptor}"] = descriptors.describe(image, descriptor, pcas[transform])
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez(stream, **vectors)
            temporary.replace(path)
            if index % 10 == 0:
                print(f"{index + 1}/{len(trials)} trials", flush=True)
