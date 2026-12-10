"""ID-aligned reference representations shared by Atlas UI and preparation scripts."""
import hashlib
import json

import numpy as np

from .features import load_features
from .spectro import store as spectrograms

REPRESENTATIONS = ("CLAP", "MERT", "Handcrafted", *spectrograms.REPRESENTATIONS)


def representation_label(name):
    """Use readable labels while keeping stable cache names."""
    return spectrograms.label(name) if name in spectrograms.REPRESENTATIONS else name


def load_representation(name, tracks):
    """Keep the reference preprocessing; do not encode metadata or fit another scaler."""
    if name in ("CLAP", "MERT"):
        matrix, config = load_features(name, tracks)
        return tuple(tracks), matrix, config
    if name in spectrograms.REPRESENTATIONS:
        matrix, spec = spectrograms.load_features(name, tracks)
        lookup = {track.track_id: track for track in tracks}
        source = {key: value for key, value in spec.items() if key not in ("track_ids", "csls_offsets")}
        revision = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
        config = {"model": name, "checkpoint": "spectrogram_v2", "revision": revision,
                  "projection_metric": "cosine", "representation_config": source}
        return tuple(lookup[track_id] for track_id in spec["track_ids"]), matrix, config
    if name != "Handcrafted":
        raise ValueError("Choose a registered Atlas representation.")
    from .handcrafted import FEATURE_NAMES, HandcraftedStore

    store = HandcraftedStore(tracks)
    lookup = {track.track_id: track for track in tracks}
    source = {"config": store.spec["config"], "preprocessing": store.prep, "feature_names": FEATURE_NAMES}
    revision = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    config = {"model": "Handcrafted", "checkpoint": store.spec["representation_id"], "revision": revision,
              "projection_metric": "euclidean", "representation_config": source}
    return tuple(lookup[track_id] for track_id in store.ids), np.asarray(store.z, dtype=np.float32), config
