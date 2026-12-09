"""ID-aligned reference representations shared by Atlas UI and preparation scripts."""
import hashlib
import json

import numpy as np

from .features import load_features

REPRESENTATIONS = ("CLAP", "Handcrafted")


def load_representation(name, tracks):
    """Keep the reference preprocessing; do not encode metadata or fit another scaler."""
    if name == "CLAP":
        matrix, config = load_features("CLAP", tracks)
        return tuple(tracks), matrix, config
    if name != "Handcrafted":
        raise ValueError("Choose CLAP or Handcrafted.")
    from .handcrafted import FEATURE_NAMES, HandcraftedStore

    store = HandcraftedStore(tracks)
    lookup = {track.track_id: track for track in tracks}
    source = {"config": store.spec["config"], "preprocessing": store.prep, "feature_names": FEATURE_NAMES}
    revision = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    config = {"model": "Handcrafted", "checkpoint": store.spec["representation_id"], "revision": revision,
              "projection_metric": "euclidean", "representation_config": source}
    return tuple(lookup[track_id] for track_id in store.ids), np.asarray(store.z, dtype=np.float32), config
