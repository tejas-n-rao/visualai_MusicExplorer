"""Reuse saved CLAP text vectors without downloading model weights."""
import json
from functools import lru_cache

import numpy as np

from ..dataset import file_hash, manifest_fingerprint
from ..features import cache_path
from ..settings import CACHE


@lru_cache(maxsize=2)
def text_bank(tracks):
    """Check that saved prompts and songs use the same CLAP space."""
    report = json.loads((CACHE / "analysis/foundation.json").read_text())
    result = report["models"]["CLAP"]
    path = CACHE / "analysis/clap_text_bank.npz"
    if (report["manifest_sha256"] != manifest_fingerprint(tracks)
            or file_hash(path) != result["semantic"]["bank_sha256"]
            or file_hash(cache_path("CLAP")) != result["feature_sha256"]):
        raise ValueError("Saved text prompts do not match this catalog.")
    with np.load(path, allow_pickle=False) as bank:
        if (str(bank["feature_sha256"]) != result["feature_sha256"]
                or str(bank["manifest_sha256"]) != report["manifest_sha256"]
                or not np.isfinite(bank["vectors"]).all()):
            raise ValueError("Invalid saved CLAP text vectors.")
        return dict(zip(bank["prompts"].tolist(), bank["vectors"]))
