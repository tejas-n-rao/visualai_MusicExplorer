"""Compute reusable full-catalog foundation diagnostics and optional CLAP language probes."""
import argparse
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from music_genome.dataset import load_manifest, manifest_fingerprint, file_hash
from music_genome.features import load_features, cache_path
from music_genome.settings import CACHE
from music_genome.analysis.foundation import metrics, language


def run(include_language=True):
    tracks = load_manifest()
    report = {"schema": 1, "manifest_sha256": manifest_fingerprint(tracks), "seed": 42, "models": {}}
    for name in ("CLAP", "MERT"):
        print(f"Analysing {name}…", flush=True)
        matrix, config = load_features(name, tracks)
        result = {"config": config, "feature_sha256": file_hash(cache_path(name)), "artist_probe": metrics.artist_probe(matrix, tracks)}
        if name == "CLAP" and include_language:
            from music_genome.encoders import AudioEncoder
            print("Encoding CLAP language prompts with the pinned offline checkpoint…", flush=True)
            encoder = AudioEncoder("CLAP")
            if any(encoder.config[key] != config[key] for key in encoder.config):
                raise ValueError("CLAP text encoder and reference cache configurations differ.")
            result["language"] = language.analyse(matrix, tracks, encoder)
            del encoder
        report["models"][name] = result
    folder = CACHE / "analysis"
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / "foundation.tmp"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(folder / "foundation.json")
    print(f"Saved {folder / 'foundation.json'}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--without-language", action="store_true")
    run(not parser.parse_args().without_language)
