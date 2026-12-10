"""Prepare reference UMAP and t-SNE layouts for every registered representation."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from music_genome.dataset import load_manifest
from music_genome.atlas_sources import REPRESENTATIONS, load_representation
from music_genome.projections import compute_projection, projection_path, projection_spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=["UMAP", "t-SNE"], default=["UMAP", "t-SNE"])
    parser.add_argument("--representations", nargs="+", choices=REPRESENTATIONS, default=list(REPRESENTATIONS))
    args = parser.parse_args()
    tracks = load_manifest()
    for name in args.representations:
        source_tracks, matrix, config = load_representation(name, tracks)
        for method in args.methods:
            spec = projection_spec(source_tracks, matrix, config, method)
            start = time.perf_counter()
            print(f"Preparing {name} {method}: {len(source_tracks)} reference vectors", flush=True)
            xy = compute_projection(source_tracks, matrix, spec)
            print(f"{name} {method}: {xy.shape}, {time.perf_counter() - start:.2f}s, {projection_path(spec)}", flush=True)
