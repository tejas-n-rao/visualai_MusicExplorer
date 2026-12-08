"""Person 2: build the handcrafted-feature cache for a dataset, without touching the shared entry points.

    python scripts/handcrafted.py extract --dataset fma_pilot
    python scripts/handcrafted.py extract --dataset fma_small --rebuild
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=["extract"])
    parser.add_argument("--dataset", default="fma_pilot", help="folder under data/ (fma_pilot or fma_small)")
    parser.add_argument("--rebuild", action="store_true", help="delete the handcrafted cache and recompute")
    args = parser.parse_args()
    # Point the shared settings at the chosen dataset before they are imported.
    os.environ["MUSIC_GENOME_DATA"] = f"data/{args.dataset}"
    os.environ["MUSIC_GENOME_CACHE"] = f"cache/{args.dataset}"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from music_genome import handcrafted
    from music_genome.dataset import load_manifest

    if args.rebuild and handcrafted.cache_dir().exists():
        shutil.rmtree(handcrafted.cache_dir())
    print(json.dumps(handcrafted.build_cache(load_manifest()), indent=2))
