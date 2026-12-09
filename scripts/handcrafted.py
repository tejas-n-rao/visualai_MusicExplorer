"""Person 2: build the handcrafted-feature cache for a dataset, without touching the shared entry points.

    python scripts/handcrafted.py extract --workers 4
    python scripts/handcrafted.py validate
    python scripts/handcrafted.py extract --dataset fma_pilot --workers 1
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=["extract", "validate"])
    parser.add_argument("--dataset", default="fma_small", choices=["fma_small", "fma_pilot"], help="default: full FMA Small catalog")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9), help="parallel extraction processes (default: 4)")
    parser.add_argument("--rebuild", action="store_true", help="delete the handcrafted cache and recompute")
    args = parser.parse_args()
    # Point the shared settings at the chosen dataset before they are imported.
    os.environ["MUSIC_GENOME_DATA"] = f"data/{args.dataset}"
    os.environ["MUSIC_GENOME_CACHE"] = f"cache/{args.dataset}"
    # Keep numerical libraries from starting extra threads inside each worker.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from music_genome import handcrafted
    from music_genome.dataset import load_manifest

    if args.task == "validate":
        print(json.dumps(handcrafted.validate_cache(load_manifest()), indent=2))
        raise SystemExit(0)
    if args.rebuild and handcrafted.cache_dir().exists():
        shutil.rmtree(handcrafted.cache_dir())
    print(json.dumps(handcrafted.build_cache(load_manifest(), workers=args.workers), indent=2))
