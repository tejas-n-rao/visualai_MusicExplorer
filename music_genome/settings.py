"""Keep paths and model choices in one place."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / os.environ.get("MUSIC_GENOME_DATA", "data/fma_small")
CACHE = ROOT / os.environ.get("MUSIC_GENOME_CACHE", "cache/fma_small")
MANIFEST = DATA / "metadata.csv"
DATABASE = os.environ.get("MUSIC_GENOME_DATABASE", "")
AUDIO_ENABLED = not bool(DATABASE)
if DATABASE:
    # Restore the common cache layout once; every representation keeps its usual loader.
    import hashlib
    from .portable.database import materialize

    bundle = Path(DATABASE).expanduser().resolve()
    identity = hashlib.sha256(str(bundle).encode()).hexdigest()[:16]
    destination = ROOT / os.environ.get("MUSIC_GENOME_PORTABLE_CACHE", f"cache/portable/{identity}")
    DATA, CACHE = materialize(bundle, destination)
    MANIFEST = DATA / "metadata.csv"
MODELS = {"CLAP": "laion/larger_clap_general", "MERT": "m-a-p/MERT-v1-95M"}
# Pin weights and MERT custom code for reproducible corpus/query encoding.
REVISIONS = {"CLAP": "16c8cc3159a3c8a31e8ff5ef1f66b0d9ab3667db",
             "MERT": "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5"}
ORDERS = ["Original", "Random", "Similarity"]
LAYOUTS = ["Raster", "Hilbert", "Zigzag", "Spiral inward", "Spiral outward"]
TAG_GROUPS = {"Genre": "genre_tags", "Instrument": "instrument_tags", "Mood": "mood_tags"}

# Keep model downloads inside the project.
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

