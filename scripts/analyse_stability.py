"""Run the seeded, paired 250-song stability study on the full audio installation."""
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from music_genome.analysis.stability import extraction
from music_genome.dataset import load_manifest, manifest_fingerprint
from music_genome.settings import CACHE, REVISIONS


def main():
    tracks = load_manifest(verify_audio=False)
    plan = extraction.sample(tracks)
    identity = [plan, manifest_fingerprint(tracks), REVISIONS, Path(extraction.__file__).read_text()]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    folder = CACHE / "stability_trials" / key
    extraction.measure(tracks, plan, folder)
    from music_genome.analysis.stability.metrics import summarize
    report = summarize(tracks, plan, folder)
    output = ROOT / "music_genome/analysis/stability/results.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=1))
    temporary.replace(output)
    from music_genome.analysis.stability.figure import save_figure
    save_figure(report, ROOT / "docs/images/stability_250.png")
    print(output)


if __name__ == "__main__":
    main()
