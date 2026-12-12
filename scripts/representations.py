"""Build, inspect, share or launch the audio-free SQLite catalog."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    build = sub.add_parser("build", help="Package the existing full-catalog caches")
    build.add_argument("--output", type=Path, default=ROOT / "cache/exports/music_genome.sqlite")
    for task in ("inspect", "serve", "collaborator-zip", "extract"):
        command = sub.add_parser(task)
        command.add_argument("--database", type=Path, required=True)
        if task == "serve":
            command.add_argument("--port", type=int, default=8502)
        if task in ("extract", "collaborator-zip"):
            command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.task == "build":
        from music_genome.portable.bundle import build
        from music_genome.settings import DATA, CACHE
        report = build(args.output, DATA, CACHE)
        print(json.dumps({"database": str(args.output.resolve()), "bytes": args.output.stat().st_size,
                          "catalog_tracks": report["catalog_tracks"], "common_tracks": len(report["common_track_ids"])}))
    elif args.task == "inspect":
        from music_genome.portable.database import connect
        with connect(args.database) as connection:
            info = {key: json.loads(value) for key, value in connection.execute("SELECT key, value FROM info")}
            info["common_tracks"] = len(info.pop("common_track_ids"))
            info["integrity_check"] = connection.execute("PRAGMA quick_check").fetchone()[0]
            print(json.dumps(info, indent=2))
    elif args.task == "collaborator-zip":
        from music_genome.portable.bundle import collaborator_zip
        collaborator_zip(args.database, args.output)
        print(args.output.resolve())
    elif args.task == "extract":
        from music_genome.portable.database import materialize
        print(materialize(args.database, args.output))
    else:
        # Settings restores the bundle before importing any feature or UI modules.
        from music_genome.portable.database import connect
        with connect(args.database):
            pass
        environment = {**os.environ, "MUSIC_GENOME_DATABASE": str(args.database.resolve()), "HF_HUB_OFFLINE": "1"}
        try:
            result = subprocess.run([sys.executable, "-m", "streamlit", "run", "app_streamlit.py",
                "--server.address", "127.0.0.1", "--server.port", str(args.port), "--server.headless", "true"],
                cwd=ROOT, env=environment)
        except KeyboardInterrupt:
            raise SystemExit(130) from None
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
