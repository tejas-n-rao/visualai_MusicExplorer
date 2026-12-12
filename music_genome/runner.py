"""Launch shared entry points with an isolated FMA dataset and feature cache."""
import argparse
import os
import subprocess
import sys

from .settings import ROOT


def run(dataset):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["extract", "validate", "serve", "browser", "native", "gradio", "diagnose",
                                           "spectro-extract", "spectro-gradio", "spectro-native",
                                           "spectro-analysis", "spectro-validate", "spectro-browser",
                                           "meta-analysis"])
    args, extra = parser.parse_known_args()
    environment = {**os.environ, "MUSIC_GENOME_DATA": f"data/{dataset}",
                   "MUSIC_GENOME_CACHE": f"cache/{dataset}", "HF_HUB_OFFLINE": "1"}
    commands = {"extract": ["extract_features.py"],
                "diagnose": ["scripts/diagnose_similarity.py"],
                "validate": ["validate_local.py", "--image-prefix", dataset + "_"],
                "browser": ["scripts/check_tile_playback.py", "--url", "http://127.0.0.1:8502",
                            "--screenshot", dataset + ".png"],
                "native": ["app_native.py"], "gradio": ["app_gradio.py"],
                # Person 3 spectrogram prong.
                "spectro-extract": ["extract_spectrograms.py"],
                "spectro-gradio": ["app_gradio_spectrogram.py"],
                "spectro-native": ["app_native_spectrogram.py"],
                "spectro-analysis": ["scripts/spectro_analysis.py"],
                "meta-analysis": ["scripts/meta_analysis.py"],
                "spectro-validate": ["scripts/validate_spectrograms.py"],
                "spectro-browser": ["scripts/check_spectrogram_ui.py"],
                "serve": ["-m", "streamlit", "run", "app_streamlit.py", "--server.address", "127.0.0.1",
                          "--server.port", "8502", "--server.headless", "true"]}
    try:
        result = subprocess.run([sys.executable, *commands[args.task], *extra], cwd=ROOT, env=environment)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    sys.exit(result.returncode)
