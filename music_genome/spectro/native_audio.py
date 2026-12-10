"""One local audio player for the native app: decode via the shared loader, play a WAV."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import soundfile as sf

from ..audio import load_audio


class Player:
    """Plays one excerpt at a time; starting another stops the previous one."""

    def __init__(self):
        self.folder = tempfile.TemporaryDirectory(prefix="spectro-audio-")
        self.process = None

    def play(self, path, duration_s=30):
        self.stop()
        audio, rate = load_audio(path, duration_s=duration_s)
        wav = Path(self.folder.name) / "playing.wav"
        sf.write(wav, audio, rate, subtype="PCM_16")
        if sys.platform == "win32":
            import winsound
            winsound.PlaySound(str(wav), winsound.SND_FILENAME | winsound.SND_ASYNC)
            return
        command = ["afplay"] if sys.platform == "darwin" else (
            ["paplay"] if shutil.which("paplay") else ["aplay", "-q"])
        if not shutil.which(command[0]):
            raise RuntimeError(f"No audio player found ({command[0]}); install one to enable playback.")
        self.process = subprocess.Popen([*command, str(wav)])

    def stop(self):
        if sys.platform == "win32":
            import winsound
            winsound.PlaySound(None, 0)
        if self.process and self.process.poll() is None:
            self.process.terminate()
        self.process = None

    def close(self):
        self.stop()
        self.folder.cleanup()
