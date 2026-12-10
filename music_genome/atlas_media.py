"""Serve only catalog thumbnails and audio on demand for Atlas's native tooltips."""
import atexit
import io
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import unquote, urlparse

from .grid import metadata_card


def media_handler(tracks, thumbnail=metadata_card):
    lookup = {track.track_id: track for track in tracks}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_HEAD(self):
            self.respond(head=True)

        def do_GET(self):
            self.respond()

        def respond(self, head=False):
            parts = unquote(urlparse(self.path).path).strip("/").split("/")
            if len(parts) != 2 or parts[0] not in ("audio", "thumbnail") or parts[1] not in lookup:
                self.send_error(404)
                return
            track = lookup[parts[1]]
            try:
                if parts[0] == "thumbnail":
                    buffer = io.BytesIO()
                    thumbnail(track).save(buffer, format="PNG")
                    stream, mime = io.BytesIO(buffer.getvalue()), "image/png"
                    size = len(buffer.getvalue())
                else:
                    path = Path(track.audio_path)
                    stream, mime, size = path.open("rb"), mimetypes.guess_type(path)[0] or "audio/mpeg", path.stat().st_size
            except OSError:
                self.send_error(404)
                return
            with stream:
                start, end, status = 0, size - 1, 200
                requested = self.headers.get("Range")
                if requested:
                    match = re.fullmatch(r"bytes=(\d+)-(\d*)", requested)
                    if not match:
                        self.send_error(416)
                        return
                    start = int(match[1])
                    end = min(int(match[2]) if match[2] else end, end)
                    if start > end:
                        self.send_error(416)
                        return
                    status = 206
                self.send_response(status)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(end - start + 1))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "private, max-age=3600")
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                if not head:
                    stream.seek(start)
                    remaining = end - start + 1
                    try:
                        while remaining:
                            chunk = stream.read(min(65536, remaining))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        pass  # Browsers cancel range requests when the user pauses or moves.

    return Handler


def start_media_server(tracks, thumbnail=metadata_card):
    """One loopback-only daemon thread, owned by the Streamlit process."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), media_handler(tracks, thumbnail))
    Thread(target=server.serve_forever, daemon=True, name="atlas-media").start()
    atexit.register(server.server_close)
    return server
