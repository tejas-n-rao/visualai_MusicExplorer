"""Shared square metadata cards, grid placement and click mapping."""
import math
import random
import textwrap
from dataclasses import dataclass
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from .settings import LAYOUTS, ORDERS

TILE = 208
GAP = 8
PITCH = TILE + GAP
BACKGROUND = "#101824"
# The dot always sits beside the written genre, so colour is never the only cue.
GENRE_COLOURS = {"Rock": "#e5675f", "Electronic": "#6eb6df", "Hip-Hop": "#f2a65a", "Folk": "#9ccc65", "Pop": "#f48fb1",
                 "Instrumental": "#b59ae5", "International": "#4dd0c4", "Experimental": "#d9c26b"}


def ordered_ids(ids, order="Original", seed=42, matches=None):
    """Change track order independently of where the grid places it."""
    if order not in ORDERS:
        raise ValueError(f"Unknown order: {order}")
    result = list(ids)
    if order == "Random":
        random.Random(int(seed)).shuffle(result)
    elif order == "Similarity":
        if matches is None:
            raise ValueError("Run a query before choosing Similarity order.")
        allowed = set(ids)
        result = [track_id for track_id, _ in matches if track_id in allowed]
    return result


def scanning_cells(count, columns=4, layout="Raster"):
    """Place a fixed sequence using the lecture's five traversals."""
    if columns < 1 or layout not in LAYOUTS:
        raise ValueError("Invalid columns or grid layout.")
    rows = math.ceil(count / columns)
    if count == 0:
        return []
    if layout == "Raster":
        return [(i // columns, i % columns) for i in range(count)]
    if layout == "Zigzag":
        return [(row, col) for row in range(rows)
                for col in (range(columns) if row % 2 == 0 else range(columns - 1, -1, -1))][:count]
    if layout.startswith("Spiral"):
        cells, top, bottom, left, right = [], 0, rows - 1, 0, columns - 1
        while top <= bottom and left <= right:
            cells.extend((top, col) for col in range(left, right + 1))
            top += 1
            cells.extend((row, right) for row in range(top, bottom + 1))
            right -= 1
            if top <= bottom:
                cells.extend((bottom, col) for col in range(right, left - 1, -1))
                bottom -= 1
            if left <= right:
                cells.extend((row, left) for row in range(bottom, top - 1, -1))
                left += 1
        return (cells[::-1] if layout == "Spiral outward" else cells)[:count]
    side = 1
    while side < max(rows, columns):
        side *= 2
    cells = []
    for distance in range(side * side):
        x = y = 0
        step, value = 1, distance
        while step < side:
            rx, ry = 1 & (value // 2), 1 & (value ^ (value // 2))
            if ry == 0:
                if rx == 1:
                    x, y = step - 1 - x, step - 1 - y
                x, y = y, x
            x, y = x + step * rx, y + step * ry
            value //= 4
            step *= 2
        if y < rows and x < columns:
            cells.append((y, x))
        if len(cells) == count:
            break
    return cells


@lru_cache(maxsize=32)
def font(size):
    """Prefer a system font with accented and multilingual track names."""
    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def metadata_card(track, rank=None, score=None, selected=False, highlighted=False, tile_controls=False):
    """Show supplied metadata without inventing cover art or missing fields."""
    image = Image.new("RGB", (TILE, TILE), "#1c2b3d")
    draw = ImageDraw.Draw(image)
    colour = "#71e2c0" if selected else "#e5b66a" if highlighted else "#34465d"
    draw.rounded_rectangle((1, 1, TILE - 2, TILE - 2), radius=12, outline=colour, width=3)
    genre = track.genre_tags[0] if track.genre_tags else "No genre"
    draw.ellipse((14, 15, 23, 24), fill=GENRE_COLOURS.get(genre, "#8a9bb0"))
    draw.text((30, 13), genre[:22], font=font(12), fill="#e6edf4")
    title = textwrap.wrap(track.label, width=20)[:3]
    draw.multiline_text((14, 37), "\n".join(title), font=font(16), fill="#ffffff", spacing=3)
    draw.text((14, 107), (track.artist or "Artist unavailable")[:25], font=font(12), fill="#c0cede")
    tags = ", ".join((track.genre_tags or ())[1:] + (track.instrument_tags or ()) + (track.mood_tags or ()))
    draw.multiline_text((14, 129), "\n".join(textwrap.wrap(tags, 28)[:2]), font=font(11), fill="#c0cede")
    footer = f"{track.track_id}  |  {track.excerpt_duration_s:.0f}s"
    if rank is not None:
        footer += f"  |  #{rank}  {score:.3f}"
    if not tile_controls:
        draw.text((14, 180), footer, font=font(11), fill="#e5b66a")
    return image


@dataclass
class GridPage:
    image: Image.Image
    cells: dict
    page: int
    pages: int
    total: int

    def track_at(self, x, y):
        """Ignore gaps, empty cells and clicks outside the canvas."""
        if x < GAP or y < GAP or x >= self.image.width or y >= self.image.height:
            return None
        col, row = int((x - GAP) // PITCH), int((y - GAP) // PITCH)
        if (x - GAP) % PITCH >= TILE or (y - GAP) % PITCH >= TILE:
            return None
        return self.cells.get((row, col))


def render_grid(tracks, ids, columns=4, layout="Raster", page=1, page_size=16,
                selected_id=None, matches=None, show_path=False, show_scores=True, tile_controls=False,
                card=None):
    """All orderings and interfaces use this renderer and its click map.

    `card` lets a prong supply its own square tile (same signature as metadata_card).
    """
    card = card or metadata_card
    if not 1 <= columns <= 8 or not 1 <= page_size <= 64:
        raise ValueError("Use 1–8 columns and 1–64 tracks per page.")
    pages = max(1, math.ceil(len(ids) / page_size))
    page = max(1, min(int(page), pages))
    visible = ids[(page - 1) * page_size:page * page_size]
    rows = max(1, math.ceil(len(visible) / columns))
    canvas = Image.new("RGB", (columns * PITCH + GAP, rows * PITCH + GAP), BACKGROUND)
    lookup = {track.track_id: track for track in tracks}
    ranks = {track_id: (i + 1, score) for i, (track_id, score) in enumerate(matches or [])}
    cells = {}
    for track_id, (row, col) in zip(visible, scanning_cells(len(visible), columns, layout)):
        rank_value, score = ranks.get(track_id, (None, None))
        tile = card(lookup[track_id], rank_value if show_scores else None, score,
                    track_id == selected_id, track_id in ranks, tile_controls=tile_controls)
        canvas.paste(tile, (GAP + col * PITCH, GAP + row * PITCH))
        cells[row, col] = track_id
    if show_path and cells:
        # Trace the placement sequence in the cards' free space; keep hit testing unchanged.
        draw = ImageDraw.Draw(canvas)
        points = [(GAP + col * PITCH + TILE - 18, GAP + row * PITCH + 88) for row, col in cells]
        if len(points) > 1:
            draw.line(points, fill="#e5b66a", width=2)
        for index, (x, y) in enumerate(points, 1):
            draw.ellipse((x - 12, y - 12, x + 12, y + 12), fill="#101824", outline="#e5b66a")
            draw.text((x, y), str(index), fill="#ffffff", font=font(10), anchor="mm")
    if not visible:
        ImageDraw.Draw(canvas).text((20, 35), "No tracks match the metadata filter.", fill="white", font=font(16))
    return GridPage(canvas, cells, page, pages, len(ids))

