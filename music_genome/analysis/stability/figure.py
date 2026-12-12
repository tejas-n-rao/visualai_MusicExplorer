"""Render a shareable summary of the paired study from its saved metrics."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .extraction import RANGES


def save_figure(report, path):
    spaces = [r["space"] for r in report["paired"] if r["edit"] == "All"]
    lookup = {(r["space"], r["edit"]): r for r in report["paired"]}
    edits = list(RANGES)
    figure = Figure(figsize=(12, 7.8), layout="constrained")
    identity, change = figure.subplots(1, 2, sharey=True)
    panels = [(identity, "identity", "Same song ranks first", "Blues", 0, 1),
              (change, "precision_change", "Change in same-genre neighbours", "RdBu", None, None)]
    for axis, field, title, cmap, low, high in panels:
        values = np.array([[lookup[space, edit][field] for edit in edits] for space in spaces])
        if field == "precision_change":
            high = max(.01, abs(values).max())
            low = -high
        image = axis.imshow(values, cmap=cmap, vmin=low, vmax=high, aspect="auto")
        for (i, j), value in np.ndenumerate(values):
            color = image.cmap(image.norm(value))
            ink = "white" if np.dot(color[:3], [.21, .72, .07]) < .50 else "#202428"
            label = f"{value:.0%}" if field == "identity" else f"{100*value:+.1f}"
            axis.text(j, i, label, ha="center", va="center", color=ink, fontsize=8)
        axis.set_xticks(range(len(edits)), [e.title() for e in edits])
        axis.set_yticks(range(len(spaces)), [s.replace("_", " ").upper() for s in spaces])
        axis.set_xlabel("Audio modification (50 songs each)")
        axis.set_title(title)
        axis.tick_params(length=0)
        legend = figure.colorbar(image, ax=axis, shrink=.65, orientation="horizontal")
        legend.ax.xaxis.set_major_formatter(PercentFormatter(1))
        legend.set_label("Original retrieved at rank 1" if field == "identity" else "Edited minus clean precision@10 (percentage points)")
    identity.set_ylabel("Frozen representation")
    figure.suptitle("250 songs under five randomized audio modifications", fontsize=16)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
