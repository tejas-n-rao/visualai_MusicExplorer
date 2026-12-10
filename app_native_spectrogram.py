"""Person 3 native desktop app (Tkinter + Pillow) over the shared Explorer and spectrogram caches."""
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import ImageTk

from music_genome.explorer import Explorer, initial_state
from music_genome.exports import collection_csv
from music_genome.settings import LAYOUTS, ORDERS
from music_genome.spectro import descriptors, store, transforms
from music_genome.spectro.display import detail_figure, figure_image
from music_genome.spectro.native_audio import Player


class SpectrogramApp:
    def __init__(self, root, explorer):
        self.root, self.explorer, self.player = root, explorer, Player()
        self.state = {**initial_state(), "model": "mel_hog"}
        self.grid = None
        root.title("Music Genome · Spectrogram (Person 3)")
        root.geometry(f"{min(1500, root.winfo_screenwidth() - 40)}x{min(900, root.winfo_screenheight() - 80)}")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.build_controls()
        self.build_views()
        self.refresh()

    # ---- layout -------------------------------------------------------------
    def build_controls(self):
        panel = ttk.Frame(self.root, padding=8)
        panel.pack(side="left", fill="y")
        self.transform = tk.StringVar(value="mel")
        self.descriptor = tk.StringVar(value="hog")
        ttk.Label(panel, text="Transform").pack(anchor="w")
        for name in transforms.TRANSFORMS:
            ttk.Radiobutton(panel, text=transforms.LABELS[name], value=name, variable=self.transform,
                            command=self.change_space).pack(anchor="w")
        ttk.Label(panel, text="Descriptor").pack(anchor="w", pady=(8, 0))
        for name in descriptors.DESCRIPTORS:
            ttk.Radiobutton(panel, text=descriptors.LABELS[name], value=name, variable=self.descriptor,
                            command=self.change_space).pack(anchor="w")

        # Query inputs: library song or uploaded file, same Explorer.audio_query path.
        ttk.Label(panel, text="Library song").pack(anchor="w", pady=(10, 0))
        self.songs = dict(self.explorer.song_choices())
        self.song = ttk.Combobox(panel, values=list(self.songs), width=42)
        self.song.pack(anchor="w")
        ttk.Button(panel, text="Find similar (library song)", command=self.query_library).pack(fill="x", pady=2)
        ttk.Button(panel, text="Upload audio and find similar…", command=self.query_upload).pack(fill="x", pady=2)
        ttk.Button(panel, text="Find neighbours of selected tile", command=self.query_selected).pack(fill="x", pady=2)
        self.k = tk.IntVar(value=8)
        row = ttk.Frame(panel)
        row.pack(anchor="w", pady=4)
        ttk.Label(row, text="Top-K").pack(side="left")
        ttk.Spinbox(row, from_=1, to=64, textvariable=self.k, width=5, command=self.apply).pack(side="left")

        # Ordering and traversal stay separate controls, as in the shared apps.
        self.order = tk.StringVar(value="Original")
        self.layout = tk.StringVar(value="Raster")
        self.columns = tk.IntVar(value=4)
        self.filter = tk.StringVar()
        for label, variable, values in [("Track ordering", self.order, ORDERS), ("Grid traversal", self.layout, LAYOUTS)]:
            ttk.Label(panel, text=label).pack(anchor="w", pady=(8, 0))
            box = ttk.Combobox(panel, values=values, textvariable=variable, state="readonly")
            box.pack(anchor="w")
            box.bind("<<ComboboxSelected>>", lambda _event: self.apply())
        ttk.Label(panel, text="Metadata filter").pack(anchor="w", pady=(8, 0))
        entry = ttk.Entry(panel, textvariable=self.filter)
        entry.pack(anchor="w")
        entry.bind("<Return>", lambda _event: self.apply(page=1))
        row = ttk.Frame(panel)
        row.pack(anchor="w", pady=4)
        ttk.Label(row, text="Columns").pack(side="left")
        ttk.Spinbox(row, from_=2, to=6, textvariable=self.columns, width=4, command=self.apply).pack(side="left")
        row = ttk.Frame(panel)
        row.pack(fill="x", pady=4)
        ttk.Button(row, text="← Previous", command=lambda: self.move(-1)).pack(side="left", expand=True, fill="x")
        ttk.Button(row, text="Next →", command=lambda: self.move(1)).pack(side="left", expand=True, fill="x")
        ttk.Button(panel, text="Shuffle again", command=self.shuffle).pack(fill="x", pady=2)

        # One player: selected excerpt or query reference, never both.
        ttk.Label(panel, text="Playback").pack(anchor="w", pady=(10, 0))
        ttk.Button(panel, text="▶ Play selected", command=self.play_selected).pack(fill="x", pady=2)
        ttk.Button(panel, text="▶ Play query reference", command=self.play_query).pack(fill="x", pady=2)
        ttk.Button(panel, text="■ Stop", command=self.player.stop).pack(fill="x", pady=2)
        ttk.Button(panel, text="Export results CSV…", command=self.export).pack(fill="x", pady=(10, 2))
        ttk.Button(panel, text="Reset", command=self.reset).pack(fill="x", pady=2)

    def build_views(self):
        # Pack the side panel before the expanding grid so it is never clipped.
        side = ttk.Frame(self.root, padding=8, width=520)
        side.pack(side="right", fill="y")
        middle = ttk.Frame(self.root)
        middle.pack(side="left", fill="both", expand=True)
        self.status = ttk.Label(middle, padding=4)
        self.status.pack(anchor="w")
        self.canvas = tk.Canvas(middle, background="#101824", highlightthickness=0)
        scroll = ttk.Scrollbar(middle, orient="vertical", command=self.canvas.yview)
        across = ttk.Scrollbar(middle, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=scroll.set, xscrollcommand=across.set)
        scroll.pack(side="right", fill="y")
        across.pack(side="bottom", fill="x")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Button-1>", self.click)
        self.space_label = ttk.Label(side, font=("TkDefaultFont", 10, "bold"))
        self.space_label.pack(anchor="w")
        ttk.Label(side, text="Raw cosine, higher is closer; not a confidence percentage.\n"
                                    "Order uses CSLS (k=10) to demote hub tracks.").pack(anchor="w")
        self.results = tk.Listbox(side, width=64, height=12)
        self.results.pack(fill="x", pady=4)
        self.detail_label = ttk.Label(side, wraplength=500)
        self.detail_label.pack(anchor="w", pady=(8, 0))
        self.plot = ttk.Label(side)
        self.plot.pack(anchor="w")

    # ---- state transitions ----------------------------------------------------
    def apply(self, page=None):
        self.state.update(model=f"{self.transform.get()}_{self.descriptor.get()}", order=self.order.get(),
                          layout=self.layout.get(), columns=int(self.columns.get()), k=int(self.k.get()),
                          metadata_filter=self.filter.get())
        if page:
            self.state["page"] = page
        if self.state["order"] == "Similarity" and not self.state["query"]:
            self.state["order"] = "Original"
            self.order.set("Original")
        self.refresh()

    def change_space(self):
        # Re-run the same query in the newly selected cache; scores are never reused across spaces.
        self.apply()

    def run_query(self, query):
        self.state.update(query=query, order="Similarity", page=1)
        if query["kind"] == "example":
            self.state["selected_id"] = query["value"]
        self.order.set("Similarity")
        self.apply()

    def query_library(self):
        self.guard(lambda: self.run_query(self.explorer.audio_query("Library song", song_id=self.songs.get(self.song.get()))))

    def query_upload(self):
        path = filedialog.askopenfilename(filetypes=[("Audio", "*.wav *.mp3 *.flac *.ogg")])
        if path:
            if Path(path).stat().st_size > 25 * 1024**2:
                messagebox.showerror("Upload", "Choose an audio file under 25 MB.")
                return
            self.state["selected_id"] = None
            self.guard(lambda: self.run_query(self.explorer.audio_query("Audio file", audio_path=path)))

    def query_selected(self):
        if not self.state["selected_id"]:
            messagebox.showinfo("Query", "Click a spectrogram tile first.")
            return
        self.guard(lambda: self.run_query({"kind": "example", "value": self.state["selected_id"]}))

    def move(self, step):
        self.state = self.explorer.move_page(self.state, step)
        self.refresh()

    def shuffle(self):
        self.state = self.explorer.reshuffle(self.state)
        self.order.set("Random")
        self.refresh()

    def reset(self):
        self.player.stop()
        self.state = {**initial_state(), "model": "mel_hog"}
        for variable, value in [(self.transform, "mel"), (self.descriptor, "hog"), (self.order, "Original"),
                                (self.layout, "Raster"), (self.columns, 4), (self.k, 8), (self.filter, "")]:
            variable.set(value)
        self.song.set("")
        self.refresh()

    def click(self, event):
        if self.grid:
            x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
            track_id = self.grid.track_at(x, y)
            if track_id:
                self.player.stop()
                self.state["selected_id"] = track_id
                self.refresh()

    def play_selected(self):
        track = self.explorer.lookup.get(self.state["selected_id"])
        if track:
            self.guard(lambda: self.player.play(track.audio_path, min(30, track.excerpt_duration_s)))

    def play_query(self):
        preview = self.explorer.query_preview(self.state["query"])
        if preview:
            self.guard(lambda: self.player.play(preview.audio_path, preview.duration))

    def export(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="spectrogram_collection.csv")
        if path:
            Path(path).write_text(collection_csv(self.explorer, self.state), encoding="utf-8")

    def guard(self, action):
        try:
            action()
        except (ValueError, OSError, RuntimeError) as exc:
            messagebox.showerror("Music Genome", str(exc))

    # ---- rendering ------------------------------------------------------------
    def refresh(self):
        try:
            self.explorer.feature_store(self.state["model"])
            self.grid, summary, details, _ = self.explorer.build(self.state)
            _, matches = self.explorer.collection(self.state)
        except (ValueError, OSError, RuntimeError) as exc:
            messagebox.showerror("Music Genome", f"{exc}\nRun python extract_spectrograms.py if a cache is missing.")
            return
        self.state["page"] = self.grid.page
        self.status.configure(text=summary.replace(self.state["model"], store.label(self.state["model"])))
        self.photo = ImageTk.PhotoImage(self.grid.image)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.canvas.configure(scrollregion=(0, 0, self.grid.image.width, self.grid.image.height))
        self.space_label.configure(text=f"{store.label(self.state['model'])} · cosine similarity")
        self.results.delete(0, "end")
        for index, (track_id, score) in enumerate(matches or [], 1):
            self.results.insert("end", f"{index:>2}. {score:.3f}  {self.explorer.lookup[track_id].label[:48]}")
        self.show_detail(details)

    def show_detail(self, details):
        transform = store.split(self.state["model"])[0]
        track = self.explorer.lookup.get(self.state["selected_id"])
        query = self.state["query"] or {}
        if track:
            path, title = track.audio_path, track.label
            text = f"{track.label} · {track.artist or 'Artist unavailable'} · {details.get('genre_tags', '')}"
            if "cosine_similarity" in details:
                text += f"\nRank {details['similarity_rank']} · cosine {details['cosine_similarity']:.3f}"
        elif query.get("kind") == "audio":
            path, title, text = query["value"], "uploaded query", "Uploaded query clip"
        else:
            self.detail_label.configure(text="Click a tile to inspect its spectrogram.")
            self.plot.configure(image="")
            return
        try:
            image = figure_image(detail_figure(path, transform, title)[0], dpi=72)
            self.plot_photo = ImageTk.PhotoImage(image)
            self.plot.configure(image=self.plot_photo)
        except (ValueError, OSError, RuntimeError) as exc:
            text += f"\nSpectrogram unavailable: {exc}"
        self.detail_label.configure(text=text)

    def close(self):
        self.player.close()
        self.root.destroy()


def dpi_aware():
    """Sharp rendering and correct click coordinates on scaled Windows displays."""
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass


def main():
    dpi_aware()
    try:
        explorer = Explorer()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    root = tk.Tk()
    SpectrogramApp(root, explorer)
    root.mainloop()


if __name__ == "__main__":
    main()
