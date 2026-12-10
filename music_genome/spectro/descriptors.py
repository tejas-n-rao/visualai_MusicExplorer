"""Descriptors computed on numerical spectrogram images, never on decorated plots."""
import numpy as np

from ..similarity import normalise

HOG = {"orientations": 9, "pixels_per_cell": [16, 16], "cells_per_block": [2, 2], "block_norm": "L2-Hys",
       "input": "uint8 feature image / 255"}
LBP = {"P": 8, "R": 1, "method": "uniform", "bins": 10, "tiles": [4, 4],
       "pooling": "L1 histogram per tile, concatenated, then L2"}
PIXELS = {"pool": [4, 4], "shape": [32, 64], "flatten_order": "C", "normalisation": "L2",
          "input": "mean intensity of each 4x4 block in uint8 feature image / 255"}
PCA = {"input": "flattened 128x256 uint8 feature image / 255, row-major",
       "retained_variance": 0.95, "center": True, "whiten": False,
       "solver": "randomized, increasing rank until variance target is reached", "random_state": 42,
       "initial_components": 512, "iterated_power": 4, "n_oversamples": 16,
       "normalisation": "L2 after the frozen PCA projection", "version": 1}
DESCRIPTORS = ("hog", "lbp", "pixels", "pca")
LABELS = {"hog": "HOG", "lbp": "LBP", "pixels": "Spectrogram pixels", "pca": "PCA (95% variance)"}
CONFIG = {"hog": HOG, "lbp": LBP, "pixels": PIXELS, "pca": PCA}


def hog_vector(image):
    """Oriented-gradient histogram: onsets are vertical edges, held notes horizontal."""
    from skimage.feature import hog
    return hog(image.astype(np.float32) / 255.0, orientations=HOG["orientations"],
               pixels_per_cell=tuple(HOG["pixels_per_cell"]), cells_per_block=tuple(HOG["cells_per_block"]),
               block_norm=HOG["block_norm"], feature_vector=True)


def lbp_vector(image):
    """Uniform LBP code histograms over a 4x4 grid of tiles (local texture by region)."""
    from skimage.feature import local_binary_pattern
    codes = local_binary_pattern(image, LBP["P"], LBP["R"], method=LBP["method"])
    rows, cols = LBP["tiles"]
    parts = []
    for band in np.array_split(codes, rows, axis=0):
        for tile in np.array_split(band, cols, axis=1):
            counts = np.bincount(tile.astype(np.int64).ravel(), minlength=LBP["bins"])[:LBP["bins"]]
            parts.append(counts / max(counts.sum(), 1))
    return np.concatenate(parts)


def pixel_vector(image):
    """Keep coarse spectrogram intensities directly, with frequency and time aligned."""
    rows, cols = PIXELS["shape"]
    pool_y, pool_x = PIXELS["pool"]
    if image.shape != (rows * pool_y, cols * pool_x):
        raise ValueError("Pixel descriptors need the canonical 128x256 spectrogram.")
    return (image.astype(np.float32).reshape(rows, pool_y, cols, pool_x).mean(axis=(1, 3)) / 255).ravel()


def describe(image, name, pca_model=None):
    """Return a unit-length descriptor; zero-length vectors are rejected by normalise."""
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError("Descriptors need a 2D uint8 feature image.")
    if name == "hog":
        vector = hog_vector(image)
    elif name == "lbp":
        vector = lbp_vector(image)
    elif name == "pixels":
        vector = pixel_vector(image)
    elif name == "pca":
        if pca_model is None:
            raise ValueError("PCA requires a fitted reference-corpus model.")
        from .pca import project
        vector = project(image.astype(np.float32).ravel() / 255, pca_model)
    else:
        raise ValueError(f"Unknown descriptor: {name}")
    return normalise(vector)
