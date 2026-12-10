"""Reference-fitted PCA of full spectrogram tensors; queries never refit the model."""
import numpy as np
from sklearn.decomposition import PCA

from .descriptors import PCA as CONFIG


def project(values, model):
    """Use the stored corpus mean and components for either rows or one query."""
    return (values - model["mean"]) @ model["components"].T


def fit_reference(values, log=print):
    """Increase the PCA rank until at least 95% of full tensor variance is retained."""
    maximum = min(values.shape[0] - 1, values.shape[1])
    rank = min(CONFIG["initial_components"], maximum)
    while True:
        fitted = PCA(n_components=rank, svd_solver="randomized", random_state=CONFIG["random_state"],
                     iterated_power=CONFIG["iterated_power"], n_oversamples=CONFIG["n_oversamples"], whiten=False).fit(values)
        cumulative = np.cumsum(fitted.explained_variance_ratio_, dtype=np.float64)
        log(f"PCA rank {rank}: {cumulative[-1]:.2%} reference variance", flush=True)
        if cumulative[-1] >= CONFIG["retained_variance"]:
            count = int(np.searchsorted(cumulative, CONFIG["retained_variance"]) + 1)
            model = {"mean": fitted.mean_, "components": fitted.components_[:count].copy(),
                     "explained_variance_ratio": fitted.explained_variance_ratio_[:count].copy()}
            return model
        if rank == maximum:
            raise ValueError("PCA could not reach the requested variance; check the reference tensor.")
        rank = min(rank * 2, maximum)
