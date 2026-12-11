"""CLAP text/audio correspondence with explicit prompts and no fitted text classifier."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from .metrics import labels_for

TEMPLATES = ("This is a recording of {} music.", "A song in the {} genre.", "The sound of {} music.")
DESCRIPTIONS = ("Instrumental piano music", "Music with a singing voice", "Fast energetic music with drums",
                "Slow calm acoustic music", "Electronic music with synthesizers", "Distorted electric guitar music")


def analyse(matrix, tracks, encoder):
    """Compare audio with genre text, prompt paraphrases and open musical descriptions."""
    labels = labels_for(tracks)
    genres = sorted(set(labels) - {"Unknown"})
    if len(genres) < 2:
        raise ValueError("Language evaluation needs at least two known genres.")
    prompts = [template.format(genre) for template in TEMPLATES for genre in genres]
    vectors = np.stack([encoder.encode_text(prompt) for prompt in prompts + list(DESCRIPTIONS)])
    text = vectors[:len(prompts)].reshape(len(TEMPLATES), len(genres), -1)
    ensemble = text.mean(0)
    ensemble /= np.linalg.norm(ensemble, axis=1, keepdims=True)
    cosine = matrix @ ensemble.T
    predicted = np.array(genres)[np.argmax(cosine, axis=1)]
    known = labels != "Unknown"
    rows = []
    for template, bank in zip(TEMPLATES, text):
        guess = np.array(genres)[np.argmax(matrix @ bank.T, axis=1)]
        rows.append({"template": template, "balanced_accuracy": float(balanced_accuracy_score(labels[known], guess[known])),
                     "agreement_with_ensemble": float(np.mean(guess[known] == predicted[known]))})
    top = np.sort(cosine, axis=1)
    descriptions = []
    for prompt, vector in zip(DESCRIPTIONS, vectors[len(prompts):]):
        scores = matrix @ vector
        order = np.argsort(-scores)[:8]
        descriptions.append({"prompt": prompt, "results": [{"track_id": tracks[i].track_id,
            "song": tracks[i].label, "artist": tracks[i].artist, "genre": labels[i], "cosine": float(scores[i])} for i in order]})
    text_retrieval = []
    for j, genre in enumerate(genres):
        order = np.argsort(-cosine[:, j])[:min(10, len(tracks))]
        text_retrieval.append({"genre": genre, "precision_at_10": float(np.mean(labels[order] == genre)),
                               "random_baseline": float(np.mean(labels == genre))})
    return {"genres": genres, "prompts": prompts, "templates": rows, "text_retrieval": text_retrieval,
            "balanced_accuracy": float(balanced_accuracy_score(labels[known], predicted[known])),
            "macro_f1": float(f1_score(labels[known], predicted[known], average="macro", zero_division=0)),
            "confusion": confusion_matrix(labels[known], predicted[known], labels=genres).tolist(),
            "mean_cosine_by_genre": [[float(cosine[labels == genre, j].mean()) for j in range(len(genres))] for genre in genres],
            "median_top_two_margin": float(np.median(top[known, -1] - top[known, -2])),
            "descriptions": descriptions}
