"""Vector-space interventions and listening paths; no claim to decode embeddings."""
import io
import numpy as np
import soundfile as sf
from music_genome.audio import load_audio
from music_genome.similarity import normalise


def interpolate(a, b, steps=5):
    """Normalised linear interpolation: convex mixtures stay comparable by cosine."""
    if not 2 <= steps <= 12:
        raise ValueError("Use 2–12 steps.")
    points = []
    for weight in np.linspace(0, 1, steps):
        mixed = (1-weight)*a + weight*b
        if np.linalg.norm(mixed) < 1e-8:
            raise ValueError("Opposite endpoints have an undefined normalised midpoint; choose other songs.")
        points.append(normalise(mixed))
    return np.stack(points)


def path_targets(matrix, waypoint_rows, steps=5):
    """One shared sequence of intended vectors for guided and random comparisons."""
    if not 2 <= len(waypoint_rows) <= 4 or len(set(waypoint_rows)) != len(waypoint_rows):
        raise ValueError("Choose 2–4 distinct waypoints.")
    parts=[]
    for segment, (start, end) in enumerate(zip(waypoint_rows, waypoint_rows[1:])):
        path = interpolate(matrix[start], matrix[end], steps)
        parts.append(path[1:] if segment else path)
    return np.concatenate(parts)


def route_scores(matrix, rows, targets, first, last):
    """Score each route's step against the identical intended target at that step."""
    if len(rows)!=len(targets):
        raise ValueError('Route and interpolation targets must have equal lengths.')
    actual = matrix[rows]
    return {"Step": list(range(len(rows))),
        "Cosine to start song": (actual @ matrix[first]).tolist(),
        "Cosine to end song": (actual @ matrix[last]).tolist(),
        "Fit to interpolated target": np.sum(actual*targets, axis=1).tolist()}


def bridge(matrix, waypoint_rows, steps=5):
    """Snap interpolated targets to unused library songs, preserving all waypoints."""
    targets=path_targets(matrix,waypoint_rows,steps)
    fixed={i*(steps-1):row for i,row in enumerate(waypoint_rows)}
    used=set(waypoint_rows)
    selected=[]
    for index,target in enumerate(targets):
        if index in fixed: row=fixed[index]
        else:
            order=np.argsort(-(matrix@target),kind='stable')
            available=[int(i) for i in order if i not in used]
            if not available: raise ValueError('Not enough distinct library songs; reduce steps.')
            row=available[0]
        used.add(row)
        selected.append(row)
    return selected,route_scores(matrix,selected,targets,waypoint_rows[0],waypoint_rows[-1])


def steer(audio_vector, source_text, target_text, strength):
    """Move a song toward a text contrast; strength 0 preserves the original vector."""
    direction = target_text-source_text
    length = np.linalg.norm(direction)
    if length < 1e-8:
        raise ValueError("Text directions are identical.")
    return normalise(audio_vector + float(strength)*direction/length)


def random_bridge(count, first, last, length, seed=42):
    """Same endpoints and number of songs; uniformly sample distinct middle songs."""
    if first == last or not 2 <= length <= count:
        raise ValueError("Use distinct endpoints and a playlist that fits the catalog.")
    candidates=np.array([i for i in range(count) if i not in (first,last)])
    middle=np.random.default_rng(seed).choice(candidates,length-2,replace=False).tolist()
    return [first,*middle,last]


def montage_with_timeline(tracks, seconds=4, fade=.5, rate=16000):
    """Return the crossfade and its sample-derived track intervals together."""
    if not tracks or seconds <= 0 or fade < 0 or rate <= 0:
        raise ValueError("Choose tracks, positive duration/rate and nonnegative crossfade.")
    chunks = [load_audio(t.audio_path, rate, t.excerpt_start_s, min(seconds,t.excerpt_duration_s))[0] for t in tracks]
    output = chunks[0]
    segments=[dict(track_id=t.track_id,title=t.label,artist=t.artist,start=0.,end=len(chunk)/rate,fade_in=0.,fade_out=0.) for t,chunk in zip(tracks,chunks)]
    for index,chunk in enumerate(chunks[1:],1):
        # Keep fades local to adjacent source excerpts, even for very short tracks.
        n = min(int(rate*fade), len(chunks[index-1])//2, len(chunk)//2)
        start=(len(output)-n)/rate
        segments[index].update(start=start,end=start+len(chunk)/rate,fade_in=n/rate)
        segments[index-1]['fade_out']=n/rate
        if n:
            weight = np.linspace(0, 1, n, dtype=np.float32)
            output = np.concatenate([output[:-n], output[-n:]*(1-weight)+chunk[:n]*weight, chunk[n:]])
        else: output = np.concatenate([output, chunk])
    # Peak attenuation only prevents clipping; source files are never changed.
    output = output/max(1., float(np.max(np.abs(output))))
    buffer = io.BytesIO()
    sf.write(buffer, output, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue(),segments


def montage(tracks, seconds=4, fade=.5, rate=16000):
    """Compatibility adapter for callers needing just the WAV."""
    return montage_with_timeline(tracks,seconds,fade,rate)[0]
