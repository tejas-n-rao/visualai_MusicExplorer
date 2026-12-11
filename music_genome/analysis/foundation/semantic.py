"""Controlled text contrasts and prompt composition in the pinned CLAP space."""
import numpy as np

CONTRASTS = {
    "Acoustic → electronic": ("A recording of acoustic music.", "A recording of electronic music."),
    "Slow → fast": ("A recording of slow music.", "A recording of fast music."),
    "Instrumental → vocals": ("Instrumental music without singing.", "Music with a singing voice."),
    "Piano → guitar": ("Music played on a piano.", "Music played on a guitar."),
    "Calm → energetic": ("Calm relaxing music.", "Energetic intense music."),
    "Negation: with → without drums": ("Music with drums.", "Music without drums."),
    "Happy → sad": ("Happy joyful music.", "Sad melancholic music."),
    "Bright → dark": ("Music with a bright sparkling timbre.", "Music with a dark muted timbre."),
    "Soft → loud": ("Soft quiet music.", "Loud powerful music."),
    "Sparse → dense": ("Sparse music with few instruments.", "Dense layered music with many instruments."),
    "Smooth → distorted": ("Music with a smooth clean sound.", "Music with a rough distorted sound."),
    "Percussion → melody": ("Music dominated by percussion and rhythm.", "Music dominated by a clear melody."),
    "Strings → brass": ("Music played on orchestral string instruments.", "Music played on brass instruments."),
    "Live → studio": ("A live concert recording with an audience.", "A clean studio music recording."),
    "Jazz → rock": ("A recording of jazz music.", "A recording of rock music."),
    "Classical → hip-hop": ("A recording of classical music.", "A recording of hip-hop music."),
}


def direction_prompts(contrast, reverse=False):
    """Reversal swaps the exact same prompt vectors, so the direction changes sign."""
    source,target=CONTRASTS[contrast]
    return (target,source) if reverse else (source,target)
COMPOSITIONS = (
    ("Piano + fast", "Piano music.", "Fast music.", "Fast piano music."),
    ("Electronic + calm", "Electronic music.", "Calm relaxing music.", "Calm relaxing electronic music."),
    ("Guitar + vocals", "Guitar music.", "Music with a singing voice.", "Guitar music with a singing voice."),
)


def prepare(matrix, tracks, encoder):
    """Cache a reusable text bank and quantify changes of retrieved sets, not attribute truth."""
    prompts = sorted({p for pair in CONTRASTS.values() for p in pair} | {p for row in COMPOSITIONS for p in row[1:]})
    bank = np.stack([encoder.encode_text(p) for p in prompts])
    lookup = {p:bank[i] for i,p in enumerate(prompts)}
    k = min(20,len(tracks))
    def top(prompt): return np.argsort(-(matrix@lookup[prompt]),kind="stable")[:k]
    def examples(indices):
        return [{"track_id":tracks[i].track_id,"song":tracks[i].label,"genre":(tracks[i].genre_tags or ("Unknown",))[0]} for i in indices[:8]]
    contrasts=[]
    for label,(a,b) in CONTRASTS.items():
        first,second = top(a),top(b)
        delta = matrix@(lookup[b]-lookup[a])
        contrasts.append({"contrast":label,"source_prompt":a,"target_prompt":b,
            "text_cosine":float(lookup[a]@lookup[b]),"top20_overlap":float(len(set(first)&set(second))/k),
            "largest_target_shift":examples(np.argsort(-delta)),"largest_source_shift":examples(np.argsort(delta)),
            "source_examples":examples(first),"target_examples":examples(second)})
    compositions=[]
    for label,a,b,combined in COMPOSITIONS:
        first,second,joint=top(a),top(b),top(combined)
        agreement=[len(set(joint)&set(other))/k for other in (first,second)]
        compositions.append({"composition":label,"first_prompt":a,"second_prompt":b,"joint_prompt":combined,
            "overlap_with_first":agreement[0],"overlap_with_second":agreement[1],"examples":examples(joint)})
    return {"k":k,"contrasts":contrasts,"compositions":compositions},prompts,bank
