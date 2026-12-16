"""Explain measured foundation-model results without loading a model during UI reruns."""
import json
import streamlit as st
from music_genome.dataset import manifest_fingerprint, file_hash
from music_genome.features import cache_path
from music_genome.settings import CACHE, AUDIO_ENABLED
from .charts import heatmap
from .lab_ui import navigation, steering, semantic_ui
from music_genome.ui.song_picker import pick_song


@st.cache_data(show_spinner=False)
def read_report(path, modified):
    return json.loads(path.read_text())


@st.cache_data(show_spinner=False)
def cached_hash(path, modified):
    return file_hash(path)


def render(explorer, name):
    path = CACHE / "analysis/foundation.json"
    if not path.exists():
        st.info("Prepare the reference analysis once, then reopen this tab.")
        st.code(".venv/bin/python scripts/analyse_foundation.py")
        return
    report = read_report(path, path.stat().st_mtime_ns)
    if report["manifest_sha256"] != manifest_fingerprint(explorer.tracks):
        st.warning("Analysis refers to a different catalog. Run scripts/analyse_foundation.py again.")
        return
    result = report["models"][name]
    source = cache_path(name)
    if not source.exists() or cached_hash(source, source.stat().st_mtime_ns) != result["feature_sha256"]:
        st.warning("Feature cache changed. Regenerate this analysis.")
        return
    probe = result["artist_probe"]
    labels = ["Navigate between songs"]
    if name == "CLAP" and result.get("semantic"): labels.append("Steer a song")
    labels.append("Genre test")
    if name == "CLAP": labels.append("Words and sound")
    sections = dict(zip(labels, st.tabs(labels, key=f"{name}_analysis_detail", on_change="rerun")))
    lab, prediction = sections["Navigate between songs"], sections["Genre test"]
    correspondence, steer = sections.get("Words and sound"), sections.get("Steer a song")
    if prediction.open:
        with prediction:
            with st.container():
                st.subheader("Can genre generalise to unseen artists?", help="Question: is genre information recoverable from an embedding for artists the classifier has not seen? Assign entire artist groups to training or test (75/25 of groups, seed 42), fit a linear logistic classifier on training vectors, and predict primary genre on test songs. C=1, inverse-frequency class weights, frozen embeddings, no test tuning. Balanced accuracy is mean per-genre recall; macro F1 is the mean of per-genre precision/recall harmonic means. This measures linear genre separability on one split, not unsupervised clustering. Missing artist names get track-specific groups and can conceal identity overlap.")
                st.caption("A simple classifier learns genres from some artists, then guesses the genre of songs by artists it has never heard.")
                if "unavailable" in probe:
                    st.info(probe["unavailable"])
                else:
                    a,b = st.columns(2)
                    a.metric("Balanced accuracy", f"{probe['balanced_accuracy']:.1%}")
                    b.metric("Macro F1", f"{probe['macro_f1']:.3f}")
                    st.caption(f"{probe['train_tracks']:,} training / {probe['test_tracks']:,} test songs · known artist overlap: {probe['artist_overlap']}")
                    heatmap(probe["confusion"], probe["genres"], "Row-normalised test confusion: columns are predicted genre.", True)
                    if probe["missing_training_genres"]:
                        st.warning("Genres absent from training: " + ", ".join(probe["missing_training_genres"]))
    if correspondence is not None and correspondence.open:
        with correspondence:
            language = result.get("language")
            if not language:
                st.info("Run scripts/analyse_foundation.py without --without-language to prepare the CLAP text analysis.")
                return
            with st.expander('Do genre descriptions correspond to audio?', expanded=True):
                st.caption("CLAP guesses each song's genre using only written descriptions.", help="Question: can a song be assigned a genre using only English descriptions, without fitting a genre classifier? Encode three fixed descriptions for each of the eight source genres with the same CLAP checkpoint as the audio. Average and L2-normalise the three text vectors per genre; the greatest audio–text cosine gives the predicted genre. Balanced accuracy is mean recall over true genres; macro F1 weights genre F1 scores equally. This is closed-candidate zero-shot classification, not free-form captioning. Label vocabulary, prompt wording and unknown pretraining overlap limit interpretation; only English is tested.")
                a,b,c = st.columns(3)
                a.metric("Zero-shot balanced accuracy", f"{language['balanced_accuracy']:.1%}")
                b.metric("Zero-shot macro F1", f"{language['macro_f1']:.3f}")
                c.metric("Median top-two cosine margin", f"{language['median_top_two_margin']:.3f}", help="For each song, subtract the second-highest candidate-genre cosine from the highest, then take the median over songs. A small margin means the top two genre descriptions are similarly aligned. A large margin need not mean the winner is correct; this is not a probability.")
                heatmap(language["confusion"], language["genres"], "Row-normalised zero-shot confusion: columns are text-predicted genre.", True)
                heatmap(language["mean_cosine_by_genre"], language["genres"], "Mean audio/text cosine: source audio genres versus candidate text genres.")
            with st.expander('Can a genre description retrieve matching songs?'):
                st.caption("We search with a genre description and count how many of the top ten songs fit.", help="Reverse direction: each ensemble genre text vector ranks all reference songs by cosine. Precision@10 counts source-genre matches in the top ten; the per-genre random baseline is its corpus frequency. No classifier or genre-specific threshold is fitted.")
                st.dataframe(language.get("text_retrieval", []), hide_index=True)
            with st.expander('How much does wording matter?'):
                st.caption("Same genres, phrased differently. Similar scores mean the wording matters little.", help="Hold audio vectors and candidate genres fixed; change only the sentence template around each genre name. Balanced accuracy is mean recall over genres, so larger genres do not dominate. Agreement is the fraction of song predictions matching the averaged-template prediction. Different results reveal wording sensitivity. The three prompts are exploratory, not an independently selected best prompt set.")
                st.dataframe(language["templates"], hide_index=True)
                with st.expander("Exact genre prompts"):
                    st.write(language["prompts"])
            with st.expander('What do musical descriptions retrieve?'):
                st.caption("We change one idea in the description, such as slow to fast, and see which songs come back.", help="Top-eight full-library audio matches by CLAP text/audio cosine. These examples concern vocals, instruments, pace and timbre. There are no independent instrument/mood annotations here, so no accuracy is claimed for these attributes.")
                semantic_ui(explorer, result)
                with st.expander("Other descriptive listening examples"):
                    for item in language["descriptions"]:
                        with st.expander(item["prompt"]):
                            st.dataframe(item["results"], hide_index=True)
                            ids = [row["track_id"] for row in item["results"]]
                            if AUDIO_ENABLED:
                                selected = pick_song(explorer,"Listen to a retrieved example","language_"+item["prompt"],ids=ids,index=0)
                                st.audio(explorer.lookup[selected].audio_path)
    if lab.open:
        with lab: navigation(explorer,name,result)
    if steer is not None and steer.open:
        with steer: steering(explorer,name,result)
