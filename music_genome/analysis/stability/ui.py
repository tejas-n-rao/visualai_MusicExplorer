"""Render the measured study without loading models, recordings or large arrays."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from music_genome.dataset import manifest_fingerprint
from .charts import overview, edit_comparison, precision_change, representation_edits
from music_genome.atlas_sources import representation_label

REPORT = Path(__file__).with_name("results.json")
DESIGN = """We drew 250 distinct songs uniformly from labelled tracks present in every space (seed 42).
Each song received one randomly assigned edit, with 50 songs per edit. Every representation saw the same rendition.
Gain attenuates by 3–15 dB. Pitch shifts by 1–3 semitones in either direction. Tempo speeds up by
1.07–1.20× or slows by its reciprocal while preserving pitch. White noise has a signal-to-noise ratio of
12–25 dB. An eighth-order low-pass filter removes highs above a cutoff drawn between 1.8 and 4.5 kHz.
Processing uses the original excerpt and the usual 30-second input cap, so slower versions can lose their ending.
The clean gallery, model weights, PCA bases and handcrafted preprocessing stay fixed."""


def render(explorer):
    st.subheader("Do edited songs still sound alike to the representations?")
    if not REPORT.exists():
        st.info("Prepare the study with python scripts/analyse_stability.py.")
        return
    report = json.loads(REPORT.read_text())
    if report["manifest"] != manifest_fingerprint(explorer.tracks):
        st.info("The saved study uses a different reference catalog.")
        return
    frame = pd.DataFrame(report["paired"])
    st.caption("We changed 250 songs (louder or quieter, pitch, speed, noise, muffling) and checked whether each method still recognised them.",
               help="50 songs per edit, 15 representations. Each edited query is compared with its clean original.")
    pooled = frame[frame.edit == "All"]
    identity_leader = pooled.loc[pooled.identity.idxmax()]
    genre_leader = pooled.loc[pooled.changed_precision.idxmax()]
    st.write(f"{identity_leader.space} recovered {round(identity_leader.identity * identity_leader.songs)} of 250 originals. "
             f"{genre_leader.space} gave the strongest genre retrieval after editing. "
             f"{genre_leader.changed_precision:.1%} of its ten nearest other songs shared the query genre, "
             f"compared with {report['chance_precision']:.1%} by chance.")
    with st.expander("Sample, audio edits and distance metrics"):
        st.write(DESIGN)
        st.write("Distance is 1 − cosine for foundation and spectrogram vectors. Handcrafted uses the mean of its six calibrated group distances. Rankings here measure representation geometry before any spectrogram hub correction.")
        st.write("Different edits use different random groups. Compare spaces within an edit on exactly the same songs. Genre results use the first FMA genre tag. Multiple songs can share an artist.")
        st.dataframe(pd.Series(report["genre_counts"], name="Songs").rename_axis("Genre"), width="stretch")
    with st.expander("How well did each method cope?", expanded=True):
        st.altair_chart(overview(frame), width="stretch")
        st.caption("All 250 edited queries. Each row shows the same representation across three percentage scales. Gold ticks mark clean genre precision; the green bars show edited precision.")
    with st.expander("Genre precision drop and uncertainty"):
        st.altair_chart(precision_change(frame), width="stretch")
        st.caption("Negative changes mean lower genre precision after editing. Whiskers show paired 95% bootstrap intervals.")
    with st.expander("Compare audio modifications"):
        st.altair_chart(edit_comparison(frame), width="stretch")
        st.caption("Each column uses the same 50 edited songs across representations. Hover over a cell for the measured value.")
    examples = pd.DataFrame(report["examples"])
    # One representation at a time keeps fifteen sets of results readable.
    with st.expander("Look at one representation"):
        name = st.selectbox("Representation", list(frame.space.unique()), format_func=representation_label, key="stability_space")
        if name:
            selected = frame[(frame.space == name) & (frame.edit != "All")].copy()
            st.altair_chart(representation_edits(selected), width="stretch")
            table = pd.DataFrame({"Audio edit": selected.edit, "Recovered": selected.identity,
                "Neighbours retained": selected.overlap, "Clean P@10": selected.clean_precision,
                "Edited P@10": selected.changed_precision, "Change (pp)": 100 * selected.precision_change,
                "Relative drift": selected.relative_drift,
                "95% interval (pp)": selected.change_ci95.map(lambda v: f"{100*v[0]:+.1f} to {100*v[1]:+.1f}")})
            st.dataframe(table.round(3), hide_index=True, width="stretch")
            st.caption(f"Unchanged re-encoding drift {report['sham_relative_drift'][name]:.4f}. Relative drift divides the edit-to-original distance by the median distance to other songs. One means a typical between-song distance.")
            st.markdown("**Songs with the largest movement**")
            st.dataframe(examples[examples.space == name].drop(columns="space").round(3), hide_index=True)

    with st.expander("Genre clustering before and after edits"):
        st.subheader("Do genre clusters survive a mixture of edits?", help="Average-linkage clustering partitions all 250 songs into eight groups using each space’s distance. We cluster once with clean audio and once with every song edited. Adjusted Rand index (ARI) compares pair assignments, correcting for chance. ARI = 1 is identical grouping and 0 is chance-level agreement.")
        clusters = pd.DataFrame(report["clusters"]).rename(columns={"space":"Representation","clean_ari":"Clean vs genre",
            "edited_ari":"Edited vs genre","partition_agreement":"Clean vs edited clusters",
            "largest_clean_cluster":"Largest clean cluster (songs)", "largest_edited_cluster":"Largest edited cluster (songs)"})
        st.caption("Read the first two columns for genre grouping. Clean vs edited compares the partitions directly. The largest-cluster sizes show whether most songs collapsed into one group.")
        st.dataframe(clusters.round(3), hide_index=True, width="stretch")
    with st.expander("All representation results and sampled songs"):
        st.dataframe(frame[frame.edit == "All"][["space","relative_drift","identity","overlap","clean_precision","changed_precision"]].round(3), hide_index=True)
        st.download_button("Download per-edit metrics (CSV)", frame.to_csv(index=False), "stability_metrics.csv")
        st.download_button("Download song IDs and exact edits (CSV)", pd.DataFrame(report["sample"]).to_csv(index=False), "stability_sample.csv")
