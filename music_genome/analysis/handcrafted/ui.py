"""Person 2 (Aryan): handcrafted-feature section of the Embedding EDA tab — a plain-language ablation study."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from music_genome import handcrafted as hc
from music_genome import handcrafted_eda as eda

NAMES = {"rhythm": "Rhythm (beat, tempo)", "harmony": "Harmony (chords, key)", "timbre": "Timbre (sound colour)",
         "dynamics": "Loudness", "texture": "Texture (busy vs smooth)", "repetition": "Repetition"}
GREY, BLUE, GREEN, RED = "#8a94a6", "#4c9be8", "#3fb68b", "#e5675f"
FAMILY_COLOURS = {"AI model (Person 1)": "#a78bfa", "Handcrafted (Person 2)": BLUE, "Spectrogram (Person 3)": "#f2a65a"}


def _store(explorer):
    """Reuse the Handcrafted tab's loaded store when it exists."""
    if st.session_state.get("hc_store_for") is not explorer:
        st.session_state.hc_store, st.session_state.hc_store_for = hc.HandcraftedStore(explorer.tracks), explorer
    return st.session_state.hc_store


def _results(store, labels, z, k):
    memo = st.session_state.setdefault("hc_eda_memo", {})
    key = (id(store), k)
    if key not in memo:
        memo.clear()
        memo[key] = eda.ablation(eda.group_distance_matrices(z, store.prep["group_scales"]), labels, k)
    return memo[key]


def render(explorer):
    try:
        store = _store(explorer)
    except ValueError as exc:
        st.info(f"{exc}\n\nThen restart the app.")
        return
    st.subheader("Handcrafted features: what makes songs sound alike?", help="Seeded sample of at most 1,500 labelled songs. Leave-one-out genre precision@k uses calibrated group RMS distances from the shared handcrafted preprocessing. This is descriptive evaluation of source genre tags, not a held-out predictive test.")
    all_labels = eda.primary_genres(explorer.tracks, store.ids)
    keep = eda.labelled(all_labels)
    if keep.sum() < 4 or len(set(all_labels[keep])) < 2:
        st.info("Needs at least two genres with two or more analysed songs each.")
        return
    rows = np.where(keep)[0][eda.subsample(int(keep.sum()))]
    labels, z, raw = all_labels[rows], store.z[rows], store.raw[rows]
    k = int(min(7, len(rows) - 1))
    together, parts = _results(store, labels, z, k)
    chance = eda.chance_precision(labels)
    best = max(parts, key=lambda r: r["alone"])

    st.write(f"Every song is described by six musical ingredients. For each song we look at its **{k} most similar "
             f"songs** and count how many are the **same genre**. Higher = the ingredient is better at grouping music.")
    a, b, c = st.columns(3)
    a.metric("Random guess", f"{chance:.0%}")
    b.metric("All ingredients", f"{together:.0%}", f"{together / chance:.1f}× better than random", delta_color="off")
    c.metric("Best single ingredient", NAMES[best["group"]].split(" (")[0], f"{best['alone']:.0%}", delta_color="off")

    ceiling = eda.best_possible(labels, k)
    if ceiling < 0.999:
        st.caption(f"With only a few songs per genre, the best possible score here is {ceiling:.0%}.")

    with st.expander('Individual descriptor groups', expanded=True):
        st.subheader("1 · Each ingredient on its own", help="Enable exactly one descriptor group at a time. Precision@k is the fraction of nearest songs sharing the query’s primary genre, excluding itself. The random baseline accounts for genre counts.")
        frame = pd.DataFrame([{"name": NAMES[r["group"]], "score": r["alone"], "colour": BLUE} for r in parts] +
                             [{"name": "All ingredients", "score": together, "colour": GREEN},
                              {"name": "Random guess", "score": chance, "colour": GREY}])
        st.altair_chart(alt.Chart(frame).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("score:Q", title=f"Same-genre songs among the {k} most similar", axis=alt.Axis(format="%")),
            y=alt.Y("name:N", sort="-x", title="Audio descriptor group", axis=alt.Axis(labelLimit=240)), color=alt.Color("colour:N", scale=None),
            tooltip=["name", alt.Tooltip("score:Q", format=".0%")]), width="stretch")

    with st.expander('Descriptor ablation', expanded=True):
        st.subheader("2 · Take one ingredient away (ablation)", help="Remove one descriptor group, re-normalise remaining equal group weights, and recompute precision@k. Negative change means the removed group helped. No representation is retrained.")
        st.caption("If results get worse without an ingredient, it was helping. If they get better, it was adding noise.")
        frame = pd.DataFrame([{"name": NAMES[r["group"]], "change": r["removed_change"],
                               "effect": "Helping" if r["removed_change"] < 0 else "Adds noise"}
                              for r in parts])
        st.altair_chart(alt.Chart(frame).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("change:Q", title="Change in score when removed", axis=alt.Axis(format="+%")),
            y=alt.Y("name:N", sort="x", title="Removed descriptor group", axis=alt.Axis(labelLimit=240)),
            color=alt.Color("effect:N", title=None, legend=alt.Legend(orient="bottom"),
                            scale=alt.Scale(domain=["Helping", "Adds noise"], range=[GREEN, RED])),
            tooltip=["name", alt.Tooltip("change:Q", format="+.1%")]), width="stretch")

        helping = [NAMES[r["group"]].split(" (")[0] for r in sorted(parts, key=lambda r: r["removed_change"]) if r["removed_change"] < 0]
        noisy = [NAMES[r["group"]].split(" (")[0] for r in parts if r["removed_change"] > 0]
        if len(rows) < 200:
            st.warning(f"Only {len(rows)} songs are loaded, so these numbers can change a lot with more data.")

    with st.expander('Genre attribute distributions', expanded=True):
        st.subheader("3 · How genres differ", help="Raw measured attribute values grouped by source genre. Dots are songs; boxes show quartiles and median, whiskers show the full range. Overlap does not by itself establish significance.")
        label = st.selectbox("Compare genres by", list(hc.ATTRIBUTES), key="hc_eda_attribute")
        j = hc.FEATURE_NAMES.index(hc.ATTRIBUTES[label])
        frame = pd.DataFrame({"genre": labels, "value": raw[:, j],
                              "song": [explorer.lookup[store.ids[i]].label for i in rows]}).dropna()
        order = frame.groupby("genre")["value"].median().sort_values().index.tolist()
        base = alt.Chart(frame).encode(y=alt.Y("genre:N", sort=order, title="Primary genre"), x=alt.X("value:Q", title=label))
        st.altair_chart(base.mark_boxplot(extent="min-max", opacity=.35, color=BLUE) +
                        base.mark_circle(size=45, opacity=.9, color=BLUE).encode(tooltip=["song", "genre", alt.Tooltip("value:Q", format=".3g")]),
                        width="stretch")
        st.caption("Each dot is a song; the box shows the middle half of each genre. Genres are sorted by their typical value.")

    with st.expander("How is this measured?"):
        st.markdown(f"""
- **Ingredients** are groups of audio measurements computed with librosa (115 numbers per song).
- **Similarity** uses the same distance as the Handcrafted search tab, with each ingredient switched on or off.
- **Score** = for every song, the share of its {k} nearest songs (not counting itself) with the same main genre,
  averaged over all songs. *Random guess* is the score you would expect from picking songs at random.
- **Ablation** = remove one ingredient at a time and see how much the score changes.
""")
