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


def _spaces(explorer, store):
    """Every representation whose cache exists: name -> (family, track IDs, distance function input)."""
    from music_genome.spectro import store as spectro
    found, missing = {}, []
    for name in ("CLAP", "MERT", *spectro.REPRESENTATIONS):
        try:
            matrix, config = explorer.feature_store(name)
        except (ValueError, OSError):
            missing.append(name)
            continue
        family = "Spectrogram (Person 3)" if name in spectro.REPRESENTATIONS else "AI model (Person 1)"
        label = spectro.label(name) if name in spectro.REPRESENTATIONS else name
        found[label] = (family, list(config.get("track_ids", explorer.ids)), matrix)
    return found, missing


def render_comparison(explorer, store):
    st.markdown("### Which representation groups genres best?")
    memo = st.session_state.setdefault("hc_compare_memo", {})
    if memo.get("_store") is not store:
        spaces, missing = _spaces(explorer, store)
        common = set(store.ids).intersection(*(set(ids) for _, ids, _ in spaces.values()))
        ids = [i for i in store.ids if i in common]
        labels = eda.primary_genres(explorer.tracks, ids)
        ids = [i for i, ok in zip(ids, eda.labelled(labels)) if ok]
        labels = eda.primary_genres(explorer.tracks, ids)
        rows_hc = [store.row[i] for i in ids]
        distances = {"Handcrafted (all ingredients)": eda.combine(
            eda.group_distance_matrices(store.z[rows_hc], store.prep["group_scales"]), {g: 1 for g in hc.GROUPS})}
        families = {"Handcrafted (all ingredients)": "Handcrafted (Person 2)"}
        for label, (family, space_ids, matrix) in spaces.items():
            where = {t: r for r, t in enumerate(space_ids)}
            distances[label], families[label] = eda.cosine_distance(matrix[[where[i] for i in ids]]), family
        k = int(min(10, len(ids) - 1))
        memo.clear()
        memo.update(_store=store, rows=eda.compare(distances, labels, k), families=families, k=k,
                    n=len(ids), chance=eda.chance_precision(labels), ceiling=eda.best_possible(labels, k), genres=len(set(labels)),
                    missing=missing)
    rows, families, k, chance = memo["rows"], memo["families"], memo["k"], memo["chance"]
    if len(rows) < 2:
        st.info("Only handcrafted features are computed so far. Extract CLAP/MERT (extract_features.py) and "
                "spectrograms (extract_spectrograms.py) to compare.")
        return
    for row in rows:
        row["family"] = families[row["name"]]
    # One bar per family's best version keeps the headline chart readable.
    best = {}
    for row in rows:
        best.setdefault(row["name"] if row["family"] == "AI model (Person 1)" else row["family"], row)
    shown = sorted(best.values(), key=lambda r: -r["precision"])
    winner = shown[0]
    st.write(f"Same test for every team member's representation, on the same **{memo['n']} songs**: "
             f"how many of each song's **{k} most similar songs** share its genre (precision@{k}).")
    a, b = st.columns(2)
    a.metric(f"Best precision@{k}", winner["name"], f"{winner['precision']:.0%} vs {chance:.0%} random", delta_color="off")
    top_cluster = max(rows, key=lambda r: r["ami"])
    b.metric("Clusters closest to genres", top_cluster["name"],
             f"AMI {top_cluster['ami']:.2f} · ARI {top_cluster['ari']:.2f}", delta_color="off")
    frame = pd.DataFrame([{"name": r["name"], "score": r["precision"], "family": r["family"]} for r in shown] +
                         [{"name": "Random guess", "score": chance, "family": "Random"}])
    st.altair_chart(alt.Chart(frame).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("score:Q", title=f"Same-genre songs among the {k} most similar", axis=alt.Axis(format="%")),
        y=alt.Y("name:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
        color=alt.Color("family:N", title=None, legend=alt.Legend(orient="bottom"),
                        scale=alt.Scale(domain=[*FAMILY_COLOURS, "Random"], range=[*FAMILY_COLOURS.values(), GREY])),
        tooltip=["name", alt.Tooltip("score:Q", format=".0%")]), width="stretch")
    if memo["ceiling"] < 0.999:
        st.caption(f"Each genre has only a few songs here, so even a perfect representation could reach at most "
                   f"{memo['ceiling']:.0%} at precision@{k}.")

    st.markdown("**Do automatic clusters match the genres?**")
    st.caption(f"Each representation's songs are split into {memo['genres']} "
               "groups automatically (no genre labels used), then compared with the real genres. "
               "**ARI** (adjusted Rand index) and **AMI** (adjusted mutual information): 0 = no better than random, 1 = perfect match.")
    frame = pd.DataFrame([{"name": r["name"], "metric": m, "score": r[key], "family": r["family"]}
                          for r in shown for m, key in (("ARI", "ari"), ("AMI", "ami"))])
    st.altair_chart(alt.Chart(frame).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("score:Q", title="Agreement with genre labels (0 = random, 1 = perfect)"),
        y=alt.Y("name:N", sort=[r["name"] for r in sorted(shown, key=lambda r: -r["ami"])], title=None,
                axis=alt.Axis(labelLimit=240)),
        yOffset="metric:N", color=alt.Color("metric:N", title=None, legend=alt.Legend(orient="bottom"),
                                             scale=alt.Scale(range=["#4c9be8", "#f2a65a"])),
        tooltip=["name", "metric", alt.Tooltip("score:Q", format=".3f")]), width="stretch")
    clustered = [r["name"] for r in rows if r["silhouette"] > 0]
    st.caption("Spectrogram shows its best of 12 versions. **Genre cluster score** (−1 to 1) asks whether each genre "
               "forms its own group: above 0 = yes. "
               + (f"Only {', '.join(clustered)} score above 0." if clustered else
                  "Every representation scores below 0: similar songs sit close together, but genres overlap overall."))
    with st.expander("All representations"):
        st.dataframe([{"Representation": r["name"], "Made by": r["family"], f"Precision@{k}": r["precision"],
                       "ARI": r["ari"], "AMI": r["ami"], "Genre cluster score": r["silhouette"]} for r in rows],
                     hide_index=True,
                     column_config={f"Precision@{k}": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.0f%%"),
                                    "ARI": st.column_config.NumberColumn(format="%+.3f"),
                                    "AMI": st.column_config.NumberColumn(format="%+.3f"),
                                    "Genre cluster score": st.column_config.NumberColumn(format="%+.2f")})
        if memo["missing"]:
            st.caption("Not computed yet: " + ", ".join(memo["missing"]))
    if memo["n"] < 200:
        st.warning(f"Only {memo['n']} songs: rankings can change with the full dataset.")
    st.divider()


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
    render_comparison(explorer, store)
    st.markdown("### Handcrafted features: what makes songs sound alike?")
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

    st.markdown("#### 1 · Each ingredient on its own")
    frame = pd.DataFrame([{"name": NAMES[r["group"]], "score": r["alone"], "colour": BLUE} for r in parts] +
                         [{"name": "All ingredients", "score": together, "colour": GREEN},
                          {"name": "Random guess", "score": chance, "colour": GREY}])
    st.altair_chart(alt.Chart(frame).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("score:Q", title=f"Same-genre songs among the {k} most similar", axis=alt.Axis(format="%")),
        y=alt.Y("name:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)), color=alt.Color("colour:N", scale=None),
        tooltip=["name", alt.Tooltip("score:Q", format=".0%")]), width="stretch")

    st.markdown("#### 2 · Take one ingredient away (ablation)")
    st.caption("If results get worse without an ingredient, it was helping. If they get better, it was adding noise.")
    frame = pd.DataFrame([{"name": NAMES[r["group"]], "change": r["removed_change"],
                           "effect": "Helping" if r["removed_change"] < 0 else "Adds noise"}
                          for r in parts])
    st.altair_chart(alt.Chart(frame).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("change:Q", title="Change in score when removed", axis=alt.Axis(format="+%")),
        y=alt.Y("name:N", sort="x", title=None, axis=alt.Axis(labelLimit=240)),
        color=alt.Color("effect:N", title=None, legend=alt.Legend(orient="bottom"),
                        scale=alt.Scale(domain=["Helping", "Adds noise"], range=[GREEN, RED])),
        tooltip=["name", alt.Tooltip("change:Q", format="+.1%")]), width="stretch")

    helping = [NAMES[r["group"]].split(" (")[0] for r in sorted(parts, key=lambda r: r["removed_change"]) if r["removed_change"] < 0]
    noisy = [NAMES[r["group"]].split(" (")[0] for r in parts if r["removed_change"] > 0]
    st.markdown("**In short**")
    st.markdown("\n".join(f"- {line}" for line in [
        f"Using all ingredients finds same-genre songs **{together / chance:.1f}× more often** than random.",
        f"**{NAMES[best['group']].split(' (')[0]}** is the strongest ingredient on its own ({best['alone']:.0%}).",
        f"Ingredients that really help: **{', '.join(helping)}** (results drop without them)." if helping else "No single ingredient is essential on its own.",
        f"Removing **{', '.join(noisy)}** slightly improves results, so they carry little genre information." if noisy else ""] if line))
    if len(rows) < 200:
        st.warning(f"Only {len(rows)} songs are loaded, so these numbers can change a lot with more data.")

    st.markdown("#### 3 · How genres differ")
    label = st.selectbox("Compare genres by", list(hc.ATTRIBUTES), key="hc_eda_attribute")
    j = hc.FEATURE_NAMES.index(hc.ATTRIBUTES[label])
    frame = pd.DataFrame({"genre": labels, "value": raw[:, j],
                          "song": [explorer.lookup[store.ids[i]].label for i in rows]}).dropna()
    order = frame.groupby("genre")["value"].median().sort_values().index.tolist()
    base = alt.Chart(frame).encode(y=alt.Y("genre:N", sort=order, title=None), x=alt.X("value:Q", title=label))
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
