"""Reserved view for embedding EDA; no research findings are precomputed here."""
import streamlit as st


def render(explorer):
    st.subheader("Embedding EDA")
    st.info("Coming soon: embedding distributions, coverage and representation diagnostics.")
    from music_genome.ui import handcrafted_eda  # Person 2 (Aryan): handcrafted ablation study
    handcrafted_eda.render(explorer)
