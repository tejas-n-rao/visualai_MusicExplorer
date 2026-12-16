"""Lazy analysis router; each study owns its modules and widget state."""
import streamlit as st


def render(explorer):
    from music_genome.analysis.comparison import ui as comparison_ui
    from music_genome.analysis.handcrafted import ui as handcrafted_ui
    from music_genome.analysis.foundation import ui as foundation_ui
    from music_genome.analysis.stability import ui as stability_ui
    tabs = st.tabs(["Representation comparison", "Handcrafted ablation", "Stability", "Foundation models"], key="analysis_tab", on_change="rerun")
    for tab, name in zip(tabs, ["comparison", "handcrafted", "stability", "foundation"]):
        if tab.open:
            with tab:
                if name == "comparison": comparison_ui.render(explorer)
                elif name == "stability": stability_ui.render(explorer)
                elif name == "handcrafted": handcrafted_ui.render(explorer)
                else:
                    st.subheader("What do the AI models understand about music?")
                    model = st.radio("AI model", ["CLAP", "MERT"], horizontal=True, key="foundation_analysis_model",
                                     help="CLAP understands both words and audio. MERT works from audio only.")
                    foundation_ui.render(explorer, model)
