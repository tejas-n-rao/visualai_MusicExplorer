"""Lazy analysis router; each study owns its modules and widget state."""
import streamlit as st


def render(explorer):
    from music_genome.analysis.comparison import ui as comparison_ui
    from music_genome.analysis.handcrafted import ui as handcrafted_ui
    from music_genome.analysis.foundation import ui as foundation_ui
    from music_genome.analysis.stability import ui as stability_ui
    tabs = st.tabs(["Foundation models", "Handcrafted ablation", "Stability", "Representation comparison"], key="analysis_tab", on_change="rerun")
    for tab, name in zip(tabs, ["foundation", "handcrafted", "stability", "comparison"]):
        if tab.open:
            with tab:
                if name == "comparison": comparison_ui.render(explorer)
                elif name == "stability": stability_ui.render(explorer)
                elif name == "handcrafted": handcrafted_ui.render(explorer)
                else:
                    clap, mert = st.tabs(["CLAP", "MERT"], key="foundation_analysis_model", on_change="rerun")
                    for model_tab, model_name in ((clap,"CLAP"),(mert,"MERT")):
                        if model_tab.open:
                            with model_tab: foundation_ui.render(explorer, model_name)
