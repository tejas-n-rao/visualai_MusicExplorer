"""Aligned comparison plots for the saved stability measurements."""
import altair as alt

from music_genome.atlas_sources import representation_label


def labelled(frame):
    """Keep the same readable row order across all panels."""
    frame = frame.copy()
    frame["Representation"] = frame.space.map(representation_label)
    return frame


def overview(frame):
    """Show all three requested percentages for every representation."""
    frame = labelled(frame[frame.edit == "All"])
    frame["change_pp"] = frame.precision_change * 100
    order = frame["Representation"].tolist()
    panels = []
    for index, (field, title) in enumerate([
        ("identity", "Original song recovered"),
        ("overlap", "Clean neighbours retained"),
        ("changed_precision", "Edited genre precision@10"),
    ]):
        base = alt.Chart(frame).encode(y=alt.Y("Representation:N", sort=order, title=None,
            axis=alt.Axis(labels=index == 0, ticks=False, domain=False, labelLimit=190)))
        bars = base.mark_bar(size=13, cornerRadiusEnd=3).encode(
            x=alt.X(field + ":Q", title=title + " (%)", scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format=".0%")),
            color=alt.value("#6eb6df" if index < 2 else "#65c5ac"),
            tooltip=["Representation:N", alt.Tooltip(field + ":Q", title=title, format=".1%"),
                     alt.Tooltip("clean_precision:Q", title="Clean genre precision@10", format=".1%"),
                     alt.Tooltip("change_pp:Q", title="Precision change (pp)", format="+.2f")])
        chart = bars
        if field == "changed_precision":
            # A gold tick marks the clean baseline on each edited-precision bar.
            baseline = base.mark_tick(color="#f2c879", thickness=3, size=20).encode(x="clean_precision:Q")
            chart = bars + baseline
        panels.append(chart.properties(title=title, width=260, height=430))
    return alt.hconcat(*panels, spacing=20).resolve_scale(y="shared").configure_view(stroke=None)


def precision_change(frame):
    """Keep the paired drop and its interval available as a separate comparison."""
    frame = labelled(frame[frame.edit == "All"])
    frame["change_pp"] = frame.precision_change * 100
    frame["low"] = frame.change_ci95.map(lambda v: v[0] * 100)
    frame["high"] = frame.change_ci95.map(lambda v: v[1] * 100)
    base = alt.Chart(frame).encode(y=alt.Y("Representation:N", sort=frame.Representation.tolist(), title=None))
    bars = base.mark_bar(size=12).encode(
        x=alt.X("change_pp:Q", title="Edited − clean genre precision@10 (percentage points)"),
        color=alt.condition(alt.datum.change_pp < 0, alt.value("#e59585"), alt.value("#65c5ac")),
        tooltip=["Representation:N", alt.Tooltip("change_pp:Q", format="+.2f"),
                 alt.Tooltip("low:Q", title="95% lower", format="+.2f"),
                 alt.Tooltip("high:Q", title="95% upper", format="+.2f")])
    interval = base.mark_rule(color="#9daabd", strokeWidth=2).encode(x="low:Q", x2="high:Q")
    zero = alt.Chart(frame).mark_rule(color="#8998ac", strokeDash=[3, 3]).encode(x=alt.datum(0))
    return (bars + interval + zero).properties(height=430).configure_view(stroke=None)


def representation_edits(frame):
    """Plot all three metrics together for the five edits of one representation."""
    values = frame.melt(id_vars=["edit"], value_vars=["identity", "overlap", "changed_precision"],
                        var_name="Metric", value_name="Fraction")
    values["Metric"] = values.Metric.map({"identity": "Original song recovered",
        "overlap": "Clean neighbours retained", "changed_precision": "Edited genre precision@10"})
    return alt.Chart(values).mark_bar().encode(
        x=alt.X("edit:N", title="Audio modification", axis=alt.Axis(labelAngle=0)),
        xOffset="Metric:N", y=alt.Y("Fraction:Q", title="Songs / neighbours (%)",
                                     scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
        color=alt.Color("Metric:N", legend=alt.Legend(orient="bottom"),
                        scale=alt.Scale(range=["#6eb6df", "#b59ae5", "#65c5ac"])),
        tooltip=["edit:N", "Metric:N", alt.Tooltip("Fraction:Q", format=".1%")]).properties(height=220)


def edit_comparison(frame):
    """Show where the pooled result comes from, using one scale per metric."""
    frame = labelled(frame[frame.edit != "All"])
    frame["change_pp"] = frame.precision_change * 100
    order = list(dict.fromkeys(frame["Representation"]))
    panels = []
    for index, (field, title) in enumerate([
        ("identity", "Original song recovery"), ("overlap", "Clean neighbours retained"),
        ("change_pp", "Genre precision change (pp)"),
    ]):
        percent = field != "change_pp"
        limit = max(1, frame.change_pp.abs().max())
        scale = alt.Scale(domain=[0, 1], range=["#17222f", "#2f7f78", "#8ff0d2"]) if percent else alt.Scale(
            domain=[-limit, limit], range=["#e59585", "#17222f", "#6eb6df"], domainMid=0)
        chart = alt.Chart(frame).mark_rect().encode(
            y=alt.Y("Representation:N", title=None, sort=order,
                    axis=alt.Axis(labels=index == 0, ticks=False, labelLimit=190)),
            x=alt.X("edit:N", title="Audio modification", axis=alt.Axis(labelAngle=-30)),
            color=alt.Color(field + ":Q", scale=scale,
                legend=alt.Legend(title="Fraction" if percent else "Change (pp)", orient="bottom")),
            tooltip=["Representation:N", "edit:N", alt.Tooltip(field + ":Q", title=title,
                     format=".1%" if percent else "+.2f")])
        panels.append(chart.properties(width=260, height=430, title=title))
    return alt.hconcat(*panels, spacing=20).resolve_scale(color="independent").configure_view(stroke=None)
