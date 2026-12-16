"""Small labelled charts shared by all foundation studies."""
import altair as alt
import pandas as pd
import streamlit as st


def plot(frame, x, y, x_label, y_label, kind="line", color=None):
    chart = alt.Chart(frame)
    chart = chart.mark_bar() if kind == "bar" else chart.mark_line(point=True)
    encoding = dict(x=alt.X(x, title=x_label), y=alt.Y(y, title=y_label), tooltip=list(frame.columns))
    if color: encoding['color'] = alt.Color(color, title="Series")
    st.altair_chart(chart.encode(**encoding), width="stretch")


def heatmap(values, genres, title, normalise=False):
    import numpy as np
    array = np.asarray(values,dtype=float)
    if normalise:
        array = np.divide(array,array.sum(1,keepdims=True),out=np.zeros_like(array),where=array.sum(1,keepdims=True)>0)
    frame = pd.DataFrame(array,index=genres,columns=genres).rename_axis('Source genre').reset_index().melt('Source genre',var_name='Candidate genre',value_name='Value')
    st.caption(title)
    st.altair_chart(alt.Chart(frame).mark_rect().encode(
        x=alt.X('Candidate genre:N', title='Predicted genre' if normalise else 'Genre in the text prompt'),
        y=alt.Y('Source genre:N', title='Audio recording’s source genre'),
        color=alt.Color('Value:Q', title='Fraction of source genre' if normalise else 'Mean audio–text cosine',scale=alt.Scale(range=['#17222f','#2f7f78','#8ff0d2'])),
        tooltip=['Source genre','Candidate genre',alt.Tooltip('Value:Q',format='.3f')]),width="stretch")
