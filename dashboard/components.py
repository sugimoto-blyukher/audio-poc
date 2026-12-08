import difflib
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


def table(data):
    frame = pd.DataFrame(data)
    st.dataframe(frame, placeholder="N/A", hide_index=True)


def chart(figure):
    figure.update_layout(template="plotly_white", margin=dict(l=15, r=15, t=32, b=15))
    st.plotly_chart(figure, width="stretch")


def metric_cards(values):
    for column, (name, value) in zip(st.columns(len(values)), values.items()):
        column.metric(name, value)


def audio_player(path):
    if path and Path(path).is_file():
        st.audio(Path(path).read_bytes(), format="audio/wav")


def timeline(frame, label, colors=None):
    if frame.empty:
        return
    view = frame.assign(duration=frame.end_s.astype(float) - frame.start_s.astype(float))
    figure = px.bar(view, x="duration", y=label, color=label, base=view.start_s.astype(float),
                    orientation="h", color_discrete_map=colors, hover_data=["start_s", "end_s"])
    figure.update_layout(barmode="overlay", xaxis_title="時間 (s)", showlegend=False)
    chart(figure)


def diff(reference, hypothesis):
    return " ".join(char for char in difflib.ndiff(reference or "", hypothesis or "")
                    if not char.startswith("  "))
