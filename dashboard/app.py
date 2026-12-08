from pathlib import Path
import os
import sys

import streamlit as st

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from benchmark_lab.application.query_service import cases
from benchmark_lab.infrastructure.result_repository import ResultRepository, read_json
from dashboard.components import metric_cards, table
from dashboard.views import experiments, results


def main():
    st.set_page_config(page_title="Audio Benchmark Lab", layout="wide")
    st.title("Audio Benchmark Lab")
    repository = ResultRepository(Path(os.environ.get(
        "BENCHMARK_LAB_RESULTS", PROJECT / "results" / "benchmark_lab"
    )))
    page = st.sidebar.radio("ページ", [
        "Overview", "Experiment Manager", "ASR Comparison", "VAD Comparison",
        "Diarization", "Turn-taking", "Transcript Inspector", "Resources",
    ])
    if page == "Experiment Manager":
        experiments.render(repository)
        return
    if page == "Overview":
        results.overview(repository)
    runs = repository.runs()
    if not runs:
        st.info("保存済みの実験がありません")
        return
    selected = st.sidebar.selectbox("実験", runs, format_func=lambda run: f"{run.run_id} · {run.state}")
    run = repository.directory(selected.run_id)
    paths = cases(run)
    if not paths:
        summary = run / "summary.json"
        if summary.exists() and read_json(summary):
            table(read_json(summary))
        else:
            st.info(selected.message or "表示できるケースはありません")
        return
    metadata = {key: read_json(path / "case_meta.json") for key, path in paths.items()}
    sample = st.sidebar.selectbox("音声", sorted({
        meta["case"]["sample"]["sample_id"] for meta in metadata.values()
    }))
    candidates = [key for key, meta in metadata.items()
                  if meta["case"]["sample"]["sample_id"] == sample]
    selected_keys = st.sidebar.multiselect(
        "比較ケース", candidates, default=candidates,
        format_func=lambda key: f"{metadata[key]['case']['model'] or metadata[key]['case']['segmentation']['vad']}"
                                f" · #{metadata[key]['case']['repetition']} · {key[:7]}",
    )
    if not selected_keys:
        st.info("ケースを選択してください")
        return
    selected_paths = {key: paths[key] for key in selected_keys}
    selected_meta = {key: metadata[key] for key in selected_keys}
    first = next(iter(selected_paths.values()))
    if page == "Overview":
        summary = read_json(run / "summary.json") if (run / "summary.json").exists() else []
        conditions = {entry["condition"] for entry in selected_meta.values()}
        comparison = [row for row in summary if row["target"] == sample and
                      row["condition"] in conditions]
        settings = {str(entry["case"]["segmentation"]) for entry in selected_meta.values()}
        if len(settings) == 1:
            cards = {}
            for name, label, suffix in (("cer", "最小 CER", ""), ("rtf", "最小 RTF", ""),
                                        ("end_to_end_ms", "最小検知遅延", " ms")):
                values = [row["minimum"] for row in comparison
                          if row["metric"] == name and row["minimum"] is not None]
                cards[label] = f"{min(values):.3g}{suffix}" if values else "N/A"
            metric_cards(cards)
        table(comparison)
    elif page == "ASR Comparison":
        results.asr(run, selected_paths, selected_meta)
    elif page == "VAD Comparison":
        results.vad(run, selected_paths, selected_meta)
    elif page == "Diarization":
        results.diarization(first)
    elif page == "Turn-taking":
        results.turn_taking(first)
    elif page == "Transcript Inspector":
        results.transcript(selected_paths)
    else:
        results.resources(first)


if __name__ == "__main__":
    main()
