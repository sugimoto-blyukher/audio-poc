from dataclasses import asdict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from benchmark_lab.application.query_service import reevaluate, rows, save_reevaluation, transcripts
from benchmark_lab.infrastructure.result_repository import read_json
from dashboard.components import audio_player, chart, diff, metric_cards, table, timeline


def overview(repository):
    runs = repository.runs()
    states = [status.state.value for status in runs]
    configs = [read_json(repository.directory(run.run_id) / "run_meta.json")
               for run in runs if (repository.directory(run.run_id) / "run_meta.json").exists()]
    samples = {value["audio_sha256"] for meta in configs for value in meta.get("inputs", {}).values()
               if isinstance(value, dict) and "audio_sha256" in value}
    models = {model for meta in configs for model in meta.get("config", {}).get("models", [])}
    metric_cards({"実験": len(runs), "完了": states.count("COMPLETED"),
                  "失敗": states.count("FAILED"), "音声": len(samples), "ASRモデル": len(models)})
    table([asdict(row) for row in runs])


def asr(run, paths, metadata):
    metrics = pd.DataFrame(rows(run / "metrics.csv"))
    if metrics.empty:
        return
    metrics = metrics[metrics.case_id.isin(paths)]
    metrics["value"] = pd.to_numeric(metrics.value, errors="coerce")
    chosen = ["cer", "micro_cer", "tail_cer_5", "tail_cer_10", "rtf", "peak_rss",
              "filler_recall", "filler_insertions", "end_to_end_ms"]
    relevant = metrics[metrics.name.isin(chosen) & metrics.model.ne("")]
    if relevant.empty:
        st.info("選択したケースに ASR の計測値がありません")
        return
    relevant = relevant.assign(
        precision=relevant.model.str.rsplit("-", n=1).str[-1].str.upper(),
        segmentation=relevant.case_id.map(lambda key: str(metadata[key]["case"]["segmentation"])),
    )
    table(relevant[["case_id", "model", "precision", "name", "value", "unit", "sample_count"]])
    for metric in ("cer", "rtf", "peak_rss", "tail_cer_5", "tail_cer_10"):
        data = relevant[relevant.name.eq(metric)].dropna(subset=["value"])
        if not data.empty:
            chart(px.bar(data, x="model", y="value", color="precision", barmode="group",
                         hover_data=["case_id", "segmentation"], title=metric))
    wide = relevant.pivot(index=["case_id", "model", "precision"], columns="name",
                          values="value").reset_index()
    if {"cer", "rtf"} <= set(wide) and not wide.dropna(subset=["cer", "rtf"]).empty:
        chart(px.scatter(wide, x="rtf", y="cer", color="precision", hover_name="model",
                         hover_data=["case_id"]))
    agreement = [row for row in rows(run / "feature_agreement.csv")
                 if row["left_case"] in paths and row["right_case"] in paths]
    if agreement:
        st.subheader("モデル間の特徴分類一致率")
        table(agreement)
    latency = [dict(row, model=metadata[key]["case"]["model"]) for key, path in paths.items()
               for row in rows(path / "performance.csv") if row.get("inference_ms")]
    if latency:
        frame = pd.DataFrame(latency)
        frame["inference_ms"] = frame.inference_ms.astype(float)
        chart(px.box(frame, x="model", y="inference_ms", title="発話別の推論時間"))


def vad(run, paths, metadata):
    from benchmark_lab.application.experiment_matrix import condition_key

    figure = go.Figure()
    highlights = []
    env = read_json(run / "environment.json")
    meta = read_json(run / "run_meta.json")
    first = next(iter(metadata.values()))["case"]["sample"]["sample_id"]
    audio_key = condition_key([1, meta["inputs"][first]["audio_sha256"], env["packages"]["av"]])
    wave = run / "normalized" / f"{audio_key}.wav"
    if wave.exists():
        import soundfile as sf

        audio, rate = sf.read(wave, dtype="float32")
        step = max(1, len(audio) // 6000)
        figure.add_scattergl(x=np.arange(0, len(audio), step) / rate, y=audio[::step],
                             name="波形", opacity=0.45)
    for key, path in paths.items():
        options = metadata[key]["case"]["segmentation"]
        label = f"{options['vad']} · {options['hangover_ms']}ms · {key[:7]}"
        frame = pd.DataFrame(rows(path / "vad_frames.csv"))
        if not frame.empty:
            figure.add_scattergl(x=frame.start_s.astype(float), y=frame.probability.astype(float),
                                 name=label, mode="lines")
        for row in rows(path / "segments.csv"):
            highlights.append(row | {"case": label})
            if row["reason"] == "max_duration":
                figure.add_vline(x=float(row["end_s"]), line_dash="dash")
    figure.update_layout(xaxis_title="時間 (s)")
    chart(figure)
    if highlights:
        frame = pd.DataFrame(highlights)
        timeline(frame, "case")
        lengths = frame.assign(duration=frame.end_s.astype(float) - frame.start_s.astype(float))
        chart(px.histogram(lengths, x="duration", color="case", barmode="overlay",
                           title="発話区間長 (s)"))
    table([row | metadata[row["case_id"]]["case"]["segmentation"]
           for row in rows(run / "metrics.csv")
           if row["case_id"] in paths and row["name"].startswith("vad_")])


def diarization(path):
    frame = pd.DataFrame(rows(path / "diarization.csv"))
    if frame.empty:
        st.info("話者識別の結果がありません")
        return
    timeline(frame, "speaker_id")
    frame["duration"] = frame.end_s.astype(float) - frame.start_s.astype(float)
    counts = frame.groupby("speaker_id").duration.agg(["sum", "count"]).reset_index()
    table(counts.rename(columns={"sum": "発話時間 (s)", "count": "発話回数"}))
    chart(px.histogram(frame.assign(similarity=frame.similarity.astype(float)), x="similarity",
                       color="speaker_id", title="話者類似度"))
    changes = frame.speaker_id.ne(frame.speaker_id.shift()) & (frame.index > 0)
    table(frame[changes | frame.relabelled.eq("True")][["start_s", "speaker_id", "relabelled"]])


def turn_taking(path):
    artifact = path / "turn_events.json"
    if not artifact.is_file():
        st.info("ターン判定の結果がありません")
        return
    from turn_taking.config import load_turn_config

    saved = path / "turn_config.toml"
    config = load_turn_config(saved if saved.exists() else None)
    threshold = st.slider("ターン終了閾値", 0.0, 1.0, config.detector.threshold)
    window = st.number_input("話者交替ウィンドウ (ms)", min_value=0,
                             value=config.detector.transition_window_ms)
    with st.expander("特徴の重み"):
        weights = {key: st.slider(key, -1.0, 1.0, value, step=0.05)
                   for key, value in asdict(config.weights).items()}
    data = reevaluate(path, threshold, weights, window)
    if st.button("再評価結果を保存"):
        st.success(str(save_reevaluation(path, threshold, weights, window).name))
    frame = pd.DataFrame(data)
    if frame.empty:
        return
    frame["判定"] = frame.is_turn_candidate.map({True: "終了候補", False: "その他"})
    timeline(frame, "判定")
    chart(px.histogram(frame, x="score", color="判定", title="ターン終了スコア"))
    feature_rows = frame.explode("features").dropna(subset=["features"])
    feature_counts = feature_rows.groupby("features").size().rename("検出数").reset_index()
    transitions = feature_rows[feature_rows.transition_within_window.map(
        lambda value: isinstance(value, bool)
    )].groupby("features").transition_within_window.mean().rename("話者交替率")
    table(feature_counts.join(transitions, on="features"))
    table(frame[["start_s", "text", "features", "score", "判定", "transition_within_window"]])


def transcript(paths):
    data = transcripts(list(paths.values()))
    if not data:
        st.info("文字起こし結果がありません")
        return
    table([{key: value for key, value in row.items() if key != "audio_path"} for row in data])
    utterance = st.selectbox("発話", data, format_func=lambda row: f"{row['start_s']:.2f} 秒")
    audio_player(utterance["audio_path"])
    hypotheses = {key: value for key, value in utterance.items() if " · " in key}
    reference = utterance.get("Reference") or next(iter(hypotheses.values()), "")
    for label, text in hypotheses.items():
        st.write(label)
        table([{"文字差分": diff(reference, text), "末尾差分": diff(reference[-10:], text[-10:])}])
    first = next(iter(paths.values()))
    features = first / "linguistic_features.json"
    identifier = utterance["segment_id"]
    details = [row for row in rows(first / "performance.csv") if row["segment_id"] == identifier]
    if details:
        table(details)
    if features.exists():
        for row in read_json(features):
            if row["segment_id"] == identifier:
                st.write(", ".join(row["features"]), f"スコア {row['score']:.2f}")
                table(row["tokens"])
                break


def resources(path):
    data = pd.DataFrame(rows(path / "resources.csv"))
    if data.empty:
        return
    for key in ("cpu_percent", "rss_mib"):
        data[key] = pd.to_numeric(data[key], errors="coerce")
        chart(px.scatter(data, x=data.elapsed_s.astype(float), y=key, color="stage",
                         labels={key: "CPU (%)" if key == "cpu_percent" else "RSS (MiB)",
                                 "x": "時間 (s)"}))
    details = rows(path / "performance.csv")
    if details:
        timing = pd.DataFrame(details)
        if "ready_elapsed_s" in timing:
            timing["ready_elapsed_s"] = pd.to_numeric(timing.ready_elapsed_s, errors="coerce")
            for key in ("inference_ms", "queue_depth"):
                if key in timing and timing[key].ne("").any():
                    timing[key] = pd.to_numeric(timing[key], errors="coerce")
                    chart(px.scatter(timing, x="ready_elapsed_s", y=key,
                                     labels={"ready_elapsed_s": "結果準備時刻 (s)"}))
        table(details)
