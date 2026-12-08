import json

import streamlit as st

from benchmark_lab.domain.models import BenchmarkType, RunState
from benchmark_lab.infrastructure.config_loader import MODEL_CONFIGS
from dashboard.components import table
from dashboard.experiment_client import PROJECT, launch, prepare


def render(repository):
    st.header("実験管理")
    templates = sorted((PROJECT / "configs" / "experiments").glob("*.toml"))
    history = {status.run_id: repository.directory(status.run_id) / "config.toml"
               for status in repository.runs()}
    sources = {path.stem: path for path in templates} | {
        key: path for key, path in history.items() if path.exists()
    }
    template = st.selectbox("設定テンプレート", list(sources))
    with st.form("experiment_form"):
        source_mode = st.radio("設定方法", ["入力項目", "TOML"], horizontal=True)
        config_text = st.text_area("設定 TOML", sources[template].read_text(), key=f"toml_{template}")
        manifests = sorted((PROJECT / "datasets" / "manifests").glob("*.csv"))
        dataset = st.selectbox("データセット", manifests, format_func=lambda path: path.stem)
        uploaded = st.file_uploader("個別音声", type=["wav", "mp3", "m4a"])
        kind = st.selectbox("ベンチマーク種別", list(BenchmarkType))
        models = st.multiselect("ASRモデル", MODEL_CONFIGS, default=["faster-small-int8"])
        vad = st.selectbox("VAD", ["silero", "webrtc"])
        cols = st.columns(3)
        threads = cols[0].number_input("CPUスレッド数", min_value=1, value=4)
        repeats = cols[1].number_input("繰り返し回数", min_value=1, value=3)
        hangover = cols[2].number_input("Hangover (ms)", min_value=1, value=600)
        threshold = cols[0].slider("VAD閾値", 0.0, 1.0, 0.5)
        minimum = cols[1].number_input("最小発話区間長 (ms)", min_value=1, value=400)
        maximum = cols[2].number_input("最大発話区間長 (s)", min_value=1.0, value=30.0)
        mode = cols[0].selectbox("WebRTCモード", list(range(4)), index=2)
        speakers = cols[1].number_input("話者数", min_value=1, value=2)
        requested = st.multiselect("評価対象", ["performance", "transcription", "vad",
                                                  "diarization", "linguistics", "turn_taking"],
                                   default=["performance", "transcription", "vad", "linguistics",
                                            "turn_taking"])
        if st.form_submit_button("実験計画を確認"):
            st.session_state.pop("prepared", None)
            if source_mode == "入力項目":
                manifest = "__UPLOAD__" if uploaded else str(dataset)
                config_text = (
                    f'[experiment]\nname = "dashboard"\ntype = "{kind}"\nrepetitions = {repeats}\n'
                    f'[dataset]\nmanifest = {json.dumps(manifest)}\n'
                    f'[segmentation]\nvad = "{vad}"\nthreshold = {threshold}\n'
                    f'webrtc_mode = {mode}\nhangover_ms = {hangover}\n'
                    f'min_utterance_ms = {minimum}\nmax_utterance_s = {maximum}\n'
                    f'[asr.common]\ncpu_threads = {threads}\n'
                    f'[diarization]\nenabled = {json.dumps("diarization" in requested and kind != BenchmarkType.VAD)}\n'
                    f'num_speakers = {speakers}\n'
                    f'[matrix]\nmodels = {json.dumps([] if kind == BenchmarkType.VAD else models)}\n'
                    '[evaluation]\n' + ''.join(f"{key} = {json.dumps(key in requested)}\n"
                        for key in ("performance", "transcription", "vad", "diarization", "linguistics", "turn_taking"))
                )
            else:
                import tomllib

                from benchmark_lab.infrastructure.dataset_repository import resolve_path

                try:
                    raw = tomllib.loads(config_text)
                    source = sources[template]
                    base = source.parent
                    manifest = raw["dataset"]["manifest"]
                    if template in history:
                        from benchmark_lab.infrastructure.result_repository import read_json

                        meta = read_json(source.parent / "run_meta.json")
                        base = PROJECT / meta["config_source"]
                        base = base.parent
                    if not uploaded:
                        manifest = str(resolve_path(manifest, base))
                    else:
                        manifest = "__UPLOAD__"
                    import re

                    config_text = re.sub(r"(?m)^\s*manifest\s*=.*$", lambda _: f"manifest = {json.dumps(manifest)}",
                                         config_text, count=1)
                except (KeyError, ValueError) as error:
                    st.error(str(error))
                    return
            try:
                st.session_state.prepared = prepare(repository, config_text, uploaded)
            except (OSError, ValueError) as error:
                st.error(str(error))
    prepared = st.session_state.get("prepared")
    if prepared:
        path, content, plan = prepared
        st.write(f"{plan['case_count']} ケース / {plan['sample_count']} 音声 / {plan['model_count']} モデル")
        st.write("必要なモデル", plan["required_models"])
        table([{**row, "sample": row["sample"]["sample_id"]} for row in plan["order"]])
        st.code(content, language="toml")
        st.download_button("設定 TOML を保存", content, "experiment.toml")
        if st.button("実験を開始", type="primary"):
            start(repository, path)
            st.session_state.pop("prepared", None)
    job = st.session_state.get("job")
    if job:
        run_id, process = job
        if process.poll() is None:
            st.info(f"実行中 · {run_id}")
        elif process.returncode:
            st.error(f"実験終了 · 終了コード {process.returncode}")
        else:
            st.success("実験完了")
        job_log = repository.root / "_jobs" / f"{run_id}.log"
        with st.expander("起動ログ"):
            st.code(job_log.read_text(encoding="utf-8")[-6000:])
    st.button("状態を更新")
    statuses = repository.runs()
    if not statuses:
        return
    selected = st.selectbox("対象実験", statuses, format_func=lambda run: f"{run.run_id} · {run.state}")
    directory = repository.directory(selected.run_id)
    log = directory / "execution.log"
    if log.exists():
        st.code(log.read_text(encoding="utf-8")[-6000:])
    errors = directory / "errors.jsonl"
    if errors.exists():
        with st.expander("失敗詳細"):
            st.code(errors.read_text(encoding="utf-8")[-8000:])
    if selected.state in {RunState.PENDING, RunState.PREPARING, RunState.RUNNING}:
        if st.button("実験を中断"):
            (directory / "cancel.request").touch()
            st.info("中断を要求しました")
    if selected.state in {RunState.FAILED, RunState.CANCELLED}:
        if st.button("未完了ケースを再実行"):
            start(repository, run_id=selected.run_id)


def start(repository, config=None, run_id=None):
    try:
        st.session_state.job = launch(repository, config, run_id)
    except (ValueError, OSError) as error:
        st.error(str(error))
