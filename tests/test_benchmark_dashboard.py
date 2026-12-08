from pathlib import Path
from time import monotonic, sleep

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest

from benchmark_lab.domain.models import RunState
from benchmark_lab.infrastructure.result_repository import ResultRepository


def test_dashboard_plan_and_start(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCHMARK_LAB_RESULTS", str(tmp_path))
    repository = ResultRepository(tmp_path)
    app = AppTest.from_file(Path("dashboard/app.py").resolve(), default_timeout=10).run()
    assert not app.exception
    assert app.info[0].value == "保存済みの実験がありません"
    app.sidebar.radio[0].set_value("Experiment Manager").run()
    next(radio for radio in app.radio if radio.label == "設定方法").set_value("TOML")
    manifest = Path("datasets/manifests/conversations.csv").resolve()
    app.text_area[0].set_value(
        '[experiment]\nname="dashboard-test"\ntype="vad_comparison"\nrepetitions=1\n'
        f'[dataset]\nmanifest="{manifest}"\n[segmentation]\nvad="webrtc"\n'
    )
    next(button for button in app.button if button.label == "実験計画を確認").click().run()
    assert not app.exception
    assert not repository.runs()
    next(button for button in app.button if button.label == "実験を開始").click().run()
    assert not app.exception
    run_id, process = app.session_state.job
    try:
        deadline = monotonic() + 10
        while process.poll() is None and monotonic() < deadline:
            sleep(0.1)
        assert process.returncode == 0
        assert repository.status(run_id).state == RunState.COMPLETED
        app.sidebar.radio[0].set_value("VAD Comparison").run()
        assert not app.exception
        assert app.get("plotly_chart")
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)
