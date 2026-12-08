import csv
import json
from dataclasses import asdict
from pathlib import Path
from threading import Timer
from time import sleep

import pytest

from benchmark_lab.application import orchestrator
from benchmark_lab.application.experiment_matrix import build_matrix
from benchmark_lab.domain.models import RunState, TranscriptionResult
from benchmark_lab.evaluation import accuracy, performance
from benchmark_lab.execution.process_manager import Cancelled, exclusive_job, run_isolated
from benchmark_lab.execution.worker import execute_case, normalize
from benchmark_lab.infrastructure.config_loader import load_config
from benchmark_lab.infrastructure.dataset_repository import load_samples
from benchmark_lab.infrastructure.result_repository import ResultRepository, read_json


class FakeASR:
    def __init__(self, model, options):
        pass

    def prepare(self):
        return 0.0, None, "fake"

    def load(self):
        pass

    def warmup(self):
        pass

    def transcribe(self, segment):
        return TranscriptionResult(segment.segment_id, "それでいいと思うね", 2.0)

    def close(self):
        pass


def fail():
    raise ValueError("intentional failure")


def wait_forever():
    sleep(30)


def config_file(tmp_path, kind="vad_comparison", matrix=None):
    manifest = tmp_path / "manifest.csv"
    audio = Path("audio/conversation_sample.wav").resolve()
    manifest.write_text(f"sample_id,audio_path,num_speakers\nsample,{audio},3\n", encoding="utf-8")
    path = tmp_path / "config.toml"
    path.write_text(
        f'[experiment]\nname="test"\ntype="{kind}"\nrepetitions=1\nwarmup_runs=0\n'
        '[dataset]\nmanifest="manifest.csv"\n[segmentation]\nvad="webrtc"\n'
        f'[matrix]\n{matrix or "conditions=[{hangover_ms=150},{hangover_ms=600}]"}\n',
        encoding="utf-8",
    )
    return path


def test_matrix_validation(tmp_path):
    path = config_file(tmp_path, "asr_comparison",
                       'models=["faster-small-int8","faster-whisper-small-int8"]')
    config = load_config(path)
    with pytest.raises(ValueError, match="Duplicate"):
        build_matrix(config, load_samples(config.manifest))
    config = load_config(config_file(tmp_path))
    samples = load_samples(config.manifest)
    assert samples[0].num_speakers == 3
    assert [case.segmentation["hangover_ms"] for case in build_matrix(config, samples)] == [150, 600]
    assert asdict(config)["warmup_runs"] == 0


def test_metrics():
    metrics = {}
    def emit(key, value, unit, count):
        metrics[key] = value, unit, count

    row = {"text": "えっと あいうえか"}
    accuracy.transcription(emit, [row], [(row, {"text": "えっと、あいうえお"})])
    assert metrics["cer"][0] == pytest.approx(1 / 8)
    assert metrics["tail_cer_5"][0] == pytest.approx(1 / 5)
    assert metrics["filler_recall"][0] == 1
    accuracy.transcription(emit, [row], [])
    assert metrics["cer"] == (None, "ratio", 0)
    performance.performance(emit, [{"inference_ms": 40, "audio_duration_s": 1},
                                   {"inference_ms": 60, "audio_duration_s": 3}], [], {}, False)
    assert metrics["rtf"] == (0.025, "ratio", 2)
    assert "end_to_end_ms" not in metrics
    ref = [{"start_s": 0, "end_s": 1, "speaker_id": "ref"}]
    hyp = [{"start_s": 0, "end_s": 0.5, "speaker_id": "prediction", "relabelled": False}]
    accuracy.vad_accuracy(emit, hyp, ref, 2)
    assert metrics["vad_miss_rate"][0] == 0.5
    accuracy.diarization(emit, hyp, ref)
    assert metrics["der"][0] == 0.5


def test_isolated_vad_run(tmp_path):
    config = config_file(tmp_path)
    repository = ResultRepository(tmp_path / "results")
    assert orchestrator.run(repository, config, "run").state == RunState.COMPLETED
    directory = repository.directory("run")
    assert len(list(directory.glob("cases/*/metrics.json"))) == 2
    summary = read_json(directory / "summary.json")
    assert all(row["count"] == 0 and row["mean"] is None
               for row in summary if row["metric"] == "vad_f1")
    assert any(row["metric"] == "vad_segments" for row in summary)
    with pytest.raises(ValueError, match="transition"):
        repository.transition("run", RunState.RUNNING)


def test_fake_asr_and_turn_analysis(tmp_path):
    path = config_file(tmp_path, "asr_comparison", 'models=["whisper-small-fp32"]')
    config, _, cases, _ = orchestrator.plan(path)
    spec = cases[0]
    audio = tmp_path / "normalized.wav"
    normalize(spec.sample.audio_path, audio)
    case = tmp_path / "run" / "cases" / spec.case_id
    execute_case(config, spec, case, audio, runner_factory=FakeASR)
    assert read_json(case / "turn_events.json")
    with (case / "transcriptions.csv").open() as file:
        assert all(row["text"] == "それでいいと思うね" for row in csv.DictReader(file))
    metrics = {row["name"]: row for row in read_json(case / "metrics.json")}
    assert metrics["rtf"]["valid"]
    assert metrics["cer"]["value"] is None


def test_worker_failure_and_cancellation(tmp_path):
    flag = tmp_path / "cancel"
    with pytest.raises(RuntimeError, match="intentional failure"):
        run_isolated(fail, (), flag)
    timer = Timer(0.25, flag.touch)
    timer.start()
    try:
        with pytest.raises(Cancelled):
            run_isolated(wait_forever, (), flag)
    finally:
        timer.cancel()
    with exclusive_job(tmp_path), pytest.raises(RuntimeError, match="already running"):
        with exclusive_job(tmp_path):
            pytest.fail("lock was not exclusive")


def test_resume_checks_input_hash(tmp_path):
    config = config_file(tmp_path)
    repository = ResultRepository(tmp_path / "results")
    directory = repository.directory("run")
    directory.mkdir(parents=True)
    repository.transition("run", RunState.PENDING)
    repository.transition("run", RunState.PREPARING)
    repository.transition("run", RunState.FAILED)
    (directory / "run_meta.json").write_text(json.dumps(
        {"config_sha256": "wrong", "manifest_sha256": "wrong", "inputs": {}}
    ))
    with pytest.raises(ValueError, match="hash changed"):
        orchestrator.run(repository, config, "run", resume=True)
