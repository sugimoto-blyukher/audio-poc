from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from realtime_benchmark import parse_args, run_batch_turn_analysis
from turn_taking.config import TurnConfig, load_turn_config
from turn_taking.detector import TurnTakingDetector
from turn_taking.metrics import (
    TurnMetricsTracker,
    compare_feature_ablation,
    compare_thresholds,
    evaluate_against_ground_truth,
)
from turn_taking.models import Utterance
from turn_taking.reporter import (
    TURN_EVENTS_COLUMNS,
    TURN_FEATURE_SUMMARY_COLUMNS,
    TurnEventStreamWriter,
    format_live_turn_output,
    write_turn_outputs,
)


@pytest.fixture(scope="module")
def detector() -> TurnTakingDetector:
    return TurnTakingDetector(load_turn_config())


def _make_result(
    detector: TurnTakingDetector,
    utt_id: str,
    text: str,
    speaker_id: str | None,
    cluster_key: str | None,
    start_s: float,
    end_s: float,
    model_name: str = "faster-whisper-small-int8",
    is_valid: bool = True,
    latency_ms: float | None = 500.0,
):
    utt = Utterance(
        utterance_id=utt_id,
        speaker_id=speaker_id,
        cluster_key=cluster_key,
        start_s=start_s,
        end_s=end_s,
        text=text,
        model_name=model_name,
        is_valid=is_valid,
    )
    return detector.detect(utt, detection_latency_ms=latency_ms)


def test_duplicate_utterance_id_is_not_double_counted(
    detector: TurnTakingDetector,
) -> None:
    tracker = TurnMetricsTracker(transition_window_ms=2000)
    r1 = _make_result(detector, "utt_001", "明日行く", "person1", "c1", 0.0, 1.0)
    r1_dup = _make_result(detector, "utt_001", "明日行く", "person1", "c1", 0.0, 1.0)

    assert tracker.add(r1) is True
    assert tracker.add(r1_dup) is False
    assert tracker.candidate_count("faster-whisper-small-int8") == 1

    results, summaries, _ = tracker.finalize()
    assert len(results) == 1
    assert summaries[0].total_utterances == 1
    assert summaries[0].turn_candidates == 1


def test_speaker_relabeling_preserves_cluster_key_transitions(
    detector: TurnTakingDetector,
) -> None:
    tracker = TurnMetricsTracker(transition_window_ms=2000)
    # 初期割り当て: c1 -> person1, c2 -> person2
    tracker.add(
        _make_result(detector, "utt_001", "明日行きます", "person1", "c1", 0.0, 2.0)
    )
    tracker.add(
        _make_result(detector, "utt_002", "わかりました", "person2", "c2", 2.5, 4.0)
    )
    tracker.add(
        _make_result(detector, "utt_003", "お願いします", "person2", "c2", 4.3, 5.5)
    )

    # F0ベースでラベルが入れ替わったケース: c1 -> person2, c2 -> person1
    tracker.update_speaker_labels({"c1": "person2", "c2": "person1"})

    results, summaries, _ = tracker.finalize()
    assert [r.utterance.speaker_id for r in results] == ["person2", "person1", "person1"]
    assert results[0].observed_transition is True
    assert results[0].transition_within_window is True
    assert results[1].observed_transition is False
    assert results[2].observed_transition is None  # セッション末尾は判定不能

    s = summaries[0]
    assert s.observed_transitions == 1
    assert s.candidate_transitions == 1
    assert s.comparable_candidates == 2
    assert s.candidate_transition_rate == pytest.approx(0.5)


def test_missing_speaker_info_leaves_transitions_undetermined(
    detector: TurnTakingDetector,
) -> None:
    tracker = TurnMetricsTracker(transition_window_ms=2000)
    tracker.add(_make_result(detector, "u1", "明日行く", None, None, 0.0, 1.0))
    tracker.add(_make_result(detector, "u2", "本当ですか？", None, None, 1.5, 2.5))

    results, summaries, _ = tracker.finalize()
    assert results[0].observed_transition is None
    assert results[0].transition_within_window is None
    assert summaries[0].observed_transitions == 0
    assert summaries[0].comparable_candidates == 0
    assert summaries[0].candidate_transition_rate is None


def test_backchannel_transitions_distinguished_from_substantive_transitions(
    detector: TurnTakingDetector,
) -> None:
    tracker = TurnMetricsTracker(transition_window_ms=2000)
    # person1 -> person2(相づち「うん」) -> person1(継続) -> person2(実質発話)
    tracker.add(_make_result(detector, "u1", "明日行きます", "person1", "c1", 0.0, 2.0))
    tracker.add(_make_result(detector, "u2", "うん", "person2", "c2", 2.2, 2.6))
    tracker.add(_make_result(detector, "u3", "準備も終わりました", "person1", "c1", 2.8, 4.5))
    tracker.add(_make_result(detector, "u4", "それは良かったですね", "person2", "c2", 5.0, 6.5))

    results, summaries, _ = tracker.finalize()
    s = summaries[0]
    # 相づち込み: u1->u2(替), u2->u3(替), u3->u4(替) = 3回
    assert s.observed_transitions == 3
    # 相づち除外: u1->u3(同一話者), u3->u4(替) = 1回
    assert s.observed_transitions_excl_backchannel == 1
    assert s.backchannel_utterances == 1
    assert results[0].observed_transition is True
    assert results[0].observed_transition_excl_backchannel is False
    assert results[2].observed_transition_excl_backchannel is True


def test_transition_window_cutoff(detector: TurnTakingDetector) -> None:
    tracker = TurnMetricsTracker(transition_window_ms=2000)
    tracker.add(_make_result(detector, "u1", "明日行く", "person1", "c1", 0.0, 1.0))
    # 2500ms 後に別話者 -> 交替は観測されたがウィンドウ外
    tracker.add(_make_result(detector, "u2", "そうなんだね", "person2", "c2", 3.5, 4.5))

    results, summaries, _ = tracker.finalize()
    assert results[0].observed_transition is True
    assert results[0].transition_within_window is False
    assert summaries[0].observed_transitions == 1
    assert summaries[0].candidate_transitions == 0


def test_multiple_models_aggregated_independently(
    detector: TurnTakingDetector,
) -> None:
    tracker = TurnMetricsTracker(transition_window_ms=2000)
    for model in ("faster-whisper-small-int8", "faster-whisper-medium-int8"):
        tracker.add(
            _make_result(detector, "u1", "明日行きます", "person1", None, 0.0, 1.5, model)
        )
        tracker.add(
            _make_result(detector, "u2", "それを実装して", "person2", None, 2.0, 3.5, model)
        )

    results, summaries, feature_rows = tracker.finalize()
    assert len(results) == 4
    assert len(summaries) == 2
    by_model = {s.model: s for s in summaries}
    assert by_model["faster-whisper-small-int8"].total_utterances == 2
    assert by_model["faster-whisper-small-int8"].turn_candidates == 1
    assert by_model["faster-whisper-medium-int8"].total_utterances == 2
    assert by_model["faster-whisper-medium-int8"].turn_candidates == 1
    # 特徴サマリーもモデル別に独立
    models_in_feat = {fr.model for fr in feature_rows}
    assert models_in_feat == {"faster-whisper-small-int8", "faster-whisper-medium-int8"}


def test_empty_session_and_outputs(tmp_path: Path) -> None:
    cfg = TurnConfig()
    tracker = TurnMetricsTracker(transition_window_ms=2000, latency_type="realtime")
    results, summaries, feature_rows = tracker.finalize()
    assert results == []
    assert summaries == []
    assert feature_rows == []

    written = write_turn_outputs(tmp_path, results, summaries, feature_rows, cfg)
    assert (tmp_path / "turn_events.jsonl").exists()
    assert (tmp_path / "turn_events.csv").exists()
    assert (tmp_path / "turn_summary.csv").exists()
    assert (tmp_path / "turn_feature_summary.csv").exists()
    assert (tmp_path / "turn_report.md").exists()
    assert (tmp_path / "turn_config_used.toml").exists()
    assert "events_csv" in written


def test_output_file_schemas_and_live_formatting(
    detector: TurnTakingDetector,
    tmp_path: Path,
) -> None:
    cfg = load_turn_config()
    tracker = TurnMetricsTracker(transition_window_ms=2000, latency_type="realtime")
    stream_writer = TurnEventStreamWriter(tmp_path, enabled=True)

    r1 = _make_result(detector, "u1", "今日は大学に行く", "person1", "c1", 0.0, 4.82)
    r2 = _make_result(detector, "u2", "そうなんだね", "person2", "c2", 5.2, 7.34)
    r3 = _make_result(detector, "u3", "それを実装して", "person1", "c1", 8.0, 10.52)

    for r in (r1, r2, r3):
        tracker.add(r)
        stream_writer.append(r)

    live_txt = format_live_turn_output(r1, 1)
    assert "[00:04.820] person1: 今日は大学に行く" in live_txt
    assert "Features: VERB_END" in live_txt
    assert "Score: 0.70" in live_txt
    assert "Turn candidate: YES" in live_txt
    assert "Total candidates: 1" in live_txt

    results, summaries, feature_rows = tracker.finalize()
    write_turn_outputs(tmp_path, results, summaries, feature_rows, cfg)

    # turn_events.csv の規定カラム検証
    with (tmp_path / "turn_events.csv").open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == TURN_EVENTS_COLUMNS
        rows = list(reader)
        assert len(rows) == 3

    # turn_feature_summary.csv の規定カラム検証
    with (tmp_path / "turn_feature_summary.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == TURN_FEATURE_SUMMARY_COLUMNS

    # turn_events.jsonl 検証
    jsonl_lines = (tmp_path / "turn_events.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(jsonl_lines) == 3
    parsed = json.loads(jsonl_lines[0])
    assert parsed["utterance_id"] == "u1"
    assert parsed["features"] == ["VERB_END"]


def test_ground_truth_evaluation_optional(detector: TurnTakingDetector) -> None:
    r1 = _make_result(detector, "u1", "明日行く", "person1", "c1", 0.0, 1.0)
    r2 = _make_result(detector, "u2", "それを実装して", "person2", "c2", 1.5, 2.5)
    r3 = _make_result(detector, "u3", "今回の目的", "person1", "c1", 3.0, 4.0)

    # 正解データなし -> None
    assert evaluate_against_ground_truth([r1, r2, r3], None) is None
    assert evaluate_against_ground_truth([r1, r2, r3], {}) is None

    # 正解データあり -> Precision/Recall/F1
    gt = {"u1": True, "u2": False, "u3": False}
    ev = evaluate_against_ground_truth([r1, r2, r3], gt)
    assert ev is not None
    assert ev.true_positives == 1
    assert ev.false_positives == 1
    assert ev.false_negatives == 0
    assert ev.true_negatives == 1
    assert ev.precision == pytest.approx(0.5)
    assert ev.recall == pytest.approx(1.0)


def test_experiment_helpers_thresholds_and_ablation(
    detector: TurnTakingDetector,
) -> None:
    cfg = load_turn_config()
    results = [
        _make_result(detector, "u1", "今回の目的", "person1", "c1", 0.0, 1.0),
        _make_result(detector, "u2", "明日行く", "person2", "c2", 1.5, 2.5),
        _make_result(detector, "u3", "明日行きます", "person1", "c1", 3.0, 4.0),
    ]
    th_comp = compare_thresholds(results, cfg, thresholds=(0.40, 0.60, 0.80))
    counts = {th: sums[0].turn_candidates for th, sums in th_comp}
    assert counts[0.40] == 3
    assert counts[0.60] == 3
    assert counts[0.80] == 1

    ablation = compare_feature_ablation(results)
    assert ablation["noun_end_only"][0].turn_candidates == 1
    assert ablation["terminal_form_only"][0].turn_candidates == 2
    assert ablation["all_features"][0].turn_candidates == 3


def test_cli_regression_and_batch_integration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 既存オプションのみで --turn-analysis が既定 False であること
    monkeypatch.setattr(
        sys,
        "argv",
        ["realtime_benchmark.py", "--mode", "file", "--audio", "audio/sample1.wav"],
    )
    args = parse_args()
    assert args.mode == "file"
    assert args.turn_analysis is False
    assert args.turn_config is None
    assert args.turn_threshold is None

    # 新規オプションの解釈
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "realtime_benchmark.py",
            "--mode",
            "file",
            "--audio",
            "audio/sample1.wav",
            "--turn-analysis",
            "--turn-config",
            "turn_config.toml",
            "--turn-threshold",
            "0.70",
        ],
    )
    args2 = parse_args()
    assert args2.turn_analysis is True
    assert args2.turn_config == Path("turn_config.toml")
    assert args2.turn_threshold == pytest.approx(0.70)

    # run_batch_turn_analysis の結合テスト
    sample_details = [
        {
            "id": "utt_001",
            "model": "faster-whisper-small-int8",
            "speaker": "person1",
            "start_s": 0.0,
            "end_s": 1.8,
            "diarize_ms": 20.0,
            "inference_s": 0.3,
            "e2e_latency_s": 0.9,
            "is_valid": True,
            "hypothesis_raw": "おはようございます。",
        },
        {
            "id": "utt_002",
            "model": "faster-whisper-small-int8",
            "speaker": "person2",
            "start_s": 2.2,
            "end_s": 4.0,
            "diarize_ms": 18.0,
            "inference_s": 0.35,
            "e2e_latency_s": 1.0,
            "is_valid": True,
            "hypothesis_raw": "今日は大学に行きます。",
        },
    ]
    written = run_batch_turn_analysis(
        all_details=sample_details,
        out_dir=tmp_path,
        args=args2,
        latency_type="offline",
    )
    assert written["events_csv"].exists()
    assert written["summary_csv"].exists()
    assert written["report_md"].exists()

    # --help がエラーなく終了すること（既存CLI回帰確認）
    proc = subprocess.run(
        [sys.executable, "realtime_benchmark.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--turn-analysis" in proc.stdout
    assert "--turn-config" in proc.stdout
    assert "--turn-threshold" in proc.stdout
