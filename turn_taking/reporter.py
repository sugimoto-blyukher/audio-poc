from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .config import TurnConfig
from .models import FeatureSummaryRow, ModelTurnSummary, TurnDetectionResult

# Section 16 turn_events.csv の規定カラム順
TURN_EVENTS_COLUMNS: tuple[str, ...] = (
    "utterance_id",
    "model",
    "speaker_id",
    "cluster_key",
    "start_s",
    "end_s",
    "text",
    "last_surface",
    "last_pos",
    "last_conjugation",
    "features",
    "score",
    "is_turn_candidate",
    "next_speaker_id",
    "next_speech_gap_ms",
    "observed_transition",
    "transition_within_window",
    "analysis_ms",
    "detection_latency_ms",
    "is_valid",
)

TURN_FEATURE_SUMMARY_COLUMNS: tuple[str, ...] = (
    "model",
    "feature",
    "count",
    "transition_count",
)


def format_timestamp_ms(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:06.3f}"


def format_live_turn_output(
    result: TurnDetectionResult,
    total_candidates: int,
) -> str:
    ts = format_timestamp_ms(result.utterance.end_s)
    speaker = result.utterance.speaker_id or "unknown"
    features_str = ", ".join(result.classification.features)
    cand_str = "YES" if result.is_turn_candidate else "NO"
    lines = [
        f"[{ts}] {speaker}: {result.utterance.text}",
        f"  Features: {features_str}",
        f"  Score: {result.score:.2f}",
        f"  Turn candidate: {cand_str}",
        f"  Total candidates: {total_candidates}",
    ]
    return "\n".join(lines)


class TurnEventStreamWriter:
    """リアルタイム実験中にターンテイキング検出結果を逐次 JSONL へ保存するライター"""

    def __init__(self, out_dir: Path, enabled: bool = True) -> None:
        self.out_dir = out_dir
        self.enabled = enabled
        self.jsonl_path = out_dir / "turn_events.jsonl"
        if self.enabled:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.jsonl_path.write_text("", encoding="utf-8")

    def append(self, result: TurnDetectionResult) -> None:
        if not self.enabled:
            return
        line = json.dumps(result.to_jsonl_dict(), ensure_ascii=False) + "\n"
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


def _write_csv_with_columns(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str] | tuple[str, ...],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_turn_report_markdown(
    summaries: list[ModelTurnSummary],
    feature_rows: list[FeatureSummaryRow],
    config: TurnConfig,
) -> str:
    lines: list[str] = [
        "# ターンテイキング検知・計測レポート",
        "",
        "## 実験設定",
        "",
        f"- 判定閾値 (`threshold`): `{config.detector.threshold:.2f}`",
        f"- 話者交替判定ウィンドウ (`transition_window_ms`): `{config.detector.transition_window_ms} ms`",
        f"- フィラー除外 (`exclude_fillers`): `{config.detector.exclude_fillers}`",
        f"- 相づち除外 (`exclude_backchannels`): `{config.detector.exclude_backchannels}`",
        f"- SudachiPy 分割モード (`split_mode`): `{config.linguistics.split_mode}`",
        "",
        "> 注意: 話者交替回数は自動話者識別による推定値であり、人手による正解ラベルとは区別されます。",
        "",
        "## モデル別サマリー",
        "",
        "| モデル | 総発話 | 有効 | 判定不能 | 候補数 | 候補率 | 話者交替(全) | 話者交替(相づち除) | 候補後交替 | 候補後交替率 | 候補/分 | 平均解析(ms) | 遅延種別 | 平均遅延(ms) | p95遅延(ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]

    for s in summaries:
        ctr = (
            f"{s.candidate_transition_rate:.3f}"
            if s.candidate_transition_rate is not None
            else "N/A"
        )
        mean_lat = (
            f"{s.mean_detection_latency_ms:.1f}"
            if s.mean_detection_latency_ms is not None
            else "N/A"
        )
        p95_lat = (
            f"{s.p95_detection_latency_ms:.1f}"
            if s.p95_detection_latency_ms is not None
            else "N/A"
        )
        lines.append(
            f"| `{s.model}` | {s.total_utterances} | {s.valid_utterances} | "
            f"{s.unknown_utterances} | {s.turn_candidates} | {s.turn_candidate_rate:.3f} | "
            f"{s.observed_transitions} | {s.observed_transitions_excl_backchannel} | "
            f"{s.candidate_transitions}/{s.comparable_candidates} | {ctr} | "
            f"{s.candidates_per_minute:.2f} | {s.mean_analysis_ms:.3f} | "
            f"{s.latency_type} | {mean_lat} | {p95_lat} |"
        )

    lines.append("")
    lines.append("## 言語的特徴別の検出回数と話者交替")
    lines.append("")
    lines.append("| モデル | 特徴 | 検出回数 | 候補ウィンドウ内話者交替数 |")
    lines.append("| --- | --- | ---: | ---: |")
    for fr in feature_rows:
        if fr.count == 0 and fr.transition_count == 0:
            continue
        lines.append(
            f"| `{fr.model}` | `{fr.feature}` | {fr.count} | {fr.transition_count} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_turn_outputs(
    out_dir: Path,
    results: list[TurnDetectionResult],
    summaries: list[ModelTurnSummary],
    feature_rows: list[FeatureSummaryRow],
    config: TurnConfig,
) -> dict[str, Path]:
    """ターンテイキング解析結果の各種ファイルを出力する。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    # 使用した設定を常に保存
    cfg_path = out_dir / "turn_config_used.toml"
    cfg_path.write_text(config.to_toml(), encoding="utf-8")
    written["config"] = cfg_path

    if config.output.jsonl:
        jsonl_path = out_dir / "turn_events.jsonl"
        content = "".join(
            json.dumps(r.to_jsonl_dict(), ensure_ascii=False) + "\n"
            for r in results
        )
        jsonl_path.write_text(content, encoding="utf-8")
        written["jsonl"] = jsonl_path

    if config.output.csv:
        csv_path = out_dir / "turn_events.csv"
        event_rows = [r.to_event_dict() for r in results]
        _write_csv_with_columns(csv_path, event_rows, TURN_EVENTS_COLUMNS)
        written["events_csv"] = csv_path

    if config.output.summary:
        summary_path = out_dir / "turn_summary.csv"
        summary_rows = [s.to_dict() for s in summaries]
        summary_cols = (
            list(summary_rows[0].keys())
            if summary_rows
            else list(
                ModelTurnSummary(
                    model="",
                    total_utterances=0,
                    valid_utterances=0,
                    unknown_utterances=0,
                    backchannel_utterances=0,
                    filler_utterances=0,
                    turn_candidates=0,
                    turn_candidate_rate=0.0,
                    observed_transitions=0,
                    observed_transitions_excl_backchannel=0,
                    candidate_transitions=0,
                    candidate_transitions_excl_backchannel=0,
                    comparable_candidates=0,
                    candidate_transition_rate=None,
                    candidate_transition_rate_excl_backchannel=None,
                    candidates_per_minute=0.0,
                    mean_analysis_ms=0.0,
                    mean_detection_latency_ms=None,
                    p95_detection_latency_ms=None,
                ).to_dict().keys()
            )
        )
        _write_csv_with_columns(summary_path, summary_rows, summary_cols)
        written["summary_csv"] = summary_path

        feat_path = out_dir / "turn_feature_summary.csv"
        feat_dicts = [fr.to_dict() for fr in feature_rows]
        _write_csv_with_columns(feat_path, feat_dicts, TURN_FEATURE_SUMMARY_COLUMNS)
        written["feature_summary_csv"] = feat_path

        report_path = out_dir / "turn_report.md"
        report_md = build_turn_report_markdown(summaries, feature_rows, config)
        report_path.write_text(report_md, encoding="utf-8")
        written["report_md"] = report_path

    return written


def print_turn_summary(
    summaries: list[ModelTurnSummary],
    feature_rows: list[FeatureSummaryRow],
) -> None:
    print("\n=== ターンテイキング解析サマリー ===")
    for s in summaries:
        ctr_str = (
            f"{s.candidate_transition_rate:.3f}"
            if s.candidate_transition_rate is not None
            else "N/A"
        )
        lat_str = (
            f"mean={s.mean_detection_latency_ms:.0f}ms "
            f"(p95={s.p95_detection_latency_ms:.0f}ms, {s.latency_type})"
            if s.mean_detection_latency_ms is not None
            and s.p95_detection_latency_ms is not None
            else "N/A"
        )
        print(
            f"{s.model:28} | valid={s.valid_utterances:3}/{s.total_utterances:<3} | "
            f"cand={s.turn_candidates:3} ({s.turn_candidate_rate:.1%}) | "
            f"trans={s.observed_transitions} (excl_bc={s.observed_transitions_excl_backchannel}) | "
            f"cand->trans={s.candidate_transitions}/{s.comparable_candidates} ({ctr_str}) | "
            f"morph={s.mean_analysis_ms:.2f}ms | lat={lat_str}"
        )

    non_zero = [fr for fr in feature_rows if fr.count > 0]
    if non_zero:
        print("\n--- 特徴別検出回数 (model | feature | count | transition_count) ---")
        for fr in non_zero:
            print(
                f"  {fr.model:28} | {fr.feature:15} | "
                f"count={fr.count:3} | trans={fr.transition_count:3}"
            )
