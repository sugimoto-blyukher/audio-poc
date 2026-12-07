from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import numpy as np

from .config import TurnConfig
from .detector import TurnTakingDetector
from .models import (
    ALL_FEATURES,
    FEATURE_ADJECTIVE_END,
    FEATURE_AUXILIARY_END,
    FEATURE_FINAL_PARTICLE,
    FEATURE_NOUN_END,
    FEATURE_POLITE_END,
    FEATURE_QUESTION,
    FEATURE_UNKNOWN,
    FEATURE_VERB_END,
    FeatureSummaryRow,
    GroundTruthEvaluation,
    ModelTurnSummary,
    TurnDetectionResult,
    Utterance,
)


def _effective_speaker_key(utt: Utterance) -> str | None:
    """話者交替判定に用いる話者識別キーを返す。

    リアルタイムモードでのF0ベース再ラベリングの影響を避けるため、
    cluster_key が存在する場合はそれを優先し、ない場合は speaker_id を用いる。
    """
    if utt.cluster_key:
        return utt.cluster_key
    if utt.speaker_id:
        return utt.speaker_id
    return None


def annotate_transitions(
    results: list[TurnDetectionResult],
    transition_window_ms: int = 2000,
) -> list[TurnDetectionResult]:
    """モデル単位の発話シーケンスに対して話者交替情報を付与する。

    - 有効な発話 (is_valid=True) のみを連続比較対象とする。
    - 相づちを含む交替と、相づちを除外した交替を別々に判定する。
    - 話者が不明、またはセッション末尾で次発話がない場合は None（判定不能）とする。
    """
    # モデルごとに独立して処理する
    by_model_indices: dict[str, list[int]] = defaultdict(list)
    for idx, res in enumerate(results):
        by_model_indices[res.utterance.model_name].append(idx)

    # 初期化
    for res in results:
        res.next_speaker_id = None
        res.next_cluster_key = None
        res.next_speech_gap_ms = None
        res.observed_transition = None
        res.observed_transition_excl_backchannel = None
        res.transition_within_window = None
        res.transition_within_window_excl_backchannel = None

    for indices in by_model_indices.values():
        model_results = [results[i] for i in indices]
        valid_results = [r for r in model_results if r.utterance.is_valid]

        # 1. 相づちを含む連続有効発話間の話者交替
        for pos, cur in enumerate(valid_results):
            if pos + 1 >= len(valid_results):
                continue
            nxt = valid_results[pos + 1]
            cur.next_speaker_id = nxt.utterance.speaker_id
            cur.next_cluster_key = nxt.utterance.cluster_key
            gap_ms = (nxt.utterance.start_s - cur.utterance.end_s) * 1000.0
            cur.next_speech_gap_ms = gap_ms

            cur_spk = _effective_speaker_key(cur.utterance)
            nxt_spk = _effective_speaker_key(nxt.utterance)
            if cur_spk is not None and nxt_spk is not None:
                changed = cur_spk != nxt_spk
                cur.observed_transition = changed
                cur.transition_within_window = bool(
                    changed and gap_ms <= transition_window_ms
                )

        # 2. 相づちを除外した連続有効発話間の話者交替
        non_bc_results = [
            r for r in valid_results if not r.classification.is_backchannel
        ]
        for pos, cur in enumerate(non_bc_results):
            if pos + 1 >= len(non_bc_results):
                continue
            nxt = non_bc_results[pos + 1]
            gap_ms = (nxt.utterance.start_s - cur.utterance.end_s) * 1000.0
            cur_spk = _effective_speaker_key(cur.utterance)
            nxt_spk = _effective_speaker_key(nxt.utterance)
            if cur_spk is not None and nxt_spk is not None:
                changed = cur_spk != nxt_spk
                cur.observed_transition_excl_backchannel = changed
                cur.transition_within_window_excl_backchannel = bool(
                    changed and gap_ms <= transition_window_ms
                )

    return results


def summarize_model_results(
    model_name: str,
    results: list[TurnDetectionResult],
    latency_type: str = "offline",
) -> ModelTurnSummary:
    total_utterances = len(results)
    valid_results = [r for r in results if r.utterance.is_valid]
    valid_count = len(valid_results)

    unknown_count = sum(
        1
        for r in valid_results
        if r.classification.features == [FEATURE_UNKNOWN]
    )
    backchannel_count = sum(
        1 for r in valid_results if r.classification.is_backchannel
    )
    filler_count = sum(1 for r in valid_results if r.classification.is_filler)

    candidates = [r for r in valid_results if r.is_turn_candidate]
    turn_candidates = len(candidates)
    turn_candidate_rate = (
        turn_candidates / valid_count if valid_count > 0 else 0.0
    )

    observed_transitions = sum(
        1 for r in valid_results if r.observed_transition is True
    )
    observed_transitions_excl_bc = sum(
        1
        for r in valid_results
        if r.observed_transition_excl_backchannel is True
    )

    comparable_candidates = [
        r for r in candidates if r.transition_within_window is not None
    ]
    candidate_transitions = sum(
        1 for r in comparable_candidates if r.transition_within_window is True
    )
    candidate_transition_rate: float | None = (
        candidate_transitions / len(comparable_candidates)
        if comparable_candidates
        else None
    )

    comparable_candidates_excl_bc = [
        r
        for r in candidates
        if r.transition_within_window_excl_backchannel is not None
    ]
    candidate_transitions_excl_bc = sum(
        1
        for r in comparable_candidates_excl_bc
        if r.transition_within_window_excl_backchannel is True
    )
    candidate_transition_rate_excl_bc: float | None = (
        candidate_transitions_excl_bc / len(comparable_candidates_excl_bc)
        if comparable_candidates_excl_bc
        else None
    )

    # 1分あたりの候補検出回数
    candidates_per_minute = 0.0
    if valid_results:
        min_start = min(r.utterance.start_s for r in valid_results)
        max_end = max(r.utterance.end_s for r in valid_results)
        span_s = max_end - min_start
        if span_s <= 0.0:
            span_s = sum(
                max(0.0, r.utterance.end_s - r.utterance.start_s)
                for r in valid_results
            )
        if span_s > 0.0:
            candidates_per_minute = turn_candidates / (span_s / 60.0)

    analysis_times = [r.analysis.analysis_ms for r in results]
    mean_analysis_ms = (
        float(np.mean(analysis_times)) if analysis_times else 0.0
    )

    latencies = [
        r.detection_latency_ms
        for r in results
        if r.detection_latency_ms is not None
    ]
    mean_latency_ms = float(np.mean(latencies)) if latencies else None
    p95_latency_ms = (
        float(np.percentile(latencies, 95)) if latencies else None
    )

    return ModelTurnSummary(
        model=model_name,
        total_utterances=total_utterances,
        valid_utterances=valid_count,
        unknown_utterances=unknown_count,
        backchannel_utterances=backchannel_count,
        filler_utterances=filler_count,
        turn_candidates=turn_candidates,
        turn_candidate_rate=turn_candidate_rate,
        observed_transitions=observed_transitions,
        observed_transitions_excl_backchannel=observed_transitions_excl_bc,
        candidate_transitions=candidate_transitions,
        candidate_transitions_excl_backchannel=candidate_transitions_excl_bc,
        comparable_candidates=len(comparable_candidates),
        candidate_transition_rate=candidate_transition_rate,
        candidate_transition_rate_excl_backchannel=candidate_transition_rate_excl_bc,
        candidates_per_minute=candidates_per_minute,
        mean_analysis_ms=mean_analysis_ms,
        mean_detection_latency_ms=mean_latency_ms,
        p95_detection_latency_ms=p95_latency_ms,
        latency_type=latency_type,
    )


def summarize_feature_counts(
    model_name: str,
    results: list[TurnDetectionResult],
) -> list[FeatureSummaryRow]:
    valid_results = [r for r in results if r.utterance.is_valid]
    counts: dict[str, int] = {f: 0 for f in ALL_FEATURES}
    transition_counts: dict[str, int] = {f: 0 for f in ALL_FEATURES}

    for res in valid_results:
        seen = set(res.classification.features)
        is_trans = res.transition_within_window is True
        for feat in seen:
            if feat in counts:
                counts[feat] += 1
                if is_trans:
                    transition_counts[feat] += 1

    return [
        FeatureSummaryRow(
            model=model_name,
            feature=feat,
            count=counts[feat],
            transition_count=transition_counts[feat],
        )
        for feat in ALL_FEATURES
    ]


def evaluate_against_ground_truth(
    results: list[TurnDetectionResult],
    ground_truth: dict[str, bool] | None,
) -> GroundTruthEvaluation | None:
    """人手でラベリングした正解データがある場合のみ精度指標を算出する。"""
    if not ground_truth:
        return None

    tp = fp = fn = tn = 0
    for res in results:
        if not res.utterance.is_valid:
            continue
        uid = res.utterance.utterance_id
        if uid not in ground_truth:
            continue
        actual = bool(ground_truth[uid])
        pred = bool(res.is_turn_candidate)
        if pred and actual:
            tp += 1
        elif pred and not actual:
            fp += 1
        elif not pred and actual:
            fn += 1
        else:
            tn += 1

    support = tp + fn
    if tp + fp + fn + tn == 0:
        return None

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return GroundTruthEvaluation(
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1_score=round(f1, 4),
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        true_negatives=tn,
        support=support,
    )


class TurnMetricsTracker:
    """発話単位のターンテイキング検出結果を重複なく保持・集計するトラッカー。

    複数モデルが混在してもモデルごとに独立集計し、同一 (model, utterance_id) の
    重複計上を防止する。
    """

    def __init__(
        self,
        transition_window_ms: int = 2000,
        latency_type: str = "offline",
    ) -> None:
        self.transition_window_ms = transition_window_ms
        self.latency_type = latency_type
        self._model_order: list[str] = []
        self._results_by_model: dict[str, list[TurnDetectionResult]] = defaultdict(list)
        self._seen_keys: set[tuple[str, str]] = set()
        self._candidate_counts: dict[str, int] = defaultdict(int)

    def add(self, result: TurnDetectionResult) -> bool:
        """結果を追加する。既に同一 (model, utterance_id) が登録済みの場合は無視し False を返す。"""
        model = result.utterance.model_name
        key = (model, result.utterance.utterance_id)
        if key in self._seen_keys:
            return False
        self._seen_keys.add(key)
        if model not in self._model_order:
            self._model_order.append(model)
        self._results_by_model[model].append(result)
        if result.utterance.is_valid and result.is_turn_candidate:
            self._candidate_counts[model] += 1
        return True

    def remove(self, model_name: str, utterance_id: str) -> bool:
        """やり直し等で破棄された発話を削除する。"""
        key = (model_name, utterance_id)
        if key not in self._seen_keys:
            return False
        self._seen_keys.remove(key)
        rows = self._results_by_model.get(model_name, [])
        new_rows: list[TurnDetectionResult] = []
        removed_cand = False
        for r in rows:
            if r.utterance.utterance_id == utterance_id:
                if r.utterance.is_valid and r.is_turn_candidate:
                    removed_cand = True
                continue
            new_rows.append(r)
        self._results_by_model[model_name] = new_rows
        if removed_cand:
            self._candidate_counts[model_name] = max(
                0, self._candidate_counts[model_name] - 1
            )
        return True

    def candidate_count(self, model_name: str) -> int:
        return self._candidate_counts.get(model_name, 0)

    def update_speaker_labels(self, label_map: dict[str, str]) -> None:
        """F0ベースの話者再ラベリングを反映する（cluster_key は保持する）。"""
        for rows in self._results_by_model.values():
            for res in rows:
                ckey = res.utterance.cluster_key
                if ckey and ckey in label_map:
                    res.utterance.speaker_id = label_map[ckey]

    def finalize(
        self,
    ) -> tuple[
        list[TurnDetectionResult],
        list[ModelTurnSummary],
        list[FeatureSummaryRow],
    ]:
        all_results: list[TurnDetectionResult] = []
        summaries: list[ModelTurnSummary] = []
        feature_rows: list[FeatureSummaryRow] = []

        for model in self._model_order:
            rows = self._results_by_model[model]
            annotate_transitions(rows, transition_window_ms=self.transition_window_ms)
            all_results.extend(rows)
            summaries.append(
                summarize_model_results(
                    model_name=model,
                    results=rows,
                    latency_type=self.latency_type,
                )
            )
            feature_rows.extend(summarize_feature_counts(model_name=model, results=rows))

        return all_results, summaries, feature_rows


def compare_thresholds(
    results: list[TurnDetectionResult],
    base_config: TurnConfig,
    thresholds: tuple[float, ...] = (0.40, 0.50, 0.60, 0.70, 0.80),
    latency_type: str = "offline",
) -> list[tuple[float, list[ModelTurnSummary]]]:
    """同一の解析結果を再利用して複数閾値の比較を行う（実験D）。"""
    comparisons: list[tuple[float, list[ModelTurnSummary]]] = []
    for th in thresholds:
        cfg = replace(
            base_config,
            detector=replace(base_config.detector, threshold=float(th)),
        )
        rescored = TurnTakingDetector.reevaluate(results, cfg)
        tracker = TurnMetricsTracker(
            transition_window_ms=cfg.detector.transition_window_ms,
            latency_type=latency_type,
        )
        for r in rescored:
            tracker.add(r)
        _, summaries, _ = tracker.finalize()
        comparisons.append((float(th), summaries))
    return comparisons


def compare_feature_ablation(
    results: list[TurnDetectionResult],
    transition_window_ms: int = 2000,
    latency_type: str = "offline",
) -> dict[str, list[ModelTurnSummary]]:
    """言語的特徴ごとの単独判定と全特徴組み合わせを比較する（実験A）。"""
    patterns: dict[str, set[str] | None] = {
        "noun_end_only": {FEATURE_NOUN_END},
        "terminal_form_only": {
            FEATURE_VERB_END,
            FEATURE_ADJECTIVE_END,
            FEATURE_AUXILIARY_END,
            FEATURE_POLITE_END,
        },
        "final_particle_only": {FEATURE_FINAL_PARTICLE},
        "question_only": {FEATURE_QUESTION},
        "all_features": None,
    }
    output: dict[str, list[ModelTurnSummary]] = {}
    for name, allowed in patterns.items():
        tracker = TurnMetricsTracker(
            transition_window_ms=transition_window_ms,
            latency_type=latency_type,
        )
        for r in results:
            if allowed is None:
                is_cand = r.is_turn_candidate
            else:
                is_cand = bool(
                    r.utterance.is_valid
                    and any(f in allowed for f in r.classification.features)
                )
            tracker.add(
                replace(
                    r,
                    is_turn_candidate=is_cand,
                    next_speaker_id=None,
                    next_cluster_key=None,
                    next_speech_gap_ms=None,
                    observed_transition=None,
                    observed_transition_excl_backchannel=None,
                    transition_within_window=None,
                    transition_within_window_excl_backchannel=None,
                )
            )
        _, summaries, _ = tracker.finalize()
        output[name] = summaries
    return output
