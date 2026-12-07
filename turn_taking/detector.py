from __future__ import annotations

from dataclasses import replace

from .analyzer import MorphologicalAnalyzer
from .classifier import UtteranceClassifier
from .config import TurnConfig
from .models import (
    BASE_ENDING_FEATURES,
    ClassificationResult,
    MODIFIER_FEATURES,
    TurnDetectionResult,
    Utterance,
)


def compute_turn_score(
    features: list[str],
    config: TurnConfig,
) -> float:
    """言語的特徴のリストからターン終了候補スコア（0.0〜1.0）を計算する。

    同一の文法的基礎特徴（体言止め・動詞/形容詞/助動詞終止形・丁寧表現）は
    重複加算せず最大値を基礎スコアとし、終助詞・疑問・継続・相づち・フィラーを
    加減点として反映する。
    """
    weights = config.weights
    base_weights = [
        weights.weight_for(feat) for feat in features if feat in BASE_ENDING_FEATURES
    ]
    base_score = max(base_weights) if base_weights else 0.0

    modifier_score = sum(
        weights.weight_for(feat) for feat in features if feat in MODIFIER_FEATURES
    )

    raw_score = base_score + modifier_score
    return max(0.0, min(1.0, round(raw_score, 6)))


def decide_turn_candidate(
    score: float,
    classification: ClassificationResult,
    is_valid: bool,
    config: TurnConfig,
) -> bool:
    """スコアおよび除外ルールからターン終了候補かどうかを判定する。"""
    if not is_valid:
        return False
    if config.detector.exclude_fillers and classification.is_filler:
        return False
    if config.detector.exclude_backchannels and classification.is_backchannel:
        return False
    return score >= config.detector.threshold


class TurnTakingDetector:
    """発話単位で形態素解析・特徴分類・ターン終了候補判定を行うパイプライン"""

    def __init__(
        self,
        config: TurnConfig,
        analyzer: MorphologicalAnalyzer | None = None,
        classifier: UtteranceClassifier | None = None,
    ) -> None:
        self.config = config
        self.analyzer = analyzer or MorphologicalAnalyzer(
            split_mode=config.linguistics.split_mode
        )
        self.classifier = classifier or UtteranceClassifier()

    def detect(
        self,
        utterance: Utterance,
        detection_latency_ms: float | None = None,
    ) -> TurnDetectionResult:
        analysis = self.analyzer.analyze(utterance.text)
        classification = self.classifier.classify(analysis)
        score = compute_turn_score(classification.features, self.config)
        is_candidate = decide_turn_candidate(
            score=score,
            classification=classification,
            is_valid=utterance.is_valid,
            config=self.config,
        )
        return TurnDetectionResult(
            utterance=utterance,
            analysis=analysis,
            classification=classification,
            score=score,
            is_turn_candidate=is_candidate,
            detection_latency_ms=detection_latency_ms,
        )

    @staticmethod
    def reevaluate(
        results: list[TurnDetectionResult],
        config: TurnConfig,
    ) -> list[TurnDetectionResult]:
        """既存の解析・分類結果を再利用し、ASRや形態素解析を再実行せずに
        新しい閾値・重み設定で再判定する（実験D用）。
        """
        updated: list[TurnDetectionResult] = []
        for r in results:
            new_score = compute_turn_score(r.classification.features, config)
            new_cand = decide_turn_candidate(
                score=new_score,
                classification=r.classification,
                is_valid=r.utterance.is_valid,
                config=config,
            )
            updated.append(
                replace(
                    r,
                    score=new_score,
                    is_turn_candidate=new_cand,
                    next_speaker_id=None,
                    next_cluster_key=None,
                    next_speech_gap_ms=None,
                    observed_transition=None,
                    observed_transition_excl_backchannel=None,
                    transition_within_window=None,
                    transition_within_window_excl_backchannel=None,
                )
            )
        return updated
