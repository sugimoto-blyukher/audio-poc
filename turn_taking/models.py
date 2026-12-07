from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# 言語的特徴の分類ID
FEATURE_NOUN_END = "NOUN_END"
FEATURE_VERB_END = "VERB_END"
FEATURE_ADJECTIVE_END = "ADJECTIVE_END"
FEATURE_AUXILIARY_END = "AUXILIARY_END"
FEATURE_POLITE_END = "POLITE_END"
FEATURE_FINAL_PARTICLE = "FINAL_PARTICLE"
FEATURE_QUESTION = "QUESTION"
FEATURE_CONTINUATION = "CONTINUATION"
FEATURE_BACKCHANNEL = "BACKCHANNEL"
FEATURE_FILLER = "FILLER"
FEATURE_UNKNOWN = "UNKNOWN"

ALL_FEATURES: tuple[str, ...] = (
    FEATURE_NOUN_END,
    FEATURE_VERB_END,
    FEATURE_ADJECTIVE_END,
    FEATURE_AUXILIARY_END,
    FEATURE_POLITE_END,
    FEATURE_FINAL_PARTICLE,
    FEATURE_QUESTION,
    FEATURE_CONTINUATION,
    FEATURE_BACKCHANNEL,
    FEATURE_FILLER,
    FEATURE_UNKNOWN,
)

# 基礎スコア対象（同一発話内で重複加算せず最大値を採用する特徴群）
BASE_ENDING_FEATURES: frozenset[str] = frozenset(
    {
        FEATURE_NOUN_END,
        FEATURE_VERB_END,
        FEATURE_ADJECTIVE_END,
        FEATURE_AUXILIARY_END,
        FEATURE_POLITE_END,
    }
)

# 加減点対象（基礎スコアに対して加算・減算する特徴群）
MODIFIER_FEATURES: frozenset[str] = frozenset(
    {
        FEATURE_FINAL_PARTICLE,
        FEATURE_QUESTION,
        FEATURE_CONTINUATION,
        FEATURE_BACKCHANNEL,
        FEATURE_FILLER,
    }
)


@dataclass
class Utterance:
    utterance_id: str
    speaker_id: str | None
    cluster_key: str | None
    start_s: float
    end_s: float
    text: str
    model_name: str
    is_valid: bool


@dataclass(frozen=True)
class TokenInfo:
    surface: str
    dictionary_form: str
    normalized_form: str
    pos: str
    pos_detail1: str
    pos_detail2: str
    pos_detail3: str
    conjugation_type: str
    conjugation_form: str

    @property
    def is_punctuation_or_space(self) -> bool:
        return self.pos in ("補助記号", "空白")

    @property
    def is_terminal_conjugation(self) -> bool:
        return self.conjugation_form.startswith("終止形")

    @property
    def pos_label(self) -> str:
        if self.pos_detail1 and self.pos_detail1 != "*":
            return f"{self.pos}-{self.pos_detail1}"
        return self.pos


@dataclass
class AnalysisResult:
    raw_text: str
    tokens: list[TokenInfo]
    meaningful_tokens: list[TokenInfo]
    last_token: TokenInfo | None
    has_question_mark: bool
    has_terminal_punctuation: bool
    analysis_ms: float


@dataclass
class ClassificationResult:
    features: list[str]
    is_backchannel: bool
    is_filler: bool
    last_surface: str
    last_pos: str
    last_conjugation: str


@dataclass
class TurnDetectionResult:
    utterance: Utterance
    analysis: AnalysisResult
    classification: ClassificationResult
    score: float
    is_turn_candidate: bool
    detection_latency_ms: float | None = None
    next_speaker_id: str | None = None
    next_cluster_key: str | None = None
    next_speech_gap_ms: float | None = None
    observed_transition: bool | None = None
    observed_transition_excl_backchannel: bool | None = None
    transition_within_window: bool | None = None
    transition_within_window_excl_backchannel: bool | None = None

    def to_event_dict(self) -> dict[str, Any]:
        return {
            "utterance_id": self.utterance.utterance_id,
            "model": self.utterance.model_name,
            "speaker_id": self.utterance.speaker_id or "",
            "cluster_key": self.utterance.cluster_key or "",
            "start_s": round(self.utterance.start_s, 3),
            "end_s": round(self.utterance.end_s, 3),
            "text": self.utterance.text,
            "last_surface": self.classification.last_surface,
            "last_pos": self.classification.last_pos,
            "last_conjugation": self.classification.last_conjugation,
            "features": ",".join(self.classification.features),
            "score": round(self.score, 4),
            "is_turn_candidate": self.is_turn_candidate,
            "next_speaker_id": self.next_speaker_id or "",
            "next_speech_gap_ms": (
                round(self.next_speech_gap_ms, 1)
                if self.next_speech_gap_ms is not None
                else ""
            ),
            "observed_transition": (
                "" if self.observed_transition is None else self.observed_transition
            ),
            "transition_within_window": (
                ""
                if self.transition_within_window is None
                else self.transition_within_window
            ),
            "analysis_ms": round(self.analysis.analysis_ms, 3),
            "detection_latency_ms": (
                round(self.detection_latency_ms, 1)
                if self.detection_latency_ms is not None
                else ""
            ),
            "is_valid": self.utterance.is_valid,
        }

    def to_jsonl_dict(self) -> dict[str, Any]:
        d = self.to_event_dict()
        d["features"] = list(self.classification.features)
        d["is_backchannel"] = self.classification.is_backchannel
        d["is_filler"] = self.classification.is_filler
        d["next_cluster_key"] = self.next_cluster_key or ""
        d["observed_transition_excl_backchannel"] = (
            ""
            if self.observed_transition_excl_backchannel is None
            else self.observed_transition_excl_backchannel
        )
        d["transition_within_window_excl_backchannel"] = (
            ""
            if self.transition_within_window_excl_backchannel is None
            else self.transition_within_window_excl_backchannel
        )
        return d


@dataclass
class ModelTurnSummary:
    model: str
    total_utterances: int
    valid_utterances: int
    unknown_utterances: int
    backchannel_utterances: int
    filler_utterances: int
    turn_candidates: int
    turn_candidate_rate: float
    observed_transitions: int
    observed_transitions_excl_backchannel: int
    candidate_transitions: int
    candidate_transitions_excl_backchannel: int
    comparable_candidates: int
    candidate_transition_rate: float | None
    candidate_transition_rate_excl_backchannel: float | None
    candidates_per_minute: float
    mean_analysis_ms: float
    mean_detection_latency_ms: float | None
    p95_detection_latency_ms: float | None
    latency_type: str = "offline"

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "total_utterances": self.total_utterances,
            "valid_utterances": self.valid_utterances,
            "unknown_utterances": self.unknown_utterances,
            "backchannel_utterances": self.backchannel_utterances,
            "filler_utterances": self.filler_utterances,
            "turn_candidates": self.turn_candidates,
            "turn_candidate_rate": round(self.turn_candidate_rate, 4),
            "observed_transitions": self.observed_transitions,
            "observed_transitions_excl_backchannel": self.observed_transitions_excl_backchannel,
            "candidate_transitions": self.candidate_transitions,
            "candidate_transitions_excl_backchannel": self.candidate_transitions_excl_backchannel,
            "comparable_candidates": self.comparable_candidates,
            "candidate_transition_rate": (
                round(self.candidate_transition_rate, 4)
                if self.candidate_transition_rate is not None
                else ""
            ),
            "candidate_transition_rate_excl_backchannel": (
                round(self.candidate_transition_rate_excl_backchannel, 4)
                if self.candidate_transition_rate_excl_backchannel is not None
                else ""
            ),
            "candidates_per_minute": round(self.candidates_per_minute, 2),
            "mean_analysis_ms": round(self.mean_analysis_ms, 3),
            "mean_detection_latency_ms": (
                round(self.mean_detection_latency_ms, 1)
                if self.mean_detection_latency_ms is not None
                else ""
            ),
            "p95_detection_latency_ms": (
                round(self.p95_detection_latency_ms, 1)
                if self.p95_detection_latency_ms is not None
                else ""
            ),
            "latency_type": self.latency_type,
        }


@dataclass
class FeatureSummaryRow:
    model: str
    feature: str
    count: int
    transition_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "feature": self.feature,
            "count": self.count,
            "transition_count": self.transition_count,
        }


@dataclass
class GroundTruthEvaluation:
    precision: float
    recall: float
    f1_score: float
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    support: int
    extra: dict[str, Any] = field(default_factory=dict)
