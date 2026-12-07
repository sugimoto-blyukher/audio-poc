from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import (
    FEATURE_ADJECTIVE_END,
    FEATURE_AUXILIARY_END,
    FEATURE_BACKCHANNEL,
    FEATURE_CONTINUATION,
    FEATURE_FILLER,
    FEATURE_FINAL_PARTICLE,
    FEATURE_NOUN_END,
    FEATURE_POLITE_END,
    FEATURE_QUESTION,
    FEATURE_VERB_END,
)

DEFAULT_CONFIG_PATH = Path("turn_config.toml")


@dataclass
class DetectorConfig:
    threshold: float = 0.60
    transition_window_ms: int = 2000
    exclude_fillers: bool = True
    exclude_backchannels: bool = True


@dataclass
class FeatureWeights:
    noun_end: float = 0.60
    verb_end: float = 0.70
    adjective_end: float = 0.70
    auxiliary_end: float = 0.70
    polite_end: float = 0.80
    final_particle: float = 0.20
    question: float = 0.30
    continuation: float = -0.40
    backchannel: float = -0.50
    filler: float = -0.60

    def weight_for(self, feature: str) -> float:
        mapping = {
            FEATURE_NOUN_END: self.noun_end,
            FEATURE_VERB_END: self.verb_end,
            FEATURE_ADJECTIVE_END: self.adjective_end,
            FEATURE_AUXILIARY_END: self.auxiliary_end,
            FEATURE_POLITE_END: self.polite_end,
            FEATURE_FINAL_PARTICLE: self.final_particle,
            FEATURE_QUESTION: self.question,
            FEATURE_CONTINUATION: self.continuation,
            FEATURE_BACKCHANNEL: self.backchannel,
            FEATURE_FILLER: self.filler,
        }
        return float(mapping.get(feature, 0.0))


@dataclass
class LinguisticsConfig:
    split_mode: str = "C"

    def __post_init__(self) -> None:
        self.split_mode = self.split_mode.strip().upper()
        if self.split_mode not in ("A", "B", "C"):
            raise ValueError(
                f"Invalid split_mode: {self.split_mode!r}. Expected 'A', 'B', or 'C'."
            )


@dataclass
class OutputConfig:
    jsonl: bool = True
    csv: bool = True
    summary: bool = True
    verbose: bool = True


@dataclass
class TurnConfig:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    weights: FeatureWeights = field(default_factory=FeatureWeights)
    linguistics: LinguisticsConfig = field(default_factory=LinguisticsConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_toml(self) -> str:
        def _b(v: bool) -> str:
            return "true" if v else "false"

        lines = [
            "[detector]",
            f"threshold = {self.detector.threshold:.2f}",
            f"transition_window_ms = {self.detector.transition_window_ms}",
            f"exclude_fillers = {_b(self.detector.exclude_fillers)}",
            f"exclude_backchannels = {_b(self.detector.exclude_backchannels)}",
            "",
            "[weights]",
            f"noun_end = {self.weights.noun_end:.2f}",
            f"verb_end = {self.weights.verb_end:.2f}",
            f"adjective_end = {self.weights.adjective_end:.2f}",
            f"auxiliary_end = {self.weights.auxiliary_end:.2f}",
            f"polite_end = {self.weights.polite_end:.2f}",
            f"final_particle = {self.weights.final_particle:.2f}",
            f"question = {self.weights.question:.2f}",
            f"continuation = {self.weights.continuation:.2f}",
            f"backchannel = {self.weights.backchannel:.2f}",
            f"filler = {self.weights.filler:.2f}",
            "",
            "[linguistics]",
            f'split_mode = "{self.linguistics.split_mode}"',
            "",
            "[output]",
            f"jsonl = {_b(self.output.jsonl)}",
            f"csv = {_b(self.output.csv)}",
            f"summary = {_b(self.output.summary)}",
            f"verbose = {_b(self.output.verbose)}",
            "",
        ]
        return "\n".join(lines)


def _from_dict(data: dict[str, Any]) -> TurnConfig:
    det_raw = data.get("detector", {})
    w_raw = data.get("weights", {})
    ling_raw = data.get("linguistics", {})
    out_raw = data.get("output", {})

    detector = DetectorConfig(
        threshold=float(det_raw.get("threshold", 0.60)),
        transition_window_ms=int(det_raw.get("transition_window_ms", 2000)),
        exclude_fillers=bool(det_raw.get("exclude_fillers", True)),
        exclude_backchannels=bool(det_raw.get("exclude_backchannels", True)),
    )
    weights = FeatureWeights(
        noun_end=float(w_raw.get("noun_end", 0.60)),
        verb_end=float(w_raw.get("verb_end", 0.70)),
        adjective_end=float(w_raw.get("adjective_end", 0.70)),
        auxiliary_end=float(w_raw.get("auxiliary_end", 0.70)),
        polite_end=float(w_raw.get("polite_end", 0.80)),
        final_particle=float(w_raw.get("final_particle", 0.20)),
        question=float(w_raw.get("question", 0.30)),
        continuation=float(w_raw.get("continuation", -0.40)),
        backchannel=float(w_raw.get("backchannel", -0.50)),
        filler=float(w_raw.get("filler", -0.60)),
    )
    linguistics = LinguisticsConfig(
        split_mode=str(ling_raw.get("split_mode", "C")),
    )
    output = OutputConfig(
        jsonl=bool(out_raw.get("jsonl", True)),
        csv=bool(out_raw.get("csv", True)),
        summary=bool(out_raw.get("summary", True)),
        verbose=bool(out_raw.get("verbose", True)),
    )
    return TurnConfig(
        detector=detector,
        weights=weights,
        linguistics=linguistics,
        output=output,
    )


def load_turn_config(
    path: Path | str | None = None,
    threshold_override: float | None = None,
) -> TurnConfig:
    if path is not None:
        cfg_path = Path(path)
        if not cfg_path.exists():
            raise FileNotFoundError(f"設定ファイルが見つかりません: {cfg_path}")
        with cfg_path.open("rb") as f:
            raw = tomllib.load(f)
        cfg = _from_dict(raw)
    elif DEFAULT_CONFIG_PATH.exists():
        with DEFAULT_CONFIG_PATH.open("rb") as f:
            raw = tomllib.load(f)
        cfg = _from_dict(raw)
    else:
        cfg = TurnConfig()

    if threshold_override is not None:
        cfg.detector.threshold = float(threshold_override)

    return cfg
