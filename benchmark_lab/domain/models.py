from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any


class BenchmarkType(StrEnum):
    ASR = "asr_comparison"
    VAD = "vad_comparison"
    FULL = "full_comparison"
    REALTIME = "realtime"


class RunState(StrEnum):
    PENDING = "PENDING"
    PREPARING = "PREPARING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class AudioSample:
    sample_id: str
    audio_path: Path
    language: str
    num_speakers: int | None
    scenario: str
    reference_path: Path | None


@dataclass(frozen=True)
class AudioSegment:
    segment_id: str
    start_s: float
    end_s: float
    audio_path: str
    reason: str
    commit_s: float
    audio_start_s: float
    audio_end_s: float


@dataclass(frozen=True)
class SpeakerAssignment:
    segment_id: str
    speaker_id: str
    similarity: float
    embed_ms: float
    relabelled: bool


@dataclass(frozen=True)
class TranscriptionResult:
    segment_id: str
    text: str
    inference_ms: float | None


@dataclass(frozen=True)
class LinguisticResult:
    segment_id: str
    features: list[str]
    tokens: list[dict]
    score: float
    candidate: bool


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    kind: BenchmarkType
    repetitions: int
    warmup_runs: int
    seed: int
    shuffle: bool
    manifest: Path
    segmentation: dict[str, Any]
    diarization: dict[str, Any]
    models: list[str]
    conditions: list[dict]
    asr: dict[str, Any]
    evaluation: dict[str, bool]
    resource_interval_s: float


@dataclass(frozen=True)
class ExperimentSpec:
    case_id: str
    sample: AudioSample
    model: str | None
    segmentation: dict
    repetition: int


@dataclass(frozen=True)
class ExperimentRun:
    run_id: str
    state: RunState
    message: str = ""


@dataclass(frozen=True)
class MetricResult:
    name: str
    value: float | None
    unit: str
    sample_count: int
    target: str
    condition: str

    @property
    def valid(self) -> bool:
        return self.value is not None


@dataclass(frozen=True)
class ResourceUsage:
    elapsed_s: float
    rss_mib: float
    cpu_percent: float | None
    stage: str


@dataclass(frozen=True)
class BenchmarkResult:
    spec: ExperimentSpec
    metrics: list[MetricResult]


@dataclass(frozen=True)
class RunSummary:
    condition: str
    metric: str
    count: int
    mean: float | None
    median: float | None
    stdev: float | None
    minimum: float | None
    maximum: float | None
