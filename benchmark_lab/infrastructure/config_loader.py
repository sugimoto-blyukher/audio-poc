import math
import tomllib
from pathlib import Path

from ..domain.models import BenchmarkType, ExperimentConfig
from .dataset_repository import resolve_path

MODEL_CONFIGS = {
    f"{engine}-{size}-{precision}": {
        "backend": "faster-whisper" if engine == "faster" else "openai-whisper",
        "model_id": size,
        "compute_type": precision if precision == "int8" else "float32",
    }
    for engine, precisions in (("faster", ("int8", "fp32")), ("whisper", ("fp32",)))
    for size in ("small", "medium")
    for precision in precisions
}
ALIASES = {f"faster-whisper-{key.removeprefix('faster-')}": key
           for key in MODEL_CONFIGS if key.startswith("faster-")}
ALIASES.update({f"openai-whisper-{size}": f"whisper-{size}-fp32"
                for size in ("small", "medium")})

ASR_DEFAULTS = dict(device="cpu", language="ja", task="transcribe", beam_size=5,
                    cpu_threads=4, temperature=0.0, condition_on_previous_text=False,
                    vad_filter=False)
SEGMENT_DEFAULTS = dict(vad="silero", threshold=0.5, webrtc_mode=2, pre_roll_ms=300,
                        min_speech_ms=150, hangover_ms=600, min_utterance_ms=400,
                        max_utterance_s=30.0, tail_keep_ms=150)


def merge(defaults: dict, overrides: dict) -> dict:
    unknown = overrides.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")
    return defaults | overrides


def positive_int(value: int, name: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def segmentation(defaults: dict, overrides: dict) -> dict:
    values = merge(defaults, overrides)
    if values["vad"] not in ("webrtc", "silero"):
        raise ValueError("Unknown VAD backend")
    if not 0 <= values["threshold"] <= 1 or values["webrtc_mode"] not in range(4):
        raise ValueError("Invalid VAD threshold or WebRTC mode")
    for key in ("pre_roll_ms", "min_speech_ms", "hangover_ms", "min_utterance_ms",
                "tail_keep_ms"):
        positive_int(values[key], key, 0 if key == "tail_keep_ms" else 1)
    maximum = values["max_utterance_s"]
    if not math.isfinite(maximum) or maximum * 1000 < max(
        values["min_utterance_ms"], values["min_speech_ms"]
    ):
        raise ValueError("max_utterance_s must cover the minimum speech and utterance")
    return values


def load_config(path: Path) -> ExperimentConfig:
    with path.open("rb") as file:
        data = tomllib.load(file)
    exp = merge(
        {"name": None, "type": None, "execution": "sequential", "repetitions": 3,
         "warmup_runs": 1, "seed": 42, "shuffle": False, "resource_interval_s": 0.1},
        data["experiment"],
    )
    if not isinstance(exp["name"], str) or not exp["name"].strip():
        raise ValueError("Experiment name is required")
    if type(exp["seed"]) is not int or type(exp["shuffle"]) is not bool:
        raise ValueError("seed must be an integer and shuffle must be boolean")
    kind = BenchmarkType(exp["type"])
    if exp.get("execution", "sequential") != "sequential":
        raise ValueError("Only sequential execution is supported")
    asr = merge(ASR_DEFAULTS, data.get("asr", {}).get("common", {}))
    positive_int(asr["cpu_threads"], "cpu_threads")
    positive_int(asr["beam_size"], "beam_size")
    if (asr["device"] != "cpu" or asr["temperature"] != 0
            or asr["vad_filter"] is not False
            or type(asr["condition_on_previous_text"]) is not bool
            or asr["task"] not in ("translate", "transcribe")):
        raise ValueError("Comparison requires CPU, temperature=0 and vad_filter=false")
    options = dict(data.get("segmentation", {}))
    reuse = options.pop("reuse_segments", kind == BenchmarkType.ASR)
    if kind == BenchmarkType.ASR and reuse is not True:
        raise ValueError("ASR comparison requires reuse_segments=true")
    base = segmentation(SEGMENT_DEFAULTS, options)
    matrix = data.get("matrix", {})
    models = [ALIASES.get(model, model) for model in matrix.get("models", [])]
    if kind == BenchmarkType.VAD and models:
        raise ValueError("VAD-only comparison cannot have ASR models")
    if kind != BenchmarkType.VAD and (not models or set(models) - MODEL_CONFIGS.keys()):
        raise ValueError("ASR models must be selected from the registered configurations")
    conditions = [segmentation(base, row) for row in matrix.get("conditions", [{}])]
    if not conditions or (kind == BenchmarkType.ASR and len(conditions) != 1):
        raise ValueError("ASR comparison requires exactly one shared segmentation")
    diar = merge({"enabled": False, "num_speakers": None, "model_path": None},
                 data.get("diarization", {}))
    if type(diar["enabled"]) is not bool:
        raise ValueError("diarization.enabled must be boolean")
    if kind == BenchmarkType.VAD and diar["enabled"]:
        raise ValueError("VAD-only comparison cannot run diarization")
    if diar["num_speakers"] is not None:
        positive_int(diar["num_speakers"], "num_speakers")
    if diar["model_path"]:
        diar["model_path"] = str(resolve_path(diar["model_path"], path.parent))
    evaluation = merge(dict(performance=True, transcription=True, linguistics=True,
                            turn_taking=True, vad=True, diarization=True),
                       data.get("evaluation", {}))
    if any(type(value) is not bool for value in evaluation.values()):
        raise ValueError("Evaluation settings must be boolean")
    interval = exp.get("resource_interval_s", 0.1)
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("resource_interval_s must be positive")
    return ExperimentConfig(
        exp["name"], kind, positive_int(exp.get("repetitions", 3), "repetitions"),
        positive_int(exp.get("warmup_runs", 1), "warmup_runs", 0), exp.get("seed", 42),
        exp.get("shuffle", False), resolve_path(data["dataset"]["manifest"], path.parent),
        base, diar, models, conditions, asr, evaluation, interval,
    )
