import hashlib
import json
import random
from dataclasses import asdict

from ..domain.models import AudioSample, ExperimentConfig, ExperimentSpec


def condition_key(value: object) -> str:
    content = json.dumps(value, sort_keys=True, default=str, allow_nan=False)
    return hashlib.sha256(content.encode()).hexdigest()[:24]


def build_matrix(config: ExperimentConfig, samples: list[AudioSample]) -> list[ExperimentSpec]:
    cases = []
    seen = set()
    for repetition in range(1, config.repetitions + 1):
        for sample in samples:
            for options in config.conditions:
                for model in config.models or [None]:
                    case_id = condition_key([sample.sample_id, options, model, repetition])
                    if case_id in seen:
                        raise ValueError(f"Duplicate experiment condition: {sample.sample_id}, {model}")
                    seen.add(case_id)
                    cases.append(ExperimentSpec(case_id, sample, model, options, repetition))
    if config.shuffle:
        random.Random(config.seed).shuffle(cases)
    return cases


def describe(config: ExperimentConfig, cases: list[ExperimentSpec]) -> dict:
    return {
        "name": config.name,
        "type": config.kind,
        "validation": "ok",
        "case_count": len(cases),
        "sample_count": len({case.sample.sample_id for case in cases}),
        "model_count": len(config.models),
        "required_models": config.models,
        "repetitions": config.repetitions,
        "execution": "sequential",
        "order": [asdict(case) for case in cases],
    }
