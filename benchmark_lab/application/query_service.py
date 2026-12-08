import csv
from pathlib import Path

from .experiment_matrix import condition_key
from ..evaluation.accuracy import align
from ..infrastructure.result_repository import read_json, write_json


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def cases(run: Path) -> dict[str, Path]:
    return {path.parent.name: path.parent for path in sorted(run.glob("cases/*/metrics.json"))}


def transcripts(selected: list[Path]) -> list[dict]:
    sources = []
    for path in selected:
        meta = read_json(path / "case_meta.json")
        spec = meta["case"]
        label = f"{spec['model']} · {path.name[:7]}"
        data = [row | {"start_s": float(row["start_s"]), "end_s": float(row["end_s"])}
                for row in rows(path / "transcriptions.csv")]
        sources.append((label, data))
    if not sources:
        return []
    anchor = sources[0][1]
    result = [{k: row[k] for k in ("start_s", "end_s", "audio_path", "segment_id")}
              for row in anchor]
    for target, row in zip(result, anchor):
        target[sources[0][0]] = row["text"]
        target["speaker_id"] = row["speaker_id"]
    reference = selected[0] / "reference.json"
    comparisons = sources[1:]
    if reference.exists():
        comparisons = [("Reference", read_json(reference)), *comparisons]
    index = {id(row): idx for idx, row in enumerate(anchor)}
    for label, data in comparisons:
        for row, match in align(anchor, data):
            result[index[id(row)]][label] = match.get("text")
    return result


def reevaluate(case: Path, threshold: float, weights: dict, window: int) -> list[dict]:
    from turn_taking.config import load_turn_config
    from turn_taking.detector import compute_turn_score, decide_turn_candidate
    from turn_taking.models import ClassificationResult

    stored = case / "turn_config.toml"
    config = load_turn_config(stored if stored.exists() else None)
    config.detector.threshold = threshold
    config.detector.transition_window_ms = window
    for key, value in weights.items():
        setattr(config.weights, key, value)
    segments = {row["segment_id"]: row for row in rows(case / "segments.csv")}
    events = read_json(case / "turn_events.json")
    for event in events:
        classification = ClassificationResult(
            event["features"], event["is_backchannel"], event["is_filler"],
            event["last_surface"], event["last_pos"], event["last_conjugation"],
        )
        score = compute_turn_score(event["features"], config)
        event["score"] = score
        event["is_turn_candidate"] = (
            segments[event["utterance_id"]]["reason"] != "max_duration"
            and decide_turn_candidate(score, classification, event["is_valid"], config)
        )
        gap = event["next_speech_gap_ms"]
        observed = event["observed_transition"]
        event["transition_within_window"] = observed and gap <= window if (
            isinstance(observed, bool) and isinstance(gap, (int, float))
        ) else None
    return events


def save_reevaluation(case: Path, threshold: float, weights: dict, window: int) -> Path:
    settings = {"threshold": threshold, "weights": weights, "transition_window_ms": window}
    path = case / "reevaluations" / f"{condition_key(settings)}.json"
    write_json(path, {"settings": settings, "events": reevaluate(case, threshold, weights, window)})
    return path
