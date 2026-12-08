from collections import defaultdict
from dataclasses import asdict
from statistics import mean, median, stdev

from ..domain.models import RunSummary


def summarize(metrics: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in metrics:
        key = (row["condition"], row["target"], row["name"], row["unit"])
        values = groups[key]
        if row["value"] is not None:
            values.append(row["value"])
    summaries = []
    for (condition, target, name, unit), values in sorted(groups.items()):
        summary = RunSummary(condition, name, len(values), mean(values) if values else None,
                             median(values) if values else None,
                             stdev(values) if len(values) > 1 else None,
                             min(values, default=None), max(values, default=None))
        summaries.append(asdict(summary) | {"target": target, "unit": unit})
    return summaries


def overall_rtf(cases: list[tuple[dict, list[dict]]]) -> list[dict]:
    """Aggregate audio-weighted RTF within each execution and speaker-count condition."""
    groups = defaultdict(lambda: [0.0, 0.0, 0])
    for meta, rows in cases:
        for row in rows:
            if row.get("inference_ms") in (None, ""):
                continue
            totals = groups[meta["condition"]]
            totals[0] += float(row["inference_ms"])
            totals[1] += float(row["audio_duration_s"])
            totals[2] += 1
    return [
        {"condition": key, "inference_ms": ms, "audio_duration_s": duration,
         "sample_count": count, "rtf": ms / (duration * 1000) if duration else None}
        for key, (ms, duration, count) in sorted(groups.items())
    ]
