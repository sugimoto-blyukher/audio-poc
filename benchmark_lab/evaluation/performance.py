from statistics import mean, quantiles

from .accuracy import ratio


def performance(emit, rows, resources, timings, realtime):
    for key, value in timings.items():
        if key.endswith("_ms"):
            emit(key, value, "ms", int(value is not None))
    for key in ("inference_ms", "embed_ms", "analysis_ms", "commit_wait_ms",
                "queue_wait_ms", "end_to_end_ms", "queue_depth"):
        if key in ("commit_wait_ms", "queue_wait_ms", "end_to_end_ms", "queue_depth") and not realtime:
            continue
        values = [row[key] for row in rows if row.get(key) is not None]
        emit(key, mean(values) if values else None,
             "count" if key == "queue_depth" else "ms", len(values))
        if key == "queue_depth":
            emit("max_queue_depth", max(values, default=None), "count", len(values))
    inferred = [row for row in rows if row.get("inference_ms") is not None]
    emit("rtf", ratio(sum(row["inference_ms"] for row in inferred),
                      1000 * sum(row["audio_duration_s"] for row in inferred)),
         "ratio", len(inferred))
    emit("peak_rss", max((row["rss_mib"] for row in resources), default=None),
         "MiB", len(resources))
    cpu = [row["cpu_percent"] for row in resources if row["cpu_percent"] is not None]
    emit("cpu_percent", mean(cpu) if cpu else None, "%", len(cpu))


def vad(emit, segments, frames, duration, discarded):
    timings = [row["inference_ms"] for row in frames]
    lengths = [row["end_s"] - row["start_s"] for row in segments]
    emit("vad_ms_per_audio_s", ratio(sum(timings), duration), "ms/s", len(timings))
    emit("vad_mean_frame_ms", mean(timings) if timings else None, "ms", len(timings))
    emit("vad_p95_frame_ms", quantiles(timings, n=20, method="inclusive")[-1]
         if len(timings) >= 2 else next(iter(timings), None), "ms", len(timings))
    emit("vad_speech_rate", ratio(sum(row["end_s"] - row["start_s"] for row in frames
                                     if row["speech"]), duration), "ratio", len(frames))
    emit("vad_segments", len(segments), "count", len(segments))
    emit("vad_mean_segment_length", mean(lengths) if lengths else None, "s", len(lengths))
    emit("vad_max_segment_length", max(lengths, default=None), "s", len(lengths))
    emit("vad_forced_splits", sum(row["reason"] == "max_duration" for row in segments),
         "count", len(segments))
    emit("vad_discarded_short", discarded, "count", len(frames))
