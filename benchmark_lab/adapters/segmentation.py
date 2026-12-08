from pathlib import Path
from time import perf_counter, sleep
from typing import Callable

from ..domain.models import AudioSegment


def segment_audio(audio, options: dict, directory: Path,
                  on_segment: Callable[[AudioSegment], None] | None = None,
                  clock_start: float | None = None, flush_reason: str = "end_of_file"):
    import numpy as np
    import soundfile as sf

    from realtime_benchmark import VadConfig, VadSegmenter, build_vad_backend

    config = VadConfig(backend=options["vad"], strict_segmentation=True, **{
        key: value for key, value in options.items() if key != "vad"
    })
    backend = build_vad_backend(config.backend, config.threshold, config.webrtc_mode)
    segmenter = VadSegmenter(backend, config)
    pcm = np.clip(audio * 32768, -32768, 32767).astype("<i2")
    size = backend.frame_samples
    frames, segments = [], []
    (directory / "audio").mkdir(parents=True, exist_ok=True)
    duration = len(pcm) / 16000

    def save(segment):
        if segment is None:
            return
        key = f"segment_{len(segments) + 1:05d}"
        path = directory / "audio" / f"{key}.wav"
        start = max(0, segment.start_offset_s)
        end = min(duration, segment.end_offset_s)
        sf.write(path, segment.audio[:round((end - start) * 16000)], 16000)
        result = AudioSegment(key, max(0, segment.speech_start_t),
                              min(duration, segment.speech_end_t), str(path),
                              segment.end_reason, min(duration, segment.commit_t), start, end)
        segments.append(result)
        if on_segment:
            on_segment(result)

    for offset in range(0, len(pcm), size):
        chunk = pcm[offset:offset + size]
        end = (offset + len(chunk)) / 16000
        if clock_start is not None:
            sleep(max(0, clock_start + end - perf_counter()))
        padded = np.pad(chunk, (0, size - len(chunk))) if len(chunk) < size else chunk
        status, segment = segmenter.feed_frame(padded.tobytes(), (offset + size) / 16000)
        frames.append(dict(start_s=offset / 16000, end_s=end, speech=status.is_speech,
                           probability=status.probability, inference_ms=status.infer_ms,
                           level=status.level))
        save(segment)
    save(segmenter.flush(duration, flush_reason))
    return segments, frames, segmenter.discarded_short_count
