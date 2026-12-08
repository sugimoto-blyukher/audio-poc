import math
from pathlib import Path

from ..infrastructure.result_repository import write_json


def record(output: Path, seconds: float) -> dict:
    import sounddevice as sd
    import soundfile as sf

    if output.suffix.lower() != ".wav" or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Recording requires a new WAV path and positive duration")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame_count = round(seconds * 16000)
    overflows = 0
    recorded = 0
    reason = "end_of_file"
    with output.open("xb") as file:
        with (sf.SoundFile(file, mode="w", samplerate=16000, channels=1,
                           subtype="PCM_16", format="WAV") as audio,
              sd.InputStream(samplerate=16000, channels=1, dtype="int16") as source):
            try:
                while frame_count:
                    chunk, overflow = source.read(min(frame_count, 1600))
                    audio.write(chunk)
                    overflows += int(overflow)
                    frame_count -= len(chunk)
                    recorded += len(chunk)
            except KeyboardInterrupt:
                reason = "manual_stop"
    metadata = {"path": str(output.resolve()), "seconds": recorded / 16000,
                "input_overflows": overflows, "end_reason": reason}
    write_json(output.with_suffix(output.suffix + ".session.json"), metadata)
    return metadata
