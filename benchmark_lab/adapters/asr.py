from time import perf_counter

from ..domain.models import AudioSegment, TranscriptionResult
from ..infrastructure.config_loader import MODEL_CONFIGS


class RunnerAdapter:
    def __init__(self, model: str, options: dict) -> None:
        self.options = MODEL_CONFIGS[model] | options
        self.runner = None

    def prepare(self) -> tuple[float, float | None, str]:
        from pathlib import Path

        model_id = self.options["model_id"]
        started = perf_counter()
        download_ms = None
        if self.options["backend"] == "faster-whisper":
            from faster_whisper.utils import download_model

            from huggingface_hub.errors import LocalEntryNotFoundError

            try:
                path = Path(download_model(model_id, local_files_only=True))
            except LocalEntryNotFoundError:
                download_started = perf_counter()
                path = Path(download_model(model_id))
                download_ms = (perf_counter() - download_started) * 1000
            self.options["model_id"] = str(path)
            revision = path.name
        else:
            import os
            import whisper

            url = whisper._MODELS[model_id]
            cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "whisper"
            cached = (cache / url.rsplit("/", 1)[-1]).is_file()
            download_started = perf_counter()
            self.options["model_id"] = str(whisper._download(url, str(cache), False))
            if not cached:
                download_ms = (perf_counter() - download_started) * 1000
            revision = url.split("/")[-2]
        return (perf_counter() - started) * 1000, download_ms, revision

    def load(self) -> None:
        from asr_core import build_runner

        self.runner = build_runner(self.options)

    def warmup(self) -> None:
        self.runner.warmup()

    def transcribe(self, segment: AudioSegment) -> TranscriptionResult:
        import soundfile as sf

        audio, _ = sf.read(segment.audio_path, dtype="float32")
        started = perf_counter()
        text = self.runner.transcribe_array(audio)
        return TranscriptionResult(segment.segment_id, text, (perf_counter() - started) * 1000)

    def close(self) -> None:
        self.runner = None
