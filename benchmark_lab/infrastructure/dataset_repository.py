import csv
import hashlib
import json
from pathlib import Path

from ..domain.models import AudioSample


def resolve_path(value: str, base: Path) -> Path:
    path = Path(value)
    local = base / path
    return (local if path.is_absolute() or local.exists() or not path.exists() else path).resolve()


def file_hash(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_samples(manifest: Path) -> list[AudioSample]:
    samples = []
    ids = set()
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"sample_id", "audio_path"}.issubset(reader.fieldnames or []):
            raise ValueError("Manifest requires sample_id and audio_path columns")
        for row in reader:
            identifier = row["sample_id"].strip()
            if not identifier or identifier in ids:
                raise ValueError(f"Invalid or duplicate sample ID: {identifier!r}")
            ids.add(identifier)
            audio = resolve_path(row["audio_path"], manifest.parent)
            reference = row.get("reference_path")
            reference = resolve_path(reference, manifest.parent) if reference else None
            speakers = int(row["num_speakers"]) if row.get("num_speakers") else None
            if speakers is not None and speakers < 1:
                raise ValueError(f"Invalid speaker count: {identifier}")
            if not audio.is_file() or (reference and not reference.is_file()):
                raise ValueError(f"Missing audio or reference: {identifier}")
            samples.append(AudioSample(identifier, audio, row.get("language") or "ja",
                                       speakers, row.get("scenario", ""), reference))
    if not samples:
        raise ValueError("Dataset manifest is empty")
    return samples


def reference_segments(sample: AudioSample) -> list[dict] | None:
    if sample.reference_path is None:
        return None
    data = json.loads(sample.reference_path.read_text(encoding="utf-8"))
    if data.get("sample_id") != sample.sample_id:
        raise ValueError(f"Reference sample ID mismatch: {sample.sample_id}")
    segments = sorted(data["segments"], key=lambda row: row["start_s"])
    if any(not 0 <= row["start_s"] < row["end_s"] < float("inf") for row in segments):
        raise ValueError(f"Invalid reference interval: {sample.sample_id}")
    return segments
