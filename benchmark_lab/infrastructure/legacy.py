import csv
import shutil
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ..domain.models import RunState
from .result_repository import read_json, write_csv, write_json


def import_legacy(repository, source: Path) -> str:
    if not (source / "session_meta.json").is_file() or not (source / "realtime_summary.csv").is_file():
        raise ValueError("Expected a realtime benchmark result directory")
    run_id = f"legacy_{uuid4().hex}"
    directory = repository.directory(run_id)
    directory.mkdir(parents=True)
    repository.transition(run_id, RunState.PENDING)
    repository.transition(run_id, RunState.PREPARING)
    try:
        shutil.copytree(source, directory / "legacy")
        with (source / "realtime_summary.csv").open(encoding="utf-8-sig") as file:
            summary = list(csv.DictReader(file))
        write_csv(directory / "summary.csv", summary)
        write_json(directory / "summary.json", summary)
        write_json(directory / "run_meta.json", {
            "created_at": datetime.now(timezone.utc).isoformat(), "schema_version": 1,
            "legacy_source": str(source.resolve()), "legacy": read_json(source / "session_meta.json"),
        })
        repository.transition(run_id, RunState.RUNNING)
        repository.transition(run_id, RunState.COMPLETED)
    except Exception:
        repository.transition(run_id, RunState.FAILED)
        raise
    return run_id
