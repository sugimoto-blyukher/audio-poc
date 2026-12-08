import csv
import json
import os
import tempfile
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from ..domain.models import ExperimentRun, RunState

DEFAULT_ROOT = Path("results/benchmark_lab")
TRANSITIONS = {
    RunState.PENDING: {RunState.PREPARING, RunState.CANCELLED},
    RunState.PREPARING: {RunState.RUNNING, RunState.FAILED, RunState.CANCELLED},
    RunState.RUNNING: {RunState.COMPLETED, RunState.FAILED, RunState.CANCELLED},
    RunState.FAILED: {RunState.PREPARING},
    RunState.CANCELLED: {RunState.PREPARING},
}


@contextmanager
def atomic_file(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                    dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            yield file
            file.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, value: object) -> None:
    with atomic_file(path) as file:
        json.dump(value, file, ensure_ascii=False, allow_nan=False, default=str, indent=2)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict], columns=()) -> None:
    names = list(dict.fromkeys([*columns, *(key for row in rows for key in row)]))
    with atomic_file(path) as file:
        if names:
            writer = csv.DictWriter(file, fieldnames=names)
            writer.writeheader()
            writer.writerows(rows)


class ResultRepository:
    def __init__(self, root: Path = DEFAULT_ROOT) -> None:
        self.root = root.resolve()

    def directory(self, run_id: str) -> Path:
        if not run_id or any(char not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for char in run_id):
            raise ValueError(f"Invalid run ID: {run_id}")
        return self.root / run_id

    def status(self, run_id: str) -> ExperimentRun:
        data = read_json(self.directory(run_id) / "status.json")
        return ExperimentRun(run_id, RunState(data["state"]), data.get("message", ""))

    def transition(self, run_id: str, state: RunState, message: str = "") -> None:
        path = self.directory(run_id) / "status.json"
        if path.exists():
            previous = self.status(run_id).state
            if state not in TRANSITIONS.get(previous, set()):
                raise ValueError(f"Invalid run transition: {previous} -> {state}")
        elif state != RunState.PENDING:
            raise ValueError("New runs must start at PENDING")
        write_json(path, asdict(ExperimentRun(run_id, state, message)))

    def runs(self) -> list[ExperimentRun]:
        return [self.status(path.parent.name) for path in sorted(
            self.root.glob("*/status.json"), reverse=True
        )]
