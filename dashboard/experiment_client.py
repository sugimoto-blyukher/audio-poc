import csv
import json
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from benchmark_lab.domain.models import RunState
from benchmark_lab.infrastructure.result_repository import atomic_file

PROJECT = Path(__file__).resolve().parents[1]


def _command(repository):
    return [sys.executable, "-m", "benchmark_lab", "--results", str(repository.root)]


def prepare(repository, content, audio=None):
    staging = repository.root / "_requests" / uuid4().hex
    staging.mkdir(parents=True)
    if audio:
        name = Path(audio.name).name
        path = staging / name
        path.write_bytes(audio.getvalue())
        manifest = staging / "dataset.csv"
        with atomic_file(manifest) as file:
            writer = csv.writer(file)
            writer.writerow(["sample_id", "audio_path"])
            writer.writerow(["uploaded_audio", path])
        content = content.replace("manifest = \"__UPLOAD__\"", f"manifest = {json.dumps(str(manifest))}")
    config = staging / "experiment.toml"
    config.write_text(content, encoding="utf-8")
    result = subprocess.run([*_command(repository), "plan", "--config", str(config)],
                            cwd=PROJECT, capture_output=True, text=True)
    if result.returncode:
        raise ValueError(result.stderr.strip())
    return config, content, json.loads(result.stdout)


def launch(repository, config=None, run_id=None):
    if any(run.state in {RunState.PENDING, RunState.PREPARING, RunState.RUNNING}
           for run in repository.runs()):
        raise ValueError("An experiment is already running")
    resume = run_id is not None
    run_id = run_id or uuid4().hex
    command = [*_command(repository), "run", "--run-id", run_id]
    if config:
        command.extend(("--config", str(config)))
    if resume:
        command.append("--resume")
    jobs = repository.root / "_jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    with (jobs / f"{run_id}.log").open("a", encoding="utf-8") as file:
        process = subprocess.Popen(command, cwd=PROJECT, stdin=subprocess.DEVNULL,
                                   stdout=file, stderr=subprocess.STDOUT, start_new_session=True)
    return run_id, process
