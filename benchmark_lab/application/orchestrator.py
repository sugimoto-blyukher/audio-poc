import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ..domain.models import BenchmarkType, RunState
from ..evaluation.aggregation import overall_rtf, summarize
from ..evaluation.comparison import feature_agreement
from ..execution.process_manager import Cancelled, exclusive_job, run_isolated
from ..execution.worker import execute_case, normalize, split
from ..infrastructure.config_loader import load_config
from ..infrastructure.dataset_repository import file_hash, load_samples, reference_segments
from ..infrastructure.environment import environment
from ..infrastructure.result_repository import atomic_file, read_json, write_csv, write_json
from .experiment_matrix import build_matrix, condition_key, describe
from .query_service import rows as csv_rows


def plan(config_path):
    config = load_config(config_path)
    samples = load_samples(config.manifest)
    for sample in samples:
        reference_segments(sample)
    cases = build_matrix(config, samples)
    report = describe(config, cases)
    backends = sorted({case.segmentation["vad"] for case in cases})
    report["required_models"] = [*config.models, *("silero-vad" for vad in backends if vad == "silero")]
    if config.diarization["enabled"]:
        report["required_models"].append(config.diarization["model_path"] or "WeSpeaker ONNX")
    return config, samples, cases, report


def _log(directory, message):
    timestamp = datetime.now(timezone.utc).isoformat()
    with (directory / "execution.log").open("a", encoding="utf-8") as file:
        file.write(f"{timestamp} {message}\n")


def _aggregate(directory, cases):
    metrics = []
    feature_rows = []
    performance_rows = []
    for spec in cases:
        path = directory / "cases" / spec.case_id / "metrics.json"
        if path.exists():
            case_metrics = read_json(path)
            metrics.extend(case_metrics)
            if any(row["name"] == "rtf" and row["valid"] for row in case_metrics):
                performance_rows.append((read_json(path.parent / "case_meta.json"),
                                         csv_rows(path.parent / "performance.csv")))
            features = path.parent / "linguistic_features.json"
            if features.exists():
                feature_rows.append((spec, read_json(features)))
    rows = summarize(metrics)
    if feature_rows:
        write_csv(directory / "feature_agreement.csv", feature_agreement(feature_rows))
    if performance_rows:
        write_csv(directory / "overall_rtf.csv", overall_rtf(performance_rows))
    write_csv(directory / "metrics.csv", metrics)
    write_csv(directory / "summary.csv", rows)
    write_json(directory / "summary.json", rows)


def run(repository, config_path, run_id=None, resume=False):
    run_id = run_id or uuid4().hex
    directory = repository.directory(run_id)
    with exclusive_job(repository.root):
        config, samples, cases, report = plan(config_path)
        env = environment()
        inputs = {sample.sample_id: {
            "audio_sha256": file_hash(sample.audio_path),
            "reference_sha256": file_hash(sample.reference_path) if sample.reference_path else None,
        } for sample in samples}
        for sample in samples:
            session = sample.audio_path.with_suffix(sample.audio_path.suffix + ".session.json")
            if session.is_file():
                inputs[sample.sample_id]["recording_sha256"] = file_hash(session)
        config_hash = file_hash(config_path)
        manifest_hash = file_hash(config.manifest)
        turn_config = Path("turn_config.toml")
        if turn_config.exists() and (config.evaluation["turn_taking"] or config.evaluation["linguistics"]):
            inputs["_turn_config_sha256"] = file_hash(turn_config)
        if config.diarization["model_path"]:
            inputs["speaker_model_sha256"] = file_hash(Path(config.diarization["model_path"]))
        if resume:
            meta = read_json(directory / "run_meta.json")
            if (meta["config_sha256"], meta["manifest_sha256"], meta["inputs"]) != (
                config_hash, manifest_hash, inputs
            ):
                raise ValueError("Cannot resume: config, manifest, or input hash changed")
        else:
            directory.mkdir(parents=True, exist_ok=False)
            repository.transition(run_id, RunState.PENDING)
            with atomic_file(directory / "config.toml") as file:
                file.write(config_path.read_text(encoding="utf-8"))
            write_json(directory / "run_meta.json", {
                "created_at": datetime.now(timezone.utc).isoformat(), "schema_version": 1,
                "config": asdict(config), "config_source": str(config_path.resolve()),
                "config_sha256": config_hash, "manifest_sha256": manifest_hash,
                "inputs": inputs, "case_count": len(cases),
            })
            write_json(directory / "environment.json", env)
            write_csv(directory / "experiment_matrix.csv", report["order"])
        cancel_file = directory / "cancel.request"
        if resume:
            cancel_file.unlink(missing_ok=True)
        if resume and repository.status(run_id).state in {RunState.PREPARING, RunState.RUNNING}:
            repository.transition(run_id, RunState.FAILED, "Previous process exited before completion")
        repository.transition(run_id, RunState.PREPARING)
        _log(directory, f"Preparing {len(cases)} cases")
        try:
            normalized = {}
            for sample in samples:
                cache_key = condition_key([1, inputs[sample.sample_id]["audio_sha256"],
                                           env["packages"]["av"]])
                path = directory / "normalized" / f"{cache_key}.wav"
                path.parent.mkdir(exist_ok=True)
                if not path.exists():
                    temporary = path.with_suffix(".pending.wav")
                    run_isolated(normalize, (sample.audio_path, temporary), cancel_file)
                    temporary.replace(path)
                normalized[sample.sample_id] = path
            repository.transition(run_id, RunState.RUNNING)
            failures = 0
            for spec in cases:
                case_dir = directory / "cases" / spec.case_id
                if cancel_file.exists():
                    raise Cancelled("Cancellation requested")
                if (case_dir / "metrics.json").exists():
                    continue
                _log(directory, f"Case {spec.case_id}: {spec.sample.sample_id}, {spec.model}, repeat {spec.repetition}")
                audio = normalized[spec.sample.sample_id]
                shared = None
                try:
                    if config.kind == BenchmarkType.ASR:
                        key = condition_key([1, audio.name, spec.segmentation, config.diarization,
                                             spec.sample.num_speakers, env["packages"]])
                        shared = directory / "segments" / key
                        if not (shared / "segmentation.json").exists():
                            run_isolated(split, (config, spec, shared, audio, True), cancel_file)
                    run_isolated(execute_case, (config, spec, case_dir, audio, shared), cancel_file)
                except RuntimeError as error:
                    failures += 1
                    _log(directory, f"Case failed: {spec.case_id}")
                    errors = directory / "errors.jsonl"
                    previous = errors.read_text(encoding="utf-8") if errors.exists() else ""
                    with atomic_file(errors) as file:
                        file.write(previous)
                        file.write(json.dumps({"case_id": spec.case_id, "error": str(error)},
                                              ensure_ascii=False) + "\n")
                _aggregate(directory, cases)
            if cancel_file.exists():
                raise Cancelled("Cancellation requested")
            repository.transition(run_id, RunState.FAILED if failures else RunState.COMPLETED,
                                  f"{failures} failed cases" if failures else "")
        except (Cancelled, KeyboardInterrupt) as error:
            _aggregate(directory, cases)
            repository.transition(run_id, RunState.CANCELLED, str(error))
        except Exception as error:
            _aggregate(directory, cases)
            repository.transition(run_id, RunState.FAILED, str(error))
            raise
        finally:
            _log(directory, repository.status(run_id).state)
    return repository.status(run_id)
