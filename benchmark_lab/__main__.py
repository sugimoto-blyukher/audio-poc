import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .application.orchestrator import plan, run
from .domain.models import RunState
from .infrastructure.legacy import import_legacy
from .infrastructure.result_repository import DEFAULT_ROOT, ResultRepository, read_json


def parser():
    root = argparse.ArgumentParser(prog="benchmark_lab")
    root.add_argument("--results", type=Path, default=DEFAULT_ROOT)
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("plan").add_argument("--config", type=Path, required=True)
    execute = commands.add_parser("run")
    execute.add_argument("--config", type=Path)
    execute.add_argument("--run-id")
    execute.add_argument("--resume", action="store_true")
    commands.add_parser("list")
    for key in ("show", "cancel"):
        commands.add_parser(key).add_argument("--run-id", required=True)
    commands.add_parser("import-legacy").add_argument("--path", type=Path, required=True)
    record = commands.add_parser("record")
    record.add_argument("--output", type=Path, required=True)
    record.add_argument("--seconds", type=float, required=True)
    return root


def output(payload):
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str), flush=True)


def main():
    args = parser().parse_args()
    repository = ResultRepository(args.results)
    try:
        match args.command:
            case "plan":
                output(plan(args.config)[-1])
            case "run":
                if args.resume and not args.run_id:
                    raise ValueError("--resume requires --run-id")
                config = args.config
                if config is None and args.resume:
                    config = Path(read_json(repository.directory(args.run_id) /
                                            "run_meta.json")["config_source"])
                if config is None:
                    raise ValueError("--config is required")
                if not args.resume:
                    output(plan(config)[-1])
                status = run(repository, config, args.run_id, args.resume)
                output(asdict(status))
                return 0 if status.state == RunState.COMPLETED else 1
            case "list":
                output([asdict(status) for status in repository.runs()])
            case "show":
                directory = repository.directory(args.run_id)
                summary = directory / "summary.json"
                output({"status": asdict(repository.status(args.run_id)),
                        "metadata": read_json(directory / "run_meta.json"),
                        "summary": read_json(summary) if summary.exists() else []})
            case "cancel":
                if repository.status(args.run_id).state not in {
                    RunState.PENDING, RunState.PREPARING, RunState.RUNNING
                }:
                    raise ValueError("Run is not active")
                (repository.directory(args.run_id) / "cancel.request").touch()
            case "import-legacy":
                output({"run_id": import_legacy(repository, args.path)})
            case "record":
                from .adapters.microphone import record

                output(record(args.output, args.seconds))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
