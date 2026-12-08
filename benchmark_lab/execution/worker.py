from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from ..adapters.analysis import TurnTakingAdapter, WeSpeakerAdapter
from ..adapters.asr import RunnerAdapter
from ..adapters.segmentation import segment_audio
from ..application.experiment_matrix import condition_key
from ..domain.models import AudioSegment, BenchmarkType, MetricResult, SpeakerAssignment
from ..evaluation import accuracy, performance
from ..infrastructure.config_loader import MODEL_CONFIGS
from ..infrastructure.dataset_repository import file_hash, reference_segments
from ..infrastructure.result_repository import atomic_file, read_json, write_csv, write_json
from .profiler import Profiler


def now_ms(start):
    return (perf_counter() - start) * 1000


def normalize(path, destination):
    from asr_core import load_audio_16k_mono
    import soundfile as sf

    audio = load_audio_16k_mono(str(path))
    if not len(audio):
        raise ValueError(f"No decodable audio: {path}")
    sf.write(destination, audio, 16000, subtype="FLOAT")
    return audio


def speaker_adapter(config, spec):
    if config.diarization["enabled"]:
        return WeSpeakerAdapter(config.diarization["num_speakers"] or spec.sample.num_speakers,
                                config.diarization)
    return None


def split(config, spec, directory, normalized, cached=False, on_segment=None, clock=None):
    import soundfile as sf

    audio, _ = sf.read(normalized, dtype="float32")
    recording_path = spec.sample.audio_path.with_suffix(spec.sample.audio_path.suffix + ".session.json")
    recording = read_json(recording_path) if recording_path.exists() else {}
    segments, frames, discarded = segment_audio(
        audio, spec.segmentation, directory, on_segment, clock,
        recording.get("end_reason", "end_of_file") if clock is not None else "end_of_file",
    )
    speakers = {}
    revision = None
    if cached:
        diarizer = speaker_adapter(config, spec)
        if diarizer:
            revision = file_hash(Path(diarizer.embedder.model_path))
            speakers = {segment.segment_id: asdict(diarizer.assign(segment)) for segment in segments}
    payload = dict(segments=[asdict(row) for row in segments], frames=frames, discarded=discarded,
                   duration=len(audio) / 16000, speakers=speakers, speaker_revision=revision,
                   input_overflows=recording.get("input_overflows"))
    write_csv(directory / "manifest.csv", payload["segments"])
    write_json(directory / "segmentation.json", payload)
    return payload


def execute_case(config, spec, case_dir, normalized, shared=None, runner_factory=RunnerAdapter):
    case_dir.mkdir(parents=True, exist_ok=True)
    realtime = config.kind == BenchmarkType.REALTIME
    segmentation = read_json(shared / "segmentation.json") if shared else None
    timings = {}
    rows, speaker_rows, transcriptions, linguistic_rows, events = [], [], [], [], []
    runner = analyzer = diarizer = None
    revision = None
    inference_cache = case_dir.parent.parent / "inference_cache"
    use_cache = not realtime and not config.evaluation["performance"]

    versions = {}
    environment = case_dir.parent.parent / "environment.json"
    if use_cache and environment.exists():
        versions = read_json(environment)["packages"]
    with Profiler(config.resource_interval_s) as profiler:
        try:
            if spec.model:
                runner = runner_factory(spec.model, config.asr)
                profiler.stage = "model_prepare"
                prepare_ms, download_ms, revision = runner.prepare()
                timings.update(model_artifact_prepare_ms=prepare_ms, download_ms=download_ms)
                profiler.stage = "model_load"
                started = perf_counter()
                runner.load()
                timings["model_load_ms"] = now_ms(started)
                profiler.stage = "warmup"
                started = perf_counter()
                for _ in range(config.warmup_runs):
                    runner.warmup()
                timings["warmup_ms"] = now_ms(started) if config.warmup_runs else None
                if config.evaluation["linguistics"] or config.evaluation["turn_taking"]:
                    analyzer = TurnTakingAdapter(spec.model)
            if not shared:
                diarizer = speaker_adapter(config, spec)
            clock = None

            def analyze_segment(segment, queued_at=None, depth=None):
                started = perf_counter()
                row = dict(segment_id=segment.segment_id, audio_duration_s=
                           segment.audio_end_s - segment.audio_start_s)
                speaker = None
                if shared:
                    speaker = segmentation["speakers"].get(segment.segment_id)
                elif diarizer:
                    speaker = asdict(diarizer.assign(segment))
                    row["embed_ms"] = speaker["embed_ms"]
                if speaker is not None:
                    speaker_rows.append(asdict(segment) | speaker)
                if runner:
                    if use_cache:
                        cache_key = condition_key([1, file_hash(Path(segment.audio_path)),
                                                   spec.model, revision, config.asr, versions])
                        cache_path = inference_cache / (cache_key + ".json")
                    if use_cache and cache_path.exists():
                        transcript = TranscriptionResult(segment.segment_id,
                                                         read_json(cache_path)["text"], None)
                    else:
                        transcript = runner.transcribe(segment)
                        if use_cache:
                            write_json(cache_path, {"text": transcript.text})
                    row["inference_ms"] = transcript.inference_ms
                    transcriptions.append(asdict(segment) | asdict(transcript) |
                                          {"speaker_id": speaker["speaker_id"] if speaker else None})
                    if analyzer:
                        cached = None
                        if use_cache:
                            feature_key = condition_key([
                                1, transcript.text, analyzer.detector.config.linguistics.split_mode,
                                versions,
                            ])
                            feature_path = inference_cache / f"linguistic_{feature_key}.json"
                            if feature_path.exists():
                                cached = read_json(feature_path)
                        feature, event = analyzer.analyze(
                            transcript, segment, speaker["speaker_id"] if speaker else None, cached
                        )
                        if use_cache and cached is None:
                            write_json(feature_path, {
                                "analysis": asdict(event.analysis),
                                "classification": asdict(event.classification),
                            })
                        events.append(event)
                        row["analysis_ms"] = event.analysis.analysis_ms if cached is None else None
                        linguistic_rows.append(asdict(segment) | asdict(feature))
                if queued_at is not None:
                    row.update(commit_wait_ms=(queued_at - clock - segment.end_s) * 1000,
                               queue_wait_ms=(started - queued_at) * 1000,
                               end_to_end_ms=(perf_counter() - clock - segment.end_s) * 1000,
                               queue_depth=depth)
                row["ready_elapsed_s"] = perf_counter() - profiler.started
                rows.append(row)

            profiler.stage = "realtime" if realtime else "segmentation"
            if realtime:
                tasks = []
                with ThreadPoolExecutor(max_workers=1) as executor:
                    def enqueue(segment):
                        depth = sum(not future.done() for future in tasks)
                        tasks.append(executor.submit(analyze_segment, segment, perf_counter(), depth))

                    clock = perf_counter()
                    segmentation = split(config, spec, case_dir, normalized,
                                         on_segment=enqueue, clock=clock)
                    for future in tasks:
                        future.result()
            else:
                if segmentation is None:
                    segmentation = split(config, spec, case_dir, normalized)
                profiler.stage = "inference"
                for row in segmentation["segments"]:
                    analyze_segment(AudioSegment(**row))
        finally:
            if runner:
                runner.close()

    if analyzer:
        from turn_taking.metrics import annotate_transitions

        annotate_transitions(events, analyzer.detector.config.detector.transition_window_ms)
    segments = segmentation["segments"]
    reasons = {row["segment_id"]: row["reason"] for row in segments}
    turn_rows = [event.to_jsonl_dict() | {"reason": reasons[event.utterance.utterance_id]}
                 for event in events]
    refs = reference_segments(spec.sample)
    resources = [asdict(row) for row in profiler.samples]
    condition = condition_key([spec.model, spec.segmentation, config.asr, config.kind,
                               spec.sample.num_speakers, config.diarization])
    metrics = []

    def emit(name, value, unit, count):
        metric = MetricResult(name, None if value is None else float(value), unit, count,
                              spec.sample.sample_id, condition)
        metrics.append(asdict(metric) | {"valid": metric.valid, "case_id": spec.case_id,
                                        "model": spec.model})

    flags = config.evaluation
    if flags["performance"]:
        performance.performance(emit, rows, resources, timings, realtime)
        if realtime:
            overflows = segmentation.get("input_overflows")
            emit("audio_input_overflows", overflows, "count", int(overflows is not None))
    if flags["vad"]:
        if not shared:
            performance.vad(emit, segments, segmentation["frames"], segmentation["duration"],
                            segmentation["discarded"])
        accuracy.vad_accuracy(emit, segments, refs, segmentation["duration"])
    if flags["transcription"] and runner:
        pairs = accuracy.align(transcriptions, refs or [])
        accuracy.transcription(emit, transcriptions, pairs)
        emit("transcription_alignment_excluded", len(transcriptions) - len(pairs)
             if refs is not None else None, "count", len(transcriptions))
    if flags["diarization"] and config.diarization["enabled"]:
        accuracy.diarization(emit, speaker_rows, refs)
    if analyzer:
        accuracy.linguistics(emit, turn_rows, refs, features=flags["linguistics"],
                             turns=flags["turn_taking"], detector=analyzer.detector.config.detector)
    for filename, data, columns in (
        ("vad_frames.csv", segmentation["frames"], ("start_s", "end_s")),
        ("segments.csv", segments, ("segment_id", "start_s", "end_s")),
        ("diarization.csv", speaker_rows, ("segment_id", "speaker_id")),
        ("transcriptions.csv", transcriptions, ("segment_id", "text")),
        ("linguistic_features.csv", linguistic_rows, ("segment_id", "features")),
        ("turn_events.csv", turn_rows, ("utterance_id", "score")),
        ("performance.csv", rows, ("segment_id",)),
        ("resources.csv", resources, ("elapsed_s", "rss_mib", "cpu_percent", "stage")),
    ):
        write_csv(case_dir / filename, data, columns)
    if analyzer:
        with atomic_file(case_dir / "turn_config.toml") as file:
            file.write(analyzer.detector.config.to_toml())
        write_json(case_dir / "linguistic_features.json", linguistic_rows)
        write_json(case_dir / "turn_events.json", turn_rows)
    if refs is not None:
        write_json(case_dir / "reference.json", refs)
    write_json(case_dir / "case_meta.json", {
        "case": asdict(spec), "condition": condition, "model_revision": revision,
        "model_config": MODEL_CONFIGS[spec.model] | config.asr if spec.model else None,
        "speaker_revision": file_hash(Path(diarizer.embedder.model_path)) if diarizer
        else segmentation["speaker_revision"],
        "normalization": "asr_core.normalize_ja (NFKC, lowercase, remove punctuation and spaces)",
        "tail_characters": [5, 10], "diarization_overlap": "excluded",
        "segmentation_reused": shared is not None, "timing_mode": "realtime" if realtime else "offline",
    })
    write_json(case_dir / "metrics.json", metrics)
