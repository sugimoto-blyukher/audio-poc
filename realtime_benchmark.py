import argparse
import csv
import datetime as dt
import json
import multiprocessing as mp
import os
import platform
import queue
import select
import sys
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
import soundfile as sf

from asr_core import (
    MODELS,
    PeakMemoryMonitor,
    build_runner,
    get_model_config,
    load_audio_16k_mono,
    normalize_ja,
    safe_cer,
    sync_cuda_if_needed,
    warmup_runner,
    write_csv,
)
from diarizer import (
    AcousticSignature,
    OnlineSpeakerTracker,
    SpeakerEmbedder,
    SpeakerProfile,
    cluster_speakers_offline,
    format_timestamp,
    load_speaker_profiles,
    save_speaker_profiles,
)
from turn_taking import (
    TurnConfig,
    TurnEventStreamWriter,
    TurnMetricsTracker,
    TurnTakingDetector,
    Utterance,
    format_live_turn_output,
    load_turn_config,
    print_turn_summary,
    write_turn_outputs,
)

SAMPLE_RATE = 16000
SAMPLE_WIDTH = 2  # int16 = 2 bytes


# ==========================================
# VAD バックエンド & 発話区間検出 (Segmenter)
# ==========================================
class VadBackend:
    frame_samples: int
    name: str

    def process(self, pcm_bytes: bytes) -> tuple[bool, float, float]:
        """1フレームのint16 PCMを受け取り (is_speech, prob, infer_ms) を返す"""
        raise NotImplementedError

    def reset(self) -> None:
        pass


class SileroVadBackend(VadBackend):
    name = "silero"
    frame_samples = 512  # 32ms @ 16kHz

    def __init__(self, threshold: float = 0.5) -> None:
        import torch
        from silero_vad import load_silero_vad

        torch.set_num_threads(1)
        self._torch = torch
        self.threshold = threshold
        self.model = load_silero_vad(onnx=True)

    def process(self, pcm_bytes: bytes) -> tuple[bool, float, float]:
        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        tensor = self._torch.from_numpy(audio)
        t0 = time.perf_counter_ns()
        prob = float(self.model(tensor, SAMPLE_RATE).item())
        infer_ms = (time.perf_counter_ns() - t0) / 1e6
        return prob >= self.threshold, prob, infer_ms

    def reset(self) -> None:
        if hasattr(self.model, "reset_states"):
            self.model.reset_states()


class WebRtcVadBackend(VadBackend):
    name = "webrtc"
    frame_samples = 160  # 10ms @ 16kHz

    def __init__(self, aggressiveness: int = 2) -> None:
        import webrtcvad

        self.vad = webrtcvad.Vad(aggressiveness)

    def process(self, pcm_bytes: bytes) -> tuple[bool, float, float]:
        t0 = time.perf_counter_ns()
        is_speech = bool(self.vad.is_speech(pcm_bytes, SAMPLE_RATE))
        infer_ms = (time.perf_counter_ns() - t0) / 1e6
        return is_speech, (1.0 if is_speech else 0.0), infer_ms


def build_vad_backend(name: str, threshold: float, webrtc_mode: int) -> VadBackend:
    if name == "silero":
        return SileroVadBackend(threshold=threshold)
    if name == "webrtc":
        return WebRtcVadBackend(aggressiveness=webrtc_mode)
    raise ValueError(f"Unknown VAD backend: {name}")


@dataclass
class VadConfig:
    backend: str = "silero"
    threshold: float = 0.5
    webrtc_mode: int = 2
    pre_roll_ms: int = 300
    min_speech_ms: int = 150
    hangover_ms: int = 600
    min_utterance_ms: int = 400
    max_utterance_s: float = 30.0
    tail_keep_ms: int = 150
    strict_segmentation: bool = False


@dataclass
class VadFrameStatus:
    state: str
    is_speech: bool
    probability: float
    level: float
    infer_ms: float


@dataclass
class SpeechSegment:
    audio: np.ndarray  # float32 16kHz mono
    speech_start_t: float
    speech_end_t: float
    commit_t: float
    overflow_count: int
    vad_inference_ms_mean: float
    vad_frames: int
    start_offset_s: float = 0.0
    end_offset_s: float = 0.0
    end_reason: str = "silence"


class VadSegmenter:
    """フレーム単位のVAD結果から発話区間を切り出すステートマシン"""

    def __init__(self, backend: VadBackend, cfg: VadConfig) -> None:
        self.backend = backend
        self.cfg = cfg
        self.frame_samples = backend.frame_samples
        self.frame_ms = (self.frame_samples / SAMPLE_RATE) * 1000.0
        self.frame_s = self.frame_samples / SAMPLE_RATE

        pre_roll_frames = max(1, int(round(cfg.pre_roll_ms / self.frame_ms)))
        self._min_speech_frames = max(1, int(round(cfg.min_speech_ms / self.frame_ms)))
        self._hangover_frames = max(1, int(round(cfg.hangover_ms / self.frame_ms)))
        self._min_utterance_frames = max(
            1, int(round(cfg.min_utterance_ms / self.frame_ms))
        )
        self._max_utterance_frames = max(
            1, int(round((cfg.max_utterance_s * 1000.0) / self.frame_ms))
        )
        self._tail_keep_frames = max(0, int(round(cfg.tail_keep_ms / self.frame_ms)))

        self._pre_roll: deque[bytes] = deque(maxlen=pre_roll_frames)
        self.state = "IDLE"
        self._total_frames_fed: int = 0
        self._candidate_frames: list[bytes] = []
        self._candidate_start_t: float = 0.0
        self._candidate_start_frame: int = 0
        self._candidate_overflows: int = 0
        self._candidate_vad_ms: float = 0.0

        self._utterance_frames: list[bytes] = []
        self._utterance_start_frame: int = 0
        self._trailing_silence_frames: int = 0
        self._active_speech_frames: int = 0
        self._speech_start_t: float = 0.0
        self._last_speech_t: float = 0.0
        self._overflow_count: int = 0
        self._vad_ms_sum: float = 0.0
        self._vad_frames: int = 0

        self.discarded_short_count: int = 0

    def reset(self, reset_backend: bool = True, reset_clock: bool = False) -> None:
        self._pre_roll.clear()
        self.state = "IDLE"
        if reset_clock:
            self._total_frames_fed = 0
        self._candidate_frames.clear()
        self._candidate_overflows = 0
        self._candidate_vad_ms = 0.0
        self._utterance_frames.clear()
        self._trailing_silence_frames = 0
        self._active_speech_frames = 0
        self._speech_start_t = 0.0
        self._last_speech_t = 0.0
        self._overflow_count = 0
        self._vad_ms_sum = 0.0
        self._vad_frames = 0
        if reset_backend:
            self.backend.reset()

    def _compute_level(self, pcm_bytes: bytes) -> float:
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
        if samples.size == 0:
            return 0.0
        rms = float(np.sqrt(np.mean(samples * samples))) / 32768.0
        return min(1.0, rms * 8.0)

    def _commit(self, commit_t: float, reason: str = "silence") -> SpeechSegment | None:
        trim_count = max(0, self._trailing_silence_frames - self._tail_keep_frames)
        frames = (
            self._utterance_frames[:-trim_count]
            if trim_count > 0
            else list(self._utterance_frames)
        )
        active_frames = self._active_speech_frames
        speech_start_t = self._speech_start_t
        speech_end_t = self._last_speech_t
        overflow_count = self._overflow_count
        vad_mean = self._vad_ms_sum / self._vad_frames if self._vad_frames > 0 else 0.0
        vad_frames = self._vad_frames
        start_offset_s = self._utterance_start_frame * self.frame_s
        end_offset_s = start_offset_s + len(frames) * self.frame_s

        self.state = "IDLE"
        self._utterance_frames.clear()
        self._trailing_silence_frames = 0
        self._active_speech_frames = 0
        self._overflow_count = 0
        self._vad_ms_sum = 0.0
        self._vad_frames = 0

        if active_frames < self._min_utterance_frames or not frames:
            self.discarded_short_count += 1
            return None

        raw = b"".join(frames)
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return SpeechSegment(
            audio=audio,
            speech_start_t=speech_start_t,
            speech_end_t=speech_end_t,
            commit_t=commit_t,
            overflow_count=overflow_count,
            vad_inference_ms_mean=vad_mean,
            vad_frames=vad_frames,
            start_offset_s=start_offset_s,
            end_offset_s=end_offset_s,
            end_reason=reason,
        )

    def feed_frame(
        self, pcm_bytes: bytes, frame_end_t: float, overflow: bool = False
    ) -> tuple[VadFrameStatus, SpeechSegment | None]:
        frame_idx = self._total_frames_fed
        self._total_frames_fed += 1

        is_speech, prob, infer_ms = self.backend.process(pcm_bytes)
        level = self._compute_level(pcm_bytes)
        segment: SpeechSegment | None = None

        if self.state == "IDLE":
            if is_speech:
                if not self._candidate_frames:
                    self._candidate_start_t = frame_end_t - self.frame_s
                    self._candidate_start_frame = frame_idx
                self._candidate_frames.append(pcm_bytes)
                self._candidate_overflows += int(overflow)
                self._candidate_vad_ms += infer_ms

                if len(self._candidate_frames) >= self._min_speech_frames:
                    self.state = "SPEAKING"
                    pre_roll_len = len(self._pre_roll)
                    self._utterance_start_frame = max(
                        0, self._candidate_start_frame - pre_roll_len
                    )
                    self._utterance_frames = list(self._pre_roll) + self._candidate_frames
                    self._active_speech_frames = len(self._candidate_frames)
                    self._trailing_silence_frames = 0
                    self._speech_start_t = self._candidate_start_t
                    self._last_speech_t = frame_end_t
                    self._overflow_count = self._candidate_overflows
                    self._vad_ms_sum = self._candidate_vad_ms
                    self._vad_frames = len(self._candidate_frames)
                    self._candidate_frames.clear()
                    self._candidate_overflows = 0
                    self._candidate_vad_ms = 0.0
                    self._pre_roll.clear()
            else:
                if self._candidate_frames:
                    if self.cfg.strict_segmentation:
                        self.discarded_short_count += 1
                    for f in self._candidate_frames:
                        self._pre_roll.append(f)
                    self._candidate_frames.clear()
                    self._candidate_overflows = 0
                    self._candidate_vad_ms = 0.0
                self._pre_roll.append(pcm_bytes)

        elif self.state == "SPEAKING":
            self._utterance_frames.append(pcm_bytes)
            self._overflow_count += int(overflow)
            self._vad_ms_sum += infer_ms
            self._vad_frames += 1

            if is_speech:
                self._active_speech_frames += 1
                self._last_speech_t = frame_end_t
                self._trailing_silence_frames = 0
            else:
                self.state = "TRAILING_SILENCE"
                self._trailing_silence_frames = 1

            if len(self._utterance_frames) >= self._max_utterance_frames:
                segment = self._commit(frame_end_t, "max_duration")

        elif self.state == "TRAILING_SILENCE":
            self._utterance_frames.append(pcm_bytes)
            self._overflow_count += int(overflow)
            self._vad_ms_sum += infer_ms
            self._vad_frames += 1

            if is_speech:
                self.state = "SPEAKING"
                self._active_speech_frames += 1
                self._last_speech_t = frame_end_t
                self._trailing_silence_frames = 0
            else:
                self._trailing_silence_frames += 1
                if (
                    self._trailing_silence_frames >= self._hangover_frames
                    or len(self._utterance_frames) >= self._max_utterance_frames
                ):
                    reason = ("silence" if self._trailing_silence_frames >= self._hangover_frames
                              else "max_duration")
                    segment = self._commit(frame_end_t, reason)

        if self.cfg.strict_segmentation and segment is None:
            if self.state == "TRAILING_SILENCE" and self._trailing_silence_frames >= self._hangover_frames:
                segment = self._commit(frame_end_t, "silence")
            elif self.state != "IDLE" and len(self._utterance_frames) >= self._max_utterance_frames:
                segment = self._commit(frame_end_t, "max_duration")

        status = VadFrameStatus(
            state=self.state,
            is_speech=is_speech,
            probability=prob,
            level=level,
            infer_ms=infer_ms,
        )
        return status, segment

    def flush(self, now_t: float, reason: str = "end_of_file") -> SpeechSegment | None:
        if self.state in ("SPEAKING", "TRAILING_SILENCE"):
            return self._commit(now_t, reason)
        if self.cfg.strict_segmentation and self._candidate_frames:
            self.discarded_short_count += 1
            self._candidate_frames.clear()
        return None


# ==========================================
# 独立プロセス ASR ワーカー
# ==========================================
def _asr_worker_main(
    cfg: dict[str, Any], req_queue: Any, res_queue: Any
) -> None:
    model_name = cfg["name"]
    device = cfg.get("device", "cpu")
    try:
        t0 = time.perf_counter()
        with PeakMemoryMonitor() as load_mem:
            runner = build_runner(cfg)
        load_s = time.perf_counter() - t0
        model_peak_rss_mb = load_mem.peak_rss_mb

        with PeakMemoryMonitor() as warmup_mem:
            warmup_s = warmup_runner(runner, device)
        model_peak_rss_mb = max(model_peak_rss_mb, warmup_mem.peak_rss_mb)

        res_queue.put(
            {
                "type": "ready",
                "load_s": load_s,
                "warmup_s": warmup_s,
                "peak_rss_mb": model_peak_rss_mb,
            }
        )
    except Exception as exc:
        res_queue.put({"type": "error", "error": f"{type(exc).__name__}: {exc}"})
        return

    while True:
        task = req_queue.get()
        if task is None:
            break

        audio: np.ndarray = task["audio"]
        duration_s = float(len(audio) / SAMPLE_RATE)
        speech_end_t = float(task["speech_end_t"])
        commit_t = float(task["commit_t"])
        ref_raw = str(task.get("reference", ""))
        overflow_count = int(task.get("overflow_count", 0))
        vad_ms_mean = float(task.get("vad_inference_ms_mean", 0.0))
        speaker = str(task.get("speaker", ""))
        speaker_sim = task.get("speaker_sim", "")
        f0_hz = float(task.get("f0_hz", 0.0))
        centroid_hz = float(task.get("centroid_hz", 0.0))
        diarize_ms = float(task.get("diarize_ms", 0.0))
        start_s = float(task.get("start_s", 0.0))
        end_s = float(task.get("end_s", start_s + duration_s))

        sync_cuda_if_needed(device)
        infer_start_t = time.perf_counter()
        with PeakMemoryMonitor() as infer_mem:
            hyp_raw = runner.transcribe_array(audio)
            sync_cuda_if_needed(device)
        infer_end_t = time.perf_counter()

        endpoint_delay_s = max(0.0, commit_t - speech_end_t)
        queue_wait_s = max(0.0, infer_start_t - commit_t)
        infer_s = max(0.0, infer_end_t - infer_start_t)
        processing_latency_s = queue_wait_s + infer_s
        e2e_latency_s = endpoint_delay_s + processing_latency_s
        rtf = infer_s / duration_s if duration_s > 0 else 0.0

        ref_norm = normalize_ja(ref_raw)
        hyp_norm = normalize_ja(hyp_raw)
        cer_val: float | str = round(safe_cer(ref_norm, hyp_norm), 4) if ref_norm else ""

        model_peak_rss_mb = max(model_peak_rss_mb, infer_mem.peak_rss_mb)

        detail = {
            "model": model_name,
            "id": task["id"],
            "speaker": speaker,
            "speaker_sim": round(float(speaker_sim), 3) if speaker_sim != "" else "",
            "f0_hz": round(f0_hz, 1) if f0_hz > 0 else "",
            "centroid_hz": round(centroid_hz, 0) if centroid_hz > 0 else "",
            "diarize_ms": round(diarize_ms, 1),
            "start_s": round(start_s, 3),
            "end_s": round(end_s, 3),
            "duration_s": round(duration_s, 3),
            "endpoint_delay_s": round(endpoint_delay_s, 4),
            "queue_wait_s": round(queue_wait_s, 4),
            "inference_s": round(infer_s, 4),
            "processing_latency_s": round(processing_latency_s, 4),
            "e2e_latency_s": round(e2e_latency_s, 4),
            "rtf": round(rtf, 4),
            "cer": cer_val,
            "peak_rss_mb": round(infer_mem.peak_rss_mb, 1),
            "vad_inference_ms_mean": round(vad_ms_mean, 3),
            "overflow_count": overflow_count,
            "is_valid": overflow_count == 0,
            "reference_raw": ref_raw,
            "hypothesis_raw": hyp_raw,
            "reference_norm": ref_norm,
            "hypothesis_norm": hyp_norm,
        }
        res_queue.put({"type": "result", "seq": task["seq"], "detail": detail})

    res_queue.put({"type": "done", "peak_rss_mb": model_peak_rss_mb})


class AsrWorkerClient:
    """独立プロセスASRワーカーのライフサイクル管理"""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        ctx = mp.get_context("spawn")
        self._req_q = ctx.Queue()
        self._res_q = ctx.Queue()
        self._proc = ctx.Process(
            target=_asr_worker_main,
            args=(cfg, self._req_q, self._res_q),
            daemon=True,
        )
        self.load_s: float = 0.0
        self.warmup_s: float = 0.0
        self.peak_rss_mb: float = 0.0
        self._in_flight: int = 0
        self.max_queue_depth: int = 0
        self._closed: bool = False

    def start(self) -> None:
        print(f"[{self.cfg['name']}] モデルをロード・ウォームアップ中...")
        self._proc.start()
        msg = self._res_q.get()
        if msg["type"] == "error":
            self._proc.join(timeout=5)
            raise RuntimeError(f"ASR worker failed to start: {msg['error']}")
        self.load_s = float(msg["load_s"])
        self.warmup_s = float(msg["warmup_s"])
        self.peak_rss_mb = float(msg["peak_rss_mb"])
        print(
            f"[{self.cfg['name']}] 準備完了 "
            f"(Load={self.load_s:.2f}s, Warmup={self.warmup_s:.2f}s, RSS={self.peak_rss_mb:.0f}MB)"
        )

    @property
    def in_flight(self) -> int:
        return self._in_flight

    def submit(self, task: dict[str, Any]) -> None:
        self._in_flight += 1
        if self._in_flight > self.max_queue_depth:
            self.max_queue_depth = self._in_flight
        self._req_q.put(task)

    def poll_results(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        while True:
            try:
                msg = self._res_q.get_nowait()
            except queue.Empty:
                break
            if msg["type"] == "result":
                self._in_flight = max(0, self._in_flight - 1)
                self.peak_rss_mb = max(
                    self.peak_rss_mb, float(msg["detail"]["peak_rss_mb"])
                )
                results.append(msg)
        return results

    def drain_and_close(self) -> list[dict[str, Any]]:
        if self._closed:
            return []
        self._closed = True
        self._req_q.put(None)
        remaining: list[dict[str, Any]] = []
        while True:
            msg = self._res_q.get()
            if msg["type"] == "result":
                self._in_flight = max(0, self._in_flight - 1)
                self.peak_rss_mb = max(
                    self.peak_rss_mb, float(msg["detail"]["peak_rss_mb"])
                )
                remaining.append(msg)
            elif msg["type"] == "done":
                self.peak_rss_mb = max(self.peak_rss_mb, float(msg["peak_rss_mb"]))
                break
        self._proc.join(timeout=10)
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=5)
        self._req_q.close()
        self._res_q.close()
        self._req_q.join_thread()
        self._res_q.join_thread()
        return remaining


# ==========================================
# 集計 & 比較レポート生成ヘルパー
# ==========================================
def summarize_results(
    cfg: dict[str, Any],
    details: list[dict[str, Any]],
    mode: str,
    vad_backend: str,
    load_s: float,
    warmup_s: float,
    peak_rss_mb: float,
    max_queue_depth: int,
    discarded_short_chunks: int,
    total_overflows: int,
) -> dict[str, Any]:
    valid_refs = [d["reference_norm"] for d in details if d["reference_norm"]]
    valid_hyps = [d["hypothesis_norm"] for d in details if d["reference_norm"]]
    micro_cer: float | str = (
        round(float(jiwer.cer(valid_refs, valid_hyps)), 4) if valid_refs else ""
    )

    total_audio_s = sum(float(d["duration_s"]) for d in details)
    total_infer_s = sum(float(d["inference_s"]) for d in details)
    rtfs = [float(d["rtf"]) for d in details]
    e2es = [float(d["e2e_latency_s"]) for d in details]
    infers = [float(d["inference_s"]) for d in details]
    qwaits = [float(d["queue_wait_s"]) for d in details]
    valid_count = sum(1 for d in details if d["is_valid"])
    speakers = sorted({str(d["speaker"]) for d in details if d.get("speaker")})

    return {
        "model": cfg["name"],
        "backend": cfg["backend"],
        "device": cfg.get("device", "cpu"),
        "mode": mode,
        "vad_backend": vad_backend,
        "num_speakers": len(speakers),
        "num_utterances": len(details),
        "valid_utterances": valid_count,
        "discarded_short_chunks": discarded_short_chunks,
        "total_overflows": total_overflows,
        "max_queue_depth": max_queue_depth,
        "load_s": round(load_s, 3),
        "warmup_s": round(warmup_s, 3),
        "micro_cer": micro_cer,
        "total_rtf": round(total_infer_s / total_audio_s, 4)
        if total_audio_s > 0
        else 0.0,
        "median_rtf": round(float(np.median(rtfs)), 4) if rtfs else 0.0,
        "p95_rtf": round(float(np.percentile(rtfs, 95)), 4) if rtfs else 0.0,
        "median_e2e_latency_s": round(float(np.median(e2es)), 4) if e2es else 0.0,
        "p95_e2e_latency_s": round(float(np.percentile(e2es, 95)), 4) if e2es else 0.0,
        "median_inference_s": round(float(np.median(infers)), 4) if infers else 0.0,
        "p95_inference_s": round(float(np.percentile(infers, 95)), 4) if infers else 0.0,
        "median_queue_wait_s": round(float(np.median(qwaits)), 4) if qwaits else 0.0,
        "peak_rss_mb": round(peak_rss_mb, 1),
    }


def format_result_line(index: int, detail: dict[str, Any]) -> str:
    cer_str = f"CER={detail['cer']:.3f}" if detail["cer"] != "" else "CER=N/A"
    spk = detail.get("speaker", "")
    f0 = detail.get("f0_hz", "")
    if spk and f0 != "":
        spk_str = f" [{spk} / F0={float(f0):.0f}Hz]"
    elif spk:
        spk_str = f" [{spk}]"
    else:
        spk_str = ""
    ts_str = (
        f" [{format_timestamp(detail['start_s'])}-{format_timestamp(detail['end_s'])}]"
        if detail.get("end_s", 0.0) > 0
        else ""
    )
    warn = " [OVERFLOW]" if not detail["is_valid"] else ""
    lines = [
        f"#{index} {detail['id']}{ts_str}{spk_str} | Dur={detail['duration_s']:.2f}s | "
        f"E2E={detail['e2e_latency_s']:.2f}s "
        f"(VAD={detail['endpoint_delay_s']:.2f}s, Q={detail['queue_wait_s']:.2f}s, "
        f"Inf={detail['inference_s']:.2f}s) | "
        f"RTF={detail['rtf']:.3f} | {cer_str} | RSS={detail['peak_rss_mb']:.0f}MB{warn}"
    ]
    if detail["reference_raw"]:
        lines.append(f"   REF: {detail['reference_raw']}")
    lines.append(f"   HYP: {detail['hypothesis_raw']}")
    return "\n".join(lines)


def print_summary_table(summaries: list[dict[str, Any]]) -> None:
    print("\n=== ベンチマーク サマリー ===")
    for s in summaries:
        cer_str = f"{s['micro_cer']:.4f}" if s["micro_cer"] != "" else "   N/A"
        spk_str = f"spk={s['num_speakers']}" if s["num_speakers"] > 0 else "spk=-"
        print(
            f"{s['model']:28} | {spk_str:5} | n={s['num_utterances']:2} | CER={cer_str} | "
            f"E2E med={s['median_e2e_latency_s']:.2f}s (p95={s['p95_e2e_latency_s']:.2f}s) | "
            f"RTF={s['total_rtf']:.3f} (p95={s['p95_rtf']:.3f}) | "
            f"MaxQ={s['max_queue_depth']} | PeakRSS={s['peak_rss_mb']:.1f}MB"
        )


def write_transcript_files(out_dir: Path, all_details: list[dict[str, Any]]) -> list[Path]:
    """モデルごとの話者ラベル・タイムスタンプ付きテキストファイルを出力"""
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in all_details:
        by_model[str(d["model"])].append(d)

    written: list[Path] = []
    for model_name, rows in by_model.items():
        safe_name = model_name.replace("/", "_")
        path = out_dir / f"transcript_{safe_name}.txt"
        lines: list[str] = []
        for r in rows:
            ts = f"[{format_timestamp(r['start_s'])} - {format_timestamp(r['end_s'])}]"
            spk = r.get("speaker") or "person"
            lines.append(f"{ts} {spk}: {r['hypothesis_raw']}")
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written.append(path)
    return written


class ConversationLogger:
    """判別した話者ラベル付きで会話文字起こしをリアルタイムにファイルへ記録・同期する"""

    def __init__(
        self,
        out_dir: Path,
        mirror_txt_path: Path | None = None,
    ) -> None:
        self.out_dir = out_dir
        self.txt_path = out_dir / "conversation.txt"
        self.jsonl_path = out_dir / "conversation.jsonl"
        self.csv_path = out_dir / "conversation.csv"
        self.mirror_txt_path = mirror_txt_path
        self._records: dict[int, dict[str, Any]] = {}
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.mirror_txt_path is not None:
            self.mirror_txt_path.parent.mkdir(parents=True, exist_ok=True)

    def _ordered_records(self) -> list[dict[str, Any]]:
        return [self._records[k] for k in sorted(self._records.keys())]

    def _format_txt_line(self, rec: dict[str, Any]) -> str:
        ts = f"{format_timestamp(rec['start_s'])} - {format_timestamp(rec['end_s'])}"
        wall = rec.get("wall_time", "")
        time_prefix = f"[{wall} | {ts}]" if wall else f"[{ts}]"
        spk = rec.get("speaker") or "person"
        f0 = rec.get("f0_hz", "")
        spk_part = f"{spk} (F0={float(f0):.0f}Hz)" if f0 != "" else spk
        return f"{time_prefix} {spk_part}: {rec['text']}"

    def flush(self) -> None:
        rows = self._ordered_records()
        txt_content = "\n".join(self._format_txt_line(r) for r in rows)
        if txt_content:
            txt_content += "\n"
        self.txt_path.write_text(txt_content, encoding="utf-8")
        if self.mirror_txt_path is not None:
            self.mirror_txt_path.write_text(txt_content, encoding="utf-8")

        jsonl_content = "".join(
            json.dumps(r, ensure_ascii=False) + "\n" for r in rows
        )
        self.jsonl_path.write_text(jsonl_content, encoding="utf-8")

        if rows:
            write_csv(self.csv_path, rows)
        else:
            self.csv_path.write_text("", encoding="utf-8-sig")

    def record(
        self,
        seq: int,
        detail: dict[str, Any],
        audio_rel_path: str = "",
        wall_time: str | None = None,
    ) -> None:
        self._records[seq] = {
            "wall_time": wall_time if wall_time is not None else dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "id": detail["id"],
            "start_s": detail["start_s"],
            "end_s": detail["end_s"],
            "duration_s": detail["duration_s"],
            "speaker": detail.get("speaker", ""),
            "f0_hz": detail.get("f0_hz", ""),
            "centroid_hz": detail.get("centroid_hz", ""),
            "text": detail["hypothesis_raw"],
            "model": detail["model"],
            "e2e_latency_s": detail["e2e_latency_s"],
            "rtf": detail["rtf"],
            "audio_path": audio_rel_path,
        }
        self.flush()

    def remove(self, seq: int) -> None:
        if seq in self._records:
            del self._records[seq]
            self.flush()

    def apply_label_map(
        self, seq_to_cluster: dict[int, str], label_map: dict[str, str]
    ) -> None:
        changed = False
        for seq, rec in self._records.items():
            ckey = seq_to_cluster.get(seq)
            if ckey and ckey in label_map:
                new_label = label_map[ckey]
                if rec["speaker"] != new_label:
                    rec["speaker"] = new_label
                    changed = True
        if changed:
            self.flush()


def write_comparison_reports(
    out_dir: Path,
    all_details: list[dict[str, Any]],
    all_summaries: list[dict[str, Any]],
    print_to_console: bool = True,
) -> tuple[Path, Path]:
    """話者別・モデル別の横並び比較CSVおよびMarkdownレポートを出力"""
    model_order: list[str] = []
    for s in all_summaries:
        if s["model"] not in model_order:
            model_order.append(s["model"])

    utt_order: list[str] = []
    by_utt: dict[str, dict[str, dict[str, Any]]] = {}
    for d in all_details:
        uid = str(d["id"])
        if uid not in by_utt:
            utt_order.append(uid)
            by_utt[uid] = {}
        by_utt[uid][str(d["model"])] = d

    # 1. comparison.csv
    comp_rows: list[dict[str, Any]] = []
    for uid in utt_order:
        first = next(iter(by_utt[uid].values()))
        row: dict[str, Any] = {
            "id": uid,
            "start_s": first["start_s"],
            "end_s": first["end_s"],
            "duration_s": first["duration_s"],
            "speaker": first.get("speaker", ""),
            "f0_hz": first.get("f0_hz", ""),
            "centroid_hz": first.get("centroid_hz", ""),
            "reference": first.get("reference_raw", ""),
        }
        for m in model_order:
            dm = by_utt[uid].get(m)
            row[f"{m}__text"] = dm["hypothesis_raw"] if dm else ""
            row[f"{m}__rtf"] = dm["rtf"] if dm else ""
            row[f"{m}__e2e_s"] = dm["e2e_latency_s"] if dm else ""
            row[f"{m}__cer"] = dm["cer"] if dm else ""
        comp_rows.append(row)

    comp_csv_path = out_dir / "comparison.csv"
    write_csv(comp_csv_path, comp_rows)

    # 2. comparison.md
    md: list[str] = ["# 話者区別・ASRモデル比較レポート", ""]

    md.append("## モデル比較サマリー")
    md.append("")
    md.append(
        "| モデル | 話者数 | 発話数 | micro CER | E2E中央値 (p95) | Total RTF (p95) | MaxQ | Peak RSS |"
    )
    md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for s in all_summaries:
        cer_s = f"{s['micro_cer']:.4f}" if s["micro_cer"] != "" else "N/A"
        md.append(
            f"| `{s['model']}` | {s['num_speakers']} | {s['num_utterances']} | {cer_s} | "
            f"{s['median_e2e_latency_s']:.2f}s ({s['p95_e2e_latency_s']:.2f}s) | "
            f"{s['total_rtf']:.3f} ({s['p95_rtf']:.3f}) | "
            f"{s['max_queue_depth']} | {s['peak_rss_mb']:.1f} MB |"
        )
    md.append("")

    # 話者別統計（先頭モデル基準・基本周波数F0とスペクトル重心付き）
    if model_order:
        spk_counts: dict[str, int] = defaultdict(int)
        spk_dur: dict[str, float] = defaultdict(float)
        spk_f0s: dict[str, list[float]] = defaultdict(list)
        spk_centroids: dict[str, list[float]] = defaultdict(list)
        for uid in utt_order:
            first = next(iter(by_utt[uid].values()))
            spk = first.get("speaker") or "UNASSIGNED"
            spk_counts[spk] += 1
            spk_dur[spk] += float(first["duration_s"])
            if first.get("f0_hz", "") != "":
                spk_f0s[spk].append(float(first["f0_hz"]))
            if first.get("centroid_hz", "") != "":
                spk_centroids[spk].append(float(first["centroid_hz"]))
        if spk_counts:
            md.append("## 話者別統計（基本周波数 F0 ベースで一意にラベリング）")
            md.append("")
            md.append("| 話者 | 基本周波数 F0 (中央値) | スペクトル重心 | 発話数 | 合計発話時間 |")
            md.append("| --- | ---: | ---: | ---: | ---: |")
            for spk in sorted(spk_counts.keys()):
                f0_med = (
                    f"{float(np.median(spk_f0s[spk])):.1f} Hz"
                    if spk_f0s[spk]
                    else "N/A"
                )
                c_med = (
                    f"{float(np.median(spk_centroids[spk])):.0f} Hz"
                    if spk_centroids[spk]
                    else "N/A"
                )
                md.append(
                    f"| `{spk}` | {f0_med} | {c_med} | "
                    f"{spk_counts[spk]} | {spk_dur[spk]:.2f} s |"
                )
            md.append("")

    md.append("## 話者別・モデル別 文字起こし比較")
    md.append("")
    console_lines: list[str] = ["\n=== 話者別・モデル別 文字起こし比較 ==="]

    for uid in utt_order:
        first = next(iter(by_utt[uid].values()))
        ts = f"[{format_timestamp(first['start_s'])} - {format_timestamp(first['end_s'])}]"
        spk = first.get("speaker") or "person"
        f0_part = (
            f", F0={float(first['f0_hz']):.0f}Hz"
            if first.get("f0_hz", "") != ""
            else ""
        )
        header = f"{ts} {spk} ({uid}, {first['duration_s']:.2f}s{f0_part})"
        md.append(f"### {header}")
        console_lines.append(f"\n{header}")
        if first.get("reference_raw"):
            md.append(f"- **REF**: {first['reference_raw']}")
            console_lines.append(f"  {'REF':28}: {first['reference_raw']}")
        for m in model_order:
            dm = by_utt[uid].get(m)
            if dm is None:
                continue
            cer_part = f", CER={dm['cer']:.3f}" if dm["cer"] != "" else ""
            meta = f"RTF={dm['rtf']:.3f}, E2E={dm['e2e_latency_s']:.2f}s{cer_part}"
            md.append(f"- **`{m}`** ({meta}): {dm['hypothesis_raw']}")
            console_lines.append(f"  {m:28} ({meta}): {dm['hypothesis_raw']}")
        md.append("")

    comp_md_path = out_dir / "comparison.md"
    comp_md_path.write_text("\n".join(md), encoding="utf-8")

    if print_to_console and utt_order:
        print("\n".join(console_lines))

    return comp_md_path, comp_csv_path


def write_session_meta(path: Path, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_prompts(prompts_path: Path) -> list[dict[str, str]]:
    if not prompts_path.exists():
        raise FileNotFoundError(f"プロンプトファイルが見つかりません: {prompts_path}")
    prompts: list[dict[str, str]] = []
    with prompts_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            prompts.append(
                {
                    "id": row["id"].strip(),
                    "reference": row["reference"].strip(),
                }
            )
    if not prompts:
        raise SystemExit(f"プロンプトが空です: {prompts_path}")
    return prompts


def load_manifest_entries(manifest_path: Path) -> list[dict[str, Any]]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"マニフェストファイルが見つかりません: {manifest_path}")
    entries: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            audio_path = Path(row["audio_path"])
            if not audio_path.is_absolute():
                audio_path = (manifest_path.parent / audio_path).resolve()
            if not audio_path.exists():
                raise FileNotFoundError(
                    f"音声ファイルが見つかりません (id={row['id']}): {audio_path}"
                )
            start_raw = row.get("start_s", "").strip()
            end_raw = row.get("end_s", "").strip()
            f0_raw = row.get("f0_hz", "").strip()
            centroid_raw = row.get("centroid_hz", "").strip()
            entries.append(
                {
                    "id": row["id"].strip(),
                    "audio_path": str(audio_path),
                    "reference": row.get("reference", "").strip(),
                    "speaker": row.get("speaker", "").strip(),
                    "f0_hz": float(f0_raw) if f0_raw else 0.0,
                    "centroid_hz": float(centroid_raw) if centroid_raw else 0.0,
                    "start_s": float(start_raw) if start_raw else 0.0,
                    "end_s": float(end_raw) if end_raw else 0.0,
                }
            )
    return entries


# ==========================================
# 非ブロッキングキーボード入力 (POSIX TTY)
# ==========================================
class NonBlockingKeyReader:
    """VADライブモード中に [r]/[s]/[q] キーを非ブロッキングで読み取る"""

    def __init__(self) -> None:
        self._enabled = sys.stdin.isatty() and os.name == "posix"
        self._old_settings: Any = None
        self._fd: int = -1

    def __enter__(self) -> "NonBlockingKeyReader":
        if self._enabled:
            import termios
            import tty

            self._fd = sys.stdin.fileno()
            self._old_settings = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, *args: object) -> None:
        if self._enabled and self._old_settings is not None:
            import termios

            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)

    def read_key(self) -> str | None:
        if not self._enabled:
            return None
        rlist, _, _ = select.select([sys.stdin], [], [], 0.0)
        if rlist:
            return sys.stdin.read(1)
        return None


def list_audio_devices() -> None:
    import sounddevice as sd

    devices = sd.query_devices()
    default_in = sd.default.device[0]
    print("=== 利用可能な入力オーディオデバイス ===")
    for idx, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:
            mark = " (default)" if idx == default_in else ""
            print(
                f"  [{idx:2d}] {dev['name']}{mark} | "
                f"ch={dev['max_input_channels']} | sr={int(dev['default_samplerate'])}Hz"
            )


def render_level_bar(level: float, width: int = 12) -> str:
    filled = int(round(max(0.0, min(1.0, level)) * width))
    return "█" * filled + "░" * (width - filled)


# ==========================================
# ライブ実行モード (free / prompt, VAD / PTT + 話者区別)
# ==========================================
def parse_num_speakers(raw: str | None) -> int | None:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if s in ("", "auto", "none", "0"):
        return None
    val = int(s)
    if val < 1:
        return None
    return val


def run_batch_turn_analysis(
    all_details: list[dict[str, Any]],
    out_dir: Path,
    args: argparse.Namespace,
    latency_type: str = "offline",
) -> dict[str, Path]:
    """file / replay モードで確定した ASR 結果に対してターンテイキング解析を実行・保存する"""
    turn_cfg = load_turn_config(
        path=args.turn_config,
        threshold_override=args.turn_threshold,
    )
    detector = TurnTakingDetector(turn_cfg)
    tracker = TurnMetricsTracker(
        transition_window_ms=turn_cfg.detector.transition_window_ms,
        latency_type=latency_type,
    )

    for d in all_details:
        spk = str(d.get("speaker", "")).strip()
        utt = Utterance(
            utterance_id=str(d["id"]),
            speaker_id=spk if spk else None,
            cluster_key=None,
            start_s=float(d["start_s"]),
            end_s=float(d["end_s"]),
            text=str(d["hypothesis_raw"]),
            model_name=str(d["model"]),
            is_valid=bool(d["is_valid"]),
        )
        res = detector.detect(utt)
        if latency_type == "realtime":
            res.detection_latency_ms = (
                float(d.get("e2e_latency_s", 0.0)) * 1000.0
                + res.analysis.analysis_ms
            )
        else:
            res.detection_latency_ms = (
                float(d.get("diarize_ms", 0.0))
                + float(d.get("inference_s", 0.0)) * 1000.0
                + res.analysis.analysis_ms
            )
        tracker.add(res)

    results, summaries, feature_rows = tracker.finalize()
    written = write_turn_outputs(
        out_dir=out_dir,
        results=results,
        summaries=summaries,
        feature_rows=feature_rows,
        config=turn_cfg,
    )
    print_turn_summary(summaries, feature_rows)
    return written


def run_live_mode(args: argparse.Namespace, cfg: dict[str, Any], vad_cfg: VadConfig) -> None:
    import sounddevice as sd

    prompts = load_prompts(args.prompts) if args.mode == "prompt" else []
    session_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = args.out_dir / session_id
    audio_dir = session_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    device_arg: int | str | None = args.device
    if device_arg is not None and str(device_arg).isdigit():
        device_arg = int(device_arg)
    dev_info = sd.query_devices(device_arg, kind="input")
    device_name = str(dev_info["name"])

    num_speakers = parse_num_speakers(args.num_speakers)
    max_speakers = num_speakers if num_speakers is not None else args.max_speakers
    initial_profiles: list[SpeakerProfile] | None = None
    if args.diarize and args.speaker_profiles is not None:
        initial_profiles = load_speaker_profiles(args.speaker_profiles)
        print(
            f"[Diarizer] 登録済み話者プロファイルを読込: {args.speaker_profiles} "
            f"({', '.join(f'{p.label} ({p.f0_hz:.0f}Hz)' for p in initial_profiles)})"
        )

    speaker_tracker: OnlineSpeakerTracker | None = None
    if args.diarize:
        print("[Diarizer] 話者埋め込みモデル (WeSpeaker ResNet34-LM ONNX + F0推定) をロード中...")
        embedder = SpeakerEmbedder()
        speaker_tracker = OnlineSpeakerTracker(
            embedder=embedder,
            similarity_threshold=args.speaker_threshold,
            max_speakers=max_speakers,
            speaker_prefix=args.speaker_prefix,
            label_order=args.label_order,
            f0_weight=args.f0_weight,
            initial_profiles=initial_profiles,
        )
        print("[Diarizer] 準備完了")

    worker = AsrWorkerClient(cfg)
    worker.start()

    turn_cfg: TurnConfig | None = None
    turn_detector: TurnTakingDetector | None = None
    turn_tracker: TurnMetricsTracker | None = None
    turn_stream_writer: TurnEventStreamWriter | None = None
    if args.turn_analysis:
        print("[TurnTaking] SudachiPy 形態素解析器を初期化中...")
        turn_cfg = load_turn_config(
            path=args.turn_config,
            threshold_override=args.turn_threshold,
        )
        turn_detector = TurnTakingDetector(turn_cfg)
        turn_tracker = TurnMetricsTracker(
            transition_window_ms=turn_cfg.detector.transition_window_ms,
            latency_type="realtime",
        )
        turn_stream_writer = TurnEventStreamWriter(
            session_dir, enabled=turn_cfg.output.jsonl
        )
        print(
            f"[TurnTaking] 準備完了 (threshold={turn_cfg.detector.threshold:.2f}, "
            f"window={turn_cfg.detector.transition_window_ms}ms, "
            f"split_mode={turn_cfg.linguistics.split_mode})"
        )

    manifest_rows: dict[int, dict[str, Any]] = {}
    details_by_seq: dict[int, dict[str, Any]] = {}
    seq_to_cluster: dict[int, str] = {}
    seq_to_wall_time: dict[int, str] = {}
    seq_to_speech_end_t: dict[int, float] = {}
    seq_to_utt_id: dict[int, str] = {}
    discarded_seqs: set[int] = set()
    seq_counter = 0
    total_overflows = 0
    discarded_short_chunks = 0
    session_t0 = time.perf_counter()
    conv_logger = ConversationLogger(session_dir, mirror_txt_path=args.transcript_out)

    def save_and_submit(
        utt_id: str,
        reference: str,
        segment: SpeechSegment,
    ) -> int:
        nonlocal seq_counter
        seq_counter += 1
        seq = seq_counter
        seq_to_wall_time[seq] = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        seq_to_speech_end_t[seq] = segment.speech_end_t
        seq_to_utt_id[seq] = utt_id

        speaker = ""
        speaker_sim: float | str = ""
        f0_hz = 0.0
        centroid_hz = 0.0
        diarize_ms = 0.0
        if speaker_tracker is not None:
            assignment = speaker_tracker.assign(segment.audio)
            speaker = assignment.speaker_id
            speaker_sim = assignment.similarity
            f0_hz = assignment.f0_hz
            centroid_hz = assignment.centroid_hz
            diarize_ms = assignment.embed_ms
            seq_to_cluster[seq] = assignment.cluster_key
            if assignment.relabelled:
                cmap = speaker_tracker.current_label_map()
                for s, row in manifest_rows.items():
                    if s in seq_to_cluster:
                        row["speaker"] = cmap.get(seq_to_cluster[s], row["speaker"])
                for s, d in details_by_seq.items():
                    if s in seq_to_cluster:
                        d["speaker"] = cmap.get(seq_to_cluster[s], d["speaker"])
                if turn_tracker is not None:
                    turn_tracker.update_speaker_labels(cmap)
                conv_logger.apply_label_map(seq_to_cluster, cmap)
                sys.stdout.write("\r" + " " * 110 + "\r")
                print(
                    f"[Diarizer] 周波数({args.label_order})順で話者ラベルを正規化: "
                    f"{speaker_tracker.describe_speakers()}"
                )

        start_s = (
            segment.start_offset_s
            if segment.end_offset_s > 0
            else max(0.0, segment.speech_start_t - session_t0)
        )
        end_s = (
            segment.end_offset_s
            if segment.end_offset_s > 0
            else start_s + len(segment.audio) / SAMPLE_RATE
        )

        wav_rel = Path("audio") / f"{utt_id}.wav"
        wav_abs = session_dir / wav_rel
        sf.write(str(wav_abs), segment.audio, SAMPLE_RATE, subtype="PCM_16")
        manifest_rows[seq] = {
            "id": utt_id,
            "audio_path": wav_rel.as_posix(),
            "start_s": round(start_s, 3),
            "end_s": round(end_s, 3),
            "speaker": speaker,
            "f0_hz": round(f0_hz, 1) if f0_hz > 0 else "",
            "centroid_hz": round(centroid_hz, 0) if centroid_hz > 0 else "",
            "reference": reference,
        }
        worker.submit(
            {
                "seq": seq,
                "id": utt_id,
                "audio": segment.audio,
                "reference": reference,
                "speaker": speaker,
                "speaker_sim": speaker_sim,
                "f0_hz": f0_hz,
                "centroid_hz": centroid_hz,
                "diarize_ms": diarize_ms,
                "start_s": start_s,
                "end_s": end_s,
                "speech_start_t": segment.speech_start_t,
                "speech_end_t": segment.speech_end_t,
                "commit_t": segment.commit_t,
                "overflow_count": segment.overflow_count,
                "vad_inference_ms_mean": segment.vad_inference_ms_mean,
            }
        )
        return seq

    def print_completed(msgs: list[dict[str, Any]], clear_line: bool = True) -> None:
        for msg in msgs:
            seq = int(msg["seq"])
            if seq in discarded_seqs:
                continue
            detail = msg["detail"]
            if speaker_tracker is not None and seq in seq_to_cluster:
                cmap = speaker_tracker.current_label_map()
                detail["speaker"] = cmap.get(seq_to_cluster[seq], detail["speaker"])
            details_by_seq[seq] = detail
            audio_rel = manifest_rows.get(seq, {}).get("audio_path", "")
            conv_logger.record(
                seq=seq,
                detail=detail,
                audio_rel_path=audio_rel,
                wall_time=seq_to_wall_time.get(seq),
            )
            if clear_line:
                sys.stdout.write("\r" + " " * 110 + "\r")
            print(format_result_line(len(details_by_seq), detail))
            if (
                turn_detector is not None
                and turn_tracker is not None
                and turn_cfg is not None
            ):
                spk_raw = str(detail.get("speaker", "")).strip()
                utt = Utterance(
                    utterance_id=str(detail["id"]),
                    speaker_id=spk_raw if spk_raw else None,
                    cluster_key=seq_to_cluster.get(seq),
                    start_s=float(detail["start_s"]),
                    end_s=float(detail["end_s"]),
                    text=str(detail["hypothesis_raw"]),
                    model_name=str(detail["model"]),
                    is_valid=bool(detail["is_valid"]),
                )
                turn_res = turn_detector.detect(utt)
                done_t = time.perf_counter()
                if seq in seq_to_speech_end_t:
                    turn_res.detection_latency_ms = max(
                        0.0, (done_t - seq_to_speech_end_t[seq]) * 1000.0
                    )
                else:
                    turn_res.detection_latency_ms = (
                        float(detail.get("e2e_latency_s", 0.0)) * 1000.0
                        + turn_res.analysis.analysis_ms
                    )
                if turn_tracker.add(turn_res):
                    if turn_stream_writer is not None:
                        turn_stream_writer.append(turn_res)
                    if turn_cfg.output.verbose:
                        print(
                            format_live_turn_output(
                                turn_res,
                                turn_tracker.candidate_count(utt.model_name),
                            )
                        )

    diar_label = (
        f"ON (prefix={args.speaker_prefix}, order={args.label_order}, "
        f"max={max_speakers or 'auto'}, th={args.speaker_threshold:.2f})"
        if args.diarize
        else "OFF"
    )
    print(f"\n=== Realtime ASR Benchmark [{cfg['name']}] ===")
    print(
        f"Mode: {args.mode} | Trigger: {args.trigger} | Diarize: {diar_label} | "
        f"Device: {device_name} ({SAMPLE_RATE}Hz)"
    )
    print(f"リアルタイム記録先: {conv_logger.txt_path} (JSONL/CSV も同時更新)")
    if args.transcript_out is not None:
        print(f"ミラー出力先      : {args.transcript_out}")

    if args.trigger == "ptt":
        frame_q: queue.Queue[tuple[bytes, bool]] = queue.Queue()
        recording = threading.Event()
        ptt_overflows = 0

        def ptt_callback(
            indata: Any, frames: int, time_info: Any, status: Any
        ) -> None:
            nonlocal total_overflows, ptt_overflows
            ov = bool(status.input_overflow)
            if ov:
                total_overflows += 1
            if recording.is_set():
                if ov:
                    ptt_overflows += 1
                frame_q.put((bytes(indata), ov))

        prompt_idx = 0
        free_idx = 0
        last_submitted_seq: int | None = None

        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=512,
            channels=1,
            dtype="int16",
            device=device_arg,
            callback=ptt_callback,
        ):
            try:
                while True:
                    print_completed(worker.poll_results(), clear_line=False)
                    if args.mode == "prompt":
                        if prompt_idx >= len(prompts):
                            break
                        cur = prompts[prompt_idx]
                        print(
                            f"\n[Prompt {prompt_idx + 1}/{len(prompts)}] "
                            f"読んでください: 「{cur['reference']}」"
                        )
                        cmd = input(
                            "[Enter] 録音開始 | [r] やり直し | [s] スキップ | [q] 終了 > "
                        ).strip().lower()
                    else:
                        if (
                            args.max_utterances is not None
                            and free_idx >= args.max_utterances
                        ):
                            break
                        cmd = input(
                            f"\n[Free #{free_idx + 1}] [Enter] 録音開始 | [q] 終了 > "
                        ).strip().lower()

                    if cmd == "q":
                        break
                    if cmd == "s" and args.mode == "prompt":
                        prompt_idx += 1
                        continue
                    if cmd == "r" and args.mode == "prompt":
                        if prompt_idx > 0 and last_submitted_seq is not None:
                            discarded_seqs.add(last_submitted_seq)
                            manifest_rows.pop(last_submitted_seq, None)
                            details_by_seq.pop(last_submitted_seq, None)
                            if (
                                turn_tracker is not None
                                and last_submitted_seq in seq_to_utt_id
                            ):
                                turn_tracker.remove(
                                    cfg["name"], seq_to_utt_id[last_submitted_seq]
                                )
                            conv_logger.remove(last_submitted_seq)
                            prompt_idx -= 1
                            last_submitted_seq = None
                            print("直前のプロンプトを破棄してやり直します。")
                        continue

                    while not frame_q.empty():
                        frame_q.get_nowait()
                    ptt_overflows = 0
                    speech_start_t = time.perf_counter()
                    recording.set()
                    input("録音中... [Enter] で終了 > ")
                    recording.clear()
                    commit_t = time.perf_counter()

                    chunks: list[bytes] = []
                    while not frame_q.empty():
                        pcm, _ = frame_q.get_nowait()
                        chunks.append(pcm)
                    if not chunks:
                        print("音声が録音されませんでした。")
                        continue

                    audio = (
                        np.frombuffer(b"".join(chunks), dtype=np.int16).astype(
                            np.float32
                        )
                        / 32768.0
                    )
                    seg = SpeechSegment(
                        audio=audio,
                        speech_start_t=speech_start_t,
                        speech_end_t=commit_t,
                        commit_t=commit_t,
                        overflow_count=ptt_overflows,
                        vad_inference_ms_mean=0.0,
                        vad_frames=0,
                    )
                    if args.mode == "prompt":
                        cur = prompts[prompt_idx]
                        last_submitted_seq = save_and_submit(
                            cur["id"], cur["reference"], seg
                        )
                        prompt_idx += 1
                    else:
                        free_idx += 1
                        last_submitted_seq = save_and_submit(
                            f"utt_{free_idx:03d}", "", seg
                        )
                    print_completed(worker.poll_results(), clear_line=False)
            except KeyboardInterrupt:
                print("\n終了要求を受け付けました。未処理の発話を完了させています...")
    else:
        vad_backend = build_vad_backend(
            vad_cfg.backend, vad_cfg.threshold, vad_cfg.webrtc_mode
        )
        segmenter = VadSegmenter(vad_backend, vad_cfg)
        frame_q_vad: queue.Queue[tuple[bytes, float, bool]] = queue.Queue()

        def vad_callback(
            indata: Any, frames: int, time_info: Any, status: Any
        ) -> None:
            nonlocal total_overflows
            ov = bool(status.input_overflow)
            if ov:
                total_overflows += 1
            frame_q_vad.put((bytes(indata), time.perf_counter(), ov))

        print(
            f"VAD: {vad_cfg.backend} (th={vad_cfg.threshold:.2f}, "
            f"hangover={vad_cfg.hangover_ms}ms, pre_roll={vad_cfg.pre_roll_ms}ms)"
        )
        if args.mode == "prompt":
            print("[r] やり直し  [s] スキップ  [q / Ctrl+C] 終了して保存")
        else:
            print("マイクに向かって話してください。 [q / Ctrl+C] 終了して保存")

        prompt_idx = 0
        free_idx = 0
        submitted_prompt_seqs: list[int] = []

        def show_current_prompt() -> None:
            if args.mode == "prompt" and prompt_idx < len(prompts):
                cur = prompts[prompt_idx]
                sys.stdout.write("\r" + " " * 110 + "\r")
                print(
                    f"\n[Prompt {prompt_idx + 1}/{len(prompts)}] "
                    f"読んでください: 「{cur['reference']}」"
                )

        show_current_prompt()

        with (
            NonBlockingKeyReader() as key_reader,
            sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                blocksize=vad_backend.frame_samples,
                channels=1,
                dtype="int16",
                device=device_arg,
                callback=vad_callback,
            ),
        ):
            last_ui_t = 0.0
            try:
                while True:
                    print_completed(worker.poll_results())

                    key = key_reader.read_key()
                    if key:
                        k = key.lower()
                        if k == "q":
                            sys.stdout.write("\r" + " " * 110 + "\r")
                            print("終了要求を受け付けました。未処理の発話を完了させています...")
                            break
                        if k == "s" and args.mode == "prompt":
                            segmenter.reset()
                            prompt_idx += 1
                            if prompt_idx >= len(prompts):
                                break
                            show_current_prompt()
                        elif k == "r" and args.mode == "prompt":
                            segmenter.reset()
                            if prompt_idx > 0 and submitted_prompt_seqs:
                                prev_seq = submitted_prompt_seqs.pop()
                                discarded_seqs.add(prev_seq)
                                manifest_rows.pop(prev_seq, None)
                                details_by_seq.pop(prev_seq, None)
                                if (
                                    turn_tracker is not None
                                    and prev_seq in seq_to_utt_id
                                ):
                                    turn_tracker.remove(
                                        cfg["name"], seq_to_utt_id[prev_seq]
                                    )
                                conv_logger.remove(prev_seq)
                                prompt_idx -= 1
                                sys.stdout.write("\r" + " " * 110 + "\r")
                                print("直前のプロンプトを破棄してやり直します。")
                                show_current_prompt()

                    now_loop = time.perf_counter()
                    if (
                        args.duration is not None
                        and args.duration > 0
                        and (now_loop - session_t0) >= args.duration
                    ):
                        sys.stdout.write("\r" + " " * 110 + "\r")
                        print(f"指定録音時間 ({args.duration:.1f}秒) に到達しました。未処理の発話を完了させています...")
                        flushed = segmenter.flush(now_loop)
                        if flushed is not None:
                            if args.mode == "prompt" and prompt_idx < len(prompts):
                                cur = prompts[prompt_idx]
                                save_and_submit(cur["id"], cur["reference"], flushed)
                            elif args.mode == "free":
                                free_idx += 1
                                save_and_submit(f"utt_{free_idx:03d}", "", flushed)
                        break

                    try:
                        pcm, frame_end_t, ov = frame_q_vad.get(timeout=0.05)
                    except queue.Empty:
                        continue

                    status, segment = segmenter.feed_frame(pcm, frame_end_t, ov)
                    if segment is not None:
                        if args.mode == "prompt":
                            cur = prompts[prompt_idx]
                            seq = save_and_submit(cur["id"], cur["reference"], segment)
                            submitted_prompt_seqs.append(seq)
                            prompt_idx += 1
                            if prompt_idx >= len(prompts):
                                sys.stdout.write("\r" + " " * 110 + "\r")
                                print("\n全プロンプトの録音が完了しました。推論完了を待機中...")
                                break
                            show_current_prompt()
                        else:
                            free_idx += 1
                            save_and_submit(f"utt_{free_idx:03d}", "", segment)
                            if (
                                args.max_utterances is not None
                                and free_idx >= args.max_utterances
                            ):
                                sys.stdout.write("\r" + " " * 110 + "\r")
                                print("\n指定発話数に到達しました。推論完了を待機中...")
                                break

                    now = time.perf_counter()
                    if now - last_ui_t >= 0.08:
                        last_ui_t = now
                        bar = render_level_bar(status.level)
                        spk_cnt = (
                            len(speaker_tracker.speaker_names)
                            if speaker_tracker is not None
                            else 0
                        )
                        spk_ui = f" | Spk: {spk_cnt}" if args.diarize else ""
                        sys.stdout.write(
                            f"\rStatus: {status.state:16} | Level: {bar} | "
                            f"VAD: {status.probability:.2f}{spk_ui} | "
                            f"Queue: {worker.in_flight} | Overflow: {total_overflows}"
                        )
                        sys.stdout.flush()
            except KeyboardInterrupt:
                sys.stdout.write("\r" + " " * 110 + "\r")
                print("終了要求を受け付けました。未処理の発話を完了させています...")
                flushed = segmenter.flush(time.perf_counter())
                if flushed is not None:
                    if args.mode == "prompt" and prompt_idx < len(prompts):
                        cur = prompts[prompt_idx]
                        save_and_submit(cur["id"], cur["reference"], flushed)
                    elif args.mode == "free":
                        free_idx += 1
                        save_and_submit(f"utt_{free_idx:03d}", "", flushed)

        discarded_short_chunks = segmenter.discarded_short_count

    remaining = worker.drain_and_close()
    print_completed(remaining, clear_line=False)

    # 最終的な周波数順(F0)の確定ラベルで全発話のラベルを統一する
    if speaker_tracker is not None:
        final_map = speaker_tracker.current_label_map()
        for s, row in manifest_rows.items():
            if s in seq_to_cluster:
                row["speaker"] = final_map.get(seq_to_cluster[s], row["speaker"])
        for s, detail in details_by_seq.items():
            if s in seq_to_cluster:
                detail["speaker"] = final_map.get(seq_to_cluster[s], detail["speaker"])
        if turn_tracker is not None:
            turn_tracker.update_speaker_labels(final_map)
        conv_logger.apply_label_map(seq_to_cluster, final_map)
        save_speaker_profiles(
            session_dir / "speaker_profiles.json", speaker_tracker.profiles
        )
    conv_logger.flush()

    ordered_seqs = sorted(details_by_seq.keys())
    details = [details_by_seq[s] for s in ordered_seqs]
    manifest_list = [manifest_rows[s] for s in sorted(manifest_rows.keys())]

    summary = summarize_results(
        cfg=cfg,
        details=details,
        mode=f"live-{args.mode}-{args.trigger}",
        vad_backend=vad_cfg.backend if args.trigger == "vad" else "ptt",
        load_s=worker.load_s,
        warmup_s=worker.warmup_s,
        peak_rss_mb=worker.peak_rss_mb,
        max_queue_depth=worker.max_queue_depth,
        discarded_short_chunks=discarded_short_chunks,
        total_overflows=total_overflows,
    )

    write_csv(session_dir / "manifest.csv", manifest_list)
    write_csv(session_dir / "realtime_details.csv", details)
    write_csv(session_dir / "realtime_summary.csv", [summary])
    write_transcript_files(session_dir, details)
    write_comparison_reports(session_dir, details, [summary], print_to_console=False)
    write_session_meta(
        session_dir / "session_meta.json",
        {
            "session_id": session_id,
            "created_at": dt.datetime.now().isoformat(),
            "mode": args.mode,
            "trigger": args.trigger,
            "diarize": args.diarize,
            "speaker_prefix": args.speaker_prefix,
            "label_order": args.label_order,
            "f0_weight": args.f0_weight,
            "speaker_threshold": args.speaker_threshold,
            "num_speakers": num_speakers,
            "max_speakers": max_speakers,
            "model": cfg,
            "vad_config": vad_cfg.__dict__,
            "audio_device": device_name,
            "sample_rate": SAMPLE_RATE,
            "system": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "cpu_count": os.cpu_count(),
            },
            "total_overflows": total_overflows,
            "discarded_short_chunks": discarded_short_chunks,
            "turn_analysis": args.turn_analysis,
        },
    )

    turn_written: dict[str, Path] = {}
    if turn_tracker is not None and turn_cfg is not None:
        turn_results, turn_summaries, turn_feature_rows = turn_tracker.finalize()
        turn_written = write_turn_outputs(
            out_dir=session_dir,
            results=turn_results,
            summaries=turn_summaries,
            feature_rows=turn_feature_rows,
            config=turn_cfg,
        )
        print_turn_summary(turn_summaries, turn_feature_rows)

    print_summary_table([summary])
    if speaker_tracker is not None and speaker_tracker.profiles:
        print(f"確定話者一覧: {speaker_tracker.describe_speakers()}")
    print(f"\nセッション保存先: {session_dir}")
    print(f"  会話ログ (TXT)  : {conv_logger.txt_path}")
    print(f"  会話ログ (JSONL): {conv_logger.jsonl_path}")
    print(f"  会話ログ (CSV)  : {conv_logger.csv_path}")
    if turn_written:
        print(f"  ターン解析レポート: {turn_written.get('report_md', session_dir / 'turn_report.md')}")
        print(f"  ターンイベントCSV : {turn_written.get('events_csv', session_dir / 'turn_events.csv')}")
        print(f"  ターンサマリーCSV : {turn_written.get('summary_csv', session_dir / 'turn_summary.csv')}")
    print(
        f"全モデルで話者付き再現比較するコマンド:\n"
        f"  uv run python realtime_benchmark.py --mode replay --session {session_dir} --models all"
    )
    if speaker_tracker is not None and speaker_tracker.profiles:
        print(
            f"次回も同じ person1/person2 ラベルを引き継ぐコマンド:\n"
            f"  uv run python realtime_benchmark.py --mode free "
            f"--speaker-profiles {session_dir / 'speaker_profiles.json'} --num-speakers auto"
        )


# ==========================================
# 録音済み会話ファイル一括話者分離＋モデル比較 (file)
# ==========================================
def resolve_comparison_models(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.models:
        if args.models.strip().lower() == "all":
            return list(MODELS)
        names = [n.strip() for n in args.models.split(",") if n.strip()]
        return [get_model_config(n) for n in names]
    if args.model:
        return [get_model_config(args.model)]
    return list(MODELS)


def segment_audio_file(
    audio_path: Path, vad_cfg: VadConfig
) -> tuple[list[SpeechSegment], int]:
    """1本の会話音声をVADでタイムスタンプ付き発話セグメントへ分割"""
    audio = load_audio_16k_mono(str(audio_path))
    vad_backend = build_vad_backend(
        vad_cfg.backend, vad_cfg.threshold, vad_cfg.webrtc_mode
    )
    segmenter = VadSegmenter(vad_backend, vad_cfg)
    frame_samples = vad_backend.frame_samples

    pcm16 = np.clip(audio * 32768.0, -32768, 32767).astype(np.int16)
    pad_len = (-len(pcm16)) % frame_samples
    if pad_len > 0:
        pcm16 = np.concatenate([pcm16, np.zeros(pad_len, dtype=np.int16)])

    segments: list[SpeechSegment] = []
    for frame_i, start in enumerate(range(0, len(pcm16), frame_samples), start=1):
        frame_pcm = pcm16[start : start + frame_samples].tobytes()
        frame_end_t = frame_i * segmenter.frame_s
        _, seg = segmenter.feed_frame(frame_pcm, frame_end_t, False)
        if seg is not None:
            segments.append(seg)

    flushed = segmenter.flush(len(pcm16) / SAMPLE_RATE)
    if flushed is not None:
        segments.append(flushed)

    return segments, segmenter.discarded_short_count


def run_file_mode(args: argparse.Namespace, vad_cfg: VadConfig) -> None:
    if args.audio is None:
        raise SystemExit("--mode file を使う場合は --audio <音声ファイル> を指定してください。")
    if not args.audio.exists():
        raise FileNotFoundError(f"音声ファイルが見つかりません: {args.audio}")

    session_id = f"file_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = args.replay_out_dir if args.replay_out_dir is not None else args.out_dir / session_id
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== 会話ファイル 話者区別・モデル比較 ===")
    print(f"入力音声: {args.audio}")
    print(f"[1/3] VAD ({vad_cfg.backend}) で発話区間を抽出中...")
    segments, discarded_short = segment_audio_file(args.audio, vad_cfg)
    if not segments:
        raise SystemExit("音声区間が検出されませんでした。--vad-threshold を下げて再試行してください。")
    print(f"  検出セグメント数: {len(segments)}件 (極短破棄: {discarded_short}件)")

    # 話者埋め込み＋周波数(F0/重心)抽出 & オフライン階層クラスタリング
    num_speakers = parse_num_speakers(args.num_speakers)
    initial_profiles = (
        load_speaker_profiles(args.speaker_profiles)
        if (args.diarize and args.speaker_profiles is not None)
        else None
    )
    speakers = [""] * len(segments)
    signatures = [AcousticSignature(0.0, 0.0, 0)] * len(segments)
    diarize_ms_list = [0.0] * len(segments)
    profiles: list[SpeakerProfile] = []
    if args.diarize:
        print(
            f"[2/3] 話者埋め込み (WeSpeaker ONNX) ＋基本周波数(F0)解析中 "
            f"(num_speakers={num_speakers or 'auto'}, order={args.label_order})..."
        )
        embedder = SpeakerEmbedder()
        embeddings: list[np.ndarray] = []
        signatures = []
        for idx, seg in enumerate(segments):
            emb, sig, ms = embedder.extract(seg.audio)
            embeddings.append(emb)
            signatures.append(sig)
            diarize_ms_list[idx] = ms
        speakers, profiles = cluster_speakers_offline(
            embeddings=embeddings,
            signatures=signatures,
            similarity_threshold=args.speaker_threshold,
            num_speakers=num_speakers,
            max_speakers=args.max_speakers,
            speaker_prefix=args.speaker_prefix,
            label_order=args.label_order,
            f0_weight=args.f0_weight,
            initial_profiles=initial_profiles,
        )
        save_speaker_profiles(out_dir / "speaker_profiles.json", profiles)
        summary_spk = ", ".join(
            f"{p.label} (F0={p.f0_hz:.1f}Hz, Centroid={p.centroid_hz:.0f}Hz)"
            for p in profiles
        )
        print(f"  検出話者数: {len(profiles)}名 -> {summary_spk}")

    # 発話WAV & manifest.csv を保存
    entries: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments, start=1):
        utt_id = f"utt_{idx:03d}"
        wav_rel = Path("audio") / f"{utt_id}.wav"
        wav_abs = out_dir / wav_rel
        sf.write(str(wav_abs), seg.audio, SAMPLE_RATE, subtype="PCM_16")
        sig = signatures[idx - 1]
        row = {
            "id": utt_id,
            "audio_path": wav_rel.as_posix(),
            "start_s": round(seg.start_offset_s, 3),
            "end_s": round(seg.end_offset_s, 3),
            "speaker": speakers[idx - 1],
            "f0_hz": round(sig.f0_hz, 1) if sig.f0_hz > 0 else "",
            "centroid_hz": round(sig.centroid_hz, 0) if sig.centroid_hz > 0 else "",
            "reference": "",
        }
        manifest_rows.append(row)
        entries.append(
            {
                "id": utt_id,
                "audio_path": str(wav_abs),
                "start_s": seg.start_offset_s,
                "end_s": seg.end_offset_s,
                "speaker": speakers[idx - 1],
                "f0_hz": sig.f0_hz,
                "centroid_hz": sig.centroid_hz,
                "diarize_ms": diarize_ms_list[idx - 1],
                "reference": "",
            }
        )
    write_csv(out_dir / "manifest.csv", manifest_rows)

    # 複数ASRモデルを実行して比較
    model_cfgs = resolve_comparison_models(args)
    print(f"[3/3] ASRモデル比較実行: {', '.join(c['name'] for c in model_cfgs)}")

    all_details: list[dict[str, Any]] = []
    all_summaries: list[dict[str, Any]] = []

    for cfg in model_cfgs:
        print()
        details, summary = run_replay_for_model(
            cfg=cfg,
            entries=entries,
            vad_cfg=vad_cfg,
            replay_speed="offline",
            speed_factor=1.0,
            gap_s=0.0,
            discarded_short_override=discarded_short,
        )
        all_details.extend(details)
        all_summaries.append(summary)

    write_csv(out_dir / "realtime_details.csv", all_details)
    write_csv(out_dir / "realtime_summary.csv", all_summaries)
    transcripts = write_transcript_files(out_dir, all_details)
    if model_cfgs:
        primary_model = model_cfgs[0]["name"]
        primary_details = [d for d in all_details if d["model"] == primary_model]
        entry_by_id = {e["id"]: e for e in entries}
        conv_logger = ConversationLogger(out_dir, mirror_txt_path=args.transcript_out)
        for idx, d in enumerate(primary_details, start=1):
            conv_logger.record(
                seq=idx,
                detail=d,
                audio_rel_path=entry_by_id.get(d["id"], {}).get("audio_path", ""),
                wall_time="",
            )
    comp_md, comp_csv = write_comparison_reports(
        out_dir, all_details, all_summaries, print_to_console=True
    )
    write_session_meta(
        out_dir / "session_meta.json",
        {
            "created_at": dt.datetime.now().isoformat(),
            "mode": "file",
            "source_audio": str(args.audio.resolve()),
            "diarize": args.diarize,
            "speaker_threshold": args.speaker_threshold,
            "num_speakers": args.num_speakers,
            "models": [c["name"] for c in model_cfgs],
            "vad_config": vad_cfg.__dict__,
            "turn_analysis": args.turn_analysis,
            "system": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "cpu_count": os.cpu_count(),
            },
        },
    )

    turn_written: dict[str, Path] = {}
    if args.turn_analysis:
        turn_written = run_batch_turn_analysis(
            all_details=all_details,
            out_dir=out_dir,
            args=args,
            latency_type="offline",
        )

    print_summary_table(all_summaries)
    print(
        f"\n出力完了:\n"
        f"  比較レポート : {comp_md}\n"
        f"  比較CSV      : {comp_csv}\n"
        f"  サマリーCSV  : {out_dir / 'realtime_summary.csv'}\n"
        f"  書き起こし   : {', '.join(str(p) for p in transcripts)}"
    )
    if turn_written:
        print(
            f"  ターン解析   : {turn_written.get('report_md', out_dir / 'turn_report.md')}\n"
            f"  ターン詳細   : {turn_written.get('events_csv', out_dir / 'turn_events.csv')}\n"
            f"  ターン集計   : {turn_written.get('summary_csv', out_dir / 'turn_summary.csv')}"
        )


# ==========================================
# セッション再現比較モード (replay)
# ==========================================
def run_replay_for_model(
    cfg: dict[str, Any],
    entries: list[dict[str, Any]],
    vad_cfg: VadConfig,
    replay_speed: str,
    speed_factor: float,
    gap_s: float,
    discarded_short_override: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    worker = AsrWorkerClient(cfg)
    worker.start()

    details_by_seq: dict[int, dict[str, Any]] = {}
    seq = 0
    discarded_short = discarded_short_override or 0

    def collect_ready() -> None:
        for msg in worker.poll_results():
            detail = msg["detail"]
            details_by_seq[int(msg["seq"])] = detail
            print("  " + format_result_line(len(details_by_seq), detail).replace("\n", "\n  "))

    if replay_speed == "offline":
        cursor_s = 0.0
        for item in entries:
            audio = load_audio_16k_mono(item["audio_path"])
            dur_s = len(audio) / SAMPLE_RATE
            start_s = float(item.get("start_s", 0.0))
            end_s = float(item.get("end_s", 0.0))
            if end_s <= 0.0:
                start_s = cursor_s
                end_s = cursor_s + dur_s
            cursor_s = end_s
            now = time.perf_counter()
            seq += 1
            worker.submit(
                {
                    "seq": seq,
                    "id": item["id"],
                    "audio": audio,
                    "reference": item.get("reference", ""),
                    "speaker": item.get("speaker", ""),
                    "f0_hz": float(item.get("f0_hz", 0.0)),
                    "centroid_hz": float(item.get("centroid_hz", 0.0)),
                    "diarize_ms": float(item.get("diarize_ms", 0.0)),
                    "start_s": start_s,
                    "end_s": end_s,
                    "speech_start_t": now,
                    "speech_end_t": now,
                    "commit_t": now,
                    "overflow_count": 0,
                    "vad_inference_ms_mean": 0.0,
                }
            )
            collect_ready()
    else:
        vad_backend = build_vad_backend(
            vad_cfg.backend, vad_cfg.threshold, vad_cfg.webrtc_mode
        )
        segmenter = VadSegmenter(vad_backend, vad_cfg)
        frame_samples = vad_backend.frame_samples
        frame_duration_s = frame_samples / SAMPLE_RATE
        paced_step_s = frame_duration_s / max(0.05, speed_factor)
        trailing_silence_s = max(gap_s, (vad_cfg.hangover_ms / 1000.0) + 0.2)
        silence_frames = int(np.ceil(trailing_silence_s / frame_duration_s))
        zero_pcm = bytes(frame_samples * SAMPLE_WIDTH)
        cursor_s = 0.0

        for item in entries:
            audio = load_audio_16k_mono(item["audio_path"])
            dur_s = len(audio) / SAMPLE_RATE
            base_start_s = float(item.get("start_s", 0.0))
            base_end_s = float(item.get("end_s", 0.0))
            if base_end_s <= 0.0:
                base_start_s = cursor_s
                base_end_s = cursor_s + dur_s
            cursor_s = base_end_s

            pcm16 = np.clip(audio * 32768.0, -32768, 32767).astype(np.int16)
            pad_len = (-len(pcm16)) % frame_samples
            if pad_len > 0:
                pcm16 = np.concatenate([pcm16, np.zeros(pad_len, dtype=np.int16)])

            segmenter.reset(reset_backend=True, reset_clock=True)
            part_idx = 0
            stream_t0 = time.perf_counter()
            frame_idx = 0

            def submit_segment(seg: SpeechSegment) -> None:
                nonlocal seq, part_idx
                part_idx += 1
                seq += 1
                seg_id = item["id"] if part_idx == 1 else f"{item['id']}_p{part_idx}"
                worker.submit(
                    {
                        "seq": seq,
                        "id": seg_id,
                        "audio": seg.audio,
                        "reference": item.get("reference", "") if part_idx == 1 else "",
                        "speaker": item.get("speaker", ""),
                        "diarize_ms": float(item.get("diarize_ms", 0.0)),
                        "start_s": base_start_s + seg.start_offset_s,
                        "end_s": base_start_s + seg.end_offset_s,
                        "speech_start_t": seg.speech_start_t,
                        "speech_end_t": seg.speech_end_t,
                        "commit_t": seg.commit_t,
                        "overflow_count": 0,
                        "vad_inference_ms_mean": seg.vad_inference_ms_mean,
                    }
                )

            for start in range(0, len(pcm16), frame_samples):
                frame_idx += 1
                target_t = stream_t0 + frame_idx * paced_step_s
                sleep_s = target_t - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)
                frame_pcm = pcm16[start : start + frame_samples].tobytes()
                _, seg = segmenter.feed_frame(frame_pcm, time.perf_counter(), False)
                if seg is not None:
                    submit_segment(seg)
                collect_ready()

            for _ in range(silence_frames):
                frame_idx += 1
                target_t = stream_t0 + frame_idx * paced_step_s
                sleep_s = target_t - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)
                _, seg = segmenter.feed_frame(zero_pcm, time.perf_counter(), False)
                if seg is not None:
                    submit_segment(seg)
                    collect_ready()
                    break
                collect_ready()

            flushed = segmenter.flush(time.perf_counter())
            if flushed is not None:
                submit_segment(flushed)
                collect_ready()

            if part_idx == 0:
                now = time.perf_counter()
                submit_segment(
                    SpeechSegment(
                        audio=audio,
                        speech_start_t=now,
                        speech_end_t=now,
                        commit_t=now,
                        overflow_count=0,
                        vad_inference_ms_mean=0.0,
                        vad_frames=0,
                        start_offset_s=0.0,
                        end_offset_s=dur_s,
                    )
                )
                collect_ready()

        discarded_short = segmenter.discarded_short_count

    for msg in worker.drain_and_close():
        detail = msg["detail"]
        details_by_seq[int(msg["seq"])] = detail
        print("  " + format_result_line(len(details_by_seq), detail).replace("\n", "\n  "))

    details = [details_by_seq[s] for s in sorted(details_by_seq.keys())]
    summary = summarize_results(
        cfg=cfg,
        details=details,
        mode=f"replay-{replay_speed}",
        vad_backend=vad_cfg.backend if replay_speed == "realtime" else "none",
        load_s=worker.load_s,
        warmup_s=worker.warmup_s,
        peak_rss_mb=worker.peak_rss_mb,
        max_queue_depth=worker.max_queue_depth,
        discarded_short_chunks=discarded_short,
        total_overflows=0,
    )
    return details, summary


def ensure_entries_diarized(
    entries: list[dict[str, Any]],
    args: argparse.Namespace,
    out_dir: Path,
) -> None:
    """manifest に話者ラベルがない場合、または --rediarize 指定時にオフライン話者クラスタリングを実行"""
    if not args.diarize:
        return
    needs_diarize = args.rediarize or any(not e.get("speaker") for e in entries)
    if not needs_diarize:
        return

    num_speakers = parse_num_speakers(args.num_speakers)
    initial_profiles = (
        load_speaker_profiles(args.speaker_profiles)
        if args.speaker_profiles is not None
        else None
    )
    print(
        f"[Diarizer] 発話音声から話者埋め込み＋基本周波数(F0)を解析中 "
        f"(num_speakers={num_speakers or 'auto'}, order={args.label_order})..."
    )
    embedder = SpeakerEmbedder()
    embeddings: list[np.ndarray] = []
    signatures: list[AcousticSignature] = []
    for e in entries:
        audio = load_audio_16k_mono(e["audio_path"])
        emb, sig, ms = embedder.extract(audio)
        embeddings.append(emb)
        signatures.append(sig)
        e["f0_hz"] = sig.f0_hz
        e["centroid_hz"] = sig.centroid_hz
        e["diarize_ms"] = ms
    labels, profiles = cluster_speakers_offline(
        embeddings=embeddings,
        signatures=signatures,
        similarity_threshold=args.speaker_threshold,
        num_speakers=num_speakers,
        max_speakers=args.max_speakers,
        speaker_prefix=args.speaker_prefix,
        label_order=args.label_order,
        f0_weight=args.f0_weight,
        initial_profiles=initial_profiles,
    )
    for e, lbl in zip(entries, labels):
        e["speaker"] = lbl
    save_speaker_profiles(out_dir / "speaker_profiles.json", profiles)
    summary_spk = ", ".join(
        f"{p.label} (F0={p.f0_hz:.1f}Hz, Centroid={p.centroid_hz:.0f}Hz)"
        for p in profiles
    )
    print(f"[Diarizer] 検出話者数: {len(profiles)}名 -> {summary_spk}")


def run_replay_mode(args: argparse.Namespace, vad_cfg: VadConfig) -> None:
    if args.session is not None:
        manifest_path = args.session / "manifest.csv"
        out_dir = (
            args.replay_out_dir
            if args.replay_out_dir is not None
            else args.session / f"replay_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
    else:
        manifest_path = args.manifest
        out_dir = (
            args.replay_out_dir
            if args.replay_out_dir is not None
            else args.out_dir / f"replay_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )

    entries = load_manifest_entries(manifest_path)
    if not entries:
        raise SystemExit(f"マニフェストにデータがありません: {manifest_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_entries_diarized(entries, args, out_dir)

    model_cfgs = resolve_comparison_models(args)

    all_details: list[dict[str, Any]] = []
    all_summaries: list[dict[str, Any]] = []

    print(
        f"=== Replay Benchmark ({args.replay_speed}, speed={args.speed_factor}x) ===\n"
        f"Manifest: {manifest_path} ({len(entries)}件) | "
        f"Models: {', '.join(c['name'] for c in model_cfgs)}"
    )

    for cfg in model_cfgs:
        print()
        details, summary = run_replay_for_model(
            cfg=cfg,
            entries=entries,
            vad_cfg=vad_cfg,
            replay_speed=args.replay_speed,
            speed_factor=args.speed_factor,
            gap_s=args.replay_gap_s,
        )
        all_details.extend(details)
        all_summaries.append(summary)

    write_csv(out_dir / "realtime_details.csv", all_details)
    write_csv(out_dir / "realtime_summary.csv", all_summaries)
    transcripts = write_transcript_files(out_dir, all_details)
    if model_cfgs:
        primary_model = model_cfgs[0]["name"]
        primary_details = [d for d in all_details if d["model"] == primary_model]
        entry_by_id = {e["id"]: e for e in entries}
        conv_logger = ConversationLogger(out_dir, mirror_txt_path=args.transcript_out)
        for idx, d in enumerate(primary_details, start=1):
            conv_logger.record(
                seq=idx,
                detail=d,
                audio_rel_path=entry_by_id.get(d["id"], {}).get("audio_path", ""),
                wall_time="",
            )
    comp_md, comp_csv = write_comparison_reports(
        out_dir, all_details, all_summaries, print_to_console=True
    )
    write_session_meta(
        out_dir / "session_meta.json",
        {
            "created_at": dt.datetime.now().isoformat(),
            "mode": "replay",
            "replay_speed": args.replay_speed,
            "speed_factor": args.speed_factor,
            "manifest": str(manifest_path.resolve()),
            "diarize": args.diarize,
            "rediarize": args.rediarize,
            "speaker_threshold": args.speaker_threshold,
            "num_speakers": args.num_speakers,
            "models": [c["name"] for c in model_cfgs],
            "vad_config": vad_cfg.__dict__,
            "turn_analysis": args.turn_analysis,
            "system": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "cpu_count": os.cpu_count(),
            },
        },
    )

    turn_written: dict[str, Path] = {}
    if args.turn_analysis:
        turn_written = run_batch_turn_analysis(
            all_details=all_details,
            out_dir=out_dir,
            args=args,
            latency_type="realtime" if args.replay_speed == "realtime" else "offline",
        )

    print_summary_table(all_summaries)
    print(
        f"\n出力完了:\n"
        f"  比較レポート : {comp_md}\n"
        f"  比較CSV      : {comp_csv}\n"
        f"  サマリーCSV  : {out_dir / 'realtime_summary.csv'}\n"
        f"  書き起こし   : {', '.join(str(p) for p in transcripts)}"
    )
    if turn_written:
        print(
            f"  ターン解析   : {turn_written.get('report_md', out_dir / 'turn_report.md')}\n"
            f"  ターン詳細   : {turn_written.get('events_csv', out_dir / 'turn_events.csv')}\n"
            f"  ターン集計   : {turn_written.get('summary_csv', out_dir / 'turn_summary.csv')}"
        )


# ==========================================
# CLI エントリポイント
# ==========================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="話者区別（Diarization）対応 リアルタイム & 録音比較 ASR ベンチマークツール"
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="利用可能な入力オーディオデバイス一覧を表示して終了",
    )
    parser.add_argument(
        "--mode",
        choices=["free", "prompt", "file", "replay"],
        default="free",
        help="動作モード: free(ライブ自由会話), prompt(読み上げ), file(会話ファイル話者分離比較), replay(セッション再現比較)",
    )
    parser.add_argument(
        "--trigger",
        choices=["vad", "ptt"],
        default="vad",
        help="ライブ時の発話確定方法: vad(自動検出) / ptt(Enter手動開始・終了)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="ライブ時に使用するモデル名（デフォルト: MODELS先頭モデル）",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="file / replay モードで比較するモデル名（カンマ区切り、または 'all'）",
    )
    parser.add_argument(
        "--audio",
        type=Path,
        default=None,
        help="file モードで入力する会話音声ファイル（WAV/MP3/M4A等）",
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        default=Path("prompts.csv"),
        help="promptモードで読み上げる台本CSVパス",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="使用する入力デバイスIDまたは名前（未指定時はシステム既定）",
    )
    parser.add_argument(
        "--max-utterances",
        type=int,
        default=None,
        help="freeモードで自動終了する最大発話数",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="ライブ録音を指定秒数で自動終了する（例: --duration 30）",
    )
    parser.add_argument(
        "--transcript-out",
        type=Path,
        default=None,
        help="ライブ会話ログ（conversation.txt形式）をリアルタイムでミラー出力する追加パス",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/realtime"),
        help="出力ベースディレクトリ",
    )

    # 話者分離 (Diarization) パラメータ
    parser.add_argument(
        "--diarize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="話者区別（WeSpeaker ONNX + F0周波数解析）を有効にする（デフォルト: 有効）",
    )
    parser.add_argument(
        "--num-speakers",
        type=str,
        default="2",
        help="想定話者数（デフォルト: '2'。'3', '4'等で拡張、'auto'または'0'で自動推定）",
    )
    parser.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        help="--num-speakers auto 時の最大話者数上限（未指定時は無制限に自動拡張）",
    )
    parser.add_argument(
        "--speaker-prefix",
        type=str,
        default="person",
        help="話者ラベルの接頭辞（デフォルト: 'person' -> person1, person2, ...）",
    )
    parser.add_argument(
        "--label-order",
        choices=["f0-asc", "f0-desc", "centroid-asc", "first-seen"],
        default="f0-asc",
        help="話者番号の一意な決定順（デフォルト: f0-asc = 基本周波数F0が低い声から person1, person2...）",
    )
    parser.add_argument(
        "--f0-weight",
        type=float,
        default=0.20,
        help="話者類似度における基本周波数(F0)の重み 0.0〜1.0（デフォルト: 0.20）",
    )
    parser.add_argument(
        "--speaker-threshold",
        type=float,
        default=0.45,
        help="同一話者と判定するハイブリッド類似度しきい値（デフォルト: 0.45）",
    )
    parser.add_argument(
        "--speaker-profiles",
        type=Path,
        default=None,
        help="既存の speaker_profiles.json を読み込んで person1/person2 を固定し、新規話者を person3 以降へ拡張",
    )
    parser.add_argument(
        "--rediarize",
        action="store_true",
        help="replayモード時に既存話者ラベルを無視してオフライン再クラスタリングする",
    )

    # VAD パラメータ
    parser.add_argument("--vad", choices=["silero", "webrtc"], default="silero")
    parser.add_argument("--vad-threshold", type=float, default=0.5)
    parser.add_argument("--webrtc-mode", type=int, choices=[0, 1, 2, 3], default=2)
    parser.add_argument("--pre-roll-ms", type=int, default=300)
    parser.add_argument("--min-speech-ms", type=int, default=150)
    parser.add_argument("--hangover-ms", type=int, default=600)
    parser.add_argument("--min-utterance-ms", type=int, default=400)
    parser.add_argument("--max-utterance-s", type=float, default=30.0)

    # Replay パラメータ
    parser.add_argument(
        "--session",
        type=Path,
        default=None,
        help="replay対象のライブセッションディレクトリ（manifest.csv を含む）",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("manifest.csv"),
        help="--session 未指定時の replay 対象マニフェストCSV",
    )
    parser.add_argument(
        "--replay-speed",
        choices=["realtime", "offline"],
        default="realtime",
        help="replay速度: realtime(1x模擬ストリーム) / offline(一括投入)",
    )
    parser.add_argument(
        "--speed-factor",
        type=float,
        default=1.0,
        help="replay realtime時の再生倍率（1.0=等速）",
    )
    parser.add_argument(
        "--replay-gap-s",
        type=float,
        default=1.0,
        help="replay realtime時に発話間へ挿入する無音秒数",
    )
    parser.add_argument(
        "--replay-out-dir",
        type=Path,
        default=None,
        help="file / replay 結果の出力先ディレクトリ",
    )

    # ターンテイキング解析パラメータ
    parser.add_argument(
        "--turn-analysis",
        action="store_true",
        help="形態素解析に基づくターンテイキング検知・計測機能を有効にする",
    )
    parser.add_argument(
        "--turn-config",
        type=Path,
        default=None,
        help="ターンテイキング判定設定TOMLファイルのパス（既定: turn_config.toml）",
    )
    parser.add_argument(
        "--turn-threshold",
        type=float,
        default=None,
        help="ターン終了候補の判定閾値を上書き指定する（0.0〜1.0）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.list_devices:
        list_audio_devices()
        return

    vad_cfg = VadConfig(
        backend=args.vad,
        threshold=args.vad_threshold,
        webrtc_mode=args.webrtc_mode,
        pre_roll_ms=args.pre_roll_ms,
        min_speech_ms=args.min_speech_ms,
        hangover_ms=args.hangover_ms,
        min_utterance_ms=args.min_utterance_ms,
        max_utterance_s=args.max_utterance_s,
    )

    if args.mode == "file":
        run_file_mode(args, vad_cfg)
        return

    if args.mode == "replay":
        run_replay_mode(args, vad_cfg)
        return

    model_name = args.model or MODELS[0]["name"]
    cfg = get_model_config(model_name)
    run_live_mode(args, cfg, vad_cfg)


if __name__ == "__main__":
    main()
