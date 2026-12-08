import csv
import os
import re
import threading
import time
import unicodedata
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
import psutil

# ==========================================
# 比較対象のモデル設定
# ==========================================
MODELS: list[dict[str, Any]] = [
    {
        "name": "faster-whisper-small-int8",
        "backend": "faster-whisper",
        "model_id": "small",
        "device": "cpu",
        "compute_type": "int8",
        "cpu_threads": 4,
        "language": "ja",
        "beam_size": 5,
        "vad_filter": False,
    },
    {
        "name": "faster-whisper-medium-int8",
        "backend": "faster-whisper",
        "model_id": "medium",
        "device": "cpu",
        "compute_type": "int8",
        "cpu_threads": 4,
        "language": "ja",
        "beam_size": 5,
        "vad_filter": False,
    },
    # --- 別バックエンドを比較する場合はコメント解除 ---
    # {
    #     "name": "openai-whisper-small",
    #     "backend": "openai-whisper",
    #     "model_id": "small",
    #     "device": "cpu",
    #     "language": "ja",
    #     "beam_size": 5,
    # },
    # {
    #     "name": "kotoba-whisper-v2.0",
    #     "backend": "transformers",
    #     "model_id": "kotoba-tech/kotoba-whisper-v2.0",
    #     "device": "cpu",  # GPU環境なら "cuda:0"
    #     "language": "ja",
    # },
]

# 日本語テキスト正規化（長音符「ー」は残し、句読点・空白・括弧類を除去）
PUNCT_RE = re.compile(r"[\s、。，．・！？!?,.:;「」『』（）()\[\]【】\"'’‘\-―‐～~…]+")


def get_model_config(name: str) -> dict[str, Any]:
    for cfg in MODELS:
        if cfg["name"] == name:
            return cfg
    available = ", ".join(cfg["name"] for cfg in MODELS)
    raise ValueError(f"Unknown model '{name}'. Available models: {available}")


def normalize_ja(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return PUNCT_RE.sub("", text)


def safe_cer(ref_norm: str, hyp_norm: str) -> float:
    if not ref_norm:
        return 0.0 if not hyp_norm else 1.0
    return float(jiwer.cer(ref_norm, hyp_norm))


class PeakMemoryMonitor:
    """C++ライブラリ確保分も含めたプロセス実メモリ(RSS)のピーク値を監視"""

    def __init__(self, interval_s: float = 0.02) -> None:
        self.interval_s = interval_s
        self.process = psutil.Process(os.getpid())
        self.peak_rss_bytes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll(self) -> None:
        while not self._stop.is_set():
            rss = self.process.memory_info().rss
            if rss > self.peak_rss_bytes:
                self.peak_rss_bytes = rss
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "PeakMemoryMonitor":
        self.peak_rss_bytes = self.process.memory_info().rss
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        rss = self.process.memory_info().rss
        if rss > self.peak_rss_bytes:
            self.peak_rss_bytes = rss

    @property
    def peak_rss_mb(self) -> float:
        return self.peak_rss_bytes / (1024 * 1024)


def load_audio_16k_mono(audio_path: str) -> np.ndarray:
    """ffmpeg不要・PyAV 19対応で音声を16kHzモノラルfloat32配列として読み込む"""
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks: list[np.ndarray] = []
    with av.open(audio_path, mode="r") as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


# ==========================================
# モデルラッパー（新しいエンジンはここに追加）
# ==========================================
class ASRRunner(ABC):
    @abstractmethod
    def transcribe_array(self, audio: np.ndarray) -> str:
        """16kHzモノラルfloat32波形を直接文字起こしする"""
        raise NotImplementedError

    def transcribe(self, audio_path: str) -> str:
        audio = load_audio_16k_mono(audio_path)
        return self.transcribe_array(audio)

    def warmup(self) -> None:
        self.transcribe_array(np.zeros(16000, dtype=np.float32))


class FasterWhisperRunner(ASRRunner):
    def __init__(self, cfg: dict[str, Any]) -> None:
        from faster_whisper import WhisperModel

        self.language = cfg.get("language", "ja")
        self.beam_size = cfg.get("beam_size", 5)
        self.vad_filter = cfg.get("vad_filter", False)
        self.decode_options = {
            key: cfg[key] for key in ("task", "temperature", "condition_on_previous_text")
            if key in cfg
        }
        self.model = WhisperModel(
            cfg["model_id"],
            device=cfg.get("device", "cpu"),
            compute_type=cfg.get("compute_type", "int8"),
            cpu_threads=cfg.get("cpu_threads", 0),
        )

    def transcribe_array(self, audio: np.ndarray) -> str:
        segments, _ = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=self.beam_size,
            vad_filter=self.vad_filter,
            **self.decode_options,
        )
        # ジェネレータを展開し切るまでが推論時間
        return "".join(seg.text for seg in segments).strip()

    def warmup(self) -> None:
        # 無音で温度フォールバック再試行が走らないよう最小デコードでウォームアップ
        segments, _ = self.model.transcribe(
            np.zeros(16000, dtype=np.float32),
            language=self.language,
            beam_size=1,
            temperature=0.0,
            max_new_tokens=1,
            vad_filter=False,
        )
        for _ in segments:
            pass


class OpenAIWhisperRunner(ASRRunner):
    def __init__(self, cfg: dict[str, Any]) -> None:
        import whisper

        self.device = cfg.get("device", "cpu")
        self.language = cfg.get("language", "ja")
        self.beam_size = cfg.get("beam_size", 5)
        if "cpu_threads" in cfg:
            import torch

            torch.set_num_threads(cfg["cpu_threads"])
        if cfg.get("vad_filter"):
            raise ValueError("OpenAI Whisper does not support vad_filter")
        self.fp16 = cfg.get("compute_type", "float16" if self.device.startswith("cuda")
                            else "float32") == "float16"
        self.decode_options = {
            key: cfg[key] for key in ("task", "temperature", "condition_on_previous_text")
            if key in cfg
        }
        self.model = whisper.load_model(cfg["model_id"], device=self.device)

    def transcribe_array(self, audio: np.ndarray) -> str:
        result = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=self.beam_size,
            fp16=self.fp16,
            **self.decode_options,
        )
        return str(result["text"]).strip()


class HFTransformersRunner(ASRRunner):
    def __init__(self, cfg: dict[str, Any]) -> None:
        import torch
        from transformers import pipeline

        device = cfg.get("device", "cpu")
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.language = cfg.get("language", "ja")
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=cfg["model_id"],
            device=device,
            dtype=dtype,
        )

    def transcribe_array(self, audio: np.ndarray) -> str:
        out = self.pipe(
            {"array": audio, "sampling_rate": 16000},
            generate_kwargs={"language": self.language, "task": "transcribe"},
        )
        return str(out["text"]).strip()


def build_runner(cfg: dict[str, Any]) -> ASRRunner:
    backend = cfg["backend"]
    if backend == "faster-whisper":
        return FasterWhisperRunner(cfg)
    if backend == "openai-whisper":
        return OpenAIWhisperRunner(cfg)
    if backend == "transformers":
        return HFTransformersRunner(cfg)
    raise ValueError(f"Unknown backend: {backend}")


def sync_cuda_if_needed(device: str) -> None:
    if device.startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:
            pass


def warmup_runner(runner: ASRRunner, device: str) -> float:
    """1秒間の無音波形を使って初回推論の初期化コストを除外"""
    t0 = time.perf_counter()
    runner.warmup()
    sync_cuda_if_needed(device)
    return time.perf_counter() - t0


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
