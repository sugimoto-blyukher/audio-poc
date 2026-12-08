import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16000
DEFAULT_SPEAKER_REPO = "onnx-community/wespeaker-voxceleb-resnet34-LM"
DEFAULT_SPEAKER_FILENAME = "onnx/model.onnx"


def _build_mel_filterbank(
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = 512,
    n_mels: int = 80,
    low_freq: float = 20.0,
    high_freq: float | None = None,
) -> np.ndarray:
    """Kaldi互換のメルフィルタバンク行列 (n_mels, n_fft // 2 + 1) を生成"""
    if high_freq is None:
        high_freq = sample_rate / 2.0

    def hz_to_mel(f: float) -> float:
        return 1127.0 * float(np.log(1.0 + f / 700.0))

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        return 700.0 * (np.exp(m / 1127.0) - 1.0)

    mel_points = np.linspace(hz_to_mel(low_freq), hz_to_mel(high_freq), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        up = (fft_freqs - left) / max(center - left, 1e-8)
        down = (right - fft_freqs) / max(right - center, 1e-8)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


_MEL_FB_80 = _build_mel_filterbank(SAMPLE_RATE, n_fft=512, n_mels=80)
_POVEY_WIN_400 = np.power(
    0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(400) / 399.0), 0.85
).astype(np.float32)
_HANN_WIN_1024 = np.hanning(1024).astype(np.float32)
_RFFT_FREQS_1024 = np.fft.rfftfreq(1024, d=1.0 / SAMPLE_RATE).astype(np.float32)


def compute_kaldi_fbank(audio: np.ndarray) -> np.ndarray:
    """16kHzモノラルfloat32波形から80次元Kaldi互換Log-Mel Fbank (T, 80) を抽出"""
    wav = np.asarray(audio, dtype=np.float32).reshape(-1) * 32768.0
    frame_len = 400  # 25ms @ 16kHz
    frame_shift = 160  # 10ms @ 16kHz
    n_fft = 512

    if wav.size < frame_len:
        wav = np.pad(wav, (0, frame_len - wav.size))

    n_frames = 1 + (wav.size - frame_len) // frame_shift
    idx = (
        np.arange(frame_len)[None, :]
        + (np.arange(n_frames) * frame_shift)[:, None]
    )
    frames = wav[idx].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] *= 0.03
    frames *= _POVEY_WIN_400[None, :]

    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    mel_energy = np.maximum(power @ _MEL_FB_80.T, np.finfo(np.float32).eps)
    log_mel = np.log(mel_energy)
    log_mel -= log_mel.mean(axis=0, keepdims=True)
    return log_mel.astype(np.float32)


@dataclass
class AcousticSignature:
    f0_hz: float  # 有声フレームの基本周波数(ピッチ)中央値 [Hz]
    centroid_hz: float  # スペクトル重心中央値 [Hz]
    voiced_frames: int


def extract_acoustic_signature(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    fmin: float = 65.0,
    fmax: float = 450.0,
) -> AcousticSignature:
    """YINアルゴリズムによる基本周波数(F0)とスペクトル重心を抽出"""
    wav = np.asarray(audio, dtype=np.float32).reshape(-1)
    frame_len = 1024  # 64ms @ 16kHz
    hop = 256  # 16ms @ 16kHz
    if wav.size < frame_len:
        wav = np.pad(wav, (0, frame_len - wav.size))

    n_frames = 1 + (wav.size - frame_len) // hop
    min_lag = max(2, int(sr / fmax))
    max_lag = min(frame_len // 2, int(sr / fmin))
    half = frame_len // 2
    lags = np.arange(1, half, dtype=np.float32)

    rms_all = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = wav[i * hop : i * hop + frame_len]
        rms_all[i] = float(np.sqrt(np.mean(seg * seg)))
    rms_thresh = max(0.01, float(np.percentile(rms_all, 40)) * 0.6)

    f0s: list[float] = []
    centroids: list[float] = []

    for i in range(n_frames):
        if rms_all[i] < rms_thresh:
            continue
        frame = wav[i * hop : i * hop + frame_len]
        frame = frame - float(frame.mean())

        # スペクトル重心
        mag = np.abs(np.fft.rfft(frame * _HANN_WIN_1024))
        mag_sum = float(mag.sum())
        if mag_sum > 1e-8:
            centroids.append(float(np.dot(_RFFT_FREQS_1024, mag) / mag_sum))

        # YIN 差分関数 (FFT自己相関)
        x = frame[:half]
        f_full = np.fft.rfft(frame, n=frame_len * 2)
        f_half = np.fft.rfft(x, n=frame_len * 2)
        acf = np.fft.irfft(f_full * np.conj(f_half))[:half]

        sq = frame * frame
        csum = np.empty(frame_len + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(sq, out=csum[1:])
        e0 = csum[half]
        e_tau = csum[half : half + half] - csum[:half]
        d = np.maximum(0.0, e0 + e_tau - 2.0 * acf)
        d[0] = 0.0

        # CMND (Cumulative Mean Normalized Difference)
        cmnd = np.ones(half, dtype=np.float64)
        running_sum = np.cumsum(d[1:])
        valid = running_sum > 1e-10
        cmnd[1:] = np.where(valid, d[1:] * lags / np.where(valid, running_sum, 1.0), 1.0)

        sub = cmnd[min_lag:max_lag]
        if sub.size == 0:
            continue

        tau: int | None = None
        below = np.where(sub < 0.15)[0]
        if below.size > 0:
            k = int(below[0]) + min_lag
            while k + 1 < max_lag and cmnd[k + 1] < cmnd[k]:
                k += 1
            tau = k
        else:
            k = int(np.argmin(sub)) + min_lag
            if cmnd[k] < 0.30:
                tau = k

        if tau is not None and 0 < tau < half - 1:
            y0, y1, y2 = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-10 else 0.0
            f0 = sr / max(1.0, tau + float(np.clip(delta, -0.5, 0.5)))
            if fmin <= f0 <= fmax:
                f0s.append(float(f0))

    return AcousticSignature(
        f0_hz=float(np.median(f0s)) if f0s else 0.0,
        centroid_hz=float(np.median(centroids)) if centroids else 0.0,
        voiced_frames=len(f0s),
    )


def f0_similarity(f0_a: float, f0_b: float, scale_semitones: float = 6.0) -> float:
    """2つの基本周波数(Hz)の近さを半音差ベースの類似度 [0, 1] として計算"""
    if f0_a <= 0.0 or f0_b <= 0.0:
        return 0.5
    semitones = 12.0 * abs(float(np.log2(f0_a / f0_b)))
    return float(np.exp(-((semitones / scale_semitones) ** 2)))


def hybrid_similarity(
    emb_a: np.ndarray,
    f0_a: float,
    emb_b: np.ndarray,
    f0_b: float,
    f0_weight: float = 0.20,
) -> float:
    """WeSpeaker埋め込みコサイン類似度と基本周波数(F0)類似度の加重合成"""
    emb_sim = float(np.dot(emb_a, emb_b))
    if f0_weight <= 0.0 or f0_a <= 0.0 or f0_b <= 0.0:
        return emb_sim
    pitch_sim = f0_similarity(f0_a, f0_b)
    return (1.0 - f0_weight) * emb_sim + f0_weight * pitch_sim


class SpeakerEmbedder:
    """WeSpeaker ResNet34-LM ONNX による話者埋め込み＋周波数特徴抽出器"""

    def __init__(
        self,
        repo_id: str = DEFAULT_SPEAKER_REPO,
        filename: str = DEFAULT_SPEAKER_FILENAME,
        num_threads: int = 2,
        model_path: str | None = None,
    ) -> None:
        import onnxruntime as ort

        self.repo_id = repo_id
        self.filename = filename
        if model_path is None:
            from huggingface_hub import hf_hub_download

            try:
                model_path = hf_hub_download(
                    repo_id=repo_id, filename=filename, local_files_only=True
                )
            except Exception:
                model_path = hf_hub_download(repo_id=repo_id, filename=filename)
        self.model_path = str(model_path)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = num_threads
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def extract(self, audio: np.ndarray) -> tuple[np.ndarray, AcousticSignature, float]:
        """L2正規化済み256次元埋め込み、周波数特徴(F0/重心)、処理時間(ms)を返す"""
        t0 = time.perf_counter()
        feats = compute_kaldi_fbank(audio)[None, :, :]
        emb = self.session.run([self.output_name], {self.input_name: feats})[0][0]
        norm = float(np.linalg.norm(emb))
        if norm > 1e-8:
            emb = emb / norm
        sig = extract_acoustic_signature(audio, SAMPLE_RATE)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return emb.astype(np.float32), sig, elapsed_ms

    def embed(self, audio: np.ndarray) -> tuple[np.ndarray, float]:
        emb, _, ms = self.extract(audio)
        return emb, ms


@dataclass
class SpeakerProfile:
    cluster_key: str
    label: str
    embedding: np.ndarray
    f0_values: list[float] = field(default_factory=list)
    centroid_values: list[float] = field(default_factory=list)
    count: int = 1
    first_seen_order: int = 0
    locked_label: bool = False  # 外部プロファイル読込済みなら順序入替しない

    @property
    def f0_hz(self) -> float:
        valid = [v for v in self.f0_values if v > 0.0]
        return float(np.median(valid)) if valid else 0.0

    @property
    def centroid_hz(self) -> float:
        valid = [v for v in self.centroid_values if v > 0.0]
        return float(np.median(valid)) if valid else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "f0_hz": round(self.f0_hz, 2),
            "centroid_hz": round(self.centroid_hz, 1),
            "count": self.count,
            "embedding": [round(float(x), 6) for x in self.embedding.tolist()],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], order: int) -> "SpeakerProfile":
        emb = np.asarray(data["embedding"], dtype=np.float32)
        norm = float(np.linalg.norm(emb))
        if norm > 1e-8:
            emb = emb / norm
        f0 = float(data.get("f0_hz", 0.0))
        centroid = float(data.get("centroid_hz", 0.0))
        return cls(
            cluster_key=f"enrolled_{order}",
            label=str(data["label"]),
            embedding=emb,
            f0_values=[f0] if f0 > 0 else [],
            centroid_values=[centroid] if centroid > 0 else [],
            count=max(1, int(data.get("count", 1))),
            first_seen_order=order,
            locked_label=True,
        )


def _sort_key_for_order(profile: SpeakerProfile, label_order: str) -> tuple[Any, ...]:
    f0 = profile.f0_hz
    c = profile.centroid_hz
    if label_order == "f0-asc":
        return (0 if f0 > 0 else 1, f0, c, profile.first_seen_order)
    if label_order == "f0-desc":
        return (0 if f0 > 0 else 1, -f0, -c, profile.first_seen_order)
    if label_order == "centroid-asc":
        return (0 if c > 0 else 1, c, f0, profile.first_seen_order)
    return (profile.first_seen_order,)


def assign_canonical_labels(
    profiles: list[SpeakerProfile],
    prefix: str = "person",
    label_order: str = "f0-asc",
) -> dict[str, str]:
    """周波数(F0/重心)順で一意に person1, person2, ... を割り当てる。戻り値は cluster_key -> label"""
    used_labels = {p.label for p in profiles if p.locked_label}
    unlocked = [p for p in profiles if not p.locked_label]
    unlocked.sort(key=lambda p: _sort_key_for_order(p, label_order))

    next_num = 1
    for p in unlocked:
        while f"{prefix}{next_num}" in used_labels:
            next_num += 1
        p.label = f"{prefix}{next_num}"
        used_labels.add(p.label)
        next_num += 1

    return {p.cluster_key: p.label for p in profiles}


def save_speaker_profiles(path: Path, profiles: list[SpeakerProfile]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(profiles, key=lambda p: p.label)
    payload = {
        "version": 1,
        "speakers": [p.to_dict() for p in ordered],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_speaker_profiles(path: Path) -> list[SpeakerProfile]:
    if not path.exists():
        raise FileNotFoundError(f"話者プロファイルが見つかりません: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        SpeakerProfile.from_dict(item, idx)
        for idx, item in enumerate(data.get("speakers", []))
    ]


@dataclass
class SpeakerAssignment:
    cluster_key: str
    speaker_id: str
    similarity: float
    f0_hz: float
    centroid_hz: float
    embed_ms: float
    embedding: np.ndarray
    relabelled: bool = False


class OnlineSpeakerTracker:
    """ライブ発話用のスケーラブル話者トラッカー（2人〜N人対応・周波数順一意ラベリング）"""

    def __init__(
        self,
        embedder: SpeakerEmbedder,
        similarity_threshold: float = 0.45,
        max_speakers: int | None = 2,
        speaker_prefix: str = "person",
        label_order: str = "f0-asc",
        f0_weight: float = 0.20,
        min_embed_duration_s: float = 0.6,
        initial_profiles: list[SpeakerProfile] | None = None,
    ) -> None:
        self.embedder = embedder
        self.similarity_threshold = similarity_threshold
        self.max_speakers = max_speakers  # None または 0 以下で無制限拡張
        self.speaker_prefix = speaker_prefix
        self.label_order = label_order
        self.f0_weight = f0_weight
        self.min_embed_duration_s = min_embed_duration_s
        self._profiles: list[SpeakerProfile] = list(initial_profiles or [])
        self._next_cluster_seq = len(self._profiles)
        self._last_cluster_key: str | None = None

    @property
    def profiles(self) -> list[SpeakerProfile]:
        return list(self._profiles)

    @property
    def speaker_names(self) -> list[str]:
        return [p.label for p in self._profiles]

    def current_label_map(self) -> dict[str, str]:
        return {p.cluster_key: p.label for p in self._profiles}

    def describe_speakers(self) -> str:
        ordered = sorted(self._profiles, key=lambda p: p.label)
        return ", ".join(
            f"{p.label} (F0={p.f0_hz:.0f}Hz)" if p.f0_hz > 0 else p.label
            for p in ordered
        )

    def _refresh_labels(self) -> bool:
        before = self.current_label_map()
        assign_canonical_labels(
            self._profiles,
            prefix=self.speaker_prefix,
            label_order=self.label_order,
        )
        return before != self.current_label_map()

    def _can_add_speaker(self) -> bool:
        if self.max_speakers is None or self.max_speakers <= 0:
            return True
        return len(self._profiles) < self.max_speakers

    def assign(self, audio: np.ndarray) -> SpeakerAssignment:
        duration_s = len(audio) / SAMPLE_RATE
        emb, sig, embed_ms = self.embedder.extract(audio)

        if not self._profiles:
            self._next_cluster_seq += 1
            ckey = f"c{self._next_cluster_seq}"
            prof = SpeakerProfile(
                cluster_key=ckey,
                label=f"{self.speaker_prefix}1",
                embedding=emb.copy(),
                f0_values=[sig.f0_hz] if sig.f0_hz > 0 else [],
                centroid_values=[sig.centroid_hz] if sig.centroid_hz > 0 else [],
                count=1,
                first_seen_order=0,
            )
            self._profiles.append(prof)
            self._refresh_labels()
            self._last_cluster_key = ckey
            return SpeakerAssignment(
                cluster_key=ckey,
                speaker_id=prof.label,
                similarity=1.0,
                f0_hz=sig.f0_hz,
                centroid_hz=sig.centroid_hz,
                embed_ms=embed_ms,
                embedding=emb,
                relabelled=False,
            )

        sims = [
            hybrid_similarity(emb, sig.f0_hz, p.embedding, p.f0_hz, self.f0_weight)
            for p in self._profiles
        ]
        best_idx = int(np.argmax(sims))
        best_sim = sims[best_idx]

        # 極短発話は誤分裂を防ぐため既存クラスタへ割り当て（重心は更新しない）
        if duration_s < self.min_embed_duration_s:
            if best_sim >= 0.25 or self._last_cluster_key is None:
                target = self._profiles[best_idx]
            else:
                target = next(
                    (p for p in self._profiles if p.cluster_key == self._last_cluster_key),
                    self._profiles[best_idx],
                )
            self._last_cluster_key = target.cluster_key
            return SpeakerAssignment(
                cluster_key=target.cluster_key,
                speaker_id=target.label,
                similarity=best_sim,
                f0_hz=sig.f0_hz,
                centroid_hz=sig.centroid_hz,
                embed_ms=embed_ms,
                embedding=emb,
                relabelled=False,
            )

        if best_sim >= self.similarity_threshold or not self._can_add_speaker():
            target = self._profiles[best_idx]
            cnt = min(target.count, 20)
            updated = (target.embedding * cnt + emb) / (cnt + 1)
            norm = float(np.linalg.norm(updated))
            if norm > 1e-8:
                updated = updated / norm
            target.embedding = updated.astype(np.float32)
            target.count += 1
            if sig.f0_hz > 0:
                target.f0_values.append(sig.f0_hz)
            if sig.centroid_hz > 0:
                target.centroid_values.append(sig.centroid_hz)
            relabelled = self._refresh_labels()
            self._last_cluster_key = target.cluster_key
            return SpeakerAssignment(
                cluster_key=target.cluster_key,
                speaker_id=target.label,
                similarity=best_sim,
                f0_hz=sig.f0_hz,
                centroid_hz=sig.centroid_hz,
                embed_ms=embed_ms,
                embedding=emb,
                relabelled=relabelled,
            )

        # 新規話者を追加（2人 -> 3人 -> N人へ自動スケール）
        self._next_cluster_seq += 1
        ckey = f"c{self._next_cluster_seq}"
        prof = SpeakerProfile(
            cluster_key=ckey,
            label="",
            embedding=emb.copy(),
            f0_values=[sig.f0_hz] if sig.f0_hz > 0 else [],
            centroid_values=[sig.centroid_hz] if sig.centroid_hz > 0 else [],
            count=1,
            first_seen_order=len(self._profiles),
        )
        self._profiles.append(prof)
        relabelled = self._refresh_labels()
        self._last_cluster_key = ckey
        return SpeakerAssignment(
            cluster_key=ckey,
            speaker_id=prof.label,
            similarity=best_sim,
            f0_hz=sig.f0_hz,
            centroid_hz=sig.centroid_hz,
            embed_ms=embed_ms,
            embedding=emb,
            relabelled=relabelled,
        )


def cluster_speakers_offline(
    embeddings: list[np.ndarray],
    signatures: list[AcousticSignature],
    similarity_threshold: float = 0.45,
    num_speakers: int | None = 2,
    max_speakers: int | None = None,
    speaker_prefix: str = "person",
    label_order: str = "f0-asc",
    f0_weight: float = 0.20,
    initial_profiles: list[SpeakerProfile] | None = None,
) -> tuple[list[str], list[SpeakerProfile]]:
    """
    オフライン平均連結法クラスタリング＋周波数順(F0/重心)による一意ラベリング。

    - num_speakers=2（デフォルト）: まず2人として確実に分離（実音声が1人しかいない極端な場合を除くため
      min_split_sim を設けず指定人数を優先。人数未知なら num_speakers=None / 0 で自動推定）
    - initial_profiles が渡された場合は既存プロファイルと照合し、新規話者のみ person{N} で拡張。
    """
    n = len(embeddings)
    if n == 0:
        return [], list(initial_profiles or [])

    # 既存プロファイルがある場合はオンライン照合ベースで一意に紐付け・拡張
    if initial_profiles:
        profiles = [
            SpeakerProfile(
                cluster_key=p.cluster_key,
                label=p.label,
                embedding=p.embedding.copy(),
                f0_values=list(p.f0_values),
                centroid_values=list(p.centroid_values),
                count=p.count,
                first_seen_order=p.first_seen_order,
                locked_label=True,
            )
            for p in initial_profiles
        ]
        # 既存に一致しない発話だけまとめてクラスタリングして新規話者(person3, person4...)を付与
        labels = [""] * n
        unmatched_indices: list[int] = []
        for i in range(n):
            sims = [
                hybrid_similarity(
                    embeddings[i], signatures[i].f0_hz, p.embedding, p.f0_hz, f0_weight
                )
                for p in profiles
            ]
            best_idx = int(np.argmax(sims))
            if sims[best_idx] >= similarity_threshold or (
                max_speakers is not None
                and max_speakers > 0
                and len(profiles) >= max_speakers
            ):
                labels[i] = profiles[best_idx].label
            else:
                unmatched_indices.append(i)

        if unmatched_indices:
            rem_max = (
                max(1, max_speakers - len(profiles))
                if (max_speakers is not None and max_speakers > 0)
                else None
            )
            rem_num = (
                max(1, num_speakers - len(profiles))
                if (num_speakers is not None and num_speakers > len(profiles))
                else None
            )
            sub_labels, sub_profiles = cluster_speakers_offline(
                embeddings=[embeddings[i] for i in unmatched_indices],
                signatures=[signatures[i] for i in unmatched_indices],
                similarity_threshold=similarity_threshold,
                num_speakers=rem_num,
                max_speakers=rem_max,
                speaker_prefix=speaker_prefix,
                label_order=label_order,
                f0_weight=f0_weight,
                initial_profiles=None,
            )
            all_profiles = profiles + sub_profiles
            cmap = assign_canonical_labels(
                all_profiles, prefix=speaker_prefix, label_order=label_order
            )
            # sub_profiles の新ラベルを割り当て
            old_to_new = {
                old_lbl: cmap[sp.cluster_key]
                for old_lbl, sp in zip(
                    [f"{speaker_prefix}{k}" for k in range(1, len(sub_profiles) + 1)],
                    sub_profiles,
                )
            }
            for orig_i, sl in zip(unmatched_indices, sub_labels):
                labels[orig_i] = old_to_new.get(sl, sl)
            return labels, all_profiles

        return labels, profiles

    # ペアワイズ ハイブリッド類似度行列を構築
    sim_matrix = np.ones((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            s = hybrid_similarity(
                embeddings[i],
                signatures[i].f0_hz,
                embeddings[j],
                signatures[j].f0_hz,
                f0_weight,
            )
            sim_matrix[i, j] = s
            sim_matrix[j, i] = s

    target_k = num_speakers if (num_speakers is not None and num_speakers > 0) else None
    cap_k = max_speakers if (max_speakers is not None and max_speakers > 0) else None

    clusters: list[list[int]] = [[i] for i in range(n)]
    while len(clusters) > 1:
        if target_k is not None and len(clusters) <= target_k:
            break

        best_pair: tuple[int, int] | None = None
        best_sim = -2.0
        for i in range(len(clusters)):
            ci = clusters[i]
            for j in range(i + 1, len(clusters)):
                cj = clusters[j]
                avg_sim = float(sim_matrix[np.ix_(ci, cj)].mean())
                if avg_sim > best_sim:
                    best_sim = avg_sim
                    best_pair = (i, j)

        if best_pair is None:
            break

        # target_k 未指定時はしきい値で停止（ただし max_speakers を超えている間はマージ続行）
        if target_k is None:
            over_cap = cap_k is not None and len(clusters) > cap_k
            if best_sim < similarity_threshold and not over_cap:
                break

        i, j = best_pair
        clusters[i] = clusters[i] + clusters[j]
        clusters.pop(j)

    # 各クラスタのプロファイル（代表埋め込み＋F0中央値＋スペクトル重心）を作成
    profiles: list[SpeakerProfile] = []
    for idx, members in enumerate(clusters):
        mean_emb = np.mean([embeddings[m] for m in members], axis=0).astype(np.float32)
        norm = float(np.linalg.norm(mean_emb))
        if norm > 1e-8:
            mean_emb = mean_emb / norm
        f0_vals = [signatures[m].f0_hz for m in members if signatures[m].f0_hz > 0]
        c_vals = [
            signatures[m].centroid_hz for m in members if signatures[m].centroid_hz > 0
        ]
        profiles.append(
            SpeakerProfile(
                cluster_key=f"c{idx + 1}",
                label="",
                embedding=mean_emb,
                f0_values=f0_vals,
                centroid_values=c_vals,
                count=len(members),
                first_seen_order=min(members),
            )
        )

    # 周波数（F0昇順 → 重心昇順）で person1, person2, ... を一意に決定
    cmap = assign_canonical_labels(
        profiles, prefix=speaker_prefix, label_order=label_order
    )
    labels = [""] * n
    for prof, members in zip(profiles, clusters):
        lbl = cmap[prof.cluster_key]
        for m in members:
            labels[m] = lbl

    profiles.sort(key=lambda p: p.label)
    return labels, profiles


def format_timestamp(seconds: float) -> str:
    total_ms = int(round(max(0.0, seconds) * 1000))
    minutes, rem_ms = divmod(total_ms, 60_000)
    secs = rem_ms / 1000.0
    return f"{minutes:02d}:{secs:05.2f}"
