import argparse
import csv
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
import soundfile as sf

from asr_core import (
    MODELS,
    PeakMemoryMonitor,
    build_runner,
    normalize_ja,
    safe_cer,
    sync_cuda_if_needed,
    warmup_runner,
    write_csv,
)


def run_single_model(
    cfg: dict[str, Any], entries: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """独立プロセス内で1モデル分のロード・ウォームアップ・推論を実行"""
    model_name = cfg["name"]
    device = cfg.get("device", "cpu")
    print(f"\n[{model_name}] モデルをロード中...")

    t0 = time.perf_counter()
    with PeakMemoryMonitor() as load_mem:
        runner = build_runner(cfg)
    load_s = time.perf_counter() - t0
    model_peak_rss_mb = load_mem.peak_rss_mb

    warmup_runner(runner, device)

    details: list[dict[str, Any]] = []
    valid_refs: list[str] = []
    valid_hyps: list[str] = []
    rtfs: list[float] = []

    for idx, item in enumerate(entries, start=1):
        audio_path = item["audio_path"]
        duration_s = item["duration_s"]
        ref_raw = item["reference"]

        sync_cuda_if_needed(device)
        with PeakMemoryMonitor() as infer_mem:
            start = time.perf_counter()
            hyp_raw = runner.transcribe(audio_path)
            sync_cuda_if_needed(device)
            infer_s = time.perf_counter() - start

        rtf = infer_s / duration_s if duration_s > 0 else 0.0
        ref_norm = normalize_ja(ref_raw)
        hyp_norm = normalize_ja(hyp_raw)
        cer = safe_cer(ref_norm, hyp_norm)

        if ref_norm:
            valid_refs.append(ref_norm)
            valid_hyps.append(hyp_norm)
        rtfs.append(rtf)
        model_peak_rss_mb = max(model_peak_rss_mb, infer_mem.peak_rss_mb)

        details.append(
            {
                "model": model_name,
                "id": item["id"],
                "duration_s": round(duration_s, 3),
                "inference_s": round(infer_s, 4),
                "rtf": round(rtf, 4),
                "cer": round(cer, 4),
                "peak_rss_mb": round(infer_mem.peak_rss_mb, 1),
                "reference_raw": ref_raw,
                "hypothesis_raw": hyp_raw,
                "reference_norm": ref_norm,
                "hypothesis_norm": hyp_norm,
            }
        )
        print(
            f"  ({idx}/{len(entries)}) {item['id']} | "
            f"RTF={rtf:.3f} | CER={cer:.3f} | RSS={infer_mem.peak_rss_mb:.0f}MB"
        )

    total_audio_s = sum(d["duration_s"] for d in details)
    total_infer_s = sum(d["inference_s"] for d in details)
    micro_cer = float(jiwer.cer(valid_refs, valid_hyps)) if valid_refs else 0.0

    summary = {
        "model": model_name,
        "backend": cfg["backend"],
        "device": device,
        "num_utterances": len(details),
        "load_s": round(load_s, 3),
        "micro_cer": round(micro_cer, 4),
        "total_rtf": round(total_infer_s / total_audio_s, 4) if total_audio_s > 0 else 0.0,
        "median_rtf": round(float(np.median(rtfs)), 4) if rtfs else 0.0,
        "p95_rtf": round(float(np.percentile(rtfs, 95)), 4) if rtfs else 0.0,
        "peak_rss_mb": round(model_peak_rss_mb, 1),
    }
    return details, summary


def load_manifest(manifest_path: Path) -> list[dict[str, Any]]:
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
            duration_s = sf.info(str(audio_path)).duration
            entries.append(
                {
                    "id": row["id"],
                    "audio_path": str(audio_path),
                    "reference": row["reference"],
                    "duration_s": duration_s,
                }
            )
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description="ASRモデル比較ベンチマーク")
    parser.add_argument("--manifest", type=Path, default=Path("manifest.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    entries = load_manifest(args.manifest)
    if not entries:
        raise SystemExit("manifest.csv にデータがありません。")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_details: list[dict[str, Any]] = []
    all_summaries: list[dict[str, Any]] = []

    ctx = mp.get_context("spawn")
    for cfg in MODELS:
        # 1モデルごとに新規プロセスを起動し、終了時にメモリを完全解放する
        with ctx.Pool(processes=1) as pool:
            details, summary = pool.apply(run_single_model, (cfg, entries))
        all_details.extend(details)
        all_summaries.append(summary)

    details_path = args.out_dir / "benchmark_details.csv"
    summary_path = args.out_dir / "benchmark_summary.csv"
    write_csv(details_path, all_details)
    write_csv(summary_path, all_summaries)

    print("\n=== サマリー ===")
    for s in all_summaries:
        print(
            f"{s['model']:30} | CER={s['micro_cer']:.4f} | "
            f"Total RTF={s['total_rtf']:.3f} (p95={s['p95_rtf']:.3f}) | "
            f"Peak RSS={s['peak_rss_mb']:.1f}MB | Load={s['load_s']:.2f}s"
        )
    print(f"\n出力完了: {summary_path}, {details_path}")


if __name__ == "__main__":
    main()
