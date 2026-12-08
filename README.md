# audio-poc

リアルタイム音声入力・話者区別（Speaker Diarization）・複数 ASR モデル比較を行うための検証用ツール群です。  
Hugging Face トークンやシステム版 `ffmpeg` なしで、ローカル CPU 環境でも動作します。

## ファイル構成

| ファイル | 役割 |
| --- | --- |
| `realtime_benchmark.py` | リアルタイム音声入力・話者区別付き文字起こし・会話ファイル比較・セッション再現比較 CLI |
| `benchmark.py` | `manifest.csv` を使ったオフライン ASR モデル比較ベンチマーク CLI |
| `asr_core.py` | ASR ランナー共通基盤（`faster-whisper` / `openai-whisper` / `transformers`）、CER・メモリ計測 |
| `diarizer.py` | WeSpeaker ONNX（話者埋め込み）＋基本周波数 F0（YIN）・スペクトル重心による話者識別 |
| `main.py` | WebRTC VAD と Silero VAD のリアルタイム推論比較スクリプト |
| `turn_taking/` | SudachiPy 形態素解析に基づくターンテイキング検知・分類・集計・レポート出力パッケージ |
| `turn_config.toml` | ターンテイキング判定の閾値・重み・ウィンドウ・出力設定ファイル |
| `tests/` | 形態素解析・特徴分類・スコアリング・集計・CLI 回帰の `pytest` テスト群 |
| `prompts.csv` | プロンプト読み上げモード用の日本語サンプル台本 |
| `manifest.csv` | `benchmark.py` / `replay` モード用のサンプルマニフェスト |

---

## セットアップ

[uv](https://docs.astral.sh/uv/) を使用して依存関係を同期します（Python 3.13 以上）。

```bash
uv sync
```

初回実行時のみ、Whisper モデルおよび話者埋め込みモデル（WeSpeaker ResNet34-LM ONNX・約 26.5MB、トークン不要）が Hugging Face から自動ダウンロード・キャッシュされます。

### マイクデバイスの確認

```bash
uv run python realtime_benchmark.py --list-devices
```

特定のマイクを使いたい場合は、表示された番号を `--device <ID>` で指定します。

---

## 1. リアルタイム会話文字起こし＆話者ラベル記録（`realtime_benchmark.py`）

### 基本的な使い方（2 人会話・リアルタイム記録）

デフォルトでは **2 人会話（`--num-speakers 2`）**、**話者ラベル `person1`, `person2`**、**基本周波数 F0 の昇順（低い声＝`person1`、高い声＝`person2`）** で一意にラベリングされます。

```bash
# リアルタイムに話者区別しながら文字起こし＆記録（q または Ctrl+C で終了）
uv run python realtime_benchmark.py --mode free --transcript-out conversation.txt

# 60秒間だけ自動録音して終了する場合
uv run python realtime_benchmark.py --mode free --duration 60 --transcript-out conversation.txt
```

発話が確定するたびに `results/realtime/<日時>/` 配下の以下 3 ファイルへ即座に記録されます：

- `conversation.txt`: タイムスタンプ・話者・F0・文字起こしテキスト
- `conversation.jsonl`: 1 発話 1 JSON の構造化ログ
- `conversation.csv`: 表計算ソフト向けログ

```text
[2026-12-07 18:55:15 | 00:00.35 - 00:01.89] person2 (F0=282Hz): おはようございます
[2026-12-07 18:55:15 | 00:06.18 - 00:07.65] person1 (F0=145Hz): おはようございます。会議を始めましょう。
```

### 3 人以上へのスケーラブル拡張＆話者ラベルの引き継ぎ

人数を増やす場合や人数が未定の場合は `--num-speakers` を変更するだけです。

```bash
# 3人会話として実行
uv run python realtime_benchmark.py --mode free --num-speakers 3

# 人数を自動推定（上限なし / 必要なら --max-speakers 5 で上限指定）
uv run python realtime_benchmark.py --mode free --num-speakers auto
```

セッション終了時に `speaker_profiles.json` が自動保存されます。次回 `--speaker-profiles` で読み込むと、**1 発話目から同じ人が同じ `person1` / `person2` になり、新しい話者が加わると自動で `person3`, `person4` へ拡張**されます。

```bash
uv run python realtime_benchmark.py --mode free \
  --speaker-profiles results/realtime/<session_id>/speaker_profiles.json \
  --num-speakers auto
```

### プロンプト読み上げモード（精度 CER ＋ リアルタイム遅延を同時計測）

画面に表示される台本（`prompts.csv`）を読み上げて、CER と E2E 遅延をリアルタイム計測します。

```bash
# Silero VAD 自動切り出し（実行中: [r] やり直し / [s] スキップ / [q] 終了）
uv run python realtime_benchmark.py --mode prompt --model faster-whisper-small-int8

# 雑音が多い環境向け：Enter キーで録音開始・終了する手動モード（PTT）
uv run python realtime_benchmark.py --mode prompt --trigger ptt --model faster-whisper-small-int8
```

---

## 2. 話者区別付きでの複数 ASR モデル比較

### ライブ録音したセッションを全モデルで再現比較（`--mode replay`）

ライブ録音で自動保存されたセッション（同一音声・同一話者ラベル）を使って、複数 ASR モデルを公平に比較します。

```bash
# 1x リアルタイム再生ペースで再現比較（キュー滞留・E2E 遅延も再現）
uv run python realtime_benchmark.py --mode replay \
  --session results/realtime/<session_id> \
  --models all

# 話者ラベルをオフライン階層クラスタリングで振り直して比較
uv run python realtime_benchmark.py --mode replay \
  --session results/realtime/<session_id> \
  --models all \
  --rediarize
```

### 録音済みの会話ファイル 1 本から直接比較（`--mode file`）

WAV / MP3 / M4A などの会話ファイルを渡すと、VAD 分割 → 話者区別 → 複数モデル文字起こし → 横並び比較レポート生成まで一括実行します。

```bash
# サンプル2話者会話ファイルで全モデル比較
uv run python realtime_benchmark.py --mode file \
  --audio audio/conversation_sample.wav \
  --models all

# 特定モデルのみ指定する場合（カンマ区切り）
uv run python realtime_benchmark.py --mode file \
  --audio audio/conversation_sample.wav \
  --models faster-whisper-small-int8,faster-whisper-medium-int8
```

---

## 3. オフライン ASR ベンチマーク（`benchmark.py`）

`manifest.csv` に記載した音声ファイル群に対して、独立プロセスごとに各モデルを計測します。

```bash
uv run python benchmark.py

# マニフェストや出力先を指定する場合
uv run python benchmark.py --manifest manifest.csv --out-dir results
```

出力ファイル：
- `results/benchmark_summary.csv`: モデルごとの CER・RTF（Total / Median / p95）・Peak RSS・ロード時間
- `results/benchmark_details.csv`: 発話ごとの推論結果・正規化前後テキスト

### 比較モデルの追加・変更

`asr_core.py` の `MODELS` リストを編集することで、比較対象モデルを追加・切り替えできます（`faster-whisper` / `openai-whisper` / Hugging Face `transformers` 対応）。

---

## 4. VAD 単体比較（`main.py`）

マイク入力に対して WebRTC VAD と Silero VAD の判定結果・推論時間（ms）をリアルタイム表示し、`result.csv` に記録します。

```bash
uv run python main.py
```

---

## 5. ターンテイキング検知・計測（`--turn-analysis`）

SudachiPy（`SudachiDict-core`）を用いた日本語形態素解析により、発話末尾の言語的特徴（体言止め・動詞/形容詞/助動詞の終止形・丁寧表現・終助詞・疑問表現・継続表現・相づち・フィラー）を抽出し、ターン終了候補と話者交替を定量計測できます。`--turn-analysis` を指定しない場合は従来通り動作します。

### 会話ファイル（MP3 / WAV / M4A）からの解析

```bash
uv run python realtime_benchmark.py \
  --mode file \
  --audio audio/conversation_sample.wav \
  --models faster-whisper-small-int8 \
  --num-speakers 2 \
  --turn-analysis
```

### リアルタイム音声入力での解析

```bash
uv run python realtime_benchmark.py \
  --mode free \
  --model faster-whisper-small-int8 \
  --num-speakers 2 \
  --turn-analysis

# 60秒間の実験
uv run python realtime_benchmark.py \
  --mode free \
  --duration 60 \
  --num-speakers 2 \
  --turn-analysis
```

### 設定変更とテスト実行

判定閾値や特徴ごとの重みは `turn_config.toml` で変更できます。CLI から一時的に上書きすることも可能です。

```bash
# カスタム設定ファイル・閾値上書きを指定
uv run python realtime_benchmark.py \
  --mode file \
  --audio audio/conversation_sample.wav \
  --models faster-whisper-small-int8 \
  --turn-analysis \
  --turn-config turn_config.toml \
  --turn-threshold 0.70

# テスト実行
uv run pytest -v
```

---

## 出力ファイル一覧（`results/realtime/<session_id>/`）

| ファイル | 内容 |
| --- | --- |
| `conversation.txt` | 話者・時刻・F0 付き会話ログ（ライブ中はリアルタイム更新） |
| `conversation.jsonl` / `conversation.csv` | 会話ログの JSONL / CSV 版 |
| `comparison.md` / `comparison.csv` | 話者別・モデル別の横並び文字起こし比較レポート |
| `transcript_<model>.txt` | モデルごとのタイムスタンプ・話者付き書き起こし |
| `realtime_summary.csv` / `realtime_details.csv` | E2E 遅延・VAD 遅延・キュー待機・RTF・CER・Peak RSS の集計・詳細 |
| `manifest.csv` / `audio/*.wav` | 発話単位に分割された音声とマニフェスト（`benchmark.py` / `replay` で再利用可） |
| `speaker_profiles.json` | 検出された各 `personK` の話者埋め込み・F0・スペクトル重心プロファイル |
| `session_meta.json` | 実行時のモデル・VAD・話者分離設定と環境メタデータ |
| `turn_events.jsonl` / `turn_events.csv` | `--turn-analysis` 時：発話ごとの形態素末尾特徴・スコア・候補判定・話者交替・遅延ログ |
| `turn_summary.csv` | `--turn-analysis` 時：モデルごとの候補数・候補率・話者交替数（相づち含む/除外）・遅延集計 |
| `turn_feature_summary.csv` | `--turn-analysis` 時：特徴別の検出回数およびウィンドウ内話者交替数 |
| `turn_report.md` | `--turn-analysis` 時：ターンテイキング解析サマリーの Markdown レポート |
| `turn_config_used.toml` | `--turn-analysis` 時：実行に適用された設定ファイルのスナップショット |

---

## よく使うチューニングオプション

| オプション | 既定値 | 調整の目安 |
| --- | --- | --- |
| `--num-speakers` | `2` | `3`, `4` などの人数指定、または `auto` で自動推定 |
| `--speaker-threshold` | `0.45` | 同一人物が別人に分かれるなら下げる（例: `0.38`）、別人が混ざるなら上げる（例: `0.55`） |
| `--label-order` | `f0-asc` | `f0-asc`（低音→高音順）、`f0-desc`（高音→低音順）、`centroid-asc`、`first-seen` |
| `--speaker-prefix` | `person` | 話者ラベルの接頭辞（例: `speaker` → `speaker1`, `speaker2`） |
| `--no-diarize` | 有効 | 話者分離をオフにしたい場合に指定 |
| `--vad` | `silero` | `silero`（高精度 ONNX）または `webrtc`（超軽量） |
| `--vad-threshold` | `0.5` | 声を拾いにくいなら下げる（例: `0.35`）、雑音で誤反応するなら上げる（例: `0.65`） |
| `--hangover-ms` | `600` | 発話終端の無音待ち時間。短くすると低遅延、長くすると文中で途切れにくい |
| `--turn-analysis` | 無効 | ターンテイキング検知・計測機能を有効化 |
| `--turn-config` | `turn_config.toml` | ターンテイキング判定設定 TOML ファイルのパス |
| `--turn-threshold` | 設定ファイル値 (`0.60`) | ターン終了候補判定スコアの閾値上書き（`0.0`〜`1.0`） |

## 統合ベンチマーク

Python 3.13 と uv を使い、リポジトリのルートで実行します。設定例と評価指標の定義は [docs/benchmark.md](docs/benchmark.md) にあります。

```bash
uv sync
uv run python -m benchmark_lab plan --config configs/experiments/full_comparison.toml
uv run python -m benchmark_lab run --config configs/experiments/asr_comparison.toml
uv run python -m benchmark_lab run --config configs/experiments/vad_comparison.toml
uv run python -m benchmark_lab run --config configs/experiments/realtime.toml
```

ASR 比較は6構成に同じ発話区間と話者割り当てを渡します。実用性能を見るときは faster-whisper INT8 と OpenAI Whisper FP32 を、推論エンジンの差を見るときは両者の FP32 を選択します。初回の動作確認では設定の `repetitions` を `1` にしてください。既定値は3です。初回にはモデルを取得します。

データセット CSV は `sample_id,audio_path,language,num_speakers,scenario,reference_path` を使います。`sample_id` と `audio_path` が必須です。WAV、MP3、M4A を読み込みます。相対パスは設定ファイルやマニフェストのディレクトリから解決し、そこに存在しない場合は作業ディレクトリから解決します。`reference_path` には同じ `sample_id` と、`start_s`、`end_s`、任意の `text`、`speaker_id`、`features`、`turn_candidate` を含む `segments` 配列を持つ JSON を指定します。同梱サンプルの精度指標は N/A になります。DER は重複区間を除外し、除外した時間を保存します。

結果は `results/benchmark_lab/<run_id>/` に保存します。リアルタイム再現では音声フレームを実時間で投入し、発話終了から結果確定までの時間を記録します。マイク音声は WAV に録音し、マニフェストに登録すると同じ方法で再生できます。

```bash
uv run python -m benchmark_lab record --seconds 30 --output audio/local_session.wav
uv run python -m benchmark_lab list
uv run python -m benchmark_lab show --run-id RUN_ID
uv run python -m benchmark_lab cancel --run-id RUN_ID
uv run python -m benchmark_lab run --resume --run-id RUN_ID
uv run python -m benchmark_lab import-legacy --path results/realtime/file_20261207_230428
```

再開時は元の設定ファイル、マニフェスト、音声、正解データのハッシュを照合し、完了済みのケースを再利用します。結果保存先を変える場合は、サブコマンドの前に `--results PATH` を指定します。

```bash
uv run --group dashboard streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Experiment Manager で計画を確認してから「実験を開始」を押すと、CLI が別プロセスで実行されます。Turn-taking 画面は保存済みの言語特徴から閾値と重みを再評価し、別の JSON として保存できます。環境変数 `BENCHMARK_LAB_RESULTS` でダッシュボードの結果読み込み先を指定できます。
