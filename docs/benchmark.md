# audio-poc 統合ベンチマーク基盤・分析ダッシュボード実装手順書

## 1. 開発目的

既存のaudio-pocを拡張し、音声処理に関する複数のライブラリ、モデル、アルゴリズム、パラメータを統一された条件で比較できる実験基盤を構築する。

また、実験の実行、結果の比較、音声区間の可視化、文字起こし結果の確認、言語的特徴の分析をWebブラウザ上のダッシュボードから行えるようにする。

本システムは技術検証を目的とする。P2HACKS本体への組み込みは行わない。

## 2. 基本設計方針

以下の原則を厳守すること。

- 厳密なモジュラー性
- 単一責任の原則（SRP）
- 関心の分離（SoC）
- 依存性逆転の原則（DIP）
- インターフェースと実装の分離
- 実験条件の再現可能性
- 評価指標の一貫性
- 既存機能との後方互換性
- UIと実験処理の完全な分離
- 実験結果の永続化
- 実験処理の独立性

既存ファイルの安易な全面書き換えを禁止する。

既存処理を共通化する必要がある場合は、既存インターフェースを維持した上で段階的に抽出すること。

## 3. 使用技術

| 分類 | 技術 |
|---|---|
| 言語 | Python 3.13 |
| パッケージ管理 | uv |
| UI | Streamlit |
| グラフ描画 | Plotly |
| データ処理 | NumPy / pandas |
| 設定管理 | TOML |
| データモデル | dataclasses / Enum / Protocol |
| 実験プロセス管理 | multiprocessing / subprocess |
| 音声認識 | faster-whisper / OpenAI Whisper |
| VAD | WebRTC VAD / Silero VAD |
| 話者識別 | 既存のWeSpeaker ONNX実装 |
| 形態素解析 | SudachiPy |
| 性能計測 | time / psutil |
| 認識精度計測 | jiwer |
| テスト | pytest |

UIのための追加ライブラリは独立した依存関係グループとして管理する。

```bash
uv add --group dashboard streamlit plotly
```

既存の依存関係を削除しない。

## 4. システムアーキテクチャ

```mermaid
flowchart TD
    CLI[CLI]
    UI[Streamlit Dashboard]

    CLI --> APP
    UI --> APP

    subgraph Application
        APP[Experiment Service]
        ORCH[Experiment Orchestrator]
        MATRIX[Experiment Matrix]
        JOB[Job Manager]

        APP --> ORCH
        APP --> MATRIX
        APP --> JOB
    end

    subgraph Domain
        DOMAIN[Experiment Models]
        CONTRACT[Protocols]
        METRIC[Metric Definitions]
    end

    subgraph Execution
        INPUT[Audio Loader]
        VAD[VAD Adapter]
        DIAR[Diarization Adapter]
        ASR[ASR Adapter]
        TURN[Turn-taking Adapter]
        WORKER[Isolated Worker]
    end

    ORCH --> DOMAIN
    ORCH --> CONTRACT
    ORCH --> WORKER

    WORKER --> INPUT
    WORKER --> VAD
    WORKER --> DIAR
    WORKER --> ASR
    WORKER --> TURN

    subgraph Evaluation
        PERF[Performance Evaluator]
        ACC[Accuracy Evaluator]
        LING[Linguistic Evaluator]
        AGG[Result Aggregator]
    end

    ORCH --> PERF
    ORCH --> ACC
    ORCH --> LING
    PERF --> METRIC
    ACC --> METRIC
    LING --> METRIC

    PERF --> AGG
    ACC --> AGG
    LING --> AGG

    AGG --> STORAGE[Result Repository]
    APP --> STORAGE
    UI --> QUERY[Result Query Service]
    QUERY --> STORAGE
```

依存方向は上位の処理から抽象インターフェースへ向ける。

ドメイン層からStreamlit、Torch、faster-whisperなどの具体的なライブラリに依存してはならない。

各実行エンジンの具象クラスはAdapterによって隔離する。

## 5. ディレクトリ構成

```text
audio-poc/
├── main.py
├── benchmark.py
├── realtime_benchmark.py
├── asr_core.py
├── diarizer.py
├── turn_taking/
│   └── ... 既存実装
│
├── benchmark_lab/
│   ├── __init__.py
│   ├── __main__.py
│   │
│   ├── domain/
│   │   ├── models.py
│   │   ├── enums.py
│   │   ├── protocols.py
│   │   └── exceptions.py
│   │
│   ├── application/
│   │   ├── experiment_service.py
│   │   ├── orchestrator.py
│   │   ├── experiment_matrix.py
│   │   └── query_service.py
│   │
│   ├── adapters/
│   │   ├── audio/
│   │   │   ├── file_input.py
│   │   │   └── microphone_input.py
│   │   ├── vad/
│   │   │   ├── webrtc.py
│   │   │   └── silero.py
│   │   ├── asr/
│   │   │   ├── faster_whisper.py
│   │   │   └── openai_whisper.py
│   │   ├── diarization/
│   │   │   └── wespeaker.py
│   │   └── linguistics/
│   │       └── turn_taking.py
│   │
│   ├── execution/
│   │   ├── worker.py
│   │   ├── process_manager.py
│   │   ├── scheduler.py
│   │   └── profiler.py
│   │
│   ├── evaluation/
│   │   ├── performance.py
│   │   ├── transcription.py
│   │   ├── linguistic.py
│   │   ├── vad.py
│   │   ├── diarization.py
│   │   ├── turn_taking.py
│   │   └── aggregation.py
│   │
│   ├── infrastructure/
│   │   ├── config_loader.py
│   │   ├── result_repository.py
│   │   ├── artifact_store.py
│   │   ├── dataset_repository.py
│   │   └── environment.py
│   │
│   └── cli/
│       ├── commands.py
│       └── parser.py
│
├── dashboard/
│   ├── app.py
│   ├── views/
│   │   ├── overview.py
│   │   ├── experiments.py
│   │   ├── asr_comparison.py
│   │   ├── vad_comparison.py
│   │   ├── diarization.py
│   │   ├── turn_taking.py
│   │   ├── transcript.py
│   │   └── resources.py
│   ├── components/
│   │   ├── metric_cards.py
│   │   ├── timeline.py
│   │   ├── comparison_table.py
│   │   ├── filters.py
│   │   └── audio_player.py
│   └── services/
│       ├── experiment_client.py
│       └── result_client.py
│
├── configs/
│   ├── benchmark.toml
│   ├── asr.toml
│   ├── vad.toml
│   └── experiments/
│       ├── asr_comparison.toml
│       ├── vad_comparison.toml
│       └── full_comparison.toml
│
├── datasets/
│   ├── manifests/
│   └── annotations/
│
├── results/
│   ├── realtime/ 既存結果
│   └── benchmark_lab/
│
├── tests/
│   ├── ... 既存テスト
│   ├── unit/
│   ├── integration/
│   └── regression/
│
├── audio/
├── turn_config.toml
├── pyproject.toml
├── uv.lock
└── README.md
```

上記は責務の分割を示した目標構成とする。

実装のない空ファイルや不要な抽象クラスを大量に生成することは禁止する。実際に責務が発生した段階で追加すること。

## 6. ドメインモデル

最低限、以下のデータモデルを定義する。

| モデル | 責務 |
|---|---|
| AudioSample | 音声サンプルの識別・属性 |
| AudioSegment | 発話区間・時刻・音声参照 |
| SpeakerAssignment | 話者識別結果 |
| TranscriptionResult | ASR結果 |
| LinguisticResult | 言語的特徴の解析結果 |
| ExperimentConfig | 実験条件 |
| ExperimentSpec | 個別の実験ケース |
| ExperimentRun | 実験の実行状態 |
| MetricResult | 評価指標 |
| ResourceUsage | リソース使用量 |
| BenchmarkResult | 個別の実験結果 |
| RunSummary | 実験全体の集計 |

データ構造には型ヒントを付与する。

未計測値を0として扱わず、Noneとして保持する。

各評価結果には、評価対象・単位・実験条件・有効性・サンプル数を付与する。

## 7. インターフェース設計

PythonのProtocolを利用し、ライブラリに依存しないインターフェースを定義する。

```python
from typing import Protocol


class ASREngine(Protocol):
    def load(self) -> None: ...

    def warmup(self) -> None: ...

    def transcribe(
        self,
        segment: AudioSegment,
    ) -> TranscriptionResult: ...

    def close(self) -> None: ...


class VADEngine(Protocol):
    def reset(self) -> None: ...

    def process(
        self,
        frame: AudioFrame,
    ) -> VADResult: ...


class DiarizationEngine(Protocol):
    def assign(
        self,
        segment: AudioSegment,
    ) -> SpeakerAssignment: ...


class LinguisticAnalyzer(Protocol):
    def analyze(
        self,
        transcription: TranscriptionResult,
    ) -> LinguisticResult: ...


class Evaluator(Protocol):
    def evaluate(
        self,
        result: EvaluationInput,
    ) -> list[MetricResult]: ...
```

既存のASRRunner、VadBackend、OnlineSpeakerTracker、TurnTakingDetectorをAdapterから利用する。

新しいライブラリを追加する際、Orchestratorやダッシュボードの実装を変更する必要がない構造とする。

具象実装の選択と依存性の注入はFactoryまたはComposition Rootに集約する。

## 8. ベンチマークの種類

以下の4種類のベンチマークを実装する。

### 8.1 ASR単体比較

VADによって分割された同一の音声区間をすべてのASRモデルに与える。

VADや話者識別は比較対象ごとに再実行しない。

文字起こし精度、推論速度、リソース使用量、言語的特徴の認識精度を比較する。

### 8.2 VAD単体比較

同一の音声データをWebRTC VADとSilero VADに入力する。

推論時間、発話区間数、区間長、発話判定率、発話境界の検出精度を比較する。

VAD固有のフレーム長が異なるため、フレームあたりの推論時間だけではなく、音声1秒あたりの処理時間も評価する。

### 8.3 End-to-End比較

VAD、発話区間分割、話者識別、ASR、形態素解析、ターン終了候補判定までを一括して実行する。

VADやASRの変更がシステム全体に与える影響を評価する。

### 8.4 リアルタイム再現比較

録音済み音声を実時間と同じ速度で入力し、実際のマイク入力に近い条件を再現する。

さらに、マイクで録音したセッションを保存し、別のモデルで再評価できるようにする。

オフライン処理時間とリアルタイム再現時の遅延は明確に区別する。

## 9. ASR比較対象

以下の6構成を登録する。

| ID | エンジン | モデル | 精度 |
|---|---|---|---|
| faster-small-int8 | CTranslate2 | small | INT8 |
| faster-medium-int8 | CTranslate2 | medium | INT8 |
| faster-small-fp32 | CTranslate2 | small | FP32 |
| faster-medium-fp32 | CTranslate2 | medium | FP32 |
| whisper-small-fp32 | PyTorch | small | FP32 |
| whisper-medium-fp32 | PyTorch | medium | FP32 |

既存のモデル名はエイリアスとして利用可能とする。

既定の比較条件は以下の通り。

```toml
[asr.common]
device = "cpu"
language = "ja"
task = "transcribe"
beam_size = 5
cpu_threads = 4
temperature = 0.0
condition_on_previous_text = false
vad_filter = false
```

実際に各ライブラリが対応している引数を確認し、Adapter側で変換する。

対応していない設定を暗黙に無視しない。

ASR比較は以下の2つに分ける。

- 実用性能比較：faster-whisper INT8と通常のWhisper FP32
- エンジン比較：両者のFP32構成

量子化と推論エンジンの違いを混同しない。

## 10. VAD比較設定

`configs/vad.toml` を作成する。

```toml
[webrtc]
modes = [2, 3]
frame_ms = 10

[silero]
thresholds = [0.35, 0.50, 0.65]

[segmentation]
hangover_ms = [150, 300, 600]
pre_roll_ms = [150, 300]
min_speech_ms = [100, 150]
min_utterance_ms = [150, 250, 400]
max_utterance_s = [5.0, 10.0, 30.0]
```

全組み合わせを無条件で実行してはならない。

実験計画で指定されたパラメータの組み合わせのみ実行する。

自然な無音による区間終了と、最大発話時間による強制分割は区別して記録する。

- silence
- max_duration
- end_of_file
- manual_stop

最大発話時間によって強制分割された区間を、そのまま自然なターン終了とみなさない。

## 11. 実験設定と実験行列

実験条件はTOMLで宣言的に定義する。

```toml
[experiment]
name = "asr_engine_comparison"
type = "asr_comparison"
repetitions = 3
warmup_runs = 1
execution = "sequential"
seed = 42

[dataset]
manifest = "datasets/manifests/conversations.csv"

[segmentation]
vad = "silero"
threshold = 0.50
hangover_ms = 300
min_utterance_ms = 400
max_utterance_s = 30.0
reuse_segments = true

[diarization]
enabled = true
num_speakers = 2

[matrix]
models = [
    "faster-small-int8",
    "faster-medium-int8",
    "faster-small-fp32",
    "faster-medium-fp32",
    "whisper-small-fp32",
    "whisper-medium-fp32",
]

[evaluation]
performance = true
transcription = true
linguistics = true
turn_taking = true
```

既存実験の基準条件であるHangover 600msも別の設定として維持する。

Experiment Matrixは設定ファイルから個別のExperimentSpecを生成する。

実験実行前に以下を表示する。

- 実験ケース数
- 音声サンプル数
- 比較モデル数
- 繰り返し回数
- 実行順序
- 必要なモデル
- 設定の検証結果

重複した実験条件は検出する。

## 12. 実験実行エンジン

実験処理を以下のステージに分割する。

1. 設定読み込み・検証
2. データセット読み込み
3. 音声の正規化
4. VADによる区間分割
5. 話者識別
6. ASR
7. 言語的特徴の解析
8. 評価指標の計算
9. 実験結果の集計
10. 結果の保存

ステージ間では型付けされたデータモデルまたは保存済みアーティファクトを受け渡す。

実験全体の制御を担当するOrchestratorに、各ライブラリ固有の処理を直接記述しない。

### 12.1 順次実行

性能比較の既定値は順次実行とする。

各モデルを独立した子プロセスで実行し、実行終了時にメモリを解放する。

同時実行によるCPU、メモリ帯域、キャッシュの競合を防止する。

並列実行は将来のスループット評価用として拡張可能な設計とするが、今回の性能比較とは混在させない。

### 12.2 ウォームアップ

モデルの初期化とウォームアップを計測対象から分離する。

- ダウンロード時間
- モデルロード時間
- ウォームアップ時間
- 定常推論時間

それぞれ独立して記録する。

### 12.3 繰り返し実験

初期設定では各条件を3回実行する。

実行順序は記録し、必要に応じて固定シードで順序を変更する。

中央値、平均値、標準偏差、最小値、最大値を保存する。

パーセンタイルを計算した場合は対象サンプル数も記録する。

### 12.4 実行状態

```text
PENDING
PREPARING
RUNNING
COMPLETED
FAILED
CANCELLED
```

状態遷移を明示的に管理する。

実験失敗時に、それ以前の正常な結果を削除しない。

中断された実験の再開時には、設定と音声ハッシュの一致を確認する。

## 13. データセット管理

音声サンプルはマニフェストで管理する。

```csv
sample_id,audio_path,language,num_speakers,scenario,reference_path
sample01,audio/turn_taking/sample01.wav,ja,2,casual,
sample02,audio/turn_taking/sample02.wav,ja,2,casual,
```

以下の属性を追加可能とする。

- 音声ファイルのハッシュ
- 音声の長さ
- サンプリングレート
- チャンネル数
- 話者数
- 会話シナリオ
- 雑音環境
- 正解文字起こし
- 正解話者区間
- 正解発話境界
- 正解言語的特徴

3人以上の会話にも対応する。

人数が異なるデータセットを無条件に合算しない。

MP3、WAV、M4Aを既存の音声読み込み機能で処理する。

### 正解データ

正解文字起こしと話者区間を登録できる形式を定義する。

```json
{
  "sample_id": "sample01",
  "segments": [
    {
      "start_s": 12.4,
      "end_s": 14.2,
      "speaker_id": "speaker_a",
      "text": "それでいいと思うね",
      "features": [
        "VERB_END",
        "FINAL_PARTICLE"
      ]
    }
  ]
}
```

正解データがない場合、認識精度を算出せずN/Aとする。

VADによる分割区間と正解区間が一致しない場合は、時刻に基づく対応付けを行う。対応関係が曖昧な区間は除外数を記録する。

## 14. 評価指標

### 14.1 性能評価

| 指標 | 単位 |
|---|---|
| モデルロード時間 | ms |
| ウォームアップ時間 | ms |
| ASR推論時間 | ms |
| RTF | 比率 |
| 発話確定待ち時間 | ms |
| キュー待機時間 | ms |
| 話者識別時間 | ms |
| 形態素解析時間 | ms |
| End-to-End遅延 | ms |
| Peak RSS | MiB |
| CPU使用率 | % |
| 平均キュー深度 | 件 |
| 最大キュー深度 | 件 |
| 音声入力オーバーフロー | 回 |

RTFの定義：

```text
RTF = 推論処理時間 / 入力音声時間
```

実験全体のRTFは、処理時間の総和を音声時間の総和で除算する。

リアルタイム遅延は、発話終了から解析結果の利用可能時刻までを計測する。

オフライン処理のキュー滞留時間を、実際のライブ処理遅延として表示しない。

### 14.2 ASR精度評価

- CER
- Micro CER
- 発話単位CER
- Tail CER（末尾5文字）
- Tail CER（末尾10文字）
- 発話末尾完全一致率
- フィラー認識率
- フィラー誤挿入数
- 空文字列出力率

Tail CERは正解と認識結果の末尾N文字を抽出した上で評価する。

文字列の正規化方法とNの値を結果に保存する。

短いフィラーや口語表現を評価する場合、正規化によって評価対象を消去しないこと。

### 14.3 VAD評価

- 音声1秒あたりの処理時間
- 平均フレーム推論時間
- p95フレーム推論時間
- 発話判定率
- 発話区間数
- 平均発話区間長
- 最大発話区間長
- 強制分割数
- 短時間発話の破棄数
- 発話開始・終了境界誤差
- Miss Rate
- False Alarm Rate
- Precision
- Recall
- F1-score

正解区間が存在する場合に限り精度を算出する。

両VADのフレーム長が異なるため、共通の時間軸に変換して評価する。

### 14.4 話者識別評価

- 推定話者数
- 話者別発話回数
- 話者別発話時間
- 推定話者交替数
- 話者埋め込み推論時間
- 話者類似度分布
- 話者ラベル変更回数
- DER（Diarization Error Rate）

DERは正解話者区間が存在し、評価条件を統一できる場合に限り算出する。

話者ラベルの名称が異なる場合は、対応関係を考慮して評価する。

重複発話を評価できない既存方式の制約も記録する。

### 14.5 言語的特徴評価

既存のturn_takingパッケージを再利用する。

- 体言止め検出数
- 動詞終止形検出数
- 形容詞終止形検出数
- 助動詞終止形検出数
- 終助詞検出数
- 疑問表現検出数
- 継続表現検出数
- フィラー検出数
- 相づち検出数
- 判定不能数
- 特徴別Precision / Recall / F1
- モデル間の特徴分類一致率

特徴別の検出回数が多いことを、高精度であることと混同しない。

### 14.6 ターンテイキング評価

- ターン終了候補数
- 候補率
- 推定話者交替数
- 候補後の推定話者交替数
- 候補後の推定話者交替率
- 特徴別の話者交替率
- ターン終了スコア分布
- 判定閾値別の検出数

人手による正解ラベルがある場合は、Precision、Recall、F1-scoreも算出する。

発言意思の推定および発言困難状態の推定は今回の実装対象外とする。

将来的に追加できるインターフェースのみ考慮する。

## 15. 実験結果の保存形式

```text
results/benchmark_lab/
└── <run_id>/
    ├── config.toml
    ├── run_meta.json
    ├── environment.json
    ├── status.json
    ├── execution.log
    ├── experiment_matrix.csv
    ├── summary.csv
    ├── summary.json
    ├── metrics.csv
    ├── errors.jsonl
    │
    ├── segments/
    │   └── <segmentation_id>/
    │       ├── manifest.csv
    │       └── audio/
    │
    └── cases/
        └── <case_id>/
            ├── case_meta.json
            ├── vad_frames.csv
            ├── segments.csv
            ├── diarization.csv
            ├── transcriptions.csv
            ├── linguistic_features.csv
            ├── turn_events.csv
            ├── performance.csv
            ├── resources.csv
            └── metrics.json
```

メタデータには以下を含める。

- 実行日時
- GitコミットSHA
- Git作業ツリーの変更有無
- Pythonバージョン
- OS
- CPU型番
- CPUスレッド数
- メモリ容量
- ライブラリバージョン
- モデル識別子・リビジョン
- 計算精度
- 実験設定
- 入力データのハッシュ
- スキーマバージョン

CSVはUTF-8を基本とする。

JSONでは非有限数を使用せず、未計測値はnullとする。

ファイルへの書き込み途中にダッシュボードが不完全な結果を読み込まないよう、一時ファイルからのアトミックな置換を利用する。

既存のresults/realtime配下の結果は維持する。

新しい大量の実験生成物は原則としてGit管理対象外とする。

## 16. キャッシュと中間結果の再利用

以下の処理結果を再利用可能にする。

- 正規化済み音声
- VAD分割済み音声
- 話者識別結果
- ASR結果
- 言語的特徴の解析結果

キャッシュキーには入力音声のハッシュ、モデル、パラメータ、ライブラリバージョン、処理スキーマを含める。

判定閾値だけを変更する場合、ASRと形態素解析を再実行しない。

ただし、性能ベンチマークでは推論結果のキャッシュを無効化する。

キャッシュ読み込み時間を推論時間として計測してはならない。

## 17. ダッシュボード実装

Streamlitを使用する。

ダッシュボードは実験結果の読み込みと可視化を担当する。

ASR、VAD、話者識別などの推論処理をStreamlitプロセス内で直接実行しない。

実験は独立したCLIプロセスに委譲する。

### 17.1 Overview

全体の実験状況を表示する。

- 実験総数
- 完了数・失敗数
- 使用した音声数
- 使用したASRモデル数
- 最小CER
- 最小RTF
- 最小検知遅延
- 実験結果の比較表

異なる評価データや測定条件の数値を無条件にランキングしない。

### 17.2 Experiment Manager

実験条件をGUIから指定できるようにする。

入力項目：

- データセット
- 個別音声ファイル
- ベンチマーク種別
- ASRモデル
- VAD
- CPUスレッド数
- 繰り返し回数
- Hangover
- VAD閾値
- 最小・最大発話区間長
- 話者数
- 評価対象

実行前に生成された実験行列と設定TOMLを確認できるようにする。

操作：

- 新規実験作成
- 実験開始
- 実行状態確認
- ログ表示
- 実験中断
- 失敗条件の再実行
- 過去の設定の再利用
- 設定ファイルのエクスポート

同時に複数の性能比較ジョブを起動できないようにする。

Streamlitの再描画によって同じ実験が重複起動しないこと。

実験開始には明示的なユーザー操作を必要とする。

### 17.3 ASR Comparison

以下のグラフを表示する。

- モデル別CERの棒グラフ
- モデル別Tail CERの棒グラフ
- モデル別RTFの棒グラフ
- 推論時間の箱ひげ図
- CERとRTFの散布図
- モデル別Peak RSS
- 量子化精度別の比較

散布図では認識精度と処理速度のトレードオフを確認できるようにする。

正解データがないモデルについてはCERをN/Aと表示する。

### 17.4 VAD Comparison

以下を表示する。

- 音声波形
- WebRTC発話判定
- Silero発話確率
- VADによる発話区間
- 発話区間長のヒストグラム
- 発話判定率
- 強制分割位置
- Hangover別の比較
- VAD閾値別の比較
- 最小発話区間長別の比較

同一音声の結果を共通の時間軸に表示する。

### 17.5 Diarization

以下を表示する。

- 話者別発話タイムライン
- 話者別発話時間
- 話者別発話回数
- 話者類似度の分布
- 推定話者交替位置
- ラベル変更位置

2人に限定せず、任意の話者数に対応する。

### 17.6 Turn-taking

以下を表示する。

- ターン終了候補タイムライン
- 言語的特徴別検出数
- 特徴別話者交替率
- ターン終了スコアの分布
- 判定不能発話一覧
- ターン終了候補直後の話者交替

判定閾値と特徴ごとの重みをスライダーで変更可能にする。

既存の解析結果を再利用し、閾値変更時に推論を再実行しない。

再評価結果は元の実験結果を上書きしない。

### 17.7 Transcript Inspector

同一発話に対するモデル間の文字起こし結果を横並びにする。

| 時刻 | 正解 | Faster small | Whisper small |
|---|---|---|---|
| 12.4s | 正解テキスト | 認識結果 | 認識結果 |

以下を確認できるようにする。

- 文字起こし差分
- 発話末尾の差分
- 品詞
- 活用型
- 活用形
- 言語的特徴
- ターン終了スコア
- 推論時間
- 話者ID

各発話の音声を再生できるようにする。

モデルごとにVAD分割条件が異なる場合は、単純に発話IDで対応付けず、共通時間軸上で比較する。

### 17.8 Resources

以下を時系列で可視化する。

- CPU使用率
- RSS
- 推論処理時間
- キュー深度
- 実験ステージ
- モデルロード状態

リソース監視のサンプリング間隔を設定可能にする。

## 18. UI共通コンポーネント

以下のコンポーネントを再利用可能な関数またはクラスとして実装する。

- MetricCard
- ComparisonTable
- ExperimentSelector
- ModelSelector
- DatasetSelector
- AudioPlayer
- SpeakerTimeline
- VADTimeline
- TurnTakingTimeline
- TranscriptDiff
- ResourceChart

各ページに同一グラフ生成処理を重複して実装しない。

共通の色定義、単位表記、モデル名、フィルタ状態を利用する。

ダッシュボード側で評価指標を独自に再定義しない。

評価ロジックはevaluationモジュールに集約する。

## 19. CLI設計

ダッシュボードが存在しなくてもすべての実験を実行できるようにする。

以下を新規CLIの仕様とする。

### ASR比較

```bash
uv run python -m benchmark_lab run \
  --config configs/experiments/asr_comparison.toml
```

### VAD比較

```bash
uv run python -m benchmark_lab run \
  --config configs/experiments/vad_comparison.toml
```

### 実験計画確認

```bash
uv run python -m benchmark_lab plan \
  --config configs/experiments/full_comparison.toml
```

### 実験一覧

```bash
uv run python -m benchmark_lab list
```

### 実験結果確認

```bash
uv run python -m benchmark_lab show \
  --run-id RUN_ID
```

### 既存実験結果の取り込み

```bash
uv run python -m benchmark_lab import-legacy \
  --path results/realtime/file_20261207_230428
```

既存実験結果の欠損指標は補完・捏造せず、未計測として扱う。

### ダッシュボード起動

```bash
uv run --group dashboard streamlit run dashboard/app.py \
  --server.address 127.0.0.1 \
  --server.port 8501
```

実験機能とダッシュボード機能は独立して起動可能とする。

ローカルでの利用を前提とし、外部への公開は行わない。

## 20. 実験マトリクス

### 実験A：ASRの比較

同一音声・同一VAD分割区間・同一話者識別結果に対して、6構成のASRを比較する。

初回は1音声・各構成1回で動作確認する。

動作確認後、繰り返し3回、複数の音声サンプルに拡張する。

### 実験B：VADとHangoverの比較

| VAD | Hangover |
|---|---:|
| Silero | 150ms |
| Silero | 300ms |
| Silero | 600ms |
| WebRTC mode 2 | 150ms |
| WebRTC mode 2 | 300ms |
| WebRTC mode 2 | 600ms |
| WebRTC mode 3 | 150ms |
| WebRTC mode 3 | 300ms |
| WebRTC mode 3 | 600ms |

ASRは実験Aの結果を参考に固定する。

### 実験C：短時間発話の検出

最小発話区間長を150ms、250ms、400msで比較する。

「あっ」「えっと」「あの」などの短時間発話が、どの程度保持されるか確認する。

### 実験D：形態素解析・ターン終了判定

保存済みのASR結果を再利用する。

- 特徴ごとの重み
- 判定閾値
- ターン交替観測ウィンドウ

これらを変更し、検出数と話者交替との関係を比較する。

### 実験E：End-to-End比較

実験A〜Dで有力だった条件を組み合わせる。

発話境界検出から言語的特徴の解析までの総合性能を評価する。

## 21. テスト仕様

### 単体テスト

- TOML設定の検証
- 実験行列の生成
- Adapterのインターフェース適合性
- RTF計算
- CER計算
- Tail CER計算
- 未計測値の処理
- 評価指標の集計
- キャッシュキー生成
- 実験状態遷移

### 統合テスト

- MP3・WAVファイル入力
- VADからASRまでの処理
- 複数ASRモデルの順次実行
- 既存turn_takingモジュールとの接続
- 実験結果の保存と再読み込み
- ダッシュボードからの実験起動
- 実験中断・異常終了
- キャッシュからの再評価

### UIテスト

- データセット選択
- モデル選択
- グラフ表示
- フィルタ操作
- 正解データなしの表示
- 実験結果なしの表示
- 実験失敗時の表示
- 実験の重複起動防止

### 回帰テスト

既存機能が従来通り動作することを確認する。

```bash
uv run pytest
```

既存のmain.py、benchmark.py、realtime_benchmark.pyのCLIを維持する。

通常の単体テストでは大型モデルをダウンロードしない。

Fake Engineを使用してテストできるようにする。

実モデルを使用するテストは明示的に分離する。

## 22. 実装順序

### Phase 1：ドメイン層と共通基盤

- 既存コード・依存関係の確認
- ドメインモデル
- Protocol
- 設定ファイル
- 実験行列生成
- 結果保存基盤

### Phase 2：ベンチマーク実行基盤

- ASR Adapter
- VAD Adapter
- 話者識別Adapter
- 形態素解析Adapter
- プロセス分離
- リソース計測
- Orchestrator
- CLI

### Phase 3：評価モジュール

- 性能評価
- ASR評価
- VAD評価
- 話者識別評価
- 言語的特徴評価
- ターン終了評価
- 結果集計
- 既存結果インポート

### Phase 4：ダッシュボード

- 共通レイアウト
- 実験管理
- ASR比較
- VAD比較
- 話者識別可視化
- ターンテイキング可視化
- 文字起こし比較
- 音声再生
- リソース可視化

### Phase 5：統合テスト

- 1音声を用いた6モデルの実行
- 結果の保存・表示
- 正常終了・異常終了の確認
- 既存機能の回帰テスト
- README更新

各Phaseの終了時に動作確認を行う。

すべてを一度に生成してから初めて動作確認する開発方式は禁止する。

## 23. 完了条件

- faster-whisperと通常のWhisperを同一条件で比較できる。
- INT8とFP32の比較ができる。
- WebRTCとSileroを比較できる。
- パラメータをTOMLで変更できる。
- 複数音声の一括実験ができる。
- 実験結果を再現できる。
- MP3・WAV・リアルタイム音声に対応する。
- 処理速度と認識精度を独立して評価できる。
- 発話末尾やフィラーの認識結果を比較できる。
- 既存のターンテイキング解析を利用できる。
- ダッシュボードから実験を開始できる。
- ダッシュボードで各種評価指標を可視化できる。
- 実験ごとの文字起こし結果を比較できる。
- 既存機能を削除していない。
- 推論エンジンとUIが独立している。
- テストが正常に通過する。

## 24. 禁止事項

- 巨大な単一ファイルへの実装
- UIへの音声推論ロジックの直接記述
- ライブラリ固有処理のドメイン層への混入
- 実験条件のハードコーディング
- 既存機能の削除
- 評価指標の重複実装
- 正解データがない状態での精度の捏造
- オフライン遅延とリアルタイム遅延の混同
- 異なる実験条件の無条件な合算
- 既存実験結果の上書き
- 無制限な実験の並列実行
- 不要な抽象化
- P2HACKS本体への組み込み
- 表情認識やIMU処理の追加
- 発言意思推定・発言困難状態推定の実装

今回の目的は、後続の研究開発で使用する音声処理技術を定量的に選定できる実験基盤を完成させることである。