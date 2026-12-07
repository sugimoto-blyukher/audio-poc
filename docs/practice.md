# audio-poc ターンテイキング検知・計測機能 実装手順書

## 1. 目的

日本語の会話音声に含まれる言語的特徴から、ターンテイキング（話者交替）が発生する可能性のある箇所を検出し、その回数を定量的に計測する。

特に以下の言語的特徴に着目する。

- 体言止め
- 動詞の終止形
- 形容詞の終止形
- 助動詞の終止形
- 終助詞
- 疑問表現
- 丁寧表現
- 発話の継続を示唆する表現
- 相づち・フィラー

本実装は技術検証を目的とし、P2HACKS本体のバックエンドやハードウェアへの組み込みは行わない。

## 2. 実装上の制約

- audio-pocリポジトリ内で完結させる。
- 既存機能を削除しない。
- 既存のCLIオプションとの互換性を維持する。
- 既存のベンチマーク機能を維持する。
- 既存の話者識別機能を維持する。
- 既存の出力ファイル形式を破壊しない。
- Python 3.13を使用する。
- パッケージ管理にはuvを使用する。
- CPU環境で実行可能とする。
- 外部の生成AI APIは使用しない。
- ターンテイキング解析はオプションで有効化できるようにする。

## 3. 実験仮説

### 仮説1

体言止めによって終了する発話は、話者交替の候補地点となり得る。

### 仮説2

動詞・形容詞・助動詞の終止形によって終了する発話は、話者交替の候補地点となり得る。

### 仮説3

終助詞や疑問表現は、話者交替の候補地点を推定するための特徴量として利用できる。

### 仮説4

形態素解析による言語的特徴と、VADによる発話終了情報を組み合わせることで、VAD単独よりも適切なターン終了候補を抽出できる可能性がある。

これらは実装時点で正しいと仮定するのではなく、実験によって検証する。

## 4. 使用技術

| 処理 | 使用技術 |
|---|---|
| 音声入力 | sounddevice |
| MP3デコード | 既存のPyAVによる音声読み込み処理 |
| 発話区間検出 | Silero VAD / WebRTC VAD |
| 話者識別 | 既存のWeSpeaker ONNX実装 |
| 音声認識 | faster-whisper |
| 日本語形態素解析 | SudachiPy |
| 日本語辞書 | SudachiDict-core |
| 判定アルゴリズム | ルールベース |
| 設定ファイル | TOML |
| データ集計 | pandas |
| テスト | pytest |

既存技術は原則として変更しない。

## 5. 依存関係の追加

以下のライブラリを追加する。

```bash
uv add sudachipy sudachidict-core
uv add --dev pytest
```

SudachiPyが現在のPythonバージョンおよび既存依存関係と互換性を持つことを確認する。

既存ライブラリの削除や不要なバージョン変更は行わない。

## 6. ディレクトリ構成

既存ファイルを維持した上で、以下のファイルを追加する。

```text
audio-poc/
├── main.py
├── asr_core.py
├── diarizer.py
├── benchmark.py
├── realtime_benchmark.py
├── turn_taking/
│   ├── __init__.py
│   ├── analyzer.py
│   ├── classifier.py
│   ├── detector.py
│   ├── metrics.py
│   ├── reporter.py
│   ├── models.py
│   └── config.py
├── tests/
│   ├── test_analyzer.py
│   ├── test_classifier.py
│   ├── test_detector.py
│   └── test_metrics.py
├── turn_config.toml
├── audio/
├── manifest.csv
├── prompts.csv
├── conversation.txt
├── result.csv
├── pyproject.toml
├── uv.lock
└── README.md
```

### モジュールの責務

| ファイル | 責務 |
|---|---|
| analyzer.py | 形態素解析と発話末尾の特徴抽出 |
| classifier.py | 言語的特徴の分類 |
| detector.py | ターン終了候補の判定 |
| metrics.py | 検出回数・割合・評価指標の集計 |
| reporter.py | CLI表示・CSV・JSONL出力 |
| models.py | データ構造の定義 |
| config.py | TOML設定の読み込み |

## 7. 形態素解析の実装

SudachiPyを使用して、ASRによって生成された日本語テキストを解析する。

```python
from sudachipy import Dictionary, SplitMode

tokenizer = Dictionary().create()

tokens = tokenizer.tokenize(
    "今日は大学に行きます。",
    SplitMode.C,
)
```

各形態素から以下の情報を取得する。

- 表層形
- 辞書形
- 正規化形
- 品詞
- 品詞細分類
- 活用型
- 活用形

SudachiPyの `part_of_speech()` から活用形を取得する。

終止形の判定には、辞書形との文字列比較ではなく、活用形が「終止形」で始まるかを利用する。

形態素解析器は発話ごとに初期化せず、セッション開始時に一度だけ初期化する。

## 8. 発話末尾の特徴分類

以下の分類を実装する。

| 分類ID | 内容 | 発話例 |
|---|---|---|
| NOUN_END | 体言止め候補 | それが今回の目的 |
| VERB_END | 動詞終止形 | 明日行く |
| ADJECTIVE_END | 形容詞終止形 | これは面白い |
| AUXILIARY_END | 助動詞終止形 | 昨日行った |
| POLITE_END | 丁寧表現 | そう思います |
| FINAL_PARTICLE | 終助詞 | 面白いね |
| QUESTION | 疑問表現 | どうするの？ |
| CONTINUATION | 継続・言いさし表現 | それを実装して |
| BACKCHANNEL | 相づち | うん、なるほど |
| FILLER | フィラー | えーと、あのー |
| UNKNOWN | 判定不能 | 誤認識・分類不能な発話 |

一つの発話に複数の特徴が存在する場合は、すべて記録する。

例えば「明日行くよ」は以下のように分類する。

```json
{
  "features": [
    "VERB_END",
    "FINAL_PARTICLE"
  ]
}
```

特徴が複数検出されても、ターン終了候補としては1回のみ計上する。

### 8.1 体言止めの検出

発話末尾の有効な形態素が名詞である場合、体言止め候補として分類する。

ただし、次のようなケースを考慮する。

- 途中で途切れた発話
- 単独の名詞
- 相づち
- ASRの誤認識
- 名詞で終了する未完結な発話

そのため、名詞で終了しただけで実際のターン終了が成立したとは断定しない。

### 8.2 終止形の検出

以下の品詞について活用形を確認する。

- 動詞
- 形容詞
- 助動詞

発話末尾の述語が終止形の場合に該当する特徴を付与する。

「行った」「行かない」「面白かった」など、複数形態素で構成される述語も考慮する。

### 8.3 終助詞の検出

以下の表現などを対象とする。

```text
ね
ねえ
ねー
よ
よね
な
なあ
かな
か
ぞ
ぜ
さ
```

単純な文字列の末尾一致だけではなく、可能な限り形態素解析結果の品詞を確認する。

「ねー」など、口語的な表記揺れも考慮する。

終助詞の直前に終止形や名詞が存在する場合、その特徴も抽出する。

### 8.4 継続表現の検出

以下の表現をターン継続の可能性を示す特徴として扱う。

```text
けど
けれど
から
ので
て
で
し
たり
という
```

ただし、これらの表現で話者交替が発生する場合もある。

一律にターン終了候補から除外するのではなく、独立した特徴として記録し、判定時に減点する。

### 8.5 相づち・フィラー

以下の表現を初期辞書に登録する。

```text
うん
はい
ええ
そう
なるほど
あー
えー
えっと
あのー
```

相づちは発話者が変化していても、会話の主導権が移行したとは限らない。

通常のターン終了候補とは別に集計する。

## 9. ターン終了候補の判定

初期実装ではルールベースのスコアリングを採用する。

| 特徴 | 初期スコア |
|---|---:|
| 体言止め | +0.60 |
| 動詞終止形 | +0.70 |
| 形容詞終止形 | +0.70 |
| 助動詞終止形 | +0.70 |
| 丁寧表現 | +0.80 |
| 終助詞 | +0.20 |
| 疑問表現 | +0.30 |
| 継続表現 | -0.40 |
| 相づち | -0.50 |
| フィラー | -0.60 |

同一の文法的特徴を重複加算しない。例えば、丁寧表現と助動詞終止形が同時に検出された場合、基礎スコアには大きい方を使用する。

スコアの範囲は0.0〜1.0に制限する。

初期判定閾値は0.60とする。

```python
is_candidate = score >= threshold
```

これらの数値は実験開始用の仮パラメータであり、統計的な根拠を持つ確率ではない。

以下の2種類の検出結果を保持する。

1. 言語的特徴そのものの検出結果
2. スコアリングによるターン終了候補の判定結果

## 10. 設定ファイル

`turn_config.toml` を追加する。

```toml
[detector]
threshold = 0.60
transition_window_ms = 2000
exclude_fillers = true
exclude_backchannels = true

[weights]
noun_end = 0.60
verb_end = 0.70
adjective_end = 0.70
auxiliary_end = 0.70
polite_end = 0.80
final_particle = 0.20
question = 0.30
continuation = -0.40
backchannel = -0.50
filler = -0.60

[linguistics]
split_mode = "C"

[output]
jsonl = true
csv = true
summary = true
verbose = true
```

設定値の変更によって、プログラムを書き換えずに検出条件を比較できるようにする。

## 11. 既存音声処理基盤との接続

既存の音声入力、VAD、話者識別、ASRを再利用する。

音声認識結果が確定した段階で、ターンテイキング解析モジュールに以下の情報を渡す。

```python
@dataclass
class Utterance:
    utterance_id: str
    speaker_id: str | None
    cluster_key: str | None
    start_s: float
    end_s: float
    text: str
    model_name: str
    is_valid: bool
```

既存のASR結果に含まれる `hypothesis_raw` を解析対象とする。

`hypothesis_norm` は句読点などが除去されているため、文末表現の解析には使用しない。

ASRによって自動生成された句読点は補助情報にとどめ、句読点のみでターン終了を判定しない。

## 12. CLIの拡張

`realtime_benchmark.py` に以下のオプションを追加する。

```text
--turn-analysis
--turn-config PATH
--turn-threshold FLOAT
```

`--turn-analysis` が指定されていない場合、従来通りの処理を行う。

既存モードの意味やデフォルト動作を変更しない。

## 13. MP3ファイル入力による実験

### 実行例

```bash
uv run python realtime_benchmark.py \
  --mode file \
  --audio audio/conversation.mp3 \
  --models faster-whisper-small-int8 \
  --num-speakers 2 \
  --turn-analysis
```

### 処理手順

1. MP3ファイルを読み込む。
2. 16kHzモノラル音声へ変換する。
3. VADによって発話区間を抽出する。
4. 既存機能によって話者を識別する。
5. ASRによって日本語テキストを生成する。
6. 各発話に対して形態素解析を実行する。
7. 発話末尾の言語的特徴を分類する。
8. ターン終了候補を判定する。
9. 検出回数を集計する。
10. 詳細ログとサマリーを保存する。

既存の `run_file_mode()` 内で取得される `all_details` を再利用する。

複数ASRモデルが指定された場合は、モデルごとに独立して解析・集計する。

同じ音声に対する複数モデルの検出結果を合算しない。

MP3に加え、既存のWAV・M4A入力も引き続き利用可能とする。

## 14. リアルタイム音声入力による実験

### 実行例

```bash
uv run python realtime_benchmark.py \
  --mode free \
  --model faster-whisper-small-int8 \
  --num-speakers 2 \
  --turn-analysis
```

60秒間の実験：

```bash
uv run python realtime_benchmark.py \
  --mode free \
  --duration 60 \
  --num-speakers 2 \
  --turn-analysis
```

### 処理手順

1. マイクから音声を取得する。
2. VADによって発話終了を検出する。
3. 話者識別を行う。
4. ASRの結果確定を待つ。
5. 形態素解析を実行する。
6. ターン終了候補を判定する。
7. 検出回数をリアルタイム更新する。
8. 結果をターミナルに表示する。
9. 実験終了時に最終集計を保存する。

既存の `run_live_mode()` 内の `print_completed()` を解析処理の呼び出し位置として利用する。

マイク入力のコールバック内で形態素解析を実行しない。

既存のASRワーカーの処理を阻害しないようにする。

同一発話IDの重複集計を防止する。

終了時には既存のASRワーカーの残りの結果を回収し、未処理の発話が残らないようにする。

### ターミナル出力例

```text
[00:04.820] person1: 今日は大学に行く
  Features: VERB_END
  Score: 0.70
  Turn candidate: YES
  Total candidates: 1

[00:07.340] person2: そうなんだね
  Features: AUXILIARY_END, FINAL_PARTICLE
  Score: 0.90
  Turn candidate: YES
  Total candidates: 2

[00:10.520] person1: それを実装して
  Features: CONTINUATION
  Score: 0.00
  Turn candidate: NO
  Total candidates: 2
```

出力例の数値は実測値ではない。

## 15. 話者交替の計測

言語的なターン終了候補の回数と、話者ラベルの変化回数を別々に計測する。

### ターン終了候補

言語的特徴に基づき、話者交替が発生する可能性があると判定された発話。

### 観測された話者交替

連続する有効な発話間で話者IDが変化した場合。

### 候補後の話者交替

ターン終了候補の後、設定された時間以内に異なる話者の有効な発話が開始した場合。

初期設定では2000ms以内とする。

相づちを含む交替回数と、相づちを除外した交替回数を区別する。

話者が不明な場合やセッション終了によって次の発話が存在しない場合は、交替の成否を判定不能とする。

### 話者IDの取り扱い

リアルタイムモードでは、F0に基づく表示ラベルの再割り当てが発生する可能性がある。

話者交替の判定には、可能な限り既存の `seq_to_cluster` に保持される `cluster_key` を使用する。

ファイルモードでは、オフラインクラスタリングによる確定話者ラベルを使用する。

話者識別結果は推定値であり、人手による正解ラベルとは区別する。

## 16. 出力ファイル

既存の実験結果ディレクトリに以下を追加する。

```text
results/realtime/<session_id>/
├── turn_events.jsonl
├── turn_events.csv
├── turn_summary.csv
├── turn_feature_summary.csv
├── turn_report.md
└── turn_config_used.toml
```

既存の文字起こしログやベンチマーク結果はそのまま維持する。

### turn_events.csv

各発話の詳細を保存する。

```text
utterance_id
model
speaker_id
cluster_key
start_s
end_s
text
last_surface
last_pos
last_conjugation
features
score
is_turn_candidate
next_speaker_id
next_speech_gap_ms
observed_transition
transition_within_window
analysis_ms
detection_latency_ms
is_valid
```

リアルタイム実験中は候補検出結果を逐次保存する。

次発話が確定してから判明する話者交替情報は、実験終了時の最終CSVに反映する。

### turn_summary.csv

以下の項目をモデルごとに保存する。

- 総発話数
- 有効発話数
- 判定不能数
- ターン終了候補数
- ターン終了候補率
- 話者交替数
- 相づちを除外した話者交替数
- 候補後の話者交替数
- 候補後の話者交替率
- 1分あたりの候補検出回数
- 平均形態素解析時間
- 平均検知遅延
- p95検知遅延

### turn_feature_summary.csv

特徴別の検出回数を記録する。

```text
model,feature,count,transition_count
```

体言止め、終止形、終助詞などが、それぞれ何回出現し、その後に何回話者交替が観測されたかを比較できるようにする。

## 17. 実験評価指標

### ターン終了候補率

```text
ターン終了候補数 / 有効発話数
```

### 候補後の話者交替率

```text
候補後に話者交替が観測された数
/
次発話との比較が可能なターン終了候補数
```

### 検知遅延

リアルタイムモードでは、発話終了からターン終了候補の判定が完了するまでの時間を計測する。

```text
検知遅延 =
VAD確定待ち時間
+ 話者識別・キュー待機等の時間
+ ASR推論時間
+ 形態素解析・判定時間
```

形態素解析単体の処理時間も別途計測する。

ファイルモードではオフライン処理時間を計測し、実際のリアルタイム検知遅延とは区別する。

### 正解データによる評価

人手で話者交替可能地点をラベリングしたデータを別途用意できる場合、以下を計測する。

- Precision
- Recall
- F1-score
- False Positive
- False Negative

正解データがない場合は、これらの精度指標を算出しない。

推定された話者交替との一致率を、ターン終了検出の正解率と混同しない。

## 18. 実験パターン

### 実験A：言語的特徴の比較

同一の会話音声について、以下を個別に集計する。

- 体言止めのみ
- 終止形のみ
- 終助詞のみ
- 疑問表現のみ
- 全特徴の組み合わせ

### 実験B：ASRモデルの比較

同一音声・同一VAD設定で以下を比較する。

```text
faster-whisper-small-int8
faster-whisper-medium-int8
```

全文のCERだけでなく、発話末尾の特徴を正しく取得できているかを評価する。

### 実験C：VADの比較

以下のVADで検出結果を比較する。

```text
Silero VAD
WebRTC VAD
```

### 実験D：閾値の比較

以下の判定閾値で検出数と話者交替との関連を比較する。

```text
0.40
0.50
0.60
0.70
0.80
```

可能な限り同一のASR結果を再利用し、閾値比較のために音声認識を再実行しない設計とする。

## 19. テスト仕様

以下のテキストを用意し、形態素解析および特徴分類を検証する。

| 入力 | 期待する特徴 |
|---|---|
| 今回の目的 | NOUN_END |
| 明日行く | VERB_END |
| これは面白い | ADJECTIVE_END |
| 昨日行った | AUXILIARY_END |
| 明日行きます | POLITE_END |
| 面白いね | FINAL_PARTICLE |
| そうだねー | FINAL_PARTICLE |
| どうするの？ | QUESTION |
| それを実装して | CONTINUATION |
| 面白いけど | CONTINUATION |
| うん | BACKCHANNEL |
| えーと | FILLER |
| 空文字列 | UNKNOWN |

実際のSudachi辞書の解析結果を確認してから分類ルールを確定する。

追加テストとして以下を実施する。

- 一つの発話で複数特徴が検出されるケース
- 同一発話の重複集計防止
- 話者ラベルの再割り当て
- 話者情報が存在しない場合
- 音声入力が存在しない場合
- 無効な音声認識結果
- セッション終了時の未確定データ
- 複数モデルの独立集計
- 既存CLIの回帰テスト

## 20. 実装順序

### Phase 1：形態素解析

- SudachiPyの導入
- 形態素解析モジュールの作成
- 発話末尾の品詞・活用形の取得
- 単体テストの作成

### Phase 2：ターン終了候補検知

- 言語的特徴の分類
- ルールベースのスコアリング
- TOML設定の読み込み
- 特徴別の集計

### Phase 3：MP3ファイル実験

- 既存のfileモードへのオプション追加
- 発話単位の解析
- 話者交替の集計
- CSV・JSONL・サマリー出力

### Phase 4：リアルタイム実験

- 既存のfreeモードへのオプション追加
- ASR確定時の逐次解析
- 検出回数のリアルタイム表示
- 検知遅延の計測

### Phase 5：評価とドキュメント

- ASRモデル比較
- VAD比較
- 判定閾値比較
- 回帰テスト
- READMEの更新

## 21. 完了条件

- MP3ファイルからターン終了候補を検出できる。
- マイク入力からターン終了候補をリアルタイム検出できる。
- 体言止めと各種終止形を区別できる。
- 特徴ごとの検出回数を集計できる。
- ターン終了候補数を重複なく計測できる。
- 話者交替数とターン終了候補数を区別できる。
- 検知遅延を計測できる。
- 複数ASRモデルの結果を比較できる。
- 判定パラメータをTOMLで変更できる。
- 既存機能が従来通り動作する。
- P2HACKS本体には依存しない。

## 22. 今回の実装対象外

- P2HACKS本体への組み込み
- FastAPIとの接続
- 帽子の起動制御
- 表情認識
- IMUとのセンサーフュージョン
- 心拍数の利用
- 独自の深層学習モデルの学習
- 発話途中のストリーミングASR
- 重複発話の音源分離

まずは既存の音声認識基盤を利用して、言語的特徴によるターン終了候補検出の有効性と限界を明らかにする。