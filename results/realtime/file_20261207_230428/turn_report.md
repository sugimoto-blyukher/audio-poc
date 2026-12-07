# ターンテイキング検知・計測レポート

## 実験設定

- 判定閾値 (`threshold`): `0.60`
- 話者交替判定ウィンドウ (`transition_window_ms`): `2000 ms`
- フィラー除外 (`exclude_fillers`): `True`
- 相づち除外 (`exclude_backchannels`): `True`
- SudachiPy 分割モード (`split_mode`): `C`

> 注意: 話者交替回数は自動話者識別による推定値であり、人手による正解ラベルとは区別されます。

## モデル別サマリー

| モデル | 総発話 | 有効 | 判定不能 | 候補数 | 候補率 | 話者交替(全) | 話者交替(相づち除) | 候補後交替 | 候補後交替率 | 候補/分 | 平均解析(ms) | 遅延種別 | 平均遅延(ms) | p95遅延(ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `faster-whisper-small-int8` | 10 | 10 | 4 | 0 | 0.000 | 3 | 3 | 0/0 | N/A | 0.00 | 0.318 | offline | 2511.3 | 3449.7 |

## 言語的特徴別の検出回数と話者交替

| モデル | 特徴 | 検出回数 | 候補ウィンドウ内話者交替数 |
| --- | --- | ---: | ---: |
| `faster-whisper-small-int8` | `AUXILIARY_END` | 1 | 1 |
| `faster-whisper-small-int8` | `FINAL_PARTICLE` | 3 | 1 |
| `faster-whisper-small-int8` | `CONTINUATION` | 3 | 2 |
| `faster-whisper-small-int8` | `UNKNOWN` | 4 | 0 |
