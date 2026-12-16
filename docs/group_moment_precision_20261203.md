# Float32グループ和をFloat64で積む修正

> **Status (2026-12-10):** historical record, kept as written. Any pending-review wording below is superseded; see [status.md](status.md) for the review outcome.

2026-12-03、Codex。ユーザー指示で、同じビームを共有する多数の検出器のグループ合算を修正した。
**2048検出器でQ/Uの追加誤差は約5.5分の1になり、個別Float32計算と同程度の精度に戻った。**
関連151検査と全12ケースの測定・監査が完了。Claudeもコードと測定マップを独立に確認し、P3解消・新しい指摘なしと判断した。

## 変更

- 検出器間のweighted momentの和だけをComplexF64で積む。重みの乗算から加算までFloat64。
- 演算子を作る前に、最後の検出器のmoment配列へ一度だけComplexF32として書き戻す。ℓタイルのループの外で行い、変換用の追加GPU配列は作らない。
- 検出器ごとのmoment、演算子、縮約は指定したFloat32のまま。ポインティングとmapmaking統計量は従来どおりFloat64。
- Float64実行では、合計をそのまま使う。個別実行ではグループの合計配列を作らない。
- HWPの全モードに適用する。合計の型をpayload見積りへ反映し、予算が小さい場合は画素ブロックを分割する。
- HDF5とsummaryに`group_moment_precision`を保存。Float32のグループ実行はfingerprint設定にも`group_moment_accumulation = "Float64.v1"`を記録する。従来からの数値ソースSHA256の検査も含め、旧コードの途中結果との混在を拒否する。

数値本体の変更は`ext/gpu_pointing/on_the_fly.jl`と`pixel_blocks.jl`の2ファイル。
実装commitは`6fa6e9b`。その後の変更は検査・解析・監査・文書だけで、数値本体は変えていない。

## 条件と誤差の定義

lmax64、nside32、κ8、beta_order8、2スカイ、各検出器1日1Hz。同じビームを全検出器で共有する。
検出器の位置・姿勢・開始日・重みは前回の多数検出器評価と同じ式。
修復済みの共有入力から実体コピーを作り、全ケースで同じバイト列を使った。
旧コード`1bbe5d6`のFloat64グループ・Float32個別・Float32グループと、新コードのFloat32グループを比較した。

「追加誤差」は、RMS(m32_group − m32_individual)/RMS(m64)をStokesごとに計算し、2スカイの最大をとる。
下表はさらにQ/Uの最大。対Float64の総誤差を何倍も改善したという意味ではない。

| 条件 | 旧グループのQ/U追加誤差 | 新グループのQ/U追加誤差 |
| --- | ---: | ---: |
| HWPなし・2048検出器 | 2.989e-06 | 5.455e-07 |
| HWPなし・512検出器 | 6.262e-07 | 3.198e-07 |
| 理想HWP・512検出器 | 4.023e-07 | 3.670e-07 |

2048検出器の対Float64のRMS比：

| 計算 | T | Q | U |
| --- | ---: | ---: | ---: |
| Float32個別 | 2.177e-06 | 2.229e-06 | 2.192e-06 |
| 旧Float32グループ | 2.130e-06 | 2.660e-06 | 2.500e-06 |
| 新Float32グループ | 2.131e-06 | 2.176e-06 | 2.127e-06 |

残るFloat32の総誤差は約2.2e-6。512検出器では旧グループの総RMSが小さい成分もあるが、グループ化による追加誤差は減り、新方式は個別Float32と同程度になった。
全12ケースでマスクが一致し、有効画素は12,288。ヒット数と重みの和はビット一致。
検出器ごとの位相統計量と正規化統計量も監査の閾値内で一致した。

## 時間とメモリ

同じRTX A6000のGPU 0で逐次実行。各プロセスは同じ精度・HWPの2検出器全マップをwarmupしてから計測した。
GPU 1では別のジョブも稼働していた。各1回の測定なので、1〜3%の時間差は参考値として扱う。
GPUピークは0.2秒ごとのprocess memoryの標本で、CUDA contextとpoolを含み、厳密なhigh-water markではない。

| 条件 | 旧グループ 秒 | 新グループ 秒 | 時間比 新/旧 | GPU標本ピーク MiB 旧→新 | moment payload MiB 旧→新 |
| --- | ---: | ---: | ---: | ---: | ---: |
| HWPなし・2048検出器 | 78.5 | 80.9 | 1.031 | 790→822 | 76.50→114.75 |
| HWPなし・512検出器 | 19.6 | 20.1 | 1.028 | 790→822 | 76.50→114.75 |
| 理想HWP・512検出器 | 76.4 | 77.4 | 1.013 | 1462→1686 | 433.50→650.25 |

2048検出器のFloat32個別は226.1秒で、新グループ80.9秒は約2.8倍速い。
測定時の予算は8GiBで全ケース8ブロック。2GiBの統合試験では、HWPのグループ用配列を含めると分割数が増えたが、マップと統計量は一致した。
高解像度・HWP5モードでも予算内に分割されることは、nside512/lmax1024のメモリ計画試験で確認した。

## 検査・独立レビュー

| 検査 | 合格 |
| --- | ---: |
| グループ加算の残差・メモリ（CUDA 6） | 18 |
| 既存の同一ビーム合算（Float32/64、HWPなし/理想） | 40 |
| 全HWPモード・Float32の精度記録・再開 | 49 |
| 既存メモリ計画・精度別計画 | 6＋10 |
| 同じ残差・メモリ検査（CUDA 5） | 18 |
| CUDA 5のグループHWP統合 | 10 |

計151項目。追加テストは初回にHDF5の名前解決、ブロック数が変わる場合の演算子回数比較を修正しており、最終ログを集計した。途中の失敗ログも保存している。
検証環境はJulia 1.12.6、CUDA.jl 5.11.3/6.5.1、Falcons 1.1.0（full rev `09087784b3f7aff2085b6e8d221d1c4f53e2ef82`）。

Claudeは`e63b65f`までのコードを確認し、自分のスクリプトで全12測定マップの誤差を再計算した。P3は解消、新しい指摘なし。
151検査はログで確認し、Claude自身では再実行していない。レビューの写しは`claude_review_20261203.md`に保存し、SHA256を監査へ記録した。
元ノートは「Float32グループ和のFloat64修正のClaudeレビュー」。

精度の実測はlmax64/nside32まで。高解像度の科学精度、実ビーム・別々のビームを持つ多数グループ、Bモードなどの採用基準は別の検討項目。

## 保存先と再実行

- worktree：penzias2 `/home/penzias/scanvolver_float64_group_moments_20261203`
- branch：`codex/float64-group-moments-20261203`（基点`1bbe5d6`）
- 結果：`/home/penzias/scanvolver_float64_group_moments_results_20261203`
- 主実装：`6fa6e9b`、主測定の新コード：`e1c9917`と`e63b65f`。最終保存commitは`audit.json`参照。
- `analysis.json`：全3条件・12ケースの精度、統計量、時間、GPU標本ピーク。
- `audit.json`：151検査、実行時のソースとruntimeの保存、入力・マップのSHA256、同一GPU、Claudeレビューの写しを照合。
- `measurements/*.source.tar.gz`：各測定時のソース・環境。最終の解析と監査コードは現在のブランチを使う。
- `inputs/`：独立した実体コピー。共有元のSHA256が検査後も不変であることを確認。
- `final_source.tar.gz`：最終ソースと再実行用入力・環境の保存資料。

新しい出力先で12ケースを再測定する例（既存結果の上書きはしない）：

```sh
cd /home/penzias/scanvolver_float64_group_moments_20261203
GROUP_SAVED=/home/penzias/scanvolver_float64_group_moments_results_20261203
GROUP_NEW=/home/penzias/scanvolver_group_precision_recheck_NEW
GROUP_PYTHON=/home/penzias/anaconda3/envs/lbs_subpix/bin/python
mkdir "$GROUP_NEW"
$GROUP_PYTHON -I validation/gpu_pointing_geometry/prepare_group_accumulation_inputs.py   "$GROUP_SAVED/inputs" "$GROUP_NEW/inputs"
$GROUP_PYTHON -I validation/gpu_pointing_geometry/run_group_accumulation_study.py "$GROUP_NEW"
$GROUP_PYTHON -I validation/gpu_pointing_geometry/analyze_group_accumulation.py "$GROUP_NEW"
```

前提：修正前のworktreeが`1bbe5d6`、両worktreeのJulia環境が保存版どおりであること。
この作業でmain・既存worktree・共有入力・Claudeのコードは変更していない。push・マージなし。
