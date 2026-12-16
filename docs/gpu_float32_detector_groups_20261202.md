# 同一ビームを多数検出器で共有する場合のFloat32精度

> **Status (2026-12-10):** historical record, kept as written. Any pending-review wording below is superseded; see [status.md](status.md) for the review outcome.

2026-12-02。ClaudeのP2再レビューの追加P3に対する測定。
**条件はlmax=64・nside=32の小規模全マップ。lmax=1024・nside=512の精度を検査した結果ではない。**

32・128・512検出器について、Float64のグループ計算を参考値に、Float32の個別計算とグループ計算を比較した。
本条件では、512検出器まで増やしてもグループ化でRMS誤差が増大する傾向はなかった。
Float32全体の参考値からのRMS誤差比は約2.1〜2.2e-6。科学用途の採用誤差は未決。

## 条件と測り方

- worktree：penzias2 `/home/penzias/scanvolver_gpu_float32_groups_20261202`
- branch：`codex/gpu-many-detector-float32-20261202`
- 測定コード：`ba3199d`。数値本体の基点は`eca264a`で、src/ext/Project.tomlを変更していない。
- 結果：`/home/penzias/scanvolver_gpu_float32_groups_results_20261202/study`
- Julia 1.12.6、CUDA.jl 6.5.1、Falcons 1.1.0、URLフルrev `09087784b3f7aff2085b6e8d221d1c4f53e2ef82`固定。
- T1の合成スカイ2個とビームAを使用。lmax64、nside32、bnmax4、κ8、beta_order8、全12,288画素。
- 32/128/512検出器。全検出器が`beam_index=1`を共有し、位置・姿勢・重み・開始時刻は異なる。以前の`benchmark_scaling.jl`と同じ決め方で、検出器数を増やしても先頭の検出器の条件は変えない。
- 各検出器1日・1Hz。開始時刻を1年の中に分散。512検出器で44,236,800入力サンプル。各検出器1年の測定ではない。
- HWPなしと理想HWP。理想HWPは0.5 rad/s、初期角0.25 rad、検出器オフセットは0.17/-0.29 rad。
- Float64は全体の高精度経路。Float32はmoment・演算子・縮約の精度で、ポインティング・幾何・統計量はFloat64のまま。
- 各条件をFloat64グループ、Float32個別、Float32グループの3経路で比較（18ケース）。全マップのwarmupを各経路で先に実行。
- HWPなしは物理GPU 0、理想HWPは物理GPU 1（ともにRTX A6000）。各HWP条件の3経路は同じGPUで実行。

Float64は同じ実装の高精度経路であり、今回新しい独立TOD参照を作ったわけではない。
同一ビームの代数と物理は、別途ClaudeのP2再レビューで独立なlitebird_sim参照と照合されている。

## 精度

下表は、各sky/Stokesについて計算した指標の最大。RMS比は`RMS(m32-m64)/RMS(m64)`、
max-over-maxは`max|m32-m64|/max|m64|`。ゼロ付近の画素ごとの相対誤差は使わない。

| HWP | 検出器 | RMS比：個別 | RMS比：グループ | max-over-max：個別 | max-over-max：グループ |
| --- | ---: | ---: | ---: | ---: | ---: |
| なし | 32 | 2.2132e-06 | 2.2114e-06 | 3.3504e-06 | 3.4119e-06 |
| なし | 128 | 2.1871e-06 | 2.1684e-06 | 3.4773e-06 | 3.4083e-06 |
| なし | 512 | 2.1940e-06 | 2.1312e-06 | 3.3267e-06 | 3.3951e-06 |
| 理想 | 32 | 2.1736e-06 | 2.1718e-06 | 3.3428e-06 | 3.3426e-06 |
| 理想 | 128 | 2.1772e-06 | 2.1734e-06 | 3.3280e-06 | 3.3377e-06 |
| 理想 | 512 | 2.1921e-06 | 2.1733e-06 | 3.3671e-06 | 3.4351e-06 |

各sky/Stokesで「グループ計算のRMS誤差 / 個別計算のRMS誤差」を比較した最大比は **1.000774**。
RMSが完全に同じという意味ではなく、最大誤差も少し変わる。たとえばHWPなし・512検出器の
max-over-maxは個別3.3267e-6、グループ3.3951e-6だった。

グループ計算と個別計算の差自体のmax-over-maxは、最大1.414e-6。
この差には、raw moment和の丸め、検出器ごとの演算子を先に作るか後に作るかの丸め、
別実行のatomic加算順の差が含まれる。グループ和だけの誤差を単独に分離した値ではない。

全18ケースが完了し、独立prepassのブロック別ヒット数照合もすべて完了。
比較対象のマスク・整数ヒット数・重みは一致し、Float64の偏光統計量・逆条件数も1e-12以内で一致した。
`analysis.json`には各sky/Stokesの値、RMSで規格化した絶対誤差の50/95/99/100%点、
逆条件数の区間別の誤差、weighted RHSの差も保存している。

このケースではグループ和をFloat64へ変える必要性を示す誤差増大は観測されなかった。
科学的な許容誤差や高lmaxで同じ結論になるかは、この結果から決めない。

## 所要時間

全マップwarmup後の各1回のAPI呼出し時間。ファイル保存と後処理を含む。
HWPなし/ありは別GPUで並行したため、条件間の厳密な性能比較ではなく、測定値の記録。

| HWP | 検出器 | Float64グループ [s] | Float32個別 [s] | Float32グループ [s] |
| --- | ---: | ---: | ---: | ---: |
| なし | 32 | 7.27 | 4.05 | 1.86 |
| なし | 128 | 25.13 | 14.16 | 5.51 |
| なし | 512 | 100.23 | 56.83 | 19.85 |
| 理想 | 32 | 21.67 | 16.97 | 5.96 |
| 理想 | 128 | 76.34 | 67.17 | 20.04 |
| 理想 | 512 | 303.22 | 269.95 | 77.40 |

512検出器では、Float32個別→グループがHWPなし56.83→19.85秒（約2.86倍）、
理想HWP269.95→77.40秒（約3.49倍）。Float64グループ→Float32グループは、
HWPなし100.23→19.85秒（約5.05倍）、理想HWP303.22→77.40秒（約3.92倍）。
この測定は1ビームを512検出器で共有する条件。以前の128検出器・2ビームの測定とは条件が異なる。

段階時間では、HWPなし・512検出器のFloat64グループは100.23秒中momentが87.47秒、
幾何が0.90秒、演算子が0.42秒だった。ホストの段階タイマーなので、非同期GPU処理の待ち時間が
別の段階に入る場合がある。生の段階時間は`analysis.json`と各`measurement.toml`に保存。

## 保存・再実行・残る範囲

`provenance.json`と`tested_source.tar.gz`に実行時ソース、環境、入力SHA256、GPUの情報を保存。
`audit.json`では18ケース、入力ファイル、保存ソースと現在の数値本体の一致を検証し、
主解析とは別の式（ベクトルノルム）でRMS比も再計算した。数値本体の変更、push、マージはない。

```sh
cd /home/penzias/scanvolver_gpu_float32_groups_20261202
/home/penzias/anaconda3/envs/lbs_subpix/bin/python -I \
  validation/gpu_pointing_geometry/run_many_detector_precision.py \
  --julia /home/penzias/.juliaup/bin/julia \
  --inputs /home/penzias/scanvolver_multidet_small_case_results_20261201/inputs \
  --output /home/penzias/scanvolver_float32_groups_recheck_NEW \
  --visible-devices 0 1 --counts 32 128 512

/home/penzias/anaconda3/envs/lbs_subpix/bin/python -I \
  validation/gpu_pointing_geometry/audit_many_detector_precision.py \
  /home/penzias/scanvolver_float32_groups_recheck_NEW \
  /home/penzias/scanvolver_gpu_float32_groups_20261202 \
  --inputs /home/penzias/scanvolver_multidet_small_case_results_20261201/inputs
```

出力先は新しいディレクトリを指定する。測定プログラムは自身のプロセスを通常実行し、終了シグナルは送らない。
計算コードと依存関係の固定は、既存のGPU検証環境と同じ。

残るのは、lmax1024/nside512等の本番相当条件での精度、実装置ビーム、非理想HWP/Fourier表、
極端な重みや検出器配置、科学的なBモード等の許容誤差。今回の追加P3に対する小規模評価は完了したが、
Float32の科学的採用を承認したものではない。

作業中にClaudeの`eca264a`へのP3レビューが届き、メタデータ修正の正しさが確認された。
別のP2として、大規模HDF5の書込み/flush中の終了でchunk索引が壊れうる点と、作成時の事前確保案が記録された。
また、成分名取得のための余分なビーム準備がP3として挙がった。これらは今回の通常計算での精度評価と別の未対応項目。
今回の測定・解析スクリプト自体の独立レビューも別途必要。
