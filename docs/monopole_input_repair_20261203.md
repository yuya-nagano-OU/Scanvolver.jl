# 単極子応答の見かけの誤差と検証入力の修復

> **Status (2026-12-10):** historical record, kept as written. Any pending-review wording below is superseded; see [status.md](status.md) for the review outcome.

2026-12-03、Codex。Claudeの「T2b-HWP 低ℓ（ℓ<2）の物理検証」で報告されたP2を調べた。

**今回の約5e-9の差は、検証用の入力と参照の不一致によるものだった。**
以前Codexが追加した故障注入テストで、symlinkをコピーしたまま書き込み、共有入力の係数2箇所を変えていた。
検証コードの不備であり、今回Scanvolverの数値本体には変更を加えていない。
係数をそろえた入力では、新旧の計算経路と理想HWPが解析解に一致した。独立レビューは未了。

## 原因を確かめたこと

1. パイプラインが読むビームのdatasetは`blm_teb`。参照と平坦性検査は`blm_teb_mmax`のb00を読んでいた。
2. 2つの表現のb00は、検出器Aだけ1e-9異なっていた。

| 対象 | b00 |
| --- | ---: |
| Scanvolverが読むAの`blm_teb` | 0.28209479277387817 |
| 参照が読むAの`blm_teb_mmax` | 0.28209479177387814 |
| 検出器Bの両dataset | 0.28209479177387814 |

3. 実際の検出器別b00を使って、単極子の右辺を解析的に計算した。
   `RHS0 = a00 Σd w_d b00_d N_dp`、`RHS2 = a00 Σd w_d b00_d Σhits exp(2iψ)`。
   保存された右辺との差は8.4e-16以下だった。
4. その右辺と実数3×3の法線行列からマップを独立に求めると、観測されたQ/T=3.4695e-9、U/T=2.8084e-9を再現した。
   予測マップと実際のマップとの差は1.3e-14以下。
   したがって、2検出器のgainが同じという解析解の前提が崩れたことが、報告された偽の構造を説明する。
5. 元になった`test_banks.jl`は、入力を`own_inputs`へ`cp`してから、入力変更検出の試験として
   `blm_teb`の最初の係数と`alm_teb`の最初の係数にそれぞれ1e-9を足していた。
   入力は`harmonics_only`などからのsymlinkで、既定の`cp`がリンクを複製したため、元の共有ファイルも書き換わった。
   `/home/penzias/scanvolver_gpu_completion_results_20261201/banks/own_inputs/`に、そのリンクが残っていた。

Claudeの`make_beam_variants.py`は`blm_teb_mmax`だけを変えており、`blm_teb`には元の係数が残っていた。
今回の独立fixtureは、両datasetを同じb00-onlyビームにした。Claudeの導出済みfixture・結果・スクリプトは保持した。

## 同じ正しい入力での再検証

lmax64、nside32、κ8、beta_order8、2検出器、2スカイ、Float64。
入力はa00だけのスカイと、両検出器で同じb00だけのビーム。解析解はT=a00*b00、Q=U=0。
下表の誤差は全sky・有効画素・T/Q/Uで最大をとり、解析解の|T|で規格化したもの。

| 経路 | HWP | 最大誤差 |
| --- | --- | ---: |
| 新しいGPUオンザフライ/raw moment | なし | 1.4e-14 |
| 従来のCPU Falcons→RingScanBuffer→正規化moment | なし | 8.8e-13 |
| 新しいGPUオンザフライ/raw moment | 理想HWP | 2.1e-15 |

HWPなしの新旧経路は、マスク・ヒット数も一致した。マップ間のmax-over-maxは8.7e-13。
比較した従来経路は、同じcheckout内の既存のRingScanBuffer・正規化moment・縮約APIを使う経路。
すべての歴史的なコミットを回したという意味ではない。
今回の報告が「Scanvolverは元から単極子を5e-9間違えていた」ことを示すものではないと確認した。

## 再発防止と入力の修復

- 書換え用のharmonic fixtureを`copy_harmonic_fixture`に集約した。
  `cp(...; follow_symlinks=true)`で実体を複製し、symlinkでないことと別inodeであることを、書込み前に検査する。
- `test_banks.jl`に、故障注入後も共有元2ファイルのSHA256が不変という検査を追加した。
- 他のHDF5破損注入テストの`cp`にも`follow_symlinks=true`を明示した。
- 今回の検証入力はすべて実体コピーで作成した。再発防止の試験は既存のリンクを読取り元に使い、新しいリンクを作らない。

共有元 `/home/penzias/scanvolver_multidet_small_case_results_20261201/inputs` は、先に2ファイルの実体を丸ごと保存してから、
故障注入の2箇所だけを復元した。修復の前後で、他のdataset・他の係数は同じことも確認した。

| ファイル・dataset（ディスクの0始まり添字） | 修復 |
| --- | --- |
| sky_alm.h5 / alm_teb[0,0,0] | 1e-9 → 0（T1のlmin=2） |
| beam_alm.h5 / blm_teb[0,0,0] | 0.28209479277387817 → 0.28209479177387814 |

バックアップ：`/home/penzias/scanvolver_monopole_results_20261203/original_inputs_before_repair/`。
この2ファイルは、前回のFloat32精度評価が記録した入力SHA256と完全に一致する。
当時の入力で結果を再現する場合は、保存したバックアップを使える。
通常の入力フォルダは復元後のバージョンになっているため、旧チェックポイントの入力fingerprintとは異なる。
入力バージョンの混在を防ぐ通常の再開チェックは引き続き有効。
Claudeの物理的に複製済みの古いbeam variantは事故状態の再現資料として残し、新しい検証は`corrected_inputs/`を使用した。

変更値・修復前後のSHA256・適用記録はバックアップ中の`restoration_plan.json`、
共有入力フォルダの`INPUT_REPAIR_20261203.json`に保存した。

## 検査と保存先

修復後の共有入力を使って再実行した検査：

| 検査 | 合格 | ログ |
| --- | ---: | --- |
| 既存symlinkからの実体コピー・書換え後の元データ保持 | 10/10 | copy_test_repaired.log |
| bounded bank・入力変更検出・config分離 | 26/26 | bank_regression_repaired.log |
| 検証付きmerge | 7/7 | verified_merge.log |
| mergeの成分名と再開 | 7/7 | merge_modes.log |
| 部分merge・異常入力 | 9/9 | partial_merge.log |

計59検査。`audit.json`は解析解との一致、コピーの独立性、復元後の共有入力が再変更されていないこと、
修復前バックアップと前回測定の入力SHA256の一致、数値本体の非変更を検証する。

- worktree：penzias2 `/home/penzias/scanvolver_monopole_20261203`
- branch：`codex/fix-monopole-response-20261203`（基点`2ef4c5d`）
- 結果：`/home/penzias/scanvolver_monopole_results_20261203`
- 事故状態の再現：`baseline/k8_b8/maps.h5`
- 事故状態の独立した入力コピー：`baseline_inputs/`。設定は`config_snapshot.toml`。
- 正しい独立入力：`corrected_inputs/`
- 正しい入力での新旧経路：`corrected_routes/`、理想HWP：`ideal/`
- 解析：`monopole_analysis.json`、監査：`audit.json`
- 使用環境：Julia 1.12.6、CUDA.jl 6.5.1、Falcons full rev `09087784b3f7aff2085b6e8d221d1c4f53e2ef82`、RTX A6000。

数値本体のsrc/ext/Project.tomlは`2ef4c5d`から変更していない。変更は検証のコピー処理、独立fixture、解析と修復手順。
push・マージは行っていない。原因の切り分けと再発防止の修正はClaudeの独立確認待ち。
2048検出器でのFloat32グループ和、大規模HDF5のI/O中断、その他の公開API・本番規模の検証は別の未解決項目。

## 再検証

保存した事故状態の入力を読み、新しい出力先に独立fixtureを作って再実行する。
`baseline_runner.jl`は、事故状態の再現で使用したClaudeの公開入口呼出しスクリプトを保存したもの。

```sh
cd /home/penzias/scanvolver_monopole_20261203
MONO_SAVED=/home/penzias/scanvolver_monopole_results_20261203
MONO_NEW=/home/penzias/scanvolver_monopole_recheck_NEW
MONO_JULIA=/home/penzias/.juliaup/bin/julia
MONO_PYTHON=/home/penzias/anaconda3/envs/lbs_subpix/bin/python

$MONO_PYTHON -I validation/gpu_pointing_geometry/prepare_monopole_fixture.py \
  "$MONO_SAVED/baseline_inputs" "$MONO_NEW/corrected_inputs"
env CUDA_VISIBLE_DEVICES=0 $MONO_JULIA -t 4 --project=validation/gpu_pointing_geometry \
  "$MONO_SAVED/baseline_runner.jl" "$MONO_SAVED/config_snapshot.toml" \
  "$MONO_SAVED/baseline_inputs" "$MONO_NEW/baseline" 0 k8_b8
env CUDA_VISIBLE_DEVICES=0 $MONO_JULIA -t 4 --project=validation/gpu_pointing_geometry \
  validation/gpu_pointing_geometry/run_monopole_routes.jl \
  "$MONO_SAVED/config_snapshot.toml" "$MONO_NEW/corrected_inputs" "$MONO_NEW/corrected_routes"
env CUDA_VISIBLE_DEVICES=0 $MONO_JULIA -t 4 --project=validation/gpu_pointing_geometry \
  validation/gpu_pointing_geometry/run_ideal_monopole.jl \
  "$MONO_SAVED/config_snapshot.toml" "$MONO_NEW/corrected_inputs" "$MONO_NEW/ideal"
$MONO_PYTHON -I validation/gpu_pointing_geometry/analyze_monopole.py \
  "$MONO_NEW" "$MONO_SAVED/baseline_inputs"
```
