# GPUチェックポイント再開時に保存済みブロック分割を使う

> **Status (2026-12-10):** historical record, kept as written. Any pending-review wording below is superseded; see [status.md](status.md) for the review outcome.

2026-12-03、penzias2で実装・検証。ClaudeのP3「再開時の分割がGPUの空きメモリで変わる」への対応。
基点は大規模HDF5の事前確保・読取り専用拒否の最終`867f780`。その修正とFloat64グループ和を保持している。
実装は`35e6237`、検査追加は`2a15d1b`。独立レビューは未実施。push・マージなし。

## 変更後の再開

従来は、再開時にも空きメモリから画素ブロックとlタイルを選び直していた。
元の分割を処理できるだけのメモリがあっても、別の分割を選ぶとfingerprintが変わり、再開を拒否していた。
これはマップを誤らせる問題ではなく、計算済みのブロックを使って続行できなくなる問題。

新しい動作は次のとおり。

1. 既存ファイルを`r`で開き、provenanceのSHA256と保存されたfingerprint、`pixel_blocks`とprovenance内の分割が一致することを検査する。
2. 保存済みの分割と実際の`l_tile`を読み、全画素の連続・重複のない被覆、リングとの対応、添字制限を検査する。
3. 現在のGPU予算に対して、その固定計画のpayloadを見積もる。収まらなければ必要量と予算を示し、**書込みモードで開く前に停止**する。
4. 元の分割・タイルを使ってfingerprintを作り、従来どおり入力・設定・ソース・バージョンを厳密に照合してから再開する。

`band_rings`、`max_pixels`、要求した`l_tile`は新規計算の分割を選ぶための引数。
再開時は保存済みの分割・実タイルが優先する。`device_budget_bytes`は引き続き現在の制限として扱う。
被覆表の粒度、chunk容量、workspace、スカイバッチ、検出器順序、設定や入力を変えて互換性検査をすり抜ける仕組みは追加していない。
ソースを編集した後に旧実行をそのまま再開できるようにする変更でもない。

summaryには`block_plan_source=checkpoint/automatic`、実際の`l_tile`、`requested_l_tile`、`requested_max_pixels`を記録する。
`band_rings`は渡された値であり、再開時の実際の境界は保存された`pixel_blocks`を見る。
本体の差分は`checkpoint.jl`、`pixel_blocks.jl`、`on_the_fly.jl`のみ。GPUの計算カーネルや合算精度は変更していない。

## 検証

新規の単体70項目とGPU統合107項目を、CUDA.jl6.5.1・5.11.3の両方で検査した。
各環境177項目、両環境の新規354項目と既存回帰466項目の計820項目が合格し、最終監査も完了。
既存pixel plannerの12632 assertionsはこの820とは別集計。強制終了6ケースを含む14ジョブも全件成功した。

- 単体：Float64/Float32・HWPのバッファ見積り、保存された全画素被覆、境界・リング・lタイル・digest・保存レイアウトの不正、必要量未満の予算を検査。
- 新規GPU：lmax64/nside8、2検出器・2スカイ・各1日1Hz、HWPなしFloat64/Float32と理想HWP Float64。73画素以下の12ブロック。
- 部分実行で2ブロックを確定し、予算を2GiB→1GiBとして3ブロック目まで再開、その後3GiBで完了した。要求する分割・タイルを変えても元の分割と実タイル4を保持した。
- **予算だけを変える検査も実施。** 最初の自動分割が73画素になる予算で開始し、他の分割指定を変えずに予算を2GiBへ増やした。従来の自動plannerなら別の分割になるが、保存済み12ブロックを使って再開・完了した。
- 確定済みのマップ・ヒットをビット単位で保持。全実行と再開後のマップ、RHS、ヒット、重み、HWP成分名を比較した。許容値はFloat64で1e-12、Float32で3e-5。
- 予算不足、設定・入力・coverage粒度の不一致、保存レイアウト破損は、チェックポイントと被覆表の全ファイルSHA256を保持して拒否した。
- 既存のlmax64/nside32のチェックポイント、HWPなし/ideal/Mueller/Fourier、2GPU・部分マージ・検証済みマージも回帰検査した。
- 既存の強制終了試験は所有する子プロセス6ケースを停止し、14ジョブで保存・再開を確認する。保存4ケースは各43項目、実GPU2ケースは各60項目。

各ケースの実測誤差、検査数、source/Manifest/input SHA256、最終commitは結果ディレクトリの`audit.json`に記録する。
今回の全実行対再開のマップmax-over-maxは、Float64で最大7.3e-15、Float32でCUDA6が3.19e-6、CUDA5が2.91e-6。
Float32の再計算部分は既存の3e-5回帰基準で比較し、ビット一致を要求しない。確定済み部分の保持とは分けて検査した。
旧pixel plannerの既存12632 assertionsは別集計にし、新規検査数を水増ししない。
最初の単体試験は故障注入用の属性上書き方法がHDF5.jlに合わず停止した。fixtureで対象属性を削除してから再作成し、修正版を新規ディレクトリで検査した。
追加CUDA5回帰の初回呼出しはreference引数が不足し、計算前に停止した。元ログを残し、正しい4引数で再実行した。

入力は前回の検証用入力から独立した実体コピーを作り、原本とコピーのSHA256一致を確認して使う。
書換える不正入力fixtureも実体コピーにした。シンボリックリンクは作成していない。
CUDA5追加回帰の参照は、前回のFloat64グループ和検査のCUDA6マップを読取り専用で使う。

環境：Julia1.12.6、CUDA.jl6.5.1 / 5.11.3、Falcons1.1.0（rev `09087784b3f7aff2085b6e8d221d1c4f53e2ef82`）、RTX A6000×2、driver535.309.01。
予算変動はプロセスへの`device_budget_bytes`指定で再現した。GPUを埋める負荷ジョブは投入せず、他のジョブ・schedulerへシグナルを送っていない。

## 場所と再実行

```text
worktree /home/penzias/scanvolver_resume_saved_plan_20261203
branch   codex/resume-saved-plan-20261203
results  /home/penzias/scanvolver_resume_saved_plan_results_20261203
```

```bash
cd /home/penzias/scanvolver_resume_saved_plan_20261203
/home/penzias/.juliaup/bin/julia --startup-file=no \
  --project=validation/gpu_pointing_geometry \
  validation/gpu_pointing_geometry/test_saved_pixel_plan.jl NEW_UNIT_OUTPUT
/home/penzias/.juliaup/bin/julia --startup-file=no \
  --project=validation/gpu_pointing_geometry \
  validation/gpu_pointing_geometry/test_saved_plan_resume.jl \
  validation/multidetector_small_case/config.toml PHYSICAL_INPUT_COPY NEW_GPU_OUTPUT
/home/penzias/anaconda3/envs/lbs_subpix/bin/python -I \
  validation/gpu_pointing_geometry/audit_saved_plan.py \
  /home/penzias/scanvolver_resume_saved_plan_results_20261203
```

この変更は、保存分割が今の予算に収まる場合に再開できるようにするもの。
保存分割自体が収まらない場合に自動で細分化・移行する機能は含まない。
HDF5事前確保の容量コストと、中断試験の適用範囲は`checkpoint_early_allocation_20261203.md`を参照。

## 残る改善候補

DevicePlanとManifestの繰返し構築、キャッシュ外の被覆表の再読込、Falcons公開APIへの移行は残る。
成分名取得のためのビーム準備については、`prepare_hwp_blm`が実ビーム係数に対してゼロの成分を除くため、設定だけから現在と同じ`modes`を決めることはできない。
全検出器を最初のビームの成分名で置き換えるとメタデータを誤る可能性がある。ここは別の設計・測定で進める。
