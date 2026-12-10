# 出力容量の事前チェック：Codexレビューと検証の引継ぎ

> **Status (2026-12-10):** historical record, kept as written. Any pending-review wording below is superseded; see [status.md](status.md) for the review outcome.

2026-12-04、penzias2。Claude CLIが実装した`3dd8b8c2e4430effe5b135010ecbce947d211826`をCodexがレビューした。
Claudeは実装後に利用上限で停止したため、Codexが未完の検証・証跡監査・報告を引き継いだ。
基点は`91a7627`。独立ブランチ`claude/disk-space-preflight-20261204`のみで作業し、push・マージはしていない。

## 実装差分の確認

容量計算・書込み前の停止・再開時の扱いについて、修正が必要な実装の問題は見つからなかった。
Codexによる追加変更は検証用Pythonとこの報告だけであり、`src/`と`ext/`はClaudeの実装commitから変更していない。

- checkpoint writerと見積りがchunk付きデータセットの定義を共有する。端のchunkも全サイズで数える。
- 素データに、HDF5とファイルシステムのための概算量`1MiB + 128×chunk数 + 256×検出器数 + 192×画素ブロック数 + 2×設定TOMLバイト数`を加える。
- 被覆表は検出器ごとに`8×ceil(サンプル数/coverage_block) + 12×画素ブロック数 + 64KiB`。設定・summary・workerログ等には各出力ディレクトリで別途`1MiB + 2×設定TOMLバイト数 + 256×画素ブロック数`の概算量を計上する。
- 計算はchecked Int演算で、overflowを拒否する。存在しない出力先は最寄りの存在する祖先で空きを調べ、同じfilesystemの必要量を合算する。
- 並列実行ではworker起動前に全shardと最終出力を合算する。worker側でも自分の出力を再確認する。
- 既存の事前確保済みファイルは新規必要量から除き、再開時にもう一式の容量を要求しない。従来の読取り専用検査から`r+`へ移る順序は保持される。
- ディスクの制御値は数値fingerprintに入れない。GPU数値カーネル・HWP・演算精度は変更していない。

`pointing_checkpoint_bytes`、`pointing_disk_requirement`、`disk_space_report`で見積りを調べられる。
不足時は`InsufficientDiskSpaceError`に必要量・空き・不足量が入る。実行の`disk_space_only=true`はファイルを作らず見積りを返し、
`plan_pointing_convolution(...).disk_space`にも計画の必要量が付く。`disk_space_check=false`は明示的に検査を省く設定。

これは早期診断であり、容量の予約ではない。概算のmetadata allowance、quota、他プロセスによる容量変化、後続のI/O失敗まで保証するものではない。
実体を作った境界試験と、別filesystemの扱いは注入したprobeによる試験を区別した。

## 検証手順で見つけた問題と対応

Claudeの`run_stage1.sh`はJuliaの直後に`echo`を実行していたため、Juliaが失敗しても終了コード0と記録していた。
実際に`saved_plan_resume.log`には9 pass・1 errorがあり、原因は故障注入用にコピーした入力がread-onlyだったこと。
製品コードの再開処理の失敗とは区別する。

旧ログと旧driverは証跡として残し、合格件数には含めない。Codexの`run_codex_disk_review.py`は各プロセスの終了コードを保存し、
成功したTest Summaryの存在と件数も確認する。失敗時には非0で停止する。旧失敗ログをこの判定が拒否することも確認した。
入力は新しい`codex_review/inputs/`へ独立した実体コピーを作り、コピーだけを書込み可能にした。元入力とコピーのSHA256一致・不変を確認した。

## 最終検証

**レビュー完了。関連851 assertionsが合格**（Claudeの既完了474、Codexが引き継いだ377）。実装本体の追加修正は不要。
再実行は9ジョブすべて終了コード0。内訳は新規2GPU 28、保存分割の再開107、checkpoint 29、既存並列20、部分マージ9、
hit検証7、mode metadata 7、並列プランナー19、自動プランナー151。

最終件数・各プロセスの終了コード・各ログのSHA256は`audit.json`および`codex_review/status.json`を正とする。
新しい検証はユーザー指示に従ってCUDA.jl 6.5.1のみで実行した。CUDA.jl 5は再検証していない。

対象はschema/端chunk/overflow/空きの境界/別filesystem/新規・再開の容量、単GPU・2GPU・マージ、固定計画と自動計画、
既存の保存済み分割・checkpoint・部分マージ・hit検証・mode metadataの回帰。
Python+h5pyで実際のHDF5 shape/chunk/typeからraw byte量を独立に再計算し、確保バイトと実ファイルサイズを監査する。
入力の実体性・不変、CUDA/Falcons pin、測定時の`src/`と`ext/`も照合する。

監査は122個のHDF5を確認し、現在のソースで書かれた53個のcheckpointの来歴が一致した。
checkpointの観測metadata量は、この試験範囲では設定文字列分を除いた概算余裕の最大26.7%だった。
実データのGPU回帰はlmax64/nside8〜32、確保方式のCPU試験は最大196,608画素・32検出器・4スカイ。
大検出器数の本番ファイルを実際に全確保する試験ではない。

```bash
cd /home/penzias/scanvolver_disk_space_preflight_20261204
/home/penzias/anaconda3/envs/lbs_subpix/bin/python -I \
  validation/gpu_pointing_geometry/audit_disk_space_preflight.py \
  /home/penzias/scanvolver_disk_space_preflight_results_20261204 3dd8b8c
```

```text
worktree /home/penzias/scanvolver_disk_space_preflight_20261204
results  /home/penzias/scanvolver_disk_space_preflight_results_20261204
report   docs/disk_space_preflight_codex_review_20261204.md
```

## 開発の区切り

この検証・レビューを締めた時点で、ユーザーとの合意どおり当初目的の機能開発を一区切りとする。
被覆表I/O削減等の追加最適化は開始しない。次は実際に使いたい条件での実用試験。
本番条件での科学精度・採用値の判断や、未完の他レビューを、この記録で完了扱いにはしない。
