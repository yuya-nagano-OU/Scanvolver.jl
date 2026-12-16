# GPUオンザフライ：強制終了試験で見つけたメタデータ破損の修正

> **Status (2026-12-10):** historical record, kept as written. Any pending-review wording below is superseded; see [status.md](status.md) for the review outcome.

2026-12-02。P2修正の再レビューを待つ間に、ClaudeレビューのP3「強制終了からの再開」を検査した。
Penziasの別worktree `/home/penzias/scanvolver_gpu_p3_checks_20261202`、
ブランチ `codex/gpu-p3-resilience-checks-20261202`。基点はP2最終 `a85e866`。
結果は `/home/penzias/scanvolver_gpu_p3_results_20261202`。

## 見つかった問題と修正

実GPUの計算で2ブロックを保存し、次ブロックへ進んだ0.15秒後に、試験が起動したJuliaだけをSIGKILLした。
再開前の公開readerで、`detector_hwp_modes` に `H5HG_get_obj_size: bad heap index` が発生した。
初回ログと破損した試験ファイルは `crash_checks/gpu_during_next_block/` に保存。
この試験はreaderで停止したため、旧コードの `resume=true` を直接呼んで回復できるかまでは判定していない。

同じ現象はGPUを使わない小さなHDF5ファイルでも再現した。
可変長文字列 `constant` を一度保存・flushしたあと、同じ文字列で上書きし、次のflush前にSIGKILLすると読出しが失敗する。
初期化時の保存だけにすると読める。`hdf5_heap_probe/results.json` と読出しログに記録した。

`on_the_fly.jl` は、検出器のHWP成分名を初期化時にすべて保存してflushし、
ブロックごとの同じ文字列の上書きを廃止した。成分名はビーム/HWP設定から決まり、
計算途中で更新する必要がない。HWPなし・部分実行でも、全検出器の成分名を最初から記録する。
この修正と主な試験は `1be31f1` に保存。マージ修正と対応試験は `858fdc6`。

マージ再開時も、保存された成分名が一致すれば書き直さないようにした。
保存済みブロックがあるのに成分名が食い違う場合はエラーにする。
旧形式の空マージで完了ブロックが0件の場合は、追加shardから成分名を補ってflushできる。

変更はメタデータの保存タイミングと整合性検査。ポインティング、moment、演算子、縮約、mapmakingの式は共通。
P2のworktree `/home/penzias/scanvolver_gpu_p2_20261202` は `a85e866` のまま保持した。
masterへのpush・マージはしていない。この追加修正は再レビュー待ち。

## 試験結果

主な試験はJulia 1.12.6、CUDA.jl 6.5.1、RTX A6000、物理GPU 1で実施。
GPUケースはT1のnside32/lmax64、2検出器、2スカイ、HWPなし、Float64、
60日＋70日の計11,232,000入力サンプル、全12,288画素、8ブロック。

| 試験 | 結果 |
| --- | --- |
| 保存直後、一部データの書込み後、完了マーカー前、次のマーカー保存後の4中断点 | 各43/43、計172/172 |
| 実GPUの第2ブロック保存直後にSIGKILLして再開 | 60/60。2ブロックを再利用し、8ブロックを完了 |
| 実GPUの次ブロック処理中にSIGKILLして再開 | 60/60。同じく2ブロックを再利用し、8ブロックを完了 |
| HWPなし/理想HWP、Float64/Float32、同一ビームの個別/グループ計算 | 40/40、`beam_groups.log` |
| 共通原点・部分実行の故障注入 | 20/20、`safety.log` |
| 検証付き部分マージ・後続完了・破損shard拒否 | 7/7、`verified_merge.log` |
| マージの成分名の保持・不一致拒否・旧空マージからの開始 | 7/7、`merge_modes.log` |
| 既存2 GPU出力の部分マージ・再開・異常入力 | 9/9、`partial_merge_checked.log` |

主なクラッシュ試験は14プロセス（6件をSIGKILL）、すべて期待した結果。
`crash_checks_metadata_once/summary.json`、`analysis.json`、各ログを保存した。
保存済み部分は、中断したプロセス自身が直前に保存したスナップショットとビット単位で一致。
未完了画素はreaderでNaN/ゼロに隠され、再計算後はヒット数・重み・マスクが通常実行と一致した。
通常実行との差はsky/Stokesごとのmax-over-maxで最大 **3.47e-14**。

同じ入力の通常実行2回の差も調べ、各sky/Stokesの最大が **2.55e-14**。
atomicによる加算順は決定的ではないため、独立な再計算同士のビット一致を要求しない。
このケースでは1e-12の回帰基準を通る。科学用途の許容誤差を新たに認定するものではない。

初回の「保存直後」の試験では、別実行との画素ごとの相対誤差を使い、
ゼロ付近の丸め差を失敗として拾った。保存の保持を調べる目的に合わせて、
中断直前の同一データとのビット比較に修正した。初回ログは削除していない。

主クラッシュ試験・HWP回帰・原点検査は `1be31f1` のソースで実行し、
その後のマージ修正には別途マージ試験を実施した。主試験のsrc/ext 46ファイル、
環境、試験スクリプトを `crash_checks_metadata_once/tested_source.tar.gz` に保存し、
実行時のSHA256と照合。最終ソースとの差は `parallel.jl` のマージ修正で、解析JSONにも明記する。

これは当該ストレージ上の指定中断点でのプロセス強制終了試験。
電源断や任意のHDF5 I/O中の原子性まで保証するものではなく、
ブロック単位の別ファイル化など、より強い障害耐性の設計は別の項目として残る。
他の利用者やClaudeのジョブは停止・変更していない。GPUは共有されており、速度比較は行っていない。

## 再実行

```sh
cd /home/penzias/scanvolver_gpu_p3_checks_20261202
/home/penzias/anaconda3/envs/lbs_subpix/bin/python -I \
  validation/gpu_pointing_geometry/run_checkpoint_crash_checks.py \
  --julia /home/penzias/.juliaup/bin/julia \
  --inputs /home/penzias/scanvolver_multidet_small_case_results_20261201/inputs \
  --output /home/penzias/scanvolver_p3_crash_recheck_NEW --visible-device 1

/home/penzias/anaconda3/envs/lbs_subpix/bin/python -I \
  validation/gpu_pointing_geometry/analyze_checkpoint_crash_checks.py \
  /home/penzias/scanvolver_p3_crash_recheck_NEW \
  /home/penzias/scanvolver_gpu_p3_checks_20261202

/home/penzias/anaconda3/envs/lbs_subpix/bin/python -I \
  validation/gpu_pointing_geometry/run_hdf5_mode_rewrite.py \
  --julia /home/penzias/.juliaup/bin/julia \
  --output /home/penzias/scanvolver_p3_heap_recheck_NEW
```

出力先は新しいディレクトリを指定する。SIGKILLはスクリプト自身が起動した子プロセスだけに送る。
HDF5単体試験は、上書きケースの読出し失敗と、初期化一回のケースの成功を記録する。
旧コードの破損試験は `crash_checks/`、修正後の合格試験は `crash_checks_metadata_once/` に分けて保存した。

## 次に進められるもの

1. 再開時のブロック分割を保存済み計画に固定する。ClaudeのP2再レビューでも、空きGPUメモリが変わると現在は分割が変わり、安全に拒否される点がP3として挙がった。今回の中断試験は2GiBの明示予算で行ったため、この問題を解消した試験ではない。
2. `DevicePlan` を検出器ごとに再利用し、ブロックごとの生成とManifestの読込みを減らす。
3. メモリ予算に収まらない被覆表の反復読込みと、workerごとの重複prepassを減らす。
4. 同じビームを数百検出器で共有する場合のFloat32グループ加算誤差を測る。これもP2再レビューの追加P3。現行2検出器の検査だけで多数検出器の精度を認定しない。
5. Falcons公開GPU APIへの移行案を整える。

P3の `cv.block_size` の使用と不変条件の明示的エラー化は、P2対応に含まれている。
今回でP3全体を完了扱いにはしない。ポインティングは引き続きFloat64。

作業中にClaudeのP2再レビューが届き、`a85e866` は誤りなし・P2全件解消と確認された。
今回のP3追加修正 `1be31f1`・`858fdc6` は、そのレビューの対象外であり再レビュー待ち。
