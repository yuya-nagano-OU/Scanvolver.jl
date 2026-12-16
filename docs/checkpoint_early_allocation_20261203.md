# 大規模HDF5チェックポイントの事前確保と中断再開

> **Status (2026-12-10):** historical record, kept as written. Any pending-review wording below is superseded; see [status.md](status.md) for the review outcome.

2026-12-03、penzias2で実装・検証。Claudeの追加P2（本番サイズの書込み・flush中に終了するとchunk索引が壊れる）への対応。
独立レビュー待ち。push・マージはしていない。

## 変更と互換性

基点はFloat32グループ和をFloat64で累積する修正の`08328179815802589e005f89906c3e20f11343da`。
本体で変更したファイルは`ext/gpu_pointing/checkpoint.jl`だけ。計算精度、GPUカーネル、スケジューラ、終了処理は変更していない。

1. 9個のchunk付き出力データセットと`prepass_expected_hits`を`alloc_time=:early`で作る。初期化完了時に属性`checkpoint_chunk_allocation=early`を書いてflushする（`f7a876b`）。
2. 再開時に、属性の文字列だけでなく実際のHDF5作成プロパティを確認する。incremental形式は新規出力を使うよう明示的に拒否する。旧形式の健全なファイルは公開readerで引き続き読める。移行・救済による書換えは行わない。
3. 既存ファイルは最初に`r`で開き、fingerprint・形状・割当方式・コミット/検証フラグを検査して閉じる。成功した場合だけ`r+`で開く（`67491e5`）。

3が必要だった理由は、実際に破損した旧ファイルでは、`r+`で開いて即座に例外で拒否するだけでもclose時にファイル末尾が変わったため。
最終版では、同じ破損ファイルの独立コピーを拒否した前後でSHA256が一致した。共有原本も一致している。
検査用コピーのみを書込みモードで試し、原本は保存した。

既存のfingerprint検査は維持している。新旧ソースでfingerprintが異なる通常の再開に加え、fingerprintが一致しうる旧マージ出力でも作成プロパティにより拒否する。
並行writerの新規サポートや既存チェックポイントの自動修復は含まない。

## 大規模の保存試験

- 配置：3,145,728画素（nside512相当）、32検出器、4スカイ、2048画素/ブロック、1536ブロック。
- CPU上で実際の`open_checkpoint`、`store_expected_hits!`、`commit_block!`を使い、既知の決定的な値を書く。保存部分の合成試験なのでlmax・HWP信号は使わない。
- 中断ごとに公開`read_pointing_hdf5`で全9データセットを読み、確定ブロックの値・SHA256、未確定部分のmaskを確認する。
- 作成直後と中断後に全10データセットのchunk数・全chunkアドレス/サイズのSHA256を比較する。事前確保方式では一致し、ファイルの拡張はない。
- 最後に再開して全1536ブロックを完成させる。下表5試験の最終データのブロックSHA256列は完全一致した。
- シグナルは、各driverが今回`subprocess.Popen`で起動した自分の子プロセスだけに送る。既存ジョブ、プロセス群、schedulerへは送らない。

| 方式 / source | 停止条件 | 記録した試行 | 実際にSIGKILLで終了 | 正常終了 | 破損 |
| --- | --- | ---: | ---: | ---: | ---: |
| incremental / `0832817` | 書込み/flush前の通知後に短い遅延 | 32 | 32 | 0 | 0 |
| early / `f7a876b` | 同上 | 32 | 32 | 0 | 0 |
| incremental / `0832817` | 最初のコミット後、独立timerで0.05〜3秒 | 16 | 16 | 0 | 1 |
| early / `f7a876b` | 同上 | 16 | 15 | 1 | 0 |
| early＋読取り専用事前検査 / `67491e5` | 同上 | 8 | 8 | 0 | 0 |

合計は旧方式48回のSIGKILLで1件の破損、新方式55回のSIGKILLで破損なし。
timerはstdoutの読み取りとは独立して動かす。通知直後の停止だけでは拾えない、連続書込み/flush中の停止を含める意図である。
ただし各SIGKILLがHDF5の特定の内部命令中だったとは断定しない。プロセス終了時のSIGKILLも件数に含む。
これは失敗率の統計推定や、あらゆる中断からの復旧の証明ではない。

旧方式の実際の破損は`baseline_random_io/checkpoint_1.h5`、trial7で再現した。
`/hits`の全読み出しが次のエラーになる：

```text
addr overflow, addr = 3314961178, size = 8192, eoa = 3313535770
```

索引の指すchunkが記録されたファイル末尾EOAの外にある。
この原本のSHA256は`4782ed7ec9020ede27e5ee485a8388e68ff390cbec7aeb9035e5560cd475e404`。
旧writerでの再開を独立コピー上で試すと失敗し、HDF5のcleanup中にSIGSEGV（returncode -11）となった。
最終版の読取り専用検査は、別の独立コピーをArgumentErrorで拒否し、原本・コピーともSHA256を保持した（`readonly_rejection_probe/result.json`）。

### 検証driverの修正履歴

初版driverは「SIGKILLを要求した」ことを「実際にSIGKILLで終了した」こととして扱っていた。
書き終わってtimerより先に正常終了した試行で、保存データの全検査は成功していたがdriverのassertが失敗した。
保存済みのcheck TOML・完了状態・全chunkアドレスを再検査して集計した（`candidate_random_io_finalization.log`）。HDF5の再書込みはしていない。

最新版の8試行の途中でも、pollとsend_signalの間に子プロセスが完了する競合が起きた。
そのwriterは`ALL_DONE`まで出力したが終了コードは記録されていないため、件数・正常終了のどちらにも加えていない。
6件の既存statusをそのまま保存し、完成したファイルを全読み出しで検証してから、新しい別ファイルで残り2試行を行った。
`status_before_resume.json`・`recovered_completed_file.toml`と元ログを保存している。
最終driverは実際のwaitのreturncodeでSIGKILLを判定する（`300a31e`）。未記録の終了コードは推定しない。

## 初期化と容量のコスト

同じ配置、warmup後の各1回の測定：

| 方式 | 初期化時間 | 作成直後の論理サイズ | 実ディスク割当 |
| --- | ---: | ---: | ---: |
| incremental | 0.0103秒 | 664,522 bytes | 667,648 bytes |
| early | 4.2665秒 | 4,897,431,274 bytes | 4,897,431,552 bytes |

別のearly初期化では約3.9〜4.5秒。計測中は検証を並行実行したため、厳密な性能比較のベンチマークではない。
作成直後から最終領域約4.9GBが必要になる。複数GPUのshardも全形状を持つので、**各shardと最終マージ出力それぞれに全領域が必要**。
検出器数に比例する保存量自体は今回減らしていない。空き容量は初期化前に確保する。

小さい単体ファイルではHDF5が末尾の未使用metadata paddingを1536bytes切り詰めた。
したがって「ファイルサイズ完全一致」を要件にせず、**拡張なし・chunk数/アドレス/サイズ不変・全chunk終端が実ファイル内・全読み出し成功**を検査している。

## 最新本体に対する回帰検査

`67491e5`以後、本体ソースは変更していない。以下の合計469項目が合格。
前の版での重複した合格や、大規模試行の件数はこの469に加算していない。

| 検査 | Pass |
| --- | ---: |
| 事前確保・全chunk・未確定mask・再開・旧形式保持（CUDA6環境） | 40 |
| 実際の破損旧ファイルの読取り専用拒否 | 2 |
| Float32グループ化、HWPなし/ideal/Mueller/Fourier、再開 | 49 |
| 2GPU分割・マージ・不正条件・再開 | 20 |
| 部分マージ | 9 |
| 検証済みマージ | 7 |
| 事前確保の単体検査（CUDA5環境） | 40 |
| CUDA5 GPU統合 | 10 |
| 保存中断・再開4ケース | 172 |
| 実GPUの中断・再開2ケース | 120 |
| 合計 | 469 |

実GPU側の基準設定はlmax64・nside32。大規模合成保存試験と区別する。
既存crash driverは14ジョブ（うち自分のworkerへの強制終了6ケース）、`all_checks_passed=true`。
公開reader、再開出力、2GPU shard、新規マージ出力の実際の割当方式も検査した。
sky/beamは前回の検証用入力から独立した実体コピーを用い、元とコピーのSHA256一致を監査した。シンボリックリンクは作成していない。

環境：Julia1.12.6、CUDA.jl6.5.1 / 5.11.3、Falcons1.1.0（rev `09087784b3f7aff2085b6e8d221d1c4f53e2ef82`）、RTX A6000×2、driver535.309.01、ローカルext4。
詳細なManifestとsource hashは結果ディレクトリの`audit.json`に記録する。

## 再実行と成果物

```text
worktree  /home/penzias/scanvolver_checkpoint_allocation_20261203
branch    codex/checkpoint-early-allocation-20261203
results   /home/penzias/scanvolver_checkpoint_allocation_results_20261203
```

監査（既存HDF5は読取り専用。audit.jsonのみ更新）：

```bash
cd /home/penzias/scanvolver_checkpoint_allocation_20261203
/home/penzias/anaconda3/envs/lbs_subpix/bin/python -I \
  validation/gpu_pointing_geometry/audit_checkpoint_allocation.py \
  /home/penzias/scanvolver_checkpoint_allocation_results_20261203
```

新しい出力ディレクトリでの単体・大規模試験：

```bash
/home/penzias/.juliaup/bin/julia --startup-file=no \
  --project=validation/gpu_pointing_geometry \
  validation/gpu_pointing_geometry/test_checkpoint_allocation.jl NEW_UNIT_OUTPUT
/home/penzias/anaconda3/envs/lbs_subpix/bin/python -I \
  validation/gpu_pointing_geometry/run_checkpoint_allocation_stress.py \
  NEW_STRESS_ROOT candidate 16 random_io
```

大規模試験は1ファイル約4.9GB、readerが数GB以上のRAMを使う。正常完了または破損後に別ファイルを作るので、試行数と空き容量に余裕を持たせる。
baselineは基点worktreeのソースを使うため、そのworktreeも必要。
当初試験のdriverは`phase_driver_snapshot.py`、`random_driver_snapshot.py`、`followup_driver_snapshot.py`として保存した。
`checkpoint_early_allocation_f7a876b.jl`は当初early試験に使った本体の実体。
集計・ログ・全ブロックdigest・chunkの証拠を結果側に残し、大きなHDF5はアーカイブから除外する。

## 適用範囲

初期化を正常完了した後の、ローカルext4上の所有プロセスSIGKILLで検証した。
電源断、NFS、ストレージ故障、OOM、初期化中の終了を認定するものではない。
初期化中に終了したファイルには確定ブロックがないため、別の新規出力でやり直す。
SIGKILLを捕捉するhandlerや全体へのシグナル操作は追加しておらず、他のジョブへの介入もしていない。
独立レビューでの確認は未完了。
