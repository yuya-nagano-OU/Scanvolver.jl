# DevicePlanの再利用とManifest検査の省力化

> **Status (2026-12-10):** historical record, kept as written. Any pending-review wording below is superseded; see [status.md](status.md) for the review outcome.

2026-12-04、penzias2。Claudeレビューに残っていた「計画の作り直しとManifestの読み直し」に対応。
基点は自動パラメータ選択の`379a688`、実装は`f97790a`。独立レビュー待ち。push・マージなし。

従来は、独立hit prepassで各検出器の`DevicePlan`を作り、画素ブロックごとにも同じ計画を作って閉じていた。
8ブロックなら検出器数の9倍の構築とGPU定数配列uploadが走り、そのたびにManifestを解析していた。

## 実装

- 1回の実行・1GPUに属する`DevicePlanCache`を作り、観測計画・座標系・時間チャンク容量を固定する。
- prepassで作った計画をブロック計算でも再利用する。保持対象は姿勢・検出器定数などの小さな計画情報。サンプルのポインティングと角度は従来どおりbounded chunkでGPU生成する。
- 既定`plan_cache_budget=8<<20`。CPUホスト計画の`summarysize`、GPU配列の論理バイト、wrapperの概算を合算して容量を管理する。収まる計画を保持し、超過分は一時利用して直後に閉じる。循環的な検出器アクセスで全件missになるLRUの追出しは行わない。
- `plan_cache_budget=0`で保持を無効にできる。この場合も実行中の環境snapshotによる検査は使う。
- publicな`DevicePlan`の直接構築は、従来どおり毎回完全なpin検査を行う。内部cache経由だけは、初期化時に完全検査をし、借用のたびにactive projectとProject/Manifestのサイズ・mtime・ctime・inodeを照合する。変更を検出したら停止する。
- 高水準実行の入口とcache初期化で計2回の完全検査になる。cache summaryの`full_environment_validations=1`はcache内の1回を表す。
- 成功・例外・部分実行の終了時にcacheを閉じる。所有CuArrayはcacheが保持し、借用中のGCやブロック間の`CUDA.reclaim()`を通って生存する。外部GPUのcache利用や閉じたcacheの再利用は拒否する。

追加の計上容量を`payload_estimate`の固定費に含め、画素分割・自動パラメータ選択・固定計画の実行・再開の全てで予算へ反映した。
`plan_pointing_convolution`からも同じ容量を渡せる。

```julia
plan = plan_pointing_convolution(cfg, inputs;
    device_budget_bytes=24<<30, plan_cache_budget=8<<20)
summary = convolve_pointing_to_hdf5(cfg, inputs, output; plan.options...)
summary["plan_cache"]
```

容量は実行時の性能・メモリ制御なので、同じソース・入力・保存分割なら再開時に変更できる。増えた見積りが今の予算へ収まらない場合は書込み前に拒否する。
ソース変更後に古い実行をそのまま再開できるようにする機能は追加していない。
複数GPUでは各workerが独立したcacheを持つ。プロセス間やGPU間でDevicePlanを共有しない。

変更は5ファイル（`falcons_adapter.jl`、`on_the_fly.jl`、`pixel_blocks.jl`、`parameter_candidates.jl`、`parameter_plan.jl`）。
座標・moment・有効演算子・mapmakingのGPU数値カーネルと精度は変更していない。GPUのpointingはFloat64、moment/operatorは設定値、共有ビームのgroup和はFloat64のまま。

## 計測

共通条件：lmax64/nside32、2スカイ、検出器ごと1日1Hz、同一ビーム、重みと方位・開始時刻が異なる検出器、Float32、group和Float64。
全12,288画素、8ブロック、l_tile8、sky batch2、chunk262144、coverage32、workspace512MiB、同じ8GiB予算。
先に2検出器の小さい実行でJITをwarmupし、その後の本計算`summary.wall_seconds`を比較した。プロセス全体の起動時間は下表に含めない。

| 条件 | 修正前 | 再利用後 | 時間の減少 | plan構築数 | 標本GPUピーク（前→後） |
| --- | ---: | ---: | ---: | --- | --- |
| 128検出器、HWPなし | 5.145秒 | 4.445秒 | 13.6% | 1152→128 | 758→790MiB |
| 128検出器、理想HWP | 18.735秒 | 17.825秒 | 4.9% | 1152→128 | 1398→1430MiB |
| 2048検出器、HWPなし | 76.790秒 | 64.943秒 | 15.4% | 18432→2048 | 790→822MiB |

各条件・各版1回の予備計測。厳密な速度保証や統計推定ではない。初回の測定に2GPU検査が重なったため初回7本は参考として残し、他の検査が終わるのを待って6本を測り直した。表は`benchmarks_isolated/`の測定。
NVMLを0.2秒間隔で当該プロセスだけ測った標本ピークで、正確なhigh-water markではない。warmupを含むプロセスのピークである。

2048検出器で保持した計画の計上量は6,766,592bytes（約6.45MiB）、GPU定数配列の論理payloadは327,680bytes（0.3125MiB）。
計上容量はCUDA allocatorの物理確保量そのものではなく、allocator/libraryのreserveは別に見積もる。標本ピークの差32MiBをcache単独の消費量と断定しない。

計画1個の所有CuArrayの論理payloadはこの条件で160bytes。uploadの論理量は、2048検出器で2.8125MiB→0.3125MiBとなる（カーネル引数は含まない）。
転送byte量は小さく、この改善は小配列の構築・解放とCPUの準備/環境検査を省くもの。GPUの演算量・再生成サンプル数・演算子構築回数は不変。
128検出器HWPなしの参考対照では、保持なし・環境snapshotのみで4.570秒、保持ありで4.380秒だった（初回の参考測定）。

## 数値・所有権・再開検証

- 関連824 assertionsが合格。比較計測13本の実行も全件成功。CUDA.jl 6.5.1を主検査、CUDA.jl 5.11.3は新機能の所有権とpipeline互換性を検査した（CUDA Toolkitのバージョンではない）。
- cache単体：CUDA5/6で各46項目。exact/Eclipticと補間/Galactic/HWPのpointingが直接構築と完全一致。GCを挟む借用、callback例外、容量超過、一時planの即時close、GPU違い、closeの冪等性を確認。
- コピーした環境でactive project変更とManifestのrev改変を検出。完全なpin検査も不正revを拒否する。元の環境・入力は保持した。
- pipeline：CUDA5/6で各33項目。HWPなし/理想/Fourier、cache0と8MiBのマップ・マスク・ヒット・重みと処理数を比較。再開時に8MiB→0へ変えても保存部分をビット一致で保持。
- 全ブロック間で`GC.gc(true)`と`CUDA.reclaim()`を行う実行とcallbackによる失敗・再開も9項目合格。所有データがcache内に残り、終了時に解放されることを確認。
- 自動プランナー151、候補88、production解像度モデル18、全HWP/group回帰49、2GPU計画/再開19、HDF5事前確保40も合格。
- 自分で起動したworkerだけに送る6 SIGKILLを含む14ジョブが全件成功。保存4点の再開は各43、実GPU2点の再開は各60 assertions合格。

隔離した3組では全出力のmap・RHS・hits・weight・psi2/4・h2/4・inverse_conditionを512画素ずつ照合した。ヒットと重み、分割・commit/prepass検証フラグは完全一致。
マップの各スカイ・Stokes別のmax-over-max最大は、128なし2.49e-7、128理想1.70e-7、2048なし1.61e-7。Float32の既存3e-5回帰基準を通る。Float64統計量の基準は1e-12。
新たな科学精度の採用基準を設定するものではない。

## 成果物と再実行

```text
worktree /home/penzias/scanvolver_reuse_device_plans_20261204
branch   codex/reuse-device-plans-20261204
results  /home/penzias/scanvolver_reuse_device_plans_results_20261204
```

`comparison.json`に数値・速度比較、`audit.json`に最終commit、ソース/Manifest、入力・出力HDF5のSHA256、検査ログの対応を保存。
各測定は実行時のソース/Manifestをarchiveし、ベンチマーク入口スクリプトの実体とSHA256も保存した。baselineは元worktreeのProjectを使う別プロセスで実行し、元のbranch/sourceを変更していない。
入力は前回の検証入力から独立した実体コピー。元とコピーのSHA256一致を監査した。symlinkは作成していない。

```bash
cd /home/penzias/scanvolver_reuse_device_plans_20261204
/home/penzias/.juliaup/bin/julia --startup-file=no --project=validation/gpu_pointing_geometry \
  validation/gpu_pointing_geometry/test_device_plan_cache.jl \
  validation/multidetector_small_case/config.toml NEW_UNIT_OUTPUT
/home/penzias/.juliaup/bin/julia --startup-file=no --project=validation/gpu_pointing_geometry \
  validation/gpu_pointing_geometry/test_plan_cache_pipeline.jl \
  validation/multidetector_small_case/config.toml PHYSICAL_INPUT_COPY NEW_OUTPUT
/home/penzias/anaconda3/envs/lbs_subpix/bin/python -I \
  validation/gpu_pointing_geometry/audit_plan_reuse.py \
  /home/penzias/scanvolver_reuse_device_plans_results_20261204
```

環境はJulia1.12.6、CUDA.jl6.5.1/5.11.3、Falcons1.1.0（rev09087784b3f7aff2085b6e8d221d1c4f53e2ef82）、RTX A6000×2、driver535.309.01。
対象は既存の固定rev bridgeで扱う分析的・定数検出器の走査。Falcons上流の公開GPU API採用、disk被覆表I/Oの削減、成分名用のビーム準備の改善は別の残作業。
