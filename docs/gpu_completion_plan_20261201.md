# GPUオンザフライ経路：Goalで進める残作業

> **Status (2026-12-10):** historical record, kept as written. Any pending-review wording below is superseded; see [status.md](status.md) for the review outcome.

2026-12-01、ユーザー指示「もっと他にできるものがあるから、goalで全部やりたい」。
基点 `7677d82`、新ブランチ `codex/gpu-on-the-fly-completion-20261201`。
小規模検証を本番対応と混同せず、以下の具体的な実装・検証を完了させる。

| ID | 実施する作業 | 完了条件 | 状態 |
| --- | --- | --- | --- |
| G1 | sky harmonic bankをHDF5からバッチ読込し、同じE_sumを再利用 | 複数バッチ/端数バッチが全載せと一致。moment/E構築回数がsky数で増えない。メモリ計画・保存形式・計測に反映 | 完了：34/34。5スカイのbatch 5/2/1がT2aと一致、構築回数不変。`sky_bank_r2/` |
| G2 | 補間走査とGalactic座標を接続 | 同じモード・座標のCPU参照と全マスク/統計量/マップ一致。時間表の署名と疎なアンカー処理を検査。anchor転送を計上 | Complete: 51/51 with explicit Galactic fixture; `modes_final/`. |
| G3 | 検証コードをパッケージの任意依存extensionから呼べるよう整理 | Falconsをweakdepにし、load順を問わず呼出可能。既存RingScanBuffer経路・Falconsなしの本体テストを維持。固定private bridgeの制約を明記 | Complete: optional extension, both load orders, T2 maps and package tests; `package_final.log`. |
| G4 | 失敗時解放・出力チェックポイント・再開とprovenance | setup/途中失敗の陰性対照、入力/設定不一致は再開拒否、再開とfreshが一致。完了済み画素を信頼できる記録とread API | 完了：中断/不一致拒否/再開29/29、Falconsなしのreader11/11、T2参照も合格。`checkpoint_r2/` |
| G5 | Float32計算を選択可能にし、Float64統計量と独立参照で測定 | 同一基底のmoment比較、最終マップ誤差・コストの報告。科学的な許容誤差は承認せず残す | 完了：同一基底momentと独立マップ16/16、Float64統計量を維持。型/単位10/10・既存計画12,632/12,632。科学的承認は未了。`precision_r3/` |
| G6 | HWPありの既存機能との接続 | 既存の理想/非理想HWPのCPU/単検出器参照に対し、異なる2検出器のraw和・合算マップが一致。規約を保存 | Complete: HWP raw 93/93 on each CUDA major; ideal/Mueller/Fourier maps and provenance 57/57, `hwp_pipeline_final/`. |
| G7 | 多GPUと本番に近い代表条件の実行 | デバイス分割/単GPUの結果一致。長時間・nside512・高lmaxの代表領域、検出器数/sky数を増やした実測。全ミッション実行の認定とは区別 | Complete: multi-GPU/merge 20/20, partial merge 9/9; nside512/lmax1024/21-sky ROI and full nside32 maps for 1/8/32/128 detectors, independent 128-detector reference. |
| G8 | 実際のビーム/既存入力との収束と旧経路比較、再現手順の整備 | 利用可能な実入力を確認して同条件で比較。科学側が選べるbnmax/精度/時間/メモリの資料と一括再実行・レビュー入口を保存 | Complete: existing Gaussian input, old CPU/cached paths, bnmax4/8/16/30, higher order, Float32 and batch21 cost/error measurements; streaming/caches, source snapshots and reproduction/review guide. |

レビューや判断が必要なものも、比較可能なコード・結果・差分まで作成する。ノイズの新規モデルは共同目標で「後続」と指定されており、このGoalでは必要な統計量保存まで扱う。実ビームの採用bnmax、科学精度の承認、Falcons上流の公開API採用は独断で決めない。master直接push・マージはしない。

想定外の不具合を見つけたら修正と適切な回帰検査を追加する。既存のClaude worktreeは保持する。各項目の状態・実測条件・コミット・結果保存先を更新する。完了は上記の成果物と検証がそろってから判定する。

## Completion record (2026-12-02)

G1-G8 engineering implementation, comparisons and measured decision material are complete. Independent Claude review and scientific acceptance remain pending. No master push or merge.

See `docs/gpu_completion_assessment_20261201.md` for exact conditions, tests, measured times/memory and errors; the result root is `/home/penzias/scanvolver_gpu_completion_results_20261201`. The final `completion_audit.json` records assertions and preserved original Claude-file hashes.

The high-resolution case is explicitly 576 requested pixels using a one-year/5Hz scan, not a full-mission map. The 128-detector full-map case uses one day per detector at nside32/lmax64 and two skies. Available source beams are synthetic Gaussians already limited to m<=30; measured instrument beam adequacy is undecided.
