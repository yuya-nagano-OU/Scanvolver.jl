# GPUポインティング経路のパラメータ自動選択

> **Status (2026-12-10):** historical record, kept as written. Any pending-review wording below is superseded; see [status.md](status.md) for the review outcome.

2026-12-03、penzias2。ユーザーの「できる？ その前にするべきことがある？」を受け、先にメモリ・添字制限、手動指定、再開時の固定を整理し、それを含めて実装した。
基点`2fa0707`（再開時の分割固定）。実装`c5ef61e`。独立レビュー待ち、push・マージなし。

公開関数`plan_pointing_convolution`を追加した。選んだ設定は`plan.options`としてそのまま実行へ渡せる。

```julia
using Scanvolver, Falcons, TOML
cfg = TOML.parsefile("validation/multidetector_small_case/config.toml")

plan = plan_pointing_convolution(cfg, inputs;
    device=0, device_budget_bytes=24<<30)
plan.options
plan.metadata
summary = convolve_pointing_to_hdf5(cfg, inputs, output; plan.options...)
```

複数GPUは`device=0`の代わりに`devices=[0,1]`を使う。各GPUで共通に使える予算から同じ計画を選び、workerへのTOML受渡しでも固定レイアウトとfingerprintを保持する。

## 自動で決める範囲

| パラメータ | `:auto`の候補・方針 |
| --- | --- |
| `l_tile` | 1から上限64までの2のべきと端点。l範囲とInt32添字上限を検査 |
| `sky_batch_size` | 1から上限8まで。実際のスカイ数も上限 |
| `chunk_capacity` | coverage粒度の倍数で上限`1<<18`まで。観測サンプル数とInt32上限も考慮 |
| `band_rings` | 1から上限16まで。実際のリング数も上限 |
| `max_pixels` | 候補のメモリ予算・添字制限に収まる画素数を探索 |
| `coverage_block` | 既定128。短い観測や小さいチャンク上限ではその範囲へ調整 |
| `workspace_limit` | `min(max_workspace_limit, (budget-reserve)÷8)`、既定上限512MiB |

`max_l_tile`、`max_sky_batch_size`、`max_chunk_capacity`、`max_band_rings`で自動候補の上限を指定できる。
正の整数を直接指定したパラメータはその候補に固定する。物理範囲・添字制限や予算を満たせなければ明示的に拒否する。`max_pixels`は上限として働く。
`workspace_limit=0`を明示すれば、既存のdirect fallbackを使う計画にもできる。

`κ`、`beta_order`、Float32/64、ビームの切断次数、HWPの物理モデル、走査条件は設定の値を保持する。精度を下げてメモリへ押し込む機能は追加していない。
HWP最大成分数と、Float32時のグループ和だけがComplexF64であることをメモリ見積りに含める。
問題の準備を実行経路と共通化し、プランナーだけ別の型・バッファ数を数えることを避けた。

## 選択方針と前提

まず全候補でGPUメモリと添字制限を検査する。候補評価中は巨大なブロック配列を作らず、リング境界からブロック数とリング訪問数を数える。
実際の分割を作るのは選んだ候補だけ。raw momentのInt32範囲も検査する。

実行量のproxyは次の和：

- 画素ブロックごとに全走査を再生成した場合の時間チャンク数
- ブロック数 × ビームグループ数 × HWP最大成分数 × lタイル数
- リング訪問数 × スカイバッチ数 × lタイル数

これは決定的な処理回数のヒューリスティックで、GPUの所要時間そのものではない。coverage選別で実際に減る再生成量も、計画時には実測していない。
同じ入力・予算なら同じ候補を選ぶ。実測による最速設定の探索・機種別の時間モデルは次段階。

GPU予算は単一プロセスで現在利用可能なメモリの80%、複数GPUでは親のキャッシュを子が再利用できないことを考慮して各GPUのfreeの最小値の70%を上限とする。明示予算が小さければそちらを使う。
見積りには既存の512MiBライブラリreserveを含む。cuFFT等の内部workspaceは完全な閉形式ではないため、実測は標本ピークとして扱う。

計画作成は出力を書かず、ポインティングのGPUカーネルを実行しない。入力のメタデータ、最初のビームの準備、実ファイルのSHA256照合は行う。
CUDAデバイスを選んで予算を調べ、成功・失敗の両方で呼出し元のデバイスへ戻す。

## 選択した計画の実行と再開

`plan.options`には固定ブロック、入力・設定・ソース・ライブラリに対応するfingerprintを持つ`execution_plan`も含む。
実行時に現在のメモリ予算で同じ計画が収まるか再検査し、同じ実ファイルSHA256・設定・ソースから再計算したfingerprintを照合する。
不一致や予算不足では、`maps.h5`を書込み用に開く前に停止する。実行失敗時に空の出力ディレクトリが作られることはある。
未指定で従来の`convolve_pointing_to_hdf5`を呼ぶ動作・既定値は保持した。

再開計画では保存済みパラメータを読み、自動選択を繰り返さない。

```julia
restart = plan_pointing_convolution(cfg, inputs;
    device=0, device_budget_bytes=24<<30,
    resume_from=joinpath(output, "maps.h5"))
summary = convolve_pointing_to_hdf5(cfg, inputs, output; restart.options...)
```

`resume_from=output`というディレクトリ指定も使える。複数GPUでは元と同じworker構成を使い、`devices=[0,1]`と、マージ済みファイルまたは同じ設定のshardを指定する。
保存済みのタイル・スカイバッチ・チャンク・coverage粒度・workspace・検出器順序・groupingを再利用する。不一致の手動指定は拒否する。`max_*`という新規選択用の上限では既存計画を変えない。
ソースの変更後に旧実行を再開できるようにする機能や、収まらない既存分割の移行は含まない。

## 検証結果

- 新規552 assertions：候補探索・独立した分割数検算・小さい候補集合の全探索、CUDA5/6各151のAPI/実GPU/再開検査、2GPU受渡し19、任意依存5、高解像度のモデル18、最大幅3ケースの実測24、自動計画SIGKILL再開8。
- 新規を含む関連1136 assertionsが合格。既存`Pkg.test`の5519 assertionsも合格。件数は`audit.json`で重複する初期試行を除いて監査した。
- HWPなしFloat64/Float32、理想HWP Float64、Fourier HWP Float32をlmax64/nside8で手動設定と比較。マップ・マスク・ヒット・重みが既存のFloat64 1e-12 / Float32 3e-5基準を通る。
- 既存nside32のMuellerを含むHWP、通常の複数GPU、Float64グループ和、再開、事前確保も回帰検査した。
- 7件の実SIGKILLは、全てdriverが今回起動した自分の子だけ。うち1件は自動計画・理想HWP・Float32を第2コミット後に停止し、保存計画から再開した。確定済みマップ・ヒットをビット一致で保持。
- 設定・入力の変更、壊した計画/fingerprint、予算不足を拒否し、既存チェックポイントと入力を保持した。故障注入は独立した実体コピーだけを使う。

GPUメモリを0.2秒間隔で当該プロセスだけ標本計測。最大幅のブロックを選んで実行した。

| 条件 | l_tile | 画素数 | sky batch | チャンク | 予算 | 見積り（reserve込み） | 標本ピーク |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lmax64/nside32、32検出器、HWPなし、Float32 | 32 | 2048 | 2 | 86400 | 2GiB | 約1.56GiB | 1174MiB（約1.15GiB） |
| 同、Fourier HWP | 64 | 920 | 2 | 86400 | 2GiB | 約2.00GiB | 1558MiB（約1.52GiB） |
| lmax1024/nside512、2検出器、HWPなし、Float32、21スカイ | 64 | 1643 | 8 | 262144 | 24GiB | 約24.00GiB | 17232MiB（約16.83GiB） |

高解像度は1日5Hzで、赤道付近の最大幅1ブロックを計算した。CPUモデル側では32検出器・1年5Hz・HWP5成分・Float32/64も検査した。モデル検査と実GPUの条件を区別する。
これは全ミッションの本番認定や全機種でのピーク保証ではない。
最初の小規模計測は極側の狭い1ブロックだったため、そのログを残して最大幅で追加測定した。監査と上表には最大幅の測定を使う。

環境：Julia1.12.6、CUDA.jl6.5.1 / 5.11.3、Falcons1.1.0（rev `09087784b3f7aff2085b6e8d221d1c4f53e2ef82`）、RTX A6000×2、driver535.309.01。

## 成果物

```text
worktree /home/penzias/scanvolver_auto_pointing_plan_20261203
branch   codex/auto-pointing-plan-20261203
results  /home/penzias/scanvolver_auto_pointing_plan_results_20261203
```

本体追加：`parameter_candidates.jl`（CPUの候補探索）、`parameter_plan.jl`（公開API用の準備と再開）、`problem_setup.jl`（実行と共通の型・バッファ設定）。
実行側の差分、公開APIの宣言/extension、checkpoint readerの補助情報返却も含む。
結果は`audit.json`、`api_final/metrics.toml`、`cuda5_api_final/metrics.toml`、`memory_*_max.measurement.json`、`memory_large.measurement.json`、各ソース/Manifestの実体アーカイブ、全ログへ保存した。
入力555MBを含む高解像度fixtureもPenzias上の独立コピー。共有原本のSHA256を保持した。シンボリックリンク作成なし。

```bash
cd /home/penzias/scanvolver_auto_pointing_plan_20261203
/home/penzias/.juliaup/bin/julia --startup-file=no --project=validation/gpu_pointing_geometry \
  validation/gpu_pointing_geometry/test_parameter_candidates.jl
/home/penzias/.juliaup/bin/julia --startup-file=no --project=validation/gpu_pointing_geometry \
  validation/gpu_pointing_geometry/test_parameter_plan.jl \
  validation/multidetector_small_case/config.toml PHYSICAL_INPUT_COPY NEW_OUTPUT
/home/penzias/anaconda3/envs/lbs_subpix/bin/python -I \
  validation/gpu_pointing_geometry/audit_parameter_plan.py \
  /home/penzias/scanvolver_auto_pointing_plan_results_20261203
```

独立レビューでは、候補スコアの用途、手動指定の範囲、共有準備と実行の一致、固定計画のfingerprint・予算検査、複数GPUへのシリアライズと再開を見てほしい。
