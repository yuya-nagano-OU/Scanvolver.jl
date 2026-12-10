# GPUオンザフライ経路：ClaudeレビューP2への対応

> **Status (2026-12-10):** historical record, kept as written. Any pending-review wording below is superseded; see [status.md](status.md) for the review outcome.

2026-12-02。対象はClaudeの「GPUオンザフライ実装のClaudeレビュー」のP2-1〜6。
基点`2f832a5`、ブランチ`codex/gpu-p2-review-fixes-20261202`。
作業場所はpenzias2の`/home/penzias/scanvolver_gpu_p2_20261202`。
結果は`/home/penzias/scanvolver_gpu_p2_results_20261202`。

コード修正・検証・測定は完了。`508d33d`がP2-1/6、`e2775d3`がP2-2/3と独立HWP参照の固定。
新しい変更の独立レビューは未了。masterへのpush・マージは行っていない。

## 対応内容

| 指摘 | 実装・検証 |
| --- | --- |
| P2-1：部分実行の取りこぼし | 全走査prepassで、検出器・計画した画素ブロックごとのInt64ヒット数をGPUで数える。各検出器の実ヒット数と完全一致してからブロックをコミット。部分実行、再開、多GPU worker、mergeも対象。時間表を故意に壊して取りこぼす陰性対照を検出 |
| P2-2：同一ビームの演算子再計算 | 同じ`beam_index`と共通HWP応答を持つ検出器では、重み付きraw和`Σ w_d S_d`を積んでからビームを適用。異なるビームは別の演算子として合算。検出器別のヒット数・偏光統計量（HWP時はχ）は維持。`group_beams=false`で従来の検出器別適用と比較可能 |
| P2-3：HWP成分ごとの再生成 | `RawMomentBatch`で幾何生成・画素内の並べ替え・位相基底・Chebyshev基底を共有。GEMMでは成分を列にまとめ、directでは共通項を共有。HWP変調因子とdirect用の偏光位相もサンプルごとに一度だけ用意する |
| P2-4：独立なHWPの物理参照 | Claudeが作成したCPU角度生成・litebird_sim MuellerConvolver TOD・独立binningのコードと設定をSHA256で固定して採用。参照を別ディレクトリで再生成し、新実装の10設定を照合。元のClaudeコード・結果は保持 |
| P2-5：64画素に限らない測定 | nside512/lmax1024で完全なリングを使い、赤道付近の16リング・32,768画素を修正前後で測定。38GiB予算で全2,047リングがそれぞれ1ブロックに収まり、要求帯ではリング内のsky合成の繰返しがない |
| P2-6：共通の時刻原点 | 補間またはHWPが有効なら、共通の`scan.start_time_simulation_s`を必須にした。省略・非有限値を拒否。格子に乗らない開始時刻の検出器を、同じ原点でCPU/GPU照合 |

`prepass_expected_hits`はJulia軸で`(block,detector)`、`prepass_completed`は検出器ごと、
`block_hits_verified`はブロックごとの記録。元の完了マーカーを立てる前に検証とflushを行う。
新しいreaderは、検証記録があるのに未検証のままコミットされたブロックを拒否する。
旧出力は読めるが、検証記録がなければ`block_hits_verified=nothing`であり、検証済みとは扱わない。
mergeでは各shardの独立prepassと検出器別ヒット数も照合する。

## 多数検出器の測定

同じRTX A6000の物理GPU 1で、別々のwarmup後に各1回測った。
nside32/lmax64、κ8・beta_order8、2スカイ、128検出器、ビーム2種類、各検出器1日、
計11,059,200サンプル、全12,288画素。1年×128検出器の測定ではない。

| 項目 | 修正前`2f832a5` | 修正後`e2775d3` |
| --- | ---: | ---: |
| ケース全体（warmup除外） | 77.134秒 | 26.445秒 |
| 演算子作成 | 9,216回 | 144回 |
| サンプルで測ったプロセスGPUピーク | 1,140MiB | 1,204MiB |

この条件で約2.92倍。演算子作成は64分の1になるが、moment生成等は残る。
修正前後の全マスク・検出器別ヒット数・重みが一致し、各sky/Stokesのmax-over-maxは最大1.26e-15。
raw RHS・h2/h4・逆条件数・検出器別偏光和も照合し、既存の独立CPU参照にも一致した。
ビームがすべて異なる場合、このグループ化による削減は得られない。

HWPを融合する分のraw momentと、同一ビームのscratch/加算先のGPUメモリは増える。
成分数とバッファ数をメモリ計画へ反映し、予算内に収まるよう画素を分割する。
38GiBの本番モデルでも、10本のmomentバッファが必要な条件ではリングを分割することを検査した。
GEMMの一時領域が上限を超える場合のdirect fallbackも維持している。

## HWPの独立照合

Claudeの`t2b_hwp_reference.py`は、Scanvolverのmapmaking式を使わず、
litebird_sim 0.18.0のMuellerConvolverでTODを作り、同ライブラリの偏光角で独立にbinningする。
ducc0は0.41.0、参照精度は1e-12。検出器の姿勢・重み・HWP角のオフセットは異なる。

| ケース | κ8/β8 | κ12/β12 | κ16/β16 |
| --- | ---: | ---: | ---: |
| 理想HWP | 2.81e-8 | 1.41e-12 | 3.39e-13 |
| 非理想の固定Mueller行列 | 2.91e-8 | 1.47e-12 | 3.71e-13 |
| 理想HWPのFourier表現 | 2.81e-8 | 1.41e-12 | 3.40e-13 |

全sky/Stokesのマスクが一致。理想HWPの回転行列形式とFourier形式は1.30e-15以内で一致。
補足の非理想`full_sum`も3.89e-13。ψの符号、HWPなしの復調、オフセット省略という
3つの陰性対照は、それぞれ2.15、3.36、1.17の差となり、すべて検出された。
HWP角の時間原点・位相の式と、litebird_sim本体を直接呼ぶチェックも合格。

各設定の生成サンプル数は14,092,512。旧実装の同じ走査では理想が42,277,536、
5成分が70,462,560で、成分による3倍・5倍の幾何再生成を除去した。
一般の時変0f/2f/4f表すべての物理精度を認定したものではない。

## 完全なリングを使う代表帯

既存の合成Gaussian入力、nside512/lmax1024、bnmax30、κ16・beta_order16、Float64、
1検出器、1年・5Hz（157,680,000サンプル）、21スカイ、batch2。
リング1017〜1032の16本・32,768画素、選択ヒット1,477,831。
出力は意図的な部分実行（run_state=3）で、全ミッションの全画素ではない。

| 項目 | 修正前 | 修正後 |
| --- | ---: | ---: |
| ケース全体 | 350.425秒 | 351.439秒 |
| プロセスGPUピーク（0.2秒間隔の観測） | 25,390MiB | 25,390MiB |
| 演算子作成 | 2,064回 | 2,064回 |
| 最大画素ブロック | 2,048画素 | 2,048画素 |

1検出器・HWPなしなのでグループ化や成分融合の対象ではなく、時間は同程度。
修正後は16ブロックすべてが独立ヒット数検査を通り、修正前とのヒット数・マスクが一致、
各sky/Stokesのマップ差は最大5.64e-14。メモリ見積り約26GiBと実測ピークも整合した。

修正前の内訳は演算子159.94秒、縮約110.62秒、moment64.05秒、幾何1.35秒、
prepass0.96秒、setup4.15秒。64画素のROIとはボトルネックの割合が異なる。
ホスト段階のタイマーであり、GPUの非同期処理が後段に計上される場合がある。
以前の576画素ケースとの時間比や、この帯から全ミッションへの一律の外挿は行わない。
リング自体が収まらないnside1024等でのskyのブロック間キャッシュは今後の項目。

性能測定は物理GPU 1を指定し、GPU 0では独立検証を並行した。
最初のGPU 0の帯測定はClaudeの既存ジョブと重なっていたため、比較から除外して保存した。
測定は各1回で、サンプルメモリはallocatorの厳密な最大値ではない。

## 検査・保存先・再実行

| 検査 | 結果・ログ |
| --- | --- |
| 共通時刻原点と部分実行の故障注入 | 20/20、`safety.log` |
| 全HWP成分、Float32/64、direct/GEMM、workspace上限 | 80/80 on CUDA6、`hwp_batch_final.log`。CUDA5も80/80、`cuda5_batch.log` |
| 同一ビーム、異なる姿勢・重み、HWPあり/なし、Float32/64 | 40/40、`beam_groups.log` |
| 検証済み部分merge・後続完了・破損shard拒否 | 7/7、`verified_merge.log` |
| CUDA5でグループ化HWPの全マップ・検証フラグ | 10/10、`cuda5_integration.log` |
| スカイbatch 5/2/1 | 34/34、`sky_bank_final.log` |
| exact/補間・Ecliptic/Galactic | 51/51、`modes_final.log` |
| 単GPU/2GPU・merge・resume | 20/20、`parallel_final.log` |
| 部分merge・壊れたlayout等 | 9/9、`partial_merge_final.log` |
| 型別メモリ単位・融合時の分割 | 10/10、`precision_model.log`。6/6、`fused_memory_model.log` |
| 既存パッケージ全体（Falconsを読み込まない） | `package_final.log`で合格 |

`p2_analysis.json`に誤差と段階時間、`p2_audit.json`に最終ソース・ログ・独立参照の監査を保存。
性能・物理パイプラインの測定はclean commitで行い、`*_measure.source.tar.gz`とSHA256を保存した。
CUDA5は別環境でCUDA.jl 5.11.3、主環境は6.5.1。Falconsはフルrev
`09087784b3f7aff2085b6e8d221d1c4f53e2ef82`固定。両方ともJulia 1.12.6、RTX A6000。

```sh
cd /home/penzias/scanvolver_gpu_p2_20261202
/home/penzias/anaconda3/envs/lbs_subpix/bin/python -I \
  validation/gpu_pointing_geometry/run_p2_checks.py \
  --julia /home/penzias/.juliaup/bin/julia \
  --inputs /home/penzias/scanvolver_multidet_small_case_results_20261201/inputs \
  --hwp-angles /home/penzias/scanvolver_multidet_small_case_results_20261201/t2b_hwp/angles \
  --cuda5-project /home/penzias/scanvolver_gpu_p2_results_20261202/cuda5_env \
  --multi-gpu --output /home/penzias/scanvolver_p2_recheck_NEW
```

`--list`で実行せずにコマンドを確認できる。`--hwp-angles`を省略するとCPUで角度から作る。
元のT1 inputs（`pointings_A/B.h5`も含む）が必要。既存出力は上書きしない。
帯の測定は`benchmark_ring_band.jl`、検出器数の測定は`benchmark_scaling.jl`、
実際に使ったGPU 1での修正前後の順序は結果rootの`performance_queue.py`にある。

Claudeの未コミット参照は`claude_*.jl/py`と`claude_hwp_config.toml`として固定コピーした。
参照の作者はClaude。元のworktree・実行中だったジョブを変更・停止していない。
科学的なFloat32許容誤差、実装置ビーム、時変重み・ノイズ、Falcons公開API採用、
レビューのP3項目は別の判断・作業として残す。ポインティングは引き続きFloat64。
