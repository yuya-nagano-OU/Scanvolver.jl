# Matched-pair practical-size timing scripts (2026-12-10)

Scripts used for [`docs/detector_pair_parallel_performance_20261210.md`](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/814c3a9/docs/detector_pair_parallel_performance_20261210.md) (a development record, removed from `docs/` after commit `814c3a9`), copied from
`/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/remaining_work_20261210/r2_perf/`
on Penzias. They contain the absolute paths of that run and are kept as a record.

| File | Role |
|---|---|
| `perf_case.jl` | One mode/precision: fixed and automatic plans, warmup, timed runs on the five complete rings, checks. This is version 2; version 1 differed only in `verify()` (it required a `detector_pair` attribute that single-detector output does not carry) and had no output-suffix argument |
| `r2_driver.py` | Waited for an idle window between campaign stages, then ran the two-GPU pair test, the documentation GPU example and the timing cases one at a time with GPU memory sampling |
| `r2_final.py` | After the campaign: package tests, the single-detector Float32 timing rerun and the fixed two-GPU pair test |
| `r2_analyze.py` | Timing/memory table, Float32-versus-Float64 ring errors, repeat and regression comparisons, figures |

`perf_case.jl` checks every timed run on the five rings. It assumed that the
automatic plan also uses whole-ring blocks; the automatic Float64 plan does not
(3560 blocks), so those two processes stopped after their last run. All timings
are taken from the START/END lines in the logs.
