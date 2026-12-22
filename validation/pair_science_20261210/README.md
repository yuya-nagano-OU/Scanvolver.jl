# Matched-pair full-sky BB study scripts (2026-12-10)

Scripts used for [`docs/science_pair_bb_20261210.md`](https://github.com/yuya-nagano-OU/Scanvolver.jl/blob/814c3a9/docs/science_pair_bb_20261210.md) (a development record, removed from `docs/` after commit `814c3a9`), copied from the run directory
`/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/remaining_work_20261210/pair_science/`
on Penzias. They contain the absolute paths of that run and are kept as a record.
They are not part of the package or its tests.

| File | Role |
|---|---|
| `prepare_pair_science.py` | Copies the nside128 harmonic inputs, builds the 19 skies (CMB seeds, 402 GHz foreground, I/P splits, r=1 tensor realizations) and writes `setup.json` with SHA256 |
| `configs/*.toml` | Physical configurations of cases A-D in Float64 and Float32 |
| `run_pair_science.jl` | One case with the fixed plan (`convolve_pointing_to_hdf5`); writes `plan.toml` and `run_summary.toml` |
| `campaign.py`, `pause_after.py` | Two-GPU queue (one job per GPU) that checks the src/ext, input, config and Manifest SHA256 against `setup.json` around every job, with a pause file used to free both GPUs between stages |
| `analyze_pair_bb.py` | Audit, BB spectra, error auto/cross/signed shift, pipeline transfer, delta r projections, calibration and known-gain checks |
| `gain_diagnostic.py` | Coherent (gain-like) part of the Float32 error, and delta r after removing it (diagnostic only) |
| `report_pair_bb.py` | Cross-case tables and figures |
| `doc_tables.py` | Markdown tables of the results document, generated from `report_final/delta_r_table.csv` and the gain diagnostics |

Python: `lbs_subpix` environment (Python 3.11, healpy, litebird_sim for the PTEP
spectra). Julia: the pinned `validation/gpu_pointing_geometry` environment.
