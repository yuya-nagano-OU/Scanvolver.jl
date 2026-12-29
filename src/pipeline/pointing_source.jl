"""
    convolve_pointing_to_hdf5(config, harmonic_input_dir, output_dir; kwargs...)

Experimental on-the-fly multi-detector convolution. Load `Falcons` to activate
its optional package extension. `config` follows the validation TOML schema;
`harmonic_input_dir` contains `sky_alm.h5` and `beam_alm.h5`, and no pointing
cache is required. The output directory holds streamed combined maps and raw
mapmaking statistics. Returns a run summary, not full maps.

The extension currently uses a revision-pinned Falcons GPU bridge; see
`validation/gpu_pointing_geometry/README.md` for the exact installation and
validated scope. `sky_batch_size` bounds resident sky harmonics independently
of the bank size; each pixel block's detector operator is reused across batches.
Other controls include `band_rings`, `coverage_block`, `chunk_capacity`, `l_tile`,
`max_pixels`, `device_budget_bytes`, `workspace_limit`, `metadata_budget`,
`selection`, `detector_order` and `device`. Existing output is never overwritten.

The config's optional `systematics.pointing_error` table and detector-local
`pointing_error` overrides specify detector-frame dx/dy offsets, Gaussian
jitter standard deviations (radians), and a reproducible seed. Errors are
generated on-device for each sample using its stable detector name and
mission sample counter; the nominal pixels and mapmaking angles are preserved.

Disk space is checked after planning and before the output directory,
checkpoint or coverage files are created or an existing checkpoint is opened
for writing. The estimate (`pointing_disk_requirement`) counts only files that
do not exist yet, so resuming a pre-allocated checkpoint needs no second copy.
With `devices=[...]`, shards and the merged output are summed per filesystem
before any worker starts. A shortage raises `InsufficientDiskSpaceError`; the
summary records the preflight under `disk_space`. `disk_space_only=true`
returns the `disk_space_report` without creating anything, `disk_space_check=false`
skips the check, and `disk_space_probe(path)` replaces the free-space
observation (for example in tests). This is not a reservation: other
processes, quotas or later I/O failures can still exhaust the space.
"""
function convolve_pointing_to_hdf5 end

"""
    plan_pointing_convolution(config, harmonic_input_dir; kwargs...)

Choose a bounded execution plan for the on-the-fly GPU path (load Falcons).
Returns `options`, a keyword NamedTuple usable as
`convolve_pointing_to_hdf5(config, inputs, output; plan.options...)`, plus a
memory breakdown and the fixed pixel blocks. Planning reads inputs but writes
no output and runs no pointing kernels. Scientific precision remains that in `config`. Pointing-error runs reserve
a conservative angle interval and numerical orders; execution measures the
actual beta maximum in the coverage prepass and selects the final Wigner
parameters. Integer kappa and beta_order are minima for measured runs;
`"auto"` selects them from the absolute Wigner-element tolerance
(`convolution.pointing_wigner_atol`, default 1e-5).
Candidate selection uses a work-count heuristic,
not timing measurements or a claim of fastest performance.

Choose `device=0` or `devices=[0,1]` and optionally `device_budget_bytes`.
`l_tile`, `sky_batch_size`, `chunk_capacity` and `band_rings` accept `:auto`
or positive manual values. `coverage_block` defaults to 128 time samples;
`workspace_limit=:auto` reserves at most one eighth of the device budget,
capped by `max_workspace_limit=512<<20`. Auto candidate ceilings default to
64 l values, 8 skies, 1<<18 time samples and 16 rings per band.

For restart planning, `resume_from` is the checkpoint file (or its directory).
Its saved numerical controls and block layout are reused, checked against
current input/source provenance and the current memory budget. Incompatible
manual overrides are rejected. Inputs and checkpoints are kept read-only.

`plan.disk_space` lists the files the planned run would create, with bytes by
role and in total (`required_bytes`): paths are relative to the future output
directory for a new run, or absolute and existence-based for `resume_from`.
No free space is probed; execution checks the real filesystem again.
"""
function plan_pointing_convolution end

"""
    merge_pointing_hdf5(shard_paths, output_dir; resume=false, sky_batch_size=8)

Experimental merge of disjoint, committed on-the-fly pixel blocks. Load Falcons
for the writer extension. Input/config/source/block-plan provenance must match;
overlap, running shards and (by default) missing blocks are rejected. Copying is
bounded by a pixel block and sky batch. `require_complete=false` permits an
explicit partial output; the normal reader rejects it unless requested.

`convolve_pointing_to_hdf5(...; devices=[0,1])` runs one process per GPU and
uses this merge automatically, with checkpoints for every worker and the merge.
The same `disk_space_check`, `disk_space_only` and `disk_space_probe` keywords
apply: a new merged file is checked after the read-only shard validation and
before the destination is created; resuming an existing merge needs no copy.
"""
function merge_pointing_hdf5 end
