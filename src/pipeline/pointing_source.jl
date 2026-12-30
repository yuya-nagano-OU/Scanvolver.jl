"""
    convolve_pointing_to_hdf5(config, input_dir, output_dir; kwargs...) -> Dict

Convolve every sky with the detectors of a simulated scan, computing the pointings on
the GPU, and write one combined map per sky to `output_dir/maps.h5`. Load `Falcons`
first. Needs a CUDA GPU.

- `config`: dictionary with the scan, the detectors and the numerical settings; see
  [On-the-fly pointing](@ref).
- `input_dir`: directory with `sky_alm.h5` and `beam_alm.h5`.
- `output_dir`: directory for the results. An existing result is never overwritten.

The optional tables of `config["systematics"]` add pointing, gain and polarization-angle
errors to the signal; the map is solved with the nominal pointing. A list of pointing
error seeds gives one map per seed instead of one per sky. See
[Instrument systematics](@ref).

Get the keywords from [`plan_pointing_convolution`](@ref), which fits them to the GPU
memory:

```julia
plan = plan_pointing_convolution(config, input_dir)
summary = convolve_pointing_to_hdf5(config, input_dir, output_dir; plan.options...)
result = read_pointing_hdf5(joinpath(output_dir, "maps.h5"))
```

The returned summary is also written to `output_dir/summary.toml`. Among its entries are
`"complete"`, `"wall_seconds"`, `"valid_pixels"` (number of solved pixels) and
`"counts"`, where `"selected_hits"` is the number of samples used.

GPU and block sizes; the defaults apply when no plan is passed:

- `device=0`, or `devices=[0, 1]` for one process per GPU. CUDA device numbers start
  at 0.
- `device_budget_bytes=0`: GPU memory to use; 0 chooses it from the free memory.
- `sky_batch_size=8`, `l_tile=8`: skies and multipoles processed together.
- `band_rings=4`, `max_pixels`: largest number of rings and of pixels in a block.
- `chunk_capacity=1<<18`: samples generated together.
- `coverage_block=128`: consecutive samples that are selected or skipped together.
- `workspace_limit=512<<20`: bytes of temporary GPU memory for the scan moments.
- `metadata_budget=256<<20`: bytes of host memory for the tables of `coverage_block`.
- `beam_cache_budget=256<<20`, `sky_cache_budget=2<<30`, `plan_cache_budget=8<<20`:
  bytes of the caches for beams, skies (host) and detector plans (GPU).
- `reclaim_per_band=true`: return cached GPU memory after every block.

Choice of the work:

- `selection=:coverage`: generate only the samples that can fall in a block. `:full`
  generates all samples for every block.
- `group_beams=true`: combine detectors that have the same beam before the beam is
  applied.
- `detector_order`: order in which the detectors are processed.
- `block_indices=nothing`: compute only these pixel blocks, which leaves the map
  incomplete.
- `resume=false`: continue an interrupted run; see
  [`plan_pointing_convolution`](@ref).
- `progress_callback=nothing`: called with `(; block, first_pixel, last_pixel)` after
  each finished block. Not available with several `devices`.

Disk space:

- `disk_space_check=true`: compare the size of the new files with the free space before
  anything is created, and throw [`InsufficientDiskSpaceError`](@ref) if it is too
  small. The space is not reserved.
- `disk_space_only=false`: with `true`, return the [`disk_space_report`](@ref) and do
  not run.
- `disk_space_probe`: function that measures the free space, as in
  [`disk_space_report`](@ref).
"""
function convolve_pointing_to_hdf5 end

"""
    plan_pointing_convolution(config, input_dir; kwargs...) -> NamedTuple

Choose the block sizes of an on-the-fly run so that it fits the GPU memory. Load
`Falcons` first. Needs a CUDA GPU. The inputs are read, nothing is written, and the
settings in `config` are not changed.

With a pointing error, the plan reserves memory for the largest possible displacement. The
run then measures the displacement and sets the Fourier band and the Chebyshev order from
it; integer `kappa` and `beta_order` in `config` are lower limits. See
[Instrument systematics](@ref).

The result has the fields

- `options`: keywords for [`convolve_pointing_to_hdf5`](@ref).
- `blocks`: ring and pixel range of each pixel block.
- `metadata`: dictionary that describes the plan, for example
  `"estimated_peak_bytes"` and `"planned_blocks"`.
- `disk_space`: files that the run will create, with the total in `required_bytes`.
- `run_fingerprint`, `provenance`: identification of the inputs, settings and source.

GPU:

- `device=0`, or `devices=[0, 1]` to use several GPUs.
- `device_budget_bytes=0`: memory limit per GPU. By default 80% of the free memory, or
  70% with `devices`; a larger value has no effect.

Sizes, each `:auto` or a positive integer that fixes it:

| Keyword | Upper limit of `:auto` |
|:---|:---|
| `l_tile` | `max_l_tile=64` |
| `sky_batch_size` | `max_sky_batch_size=8` |
| `chunk_capacity` | `max_chunk_capacity=1<<18` |
| `band_rings` | `max_band_rings=16` |
| `workspace_limit` | `max_workspace_limit=512<<20` |
| `coverage_block` | 128 |

`max_pixels`, `selection`, `group_beams`, `detector_order` and the cache budgets are
passed on to [`convolve_pointing_to_hdf5`](@ref), which describes all sizes.

To continue an interrupted run, pass its output directory, or its `maps.h5`, as
`resume_from`. The plan then repeats the saved sizes and blocks, and an
`ArgumentError` is raised if the inputs, `config`, the source or a size given here
differ.
"""
function plan_pointing_convolution end

"""
    merge_pointing_hdf5(paths, output_dir; kwargs...) -> Dict

Combine partial results of one on-the-fly run into `output_dir/maps.h5`. Load `Falcons`
first. `convolve_pointing_to_hdf5` with several `devices` does this itself.

`paths` are the `maps.h5` files, or their directories. They must come from the same
inputs, settings and block plan, and contain different finished blocks. Returns a
summary, which is also written to `output_dir/summary.toml`.

- `require_complete=true`: throw an error if a block is missing. With `false` the
  result is incomplete, and [`read_pointing_hdf5`](@ref) needs `require_complete=false`
  as well.
- `resume=false`: continue an interrupted merge.
- `sky_batch_size=8`: skies copied together.
- `disk_space_check=true`, `disk_space_only=false`, `disk_space_probe`: as in
  [`convolve_pointing_to_hdf5`](@ref).
"""
function merge_pointing_hdf5 end
