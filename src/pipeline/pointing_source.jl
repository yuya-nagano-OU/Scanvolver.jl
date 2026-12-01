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
"""
function convolve_pointing_to_hdf5 end

"""
    merge_pointing_hdf5(shard_paths, output_dir; resume=false, sky_batch_size=8)

Experimental merge of disjoint, committed on-the-fly pixel blocks. Load Falcons
for the writer extension. Input/config/source/block-plan provenance must match;
overlap, running shards and (by default) missing blocks are rejected. Copying is
bounded by a pixel block and sky batch. `require_complete=false` permits an
explicit partial output; the normal reader rejects it unless requested.

`convolve_pointing_to_hdf5(...; devices=[0,1])` runs one process per GPU and
uses this merge automatically, with checkpoints for every worker and the merge.
"""
function merge_pointing_hdf5 end
