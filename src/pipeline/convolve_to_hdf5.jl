# Full-sky convolution to HDF5 with one map per beam. GPU workers take rings
# from a shared queue (run_rings). For each ring, process_ring! builds ringD and
# the scan moments once, K and U once per l tile, applies and contracts every
# beam batch, solves each batch (batch_stokes) and writes it (hdf5_file.jl).

function check_beta(angles, plan, ring)
    observed = 0.0
    for angle in angles, beta in angle.β
        isfinite(beta) && 0 <= beta <= Float64(plan.beta_max) ||
            throw(DomainError(beta, "ring $ring: beta outside automatic interval [0,$(plan.beta_max)]"))
        observed = max(observed, beta)
    end
    return observed
end

function prepare_context(cp, alm, table, device, T; spin_reduction=false)
    CUDA.device!(device)
    device_alm = device_table = context = nothing
    try
        device_alm = upload_alm_gpu(alm; spin_reduction)
        device_table = upload_wigner_table_gpu(table)
        context = ringd_context(cp; precision=T)
        CUDA.synchronize()
        return (device=device, alm=device_alm, table=device_table, ringd=context, geometry_cp=cp)
    catch
        context === nothing || free_ringd_context!(context)
        if device_table !== nothing
            CUDA.unsafe_free!(device_table.coefficients)
            CUDA.unsafe_free!(device_table.pair_lookup)
        end
        device_alm === nothing || CUDA.unsafe_free!(device_alm.values)
        rethrow()
    end
end

function free_context(context)
    CUDA.device!(context.device)
    CUDA.synchronize()
    free_ringd_context!(context.ringd)
    CUDA.unsafe_free!(context.table.coefficients)
    CUDA.unsafe_free!(context.table.pair_lookup)
    CUDA.unsafe_free!(context.alm.values)
    return nothing
end

"""One `(I, Q, U)` map per input beam."""
struct BeamMaps <: MapLayout
    batch_size::Int
    beam_ids
    beam_metadata
end

output_count(::BeamMaps, cp) = cp.numofbeam
output_batch_size(layout::BeamMaps) = layout.batch_size
output_indices(::BeamMaps, batch) = batch.indices
output_name(::BeamMaps) = :beams

"""`(sky, beam, I/Q/U, active_pixel)` of one beam batch on one ring."""
function batch_stokes(::BeamMaps, accumulator, geometry, positions, pixels, angles;
                      rcond, unseen, map_precision)
    T = real(eltype(accumulator))
    result = RingConvolution{T}(geometry.ring, geometry.first_pixel, geometry.pixel_count,
                                positions, pixels, accumulator)
    return ring_stokes(result, angles; rcond, unseen, precision=map_precision)
end

"""Device bytes of one ring's accumulators across all beams."""
accumulator_bytes(cp, T, active_count) =
    Int128(sizeof(Complex{T})) * cp.numofsky * cp.numofbeam * active_count * 2

extra_record(::BeamMaps, cp, T, active_count, batches) =
    (; accumulator_bytes=Int64(accumulator_bytes(cp, T, active_count)))

"""Write the layout's attributes and datasets; return its extra ring records."""
function write_layout!(file, layout::BeamMaps, cp, devices)
    attrs = attributes(file)
    attrs["schema"] = "EBCoDeCMB.beam_batched_hdf5.v1"
    # HDF5.jl reverses dimensions on disk. This deliberately gives C-order readers
    # (Python, h5dump) the conventional (sky, beam, stokes, pixel), with pixels
    # contiguous on disk.
    attrs["disk_axes"] = "sky,beam,stokes,pixel"
    attrs["julia_axes"] = "pixel,stokes,beam,sky"
    attrs["numofbeam"] = cp.numofbeam
    attrs["beam_batch_size"] = layout.batch_size
    file["beam_ids"] = string.(layout.beam_ids)
    file["devices"] = devices
    write_metadata_group!(file, "beam_metadata", layout.beam_metadata)
    return ("accumulator_bytes",)
end

# cuFFT reports a workspace it cannot allocate as CUFFT_ALLOC_FAILED or, when a
# plan is made, as CUFFT_INTERNAL_ERROR (seen on an RTX A6000 with CUDA.jl 6.3).
is_device_oom(error) = error isa CUDA.OutOfGPUMemoryError ||
    (error isa CUDA.CUFFT.CUFFTError &&
     error.code in (CUDA.CUFFT.CUFFT_ALLOC_FAILED, CUDA.CUFFT.CUFFT_INTERNAL_ERROR))

"""
    with_tile_backoff(attempt, reset, width; adaptive) -> (result, width, retries)

Run `attempt(width)`. When the device runs out of memory and `adaptive` holds,
call `reset()`, halve the width and try again; at width 1 the error propagates.
"""
function with_tile_backoff(attempt, reset, width::Integer; adaptive::Bool)
    retries = 0
    while true
        try
            return attempt(width), width, retries
        catch error
            adaptive && width > 1 && is_device_oom(error) || rethrow()
            reset()
            width = cld(width, 2)
            retries += 1
        end
    end
end

function process_ring!(writer, layout, context, cp, buffer, batches, plan, ring;
                       l_tile, max_l_tile, memory_fraction, count_fft, moment_method,
                       rcond, unseen, map_precision, batch_callback, progress_callback,
                       pointing_error=nothing)
    T = typeof(plan.beta_max)
    started_ns = time_ns()
    geometry = ring_geometry(cp, ring)
    active = nothing
    moments = []
    geometry_cp = context.geometry_cp
    accumulators = CuArray{Complex{T},4}[]
    plan_cache = _SkyRingFFTPlanCache()
    try
        active, angles = make_ring_angles(cp, geometry, buffer; pointing_error)
        hits = ring_hit_count(buffer, ring)
        observed = check_beta(angles, plan, ring)
        if active === nothing
            finish_ring!(writer, merge((
                ring=ring, device=context.device, observed_beta_max=observed,
                hit_count=hits, active_pixels=0, l_tile=0, tile_count=0,
                scan_moment_builds=0, ringd_builds=0, sky_fft_builds=0,
                kernel_builds=0, beam_applications=0, estimated_tile_bytes=0,
                tile_retries=0,
            ), extra_record(layout, cp, T, 0, ())), progress_callback; started_ns)
            return nothing
        end
        positions = Int.(Array(active.positions))
        pixels = geometry.first_pixel .+ positions .- 1
        ringd = ringd_blocks_recursion_gpu!(context.ringd, geometry_cp, geometry.theta)
        moments = _pipeline_moments(plan, angles, batches[1].blm; method=moment_method,
                                   memory_fraction=memory_fraction)
        accumulator_bytes(cp, T, length(active)) <= memory_fraction * Float64(_available_device_bytes()) ||
            throw(ArgumentError("ring $ring: all-beam ring accumulators exceed the memory budget"))
        for batch in batches
            push!(accumulators, CUDA.zeros(Complex{T}, cp.numofsky,
                  length(batch.indices), length(active), 2))
        end
        cp_batch = ConvolutionParams(geometry_cp; numofbeam=maximum(length(b.indices) for b in batches))
        selected, selected_bytes = select_tile(cp_batch, geometry, active, T, l_tile,
                                               max_l_tile, memory_fraction; count_fft,
                                               spin_reduction=size(context.alm.values, 2)==2)
        # The model and the cuFFT estimate size the tile; should the device still
        # run out, an automatic tile restarts the ring's tiles at half the width.
        reset_tiles = () -> begin
            CUDA.synchronize()
            foreach(accumulator -> fill!(accumulator, 0), accumulators)
            _release_sky_ring_fft_plans!(plan_cache)
            CUDA.reclaim()
        end
        tile_count, width, tile_retries = with_tile_backoff(
                reset_tiles, selected; adaptive=l_tile === :auto) do width
            tile_count = 0
            for l_first in cp.lstart:width:cp.lstop
                l_last = min(l_first + width - 1, cp.lstop)
                kernel = sky = active_sky = nothing
                try
                    sky = build_sky_ring_gpu(
                        geometry_cp, ringd, context.alm, geometry.phi_pixels, l_first, l_last;
                        plan_cache=plan_cache,
                    )
                    active_sky = select_active_sky_ring_gpu(sky, active)
                    # Stream one Fourier kernel at a time; the sky tile is shared
                    # by all HWP components and all beam batches.
                    for (j, moment) in enumerate(moments)
                        kernel = build_effective_kernel_gpu(context.table, moment, l_first, l_last)
                        try
                            for (batch, accumulator) in zip(batches, accumulators)
                                effective = nothing
                                try
                                    effective = apply_beams_gemm_gpu(context.table, kernel,
                                        _beam_component(batch.blm, j), l_first, l_last;
                                        spin_reduction=active_sky isa _SpinReducedSkyRing)
                                    accumulate_convolution_tile_gemm_gpu!(accumulator, active_sky, effective)
                                finally
                                    effective === nothing || CUDA.unsafe_free!(effective)
                                end
                            end
                        finally
                            CUDA.unsafe_free!(kernel)
                            kernel = nothing
                        end
                    end
                    tile_count += 1
                finally
                    CUDA.synchronize()
                    active_sky === nothing || free_active_sky_ring!(active_sky, sky)
                    sky === nothing || CUDA.unsafe_free!(sky)
                    kernel === nothing || CUDA.unsafe_free!(kernel)
                end
            end
            tile_count
        end
        tile_bytes = selected_bytes ÷ selected * width
        for (batch, accumulator) in zip(batches, accumulators)
            compact = batch_stokes(layout, accumulator, geometry, positions, pixels, angles;
                                   rcond, unseen, map_precision)
            indices = output_indices(layout, batch)
            stokes = fill(map_precision(unseen), cp.numofsky, length(indices), 3, geometry.pixel_count)
            stokes[:, :, :, positions] = compact
            write_batch!(writer, layout, geometry, indices, stokes, batch_callback)
        end
        finish_ring!(writer, merge((
            ring=ring, device=context.device, observed_beta_max=observed,
            hit_count=hits, active_pixels=length(active), l_tile=width, tile_count=tile_count,
            scan_moment_builds=length(moments), ringd_builds=1, sky_fft_builds=tile_count,
            kernel_builds=tile_count * length(moments), beam_applications=tile_count * length(batches) * length(moments),
            estimated_tile_bytes=Int64(tile_bytes), tile_retries=tile_retries,
        ), extra_record(layout, cp, T, length(active), batches)), progress_callback; started_ns)
    finally
        try
            CUDA.synchronize()
            _release_sky_ring_fft_plans!(plan_cache)
        finally
            foreach(CUDA.unsafe_free!, accumulators)
            foreach(CUDA.unsafe_free!, moments)
            active === nothing || CUDA.unsafe_free!(active.positions)
        end
    end
    return nothing
end

"""
Record the HWP model of `blm` in an open HDF5 file.

`hwp_response` is `rotating` for a fixed HWP-frame matrix (`hwp_mueller_iquv`)
and `fourier` for the 0f/2f/4f focal-plane tables (`hwp_mueller_0f_iquv`,
`hwp_mueller_{2f,4f}_{amplitude,phase}_iquv`). Every matrix is 4x4 IQUV.
"""
function write_hwp_provenance(file, blm::PreparedHWPBlm)
    attributes(file)["hwp_angle_frame"] = "beam focal plane"
    attributes(file)["hwp_demodulation"] = "2psi+4eta"
    attributes(file)["hwp_effective_bnmax"] = blm.effective_bnmax
    attributes(file)["hwp_lowell"] = string(blm.lowell_hwp)
    attributes(file)["hwp_mueller_julia_axes"] = "output_Stokes,input_Stokes"
    attributes(file)["hwp_mueller_disk_axes"] = "input_Stokes,output_Stokes"
    if blm.mueller_fourier === nothing
        attributes(file)["hwp_response"] = "rotating"
        file["hwp_mueller_iquv"] = blm.mueller
    else
        table = blm.mueller_fourier
        attributes(file)["hwp_response"] = "fourier"
        attributes(file)["hwp_mueller_formula"] =
            "M(eta) = M0f + sum_{n=2,4} A_nf .* cos.(n*eta .+ phi_nf), phases in radians"
        file["hwp_mueller_0f_iquv"] = table.mueller_0f
        file["hwp_mueller_2f_amplitude_iquv"] = table.mueller_2f.amplitude
        file["hwp_mueller_2f_phase_iquv"] = table.mueller_2f.phase
        file["hwp_mueller_4f_amplitude_iquv"] = table.mueller_4f.amplitude
        file["hwp_mueller_4f_phase_iquv"] = table.mueller_4f.phase
    end
    file["hwp_fourier_modes"] = string.(blm.modes)
    return nothing
end

"""
Check what every layout needs; return the ring list, the device list and the
absolute output path.
"""
function check_run_inputs(cp, buffer, alm::PreparedAlm{T}, blm::Union{PreparedBlm{T},PreparedHWPBlm{T}};
                          map_precision, rings, devices, output_path, l_tile, max_l_tile,
                          memory_fraction, rcond, unseen, reclaim_interval) where {T}
    cp.HWP == (blm isa PreparedHWPBlm) ||
        throw(ArgumentError("HWP=true requires PreparedHWPBlm; HWP=false requires PreparedBlm"))
    cp.HWP && length(buffer.hwp_angle) != buffer.stored_samples &&
        throw(ArgumentError("HWP scan buffer requires one angle per stored sample"))
    cp.noise && throw(ArgumentError("noise is not supported"))
    T in (Float32, Float64) && map_precision in (Float32, Float64) ||
        throw(ArgumentError("compute/map precision must be Float32 or Float64"))
    for prepared in (alm, blm)
        (prepared.lstart, prepared.lstop, prepared.lmax) == (cp.lstart, cp.lstop, cp.lmax) ||
            throw(ArgumentError("prepared harmonics do not match cp multipoles"))
    end
    alm.numofsky == cp.numofsky && blm.numofbeam == cp.numofbeam && blm.bnmax == cp.bnmax ||
        throw(ArgumentError("prepared sky/beam dimensions do not match cp"))
    buffer.nside == cp.nside_output || throw(ArgumentError("scan-buffer nside does not match cp"))
    resolve_max_l_tile(max_l_tile, cp.lstop - cp.lstart + 1)
    l_tile === :auto || (l_tile isa Integer && l_tile > 0) || throw(ArgumentError("invalid l_tile"))
    resolve_memory_fraction(memory_fraction)
    isfinite(rcond) && rcond >= 0 || throw(ArgumentError("invalid rcond"))
    isinf(unseen) && throw(ArgumentError("unseen must be finite or NaN"))
    reclaim_interval >= 0 || throw(ArgumentError("invalid reclaim_interval"))
    ring_list = Int.(collect(rings))
    !isempty(ring_list) && allunique(ring_list) &&
        all(r -> buffer.first_ring <= r <= buffer.last_ring, ring_list) ||
        throw(ArgumentError("rings must be unique and inside the scan buffer"))
    device_list = resolve_devices(devices)
    !isempty(device_list) && allunique(device_list) &&
        all(d -> 0 <= d < length(CUDA.devices()), device_list) || throw(ArgumentError("invalid devices"))
    Threads.nthreads() >= length(device_list) || throw(ArgumentError("start Julia with at least one thread per GPU"))
    path = abspath(output_path)
    ispath(path) && throw(ArgumentError("output already exists: $path"))
    isdir(dirname(path)) || throw(ArgumentError("output directory does not exist"))
    return ring_list, device_list, path
end

"""
`devices=:auto` is every CUDA device, as far as there is one Julia thread each.
"""
function resolve_devices(devices)
    devices === :auto || return Int.(collect(devices))
    CUDA.functional() || throw(ArgumentError("devices=:auto needs a functional CUDA device"))
    available = length(CUDA.devices())
    count = min(available, Threads.nthreads())
    count < available && @warn "devices=:auto uses $count of $available GPUs: " *
        "start Julia with --threads=$available to use all of them"
    return collect(0:count - 1)
end

"""Smallest free device memory among `device_list`, before anything is uploaded."""
function available_bytes_on(device_list)
    original = CUDA.device()
    try
        return minimum(device_list) do device
            CUDA.device!(device)
            _available_device_bytes()
        end
    finally
        CUDA.device!(original)
    end
end

"""
Beams per batch: the given positive count of `multiple`-beam units, or with
`:auto` the choice of `plan_beam_batches` for the tightest device.
"""
function resolve_batch_size(setting, cp, blm, T, device_list; multiple=1, beta_order, l_tile,
                            max_l_tile, memory_fraction, spin_reduction::Bool=false)
    if setting !== :auto
        setting isa Integer && setting > 0 ||
            throw(ArgumentError("batch size must be :auto or a positive integer"))
        return Int(setting)
    end
    geometry_cp = _geometry_params(cp, blm)
    moment_count = blm isa PreparedHWPBlm ? length(blm.modes) : 1
    plan = plan_beam_batches(geometry_cp, T; available_bytes=available_bytes_on(device_list),
                             memory_fraction, l_tile, max_l_tile, beta_order, multiple,
                             moment_count, spin_reduction)
    return plan.batch_size ÷ multiple
end

"""
Run every requested ring of `layout` and write the HDF5 file at `path`.
Persistent device contexts consume a dynamic ring queue.
"""
function run_rings(layout, cp, buffer, alm::PreparedAlm{T}, blm, batches, path, ring_list,
                   device_list; beta_order, l_tile, max_l_tile, memory_fraction,
                   moment_method, map_precision, rcond, unseen, reclaim_interval,
                   sky_ids, metadata, batch_callback, progress_callback,
                   batch_size_setting="manual", spin_reduction::Symbol=:auto,
                   reduce_spin::Bool=_resolve_spin_reduction(alm, spin_reduction),
                   pointing_error::_BufferedPointingError=nothing) where {T}
    _pointing_error_for_buffer(pointing_error,buffer)
    geometry_cp = _geometry_params(cp, blm)
    plan = _pointing_scan_plan(geometry_cp, pointing_error; beta_order, precision=T)
    table = build_wigner_chebyshev_table_cpu(geometry_cp, plan)
    fraction, count_fft = resolve_memory_fraction(memory_fraction)
    tile_cap = resolve_max_l_tile(max_l_tile, cp.lstop - cp.lstart + 1)
    contexts = []
    try
        # Serial first-use CUDA setup avoids concurrent context initialization.
        for device in device_list
            push!(contexts, prepare_context(geometry_cp, alm, table, device, T;
                                           spin_reduction=reduce_spin))
        end
        h5open(path, "w") do file
            writer = make_writer(file, layout, cp, plan, ring_list, T, map_precision,
                                 device_list, sky_ids, metadata,
                                 (; rcond, unseen, l_tile, max_l_tile=tile_cap,
                                    memory_fraction=fraction, moment_method,
                                    batch_size_setting,
                                    max_l_tile_setting=max_l_tile === :auto ? "auto" : "manual",
                                    memory_fraction_setting=memory_fraction === :auto ? "auto" : "manual"))
            attributes(file)["spin_reduction"] = reduce_spin
            attributes(file)["spin_reduction_requested"] = string(spin_reduction)
            attributes(file)["sky_ring_representation"] = reduce_spin ?
                "independent_real_stokes" : "full_complex_0_plus2_minus2"
            blm isa PreparedHWPBlm && write_hwp_provenance(file, blm)
            _write_pointing_error_provenance(file, pointing_error)
            next_ring = Threads.Atomic{Int}(1)
            failed = Threads.Atomic{Bool}(false)
            try
                @sync for context in contexts
                    Threads.@spawn begin
                        CUDA.device!(context.device)
                        processed = 0
                        try
                            while !failed[]
                                index = Threads.atomic_add!(next_ring, 1)
                                index > length(ring_list) && break
                                process_ring!(writer, layout, context, cp, buffer, batches, plan,
                                              ring_list[index]; l_tile, max_l_tile=tile_cap,
                                              memory_fraction=fraction, count_fft,
                                              moment_method, rcond, unseen,
                                              map_precision, batch_callback, progress_callback,
                                              pointing_error)
                                processed += 1
                                if reclaim_interval > 0 && processed % reclaim_interval == 0
                                    CUDA.synchronize()
                                    CUDA.reclaim()
                                end
                            end
                        catch
                            failed[] = true
                            rethrow()
                        end
                    end
                end
                writer.state[:] = UInt8[1]
                flush(file)
            catch
                writer.state[:] = UInt8[2]
                flush(file)
                rethrow()
            finally
                close_writer(writer)
            end
        end
    finally
        foreach(free_context, contexts)
    end
    return path
end

"""
    convolve_to_hdf5(cp, buffer, alm, blm; output_path, kwargs...) -> String

Convolve every sky with every beam along the scan in `buffer`, solve each pixel for
I, Q and U, and write one map per sky and beam to a new HDF5 file. Returns the
absolute path of the file. Needs a CUDA GPU.

- `cp`: [`ConvolutionParams`](@ref) that match the other inputs.
- `buffer`: [`RingScanBuffer`](@ref) from [`build_ring_scan_buffer`](@ref).
- `alm`: skies from [`prepare_alm`](@ref).
- `blm`: beams from [`prepare_blm`](@ref), or from [`prepare_hwp_blm`](@ref) when
  `cp.HWP` is true, with the same precision as `alm`.

Read a ring with [`read_ring_hdf5`](@ref).

Output and map solution:

- `output_path`: file to create. Its directory must exist, and an existing file is
  never overwritten.
- `rings`: rings to process; by default all rings of the buffer.
- `map_precision`: `Float32` or `Float64`; by default the precision of `alm`.
- `rcond=1e-2`: a pixel is solved only if the reciprocal condition number of its
  3×3 system is larger than this value.
- `unseen=NaN`: value of pixels that have no samples or are not solved.
- `sky_ids`, `beam_ids`: labels stored in the file; by default `"1"`, `"2"`, ...
- `metadata`, `beam_metadata`: dictionaries stored in the file. Every value of
  `beam_metadata` is a vector with one element per beam.

Numerical settings and GPU use:

- `beta_order=8`: number of Chebyshev polynomials within a pixel.
- `devices=[0]`: CUDA device numbers, starting at 0. Julia needs one thread per device;
  `:auto` uses as many devices as there are threads.
- `beam_batch_size=:auto`: number of beams applied together.
- `l_tile=:auto`, `max_l_tile=:auto`: number of multipoles processed together, and
  its upper limit.
- `memory_fraction=:auto`: share of the free GPU memory that the multipole tiles
  may use, in `(0, 1]`.
- `moment_method=:direct`: `:direct` or `:gemm`; see [`scan_moments_gpu`](@ref).
- `reclaim_interval=16`: number of rings after which each GPU returns cached memory;
  0 disables this.
- `spin_reduction=:auto`: use the smaller representation of the sky when the coefficients
  are those of real I, Q and U maps. `:on` requires this and `:off` never uses it. See
  [Real Stokes spin reduction](@ref).

Instrument systematics:

- `pointing_error=nothing`: a [`PointingError`](@ref) with constant offsets, or an
  [`AlignedPointingError`](@ref) with one offset per sample of `buffer`. The signal is
  computed at the displaced pointing, and the map is solved with the nominal one. See
  [Instrument systematics](@ref).

Callbacks:

- `progress_callback`: called with a named tuple of the ring record after each
  finished ring.
- `batch_callback`: called with `(; ring, pixels, beams, stokes)` after each written
  batch. `stokes` has the axes `(sky, beam, I/Q/U, ring pixel)` and must be copied
  if it is kept.

[Runtime options](@ref) describes the automatic settings. If a run fails, the rings
that were finished stay readable, but the run cannot be resumed.
"""
function convolve_to_hdf5(cp::ConvolutionParams, buffer::RingScanBuffer,
                         alm::PreparedAlm{T}, blm::Union{PreparedBlm{T},PreparedHWPBlm{T}};
                         output_path::AbstractString, beam_batch_size=:auto,
                         devices=[0], rings=buffer.first_ring:buffer.last_ring,
                         beta_order::Integer=8, l_tile=:auto, max_l_tile=:auto,
                         memory_fraction=:auto, moment_method::Symbol=:direct,
                         map_precision::Type=T, rcond::Real=1e-2, unseen::Real=NaN,
                         reclaim_interval::Integer=16, spin_reduction::Symbol=:auto,
                         pointing_error::_BufferedPointingError=nothing,
                         sky_ids=string.(1:cp.numofsky), beam_ids=string.(1:cp.numofbeam),
                         metadata=Dict{String,Any}(), beam_metadata=Dict{String,Any}(),
                         batch_callback=nothing, progress_callback=nothing) where {T}
    ring_list, device_list, path = check_run_inputs(
        cp, buffer, alm, blm; map_precision, rings, devices, output_path, l_tile,
        max_l_tile, memory_fraction, rcond, unseen, reclaim_interval)
    reduce_spin = _resolve_spin_reduction(alm, spin_reduction)
    batch_size = resolve_batch_size(beam_batch_size, cp, blm, T, device_list; beta_order, l_tile,
                                    max_l_tile, memory_fraction, spin_reduction=reduce_spin)
    length(sky_ids) == cp.numofsky && length(beam_ids) == cp.numofbeam || throw(ArgumentError("ID counts do not match cp"))
    for (key, values) in beam_metadata
        values isa AbstractVector && length(values) == cp.numofbeam ||
            throw(ArgumentError("beam metadata $key must have one value per beam"))
    end
    layout = BeamMaps(batch_size, beam_ids, beam_metadata)
    return run_rings(layout, cp, buffer, alm, blm, beam_batches(blm, batch_size), path,
                     ring_list, device_list; beta_order, l_tile, max_l_tile, memory_fraction,
                     moment_method, map_precision, rcond, unseen, reclaim_interval, sky_ids,
                     metadata, batch_callback, progress_callback, spin_reduction, reduce_spin,
                     pointing_error,
                     batch_size_setting=beam_batch_size === :auto ? "auto" : "manual")
end
