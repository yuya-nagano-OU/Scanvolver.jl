"""
    ring_memory_bytes(cp, ring_pixel_count, active_count, l_tile;
                      precision=Float64, complete_ring=false,
                      spin_reduction=false) -> NamedTuple

GPU memory in bytes for one ring of `ring_pixel_count` pixels, `active_count` of them hit,
with `l_tile` multipoles processed together. Set `complete_ring=true` when every pixel is
hit.

- `ringd_plan`, `ringd`, `accumulated`: arrays kept for the whole ring; their sum is
  `persistent`.
- `effective_kernel`, `beam_workspace`, `effective_beam`, `sky_ring`, `active_sky_ring`,
  `sky_fft`, `contraction_workspace`: arrays of one `l` tile; `tile_peak` is the largest amount in use at once.
- `total = persistent + tile_peak`.

The scan moments ([`scan_moments_gemm_memory_bytes`](@ref)) and the workspace of the
Fourier transform ([`sky_ring_fft_workspace_bytes`](@ref)) are not included.

Set `spin_reduction=true` for the memory of the reduced representation described in
[Real Stokes spin reduction](@ref). `sky_fft` and `contraction_workspace` are its
temporary arrays.
"""
function ring_memory_bytes(
    cp::ConvolutionParams,
    ring_pixel_count::Integer,
    active_count::Integer,
    l_tile::Integer;
    precision::Type=Float64,
    complete_ring::Bool=false,
    spin_reduction::Bool=false,
)
    precision in (Float32, Float64) || throw(ArgumentError(
        "precision must be Float32 or Float64, got $precision",
    ))
    ring_pixels = Int(ring_pixel_count)
    actives = Int(active_count)
    tile = Int(l_tile)
    ring_pixels > 0 || throw(ArgumentError(
        "ring_pixel_count must be positive, got $ring_pixels",
    ))
    0 < actives <= ring_pixels || throw(ArgumentError(
        "active_count must be in 1:$ring_pixels, got $actives",
    ))
    tile >= 1 || throw(ArgumentError("l_tile must be positive, got $tile"))

    complex_bytes = Int128(2 * sizeof(precision))
    real_bytes = Int128(sizeof(precision))
    int32_bytes = Int128(4)

    Mmax = calc_Mmax(cp, cp.lstop)
    nmax = calc_nmax(cp, cp.lstop)
    M_count = Int128(2 * Mmax + 1)
    delta_count = Int128(2 * cp.κ + 1)
    term_count = Int128(3) * M_count * tile
    batch_count = M_count * tile
    beams = Int128(cp.numofbeam)
    skies = Int128(cp.numofsky)
    l_count = Int128(cp.lstop - cp.lstart + 1)

    # One seed per (m, M): M = 0 contributes m = 0:lstop, every other M the
    # full -lstop:lstop.
    pair_count =
        Int128(cp.lstop + 1) + Int128(Mmax) * Int128(2 * cp.lstop + 1)
    # m, M, l0 and the two powers as Int32, the sign in the compute precision
    # and the log coefficient in Float64 (the seed is always built in Float64).
    ringd_plan = pair_count *
        (Int128(5) * int32_bytes + real_bytes + Int128(sizeof(Float64)))
    ringd = Int128(2 * cp.lstop + 1) * M_count * l_count * complex_bytes
    accumulated = skies * beams * Int128(actives) * 2 * complex_bytes
    persistent = ringd_plan + ringd + accumulated

    effective_kernel =
        delta_count * Int128(actives) * batch_count * 2 * complex_bytes
    beam_matrices = Int128(3) * beams * delta_count * batch_count * complex_bytes
    gemm_output = Int128(3) * beams * Int128(actives) * batch_count * complex_bytes
    packed_blm =
        Int128(2 * nmax + 1) * 3 * beams * Int128(tile) * complex_bytes
    effective_beam = term_count * beams * Int128(actives) * 2 * complex_bytes
    beam_workspace = max(packed_blm, beam_matrices + gemm_output)

    sky_bytes = spin_reduction ? real_bytes : complex_bytes
    sky_ring = skies * term_count * Int128(ring_pixels) * sky_bytes
    active_sky_ring = complete_ring ?
        Int128(0) :
        skies * term_count * Int128(actives) * sky_bytes

    sky_fft = spin_reduction ?
        skies * (3Int128(Mmax)+2) * tile * Int128(ring_pixels) * complex_bytes : Int128(0)
    contraction_workspace = spin_reduction ?
        skies * beams * Int128(actives) * complex_bytes : Int128(0)
    build_peak = effective_kernel + beam_workspace + effective_beam
    contract_peak = effective_beam + sky_ring + active_sky_ring + contraction_workspace
    tile_peak = max(build_peak, contract_peak, sky_fft + sky_ring)

    return (
        ringd_plan=ringd_plan,
        ringd=ringd,
        accumulated=accumulated,
        persistent=persistent,
        effective_kernel=effective_kernel,
        beam_workspace=beam_workspace,
        effective_beam=effective_beam,
        sky_ring=sky_ring,
        active_sky_ring=active_sky_ring,
        sky_fft=sky_fft,
        contraction_workspace=contraction_workspace,
        tile_peak=tile_peak,
        total=persistent + tile_peak,
    )
end

"""
    max_indexable_l_tile(cp, active_count) -> Int

Largest number of multipoles that can be processed together for `active_count` hit pixels
with 32-bit indices, regardless of the free memory. The result is 0 if not even one
multipole fits; the ring then has to be split by pixels.
"""
function max_indexable_l_tile(
    cp::ConvolutionParams,
    active_count::Integer,
)
    actives = Int128(active_count)
    actives > 0 || throw(ArgumentError(
        "active_count must be positive, got $active_count",
    ))
    Mmax = calc_Mmax(cp, cp.lstop)
    M_count = Int128(2 * Mmax + 1)
    delta_count = Int128(2 * cp.κ + 1)
    beams = Int128(cp.numofbeam)
    limit = Int128(typemax(Int32))

    # Per unit of l tile, from the four Int32-indexed launches.
    per_tile = max(
        Int128(2) * delta_count * actives * M_count,   # compact kernel
        Int128(3) * beams * delta_count * M_count,     # beam GEMM matrices
        Int128(2) * 3 * M_count * beams * actives,     # effective beam tile
        Int128(3) * beams * actives * M_count,         # beam GEMM output
    )
    per_tile == 0 && return cp.lstop - cp.lstart + 1
    return Int(min(Int128(cp.lstop - cp.lstart + 1), limit ÷ per_tile))
end

"""Free device memory, counting memory CUDA.jl has cached for reuse."""
_available_device_bytes() = min(Int128(CUDA.total_memory()),
                                Int128(CUDA.free_memory()) + Int128(CUDA.cached_memory()))

"""
    streamed_tile_bytes(cp_batch, ring_pixels, active_pixels, l_tile;
                        precision=Float32, complete_ring=false)

Peak GPU memory in bytes of one `l` tile in [`convolve_to_hdf5`](@ref). `cp_batch` is a
[`ConvolutionParams`](@ref) whose `numofbeam` is the beam batch size. The scan moments,
ringD, the accumulators, the uploaded inputs and the workspace of the Fourier transform
are not included.
"""
function streamed_tile_bytes(cp, ring_pixels, active_pixels, tile;
                             precision=Float32, complete_ring=false,
                             spin_reduction::Bool=false)
    sizes = ring_memory_bytes(cp, ring_pixels, active_pixels, tile;
                              precision, complete_ring, spin_reduction)
    bytes = Int128(sizeof(Complex{precision}))
    modes = Int128(2calc_Mmax(cp, cp.lstop) + 1)
    delta = Int128(2cp.κ + 1)
    beams = Int128(cp.numofbeam)
    packed = Int128(2calc_nmax(cp, cp.lstop) + 1) * 3 * beams * tile * bytes
    matrices = 3 * beams * delta * modes * tile * bytes
    gemm = 3 * beams * Int128(active_pixels) * modes * tile * bytes
    beam_peak = max(packed + matrices, matrices + gemm + sizes.effective_beam)
    contract_peak = sizes.effective_beam + sizes.contraction_workspace
    return max(sizes.sky_fft + sizes.sky_ring,
        sizes.effective_kernel + sizes.sky_ring + sizes.active_sky_ring + max(beam_peak, contract_peak))
end

# What `memory_fraction=:auto` leaves unused: the explicit buffers and the cuFFT
# workspace are both counted then, so this only covers allocator granularity.
const _AUTO_MEMORY_FRACTION = 0.95
# A cuFFT plan measures about 10 MiB above cufftEstimateMany, whatever its size.
const _CUFFT_PLAN_OVERHEAD_BYTES = Int128(16) * 2^20

"""
`(fraction, count_fft)` of a `memory_fraction` setting. A number is the share of
the available device memory the explicit tile buffers may take, with the cuFFT
workspace left to the remainder. `:auto` counts the cuFFT workspace as well and
uses all but a small reserve.
"""
function resolve_memory_fraction(setting)
    setting === :auto && return _AUTO_MEMORY_FRACTION, true
    setting isa Real && isfinite(setting) && 0 < setting <= 1 ||
        throw(ArgumentError("memory_fraction must be :auto or in (0, 1], got $setting"))
    return Float64(setting), false
end

# Measured on an RTX A6000 (see plan_beam_batches): batches of about 20 beams are
# as fast as larger ones, and tiles wider than 8 multipoles are no faster.
const _AUTO_BEAM_BATCH = 20
const _AUTO_MAX_L_TILE = 8

"""Upper limit of an automatic `l` tile: `_AUTO_MAX_L_TILE` for `:auto`."""
function resolve_max_l_tile(setting, l_count::Integer)
    setting === :auto && return min(Int(l_count), _AUTO_MAX_L_TILE)
    setting isa Integer && setting > 0 ||
        throw(ArgumentError("max_l_tile must be :auto or a positive integer, got $setting"))
    return Int(setting)
end

"""
    sky_ring_fft_workspace_bytes(precision, sky_count, term_count, pixel_count) -> Int128

GPU memory in bytes that cuFFT needs for the Fourier transform of one sky tile with the
axes `(sky, term, pixel)`, as reported by cuFFT. Needs a CUDA GPU.
"""
function sky_ring_fft_workspace_bytes(precision::Type, sky_count::Integer,
                                      term_count::Integer, pixel_count::Integer)
    batch = Int128(sky_count) * Int128(term_count)
    array_bytes = batch * pixel_count * 2 * sizeof(precision)
    # Beyond the 32-bit estimate interface, assume the larger of the two cases.
    max(batch, pixel_count) <= typemax(Cint) || return array_bytes
    workspace = Ref{Csize_t}(0)
    lengths = Cint[pixel_count]
    kind = precision === Float32 ? CUDA.CUFFT.CUFFT_C2C : CUDA.CUFFT.CUFFT_Z2Z
    CUDA.CUFFT.cufftEstimateMany(1, lengths, lengths, Cint(batch), Cint(1), lengths,
                                 Cint(batch), Cint(1), kind, Cint(batch), workspace)
    return Int128(workspace[])
end

function select_tile(cp_batch, geometry, active, T, l_tile, max_l_tile, fraction;
                     count_fft::Bool=false, spin_reduction::Bool=false)
    unit = streamed_tile_bytes(cp_batch, geometry.pixel_count, length(active), 1;
                               precision=T, complete_ring=active.complete, spin_reduction)
    budget = floor(Int128, fraction * Float64(_available_device_bytes()))
    if count_fft
        Mmax = calc_Mmax(cp_batch, cp_batch.lstop)
        terms = spin_reduction ? 3 * Mmax + 2 : 3 * (2 * Mmax + 1)
        unit += sky_ring_fft_workspace_bytes(T, cp_batch.numofsky, terms, geometry.pixel_count)
        budget -= _CUFFT_PLAN_OVERHEAD_BYTES
    end
    index_limit = max_indexable_l_tile(cp_batch, length(active))
    ceiling = min(cp_batch.lstop - cp_batch.lstart + 1, index_limit)
    width = l_tile === :auto ?
        Int(min(Int128(min(ceiling, max_l_tile)), budget ÷ unit)) :
        min(Int(l_tile), cp_batch.lstop - cp_batch.lstart + 1)
    width >= 1 && width <= ceiling && unit * width <= budget ||
        throw(ArgumentError("ring $(geometry.ring): l tile does not fit the device/index budget " *
                            "(one-l bytes=$unit, budget=$budget, index_limit=$index_limit)"))
    return width, unit * width
end

"""
    resident_ring_bytes(cp, precision; beta_order=8, moment_count=1, spin_reduction=false) -> Int128

GPU memory in bytes that [`convolve_to_hdf5`](@ref) keeps allocated while it works on the
widest ring with all pixels hit: skies, Wigner table, ringD, scan moments and accumulators.
`moment_count` is the number of HWP modulations of the beam, or 1 without a HWP.
"""
function resident_ring_bytes(cp::ConvolutionParams, precision::Type; beta_order::Integer=8,
                             moment_count::Integer=1, spin_reduction::Bool=false)
    moment_count > 0 || throw(ArgumentError("moment_count must be positive"))
    pixels = 4 * cp.nside_output
    complex_bytes = Int128(2 * sizeof(precision))
    l_count = Int128(cp.lstop - cp.lstart + 1)
    n_count = Int128(2 * calc_nmax(cp, cp.lstop) + 1)
    M_count = Int128(2 * calc_Mmax(cp, cp.lstop) + 1)
    delta_count = Int128(2 * cp.κ + 1)
    ring = ring_memory_bytes(cp, pixels, pixels, 1; precision)
    moments = Int128(2) * beta_order * delta_count * n_count * pixels * complex_bytes * moment_count
    spin_count = spin_reduction ? 2 : 3
    alm = Int128(2 * cp.lstop + 1) * spin_count * cp.numofsky * l_count * complex_bytes
    table = Int128(beta_order) * delta_count * n_count * l_count * sizeof(precision) +
            M_count * n_count * sizeof(Int32)
    return ring.persistent + moments + alm + table
end

"""
    plan_beam_batches(cp, precision; available_bytes, memory_fraction=:auto, l_tile=:auto,
                      max_l_tile=:auto, beta_order=8, multiple=1, moment_count=1,
                      spin_reduction=false)

Compute the beam batch size and `l` tile that [`convolve_to_hdf5`](@ref) chooses with
`beam_batch_size=:auto`. No GPU is needed.

- `available_bytes`: free GPU memory before the run.
- `memory_fraction`, `l_tile`, `max_l_tile`, `beta_order`: as in
  [`convolve_to_hdf5`](@ref).
- `multiple`: make the batch size a multiple of this number, for example the number of
  detectors in a group.
- `moment_count`: as in [`resident_ring_bytes`](@ref).
- `spin_reduction`: whether the run uses the reduced representation described in
  [Real Stokes spin reduction](@ref).

The plan is made for the widest ring with all pixels hit. It uses batches of about 20
beams, or fewer if they do not fit, and tiles of up to 8 multipoles.

Returns a named tuple with `batch_size`, `l_tile`, `batch_count`, `tile_count`,
`tile_bytes`, `resident_bytes` and `tile_budget`. Throws an `ArgumentError` if not even
one batch of `multiple` beams with one multipole fits.
"""
function plan_beam_batches(cp::ConvolutionParams, precision::Type;
                           available_bytes::Integer, memory_fraction=:auto,
                           l_tile=:auto, max_l_tile=:auto,
                           beta_order::Integer=8, multiple::Integer=1,
                           moment_count::Integer=1, spin_reduction::Bool=false)
    precision in (Float32, Float64) || throw(ArgumentError(
        "precision must be Float32 or Float64, got $precision"))
    fraction, count_fft = resolve_memory_fraction(memory_fraction)
    l_tile === :auto || (l_tile isa Integer && l_tile > 0) || throw(ArgumentError("invalid l_tile"))
    tile_cap = resolve_max_l_tile(max_l_tile, cp.lstop - cp.lstart + 1)
    multiple > 0 && cp.numofbeam % multiple == 0 || throw(ArgumentError(
        "$(cp.numofbeam) beams cannot be divided into groups of $multiple"))

    pixels = 4 * cp.nside_output
    l_count = cp.lstop - cp.lstart + 1
    resident = resident_ring_bytes(cp, precision; beta_order, moment_count, spin_reduction)
    budget = floor(Int128, fraction * Float64(max(Int128(available_bytes) - resident, 0)))
    count_fft && (budget -= _CUFFT_PLAN_OVERHEAD_BYTES)

    target = cld(cp.numofbeam, cld(cp.numofbeam, _AUTO_BEAM_BATCH))
    preferred = min(cp.numofbeam, cld(target, multiple) * multiple)
    best = nothing
    for batch_size in preferred:-multiple:multiple
        cp_batch = ConvolutionParams(cp; numofbeam=batch_size)
        unit = streamed_tile_bytes(cp_batch, pixels, pixels, 1; precision, spin_reduction)
        if count_fft
            sizes = ring_memory_bytes(cp_batch, pixels, pixels, 1; precision, spin_reduction)
            unit += spin_reduction ? sizes.sky_fft : sizes.sky_ring
        end
        ceiling = min(l_count, max_indexable_l_tile(cp_batch, pixels))
        width = l_tile === :auto ?
            Int(min(Int128(min(ceiling, tile_cap)), max(budget, 0) ÷ unit)) :
            min(Int(l_tile), l_count)
        1 <= width <= ceiling && unit * width <= budget || continue
        best = (; batch_size, l_tile=width, batch_count=cld(cp.numofbeam, batch_size),
                tile_count=cld(l_count, width), tile_bytes=unit * width,
                resident_bytes=resident, tile_budget=budget)
        break
    end
    best === nothing && throw(ArgumentError(
        "no beam batch fits the device: available=$(available_bytes) bytes, " *
        "resident=$resident, tile budget=$budget; reduce the sky or beam count, " *
        "kappa or l_tile, or use a larger GPU"))
    return best
end
