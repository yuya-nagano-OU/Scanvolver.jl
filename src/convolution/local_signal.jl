# Convolution with the sky and the beam contracted before the scan.
#
# The operator method contracts the scan moments with the beam first and the sky
# last, so every new pointing error repeats the multipole sum. Here the sky and
# the beam are contracted first, into a local expansion around each pixel centre
# (component j of the beam multiplies the HWP modulation f_j, and M = n + q):
#
#   G_j(r,q,n;p) = sum_{s,l,m} w_s a^s_lm d^l_mM(theta_p) e^{i m phi_p} c^l_{M,n,r} b^{j,s}_ln
#
# A sample in pixel p is then read with its own relative angles,
#
#   S_t = sum_j f_j(eta) sum_{r,q,n} G_j(r,q,n;p) T_r(x) e^{i[q alpha + n (alpha + gamma)]},
#   x = 2 beta / beta_max - 1,
#
# and summed into the right-hand side of its pixel. G does not depend on the
# pointing error, so another error repeats only the reading. Both methods
# evaluate the same finite sum.
#
# The signal of every component is real, hence G_j(r,-q,-n) = conj(G_j(r,q,n)).
# Only n > 0, and n = 0 with q >= 0, are stored, with weight 2 (1 for q = n = 0).
# One (j,n) is a group; one (j,n,q) is a batch. A matched detector pair keeps the
# groups of its intensity and of its polarization apart, as two channels.

const _LOCAL_SIGNAL_THREADS = 256
const _CONVOLUTION_METHODS = ("operator", "local_signal")

function _convolution_method(cfg)
    method = get(get(cfg, "convolution", Dict{String,Any}()), "method", "operator")
    method in _CONVOLUTION_METHODS || throw(ArgumentError(
        "convolution.method must be operator or local_signal",
    ))
    return Symbol(method)
end

# Array operations of this file, for the GPU. The tests add methods for `Array`
# and run the same element functions without a GPU.
function _local_signal_kernel!(f::F, count, args...) where {F}
    index = (Int(blockIdx().x) - 1) * Int(blockDim().x) + Int(threadIdx().x)
    stride = Int(gridDim().x) * Int(blockDim().x)
    while index <= count
        f(index, args...)
        index += stride
    end
    return nothing
end

function _local_launch!(::CuArray, f, count, args...)
    count > 0 || return nothing
    @cuda threads=_LOCAL_SIGNAL_THREADS blocks=min(
        cld(count, _LOCAL_SIGNAL_THREADS), 65535,
    ) _local_signal_kernel!(f, count, args...)
    return nothing
end

@inline function _local_add!(array::CuDeviceArray, index, value)
    CUDA.atomic_add!(pointer(array, index), value)
    return nothing
end

_local_sync(::CuArray) = CUDA.synchronize()
_local_free!(array::CuArray) = CUDA.unsafe_free!(array)
# A contiguous view is a CuArray that keeps the storage of its parent alive.
_local_free_view!(array) = array isa CuArray ? CUDA.unsafe_free!(array) : nothing

"The start of the vector `buffer` as an array of size `dims`; free it as a view."
function _local_slice(buffer::CuVector, dims)
    flat = view(buffer, 1:prod(dims))
    slice = reshape(flat, dims)
    _local_free_view!(flat)
    return slice
end

"Add `A * B` to `C` for every index of the third axis."
function _local_gemm!(C, A, B)
    unit = one(eltype(C))
    _EFFECTIVE_BEAM_CUBLAS.gemm_strided_batched!('N', 'N', unit, A, B, unit, C)
    return nothing
end

"Normalized inverse Fourier transform along the first axis, in place."
function _local_ifft!(values::CuArray{Complex{T},3}, cache::_SkyRingFFTPlanCache) where {T}
    fft_plan = get!(cache.plans, size(values)) do
        pixel_count, order, batch_count = size(values)
        needed = sky_ring_fft_workspace_bytes(T, order, batch_count, pixel_count) +
            _CUFFT_PLAN_OVERHEAD_BYTES
        Int128(CUDA.free_memory()) < needed && CUDA.reclaim()
        CUDA.CUFFT.plan_ifft!(values, (1,))
    end
    fft_plan * values
    return nothing
end

_local_signal_components(beam::PreparedBlm) = [(:constant, beam)]
_local_signal_components(beam::PreparedHWPBlm) = collect(zip(beam.modes, beam.components))

# A matched detector pair has two channels, the sum of its analyzer beams
# (intensity) and their difference (polarization). They are read separately.
_local_signal_channels(beam::Union{PreparedBlm,PreparedHWPBlm}) = (beam,)
_local_signal_channels(pair::Tuple) = pair

"The (channel, component, n) with n >= 0 that have a nonzero beam coefficient."
function _local_signal_groups(beam)
    groups = NamedTuple{(:channel, :component, :n),Tuple{Int,Int,Int}}[]
    for (channel, channel_beam) in enumerate(_local_signal_channels(beam))
        channel_beam.numofbeam == 1 ||
            throw(ArgumentError("a local signal needs exactly one beam per channel"))
        for (index, (_, blm)) in enumerate(_local_signal_components(channel_beam)),
            n in 0:min(blm.bnmax, blm.lstop)
            any(max(blm.lstart, n):blm.lstop) do l
                any(block -> !iszero(block[n+min(blm.bnmax, l)+1, 1]), blm_slice(blm, l))
            end && push!(groups, (channel=channel, component=index, n=n))
        end
    end
    return groups
end

_local_signal_batch_count(orders, kappa) =
    sum(n -> n == 0 ? kappa + 1 : 2kappa + 1, orders; init=0)

"""
Wigner-Chebyshev coefficients and beam of the stored (channel, component, n, q).
They depend on neither the sky nor the scan.
"""
struct _LocalSignalBasis{T,A<:AbstractArray{T,3},B<:AbstractArray{Complex{T},3},
                         V<:AbstractVector{Int32},W<:AbstractVector{T}}
    lstart::Int
    lstop::Int
    Mmax::Int
    beta_max::T
    coefficients::A       # [r, l, batch]
    beam::B               # [spin, l, group], with the weights 1, 1/2, 1/2
    batch_group::V
    batch_M::V
    batch_weight::W
    group_channel::V      # 1, or 2 for the polarization of a detector pair
    group_mode::V         # index into _HWP_MODES
    group_n::V
    group_first_q::V
    group_first::V        # first batch of each group, and the end
end

_local_signal_arrays(basis::_LocalSignalBasis) = (
    basis.coefficients, basis.beam, basis.batch_group, basis.batch_M, basis.batch_weight,
    basis.group_channel, basis.group_mode, basis.group_n, basis.group_first_q, basis.group_first,
)

"""
`beam` is a prepared beam, or the tuple `(intensity, polarization)` of a detector
pair. `to_device` moves an array to the device, for example `CuArray`.
"""
function _local_signal_basis(table::WignerChebyshevTable{T}, beam; to_device=CuArray) where {T}
    channels = _local_signal_channels(beam)
    all(b -> (table.lstart, table.lstop) == (b.lstart, b.lstop), channels) || throw(ArgumentError(
        "the beam and the Wigner table cover different multipoles",
    ))
    kappa, lstart, lstop = table.kappa, table.lstart, table.lstop
    components = map(_local_signal_components, channels)
    groups = _local_signal_groups(beam)
    all(group -> group.n <= table.nmax, groups) ||
        throw(ArgumentError("the beam has more azimuthal modes than the Wigner table"))
    l_count = lstop - lstart + 1
    batch_count = _local_signal_batch_count((group.n for group in groups), kappa)
    lookup = Dict((Int(M), Int(n)) => pair
                  for (pair, (M, n)) in enumerate(zip(table.pair_M, table.pair_n)))
    coefficients = zeros(T, size(table.coefficients, 1), l_count, batch_count)
    weighted_beam = zeros(Complex{T}, 3, l_count, length(groups))
    batch_group, batch_M, batch_weight = Int32[], Int32[], T[]
    group_channel, group_mode, group_n, group_first_q = Int32[], Int32[], Int32[], Int32[]
    group_first = Int32[1]
    for (g, (; channel, component, n)) in enumerate(groups)
        mode, blm = components[channel][component]
        for l in max(lstart, n):lstop, (spin, block) in enumerate(blm_slice(blm, l))
            weighted_beam[spin, l-lstart+1, g] =
                (spin == 1 ? one(T) : T(0.5)) * block[n+min(blm.bnmax, l)+1, 1]
        end
        first_q = n == 0 ? 0 : -kappa
        push!(group_channel, channel)
        push!(group_mode, findfirst(==(mode), _HWP_MODES))
        push!(group_n, n)
        push!(group_first_q, first_q)
        for q in first_q:kappa
            push!(batch_group, g)
            push!(batch_M, n + q)
            push!(batch_weight, n == 0 && q == 0 ? 1 : 2)
            # Orders beyond lstop have no pair and keep zero coefficients.
            pair = get(lookup, (n + q, n), nothing)
            pair === nothing ||
                (coefficients[:, :, length(batch_M)] .= @view table.coefficients[:, pair, :])
        end
        push!(group_first, length(batch_M) + 1)
    end
    arrays = (coefficients, weighted_beam, batch_group, batch_M, batch_weight,
              group_channel, group_mode, group_n, group_first_q, group_first)
    return _LocalSignalBasis(lstart, lstop, Int(maximum(abs, table.pair_M; init=Int32(0))),
                             table.beta_max, map(to_device, arrays)...)
end

# Largest |d^l_mM| over the tile and all M, for one m >= 0. It bounds -m too,
# because |d^l_{-m,-M}| = |d^l_mM|.
@inline function _local_signal_extent!(index, extent, ringd, l_first, l_last, lstart, Mmax)
    m = index - 1
    largest = zero(eltype(extent))
    for l in max(l_first, m):l_last, M_index in 1:2min(Mmax, l)+1
        @inbounds value = ringd[m+l+1, M_index, l-lstart+1]
        largest = max(largest, abs(real(value)), abs(imag(value)))
    end
    @inbounds extent[index] = largest
    return nothing
end

# Below this value of |d^l_mM| the order m does not change the sum at the
# working precision. Near the poles this removes most orders.
_local_signal_cutoff(::Type{Float64}) = 1e-18
_local_signal_cutoff(::Type{Float32}) = 1.0f-10

"Multipole tiles of one ring with the largest order m each of them needs."
function _local_signal_tiles(basis::_LocalSignalBasis{T}, ringd, l_tile::Int) where {T}
    l_tile > 0 || throw(ArgumentError("l_tile must be positive"))
    extent = similar(basis.coefficients, T, basis.lstop + 1)
    try
        return map(basis.lstart:l_tile:basis.lstop) do l_first
            l_last = min(l_first + l_tile - 1, basis.lstop)
            _local_launch!(extent, _local_signal_extent!, l_last + 1,
                extent, ringd, l_first, l_last, basis.lstart, basis.Mmax)
            largest = @view Array(extent)[1:l_last+1]
            order = findlast(>(_local_signal_cutoff(T)), largest)
            (; l_first, l_last, m_last=something(order, 1) - 1)
        end
    finally
        _local_sync(extent)
        _local_free!(extent)
    end
end

# spectrum[l, (Re, Im) x m, batch] = sum_s w_s a^s_lm d^l_mM b^s_ln
@inline function _local_signal_spectrum!(
    index, spectrum, ringd, alm, beam, batch_group, batch_M,
    sky_index, l_first, lstart, Mmax, m_last,
)
    l_count, m_count = size(spectrum, 1), size(spectrum, 2) ÷ 2
    k = index - 1
    l_position = k % l_count + 1
    k ÷= l_count
    m_position = k % m_count + 1
    batch = k ÷ m_count + 1
    l = l_first + l_position - 1
    m = m_position - m_last - 1
    @inbounds M = Int(batch_M[batch])
    value = zero(eltype(alm))
    if abs(m) <= l && abs(M) <= min(Mmax, l)
        l_index = l - lstart + 1
        @inbounds group = Int(batch_group[batch])
        for spin in 1:3
            @inbounds value += alm[m+l+1, spin, sky_index, l_index] * beam[spin, l_index, group]
        end
        @inbounds value *= ringd[m+l+1, M+min(Mmax, l)+1, l_index]
    end
    @inbounds spectrum[l_position, 2m_position-1, batch] = real(value)
    @inbounds spectrum[l_position, 2m_position, batch] = imag(value)
    return nothing
end

# Fold the orders m into the frequencies of a ring of size(ring_values, 1)
# pixels, with the phase of its first pixel. The factor cancels the
# normalization of the inverse transform.
@inline function _local_signal_fold!(index, ring_values, orders, lstop, phi0)
    pixel_count, beta_order = size(ring_values, 1), size(ring_values, 2)
    k = index - 1
    frequency = k % pixel_count
    k ÷= pixel_count
    r = k % beta_order + 1
    batch = k ÷ beta_order + 1
    value = zero(eltype(ring_values))
    m = -lstop + mod(frequency + lstop, pixel_count)
    while m <= lstop
        phase = eltype(ring_values)(cos(m * phi0), sin(m * phi0))
        @inbounds value += phase * eltype(ring_values)(
            orders[r, 2(m+lstop)+1, batch], orders[r, 2(m+lstop)+2, batch],
        )
        m += pixel_count
    end
    @inbounds ring_values[frequency+1, r, batch] = pixel_count * value
    return nothing
end

# A sample reads every (r, batch) of one pixel, so these are the leading axes.
@inline function _local_signal_store!(index, signal, slot, ring_values, first_source, first_target)
    beta_order, batch_count = size(signal, 1), size(signal, 2)
    k = index - 1
    r = k % beta_order + 1
    k ÷= beta_order
    batch = k % batch_count + 1
    pixel = k ÷ batch_count
    @inbounds signal[r, batch, first_target+pixel, slot] =
        ring_values[first_source+pixel, r, batch]
    return nothing
end

"""
Scratch arrays of `_build_local_signal!` for rings of up to `pixel_count` pixels.
Allocate them once for many rings and skies: temporaries of a different size in
every ring make the memory pool keep far more than the live arrays.
"""
function _local_signal_workspace(basis::_LocalSignalBasis{T}, l_tile::Int, pixel_count::Int) where {T}
    beta_order, l_count, batch_count = size(basis.coefficients)
    width = 2(2basis.lstop + 1)
    return (
        orders=similar(basis.coefficients, T, beta_order, width, batch_count),
        spectrum=similar(basis.coefficients, T, min(l_tile, l_count) * width * batch_count),
        ring_values=similar(basis.beam, Complex{T}, pixel_count * beta_order * batch_count),
    )
end

"""
Write the local expansion of one sky on the pixels `pixels` of one ring to
`signal[r, batch, pixel - first_pixel + 1, slot]`. `tiles` comes from
`_local_signal_tiles` for the same `ringd`, `alm` has the axes of `GPUAlm`, and
`workspace` comes from `_local_signal_workspace`.
"""
function _build_local_signal!(signal, slot::Int, first_pixel::Int, pixels::UnitRange{Int},
                              basis::_LocalSignalBasis{T}, ringd, tiles, alm, sky_index::Int,
                              geometry::RingGeometry, fft_plans, workspace) where {T}
    beta_order, _, batch_count = size(basis.coefficients)
    size(signal)[1:2] == (beta_order, batch_count) && size(alm, 3) >= sky_index >= 1 ||
        throw(DimensionMismatch("the local signal does not match its basis or sky"))
    ring_pixels = geometry.first_pixel:(geometry.first_pixel+geometry.pixel_count-1)
    !isempty(pixels) && issubset(pixels, ring_pixels) && first_pixel <= first(pixels) &&
        last(pixels) - first_pixel < size(signal, 3) ||
        throw(ArgumentError("the pixels lie outside the ring or the local signal"))
    batch_count == 0 && return nothing
    lstart, lstop = basis.lstart, basis.lstop
    phi0 = _check_ring_longitudes(geometry.phi_pixels)
    orders = fill!(workspace.orders, 0)
    ring_values = nothing
    try
        for (; l_first, l_last, m_last) in tiles
            l_count, m_count = l_last - l_first + 1, 2m_last + 1
            spectrum = _local_slice(workspace.spectrum, (l_count, 2m_count, batch_count))
            _local_launch!(spectrum, _local_signal_spectrum!, l_count * m_count * batch_count,
                spectrum, ringd, alm, basis.beam, basis.batch_group, basis.batch_M,
                sky_index, l_first, lstart, basis.Mmax, m_last)
            target = view(orders, :, (2(lstop-m_last)+1):(2(lstop+m_last)+2), :)
            coefficients = view(basis.coefficients, :, (l_first-lstart+1):(l_last-lstart+1), :)
            try
                _local_gemm!(target, coefficients, spectrum)
            finally
                foreach(_local_free_view!, (target, coefficients, spectrum))
            end
        end
        ring_values = _local_slice(workspace.ring_values, (geometry.pixel_count, beta_order, batch_count))
        _local_launch!(ring_values, _local_signal_fold!, length(ring_values),
            ring_values, orders, lstop, phi0)
        _local_ifft!(ring_values, fft_plans)
        _local_launch!(signal, _local_signal_store!, beta_order * batch_count * length(pixels),
            signal, slot, ring_values, first(pixels) - geometry.first_pixel + 1,
            first(pixels) - first_pixel + 1)
        return nothing
    finally
        _local_sync(signal)
        ring_values === nothing || _local_free_view!(ring_values)
    end
end

@inline function _local_modulation(mode, eta)
    mode == 1 && return one(eta)
    mode == 2 && return cos(2eta)
    mode == 3 && return sin(2eta)
    mode == 4 && return cos(4eta)
    return sin(4eta)
end

# The signal of one sample in each channel; the second is zero for a single beam.
@inline function _local_sample_signal(
    signal, pixel, slot, alpha, beta, gamma, eta, beta_max,
    batch_weight, group_channel, group_mode, group_n, group_first_q, group_first,
)
    T = eltype(batch_weight)
    x = T(clamp(2beta / beta_max - 1, -1.0, 1.0))
    step = Complex{T}(cos(alpha), sin(alpha))
    first_channel = second_channel = zero(T)
    @inbounds for group in 1:length(group_mode)
        angle = group_first_q[group] * alpha + group_n[group] * (alpha + gamma)
        phase = Complex{T}(cos(angle), sin(angle))
        total = zero(T)
        for batch in Int(group_first[group]):Int(group_first[group+1])-1
            value = signal[1, batch, pixel, slot]
            previous, current = one(T), x
            for r in 2:size(signal, 1)
                value += current * signal[r, batch, pixel, slot]
                previous, current = current, 2x * current - previous
            end
            total += batch_weight[batch] * (real(value) * real(phase) - imag(value) * imag(phase))
            phase *= step
        end
        total *= T(_local_modulation(group_mode[group], eta))
        if group_channel[group] == 1
            first_channel += total
        else
            second_channel += total
        end
    end
    return Float64(first_channel), Float64(second_channel)
end

# Spin-0 and spin-2 factors of the right-hand side, before exp(2i(psi + 2eta)).
@inline _local_response(::Nothing, sum, _, gain_mean, _) = (gain_mean * sum, gain_mean * sum)

# The analyzers of a pair see (I + P)/2 and (I - P)/2 with the gains mean +/- diff.
# Their polarization angles differ by 90 degrees, so spin 2 takes the difference.
@inline function _local_response(pair_phase, intensity, polarization, gain_mean, gain_diff)
    return (gain_mean * intensity + gain_diff * polarization,
            pair_phase * (gain_mean * polarization + gain_diff * intensity))
end

@inline function _local_signal_read!(
    index, rhs, map_slot, signal, slot, first_pixel, pixel, alpha, beta, gamma, psi, eta,
    gain_mean, gain_diff, weight, pair_phase, beta_max, basis_arrays...,
)
    @inbounds position = Int(pixel[index]) - first_pixel + 1
    1 <= position <= size(rhs, 1) || return nothing
    @inbounds hwp_angle = eta === nothing ? 0.0 : eta[index]
    @inbounds first_channel, second_channel = _local_sample_signal(signal, position, slot,
        alpha[index], beta[index], gamma[index], hwp_angle, beta_max, basis_arrays...)
    @inbounds spin0, spin2 = _local_response(pair_phase, first_channel, second_channel,
        gain_mean === nothing ? 1.0 : gain_mean[index],
        gain_diff === nothing ? 0.0 : gain_diff[index])
    @inbounds angle = 2psi[index] + 4hwp_angle
    spin2 *= weight * complex(cos(angle), sin(angle))
    offset = size(rhs, 1) * (3(map_slot - 1))
    _local_add!(rhs, offset + position, weight * spin0)
    _local_add!(rhs, offset + size(rhs, 1) + position, real(spin2))
    _local_add!(rhs, offset + 2size(rhs, 1) + position, imag(spin2))
    return nothing
end

"""
Add the samples of one geometry chunk to `rhs[pixel, (S0, Re S2, Im S2), map_slot]`.
For one detector, `S0 = weight * S` and `S2 = weight * S * exp(2i(psi + 2eta))`.

`pair_phase` selects a detector pair, whose basis has two channels: 1 for a Q pair,
`im` for a U pair without HWP and `-im` for a U pair with HWP. `S0` and `S2` then sum
over both analyzers. Samples outside the pixels of `rhs` are skipped.
"""
function _read_local_signal!(rhs, map_slot::Int, basis::_LocalSignalBasis, signal, slot::Int,
                             chunk, first_pixel::Int; weight::Real=1, pair_phase=nothing)
    size(rhs, 1) == size(signal, 3) && size(rhs, 2) == 3 && 1 <= map_slot <= size(rhs, 3) &&
        1 <= slot <= size(signal, 4) ||
        throw(DimensionMismatch("the right-hand side does not match the local signal"))
    size(signal, 2) == 0 && return nothing
    _local_launch!(rhs, _local_signal_read!, length(chunk.pixel),
        rhs, map_slot, signal, slot, first_pixel,
        chunk.pixel, chunk.alpha, chunk.beta, chunk.gamma, chunk.psi,
        get(chunk, :eta, nothing), get(chunk, :gain_mean, nothing), get(chunk, :gain_diff, nothing),
        Float64(weight), pair_phase === nothing ? nothing : ComplexF64(pair_phase), Float64(basis.beta_max),
        basis.batch_weight, basis.group_channel, basis.group_mode, basis.group_n,
        basis.group_first_q, basis.group_first)
    return nothing
end

@inline function _local_signal_statistics!(index, statistics, pixel, psi, eta, first_pixel)
    count = size(statistics, 1)
    @inbounds position = Int(pixel[index]) - first_pixel + 1
    1 <= position <= count || return nothing
    @inbounds angle = 2psi[index] + (eta === nothing ? 0.0 : 4eta[index])
    _local_add!(statistics, position, 1.0)
    _local_add!(statistics, count + position, cos(angle))
    _local_add!(statistics, 2count + position, sin(angle))
    _local_add!(statistics, 3count + position, cos(2angle))
    _local_add!(statistics, 4count + position, sin(2angle))
    return nothing
end

"Add hits and the real and imaginary parts of `exp(2i chi)` and `exp(4i chi)`, `chi = psi + 2eta`."
function _add_scan_statistics!(statistics, chunk, first_pixel::Int)
    size(statistics, 2) == 5 || throw(DimensionMismatch("scan statistics have five columns"))
    _local_launch!(statistics, _local_signal_statistics!, length(chunk.pixel),
        statistics, chunk.pixel, chunk.psi, get(chunk, :eta, nothing), first_pixel)
    return nothing
end
