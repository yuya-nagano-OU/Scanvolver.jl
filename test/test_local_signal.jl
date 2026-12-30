# The local-signal method against the operator order of cpu_reference.jl and
# against a direct Wigner sum. The element functions also run on Array, so these
# tests need no GPU; with one they repeat on the device.
module LocalSignalArrays
using Scanvolver, LinearAlgebra
const SV = Scanvolver
SV._local_launch!(::Array, f, count, args...) = foreach(i -> f(i, args...), 1:count)
SV._local_add!(array::Array, index, value) = (array[index] += value; nothing)
SV._local_sync(::Array) = nothing
SV._local_free!(::Array) = nothing
SV._local_slice(buffer::Vector, dims) = Array(reshape(view(buffer, 1:prod(dims)), dims))
function SV._local_gemm!(C::SubArray{T,3,<:Array}, A, B) where {T}
    for k in axes(C, 3)
        @views mul!(C[:, :, k], A[:, :, k], B[:, :, k], true, true)
    end
end
function SV._local_ifft!(values::Array{<:Complex,3}, cache)
    count = size(values, 1)
    matrix = [cispi(2mod((i - 1) * (j - 1), count) / count) / count for i in 1:count, j in 1:count]
    values .= reshape(matrix * reshape(values, count, :), size(values))
    return nothing
end
end

function local_signal_test_harmonics(lmax, seed)
    a = zeros(ComplexF64, 3, (lmax + 1) * (lmax + 2) ÷ 2)
    for m in 0:lmax, l in m:lmax, spin in 1:3
        spin > 1 && l < 2 && continue
        a[spin, Scanvolver._packed_alm_index(l, m, lmax)] = complex(
            sin(seed + 1.3l + 0.7m + 0.4spin), m == 0 ? 0.0 : cos(seed - 0.9l + 1.1m - 0.4spin))
    end
    return a
end

"One ring with samples scattered over every pixel; `hwp` is none, ideal or mueller."
function local_signal_test_case(; lmax, bnmax, kappa, beta_order, ring, hwp, precision=Float64, hits=7)
    has_hwp = hwp !== :none
    physical = ConvolutionParams(; nside_output=4, lmax, lstop=lmax, bnmax, κ=kappa,
        HWP=has_hwp, HWP_rpm=has_hwp ? 46.0 : nothing)
    raw_sky, raw_beam = local_signal_test_harmonics(lmax, 0.2), local_signal_test_harmonics(lmax, 0.9)
    mueller = [1 .01 .002 0; .012 .99 .003 0; -.004 .002 -.97 0; 0 0 0 -.9]
    prepare(raw) = hwp === :none ? prepare_blm(physical, raw; precision) :
        hwp === :ideal ? prepare_hwp_blm(physical, raw; precision) :
        prepare_hwp_blm(physical, raw; precision, mueller)
    beam = prepare(raw_beam)
    cp = Scanvolver._geometry_params(physical, beam)
    plan = automatic_scan_plan(cp; beta_order, precision)
    geometry = ring_geometry(cp, ring)
    count = geometry.pixel_count
    phi, theta, psi, eta, pixel = Float64[], Float64[], Float64[], Float64[], Int[]
    for position in 1:count, hit in 1:hits
        radius = 0.8plan.beta_max * sqrt((hit - 0.5) / hits)
        push!(theta, geometry.theta + radius * cos(2.4hit + position))
        push!(phi, geometry.phi_pixels[position] + 0.8radius * sin(2.4hit + position) / sin(geometry.theta))
        push!(psi, 0.43hit + 0.17position)
        push!(eta, 0.71hit + 0.23position)
        push!(pixel, geometry.first_pixel + position - 1)
    end
    angles = map(1:count) do position
        range = ((position-1)*hits+1):(position*hits)
        Angles(physical; pix=pixel[first(range)], φ=phi[range], θ=theta[range], ψ=psi[range],
               (has_hwp ? (; hwp_angle=eta[range]) : (;))...)
    end
    sample(field) = reduce(vcat, getfield(angle, field) for angle in angles)
    chunk = (; pixel, psi, alpha=sample(:α), beta=sample(:β), gamma=sample(:γ))
    has_hwp && (chunk = merge(chunk, (; eta)))
    Mmax = calc_Mmax(cp, lmax)
    ringd = zeros(Complex{precision}, 2lmax + 1, 2Mmax + 1, lmax + 1)
    for l in 0:lmax, m in -l:l, M in -min(Mmax, l):min(Mmax, l)
        ringd[m+l+1, M+min(Mmax, l)+1, l+1] = Scanvolver._kappa_wigner_d(l, m, M, geometry.theta)
    end
    alm = prepare_alm(cp, raw_sky; precision)
    table = build_wigner_chebyshev_table_cpu(cp, plan)
    return (; physical, cp, plan, table, geometry, beam, raw_beam, prepare, raw_sky, alm, ringd, angles, chunk, phi, theta, eta, hits, has_hwp)
end

function local_signal_test_operator(case)
    (; cp, plan, table, geometry, beam, alm, ringd, angles, has_hwp) = case
    lmax = cp.lstop
    sky_ring = _sky_ring_cpu_reference(cp, ringd, alm, geometry.phi_pixels, 0, lmax)
    total = zeros(ComplexF64, 1, 1, geometry.pixel_count, 2)
    for (hwp_mode, component) in Scanvolver._local_signal_components(beam)
        moments = cat((angle.num .* scan_moments_cpu(plan, angle; hwp_mode, demodulate_hwp=has_hwp)
                       for angle in angles)...; dims=5)
        total = _convolution_tile_cpu_reference(total, sky_ring,
            _effective_beam_cpu_reference(table, moments, component, 0, lmax))
    end
    return hcat(real(total[1, 1, :, 1]), real(total[1, 1, :, 2]), imag(total[1, 1, :, 2]))
end

function local_signal_test_rhs(case; l_tile, to_device=identity, pixels=nothing, gain=nothing,
                               gain_diff=nothing, read_options...)
    (; table, geometry, beam, alm, ringd, chunk) = case
    first_ring_pixel = geometry.first_pixel
    pixels === nothing && (pixels = first_ring_pixel:(first_ring_pixel+geometry.pixel_count-1))
    basis = Scanvolver._local_signal_basis(table, beam; to_device)
    T = typeof(basis.beta_max)
    device_ringd, device_alm = to_device(ringd), to_device(Scanvolver._pack_alm_host(alm))
    signal = to_device(zeros(Complex{T}, size(basis.coefficients, 1), size(basis.coefficients, 3), length(pixels), 1))
    rhs, statistics = to_device(zeros(length(pixels), 3, 1)), to_device(zeros(length(pixels), 5))
    plans = Scanvolver._SkyRingFFTPlanCache()
    gain === nothing || (chunk = merge(chunk, (; gain_mean=gain)))
    gain_diff === nothing || (chunk = merge(chunk, (; gain_diff)))
    device_chunk = map(to_device, chunk)
    tiles = Scanvolver._local_signal_tiles(basis, device_ringd, l_tile)
    # Leftovers of another ring or sky in the scratch arrays must not matter.
    workspace = Scanvolver._local_signal_workspace(basis, l_tile, geometry.pixel_count + 3)
    foreach(array -> fill!(array, NaN), workspace)
    Scanvolver._build_local_signal!(signal, 1, first(pixels), pixels, basis, device_ringd, tiles,
        device_alm, 1, geometry, plans, workspace)
    Scanvolver._read_local_signal!(rhs, 1, basis, signal, 1, device_chunk, first(pixels); read_options...)
    Scanvolver._add_scan_statistics!(statistics, device_chunk, first(pixels))
    result = (; rhs=Array(rhs)[:, :, 1], statistics=Array(statistics), basis, tiles)
    to_device === identity || Scanvolver._release_sky_ring_fft_plans!(plans)
    return result
end

local_signal_test_error(a, b) = maximum(abs, a - b) / maximum(abs, b)

function local_signal_test_devices()
    CUDA.functional() || return (("CPU", identity),)
    CUDA.allowscalar(false)
    return (("CPU", identity), ("GPU", CuArray))
end

@testset "Local signal settings" begin
    method(value) = Scanvolver._convolution_method(Dict("convolution" => Dict("method" => value)))
    @test Scanvolver._convolution_method(Dict()) === :operator
    @test Scanvolver._convolution_method(Dict("convolution" => Dict("kappa" => 3))) === :operator
    @test method("operator") === :operator && method("local_signal") === :local_signal
    for bad in ("local", :operator, 1, true)
        @test_throws ArgumentError method(bad)
    end
    # n = 0 keeps kappa+1 values of q, every other n keeps 2kappa+1.
    @test Scanvolver._local_signal_batch_count([0, 1, 2, 2], 5) == 6 + 3 * 11
    @test Scanvolver._local_signal_batch_count(Int[], 5) == 0
end

@testset "Pointing error seeds" begin
    detector = Dict{String,Any}("name" => "a", "start_time_s" => 0.0, "duration_s" => 100.0)
    config(; method="local_signal", settings...) = Dict{String,Any}(
        "scan" => Dict{String,Any}("sampling_rate_hz" => 2.0, "start_time_simulation_s" => 0.0),
        "convolution" => Dict{String,Any}("method" => method),
        "systematics" => Dict{String,Any}("pointing_error" => Dict{String,Any}(
            "sigma_x_rad" => 0.01, (String(k) => v for (k, v) in settings)...)),
        "detector" => [copy(detector)])
    single(seed) = Scanvolver._on_the_fly_pointing_errors(config(; seed))
    @test Scanvolver._pointing_error_realizations(config(; seed=3)) === nothing
    # Every seed gives exactly the error of a separate run with that seed.
    @test Scanvolver._pointing_error_realizations(config(; seeds=[5, 0, 5])) == [single(5), single(0), single(5)]
    @test single(5) != single(0)
    errors = Scanvolver._on_the_fly_pointing_errors(config(; seeds=[5, 6]))
    metadata = Scanvolver._pointing_error_run_metadata(config(; seeds=[5, 6]), errors, 0.1)
    @test metadata["seeds"] == [5, 6]
    @test !haskey(Scanvolver._pointing_error_run_metadata(config(; seed=5), errors, 0.1), "seeds")
    for bad in (Int[], [-1], [1.0], [true], 3, "1")
        @test_throws ArgumentError Scanvolver._pointing_error_realizations(config(; seeds=bad))
    end
    @test_throws ArgumentError Scanvolver._pointing_error_realizations(config(; seeds=[1], seed=1))
    @test_throws ArgumentError Scanvolver._on_the_fly_pointing_errors(config(; seeds=[1], method="operator"))
    # Without a random component every realization would be the same map.
    @test_throws ArgumentError Scanvolver._pointing_error_realizations(config(; seeds=[1], sigma_x_rad=0.0, dx_rad=0.01))
    # Detectors draw independent errors from one seed; a detector may have none.
    cfg = config(; seeds=[5, 6])
    push!(cfg["detector"], merge(detector, Dict("name" => "b")),
        merge(detector, Dict("name" => "c", "pointing_error" => Dict("sigma_x_rad" => 0.0))))
    realizations = Scanvolver._pointing_error_realizations(cfg)
    @test [only(single(5)), only(single(6))] == first.(realizations)
    @test allunique([first.(realizations); getindex.(realizations, 2)])
    @test all(errors -> errors[3] === nothing, realizations)
    for settings in (Dict("seed" => 1), Dict("seeds" => [1]))
        cfg = config(; seeds=[1])
        cfg["detector"][1]["pointing_error"] = settings
        @test_throws ArgumentError Scanvolver._pointing_error_realizations(cfg)
    end
end

@testset "Local signal against the operator order: $device" for (device, to_device) in local_signal_test_devices()
    for hwp in (:none, :ideal, :mueller), ring in (1, 3, 7)
        # Ring 1 has four pixels, so many orders m fold onto one frequency.
        case = local_signal_test_case(; lmax=12, bnmax=hwp === :mueller ? 3 : 2, kappa=5, beta_order=5, ring, hwp)
        expected = local_signal_test_operator(case)
        actual = local_signal_test_rhs(case; l_tile=5, to_device)
        @test local_signal_test_error(actual.rhs, expected) < 2e-13
        # Tiles only partition the multipole sum.
        @test local_signal_test_error(local_signal_test_rhs(case; l_tile=64, to_device).rhs, actual.rhs) < 1e-13
        @test all(==(case.hits), actual.statistics[:, 1])
        chi = case.chunk.psi .+ (case.has_hwp ? 2 .* case.eta : 0.0)
        for (columns, factor) in ((2:3, 2), (4:5, 4))
            sums = vec(sum(cis.(factor .* reshape(chi, case.hits, :)); dims=1))
            @test actual.statistics[:, columns] ≈ hcat(real(sums), imag(sums)) atol=1e-12
        end
    end
    # A pixel block may start or end inside a ring.
    case = local_signal_test_case(; lmax=8, bnmax=2, kappa=4, beta_order=4, ring=7, hwp=:ideal)
    whole = local_signal_test_rhs(case; l_tile=4, to_device)
    first_pixel = case.geometry.first_pixel
    part = local_signal_test_rhs(case; l_tile=4, to_device, pixels=(first_pixel+3):(first_pixel+9))
    @test part.rhs ≈ whole.rhs[4:10, :] rtol=1e-13
    @test part.statistics ≈ whole.statistics[4:10, :] rtol=1e-13
    @test_throws ArgumentError local_signal_test_rhs(case; l_tile=4, to_device, pixels=(first_pixel+3):(first_pixel+16))
    # A constant gain scales the signal but not the scan statistics.
    scaled = local_signal_test_rhs(case; l_tile=4, to_device, gain=fill(1.5, length(case.eta)))
    @test scaled.rhs ≈ 1.5 .* whole.rhs rtol=1e-13
    @test scaled.statistics ≈ whole.statistics rtol=1e-13
    weighted = local_signal_test_rhs(case; l_tile=4, to_device, weight=0.7)
    @test weighted.rhs ≈ 0.7 .* whole.rhs rtol=1e-13
    # Float32 storage.
    single = local_signal_test_case(; lmax=8, bnmax=2, kappa=4, beta_order=4, ring=7, hwp=:ideal, precision=Float32)
    @test local_signal_test_error(local_signal_test_rhs(single; l_tile=4, to_device).rhs, whole.rhs) < 2e-5
end

@testset "Local signal of a detector pair: $device" for (device, to_device) in local_signal_test_devices()
    for hwp in (:none, :ideal, :mueller), detector_pair in (:qpair, :upair), gains in (false, true)
        case = local_signal_test_case(; lmax=8, bnmax=hwp === :mueller ? 3 : 2, kappa=4, beta_order=4, ring=7, hwp)
        samples = length(case.eta)
        plus = gains ? 1 .+ 0.1 .* sin.(1:samples) : ones(samples)
        minus = gains ? 1 .- 0.2 .* cos.(1:samples) : ones(samples)
        # Two separate analyzers, each with its own polarization angle and gain.
        analyzers = detector_pair_beams(case.raw_beam; detector_pair)
        _, offsets = Scanvolver._detector_pair_spec(detector_pair)
        expected = sum(zip(analyzers, offsets, (plus, minus))) do (raw, offset, gain)
            rhs = local_signal_test_rhs(merge(case, (; beam=case.prepare(raw))); l_tile=4, to_device, gain).rhs
            spin2 = complex.(rhs[:, 2], rhs[:, 3]) .* cis((case.has_hwp ? -2 : 2) * offset)
            0.7 .* hcat(rhs[:, 1], real(spin2), imag(spin2))
        end
        intensity, polarization = sum(analyzers), analyzers[1] - analyzers[2]
        pair = merge(case, (; beam=(case.prepare(intensity), case.prepare(polarization))))
        pair_phase = detector_pair === :qpair ? 1 : case.has_hwp ? -im : im
        actual = local_signal_test_rhs(pair; l_tile=4, to_device, weight=0.7, pair_phase,
            (gains ? (; gain=(plus .+ minus) ./ 2, gain_diff=(plus .- minus) ./ 2) : (;))...)
        @test local_signal_test_error(actual.rhs, expected) < 1e-13
        # An ideal HWP keeps the two channels in different modulations.
        hwp === :ideal && @test size(actual.basis.coefficients, 3) ==
            size(local_signal_test_rhs(case; l_tile=4, to_device).basis.coefficients, 3)
    end
end

@testset "Local signal against a direct Wigner sum" begin
    for hwp in (:none, :ideal, :mueller)
        case = local_signal_test_case(; lmax=6, bnmax=2, kappa=12, beta_order=16, ring=6, hwp)
        beam = case.has_hwp ? case.beam :
            (; effective_bnmax=2, modes=[:constant], components=[case.beam])
        tod = hwp_test_direct_tod(case.physical, case.raw_sky, beam, case.phi, case.theta, case.chunk.psi, case.eta)
        @test maximum(abs, imag(tod)) < 1e-11
        angle = 2 .* case.chunk.psi .+ (case.has_hwp ? 4 .* case.eta : 0.0)
        by_pixel(x) = vec(sum(reshape(x, case.hits, :); dims=1))
        signal = real(tod[:, 1])
        expected = hcat(by_pixel(signal), by_pixel(signal .* cos.(angle)), by_pixel(signal .* sin.(angle)))
        @test local_signal_test_error(local_signal_test_rhs(case; l_tile=4).rhs, expected) < 1e-11
    end
end

@testset "Local signal keeps only active beam modes" begin
    # An axisymmetric co-polar beam has n = 0 and n = 2.
    lmax = 6
    raw = zeros(ComplexF64, 3, 28)
    for l in 0:lmax
        raw[1, Scanvolver._packed_alm_index(l, 0, lmax)] = 1
        l >= 2 && (raw[2, Scanvolver._packed_alm_index(l, 2, lmax)] = 0.5)
    end
    cp = ConvolutionParams(nside_output=4, lmax=lmax, lstop=lmax, bnmax=3, κ=3)
    beam = prepare_blm(cp, raw)
    @test Scanvolver._local_signal_groups(beam) ==
        [(channel=1, component=1, n=0), (channel=1, component=1, n=2)]
    @test Scanvolver._local_signal_groups((beam, beam)) ==
        [(; channel, component=1, n) for channel in 1:2 for n in (0, 2)]
    table = build_wigner_chebyshev_table_cpu(cp, automatic_scan_plan(cp; beta_order=3, precision=Float64))
    basis = Scanvolver._local_signal_basis(table, beam; to_device=identity)
    @test size(basis.coefficients, 3) == Scanvolver._local_signal_batch_count([0, 2], 3) == 4 + 7
    @test basis.batch_M == [0:3; -1:5]
    @test basis.batch_weight == [1; fill(2, 10)]
    @test_throws ArgumentError Scanvolver._local_signal_groups(
        prepare_blm(ConvolutionParams(cp; numofbeam=2), [raw, raw]))
    # A beam without any response, such as a zero difference beam.
    empty = Scanvolver._local_signal_basis(table, prepare_blm(cp, zero(raw)); to_device=identity)
    @test size(empty.coefficients, 3) == 0
end
