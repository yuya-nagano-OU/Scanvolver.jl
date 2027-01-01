using Test, Scanvolver, HDF5
using LinearAlgebra: Diagonal, cond
using Random: Xoshiro

# A run file made from explicit samples: `pixel[d][t]` and the demodulation angle `chi[d][t]`.
function _write_noise_fixture(path, npix, pixel, chi; names, weights, pair="none", rate=4.0,
                              rcond=1e-2, committed=npix, starts=zeros(length(names)))
    ndet = length(names)
    hits = zeros(Int64, npix, ndet)
    psi2 = zeros(ComplexF64, npix, ndet)
    psi4 = zeros(ComplexF64, npix, ndet)
    weight, h2, h4, inverse_condition = zeros(npix), zeros(ComplexF64, npix), zeros(ComplexF64, npix), zeros(npix)
    for d in 1:ndet, (p, angle) in zip(pixel[d], chi[d])
        hits[p, d] += 1
        psi2[p, d] += cis(2angle)
        psi4[p, d] += cis(4angle)
    end
    for p in 1:npix
        rows, row_weights = _noise_rows(p, pixel, chi, weights, pair)
        isempty(row_weights) && continue
        weight[p] = sum(row_weights)
        mean_gram = rows' * Diagonal(row_weights) * rows / weight[p]
        h2[p] = complex(mean_gram[1, 2], mean_gram[1, 3])
        h4[p] = complex(mean_gram[2, 2] - mean_gram[3, 3], 2mean_gram[2, 3])
        a, b = h2[p], h4[p]
        c = cond(ComplexF64[1 conj(a)/2 a/2; a/2 1/4 b/4; conj(a)/2 conj(b)/4 1/4])
        inverse_condition[p] = isfinite(c) ? inv(c) : 0.0
    end
    detectors = join(["[[config.detector]]\nname = \"$(names[d])\"\nweight = $(weights[d])\n" *
        "start_time_s = $(starts[d])\nduration_s = 100.0\n" for d in 1:ndet])
    h5open(path, "w") do f
        attributes(f)["schema"] = "Scanvolver.pointing_combined_hdf5.v1"
        attributes(f)["run_fingerprint"] = "fixture"
        attributes(f)["provenance_toml"] = "[config.scan]\nsampling_rate_hz = $rate\n" *
            "[config.convolution]\nrcond = $rcond\ndetector_pair = \"$pair\"\n" * detectors
        complete = committed == npix
        f["run_state"] = UInt8[complete ? 1 : 3]
        f["block_completed"] = UInt8[1, complete]
        f["pixel_blocks"] = [1 1 1 min(committed, npix - 1); 2 2 min(committed, npix - 1)+1 npix]
        map = zeros(npix, 3, 1)
        map[inverse_condition .<= rcond, :, :] .= NaN
        f["map"] = map
        f["weighted_rhs"] = zeros(ComplexF64, npix, 2, 1)
        f["hits"], f["detector_psi2_sum"], f["detector_psi4_sum"] = hits, psi2, psi4
        f["weight_sum"], f["h2"], f["h4"], f["inverse_condition"] = weight, h2, h4, inverse_condition
    end
    return path
end

# The time-stream model of one pixel: one row (1, cos 2χ, sin 2χ) per analyzer and sample.
function _noise_rows(p, pixel, chi, weights, pair; levels=ones(length(weights)))
    offsets = pair == "none" ? [0.0] : pair == "qpair" ? [0, pi/2] : [pi/4, 3pi/4]
    angles, row_weights, sigma = Float64[], Float64[], Float64[]
    for d in eachindex(pixel), t in findall(==(p), pixel[d]), offset in offsets
        push!(angles, chi[d][t] + offset)
        push!(row_weights, weights[d])
        push!(sigma, levels[d])
    end
    return [ones(length(angles)) cos.(2angles) sin.(2angles)], row_weights, sigma
end

# Covariance of the weighted least-squares map of independent samples.
function _noise_reference(p, pixel, chi, weights, pair, levels)
    rows, row_weights, sigma = _noise_rows(p, pixel, chi, weights, pair; levels)
    estimator = (rows' * Diagonal(row_weights) * rows) \ (rows' * Diagonal(row_weights))
    return estimator * Diagonal(sigma .^ 2) * estimator'
end

_packed_covariance(c) = [c[1, 1], c[1, 2], c[1, 3], c[2, 2], c[2, 3], c[3, 3]]

@testset "White detector noise" begin
    rng = Xoshiro(20270101)
    npix, rate = 12, 4.0
    names, weights, net = ["a", "b", "c"], [1.0, 0.4, 2.5], [0.7, 1.3, 0.2]
    # Pixel 1 is never seen; pixel 2 has one sample and is unsolved for single detectors.
    counts = [60, 45, 75]
    pixel = [rand(rng, 3:npix, n) for n in counts]
    push!(pixel[1], 2)
    chi = [2pi .* rand(rng, length(p)) for p in pixel]

    mktempdir() do dir
        @testset "Covariance against the time-stream solution: $pair" for pair in ("none", "qpair", "upair")
            path = _write_noise_fixture(joinpath(dir, "$pair.h5"), npix, pixel, chi; names, weights, pair, rate)
            covariance = white_noise_covariance(path; net)
            solved = isfinite.(read_pointing_hdf5(path).map[:, 1, 1])
            @test !solved[1] && !solved[2] && count(solved) >= 9
            @test isfinite.(covariance) == repeat(solved, 1, 6)
            for p in findall(solved)
                reference = _noise_reference(p, pixel, chi, weights, pair, net .* sqrt(rate))
                @test covariance[p, :] ≈ _packed_covariance(reference) rtol=1e-10
            end
            @test isequal(white_noise_covariance(path; net, pixels=4:7), covariance[4:7, :])

            # A draw is a linear map of unit normals with this covariance.
            samples = 40_000
            maps = white_noise_maps(path; net, seeds=1:samples)
            @test size(maps) == (npix, 3, samples)
            @test isfinite.(maps[:, 1, 1]) == solved
            for p in findall(solved)
                draws = maps[p, :, :]
                expected = covariance[p, :]
                variance = expected[[1, 4, 6]]
                @test all(abs.(sum(draws; dims=2) ./ samples) .< 5 .* sqrt.(variance ./ samples))
                sample = _packed_covariance(draws * draws' / samples)
                # Var(x y) = Var x Var y + Cov(x, y)^2 for Gaussian variates.
                pairs = ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3))
                error = [sqrt((variance[i] * variance[j] + expected[k]^2) / samples) for (k, (i, j)) in enumerate(pairs)]
                @test all(abs.(sample .- expected) .< 5 .* error)
                kurtosis = sum(draws .^ 4; dims=2) ./ samples ./ variance .^ 2
                @test all(abs.(kurtosis .- 3) .< 5sqrt(96 / samples))
            end
            first_pixel, second_pixel = findall(solved)[1:2]
            correlation = maps[first_pixel, :, :] * maps[second_pixel, :, :]' / samples
            bound = sqrt.(covariance[first_pixel, [1, 4, 6]] * covariance[second_pixel, [1, 4, 6]]' ./ samples)
            @test all(abs.(correlation) .< 5 .* bound)
        end

        path = joinpath(dir, "none.h5")
        maps = white_noise_maps(path; net, seeds=[3, 8])
        @testset "Draws do not depend on the selection or the detector order" begin
            @test isequal(white_noise_maps(path; net, seeds=8), maps[:, :, 2:2])
            @test isequal(white_noise_maps(path; net, seeds=[3, 8], pixels=5:9), maps[5:9, :, :])
            order = [3, 1, 2]
            permuted = _write_noise_fixture(joinpath(dir, "permuted.h5"), npix, pixel[order], chi[order];
                names=names[order], weights=weights[order], rate)
            @test isapprox(white_noise_maps(permuted; net=net[order], seeds=[3, 8]), maps; rtol=1e-12, nans=true)
            # Another observing span of the same detectors has different noise.
            later = _write_noise_fixture(joinpath(dir, "later.h5"), npix, pixel, chi;
                names, weights, rate, starts=fill(100.0, 3))
            @test white_noise_maps(later; net, seeds=3)[3:end, :, :] != maps[3:end, :, 1:1]
        end

        @testset "Noise levels" begin
            @test isapprox(white_noise_maps(path; net=2 .* net, seeds=[3, 8]), 2 .* maps; rtol=1e-14, nans=true)
            @test isequal(white_noise_maps(path; net=0.5, seeds=3), white_noise_maps(path; net=fill(0.5, 3), seeds=3))
            silent = white_noise_maps(path; net=0, seeds=3)
            @test all(x -> isnan(x) || iszero(x), silent)
            # Each detector adds its own independent term.
            terms = sum(white_noise_maps(path; net=net .* (1:3 .== d), seeds=3) for d in 1:3)
            @test isapprox(terms, maps[:, :, 1:1]; rtol=1e-12, nans=true)
        end

        @testset "Inverse-variance weights give the inverse normal matrix" begin
            levels = net .* sqrt(rate)
            optimal = _write_noise_fixture(joinpath(dir, "optimal.h5"), npix, pixel, chi;
                names, weights=1 ./ levels .^ 2, rate)
            result = read_pointing_hdf5(optimal)
            covariance = white_noise_covariance(optimal; net)
            for p in findall(isfinite, result.map[:, 1, 1])
                h2, h4 = result.h2[p], result.h4[p]
                normal = result.weight_sum[p] .* [1 real(h2) imag(h2);
                    real(h2) (1+real(h4))/2 imag(h4)/2; imag(h2) imag(h4)/2 (1-real(h4))/2]
                @test covariance[p, :] ≈ _packed_covariance(inv(normal)) rtol=1e-10
            end
        end

        @testset "Singular sums of one and two samples" begin
            for angles in ([0.3], [0.3, 1.1], [0.3, 0.3], [0.0, pi/2])
                rows = [ones(length(angles)) cos.(2angles) sin.(2angles)]
                gram = Scanvolver._stokes_gram(Float64(length(angles)), sum(cis, 2angles), sum(cis, 4angles))
                @test gram ≈ rows' * rows atol=1e-14
                factor = Scanvolver._semidefinite_factor(gram)
                @test factor * factor' ≈ gram atol=1e-12
            end
        end

        @testset "Unfinished runs and invalid arguments" begin
            partial = _write_noise_fixture(joinpath(dir, "partial.h5"), npix, pixel, chi;
                names, weights, rate, committed=6)
            @test_throws ArgumentError white_noise_maps(partial; net, seeds=3)
            @test_throws ArgumentError white_noise_covariance(partial; net)
            masked = white_noise_maps(partial; net, seeds=3, require_complete=false)
            @test isequal(masked[1:6, :, 1], maps[1:6, :, 1]) && all(isnan, masked[7:end, :, :])
            for seeds in (Int[], -1, 1.5, true, [1, -2])
                @test_throws ArgumentError white_noise_maps(path; net, seeds)
            end
            for bad in (-1.0, NaN, Inf, [1.0, 1.0, -1.0])
                @test_throws ArgumentError white_noise_maps(path; net=bad, seeds=1)
            end
            @test_throws DimensionMismatch white_noise_maps(path; net=[1.0, 2.0], seeds=1)
            @test_throws ArgumentError white_noise_maps(path; net, seeds=1, pixels=0:3)
            repeated = _write_noise_fixture(joinpath(dir, "repeated.h5"), npix, pixel, chi;
                names=["a", "a", "c"], weights, rate)
            @test_throws ArgumentError white_noise_maps(repeated; net, seeds=1)
        end
    end
end
