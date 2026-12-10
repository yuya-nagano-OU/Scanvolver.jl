module ScanvolverDocsExample

using Scanvolver
using CUDA
using Healpix: pix2angRing
using LinearAlgebra: Diagonal

export example_inputs, run_example

packed_index(l, m, lmax) = m * (2lmax + 1 - m) ÷ 2 + l + 1

"""Prepare a small, deterministic HWP example entirely on the CPU."""
function example_inputs(; detectors=1)
    detectors in (1, 2) || throw(ArgumentError("detectors must be 1 or 2"))
    cp = ConvolutionParams(nside_output=4, lmax=8, lstop=8,
        numofsky=1, numofbeam=detectors, bnmax=2, κ=8,
        HWP=true, HWP_rpm=46.0)
    ncoeff = (cp.lmax + 1) * (cp.lmax + 2) ÷ 2
    sky = zeros(ComplexF64, 3, ncoeff)
    sky[1, 1] = sqrt(4pi)
    sky[1, packed_index(2, 0, cp.lmax)] = 0.15
    sky[2, packed_index(2, 0, cp.lmax)] = 0.03
    sky[3, packed_index(2, 1, cp.lmax)] = 0.01 - 0.005im

    # Analytic Gaussian coefficients, FWHM=60deg, in full healpy layout.
    # This intentionally small, band-limited example demonstrates the API.
    sigma = deg2rad(60.0) / sqrt(8log(2.0))
    beam = zeros(ComplexF64, 3, ncoeff)
    for l in 0:cp.lmax
        scale = sqrt((2l + 1) / (4pi))
        beam[1, packed_index(l, 0, cp.lmax)] = scale * exp(-l * (l + 1) * sigma^2 / 2)
        l < 2 && continue
        j = packed_index(l, 2, cp.lmax)
        beam[2, j] = -scale * exp(-(l * (l + 1) - 4) * sigma^2 / 2) / 2
        beam[3, j] = im * beam[2, j]
    end
    beams = [copy(beam) for _ in 1:detectors]
    detectors == 2 && (beams[2][2:3, :] .*= -1) # orthogonal 90deg analyzer

    # Controlled synthetic coverage: 12 HWP angles at every pixel centre.
    # Replace these arrays with your actual scan for a science simulation.
    phi, theta, psi, eta = Float64[], Float64[], Float64[], Float64[]
    for pixel in 1:cp.resol.numOfPixels
        th, ph = pix2angRing(cp.resol, pixel)
        for hit in 0:11
            push!(theta, th); push!(phi, ph)
            push!(psi, 0.13pixel); push!(eta, pi * hit / 12)
        end
    end
    buffer = build_ring_scan_buffer(cp, phi, theta, psi; hwp_angle=eta)
    alm = prepare_alm(cp, sky; precision=Float64)
    matrix = Matrix(Diagonal([1.0, 1.0, -1.0, -1.0]))
    blm = prepare_hwp_blm(cp, beams; mueller=matrix, precision=Float64)
    return (; cp, buffer, alm, blm)
end

"""Run and check the individual and grouped GPU paths in a fresh directory."""
function run_example(output_dir)
    CUDA.functional() || error("This example needs a functional CUDA GPU; CPU preparation is example_inputs().")
    mkpath(output_dir)
    one = example_inputs()
    individual = convolve_to_hdf5(one.cp, one.buffer, one.alm, one.blm;
        output_path=joinpath(output_dir, "individual.h5"), devices=[0],
        beta_order=12, map_precision=Float64, rcond=1e-4)

    pair = example_inputs(detectors=2)
    grouped = convolve_detector_groups_to_hdf5(pair.cp, pair.buffer, pair.alm, pair.blm;
        output_path=joinpath(output_dir, "grouped.h5"),
        detector_labels=["D0", "D1"], detector_offsets=[0.0, pi / 2],
        detector_weights=[1.0, 1.0], devices=[0],
        beta_order=12, map_precision=Float64, rcond=1e-4)

    max_error = 0.0
    for ring in 1:ring_count(one.cp)
        a = read_ring_hdf5(individual, ring)
        b = read_group_ring_hdf5(grouped, ring)
        @assert size(a) == size(b)
        @assert all(isfinite, a) && all(isfinite, b)
        @assert isapprox(a, b; atol=1e-10, rtol=1e-10)
        max_error = max(max_error, maximum(abs, a .- b))
    end
    return (; individual, grouped, max_error)
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    directory = isempty(ARGS) ? mktempdir(cleanup=false) : abspath(only(ARGS))
    println(ScanvolverDocsExample.run_example(directory))
end
