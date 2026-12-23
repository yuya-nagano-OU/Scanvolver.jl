module OnTheFlyExample

using Scanvolver
using CUDA, Falcons           # Falcons activates the on-the-fly driver
using HDF5, TOML

export example_config, example_sky, example_beam, write_inputs, run_example

"Read the example configuration, `docs/examples/on_the_fly.toml`."
example_config() = TOML.parsefile(joinpath(@__DIR__, "on_the_fly.toml"))

packed_index(l, m, lmax) = m * (2lmax + 1 - m) ÷ 2 + l + 1
packed_length(lmax) = (lmax + 1) * (lmax + 2) ÷ 2

"A toy sky with a unit monopole and a few T/E/B modes, shape `(3, nalm)`."
function example_sky(lmax)
    alm = zeros(ComplexF64, 3, packed_length(lmax))
    alm[1, packed_index(0, 0, lmax)] = sqrt(4pi)
    alm[1, packed_index(2, 0, lmax)] = 0.15
    alm[2, packed_index(2, 0, lmax)] = 0.03
    alm[3, packed_index(2, 1, lmax)] = 0.01 - 0.005im
    return alm
end

"A circular Gaussian Q+ beam in its own frame, shape `(3, nalm)`."
function example_beam(lmax; fwhm_deg=30.0)
    sigma = deg2rad(fwhm_deg) / sqrt(8log(2.0))
    blm = zeros(ComplexF64, 3, packed_length(lmax))
    for l in 0:lmax
        scale = sqrt((2l + 1) / (4pi))
        blm[1, packed_index(l, 0, lmax)] = scale * exp(-l * (l + 1) * sigma^2 / 2)
        l < 2 && continue
        j = packed_index(l, 2, lmax)
        blm[2, j] = -scale * exp(-(l * (l + 1) - 4) * sigma^2 / 2) / 2
        blm[3, j] = im * blm[2, j]
    end
    return blm
end

# (3, nalm) matrices -> the (nalm, 3, count) array stored in the input files.
stack_alms(alms) = cat((permutedims(a) for a in alms)...; dims=3)

"Write `sky_alm.h5` and `beam_alm.h5` into a directory."
function write_inputs(input_dir, skies, beams)
    mkpath(input_dir)
    h5open(joinpath(input_dir, "sky_alm.h5"), "cw") do file
        file["alm_teb"] = stack_alms(skies)
    end
    h5open(joinpath(input_dir, "beam_alm.h5"), "cw") do file
        file["blm_teb"] = stack_alms(beams)
    end
    return input_dir
end

"Write the inputs, convolve on the GPU and read the combined map back."
function run_example(work_dir)
    CUDA.functional() || error("the convolution needs a functional CUDA GPU")
    cfg = example_config()
    lmax = cfg["harmonics"]["lmax"]
    input_dir = write_inputs(joinpath(work_dir, "inputs"),
                             [example_sky(lmax)], [example_beam(lmax)])
    output_dir = joinpath(work_dir, "output")

    plan = plan_pointing_convolution(cfg, input_dir)
    summary = convolve_pointing_to_hdf5(cfg, input_dir, output_dir; plan.options...)
    result = read_pointing_hdf5(joinpath(output_dir, "maps.h5"))

    summary["complete"] || error("the run did not finish")
    all(isfinite, result.map) || error("some pixels were not solved")
    return result
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    directory = isempty(ARGS) ? mktempdir(cleanup=false) : abspath(only(ARGS))
    result = OnTheFlyExample.run_example(directory)
    println("map axes (pixel, I/Q/U, sky): ", size(result.map))
    println("samples: ", sum(result.hits), ", mean I: ", sum(result.map[:, 1, 1]) / size(result.map, 1))
    println("output: ", joinpath(directory, "output", "maps.h5"))
end
