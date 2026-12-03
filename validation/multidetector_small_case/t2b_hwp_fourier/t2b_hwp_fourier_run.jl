# T2b-HWP-Fourier: the GPU on-the-fly pipeline with 0f/2f/4f focal-plane HWP tables.
#
#   julia --project=GEOMETRY_ENV t2b_hwp_fourier_run.jl CONFIG INPUT_DIR OUTPUT_DIR [DEVICE]
#
# CONFIG from make_fourier_config.py; GEOMETRY_ENV is the project of the code under test.
# Cases of [t2b_hwp_fourier]: "fourier" (the non-ideal table), "fourier_rotating"
# ([t2b_hwp].mueller written as a table) and "mueller" (the same matrix, rotating
# model), at every [kappa, beta_order] of [t2b_hwp_fourier].settings. HWP speed, start
# angle, time origin and per-detector offsets from [t2b_hwp], as in t2b_hwp_run.jl.
# Writes OUTPUT_DIR/<case>_k<k>_b<b>/; the pipeline refuses existing outputs.

using CUDA, Falcons, Scanvolver, TOML

config_path, input_dir, output_dir = ARGS[1:3]
device = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 0
cfg0 = TOML.parsefile(config_path)
h, hf = cfg0["t2b_hwp"], cfg0["t2b_hwp_fourier"]
matrix(rows) = [Float64.(row) for row in rows]
harmonic(prefix, n) = Dict("amplitude" => matrix(hf["$(prefix)_$(n)f_amplitude"]),
                           "phase" => matrix(hf["$(prefix)_$(n)f_phase"]))

function case_config(case, kappa, beta)
    cfg = Dict{String,Any}(k => deepcopy(cfg0[k]) for k in ("case_id", "harmonics", "scan", "detector", "convolution"))
    cfg["convolution"]["kappa"] = kappa
    cfg["convolution"]["beta_order"] = beta
    cfg["scan"]["start_time_simulation_s"] = Float64(h["start_time_simulation_s"])
    hwp = Dict{String,Any}("angular_speed_radpsec" => Float64(h["angular_speed_radpsec"]),
                           "start_angle_rad" => Float64(h["start_angle_rad"]))
    if case == "mueller"
        cfg["scan"]["hwp"] = "mueller"
        hwp["mueller"] = matrix(h["mueller"])
    elseif case in ("fourier", "fourier_rotating")
        cfg["scan"]["hwp"] = "fourier"
        hwp["mueller_0f"] = matrix(hf["$(case)_0f"])
        hwp["mueller_2f"] = harmonic(case, 2)
        hwp["mueller_4f"] = harmonic(case, 4)
    else
        error("unknown case $case")
    end
    cfg["hwp"] = hwp
    for (d, det) in enumerate(cfg["detector"])
        det["hwp_angle_offset_rad"] = Float64(h["hwp_angle_offset_rad"][d])
    end
    return cfg
end

mkpath(output_dir)
for case in hf["cases"], (k, b) in hf["settings"]
    dir = joinpath(output_dir, "$(case)_k$(k)_b$(b)")
    CUDA.device!(device)
    summary = convolve_pointing_to_hdf5(case_config(case, k, b), input_dir, dir;
                                        band_rings=16, coverage_block=32, sky_batch_size=2)
    println("$(basename(dir)) complete=", summary["complete"], " hits=", summary["counts"]["selected_hits"],
            " valid=", summary["valid_pixels"], " wall=", round(summary["wall_seconds"]; digits=1))
    flush(stdout)
end
