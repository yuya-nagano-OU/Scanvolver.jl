# T2b-HWP: run the GPU on-the-fly pipeline (convolve_pointing_to_hdf5) with an HWP.
#
#   julia --project=GEOMETRY_ENV t2b_hwp_run.jl config.toml INPUT_DIR OUTPUT_DIR [DEVICE]
#
# GEOMETRY_ENV is the project of the code under test (Codex branch). For every case in
# [t2b_hwp].cases and every [kappa, beta_order] in [t2b_hwp].settings, and for the
# report-only cases at the last (converged) setting, writes OUTPUT_DIR/<case>_k<k>_b<b>/.
# Existing outputs are never overwritten (the pipeline refuses them).

using CUDA, Falcons, Scanvolver, TOML

config_path, input_dir, output_dir = ARGS[1:3]
device = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 0
cfg0 = TOML.parsefile(config_path)
h = cfg0["t2b_hwp"]
matrix(rows) = [Float64.(row) for row in rows]

function case_config(case, kappa, beta)
    cfg = Dict{String,Any}(k => deepcopy(cfg0[k]) for k in ("case_id", "harmonics", "scan", "detector", "convolution"))
    cfg["convolution"]["kappa"] = kappa
    cfg["convolution"]["beta_order"] = beta
    cfg["scan"]["start_time_simulation_s"] = Float64(h["start_time_simulation_s"])
    hwp = Dict{String,Any}("angular_speed_radpsec" => Float64(h["angular_speed_radpsec"]),
                           "start_angle_rad" => Float64(h["start_angle_rad"]))
    if case == "ideal"
        cfg["scan"]["hwp"] = "ideal"
    elseif case in ("mueller", "mueller_full_sum")
        cfg["scan"]["hwp"] = "mueller"
        hwp["mueller"] = matrix(h["mueller"])
        case == "mueller_full_sum" && (hwp["lowell_hwp"] = "full_sum")
    elseif case == "fourier_ideal"
        cfg["scan"]["hwp"] = "fourier"
        hwp["mueller_0f"] = matrix(h["fourier_ideal_0f"])
        hwp["mueller_4f"] = Dict("amplitude" => matrix(h["fourier_ideal_4f_amplitude"]),
                                 "phase" => matrix(h["fourier_ideal_4f_phase"]))
    else
        error("unknown case $case")
    end
    cfg["hwp"] = hwp
    for (d, det) in enumerate(cfg["detector"])
        det["hwp_angle_offset_rad"] = Float64(h["hwp_angle_offset_rad"][d])
    end
    return cfg
end

runs = [(case, k, b) for case in h["cases"] for (k, b) in h["settings"]]
append!(runs, [(case, last(h["settings"])...) for case in h["report_only_cases"]])
mkpath(output_dir)
for (case, k, b) in runs
    dir = joinpath(output_dir, "$(case)_k$(k)_b$(b)")
    CUDA.device!(device)
    summary = convolve_pointing_to_hdf5(case_config(case, k, b), input_dir, dir;
                                        band_rings=16, coverage_block=32, sky_batch_size=2)
    println("$(basename(dir)) complete=", summary["complete"], " hits=", summary["counts"]["selected_hits"],
            " valid=", summary["valid_pixels"], " wall=", round(summary["wall_seconds"]; digits=1))
    flush(stdout)
end
