# Claude review of Codex P3 (eca264a): one pipeline process of the kill test.
#
#   julia --project=ENV kill_run.jl CONFIG INPUT_DIR OUTPUT_DIR DEVICE MODE
#
# The T1 case with an ideal HWP (so detector_hwp_modes holds "constant,cos4,sin4"),
# kappa 8 / beta_order 8. MODE "fresh" runs and prints "COMMIT <block>" after every
# committed block (the driver kills it). MODE "resume" first reads the partial output
# with the public reader (READ ok / READ failed), then resumes (RESUMED / RESUME failed).
using CUDA, Falcons, Scanvolver, TOML

config_path, inputs, dir, device, mode = ARGS
cfg = TOML.parsefile(config_path)
cfg["convolution"]["kappa"] = 8
cfg["convolution"]["beta_order"] = 8
cfg["scan"]["hwp"] = "ideal"
cfg["scan"]["start_time_simulation_s"] = 0.0
cfg["hwp"] = Dict{String,Any}("angular_speed_radpsec" => 3.832743037379547, "start_angle_rad" => 0.31)
for (det, offset) in zip(cfg["detector"], (0.17, -0.29))
    det["hwp_angle_offset_rad"] = offset
end
CUDA.device!(parse(Int, device))
settings = (; band_rings=16, coverage_block=32, sky_batch_size=2,
            progress_callback=b -> (println("COMMIT ", b.block); flush(stdout)))
if mode == "resume"
    try
        r = read_pointing_hdf5(joinpath(dir, "maps.h5"); require_complete=false)
        println("READ ok committed=", count(==(1), r.block_completed), " modes=", join(r.detector_hwp_modes, "|"))
    catch e
        println("READ failed: ", first(replace(sprint(showerror, e), '\n' => ' '), 300))
    end
    flush(stdout)
    try
        s = convolve_pointing_to_hdf5(cfg, inputs, dir; settings..., resume=true)
        println("RESUMED ", s["resumed_blocks"], " COMPLETE ", s["complete"])
    catch e
        println("RESUME failed: ", first(replace(sprint(showerror, e), '\n' => ' '), 300))
    end
elseif mode == "fresh"
    s = convolve_pointing_to_hdf5(cfg, inputs, dir; settings...)
    println("DONE complete=", s["complete"])
else
    error("unknown mode $mode")
end
flush(stdout)
