# Claude review of Codex's many-detector Float32 study (2ef4c5d): one more detector count.
#
#   julia --project=ENV run_more_detectors.jl CONFIG INPUT_DIR ROOT KIND COUNT [DAYS]
#
# DAYS (default 1, Codex's value) is the duration of every detector in days; with
# DAYS > 1 the output is ROOT/KIND/dCOUNT_daysDAYS/ (same hits per pixel as COUNT x DAYS
# detectors of one day, fewer detectors). DAYS = 1 runs exactly as before.
#
# Same fixture as Codex's study_many_detector_precision.jl (detector formulas copied,
# so the first 512 detectors are Codex's), same settings, three variants (Float64
# grouped, Float32 individual, Float32 grouped). Writes ROOT/KIND/dCOUNT/<variant>/
# with config.toml, maps.h5 and measurement.toml in Codex's layout.
using Scanvolver, Falcons, CUDA, HDF5, TOML, LinearAlgebra

function study_config(template, count, kind, precision, days)
    cfg = deepcopy(template); cfg["detector"] = Any[]
    cfg["convolution"]["precision"] = precision
    cfg["scan"]["hwp"] = kind
    cfg["scan"]["start_time_simulation_s"] = 0.0
    kind == "ideal" && (cfg["hwp"] = Dict("angular_speed_radpsec" => 0.5, "start_angle_rad" => 0.25))
    kind in ("none", "ideal") || error("none or ideal")
    for i in 1:count
        d = deepcopy(template["detector"][(i - 1) % 2 + 1])
        d["name"] = "D_$i"; d["beam_index"] = 1
        d["duration_s"] = 86400.0days; d["start_time_s"] = Float64(((i - 1) * 97) % 365) * 86400
        d["orientation_deg"] = mod(13.7 * (i - 1), 180.0)
        d["focal_theta_deg"] = 1 + 3abs(sin(i * sqrt(2.0)))
        d["focal_phi_deg"] = mod(i * 137.5, 360.0)
        d["weight"] = 1 + ((i - 1) % 5) / 4
        kind == "ideal" && (d["hwp_angle_offset_rad"] = isodd(i) ? 0.17 : -0.29)
        push!(cfg["detector"], d)
    end
    cfg
end

config, inputs, root, kind = ARGS[1:4]; count = parse(Int, ARGS[5])
days = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 1
label = days == 1 ? "d$count" : "d$(count)_days$days"
template = TOML.parsefile(config)
CUDA.device!(0); CUDA.allowscalar(false); BLAS.set_num_threads(1)
settings = (; band_rings=16, coverage_block=32, sky_batch_size=1, device_budget_bytes=8 << 30, reclaim_per_band=false)
for (variant, precision, group) in (("f64_grouped", "Float64", true), ("f32_grouped", "Float32", true),
                                    ("f32_individual", "Float32", false))
    dir = joinpath(root, kind, label, variant); ispath(dir) && error("exists: $dir"); mkpath(dir)
    cfg = study_config(template, count, kind, precision, days)
    open(io -> TOML.print(io, cfg; sorted=true), joinpath(dir, "config.toml"), "w")
    GC.gc(true); CUDA.reclaim()
    println("START $variant"); flush(stdout)
    t = time()
    s = convolve_pointing_to_hdf5(cfg, inputs, dir; settings..., group_beams=group)
    elapsed = time() - t
    s["complete"] && s["counts"]["selected_hits"] == 86400count * days || error("incomplete")
    open(io -> TOML.print(io, Dict("elapsed_seconds" => elapsed, "summary" => s); sorted=true), joinpath(dir, "measurement.toml"), "w")
    println("DONE $variant $(round(elapsed; digits=1)) s"); flush(stdout)
end
println("ALL DONE")
