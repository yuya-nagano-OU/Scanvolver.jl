# Claude (2026-12-08): rerun Codex's five-ring Float32 case on b7c7091, to measure run-to-run variation.
#
#     julia -t 4 --project=SRC/validation/gpu_pointing_geometry map_rerun.jl NAME OUTROOT INPUTS WARM_INPUTS
#
# Same configuration, plan options, rings and warm-up as Codex's map_case.jl (integrated_b7c7091 /
# mixed32), on physical copies of the same inputs (SHA256 checked separately). Only the GPU (GPU 1
# through CUDA_VISIBLE_DEVICES) and the output place differ. Writes OUTROOT/NAME/{case,warmup,report.toml}.
using Scanvolver, Falcons, CUDA, HDF5, TOML, LinearAlgebra

name, outroot, inputs, warm_inputs = ARGS
out = joinpath(outroot, name)
ispath(out) && error("refusing existing result $out")
mkpath(out)
CUDA.device!(0); CUDA.allowscalar(false); BLAS.set_num_threads(1)
const RINGS = [1, 256, 1024, 1792, 2047]
cfg = TOML.parsefile(joinpath(inputs, "baseline_config.toml"))
cfg["case_id"] = "known_baseline_ideal_hwp_1det_full_year_n512_l1024"
cfg["convolution"]["precision"] = "Float32"
cfg["scan"]["hwp"] = "ideal"
cfg["hwp"] = Dict("angular_speed_radpsec" => 4.817108735504349, "start_angle_rad" => 0.0)
control = (; device=0, band_rings=1, l_tile=4, sky_batch_size=2, chunk_capacity=1 << 18, coverage_block=128,
           workspace_limit=128 << 20, device_budget_bytes=32 << 30)
p = plan_pointing_convolution(cfg, inputs; control...)
length(p.blocks) == 2047 && all(b.first_ring == b.last_ring == i for (i, b) in enumerate(p.blocks)) ||
    error("expected whole rings")
open(io -> TOML.print(io, cfg; sorted=true), joinpath(out, "config.toml"), "w")
open(io -> TOML.print(io, Dict("options" => Dict(String(k) => (v isa Symbol ? String(v) : v)
                                                 for (k, v) in pairs(p.options))); sorted=true),
     joinpath(out, "plan_options.toml"), "w")

warm = TOML.parsefile(joinpath(pkgdir(Scanvolver), "validation/multidetector_small_case/config.toml"))
warm["detector"] = warm["detector"][1:1]; warm["convolution"]["precision"] = "Float32"
warm["scan"]["mode"] = "interpolated"; warm["scan"]["delta_time_s"] = 1.0
warm["scan"]["start_time_simulation_s"] = 0.0; warm["scan"]["hwp"] = "ideal"; warm["hwp"] = cfg["hwp"]
warm_seconds = @elapsed convolve_pointing_to_hdf5(warm, warm_inputs, joinpath(out, "warmup"); device=0,
    band_rings=1, l_tile=4, coverage_block=32, sky_batch_size=2, band_limit=1, reclaim_per_band=false)
GC.gc(true); CUDA.reclaim()
println("WARMED ", name, " seconds=", warm_seconds); flush(stdout)
started = time()
summary = convolve_pointing_to_hdf5(cfg, inputs, joinpath(out, "case"); p.options..., block_indices=RINGS,
    reclaim_per_band=false)
wall = time() - started
@assert !summary["complete"] && summary["completed_blocks"] == 5
h5open(joinpath(out, "case/maps.h5")) do f
    @assert findall(==(1), read(f["block_completed"])) == RINGS
    @assert sum(read(f["prepass_expected_hits"])) == 157680000
    @assert sum(read(f["block_selected_hits"])) == 195084
end
open(io -> TOML.print(io, Dict("name" => name, "wall_seconds" => wall, "warmup_seconds" => warm_seconds,
    "source_commit" => readchomp(`git -C $(pkgdir(Scanvolver)) rev-parse HEAD`), "rings" => RINGS,
    "device" => CUDA.name(CUDA.device()), "summary" => summary); sorted=true), joinpath(out, "report.toml"), "w")
println("PASSED ", name, " wall_seconds=", wall)
