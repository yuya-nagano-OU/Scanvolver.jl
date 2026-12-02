# Claude review of Codex P2 (a85e866): fault injection for P2-1 and P2-6.
#
#   julia --project=GEOMETRY_ENV probe_p2.jl CONFIG INPUT_DIR OUTPUT_DIR DEVICE
#
# 1. drop_one_time_block: after a prepass-only run (band_limit=0), corrupt ONE 32-sample
#    time block of detector B in its cached coverage table so that the selector skips it
#    for one pixel block in the middle of the sky, then resume that block. Expected: the
#    run stops with "missed samples", the difference is exactly the dropped samples, and
#    the block is neither committed nor marked verified.
# 2. hwp_without_origin / interpolated_without_origin: no scan.start_time_simulation_s.
#    Expected: an error naming start_time_simulation_s before any output is written.
using CUDA, Falcons, Scanvolver, TOML
import HDF5

config_path, inputs, out = ARGS[1:3]
device = parse(Int, ARGS[4])
CUDA.device!(device)
cfg = TOML.parsefile(config_path)
haskey(cfg["scan"], "start_time_simulation_s") && error("T1 config is expected to have no explicit origin")
settings = (; band_rings=16, coverage_block=32, sky_batch_size=1)
mkpath(out)
results = Dict{String,Any}()

dir = joinpath(out, "drop_one_time_block")
convolve_pointing_to_hdf5(cfg, inputs, dir; settings..., band_limit=0)
maps = joinpath(dir, "maps.h5")
blocks, expected = HDF5.h5open(f -> (read(f["pixel_blocks"]), read(f["prepass_expected_hits"])), maps)
nblocks = size(blocks, 1)
cov = joinpath(dir, "coverage_2.h5")
lo, hi = HDF5.h5open(f -> (read(f["minimum_pixel"]), read(f["maximum_pixel"])), cov)
chosen = nothing
for j in vcat(nblocks÷2:nblocks, 1:nblocks÷2-1)
    expected[j, 2] > 0 || continue
    first_pixel, last_pixel = blocks[j, 3], blocks[j, 4]
    t = findfirst(i -> first_pixel <= lo[i] && hi[i] <= last_pixel && i < length(lo), eachindex(lo))
    t === nothing || (global chosen = (j, t, first_pixel, last_pixel); break)
end
chosen === nothing && error("no time block lies inside one pixel block")
j, t, first_pixel, last_pixel = chosen
outside = first_pixel > 1 ? Int32(1) : Int32(12 * 32^2)
HDF5.h5open(cov, "r+") do f
    f["minimum_pixel"][t] = outside
    f["maximum_pixel"][t] = outside
end
message = ""
try
    convolve_pointing_to_hdf5(cfg, inputs, dir; settings..., resume=true, block_indices=[j])
catch e
    global message = sprint(showerror, e)
end
state, done, verified = HDF5.h5open(f -> (only(read(f["run_state"])), read(f["block_completed"]), read(f["block_hits_verified"])), maps)
m = match(r"actual=(\d+), expected=(\d+)", message)
missed = m === nothing ? -1 : parse(Int, m[2]) - parse(Int, m[1])
results["drop_one_time_block"] = Dict(
    "pixel_block" => j, "pixel_range" => [first_pixel, last_pixel], "time_block" => t,
    "expected_hits_block_detector" => expected[j, 2], "message" => first(message, 300),
    "missed_reported" => missed, "run_state" => Int(state),
    "block_committed" => Int(done[j]), "block_verified" => Int(verified[j]),
    "pass" => occursin("missed samples", message) && missed == 32 && done[j] == 0 && verified[j] == 0)

for (name, change) in (("hwp_without_origin", c -> begin
                            c["scan"]["hwp"] = "ideal"
                            c["hwp"] = Dict("angular_speed_radpsec" => 3.832743037379547, "start_angle_rad" => 0.31)
                        end),
                       ("interpolated_without_origin", c -> begin
                            c["scan"]["mode"] = "interpolated"
                            haskey(c["scan"], "delta_time_s") || (c["scan"]["delta_time_s"] = 60.0)
                        end))
    c = deepcopy(cfg)
    change(c)
    target = joinpath(out, name)
    msg = ""
    try
        convolve_pointing_to_hdf5(c, inputs, target; settings...)
    catch e
        msg = sprint(showerror, e)
    end
    wrote = isfile(joinpath(target, "maps.h5"))
    results[name] = Dict("message" => first(msg, 300), "maps_written" => wrote,
                         "pass" => occursin("start_time_simulation_s", msg) && !wrote)
end

for (k, v) in results
    println(k, " => ", v)
end
open(io -> TOML.print(io, results; sorted=true), joinpath(out, "probe_p2.toml"), "w")
println("as_expected = ", all(v["pass"] for v in values(results)))
