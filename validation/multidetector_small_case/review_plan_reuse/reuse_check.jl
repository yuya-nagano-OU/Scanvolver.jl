# Claude (2026-12-04): DevicePlan reuse (91a7627) against its base (379a688), apart from Codex's benchmark.
#
#     julia --project=<worktree>/validation/gpu_pointing_geometry reuse_check.jl CONFIG INPUTS ROOT COUNT HWP BUDGET STRESS
#
# Detectors: the generator of review_auto_plan_20261204/scripts/auto_vs_default.jl (orientations,
# focal positions, start times and weights unlike Codex's benchmark), one shared beam, 1 day each,
# Float32, grouped. Settings as in Codex's benchmark (8 blocks, l_tile 8, sky batch 2, chunk 1<<18,
# coverage 32, workspace 512 MiB, 8 GiB, no reclaim), so the work is fixed across versions.
# HWP: none or ideal. BUDGET: "base" runs the 379a688 worktree without the keyword; otherwise
# plan_cache_budget in bytes (91a7627). STRESS "true": GC.gc(true) and CUDA.reclaim() after every
# block (callback) and reclaim_per_band, so retained and transient plans must survive both.
# A two-detector nside8 warm-up with the same options runs first.
# Writes ROOT/run/{maps.h5,summary.toml} and ROOT/measurement.toml.
using Scanvolver,Falcons,CUDA,TOML,LinearAlgebra
config,inputs,root,count_text,hwp,budget_text,stress_text=ARGS
ispath(root) && error("refusing existing output");mkpath(root)
count=parse(Int,count_text);stress=parse(Bool,stress_text)
hwp in ("none","ideal") || error("unknown hwp")
function detectors(template,count,hwp)
    cfg=deepcopy(template);cfg["detector"]=Any[]
    cfg["convolution"]["precision"]="Float32"
    cfg["scan"]["hwp"]=hwp;cfg["scan"]["start_time_simulation_s"]=0.0
    hwp=="ideal" && (cfg["hwp"]=Dict("angular_speed_radpsec"=>0.7,"start_angle_rad"=>0.1))
    for i in 1:count
        d=deepcopy(template["detector"][(i-1)%2+1])
        d["name"]="D_$i";d["beam_index"]=1
        d["duration_s"]=86400.0;d["start_time_s"]=Float64(((i-1)*97)%365)*86400
        d["orientation_deg"]=mod(13.7*(i-1),180.0)
        d["focal_theta_deg"]=1+3abs(sin(i*sqrt(2.0)))
        d["focal_phi_deg"]=mod(i*137.5,360.0)
        d["weight"]=1+((i-1)%5)/4
        push!(cfg["detector"],d)
    end
    cfg
end
CUDA.device!(0);CUDA.allowscalar(false);BLAS.set_num_threads(1)
template=TOML.parsefile(config)
settings=(;band_rings=16,max_pixels=2048,l_tile=8,chunk_capacity=1<<18,coverage_block=32,
    sky_batch_size=2,workspace_limit=512<<20,device_budget_bytes=8<<30,reclaim_per_band=stress)
options=budget_text=="base" ? settings : merge(settings,(;plan_cache_budget=parse(Int,budget_text)))
stress && (options=merge(options,(;progress_callback=_->(GC.gc(true);CUDA.reclaim()))))
small=detectors(template,2,hwp);small["harmonics"]["nside"]=8
convolve_pointing_to_hdf5(small,inputs,joinpath(root,"warmup");options...,band_limit=1)
GC.gc(true);CUDA.reclaim();CUDA.synchronize()
cfg=detectors(template,count,hwp)
started=time()
summary=convolve_pointing_to_hdf5(cfg,inputs,joinpath(root,"run");options...)
CUDA.synchronize();elapsed=time()-started
summary["complete"] || error("incomplete maps")
open(io->TOML.print(io,cfg;sorted=true),joinpath(root,"run","config.toml"),"w")
record=Dict{String,Any}("package_root"=>pkgdir(Scanvolver),"budget"=>budget_text,"stress"=>stress,"detectors"=>count,"hwp"=>hwp,
    "elapsed_seconds"=>elapsed,"wall_seconds"=>summary["wall_seconds"],"timing_seconds"=>summary["timing_seconds"],
    "counts"=>summary["counts"],"planned_blocks"=>summary["planned_blocks"],"estimated_peak_bytes"=>summary["estimated_peak_bytes"])
haskey(summary,"plan_cache") && (record["plan_cache"]=summary["plan_cache"])
open(io->TOML.print(io,record;sorted=true),joinpath(root,"measurement.toml"),"w")
println("DONE $(basename(root)) wall=$(summary["wall_seconds"]) elapsed=$elapsed")
