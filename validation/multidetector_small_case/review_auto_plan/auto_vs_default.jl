# Claude (2026-12-04): the planner's choice against the defaults and Codex's study settings.
#
#     julia --project=<auto-plan worktree>/validation/gpu_pointing_geometry auto_vs_default.jl CONFIG INPUTS ROOT COUNT VARIANT
#
# Fixture: Codex's benchmark_group_accumulation.jl study_config (no HWP, one shared beam,
# COUNT detectors of 1 day, Float32, grouped), copied below. VARIANT:
#   default  convolve_pointing_to_hdf5 with its own defaults (band_rings 4, coverage 128,
#            chunk 1<<18, l_tile 8, sky batch 8, 80% of available memory)
#   study    Codex's study settings (band_rings 16, coverage 32, sky batch 1, 8 GiB, no reclaim)
#   auto     plan_pointing_convolution(cfg, inputs; device=0), then plan.options
# A two-detector warm-up of the same variant runs first. Run with CUDA_VISIBLE_DEVICES set to one
# free GPU. Writes ROOT/VARIANT/{maps.h5,summary.toml,measurement.toml}.
using Scanvolver,Falcons,CUDA,TOML,LinearAlgebra

function study_config(template,count)
    cfg=deepcopy(template);cfg["detector"]=Any[]
    cfg["convolution"]["precision"]="Float32"
    cfg["scan"]["hwp"]="none";cfg["scan"]["start_time_simulation_s"]=0.0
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

config,inputs,root,count_text,variant=ARGS
count=parse(Int,count_text);variant in ("default","study","auto") || error("unknown variant")
CUDA.device!(0);CUDA.allowscalar(false);BLAS.set_num_threads(1)
template=TOML.parsefile(config)
function options(cfg)
    variant=="default" && return (;device=0)
    variant=="study" && return (;device=0,band_rings=16,coverage_block=32,sky_batch_size=1,device_budget_bytes=8<<30,reclaim_per_band=false)
    plan=plan_pointing_convolution(cfg,inputs;device=0)
    (;plan.options...)
end
warm=study_config(template,2)
convolve_pointing_to_hdf5(warm,inputs,joinpath(root,variant*"_warmup");options(warm)...)
GC.gc(true);CUDA.reclaim();CUDA.synchronize()
cfg=study_config(template,count);out=joinpath(root,variant)
planning_started=time();opts=options(cfg);planning=time()-planning_started
started=time()
summary=convolve_pointing_to_hdf5(cfg,inputs,out;opts...)
CUDA.synchronize();elapsed=time()-started
summary["complete"] || error("incomplete maps")
chosen=Dict(String(k)=>(v isa Symbol ? String(v) : v) for (k,v) in pairs(opts) if k!=:execution_plan)
open(io->TOML.print(io,cfg;sorted=true),joinpath(out,"config.toml"),"w")
open(io->TOML.print(io,Dict("variant"=>variant,"detectors"=>count,"elapsed_seconds"=>elapsed,"planning_seconds"=>planning,
    "options"=>chosen,"planned_blocks"=>summary["planned_blocks"],"l_tile"=>summary["l_tile"],
    "sky_batch_size"=>summary["sky_batch_size"],"chunk_capacity"=>summary["chunk_capacity"],
    "estimated_peak_bytes"=>summary["estimated_peak_bytes"],"device_budget_bytes"=>summary["device_budget_bytes"],
    "timing_seconds"=>summary["timing_seconds"],"counts"=>summary["counts"]);sorted=true),joinpath(out,"measurement.toml"),"w")
println("DONE $variant $count seconds=$elapsed planning=$planning blocks=$(summary["planned_blocks"]) l_tile=$(summary["l_tile"])")
