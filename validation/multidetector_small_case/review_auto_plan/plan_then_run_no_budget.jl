# Claude (2026-12-04): plan without an explicit device budget, then run at once in the same process.
#
#     julia --project=<auto-plan worktree>/validation/gpu_pointing_geometry plan_then_run_no_budget.jl INPUTS ROOT
#
# Same fixture as Codex's measure_large_parameter_plan.jl (lmax1024/nside512, 21 skies, two
# detectors of 1 day, Float32), but without device_budget_bytes, which every planner test of
# Codex passes. Run with CUDA_VISIBLE_DEVICES set to one free GPU. Records the available bytes
# before planning, after planning and at the run, the plan's budget and estimate, and whether
# the run accepts the plan (one widest block near the equator, as in Codex's driver). If it is
# rejected, the same plan is tried once more after GC and CUDA.reclaim().
using Scanvolver,Falcons,CUDA,TOML
inputs,root=ARGS;ispath(root) && error("refusing existing output");mkpath(root)
cfg=TOML.parsefile(joinpath(inputs,"config.toml"));cfg["convolution"]["precision"]="Float32"
cfg["detector"][1]["duration_s"]=86400.0
other=deepcopy(cfg["detector"][1]);other["name"]="B";other["orientation_deg"]=67.0
push!(cfg["detector"],other)
CUDA.device!(0);CUDA.allowscalar(false)
avail()=Int(Scanvolver._available_device_bytes())
record=Dict{String,Any}("total_memory"=>Int(CUDA.total_memory()),"available_before_plan"=>avail())
plan=plan_pointing_convolution(cfg,inputs;device=0)
record["available_after_plan"]=avail()
record["plan_budget"]=plan.options.device_budget_bytes
record["plan_estimated_peak"]=plan.metadata["estimated_peak_bytes"]
record["plan_headroom_bytes"]=plan.options.device_budget_bytes-plan.metadata["estimated_peak_bytes"]
record["plan_options"]=Dict(String(k)=>(v isa Symbol ? String(v) : v) for (k,v) in pairs(plan.options) if k!=:execution_plan)
record["planned_blocks"]=length(plan.blocks)
np=12cfg["harmonics"]["nside"]^2
indices=findall(b->b.last_pixel-b.first_pixel+1==plan.options.max_pixels,plan.blocks)
index=indices[argmin([abs((plan.blocks[i].first_pixel+plan.blocks[i].last_pixel)÷2-np÷2) for i in indices])]
record["block_index"]=index
function attempt(label)
    out=joinpath(root,label);record["available_before_$label"]=avail()
    try
        started=time()
        s=convolve_pointing_to_hdf5(cfg,inputs,out;plan.options...,block_indices=[index],reclaim_per_band=false)
        record[label]=Dict("accepted"=>true,"seconds"=>time()-started,"run_budget"=>s["device_budget_bytes"],
                           "estimated_peak_bytes"=>s["estimated_peak_bytes"],"completed_blocks"=>s["completed_blocks"],
                           "fingerprint_matches_plan"=>s["run_fingerprint"]==plan.run_fingerprint)
        true
    catch err
        err isa ArgumentError || rethrow()
        record[label]=Dict("accepted"=>false,"error"=>sprint(showerror,err))
        false
    end
end
attempt("run_immediately") || (GC.gc(true);CUDA.reclaim();attempt("run_after_gc_reclaim"))
open(io->TOML.print(io,record;sorted=true),joinpath(root,"record.toml"),"w")
TOML.print(record;sorted=true)
