# Generic on-the-fly GPU runs of two physically separate, co-pointed detectors
# with independent per-detector pointing jitter, on the representative
# equatorial ring 1024 at lmax1200 (2,048 pixels).
#
#   julia --project=notebook run_random_pointing_pair_gpu.jl FIXTURE OUTROOT MODE JOB DEVICE
# MODE: "ab"  native two-detector config (A "compare" seed 42, B "compare_B"
#             orientation +90 deg seed 142, detector-local pointing_error seeds)
#       "b"   detector B alone (same name, orientation and seed as in "ab")
# JOB:  "nominal" or "jitter"
# No Scanvolver source is modified; per-detector seeds use the existing
# detector-local [detector.pointing_error] override.
using Scanvolver, Falcons, CUDA, TOML
fixture=abspath(ARGS[1]);outroot=abspath(ARGS[2]);mode=ARGS[3];job=ARGS[4];device=parse(Int,ARGS[5])
@assert mode in ("ab","b") && job in ("nominal","jitter")
CUDA.device!(device);CUDA.allowscalar(false)
cfg=TOML.parsefile(joinpath(fixture,"gaussian_scan_config.toml"))
cfg["harmonics"]["lmax"]=1200
cfg["systematics"]=Dict{String,Any}()
a=only(cfg["detector"])
b=deepcopy(a);b["name"]="compare_B";b["orientation_deg"]=Float64(a["orientation_deg"])+90.0
if job=="jitter"
    sigma=deg2rad(10/3600)
    cfg["systematics"]["pointing_error"]=Dict{String,Any}("sigma_x_rad"=>sigma,"sigma_y_rad"=>sigma)
    a["pointing_error"]=Dict{String,Any}("seed"=>42)
    b["pointing_error"]=Dict{String,Any}("seed"=>142)
end
cfg["detector"]=mode=="ab" ? [a,b] : [b]
inputs=joinpath(fixture,"lmax1200","inputs")
out=joinpath(outroot,"gpu_$(mode)_$(job)")
plan=plan_pointing_convolution(cfg,inputs;device,band_rings=1,max_pixels=2048,coverage_block=32,
    chunk_capacity=1<<18,l_tile=16,sky_batch_size=1,workspace_limit=2<<30,device_budget_bytes=36<<30)
index=findfirst(blk->blk.first_ring==1024==blk.last_ring,plan.blocks)
@assert index!==nothing
options=merge(plan.options,(;block_indices=[index],reclaim_per_band=false))
summary=convolve_pointing_to_hdf5(cfg,inputs,out;options...)
println(mode," ",job," ",summary["completed_blocks"],"/",summary["planned_blocks"]," blocks; wall ",summary["wall_seconds"])
