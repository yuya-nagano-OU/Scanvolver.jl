# Full low harmonic cutoff and representative high-resolution GPU ring.
using Scanvolver, Falcons, CUDA, HDF5, TOML
fixture=abspath(ARGS[1]);output=abspath(ARGS[2])
mode=ARGS[3];device=parse(Int,ARGS[4])
mode in ("hwp","qpair") || error("choose hwp or qpair")
CUDA.device!(device);CUDA.allowscalar(false)
cfg=TOML.parsefile(joinpath(fixture,"gaussian_scan_config.toml"))
lmax=h5open(f->Int(read(HDF5.attributes(f)["lmax"])),joinpath(fixture,"fixture.h5"),"r")
cfg["harmonics"]["lmax"]=lmax
cfg["scan"]["hwp"]=mode=="hwp" ? "ideal" : "none"
cfg["convolution"]["detector_pair"]=mode=="hwp" ? "none" : "qpair"
cfg["convolution"]["polarization_angle_output"]="delta"
angle=length(ARGS)>4 ? parse(Float64,ARGS[5]) : .5
cfg["systematics"]=Dict("polarization_angle_error"=>Dict("angle_rad"=>deg2rad(angle)))
if lmax<=40
    cfg["convolution"]["kappa"]=6;cfg["convolution"]["beta_order"]=8
    options=(;device,band_rings=48,max_pixels=65536,coverage_block=64,
        chunk_capacity=1<<19,l_tile=8,sky_batch_size=1,workspace_limit=2<<30,
        device_budget_bytes=36<<30,reclaim_per_band=false)
else
    plan=plan_pointing_convolution(cfg,joinpath(fixture,"inputs");device,
        band_rings=1,max_pixels=2048,coverage_block=32,chunk_capacity=1<<18,l_tile=16,
        sky_batch_size=1,workspace_limit=2<<30,device_budget_bytes=36<<30)
    index=findfirst(b->b.first_ring==1024==b.last_ring,plan.blocks)
    @assert index!==nothing
    options=merge(plan.options,(;block_indices=[index],reclaim_per_band=false))
end
summary=convolve_pointing_to_hdf5(cfg,joinpath(fixture,"inputs"),output;options...)
@assert summary["complete"]==(lmax<=40)
println(summary["completed_blocks"],"/",summary["planned_blocks"]," blocks; wall seconds ",summary["wall_seconds"])
