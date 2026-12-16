using Scanvolver,Falcons,CUDA,HDF5,TOML,SHA,Test
config,inputs,root=ARGS;ispath(root) && error("refusing existing output");mkpath(root)
cfg=TOML.parsefile(config);cfg["harmonics"]["nside"]=8
for d in cfg["detector"];d["duration_s"]=86400.0;d["start_time_s"]=0.0;d["beam_index"]=1;end
CUDA.device!(1);CUDA.allowscalar(false)
@testset "common planned parameters survive worker TOML and parallel resume" begin
    plan=plan_pointing_convolution(cfg,inputs;devices=[0,1],device_budget_bytes=1<<30,max_pixels=73,
        max_l_tile=16,max_chunk_capacity=4096,max_band_rings=8,coverage_block=32)
    @test CUDA.device()==CUDA.CuDevice(1)
    @test plan.options.devices==[0,1] && !haskey(plan.options,:device)
    target=joinpath(root,"parallel")
    partial=convolve_pointing_to_hdf5(cfg,inputs,target;plan.options...,band_limit=2,reclaim_per_band=false)
    @test !partial["complete"] && partial["completed_blocks"]==2
    @test partial["run_fingerprint"]==plan.run_fingerprint
    for device in 0:1
        summary=TOML.parsefile(joinpath(target,"gpu_$device/summary.toml"))
        @test summary["run_fingerprint"]==plan.run_fingerprint
        @test summary["completed_blocks"]==1
        @test summary["l_tile"]==plan.options.l_tile
        @test summary["block_plan_source"]=="parameter_planner"
    end
    before=read_pointing_hdf5(joinpath(target,"maps.h5");require_complete=false)
    resumed=plan_pointing_convolution(cfg,inputs;devices=[0,1],device_budget_bytes=2<<30,resume_from=target)
    @test resumed.blocks==plan.blocks && resumed.run_fingerprint==plan.run_fingerprint
    last=convolve_pointing_to_hdf5(cfg,inputs,target;resumed.options...,reclaim_per_band=false)
    @test last["complete"] && last["resumed_blocks"]==2
    after=read_pointing_hdf5(joinpath(target,"maps.h5"));mask=before.committed_pixels
    @test isequal(before.map[mask,:,:],after.map[mask,:,:])
    @test after.hits[mask,:]==before.hits[mask,:]
    @test sum(after.hits)==172800
    for device in 0:1
        @test h5read(joinpath(target,"gpu_$device/maps.h5"),"pixel_blocks")==h5read(joinpath(target,"maps.h5"),"pixel_blocks")
    end
end
