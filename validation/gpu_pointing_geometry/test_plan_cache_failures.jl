using Scanvolver,Falcons,CUDA,HDF5,TOML,Test
config,inputs,root=ARGS;ispath(root) && error("refusing existing output");mkpath(root)
cfg=TOML.parsefile(config);cfg["harmonics"]["nside"]=8;cfg["convolution"]["precision"]="Float32"
cfg["scan"]["hwp"]="ideal";cfg["scan"]["start_time_simulation_s"]=0.0
cfg["hwp"]=Dict("angular_speed_radpsec"=>0.5,"start_angle_rad"=>0.25)
for d in cfg["detector"];d["duration_s"]=86400.0;d["start_time_s"]=0.0;d["beam_index"]=1;end
CUDA.device!(0);CUDA.allowscalar(false)
settings=(;band_rings=8,max_pixels=73,l_tile=4,chunk_capacity=4096,coverage_block=32,
    workspace_limit=16<<20,sky_batch_size=1,device_budget_bytes=1<<30)
@testset "cached owners survive inter-block GC and close on callback errors" begin
    target=joinpath(root,"failed")
    callback=record->begin
        GC.gc(true);CUDA.reclaim()
        record.block==2 && error("expected callback interruption")
    end
    @test_throws ErrorException convolve_pointing_to_hdf5(cfg,inputs,target;settings...,progress_callback=callback)
    @test CUDA.device()==CUDA.CuDevice(0)
    path=joinpath(target,"maps.h5");before=read_pointing_hdf5(path;require_complete=false)
    @test before.run_state==2 && count(==(1),before.block_completed)==2
    resumed=convolve_pointing_to_hdf5(cfg,inputs,target;settings...,resume=true,
        progress_callback=_->begin GC.gc(true);CUDA.reclaim();end)
    @test resumed["complete"] && resumed["resumed_blocks"]==2
    @test resumed["plan_cache"]["builds"]==2
    @test resumed["plan_cache"]["hits"]==2(resumed["planned_blocks"]-2)
    after=read_pointing_hdf5(path);mask=before.committed_pixels
    @test isequal(before.map[mask,:,:],after.map[mask,:,:])
    @test before.hits[mask,:]==after.hits[mask,:]
    @test sum(after.hits)==172800
end
