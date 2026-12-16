using Scanvolver,Falcons,CUDA,HDF5,TOML,Test
config,inputs,output=ARGS;mkpath(output);cfg=TOML.parsefile(config)
settings=(;band_rings=16,coverage_block=32,sky_batch_size=1,device_budget_bytes=2<<30,reclaim_per_band=false)
fresh=joinpath(output,"fresh");failed=joinpath(output,"failed");partial=joinpath(output,"partial")
@testset "transactional pixel checkpoints and bounded reader" begin
    full=convolve_pointing_to_hdf5(cfg,inputs,fresh;settings...)
    @test full["complete"]
    expected=read_pointing_hdf5(joinpath(fresh,"maps.h5"))
    @test all(expected.committed_pixels)
    @test expected.run_state==1
    seen=Ref(0)
    callback=record->begin
        seen[]+=1
        seen[]==2 && error("expected checkpoint interruption")
    end
    CUDA.device!(1)
    @test_throws ErrorException convolve_pointing_to_hdf5(cfg,inputs,failed;settings...,progress_callback=callback)
    @test CUDA.device()==CUDA.CuDevice(1)
    path=joinpath(failed,"maps.h5")
    @test only(h5read(path,"run_state"))==2
    @test count(==(1),h5read(path,"block_completed"))==2
    @test_throws ArgumentError read_pointing_hdf5(path)
    subset=read_pointing_hdf5(path;pixels=1:1024,skies=2:2,require_complete=false)
    @test size(subset.map)==(1024,3,1)
    @test_throws ArgumentError read_pointing_hdf5(path;pixels=0:10,require_complete=false)
    @test_throws ArgumentError read_pointing_hdf5(path;pixels=[1,3],require_complete=false)
    # A stale finite value in an uncommitted block must never escape the reader.
    h5open(path,"r+") do f
        f["map"][12288:12288,:,:]=fill(7.0,1,3,2)
    end
    uncommitted=read_pointing_hdf5(path;pixels=12288:12288,require_complete=false)
    @test !any(uncommitted.committed_pixels)
    @test all(isnan,uncommitted.map)
    wrong=deepcopy(cfg);wrong["detector"][1]["weight"]+=1
    @test_throws ArgumentError convolve_pointing_to_hdf5(wrong,inputs,failed;settings...,resume=true)
    @test only(h5read(path,"run_state"))==2
    @test_throws ArgumentError convolve_pointing_to_hdf5(cfg,inputs,failed;settings...,band_limit=1)
    @test_throws ArgumentError convolve_pointing_to_hdf5(cfg,inputs,failed;band_rings=16,coverage_block=64,sky_batch_size=1,device_budget_bytes=2<<30,resume=true)
    changed=joinpath(output,"changed_input");mkdir(changed)
    a=h5read(joinpath(inputs,"sky_alm.h5"),"alm_teb");a[3,1,1]+=1e-9
    h5write(joinpath(changed,"sky_alm.h5"),"alm_teb",a)
    cp(joinpath(inputs,"beam_alm.h5"),joinpath(changed,"beam_alm.h5");follow_symlinks=true)
    @test_throws ArgumentError convolve_pointing_to_hdf5(cfg,changed,failed;settings...,resume=true)
    resumed=convolve_pointing_to_hdf5(cfg,inputs,failed;settings...,resume=true)
    @test resumed["complete"] && resumed["resumed_blocks"]==2
    @test resumed["counts"]["prepass_samples"]==0
    @test resumed["counts"]["selected_hits"]==11_232_000
    actual=read_pointing_hdf5(path)
    @test isfinite.(actual.map)==isfinite.(expected.map)
    valid=isfinite.(expected.map)
    @test maximum(abs.(actual.map[valid]-expected.map[valid]))/maximum(abs.(expected.map[valid]))<1e-12
    @test actual.hits==expected.hits
    @test maximum(abs.(actual.weighted_rhs-expected.weighted_rhs))/maximum(abs.(expected.weighted_rhs))<1e-12
    first=convolve_pointing_to_hdf5(cfg,inputs,partial;settings...,band_limit=1)
    @test !first["complete"]
    @test only(h5read(joinpath(partial,"maps.h5"),"run_state"))==3
    last=convolve_pointing_to_hdf5(cfg,inputs,partial;settings...,resume=true)
    @test last["complete"] && last["resumed_blocks"]==1
    @test last["run_fingerprint"]==full["run_fingerprint"]
end
println("Checkpoint interruption, mismatch rejection, resume and reader checks passed")
