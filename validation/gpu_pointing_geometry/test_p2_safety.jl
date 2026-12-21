using Scanvolver,Falcons,CUDA,Healpix,HDF5,TOML,Test
const EXT=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
config,inputs,output=ARGS;mkpath(output);original=TOML.parsefile(config)
device=parse(Int,get(ENV,"P2_TEST_DEVICE","0"));CUDA.device!(device);CUDA.allowscalar(false)
@testset "explicit common simulation origin" begin
    cfg=deepcopy(original);cfg["scan"]["mode"]="interpolated";cfg["scan"]["delta_time_s"]=60.0
    @test_throws ArgumentError EXT.GPUOnTheFly.observation(cfg,cfg["detector"][1])
    cfg["scan"]["start_time_simulation_s"]=-.37
    for (i,start) in enumerate((.125,35.2))
        d=deepcopy(cfg["detector"][i]);d["start_time_s"]=start;d["duration_s"]=257.
        obs=EXT.GPUOnTheFly.observation(cfg,d)
        plan=EXT.FalconsDeviceAdapter.DevicePlan(obs;max_chunk_samples=512)
        grid=EXT.GPUPointingGeometry.PixelGrid(32)
        try
            @test plan.host.anchor_tsim==-.37
            cpu,_=get_pointings(obs;detector_idx=1,output_coordinate_system=Ecliptic)
            chunk=EXT.GPUPointingGeometry.geometry_chunk(plan,grid,1:257)
            try
                @test Array(chunk.pixel)==[ang2pixRing(Resolution(32),cpu[1,k],cpu[2,k]) for k in 1:257]
                @test maximum(abs.(mod.(Array(chunk.psi).-cpu[3,:].+pi,2pi).-pi))<1e-12
            finally;EXT.GPUPointingGeometry.free_chunk!(chunk);end
        finally;EXT.FalconsDeviceAdapter.close!(plan);EXT.GPUPointingGeometry.close!(grid);end
    end
    cfg["scan"]["start_time_simulation_s"]=NaN
    @test_throws ArgumentError EXT.GPUOnTheFly.observation(cfg,cfg["detector"][1])
    cfg=deepcopy(original);cfg["scan"]["hwp"]="ideal";cfg["hwp"]=Dict("angular_speed_radpsec"=>1.)
    @test_throws ArgumentError EXT.GPUOnTheFly.observation(cfg,cfg["detector"][1])
end
settings=(;device,band_rings=16,coverage_block=32,sky_batch_size=1,device_budget_bytes=2<<30,reclaim_per_band=false)
@testset "partial blocks verified against independent full-scan hits" begin
    positive=joinpath(output,"positive")
    s=convolve_pointing_to_hdf5(original,inputs,positive;settings...,band_limit=1)
    @test !s["complete"]
    h5open(joinpath(positive,"maps.h5")) do f
        @test read(f["prepass_completed"])==UInt8[1,1]
        expected=read(f["prepass_expected_hits"])
        @test vec(sum(expected;dims=1))==[5_184_000,6_048_000]
        @test read(f["block_hits_verified"])[1]==1
        blocks=read(f["pixel_blocks"]);pixels=blocks[1,3]:blocks[1,4]
        @test vec(sum(f["hits"][pixels,:];dims=1))==vec(expected[1,:])
    end
    @test read_pointing_hdf5(joinpath(positive,"maps.h5");require_complete=false).block_hits_verified[1]==1
    missing=joinpath(output,"missing")
    convolve_pointing_to_hdf5(original,inputs,missing;settings...,band_limit=0)
    h5open(joinpath(missing,"coverage_1.h5"),"r+") do f
        # Simulate a selector dropping all samples for the first pixel block.
        f["minimum_pixel"][:]=fill(Int32(12288),length(f["minimum_pixel"]))
        f["maximum_pixel"][:]=fill(Int32(12288),length(f["maximum_pixel"]))
    end
    @test_throws ErrorException convolve_pointing_to_hdf5(original,inputs,missing;settings...,resume=true,block_indices=[1])
    h5open(joinpath(missing,"maps.h5")) do f
        @test only(read(f["run_state"]))==2
        @test !any(==(1),read(f["block_completed"]))
        @test !any(==(1),read(f["block_hits_verified"]))
    end
    damaged=joinpath(output,"unverified.h5");cp(joinpath(positive,"maps.h5"),damaged;follow_symlinks=true)
    h5open(damaged,"r+") do f;f["block_hits_verified"][1]=UInt8(0);end
    @test_throws ArgumentError read_pointing_hdf5(damaged;require_complete=false)
end
