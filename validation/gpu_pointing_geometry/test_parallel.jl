using Scanvolver,Falcons,CUDA,HDF5,TOML,Test
config,inputs,output=ARGS;mkpath(output);cfg=TOML.parsefile(config)
settings=(;band_rings=16,coverage_block=32,sky_batch_size=1,device_budget_bytes=2<<30,reclaim_per_band=false)
@testset "multi-process GPU pixel partitions and verified merge" begin
    single=joinpath(output,"single");parallel=joinpath(output,"parallel")
    a=convolve_pointing_to_hdf5(cfg,inputs,single;settings...)
    b=convolve_pointing_to_hdf5(cfg,inputs,parallel;devices=[0,1],settings...)
    @test a["complete"] && b["complete"]
    @test b["devices"]==[0,1]
    @test b["counts"]["selected_hits"]==11_232_000
    x=read_pointing_hdf5(joinpath(single,"maps.h5"));y=read_pointing_hdf5(joinpath(parallel,"maps.h5"))
    @test x.fingerprint==y.fingerprint
    @test isfinite.(x.map)==isfinite.(y.map)
    valid=isfinite.(x.map)
    @test maximum(abs.(x.map[valid]-y.map[valid]))/maximum(abs.(x.map[valid]))<1e-12
    @test x.hits==y.hits
    @test x.weight_sum==y.weight_sum
    @test maximum(abs.(x.h2-y.h2))<1e-12
    @test maximum(abs.(x.h4-y.h4))<1e-12
    @test maximum(abs.(x.weighted_rhs-y.weighted_rhs))/maximum(abs.(x.weighted_rhs))<1e-12
    shards=[joinpath(parallel,"gpu_0"),joinpath(parallel,"gpu_1")]
    @test count(==(1),h5read(joinpath(shards[1],"maps.h5"),"block_completed"))==4
    @test count(==(1),h5read(joinpath(shards[2],"maps.h5"),"block_completed"))==4
    @test_throws ArgumentError merge_pointing_hdf5(shards[1:1],joinpath(output,"missing"))
    @test_throws ArgumentError merge_pointing_hdf5([shards[1],shards[1]],joinpath(output,"duplicate_path"))
    dup=joinpath(output,"overlapping.h5");cp(joinpath(shards[1],"maps.h5"),dup;follow_symlinks=true)
    @test_throws ArgumentError merge_pointing_hdf5([shards[1],dup],joinpath(output,"overlap"))
    @test !ispath(joinpath(output,"overlap/maps.h5"))
    wrong=deepcopy(cfg);wrong["detector"][1]["weight"]+=1
    bad=joinpath(output,"different_input")
    convolve_pointing_to_hdf5(wrong,inputs,bad;settings...,band_limit=1)
    @test_throws ArgumentError merge_pointing_hdf5([shards[1],bad],joinpath(output,"mismatch"))
    again=convolve_pointing_to_hdf5(cfg,inputs,parallel;devices=[0,1],settings...,resume=true)
    @test again["complete"] && again["resumed_blocks"]==8
    @test read_pointing_hdf5(joinpath(parallel,"maps.h5")).hits==x.hits
end
println("Disjoint device workers, exact block merge, negative cases and resume passed")
