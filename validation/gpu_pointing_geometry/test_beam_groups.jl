using Scanvolver,Falcons,CUDA,HDF5,TOML,Test
config,inputs,output=ARGS;mkpath(output)
original=TOML.parsefile(config);CUDA.device!(0);CUDA.allowscalar(false)
records=Dict{String,Any}()
@testset "same-beam weighted raw sums preserve detector statistics" begin
 for kind in ("none","ideal"),precision in ("Float64","Float32")
    cfg=deepcopy(original)
    cfg["convolution"]["precision"]=precision
    for d in cfg["detector"];d["beam_index"]=1;end
    cfg["scan"]["hwp"]=kind
    if kind=="ideal"
        cfg["scan"]["start_time_simulation_s"]=0.
        cfg["hwp"]=Dict("angular_speed_radpsec"=>.5,"start_angle_rad"=>.25)
        cfg["detector"][1]["hwp_angle_offset_rad"]=.17;cfg["detector"][2]["hwp_angle_offset_rad"]=-.29
    end
    name=kind*"_"*precision
    a=joinpath(output,name*"_individual");b=joinpath(output,name*"_grouped")
    settings=(;band_rings=16,coverage_block=32,sky_batch_size=2,device_budget_bytes=8<<30,reclaim_per_band=false)
    sa=convolve_pointing_to_hdf5(cfg,inputs,a;settings...,group_beams=false)
    sb=convolve_pointing_to_hdf5(cfg,inputs,b;settings...,group_beams=true)
    x=read_pointing_hdf5(joinpath(a,"maps.h5"));y=read_pointing_hdf5(joinpath(b,"maps.h5"))
    @test sa["complete"] && sb["complete"]
    @test sa["counts"]["operator_builds"]==2sb["counts"]["operator_builds"]
    @test sa["counts"]["generated_samples"]==sb["counts"]["generated_samples"]
    @test sb["counts"]["hit_checks"]==16
    @test all(==(1),y.block_hits_verified)
    @test x.hits==y.hits && x.weight_sum==y.weight_sum
    @test maximum(abs.(x.h2-y.h2))<1e-12 && maximum(abs.(x.h4-y.h4))<1e-12
    @test isfinite.(x.map)==isfinite.(y.map)
    v=isfinite.(x.map);err=maximum(abs.(x.map[v]-y.map[v]))/maximum(abs.(x.map[v]))
    rhs=maximum(abs.(x.weighted_rhs-y.weighted_rhs))/maximum(abs.(x.weighted_rhs))
    @test err<(precision=="Float64" ? 1e-10 : 3e-5)
    @test rhs<(precision=="Float64" ? 1e-12 : 3e-6)
    records[name]=Dict("map_error"=>err,"rhs_error"=>rhs,"individual_seconds"=>sa["wall_seconds"],"grouped_seconds"=>sb["wall_seconds"],"counts"=>sb["counts"])
 end
end
open(io->TOML.print(io,records;sorted=true),joinpath(output,"summary.toml"),"w")
