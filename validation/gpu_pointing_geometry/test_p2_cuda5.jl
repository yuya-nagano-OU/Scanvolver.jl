using Scanvolver,Falcons,CUDA,HDF5,TOML,Test
config,inputs,reference,output=ARGS;original=TOML.parsefile(config);mkpath(output)
CUDA.device!(0);CUDA.allowscalar(false)
@testset "CUDA5 grouped HWP maps and independent hit checks" begin
 for precision in ("Float64","Float32")
    cfg=deepcopy(original);cfg["convolution"]["precision"]=precision
    cfg["scan"]["hwp"]="ideal";cfg["scan"]["start_time_simulation_s"]=0.
    cfg["hwp"]=Dict("angular_speed_radpsec"=>.5,"start_angle_rad"=>.25)
    for d in cfg["detector"];d["beam_index"]=1;end
    cfg["detector"][1]["hwp_angle_offset_rad"]=.17;cfg["detector"][2]["hwp_angle_offset_rad"]=-.29
    dir=joinpath(output,precision)
    s=convolve_pointing_to_hdf5(cfg,inputs,dir;band_rings=16,coverage_block=32,sky_batch_size=2,device_budget_bytes=8<<30,reclaim_per_band=false)
    x=read_pointing_hdf5(joinpath(dir,"maps.h5"));y=read_pointing_hdf5(joinpath(reference,"ideal_$(precision)_grouped/maps.h5"))
    @test s["complete"] && all(==(1),x.block_hits_verified)
    @test s["counts"]["hit_checks"]==16 && s["counts"]["operator_builds"]==216
    @test x.hits==y.hits && x.weight_sum==y.weight_sum
    @test isfinite.(x.map)==isfinite.(y.map)
    v=isfinite.(y.map)
    @test maximum(abs.(x.map[v]-y.map[v]))/maximum(abs.(y.map[v]))<(precision=="Float64" ? 1e-10 : 3e-5)
 end
end
