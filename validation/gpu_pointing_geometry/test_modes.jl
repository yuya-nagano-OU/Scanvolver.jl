using CUDA,Falcons,Scanvolver,HDF5,TOML,Test,LinearAlgebra
include("falcons_adapter.jl");include("gpu_geometry.jl");include("gpu_moments.jl");include("gpu_blocks.jl");include("on_the_fly.jl");include("reference_buffer.jl")
include("frame_fixture.jl")
using .FalconsDeviceAdapter,.GPUPointingGeometry,.GPUTimeBlocks,.GPUOnTheFly,.BufferReference
config,inputs,output=ARGS;mkpath(output)
cfg=TOML.parsefile(config);CUDA.device!(0);CUDA.allowscalar(false)
metrics=Dict{String,Any}()
@testset "interpolated and Galactic full-map compatibility" begin
    for (mode,frame) in (("exact","Galactic"),("interpolated","Ecliptic"),("interpolated","Galactic"))
        case=deepcopy(cfg);case["scan"]["mode"]=mode;case["scan"]["delta_time_s"]=60.0
        case["scan"]["start_time_simulation_s"]=0.0
        case["scan"]["output_coordinates"]=case["harmonics"]["coordinates"]=frame
        for d in case["detector"];d["start_time_s"]+=0.125;end
        name=mode*"_"*frame
        case_inputs=frame_fixture(inputs,output,frame)
        ref=buffer_reference(case,case_inputs,joinpath(output,name*"_reference.h5"))
        summary=convolve_case(case,case_inputs,joinpath(output,name);band_rings=16,coverage_block=32,sky_batch_size=1,reclaim_per_band=false)
        target=joinpath(output,name,"maps.h5")
        err=Dict{String,Float64}()
        for key in ("map","weighted_rhs","hits","weight_sum","h2","h4","inverse_condition")
            a,b=h5read(target,key),h5read(ref,key)
            @test isfinite.(a)==isfinite.(b)
            valid=isfinite.(b)
            delta=maximum(abs.(a[valid]-b[valid]))
            err[key]=delta/max(maximum(abs.(b[valid])),1.0)
            @test err[key]<(key in ("hits","weight_sum") ? eps() : 1e-10)
        end
        @test summary["counts"]["selected_hits"]==11_232_000
        metrics[name]=Dict("errors"=>err,"wall_seconds"=>summary["wall_seconds"])
        if mode=="interpolated"
            obs=observation(case,case["detector"][1]);coords=frame=="Galactic" ? Galactic : Ecliptic
            dp=DevicePlan(obs;coordinates=coords,max_chunk_samples=8192);grid=PixelGrid(32)
            try
                @test FalconsDeviceAdapter.device_analytic_interpolation(dp)
                @test device_block(data->data isa FalconsDeviceAdapter.AnalyticInterpolation,dp,1:64,1)
                table=build_coverage(dp,grid,32)
                different=deepcopy(case);different["scan"]["delta_time_s"]=61.0
                other=DevicePlan(observation(different,different["detector"][1]);coordinates=coords,max_chunk_samples=8192)
                try;@test_throws ArgumentError selected_blocks(table,other,grid,1:100)
                finally;close!(other);end
            finally;close!(dp);close!(grid);end
        end
    end
end
open(joinpath(output,"modes_summary.toml"),"w") do io;TOML.print(io,metrics);end
