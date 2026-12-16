using Scanvolver,Falcons,CUDA,HDF5,TOML,Test,LinearAlgebra
include("reference_buffer.jl")
include("frame_fixture.jl")
using .BufferReference
config,inputs,output=ARGS[1:3];verify_existing=length(ARGS)==4 && ARGS[4]=="verify-existing";mkpath(output)
original=TOML.parsefile(config);metrics=Dict{String,Any}()
@testset "HWP GPU generation and detector combination" begin
    for kind in ("ideal","mueller","fourier")
        cfg=deepcopy(original);cfg["scan"]["hwp"]=kind;cfg["scan"]["start_time_simulation_s"]=0.0
        cfg["hwp"]=Dict{String,Any}("angular_speed_radpsec"=>2pi*.63,"start_angle_rad"=>.27)
        cfg["detector"][1]["hwp_angle_offset_rad"]=.13
        cfg["detector"][2]["hwp_angle_offset_rad"]=-.24
        if kind=="mueller"
            cfg["hwp"]["mueller"]=[[.91,.01,.003,0],[.01,.78,.02,0],[.004,.02,-.72,0],[0,0,0,-.8]]
        elseif kind=="fourier"
            cfg["scan"]["mode"]="interpolated";cfg["scan"]["delta_time_s"]=60.0
            cfg["scan"]["output_coordinates"]=cfg["harmonics"]["coordinates"]="Galactic"
            cfg["hwp"]["mueller_0f"]=[[.92,.012,.005,0],[.006,.02,.01,0],[.002,.01,-.02,0],[0,0,0,.1]]
            amplitude=[[0,.004,.003,0],[.005,.72,.02,0],[.003,.02,.72,0],[0,0,0,0]]
            cfg["hwp"]["mueller_4f"]=Dict("amplitude"=>amplitude,"phase"=>[[.2,.1,-.3,0],[.4,0,pi/2,0],[.3,pi/2,pi,0],[0,0,0,0]])
            cfg["hwp"]["mueller_2f"]=Dict("amplitude"=>[[.003,.002,0,0],[.001,.002,0,0],[0,0,.001,0],[0,0,0,0]],"phase"=>[[.2,.3,0,0],[.4,.5,0,0],[0,0,.6,0],[0,0,0,0]])
        end
        case_inputs=frame_fixture(inputs,output,cfg["scan"]["output_coordinates"])
        ref=joinpath(output,kind*"_reference.h5")
        dir=joinpath(output,kind)
        if verify_existing
            summary=TOML.parsefile(joinpath(dir,"summary.toml"))
        else
            buffer_reference(cfg,case_inputs,ref)
            summary=convolve_pointing_to_hdf5(cfg,case_inputs,dir;band_rings=16,coverage_block=32,sky_batch_size=1,reclaim_per_band=false)
        end
        actual=read_pointing_hdf5(joinpath(dir,"maps.h5"));errors=Dict{String,Any}()
        for key in (:map,:weighted_rhs,:hits,:weight_sum,:h2,:h4,:inverse_condition)
            a,b=getproperty(actual,key),h5read(ref,String(key))
            @test isfinite.(a)==isfinite.(b)
            valid=isfinite.(b);err=maximum(abs.(a[valid]-b[valid]))/max(maximum(abs.(b[valid])),1)
            @test err<(key in (:hits,:weight_sum) ? eps() : 1e-10)
            errors[String(key)]=err
        end
        @test summary["complete"] && summary["hwp_enabled"]
        @test summary["counts"]["selected_hits"]==11_232_000
        h5open(joinpath(dir,"maps.h5")) do f
            @test read(HDF5.attributes(f)["hwp_angle_frame"])=="beam focal plane"
            @test haskey(f,"hwp_fourier_modes")
            @test TOML.parse(read(HDF5.attributes(f)["provenance_toml"]))["config"]==cfg
        end
        metrics[kind]=Dict("errors"=>errors,"wall_seconds"=>summary["wall_seconds"],"counts"=>summary["counts"])
    end
end
open(joinpath(output,"hwp_summary.toml"),"w") do io;TOML.print(io,metrics);end
