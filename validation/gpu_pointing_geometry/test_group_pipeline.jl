using Scanvolver,Falcons,CUDA,HDF5,TOML,Test
config,inputs,output=ARGS
template=TOML.parsefile(config);CUDA.device!(0);CUDA.allowscalar(false)
settings=(;band_rings=16,coverage_block=32,sky_batch_size=1,device_budget_bytes=2<<30,reclaim_per_band=false)
records=Dict{String,Any}()

function fixture(kind)
    cfg=deepcopy(template)
    cfg["convolution"]["precision"]="Float32"
    cfg["scan"]["hwp"]=kind;cfg["scan"]["start_time_simulation_s"]=0.0
    for (i,d) in enumerate(cfg["detector"])
        d["duration_s"]=86400.0;d["beam_index"]=1
        d["hwp_angle_offset_rad"]=isodd(i) ? 0.17 : -0.29
    end
    cfg["hwp"]=Dict{String,Any}("angular_speed_radpsec"=>0.5,"start_angle_rad"=>0.25)
    if kind=="mueller"
        cfg["hwp"]["mueller"]=[[.91,.01,.003,0],[.01,.78,.02,0],[.004,.02,-.72,0],[0,0,0,-.8]]
    elseif kind=="fourier"
        cfg["hwp"]["mueller_0f"]=[[.92,.012,.005,0],[.006,.02,.01,0],[.002,.01,-.02,0],[0,0,0,.1]]
        cfg["hwp"]["mueller_4f"]=Dict("amplitude"=>[[0,.004,.003,0],[.005,.72,.02,0],[.003,.02,.72,0],[0,0,0,0]],
            "phase"=>[[.2,.1,-.3,0],[.4,0,pi/2,0],[.3,pi/2,pi,0],[0,0,0,0]])
        cfg["hwp"]["mueller_2f"]=Dict("amplitude"=>[[.003,.002,0,0],[.001,.002,0,0],[0,0,.001,0],[0,0,0,0]],
            "phase"=>[[.2,.3,0,0],[.4,.5,0,0],[0,0,.6,0],[0,0,0,0]])
    end
    cfg
end

@testset "Float64 group accumulation retains Float32 operators and all HWP modes" begin
    for kind in ("none","ideal","mueller","fourier")
        cfg=fixture(kind)
        a=joinpath(output,kind*"_individual");b=joinpath(output,kind*"_grouped")
        sa=convolve_pointing_to_hdf5(cfg,inputs,a;settings...,group_beams=false)
        sb=convolve_pointing_to_hdf5(cfg,inputs,b;settings...,group_beams=true)
        x=read_pointing_hdf5(joinpath(a,"maps.h5"));y=read_pointing_hdf5(joinpath(b,"maps.h5"))
        @test sa["complete"] && sb["complete"]
        @test sb["group_moment_precision"]=="Float64" && sb["precision"]=="Float32"
        @test sa["group_moment_precision"]=="none"
        # Wide HWP group buffers can require more pixel blocks at this 2 GiB
        # budget. Grouping halves builds per block, not necessarily per run.
        @test sa["counts"]["operator_builds"]*sb["planned_blocks"]==
              2sb["counts"]["operator_builds"]*sa["planned_blocks"]
        @test isfinite.(x.map)==isfinite.(y.map)
        @test x.hits==y.hits && x.weight_sum==y.weight_sum
        @test maximum(abs.(x.h2-y.h2))<1e-12 && maximum(abs.(x.h4-y.h4))<1e-12
        v=isfinite.(x.map);@test any(v)
        error=maximum(abs.(x.map[v]-y.map[v]))/maximum(abs.(x.map[v]))
        @test error<3e-5
        h5open(joinpath(b,"maps.h5")) do f
            @test read(HDF5.attributes(f)["group_moment_precision"])=="Float64"
            p=TOML.parse(read(HDF5.attributes(f)["provenance_toml"]))
            @test p["settings"]["group_moment_accumulation"]=="Float64.v1"
        end
        records[kind]=Dict("map_error"=>error,"groups"=>sb["detector_groups"],"precision"=>sb["group_moment_precision"])
        if kind=="none"
            partial=joinpath(output,"resume")
            first=convolve_pointing_to_hdf5(cfg,inputs,partial;settings...,band_limit=1)
            @test !first["complete"]
            last=convolve_pointing_to_hdf5(cfg,inputs,partial;settings...,resume=true)
            @test last["complete"] && last["resumed_blocks"]==1
            @test last["run_fingerprint"]==sb["run_fingerprint"]
            z=read_pointing_hdf5(joinpath(partial,"maps.h5"))
            @test isfinite.(z.map)==isfinite.(y.map) && z.hits==y.hits
            @test maximum(abs.(z.map[v]-y.map[v]))/maximum(abs.(y.map[v]))<3e-5
        end
    end
end
open(io->TOML.print(io,records;sorted=true),joinpath(output,"checks.toml"),"w")
