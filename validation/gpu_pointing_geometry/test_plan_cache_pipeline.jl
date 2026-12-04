using Scanvolver,Falcons,CUDA,HDF5,TOML,Test
config,inputs,root=ARGS;ispath(root) && error("refusing existing output");mkpath(root)
template=TOML.parsefile(config);records=Dict{String,Any}()
CUDA.device!(0);CUDA.allowscalar(false)
@testset "run-local plan reuse preserves maps, prepass and restart" begin
    for kind in ("none","ideal","fourier")
        cfg=deepcopy(template);cfg["harmonics"]["nside"]=8;cfg["convolution"]["precision"]="Float32"
        cfg["scan"]["hwp"]=kind;cfg["scan"]["start_time_simulation_s"]=0.0
        cfg["hwp"]=Dict{String,Any}("angular_speed_radpsec"=>0.5,"start_angle_rad"=>0.25)
        if kind=="fourier"
            cfg["hwp"]["mueller_0f"]=[[.92,.012,.005,0],[.006,.02,.01,0],[.002,.01,-.02,0],[0,0,0,.1]]
            cfg["hwp"]["mueller_2f"]=Dict("amplitude"=>[[.003,.002,0,0],[.001,.002,0,0],[0,0,.001,0],[0,0,0,0]],
                "phase"=>[[.2,.3,0,0],[.4,.5,0,0],[0,0,.6,0],[0,0,0,0]])
        end
        for d in cfg["detector"];d["duration_s"]=86400.0;d["start_time_s"]=0.0;d["beam_index"]=1;end
        settings=(;band_rings=8,max_pixels=73,l_tile=4,chunk_capacity=4096,coverage_block=32,
            sky_batch_size=1,workspace_limit=16<<20,device_budget_bytes=1<<30,reclaim_per_band=false)
        zero=joinpath(root,kind*"_zero");cached=joinpath(root,kind*"_cached")
        a=convolve_pointing_to_hdf5(cfg,inputs,zero;settings...,plan_cache_budget=0)
        b=convolve_pointing_to_hdf5(cfg,inputs,cached;settings...)
        @test a["complete"] && b["complete"]
        @test a["run_fingerprint"]==b["run_fingerprint"]
        @test b["plan_cache"]["builds"]==2 && b["plan_cache"]["hits"]==2b["planned_blocks"]
        @test a["plan_cache"]["builds"]==2(a["planned_blocks"]+1) && a["plan_cache"]["hits"]==0
        @test a["counts"]==b["counts"]
        x=read_pointing_hdf5(joinpath(zero,"maps.h5"));y=read_pointing_hdf5(joinpath(cached,"maps.h5"))
        @test x.hits==y.hits && x.weight_sum==y.weight_sum && isfinite.(x.map)==isfinite.(y.map)
        v=isfinite.(x.map);@test any(v)
        err=maximum(abs.(x.map[v]-y.map[v]))/maximum(abs.(x.map[v]));@test err<3e-5
        partial=joinpath(root,kind*"_partial")
        first=convolve_pointing_to_hdf5(cfg,inputs,partial;settings...,band_limit=2)
        before=read_pointing_hdf5(joinpath(partial,"maps.h5");require_complete=false)
        last=convolve_pointing_to_hdf5(cfg,inputs,partial;settings...,resume=true,plan_cache_budget=0)
        @test !first["complete"] && last["complete"] && last["resumed_blocks"]==2
        @test last["run_fingerprint"]==first["run_fingerprint"]==b["run_fingerprint"]
        after=read_pointing_hdf5(joinpath(partial,"maps.h5"));mask=before.committed_pixels
        @test isequal(before.map[mask,:,:],after.map[mask,:,:]) && before.hits[mask,:]==after.hits[mask,:]
        records[kind]=Dict("cached"=>b,"uncached"=>a,"resumed"=>last,"map_error"=>err)
    end
end
open(joinpath(root,"metrics.toml"),"w") do io;TOML.print(io,records;sorted=true);end
