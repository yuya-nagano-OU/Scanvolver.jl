using Scanvolver,Falcons,CUDA,TOML,Test,Pkg
const Ext=Base.get_extension(Scanvolver,:ScanvolverFalconsExt)
using .Ext.FalconsDeviceAdapter,.Ext.GPUPointingGeometry
config,root=ARGS;ispath(root) && error("refusing existing output");mkpath(root)
template=TOML.parsefile(config);CUDA.device!(0);CUDA.allowscalar(false)
@testset "bounded per-run plans preserve exact geometry and ownership" begin
    for interpolated in (false,true)
        cfg=deepcopy(template)
        cfg["scan"]["mode"]=interpolated ? "interpolated" : "exact"
        cfg["scan"]["hwp"]=interpolated ? "ideal" : "none"
        cfg["scan"]["start_time_simulation_s"]=0.0;cfg["scan"]["delta_time_s"]=60.0
        cfg["hwp"]=Dict("angular_speed_radpsec"=>0.5,"start_angle_rad"=>0.27)
        coords=interpolated ? Galactic : Ecliptic
        cfg["scan"]["output_coordinates"]=cfg["harmonics"]["coordinates"]=interpolated ? "Galactic" : "Ecliptic"
        for d in cfg["detector"];d["duration_s"]=600.0;d["start_time_s"]=0.0;end
        observations=[Ext.GPUOnTheFly.observation(cfg,d) for d in cfg["detector"]]
        grid=PixelGrid(32);plain=DevicePlan(first(observations);coordinates=coords,max_chunk_samples=256)
        cache=DevicePlanCache(observations;coordinates=coords,max_chunk_samples=256)
        held=Any[]
        function host_geometry(plan)
            chunk=geometry_chunk(plan,grid,1:256)
            try;Dict(k=>Array(v) for (k,v) in pairs(chunk))
            finally;free_chunk!(chunk);end
        end
        try
            reference=host_geometry(plain)
            result=with_device_plan(cache,1) do plan
                push!(held,plan);GC.gc(true);host_geometry(plan)
            end
            @test result==reference
            @test with_device_plan(p->host_geometry(p),cache,1)==reference
            charge=cache.bytes
            with_device_plan(cache,2) do plan;push!(held,plan);@test !plan.closed;end
            @test cache.builds==2 && cache.hits==1 && cache.requests==3
            @test cache.peak_bytes<=cache.budget && cache.gpu_bytes>0
            @test plan_cache_summary(cache)["full_environment_validations"]==1
            @test_throws ErrorException with_device_plan(p->error("expected callback failure"),cache,1)
            @test !first(held).closed
            @test with_device_plan(p->host_geometry(p),cache,1)==reference
            small=DevicePlanCache(observations;coordinates=coords,max_chunk_samples=256,budget=charge)
            transient=Any[]
            try
                with_device_plan(_->nothing,small,1)
                for _ in 1:2;with_device_plan(p->push!(transient,p),small,2);end
                with_device_plan(_->nothing,small,1)
                @test collect(keys(small.values))==[1]
                @test small.builds==3 && small.hits==1 && small.transient_builds==2
                @test all(p->p.closed && isempty(p.owned),transient)
                @test small.peak_bytes<=charge
            finally;close!(small);end
            zero=DevicePlanCache(observations;coordinates=coords,max_chunk_samples=256,budget=0)
            transient=Any[]
            try
                for _ in 1:3;with_device_plan(p->push!(transient,p),zero,1);end
                @test zero.builds==3 && zero.hits==0 && zero.bytes==0
                @test all(p->p.closed && isempty(p.owned),transient)
            finally;close!(zero);end
            if length(CUDA.devices())>1
                CUDA.device!(1)
                @test_throws ArgumentError with_device_plan(_->nothing,cache,1)
            end
        finally
            close!(cache);close!(plain);close!(grid)
        end
        @test cache.closed && cache.bytes==0 && isempty(cache.values)
        @test all(p->p.closed && isempty(p.owned),held)
        close!(cache)
        @test_throws ArgumentError with_device_plan(_->nothing,cache,1)
        CUDA.device!(0)
    end
end

@testset "environment changes are rejected without a second parse" begin
    original=Base.active_project();env=joinpath(root,"environment");mkpath(env)
    for name in ("Project.toml","Manifest.toml");cp(joinpath(dirname(original),name),joinpath(env,name);follow_symlinks=true);end
    cfg=deepcopy(template);obs=[Ext.GPUOnTheFly.observation(cfg,first(cfg["detector"]))]
    cache=nothing
    try
        Pkg.activate(env);Pkg.develop(path=pkgdir(Scanvolver));Pkg.instantiate()
        cache=DevicePlanCache(obs)
        with_device_plan(_->nothing,cache,1)
        Pkg.activate(dirname(original))
        @test_throws ArgumentError with_device_plan(_->nothing,cache,1)
        Pkg.activate(env)
        with_device_plan(_->nothing,cache,1)
        @test cache.builds==1 && cache.hits==1
        manifest=joinpath(env,"Manifest.toml");data=TOML.parsefile(manifest)
        data["deps"]["Falcons"][1]["repo-rev"]=repeat("0",40)
        open(io->TOML.print(io,data;sorted=true),manifest,"w")
        @test_throws ArgumentError with_device_plan(_->nothing,cache,1)
        @test_throws ErrorException DevicePlanCache(obs)
        @test_throws ErrorException DevicePlan(first(obs))
    finally
        cache===nothing || close!(cache)
        Pkg.activate(dirname(original))
    end
end
@testset "memory plan reserves the complete cache budget" begin
    cp=ConvolutionParams(nside_output=32,lstart=0,lstop=64,lmax=64,numofsky=2,numofbeam=1,bnmax=4,κ=8)
    mp=automatic_scan_plan(cp;beta_order=8,precision=Float32)
    a=Ext.GPUWorkPlanning.payload_estimate(cp,mp,73;plan_cache_budget=0)
    b=Ext.GPUWorkPlanning.payload_estimate(cp,mp,73;plan_cache_budget=8<<20)
    @test b.total-a.total==8<<20 && b.fixed-a.fixed==8<<20
    @test b.plan_cache==8<<20
    @test_throws ArgumentError Ext.GPUWorkPlanning.payload_estimate(cp,mp,73;plan_cache_budget=-1)
end
