using Scanvolver,Falcons,CUDA,HDF5,TOML,SHA,Test
config,inputs,root=ARGS;ispath(root) && error("refusing existing output");mkpath(root)
template=TOML.parsefile(config);CUDA.allowscalar(false)
hashfile(p)=bytes2hex(sha256(read(p)))
snapshots(folder)=Dict(relpath(joinpath(base,f),folder)=>hashfile(joinpath(base,f)) for (base,_,files) in walkdir(folder) for f in files)
initial_inputs=snapshots(inputs);records=Dict{String,Any}()
function fixture(kind,precision)
    cfg=deepcopy(template);cfg["harmonics"]["nside"]=8;cfg["convolution"]["precision"]=precision
    cfg["scan"]["hwp"]=kind;cfg["scan"]["start_time_simulation_s"]=0.0
    for d in cfg["detector"];d["duration_s"]=86400.0;d["start_time_s"]=0.0;d["beam_index"]=1;end
    cfg["hwp"]=Dict{String,Any}("angular_speed_radpsec"=>0.5,"start_angle_rad"=>0.25)
    if kind=="fourier"
        cfg["hwp"]["mueller_0f"]=[[.92,.012,.005,0],[.006,.02,.01,0],[.002,.01,-.02,0],[0,0,0,.1]]
        cfg["hwp"]["mueller_4f"]=Dict("amplitude"=>[[0,.004,.003,0],[.005,.72,.02,0],[.003,.02,.72,0],[0,0,0,0]],
            "phase"=>[[.2,.1,-.3,0],[.4,0,pi/2,0],[.3,pi/2,pi,0],[0,0,0,0]])
        cfg["hwp"]["mueller_2f"]=Dict("amplitude"=>[[.003,.002,0,0],[.001,.002,0,0],[0,0,.001,0],[0,0,0,0]],
            "phase"=>[[.2,.3,0,0],[.4,.5,0,0],[0,0,.6,0],[0,0,0,0]])
    end
    cfg
end
const controls=(;device_budget_bytes=1<<30,max_pixels=73,max_l_tile=16,max_sky_batch_size=2,
                 max_chunk_capacity=4096,max_band_rings=8,coverage_block=32)
@testset "automatic options, fixed execution and read-only resume planning" begin
    for (kind,precision) in (("none","Float64"),("none","Float32"),("ideal","Float64"),("fourier","Float32"))
        cfg=fixture(kind,precision);original=deepcopy(cfg);key=kind*"_"*precision
        caller=length(CUDA.devices())>1 ? 1 : 0;CUDA.device!(caller)
        before=snapshots(root)
        plan=plan_pointing_convolution(cfg,inputs;controls...)
        @test CUDA.device()==CUDA.CuDevice(caller)
        @test cfg==original && snapshots(root)==before && snapshots(inputs)==initial_inputs
        @test plan.metadata["estimated_peak_bytes"]<=plan.metadata["device_budget_bytes"]==1<<30
        @test plan.metadata["timing_measurements_used"]==false
        @test plan.metadata["planning_search"]["feasible_candidates"]>0
        @test plan.options.l_tile<=16 && plan.options.sky_batch_size<=2 && plan.options.chunk_capacity<=4096
        @test plan.options.max_pixels==73 && length(plan.blocks)>2
        @test !isempty(sprint(io->TOML.print(io,plan.metadata)))
        @test plan.metadata["group_moment_precision"]=="Float64"
        target=joinpath(root,key);path=joinpath(target,"maps.h5")
        partial=convolve_pointing_to_hdf5(cfg,inputs,target;plan.options...,band_limit=2,reclaim_per_band=false)
        @test !partial["complete"] && partial["completed_blocks"]==2
        @test partial["run_fingerprint"]==plan.run_fingerprint
        @test partial["block_plan_source"]=="parameter_planner"
        layout=h5read(path,"pixel_blocks");prefix=read_pointing_hdf5(path;require_complete=false)
        before=snapshots(target)
        @test_throws ArgumentError convolve_pointing_to_hdf5(cfg,inputs,target;plan.options...,resume=true,device_budget_bytes=1)
        @test snapshots(target)==before
        wrong=deepcopy(cfg);wrong["detector"][1]["weight"]+=1
        @test_throws ArgumentError plan_pointing_convolution(wrong,inputs;resume_from=target,device_budget_bytes=2<<30)
        @test_throws ArgumentError convolve_pointing_to_hdf5(wrong,inputs,target;plan.options...,resume=true)
        @test snapshots(target)==before
        @test_throws ArgumentError plan_pointing_convolution(cfg,inputs;resume_from=target,coverage_block=64)
        @test snapshots(target)==before
        tampered=deepcopy(plan.options.execution_plan);tampered["run_fingerprint"]=repeat("0",64)
        @test_throws ArgumentError convolve_pointing_to_hdf5(cfg,inputs,target;plan.options...,resume=true,execution_plan=tampered)
        @test snapshots(target)==before
        broken=deepcopy(plan.options.execution_plan);broken["blocks"][1][3]+=1
        @test_throws ArgumentError convolve_pointing_to_hdf5(cfg,inputs,target;plan.options...,resume=true,execution_plan=broken)
        @test snapshots(target)==before
        resumed_plan=plan_pointing_convolution(cfg,inputs;resume_from=target,device_budget_bytes=2<<30,max_l_tile=1,max_chunk_capacity=1)
        @test snapshots(target)==before
        @test resumed_plan.blocks==plan.blocks && resumed_plan.run_fingerprint==plan.run_fingerprint
        @test resumed_plan.options.l_tile==plan.options.l_tile && resumed_plan.options.chunk_capacity==plan.options.chunk_capacity
        @test resumed_plan.metadata["planning_search"]["feasible_candidates"]==0
        final=convolve_pointing_to_hdf5(cfg,inputs,target;resumed_plan.options...,reclaim_per_band=false)
        @test final["complete"] && final["resumed_blocks"]==2
        @test final["run_fingerprint"]==plan.run_fingerprint && h5read(path,"pixel_blocks")==layout
        actual=read_pointing_hdf5(path);mask=prefix.committed_pixels
        @test isequal(actual.map[mask,:,:],prefix.map[mask,:,:]) && actual.hits[mask,:]==prefix.hits[mask,:]
        reference=joinpath(root,key*"_manual")
        manual=convolve_pointing_to_hdf5(cfg,inputs,reference;band_rings=8,max_pixels=73,l_tile=4,chunk_capacity=4096,
            coverage_block=32,workspace_limit=64<<20,sky_batch_size=1,device_budget_bytes=1<<30,reclaim_per_band=false)
        expected=read_pointing_hdf5(joinpath(reference,"maps.h5"))
        @test manual["complete"] && isfinite.(actual.map)==isfinite.(expected.map)
        good=isfinite.(expected.map);@test any(good)
        error=maximum(abs.(actual.map[good]-expected.map[good]))/maximum(abs.(expected.map[good]))
        @test error<(precision=="Float64" ? 1e-12 : 3e-5)
        @test actual.hits==expected.hits && actual.weight_sum==expected.weight_sum
        @test snapshots(inputs)==initial_inputs
        records[key]=Dict("plan"=>plan.metadata,"options"=>Dict(String(k)=>(v isa Symbol ? String(v) : v) for (k,v) in pairs(plan.options)),
            "summary"=>final,"relative_map_error"=>error)
    end
    cfg=fixture("none","Float64");caller=CUDA.device()
    @test_throws ArgumentError plan_pointing_convolution(cfg,inputs;device_budget_bytes=1)
    @test CUDA.device()==caller
    @test_throws ArgumentError plan_pointing_convolution(cfg,inputs;devices=[0,0])
    @test CUDA.device()==caller
    @test_throws ArgumentError plan_pointing_convolution(cfg,inputs;group_beams=1)
    @test CUDA.device()==caller
    plan=plan_pointing_convolution(cfg,inputs;controls...)
    changed=joinpath(root,"changed_inputs");mkpath(changed)
    for name in ("sky_alm.h5","beam_alm.h5");cp(joinpath(inputs,name),joinpath(changed,name);follow_symlinks=true);end
    h5open(joinpath(changed,"sky_alm.h5"),"r+") do f;f["alm_teb"][3,1,1]+=1e-9;end
    refused=joinpath(root,"changed_input_output")
    @test_throws ArgumentError convolve_pointing_to_hdf5(cfg,changed,refused;plan.options...)
    @test !isfile(joinpath(refused,"maps.h5"))
    if plan.options.l_tile>1
        changed_tile=joinpath(root,"changed_tile_output")
        @test_throws ArgumentError convolve_pointing_to_hdf5(cfg,inputs,changed_tile;plan.options...,l_tile=1)
        @test !isfile(joinpath(changed_tile,"maps.h5"))
    end
    @test snapshots(inputs)==initial_inputs
end
open(joinpath(root,"metrics.toml"),"w") do io;TOML.print(io,records;sorted=true);end
