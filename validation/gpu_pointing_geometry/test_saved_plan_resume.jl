using Scanvolver,Falcons,CUDA,HDF5,TOML,SHA,Test
config,inputs,root=ARGS
ispath(root) && error("refusing existing output");mkpath(root)
template=TOML.parsefile(config);CUDA.device!(0);CUDA.allowscalar(false)
settings=(;band_rings=8,max_pixels=73,l_tile=4,chunk_capacity=4096,coverage_block=32,
           workspace_limit=16<<20,sky_batch_size=1,reclaim_per_band=false,device_budget_bytes=2<<30)
hashfile(path)=bytes2hex(sha256(read(path)))
snapshots(folder)=Dict(relpath(joinpath(base,file),folder)=>hashfile(joinpath(base,file))
    for (base,_,files) in walkdir(folder) for file in files)
records=Dict{String,Any}()
function compare_outputs(a,b,tolerance)
    @test isfinite.(a.map)==isfinite.(b.map)
    valid=isfinite.(b.map);@test any(valid)
    error=maximum(abs.(a.map[valid]-b.map[valid]))/max(maximum(abs.(b.map[valid])),1)
    @test error<tolerance
    @test a.hits==b.hits && a.weight_sum==b.weight_sum
    @test maximum(abs.(a.weighted_rhs-b.weighted_rhs))/max(maximum(abs.(b.weighted_rhs)),1)<tolerance
    @test a.detector_hwp_modes==b.detector_hwp_modes
    error
end

@testset "resume keeps saved identities under larger/smaller budgets" begin
    for (kind,precision) in (("none","Float64"),("none","Float32"),("ideal","Float64"))
        cfg=deepcopy(template);cfg["harmonics"]["nside"]=8
        cfg["convolution"]["precision"]=precision
        cfg["scan"]["hwp"]=kind;cfg["scan"]["start_time_simulation_s"]=0.0
        cfg["hwp"]=Dict("angular_speed_radpsec"=>0.5,"start_angle_rad"=>0.27)
        for d in cfg["detector"]
            d["duration_s"]=86400.0;d["start_time_s"]=0.0;d["beam_index"]=1
        end
        case=kind*"_"*precision;reference=joinpath(root,case*"_reference")
        full=convolve_pointing_to_hdf5(cfg,inputs,reference;settings...)
        @test full["complete"] && full["block_plan_source"]=="automatic"
        expected=read_pointing_hdf5(joinpath(reference,"maps.h5"))
        target=joinpath(root,case);path=joinpath(target,"maps.h5")
        partial=convolve_pointing_to_hdf5(cfg,inputs,target;settings...,band_limit=2)
        @test !partial["complete"] && partial["completed_blocks"]==2
        prefix=read_pointing_hdf5(path;require_complete=false)
        layout=h5read(path,"pixel_blocks")
        # A lower memory limit, mismatched config/settings/inputs and damaged
        # layout must all fail before changing any checkpoint/coverage bytes.
        before=snapshots(target)
        err=try
            convolve_pointing_to_hdf5(cfg,inputs,target;merge(settings,(;device_budget_bytes=1))...,resume=true)
            nothing
        catch e;e;end
        @test err isa ArgumentError
        @test occursin("saved checkpoint plan requires",sprint(showerror,err))
        @test snapshots(target)==before
        wrong=deepcopy(cfg);wrong["detector"][1]["weight"]+=1
        @test_throws ArgumentError convolve_pointing_to_hdf5(wrong,inputs,target;settings...,resume=true)
        @test snapshots(target)==before
        @test_throws ArgumentError convolve_pointing_to_hdf5(cfg,inputs,target;merge(settings,(;coverage_block=64))...,resume=true)
        @test snapshots(target)==before
        changed=joinpath(root,case*"_changed_inputs");mkpath(changed)
        for name in ("sky_alm.h5","beam_alm.h5");cp(joinpath(inputs,name),joinpath(changed,name);follow_symlinks=true);end
        h5open(joinpath(changed,"sky_alm.h5"),"r+") do f
            f["alm_teb"][3,1,1]+=1e-9
        end
        @test_throws ArgumentError convolve_pointing_to_hdf5(cfg,changed,target;settings...,resume=true)
        @test snapshots(target)==before
        broken=joinpath(root,case*"_bad_layout");mkpath(broken)
        cp(path,joinpath(broken,"maps.h5");follow_symlinks=true)
        h5open(joinpath(broken,"maps.h5"),"r+") do f;f["pixel_blocks"][1,3]+=1;end
        badhash=hashfile(joinpath(broken,"maps.h5"))
        @test_throws ArgumentError convolve_pointing_to_hdf5(cfg,inputs,broken;settings...,resume=true)
        @test hashfile(joinpath(broken,"maps.h5"))==badhash
        # The fresh planner would change both blocks and tile. Resume keeps
        # the original plan even when those new-run controls are changed.
        options=merge(settings,(;band_rings=4,max_pixels=4096,l_tile=1,device_budget_bytes=1<<30))
        resumed=convolve_pointing_to_hdf5(cfg,inputs,target;options...,resume=true,band_limit=3)
        @test !resumed["complete"] && resumed["resumed_blocks"]==2 && resumed["completed_blocks"]==3
        @test resumed["block_plan_source"]=="checkpoint"
        @test resumed["run_fingerprint"]==partial["run_fingerprint"]==full["run_fingerprint"]
        @test h5read(path,"pixel_blocks")==layout
        @test resumed["l_tile"]==4 && resumed["requested_l_tile"]==1
        @test resumed["estimated_peak_bytes"]<=resumed["device_budget_bytes"]==1<<30
        after=read_pointing_hdf5(path;require_complete=false)
        committed=prefix.committed_pixels
        @test isequal(after.map[committed,:,:],prefix.map[committed,:,:])
        @test after.hits[committed,:]==prefix.hits[committed,:]
        final=convolve_pointing_to_hdf5(cfg,inputs,target;
            merge(options,(;device_budget_bytes=3<<30,l_tile=8))...,resume=true)
        @test final["complete"] && final["resumed_blocks"]==3
        @test final["counts"]["prepass_samples"]==0
        @test final["counts"]["selected_hits"]==172800
        @test final["run_fingerprint"]==full["run_fingerprint"]
        @test h5read(path,"pixel_blocks")==layout
        tolerance=precision=="Float32" ? 3e-5 : 1e-12
        error=compare_outputs(read_pointing_hdf5(path),expected,tolerance)
        records[case]=Dict("full"=>full,"lower_budget_resume"=>resumed,"higher_budget_resume"=>final,"relative_map_error"=>error)
        if kind=="none" && precision=="Float64"
            # Reproduce the original issue with no layout-control changes:
            # the first automatic plan has a tight byte budget; only that
            # budget increases for the resume.
            automatic_target=joinpath(root,"automatic_budget_only")
            automatic_options=merge(settings,(;max_pixels=typemax(Int),device_budget_bytes=partial["estimated_peak_bytes"]))
            automatic=convolve_pointing_to_hdf5(cfg,inputs,automatic_target;automatic_options...,band_limit=2)
            @test automatic["planned_max_pixels"]==73
            @test automatic["run_fingerprint"]==full["run_fingerprint"]
            automatic_layout=h5read(joinpath(automatic_target,"maps.h5"),"pixel_blocks")
            budget_only=convolve_pointing_to_hdf5(cfg,inputs,automatic_target;
                merge(automatic_options,(;device_budget_bytes=2<<30))...,resume=true)
            @test budget_only["complete"] && budget_only["resumed_blocks"]==2
            @test budget_only["run_fingerprint"]==automatic["run_fingerprint"]
            @test h5read(joinpath(automatic_target,"maps.h5"),"pixel_blocks")==automatic_layout
            records["automatic_budget_only"]=Dict("initial"=>automatic,"resumed"=>budget_only,
                "relative_map_error"=>compare_outputs(read_pointing_hdf5(joinpath(automatic_target,"maps.h5")),expected,1e-12))
        end
    end
end
open(joinpath(root,"metrics.toml"),"w") do io;TOML.print(io,records;sorted=true);end
