module GPUParallelCases
using CUDA,HDF5,TOML,SHA,Scanvolver
using ..PointingCheckpoints,..GPUOnTheFly
export parallel_case,merge_pointing_shards

"Merge committed, disjoint pixel blocks without loading whole maps or sky banks."
function merge_pointing_shards(paths,output_dir;resume::Bool=false,sky_batch_size::Int=8,require_complete::Bool=true,
                               disk_space_check::Bool=true,disk_space_only::Bool=false,disk_space_probe=Scanvolver.default_disk_probe)
    sky_batch_size>0 || throw(ArgumentError("invalid merge sky batch size"))
    paths=abspath.([isdir(p) ? joinpath(p,"maps.h5") : p for p in paths])
    !isempty(paths) && allunique(paths) || throw(ArgumentError("shards must be nonempty and unique"))
    target=abspath(joinpath(output_dir,"maps.h5"))
    target in paths && throw(ArgumentError("merge output cannot overwrite an input shard"))
    summary_path=joinpath(output_dir,"summary.toml")
    !resume && any(ispath,(target,summary_path)) && throw(ArgumentError("merge output already exists"))
    files=HDF5.File[];handles=HDF5.Dataset[];writer=nothing;finished=false;started=time()
    try
        for path in paths;push!(files,h5open(path,"r"));end
        firstfile=first(files);attrs=HDF5.attributes(firstfile)
        fingerprint=read(attrs["run_fingerprint"]);provenance=read(attrs["provenance_toml"])
        bytes2hex(sha256(provenance))==fingerprint || throw(ArgumentError("invalid shard provenance digest"))
        block_array=read(firstfile["pixel_blocks"]);nblocks=size(block_array,1)
        recorded=TOML.parse(provenance)
        science=read_pointing_science(firstfile)
        gain_metadata=Scanvolver._read_gain_run_metadata(firstfile)
        angle_metadata=Scanvolver._read_polarization_angle_metadata(firstfile)
        # Independent shard prepasses must resolve to the same guarded
        # interval and numerical orders. Measured maxima may differ by tiny
        # device roundoff within that interval.
        function science_controls(value)
            value===nothing && return nothing
            return Dict(key=>val for (key,val) in value if key!="observed_beta_max")
        end
        expected_layout=permutedims(reduce(hcat,Int.(b) for b in recorded["blocks"]))
        block_array==expected_layout || throw(ArgumentError("block layout does not match provenance"))
        blocks=[(first_ring=b[1],last_ring=b[2],first_pixel=b[3],last_pixel=b[4]) for b in eachrow(block_array)]
        owner=zeros(Int,nblocks);ns=size(firstfile["map"],3);np=size(firstfile["map"],1);nd=size(firstfile["hits"],2)
        verify_hits=haskey(firstfile,"block_hits_verified")
        names=("map","hits","detector_psi2_sum","detector_psi4_sum","weighted_rhs","weight_sum","h2","h4","inverse_condition")
        source_ds=Any[]
        for (i,file) in enumerate(files)
            a=HDF5.attributes(file)
            read(a["run_fingerprint"])==fingerprint && read(a["provenance_toml"])==provenance || throw(ArgumentError("shards have different inputs, config, source or block plan"))
            Scanvolver._read_gain_run_metadata(file)==gain_metadata ||
                throw(ArgumentError("shards used different gain models"))
            Scanvolver._read_polarization_angle_metadata(file)==angle_metadata ||
                throw(ArgumentError("shards used different polarization angle errors"))
            science_controls(read_pointing_science(file))==science_controls(science) ||
                throw(ArgumentError("shards used different measured pointing intervals or numerical orders"))
            read(file["pixel_blocks"])==block_array || throw(ArgumentError("shard block layout differs"))
            only(read(file["run_state"])) in (1,2,3) || throw(ArgumentError("cannot merge a running shard"))
            done=read(file["block_completed"])
            haskey(file,"block_hits_verified")==verify_hits || throw(ArgumentError("shard hit-verification formats differ"))
            if verify_hits
                checked=read(file["block_hits_verified"])
                length(checked)==nblocks && all((done.==0).|(checked.==1)) || throw(ArgumentError("shard has an unverified committed block"))
                size(file["prepass_expected_hits"])==(nblocks,nd) && all(==(1),read(file["prepass_completed"])) || throw(ArgumentError("shard prepass is incomplete"))
            end
            length(done)==nblocks && all(in((0,1)),done) || throw(ArgumentError("invalid shard completion records"))
            for j in eachindex(done)
                done[j]==1 || continue
                owner[j]==0 || throw(ArgumentError("overlapping committed pixel blocks"))
                owner[j]=i
            end
            ds=Dict(name=>begin d=file[name];push!(handles,d);d;end for name in names)
            all(size(ds[name])==size(firstfile[name]) for name in names) || throw(DimensionMismatch("shard datasets differ"))
            push!(source_ds,ds)
        end
        require_complete && !all(>(0),owner) && throw(ArgumentError("missing committed pixel blocks"))
        cfg=TOML.parse(provenance)["config"]
        config_path=joinpath(output_dir,"config.toml")
        ispath(config_path) && TOML.parsefile(config_path)!=cfg && throw(ArgumentError("merge config file differs"))
        # Sources stay read-only. A new merged file is counted whole; resuming
        # an existing merged checkpoint needs only the auxiliary allowance.
        disk=nothing
        if disk_space_check || disk_space_only
            layout=(;npix=np,ndet=nd,nsky=ns,nblocks,verify_hits,config_bytes=sizeof(sprint(io->TOML.print(io,cfg;sorted=true))))
            disk=Scanvolver.disk_space_report(Scanvolver.pointing_disk_requirement(output_dir;layout...,coverage=false);
                probe=disk_space_probe,context="merged pointing output $(abspath(output_dir))")
            disk_space_only && return merge(disk,(;layout))
            disk.sufficient || throw(Scanvolver.InsufficientDiskSpaceError(disk))
        end
        mkpath(output_dir)
        if resume
            saved=read_checkpoint_plan(target)
            science_controls(saved.science)==science_controls(science) ||
                throw(ArgumentError("merged checkpoint used different measured pointing parameters"))
        end
        writer=open_checkpoint(target,np,nd,ns,blocks,fingerprint,provenance;resume,verify_hits)
        writer.state[1]=UInt8(0);done=read(writer.done);resumed=count(==(1),done)
        if verify_hits
            for d in 1:nd
                expected_hits=firstfile["prepass_expected_hits"][:,d]
                sum(expected_hits)==floor(Int,cfg["detector"][d]["duration_s"]*cfg["scan"]["sampling_rate_hz"]) || throw(ArgumentError("invalid shard prepass sample total"))
                for file in files
                    file["prepass_expected_hits"][:,d]==expected_hits || throw(ArgumentError("shards disagree on independent prepass counts"))
                end
                store_expected_hits!(writer,d,expected_hits)
            end
        end
        if !resume
            targetattrs=HDF5.attributes(writer.file)
            for key in keys(attrs)
                haskey(targetattrs,key) || (targetattrs[key]=read(attrs[key]))
            end
            for key in keys(firstfile)
                startswith(key,"hwp_") && (writer.file[key]=read(firstfile[key]))
            end
        end
        # Workers without assigned blocks may have empty detector mode records.
        if any(f->haskey(f,"detector_hwp_modes"),files)
            modes=fill("",nd)
            for file in files
                haskey(file,"detector_hwp_modes") || continue
                candidate=read(file["detector_hwp_modes"])
                length(candidate)==nd || throw(DimensionMismatch("invalid detector HWP modes"))
                for d in 1:nd
                    isempty(candidate[d]) && continue
                    (isempty(modes[d]) || modes[d]==candidate[d]) || throw(ArgumentError("detector HWP modes differ between shards"))
                    modes[d]=candidate[d]
                end
            end
            if haskey(writer.file,"detector_hwp_modes")
                saved=read(writer.file["detector_hwp_modes"])
                if saved!=modes
                    # An empty legacy merge with no committed data may gain
                    # its first mode records when more shards become ready.
                    !any(==(1),done) || throw(ArgumentError("saved detector HWP modes differ during merge resume"))
                    writer.file["detector_hwp_modes"][:]=modes
                    HDF5.flush(writer.file)
                end
            else
                writer.file["detector_hwp_modes"]=modes
                HDF5.flush(writer.file)
            end
        end
        ds=writer.ds
        for (j,b) in enumerate(blocks)
            (done[j]==1 || owner[j]==0) && continue
            index=owner[j];src=source_ds[index];pixels=b.first_pixel:b.last_pixel
            if verify_hits
                actual=vec(sum(src["hits"][pixels,:];dims=1))
                actual==vec(writer.expected[j,:]) || throw(ArgumentError("shard block $j detector hit counts differ from independent prepass"))
                sum(actual)==files[index]["block_selected_hits"][j] || throw(ArgumentError("shard block hit record differs from detector hits"))
            end
            for (dest,name) in ((ds.hits,"hits"),(ds.det_psi2,"detector_psi2_sum"),(ds.det_psi4,"detector_psi4_sum"))
                dest[pixels,:]=src[name][pixels,:]
            end
            for (dest,name) in ((ds.weight,"weight_sum"),(ds.h2,"h2"),(ds.h4,"h4"),(ds.ic,"inverse_condition"))
                dest[pixels]=src[name][pixels]
            end
            for firstsky in 1:sky_batch_size:ns
                skies=firstsky:min(firstsky+sky_batch_size-1,ns)
                ds.map[pixels,:,skies]=src["map"][pixels,:,skies]
                ds.rhs[pixels,:,skies]=src["weighted_rhs"][pixels,:,skies]
            end
            commit_block!(writer,j,files[index]["block_selected_hits"][j],files[index]["block_valid_pixels"][j];hit_checked=verify_hits)
        end
        selected=sum(read(writer.hits))
        expected=sum(floor(Int,d["duration_s"]*cfg["scan"]["sampling_rate_hz"]) for d in cfg["detector"])
        complete=all(==(1),read(writer.done))
        complete && selected!=expected && throw(ArgumentError("merged selected hit total does not match observations"))
        writer.state[1]=UInt8(complete ? 1 : 3);HDF5.flush(writer.file)
        if !ispath(config_path);open(io->TOML.print(io,cfg;sorted=true),config_path,"w");end
        summary=Dict("status"=>"merged","complete"=>complete,"streamed_output"=>true,"saved_sufficient_statistics"=>true,
            "run_fingerprint"=>fingerprint,"num_maps"=>ns,
            "num_skies"=>haskey(attrs,"map_sky_index") ? maximum(read(attrs["map_sky_index"])) : ns,"counts"=>Dict("selected_hits"=>selected),
            "completed_blocks"=>count(==(1),read(writer.done)),"planned_blocks"=>nblocks,"resumed_blocks"=>resumed,"shards"=>paths,"wall_seconds"=>time()-started,
            "disk_space"=>disk===nothing ? Dict("checked"=>false) : Scanvolver.disk_space_summary(disk))
        if science!==nothing
            summary["pointing_science"]=science
            summary["beta_max"]=science["beta_max"]
            summary["kappa"]=science["kappa"]
            summary["beta_order"]=science["beta_order"]
        end
        pointing_metadata=Scanvolver._read_pointing_error_run_metadata(firstfile)
        pointing_metadata===nothing || (summary["pointing_error"]=pointing_metadata)
        gain_metadata===nothing || (summary["gain_error"]=gain_metadata)
        angle_metadata===nothing || (summary["polarization_angle_error"]=angle_metadata)
        open(io->TOML.print(io,summary;sorted=true),summary_path,"w")
        finished=true;return summary
    finally
        try
            if writer!==nothing
                try
                    finished || (writer.state[1]=UInt8(2);HDF5.flush(writer.file))
                finally;close_checkpoint!(writer);end
            end
        finally
            foreach(close,handles);foreach(close,files)
        end
    end
end

function encode_options(kwargs)
    out=Dict{String,Any}()
    for (key,value) in kwargs
        value===nothing && key in (:progress_callback,:block_indices) && continue
        value isa Function && throw(ArgumentError("process workers do not accept callbacks"))
        out[String(key)]=value isa Symbol ? String(value) : value isa Tuple ? collect(value) : value
    end
    out
end

"""
Aggregate every shard and the merged output before any worker starts. The
block count comes from the workers' own planning code with the common budget,
or from an existing shard checkpoint when resuming.
"""
function parallel_disk_report(cfg,input_dir,path,ids,budget,kwargs,probe)
    shards=[joinpath(path,"gpu_$(id)") for id in ids]
    k=get(kwargs,:resume,false) ? something(findfirst(s->ispath(joinpath(s,"maps.h5")),shards),1) : 1
    dry=convolve_case(cfg,input_dir,shards[k];merge(values(kwargs),(;device=ids[k],device_budget_bytes=budget,
        block_partition=(k-1,length(ids)),disk_space_only=true,disk_space_probe=probe))...)
    files=vcat([Scanvolver.pointing_disk_requirement(s;dry.layout...,coverage=true) for s in shards]...,
               Scanvolver.pointing_disk_requirement(path;dry.layout...,coverage=false))
    report=Scanvolver.disk_space_report(files;probe,context="$(length(ids))-GPU pointing output $path (shards and merged output)")
    merge(report,(;layout=dry.layout))
end

"Use one process per GPU, then stream disjoint committed blocks into one output."
function parallel_case(cfg,input_dir,output_dir,devices;disk_space_check::Bool=true,disk_space_only::Bool=false,
                       disk_space_probe=Scanvolver.default_disk_probe,kwargs...)
    cfg=deepcopy(cfg)
    ids=Int.(collect(devices))
    !isempty(ids) && allunique(ids) && all(i->0<=i<length(CUDA.devices()),ids) || throw(ArgumentError("invalid CUDA devices"))
    haskey(kwargs,:device) && throw(ArgumentError("choose devices or device, not both"))
    haskey(kwargs,:block_partition) && throw(ArgumentError("parallel runner owns block_partition"))
    length(ids)==1 && return convolve_case(cfg,input_dir,output_dir;device=only(ids),disk_space_check,disk_space_only,disk_space_probe,kwargs...)
    options=encode_options(kwargs);resume=get(options,"resume",false)
    # Workers recheck their own shard on the real filesystem. The aggregate
    # below already counted their siblings, so they cannot all pass on the
    # same free bytes.
    options["disk_space_check"]=disk_space_check
    path=abspath(output_dir);cfg_path=joinpath(path,"config.toml")
    !resume && any(ispath,(joinpath(path,"maps.h5"),joinpath(path,"summary.toml"))) && throw(ArgumentError("parallel output exists"))
    ispath(cfg_path) && !(resume && TOML.parsefile(cfg_path)==cfg) && throw(ArgumentError("parallel output config exists or differs"))
    started=time();previous=CUDA.device();available=Int[]
    try
        for id in ids
            CUDA.device!(id);CUDA.synchronize();CUDA.reclaim()
            # Child processes cannot use the parent's cached pool.
            push!(available,Int(CUDA.free_memory()))
        end
    finally;CUDA.device!(previous);end
    common=floor(Int,.7*minimum(available));requested=get(options,"device_budget_bytes",0)
    options["device_budget_bytes"]=requested>0 ? min(requested,common) : common
    disk=nothing
    if disk_space_check || disk_space_only
        disk=parallel_disk_report(cfg,input_dir,path,ids,options["device_budget_bytes"],kwargs,disk_space_probe)
        disk_space_only && return disk
        disk.sufficient || throw(Scanvolver.InsufficientDiskSpaceError(disk))
    end
    mkpath(path)
    ispath(cfg_path) || open(io->TOML.print(io,cfg;sorted=true),cfg_path,"w")
    processes=Any[];shards=String[];logs=String[]
    worker=joinpath(@__DIR__,"parallel_worker.jl");project=dirname(Base.active_project());julia=Base.julia_cmd()
    try
        for (rank,id) in enumerate(ids)
            shard=joinpath(path,"gpu_$(id)");push!(shards,shard)
            log=joinpath(path,"gpu_$(id).log");push!(logs,log)
            opts=copy(options);opts["device"]=id;opts["block_partition"]=[rank-1,length(ids)]
            option_path=joinpath(path,"gpu_$(id)_options.toml")
            open(io->TOML.print(io,opts;sorted=true),option_path,"w")
            cmd=`$julia --threads=2 --project=$project $worker $cfg_path $(abspath(input_dir)) $shard $option_path`
            proc=open(log,resume ? "a" : "w") do io
                run(pipeline(addenv(cmd,"OPENBLAS_NUM_THREADS"=>"1"),stdout=io,stderr=io);wait=false)
            end
            push!(processes,proc)
        end
    finally
        # Every launched worker joins even if another spawn or worker failed.
        foreach(wait,processes)
    end
    failures=findall(p->!success(p),processes)
    isempty(failures) || error("GPU workers failed; resume their checkpoints after inspecting "*join(logs[failures],", "))
    require_complete=!haskey(options,"block_indices") && get(options,"band_limit",typemax(Int))==typemax(Int)
    summary=merge_pointing_shards(shards,path;resume,sky_batch_size=get(options,"sky_batch_size",8),require_complete,
                                  disk_space_check,disk_space_probe)
    summary["merge_disk_space"]=summary["disk_space"]
    summary["disk_space"]=disk===nothing ? Dict("checked"=>false) : Scanvolver.disk_space_summary(disk)
    summary["devices"]=ids;summary["worker_logs"]=logs;summary["wall_seconds"]=time()-started
    open(io->TOML.print(io,summary;sorted=true),joinpath(path,"summary.toml"),"w")
    summary
end
end
