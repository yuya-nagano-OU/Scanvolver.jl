function decode_execution_layout(plan)
    plan isa AbstractDict && get(plan,"schema",nothing)=="Scanvolver.pointing_execution_plan.v1" ||
        throw(ArgumentError("invalid execution plan schema"))
    rows=plan["blocks"]
    !isempty(rows) && all(r->length(r)==4 && all(x->x isa Integer && !(x isa Bool),r),rows) ||
        throw(ArgumentError("invalid execution plan pixel blocks"))
    [ (;first_ring=Int(r[1]),last_ring=Int(r[2]),first_pixel=Int(r[3]),last_pixel=Int(r[4])) for r in rows ]
end
function recorded_option(value,settings,key)
    saved=settings[key]
    value===:auto || value==saved || throw(ArgumentError("$key differs from the saved execution parameters"))
    saved
end
function planning_devices(device,devices)
    ids=devices===nothing ? [device] : Int.(collect(devices))
    devices!==nothing && device!=0 && throw(ArgumentError("choose device or devices"))
    !isempty(ids) && allunique(ids) && all(i->0<=i<length(CUDA.devices()),ids) || throw(ArgumentError("invalid CUDA devices"))
    ids
end

"""
Storage of a planned run from the shared schema, without free-space probing.
New outputs list paths relative to the future output directory; a resumed
output counts only files that do not exist yet. Execution repeats this check
against the real filesystem before creating anything.
"""
function planned_disk_space(layout,ids,parallel,resume_dir)
    dir=resume_dir===nothing ? "" : abspath(resume_dir)
    exists=resume_dir===nothing ? Returns(false) : ispath
    files=parallel ? vcat([SV.pointing_disk_requirement(joinpath(dir,"gpu_$(id)");layout...,coverage=true,exists) for id in ids]...,
                          SV.pointing_disk_requirement(dir;layout...,coverage=false,exists)) :
                     SV.pointing_disk_requirement(dir;layout...,coverage=true,exists)
    by_role=Dict{String,Int}()
    for f in files;by_role[f.role]=Base.Checked.checked_add(get(by_role,f.role,0),f.required_bytes);end
    (;required_bytes=foldl(Base.Checked.checked_add,(f.required_bytes for f in files);init=0),by_role,files,layout)
end

function plan_case(cfg,input_dir;device::Int=0,devices=nothing,device_budget_bytes::Int=0,
        resume_from=nothing,selection=:auto,group_beams=:auto,detector_order=nothing,
        l_tile=:auto,max_l_tile=64,sky_batch_size=:auto,max_sky_batch_size=8,
        chunk_capacity=:auto,max_chunk_capacity=1<<18,band_rings=:auto,max_band_rings=16,
        coverage_block=:auto,workspace_limit=:auto,max_workspace_limit=512<<20,max_pixels::Int=typemax(Int),
        beam_cache_budget::Int=256<<20,sky_cache_budget::Int=2<<30,plan_cache_budget::Int=8<<20)
    cfg=deepcopy(cfg);previous=CUDA.device()
    try
        assert_pinned_environment()
        device_budget_bytes>=0 || throw(ArgumentError("device_budget_bytes must be nonnegative"))
        plan_cache_budget>=0 || throw(ArgumentError("plan_cache_budget must be nonnegative"))
        max_pixels>0 || throw(ArgumentError("max_pixels must be positive"))
        ids=planning_devices(device,devices);available=Int[]
        for id in ids
            CUDA.device!(id)
            # A subprocess cannot reuse the parent's cached pool. Match the
            # existing parallel runner's conservative common-budget rule.
            push!(available,devices===nothing ? Int(SV._available_device_bytes()) : Int(CUDA.free_memory()))
        end
        CUDA.device!(first(ids))
        fraction=devices===nothing ? .8 : .7
        budget=floor(Int,fraction*minimum(available))
        device_budget_bytes>0 && (budget=min(budget,device_budget_bytes))
        budget>0 || throw(ArgumentError("no positive device budget is available"))
        saved=resume_from===nothing ? nothing : read_checkpoint_plan(isdir(resume_from) ? joinpath(resume_from,"maps.h5") : resume_from)
        reference=read_pointing_reference(cfg)
        layout_checkpoint=saved===nothing ? reference : saved
        if layout_checkpoint===nothing
            selection=selection===:auto ? :coverage : selection
            group_beams=group_beams===:auto ? true : group_beams
            order=detector_order===nothing ? collect(eachindex(cfg["detector"])) : Int.(collect(detector_order))
            preparation_batch=1
        else
            recorded=TOML.parse(layout_checkpoint.provenance)["settings"]
            selection=Symbol(recorded_option(selection===:auto ? :auto : String(selection),recorded,"selection"))
            group_beams=recorded_option(group_beams,recorded,"group_beams")
            order=detector_order===nothing ? Int.(recorded["detector_order"]) : Int.(collect(detector_order))
            order==recorded["detector_order"] || throw(ArgumentError("detector order differs from saved execution parameters"))
            l_tile=Int(recorded_option(l_tile,recorded,"l_tile"))
            sky_batch_size=Int(recorded_option(sky_batch_size,recorded,"sky_batch_size"))
            chunk_capacity=Int(recorded_option(chunk_capacity,recorded,"chunk_capacity"))
            coverage_block=Int(recorded_option(coverage_block,recorded,"coverage_block"))
            workspace_limit=Int(recorded_option(workspace_limit,recorded,"workspace_limit"))
            preparation_batch=sky_batch_size
        end
        selection in (:coverage,:full) || throw(ArgumentError("unknown selector"))
        group_beams isa Bool || throw(ArgumentError("group_beams must be Bool or :auto"))
        problem=prepare_case_problem(cfg,input_dir;sky_batch_size=preparation_batch,group_beams,detector_order=order,
                                     beam_cache_budget,sky_cache_budget,reference)
        (;cp,mp,nsky,T,use_hwp,moment_buffers,group_moment_buffers,gain_channels,mode_limit,local_orders,maps_per_sky)=problem
        reserved_cp,reserved_mp=cp,mp
        science=problem.reference_science
        if saved!==nothing && science!==nothing
            saved.committed==0 || saved.science!==nothing ||
                throw(ArgumentError("committed checkpoint lacks its reference pointing plan"))
            saved.science===nothing || saved.science==science ||
                throw(ArgumentError("checkpoint reference pointing plan differs"))
        end
        if saved!==nothing && problem.pointing_reservation!==nothing
            saved.committed==0 || saved.science!==nothing ||
                throw(ArgumentError("committed checkpoint lacks its measured pointing plan"))
            if saved.science!==nothing
                cp,mp,science=SV._restore_pointing_plan(problem.requested_cp,problem.requested_order,
                    reserved_cp,reserved_mp,problem.pointing_atol,saved.science)
            end
        end
        if layout_checkpoint===nothing
            chosen=choose_execution_parameters(cp,mp,nsky;budget_bytes=budget,
                nsamples=[obs.n_samples for obs in problem.observations],
                group_count=problem.method===:local_signal ? length(problem.groups) :
                    length(problem.groups)*(detector_pair_mode(cfg)===:none ? 1 : 2)*max(1,gain_channels),mode_limit,
                precision=T,hwp=use_hwp,moment_buffers,group_moment_buffers,gain_channels,
                l_tile,max_l_tile,sky_batch_size,max_sky_batch_size,chunk_capacity,max_chunk_capacity,
                band_rings,max_band_rings,coverage_block,workspace_limit,max_workspace_limit,max_pixels,selection,plan_cache_budget,
                local_orders,maps_per_sky,geometry_passes=problem.maps===nothing ? 1 :
                    maximum(d->length(detector_errors(problem.maps,d)),eachindex(problem.dets)))
            work=chosen.work;batch=chosen.sky_batch_size;tile=chosen.l_tile;chunk=chosen.chunk_capacity
            bands=chosen.band_rings;coverage=chosen.coverage_block;workspace=chosen.workspace_limit;estimate=chosen.estimate
            policy=chosen.policy
            search=Dict{String,Any}("feasible_candidates"=>chosen.feasible_candidates,"work_count_proxy"=>chosen.proxy,
                "proxy_counts"=>Dict(String(k)=>v for (k,v) in pairs(chosen.proxy_counts)),
                "candidate_values"=>Dict(String(k)=>v for (k,v) in pairs(chosen.candidate_values)))
        else
            batch=problem.batch_size;tile=l_tile;chunk=chunk_capacity;coverage=coverage_block;workspace=workspace_limit
            work=restore_pixel_blocks(cp,mp,layout_checkpoint.blocks,tile;budget_bytes=budget,chunk_capacity=chunk,
                workspace_limit=workspace,precision=T,hwp=use_hwp,moment_buffers,group_moment_buffers,gain_channels,verify_hits=true,plan_cache_budget,local_orders,maps_per_sky)
            work.max_pixels<=max_pixels || throw(ArgumentError("saved blocks exceed max_pixels; an existing run cannot be repartitioned"))
            bands=band_rings===:auto ? maximum(b.last_ring-b.first_ring+1 for b in work.blocks) : GPUWorkPlanning.positive_integer(band_rings,"band_rings")
            estimate=payload_estimate(cp,mp,work.max_pixels;chunk_capacity=chunk,l_tile=tile,workspace_limit=workspace,
                precision=T,hwp=use_hwp,moment_buffers,group_moment_buffers,gain_channels,verify_hits=true,plan_cache_budget,local_orders,maps_per_sky)
            policy=saved===nothing ? "reference-pointing-plan-v1" : "saved-execution-parameters-v1";search=Dict{String,Any}("feasible_candidates"=>0)
        end
        settings=pointing_fingerprint_settings(;selection,coverage_block=coverage,chunk_capacity=chunk,l_tile=tile,
            batch_size=batch,detector_order=order,workspace_limit=workspace,group_beams,T,group_moment_buffers,
            pointing_reservation=problem.pointing_reservation,reference_science=problem.reference_science)
        fingerprint,provenance=run_fingerprint(cfg,input_dir,work.blocks,settings)
        saved===nothing || saved.fingerprint==fingerprint || throw(ArgumentError("resume input, config, source or execution parameters do not match"))
        layout=Dict{String,Any}("schema"=>"Scanvolver.pointing_execution_plan.v1","run_fingerprint"=>fingerprint,
            "blocks"=>[[b.first_ring,b.last_ring,b.first_pixel,b.last_pixel] for b in work.blocks])
        options=(;band_rings=bands,max_pixels=work.max_pixels,l_tile=tile,sky_batch_size=batch,chunk_capacity=chunk,
            coverage_block=coverage,workspace_limit=workspace,device_budget_bytes=budget,selection,group_beams,
            detector_order=order,beam_cache_budget,sky_cache_budget,plan_cache_budget,resume=saved!==nothing,execution_plan=layout)
        options=devices===nothing ? merge(options,(;device=only(ids))) : merge(options,(;devices=ids))
        metadata=Dict{String,Any}("policy"=>policy,"mode"=>saved===nothing ? "new" : "resume",
            "device_indices"=>ids,"device_budget_bytes"=>budget,"estimated_peak_bytes"=>work.estimated_peak_bytes,
            "memory_breakdown"=>Dict(String(k)=>Int(v) for (k,v) in pairs(estimate)),
            "precision"=>string(T),"moment_buffers"=>moment_buffers,"group_moment_buffers"=>group_moment_buffers,
            "group_moment_precision"=>group_moment_buffers>0 ? "Float64" : "none","groups"=>problem.groups,
            "planned_blocks"=>length(work.blocks),"planning_search"=>search,
            "detector_pair"=>String(detector_pair_mode(cfg)),"convolution_method"=>String(problem.method),
            "library_reserve_bytes"=>512<<20,"timing_measurements_used"=>false)
        resume_dir=saved===nothing ? nothing : isdir(resume_from) ? resume_from : dirname(resume_from)
        metadata["beta_max"]=Float64(mp.beta_max)
        metadata["kappa"]=mp.kappa
        metadata["beta_order"]=mp.beta_order
        if problem.pointing_error_max>0
            metadata["pointing_error_bound_rad"]=problem.pointing_error_max
            metadata["pointing_error"]=SV._pointing_error_run_metadata(cfg,problem.pointing_errors,problem.pointing_error_max)
            problem.pointing_reservation===nothing ||
                (metadata["pointing_reservation"]=problem.pointing_reservation)
        end
        science===nothing || (metadata["pointing_science"]=science)
        gain_metadata=SV._gain_run_metadata(cfg,problem.gain_errors)
        gain_metadata===nothing || (metadata["gain_error"]=gain_metadata)
        angle_metadata=SV._polarization_angle_run_metadata(cfg,problem.polarization_angles)
        angle_metadata===nothing || (metadata["polarization_angle_error"]=angle_metadata)
        disk_space=planned_disk_space(disk_layout(cfg,problem.nmaps,length(work.blocks),problem.observations,coverage),
                                      ids,devices!==nothing && length(ids)>1,resume_dir)
        metadata["disk_space_required_bytes"]=disk_space.required_bytes
        (;options,blocks=work.blocks,metadata,run_fingerprint=fingerprint,provenance,disk_space)
    finally
        CUDA.device!(previous)
    end
end
