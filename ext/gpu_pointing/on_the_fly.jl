include("pixel_blocks.jl")
include("sky_bank.jl")
include("checkpoint.jl")
include("hwp_config.jl")
include("beam_bank.jl")
module GPUOnTheFly

using CUDA,Falcons,Scanvolver,Healpix,HDF5,TOML,LinearAlgebra
using ..FalconsDeviceAdapter,..GPUPointingGeometry,..GPURawMoments,..GPUTimeBlocks
using ..GPUWorkPlanning,..StreamingSkyBank,..PointingCheckpoints,..PointingHWPConfig,..StreamingBeamBank
const SV=Scanvolver
export convolve_case,observation,save_coverage,load_coverage,plan_case
include("problem_setup.jl")
include("local_signal_blocks.jl")

function coordinate_system(cfg)
    frame=cfg["scan"]["output_coordinates"]
    frame==cfg["harmonics"]["coordinates"] || throw(ArgumentError("sky and pointing coordinates must match"))
    frame=="Ecliptic" && return Ecliptic
    frame=="Galactic" && return Galactic
    throw(ArgumentError("unsupported coordinate system: $frame"))
end

function scan_and_instrument(cfg)
    s=cfg["scan"]
    keys=("precession_angle_deg","precession_period_min","spin_rpm","spin_angle_deg")
    if any(k->haskey(s,k),keys)
        all(k->haskey(s,k),keys) || throw(ArgumentError("provide all four custom scan parameters"))
        all(k->isfinite(s[k]),keys) && s["precession_period_min"]>0 || throw(ArgumentError("invalid custom scan parameters"))
        scan=SpinningScanningStrategy(spin_sun_angle_rad=deg2rad(Float64(s["precession_angle_deg"])),
            precession_rate_hz=1/(60Float64(s["precession_period_min"])),spin_rate_hz=Float64(s["spin_rpm"])/60)
        inst=InstrumentInfo(name="Scanvolver custom scan",spin_boresight_angle_rad=deg2rad(Float64(s["spin_angle_deg"])))
        return scan,inst
    end
    satellite_preset(Symbol(s["preset"]))
end

function observation(cfg,det)
    mode=cfg["scan"]["mode"]
    mode in ("exact","interpolated") || throw(ArgumentError("unknown scan mode: $mode"))
    use_hwp=hwp_enabled(cfg)
    coordinate_system(cfg)
    scan,inst=scan_and_instrument(cfg)
    q=detector_quat(deg2rad(det["focal_theta_deg"]),deg2rad(det["focal_phi_deg"]);ψ=deg2rad(det["orientation_deg"]))
    iszero(det["pol_angle_rad"]) || throw(ArgumentError("put the polarization orientation in the detector quaternion"))
    info=DetectorInfo(name=det["name"],sampling_rate_hz=Float64(cfg["scan"]["sampling_rate_hz"]),quat=q,pol_angle_rad=0.0)
    delta=mode=="exact" ? nothing : Float64(cfg["scan"]["delta_time_s"])
    (mode=="interpolated" || use_hwp) && !haskey(cfg["scan"],"start_time_simulation_s") &&
        throw(ArgumentError("interpolated scans and HWP require one explicit scan.start_time_simulation_s shared by all detectors"))
    origin=Float64(get(cfg["scan"],"start_time_simulation_s",det["start_time_s"]))
    isfinite(origin) || throw(ArgumentError("simulation time origin must be finite"))
    return Observation(scan,inst,info;start_time_s=Float64(det["start_time_s"]),duration_s=Float64(det["duration_s"]),
                       delta_time_s=delta,start_time_simulation_s=origin,hwp=observation_hwp(cfg,det))
end

function save_coverage(path,table)
    ispath(path) && error("refusing overwrite $path")
    temp,io=mktemp(dirname(path);cleanup=false);close(io)
    try
        h5open(temp,"w") do f
            f["minimum_pixel"]=table.minimum_pixel;f["maximum_pixel"]=table.maximum_pixel
            if !isempty(table.expected_hits)
                f["pixel_block_ends"]=table.pixel_block_ends;f["expected_hits"]=table.expected_hits
            end
            a=HDF5.attributes(f);a["block_size"]=table.block_size
            a["signature"]=sprint(io->TOML.print(io,table.signature))
            if table.observed_beta_max!==nothing
                a["observed_beta_max"]=table.observed_beta_max
                a["measurement_fingerprint"]=table.measurement_fingerprint
            end
        end
        mv(temp,path;force=false)
    finally
        ispath(temp) && rm(temp)
    end
end

function load_coverage(path)
    return h5open(path,"r") do f
        a=HDF5.attributes(f)
        ends=haskey(f,"pixel_block_ends") ? read(f["pixel_block_ends"]) : Int32[]
        hits=haskey(f,"expected_hits") ? read(f["expected_hits"]) : Int64[]
        observed=haskey(a,"observed_beta_max") ? Float64(read(a["observed_beta_max"])) : nothing
        measurement=haskey(a,"measurement_fingerprint") ? String(read(a["measurement_fingerprint"])) : nothing
        CoverageTable(TOML.parse(read(a["signature"])),Int(read(a["block_size"])),read(f["minimum_pixel"]),read(f["maximum_pixel"]),ends,hits,observed,measurement)
    end
end

"Inputs of Scanvolver's shared on-disk schema estimate for one run directory."
function disk_layout(cfg,nsky,nblocks,observations,coverage_block)
    nside=cfg["harmonics"]["nside"]
    nside isa Integer && !(nside isa Bool) && nside>0 || throw(ArgumentError("invalid nside"))
    npix=Base.Checked.checked_mul(12,Base.Checked.checked_mul(Int(nside),Int(nside)))
    (;npix,ndet=length(cfg["detector"]),nsky,nblocks,nsamples=[Int(o.n_samples) for o in observations],
      coverage_block,verify_hits=true,config_bytes=sizeof(sprint(io->TOML.print(io,cfg;sorted=true))))
end

function solve_raw(rhs,weight,h2sum,h4sum,rcond)
    skies,_,pcount,_=size(rhs)
    maps=fill(NaN,skies,3,pcount);ic=zeros(pcount)
    for p in 1:pcount
        weight[p]>0 || continue
        a=h2sum[p]/weight[p];b=h4sum[p]/weight[p]
        matrix=ComplexF64[1 .5conj(a) .5a; .5a .25 .25b; .5conj(a) .25conj(b) .25]
        c=cond(matrix);ic[p]=isfinite(c) ? inv(c) : 0.0
        ic[p]>rcond || continue
        fac=lu(matrix)
        for sky in 1:skies
            spin0=rhs[sky,1,p,1]/weight[p];spin2=rhs[sky,1,p,2]/(2weight[p])
            x=fac\ComplexF64[spin0,spin2,conj(spin2)]
            maps[sky,1,p]=real(x[1]);maps[sky,2,p]=real(x[2]);maps[sky,3,p]=imag(x[2])
        end
    end
    return maps,ic
end

# Explicit kernels avoid allocating contiguous CuArray views whose independent
# storage references can retain whole operator parents until the next host GC.
function operator_add_kernel!(sum,effective,first_term,weight)
    i=(Int(blockIdx().x)-1)*Int(blockDim().x)+Int(threadIdx().x)
    stride=Int(gridDim().x)*Int(blockDim().x)
    nt=size(effective,1);np=size(effective,3)
    while i<=length(effective)
        j=i-1;t=j%nt+1;j÷=nt;p=j%np+1;spin=j÷np+1
        sum[first_term+t-1,1,p,spin]+=weight*effective[i]
        i+=stride
    end
    nothing
end
function add_detector_operator!(sum,effective,first_term,weight)
    @cuda threads=256 blocks=min(cld(length(effective),256),65535) operator_add_kernel!(sum,effective,first_term,weight)
    nothing
end
function pair_operator_add_kernel!(sum,effective,first_term,factor,channel)
    i=(Int(blockIdx().x)-1)*Int(blockDim().x)+Int(threadIdx().x)
    stride=Int(gridDim().x)*Int(blockDim().x)
    nt=size(effective,1);np=size(effective,3)
    while i<=nt*np
        j=i-1;t=j%nt+1;p=j÷nt+1
        sum[first_term+t-1,1,p,channel]+=factor*effective[t,1,p,channel]
        i+=stride
    end
    nothing
end
function add_pair_channel!(sum,effective,first_term,weight,channel,phase)
    # A contiguous CuArray view retains a storage reference even after the
    # parent is unsafe_free!'d. Index the selected channel inside the kernel.
    count=size(effective,1)*size(effective,3)
    factor=eltype(sum)(weight*phase)
    @cuda threads=256 blocks=min(cld(count,256),65535) pair_operator_add_kernel!(sum,effective,first_term,factor,channel)
    nothing
end
function operator_copy_kernel!(out,sum,first_term,first_pixel)
    i=(Int(blockIdx().x)-1)*Int(blockDim().x)+Int(threadIdx().x)
    stride=Int(gridDim().x)*Int(blockDim().x);nt=size(out,1);np=size(out,3)
    while i<=length(out)
        j=i-1;t=j%nt+1;j÷=nt;p=j%np+1;spin=j÷np+1
        out[i]=sum[first_term+t-1,1,first_pixel+p-1,spin]
        i+=stride
    end
    nothing
end
function copy_operator_tile(sum,terms,pixels)
    out=CuArray{eltype(sum)}(undef,length(terms),1,length(pixels),2)
    try
        @cuda threads=256 blocks=min(cld(length(out),256),65535) operator_copy_kernel!(out,sum,first(terms),first(pixels))
        return out
    catch
        CUDA.unsafe_free!(out);rethrow()
    end
end

function convolve_case(args...;kwargs...)
    previous=CUDA.device()
    try
        return _convolve_case(args...;kwargs...)
    finally
        CUDA.device!(previous)
    end
end

function detector_groups(order,beam_indices,group_beams)
    groups=Vector{Int}[];by_beam=Dict{eltype(beam_indices),Int}()
    for detector in order
        key=beam_indices[detector]
        if group_beams && haskey(by_beam,key)
            push!(groups[by_beam[key]],detector)
        else
            push!(groups,[detector]);by_beam[key]=length(groups)
        end
    end
    groups
end

# Detector moments keep the configured precision; only their weighted sum
# across a shared-beam group uses Float64. Reuse the last detector's storage
# for the single conversion back to operator precision, outside the l loop.
function add_group_moments!(aggregates,states,weight)
    for (aggregate,state) in zip(aggregates,states)
        aggregate .+= Float64(weight).*state.sums
    end
    nothing
end
function operator_group_moments!(states,aggregates)
    isempty(aggregates) && return [state.sums for state in states]
    if eltype(first(aggregates))!=eltype(first(states).sums)
        for (state,aggregate) in zip(states,aggregates)
            state.sums .= aggregate
        end
        return [state.sums for state in states]
    end
    aggregates
end

function _convolve_case(cfg,input_dir,output_dir;band_rings::Int=4,coverage_block::Int=128,
                       chunk_capacity::Int=1<<18,l_tile::Int=8,device::Int=0,
                       selection::Symbol=:coverage,detector_order=collect(eachindex(cfg["detector"])),
                       metadata_budget::Int=256<<20,workspace_limit::Int=512<<20,
                       reclaim_per_band::Bool=true,sky_batch_size::Int=8,beam_cache_budget::Int=256<<20,sky_cache_budget::Int=2<<30,
                       max_pixels::Int=typemax(Int),device_budget_bytes::Int=0,
                       band_limit::Int=typemax(Int),resume::Bool=false,block_indices=nothing,progress_callback=nothing,block_partition::Tuple{Int,Int}=(0,1),group_beams::Bool=true,
                       execution_plan=nothing,plan_cache_budget::Int=8<<20,
                       disk_space_check::Bool=true,disk_space_only::Bool=false,disk_space_probe=SV.default_disk_probe)
    cfg=deepcopy(cfg)
    wall_started=time()
    assert_pinned_environment()
    selection in (:coverage,:full) || throw(ArgumentError("unknown selector"))
    band_rings>0 && l_tile>0 && chunk_capacity>=coverage_block>0 || throw(ArgumentError("invalid block dimensions"))
    sky_batch_size>0 || throw(ArgumentError("sky_batch_size must be positive"))
    metadata_budget>=0 && workspace_limit>=0 && device_budget_bytes>=0 && plan_cache_budget>=0 || throw(ArgumentError("budgets must be nonnegative"))
    sort(detector_order)==collect(eachindex(cfg["detector"])) || throw(ArgumentError("detector order must be a permutation"))
    target=joinpath(output_dir,"maps.h5");summary_path=joinpath(output_dir,"summary.toml")
    !resume && any(ispath,(target,summary_path)) && throw(ArgumentError("output exists; use explicit resume"))
    band_limit>=0 || throw(ArgumentError("band_limit must be nonnegative"))
    previous=CUDA.device();CUDA.device!(device)
    (;h,c,dets,ndet,T,use_hwp,weights,bank,sky_cache,observations,beam_bank,nsky,batch_size,physical_cp,beam_indices,beam_keys,polarization_angles,groups,mode_limit,group_moment_buffers,moment_buffers,beam_cache,cp,mp,pointing_errors,gain_errors,gain_delta,gain_channels,pointing_error_max,requested_cp,requested_order,pointing_atol,pointing_reservation,reference,reference_science,method,maps,nmaps,local_orders,maps_per_sky)=prepare_case_problem(cfg,input_dir;sky_batch_size,group_beams,detector_order,beam_cache_budget,sky_cache_budget)
    pair_mode=detector_pair_mode(cfg)
    pair_phase=pair_mode===:upair ? (use_hwp ? -im : im) : 1
    available_budget=floor(Int,0.8*SV._available_device_bytes())
    device_budget_bytes=device_budget_bytes>0 ? min(device_budget_bytes,available_budget) : available_budget
    saved_science=nothing
    reserved_cp,reserved_mp=cp,mp
    if resume
        # Free memory may differ from the initial run. Replanning can change
        # block identities and invalidate otherwise compatible checkpoints.
        # Keep the saved partition/tile; reject a budget that cannot hold it.
        saved=read_checkpoint_plan(target)
        saved_science=saved.science
        if reference_science!==nothing
            saved.committed==0 || saved_science!==nothing ||
                throw(ArgumentError("committed checkpoint lacks its reference pointing plan"))
            saved_science===nothing || saved_science==reference_science ||
                throw(ArgumentError("checkpoint reference pointing plan differs"))
        end
        if pointing_reservation!==nothing
            saved.committed==0 || saved_science!==nothing ||
                throw(ArgumentError("committed checkpoint lacks its measured pointing plan"))
            if saved_science!==nothing
                cp,mp,_=SV._restore_pointing_plan(requested_cp,requested_order,reserved_cp,reserved_mp,
                                                  pointing_atol,saved_science)
            end
        end
        execution_plan===nothing || decode_execution_layout(execution_plan)==saved.blocks ||
            throw(ArgumentError("execution plan differs from the saved checkpoint layout"))
        work=restore_pixel_blocks(cp,mp,saved.blocks,saved.l_tile;budget_bytes=device_budget_bytes,
                                  chunk_capacity,workspace_limit,precision=T,hwp=use_hwp,moment_buffers,group_moment_buffers,gain_channels,verify_hits=true,plan_cache_budget,local_orders,maps_per_sky)
    elseif reference!==nothing
        blocks=reference.blocks
        execution_plan===nothing || decode_execution_layout(execution_plan)==blocks ||
            throw(ArgumentError("execution layout differs from the reference pointing plan"))
        work=restore_pixel_blocks(cp,mp,blocks,reference.l_tile;budget_bytes=device_budget_bytes,
                                  chunk_capacity,workspace_limit,precision=T,hwp=use_hwp,moment_buffers,group_moment_buffers,gain_channels,verify_hits=true,plan_cache_budget,local_orders,maps_per_sky)
        work.max_pixels<=max_pixels || throw(ArgumentError("reference blocks exceed max_pixels"))
    elseif execution_plan!==nothing
        blocks=decode_execution_layout(execution_plan)
        work=restore_pixel_blocks(cp,mp,blocks,l_tile;budget_bytes=device_budget_bytes,
                                  chunk_capacity,workspace_limit,precision=T,hwp=use_hwp,moment_buffers,group_moment_buffers,gain_channels,verify_hits=true,plan_cache_budget,local_orders,maps_per_sky)
    else
        work=plan_pixel_blocks(cp,mp;band_rings,max_pixels,budget_bytes=device_budget_bytes,
                               chunk_capacity,l_tile,workspace_limit,precision=T,hwp=use_hwp,moment_buffers,group_moment_buffers,gain_channels,verify_hits=true,plan_cache_budget,local_orders,maps_per_sky)
    end
    requested_l_tile=l_tile
    l_tile=work.l_tile
    selected_indices=block_indices===nothing ? collect(eachindex(work.blocks)) : Int.(collect(block_indices))
    allunique(selected_indices) && all(i->1<=i<=length(work.blocks),selected_indices) ||
        throw(ArgumentError("block_indices must be unique valid block numbers"))
    rank,parts=block_partition
    parts>0 && 0<=rank<parts || throw(ArgumentError("invalid block partition"))
    selected_indices=Set(i for i in first(sort(selected_indices),min(band_limit,length(selected_indices))) if (i-1)%parts==rank)
    # Before the output directory, checkpoint or coverage files are created or
    # an existing checkpoint is opened for writing. Not part of the fingerprint.
    disk=nothing
    if disk_space_check || disk_space_only
        layout=disk_layout(cfg,nmaps,length(work.blocks),observations,coverage_block)
        disk=SV.disk_space_report(SV.pointing_disk_requirement(output_dir;layout...,coverage=true);
            probe=disk_space_probe,context="pointing output $(abspath(output_dir))")
        disk_space_only && return merge(disk,(;layout))
        disk.sufficient || throw(SV.InsufficientDiskSpaceError(disk))
    end
    mkpath(output_dir)
    fingerprint_settings=pointing_fingerprint_settings(;selection,coverage_block,chunk_capacity,l_tile,batch_size,
        detector_order,workspace_limit,group_beams,T,group_moment_buffers,pointing_reservation,reference_science)
    fingerprint,provenance=run_fingerprint(cfg,input_dir,work.blocks,fingerprint_settings)
    execution_plan===nothing || fingerprint==execution_plan["run_fingerprint"] ||
        throw(ArgumentError("execution plan input, config, source or execution parameters changed; plan again before a new run"))
    setup_started=wall_started
    grid=writer=device_table=rd=plan_cache=basis=nothing;completed=false
    try
    writer=open_checkpoint(target,12h["nside"]^2,ndet,nmaps,work.blocks,fingerprint,provenance;resume,verify_hits=true)
    file,ds,run_state=writer.file,writer.ds,writer.state
    done=read(writer.done)
    gain_metadata=SV._gain_run_metadata(cfg,gain_errors)
    angle_metadata=SV._polarization_angle_run_metadata(cfg,polarization_angles)
    if resume
        if any(==(1),done)
            SV._read_gain_run_metadata(file)==gain_metadata ||
                throw(ArgumentError("committed checkpoint has a different gain model"))
        elseif gain_metadata!==nothing
            SV._write_gain_run_metadata!(file,gain_metadata)
        end
        if any(==(1),done)
            SV._read_polarization_angle_metadata(file)==angle_metadata ||
                throw(ArgumentError("committed checkpoint has different polarization angle error"))
        elseif angle_metadata!==nothing
            SV._write_polarization_angle_metadata!(file,angle_metadata)
        end
    end
    run_state[1]=UInt8(0)
    grid=PixelGrid(h["nside"])
    plan_cache=DevicePlanCache(observations;coordinates=coordinate_system(cfg),max_chunk_samples=chunk_capacity,budget=plan_cache_budget)
    npix=12h["nside"]^2
    if !resume
    HDF5.attributes(file)["input_pointing_cache_required"]=false
    HDF5.attributes(file)["precision"]=string(T)
    HDF5.attributes(file)["statistics_precision"]="Float64"
    HDF5.attributes(file)["group_moment_precision"]=group_moment_buffers>0 ? "Float64" : "none"
    HDF5.attributes(file)["sky_batch_size"]=batch_size
    HDF5.attributes(file)["detector_weights"]=weights
    HDF5.attributes(file)["detectors"]=join([d["name"] for d in dets],",")
    if pair_mode!==:none
        HDF5.attributes(file)["detector_pair"]=String(pair_mode)
        HDF5.attributes(file)["analyzers_per_trajectory"]=2
        HDF5.attributes(file)["detector_diagnostics_scope"]="supplied base trajectories; hits and psi sums before pairing"
        HDF5.attributes(file)["pair_operator_convention"]="equal weights; spin0=sum, spin2=phase*difference; common HWP after analyzer rotation"
    end
    HDF5.attributes(file)["coordinate_system"]=cfg["scan"]["output_coordinates"]
    HDF5.attributes(file)["scan_mode"]=cfg["scan"]["mode"]
    if pointing_error_max>0
        SV._write_pointing_error_run_metadata!(file,SV._pointing_error_run_metadata(cfg,pointing_errors,pointing_error_max))
    end
    gain_metadata===nothing || SV._write_gain_run_metadata!(file,gain_metadata)
    angle_metadata===nothing || SV._write_polarization_angle_metadata!(file,angle_metadata)
    if method===:local_signal
        HDF5.attributes(file)["convolution_method"]=String(method)
        HDF5.attributes(file)["map_sky_index"]=[m.sky for m in maps]
    end
    HDF5.attributes(file)["interpolation_anchors"]="analytic anchor pairs evaluated on GPU; no CPU anchor upload"
    HDF5.attributes(file)["weighted_rhs_convention"]=use_hwp ?
        "raw sum w*S, raw sum w*S*exp(2im*(psi+2eta)); eta in each detector beam focal plane" :
        "raw sum w*S, raw sum w*S*exp(2im*psi); HWP absent"
    HDF5.attributes(file)["hwp_enabled"]=use_hwp
    if use_hwp
        SV.write_hwp_provenance(file,get_beam!(beam_cache,first(beam_keys)))
        HDF5.attributes(file)["hwp_fourier_modes_scope"]="first detector; see detector_hwp_modes for all detectors"
    end
    # Variable-length HDF5 strings use a shared heap. Rewriting the same
    # metadata in every block can invalidate already committed metadata when
    # a process is killed before the heap updates reach disk. Modes depend
    # only on the configured beam/HWP, so write them once before any blocks.
    file["detector_hwp_modes"]=[join(string.(use_hwp ? get_beam!(beam_cache,beam_keys[d]).modes : [:constant]),",") for d in eachindex(dets)]
    HDF5.flush(file)
    end
    valid_pixels=sum(read(writer.valid)[done.==1]);resumed_blocks=count(==(1),done)
    timing=Dict("setup"=>time()-setup_started,"coverage"=>0.0,"geometry"=>0.0,"moments"=>0.0,
                "operators"=>0.0,"moment_grouping"=>0.0,"beam_input"=>0.0,"sky_input"=>0.0,"sky_cpu_input"=>0.0,"sky_upload"=>0.0,"sky_contraction"=>0.0,"solve"=>0.0,"ringd"=>0.0)
    counts=Dict("prepass_samples"=>0,"generated_samples"=>0,"selected_hits"=>0,"block_metadata_upload_bytes"=>0,
                "coverage_metadata_bytes"=>0,"cached_metadata_bytes"=>0,"gemm_chunks"=>0,"direct_chunks"=>0,
                "operator_builds"=>0,"beam_applications"=>0,"moment_states"=>0,"moment_basis_builds"=>0,"beam_group_applications"=>0,"sky_batch_uploads"=>0,"ringd_builds"=>0,"hit_checks"=>0)
    if method===:local_signal
        merge!(timing,Dict("local_signal"=>0.0,"signal_read"=>0.0))
        merge!(counts,Dict("local_signal_builds"=>0,"signal_reads"=>0))
    end
    counts["selected_hits"]=sum(read(writer.hits)[done.==1])
    footprint=Dict("max_pixel_block"=>0,"max_moment_bytes"=>0,"max_operator_sum_bytes"=>0,
                   "max_gemm_workspace_bytes"=>0,"max_geometry_bytes"=>0,"max_sky_batch_count"=>0,"max_sky_bank_bytes"=>0)
    footprint["max_gemm_workspace_estimate_bytes"]=0
    method===:local_signal && (footprint["max_local_signal_bytes"]=0)
    cached=Dict{Int,CoverageTable}();coverage_paths=String[]
    start=time();band_records=Any[];last_ringd_ring=0
    observed_beta_max=0.0
    science=reference_science
        if science!==nothing && saved_science===nothing
            write_pointing_science!(file,science)
        end
        for (d,det) in enumerate(dets)
            path=SV.pointing_coverage_path(output_dir,d);push!(coverage_paths,path)
            begin # Every partial/full/worker execution receives an independent hit prepass.
                with_device_plan(plan_cache,d) do plan
                    if resume && ispath(path)
                        cv=load_coverage(path)
                        cv.signature==scan_signature(plan,grid,1) || throw(ArgumentError("cached coverage does not match this observation"))
                    else
                        measurement=pointing_reservation===nothing ? nothing : fingerprint
                        errors=maps===nothing ? [pointing_errors[d]] : unique(m.error for m in maps)
                        elapsed=@elapsed cv=build_coverage(plan,grid,coverage_block;pixel_blocks=work.blocks,
                            pointing_error=first(errors),other_errors=errors[2:end],beta_limit=reserved_mp.beta_max,
                            measurement_fingerprint=measurement)
                        timing["coverage"]+=elapsed;save_coverage(path,cv)
                        counts["prepass_samples"]+=plan.nsamples
                    end
                    if pointing_reservation!==nothing
                        cv.measurement_fingerprint==fingerprint && cv.observed_beta_max!==nothing &&
                            isfinite(cv.observed_beta_max) && 0<=cv.observed_beta_max<=Float64(reserved_mp.beta_max) ||
                            throw(ArgumentError("coverage beta measurement does not belong to this pointing run"))
                        observed_beta_max=max(observed_beta_max,cv.observed_beta_max)
                    end
                    cv.block_size==coverage_block || throw(ArgumentError("coverage time block size differs"))
                    cv.pixel_block_ends==Int32[b.last_pixel for b in work.blocks] || throw(ArgumentError("coverage hit histogram belongs to another pixel-block plan"))
                    length(cv.expected_hits)==length(work.blocks) && all(>=(0),cv.expected_hits) && sum(cv.expected_hits)==plan.nsamples ||
                        throw(ArgumentError("invalid independent prepass hit histogram"))
                    store_expected_hits!(writer,d,cv.expected_hits)
                    bytes=8length(cv.minimum_pixel)+12length(cv.expected_hits);counts["coverage_metadata_bytes"]+=bytes
                    if counts["cached_metadata_bytes"]+bytes<=metadata_budget
                        cached[d]=cv;counts["cached_metadata_bytes"]+=bytes
                    end
                end
            end
        end
        # The full coverage pass has measured every perturbed attitude. Build
        # the numerical table only after the actual interval is fixed.
        if pointing_reservation!==nothing
            if saved_science===nothing
                cp,mp,science=SV._measured_pointing_plan(requested_cp,requested_order,reserved_cp,reserved_mp,
                                                        pointing_atol,observed_beta_max)
                write_pointing_science!(file,science)
            else
                science=saved_science
                observed_beta_max<=Float64(mp.beta_max) ||
                    throw(ArgumentError("regenerated coverage exceeds the saved measured beta interval"))
            end
        end
        setup_table_started=time()
        table=build_wigner_chebyshev_table_cpu(cp,mp)
        if method===:local_signal
            basis=SV._local_signal_basis(table,get_beam!(beam_cache,only(beam_keys)))
        else
            device_table=upload_wigner_table_gpu(table)
        end
        rd=ringd_context(cp;precision=T)
        context=(device=device,table=device_table,ringd=rd)
        timing["setup"]+=time()-setup_table_started
        for (band_number,block) in enumerate(work.blocks)
            band_number in selected_indices || continue
            done[band_number]==1 && continue
            selected_before=counts["selected_hits"];valid_before=valid_pixels
            first_ring,last_ring=block.first_ring,block.last_ring
            first_pixel,last_pixel=block.first_pixel,block.last_pixel
            pixels=first_pixel:last_pixel;pcount=length(pixels)
            if method===:local_signal
                result=with_device_plan(plan_cache,1) do plan
                    local_signal_block!((;cp,mp,T,basis,ringd_context=rd,grid,plan,
                        coverage=haskey(cached,1) ? cached[1] : load_coverage(coverage_paths[1]),
                        maps,bank,sky_cache,batch_size,l_tile,writer,weight=only(weights),gain_error=only(gain_errors),
                        gain_delta,rcond=Float64(c["rcond"]),selection,chunk_capacity,timing,counts,footprint),band_number,block)
                end
                counts["selected_hits"]+=result.hits;valid_pixels+=result.valid
            else
            terms_per_l=3*(2Int(context.table.Mmax)+1);all_terms=terms_per_l*(cp.lstop-cp.lstart+1)
            owned=CuArray[]
            own(a)=(push!(owned,a);a)
            try
                e_sum=own(CUDA.zeros(Complex{T},all_terms,1,pcount,2))
                w_sum=own(CUDA.zeros(Float64,pcount));h2_sum=own(CUDA.zeros(ComplexF64,pcount));h4_sum=own(CUDA.zeros(ComplexF64,pcount))
                footprint["max_pixel_block"]=max(footprint["max_pixel_block"],pcount)
                footprint["max_operator_sum_bytes"]=max(footprint["max_operator_sum_bytes"],sizeof(e_sum))
                # Only identical beam indices share raw sums. Different beams
                # are applied separately, then their operators enter E_sum.
                for group in groups
                    input_elapsed=@elapsed begin
                        if pair_mode===:none
                            blm=get_beam!(beam_cache,beam_keys[first(group)])
                            pair_polarization=nothing
                        else
                            channels=get_pair_beams!(beam_cache,beam_keys[first(group)])
                            blm=channels.intensity;pair_polarization=channels.polarization
                        end
                    end
                    timing["beam_input"]+=input_elapsed
                    modes=use_hwp ? blm.modes : [:constant]
                    components=use_hwp ? blm.components : [blm]
                    polarization_components=pair_mode===:none ? nothing :
                        (use_hwp ? pair_polarization.components : [pair_polarization])
                    first(modes)==:constant || error("first HWP mode must preserve detector hit statistics")
                    batch_state=RawMomentBatch(mp,pixels;modes,demodulate_hwp=use_hwp)
                    group_sums=CuArray[]
                    difference_batch=nothing
                    difference_group_sums=CuArray[]
                    try
                        if any(d->SV._gain_has_difference(gain_errors[d]),group)
                            difference_batch=RawMomentBatch(mp,pixels;modes,demodulate_hwp=use_hwp)
                        end
                        if length(group)>1
                            for state in batch_state.states
                                push!(group_sums,CUDA.zeros(ComplexF64,size(state.sums)))
                                if difference_batch!==nothing
                                    push!(difference_group_sums,CUDA.zeros(ComplexF64,size(state.sums)))
                                end
                            end
                        end
                        bytes=sum(sizeof(state.sums) for state in batch_state.states)+sum(sizeof,group_sums;init=0)
                        if difference_batch!==nothing
                            bytes+=sum(sizeof(state.sums) for state in difference_batch.states)+sum(sizeof,difference_group_sums;init=0)
                        end
                        footprint["max_moment_bytes"]=max(footprint["max_moment_bytes"],bytes)
                        counts["beam_group_applications"]+=1
                        for (detector_number,d) in enumerate(group)
                            if detector_number!=1
                                reset_batch!(batch_state)
                                difference_batch===nothing || reset_batch!(difference_batch)
                            end
                            with_device_plan(plan_cache,d) do plan
                                counts["moment_states"]+=length(modes)*(SV._gain_has_difference(gain_errors[d]) ? 2 : 1)
                                cv=haskey(cached,d) ? cached[d] : load_coverage(coverage_paths[d])
                                ids=selection==:coverage ? selected_blocks(cv,plan,grid,pixels) : Int32[]
                                time_block=cv.block_size
                                batches=selection==:coverage ?
                                    [view(ids,i:min(i+chunk_capacity÷time_block-1,length(ids))) for i in 1:(chunk_capacity÷time_block):length(ids)] :
                                    [i:min(i+chunk_capacity-1,plan.nsamples) for i in 1:chunk_capacity:plan.nsamples]
                                for batch in batches
                                    geometry_options=(;pointing_error=pointing_errors[d],beta_limit=mp.beta_max,gain_error=gain_errors[d],gain_delta)
                                    elapsed=@elapsed chunk=selection==:coverage ?
                                        geometry_blocks(plan,grid,batch,time_block;geometry_options...) :
                                        geometry_chunk(plan,grid,batch;geometry_options...)
                                    timing["geometry"]+=elapsed;counts["generated_samples"]+=length(chunk.pixel)
                                    selection==:coverage && (counts["block_metadata_upload_bytes"]+=4length(batch))
                                    footprint["max_geometry_bytes"]=max(footprint["max_geometry_bytes"],sum(sizeof,values(chunk))+4)
                                    try
                                        elapsed=@elapsed result=add_chunk!(batch_state,chunk;workspace_limit=workspace_limit,
                                            signal_gain=get(chunk,:gain_mean,nothing))
                                        timing["moments"]+=elapsed;counts["selected_hits"]+=result.selected_hits
                                        if hasproperty(chunk,:gain_diff)
                                            elapsed=@elapsed difference_result=add_chunk!(difference_batch,chunk;workspace_limit=workspace_limit,
                                                signal_gain=chunk.gain_diff)
                                            difference_result.selected_hits==result.selected_hits || error("gain difference selected different hits")
                                            timing["moments"]+=elapsed
                                            difference_result.method!=:empty && (counts["moment_basis_builds"]+=1)
                                            difference_result.method==:gemm && (counts["gemm_chunks"]+=1)
                                            difference_result.method==:direct && (counts["direct_chunks"]+=1)
                                            footprint["max_gemm_workspace_estimate_bytes"]=max(footprint["max_gemm_workspace_estimate_bytes"],difference_result.workspace_bytes)
                                            difference_result.method==:gemm && (footprint["max_gemm_workspace_bytes"]=max(footprint["max_gemm_workspace_bytes"],difference_result.workspace_bytes))
                                        end
                                        result.method!=:empty && (counts["moment_basis_builds"]+=1)
                                        result.method==:gemm && (counts["gemm_chunks"]+=1)
                                        result.method==:direct && (counts["direct_chunks"]+=1)
                                        footprint["max_gemm_workspace_estimate_bytes"]=max(footprint["max_gemm_workspace_estimate_bytes"],result.workspace_bytes)
                                        result.method==:gemm && (footprint["max_gemm_workspace_bytes"]=max(footprint["max_gemm_workspace_bytes"],result.workspace_bytes))
                                    finally;free_chunk!(chunk);end
                                end
                                state=first(batch_state.states);hits=Array(state.hits)
                                expected_hits=writer.expected[band_number,d]
                                sum(hits)==expected_hits || error("pixel block $band_number detector $d missed samples: actual=$(sum(hits)), expected=$expected_hits")
                                counts["hit_checks"]+=1
                                ds.hits[pixels,d]=hits;ds.det_psi2[pixels,d]=Array(state.psi2);ds.det_psi4[pixels,d]=Array(state.psi4)
                                if gain_errors[d]===nothing && !gain_delta
                                    Array(state.sums[1,1,mp.kappa+1,mp.nmax+1,:])==Complex{T}.(hits) || error("constant raw moment differs from integer hit counts")
                                end
                                if pair_mode===:none
                                    w_sum .+=weights[d].*state.hits;h2_sum .+=weights[d].*state.psi2;h4_sum .+=weights[d].*state.psi4
                                else
                                    # Equal orthogonal analyzers have zero h2. Their
                                    # h4 phases agree: +1 for Q, -1 for U, with/without HWP.
                                    w_sum .+=(2weights[d]).*state.hits
                                    h4_sum .+=((pair_mode===:qpair ? 2 : -2)*weights[d]).*state.psi4
                                end
                                if !isempty(group_sums)
                                    elapsed=@elapsed begin
                                        add_group_moments!(group_sums,batch_state.states,weights[d])
                                        if difference_batch!==nothing
                                            add_group_moments!(difference_group_sums,difference_batch.states,weights[d])
                                        end
                                        CUDA.synchronize()
                                    end
                                    timing["moment_grouping"]+=elapsed
                                end
                            end
                        end
                        if T===Float32 && !isempty(group_sums)
                            elapsed=@elapsed begin
                                sums=operator_group_moments!(batch_state.states,group_sums)
                                difference_sums=difference_batch===nothing ? nothing :
                                    operator_group_moments!(difference_batch.states,difference_group_sums)
                                CUDA.synchronize()
                            end
                            timing["moment_grouping"]+=elapsed
                        else
                            sums=operator_group_moments!(batch_state.states,group_sums)
                            difference_sums=difference_batch===nothing ? nothing :
                                operator_group_moments!(difference_batch.states,difference_group_sums)
                        end
                        weight=isempty(group_sums) ? weights[only(group)] : 1.0
                        elapsed=@elapsed begin
                            # Common gain keeps the usual pair sum/difference.
                            # Differential gain interchanges the two channels:
                            # (g+ I + g- P, g+ P + g- I).
                            if gain_delta && all(d->SV._gain_mean_is_zero(gain_errors[d]),group)
                                moment_sets=difference_sums===nothing ? () : ((difference_sums,true),)
                            else
                                moment_sets=difference_sums===nothing ? ((sums,false),) :
                                    ((sums,false),(difference_sums,true))
                            end
                            for (moment_set,swapped) in moment_sets, (mode_index,(raw,beam_component)) in enumerate(zip(moment_set,components))
                                for lf in cp.lstart:l_tile:cp.lstop
                                    ll=min(lf+l_tile-1,cp.lstop)
                                    kernel=build_effective_kernel_gpu(context.table,raw,lf,ll)
                                    counts["operator_builds"]+=1;effective=nothing
                                    try
                                        terms=((lf-cp.lstart)*terms_per_l+1):((ll-cp.lstart+1)*terms_per_l)
                                        if pair_mode===:none
                                            effective=apply_beams_gemm_gpu(context.table,kernel,beam_component,lf,ll)
                                            counts["beam_applications"]+=1
                                            add_detector_operator!(e_sum,effective,first(terms),weight)
                                        else
                                            if channels.intensity_active[mode_index]
                                                effective=apply_beams_gemm_gpu(context.table,kernel,beam_component,lf,ll)
                                                counts["beam_applications"]+=1
                                                add_pair_channel!(e_sum,effective,first(terms),weight,swapped ? 2 : 1,swapped ? pair_phase : 1)
                                                CUDA.unsafe_free!(effective);effective=nothing
                                            end
                                            if channels.polarization_active[mode_index]
                                                effective=apply_beams_gemm_gpu(context.table,kernel,
                                                    polarization_components[mode_index],lf,ll)
                                                counts["beam_applications"]+=1
                                                add_pair_channel!(e_sum,effective,first(terms),weight,swapped ? 1 : 2,swapped ? 1 : pair_phase)
                                            end
                                        end
                                    finally
                                        effective===nothing || CUDA.unsafe_free!(effective);CUDA.unsafe_free!(kernel)
                                    end
                                end
                            end
                            CUDA.synchronize()
                        end
                        timing["operators"]+=elapsed
                    finally
                        try
                            free!(batch_state)
                            difference_batch===nothing || free!(difference_batch)
                        finally
                            foreach(CUDA.unsafe_free!,group_sums)
                            foreach(CUDA.unsafe_free!,difference_group_sums)
                        end
                    end
                end
                weights_band=Array(w_sum);h2_band=Array(h2_sum);h4_band=Array(h4_sum)
                ds.weight[pixels]=weights_band
                valid=weights_band.>0
                denominator=ifelse.(valid,weights_band,1.0)
                ds.h2[pixels]=h2_band./denominator
                ds.h4[pixels]=h4_band./denominator
                solve_before=timing["solve"];input_before=timing["sky_input"];ringd_before=timing["ringd"]
                elapsed=@elapsed for sky_indices in sky_batches(bank,batch_size)
                    sky_cp=ConvolutionParams(cp;numofsky=length(sky_indices))
                    cpu_input_elapsed=@elapsed packed=get_sky!(sky_cache,sky_cp,sky_indices)
                    upload_elapsed=@elapsed begin
                        device_alm=GPUAlm{T}(CuArray(packed),sky_cp.lstart,sky_cp.lstop,sky_cp.lmax,length(sky_indices))
                        CUDA.synchronize()
                    end
                    timing["sky_cpu_input"]+=cpu_input_elapsed;timing["sky_upload"]+=upload_elapsed
                    timing["sky_input"]+=cpu_input_elapsed+upload_elapsed
                    counts["sky_batch_uploads"]+=1
                    footprint["max_sky_batch_count"]=max(footprint["max_sky_batch_count"],length(sky_indices))
                    footprint["max_sky_bank_bytes"]=max(footprint["max_sky_bank_bytes"],sizeof(device_alm.values))
                    try
                    for ring in first_ring:last_ring
                    geo=ring_geometry(cp,ring)
                    destination=max(geo.first_pixel,first_pixel):min(geo.first_pixel+geo.pixel_count-1,last_pixel)
                    local_range=(first(destination)-first_pixel+1):(last(destination)-first_pixel+1)
                    positions=(first(destination)-geo.first_pixel+1):(last(destination)-geo.first_pixel+1)
                    active=acc=nothing
                    fft_cache=SV._SkyRingFFTPlanCache()
                    try
                        active=ActiveRingPixels(Int32.(collect(positions)),geo.pixel_count)
                        acc=CUDA.zeros(Complex{T},length(sky_indices),1,length(destination),2)
                        if last_ringd_ring!=ring
                            ringd_elapsed=@elapsed ringd=ringd_blocks_recursion_gpu!(context.ringd,cp,geo.theta)
                            timing["ringd"]+=ringd_elapsed;counts["ringd_builds"]+=1;last_ringd_ring=ring
                        else
                            ringd=context.ringd.ringd
                        end
                        for lf in cp.lstart:l_tile:cp.lstop
                            ll=min(lf+l_tile-1,cp.lstop)
                            terms=((lf-cp.lstart)*terms_per_l+1):((ll-cp.lstart+1)*terms_per_l)
                            sky=selected_sky=effective=nothing
                            try
                                sky=build_sky_ring_gpu(sky_cp,ringd,device_alm,geo.phi_pixels,lf,ll;plan_cache=fft_cache)
                                selected_sky=select_active_sky_ring_gpu(sky,active)
                                effective=copy_operator_tile(e_sum,terms,local_range)
                                accumulate_convolution_tile_gemm_gpu!(acc,selected_sky,effective)
                            finally
                                selected_sky===nothing || free_active_sky_ring!(selected_sky,sky)
                                sky===nothing || CUDA.unsafe_free!(sky)
                                effective===nothing || CUDA.unsafe_free!(effective)
                            end
                        end
                        rhs=Array(acc)
                        ds.rhs[destination,:,sky_indices]=permutedims(rhs[:,1,:,:],(2,3,1))
                        solving=@elapsed m,ic=solve_raw(rhs,weights_band[local_range],h2_band[local_range],h4_band[local_range],Float64(c["rcond"]))
                        timing["solve"]+=solving
                        ds.map[destination,:,sky_indices]=permutedims(m,(3,2,1));ds.ic[destination]=ic
                        first(sky_indices)==1 && (valid_pixels+=count(isfinite,m[1,1,:]))
                    finally
                        CUDA.synchronize();SV._release_sky_ring_fft_plans!(fft_cache)
                        acc===nothing || CUDA.unsafe_free!(acc)
                        active===nothing || CUDA.unsafe_free!(active.positions)
                    end
                end
                    finally
                        CUDA.synchronize();CUDA.unsafe_free!(device_alm.values)
                    end
                end
                timing["sky_contraction"]+=elapsed-(timing["solve"]-solve_before)-(timing["sky_input"]-input_before)-(timing["ringd"]-ringd_before)
            finally
                CUDA.synchronize();foreach(CUDA.unsafe_free!,owned)
            end
            end
            commit_block!(writer,band_number,counts["selected_hits"]-selected_before,valid_pixels-valid_before;hit_checked=true)
            done[band_number]=1
            progress_callback===nothing || progress_callback((;block=band_number,first_pixel,last_pixel))
            reclaim_per_band && CUDA.reclaim()
            push!(band_records,Dict("first_ring"=>first_ring,"last_ring"=>last_ring,"pixel_count"=>pcount,"wall_seconds"=>time()-start))
            generated=counts["generated_samples"]
            println("band $band_number rings $first_ring:$last_ring complete; generated=$generated wall=$(round(time()-wall_started;digits=1))s");flush(stdout)
        end
        complete=all(==(1),done)
        expected_samples=sum(obs.n_samples for obs in observations)
        complete && counts["selected_hits"]!=expected_samples && error("selected hit total differs from all observation samples")
        run_state[1]=UInt8(complete ? 1 : 3)
        HDF5.flush(file)
        wall=time()-wall_started
        summary=Dict("status"=>"computed","complete"=>complete,
                     "wall_seconds"=>wall,"started_unix"=>wall_started,"finished_unix"=>time(),
                     "reclaim_per_band"=>reclaim_per_band,"timing_seconds"=>timing,"counts"=>counts,
                     "footprint_payload_bytes"=>footprint,"band_rings"=>band_rings,"coverage_block"=>coverage_block,
                     "selection"=>String(selection),"convolution_method"=>String(method),"num_skies"=>nsky,"num_maps"=>nmaps,"sky_batch_size"=>batch_size,"chunk_capacity"=>chunk_capacity,"l_tile"=>l_tile,
                     "detector_order"=>detector_order,"group_beams"=>group_beams,"detector_groups"=>groups,"moment_buffers"=>moment_buffers,"group_moment_buffers"=>group_moment_buffers,"group_moment_precision"=>group_moment_buffers>0 ? "Float64" : "none","valid_pixels"=>valid_pixels,"bands"=>band_records,
                     "hwp_enabled"=>use_hwp,"hwp_response"=>cfg["scan"]["hwp"],
                     "detector_pair"=>String(pair_mode),"analyzers_per_trajectory"=>pair_mode===:none ? 1 : 2,
                     "precision"=>string(T),"statistics_precision"=>"Float64","beta_max"=>Float64(mp.beta_max),
                     "kappa"=>mp.kappa,"beta_order"=>mp.beta_order,
                     "sky_bank"=>sky_cache_summary(sky_cache),"beam_bank"=>cache_summary(beam_cache),"plan_cache"=>plan_cache_summary(plan_cache),"run_fingerprint"=>fingerprint,"resumed_blocks"=>resumed_blocks,
                     "device"=>device,"partition_rank"=>rank,"partition_count"=>parts,
                     "completed_blocks"=>count(==(1),done),"planned_blocks"=>length(work.blocks),
                     "planned_max_pixels"=>work.max_pixels,"estimated_peak_bytes"=>work.estimated_peak_bytes,
                     "device_budget_bytes"=>work.budget_bytes,"block_plan_source"=>resume ? "checkpoint" : reference!==nothing ? "reference" : execution_plan===nothing ? "automatic" : "parameter_planner",
                     "requested_l_tile"=>requested_l_tile,"requested_max_pixels"=>max_pixels,
                     "streamed_output"=>true,"saved_sufficient_statistics"=>true,
                     "disk_space"=>disk===nothing ? Dict("checked"=>false) : SV.disk_space_summary(disk))
        if pointing_error_max>0
            summary["pointing_error"]=SV._pointing_error_run_metadata(cfg,pointing_errors,pointing_error_max)
        end
        science===nothing || (summary["pointing_science"]=science)
        gain_metadata===nothing || (summary["gain_error"]=gain_metadata)
        angle_metadata===nothing || (summary["polarization_angle_error"]=angle_metadata)
        open(summary_path,"w") do io;TOML.print(io,summary);end
        completed=true
        return summary
    finally
        try
            if writer!==nothing
                try
                    completed || (writer.state[1]=UInt8(2);HDF5.flush(writer.file))
                finally
                    close_checkpoint!(writer)
                end
            end
        finally
            try
                try
                    plan_cache===nothing || close!(plan_cache)
                finally
                    grid===nothing || close!(grid)
                    rd===nothing || free_ringd_context!(rd)
                end
            finally
                basis===nothing || foreach(CUDA.unsafe_free!,SV._local_signal_arrays(basis))
                if device_table!==nothing
                    CUDA.unsafe_free!(device_table.coefficients);CUDA.unsafe_free!(device_table.pair_lookup)
                end
                CUDA.device!(previous)
            end
        end
    end
end

include("parameter_plan.jl")
end
