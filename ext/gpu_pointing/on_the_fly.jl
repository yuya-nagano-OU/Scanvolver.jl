include("pixel_blocks.jl")
include("sky_bank.jl")
module GPUOnTheFly

using CUDA,Falcons,Scanvolver,Healpix,HDF5,TOML,LinearAlgebra
using ..FalconsDeviceAdapter,..GPUPointingGeometry,..GPURawMoments,..GPUTimeBlocks
using ..GPUWorkPlanning,..StreamingSkyBank
const SV=Scanvolver
export convolve_case,observation,save_coverage,load_coverage

function coordinate_system(cfg)
    frame=cfg["scan"]["output_coordinates"]
    frame==cfg["harmonics"]["coordinates"] || throw(ArgumentError("sky and pointing coordinates must match"))
    frame=="Ecliptic" && return Ecliptic
    frame=="Galactic" && return Galactic
    throw(ArgumentError("unsupported coordinate system: $frame"))
end

function observation(cfg,det)
    mode=cfg["scan"]["mode"]
    mode in ("exact","interpolated") || throw(ArgumentError("unknown scan mode: $mode"))
    cfg["scan"]["hwp"]=="none" || throw(ArgumentError("HWP support is a later extension"))
    coordinate_system(cfg)
    scan,inst=satellite_preset(Symbol(cfg["scan"]["preset"]))
    q=detector_quat(deg2rad(det["focal_theta_deg"]),deg2rad(det["focal_phi_deg"]);ψ=deg2rad(det["orientation_deg"]))
    iszero(det["pol_angle_rad"]) || throw(ArgumentError("put the polarization orientation in the detector quaternion"))
    info=DetectorInfo(name=det["name"],sampling_rate_hz=Float64(cfg["scan"]["sampling_rate_hz"]),quat=q,pol_angle_rad=0.0)
    delta=mode=="exact" ? nothing : Float64(cfg["scan"]["delta_time_s"])
    origin=Float64(get(cfg["scan"],"start_time_simulation_s",det["start_time_s"]))
    return Observation(scan,inst,info;start_time_s=Float64(det["start_time_s"]),duration_s=Float64(det["duration_s"]),
                       delta_time_s=delta,start_time_simulation_s=origin)
end

function save_coverage(path,table)
    ispath(path) && error("refusing overwrite $path")
    h5open(path,"w") do f
        f["minimum_pixel"]=table.minimum_pixel;f["maximum_pixel"]=table.maximum_pixel
        a=HDF5.attributes(f);a["block_size"]=table.block_size
        a["signature"]=sprint(io->TOML.print(io,table.signature))
    end
end

function load_coverage(path)
    return h5open(path,"r") do f
        a=HDF5.attributes(f)
        CoverageTable(TOML.parse(read(a["signature"])),Int(read(a["block_size"])),read(f["minimum_pixel"]),read(f["maximum_pixel"]))
    end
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

function convolve_case(args...;kwargs...)
    previous=CUDA.device()
    try
        return _convolve_case(args...;kwargs...)
    finally
        CUDA.device!(previous)
    end
end

function _convolve_case(cfg,input_dir,output_dir;band_rings::Int=4,coverage_block::Int=128,
                       chunk_capacity::Int=1<<18,l_tile::Int=8,device::Int=0,
                       selection::Symbol=:coverage,detector_order=collect(eachindex(cfg["detector"])),
                       metadata_budget::Int=256<<20,workspace_limit::Int=512<<20,
                       reclaim_per_band::Bool=true,sky_batch_size::Int=8,
                       max_pixels::Int=typemax(Int),device_budget_bytes::Int=0,
                       band_limit::Int=typemax(Int))
    wall_started=time()
    assert_pinned_environment()
    selection in (:coverage,:full) || throw(ArgumentError("unknown selector"))
    band_rings>0 && l_tile>0 && chunk_capacity>=coverage_block>0 || throw(ArgumentError("invalid block dimensions"))
    sky_batch_size>0 || throw(ArgumentError("sky_batch_size must be positive"))
    metadata_budget>=0 && workspace_limit>=0 && device_budget_bytes>=0 || throw(ArgumentError("budgets must be nonnegative"))
    sort(detector_order)==collect(eachindex(cfg["detector"])) || throw(ArgumentError("detector order must be a permutation"))
    mkpath(output_dir)
    target=joinpath(output_dir,"maps.h5");summary_path=joinpath(output_dir,"summary.toml")
    any(ispath,(target,summary_path)) && error("refusing overwrite")
    previous=CUDA.device();CUDA.device!(device)
    h,c=cfg["harmonics"],cfg["convolution"];dets=cfg["detector"];ndet=length(dets)
    c["precision"]=="Float64" || throw(ArgumentError("this reference pipeline is explicitly Float64"))
    isfinite(c["rcond"]) && 0<=c["rcond"]<1 || throw(ArgumentError("invalid reciprocal-condition threshold"))
    weights=Float64[d["weight"] for d in dets]
    all(w->isfinite(w)&&w>0,weights) || throw(ArgumentError("detector weights must be positive and finite"))
    bank=H5SkyBank(joinpath(input_dir,"sky_alm.h5"),h["lmax"])
    raw_blm=h5read(joinpath(input_dir,"beam_alm.h5"),"blm_teb")
    nsky=bank.nsky
    batch_size=min(nsky,sky_batch_size)
    cp=ConvolutionParams(nside_output=h["nside"],lstart=0,lstop=h["lmax"],lmax=h["lmax"],numofsky=batch_size,numofbeam=1,bnmax=h["bnmax"],κ=c["kappa"])
    beam_indices=Int[get(det,"beam_index",d) for (d,det) in enumerate(dets)]
    all(i->1<=i<=size(raw_blm,3),beam_indices) || throw(ArgumentError("invalid beam index"))
    beam_cache=Dict(i=>prepare_blm(cp,[permutedims(raw_blm[:,:,i],(2,1))];precision=Float64) for i in unique(beam_indices))
    blms=[beam_cache[i] for i in beam_indices]
    mp=automatic_scan_plan(cp;beta_order=c["beta_order"],precision=Float64)
    available_budget=floor(Int,0.8*CUDA.free_memory())
    device_budget_bytes=device_budget_bytes>0 ? min(device_budget_bytes,available_budget) : available_budget
    work=plan_pixel_blocks(cp,mp;band_rings,max_pixels,budget_bytes=device_budget_bytes,
                           chunk_capacity,l_tile,workspace_limit)
    l_tile=work.l_tile
    setup_started=wall_started
    table=build_wigner_chebyshev_table_cpu(cp,mp)
    context=(device=device,table=upload_wigner_table_gpu(table),ringd=ringd_context(cp;precision=Float64))
    grid=PixelGrid(h["nside"])
    npix=12h["nside"]^2
    file=h5open(target,"w")
    ds=(map=create_dataset(file,"map",Float64,(npix,3,nsky);chunk=(min(1024,npix),3,min(nsky,8)),fill_value=NaN),
        hits=create_dataset(file,"hits",Int64,(npix,ndet);chunk=(min(1024,npix),1)),
        det_psi2=create_dataset(file,"detector_psi2_sum",ComplexF64,(npix,ndet);chunk=(min(1024,npix),1)),
        det_psi4=create_dataset(file,"detector_psi4_sum",ComplexF64,(npix,ndet);chunk=(min(1024,npix),1)),
        rhs=create_dataset(file,"weighted_rhs",ComplexF64,(npix,2,nsky);chunk=(min(1024,npix),2,min(nsky,8))),
        weight=create_dataset(file,"weight_sum",Float64,(npix,);chunk=(min(1024,npix),)),
        h2=create_dataset(file,"h2",ComplexF64,(npix,);chunk=(min(1024,npix),)),
        h4=create_dataset(file,"h4",ComplexF64,(npix,);chunk=(min(1024,npix),)),
        ic=create_dataset(file,"inverse_condition",Float64,(npix,);chunk=(min(1024,npix),)))
    file["run_state"]=UInt8[0]
    run_state=file["run_state"]
    HDF5.attributes(file)["run_state_codes"]="0=running,1=complete,2=failed,3=partial"
    HDF5.attributes(file)["input_pointing_cache_required"]=false
    HDF5.attributes(file)["precision"]="Float64"
    HDF5.attributes(file)["sky_batch_size"]=batch_size
    HDF5.attributes(file)["detector_weights"]=weights
    HDF5.attributes(file)["detectors"]=join([d["name"] for d in dets],",")
    HDF5.attributes(file)["coordinate_system"]=cfg["scan"]["output_coordinates"]
    HDF5.attributes(file)["scan_mode"]=cfg["scan"]["mode"]
    HDF5.attributes(file)["interpolation_anchors"]="analytic anchor pairs evaluated on GPU; no CPU anchor upload"
    HDF5.attributes(file)["weighted_rhs_convention"]="raw sum w*S, raw sum w*S*exp(2im*psi); HWP absent"
    valid_pixels=0;completed=false
    timing=Dict("setup"=>time()-setup_started,"coverage"=>0.0,"geometry"=>0.0,"moments"=>0.0,
                "operators"=>0.0,"sky_input"=>0.0,"sky_contraction"=>0.0,"solve"=>0.0)
    counts=Dict("prepass_samples"=>0,"generated_samples"=>0,"selected_hits"=>0,"block_metadata_upload_bytes"=>0,
                "coverage_metadata_bytes"=>0,"cached_metadata_bytes"=>0,"gemm_chunks"=>0,"direct_chunks"=>0,
                "operator_builds"=>0,"moment_states"=>0,"sky_batch_uploads"=>0)
    footprint=Dict("max_pixel_block"=>0,"max_moment_bytes"=>0,"max_operator_sum_bytes"=>0,
                   "max_gemm_workspace_bytes"=>0,"max_geometry_bytes"=>0,"max_sky_batch_count"=>0,"max_sky_bank_bytes"=>0)
    footprint["max_gemm_workspace_estimate_bytes"]=0
    cached=Dict{Int,CoverageTable}();coverage_paths=String[]
    start=time();band_records=Any[]
    try
        for (d,det) in enumerate(dets)
            path=joinpath(output_dir,"coverage_$(d).h5");push!(coverage_paths,path)
            if selection==:coverage
                plan=DevicePlan(observation(cfg,det);coordinates=coordinate_system(cfg),max_chunk_samples=chunk_capacity)
                try
                    elapsed=@elapsed cv=build_coverage(plan,grid,coverage_block)
                    timing["coverage"]+=elapsed;save_coverage(path,cv)
                    bytes=8length(cv.minimum_pixel);counts["coverage_metadata_bytes"]+=bytes
                    counts["prepass_samples"]+=plan.nsamples
                    if counts["cached_metadata_bytes"]+bytes<=metadata_budget
                        cached[d]=cv;counts["cached_metadata_bytes"]+=bytes
                    end
                finally;close!(plan);end
            end
        end
        for (band_number,block) in enumerate(work.blocks)
            band_number>band_limit && break
            first_ring,last_ring=block.first_ring,block.last_ring
            first_pixel,last_pixel=block.first_pixel,block.last_pixel
            pixels=first_pixel:last_pixel;pcount=length(pixels)
            terms_per_l=3*(2Int(context.table.Mmax)+1);all_terms=terms_per_l*(cp.lstop-cp.lstart+1)
            e_sum=CUDA.zeros(ComplexF64,all_terms,1,pcount,2)
            w_sum=CUDA.zeros(Float64,pcount);h2_sum=CUDA.zeros(ComplexF64,pcount);h4_sum=similar(h2_sum);fill!(h4_sum,0)
            footprint["max_pixel_block"]=max(footprint["max_pixel_block"],pcount)
            footprint["max_operator_sum_bytes"]=max(footprint["max_operator_sum_bytes"],sizeof(e_sum))
            try
                # Detector outside l tile: only this detector's raw moments reside.
                for d in detector_order
                    plan=DevicePlan(observation(cfg,dets[d]);coordinates=coordinate_system(cfg),max_chunk_samples=chunk_capacity)
                    state=RawMomentState(mp,pixels)
                    counts["moment_states"]+=1
                    try
                        footprint["max_moment_bytes"]=max(footprint["max_moment_bytes"],sizeof(state.sums))
                        ids=if selection==:coverage
                            cv=haskey(cached,d) ? cached[d] : load_coverage(coverage_paths[d])
                            selected_blocks(cv,plan,grid,pixels)
                        else
                            Int32[]
                        end
                        batches=selection==:coverage ?
                            [view(ids,i:min(i+chunk_capacity÷coverage_block-1,length(ids))) for i in 1:(chunk_capacity÷coverage_block):length(ids)] :
                            [i:min(i+chunk_capacity-1,plan.nsamples) for i in 1:chunk_capacity:plan.nsamples]
                        for batch in batches
                            elapsed=@elapsed chunk=selection==:coverage ? geometry_blocks(plan,grid,batch,coverage_block) : geometry_chunk(plan,grid,batch)
                            timing["geometry"]+=elapsed;counts["generated_samples"]+=length(chunk.pixel)
                            selection==:coverage && (counts["block_metadata_upload_bytes"]+=4length(batch))
                            footprint["max_geometry_bytes"]=max(footprint["max_geometry_bytes"],40length(chunk.pixel)+4)
                            try
                                elapsed=@elapsed result=add_chunk!(state,chunk;workspace_limit=workspace_limit)
                                timing["moments"]+=elapsed;counts["selected_hits"]+=result.selected_hits
                                result.method==:gemm && (counts["gemm_chunks"]+=1)
                                result.method==:direct && (counts["direct_chunks"]+=1)
                                footprint["max_gemm_workspace_estimate_bytes"]=max(footprint["max_gemm_workspace_estimate_bytes"],result.workspace_bytes)
                                result.method==:gemm && (footprint["max_gemm_workspace_bytes"]=max(footprint["max_gemm_workspace_bytes"],result.workspace_bytes))
                            finally;free_chunk!(chunk);end
                        end
                        hits=Array(state.hits);ds.hits[pixels,d]=hits
                        ds.det_psi2[pixels,d]=Array(state.psi2);ds.det_psi4[pixels,d]=Array(state.psi4)
                        @assert maximum(abs.(Array(state.sums[1,1,mp.kappa+1,mp.nmax+1,:]).-hits))==0
                        w_sum .+= weights[d].*state.hits;h2_sum .+=weights[d].*state.psi2;h4_sum .+=weights[d].*state.psi4
                        elapsed=@elapsed begin
                          for lf in cp.lstart:l_tile:cp.lstop
                            ll=min(lf+l_tile-1,cp.lstop)
                            kernel=build_effective_kernel_gpu(context.table,state.sums,lf,ll)
                            counts["operator_builds"]+=1
                            effective=nothing
                            try
                                effective=apply_beams_gemm_gpu(context.table,kernel,blms[d],lf,ll)
                                terms=((lf-cp.lstart)*terms_per_l+1):((ll-cp.lstart+1)*terms_per_l)
                                @views e_sum[terms,:,:,:].+=weights[d].*effective
                            finally
                                effective===nothing || CUDA.unsafe_free!(effective)
                                CUDA.unsafe_free!(kernel)
                            end
                          end
                          CUDA.synchronize()
                        end
                        timing["operators"]+=elapsed
                    finally;free!(state);close!(plan);end
                end
                weights_band=Array(w_sum);h2_band=Array(h2_sum);h4_band=Array(h4_sum)
                ds.weight[pixels]=weights_band
                valid=weights_band.>0
                denominator=ifelse.(valid,weights_band,1.0)
                ds.h2[pixels]=h2_band./denominator
                ds.h4[pixels]=h4_band./denominator
                solve_before=timing["solve"];input_before=timing["sky_input"]
                elapsed=@elapsed for sky_indices in sky_batches(bank,batch_size)
                    sky_cp=ConvolutionParams(cp;numofsky=length(sky_indices))
                    input_elapsed=@elapsed begin
                        prepared=load_sky_batch(bank,sky_cp,sky_indices;precision=Float64)
                        device_alm=upload_alm_gpu(prepared)
                        CUDA.synchronize()
                    end
                    timing["sky_input"]+=input_elapsed
                    counts["sky_batch_uploads"]+=1
                    footprint["max_sky_batch_count"]=max(footprint["max_sky_batch_count"],length(sky_indices))
                    footprint["max_sky_bank_bytes"]=max(footprint["max_sky_bank_bytes"],sizeof(device_alm.values))
                    try
                    for ring in first_ring:last_ring
                    geo=ring_geometry(cp,ring)
                    destination=max(geo.first_pixel,first_pixel):min(geo.first_pixel+geo.pixel_count-1,last_pixel)
                    local_range=(first(destination)-first_pixel+1):(last(destination)-first_pixel+1)
                    positions=(first(destination)-geo.first_pixel+1):(last(destination)-geo.first_pixel+1)
                    active=ActiveRingPixels(Int32.(collect(positions)),geo.pixel_count)
                    acc=CUDA.zeros(ComplexF64,length(sky_indices),1,length(destination),2)
                    fft_cache=SV._SkyRingFFTPlanCache()
                    try
                        ringd=ringd_blocks_recursion_gpu!(context.ringd,cp,geo.theta)
                        for lf in cp.lstart:l_tile:cp.lstop
                            ll=min(lf+l_tile-1,cp.lstop)
                            terms=((lf-cp.lstart)*terms_per_l+1):((ll-cp.lstart+1)*terms_per_l)
                            sky=build_sky_ring_gpu(sky_cp,ringd,device_alm,geo.phi_pixels,lf,ll;plan_cache=fft_cache)
                            selected_sky=select_active_sky_ring_gpu(sky,active)
                            effective=copy(view(e_sum,terms,:,local_range,:))
                            try;accumulate_convolution_tile_gemm_gpu!(acc,selected_sky,effective)
                            finally
                                free_active_sky_ring!(selected_sky,sky);CUDA.unsafe_free!(sky);CUDA.unsafe_free!(effective)
                            end
                        end
                        rhs=Array(acc)
                        ds.rhs[destination,:,sky_indices]=permutedims(rhs[:,1,:,:],(2,3,1))
                        solving=@elapsed m,ic=solve_raw(rhs,weights_band[local_range],h2_band[local_range],h4_band[local_range],Float64(c["rcond"]))
                        timing["solve"]+=solving
                        ds.map[destination,:,sky_indices]=permutedims(m,(3,2,1));ds.ic[destination]=ic
                        first(sky_indices)==1 && (valid_pixels+=count(isfinite,m[1,1,:]))
                    finally
                        CUDA.synchronize();SV._release_sky_ring_fft_plans!(fft_cache);CUDA.unsafe_free!(acc)
                        CUDA.unsafe_free!(active.positions)
                    end
                end
                    finally
                        CUDA.synchronize();CUDA.unsafe_free!(device_alm.values)
                    end
                end
                timing["sky_contraction"]+=elapsed-(timing["solve"]-solve_before)-(timing["sky_input"]-input_before)
            finally
                foreach(CUDA.unsafe_free!,(e_sum,w_sum,h2_sum,h4_sum))
            end
            reclaim_per_band && CUDA.reclaim()
            push!(band_records,Dict("first_ring"=>first_ring,"last_ring"=>last_ring,"pixel_count"=>pcount,"wall_seconds"=>time()-start))
            generated=counts["generated_samples"]
            println("band $band_number rings $first_ring:$last_ring complete; generated=$generated wall=$(round(time()-wall_started;digits=1))s");flush(stdout)
        end
        complete=band_limit>=length(work.blocks)
        expected_samples=sum(observation(cfg,d).n_samples for d in dets)
        complete && @assert counts["selected_hits"]==expected_samples
        run_state[1]=UInt8(complete ? 1 : 3)
        HDF5.flush(file)
        wall=time()-wall_started
        summary=Dict("status"=>"computed","complete"=>complete,
                     "wall_seconds"=>wall,"started_unix"=>wall_started,"finished_unix"=>time(),
                     "reclaim_per_band"=>reclaim_per_band,"timing_seconds"=>timing,"counts"=>counts,
                     "footprint_payload_bytes"=>footprint,"band_rings"=>band_rings,"coverage_block"=>coverage_block,
                     "selection"=>String(selection),"num_skies"=>nsky,"sky_batch_size"=>batch_size,"chunk_capacity"=>chunk_capacity,"l_tile"=>l_tile,
                     "detector_order"=>detector_order,"valid_pixels"=>valid_pixels,"bands"=>band_records,
                     "planned_max_pixels"=>work.max_pixels,"estimated_peak_bytes"=>work.estimated_peak_bytes,
                     "device_budget_bytes"=>work.budget_bytes,"streamed_output"=>true,"saved_sufficient_statistics"=>true)
        open(summary_path,"w") do io;TOML.print(io,summary);end
        completed=true
        return summary
    finally
        completed || (run_state[1]=UInt8(2))
        close(run_state);foreach(close,values(ds));close(file)
        close!(grid);free_ringd_context!(context.ringd)
        CUDA.unsafe_free!(context.table.coefficients);CUDA.unsafe_free!(context.table.pair_lookup);CUDA.device!(previous)
    end
end

end
