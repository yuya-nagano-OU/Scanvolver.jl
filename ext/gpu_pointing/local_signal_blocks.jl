# Pixel blocks of convolution.method = "local_signal", included in GPUOnTheFly.
# The numerical method is described in src/convolution/local_signal.jl.

"""
Input sky and pointing errors of every output map; `errors[d]` belongs to detector
d. Without seeds there is one map per sky. With seeds there is one map per seed:
seed i belongs to sky i, or every seed belongs to the only sky.
"""
function output_maps(nsky,pointing_errors,realizations)
    realizations===nothing && return [(;sky,errors=pointing_errors) for sky in 1:nsky]
    nsky==1 || length(realizations)==nsky || throw(ArgumentError(
        "pointing_error.seeds needs one seed per input sky, or a single input sky; "*
        "got $(length(realizations)) seeds and $nsky skies"))
    [(;sky=nsky==1 ? 1 : i,errors) for (i,errors) in enumerate(realizations)]
end

"The different pointing errors of detector `d` in `maps`."
detector_errors(maps,d)=unique([map.errors[d] for map in maps])

"The prepared beam of a detector, or the two channels of a detector pair."
function local_signal_beam(beam_cache,key,pair_mode)
    pair_mode===:none && return get_beam!(beam_cache,key)
    channels=get_pair_beams!(beam_cache,key)
    (channels.intensity,channels.polarization)
end

"Azimuthal orders of the largest local expansion among the beams, for the memory model."
function local_signal_orders(beam_cache,keys,pair_mode,kappa)
    orders=[Int[group.n for group in SV._local_signal_groups(local_signal_beam(beam_cache,key,pair_mode))]
            for key in unique(keys)]
    argmax(n->SV._local_signal_batch_count(n,kappa),orders)
end

"The basis of the beam in use. Another beam replaces it."
mutable struct LocalBasisSlot
    key::Any
    basis::Any
end
LocalBasisSlot()=LocalBasisSlot(nothing,nothing)
function free_basis!(slot::LocalBasisSlot)
    slot.basis===nothing || foreach(CUDA.unsafe_free!,SV._local_signal_arrays(slot.basis))
    slot.key=slot.basis=nothing
end
function local_basis!(slot::LocalBasisSlot,table,beam_cache,key,pair_mode)
    slot.key==key && return slot.basis
    free_basis!(slot)
    slot.basis=SV._local_signal_basis(table,local_signal_beam(beam_cache,key,pair_mode))
    slot.key=key
    slot.basis
end

"Call `f(chunk)` with the geometry of every time chunk that may hit `pixels`."
function foreach_geometry_chunk(f,plan,grid,coverage,pixels;selection,chunk_capacity,timing,counts,footprint,geometry_options...)
    if selection==:coverage
        ids=selected_blocks(coverage,plan,grid,pixels);stride=chunk_capacity÷coverage.block_size
        batches=(view(ids,i:min(i+stride-1,length(ids))) for i in 1:stride:length(ids))
    else
        batches=(i:min(i+chunk_capacity-1,plan.nsamples) for i in 1:chunk_capacity:plan.nsamples)
    end
    for batch in batches
        elapsed=@elapsed chunk=selection==:coverage ?
            geometry_blocks(plan,grid,batch,coverage.block_size;geometry_options...) :
            geometry_chunk(plan,grid,batch;geometry_options...)
        timing["geometry"]+=elapsed;counts["generated_samples"]+=length(chunk.pixel)
        selection==:coverage && (counts["block_metadata_upload_bytes"]+=4length(batch))
        footprint["max_geometry_bytes"]=max(footprint["max_geometry_bytes"],sum(sizeof,values(chunk))+4)
        try
            f(chunk)
        finally
            CUDA.synchronize();free_chunk!(chunk)
        end
    end
    nothing
end

"""
Compute and store one pixel block for every output map. Returns the selected hits
and the number of solved pixels.

Every beam is expanded once per sky, and all detectors of its group read that
expansion with their own pointing. The pointing error changes only the relative
angles, so hits and polarization statistics are accumulated once.
"""
function local_signal_block!(run,block_number,block)
    (;cp,mp,T,table,basis_slot,beam_cache,beam_keys,groups,pair_mode,pair_phase,ringd_context,grid,plan_cache,
      coverage,maps,bank,sky_cache,batch_size,l_tile,writer,weights,gain_errors,gain_delta,rcond,
      selection,chunk_capacity,timing,counts,footprint)=run
    ds=writer.ds;pixels=block.first_pixel:block.last_pixel;pcount=length(pixels)
    footprint["max_pixel_block"]=max(footprint["max_pixel_block"],pcount)
    widest=maximum(ring_geometry(cp,ring).pixel_count for ring in block.first_ring:block.last_ring)
    fft_plans=SV._SkyRingFFTPlanCache();fft_shape=nothing
    statistics=signal=workspace=nothing
    # Weighted statistics of all detectors, complete after the first sky batch.
    weight_sum=zeros(pcount);h2_sum=zeros(ComplexF64,pcount);h4_sum=zeros(ComplexF64,pcount)
    selected_hits=valid=0;ringd_ring=0
    try
        statistics=CUDA.zeros(Float64,pcount,5)
        for skies in sky_batches(bank,batch_size)
            sky_cp=ConvolutionParams(cp;numofsky=length(skies))
            selected=findall(map->map.sky in skies,maps)
            alm=rhs=nothing
            try
                cpu_elapsed=@elapsed packed=get_sky!(sky_cache,sky_cp,skies)
                upload_elapsed=@elapsed begin;alm=CuArray(packed);CUDA.synchronize();end
                timing["sky_cpu_input"]+=cpu_elapsed;timing["sky_upload"]+=upload_elapsed
                timing["sky_input"]+=cpu_elapsed+upload_elapsed
                counts["sky_batch_uploads"]+=1
                footprint["max_sky_batch_count"]=max(footprint["max_sky_batch_count"],length(skies))
                footprint["max_sky_bank_bytes"]=max(footprint["max_sky_bank_bytes"],sizeof(alm))
                rhs=CUDA.zeros(Float64,pcount,3,length(selected))
                for group in groups
                    timing["beam_input"]+=@elapsed begin
                        basis=local_basis!(basis_slot,table,beam_cache,beam_keys[first(group)],pair_mode)
                    end
                    beta_order,_,batch_count=size(basis.coefficients)
                    if signal===nothing || size(signal)!=(beta_order,batch_count,pcount,length(skies))
                        signal===nothing || CUDA.unsafe_free!(signal)
                        signal=CuArray{Complex{T}}(undef,beta_order,batch_count,pcount,length(skies))
                        footprint["max_local_signal_bytes"]=max(footprint["max_local_signal_bytes"],sizeof(signal))
                    end
                    if workspace===nothing || size(workspace.orders,3)!=batch_count
                        workspace===nothing || foreach(CUDA.unsafe_free!,workspace)
                        workspace=SV._local_signal_workspace(basis,l_tile,widest)
                    end
                    for ring in block.first_ring:block.last_ring
                        geometry=ring_geometry(cp,ring)
                        ring_pixels=max(geometry.first_pixel,first(pixels)):min(geometry.first_pixel+geometry.pixel_count-1,last(pixels))
                        # Polar rings differ in length; keep one FFT workspace.
                        if fft_shape!=(geometry.pixel_count,batch_count)
                            SV._release_sky_ring_fft_plans!(fft_plans);fft_shape=(geometry.pixel_count,batch_count)
                        end
                        if ringd_ring!=ring
                            timing["ringd"]+=@elapsed begin
                                ringd_blocks_recursion_gpu!(ringd_context,cp,geometry.theta);CUDA.synchronize()
                            end
                            counts["ringd_builds"]+=1;ringd_ring=ring
                        end
                        timing["local_signal"]+=@elapsed begin
                            tiles=SV._local_signal_tiles(basis,ringd_context.ringd,l_tile)
                            for slot in eachindex(skies)
                                SV._build_local_signal!(signal,slot,first(pixels),ring_pixels,basis,ringd_context.ringd,
                                                        tiles,alm,slot,geometry,fft_plans,workspace)
                                counts["local_signal_builds"]+=1
                            end
                        end
                    end
                    counts["beam_group_applications"]+=1
                    for d in group
                        with_statistics=first(skies)==1
                        with_statistics && fill!(statistics,0)
                        with_device_plan(plan_cache,d) do plan
                            for (error_number,pointing_error) in enumerate(detector_errors(view(maps,selected),d))
                                slots=[(k,maps[i].sky-first(skies)+1) for (k,i) in enumerate(selected) if maps[i].errors[d]===pointing_error]
                                foreach_geometry_chunk(plan,grid,coverage(d),pixels;selection,chunk_capacity,timing,counts,footprint,
                                        beta_limit=mp.beta_max,gain_error=gain_errors[d],gain_delta,pointing_error) do chunk
                                    timing["signal_read"]+=@elapsed begin
                                        with_statistics && error_number==1 && SV._add_scan_statistics!(statistics,chunk,first(pixels))
                                        for (map_slot,sky_slot) in slots
                                            SV._read_local_signal!(rhs,map_slot,basis,signal,sky_slot,chunk,first(pixels);
                                                                   weight=weights[d],pair_phase)
                                            counts["signal_reads"]+=1
                                        end
                                        CUDA.synchronize()
                                    end
                                end
                            end
                        end
                        with_statistics || continue
                        # Counts are exact in Float64, and nominal pixels do not
                        # depend on the pointing error.
                        sums=Array(statistics);hits=round.(Int64,sums[:,1])
                        expected=writer.expected[block_number,d]
                        sum(hits)==expected || error("pixel block $block_number detector $d missed samples: actual=$(sum(hits)), expected=$expected")
                        counts["hit_checks"]+=1;selected_hits+=sum(hits)
                        psi2=complex.(sums[:,2],sums[:,3]);psi4=complex.(sums[:,4],sums[:,5])
                        ds.hits[pixels,d]=hits;ds.det_psi2[pixels,d]=psi2;ds.det_psi4[pixels,d]=psi4
                        if pair_mode===:none
                            weight_sum.+=weights[d].*hits;h2_sum.+=weights[d].*psi2;h4_sum.+=weights[d].*psi4
                        else
                            # The analyzers of a pair cancel in h2; see the operator method.
                            weight_sum.+=2weights[d].*hits
                            h4_sum.+=((pair_mode===:qpair ? 2 : -2)*weights[d]).*psi4
                        end
                    end
                end
                timing["solve"]+=@elapsed begin
                    sums=Array(rhs)
                    raw=Array{ComplexF64}(undef,length(selected),1,pcount,2)
                    raw[:,1,:,1]=transpose(sums[:,1,:])
                    raw[:,1,:,2]=transpose(complex.(sums[:,2,:],sums[:,3,:]))
                    solved,ic=solve_raw(raw,weight_sum,h2_sum,h4_sum,rcond)
                    # Maps of a sky batch are consecutive.
                    target=first(selected):last(selected)
                    ds.rhs[pixels,:,target]=permutedims(raw[:,1,:,:],(2,3,1))
                    ds.map[pixels,:,target]=permutedims(solved,(3,2,1))
                    if first(target)==1
                        denominator=ifelse.(weight_sum.>0,weight_sum,1.0)
                        ds.weight[pixels]=weight_sum;ds.h2[pixels]=h2_sum./denominator;ds.h4[pixels]=h4_sum./denominator
                        ds.ic[pixels]=ic;valid=count(isfinite,@view solved[1,1,:])
                    end
                end
            finally
                CUDA.synchronize()
                foreach(a->a===nothing || CUDA.unsafe_free!(a),(alm,rhs))
            end
        end
        return (;hits=selected_hits,valid)
    finally
        CUDA.synchronize()
        foreach(a->a===nothing || CUDA.unsafe_free!(a),(statistics,signal))
        workspace===nothing || foreach(CUDA.unsafe_free!,workspace)
        SV._release_sky_ring_fft_plans!(fft_plans)
    end
end
