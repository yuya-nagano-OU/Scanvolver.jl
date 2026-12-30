# Pixel blocks of convolution.method = "local_signal", included in GPUOnTheFly.
# The numerical method is described in src/convolution/local_signal.jl.

"""
Input sky and pointing error of every output map. Without seeds there is one map
per sky. With seeds there is one map per seed: seed i belongs to sky i, or every
seed belongs to the only sky.
"""
function output_maps(nsky,pointing_error,realizations)
    realizations===nothing && return [(;sky,error=pointing_error) for sky in 1:nsky]
    nsky==1 || length(realizations)==nsky || throw(ArgumentError(
        "pointing_error.seeds needs one seed per input sky, or a single input sky; "*
        "got $(length(realizations)) seeds and $nsky skies"))
    [(;sky=nsky==1 ? 1 : i,error) for (i,error) in enumerate(realizations)]
end

function check_local_signal_config(cfg)
    length(cfg["detector"])==1 ||
        throw(ArgumentError("convolution.method = local_signal supports one detector"))
    detector_pair_mode(cfg)===:none ||
        throw(ArgumentError("convolution.method = local_signal does not support detector_pair"))
    nothing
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
and the number of solved pixels. The pointing error changes only the relative
angles, so hits and polarization statistics are accumulated once.
"""
function local_signal_block!(run,block_number,block)
    (;cp,mp,T,basis,ringd_context,grid,plan,coverage,maps,bank,sky_cache,batch_size,l_tile,writer,
      weight,gain_error,gain_delta,rcond,selection,chunk_capacity,timing,counts,footprint)=run
    ds=writer.ds;pixels=block.first_pixel:block.last_pixel;pcount=length(pixels)
    beta_order,batch_count=size(basis.coefficients,1),size(basis.coefficients,3)
    footprint["max_pixel_block"]=max(footprint["max_pixel_block"],pcount)
    chunk_options=(;selection,chunk_capacity,timing,counts,footprint,beta_limit=mp.beta_max,gain_error,gain_delta)
    fft_plans=SV._SkyRingFFTPlanCache();owned=CuArray[]
    own(a)=(push!(owned,a);a)
    hits=weights=h2=h4=nothing;valid=0;ringd_ring=fft_pixels=0
    try
        statistics=own(CUDA.zeros(Float64,pcount,5))
        widest=maximum(ring_geometry(cp,ring).pixel_count for ring in block.first_ring:block.last_ring)
        workspace=map(own,SV._local_signal_workspace(basis,l_tile,widest))
        for skies in sky_batches(bank,batch_size)
            sky_cp=ConvolutionParams(cp;numofsky=length(skies))
            selected=findall(map->map.sky in skies,maps)
            alm=signal=rhs=nothing
            try
                cpu_elapsed=@elapsed packed=get_sky!(sky_cache,sky_cp,skies)
                upload_elapsed=@elapsed begin;alm=CuArray(packed);CUDA.synchronize();end
                timing["sky_cpu_input"]+=cpu_elapsed;timing["sky_upload"]+=upload_elapsed
                timing["sky_input"]+=cpu_elapsed+upload_elapsed
                counts["sky_batch_uploads"]+=1
                footprint["max_sky_batch_count"]=max(footprint["max_sky_batch_count"],length(skies))
                footprint["max_sky_bank_bytes"]=max(footprint["max_sky_bank_bytes"],sizeof(alm))
                signal=CuArray{Complex{T}}(undef,beta_order,batch_count,pcount,length(skies))
                footprint["max_local_signal_bytes"]=max(footprint["max_local_signal_bytes"],sizeof(signal))
                for ring in block.first_ring:block.last_ring
                    geometry=ring_geometry(cp,ring)
                    ring_pixels=max(geometry.first_pixel,first(pixels)):min(geometry.first_pixel+geometry.pixel_count-1,last(pixels))
                    # Polar rings differ in length; keep one FFT workspace.
                    if fft_pixels!=geometry.pixel_count
                        SV._release_sky_ring_fft_plans!(fft_plans);fft_pixels=geometry.pixel_count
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
                rhs=CUDA.zeros(Float64,pcount,3,length(selected))
                for pointing_error in unique(maps[i].error for i in selected)
                    slots=[(k,maps[i].sky-first(skies)+1) for (k,i) in enumerate(selected) if maps[i].error===pointing_error]
                    foreach_geometry_chunk(plan,grid,coverage,pixels;chunk_options...,pointing_error) do chunk
                        timing["signal_read"]+=@elapsed begin
                            hits===nothing && SV._add_scan_statistics!(statistics,chunk,first(pixels))
                            for (map_slot,sky_slot) in slots
                                SV._read_local_signal!(rhs,map_slot,basis,signal,sky_slot,chunk,first(pixels))
                                counts["signal_reads"]+=1
                            end
                            CUDA.synchronize()
                        end
                    end
                    hits===nothing || continue
                    # Counts are exact in Float64, and nominal pixels do not
                    # depend on the pointing error.
                    sums=Array(statistics);hits=round.(Int64,sums[:,1])
                    expected=writer.expected[block_number,1]
                    sum(hits)==expected || error("pixel block $block_number missed samples: actual=$(sum(hits)), expected=$expected")
                    counts["hit_checks"]+=1
                    psi2=complex.(sums[:,2],sums[:,3]);psi4=complex.(sums[:,4],sums[:,5])
                    ds.hits[pixels,1]=hits;ds.det_psi2[pixels,1]=psi2;ds.det_psi4[pixels,1]=psi4
                    weights=weight.*hits;h2=weight.*psi2;h4=weight.*psi4
                    denominator=ifelse.(weights.>0,weights,1.0)
                    ds.weight[pixels]=weights;ds.h2[pixels]=h2./denominator;ds.h4[pixels]=h4./denominator
                end
                timing["solve"]+=@elapsed begin
                    sums=weight.*Array(rhs)
                    raw=Array{ComplexF64}(undef,length(selected),1,pcount,2)
                    raw[:,1,:,1]=transpose(sums[:,1,:])
                    raw[:,1,:,2]=transpose(complex.(sums[:,2,:],sums[:,3,:]))
                    solved,ic=solve_raw(raw,weights,h2,h4,rcond)
                    # Maps of a sky batch are consecutive.
                    target=first(selected):last(selected)
                    ds.rhs[pixels,:,target]=permutedims(raw[:,1,:,:],(2,3,1))
                    ds.map[pixels,:,target]=permutedims(solved,(3,2,1))
                    if first(target)==1
                        ds.ic[pixels]=ic;valid=count(isfinite,@view solved[1,1,:])
                    end
                end
            finally
                CUDA.synchronize()
                foreach(a->a===nothing || CUDA.unsafe_free!(a),(alm,signal,rhs))
            end
        end
        return (;hits=sum(hits),valid)
    finally
        CUDA.synchronize();foreach(CUDA.unsafe_free!,owned)
        SV._release_sky_ring_fft_plans!(fft_plans)
    end
end
