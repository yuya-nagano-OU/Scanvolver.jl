# CPU-only search. Counts are a deterministic scheduling proxy, not seconds.
function positive_integer(value,label)
    value isa Integer && !(value isa Bool) && 0<value<=typemax(Int) ||
        throw(ArgumentError("$label must be a positive integer"))
    Int(value)
end
function parameter_values(setting,ceiling,label;multiple=1,physical_limit=typemax(Int))
    limit=min(positive_integer(ceiling,"max_$label"),physical_limit)
    if setting!==:auto
        value=positive_integer(setting,label)
        value<=physical_limit || throw(ArgumentError("$label exceeds its physical/index limit"))
        value>=multiple || throw(ArgumentError("$label is smaller than coverage_block"))
        return [value]
    end
    limit=limit÷multiple*multiple
    limit>=multiple || throw(ArgumentError("max_$label is smaller than coverage_block"))
    values=Int[];value=multiple
    while value<=limit
        push!(values,value)
        value>limit÷2 && break
        value*=2
    end
    last(values)==limit || push!(values,limit)
    values
end
function candidate_pixel_cap(cp,mp,upper,tile,budget;local_orders=nothing,kwargs...)
    fits(p)=tile_limit(cp,p,local_orders)>=tile &&
        (local_orders!==nothing || Int128(2)*mp.beta_order*(2mp.kappa+1)*(2mp.nmax+1)*p<typemax(Int32)) &&
        payload_estimate(cp,mp,p;l_tile=tile,local_orders,kwargs...).total<=budget
    fits(1) || return 0
    lo=1;hi=upper
    while lo<hi
        mid=lo+(hi-lo+1)÷2
        if fits(mid);lo=mid;else;hi=mid-1;end
    end
    lo
end
function partition_counts(starts,npix,bands,cap)
    blocks=Int128(0);visits=Int128(0);largest=0
    for r in 1:bands:length(starts)
        stop=min(r+bands-1,length(starts));last_pixel=stop==length(starts) ? npix : starts[stop+1]-1
        width=last_pixel-starts[r]+1;n=cld(width,cap)
        blocks+=n;visits+=n;largest=max(largest,min(width,cap))
        # A ring boundary inside a block adds one ring visit. This avoids
        # constructing millions of one-pixel blocks during candidate search.
        for j in r+1:stop;visits+=(starts[j]-starts[r])%cap!=0;end
    end
    (;blocks,ring_visits=visits,max_pixels=largest)
end

function choose_execution_parameters(cp,mp,nsky;budget_bytes,nsamples,group_count=1,
        mode_limit=1,precision=Float64,hwp=false,moment_buffers=1,group_moment_buffers=0,gain_channels=0,
        l_tile=:auto,max_l_tile=64,sky_batch_size=:auto,max_sky_batch_size=8,
        chunk_capacity=:auto,max_chunk_capacity=1<<18,band_rings=:auto,max_band_rings=16,
        coverage_block=:auto,workspace_limit=:auto,max_workspace_limit=512<<20,
        max_pixels=typemax(Int),reserve=512<<20,selection=:coverage,plan_cache_budget::Int=8<<20,
        local_orders=nothing,maps_per_sky::Int=1,geometry_passes::Int=1)
    budget=positive_integer(budget_bytes,"budget_bytes")
    positive_integer(max_pixels,"max_pixels");positive_integer(nsky,"nsky")
    !isempty(nsamples) && all(n->n isa Integer && !(n isa Bool) && 0<n<=typemax(Int),nsamples) ||
        throw(ArgumentError("every observation must contain a positive sample count"))
    positive_integer(group_count,"group_count");positive_integer(mode_limit,"mode_limit")
    plan_cache_budget>=0 || throw(ArgumentError("invalid plan cache budget"))
    selection in (:coverage,:full) || throw(ArgumentError("unknown selector"))
    reserve isa Integer && 0<=reserve<=typemax(Int) || throw(ArgumentError("invalid reserve"))
    max_workspace_limit isa Integer && 0<=max_workspace_limit<=typemax(Int) || throw(ArgumentError("invalid max_workspace_limit"))
    workspace=workspace_limit===:auto ? min(Int(max_workspace_limit),max(0,budget-Int(reserve))÷8) : workspace_limit
    workspace isa Integer && !(workspace isa Bool) && 0<=workspace<=typemax(Int) || throw(ArgumentError("invalid workspace_limit"))
    npix128=Int128(12)*Int128(cp.nside_output)^2
    0<npix128<typemax(Int32) || throw(ArgumentError("pixel grid exceeds the pointing kernel Int32 limit"))
    npix=Int(npix128);max_samples=maximum(nsamples)
    chunk_ceiling=min(positive_integer(max_chunk_capacity,"max_chunk_capacity"),max_samples,Int(typemax(Int32))-1)
    coverage=coverage_block===:auto ? min(128,chunk_capacity===:auto ? chunk_ceiling : positive_integer(chunk_capacity,"chunk_capacity")) : positive_integer(coverage_block,"coverage_block")
    all(n->cld(n,coverage)<typemax(Int32),nsamples) || throw(ArgumentError("coverage time-block indices exceed Int32"))
    chunks=parameter_values(chunk_capacity,chunk_ceiling,"chunk_capacity";multiple=coverage,physical_limit=Int(typemax(Int32))-1)
    tiles=parameter_values(l_tile,min(positive_integer(max_l_tile,"max_l_tile"),cp.lstop-cp.lstart+1),"l_tile";physical_limit=cp.lstop-cp.lstart+1)
    skies=parameter_values(sky_batch_size,min(positive_integer(max_sky_batch_size,"max_sky_batch_size"),nsky),"sky_batch_size";physical_limit=nsky)
    bands=parameter_values(band_rings,min(positive_integer(max_band_rings,"max_band_rings"),ring_count(cp)),"band_rings";physical_limit=ring_count(cp))
    starts=[first(ring_pixel_range(cp,r)) for r in 1:ring_count(cp)]
    widest=maximum(partition_counts(starts,npix,b,npix).max_pixels for b in bands)
    upper=min(Int(max_pixels),widest);best=nothing;best_score=nothing;feasible=0;minimum_bytes=nothing
    for batch in skies,tile in tiles,chunk in chunks
        active_cp=ConvolutionParams(cp;numofsky=batch)
        kwargs=(;chunk_capacity=chunk,workspace_limit=Int(workspace),reserve=Int(reserve),precision,hwp,
                  moment_buffers,group_moment_buffers,gain_channels,verify_hits=true,plan_cache_budget,local_orders,maps_per_sky)
        minimum=payload_estimate(active_cp,mp,1;l_tile=tile,kwargs...).total
        minimum_bytes=minimum_bytes===nothing ? minimum : min(minimum_bytes,minimum)
        cap=candidate_pixel_cap(active_cp,mp,upper,tile,budget;kwargs...)
        cap==0 && continue
        stride=selection==:coverage ? chunk÷coverage*coverage : chunk
        scan_chunks=sum(Int128(cld(n,stride)) for n in nsamples)
        ltiles=cld(cp.lstop-cp.lstart+1,tile);sky_batches=cld(nsky,batch)
        for band in bands
            shape=partition_counts(starts,npix,band,cap);feasible+=1
            # The local-signal method generates the pointings once per error,
            # and expands every sky around each ring instead of building operators.
            geometry=shape.blocks*scan_chunks*geometry_passes
            operators=local_orders===nothing ? shape.blocks*group_count*mode_limit*ltiles : shape.ring_visits*group_count*nsky*ltiles
            sky=shape.ring_visits*sky_batches*ltiles
            proxy=geometry+operators+sky
            score=(proxy,shape.blocks,sky,geometry,-tile,-batch,-chunk,-band)
            if best_score===nothing || score<best_score
                best_score=score
                best=(;cp=active_cp,sky_batch_size=batch,l_tile=tile,chunk_capacity=chunk,band_rings=band,
                       max_pixels=shape.max_pixels,counts=(;geometry_chunks_full_scan=geometry,operator_tiles=operators,sky_tiles=sky),proxy)
            end
        end
    end
    best===nothing && throw(ArgumentError("no feasible execution plan: candidates require at least $minimum_bytes estimated device bytes; budget is $budget"))
    work=plan_pixel_blocks(best.cp,mp;band_rings=best.band_rings,max_pixels=best.max_pixels,budget_bytes=budget,
        chunk_capacity=best.chunk_capacity,l_tile=best.l_tile,workspace_limit=Int(workspace),reserve=Int(reserve),precision,hwp,
        moment_buffers,group_moment_buffers,gain_channels,verify_hits=true,plan_cache_budget,local_orders,maps_per_sky)
    estimate=payload_estimate(best.cp,mp,maximum(b.last_pixel-b.first_pixel+1 for b in work.blocks);
        chunk_capacity=best.chunk_capacity,l_tile=work.l_tile,workspace_limit=Int(workspace),reserve=Int(reserve),precision,hwp,
        moment_buffers,group_moment_buffers,gain_channels,verify_hits=true,plan_cache_budget,local_orders,maps_per_sky)
    (;work,cp=best.cp,sky_batch_size=best.sky_batch_size,l_tile=work.l_tile,chunk_capacity=best.chunk_capacity,
     band_rings=best.band_rings,coverage_block=coverage,workspace_limit=Int(workspace),estimate,
     proxy=best.proxy,proxy_counts=best.counts,feasible_candidates=feasible,
     candidate_values=(;l_tile=tiles,sky_batch_size=skies,chunk_capacity=chunks,band_rings=bands),
     policy="bounded-work-count-v1")
end
