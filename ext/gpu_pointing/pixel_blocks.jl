module GPUWorkPlanning
using Scanvolver
const SV=Scanvolver
export payload_estimate,plan_pixel_blocks,restore_pixel_blocks,choose_execution_parameters

"""
Live-array bound of the local-signal method. `local_orders` lists the azimuthal
order n of every active (component, n), and `maps_per_sky` counts the maps read
from one sky. The local expansion of the pixel block is stored for every sky of
a batch; the spectrum, the FFT and its workspace exist for one ring at a time.
"""
function local_payload_estimate(cp,mp,p,local_orders,maps_per_sky;chunk_capacity,l_tile,reserve,precision,hwp,gain_channels,verify_hits,plan_cache_budget)
    maps_per_sky>=1 || throw(ArgumentError("invalid map count per sky"))
    complex_bytes=Int128(sizeof(Complex{precision}));scalar_bytes=Int128(sizeof(precision))
    p=Int128(p);l=Int128(cp.lstop-cp.lstart+1);tile=Int128(min(l_tile,l));skycount=Int128(cp.numofsky)
    ringwidth=Int128(4cp.nside_output);npix=Int128(12)*Int128(cp.nside_output)^2
    coefficients=Int128(mp.beta_order)*SV._local_signal_batch_count(local_orders,mp.kappa)
    batches=Int128(SV._local_signal_batch_count(local_orders,mp.kappa));m=Int128(2cp.lstop+1)
    ring=SV.ring_memory_bytes(cp,ringwidth,1,tile;precision)
    alm=m*3*skycount*l*complex_bytes
    basis=coefficients*l*scalar_bytes+3*l*length(local_orders)*complex_bytes+64batches
    chunk=Int128(chunk_capacity)*(48+(hwp ? 8 : 0)+8gain_channels)+4
    # cuFFT may need more than the transform itself when a ring length has
    # large prime factors.
    build=(coefficients+tile*batches)*2m*scalar_bytes+3*ringwidth*coefficients*complex_bytes
    fixed=ring.ringd_plan+ring.ringd+alm+basis+16npix+chunk+build+reserve+plan_cache_budget+(verify_hits ? 12npix : 0)
    signal=coefficients*p*skycount*complex_bytes
    maps=p*(24skycount*maps_per_sky+40)
    return (;total=fixed+signal+maps,fixed,signal,maps,reserve=Int128(reserve),plan_cache=Int128(plan_cache_budget))
end

"Largest l tile the kernels can index; the operator arrays grow with the pixel block."
tile_limit(cp,p,local_orders)=local_orders===nothing ? SV.max_indexable_l_tile(cp,p) : cp.lstop-cp.lstart+1

"Conservative live-array bound, plus an explicit context/library reserve."
function payload_estimate(cp,mp,p;chunk_capacity=1<<18,l_tile=8,workspace_limit=512<<20,reserve=512<<20,precision::Type=Float64,hwp::Bool=false,moment_buffers::Int=1,group_moment_buffers::Int=0,gain_channels::Int=0,verify_hits::Bool=false,plan_cache_budget::Int=8<<20,
                          local_orders=nothing,maps_per_sky::Int=1)
    0<=gain_channels<=2 || throw(ArgumentError("invalid gain channel count"))
    plan_cache_budget>=0 || throw(ArgumentError("invalid plan cache budget"))
    precision in (Float32,Float64) || throw(ArgumentError("invalid payload precision"))
    local_orders===nothing || return local_payload_estimate(cp,mp,p,local_orders,maps_per_sky;
        chunk_capacity,l_tile,reserve,precision,hwp,gain_channels,verify_hits,plan_cache_budget)
    moment_buffers>=1 || throw(ArgumentError("invalid moment buffer count"))
    0<=group_moment_buffers<=moment_buffers || throw(ArgumentError("invalid group moment buffer count"))
    complex_bytes=Int128(sizeof(Complex{precision}));scalar_bytes=Int128(sizeof(precision))
    p=Int128(p);l=Int128(cp.lstop-cp.lstart+1);q=Int128(2mp.kappa+1)
    n=Int128(2mp.nmax+1);m=Int128(2SV.calc_Mmax(cp,cp.lstop)+1);tile=Int128(min(l_tile,l))
    skycount=Int128(cp.numofsky);ringwidth=Int128(4cp.nside_output)
    ring=SV.ring_memory_bytes(cp,ringwidth,1,tile;precision)
    alm=Int128(2cp.lstop+1)*3*skycount*l*complex_bytes
    table=Int128(mp.beta_order)*q*n*l*scalar_bytes+m*n*4
    grid=Int128(12cp.nside_output^2)*16
    chunk=Int128(chunk_capacity)*(40+(hwp ? 8 : 0)+3*scalar_bytes+8+(hwp ? (moment_buffers+2)*scalar_bytes : 0)+gain_channels*(8+scalar_bytes))+4
    full_sky=skycount*3m*tile*ringwidth*complex_bytes
    beam_fixed=(3q*m*tile+3n*tile)*complex_bytes
    verification=verify_hits ? Int128(12cp.nside_output^2)*12 : Int128(0)
    fixed=ring.ringd_plan+ring.ringd+alm+table+grid+chunk+full_sky*2+beam_fixed+workspace_limit+reserve+verification+plan_cache_budget
    # group_moment_buffers is a subset of moment_buffers, accumulated in
    # ComplexF64 even when detector moments and operators use ComplexF32.
    moment_bytes=(moment_buffers-group_moment_buffers)*complex_bytes+group_moment_buffers*sizeof(ComplexF64)
    moments=2Int128(mp.beta_order)*q*n*p*moment_bytes
    operator=3m*l*p*2*complex_bytes
    tile_arrays=(2q*m*tile+3m*tile+6m*tile+skycount*3m*tile+2skycount)*p*complex_bytes
    stats=p*(40moment_buffers+40+12)
    return (;total=fixed+moments+operator+tile_arrays+stats,fixed,moments,operator,tile_arrays,
             reserve=Int128(reserve),workspace_limit=Int128(workspace_limit),plan_cache=Int128(plan_cache_budget))
end

function plan_pixel_blocks(cp,mp;band_rings=4,max_pixels=typemax(Int),budget_bytes=8<<30,
                           chunk_capacity=1<<18,l_tile=8,workspace_limit=512<<20,reserve=512<<20,precision::Type=Float64,hwp::Bool=false,moment_buffers::Int=1,group_moment_buffers::Int=0,gain_channels::Int=0,verify_hits::Bool=false,plan_cache_budget::Int=8<<20,
                           local_orders=nothing,maps_per_sky::Int=1)
    max_pixels>=1 && budget_bytes>0 || throw(ArgumentError("invalid memory budget or pixel cap"))
    kwargs=(;chunk_capacity,l_tile,workspace_limit,reserve,precision,hwp,moment_buffers,group_moment_buffers,gain_channels,verify_hits,plan_cache_budget,local_orders,maps_per_sky)
    payload_estimate(cp,mp,1;kwargs...).total<=budget_bytes ||
        throw(ArgumentError("resident context, sky workspace and one pixel exceed the device budget"))
    lo=1;hi=min(Int(max_pixels),12cp.nside_output^2)
    while lo<hi
        mid=lo+(hi-lo+1)÷2
        if payload_estimate(cp,mp,mid;kwargs...).total<=budget_bytes;lo=mid;else;hi=mid-1;end
    end
    cap=lo;tile=min(l_tile,tile_limit(cp,cap,local_orders),cp.lstop-cp.lstart+1)
    tile>=1 || throw(ArgumentError("one l tile exceeds Int32 indexing"))
    starts=[first(ring_pixel_range(cp,r)) for r in 1:ring_count(cp)]
    blocks=NamedTuple{(:first_ring,:last_ring,:first_pixel,:last_pixel),NTuple{4,Int}}[]
    for ring in 1:band_rings:ring_count(cp)
        stop_ring=min(ring+band_rings-1,ring_count(cp))
        first_pixel,_=ring_pixel_range(cp,ring);_,last_pixel=ring_pixel_range(cp,stop_ring)
        for first_p in first_pixel:cap:last_pixel
            last_p=min(first_p+cap-1,last_pixel)
            push!(blocks,(first_ring=searchsortedlast(starts,first_p),last_ring=searchsortedlast(starts,last_p),
                          first_pixel=first_p,last_pixel=last_p))
        end
    end
    estimate=payload_estimate(cp,mp,maximum(b.last_pixel-b.first_pixel+1 for b in blocks);
                              chunk_capacity,l_tile=tile,workspace_limit,reserve,precision,hwp,moment_buffers,group_moment_buffers,gain_channels,verify_hits,plan_cache_budget,local_orders,maps_per_sky)
    return (;blocks,max_pixels=cap,l_tile=tile,estimated_peak_bytes=Int(estimate.total),budget_bytes=Int(budget_bytes))
end

"Reuse a checkpoint's exact partition and l tile, checking the current budget."
function restore_pixel_blocks(cp,mp,blocks,l_tile::Integer;budget_bytes,
                              chunk_capacity=1<<18,workspace_limit=512<<20,reserve=512<<20,
                              precision::Type=Float64,hwp::Bool=false,moment_buffers::Int=1,
                              group_moment_buffers::Int=0,gain_channels::Int=0,verify_hits::Bool=false,plan_cache_budget::Int=8<<20,
                              local_orders=nothing,maps_per_sky::Int=1)
    budget_bytes>0 && l_tile>0 && !isempty(blocks) || throw(ArgumentError("invalid saved block plan"))
    starts=[first(ring_pixel_range(cp,r)) for r in 1:ring_count(cp)]
    npix=12cp.nside_output^2;next_pixel=1;cap=0
    for block in blocks
        block.first_pixel==next_pixel && block.first_pixel<=block.last_pixel<=npix ||
            throw(ArgumentError("saved pixel blocks must partition the whole grid without gaps or overlaps"))
        block.first_ring==searchsortedlast(starts,block.first_pixel) &&
            block.last_ring==searchsortedlast(starts,block.last_pixel) ||
            throw(ArgumentError("saved block rings do not match their pixel ranges"))
        cap=max(cap,block.last_pixel-block.first_pixel+1);next_pixel=block.last_pixel+1
    end
    next_pixel==npix+1 || throw(ArgumentError("saved pixel blocks do not cover the whole grid"))
    l_tile<=min(cp.lstop-cp.lstart+1,tile_limit(cp,cap,local_orders)) ||
        throw(ArgumentError("saved l tile exceeds the current indexing limits"))
    estimate=payload_estimate(cp,mp,cap;chunk_capacity,l_tile,workspace_limit,reserve,
                              precision,hwp,moment_buffers,group_moment_buffers,gain_channels,verify_hits,plan_cache_budget,local_orders,maps_per_sky)
    estimate.total<=budget_bytes || throw(ArgumentError(
        "saved checkpoint plan requires an estimated $(estimate.total) device bytes for $cap pixels and l_tile=$l_tile, "*
        "but the current budget is $budget_bytes bytes; free GPU memory or raise device_budget_bytes before resuming"))
    (;blocks,max_pixels=cap,l_tile=Int(l_tile),estimated_peak_bytes=Int(estimate.total),budget_bytes=Int(budget_bytes))
end
include("parameter_candidates.jl")
end
