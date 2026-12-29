module GPURawMoments

using CUDA, Scanvolver
const SV=Scanvolver
export RawMomentState, RawMomentBatch, add_chunk!, free!, workspace_bytes, reset_batch!

mutable struct RawMomentState{T}
    plan::ScanMomentPlan{T}
    pixels::UnitRange{Int}
    sums::CuArray{Complex{T},5}
    hits::CuVector{Int64}
    psi2::CuVector{ComplexF64}
    psi4::CuVector{ComplexF64}
    device::CUDA.CuDevice
    closed::Bool
    hwp_mode::Int8
    demodulate_hwp::Bool
end

function RawMomentState(plan::ScanMomentPlan{T},pixels::UnitRange{Int};hwp_mode::Symbol=:constant,demodulate_hwp::Bool=false) where T
    hwp_mode in SV._HWP_MODES || throw(ArgumentError("unknown HWP moment mode"))
    mode=Int8(findfirst(==(hwp_mode),SV._HWP_MODES))
    isempty(pixels) && throw(ArgumentError("empty pixel block"))
    first(pixels)>=1 || throw(ArgumentError("pixels must be 1-based"))
    p=length(pixels)
    owned=CuArray[]
    own(a)=(push!(owned,a);a)
    try
        sums=own(CUDA.zeros(Complex{T},2,plan.beta_order,2plan.kappa+1,2plan.nmax+1,p))
        hits=own(CUDA.zeros(Int64,p));psi2=own(CUDA.zeros(ComplexF64,p));psi4=own(CUDA.zeros(ComplexF64,p))
        return RawMomentState(plan,pixels,sums,hits,psi2,psi4,CUDA.device(),false,mode,demodulate_hwp)
    catch
        CUDA.synchronize();foreach(CUDA.unsafe_free!,owned);rethrow()
    end
end

function free!(state::RawMomentState)
    state.closed && return nothing
    previous=CUDA.device()
    try
        CUDA.device!(state.device);CUDA.synchronize()
        foreach(CUDA.unsafe_free!,(state.sums,state.hits,state.psi2,state.psi4))
        state.closed=true
    finally
        CUDA.device!(previous)
    end
    return nothing
end

function count_kernel!(counts,pixels,first_pixel)
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    stride=gridDim().x*blockDim().x
    while i<=length(pixels)
        p=pixels[i]-first_pixel+1
        if 1<=p<=length(counts)
            CUDA.atomic_add!(pointer(counts,p),Int32(1))
        end
        i+=stride
    end
    return nothing
end

function offsets_kernel!(offsets,cursor,counts)
    p=(blockIdx().x-1)*blockDim().x+threadIdx().x
    if p<=length(offsets)
        total=Int32(1)
        for k in 1:p-1
            total+=counts[k]
        end
        offsets[p]=total
        p<=length(cursor) && (cursor[p]=total)
    end
    return nothing
end

function pack_kernel!(alpha,beta,gamma,psi,modulation,cursor,pixels,a,b,g,s,eta,mode,demodulate,first_pixel,signal_gain)
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    stride=gridDim().x*blockDim().x
    while i<=length(pixels)
        p=pixels[i]-first_pixel+1
        if 1<=p<=length(cursor)
            dest=CUDA.atomic_add!(pointer(cursor,p),Int32(1))
            alpha[dest]=a[i];beta[dest]=b[i];gamma[dest]=g[i]
            psi[dest]=s[i]+(eta===nothing ? 0.0 : demodulate ? 2eta[i] : 0.0)
            if modulation!==nothing
                x=eta===nothing ? 0.0 : eta[i]
                factor=mode==1 ? 1.0 : mode==2 ? cos(2x) : mode==3 ? sin(2x) : mode==4 ? cos(4x) : sin(4x)
                modulation[dest]=factor*(signal_gain===nothing ? 1.0 : signal_gain[i])
            end
        end
        i+=stride
    end
    return nothing
end

function stats_kernel!(hits,e2,e4,counts,offsets,psi)
    p=(blockIdx().x-1)*blockDim().x+threadIdx().x
    if p<=length(counts)
        a=zero(ComplexF64);b=zero(ComplexF64)
        for i in offsets[p]:offsets[p+1]-1
            a+=ComplexF64(cos(2psi[i]),sin(2psi[i]))
            b+=ComplexF64(cos(4psi[i]),sin(4psi[i]))
        end
        hits[p]+=counts[p];e2[p]+=a;e4[p]+=b
    end
    return nothing
end

# Same phase/Chebyshev convention as Scanvolver, but deliberately no 1/N.
function raw_rhs_kernel!(rhs,phase_n,chebyshev,psi2,offsets,beta_index,spin,max_hits,n_count,pixel_count)
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    total=max_hits*n_count*pixel_count
    if i<=total
        j=i-1;hit=j%max_hits+1;j÷=max_hits;n=j%n_count+1;p=j÷n_count+1
        if hit<=offsets[p+1]-offsets[p]
            phase=spin==1 ? one(eltype(rhs)) : psi2[hit,p]
            rhs[hit,n,p]=chebyshev[beta_index,hit,p]*phase_n[hit,n,p]*phase
        else
            rhs[hit,n,p]=zero(eltype(rhs))
        end
    end
    return nothing
end

function direct_kernel!(sums,a,b,g,psi,modulation,offsets,r_count,q_count,n_count,kappa,nmax,beta_max,p_count)
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    total=r_count*q_count*n_count*p_count
    if i<=total
        j=i-1;r=j%r_count+1;j÷=r_count;qi=j%q_count+1;j÷=q_count;ni=j%n_count+1;p=j÷n_count+1
        q=qi-kappa-1;n=ni-nmax-1
        s0=zero(eltype(sums));s2=zero(eltype(sums))
        for k in offsets[p]:offsets[p+1]-1
            x=clamp(2b[k]/beta_max-one(beta_max),-one(beta_max),one(beta_max))
            c=SV._scan_moment_chebyshev_value(Int32(r-1),x)
            angle=q*a[k]+n*(a[k]+g[k])
            term=c*Complex{typeof(beta_max)}(cos(angle),sin(angle))*SV._sample_modulation(modulation,k,typeof(beta_max))
            s0+=term;s2+=term*Complex{typeof(beta_max)}(cos(2psi[k]),sin(2psi[k]))
        end
        sums[1,r,qi,ni,p]+=s0;sums[2,r,qi,ni,p]+=s2
    end
    return nothing
end

function add_product_kernel!(sums,product,r,spin,q_count,n_count,p_count)
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    if i<=q_count*n_count*p_count
        j=i-1;q=j%q_count+1;j÷=q_count;n=j%n_count+1;p=j÷n_count+1
        sums[spin,r,q,n,p]+=product[q,n,p]
    end
    return nothing
end

function workspace_bytes(plan::ScanMomentPlan{T},max_hits,p) where T
    q=2plan.kappa+1;n=2plan.nmax+1;r=plan.beta_order
    return Int128(sizeof(T))*p*(2q*max_hits+4n*max_hits+r*max_hits+2max_hits+2q*n)
end

"Accumulate one device-resident geometry chunk into raw sums of one detector."
function add_chunk!(state::RawMomentState{T},chunk;method=:auto,workspace_limit=512<<20,signal_gain=nothing) where T
    state.closed && throw(ArgumentError("moment state is closed"))
    CUDA.device()==state.device || throw(ArgumentError("wrong CUDA device"))
    method in (:auto,:gemm,:direct) || throw(ArgumentError("unknown moment method"))
    eta=hasproperty(chunk,:eta) ? chunk.eta : nothing
    if state.demodulate_hwp || state.hwp_mode!=1
        eta===nothing && throw(ArgumentError("HWP moment requires device eta angles"))
        all(isfinite,eta) || throw(ArgumentError("HWP angles must be finite"))
    end
    n=length(chunk.pixel);p=length(state.pixels)
    signal_gain===nothing || length(signal_gain)==n || throw(DimensionMismatch("gain samples differ"))
    0<n<typemax(Int32) || throw(ArgumentError("chunk size outside Int32 range"))
    all(length(v)==n for v in values(chunk)) || throw(DimensionMismatch("geometry arrays differ"))
    owned=CuArray[]
    allocate(A)=(push!(owned,A);A)
    try
        counts=allocate(CUDA.zeros(Int32,p));offsets=allocate(CuArray{Int32}(undef,p+1));cursor=allocate(CuArray{Int32}(undef,p))
        @cuda threads=256 blocks=min(cld(n,256),65535) count_kernel!(counts,chunk.pixel,first(state.pixels))
        max_hits=Int(maximum(counts))
        max_hits==0 && return (selected_hits=0,max_hits=0,method=:empty,workspace_bytes=0)
        @cuda threads=256 blocks=cld(p+1,256) offsets_kernel!(offsets,cursor,counts)
        selected=Int(sum(counts))
        alpha=allocate(CuArray{T}(undef,selected));beta=allocate(CuArray{T}(undef,selected))
        gamma=allocate(CuArray{T}(undef,selected));psi=allocate(CuArray{Float64}(undef,selected))
        modulation=state.hwp_mode==1 && signal_gain===nothing ? nothing : allocate(CuArray{T}(undef,selected))
        @cuda threads=256 blocks=min(cld(n,256),65535) pack_kernel!(alpha,beta,gamma,psi,modulation,cursor,
            chunk.pixel,chunk.alpha,chunk.beta,chunk.gamma,chunk.psi,eta,state.hwp_mode,state.demodulate_hwp,first(state.pixels),signal_gain)
        plan=state.plan;q=2plan.kappa+1;nc=2plan.nmax+1;r=plan.beta_order
        required=workspace_bytes(plan,max_hits,p)
        chosen=method==:auto ? (required<=workspace_limit ? :gemm : :direct) : method
        chosen==:gemm && required>workspace_limit && throw(ArgumentError("GEMM workspace exceeds limit"))
        # Stats are committed only after memory preflight has succeeded.
        if chosen==:direct
            total=r*q*nc*p
            @cuda threads=256 blocks=cld(total,256) direct_kernel!(state.sums,alpha,beta,gamma,psi,modulation,offsets,
                r,q,nc,plan.kappa,plan.nmax,plan.beta_max,p)
        else
            max(q*max_hits*p,nc*max_hits*p,r*max_hits*p)<typemax(Int32) || throw(ArgumentError("GEMM dimensions exceed Int32"))
            phase_q=allocate(CUDA.zeros(Complex{T},q,max_hits,p))
            phase_n=allocate(CUDA.zeros(Complex{T},max_hits,nc,p))
            cheb=allocate(CUDA.zeros(T,r,max_hits,p));psi2=allocate(CUDA.zeros(Complex{T},max_hits,p))
            rhs=allocate(CUDA.zeros(Complex{T},max_hits,nc,p));product=allocate(CUDA.zeros(Complex{T},q,nc,p))
            @cuda threads=256 blocks=cld(q*max_hits*p,256) SV._scan_moment_phase_q_kernel!(phase_q,alpha,offsets,Int32(q),Int32(plan.kappa),Int32(max_hits),Int32(p))
            @cuda threads=256 blocks=cld(nc*max_hits*p,256) SV._scan_moment_phase_n_kernel!(phase_n,alpha,gamma,offsets,Int32(nc),Int32(plan.nmax),Int32(max_hits),Int32(p))
            @cuda threads=256 blocks=cld(max_hits*p,256) SV._scan_moment_chebyshev_psi_kernel!(cheb,psi2,beta,psi,modulation,offsets,Int32(r),plan.beta_max,Int32(max_hits),Int32(p))
            for spin in 1:2, mode in 1:r
                @cuda threads=256 blocks=cld(nc*max_hits*p,256) raw_rhs_kernel!(rhs,phase_n,cheb,psi2,offsets,mode,spin,max_hits,nc,p)
                CUDA.CUBLAS.gemm_strided_batched!('N','N',one(Complex{T}),phase_q,rhs,zero(Complex{T}),product)
                @cuda threads=256 blocks=cld(q*nc*p,256) add_product_kernel!(state.sums,product,mode,spin,q,nc,p)
            end
        end
        @cuda threads=256 blocks=cld(p,256) stats_kernel!(state.hits,state.psi2,state.psi4,counts,offsets,psi)
        CUDA.synchronize()
        return (selected_hits=selected,max_hits=max_hits,method=chosen,workspace_bytes=Int(required))
    finally
        CUDA.synchronize()
        foreach(CUDA.unsafe_free!,owned)
    end
end

include("gpu_hwp_batch.jl")

end
