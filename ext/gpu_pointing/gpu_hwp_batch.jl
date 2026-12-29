# Included inside GPURawMoments. Geometry packing and phase/Chebyshev bases are
# shared by every HWP component. Statistics belong to the first state only.
mutable struct RawMomentBatch{T}
    states::Vector{RawMomentState{T}}
end
function RawMomentBatch(plan::ScanMomentPlan{T},pixels;modes=[:constant],demodulate_hwp=false) where T
    !isempty(modes) && allunique(modes) || throw(ArgumentError("invalid HWP component list"))
    states=RawMomentState{T}[]
    try
        for mode in modes;push!(states,RawMomentState(plan,pixels;hwp_mode=mode,demodulate_hwp));end
        RawMomentBatch(states)
    catch
        foreach(free!,states);rethrow()
    end
end
free!(batch::RawMomentBatch)=foreach(free!,batch.states)
function reset_batch!(batch::RawMomentBatch)
    for state in batch.states
        fill!(state.sums,0);fill!(state.hits,0);fill!(state.psi2,0);fill!(state.psi4,0)
    end
    CUDA.synchronize();nothing
end
@inline hwp_factor(x,mode,::Type{T}) where T = mode==1 ? one(T) : mode==2 ? T(cos(2x)) : mode==3 ? T(sin(2x)) : mode==4 ? T(cos(4x)) : T(sin(4x))
function pack_shared_hwp!(alpha,beta,gamma,psi,modulation,spin_out,cursor,pixels,a,b,g,s,eta,first_pixel,demodulate,modes,signal_gain)
    i=(Int(blockIdx().x)-1)*Int(blockDim().x)+Int(threadIdx().x)
    stride=Int(gridDim().x)*Int(blockDim().x)
    while i<=length(pixels)
        p=pixels[i]-first_pixel+1
        if 1<=p<=length(cursor)
            dest=CUDA.atomic_add!(pointer(cursor,p),Int32(1))
            alpha[dest]=a[i];beta[dest]=b[i];gamma[dest]=g[i]
            angle=s[i]+(demodulate ? 2eta[i] : 0.0);psi[dest]=angle
            spin_out===nothing || (spin_out[dest]=Complex{eltype(modulation)}(cos(2angle),sin(2angle)))
            for mode in 1:length(modes)
                modulation[dest,mode]=hwp_factor(eta[i],modes[mode],eltype(modulation))*
                    (signal_gain===nothing ? 1.0 : signal_gain[i])
            end
        end
        i+=stride
    end
    nothing
end
function modulation_matrix!(out,packed,offsets,modes,max_hits,p_count)
    i=(Int(blockIdx().x)-1)*Int(blockDim().x)+Int(threadIdx().x)
    stride=Int(gridDim().x)*Int(blockDim().x);nm=length(modes)
    while i<=max_hits*nm*p_count
        j=i-1;hit=j%max_hits+1;j÷=max_hits;mode=j%nm+1;p=j÷nm+1
        out[hit,mode,p]=hit<=offsets[p+1]-offsets[p] ? packed[offsets[p]+hit-1,mode] : zero(eltype(out))
        i+=stride
    end
    nothing
end
function batch_rhs!(rhs,phase_n,cheb,psi2,modulation,offsets,r,spin,max_hits,n_count,p_count)
    i=(Int(blockIdx().x)-1)*Int(blockDim().x)+Int(threadIdx().x)
    stride=Int(gridDim().x)*Int(blockDim().x);nm=size(modulation,2)
    while i<=max_hits*n_count*nm*p_count
        j=i-1;hit=j%max_hits+1;j÷=max_hits;column=j%(n_count*nm)+1;p=j÷(n_count*nm)+1
        n=(column-1)%n_count+1;mode=(column-1)÷n_count+1
        phase=spin==1 ? one(eltype(rhs)) : psi2[hit,p]
        rhs[hit,column,p]=hit<=offsets[p+1]-offsets[p] ? cheb[r,hit,p]*phase_n[hit,n,p]*phase*modulation[hit,mode,p] : zero(eltype(rhs))
        i+=stride
    end
    nothing
end
function batch_product!(outputs,product,r,spin,q_count,n_count,p_count)
    i=(Int(blockIdx().x)-1)*Int(blockDim().x)+Int(threadIdx().x)
    stride=Int(gridDim().x)*Int(blockDim().x);nm=length(outputs)
    while i<=q_count*n_count*nm*p_count
        j=i-1;q=j%q_count+1;j÷=q_count;column=j%(n_count*nm)+1;p=j÷(n_count*nm)+1
        n=(column-1)%n_count+1;mode=(column-1)÷n_count+1
        outputs[mode][spin,r,q,n,p]+=product[q,column,p]
        i+=stride
    end
    nothing
end
@inline function add_mode_terms(a::NTuple{N,C},b,term,phase,modulation,k) where {N,C}
    factors=ntuple(j->term*modulation[k,j],Val(N))
    ntuple(j->a[j]+factors[j],Val(N)),ntuple(j->b[j]+factors[j]*phase,Val(N))
end
function direct_batch!(outputs::NTuple{N,A},a,b,g,psi2,modulation,offsets,r_count,q_count,n_count,kappa,nmax,beta_max,p_count) where {N,A}
    i=(Int(blockIdx().x)-1)*Int(blockDim().x)+Int(threadIdx().x)
    stride=Int(gridDim().x)*Int(blockDim().x);total=r_count*q_count*n_count*p_count
    while i<=total
        j=i-1;r=j%r_count+1;j÷=r_count;qi=j%q_count+1;j÷=q_count;ni=j%n_count+1;p=j÷n_count+1
        q=qi-kappa-1;n=ni-nmax-1
        s0=ntuple(_->zero(eltype(outputs[1])),Val(N));s2=s0
        for k in offsets[p]:offsets[p+1]-1
            x=clamp(2b[k]/beta_max-one(beta_max),-one(beta_max),one(beta_max))
            c=SV._scan_moment_chebyshev_value(Int32(r-1),x);angle=q*a[k]+n*(a[k]+g[k])
            term=c*Complex{typeof(beta_max)}(cos(angle),sin(angle))
            s0,s2=add_mode_terms(s0,s2,term,psi2[k],modulation,k)
        end
        for mode in 1:length(outputs)
            outputs[mode][1,r,qi,ni,p]+=s0[mode];outputs[mode][2,r,qi,ni,p]+=s2[mode]
        end
        i+=stride
    end
    nothing
end
function batch_workspace_bytes(plan::ScanMomentPlan{T},max_hits,p,nm) where T
    q=2plan.kappa+1;n=2plan.nmax+1;r=plan.beta_order
    Int128(sizeof(T))*p*((2q+2n+r+2+nm+2n*nm)*max_hits+2q*n*nm)
end
function add_chunk!(batch::RawMomentBatch{T},chunk;method=:auto,workspace_limit=512<<20,signal_gain=nothing) where T
    length(batch.states)==1 && return add_chunk!(only(batch.states),chunk;method,workspace_limit,signal_gain)
    state=first(batch.states);nm=length(batch.states)
    state.closed && throw(ArgumentError("moment batch is closed"))
    CUDA.device()==state.device || throw(ArgumentError("wrong CUDA device"))
    method in (:auto,:gemm,:direct) || throw(ArgumentError("unknown moment method"))
    hasproperty(chunk,:eta) || throw(ArgumentError("HWP batch requires eta"))
    all(isfinite,chunk.eta) || throw(ArgumentError("HWP angles must be finite"))
    n=length(chunk.pixel);p=length(state.pixels)
    signal_gain===nothing || length(signal_gain)==n || throw(DimensionMismatch("gain samples differ"))
    0<n<typemax(Int32) || throw(ArgumentError("chunk size outside Int32 range"))
    all(length(v)==n for v in values(chunk)) || throw(DimensionMismatch("geometry arrays differ"))
    owned=CuArray[];own(x)=(push!(owned,x);x)
    GC.@preserve batch chunk begin
    try
        counts=own(CUDA.zeros(Int32,p));offsets=own(CuArray{Int32}(undef,p+1));cursor=own(CuArray{Int32}(undef,p))
        @cuda threads=256 blocks=min(cld(n,256),65535) count_kernel!(counts,chunk.pixel,first(state.pixels))
        mh=Int(maximum(counts));mh==0 && return (selected_hits=0,max_hits=0,method=:empty,workspace_bytes=0)
        @cuda threads=256 blocks=cld(p+1,256) offsets_kernel!(offsets,cursor,counts)
        selected=Int(sum(counts))
        plan=state.plan;q=2plan.kappa+1;nc=2plan.nmax+1;r=plan.beta_order
        required=batch_workspace_bytes(plan,mh,p,nm)
        chosen=method==:auto ? (required<=workspace_limit ? :gemm : :direct) : method
        chosen==:gemm && required>workspace_limit && throw(ArgumentError("GEMM workspace exceeds limit"))
        outputs=Tuple(CUDA.cudaconvert(s.sums) for s in batch.states);modes=Tuple(s.hwp_mode for s in batch.states)
        a=own(CuArray{T}(undef,selected));b=own(CuArray{T}(undef,selected));g=own(CuArray{T}(undef,selected))
        psi=own(CuArray{Float64}(undef,selected));packed_mod=own(CuArray{T}(undef,selected,nm))
        packed_spin=chosen==:direct ? own(CuArray{Complex{T}}(undef,selected)) : nothing
        @cuda threads=256 blocks=min(cld(n,256),65535) pack_shared_hwp!(a,b,g,psi,packed_mod,packed_spin,cursor,chunk.pixel,chunk.alpha,chunk.beta,chunk.gamma,chunk.psi,chunk.eta,first(state.pixels),state.demodulate_hwp,modes,signal_gain)
        if chosen==:direct
            @cuda threads=256 blocks=min(cld(r*q*nc*p,256),65535) direct_batch!(outputs,a,b,g,packed_spin,packed_mod,offsets,r,q,nc,plan.kappa,plan.nmax,plan.beta_max,p)
        else
            max(q*mh*p,nc*mh*p,r*mh*p,nc*nm*mh*p,q*nc*nm*p)<typemax(Int32) || throw(ArgumentError("GEMM dimensions exceed Int32"))
            phase_q=own(CUDA.zeros(Complex{T},q,mh,p));phase_n=own(CUDA.zeros(Complex{T},mh,nc,p))
            cheb=own(CUDA.zeros(T,r,mh,p));psi2=own(CUDA.zeros(Complex{T},mh,p));mods=own(CUDA.zeros(T,mh,nm,p))
            rhs=own(CUDA.zeros(Complex{T},mh,nc*nm,p));product=own(CUDA.zeros(Complex{T},q,nc*nm,p))
            @cuda threads=256 blocks=cld(q*mh*p,256) SV._scan_moment_phase_q_kernel!(phase_q,a,offsets,Int32(q),Int32(plan.kappa),Int32(mh),Int32(p))
            @cuda threads=256 blocks=cld(nc*mh*p,256) SV._scan_moment_phase_n_kernel!(phase_n,a,g,offsets,Int32(nc),Int32(plan.nmax),Int32(mh),Int32(p))
            @cuda threads=256 blocks=cld(mh*p,256) SV._scan_moment_chebyshev_psi_kernel!(cheb,psi2,b,psi,nothing,offsets,Int32(r),plan.beta_max,Int32(mh),Int32(p))
            @cuda threads=256 blocks=min(cld(mh*nm*p,256),65535) modulation_matrix!(mods,packed_mod,offsets,modes,mh,p)
            for spin in 1:2, row in 1:r
                @cuda threads=256 blocks=min(cld(mh*nc*nm*p,256),65535) batch_rhs!(rhs,phase_n,cheb,psi2,mods,offsets,row,spin,mh,nc,p)
                CUDA.CUBLAS.gemm_strided_batched!('N','N',one(Complex{T}),phase_q,rhs,zero(Complex{T}),product)
                @cuda threads=256 blocks=min(cld(q*nc*nm*p,256),65535) batch_product!(outputs,product,row,spin,q,nc,p)
            end
        end
        @cuda threads=256 blocks=cld(p,256) stats_kernel!(state.hits,state.psi2,state.psi4,counts,offsets,psi)
        CUDA.synchronize()
        return (selected_hits=selected,max_hits=mh,method=chosen,workspace_bytes=Int(required))
    finally
        CUDA.synchronize();foreach(CUDA.unsafe_free!,owned)
    end
    end
end
