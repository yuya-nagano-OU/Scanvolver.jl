using CUDA,Scanvolver,Test,TOML,LinearAlgebra,Random
const SV=Scanvolver
device=parse(Int,ARGS[1]);output=ARGS[2]
CUDA.functional() || error("CUDA is required")
CUDA.device!(device);CUDA.allowscalar(false)
mkpath(output);ispath(joinpath(output,"view_lifetimes.toml")) && error("refusing overwrite")
Random.seed!(20261201)
report=Dict{String,Any}("cuda"=>string(pkgversion(CUDA)),"device"=>device)
cp=ConvolutionParams(nside_output=32,lstart=0,lstop=16,lmax=16,numofsky=2,numofbeam=1,bnmax=4,κ=8)
@testset "GEMM numerical results and explicit view lifetimes" begin
  for T in (Float64,Float32)
    mp=automatic_scan_plan(cp;beta_order=8,precision=T)
    cpu_table=build_wigner_chebyshev_table_cpu(cp,mp);table=upload_wigner_table_gpu(cpu_table)
    beam=randn(Complex{T},3,153);blm=prepare_blm(cp,[beam];precision=T)
    lf,ll=8,15;pcount=512;mc=2Int(table.Mmax)+1;batch=mc*(ll-lf+1);terms=3batch
    expected=zeros(Complex{T},terms,1,pcount,2)
    for l in lf:ll,mi in 1:mc,s in 1:3
        m=mi-Int(table.Mmax)-1
        abs(m)>l && continue
        blocks=blm_slice(blm,l);nmax=min(cp.bnmax,l)
        value=sum(blocks[s][n+nmax+1,1] for n in -nmax:nmax if abs(m-n)<=cp.κ)
        term=s+3*(mi-1+mc*(l-lf))
        expected[term,1,:,:].=value
    end
    sky_host=randn(Complex{T},2,terms,pcount);sky=CuArray(sky_host)
    reference=zeros(Complex{T},2,1,pcount,2)
    for p in 1:pcount,w in 1:2,s in 1:2
        reference[s,1,p,w]=sum(sky_host[s,t,p]*expected[t,1,p,w] for t in 1:terms)
    end
    shared_kernel=CUDA.ones(Complex{T},2cp.κ+1,pcount,batch,2)
    function iteration(check=false;reuse_kernel=false)
        kernel=reuse_kernel ? shared_kernel : CUDA.ones(Complex{T},2cp.κ+1,pcount,batch,2)
        effective=apply_beams_gemm_gpu(table,kernel,blm,lf,ll)
        accumulated=CUDA.zeros(Complex{T},2,1,pcount,2)
        try
            accumulate_convolution_tile_gemm_gpu!(accumulated,sky,effective)
            if check
                tol=T===Float64 ? 1e-12 : 1e-5
                @test maximum(abs.(Array(effective).-expected))/maximum(abs,expected)<=tol
                @test maximum(abs.(Array(accumulated).-reference))/maximum(abs,reference)<=tol
                @test size(kernel)==(2cp.κ+1,pcount,batch,2)
            end
        finally
            reuse_kernel || CUDA.unsafe_free!(kernel)
            foreach(CUDA.unsafe_free!,(effective,accumulated))
        end
    end
    shared_effective=apply_beams_gemm_gpu(table,shared_kernel,blm,lf,ll)
    function contraction_iteration(copy_effective)
        effective=copy_effective ? copy(shared_effective) : shared_effective
        accumulated=CUDA.zeros(Complex{T},2,1,pcount,2)
        try
            accumulate_convolution_tile_gemm_gpu!(accumulated,sky,effective)
        finally
            copy_effective && CUDA.unsafe_free!(effective)
            CUDA.unsafe_free!(accumulated)
        end
    end
    function retained_without_gc(f)
        f();GC.gc(true);CUDA.reclaim()
        before=CUDA.free_memory();old_gc=GC.enable(false)
        try
            for i in 1:32;f();CUDA.reclaim();end
            return Int(before)-Int(CUDA.free_memory())
        finally
            GC.enable(old_gc);GC.gc(true);CUDA.reclaim()
        end
    end
    iteration(true)
    try
        # Device scalar arguments/library caches also allocate without GC.
        # Subtract an otherwise identical run reusing one large parent array,
        # so the regression checks isolate retention of distinct array parents.
        shared=retained_without_gc(()->iteration(;reuse_kernel=true))
        fresh=retained_without_gc(()->iteration())
        shared_e=retained_without_gc(()->contraction_iteration(false))
        fresh_e=retained_without_gc(()->contraction_iteration(true))
        @test fresh-shared<=128<<20
        @test fresh_e-shared_e<=128<<20
        report[string(T)]=Dict("kernel_shared"=>shared,"kernel_fresh"=>fresh,"effective_shared"=>shared_e,
                               "effective_fresh"=>fresh_e,"kernel_growth"=>fresh-shared,"effective_growth"=>fresh_e-shared_e)
    finally
        CUDA.unsafe_free!(shared_kernel);CUDA.unsafe_free!(shared_effective);CUDA.unsafe_free!(sky)
        CUDA.unsafe_free!(table.coefficients);CUDA.unsafe_free!(table.pair_lookup)
    end
  end
end
report["status"]="passed"
open(joinpath(output,"view_lifetimes.toml"),"w") do io;TOML.print(io,report);end
